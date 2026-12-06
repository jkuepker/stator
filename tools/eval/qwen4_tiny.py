"""Deterministic synthetic tiny Qwen4 fixture (G1 / CI) in the exact HF `Qwen4-35B-A3B-FP8` layout (M2.0).

Emits into `out_dir`:
  * `config.json` -- real nested structure (`text_config`, `quantization_config`, `vision_config`)
  * `model-0000{1,2}-of-00002.safetensors` + `model.safetensors.index.json` (PLE shards split across files;
    a few dummy `model.visual.*` tensors so the packer's skip path is exercised)
  * `golden/` -- per-layer reference dumps (`bf16`, `fp64`), top-20 goldens (`tools/eval/verify_golden.py`
    format) for the trunk and the MTP head, `prompts.json` and `manifest.json` (sha256 of every file).

Geometry (defaults; every value is a kwarg / CLI flag):
  * `D = 128`, `V = 512` (`eos = bos = 500`), 4 layers = 3 Gated-DeltaNet (0, 1, 2) + 1 gated full attention
    with Sparse QSA (3), 1-layer MTP (`mtp.layers.0`, full attention)
  * 4-stream hyper-connections (`hc_count = 4`, `hc_lowrank = 16`), final `hyper_connection_mixer`, no `model.norm`
  * MoE `E = 8`, top-2, `I = 256` (routed, `FP8_Block128`, scale grids `[2,1]` / `[1,2]`: `N % 128 == K % 128 == 0`
    exactly like the 35B so the C++ loader asserts hold) + BF16 shared expert `I_s = 128`, BF16 router
  * layer-1 PLE (`ple_layer_ids = [2]`): 16 heads x 8 dims, tiny primes after 100, `split_ngram_parts = 4`,
    FP8 table holding all 254 finite E4M3 codes + BF16 `weight_scale = 0x3BA8`, exact I64 hash buffers
  * QSA `budget = 8`, `ratio = 4` -> dense for `t <= 10`, sparse for `t >= 11` (`seq_len = 48` default)
  * norms: raw BF16 `w` for every `(1 + w)` norm (non-trivial so folding is detectable), plain `w` for
    `RMSNormGated`.

Synthesis is NumPy-only (PCG64, bit-stable across platforms); goldens use `tools/eval/qwen4_reference.py` (torch).
CLI: `python -m tools.eval.qwen4_tiny --out DIR [--seed 0] [--qsa-budget 8] [--seq-len 48] [--no-mtp] [--no-golden]`
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from tools.common.dtypes import f32_to_bf16_u16, f32_to_fp8_e4m3
from tools.packers.qwen4 import ple_pack

LM = "model.language_model."
FP8_BLOCK = 128
TINY_EOS = 500


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
def make_tiny_config(
    *,
    hidden_size: int = 128,
    vocab_size: int = 512,
    num_layers: int = 4,
    full_attention_interval: int = 4,
    hc_lowrank: int = 16,
    num_experts: int = 8,
    top_k: int = 2,
    moe_intermediate_size: int = 256,
    shared_expert_intermediate_size: int = 128,
    qsa_budget: int = 8,
    qsa_ratio: int = 4,
    mtp: bool = True,
    eos_token_id: int = TINY_EOS,
) -> dict[str, Any]:
    if hidden_size % 16 or moe_intermediate_size % FP8_BLOCK or hidden_size % FP8_BLOCK:
        raise ValueError("hidden_size and moe_intermediate_size must be multiples of 128 (FP8_Block128 contract)")
    layer_types = ["full_attention" if (i + 1) % full_attention_interval == 0 else "linear_attention"
                   for i in range(num_layers)]
    head_dim = 32
    tc: dict[str, Any] = {
        "attention_bias": False, "attention_dropout": 0.0, "bos_token_id": eos_token_id, "eos_token_id": eos_token_id,
        "dtype": "bfloat16", "full_attention_interval": full_attention_interval, "hc_count": 4, "hc_lowrank": hc_lowrank,
        "head_dim": head_dim, "heads_per_ngram": 8, "hidden_act": "silu", "hidden_size": hidden_size,
        "indexer_budget": qsa_budget, "indexer_compress_ratio": qsa_ratio, "indexer_head_dim": 16,
        "indexer_kv_heads": 1, "indexer_n_heads": 4, "initializer_range": 0.02, "layer_types": layer_types,
        "linear_conv_kernel_dim": 4, "linear_key_head_dim": 32, "linear_num_key_heads": 2,
        "linear_num_value_heads": 4, "linear_value_head_dim": 32, "make_ngram_vocab_size_divisible_by": 8,
        "mamba_ssm_dtype": "float32", "max_position_embeddings": 4096, "model_type": "qwen4_moe_text",
        "moe_intermediate_size": moe_intermediate_size,
        "mtp": {"hybrid": True, "layer_types": ["full_attention"], "mtp_use_hidden_state_from_layer": None,
                "num_hidden_layers": 1 if mtp else 0, "rope_theta": 10000000},
        "mtp_num_hidden_layers": 1 if mtp else 0, "mtp_use_dedicated_embeddings": False, "ngram_size": 3,
        "ngram_vocab_size_base": 101, "num_attention_heads": 4, "num_experts": num_experts,
        "num_experts_per_tok": top_k, "num_hidden_layers": num_layers, "num_key_value_heads": 2,
        "output_gate_type": "sigmoid", "output_router_logits": False, "pad_token_id": None,
        "partial_rotary_factor": 0.25, "ple_conv_kernel_size": 4, "ple_embed_dim": hidden_size,
        "ple_layer_ids": [2], "rms_norm_eps": 1e-06,
        "rope_parameters": {"mrope_interleaved": True, "mrope_section": [2, 1, 1], "partial_rotary_factor": 0.25,
                            "rope_theta": 10000000, "rope_type": "default"},
        "router_aux_loss_coef": 0.001, "shared_expert_intermediate_size": shared_expert_intermediate_size,
        "split_ngram_parts": 4, "tie_word_embeddings": False, "use_cache": True, "vocab_size": vocab_size,
    }
    return {
        "architectures": ["Qwen4MoeForConditionalGeneration"], "language_model_only": False,
        "model_type": "qwen4_moe", "text_config": tc, "tie_word_embeddings": False,
        "transformers_version": "5.26.0.dev0",
        "vision_config": {"depth": 1, "hidden_size": 16, "model_type": "qwen4_moe_vision", "out_hidden_size": hidden_size},
        "quantization_config": {"quant_method": "fp8", "weight_per_tensor": False, "act_per_tensor": False,
                                "activation_scheme": "dynamic", "weight_block_size": [FP8_BLOCK, FP8_BLOCK],
                                "modules_to_convert": ["ple.ple_embedding.ngram_embedding"]},
        "_stator_tiny": True,
    }


# ---------------------------------------------------------------------------
# Tensor synthesis
# ---------------------------------------------------------------------------
@dataclass
class RawTensor:
    dtype: str  # safetensors dtype string
    shape: tuple[int, ...]
    data: np.ndarray  # raw storage (uint16 for BF16, uint8 for F8, float32 / int64 otherwise)

    def tobytes(self) -> bytes:
        return np.ascontiguousarray(self.data).tobytes()


def _bf16(x: np.ndarray) -> RawTensor:
    x = np.asarray(x, dtype=np.float32)
    return RawTensor("BF16", tuple(x.shape), f32_to_bf16_u16(x))


def _fp8_block128(w: np.ndarray, rng: np.random.Generator) -> tuple[RawTensor, RawTensor]:
    """Quantise `w [N, K]` to E4M3 with multiplicative per-128x128-block F32 `weight_scale_inv`."""
    N, K = w.shape
    nb, kb = N // FP8_BLOCK, K // FP8_BLOCK
    blocks = w.reshape(nb, FP8_BLOCK, kb, FP8_BLOCK)
    amax = np.abs(blocks).max(axis=(1, 3)).astype(np.float32)
    scale = (amax / np.float32(448.0) * rng.uniform(1.0, 1.25, size=amax.shape)).astype(np.float32)
    codes = f32_to_fp8_e4m3((blocks / scale[:, None, :, None]).reshape(N, K).astype(np.float32))
    assert not np.any((codes & 0x7F) == 0x7F)
    return RawTensor("F8_E4M3", (N, K), codes), RawTensor("F32", (nb, kb), scale)


def make_tiny_tensors(config: dict[str, Any], seed: int = 0, *, n_visual: int = 3) -> dict[str, RawTensor]:
    tc = config["text_config"]
    rng = np.random.Generator(np.random.PCG64(seed))
    D, V = tc["hidden_size"], tc["vocab_size"]
    hc, r = tc["hc_count"], tc["hc_lowrank"]
    HD = hc * D
    out: dict[str, RawTensor] = {}

    def normal(shape, std):
        return rng.standard_normal(shape, dtype=np.float32) * np.float32(std)

    def proj(n_out, n_in):
        return _bf16(normal((n_out, n_in), 1.0 / math.sqrt(n_in)))

    def norm1pw(n):  # raw `w` of a (1 + w) norm: non-zero so (1 + w) is not BF16-exact
        return _bf16(normal((n,), 0.1))

    def hcs(prefix, inject=True):
        out[prefix + "hc_norm.weight"] = norm1pw(HD)
        out[prefix + "input_mix_weight_down.weight"] = proj(r, HD)
        out[prefix + "input_mix_weight_up.weight"] = _bf16(normal((HD, r), 2.0 / math.sqrt(r)))
        if inject:
            out[prefix + "block_inject_weight.weight"] = proj(hc, HD)

    def attn(p):
        Hq, Hkv, hd = tc["num_attention_heads"], tc["num_key_value_heads"], tc["head_dim"]
        ih, ihd = tc["indexer_n_heads"], tc["indexer_head_dim"]
        out[p + "q_proj.weight"] = proj(2 * Hq * hd, D)
        out[p + "k_proj.weight"] = proj(Hkv * hd, D)
        out[p + "v_proj.weight"] = proj(Hkv * hd, D)
        out[p + "o_proj.weight"] = proj(D, Hq * hd)
        out[p + "q_norm.weight"] = norm1pw(hd)
        out[p + "k_norm.weight"] = norm1pw(hd)
        out[p + "indexer.index_qk_proj.weight"] = proj((ih + tc["indexer_kv_heads"]) * ihd, D)
        out[p + "indexer.q_layernorm.weight"] = norm1pw(ihd)
        out[p + "indexer.k_layernorm.weight"] = norm1pw(ihd)

    def gdn(p):
        Hk, Hv, dk, dv, K = (tc["linear_num_key_heads"], tc["linear_num_value_heads"], tc["linear_key_head_dim"],
                             tc["linear_value_head_dim"], tc["linear_conv_kernel_dim"])
        cd = 2 * Hk * dk + Hv * dv
        out[p + "in_proj_qkv.weight"] = proj(cd, D)
        out[p + "in_proj_z.weight"] = proj(Hv * dv, D)
        out[p + "in_proj_a.weight"] = proj(Hv, D)
        out[p + "in_proj_b.weight"] = proj(Hv, D)
        out[p + "conv1d.weight"] = _bf16(normal((cd, 1, K), 0.5))
        out[p + "A_log"] = _bf16(rng.uniform(-1.0, 2.0, size=(Hv,)).astype(np.float32))
        out[p + "dt_bias"] = _bf16(normal((Hv,), 0.5))
        out[p + "norm.weight"] = _bf16(1.0 + normal((dv,), 0.05))  # RMSNormGated: plain w
        out[p + "out_proj.weight"] = proj(D, Hv * dv)

    def moe(p):
        E, I, Is = tc["num_experts"], tc["moe_intermediate_size"], tc["shared_expert_intermediate_size"]
        out[p + "gate.weight"] = _bf16(normal((E, D), 2.0 / math.sqrt(D)))
        for e in range(E):
            for name, (n, k) in (("gate_proj", (I, D)), ("up_proj", (I, D)), ("down_proj", (D, I))):
                q, s = _fp8_block128(normal((n, k), 1.0 / math.sqrt(k)), rng)
                out[f"{p}experts.{e}.{name}.weight"] = q
                out[f"{p}experts.{e}.{name}.weight_scale_inv"] = s
        out[p + "shared_expert.gate_proj.weight"] = proj(Is, D)
        out[p + "shared_expert.up_proj.weight"] = proj(Is, D)
        out[p + "shared_expert.down_proj.weight"] = proj(D, Is)
        out[p + "shared_expert_gate.weight"] = proj(1, D)

    def layer(root, li, ltype):
        p = f"{root}layers.{li}."
        hcs(p + "attn_hyper_connection.")
        hcs(p + "mlp_hyper_connection.")
        (attn if ltype == "full_attention" else gdn)(p + ("self_attn." if ltype == "full_attention" else "linear_attn."))
        moe(p + "mlp.")

    out[LM + "embed_tokens.weight"] = _bf16(normal((V, D), 1.0))
    out["lm_head.weight"] = proj(V, D)
    hcs(LM + "hyper_connection_mixer.", inject=False)
    for li, lt in enumerate(tc["layer_types"]):
        layer(LM, li, lt)

    # --- PLE on layer ple_layer_ids[0] - 1 ---------------------------------------------------------------
    geom = ple_pack.PleGeometry.from_text_config(tc)
    lp = geom.layer_prefix() + "ple."
    finite = np.array([c for c in range(256) if (c & 0x7F) != 0x7F], dtype=np.uint8)  # 254 finite codes
    table = rng.choice(finite, size=(geom.padded_rows, geom.head_dim))
    table.ravel()[: finite.size] = finite  # every finite code appears at least once
    for i in range(geom.split_ngram_parts):
        rows = table[i * geom.shard_rows:(i + 1) * geom.shard_rows]
        out[f"{lp}ple_embedding.ngram_embedding.shard_{i}.weight"] = RawTensor("F8_E4M3", rows.shape, rows)
    out[lp + "ple_embedding.ngram_embedding.weight_scale"] = RawTensor(
        "BF16", (1,), np.array([ple_pack.PLE_WEIGHT_SCALE_BF16_BITS], dtype=np.uint16))
    out[lp + "ple_embedding.layer_multipliers"] = RawTensor("I64", (geom.ngram_size,), np.array(geom.multipliers, dtype=np.int64))
    out[lp + "ple_embedding.ngram_heads_offsets"] = RawTensor("I64", (geom.num_heads,), np.array(geom.offsets, dtype=np.int64))
    out[lp + "ple_embedding.ngram_heads_vocab_sizes"] = RawTensor("I64", (geom.num_heads,), np.array(geom.primes, dtype=np.int64))
    P, Kc = tc["ple_embed_dim"], tc["ple_conv_kernel_size"]
    out[lp + "key_proj.weight"] = proj(HD, P)
    out[lp + "value_proj.weight"] = proj(D, P)
    out[lp + "norm_key.weight"] = norm1pw(HD)
    out[lp + "norm_query.weight"] = norm1pw(HD)
    out[lp + "norm_conv.weight"] = norm1pw(HD)
    out[lp + "conv1d.weight"] = _bf16(normal((HD, 1, Kc), 0.3))

    # --- MTP -------------------------------------------------------------------------------------------
    if tc.get("mtp_num_hidden_layers", 0):
        out["mtp.fc_embedding.weight"] = proj(D, D)
        out["mtp.fc_hidden.weight"] = proj(D, D)
        out["mtp.pre_fc_norm_embedding.weight"] = norm1pw(D)
        out["mtp.pre_fc_norm_hidden.weight"] = norm1pw(HD)
        hcs("mtp.hyper_connection_mixer.", inject=False)
        for li, lt in enumerate(tc["mtp"]["layer_types"][: tc["mtp_num_hidden_layers"]]):
            layer("mtp.", li, lt)

    # --- dummy vision tower (must be skipped by the packer) -------------------------------------------------
    vis = [("model.visual.patch_embed.proj.weight", (16, 3, 2, 4, 4)), ("model.visual.pos_embed.weight", (8, 16)),
           ("model.visual.blocks.0.attn.qkv.weight", (48, 16))]
    for name, shp in vis[:n_visual]:
        out[name] = _bf16(normal(shp, 0.1))
    return out


# ---------------------------------------------------------------------------
# safetensors writing (NumPy-only; handles F8_E4M3 / BF16 raw storage)
# ---------------------------------------------------------------------------
def write_safetensors(path: Path, tensors: dict[str, RawTensor], metadata: dict[str, str] | None = None) -> int:
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = metadata
    off = 0
    blobs = []
    for name in sorted(tensors):
        b = tensors[name].tobytes()
        header[name] = {"dtype": tensors[name].dtype, "shape": list(tensors[name].shape), "data_offsets": [off, off + len(b)]}
        blobs.append(b)
        off += len(b)
    hraw = json.dumps(header, separators=(",", ":")).encode()
    hraw += b" " * ((8 - len(hraw) % 8) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hraw)))
        f.write(hraw)
        for b in blobs:
            f.write(b)
    return off


def _file_of(name: str) -> int:
    """Deterministic 2-file split: layers 0-1, visual and PLE shards 0..1 in file 1; everything else in file 2."""
    m = ple_pack.PLE_SHARD_RE.match(name)
    if m:
        return 1 if int(m.group("idx")) < 2 else 2
    if name.startswith("model.visual.") or name.startswith(LM + "layers.0.") or name.startswith(LM + "layers.1."):
        return 1
    return 2


def write_checkpoint(out_dir: Path, config: dict[str, Any], tensors: dict[str, RawTensor]) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
    files = {1: "model-00001-of-00002.safetensors", 2: "model-00002-of-00002.safetensors"}
    weight_map: dict[str, str] = {}
    total = 0
    for k, fname in files.items():
        part = {n: t for n, t in tensors.items() if _file_of(n) == k}
        total += write_safetensors(out_dir / fname, part, {"format": "pt"})
        weight_map.update({n: fname for n in part})
    idx = {"metadata": {"total_size": total}, "weight_map": dict(sorted(weight_map.items()))}
    (out_dir / "model.safetensors.index.json").write_text(json.dumps(idx, indent=2) + "\n")
    return {"config": out_dir / "config.json", **{f"shard{k}": out_dir / v for k, v in files.items()},
            "index": out_dir / "model.safetensors.index.json"}


# ---------------------------------------------------------------------------
# Prompts + goldens
# ---------------------------------------------------------------------------
def make_prompts(config: dict[str, Any], seed: int, seq_len: int) -> list[dict[str, Any]]:
    """Main prompt (seq_len, EOS mid-sequence + a repeated n-gram) + a short dense-only prompt."""
    tc = config["text_config"]
    rng = np.random.Generator(np.random.PCG64(seed + 7))
    eos = int(tc["eos_token_id"])
    ids = rng.integers(0, eos, size=seq_len).tolist()
    if seq_len >= 24:
        ids[seq_len // 2] = eos            # PLE EOS segmentation inside the sequence
        ids[5:8] = ids[1:4]                # repeated trigram -> identical PLE rows
    short = rng.integers(0, eos, size=min(12, seq_len)).tolist()
    return [{"name": "tiny_main", "ids": ids}, {"name": "tiny_short", "ids": short}]


def _np(x) -> np.ndarray:
    import torch

    if x.dtype == torch.bool:
        return x.to(torch.uint8).numpy()
    if x.dtype in (torch.int64, torch.int32):
        return x.to(torch.int64).numpy()
    return x.detach().numpy()


def write_goldens(out_dir: Path, config: dict[str, Any], prompts: list[dict[str, Any]]) -> dict[str, Path]:
    from tools.eval import qwen4_reference as qr

    gdir = out_dir / "golden"
    gdir.mkdir(parents=True, exist_ok=True)
    w = qr.SafetensorsWeights(out_dir)
    paths: dict[str, Path] = {}
    has_mtp = bool(config["text_config"].get("mtp_num_hidden_layers"))
    for mode in ("bf16", "fp64"):
        ref = qr.Qwen4Reference(w, mode=mode)
        logits, mtp_logits = [], []
        for i, pr in enumerate(prompts):
            res = ref.forward(pr["ids"], collect=(i == 0))
            logits.append(res.logits)
            if i == 0:
                dumps = {k: _np(v) for k, v in res.dumps.items()}
                dumps["logits"] = _np(res.logits)
                dumps["ids"] = np.asarray(pr["ids"], dtype=np.int64)
                if has_mtp:
                    m = ref.mtp_forward(res.streams, pr["ids"], collect=True)
                    dumps.update({"mtp." + k if not k.startswith("mtp.") else k: _np(v) for k, v in m.dumps.items()})
                    dumps["mtp.logits"] = _np(m.logits)
                p = gdir / f"tiny-dumps-{mode}.safetensors"
                qr.save_safetensors(p, dumps, {"mode": mode, "prompt": pr["name"]})
                paths[f"dumps_{mode}"] = p
            if has_mtp:
                mtp_logits.append(ref.mtp_forward(res.streams, pr["ids"]).logits)
        p = qr.write_golden(gdir / f"tiny-{mode}-top20.safetensors", prompts, logits,
                            {"generator": "tools/eval/qwen4_tiny.py", "mode": mode})
        paths[f"top20_{mode}"] = p
        if has_mtp:
            # MTP row r consumes trunk X[r] + id[r+1] (MTP position r+1) and predicts id[r+2]; `ids` = ids[1:].
            p = qr.write_golden(gdir / f"tiny-mtp-{mode}-top20.safetensors",
                                [{"name": pr["name"] + "_mtp", "ids": pr["ids"][1:]} for pr in prompts],
                                mtp_logits, {"generator": "tools/eval/qwen4_tiny.py", "mode": mode, "head": "mtp",
                                             "row_semantics": "row r: trunk X[r] + id[r+1] -> logits for id[r+2]"})
            paths[f"mtp_top20_{mode}"] = p
    return paths


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


@dataclass
class TinyFixture:
    out_dir: Path
    config: dict[str, Any]
    prompts: list[dict[str, Any]]
    paths: dict[str, Path] = field(default_factory=dict)


def write_tiny_fixture(out_dir: str | Path, *, seed: int = 0, seq_len: int = 48, golden: bool = True,
                       **config_kw: Any) -> TinyFixture:
    out_dir = Path(out_dir)
    config = make_tiny_config(**config_kw)
    tensors = make_tiny_tensors(config, seed)
    paths = write_checkpoint(out_dir, config, tensors)
    prompts = make_prompts(config, seed, seq_len)
    gdir = out_dir / "golden"
    gdir.mkdir(parents=True, exist_ok=True)
    (gdir / "prompts.json").write_text(json.dumps(prompts) + "\n")
    paths["prompts"] = gdir / "prompts.json"
    if golden:
        paths.update(write_goldens(out_dir, config, prompts))
    manifest = {"seed": seed, "seq_len": seq_len, "config_kw": config_kw,
                "files": {k: {"path": str(v.relative_to(out_dir)), "sha256": _sha256(v)} for k, v in sorted(paths.items())}}
    (gdir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str) + "\n")
    paths["manifest"] = gdir / "manifest.json"
    return TinyFixture(out_dir, config, prompts, paths)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Deterministic tiny Qwen4 HF fixture + reference goldens")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seq-len", type=int, default=48)
    ap.add_argument("--qsa-budget", type=int, default=8)
    ap.add_argument("--qsa-ratio", type=int, default=4)
    ap.add_argument("--num-layers", type=int, default=4)
    ap.add_argument("--mtp", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--golden", action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args(argv)
    fx = write_tiny_fixture(args.out, seed=args.seed, seq_len=args.seq_len, golden=args.golden,
                            qsa_budget=args.qsa_budget, qsa_ratio=args.qsa_ratio, num_layers=args.num_layers, mtp=args.mtp)
    for k, v in sorted(fx.paths.items()):
        print(f"{k:16s} {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
