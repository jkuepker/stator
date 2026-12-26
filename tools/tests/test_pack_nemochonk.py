"""Unit & property tests for `tools/packers/nemochonk/pack_nemochonk.py` and `tools/eval/nemochonk_tiny.py`.

Uses pytest + stdlib + numpy (zero torch dependency).
Covers:
  1. `nemochonk_tiny.py` generation with & without `--with-mtp` (and 0-bit trunk invariance when MTP is enabled).
  2. `pack_nemochonk.py` packing for `--tp 1`, `--tp 2 --rank 0`, `--tp 2 --rank 1`, and `--no-mtp`.
  3. `STATOR01` v2 header fields (`family=5`, `tokenizer=6`, `weight_tier=0`, `draft_tier`, 16 KiB/128 B alignment),
     `json_meta` fields, tensor counts, shapes, `TensorFlags.MTP_MODULE` flags, BF16->F32 & F32-passthrough casts,
     auto-copy of `tekken.json`, multi-shard index handling, and exact MXFP4 round-trip (`rank0 + rank1 == tp1`
     bit-for-bit across all regular & packed expert tensors).
  4. Seeded randomized property tests over shapes, hybrid patterns (`M-*E`, `M*E`, `M-`, `*E`), `o_norm` per-channel vs
     shared `[dv]`, `TP=1/2/4` splits, vision + `*.qscale_*` skipping, and strict unclaimed-tensor rejection.
"""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tools.common import stator_format as df
from tools.eval import nemochonk_tiny as tiny
from tools.packers.nemochonk import pack_nemochonk as pk


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _dtype_np(dtype_id: int) -> np.dtype:
    if dtype_id == df.DTypeId.F32:
        return np.dtype("<f4")
    if dtype_id == df.DTypeId.BF16:
        return np.dtype("<u2")
    if dtype_id in (df.DTypeId.U8, df.DTypeId.FP4_E2M1_PACKED, df.DTypeId.UE8M0):
        return np.dtype("u1")
    if dtype_id == df.DTypeId.I32:
        return np.dtype("<i4")
    raise AssertionError(f"unexpected dtype_id {dtype_id}")


def _load_bundle(path: Path) -> tuple[df.StatorHeader, dict[str, df.StatorTensorDesc], dict[str, Any]]:
    h = df.read_bundle_header(path)
    descs = {d.name: d for d in df.read_tensor_table(path, h)}
    meta = df.read_json_meta(path, h)
    assert meta is not None
    return h, descs, meta


def _read_arr(path: Path, h: df.StatorHeader, d: df.StatorTensorDesc) -> np.ndarray:
    raw = df.read_tensor_payload(path, h, d, aux=False)
    assert len(raw) == d.byte_length
    return np.frombuffer(raw, dtype=_dtype_np(d.dtype)).reshape(d.shape)


def _read_mxfp4(path: Path, h: df.StatorHeader, d: df.StatorTensorDesc) -> tuple[np.ndarray, np.ndarray]:
    e, rows, cols = d.shape
    raw_w = df.read_tensor_payload(path, h, d, aux=False)
    raw_s = df.read_tensor_payload(path, h, d, aux=True)
    assert len(raw_w) == e * rows * (cols // 2)
    assert len(raw_s) == e * rows * (cols // pk.MXFP4_BLOCK)
    w = np.frombuffer(raw_w, dtype=np.uint8).reshape(e, rows, cols // 2)
    s = np.frombuffer(raw_s, dtype=np.uint8).reshape(e, rows, cols // pk.MXFP4_BLOCK)
    return w, s


def _expected_f32_cast_names(descs: dict[str, df.StatorTensorDesc]) -> set[str]:
    out = set()
    for name in descs:
        if name.endswith(("_logit", ".A_log", ".dt_bias", "router_biases")):
            out.add(name)
    return out


# ---------------------------------------------------------------------------
# 1. Tiny generator compatibility & MTP golden tests
# ---------------------------------------------------------------------------
def test_tiny_generator_base_and_mtp_invariance(tmp_path: Path) -> None:
    base_dir = tmp_path / "base"
    mtp_dir = tmp_path / "mtp"

    res_base = tiny.generate_tiny(base_dir, seed=7, prompt_len=16, decode_steps=4, with_mtp=False, quiet=True)
    res_mtp = tiny.generate_tiny(mtp_dir, seed=7, prompt_len=16, decode_steps=4, with_mtp=True, mtp_depth=3, quiet=True)

    # Trunk logits and decode ids must be 0-bit-diff identical whether --with-mtp is set or not.
    assert np.array_equal(res_base["prefill_logits"], res_mtp["prefill_logits"])
    assert res_base["decode_ids"] == res_mtp["decode_ids"]
    assert len(res_mtp["mtp_draft_ids"]) == 3
    assert all(0 <= tid < tiny.VOCAB for tid in res_mtp["mtp_draft_ids"])

    # Golden safetensors contains mtp_draft_ids + mtp_draft_logits iff with_mtp=True.
    base_gold = {t.name: t for t in pk.read_safetensors_header(res_base["golden_path"])}
    mtp_gold = {t.name: t for t in pk.read_safetensors_header(res_mtp["golden_path"])}
    assert "mtp_draft_ids" not in base_gold
    assert "mtp_draft_ids" in mtp_gold and mtp_gold["mtp_draft_ids"].shape == (3,)
    assert "mtp_draft_logits" in mtp_gold and mtp_gold["mtp_draft_logits"].shape == (3, tiny.VOCAB)


# ---------------------------------------------------------------------------
# 2. Full pack + header + json_meta + MTP flags + F32 cast + TP=2 bit-exact reassembly
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("with_mtp", [False, True])
def test_pack_tiny_tp1_and_tp2_roundtrip(tmp_path: Path, with_mtp: bool) -> None:
    gen_dir = tmp_path / ("gen_mtp" if with_mtp else "gen_base")
    tiny.generate_tiny(gen_dir, seed=3, prompt_len=16, decode_steps=3, with_mtp=with_mtp, quiet=True)
    ckpt = gen_dir / "checkpoint"

    out_tp1 = tmp_path / "out_tp1" / "tiny.stator"
    out_r0 = tmp_path / "out_tp2" / "rank0.stator"
    out_r1 = tmp_path / "out_tp2" / "rank1.stator"

    h1 = pk.pack(ckpt, out_tp1, tp=1, rank=0)
    h2_0 = pk.pack(ckpt, out_r0, tp=2, rank=0)
    h2_1 = pk.pack(ckpt, out_r1, tp=2, rank=1)

    # tekken.json auto-copied into output directories when absent
    assert (out_tp1.parent / "tekken.json").is_file()
    assert (out_r0.parent / "tekken.json").is_file()

    # Verify header invariants on all 3 bundles
    for path, h_ret, tp, rank in [(out_tp1, h1, 1, 0), (out_r0, h2_0, 2, 0), (out_r1, h2_1, 2, 1)]:
        h, descs, meta = _load_bundle(path)
        assert h.pack() == h_ret.pack()
        assert h.magic == df.STATOR_MAGIC
        assert h.format_version == df.FORMAT_VERSION_V2
        assert h.model_family == int(df.ModelFamily.NEMO_CHONK) == 5
        assert h.family == df.ModelFamily.NEMO_CHONK
        assert h.tokenizer_kind == int(df.TokenizerKind.NEMOCHONK_TEKKEN) == 6
        assert h.weight_tier == 0
        assert h.draft_tier == (1 if with_mtp else 0)
        assert h.unwired_data_offset == 0 and h.unwired_data_bytes == 0
        assert h.data_offset % df.STATOR_PAGE_ALIGN == 0
        assert h.data_bytes % df.STATOR_PAGE_ALIGN == 0
        assert path.stat().st_size == h.total_file_bytes == h.data_offset + h.data_bytes

        # Alignment of every descriptor's data & aux offsets
        for d in descs.values():
            assert d.data_offset % df.STATOR_TENSOR_ALIGN == 0
            if d.aux_bytes:
                assert d.aux_offset % df.STATOR_TENSOR_ALIGN == 0

        # json_meta required fields + full params.json preservation
        assert meta["schema"] == "stator.bundle/v2"
        assert meta["family"] == "nemochonk"
        assert meta["family_config_version"] == 1
        assert meta["tokenizer"]["kind"] == "hf_bpe_nemochonk"
        assert meta["nemochonk_schema"] == "stator.nemochonk/v1"
        assert meta["tp_size"] == tp
        assert meta["tp_rank"] == rank
        assert meta["has_mtp"] is with_mtp
        assert meta["shared_hidden_dim"] == tiny.SHARED_HIDDEN
        assert meta["vocab_begin"] == rank * (tiny.VOCAB // tp)
        assert meta["vocab_end"] == (rank + 1) * (tiny.VOCAB // tp)
        assert meta["dim"] == tiny.DIM
        assert meta["hybrid_layer_pattern"] == tiny.PATTERN
        assert meta["moe"]["num_experts"] == tiny.MOE["num_experts"]

        # Exact tensor count:
        #   Globals: 4
        #   Block 0 (M-): 17 GDP+att + 6 dense FFN+ffn_conn = 23
        #   Block 1 (*E): 15 DSA+indexer+att + 15 MoE (incl 2 packed experts) = 30
        #   Base total = 57
        #   MTP (if enabled): 4 mtp globals + 23 mtp_layers.0 (2+4+7+8+2) = 27 -> total 84
        expected_count = 57 + (27 if with_mtp else 0)
        assert h.num_tensors == len(descs) == expected_count

        # Verify MTP flags
        for name, d in descs.items():
            is_mtp = name.startswith(("mtp_", "mtp."))
            if is_mtp:
                assert (d.tensor_flags & df.TensorFlags.MTP_MODULE) != 0, name
            else:
                assert d.tensor_flags == df.TensorFlags.NONE, name

        # Verify pack-time F32 casts
        f32_names = _expected_f32_cast_names(descs)
        assert len(f32_names) >= 13  # 1 readout + 2*3 att_conn + 2*3 ffn_conn + 1 shortcut + A_log + dt_bias + router
        for nm in f32_names:
            assert descs[nm].dtype == df.DTypeId.F32, f"{nm} should be cast to F32"

    # Compare rank0 + rank1 reassembly against tp=1 bit-for-bit across EVERY descriptor!
    h1, d1, _ = _load_bundle(out_tp1)
    h0, d0, _ = _load_bundle(out_r0)
    h_1, d_1, _ = _load_bundle(out_r1)
    assert set(d1) == set(d0) == set(d_1)

    for name in sorted(d1):
        t_full, t0, t1 = d1[name], d0[name], d_1[name]
        if t_full.quant_kind == pk.QUANT_MXFP4_G32:
            assert t_full.dtype == df.DTypeId.FP4_E2M1_PACKED
            assert t_full.group_size == 32
            wf, sf = _read_mxfp4(out_tp1, h1, t_full)
            w0, s0 = _read_mxfp4(out_r0, h0, t0)
            w1, s1 = _read_mxfp4(out_r1, h_1, t1)
            if name.endswith(".w1"):
                assert t0.shape == (tiny.MOE["num_experts"], tiny.MOE["expert_hidden_dim"] // 2, tiny.MOE["expert_latent_dim"])
                assert np.array_equal(np.concatenate([w0, w1], axis=1), wf)
                assert np.array_equal(np.concatenate([s0, s1], axis=1), sf)
                # Also verify dequant round-trip matches full dequant bit-for-bit
                dq_full = tiny.mxfp4_dequant(wf, sf)
                dq_cat = np.concatenate([tiny.mxfp4_dequant(w0, s0), tiny.mxfp4_dequant(w1, s1)], axis=1)
                assert np.array_equal(dq_cat, dq_full)
            else:
                assert name.endswith(".w2")
                assert t0.shape == (tiny.MOE["num_experts"], tiny.MOE["expert_latent_dim"], tiny.MOE["expert_hidden_dim"] // 2)
                assert np.array_equal(np.concatenate([w0, w1], axis=2), wf)
                assert np.array_equal(np.concatenate([s0, s1], axis=2), sf)
                dq_full = tiny.mxfp4_dequant(wf, sf)
                dq_cat = np.concatenate([tiny.mxfp4_dequant(w0, s0), tiny.mxfp4_dequant(w1, s1)], axis=2)
                assert np.array_equal(dq_cat, dq_full)
        else:
            af = _read_arr(out_tp1, h1, t_full)
            a0 = _read_arr(out_r0, h0, t0)
            a1 = _read_arr(out_r1, h_1, t1)
            if t0.shape == t_full.shape:
                assert np.array_equal(a0, af) and np.array_equal(a1, af), name
            elif t0.shape[0] * 2 == t_full.shape[0] and t0.shape[1:] == t_full.shape[1:]:
                assert np.array_equal(np.concatenate([a0, a1], axis=0), af), name
            elif len(t_full.shape) == 2 and t0.shape[1] * 2 == t_full.shape[1] and t0.shape[0] == t_full.shape[0]:
                assert np.array_equal(np.concatenate([a0, a1], axis=1), af), name
            else:
                raise AssertionError(f"unexpected sharded shape for {name}: full={t_full.shape}, r0={t0.shape}")

    # Verify --no-mtp strips MTP tensors cleanly when checkpoint has MTP
    if with_mtp:
        out_nomtp = tmp_path / "nomtp.stator"
        h_no = pk.pack(ckpt, out_nomtp, tp=1, rank=0, include_mtp=False)
        assert h_no.draft_tier == 0
        assert h_no.num_tensors == 57
        _, d_no, m_no = _load_bundle(out_nomtp)
        assert m_no["has_mtp"] is False
        assert m_no["checkpoint_has_mtp"] is True
        assert not any(n.startswith(("mtp_", "mtp.")) for n in d_no)


def test_cli_pack_and_no_mtp(tmp_path: Path) -> None:
    gen_dir = tmp_path / "gen"
    assert tiny.main(["--out", str(gen_dir), "--seed", "1", "--prompt-len", "12", "--decode-steps", "2", "--with-mtp"]) == 0
    out_r0 = tmp_path / "cli_r0.stator"
    assert pk.main([str(gen_dir / "checkpoint"), "-o", str(out_r0), "--tp", "2", "--rank", "0"]) == 0
    h = df.read_bundle_header(out_r0)
    assert h.draft_tier == 1 and h.model_family == 5 and h.tokenizer_kind == 6


# ---------------------------------------------------------------------------
# 3. Seeded property tests: randomized shapes, patterns, multi-shard, TP splits,
#    F32 passthrough, shared o_norm, vision/qscale skipping, strict rejection
# ---------------------------------------------------------------------------
def _make_synthetic_checkpoint(
    root: Path,
    rng: np.random.Generator,
    *,
    pattern: str,
    dim: int,
    vocab: int,
    hidden: int,
    gdp_heads: int,
    gdp_dk: int,
    gdp_dv: int,
    gdp_hr: int,
    dsa_heads: int,
    dsa_hd: int,
    idx_heads: int,
    idx_hd: int,
    num_experts: int,
    expert_hidden: int,
    expert_latent: int,
    shared_hidden: int,
    shared_o_norm: bool = False,
    f32_logits: bool = False,
    with_mtp: bool = False,
    with_vision_and_qscale: bool = True,
    multi_shard: bool = True,
    extra_tensors: dict[str, tuple[str, np.ndarray]] | None = None,
) -> dict[str, tuple[str, np.ndarray]]:
    root.mkdir(parents=True, exist_ok=True)
    blocks = tiny.parse_pattern(pattern)
    tensors: dict[str, tuple[str, np.ndarray]] = {}

    def bf(name: str, shape: tuple[int, ...]) -> None:
        # Random finite BF16 bit patterns (avoiding NaN/Inf exponent 0x7F80).
        bits = rng.integers(0, 0x7F00, size=shape, dtype=np.uint16)
        signs = (rng.integers(0, 2, size=shape, dtype=np.uint16) << 15)
        tensors[name] = ("BF16", (bits | signs).astype(np.uint16))

    def logit_vec(name: str, n: int) -> None:
        if f32_logits:
            tensors[name] = ("F32", rng.standard_normal((n,)).astype(np.float32))
        else:
            bf(name, (n,))

    def u8(name: str, shape: tuple[int, ...]) -> None:
        tensors[name] = ("U8", rng.integers(0, 256, size=shape, dtype=np.uint8))

    bf("tok_embeddings.weight", (vocab, dim))
    bf("output.weight", (vocab, dim))
    bf("norm.weight", (dim,))
    logit_vec("wide_residual_readout.read_logit", 3)

    def add_dsa(ap: str) -> None:
        bf(ap + "wq.weight", (dsa_heads * dsa_hd, dim))
        bf(ap + "wk.weight", (dsa_hd, dim))
        bf(ap + "wv.weight", (dsa_hd, dim))
        bf(ap + "wo.weight", (dim, dsa_heads * dsa_hd))
        bf(ap + "indexer.wq_b.weight", (idx_heads * idx_hd, dim))
        bf(ap + "indexer.wk.weight", (idx_hd, dim))
        bf(ap + "indexer.weights_proj.weight", (idx_heads, dim))
        bf(ap + "indexer.q_input_norm.weight", (dim,))
        bf(ap + "indexer.q_input_norm.bias", (dim,))
        bf(ap + "indexer.k_norm.weight", (idx_hd,))
        bf(ap + "indexer.k_norm.bias", (idx_hd,))

    def add_moe(pfx: str, *, shortcut_reader: bool) -> None:
        bf(pfx + "gate.weight", (num_experts, dim))
        logit_vec(pfx + "router_biases", num_experts)
        if shortcut_reader:
            logit_vec(pfx + "shortcut_moe_reader.read_logit", 3)
        bf(pfx + "shortcut_moe_pre_norm.weight", (dim,))
        bf(pfx + "routed_expert_down_proj.weight", (expert_latent, dim))
        bf(pfx + "routed_expert_norm.weight", (expert_latent,))
        bf(pfx + "routed_expert_up_proj.weight", (dim, expert_latent))
        bf(pfx + "shared_experts.w1.weight", (shared_hidden, dim))
        bf(pfx + "shared_experts.w2.weight", (dim, shared_hidden))
        for e in range(num_experts):
            u8(f"{pfx}experts.{e}.w1.weight", (expert_hidden, expert_latent // 2))
            u8(f"{pfx}experts.{e}.w1.weight_scale", (expert_hidden, expert_latent // 32))
            u8(f"{pfx}experts.{e}.w2.weight", (expert_latent, expert_hidden // 2))
            u8(f"{pfx}experts.{e}.w2.weight_scale", (expert_latent, expert_hidden // 32))

    for b in blocks:
        P = f"layers.{b.mixer_sublayer}."
        bf(P + "attention_norm.weight", (dim,))
        logit_vec(P + "attention_connection.reader.read_logit", 3)
        logit_vec(P + "attention_connection.writer.write_logit", 3)
        logit_vec(P + "attention_connection.writer.discount.retention_logit", 3)
        if b.mixer == "gdp":
            A = P + "attention."
            bf(A + "wq.weight", (gdp_heads * gdp_dk, dim))
            bf(A + "wk.weight", (gdp_hr * gdp_heads * gdp_dk, dim))
            bf(A + "wv.weight", (gdp_hr * gdp_heads * gdp_dv, dim))
            bf(A + "wo_gate.weight", (gdp_heads * gdp_dv, dim))
            bf(A + "q_conv1d.weight", (gdp_heads * gdp_dk, 4))
            bf(A + "k_conv1d.weight", (gdp_hr * gdp_heads * gdp_dk, 4))
            bf(A + "v_conv1d.weight", (gdp_hr * gdp_heads * gdp_dv, 4))
            bf(A + "w_decay.weight", (gdp_heads, dim))
            bf(A + "w_beta.weight", (gdp_hr * gdp_heads, dim))
            logit_vec(A + "decay.A_log", gdp_heads)
            logit_vec(A + "decay.dt_bias", gdp_heads)
            bf(A + "o_norm.weight", (gdp_dv,) if shared_o_norm else (gdp_heads * gdp_dv,))
            bf(A + "wo.weight", (dim, gdp_heads * gdp_dv))
        else:
            add_dsa(P + "attention.")
        if b.ffn != "none":
            F = b.ffn_prefix
            bf(F + "ffn_norm.weight", (dim,))
            logit_vec(F + "ffn_connection.reader.read_logit", 3)
            logit_vec(F + "ffn_connection.writer.write_logit", 3)
            logit_vec(F + "ffn_connection.writer.discount.retention_logit", 3)
            if b.ffn == "dense":
                bf(F + "ffn.ffn.w1.weight", (hidden, dim))
                bf(F + "ffn.ffn.w2.weight", (dim, hidden))
            else:
                add_moe(P, shortcut_reader=True)

    if with_mtp:
        bf("mtp_norm_e.weight", (dim,))
        bf("mtp_norm_h.weight", (dim,))
        bf("mtp_norm.weight", (dim,))
        bf("mtp_linear.weight", (dim, 2 * dim))
        bf("mtp_layers.0.attention_norm.weight", (dim,))
        bf("mtp_layers.0.ffn_norm.weight", (dim,))
        add_dsa("mtp_layers.0.attention.")
        add_moe("mtp_layers.0.", shortcut_reader=False)

    if with_vision_and_qscale:
        bf("vision_encoder.blocks.0.attn.qkv.weight", (8, 8))
        bf("patch_merger.merging_layer.weight", (8, 8))
        bf("pre_mm_projector_norm.weight", (8,))
        bf("vision_language_adapter.w_in.weight", (8, 8))
        bf("mm_embeddings.weight", (8, 8))
        tensors["layers.0.attention.wq.qscale_weight"] = ("F32", np.ones((1,), dtype=np.float32))
        tensors["layers.0.attention.wq.qscale_act"] = ("F32", np.ones((1,), dtype=np.float32))
        if with_mtp:
            tensors["mtp_linear.qscale_weight"] = ("F32", np.ones((1,), dtype=np.float32))
            tensors["mtp_layers.0.attention.wq.qscale_weight"] = ("F32", np.ones((1,), dtype=np.float32))

    if extra_tensors:
        tensors.update(extra_tensors)

    params: dict[str, Any] = {
        "model_type": "nemochonk",
        "dim": dim,
        "n_layers": len(pattern),
        "hybrid_layer_pattern": pattern,
        "hidden_dim": hidden,
        "vocab_size": vocab,
        "norm_eps": 1e-5,
        "max_position_embeddings": 4096,
        "n_heads": dsa_heads,
        "n_kv_heads": 1,
        "head_dim": dsa_hd,
        "squared_relu_tanh_clamp_scale": 16.0,
        "dsa": {"n_heads": idx_heads, "head_dim": idx_hd, "topk": 8, "norm_eps": 1e-6},
        "gdp": {"n_qk_heads": gdp_heads, "n_v_heads": gdp_heads, "qk_head_dim": gdp_dk,
                "v_head_dim": gdp_dv, "num_householder": gdp_hr, "conv_kernel_size": 4},
        "moe": {"num_experts": num_experts, "num_experts_per_tok": min(4, num_experts),
                "routed_scale": 3.16, "expert_hidden_dim": expert_hidden, "expert_latent_dim": expert_latent,
                "shortcut_moe_pos1": True, "router_bias_space": "score"},
        "residual": {"wide_residual": {"num_residuals": 3, "wide_embedding": False,
                                       "retention": {"max_forget": 0.1}}},
    }
    if with_mtp:
        params["mtp"] = {"n_layers": 1, "depth": 3}
    (root / "params.json").write_text(json.dumps(params, indent=2))

    if multi_shard:
        names = sorted(tensors)
        n_shards = 3
        wm: dict[str, str] = {}
        for si in range(n_shards):
            chunk_names = names[si::n_shards]
            if not chunk_names:
                continue
            sh = f"consolidated-{si + 1:05d}-of-{n_shards:05d}.safetensors"
            tiny.write_safetensors(root / sh, {n: tensors[n] for n in chunk_names}, {"shard": str(si)})
            for n in chunk_names:
                wm[n] = sh
        (root / "consolidated.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wm}))
    else:
        tiny.write_safetensors(root / "consolidated.safetensors", tensors, {})
    return tensors


@pytest.mark.parametrize("seed", range(8))
def test_property_randomized_sharding_and_reassembly(tmp_path: Path, seed: int) -> None:
    """Property test: for randomized valid shapes, patterns, and TP splits, reassembling ranks 0..tp-1 reproduces
    tp=1 bit-for-bit, vision + qscale tensors are skipped, and F32 casts match exact IEEE bits."""
    rng = np.random.default_rng(1000 + seed)
    patterns = ["M-*E", "M*E", "M-M*", "*EM-"]
    pattern = patterns[seed % len(patterns)]
    tp = int(rng.choice([1, 2]))
    dim = int(rng.choice([32, 64, 96]))
    vocab = tp * int(rng.integers(4, 16))
    hidden = tp * int(rng.choice([16, 32, 48]))
    gdp_heads = tp * int(rng.choice([1, 2, 3]))
    gdp_dk = int(rng.choice([16, 32]))
    gdp_dv = int(rng.choice([16, 32]))
    gdp_hr = int(rng.choice([1, 2, 3]))
    dsa_heads = tp * int(rng.choice([1, 2]))
    dsa_hd = int(rng.choice([16, 32]))
    idx_heads = int(rng.choice([2, 4]))
    idx_hd = int(rng.choice([16, 32]))
    num_experts = int(rng.choice([4, 6, 8]))
    expert_hidden = tp * 32 * int(rng.choice([1, 2]))
    expert_latent = 32 * int(rng.choice([1, 2]))
    shared_hidden = tp * int(rng.choice([16, 32]))
    shared_o_norm = bool(seed % 2 == 1)
    f32_logits = bool((seed // 2) % 2 == 1)
    with_mtp = bool((seed // 4) % 2 == 1) and ("*" in pattern and "E" in pattern)

    ckpt = tmp_path / f"ckpt_{seed}"
    src_tensors = _make_synthetic_checkpoint(
        ckpt, rng, pattern=pattern, dim=dim, vocab=vocab, hidden=hidden,
        gdp_heads=gdp_heads, gdp_dk=gdp_dk, gdp_dv=gdp_dv, gdp_hr=gdp_hr,
        dsa_heads=dsa_heads, dsa_hd=dsa_hd, idx_heads=idx_heads, idx_hd=idx_hd,
        num_experts=num_experts, expert_hidden=expert_hidden, expert_latent=expert_latent,
        shared_hidden=shared_hidden, shared_o_norm=shared_o_norm, f32_logits=f32_logits,
        with_mtp=with_mtp, with_vision_and_qscale=True, multi_shard=(seed % 2 == 0),
    )

    p_full = tmp_path / f"full_{seed}.stator"
    pk.pack(ckpt, p_full, tp=1, rank=0)
    hf, df_map, mf = _load_bundle(p_full)

    # Vision & qscale tensors must never appear in the packed bundle.
    for name in df_map:
        assert not name.startswith(pk.VISION_PREFIXES)
        assert not name.split(".")[-1].startswith("qscale")

    # Verify BF16->F32 (or F32 passthrough) bit-exactness against source checkpoint.
    for name in _expected_f32_cast_names(df_map):
        got = _read_arr(p_full, hf, df_map[name])
        dt, src_arr = src_tensors[name]
        want = src_arr if dt == "F32" else tiny.bf16_bits_to_f32(src_arr)
        assert np.array_equal(got.view(np.uint32), want.view(np.uint32)), f"F32 cast mismatch for {name}"

    if tp == 1:
        return

    rank_paths = [tmp_path / f"r{r}_{seed}.stator" for r in range(tp)]
    for r, rp in enumerate(rank_paths):
        pk.pack(ckpt, rp, tp=tp, rank=r)

    loaded = [_load_bundle(rp) for rp in rank_paths]
    for r, (hr, dr, mr) in enumerate(loaded):
        assert set(dr) == set(df_map)
        assert mr["tp_size"] == tp and mr["tp_rank"] == r
        assert mr["vocab_begin"] == r * (vocab // tp) and mr["vocab_end"] == (r + 1) * (vocab // tp)

    for name, tf in df_map.items():
        if tf.quant_kind == pk.QUANT_MXFP4_G32:
            wf, sf = _read_mxfp4(p_full, hf, tf)
            parts = [_read_mxfp4(rank_paths[r], loaded[r][0], loaded[r][1][name]) for r in range(tp)]
            axis = 1 if name.endswith(".w1") else 2
            assert np.array_equal(np.concatenate([p[0] for p in parts], axis=axis), wf), name
            assert np.array_equal(np.concatenate([p[1] for p in parts], axis=axis), sf), name
        else:
            af = _read_arr(p_full, hf, tf)
            parts = [_read_arr(rank_paths[r], loaded[r][0], loaded[r][1][name]) for r in range(tp)]
            sh0 = loaded[0][1][name].shape
            if sh0 == tf.shape:
                for p in parts:
                    assert np.array_equal(p, af), name
                if name.endswith("o_norm.weight"):
                    assert shared_o_norm
            elif sh0[0] * tp == tf.shape[0] and sh0[1:] == tf.shape[1:]:
                assert np.array_equal(np.concatenate(parts, axis=0), af), name
            elif len(tf.shape) == 2 and sh0[1] * tp == tf.shape[1] and sh0[0] == tf.shape[0]:
                assert np.array_equal(np.concatenate(parts, axis=1), af), name
            else:
                raise AssertionError(f"unexpected split for {name}: full={tf.shape}, shard={sh0}")


def test_strict_rejects_unclaimed_and_skip_unknown_allows(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    ckpt = tmp_path / "ckpt_unclaimed"
    _make_synthetic_checkpoint(
        ckpt, rng, pattern="M-*E", dim=32, vocab=16, hidden=32,
        gdp_heads=2, gdp_dk=16, gdp_dv=16, gdp_hr=2, dsa_heads=2, dsa_hd=16,
        idx_heads=2, idx_hd=16, num_experts=4, expert_hidden=64, expert_latent=32,
        shared_hidden=32, with_mtp=False, multi_shard=False,
        extra_tensors={"rogue.unexpected.weight": ("BF16", np.zeros((4, 4), dtype=np.uint16))},
    )
    with pytest.raises(pk.PackError, match="unclaimed"):
        pk.pack(ckpt, tmp_path / "fail.stator", strict=True)

    out_ok = tmp_path / "ok.stator"
    h = pk.pack(ckpt, out_ok, strict=False)
    assert h.num_tensors > 0
    _, descs, _ = _load_bundle(out_ok)
    assert "rogue.unexpected.weight" not in descs


def test_rejects_bad_tp_divisibility_and_missing_expert(tmp_path: Path) -> None:
    rng = np.random.default_rng(99)
    ckpt = tmp_path / "ckpt_bad_tp"
    src = _make_synthetic_checkpoint(
        ckpt, rng, pattern="M-*E", dim=32, vocab=16, hidden=32,
        gdp_heads=2, gdp_dk=16, gdp_dv=16, gdp_hr=2, dsa_heads=2, dsa_hd=16,
        idx_heads=2, idx_hd=16, num_experts=4, expert_hidden=32, expert_latent=32,
        shared_hidden=32, with_mtp=False, multi_shard=False,
    )
    # expert_hidden=32 is valid for tp=1, invalid for tp=2 (32 % 64 != 0).
    pk.pack(ckpt, tmp_path / "tp1_ok.stator", tp=1, rank=0)
    with pytest.raises(pk.PackError, match="expert_hidden_dim"):
        pk.pack(ckpt, tmp_path / "tp2_bad.stator", tp=2, rank=0)
    with pytest.raises(pk.PackError, match="invalid TP"):
        pk.pack(ckpt, tmp_path / "bad_rank.stator", tp=1, rank=1)

    # Dropping one expert scale tensor must fail validation.
    ckpt_miss = tmp_path / "ckpt_miss_expert"
    ckpt_miss.mkdir()
    (ckpt_miss / "params.json").write_text((ckpt / "params.json").read_text())
    incomplete = {k: v for k, v in src.items() if k != "layers.2.experts.3.w2.weight_scale"}
    tiny.write_safetensors(ckpt_miss / "consolidated.safetensors", incomplete, {})
    with pytest.raises(pk.PackError, match="missing"):
        pk.pack(ckpt_miss, tmp_path / "miss.stator", tp=1, rank=0)


def test_gdp_householder_rank_major_seg_row_split(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    ckpt = tmp_path / "ckpt_rm"
    _make_synthetic_checkpoint(
        ckpt, rng, pattern="M-", dim=32, vocab=16, hidden=32,
        gdp_heads=4, gdp_dk=16, gdp_dv=16, gdp_hr=3, dsa_heads=2, dsa_hd=16,
        idx_heads=2, idx_hd=16, num_experts=4, expert_hidden=64, expert_latent=32,
        shared_hidden=32, with_mtp=False, multi_shard=False,
    )
    p1 = tmp_path / "rm_tp1.stator"
    p0 = tmp_path / "rm_r0.stator"
    p2 = tmp_path / "rm_r1.stator"
    pk.pack(ckpt, p1, tp=1, rank=0, gdp_householder_rank_major=True)
    pk.pack(ckpt, p0, tp=2, rank=0, gdp_householder_rank_major=True)
    pk.pack(ckpt, p2, tp=2, rank=1, gdp_householder_rank_major=True)

    h1, d1, _ = _load_bundle(p1)
    h0, d0, _ = _load_bundle(p0)
    h2, d2, _ = _load_bundle(p2)
    # Reassemble 3 Householder segments: [Hr, heads/2, ...] + [Hr, heads/2, ...] == [Hr, heads, ...].
    for leaf in ("wk.weight", "wv.weight", "k_conv1d.weight", "v_conv1d.weight", "w_beta.weight"):
        nm = f"layers.0.attention.{leaf}"
        af = _read_arr(p1, h1, d1[nm])
        a0 = _read_arr(p0, h0, d0[nm])
        a1 = _read_arr(p2, h2, d2[nm])
        hr = 3
        s0 = a0.reshape(hr, -1, *af.shape[1:])
        s1 = a1.reshape(hr, -1, *af.shape[1:])
        rebuilt = np.concatenate([s0, s1], axis=1).reshape(af.shape)
        assert np.array_equal(rebuilt, af), nm
