"""Qwen4 HF-eager BF16-activation reference + golden top-20 dumper + FP32-vs-BF16 self-noise (M2.0).

Source of truth: `docs/plans/2026-12-04-qwen4-math-contracts.md` §0-§8.  **No `modeling_qwen4_moe.py` is shipped
with the checkpoint**, so this reference is derived from the contract alone.  Every `rA(.)` in the contract is a
BF16 round-to-nearest-even point here and nothing else is rounded (the contract states where HF rounds).  Where
the contract describes the stator kernel rather than HF eager, the HF-eager variant is the default and the
stator-canonical one is an option:

  * attention (`attn="eager"`): scores `rA(rA(q.k)*scale)`, probabilities `rA(softmax_fp32)`, `o = rA(p.v)`
    (HF `eager_attention_forward`).  `attn="fp32"` keeps scores/probabilities FP32 (contract §6.3 kernel).
  * MoE combine (`moe_sum="hf"`): per-add BF16 rounding in ascending expert id (HF `index_add_`).
    `moe_sum="fp32"` = stator canonical FP32 sum, one rounding (contract §7.4).
  * GDN prefill (`gdn="chunk"`): HF `torch_chunk_gated_delta_rule` (C = 64, FP32), `gdn="recurrent"`
    = token-by-token rule (contract §4.4); both FP32-internal with one output rounding.
  * routed experts: exact W8A16 dequant `W = e4m3 * S[n/128, k/128]` in FP32 (contract §7.1-7.2).
  * logits: `lm_head . h` accumulated and returned in FP32 (contract §3.4).

Numerics modes: `bf16` (HF BF16 activations), `fp32` (same graph, every `rA` = identity; the HF-FP32 run used for
the G2 self-noise re-baseline) and `fp64` (FP64 oracle for G0/G1 tiny parity).

Weights come from an HF checkpoint dir (`SafetensorsWeights`, lazy, one layer at a time; only routed experts
are dequantised; PLE rows are gathered) or a packed `.stator` v2 bundle (`BundleWeights`; legacy `DYNAMO01`
bundles are read too).  Both give bitwise identical forwards (tested), which proves the packer end to end.

CLI:
  python -m tools.eval.qwen4_reference check-config  MODEL_DIR
  python -m tools.eval.qwen4_reference golden        MODEL_DIR --prompts P.json --out tools/eval/golden/qwen4/hf-short-top20.safetensors
  python -m tools.eval.qwen4_reference self-noise    MODEL_DIR --prompts P.json [--json-out R.json]
"""

from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from tools.common import stator_format as df
from tools.common.dtypes import fp8_e4m3_to_f32
from tools.packers.qwen4 import ple_pack
from tools.packers.qwen4.pack_qwen4 import (
    LM,
    QWEN4_35B,
    is_qwen4_35b_config,
    mtp_layer_types,
    scan_checkpoint,
    text_config_of,
)

TOPK = 20
FP8_BLOCK = 128
DEFAULT_GOLDEN_DIR = Path(__file__).resolve().parent / "golden" / "qwen4"
STATED_G2 = {"short": 4.0e-3, "long": 6.0e-3, "32k": 8.0e-3, "256k": 1.0e-2}


# ---------------------------------------------------------------------------
# Config + load-time invariants
# ---------------------------------------------------------------------------
@dataclass
class Qwen4TextConfig:
    raw: dict[str, Any]
    hidden_size: int
    vocab_size: int
    num_layers: int
    layer_types: list[str]
    hc_count: int
    hc_lowrank: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    rotary_dim: int
    rope_theta: float
    lin_k_heads: int
    lin_v_heads: int
    lin_k_dim: int
    lin_v_dim: int
    conv_kernel: int
    output_gate: str
    num_experts: int
    top_k: int
    moe_inter: int
    shared_inter: int
    norm_topk_prob: bool
    idx_heads: int
    idx_kv_heads: int
    idx_head_dim: int
    idx_budget: int
    idx_ratio: int
    eps: float
    eos_token_id: int
    ple: ple_pack.PleGeometry | None
    ple_conv_kernel: int
    mtp_layer_types: list[str]

    @property
    def full_layers(self) -> list[int]:
        return [i for i, t in enumerate(self.layer_types) if t in ("full_attention", "indexed_attention")]

    @property
    def dense_t_max(self) -> int:
        """Largest 0-based query position still in the dense QSA regime: `t <= budget + ratio - 2`."""
        return self.idx_budget + self.idx_ratio - 2


def parse_config(cfg: Mapping[str, Any], *, strict_35b: bool | None = None) -> Qwen4TextConfig:
    """Parse `config.json` (or its `text_config`) and assert every invariant the reference relies on."""
    tc = text_config_of(cfg)
    req = ["hidden_size", "vocab_size", "num_hidden_layers", "layer_types", "hc_count", "hc_lowrank",
           "num_attention_heads", "num_key_value_heads", "head_dim", "linear_num_key_heads", "linear_num_value_heads",
           "linear_key_head_dim", "linear_value_head_dim", "linear_conv_kernel_dim", "output_gate_type",
           "num_experts", "num_experts_per_tok", "moe_intermediate_size", "shared_expert_intermediate_size",
           "indexer_n_heads", "indexer_kv_heads", "indexer_head_dim", "indexer_budget", "indexer_compress_ratio",
           "rms_norm_eps", "eos_token_id"]
    missing = [k for k in req if k not in tc]
    if missing:
        raise AssertionError(f"config.json text_config missing keys: {missing}")
    rp = tc.get("rope_parameters") or {}
    prf = float(rp.get("partial_rotary_factor", tc.get("partial_rotary_factor", 1.0)))
    theta = float(rp.get("rope_theta", tc.get("rope_theta", 10000.0)))
    hd = int(tc["head_dim"])
    rot = int(hd * prf)
    L = int(tc["num_hidden_layers"])
    lt = list(tc["layer_types"])
    c = Qwen4TextConfig(
        raw=dict(tc), hidden_size=int(tc["hidden_size"]), vocab_size=int(tc["vocab_size"]), num_layers=L,
        layer_types=lt, hc_count=int(tc["hc_count"]), hc_lowrank=int(tc["hc_lowrank"]),
        num_heads=int(tc["num_attention_heads"]), num_kv_heads=int(tc["num_key_value_heads"]), head_dim=hd,
        rotary_dim=rot, rope_theta=theta, lin_k_heads=int(tc["linear_num_key_heads"]),
        lin_v_heads=int(tc["linear_num_value_heads"]), lin_k_dim=int(tc["linear_key_head_dim"]),
        lin_v_dim=int(tc["linear_value_head_dim"]), conv_kernel=int(tc["linear_conv_kernel_dim"]),
        output_gate=str(tc["output_gate_type"]), num_experts=int(tc["num_experts"]),
        top_k=int(tc["num_experts_per_tok"]), moe_inter=int(tc["moe_intermediate_size"]),
        shared_inter=int(tc["shared_expert_intermediate_size"]), norm_topk_prob=bool(tc.get("norm_topk_prob", True)),
        idx_heads=int(tc["indexer_n_heads"]), idx_kv_heads=int(tc["indexer_kv_heads"]),
        idx_head_dim=int(tc["indexer_head_dim"]), idx_budget=int(tc["indexer_budget"]),
        idx_ratio=int(tc["indexer_compress_ratio"]), eps=float(tc["rms_norm_eps"]),
        eos_token_id=int(tc["eos_token_id"]),
        ple=ple_pack.PleGeometry.from_text_config(tc) if tc.get("ple_layer_ids") else None,
        ple_conv_kernel=int(tc.get("ple_conv_kernel_size", 0) or 0), mtp_layer_types=mtp_layer_types(tc),
    )
    _assert(len(lt) == L, f"layer_types has {len(lt)} entries != num_hidden_layers {L}")
    _assert(all(t in ("linear_attention", "full_attention", "indexed_attention") for t in lt), f"bad layer_types {set(lt)}")
    fai = tc.get("full_attention_interval")
    if fai:
        exp = ["full_attention" if (i + 1) % int(fai) == 0 else "linear_attention" for i in range(L)]
        _assert([("full_attention" if t == "indexed_attention" else t) for t in lt] == exp,
                "layer_types inconsistent with full_attention_interval")
    _assert(c.output_gate == "sigmoid", f"output_gate_type {c.output_gate!r} != 'sigmoid' (contract §2.2)")
    _assert(c.num_heads % c.num_kv_heads == 0, "num_attention_heads % num_key_value_heads != 0")
    _assert(c.lin_v_heads % c.lin_k_heads == 0, "linear value heads not a multiple of key heads")
    _assert(rot % 2 == 0 and 0 < rot <= hd and rot <= c.idx_head_dim, f"bad rotary dim {rot}")
    _assert(c.idx_kv_heads == 1, "indexer_kv_heads must be 1")
    _assert(c.idx_budget % c.idx_ratio == 0, "indexer_budget % indexer_compress_ratio != 0")
    _assert(0 < c.top_k <= c.num_experts, "bad num_experts_per_tok")
    _assert(c.hc_count >= 1 and c.hc_lowrank >= 1, "bad hyper-connection dims")
    _assert(not tc.get("tie_word_embeddings", False), "tie_word_embeddings must be false")
    _assert(all(t in ("full_attention", "indexed_attention") for t in c.mtp_layer_types), "MTP layers must be full attention")
    ms = rp.get("mrope_section")
    if ms is not None:
        _assert(sum(int(x) for x in ms) == rot // 2, f"mrope_section {ms} does not sum to rotary_dim/2 = {rot // 2}")
    if c.ple is not None:
        _assert(len(tc["ple_layer_ids"]) == 1, "exactly one PLE layer supported")
        _assert(0 <= c.ple.ple_layer_id < L, "PLE layer out of range")
        _assert(c.ple.embed_dim % c.ple.num_heads == 0, "ple_embed_dim % num_ngram_heads != 0")
        _assert(c.ple_conv_kernel >= 1, "ple_conv_kernel_size missing")
        _ = c.ple.shard_rows  # divisibility assertion
    if strict_35b is None:
        strict_35b = is_qwen4_35b_config(tc)
    if strict_35b:
        exp35 = {
            "hidden_size": 2048, "vocab_size": 248320, "num_hidden_layers": 40, "num_attention_heads": 16,
            "num_key_value_heads": 2, "head_dim": 256, "linear_num_key_heads": 16, "linear_num_value_heads": 32,
            "linear_key_head_dim": 128, "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4,
            "num_experts": 256, "num_experts_per_tok": 8, "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512, "hc_count": 4, "hc_lowrank": 256, "indexer_n_heads": 4,
            "indexer_kv_heads": 1, "indexer_head_dim": 128, "indexer_budget": 2048, "indexer_compress_ratio": 4,
            "ple_layer_ids": [2], "ple_embed_dim": 2048, "ple_conv_kernel_size": 4, "ngram_size": 3,
            "heads_per_ngram": 8, "ngram_vocab_size_base": 10_000_000, "make_ngram_vocab_size_divisible_by": 512,
            "split_ngram_parts": 128, "rms_norm_eps": 1e-6, "eos_token_id": 248044, "bos_token_id": 248044,
            "output_gate_type": "sigmoid", "full_attention_interval": 4, "max_position_embeddings": 1_048_576,
            "mtp_num_hidden_layers": 1, "tie_word_embeddings": False,
        }
        bad = {k: (tc.get(k), v) for k, v in exp35.items() if tc.get(k) != v}
        _assert(not bad, f"35B config deviates from contract §1.1: {bad}")
        _assert(rot == 64 and theta == 1e7, f"35B rotary {rot}/{theta} != 64/1e7")
        _assert(c.full_layers == [3, 7, 11, 15, 19, 23, 27, 31, 35, 39], "35B full-attention layers")
        _assert(c.dense_t_max == 2050, "35B QSA dense boundary must be t <= 2050")
        g = c.ple
        assert g is not None
        _assert(g.multipliers == ple_pack.QWEN4_35B_MULTIPLIERS, "35B PLE multipliers")
        _assert(g.primes == ple_pack.QWEN4_35B_PRIMES and g.offsets == ple_pack.QWEN4_35B_OFFSETS, "35B PLE primes")
        _assert(g.padded_rows == ple_pack.QWEN4_35B_PADDED_ROWS and g.shard_rows == ple_pack.QWEN4_35B_SHARD_ROWS,
                "35B PLE rows")
        _assert(g.table_bytes == QWEN4_35B.unwired, "35B PLE table bytes")
    return c


def _assert(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


# ---------------------------------------------------------------------------
# Weight sources
# ---------------------------------------------------------------------------
def _decode(dtype: str, shape: tuple[int, ...], buf: np.ndarray) -> np.ndarray:
    if dtype == "BF16":
        return (buf.view("<u2").astype(np.uint32) << 16).view(np.float32).reshape(shape)
    if dtype == "F32":
        return buf.view("<f4").reshape(shape).astype(np.float32)
    if dtype == "F16":
        return buf.view("<f2").reshape(shape).astype(np.float32)
    if dtype == "F8_E4M3":
        return fp8_e4m3_to_f32(buf.view(np.uint8)).reshape(shape)
    if dtype == "I64":
        return buf.view("<i8").reshape(shape).astype(np.int64)
    raise ValueError(f"unsupported dtype {dtype}")


def dequant_block128(codes_f32: np.ndarray, scale_inv: np.ndarray, block: int = FP8_BLOCK) -> np.ndarray:
    """`W[n,k] = e4m3(Wq[n,k]) * S[n//128, k//128]` exact in FP32 (multiplicative `weight_scale_inv`)."""
    N, K = codes_f32.shape
    s = np.repeat(np.repeat(scale_inv.astype(np.float32), block, axis=0), block, axis=1)[:N, :K]
    return (codes_f32 * s).astype(np.float32)


class WeightSource:
    """Lazy name -> tensor access with the same HF names for both checkpoint dirs and `.stator` bundles."""

    def _raw(self, name: str) -> tuple[str, tuple[int, ...], np.ndarray]:
        raise NotImplementedError

    def has(self, name: str) -> bool:
        raise NotImplementedError

    def get(self, name: str) -> np.ndarray:
        dt, shp, buf = self._raw(name)
        return _decode(dt, shp, buf)

    def rows(self, name: str, idx: np.ndarray) -> np.ndarray:
        dt, shp, buf = self._raw(name)
        row_bytes = int(np.prod(shp[1:])) * {"BF16": 2, "F32": 4, "F16": 2, "F8_E4M3": 1}[dt]
        mat = buf.reshape(shp[0], row_bytes)
        return _decode(dt, (len(idx),) + tuple(shp[1:]), np.ascontiguousarray(mat[np.asarray(idx, dtype=np.int64)]))

    def expert(self, name: str) -> np.ndarray:
        """Dequantised FP32 routed-expert weight `...experts.e.{gate,up,down}_proj.weight`."""
        raise NotImplementedError

    def ple_scale(self, layer_prefix: str) -> float:
        raise NotImplementedError

    def ple_rows(self, layer_prefix: str, rows: np.ndarray) -> np.ndarray:
        """FP8 codes (as F32 values, not yet scaled) of the given global table rows: `[..., head_dim]`."""
        raise NotImplementedError

    def lm_head_matmul(self, h: torch.Tensor, block_rows: int = 16384) -> torch.Tensor:
        dt, shp, buf = self._raw("lm_head.weight")
        V = shp[0]
        out = torch.empty(h.shape[0], V, dtype=h.dtype)
        row_bytes = int(np.prod(shp[1:])) * 2
        mat = buf.reshape(V, row_bytes)
        for a in range(0, V, block_rows):
            b = min(V, a + block_rows)
            w = torch.from_numpy(_decode(dt, (b - a,) + tuple(shp[1:]), np.ascontiguousarray(mat[a:b])))
            out[:, a:b] = h @ w.to(h.dtype).T
        return out

    def lm_head_topk(self, h: torch.Tensor, k: int, block_rows: int = 16384) -> tuple[np.ndarray, np.ndarray]:
        """Streaming top-k `log_softmax` (FP64 running logsumexp; ties -> lower id) without a `[T, V]` buffer."""
        dt, shp, buf = self._raw("lm_head.weight")
        V = shp[0]
        T = h.shape[0]
        mat = buf.reshape(V, int(np.prod(shp[1:])) * 2)
        lse = torch.full((T,), float("-inf"), dtype=torch.float64)
        best_v = torch.empty(T, 0, dtype=torch.float64)
        best_i = torch.empty(T, 0, dtype=torch.int64)
        for a in range(0, V, block_rows):
            b = min(V, a + block_rows)
            w = torch.from_numpy(_decode(dt, (b - a,) + tuple(shp[1:]), np.ascontiguousarray(mat[a:b])))
            blk = (h @ w.to(h.dtype).T).to(torch.float64)
            lse = torch.logaddexp(lse, torch.logsumexp(blk, dim=-1))
            cv = torch.cat([best_v, blk], 1)  # earlier (lower) ids first -> stable sort keeps them on ties
            ci = torch.cat([best_i, torch.arange(a, b).expand(T, -1)], 1)
            o = torch.sort(cv, dim=-1, descending=True, stable=True).indices[:, :k]
            best_v, best_i = torch.gather(cv, 1, o), torch.gather(ci, 1, o)
        return best_i.to(torch.int32).numpy(), (best_v - lse[:, None]).to(torch.float32).numpy()


class SafetensorsWeights(WeightSource):
    def __init__(self, model_dir: str | os.PathLike[str]):
        self.ck = scan_checkpoint(model_dir)
        assert self.ck.tensors is not None
        self.t = self.ck.tensors
        self._mm: dict[Path, np.memmap] = {}
        self._shards: dict[str, list[str]] = {
            ss.prefix: ss.names for ss in ple_pack.collect_ple_shards(self.t).values()
        }

    def _file(self, p: Path) -> np.memmap:
        if p not in self._mm:
            self._mm[p] = np.memmap(p, dtype=np.uint8, mode="r")
        return self._mm[p]

    def has(self, name: str) -> bool:
        return name in self.t

    def _raw(self, name: str):
        s = self.t[name]
        return s.dtype, s.shape, self._file(s.path)[s.offset:s.offset + s.nbytes]

    def expert(self, name: str) -> np.ndarray:
        w = self.get(name)
        s = self.get(name[: -len(".weight")] + ".weight_scale_inv")
        return dequant_block128(w, s)

    def ple_scale(self, layer_prefix: str) -> float:
        _, _, buf = self._raw(layer_prefix + ple_pack.PLE_SCALE_SUFFIX)
        return ple_pack.decode_weight_scale(bytes(buf))

    def ple_rows(self, layer_prefix: str, rows: np.ndarray) -> np.ndarray:
        names = self._shards[layer_prefix + "ple.ple_embedding.ngram_embedding"]
        shard_rows, hd = self.t[names[0]].shape
        flat = np.asarray(rows, dtype=np.int64).ravel()
        out = np.empty((flat.size, hd), dtype=np.float32)
        sh, loc = np.divmod(flat, shard_rows)
        for s in np.unique(sh):
            m = sh == s
            out[m] = self.rows(names[int(s)], loc[m])
        return out.reshape(tuple(np.shape(rows)) + (hd,))


_DT_NAME = {df.DTypeId.BF16: "BF16", df.DTypeId.F32: "F32", df.DTypeId.F16: "F16", df.DTypeId.FP8_E4M3: "F8_E4M3",
            df.DTypeId.U64: "I64"}


class BundleWeights(WeightSource):
    """Reads a packed `.stator` v2 Qwen4 bundle (HF names; experts = FP8_Block128 + aux; one PLE table)."""

    def __init__(self, path: str | os.PathLike[str]):
        self.path = Path(path)
        self.header = df.read_bundle_header(path)
        _assert(self.header.format_version == 2 and self.header.model_family == df.ModelFamily.QWEN4, "not a Qwen4 v2 bundle")
        self.meta = df.read_json_meta(path, self.header) or {}
        self.descs = {d.name: d for d in df.read_tensor_table(path, self.header)}
        self.mm = np.memmap(self.path, dtype=np.uint8, mode="r")
        self.config = {"text_config": self.meta["dims"]}

    def has(self, name: str) -> bool:
        return name in self.descs

    def _slab(self, d: df.StatorTensorDesc) -> int:
        return self.header.unwired_data_offset if d.tensor_flags & df.TensorFlags.UNWIRED else self.header.data_offset

    def _raw(self, name: str):
        d = self.descs[name]
        base = self._slab(d) + d.data_offset
        return _DT_NAME[d.dtype], tuple(d.shape), self.mm[base:base + d.byte_length]

    def expert(self, name: str) -> np.ndarray:
        d = self.descs[name]
        _assert(d.quant_kind == df.QuantKind.FP8_BLOCK128 and d.group_size == FP8_BLOCK, f"{name} not FP8_Block128")
        N, K = d.shape
        base = self._slab(d)
        w = _decode("F8_E4M3", (N, K), self.mm[base + d.data_offset: base + d.data_offset + d.byte_length])
        s = _decode("F32", (-(-N // FP8_BLOCK), -(-K // FP8_BLOCK)), self.mm[base + d.aux_offset: base + d.aux_offset + d.aux_bytes])
        return dequant_block128(w, s)

    def _table(self, layer_prefix: str) -> df.StatorTensorDesc:
        d = self.descs[layer_prefix + ple_pack.PLE_TABLE_SUFFIX]
        _assert(d.quant_kind == df.QuantKind.FP8_EMBEDDING and d.tensor_flags & df.TensorFlags.UNWIRED, "PLE table flags")
        return d

    def ple_scale(self, layer_prefix: str) -> float:
        return float(self._table(layer_prefix).scalar_scale)

    def ple_rows(self, layer_prefix: str, rows: np.ndarray) -> np.ndarray:
        d = self._table(layer_prefix)
        return self.rows(d.name, np.asarray(rows, dtype=np.int64).ravel()).reshape(tuple(np.shape(rows)) + (d.shape[1],))


# ---------------------------------------------------------------------------
# Numerics
# ---------------------------------------------------------------------------
class Numerics:
    def __init__(self, mode: str = "bf16"):
        if mode not in ("bf16", "fp32", "fp64"):
            raise ValueError(mode)
        self.mode = mode
        self.dtype = torch.float64 if mode == "fp64" else torch.float32

    def rA(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode == "bf16":
            return x.to(torch.bfloat16).to(torch.float32)
        return x

    def t(self, a: np.ndarray | torch.Tensor) -> torch.Tensor:
        if isinstance(a, np.ndarray):
            a = torch.from_numpy(np.ascontiguousarray(a))
        return a.to(self.dtype)

    def linear(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return self.rA(x @ w.T)


def rms_norm_1pw(x: torch.Tensor, w: torch.Tensor, nm: Numerics, eps: float, group: int | None = None) -> torch.Tensor:
    """`Qwen4MoeTextRMSNorm`: `rA(x * rsqrt(mean(x^2) + eps) * (1.0 + float(w)))`, optional per-group stats."""
    shp = x.shape
    C = shp[-1]
    if group is not None and group != C:
        xs = x.reshape(*shp[:-1], C // group, group)
        y = (xs * torch.rsqrt(xs.pow(2).mean(-1, keepdim=True) + eps)).reshape(shp)
    else:
        y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return nm.rA(y * (1.0 + w))


def rms_norm_gated(o: torch.Tensor, z: torch.Tensor, w: torch.Tensor, nm: Numerics, eps: float) -> torch.Tensor:
    """`Qwen4MoeTextRMSNormGated`: plain `w`, sigmoid gate, three rounding points (contract §2.2)."""
    n = nm.rA(o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + eps))
    m = nm.rA(w * n)
    return nm.rA(m * torch.sigmoid(z))


def l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + eps)


def rope_cos_sin(positions: torch.Tensor, rot: int, theta: float, nm: Numerics) -> tuple[torch.Tensor, torch.Tensor]:
    """FP32 `inv_freq` + single FP32 `theta = p * inv_freq` multiply, BF16-rounded cos/sin (contract §6.2)."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, rot, 2, dtype=torch.int64).float() / rot))
    freqs = positions.to(torch.float32)[:, None] * inv_freq[None, :]
    emb = torch.cat([freqs, freqs], dim=-1).to(nm.dtype)  # theta stays the FP32 value; cos/sin in the mode dtype
    return nm.rA(emb.cos()), nm.rA(emb.sin())


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, nm: Numerics) -> torch.Tensor:
    """NeoX half-split on dims `[0, rot)` only; x `[T, H, d]`, cos/sin `[T, rot]`."""
    rot = cos.shape[-1]
    xr, xp = x[..., :rot], x[..., rot:]
    c, s = cos[:, None, :], sin[:, None, :]
    half = rot // 2
    rh = torch.cat([-xr[..., half:], xr[..., :half]], dim=-1)
    return torch.cat([nm.rA(nm.rA(xr * c) + nm.rA(rh * s)), xp], dim=-1)


# ---------------------------------------------------------------------------
# Gated DeltaNet cores (FP32/FP64 internal)
# ---------------------------------------------------------------------------
def gdn_recurrent(q, k, v, g, beta, state=None):
    """q,k `[T,H,dk]` (already l2-normed, q scaled), v `[T,H,dv]`, g/beta `[T,H]` -> (o `[T,H,dv]`, S `[H,dk,dv]`)."""
    T, H, dk = k.shape
    dv = v.shape[-1]
    S = torch.zeros(H, dk, dv, dtype=q.dtype) if state is None else state.clone()
    out = torch.empty(T, H, dv, dtype=q.dtype)
    for t in range(T):
        S = S * g[t].exp()[:, None, None]
        kv = (S * k[t][:, :, None]).sum(-2)
        delta = (v[t] - kv) * beta[t][:, None]
        S = S + k[t][:, :, None] * delta[:, None, :]
        out[t] = (S * q[t][:, :, None]).sum(-2)
    return out, S


def gdn_chunk(q, k, v, g, beta, state=None, chunk: int = 64):
    """HF `torch_chunk_gated_delta_rule` (WY/UT form, contract §4.5).  Same I/O as `gdn_recurrent`."""
    T, H, dk = k.shape
    dv = v.shape[-1]
    dt = q.dtype
    pad = (chunk - T % chunk) % chunk
    qh, kh, vh = (F.pad(x.transpose(0, 1), (0, 0, 0, pad)) for x in (q, k, v))  # [H, T', d]
    bh = F.pad(beta.transpose(0, 1), (0, pad))
    gh = F.pad(g.transpose(0, 1), (0, pad))
    Tp = T + pad
    n = Tp // chunk
    v_beta = vh * bh[..., None]
    k_beta = kh * bh[..., None]
    qc, kc, vc, kbc, vbc = (x.reshape(H, n, chunk, x.shape[-1]) for x in (qh, kh, vh, k_beta, v_beta))
    gc = gh.reshape(H, n, chunk).cumsum(-1)
    mask_incl = torch.triu(torch.ones(chunk, chunk, dtype=torch.bool), diagonal=0)
    decay = (gc[..., :, None] - gc[..., None, :]).tril().exp().tril()
    attn = -((kbc @ kc.transpose(-1, -2)) * decay).masked_fill(mask_incl, 0)
    for i in range(1, chunk):
        row = attn[..., i, :i].clone()
        sub = attn[..., :i, :i].clone()
        attn[..., i, :i] = row + (row[..., None] * sub).sum(-2)
    attn = attn + torch.eye(chunk, dtype=dt)
    vnew_all = attn @ vbc
    k_cumdecay = attn @ (kbc * gc.exp()[..., None])
    S = torch.zeros(H, dk, dv, dtype=dt) if state is None else state.clone()
    out = torch.zeros(H, n, chunk, dv, dtype=dt)
    mask_strict = torch.triu(torch.ones(chunk, chunk, dtype=torch.bool), diagonal=1)
    for i in range(n):
        q_i, k_i, v_i = qc[:, i], kc[:, i], vnew_all[:, i]
        a = (q_i @ k_i.transpose(-1, -2) * decay[:, i]).masked_fill(mask_strict, 0)
        v_new = v_i - k_cumdecay[:, i] @ S
        out[:, i] = (q_i * gc[:, i, :, None].exp()) @ S + a @ v_new
        S = S * gc[:, i, -1, None, None].exp() + (k_i * (gc[:, i, -1, None] - gc[:, i]).exp()[..., None]).transpose(-1, -2) @ v_new
    o = out.reshape(H, Tp, dv)[:, :T].transpose(0, 1).contiguous()
    return o, S


# ---------------------------------------------------------------------------
# QSA selection (contract §6.5)
# ---------------------------------------------------------------------------
def qsa_select(scores: torch.Tensor, T: int, budget: int, ratio: int,
               rows: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """scores `[Q, G]` for query rows `rows` (default `0..Q-1`), G = T // ratio complete groups.

    Returns (visible `[Q, T]` bool, selected `[Q, G]` bool).  `cg(t) = (t+1)//ratio` visible complete groups;
    top-min(budget/ratio, cg) by score (ties -> lower g, stable sort), plus the <= ratio-1 tail tokens
    `ratio*cg(t) .. t`.  No forced self/local window.
    """
    G = scores.shape[1]
    nsel = budget // ratio
    t_idx = torch.arange(scores.shape[0]) if rows is None else rows
    cg = (t_idx + 1) // ratio
    cand = torch.arange(G)[None, :] < cg[:, None]
    selected = cand.clone()
    sparse = cg > nsel
    if bool(sparse.any()):
        s = scores.to(torch.float64).masked_fill(~cand, float("-inf"))
        order = torch.sort(s, dim=-1, descending=True, stable=True).indices[:, :nsel]
        sel_sparse = torch.zeros_like(cand)
        sel_sparse.scatter_(1, order, True)
        sel_sparse &= cand
        selected = torch.where(sparse[:, None], sel_sparse, cand)
    tok = torch.arange(T)
    tok_group = tok // ratio
    in_sel = torch.zeros(t_idx.shape[0], T, dtype=torch.bool)
    full_tok = tok_group < G
    in_sel[:, full_tok] = selected[:, tok_group[full_tok]]
    tail = (tok[None, :] >= ratio * cg[:, None]) & (tok[None, :] <= t_idx[:, None])
    vis = (in_sel & (tok_group[None, :] < cg[:, None])) | tail
    return vis, selected


# ---------------------------------------------------------------------------
# The reference model
# ---------------------------------------------------------------------------
@dataclass
class ForwardResult:
    logits: torch.Tensor | None          # [T, V] FP32/FP64 (None when only top-k was requested)
    streams: torch.Tensor                # pre-mixer X after the last layer [T, hc, D]
    dumps: dict[str, torch.Tensor] = field(default_factory=dict)
    topk: tuple[np.ndarray, np.ndarray] | None = None  # (ids I32 [T, k], logprobs F32 [T, k])


class Qwen4Reference:
    def __init__(self, weights: WeightSource, config: Mapping[str, Any] | None = None, *, mode: str = "bf16",
                 attn: str = "eager", moe_sum: str = "hf", gdn: str = "chunk", strict_35b: bool | None = None):
        self.w = weights
        cfg = config if config is not None else getattr(weights, "config", None) or weights.ck.config  # type: ignore[attr-defined]
        self.cfg = parse_config(cfg, strict_35b=strict_35b)
        self.nm = Numerics(mode)
        if attn not in ("eager", "fp32") or moe_sum not in ("hf", "fp32") or gdn not in ("chunk", "recurrent"):
            raise ValueError("bad option")
        self.attn, self.moe_sum, self.gdn = attn, moe_sum, gdn
        self._check_ple_buffers()

    # -- load-time asserts on the PLE I64 buffers + scale -------------------------------------------------
    def _check_ple_buffers(self) -> None:
        g = self.cfg.ple
        if g is None:
            return
        lp = g.layer_prefix()
        bufs = [self.w.get(lp + s).astype(np.int64) for s in ple_pack.PLE_BUFFER_SUFFIXES]
        ple_pack.assert_ple_buffers(g, *bufs)
        scale = self.w.ple_scale(lp)
        _assert(scale == ple_pack.PLE_WEIGHT_SCALE_F32, f"PLE scale {scale} != {ple_pack.PLE_WEIGHT_SCALE_F32}")
        self.ple_scale = scale

    def W(self, name: str) -> torch.Tensor:
        return self.nm.t(self.w.get(name))

    # -- hyper-connections (contract §3) ------------------------------------------------------------------
    def hc_read(self, X: torch.Tensor, prefix: str, inject: bool = True):
        nm, c = self.nm, self.cfg
        T, hc, D = X.shape
        N = rms_norm_1pw(X.reshape(T, hc * D), self.W(prefix + "hc_norm.weight"), nm, c.eps, group=D)
        d = nm.linear(N, self.W(prefix + "input_mix_weight_down.weight"))
        d2 = nm.rA(d / hc)
        a = nm.rA(F.silu(d2))
        u = nm.linear(a, self.W(prefix + "input_mix_weight_up.weight"))
        M = nm.rA(torch.sigmoid(u))
        P = nm.rA(M * N).reshape(T, hc, D)
        acc = P[:, 0]
        for s in range(1, hc):  # fixed ascending stream order
            acc = acc + P[:, s]
        x_in = nm.rA(acc / hc)
        inj = None
        if inject:
            r = nm.rA(nm.linear(N, self.W(prefix + "block_inject_weight.weight")) / hc)
            inj = 2.0 * nm.rA(torch.sigmoid(r))
        return x_in, inj

    def hc_write(self, X: torch.Tensor, y: torch.Tensor, inj: torch.Tensor) -> torch.Tensor:
        nm = self.nm
        return nm.rA(X + nm.rA(y[:, None, :] * inj[:, :, None]))

    # -- Gated DeltaNet (contract §4) -----------------------------------------------------------------------
    def gdn_layer(self, x: torch.Tensor, p: str, dumps: dict | None):
        nm, c = self.nm, self.cfg
        T = x.shape[0]
        Hk, Hv, dk, dv, K = c.lin_k_heads, c.lin_v_heads, c.lin_k_dim, c.lin_v_dim, c.conv_kernel
        mixed = nm.linear(x, self.W(p + "in_proj_qkv.weight"))
        z = nm.linear(x, self.W(p + "in_proj_z.weight")).reshape(T, Hv, dv)
        b = nm.linear(x, self.W(p + "in_proj_b.weight"))
        a = nm.linear(x, self.W(p + "in_proj_a.weight"))
        wc = self.W(p + "conv1d.weight")[:, 0, :]  # [C, K], tap K-1 = current token
        pad = torch.cat([torch.zeros(K - 1, mixed.shape[1], dtype=mixed.dtype), mixed], 0)
        acc = torch.zeros_like(mixed)
        for j in range(K):
            acc = acc + wc[:, j][None, :] * pad[j:j + T]
        conv = nm.rA(F.silu(nm.rA(acc)))
        q = conv[:, : Hk * dk].reshape(T, Hk, dk)
        kk = conv[:, Hk * dk: 2 * Hk * dk].reshape(T, Hk, dk)
        v = conv[:, 2 * Hk * dk:].reshape(T, Hv, dv)
        beta = nm.rA(torch.sigmoid(b))
        A_log, dt_bias = self.W(p + "A_log"), self.W(p + "dt_bias")
        g = -A_log.exp() * F.softplus(a + dt_bias)  # FP32, never rounded
        rep = Hv // Hk
        q = q.repeat_interleave(rep, dim=1)
        kk = kk.repeat_interleave(rep, dim=1)
        qh = l2norm(q) * (dk ** -0.5)
        kh = l2norm(kk)
        core = gdn_chunk if self.gdn == "chunk" else gdn_recurrent
        o, S = core(qh, kh, v, g, beta)
        o = nm.rA(o)
        y = rms_norm_gated(o, z, self.W(p + "norm.weight"), nm, c.eps)
        out = nm.linear(y.reshape(T, Hv * dv), self.W(p + "out_proj.weight"))
        if dumps is not None:
            dumps[p + "state"] = S
            dumps[p + "o"] = o
        return out

    # -- full attention + QSA (contract §6) -------------------------------------------------------------------
    def indexer_keys(self, x: torch.Tensor, p: str, cos, sin) -> tuple[torch.Tensor, torch.Tensor]:
        """QSA indexer (contract §6.4): roped per-head queries `[T, ih, ihd]` + compressed keys `[G, ihd]`."""
        nm, c = self.nm, self.cfg
        T = x.shape[0]
        ih, ihd, r = c.idx_heads, c.idx_head_dim, c.idx_ratio
        QK = nm.linear(x, self.W(p + "index_qk_proj.weight"))
        qi = QK[:, : ih * ihd].reshape(T, ih, ihd)
        ki = QK[:, ih * ihd:].reshape(T, ihd)
        qi = apply_rope(rms_norm_1pw(qi, self.W(p + "q_layernorm.weight"), nm, c.eps), cos, sin, nm)
        G = T // r
        if G == 0:
            return qi, torch.zeros(0, ihd, dtype=nm.dtype)
        kbar = nm.rA(ki[: G * r].reshape(G, r, ihd).mean(1))  # mean BEFORE k_layernorm
        kn = rms_norm_1pw(kbar, self.W(p + "k_layernorm.weight"), nm, c.eps)
        first = torch.arange(G) * r  # RoPE at the group's first token
        khat = apply_rope(kn[:, None, :], cos[first], sin[first], nm)[:, 0, :]
        return qi, khat

    def indexer_scores(self, qi: torch.Tensor, khat: torch.Tensor) -> torch.Tensor:
        """`score[t, g] = sum_h ReLU(q_{t,h} . k_hat_g) / sqrt(ihd)` in FP32 (no per-head weights)."""
        return F.relu(torch.einsum("thd,gd->thg", qi, khat)).sum(1) / math.sqrt(self.cfg.idx_head_dim)

    def attn_layer(self, x: torch.Tensor, p: str, positions: torch.Tensor, dumps: dict | None,
                   block_q: int = 512):
        nm, c = self.nm, self.cfg
        T = x.shape[0]
        Hq, Hkv, hd = c.num_heads, c.num_kv_heads, c.head_dim
        QG = nm.linear(x, self.W(p + "q_proj.weight")).reshape(T, Hq, 2 * hd)  # per-head [q | gate] interleave
        q, gate = QG[..., :hd], QG[..., hd:]
        k = nm.linear(x, self.W(p + "k_proj.weight")).reshape(T, Hkv, hd)
        v = nm.linear(x, self.W(p + "v_proj.weight")).reshape(T, Hkv, hd)
        q = rms_norm_1pw(q, self.W(p + "q_norm.weight"), nm, c.eps)
        k = rms_norm_1pw(k, self.W(p + "k_norm.weight"), nm, c.eps)
        cos, sin = rope_cos_sin(positions, c.rotary_dim, c.rope_theta, nm)
        q, k = apply_rope(q, cos, sin, nm), apply_rope(k, cos, sin, nm)
        qi, khat = self.indexer_keys(x, p + "indexer.", cos, sin)
        grp = Hq // Hkv
        kx = k.repeat_interleave(grp, dim=1)  # query head h -> kv head h // grp
        vx = v.repeat_interleave(grp, dim=1)
        scale = hd ** -0.5
        o = torch.empty(T, Hq, hd, dtype=nm.dtype)
        keep: dict[str, list[torch.Tensor]] = {"scores": [], "selected": [], "visible": []}
        for a0 in range(0, T, block_q):  # query blocks: memory O(block_q * T), identical math per row
            a1 = min(T, a0 + block_q)
            rows = torch.arange(a0, a1)
            sc = self.indexer_scores(qi[a0:a1], khat)
            vis, selected = qsa_select(sc, T, c.idx_budget, c.idx_ratio, rows=rows)
            s = torch.einsum("thd,uhd->htu", q[a0:a1], kx)
            s = nm.rA(nm.rA(s) * scale) if self.attn == "eager" else s * scale
            s = s.masked_fill(~vis[None], float("-inf"))
            pr = torch.softmax(s, dim=-1)
            if self.attn == "eager":
                pr = nm.rA(pr)
            o[a0:a1] = nm.rA(torch.einsum("htu,uhd->thd", pr, vx))
            if dumps is not None:
                keep["scores"].append(sc)
                keep["selected"].append(selected)
                keep["visible"].append(vis)
        a = nm.rA(o * nm.rA(torch.sigmoid(gate)))
        out = nm.linear(a.reshape(T, Hq * hd), self.W(p + "o_proj.weight"))
        if dumps is not None:
            for kk, vv in keep.items():
                dumps[p + "qsa." + kk] = torch.cat(vv, 0)
        return out

    # -- MoE (contract §7.4) ------------------------------------------------------------------------------------
    def moe(self, x: torch.Tensor, p: str, dumps: dict | None):
        nm, c = self.nm, self.cfg
        logits = nm.linear(x, self.W(p + "gate.weight"))
        probs = torch.softmax(logits, dim=-1)
        order = torch.sort(probs.to(torch.float64), dim=-1, descending=True, stable=True).indices[:, : c.top_k]
        topv = torch.gather(probs, 1, order)
        w = nm.rA(topv / topv.sum(-1, keepdim=True)) if c.norm_topk_prob else nm.rA(topv)
        # Routed experts, accumulated per token in ASCENDING expert id (independent of slot order):
        # moe_sum="hf" rounds after every add (HF eager `index_add_` into a BF16 buffer); "fp32" rounds once.
        acc = torch.zeros_like(x)
        for e in sorted(set(order.flatten().tolist())):
            rows, slot = (order == e).nonzero(as_tuple=True)
            xe = x[rows]
            ep = f"{p}experts.{e}."
            gp = nm.rA(xe @ nm.t(self.w.expert(ep + "gate_proj.weight")).T)
            up = nm.rA(xe @ nm.t(self.w.expert(ep + "up_proj.weight")).T)
            h = nm.rA(nm.rA(F.silu(gp)) * up)
            d = nm.rA(h @ nm.t(self.w.expert(ep + "down_proj.weight")).T)
            y = nm.rA(d * w[rows, slot][:, None])
            upd = acc[rows] + y
            acc[rows] = nm.rA(upd) if self.moe_sum == "hf" else upd
        sg = nm.linear(x, self.W(p + "shared_expert.gate_proj.weight"))
        su = nm.linear(x, self.W(p + "shared_expert.up_proj.weight"))
        s = nm.linear(nm.rA(nm.rA(F.silu(sg)) * su), self.W(p + "shared_expert.down_proj.weight"))
        sig = nm.rA(torch.sigmoid(nm.linear(x, self.W(p + "shared_expert_gate.weight"))))
        shared = nm.rA(sig * s)
        out = nm.rA(acc + shared)
        if dumps is not None:
            dumps[p + "router.ids"] = order
            dumps[p + "router.w"] = w
        return out

    # -- PLE (contract §5) --------------------------------------------------------------------------------------------
    def ple_rows_bf16(self, ids: Sequence[int], ctx: Sequence[int] | None = None) -> tuple[np.ndarray, torch.Tensor]:
        g = self.cfg.ple
        assert g is not None
        rows = ple_pack.ple_row_ids(ids, g, ctx)
        codes = self.w.ple_rows(g.layer_prefix(), rows)  # [T, heads, hd] e4m3 values
        # FP32 product is exact (4 + 5 significant bits); `rA` = HF's BF16 multiply (identity in fp32/fp64 runs).
        prod = torch.from_numpy(codes).to(torch.float32) * torch.tensor(self.ple_scale, dtype=torch.float32)
        E = self.nm.rA(prod)
        return rows, E.reshape(len(ids), g.embed_dim).to(self.nm.dtype)

    def ple(self, X: torch.Tensor, ids: Sequence[int], dumps: dict | None):
        nm, c = self.nm, self.cfg
        g = c.ple
        assert g is not None
        T, hc, D = X.shape
        p = g.layer_prefix() + "ple."
        rows, E = self.ple_rows_bf16(ids)
        Kp = nm.linear(E, self.W(p + "key_proj.weight"))
        Kn = rms_norm_1pw(Kp, self.W(p + "norm_key.weight"), nm, c.eps, group=D).reshape(T, hc, D)
        v = nm.linear(E, self.W(p + "value_proj.weight"))
        Q = rms_norm_1pw(X.reshape(T, hc * D), self.W(p + "norm_query.weight"), nm, c.eps, group=D).reshape(T, hc, D)
        gs = nm.rA(nm.rA(nm.rA(Kn * Q).sum(-1)) / math.sqrt(D))
        gh = torch.sign(gs) * torch.sqrt(torch.clamp(gs.abs(), min=1e-6))
        G = nm.rA(torch.sigmoid(gh)[..., None] * v[:, None, :]).reshape(T, hc * D)
        Gn = rms_norm_1pw(G, self.W(p + "norm_conv.weight"), nm, c.eps, group=D)
        wc = self.W(p + "conv1d.weight")[:, 0, :]
        Kc = wc.shape[1]
        dil = g.ngram_size
        lag_max = (Kc - 1) * dil
        pad = torch.cat([torch.zeros(lag_max, hc * D, dtype=Gn.dtype), Gn], 0)
        acc = torch.zeros_like(Gn)
        for j in range(Kc):
            lag = (Kc - 1 - j) * dil
            acc = acc + wc[:, j][None, :] * pad[lag_max - lag: lag_max - lag + T]
        C = nm.rA(F.silu(acc))
        out = nm.rA(G + C)
        if dumps is not None:
            dumps[p + "rows"] = torch.from_numpy(rows)
            dumps[p + "E"] = E
            dumps[p + "out"] = out
        return nm.rA(X + out.reshape(T, hc, D))

    # -- decoder layer / trunk / MTP ---------------------------------------------------------------------------------------
    def decoder_layer(self, X: torch.Tensor, prefix: str, ltype: str, positions: torch.Tensor,
                      dumps: dict | None, ids: Sequence[int] | None = None, ple: bool = False) -> torch.Tensor:
        if ple:
            X = self.ple(X, ids, dumps)  # type: ignore[arg-type]
        x_in, inj = self.hc_read(X, prefix + "attn_hyper_connection.")
        if ltype in ("full_attention", "indexed_attention"):
            y = self.attn_layer(x_in, prefix + "self_attn.", positions, dumps)
        else:
            y = self.gdn_layer(x_in, prefix + "linear_attn.", dumps)
        X = self.hc_write(X, y, inj)
        if dumps is not None:
            dumps[prefix + "attn.x_in"], dumps[prefix + "attn.inj"], dumps[prefix + "attn.y"] = x_in, inj, y
        x_in, inj = self.hc_read(X, prefix + "mlp_hyper_connection.")
        y = self.moe(x_in, prefix + "mlp.", dumps)
        X = self.hc_write(X, y, inj)
        if dumps is not None:
            dumps[prefix + "mlp.x_in"], dumps[prefix + "mlp.inj"], dumps[prefix + "mlp.y"] = x_in, inj, y
            dumps[prefix + "X_out"] = X
        return X

    def forward(self, ids: Sequence[int], positions: Sequence[int] | None = None, *, collect: bool = False,
                topk: int | None = None) -> ForwardResult:
        nm, c = self.nm, self.cfg
        ids = [int(t) for t in ids]
        T = len(ids)
        pos = torch.arange(T) if positions is None else torch.as_tensor(list(positions))
        dumps: dict[str, torch.Tensor] | None = {} if collect else None
        emb = nm.t(self.w.rows(LM + "embed_tokens.weight", np.asarray(ids)))
        X = emb[:, None, :].repeat(1, c.hc_count, 1)
        ple_layer = c.ple.ple_layer_id if c.ple is not None else -1
        for li, lt in enumerate(c.layer_types):
            X = self.decoder_layer(X, f"{LM}layers.{li}.", lt, pos, dumps, ids, ple=(li == ple_layer))
        h, _ = self.hc_read(X, LM + "hyper_connection_mixer.", inject=False)
        if dumps is not None:
            dumps["final.h"] = h
        if topk:
            return ForwardResult(None, X, dumps or {}, self.w.lm_head_topk(h, topk))
        return ForwardResult(self.w.lm_head_matmul(h), X, dumps or {})

    def mtp_forward(self, streams: torch.Tensor, ids: Sequence[int], positions: Sequence[int] | None = None,
                    *, collect: bool = False) -> ForwardResult:
        """Contract §8.3 (SGLang/mlx-serve sourced): draft logits for positions p+2 from `X_last[p]` + `id[p+1]`.

        Row r of the result (r = 0..T-2) predicts token `p + 2 = r + 2` and uses MTP position `r + 1`.
        """
        nm, c = self.nm, self.cfg
        ids = [int(t) for t in ids]
        T = len(ids)
        _assert(streams.shape[0] == T and T >= 2, "mtp_forward needs the trunk streams of the same >= 2 ids")
        pos = (torch.arange(T) if positions is None else torch.as_tensor(list(positions)))[1:]
        dumps: dict[str, torch.Tensor] | None = {} if collect else None
        hc, D = c.hc_count, c.hidden_size
        e = nm.t(self.w.rows(LM + "embed_tokens.weight", np.asarray(ids[1:])))
        ehat = nm.linear(rms_norm_1pw(e, self.W("mtp.pre_fc_norm_embedding.weight"), nm, c.eps),
                         self.W("mtp.fc_embedding.weight"))
        n = rms_norm_1pw(streams[:-1].reshape(T - 1, hc * D), self.W("mtp.pre_fc_norm_hidden.weight"), nm, c.eps,
                         group=None).reshape(T - 1, hc, D)
        Y = nm.rA(nm.linear(n, self.W("mtp.fc_hidden.weight")) + ehat[:, None, :])
        for li, lt in enumerate(c.mtp_layer_types):
            Y = self.decoder_layer(Y, f"mtp.layers.{li}.", lt, pos, dumps)
        h, _ = self.hc_read(Y, "mtp.hyper_connection_mixer.", inject=False)
        return ForwardResult(self.w.lm_head_matmul(h), Y, dumps or {})


# ---------------------------------------------------------------------------
# Golden top-20 dump (tools/eval/verify_golden.py format)
# ---------------------------------------------------------------------------
_NP_ST = {np.dtype("float32"): "F32", np.dtype("float64"): "F64", np.dtype("int32"): "I32",
          np.dtype("int64"): "I64", np.dtype("uint8"): "U8", np.dtype("uint16"): "U16", np.dtype("bool"): "BOOL"}


def save_safetensors(path: str | os.PathLike[str], tensors: Mapping[str, np.ndarray],
                     metadata: Mapping[str, str] | None = None) -> Path:
    """Byte-deterministic safetensors writer (sorted keys + metadata; the Rust writer's metadata order is random)."""
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {k: str(metadata[k]) for k in sorted(metadata)}
    blobs, off = [], 0
    for name in sorted(tensors):
        a = np.ascontiguousarray(tensors[name])
        if a.dtype.byteorder == ">":
            a = a.astype(a.dtype.newbyteorder("<"))
        b = a.tobytes()
        header[name] = {"dtype": _NP_ST[a.dtype], "shape": list(a.shape), "data_offsets": [off, off + len(b)]}
        blobs.append(b)
        off += len(b)
    hraw = json.dumps(header, separators=(",", ":")).encode()
    hraw += b" " * ((8 - len(hraw) % 8) % 8)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "wb") as f:
        f.write(len(hraw).to_bytes(8, "little"))
        f.write(hraw)
        for b in blobs:
            f.write(b)
    return p


def topk_logprobs(logits: torch.Tensor, k: int = TOPK) -> tuple[np.ndarray, np.ndarray]:
    """Top-k (logprob desc, id asc) of `log_softmax` over the full vocab, computed in FP64."""
    lp = torch.log_softmax(logits.to(torch.float64), dim=-1)
    order = torch.sort(lp, dim=-1, descending=True, stable=True).indices[:, :k]
    return order.to(torch.int32).numpy(), torch.gather(lp, 1, order).to(torch.float32).numpy()


def write_golden(out_path: str | os.PathLike[str], prompts: Sequence[Mapping[str, Any]],
                 logits: Sequence[torch.Tensor | tuple[np.ndarray, np.ndarray]],
                 extra_meta: Mapping[str, Any] | None = None, k: int = TOPK) -> Path:
    """`ids_{i}` I32 `[T]`, `topk_ids_{i}` I32 `[T, k]`, `topk_logprobs_{i}` F32 `[T, k]` (row t = position t).

    `logits[i]` is either the full `[T, V]` logits or a precomputed `(ids, logprobs)` top-k pair.
    """
    tensors: dict[str, np.ndarray] = {}
    meta_prompts = []
    for i, (pr, lg) in enumerate(zip(prompts, logits)):
        ids = np.asarray(pr["ids"], dtype=np.int32)
        tid, tlp = lg if isinstance(lg, tuple) else topk_logprobs(lg, k)
        _assert(tid.shape == (ids.shape[0], k) and tlp.shape == tid.shape, "top-k rows != prompt length")
        tensors[f"ids_{i}"] = ids
        tensors[f"topk_ids_{i}"] = tid
        tensors[f"topk_logprobs_{i}"] = tlp
        meta_prompts.append({"name": pr.get("name", f"prompt_{i}"), "n_tokens": int(ids.shape[0])})
    meta = {"prompts": json.dumps(meta_prompts), "format": "stator.golden/top20-v1", "top_k": str(k)}
    for kk, vv in (extra_meta or {}).items():
        meta[kk] = vv if isinstance(vv, str) else json.dumps(vv)
    return save_safetensors(out_path, tensors, meta)


def write_logits_dump(out_path: str | os.PathLike[str], logits: Sequence[torch.Tensor]) -> Path:
    """Full-logit dump (`logits_{i}` F32 `[T, V]`) consumable by `verify_golden.evaluate_offline_dump`."""
    return save_safetensors(out_path, {f"logits_{i}": lg.to(torch.float32).numpy() for i, lg in enumerate(logits)})


# ---------------------------------------------------------------------------
# FP32-vs-BF16 self-noise (G2 re-baseline: max(stated, 2 x noise))
# ---------------------------------------------------------------------------
def self_noise(weights: WeightSource, prompts: Sequence[Mapping[str, Any]], *, config: Mapping[str, Any] | None = None,
               k: int = TOPK, **ref_kw: Any) -> dict[str, Any]:
    """KL21 of the HF-BF16 run against the HF-FP32 run's top-k, scored with the exact G2 metric."""
    from tools.eval.verify_golden import PromptAgg, compare_topk_to_full_logits

    ref32 = Qwen4Reference(weights, config, mode="fp32", **ref_kw)
    ref16 = Qwen4Reference(weights, config, mode="bf16", **ref_kw)
    total = PromptAgg(name="ALL")
    per: list[dict[str, Any]] = []
    max_abs = 0.0
    for i, pr in enumerate(prompts):
        l32 = ref32.forward(pr["ids"]).logits
        l16 = ref16.forward(pr["ids"]).logits
        tid, tlp = topk_logprobs(l32, k)
        agg = PromptAgg(name=pr.get("name", f"prompt_{i}"))
        for t in range(l16.shape[0]):
            agg.push(compare_topk_to_full_logits(tid[t], tlp[t], l16[t].to(torch.float64).numpy()))
        max_abs = max(max_abs, float((l32 - l16).abs().max()))
        per.append(agg.summary())
        total.merge(agg)
    s = total.summary()
    noise = s["mean_kl21"]
    return {
        "overall": s, "prompts": per, "max_abs_logit_diff": max_abs, "self_noise_kl21": noise,
        "rebaselined_g2": {tier: max(v, 2.0 * noise) for tier, v in STATED_G2.items()},
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def load_weights(path: str | os.PathLike[str]) -> WeightSource:
    p = Path(path)
    return BundleWeights(p) if p.is_file() else SafetensorsWeights(p)


def load_prompts(path: str | os.PathLike[str], model_dir: str | os.PathLike[str] | None = None) -> list[dict[str, Any]]:
    """JSON list of `{"name", "ids"}` or `{"name", "text"}` / `{"name", "messages", ...}` (tokenised offline)."""
    raw = json.loads(Path(path).read_text())
    items = raw["prompts"] if isinstance(raw, dict) else raw
    out = []
    tok = enc = None
    for i, it in enumerate(items):
        if "ids" in it:
            ids = [int(x) for x in it["ids"]]
        else:
            if tok is None:
                from tools.eval.qwen4_dump_chat_fixtures import load_chat_encoder

                enc, tok = load_chat_encoder(model_dir)
            if "messages" in it:
                ids = enc.render_tokens(it["messages"], it.get("tools"), **it.get("kwargs", {}))  # type: ignore[union-attr]
            else:
                ids = tok.tokenize_segment(it["text"], allow_special=False)
        out.append({"name": it.get("name", f"prompt_{i}"), "ids": ids})
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Qwen4 HF-eager BF16 reference: config checks, golden top-20, self-noise")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("check-config")
    a.add_argument("model", type=Path)
    for name in ("golden", "self-noise"):
        s = sub.add_parser(name)
        s.add_argument("model", type=Path, help="HF checkpoint dir or packed .stator bundle")
        s.add_argument("--prompts", type=Path, required=True)
        s.add_argument("--tokenizer-dir", type=Path, default=None, help="checkpoint dir for text/messages prompts")
        s.add_argument("--attn", choices=("eager", "fp32"), default="eager")
        s.add_argument("--moe-sum", choices=("hf", "fp32"), default="hf")
        s.add_argument("--gdn", choices=("chunk", "recurrent"), default="chunk")
        s.add_argument("--threads", type=int, default=0)
        if name == "golden":
            s.add_argument("--out", type=Path, required=True)
            s.add_argument("--mode", choices=("bf16", "fp32", "fp64"), default="bf16")
            s.add_argument("--logits-out", type=Path, default=None)
        else:
            s.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args(argv)
    if args.cmd == "check-config":
        w = SafetensorsWeights(args.model)
        ref = Qwen4Reference(w)
        print(json.dumps({"ok": True, "layers": ref.cfg.num_layers, "full_layers": ref.cfg.full_layers,
                          "dense_t_max": ref.cfg.dense_t_max, "ple": None if ref.cfg.ple is None else ref.cfg.ple.as_json()},
                         indent=2))
        return 0
    if args.threads:
        torch.set_num_threads(args.threads)
    w = load_weights(args.model)
    prompts = load_prompts(args.prompts, args.tokenizer_dir or (args.model if Path(args.model).is_dir() else None))
    kw = dict(attn=args.attn, moe_sum=args.moe_sum, gdn=args.gdn)
    if args.cmd == "golden":
        ref = Qwen4Reference(w, mode=args.mode, **kw)
        rows: list[Any] = []
        for pr in prompts:
            if args.logits_out:  # full [T, V] logits kept (short prompts only)
                rows.append(ref.forward(pr["ids"]).logits)
            else:  # streaming top-k: no [T, V] buffer
                rows.append(ref.forward(pr["ids"], topk=TOPK).topk)
            print(f"  {pr['name']}: {len(pr['ids'])} tokens")
        write_golden(args.out, prompts, rows, {"generator": "tools/eval/qwen4_reference.py", "mode": args.mode, **kw})
        if args.logits_out:
            write_logits_dump(args.logits_out, rows)
        print(f"wrote {args.out}")
        return 0
    res = self_noise(w, prompts, **kw)
    print(json.dumps({k: v for k, v in res.items() if k != "prompts"}, indent=2))
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
