"""Offline streaming NVFP4 re-quantizer: Qwen4 `.stator`/`.dynamo` v2 FP8 bundle -> v2 `STATOR01` NVFP4 bundle.

Input: a v2 `ModelFamily::Qwen4` bundle produced by `pack_qwen4.py` (`weight_tier = 0`, routed experts stored
per expert as `QuantKind::FP8_Block128` E4M3 `[N, K]` + F32 `weight_scale_inv [N/128, K/128]` aux; BF16
`QuantKind::None` expert weights are accepted too).  Output: a v2 bundle with `weight_tier = 1` (`NVFP4_G16`):

  * every `(layer, proj)` routed-expert group (`proj` in gate/up/down, trunk + `mtp.layers.*`) collapses into
    ONE pre-stacked tensor `{root}layers.{i}.mlp.experts.{proj}.nvfp4`:

        dtype        = FP4_E2M1_PACKED (11)     quant_kind = NVFP4_G16 (1)    group_size = 16
        shape        = (E, N, K)  (logical)     layout     = ROW_MAJOR        byte_length = E * N * K / 2
        data         = u8 [E, N, K/2]   low nibble = even k, high nibble = odd k (E2M1, code 8..15 negative)
        aux          = u8 E4M3 [E, N, K/16] block scales | zero pad to 16 B | f32 [E] per-expert tensor scales
                       aux_bytes = align_up(E * N * K/16, 16) + 4 * E
        scalar_scale = 1.0 (s_tensor[0] when E == 1; the per-expert scales always live in the aux tail)
        tensor_flags = kTensorMtpModule for `mtp.*`

    and the exact reconstruction is (`s_block * e2m1` is exact in F32 -> exactly one rounding)

        w_hat[e, n, k] = s_tensor[e] * (e4m3(s_block[e, n, k // 16]) * e2m1(q[e, n, k]))

  * every other tensor (BF16 dense / norms / HC / GDN / attention / router / shared expert / embed / lm_head /
    MTP dense / U64 PLE buffers / the unwired `FP8_Embedding` PLE table) is copied **verbatim** (bit-identical
    descriptor fields, payload and aux), in `chunk_bytes` streaming chunks (never a whole tensor in RAM);
  * `mtp.*` stays trailing in the wired slab (`--no-include-mtp` drops it), the PLE table stays in the unwired slab.

Quantization (per expert, two-level, `tools/common/dtypes.py` codecs): `s_tensor[e] = amax_e / 2688` (1.0 for an
all-zero expert), block-16 E4M3 scale chosen per block between `bmax/6` and `bmax/4` by L1 reconstruction error
(`fouroversix_mae`, default; `calibrated=False` = plain `bmax/6` RTN).  `refine=True` additionally searches the
+-1 E4M3 code neighbours of both candidates under the same L1 metric (never worse than `calibrated`).

Streaming / RAM: every output byte length is known from the descriptors alone (`E * N * K/2`,
`align_up(E * N * K/16, 16) + 4E`), so the full layout + JSON metadata (`mtp.wired_offset`, `bytes.raw`, ...) is
computed up front and each tensor is written once, straight to its final offset.  Peak host RAM is one dequantized
expert (`N * K` F32 + temporaries, ~64 MiB on the 35B) + one copy chunk + the descriptor table -- far below 6 GiB.

Python never runs inside `stator-serve`; this is offline tooling.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from tools.common import dtypes as dt
from tools.common import stator_format as df
from tools.packers.qwen4 import pack_qwen4 as pq
from tools.packers.qwen4 import ple_pack

# ---------------------------------------------------------------------------
# Constants (shared with the C++ side: src/models/qwen4/kernels/qw4_nvfp4_dispatch.hpp)
# ---------------------------------------------------------------------------
TOOL = "tools/packers/qwen4/requant_nvfp4.py"
WEIGHT_TIER_FP8 = 0
WEIGHT_TIER_NVFP4_G16 = 1
WEIGHT_TIER_NVFP4_FP8D = 2
NVFP4_GROUP = dt.NVFP4_GROUP  # 16
NVFP4_AUX_ALIGN = 16          # E4M3 block-scale region padded to 16 B before the F32 [E] tensor scales
NVFP4_PROJS = ("gate_proj", "up_proj", "down_proj")
NVFP4_EXPERT_SUFFIX = ".nvfp4"
NVFP4_AUX_LAYOUT = "e4m3_block16_aligned16_f32_per_expert"
NVFP4_QUANT_TAG = "nvfp4_g16"
FP8_PER_ROW_QUANT_TAG = "fp8_per_row"
FP8_PER_ROW_MIN_SCALE = 1.0e-30
LM_ROOT = pq.LM            # "model.language_model."
MTP_ROOT = pq.MTP_PREFIX   # "mtp."
FP8_BLOCK = pq.FP8_BLOCK   # 128
DEFAULT_CHUNK_BYTES = 16 * 1024 * 1024
HOST_RAM_BUDGET_BYTES = 6 * 2**30

CAT_TRUNK, CAT_MTP, CAT_UNWIRED = "trunk", "mtp", "unwired"
_CAT_ORDER = {CAT_TRUNK: 0, CAT_MTP: 1, CAT_UNWIRED: 2}

_SRC_EXPERT_RE = re.compile(
    r"^(?P<root>model\.language_model\.|mtp\.)layers\.(?P<l>\d+)\.mlp\.experts\.(?P<e>\d+)\."
    r"(?P<proj>gate_proj|up_proj|down_proj)\.weight$")
_NVFP4_EXPERT_RE = re.compile(
    r"^(?P<root>model\.language_model\.|mtp\.)layers\.(?P<l>\d+)\.mlp\.experts\."
    r"(?P<proj>gate_proj|up_proj|down_proj)\.nvfp4$")
_FP8_DENSE_LAYER_RE = re.compile(
    r"^model\.language_model\.layers\.\d+\.(?:"
    r"linear_attn\.(?:in_proj_qkv|in_proj_z|out_proj)"
    r"|self_attn\.(?:q_proj|k_proj|v_proj|o_proj|indexer\.index_qk_proj)"
    r"|(?:attn|mlp)_hyper_connection\.input_mix_weight_(?:down|up)"
    r")\.weight$")
_FP8_DENSE_MIXER_NAMES = frozenset((
    LM_ROOT + "hyper_connection_mixer.input_mix_weight_down.weight",
    LM_ROOT + "hyper_connection_mixer.input_mix_weight_up.weight",
))

# Source expert dtypes accepted with QuantKind::None (dense float experts), element size in bytes.
_DENSE_EXPERT_DTYPES = {df.DTypeId.BF16: 2, df.DTypeId.F16: 2, df.DTypeId.F32: 4}


# ---------------------------------------------------------------------------
# Canonical names + byte math (C++ and Python must agree 100%)
# ---------------------------------------------------------------------------
def nvfp4_expert_tensor_name(layer: int, proj: str, *, mtp: bool = False) -> str:
    """`model.language_model.layers.{i}.mlp.experts.{proj}.nvfp4` (or `mtp.layers.{i}...`)."""
    if proj not in NVFP4_PROJS:
        raise ValueError(f"proj {proj!r} not in {NVFP4_PROJS}")
    if layer < 0:
        raise ValueError("layer must be >= 0")
    return f"{MTP_ROOT if mtp else LM_ROOT}layers.{int(layer)}.mlp.experts.{proj}{NVFP4_EXPERT_SUFFIX}"


def parse_nvfp4_expert_tensor_name(name: str) -> tuple[bool, int, str] | None:
    """Inverse of `nvfp4_expert_tensor_name`: `(is_mtp, layer, proj)` or None."""
    m = _NVFP4_EXPERT_RE.match(name)
    if not m:
        return None
    return m.group("root") == MTP_ROOT, int(m.group("l")), m.group("proj")


def source_expert_tensor_name(layer: int, expert: int, proj: str, *, mtp: bool = False) -> str:
    """Per-expert source name (`...layers.{i}.mlp.experts.{e}.{proj}.weight`)."""
    if proj not in NVFP4_PROJS:
        raise ValueError(f"proj {proj!r} not in {NVFP4_PROJS}")
    return f"{MTP_ROOT if mtp else LM_ROOT}layers.{int(layer)}.mlp.experts.{int(expert)}.{proj}.weight"


def is_trunk_fp8_dense_tensor(name: str) -> bool:
    """True iff `name` is one of the trunk dense projections quantized to `FP8_PerRow` by `--fp8-dense`."""
    return name in _FP8_DENSE_MIXER_NAMES or bool(_FP8_DENSE_LAYER_RE.match(name))


def _check_enk(E: int, N: int, K: int) -> None:
    if E < 1 or N < 1 or K < NVFP4_GROUP or K % NVFP4_GROUP:
        raise ValueError(f"NVFP4 stack needs E >= 1, N >= 1, K % {NVFP4_GROUP} == 0; got E={E} N={N} K={K}")


def nvfp4_data_bytes(E: int, N: int, K: int) -> int:
    """Packed E2M1 payload bytes: `E * N * K / 2`."""
    _check_enk(E, N, K)
    return E * N * (K // 2)


def nvfp4_block_scale_bytes(E: int, N: int, K: int) -> int:
    """E4M3 block-16 scale bytes: `E * N * K / 16`."""
    _check_enk(E, N, K)
    return E * N * (K // NVFP4_GROUP)


def nvfp4_tensor_scale_offset(E: int, N: int, K: int) -> int:
    """Byte offset of the F32 `[E]` tensor scales inside the aux companion (16 B aligned)."""
    return df.align_up(nvfp4_block_scale_bytes(E, N, K), NVFP4_AUX_ALIGN)


def nvfp4_aux_bytes(E: int, N: int, K: int) -> int:
    """`align_up(E * N * K / 16, 16) + 4 * E`."""
    return nvfp4_tensor_scale_offset(E, N, K) + 4 * E


# ---------------------------------------------------------------------------
# Quantization
# ---------------------------------------------------------------------------
def _nan_e4m3(codes: np.ndarray) -> int:
    return int(np.count_nonzero((np.asarray(codes, dtype=np.uint8) & np.uint8(0x7F)) == np.uint8(0x7F)))


def _quantize_refined(w: np.ndarray, calibrated: bool) -> tuple[np.ndarray, np.ndarray, np.float32]:
    """L1 search over E4M3 block-scale codes {c6, c4, c6 +- 1, c4 +- 1} (exactly dtypes' metric + tie order)."""
    n, k = w.shape
    amax = float(np.max(np.abs(w)))
    gs = np.float32(amax / dt.NVFP4_OUTER_DEN if amax > 0.0 else 1.0)
    blocks = w.reshape(n, k // NVFP4_GROUP, NVFP4_GROUP)
    bmax = np.max(np.abs(blocks), axis=2)
    c6 = dt.f32_to_fp8_e4m3((bmax / np.float32(6.0)) / gs).astype(np.int16)
    cands = [c6]
    if calibrated:
        c4 = dt.f32_to_fp8_e4m3((bmax / np.float32(4.0)) / gs).astype(np.int16)
        cands += [c4, c6 - 1, c6 + 1, c4 - 1, c4 + 1]
    else:
        cands += [c6 - 1, c6 + 1]
    best_c = best_q = best_err = None
    for c in cands:
        cu = np.clip(c, 0, 126).astype(np.uint8)  # bmax >= 0: sign-free codes, 126 == 448.0, never NaN
        sd = dt.fp8_e4m3_to_f32(cu) * gs
        pos = sd[..., None] > 0.0
        q = np.where(pos, dt.f32_to_fp4_e2m1(blocks / np.where(pos, sd[..., None], np.float32(1.0))), np.uint8(0))
        err = np.sum(np.abs(blocks - dt.fp4_e2m1_to_f32(q) * sd[..., None]), axis=2)
        if best_err is None:
            best_c, best_q, best_err = cu, q, err
            continue
        better = err < best_err  # strict: earlier candidates win ties (c6 before c4, like dtypes)
        best_c = np.where(better, cu, best_c)
        best_q = np.where(better[..., None], q, best_q)
        best_err = np.where(better, err, best_err)
    return dt.pack_e2m1_pairs(best_q.reshape(n, k)), best_c.astype(np.uint8), gs


def quantize_expert_nvfp4(
    w_f32: np.ndarray, *, calibrated: bool = True, refine: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.float32]:
    """Quantize one expert `[N, K]` (`K % 16 == 0`) to two-level NVFP4.

    Returns `(packed u8 [N, K/2], block_scales E4M3 u8 [N, K/16], s_tensor f32)` with
    `w_hat = s_tensor * (e4m3(block) * e2m1(q))`.  `calibrated=True` == `dtypes.quantize_nvfp4(fouroversix_mae=True)`
    bit-for-bit; `refine=True` adds the +-1 E4M3 code search.
    """
    w = np.asarray(w_f32, dtype=np.float32)
    if w.ndim != 2 or w.shape[0] < 1 or w.shape[1] < NVFP4_GROUP or w.shape[1] % NVFP4_GROUP:
        raise ValueError(f"expected 2D [N, K] with K % {NVFP4_GROUP} == 0, got {w.shape}")
    if not np.all(np.isfinite(w)):
        raise ValueError("non-finite weight values cannot be quantized to NVFP4")
    if refine:
        packed, sc, gs = _quantize_refined(w, calibrated)
    else:
        packed, sc, gs = dt.quantize_nvfp4(w, fouroversix_mae=calibrated)
    packed = np.ascontiguousarray(packed, dtype=np.uint8)
    sc = np.ascontiguousarray(sc, dtype=np.uint8)
    if _nan_e4m3(sc):
        raise AssertionError("NVFP4 block scales contain E4M3 NaN codes (0x7F/0xFF)")
    gs = np.float32(gs)
    if not (np.isfinite(gs) and gs > 0.0):
        raise AssertionError(f"invalid NVFP4 tensor scale {gs!r}")
    return packed, sc, gs


def dequantize_expert_nvfp4(
    packed_u8: np.ndarray, block_e4m3_u8: np.ndarray, tensor_scale_f32: float | np.ndarray,
) -> np.ndarray:
    """Exact NVFP4 dequant: `[..., N, K/2]` + `[..., N, K/16]` + scalar or `[E]` tensor scale -> F32 `[..., N, K]`."""
    p = np.asarray(packed_u8, dtype=np.uint8)
    b = np.asarray(block_e4m3_u8, dtype=np.uint8)
    if p.ndim < 2 or p.shape[:-1] != b.shape[:-1] or p.shape[-1] * 2 != b.shape[-1] * NVFP4_GROUP:
        raise ValueError(f"packed {p.shape} and block scales {b.shape} disagree (K/2 vs K/16)")
    if _nan_e4m3(b):
        raise ValueError("block scales contain E4M3 NaN codes")
    vals = dt.fp4_e2m1_to_f32(dt.unpack_e2m1_pairs(p))
    prod = vals * np.repeat(dt.fp8_e4m3_to_f32(b), NVFP4_GROUP, axis=-1)  # exact in F32
    ts = np.asarray(tensor_scale_f32, dtype=np.float32)
    if ts.ndim == 0:
        return (prod * ts).astype(np.float32)
    if p.ndim != 3 or ts.shape != (p.shape[0],):
        raise ValueError(f"per-expert tensor scales {ts.shape} need a 3D [E, N, K/2] input, got {p.shape}")
    return (prod * ts[:, None, None]).astype(np.float32)


def pack_nvfp4_aux(block_scales: np.ndarray, tensor_scales: np.ndarray) -> bytes:
    """`E4M3 u8 [E, N, K/16]` | zero pad to 16 B | `f32 [E]` (little-endian)."""
    b = np.ascontiguousarray(block_scales, dtype=np.uint8)
    t = np.ascontiguousarray(tensor_scales, dtype=np.float32).reshape(-1)
    if b.ndim != 3 or t.shape != (b.shape[0],):
        raise ValueError(f"expected block scales [E, N, K/16] and tensor scales [E], got {b.shape} / {t.shape}")
    if _nan_e4m3(b):
        raise ValueError("block scales contain E4M3 NaN codes")
    raw = b.tobytes()
    pad = df.align_up(len(raw), NVFP4_AUX_ALIGN) - len(raw)
    return raw + b"\x00" * pad + t.astype("<f4").tobytes()


def unpack_nvfp4_aux(aux: bytes, E: int, N: int, K: int) -> tuple[np.ndarray, np.ndarray]:
    """Inverse of `pack_nvfp4_aux`: `(block_scales u8 [E, N, K/16], tensor_scales f32 [E])`."""
    want = nvfp4_aux_bytes(E, N, K)
    if len(aux) != want:
        raise ValueError(f"aux is {len(aux)} B, expected {want} for E={E} N={N} K={K}")
    sb = nvfp4_block_scale_bytes(E, N, K)
    off = nvfp4_tensor_scale_offset(E, N, K)
    blocks = np.frombuffer(aux, dtype=np.uint8, count=sb).reshape(E, N, K // NVFP4_GROUP).copy()
    scales = np.frombuffer(aux, dtype="<f4", count=E, offset=off).astype(np.float32)
    return blocks, scales


def dequantize_fp8_block128(codes_u8: np.ndarray, scale_inv: np.ndarray, block: int = FP8_BLOCK) -> np.ndarray:
    """`fp8_e4m3(codes) * kron(scale_inv, ones(block, block))` in F32 (`[N, K]`, `N % block == K % block == 0`)."""
    c = np.asarray(codes_u8, dtype=np.uint8)
    s = np.asarray(scale_inv, dtype=np.float32)
    N, K = c.shape
    if N % block or K % block or s.shape != (N // block, K // block):
        raise ValueError(f"FP8_Block128: codes {c.shape} / scale_inv {s.shape} inconsistent")
    w = dt.fp8_e4m3_to_f32(c).reshape(N // block, block, K // block, block) * s[:, None, :, None]
    return w.reshape(N, K)


def quantize_dense_fp8_per_row(w_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-row FP8 E4M3 quantization matching `qw4_head_screen_quant`:
    `scale = max(amax / 448.0, 1e-30)` (F32 `[N]`), `q = e4m3_satfinite(w / scale[:, None])` (U8 `[N, K]`).
    """
    w = np.asarray(w_f32, dtype=np.float32)
    if w.ndim != 2 or w.shape[0] < 1 or w.shape[1] < 1:
        raise ValueError(f"expected non-empty 2D [N, K], got {w.shape}")
    if not np.all(np.isfinite(w)):
        raise ValueError("non-finite weight values cannot be quantized to FP8_PerRow")
    amax = np.max(np.abs(w), axis=1)
    scale = np.maximum(
        (amax.astype(np.float64) / dt.FP8_E4M3_MAX).astype(np.float32),
        np.float32(FP8_PER_ROW_MIN_SCALE),
    )
    q = dt.f32_to_fp8_e4m3(w / scale[:, None])
    q = np.ascontiguousarray(q, dtype=np.uint8)
    scale = np.ascontiguousarray(scale, dtype=np.float32)
    if _nan_e4m3(q):
        raise AssertionError("FP8_PerRow codes contain E4M3 NaN codes (0x7F/0xFF)")
    if not (np.all(np.isfinite(scale)) and np.all(scale > 0.0)):
        raise AssertionError("invalid FP8_PerRow row scales")
    return q, scale


def dequantize_dense_fp8_per_row(codes_u8: np.ndarray, row_scale_f32: np.ndarray) -> np.ndarray:
    """Exact per-row FP8 E4M3 dequant: `e4m3(codes[n, k]) * row_scale[n]` in F32 (`[N, K]`)."""
    c = np.asarray(codes_u8, dtype=np.uint8)
    s = np.asarray(row_scale_f32, dtype=np.float32)
    if c.ndim != 2 or s.ndim != 1 or c.shape[0] != s.shape[0]:
        raise ValueError(f"FP8_PerRow: codes {c.shape} and row_scale {s.shape} disagree")
    if _nan_e4m3(c):
        raise ValueError("FP8_PerRow codes contain E4M3 NaN codes")
    return (dt.fp8_e4m3_to_f32(c) * s[:, None]).astype(np.float32)


# ---------------------------------------------------------------------------
# Plan
# ---------------------------------------------------------------------------
class _Extent:
    """Sized placeholder for `stator_format._layout_slab` (only `len()` / truthiness are used)."""

    __slots__ = ("n", "src_offset")

    def __init__(self, n: int, src_offset: int | None = None) -> None:
        self.n = int(n)
        self.src_offset = src_offset  # absolute offset in the input file (verbatim copies)

    def __len__(self) -> int:
        return self.n

    def __bool__(self) -> bool:
        return self.n > 0


@dataclass
class ExpertStack:
    """One `(root, layer, proj)` group of E source experts -> one `.nvfp4` stacked tensor."""

    name: str
    is_mtp: bool
    layer: int
    proj: str
    E: int
    N: int
    K: int
    sources: list[df.StatorTensorDesc]  # e-ordered source descriptors (wired slab)

    @property
    def data_bytes(self) -> int:
        return nvfp4_data_bytes(self.E, self.N, self.K)

    @property
    def aux_bytes(self) -> int:
        return nvfp4_aux_bytes(self.E, self.N, self.K)

    @property
    def source_bytes(self) -> int:
        return sum(d.byte_length + d.aux_bytes for d in self.sources)


@dataclass
class Fp8DensePlan:
    """One trunk dense projection to convert to `QuantKind::FP8_PerRow` (`FP8_E4M3 [N, K]` + F32 `[N]` aux)."""

    name: str
    N: int
    K: int
    src_desc: df.StatorTensorDesc

    @property
    def data_bytes(self) -> int:
        return self.N * self.K

    @property
    def aux_bytes(self) -> int:
        return self.N * 4

    @property
    def source_bytes(self) -> int:
        return self.src_desc.byte_length + self.src_desc.aux_bytes


@dataclass
class PlannedOut:
    tensor: df.TensorInput            # data / aux are `_Extent`s
    category: str
    stack: ExpertStack | None = None
    fp8_dense: Fp8DensePlan | None = None
    src_desc: df.StatorTensorDesc | None = None


@dataclass
class RequantPlan:
    input_path: Path
    header: df.StatorHeader
    src_descs: list[df.StatorTensorDesc]
    src_meta: dict[str, Any] | None
    outputs: list[PlannedOut]
    include_mtp: bool
    fp8_dense: bool = False
    excluded: list[df.StatorTensorDesc] = field(default_factory=list)

    @property
    def tensor_inputs(self) -> list[df.TensorInput]:
        return [o.tensor for o in self.outputs]

    @property
    def stacks(self) -> list[ExpertStack]:
        return [o.stack for o in self.outputs if o.stack is not None]

    @property
    def fp8_dense_plans(self) -> list[Fp8DensePlan]:
        return [o.fp8_dense for o in self.outputs if o.fp8_dense is not None]

    @property
    def excluded_bytes(self) -> int:
        return sum(d.byte_length + d.aux_bytes for d in self.excluded)


def _validate_source_expert(d: df.StatorTensorDesc) -> tuple[int, int]:
    if len(d.shape) != 2:
        raise AssertionError(f"{d.name}: routed expert must be 2D [N, K], got {tuple(d.shape)}")
    N, K = (int(x) for x in d.shape)
    if K % NVFP4_GROUP or N < 1:
        raise AssertionError(f"{d.name}: NVFP4 needs K % {NVFP4_GROUP} == 0, got {(N, K)}")
    if d.tensor_flags & df.TensorFlags.UNWIRED:
        raise AssertionError(f"{d.name}: routed experts must live in the wired slab")
    if d.quant_kind == df.QuantKind.FP8_BLOCK128:
        if d.dtype != df.DTypeId.FP8_E4M3 or d.group_size != FP8_BLOCK:
            raise AssertionError(f"{d.name}: FP8_Block128 needs dtype FP8_E4M3 / group_size 128")
        if d.layout_flags != df.TensorLayoutFlags.ROW_MAJOR:
            raise AssertionError(f"{d.name}: unsupported FP8_Block128 layout_flags {d.layout_flags}")
        if N % FP8_BLOCK or K % FP8_BLOCK:
            raise AssertionError(f"{d.name}: FP8_Block128 requires N % 128 == K % 128 == 0, got {(N, K)}")
        if d.byte_length != N * K or d.aux_bytes != (N // FP8_BLOCK) * (K // FP8_BLOCK) * 4:
            raise AssertionError(f"{d.name}: FP8_Block128 byte_length/aux_bytes inconsistent with {(N, K)}")
    elif d.quant_kind == df.QuantKind.NONE and d.dtype in _DENSE_EXPERT_DTYPES:
        if d.byte_length != N * K * _DENSE_EXPERT_DTYPES[d.dtype] or d.aux_bytes:
            raise AssertionError(f"{d.name}: dense expert byte_length inconsistent with {(N, K)}")
        if d.layout_flags != df.TensorLayoutFlags.ROW_MAJOR:
            raise AssertionError(f"{d.name}: unsupported layout_flags {d.layout_flags}")
    else:
        raise AssertionError(f"{d.name}: unsupported routed-expert encoding dtype={d.dtype} quant={d.quant_kind}")
    return N, K


def _validate_source_dense(d: df.StatorTensorDesc) -> tuple[int, int]:
    if len(d.shape) != 2:
        raise AssertionError(f"{d.name}: FP8_PerRow target must be 2D [N, K], got {tuple(d.shape)}")
    N, K = (int(x) for x in d.shape)
    if N < 1 or K < 1:
        raise AssertionError(f"{d.name}: FP8_PerRow target needs N >= 1, K >= 1, got {(N, K)}")
    if d.tensor_flags & df.TensorFlags.UNWIRED:
        raise AssertionError(f"{d.name}: FP8_PerRow target must live in the wired slab")
    if d.quant_kind == df.QuantKind.FP8_BLOCK128:
        if d.dtype != df.DTypeId.FP8_E4M3 or d.group_size != FP8_BLOCK:
            raise AssertionError(f"{d.name}: FP8_Block128 needs dtype FP8_E4M3 / group_size 128")
        if d.layout_flags != df.TensorLayoutFlags.ROW_MAJOR:
            raise AssertionError(f"{d.name}: unsupported FP8_Block128 layout_flags {d.layout_flags}")
        if N % FP8_BLOCK or K % FP8_BLOCK:
            raise AssertionError(f"{d.name}: FP8_Block128 requires N % 128 == K % 128 == 0, got {(N, K)}")
        if d.byte_length != N * K or d.aux_bytes != (N // FP8_BLOCK) * (K // FP8_BLOCK) * 4:
            raise AssertionError(f"{d.name}: FP8_Block128 byte_length/aux_bytes inconsistent with {(N, K)}")
    elif d.quant_kind == df.QuantKind.NONE and d.dtype in _DENSE_EXPERT_DTYPES:
        if d.byte_length != N * K * _DENSE_EXPERT_DTYPES[d.dtype] or d.aux_bytes:
            raise AssertionError(f"{d.name}: dense projection byte_length inconsistent with {(N, K)}")
        if d.layout_flags != df.TensorLayoutFlags.ROW_MAJOR:
            raise AssertionError(f"{d.name}: unsupported layout_flags {d.layout_flags}")
    else:
        raise AssertionError(f"{d.name}: unsupported dense projection encoding dtype={d.dtype} quant={d.quant_kind}")
    return N, K


def plan_requant(
    input_path: str | os.PathLike[str], *, include_mtp: bool = True, fp8_dense: bool = False,
) -> RequantPlan:
    """Read header + tensor table + JSON (no payload I/O) and plan the NVFP4 output bundle."""
    input_path = Path(input_path)
    h = df.read_bundle_header(input_path)
    if not h.is_v2:
        raise ValueError(f"{input_path}: requant_nvfp4 needs a v2 bundle (format_version {h.format_version})")
    if h.family != df.ModelFamily.QWEN4:
        raise ValueError(f"{input_path}: model_family {h.model_family} is not Qwen4")
    if h.weight_tier in (WEIGHT_TIER_NVFP4_G16, WEIGHT_TIER_NVFP4_FP8D):
        raise ValueError(f"{input_path}: bundle is already NVFP4 (weight_tier {h.weight_tier})")
    size = os.path.getsize(input_path)
    if size < h.total_file_bytes:
        raise ValueError(f"{input_path}: truncated ({size} < total_file_bytes {h.total_file_bytes})")
    descs = df.read_tensor_table(input_path, h)
    meta = df.read_json_meta(input_path, h)
    if meta is not None and meta.get("family", "qwen4") != "qwen4":
        raise ValueError(f"{input_path}: JSON family {meta.get('family')!r} is not qwen4")
    dims = (meta or {}).get("dims") or {}
    e_expected = dims.get("num_experts")

    groups: dict[tuple[str, int, str], dict[int, df.StatorTensorDesc]] = {}
    outputs: list[PlannedOut] = []
    excluded: list[df.StatorTensorDesc] = []
    seen: set[str] = set()
    for d in descs:
        if d.name in seen:
            raise ValueError(f"duplicate tensor name {d.name!r}")
        seen.add(d.name)
        if d.name.endswith(NVFP4_EXPERT_SUFFIX) or d.quant_kind in (df.QuantKind.NVFP4_G16, df.QuantKind.NVFP4_AWQ_GPTQ):
            raise ValueError(f"{input_path}: {d.name} is already NVFP4")
        is_unwired = bool(d.tensor_flags & df.TensorFlags.UNWIRED)
        is_mtp = d.name.startswith(MTP_ROOT) or bool(d.tensor_flags & df.TensorFlags.MTP_MODULE)
        if is_mtp and not include_mtp:
            excluded.append(d)
            continue
        m = _SRC_EXPERT_RE.match(d.name)
        if m:
            key = (m.group("root"), int(m.group("l")), m.group("proj"))
            g = groups.setdefault(key, {})
            g[int(m.group("e"))] = d
            continue
        base = h.unwired_data_offset if is_unwired else h.data_offset
        slab = h.unwired_data_bytes if is_unwired else h.data_bytes
        if d.data_offset + d.byte_length > slab or (d.aux_bytes and d.aux_offset + d.aux_bytes > slab):
            raise ValueError(f"{d.name}: payload exceeds its slab")
        if fp8_dense and not is_unwired and not is_mtp and is_trunk_fp8_dense_tensor(d.name):
            N, K = _validate_source_dense(d)
            fd = Fp8DensePlan(d.name, N, K, d)
            ti = df.TensorInput(
                name=d.name, dtype=df.DTypeId.FP8_E4M3, quant_kind=df.QuantKind.FP8_PER_ROW, shape=(N, K),
                data=_Extent(fd.data_bytes), aux=_Extent(fd.aux_bytes),  # type: ignore[arg-type]
                layout_flags=df.TensorLayoutFlags.ROW_MAJOR, group_size=0, scalar_scale=1.0,
                tensor_flags=d.tensor_flags,
            )
            outputs.append(PlannedOut(ti, CAT_TRUNK, fp8_dense=fd, src_desc=d))
            continue
        ti = df.TensorInput(
            name=d.name, dtype=d.dtype, quant_kind=d.quant_kind, shape=tuple(d.shape),
            data=_Extent(d.byte_length, base + d.data_offset),  # type: ignore[arg-type]
            aux=_Extent(d.aux_bytes, base + d.aux_offset) if d.aux_bytes else None,  # type: ignore[arg-type]
            layout_flags=d.layout_flags, group_size=d.group_size, scalar_scale=d.scalar_scale,
            tensor_flags=d.tensor_flags, checksum_xxh64=d.checksum_xxh64,
        )
        cat = CAT_UNWIRED if is_unwired else (CAT_MTP if is_mtp else CAT_TRUNK)
        outputs.append(PlannedOut(ti, cat, src_desc=d))

    for (root, layer, proj), by_e in groups.items():
        E = len(by_e)
        if sorted(by_e) != list(range(E)):
            raise AssertionError(f"{root}layers.{layer} {proj}: experts not contiguous 0..E-1: {sorted(by_e)[:8]}")
        if e_expected is not None and E != int(e_expected):
            raise AssertionError(f"{root}layers.{layer} {proj}: {E} experts != dims.num_experts {e_expected}")
        srcs = [by_e[e] for e in range(E)]
        N, K = _validate_source_expert(srcs[0])
        ref = srcs[0]
        if ref.data_offset + ref.byte_length > h.data_bytes or ref.aux_offset + ref.aux_bytes > h.data_bytes:
            raise ValueError(f"{ref.name}: payload exceeds the wired slab")
        for d in srcs[1:]:
            _validate_source_expert(d)
            if (tuple(d.shape), d.dtype, d.quant_kind, d.group_size) != (tuple(ref.shape), ref.dtype, ref.quant_kind, ref.group_size):
                raise AssertionError(f"{d.name}: expert encoding/shape differs from expert 0")
            if d.data_offset + d.byte_length > h.data_bytes or d.aux_offset + d.aux_bytes > h.data_bytes:
                raise ValueError(f"{d.name}: payload exceeds the wired slab")
        is_mtp = root == MTP_ROOT
        name = nvfp4_expert_tensor_name(layer, proj, mtp=is_mtp)
        st = ExpertStack(name, is_mtp, layer, proj, E, N, K, srcs)
        ti = df.TensorInput(
            name=name, dtype=df.DTypeId.FP4_E2M1_PACKED, quant_kind=df.QuantKind.NVFP4_G16, shape=(E, N, K),
            data=_Extent(st.data_bytes), aux=_Extent(st.aux_bytes),  # type: ignore[arg-type]
            layout_flags=df.TensorLayoutFlags.ROW_MAJOR, group_size=NVFP4_GROUP, scalar_scale=1.0,
            tensor_flags=df.TensorFlags.MTP_MODULE if is_mtp else df.TensorFlags.NONE,
        )
        outputs.append(PlannedOut(ti, CAT_MTP if is_mtp else CAT_TRUNK, stack=st))

    outputs.sort(key=lambda o: (_CAT_ORDER[o.category], pq.natural_key(o.tensor.name)))
    for o in outputs:
        if len(o.tensor.name.encode()) >= df.STATOR_NAME_MAX:
            raise AssertionError(f"tensor name too long: {o.tensor.name}")
    return RequantPlan(input_path, h, descs, meta, outputs, include_mtp, fp8_dense=fp8_dense, excluded=excluded)


# ---------------------------------------------------------------------------
# Byte report + metadata
# ---------------------------------------------------------------------------
def byte_report(plan: RequantPlan, lay: pq.BundleLayout | None = None) -> dict[str, Any]:
    lay = lay or pq.compute_layout(plan.tensor_inputs, 0)
    raw = {CAT_TRUNK: 0, CAT_MTP: 0, CAT_UNWIRED: 0}
    counts = {CAT_TRUNK: 0, CAT_MTP: 0, CAT_UNWIRED: 0}
    for o in plan.outputs:
        t = o.tensor
        raw[o.category] += len(t.data) + (len(t.aux) if t.aux else 0)
        counts[o.category] += 1
    mtp_descs = [d for d in lay.descs if d.tensor_flags & df.TensorFlags.MTP_MODULE]
    trunk_descs = [d for d in lay.descs if not d.tensor_flags & (df.TensorFlags.MTP_MODULE | df.TensorFlags.UNWIRED)]
    mtp_start = min((d.data_offset for d in mtp_descs), default=None)
    trunk_end = max((max(d.data_offset + d.byte_length, d.aux_offset + d.aux_bytes) for d in trunk_descs), default=0)
    if mtp_start is not None and mtp_start < trunk_end:
        raise AssertionError("MTP tensors are not trailing in the wired slab")
    stacks = plan.stacks
    fp8_denses = plan.fp8_dense_plans
    nv_data = sum(s.data_bytes for s in stacks)
    nv_aux = sum(s.aux_bytes for s in stacks)
    nv_tscale = sum(4 * s.E for s in stacks)
    nv_bscale = sum(nvfp4_block_scale_bytes(s.E, s.N, s.K) for s in stacks)
    tensors_rep: dict[str, int] = {
        "bundle": len(plan.outputs), "trunk": counts[CAT_TRUNK], "mtp": counts[CAT_MTP],
        "unwired": counts[CAT_UNWIRED], "nvfp4_stacked": len(stacks),
        "nvfp4_stacked_mtp": sum(s.is_mtp for s in stacks),
        "verbatim": len(plan.outputs) - len(stacks) - len(fp8_denses),
        "source_experts": sum(s.E for s in stacks), "excluded_mtp": len(plan.excluded),
    }
    requant_rep: dict[str, int] = {
        "source_routed_bytes": sum(s.source_bytes for s in stacks),
        "nvfp4_data_bytes": nv_data, "nvfp4_aux_bytes": nv_aux,
        "nvfp4_block_scale_bytes": nv_bscale, "nvfp4_tensor_scale_bytes": nv_tscale,
    }
    if plan.fp8_dense:
        tensors_rep["fp8_dense"] = len(fp8_denses)
        requant_rep.update({
            "source_fp8_dense_bytes": sum(f.source_bytes for f in fp8_denses),
            "fp8_dense_data_bytes": sum(f.data_bytes for f in fp8_denses),
            "fp8_dense_aux_bytes": sum(f.aux_bytes for f in fp8_denses),
        })
    rep: dict[str, Any] = {
        "raw_bytes": {
            "wired_trunk": raw[CAT_TRUNK], "wired_mtp": raw[CAT_MTP], "wired_total": raw[CAT_TRUNK] + raw[CAT_MTP],
            "unwired": raw[CAT_UNWIRED], "excluded_mtp": plan.excluded_bytes,
        },
        "slab_bytes": {
            "wired_cursor": lay.wired_cursor, "wired_slab": lay.data_bytes, "unwired_cursor": lay.unwired_cursor,
            "unwired_slab": lay.unwired_data_bytes, "mtp_wired_offset": mtp_start,
            "mtp_wired_bytes": (lay.wired_cursor - mtp_start) if mtp_start is not None else 0,
            "trunk_wired_end": trunk_end,
        },
        "tensors": tensors_rep,
        "requant": requant_rep,
    }
    rep["gib"] = {k: v / 2**30 for k, v in rep["raw_bytes"].items()}
    return rep


def build_metadata(plan: RequantPlan, rep: Mapping[str, Any], *, calibrated: bool = True, refine: bool = False,
                   git_sha: str | None = None) -> dict[str, Any]:
    """Source JSON with `/quant`, `/mtp`, `/bytes`, `/packer` updated; every other key preserved verbatim."""
    meta: dict[str, Any] = copy.deepcopy(plan.src_meta) if plan.src_meta else {
        "schema": pq.BUNDLE_SCHEMA_V2, "family": "qwen4", "family_config_version": 1}
    quant = dict(meta.get("quant") or {})
    src_routed = quant.get("routed_moe")
    src_dense = quant.get("dense")
    calib = ("fouroversix_mae" if calibrated else "rtn_bmax_div_6") + ("+e4m3_pm1_l1_refine" if refine else "")
    quant.update({
        "routed_moe": NVFP4_QUANT_TAG, "mtp_routed_moe": NVFP4_QUANT_TAG, "nvfp4_stacked": True,
        "nvfp4_group_size": NVFP4_GROUP, "nvfp4_expert_tensor_suffix": NVFP4_EXPERT_SUFFIX,
        "nvfp4_aux_layout": NVFP4_AUX_LAYOUT, "nvfp4_aux_align": NVFP4_AUX_ALIGN,
        "nvfp4_block_scale": "e4m3fn", "nvfp4_tensor_scale": "f32_per_expert_amax_div_2688",
        "nvfp4_dequant": "s_tensor[e] * (e4m3(s_block[e,n,k//16]) * e2m1(q[e,n,k]))",
        "nvfp4_nibble_order": "low=even_k,high=odd_k", "nvfp4_projs": list(NVFP4_PROJS),
        "nvfp4_calibration": calib, "nvfp4_source_routed_moe": src_routed,
    })
    if plan.fp8_dense:
        quant.update({
            "dense": FP8_PER_ROW_QUANT_TAG,
            "weight_tier": WEIGHT_TIER_NVFP4_FP8D,
            "fp8_dense": True,
            "fp8_dense_scale": "f32_per_row_max_amax_div_448_1e-30",
            "fp8_dense_dequant": "e4m3(q[n,k]) * row_scale[n]",
            "fp8_dense_source_dense": src_dense,
            "fp8_dense_tensors": rep["tensors"]["fp8_dense"],
        })
    meta["quant"] = quant
    sb, nt = rep["slab_bytes"], rep["tensors"]
    mtp = dict(meta.get("mtp") or {})
    mtp.update({"included": bool(plan.include_mtp and nt["mtp"] > 0), "tensors": nt["mtp"],
                "wired_offset": sb["mtp_wired_offset"], "wired_bytes": sb["mtp_wired_bytes"]})
    mtp.setdefault("layer_types", [])
    meta["mtp"] = mtp
    bytes_ = dict(meta.get("bytes") or {})
    raw = dict(bytes_.get("raw") or {})
    src_excluded = int(raw.get("excluded_mtp", 0) or 0)
    raw.update({k: rep["raw_bytes"][k] for k in ("wired_trunk", "wired_mtp", "wired_total", "unwired")})
    raw["excluded_mtp"] = src_excluded + rep["raw_bytes"]["excluded_mtp"]
    bytes_["raw"] = raw
    bytes_["requant"] = dict(rep["requant"])
    meta["bytes"] = bytes_
    src_packer = meta.get("packer") or {}
    packer_meta: dict[str, Any] = {
        "tool": TOOL, "git_sha": git_sha or pq._git_sha(),
        "source_tool": src_packer.get("tool"), "source_git_sha": src_packer.get("git_sha"),
        "source_weight_tier": int(plan.header.weight_tier),
    }
    if plan.fp8_dense:
        packer_meta["weight_tier"] = WEIGHT_TIER_NVFP4_FP8D
    meta["packer"] = packer_meta
    return meta


# ---------------------------------------------------------------------------
# Streaming writer
# ---------------------------------------------------------------------------
def _read_exact(f, off: int, n: int) -> bytes:
    f.seek(off)
    b = f.read(n)
    if len(b) != n:
        raise IOError(f"short read at {off}: {len(b)} < {n}")
    return b


def read_source_expert(f, header: df.StatorHeader, d: df.StatorTensorDesc) -> np.ndarray:
    """Dequantize one source expert descriptor to F32 `[N, K]` (FP8_Block128 or dense float)."""
    N, K = (int(x) for x in d.shape)
    raw = _read_exact(f, header.data_offset + d.data_offset, d.byte_length)
    if d.quant_kind == df.QuantKind.FP8_BLOCK128:
        codes = np.frombuffer(raw, dtype=np.uint8).reshape(N, K)
        nan = _nan_e4m3(codes)
        if nan:
            raise AssertionError(f"{d.name}: {nan} E4M3 NaN codes (0x7F/0xFF) in source expert")
        sinv = np.frombuffer(_read_exact(f, header.data_offset + d.aux_offset, d.aux_bytes), dtype="<f4")
        w = dequantize_fp8_block128(codes, sinv.reshape(N // FP8_BLOCK, K // FP8_BLOCK))
    elif d.dtype == df.DTypeId.BF16:
        w = dt.bf16_u16_to_f32(np.frombuffer(raw, dtype="<u2")).reshape(N, K)
    elif d.dtype == df.DTypeId.F16:
        w = np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(N, K)
    else:
        w = np.frombuffer(raw, dtype="<f4").astype(np.float32).reshape(N, K)
    if not np.all(np.isfinite(w)):
        raise AssertionError(f"{d.name}: non-finite dequantized source weights")
    return w


def _copy_extent(src, dst, src_off: int, dst_off: int, n: int, buf: memoryview, hasher, nan_check: bool,
                 stats: dict[str, int]) -> int:
    src.seek(src_off)
    dst.seek(dst_off)
    left, nan, chunks = n, 0, 0
    while left:
        k = min(len(buf), left)
        mv = buf[:k]
        got = src.readinto(mv)
        if got != k:
            raise IOError(f"short read at {src_off + n - left}: {got} < {k}")
        dst.write(mv)
        if hasher is not None:
            hasher.update(mv)
        if nan_check:
            nan += ple_pack.fp8_nan_count(mv)
        left -= k
        chunks += 1
        stats["max_chunk_bytes"] = max(stats["max_chunk_bytes"], k)
    stats["copy_chunks"] += chunks
    stats["copied_bytes"] += n
    return nan if nan_check else chunks


def _quantize_dense_stream(
    src,
    dst,
    src_h: df.StatorHeader,
    fd: Fp8DensePlan,
    dst_data_off: int,
    dst_aux_off: int,
    chunk_bytes: int,
    hasher,
    stats: dict[str, int],
) -> None:
    """Stream one trunk dense projection to `FP8_PerRow` (`U8 [N, K]` + F32 `[N]` aux) in row chunks."""
    sd = fd.src_desc
    N, K = fd.N, fd.K
    if sd.quant_kind == df.QuantKind.FP8_BLOCK128:
        blocks_per_chunk = max(1, (chunk_bytes // max(1, K * 4)) // FP8_BLOCK)
        row_step = blocks_per_chunk * FP8_BLOCK
        k_blocks = K // FP8_BLOCK
        for r0 in range(0, N, row_step):
            r1 = min(N, r0 + row_step)
            nr = r1 - r0
            raw_q = _read_exact(src, src_h.data_offset + sd.data_offset + r0 * K, nr * K)
            codes = np.frombuffer(raw_q, dtype=np.uint8).reshape(nr, K)
            nan = _nan_e4m3(codes)
            if nan:
                raise AssertionError(f"{sd.name}: {nan} E4M3 NaN codes (0x7F/0xFF) in source dense tensor")
            b0, bn = r0 // FP8_BLOCK, nr // FP8_BLOCK
            raw_s = _read_exact(src, src_h.data_offset + sd.aux_offset + b0 * k_blocks * 4, bn * k_blocks * 4)
            sinv = np.frombuffer(raw_s, dtype="<f4").reshape(bn, k_blocks)
            w = dequantize_fp8_block128(codes, sinv)
            if not np.all(np.isfinite(w)):
                raise AssertionError(f"{sd.name}: non-finite dequantized source dense weights")
            q, scales = quantize_dense_fp8_per_row(w)
            del w
            qb = q.tobytes()
            dst.seek(dst_data_off + r0 * K)
            dst.write(qb)
            if hasher is not None:
                hasher.update(qb)
            dst.seek(dst_aux_off + r0 * 4)
            dst.write(scales.astype("<f4").tobytes())
            stats["max_dense_chunk_elems"] = max(stats["max_dense_chunk_elems"], nr * K)
    else:
        elem_bytes = _DENSE_EXPERT_DTYPES[sd.dtype]
        row_step = max(1, chunk_bytes // max(1, K * 4))
        for r0 in range(0, N, row_step):
            r1 = min(N, r0 + row_step)
            nr = r1 - r0
            raw = _read_exact(src, src_h.data_offset + sd.data_offset + r0 * K * elem_bytes, nr * K * elem_bytes)
            if sd.dtype == df.DTypeId.BF16:
                w = dt.bf16_u16_to_f32(np.frombuffer(raw, dtype="<u2")).reshape(nr, K)
            elif sd.dtype == df.DTypeId.F16:
                w = np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(nr, K)
            else:
                w = np.frombuffer(raw, dtype="<f4").astype(np.float32).reshape(nr, K)
            if not np.all(np.isfinite(w)):
                raise AssertionError(f"{sd.name}: non-finite source dense weights")
            q, scales = quantize_dense_fp8_per_row(w)
            del w
            qb = q.tobytes()
            dst.seek(dst_data_off + r0 * K)
            dst.write(qb)
            if hasher is not None:
                hasher.update(qb)
            dst.seek(dst_aux_off + r0 * 4)
            dst.write(scales.astype("<f4").tobytes())
            stats["max_dense_chunk_elems"] = max(stats["max_dense_chunk_elems"], nr * K)
    stats["fp8_dense_tensors"] += 1


def requant_bundle(
    input_path: str | os.PathLike[str],
    output_path: str | os.PathLike[str],
    *,
    include_mtp: bool = True,
    fp8_dense: bool = False,
    calibrated: bool = True,
    refine: bool = False,
    chunk_bytes: int = DEFAULT_CHUNK_BYTES,
    checksums: bool | None = None,
    fingerprint: bool | None = None,
    magic: bytes = df.STATOR_MAGIC,
    git_sha: str | None = None,
    progress: bool = False,
) -> tuple[df.StatorHeader, dict[str, Any]]:
    """Stream-requantize a Qwen4 v2 FP8 bundle into a v2 NVFP4 (`weight_tier = 1` or `2` with `fp8_dense`) bundle.

    `checksums` / `fingerprint`: True = required, None = if `xxhash` / `blake3` are importable, False = off
    (verbatim tensors then keep their source checksum, which covers the identical bytes; requantized tensors get 0).
    """
    input_path, output_path = Path(input_path), Path(output_path)
    if chunk_bytes < 1:
        raise ValueError("chunk_bytes must be >= 1")
    if magic not in df.KNOWN_MAGICS:
        raise ValueError(f"unsupported magic {magic!r}")
    if output_path.exists() and output_path.resolve() == input_path.resolve():
        raise ValueError("output_path must differ from input_path")
    xxh, b3 = pq._hash_modules(checksums, fingerprint)
    plan = plan_requant(input_path, include_mtp=include_mtp, fp8_dense=fp8_dense)
    tensors = plan.tensor_inputs
    rep = byte_report(plan)  # slab-relative offsets do not depend on the JSON size
    meta = build_metadata(plan, rep, calibrated=calibrated, refine=refine, git_sha=git_sha)
    json_raw = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    lay = pq.compute_layout(tensors, len(json_raw))
    src_h = plan.header

    stats = {"copy_chunks": 0, "copied_bytes": 0, "max_chunk_bytes": 0, "ple_chunks": 0, "ple_bytes": 0,
             "experts_quantized": 0, "max_expert_elems": 0, "nvfp4_tensors": 0,
             "fp8_dense_tensors": 0, "max_dense_chunk_elems": 0}
    max_extent = max((max(len(t.data), len(t.aux) if t.aux else 0) for o, t in zip(plan.outputs, tensors)
                      if o.stack is None and o.fp8_dense is None), default=1)
    buf = memoryview(bytearray(max(1, min(chunk_bytes, max_extent))))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_name(output_path.name + ".part")
    try:
        with open(input_path, "rb") as src, tmp.open("wb") as dst:
            dst.truncate(lay.total_file_bytes)
            for i, o in enumerate(plan.outputs):
                t, d = o.tensor, lay.descs[i]
                base = lay.unwired_data_offset if (t.tensor_flags & df.TensorFlags.UNWIRED) else lay.data_offset
                h = xxh.xxh64(seed=0) if xxh is not None else None
                if o.fp8_dense is not None:  # ---- FP8_PerRow trunk dense projection --------------------------
                    _quantize_dense_stream(
                        src, dst, src_h, o.fp8_dense, base + d.data_offset, base + d.aux_offset,
                        chunk_bytes, h, stats,
                    )
                    d.checksum_xxh64 = h.intdigest() if h is not None else 0
                    if progress:
                        print(f"  {o.fp8_dense.name}: FP8_PerRow N={o.fp8_dense.N} K={o.fp8_dense.K}", file=sys.stderr)
                    continue
                if o.stack is None:  # ---- verbatim ----------------------------------------------------------
                    before = stats["copy_chunks"]
                    nan = _copy_extent(src, dst, t.data.src_offset, base + d.data_offset, len(t.data), buf, h,
                                       t.dtype == df.DTypeId.FP8_E4M3, stats)
                    if t.dtype == df.DTypeId.FP8_E4M3 and nan:
                        raise AssertionError(f"{t.name}: {nan} E4M3 NaN codes (0x7F/0xFF)")
                    if t.tensor_flags & df.TensorFlags.UNWIRED:
                        stats["ple_chunks"] += stats["copy_chunks"] - before
                        stats["ple_bytes"] += len(t.data)
                    if t.aux:
                        _copy_extent(src, dst, t.aux.src_offset, base + d.aux_offset, len(t.aux), buf, None, False,
                                     stats)
                    d.checksum_xxh64 = h.intdigest() if h is not None else t.checksum_xxh64
                    continue
                st = o.stack  # ---- NVFP4 stack: one expert at a time, written at its final offset ----------
                pk, sbe = st.N * (st.K // 2), st.N * (st.K // NVFP4_GROUP)
                tscales = np.empty(st.E, dtype=np.float32)
                for e, sd in enumerate(st.sources):
                    w = read_source_expert(src, src_h, sd)
                    packed, sc, gs = quantize_expert_nvfp4(w, calibrated=calibrated, refine=refine)
                    del w
                    pb = packed.tobytes()
                    dst.seek(base + d.data_offset + e * pk)
                    dst.write(pb)
                    if h is not None:
                        h.update(pb)  # data is contiguous in e-order -> streaming hash == whole-payload hash
                    dst.seek(base + d.aux_offset + e * sbe)
                    dst.write(sc.tobytes())
                    tscales[e] = gs
                    stats["experts_quantized"] += 1
                    stats["max_expert_elems"] = max(stats["max_expert_elems"], st.N * st.K)
                sbytes = nvfp4_block_scale_bytes(st.E, st.N, st.K)
                toff = nvfp4_tensor_scale_offset(st.E, st.N, st.K)
                dst.seek(base + d.aux_offset + sbytes)
                dst.write(b"\x00" * (toff - sbytes))
                dst.write(tscales.astype("<f4").tobytes())
                d.checksum_xxh64 = h.intdigest() if h is not None else 0
                if st.E == 1:
                    d.scalar_scale = float(tscales[0])
                stats["nvfp4_tensors"] += 1
                if progress:
                    print(f"  {st.name}: E={st.E} N={st.N} K={st.K}", file=sys.stderr)
            table = b"".join(d.pack(df.FORMAT_VERSION_V2) for d in lay.descs)
            model_fp = b3.blake3(table + json_raw).digest() if b3 is not None else b"\x00" * 32
            weight_tier = WEIGHT_TIER_NVFP4_FP8D if fp8_dense else WEIGHT_TIER_NVFP4_G16
            header = df.StatorHeader(
                format_version=df.FORMAT_VERSION_V2, weight_tier=weight_tier, draft_tier=src_h.draft_tier,
                model_family=df.ModelFamily.QWEN4, flags=src_h.flags, num_tensors=len(tensors),
                table_offset=lay.table_offset, table_bytes=lay.table_bytes, json_meta_offset=lay.json_meta_offset,
                json_meta_bytes=len(json_raw), data_offset=lay.data_offset, data_bytes=lay.data_bytes,
                total_file_bytes=lay.total_file_bytes, model_fp=model_fp, source_sha256=src_h.source_sha256,
                dims=src_h.dims, unwired_data_offset=lay.unwired_data_offset,
                unwired_data_bytes=lay.unwired_data_bytes, tokenizer_kind=src_h.tokenizer_kind, magic=magic,
            )
            dst.seek(0)
            dst.write(header.pack())
            dst.write(table)
            dst.write(json_raw)
        os.replace(tmp, output_path)
    finally:
        if tmp.exists():
            tmp.unlink()
    rep["stream"] = {**stats, "chunk_bytes": chunk_bytes, "copy_buffer_bytes": len(buf)}
    rep["header"] = {"data_offset": header.data_offset, "data_bytes": header.data_bytes,
                     "unwired_data_offset": header.unwired_data_offset,
                     "unwired_data_bytes": header.unwired_data_bytes, "total_file_bytes": header.total_file_bytes,
                     "num_tensors": header.num_tensors}
    return header, rep


# ---------------------------------------------------------------------------
# 35B budget + RAM model
# ---------------------------------------------------------------------------
def estimate_peak_host_ram(max_expert_elems: int, chunk_bytes: int, num_descs: int) -> int:
    """Conservative peak-RAM model: 64 B per expert element (F32 dequant + quantizer temporaries)
    + one copy chunk + ~4 KiB per descriptor (Python objects) + 4 MiB fixed overhead."""
    return 64 * max_expert_elems + chunk_bytes + 4096 * num_descs + 4 * 2**20


def qwen4_35b_nvfp4_budget(budget: pq.Qwen4ByteBudget = pq.QWEN4_35B, *, num_layers: int = 40, mtp_layers: int = 1,
                           E: int = 256, I: int = 512, D: int = 2048,
                           chunk_bytes: int = DEFAULT_CHUNK_BYTES) -> dict[str, int]:
    """Exact raw-byte budget of the NVFP4 35B bundle derived from the FP8 contract budget (`pack_qwen4.QWEN4_35B`)."""
    shapes = ((I, D), (I, D), (D, I))  # gate, up, down  ([N, K])
    fp8_layer = sum(E * N * K + E * (N // FP8_BLOCK) * (K // FP8_BLOCK) * 4 for N, K in shapes)
    nv_data_layer = sum(nvfp4_data_bytes(E, N, K) for N, K in shapes)
    nv_aux_layer = sum(nvfp4_aux_bytes(E, N, K) for N, K in shapes)
    trunk_dense = budget.wired_trunk - num_layers * fp8_layer
    mtp_dense = budget.wired_mtp - mtp_layers * fp8_layer
    trunk = trunk_dense + num_layers * (nv_data_layer + nv_aux_layer)
    mtp = mtp_dense + mtp_layers * (nv_data_layer + nv_aux_layer)
    n_descs = budget.num_keys  # upper bound on source descriptors read
    return {
        "routed_fp8_bytes": (num_layers + mtp_layers) * fp8_layer,
        "routed_nvfp4_data_bytes": (num_layers + mtp_layers) * nv_data_layer,
        "routed_nvfp4_aux_bytes": (num_layers + mtp_layers) * nv_aux_layer,
        "dense_trunk_bytes": trunk_dense, "dense_mtp_bytes": mtp_dense,
        "wired_trunk": trunk, "wired_mtp": mtp, "wired_total": trunk + mtp, "unwired": budget.unwired,
        "nvfp4_stacked_tensors": 3 * (num_layers + mtp_layers),
        "peak_host_ram_estimate": estimate_peak_host_ram(I * D, chunk_bytes, n_descs),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _fmt_report(rep: Mapping[str, Any]) -> str:
    lines = ["raw payload bytes:"]
    for k, v in rep["raw_bytes"].items():
        lines.append(f"  {k:16s} {v:>18,d} B  ({v / 2**30:9.3f} GiB)")
    lines.append("slab bytes:")
    for k, v in rep["slab_bytes"].items():
        lines.append(f"  {k:16s} {v:>18,d} B" if isinstance(v, int) else f"  {k:16s} {v}")
    lines.append("tensors: " + ", ".join(f"{k}={v}" for k, v in rep["tensors"].items()))
    lines.append("requant: " + ", ".join(f"{k}={v:,}" for k, v in rep["requant"].items()))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Qwen4 v2 FP8 .stator/.dynamo bundle -> v2 NVFP4 (weight_tier 1) bundle")
    ap.add_argument("input", type=Path, help="input Qwen4 v2 bundle (pack_qwen4.py output)")
    ap.add_argument("-o", "--output", type=Path, help="output .stator path (required unless --dry-run)")
    ap.add_argument("--include-mtp", action=argparse.BooleanOptionalAction, default=True,
                    help="keep mtp.* (routed experts requantized too) as trailing kTensorMtpModule tensors")
    ap.add_argument("--fp8-dense", action="store_true",
                    help="also quantize trunk dense projections (GDN/Attn/HC) to FP8_PerRow (weight_tier 2)")
    ap.add_argument("--calibrated", action=argparse.BooleanOptionalAction, default=True,
                    help="fouroversix_mae block scales (bmax/6 vs bmax/4 by L1 error); --no-calibrated = bmax/6 RTN")
    ap.add_argument("--refine", action="store_true", help="also search +-1 E4M3 block-scale codes (L1)")
    ap.add_argument("--chunk-bytes", type=int, default=DEFAULT_CHUNK_BYTES, help="verbatim copy chunk (default 16 MiB)")
    ap.add_argument("--magic", choices=("STATOR01", "DYNAMO01"), default="STATOR01")
    ap.add_argument("--allow-missing-hashes", action="store_true",
                    help="write checksum 0 / zero model_fp if xxhash / blake3 are not installed")
    ap.add_argument("--dry-run", action="store_true", help="plan + byte report only (no payload I/O)")
    ap.add_argument("--report-json", type=Path, default=None)
    ap.add_argument("--budget-35b", action="store_true", help="print the theoretical 35B NVFP4 byte budget and exit")
    args = ap.parse_args(argv)

    if args.budget_35b:
        for k, v in qwen4_35b_nvfp4_budget(chunk_bytes=args.chunk_bytes).items():
            print(f"  {k:24s} {v:>18,d} B  ({v / 1e9:8.3f} GB, {v / 2**30:8.3f} GiB)")
        return 0
    if args.dry_run:
        plan = plan_requant(args.input, include_mtp=args.include_mtp, fp8_dense=args.fp8_dense)
        rep = byte_report(plan)
    else:
        if args.output is None:
            ap.error("--output is required unless --dry-run / --budget-35b")
        strict = None if args.allow_missing_hashes else True
        header, rep = requant_bundle(
            args.input, args.output, include_mtp=args.include_mtp, fp8_dense=args.fp8_dense,
            calibrated=args.calibrated, refine=args.refine, chunk_bytes=args.chunk_bytes,
            checksums=strict, fingerprint=strict, magic=args.magic.encode("ascii"), progress=True)
        print(f"wrote {args.output}: {header.total_file_bytes:,} B, {header.num_tensors} tensors, weight_tier "
              f"{header.weight_tier}, wired slab {header.data_bytes:,} B, unwired slab {header.unwired_data_bytes:,} B")
    print(_fmt_report(rep))
    if args.report_json:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(rep, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
