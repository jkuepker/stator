"""Pure Python/NumPy reference oracle for DeepSeek-V4.1-Flash-1214 (`stator` v0.24.0).

Authoritative contract: `docs/plans/2026-12-16-deepseek-v41-math-contracts.md`.

Provides bit-exact / FP64 reference implementations with zero PyTorch dependency so Wave 2
CUDA kernel and engine unit/property tests can validate against exact reference outputs:
  1. EXL3 v3 `mul1` (plus `mcg`/`3inst`) trellis unpacking, 128-element Sylvester Hadamard
     dequantization/forward, and exact TP=2 row/column slicing (verified against real 1214
     tiles at 2.5, 3.0, 5.0, and 6.0 bpw).
  2. Single-Pass Delayed 4-stream mHC (post update, delayed pre collapse, 20-step Sinkhorn,
     DSpark taps, FP64 RMSNorm).
  3. CSA2 attention (GPT-J RoPE & DeepSeek YaRN x16, ratio-2 softmax pooling compressor,
     584 B FP8/BF16 KV cache & 132 B FP8 index key codecs, hierarchical lightning indexer
     with newest-block pinning & deterministic tie-breaking, per-head sinks, inverse RoPE
     on attention output, 8-group `wo_a` + `wo_b`).
  4. MoE `sqrtsoftplus` + `noaux_tc` routing (with `z < -10` / `z > 20` numerical stability)
     and asymmetric `swiglu_limit = 10.0` (`w1 <= 10`, `w3 in [-10, 10]`).
  5. Engram N-gram hashing (`n=2..4`, 8 heads/order, exact primes/offsets/multipliers),
     `DSV1EN41` / `DSENGR01` binary parsers, FP8 E4M3 + UE8M0 record dequant, and gated
     4-stream fusion.
  6. DSpark 3-layer drafter helpers (non-causal attention meta, SplitMix64 keyed uniform,
     sequential Markov chain + confidence head, lossless acceptance).

Run self-tests:
    python3 tools/eval/dsv41_reference.py
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from functools import lru_cache
from typing import Iterable, Sequence

import numpy as np


# =============================================================================
# 0. Exact Low-Precision Format Helpers (BF16, FP8 E4M3FN, UE8M0)
# =============================================================================

def f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    """Round float32 array to IEEE-754 bfloat16 (round-to-nearest-even) as uint16."""
    arr = np.asarray(x, dtype=np.float32)
    u = arr.view(np.uint32)
    nan_mask = np.isnan(arr)
    lsb = (u >> 16) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    rounded = ((u + rounding_bias) >> 16).astype(np.uint16)
    return np.where(nan_mask, np.uint16(0x7FC0), rounded)


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    """Widen uint16 bfloat16 bit patterns to exact float32."""
    return (np.asarray(u16, dtype=np.uint16).astype(np.uint32) << np.uint32(16)).view(np.float32)


def round_bf16(x: np.ndarray) -> np.ndarray:
    """Round array to BF16 (via float32) and widen back to float32."""
    return bf16_u16_to_f32(f32_to_bf16_u16(np.asarray(x, dtype=np.float32)))


def ue8m0_to_f32(scale_u8: np.ndarray) -> np.ndarray:
    """UE8M0 exponent byte -> float32 scale: bitcast(u32(b) << 23) (0 -> 0.0, else 2^(b-127))."""
    return (np.asarray(scale_u8, dtype=np.uint8).astype(np.uint32) << np.uint32(23)).view(np.float32)


@lru_cache(maxsize=1)
def _fp8_e4m3fn_lut() -> np.ndarray:
    """Exact 256-entry lookup table decoding FP8 E4M3FN (OCP) bytes to float32."""
    lut = np.empty(256, dtype=np.float32)
    for b in range(256):
        s = (b >> 7) & 1
        e = (b >> 3) & 0xF
        m = b & 0x7
        if e == 15 and m == 7:
            bits = (s << 31) | 0x7FC00000
            lut[b] = np.uint32(bits).view(np.float32)
        elif e == 0:
            mag = np.float32(m * (2.0 ** -9))
            bits = int(mag.view(np.uint32)) | (s << 31)
            lut[b] = np.uint32(bits).view(np.float32)
        else:
            bits = (s << 31) | ((e + 120) << 23) | (m << 20)
            lut[b] = np.uint32(bits).view(np.float32)
    return lut


def fp8_e4m3fn_to_f32(u8: np.ndarray) -> np.ndarray:
    """Decode uint8 FP8 E4M3FN bytes to exact float32."""
    return _fp8_e4m3fn_lut()[np.asarray(u8, dtype=np.uint8)]


def f32_to_fp8_e4m3fn(x: np.ndarray) -> np.ndarray:
    """Encode float32 array to FP8 E4M3FN uint8 (round-to-nearest-even, saturate at +-448.0)."""
    arr = np.asarray(x, dtype=np.float32)
    flat = arr.reshape(-1)
    out = np.empty(flat.size, dtype=np.uint8)
    # Build sorted positive finite table once (127 values: codes 0..126)
    pos_lut = _fp8_e4m3fn_lut()[:127]
    for idx in range(flat.size):
        v = float(flat[idx])
        if math.isnan(v):
            out[idx] = 0x7F
            continue
        sign = 0x80 if math.copysign(1.0, v) < 0.0 else 0
        av = abs(v)
        if av >= 448.0:
            out[idx] = sign | 0x7E
            continue
        # Binary search in monotonic pos_lut[0..126]
        hi = int(np.searchsorted(pos_lut, av, side="left"))
        if hi == 0:
            code = 0
        elif hi >= 127:
            code = 126
        else:
            lo = hi - 1
            d_lo = av - float(pos_lut[lo])
            d_hi = float(pos_lut[hi]) - av
            if d_lo < d_hi:
                code = lo
            elif d_hi < d_lo:
                code = hi
            else:
                code = lo if (lo & 1) == 0 else hi  # RNE tie-to-even
        out[idx] = sign | code
    return out.reshape(arr.shape)


def rms_norm(x: np.ndarray, weight: np.ndarray | None, eps: float = 1e-20, *, cast_bf16: bool = True) -> np.ndarray:
    """Exact RMSNorm over the last axis in FP64, optionally narrowing fp64 -> fp32 -> bf16."""
    xf = np.asarray(x, dtype=np.float64)
    r = 1.0 / np.sqrt(np.mean(xf * xf, axis=-1, keepdims=True) + eps)
    y = xf * r
    if weight is not None:
        y = y * np.asarray(weight, dtype=np.float64)
    if cast_bf16:
        return round_bf16(y.astype(np.float32))
    return y


# =============================================================================
# 1. EXL3 v3 `mul1` Trellis Quantization & Hadamard Dequantization
# =============================================================================

EXL3_CODEBOOKS = ("3inst", "mcg", "mul1")
EXL3_MARKERS = {"mcg": 0xCBAC1FED, "mul1": 0x83DCD12D}
EXL3_INST3_MUL, EXL3_INST3_ADD = 89226354, 64248484
EXL3_MCG_MUL, EXL3_MUL1_MUL = 0xCBAC1FED, 0x83DCD12D
EXL3_MASK, EXL3_FLIP = 0x8FFF8FFF, 0x3B603B60
EXL3_MUL1_SCALE_BITS, EXL3_MUL1_BIAS_BITS = 0x1EEE, 0xC931
EXL3_HAD = 128
EXL3_BITS = (1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8)


def _fp16_bits_to_f64(bits: np.ndarray | int) -> np.ndarray:
    return np.asarray(bits, dtype=np.uint16).view(np.float16).astype(np.float64)


@lru_cache(maxsize=3)
def exl3_codebook(name: str = "mul1") -> np.ndarray:
    """Bit-exact FP16 codebook table [65536] for EXL3 ('mul1', 'mcg', or '3inst')."""
    s = np.arange(65536, dtype=np.uint64)
    if name == "mul1":
        x = (s * np.uint64(EXL3_MUL1_MUL)) & np.uint64(0xFFFFFFFF)
        h = (
            np.uint64(1024)
            + (x & np.uint64(255))
            + ((x >> np.uint64(8)) & np.uint64(255))
            + ((x >> np.uint64(16)) & np.uint64(255))
            + ((x >> np.uint64(24)) & np.uint64(255))
        )
        scale = _fp16_bits_to_f64(EXL3_MUL1_SCALE_BITS)
        bias = _fp16_bits_to_f64(EXL3_MUL1_BIAS_BITS)
        return (h.astype(np.float64) * scale + bias).astype(np.float16)
    if name == "mcg":
        x = (s * np.uint64(EXL3_MCG_MUL)) & np.uint64(0xFFFFFFFF)
    elif name == "3inst":
        x = (s * np.uint64(EXL3_INST3_MUL) + np.uint64(EXL3_INST3_ADD)) & np.uint64(0xFFFFFFFF)
    else:
        raise ValueError(f"unknown EXL3 codebook {name!r}")
    x = (x & np.uint64(EXL3_MASK)) ^ np.uint64(EXL3_FLIP)
    lo = _fp16_bits_to_f64(x & np.uint64(0xFFFF))
    hi = _fp16_bits_to_f64(x >> np.uint64(16))
    return (lo + hi).astype(np.float16)


def exl3_stream_ends(bits: float) -> np.ndarray:
    """Exclusive stream bit end E(p) for p = 0..255."""
    b = float(bits)
    if b not in EXL3_BITS:
        raise ValueError(f"unsupported EXL3 bpw: {bits}")
    p1 = np.arange(1, 257, dtype=np.int64)
    if b.is_integer():
        return p1 * int(b)
    k2 = int(round(2.0 * b))
    return (p1 * k2 - (p1 & 1)) // 2


@lru_cache(maxsize=1)
def exl3_tile_positions() -> tuple[np.ndarray, np.ndarray]:
    """(row_k, col_n) inside a 16x16 tile for each stream value p = 0..255."""
    p = np.arange(256, dtype=np.int64)
    lane, j = p // 8, p % 8
    rows = 2 * (lane % 4) + (j & 1) + 8 * ((j >> 1) & 1)
    cols = (lane // 4) + 8 * (j >> 2)
    return rows, cols


def exl3_states(trellis: np.ndarray, bits: float) -> np.ndarray:
    """Extract 16-bit trellis states [..., 256] uint32 from int16 [..., 16 * bits]."""
    t = np.ascontiguousarray(trellis)
    nw16 = int(round(16.0 * float(bits)))
    if t.dtype != np.int16 or t.shape[-1] != nw16:
        raise ValueError(f"trellis must be int16 [..., {nw16}] for {bits} bpw, got {t.dtype} {t.shape}")
    w = t.view(np.uint16).astype(np.uint64)
    words = w[..., 0::2] | (w[..., 1::2] << np.uint64(16))  # [..., 4*K2] uint32 in uint64
    nw = nw16 // 2
    ring = 32 * nw
    first = exl3_stream_ends(bits) - 16 + ring
    i0 = (first // 32) % nw
    off = (first % 32).astype(np.uint64)
    i1 = (i0 + 1) % nw
    pair = (words[..., i0] << np.uint64(32)) | words[..., i1]
    return ((pair >> (np.uint64(48) - off)) & np.uint64(0xFFFF)).astype(np.uint32)


def exl3_unpack(trellis: np.ndarray, bits: float, codebook_name: str = "mul1") -> np.ndarray:
    """Unpack rotated-domain weight W_q [K, N] float16 from trellis int16 [K/16, N/16, 16*bits]."""
    t = np.ascontiguousarray(trellis)
    if t.ndim != 3:
        raise ValueError(f"trellis must be 3D [K/16, N/16, 16*bits], got {t.shape}")
    kt, nt = t.shape[0], t.shape[1]
    table = exl3_codebook(codebook_name)
    rows, cols = exl3_tile_positions()
    vals = table[exl3_states(t, bits).astype(np.int64)]  # [kt, nt, 256]
    w = np.empty((kt, 16, nt, 16), dtype=np.float16)
    w[:, rows, :, cols] = vals.transpose(2, 0, 1)
    return w.reshape(kt * 16, nt * 16)


@lru_cache(maxsize=4)
def hadamard_matrix(n: int = EXL3_HAD) -> np.ndarray:
    """Unnormalized n x n Sylvester Hadamard matrix H[i, j] = (-1)^popcount(i & j)."""
    idx = np.arange(n, dtype=np.int64)
    parity = np.array([bin(v).count("1") & 1 for v in range(n)], dtype=np.int64)
    return np.where(parity[idx[:, None] & idx[None, :]] == 1, -1.0, 1.0)


def hadamard_rotate(x: np.ndarray, axis: int = -1, block: int = EXL3_HAD) -> np.ndarray:
    """Apply H_block / sqrt(block) to every contiguous block along `axis` in float64."""
    h = hadamard_matrix(block) / math.sqrt(block)
    arr = np.moveaxis(np.asarray(x, dtype=np.float64), axis, -1)
    shape = arr.shape
    if shape[-1] % block != 0:
        raise ValueError(f"rotated dim {shape[-1]} must be a multiple of {block}")
    rot = (arr.reshape(*shape[:-1], shape[-1] // block, block) @ h).reshape(shape)
    return np.moveaxis(rot, -1, axis)


def exl3_dequantize(
    trellis: np.ndarray,
    suh: np.ndarray,
    svh: np.ndarray,
    bits: float,
    codebook_name: str = "mul1",
) -> np.ndarray:
    """Reconstruct full weight W [K, N] in float64: diag(suh) @ H_K @ W_q @ H_N @ diag(svh)."""
    wq = exl3_unpack(trellis, bits, codebook_name).astype(np.float64)
    w = hadamard_rotate(wq, axis=0) * np.asarray(suh, dtype=np.float64)[:, None]
    return hadamard_rotate(w, axis=1) * np.asarray(svh, dtype=np.float64)[None, :]


def exl3_forward(
    x: np.ndarray,
    trellis: np.ndarray,
    suh: np.ndarray,
    svh: np.ndarray,
    bits: float,
    codebook_name: str = "mul1",
) -> np.ndarray:
    """Compute y = x @ W in float64 via input/output block-128 Hadamard rotations."""
    xh = hadamard_rotate(np.asarray(x, dtype=np.float64) * np.asarray(suh, dtype=np.float64), axis=-1)
    wq = exl3_unpack(trellis, bits, codebook_name).astype(np.float64)
    return hadamard_rotate(xh @ wq, axis=-1) * np.asarray(svh, dtype=np.float64)


def exl3_tp_slice(
    trellis: np.ndarray,
    suh: np.ndarray,
    svh: np.ndarray,
    split: str,
    rank: int,
    world: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Slice an EXL3 group for TP rank `rank` of `world` ('', 'col', or 'row').

    Enforces 128-element Hadamard block alignment on the split axis.
    """
    kt, nt, _ = trellis.shape
    if split == "":
        return trellis.copy(), suh.copy(), svh.copy()
    if split == "col":
        if (nt * 16) % (world * EXL3_HAD) != 0:
            raise ValueError(f"col split N={nt * 16} not divisible by {world * EXL3_HAD}")
        per = nt // world
        return (
            np.ascontiguousarray(trellis[:, rank * per : (rank + 1) * per, :]),
            suh.copy(),
            np.ascontiguousarray(svh[rank * per * 16 : (rank + 1) * per * 16]),
        )
    if split == "row":
        if (kt * 16) % (world * EXL3_HAD) != 0:
            raise ValueError(f"row split K={kt * 16} not divisible by {world * EXL3_HAD}")
        per = kt // world
        return (
            np.ascontiguousarray(trellis[rank * per : (rank + 1) * per, :, :]),
            np.ascontiguousarray(suh[rank * per * 16 : (rank + 1) * per * 16]),
            svh.copy(),
        )
    raise ValueError(f"unknown split {split!r}")


# =============================================================================
# 2. Single-Pass Delayed 4-Stream mHC (20-step Sinkhorn)
# =============================================================================

def _sigmoid_f32(x: np.ndarray) -> np.ndarray:
    xf = np.asarray(x, dtype=np.float32)
    return (1.0 / (1.0 + np.exp(-xf))).astype(np.float32)


def mhc_sinkhorn20(cl: np.ndarray, hc_eps: float = 1e-6, iters: int = 20) -> np.ndarray:
    """Exact 20-step Sinkhorn-Knopp on [..., 4, 4] logits (matches mhc.py:_finish_k)."""
    c = np.asarray(cl, dtype=np.float32)
    ce = np.exp(c - np.max(c, axis=-1, keepdims=True)).astype(np.float32)
    comb = (ce / np.sum(ce, axis=-1, keepdims=True) + np.float32(hc_eps)).astype(np.float32)
    comb = (comb / (np.sum(comb, axis=-2, keepdims=True) + np.float32(hc_eps))).astype(np.float32)
    for _ in range(iters - 1):
        comb = (comb / (np.sum(comb, axis=-1, keepdims=True) + np.float32(hc_eps))).astype(np.float32)
        comb = (comb / (np.sum(comb, axis=-2, keepdims=True) + np.float32(hc_eps))).astype(np.float32)
    return comb


@dataclass
class MhcCoefs:
    pre: np.ndarray   # [R, 4] float32
    post: np.ndarray  # [R, 4] float32
    comb: np.ndarray  # [R, 4, 4] float32 (comb[:, i, j] multiplies input stream i -> output stream j)


def _mhc_compute_coefs(
    x_bf16: np.ndarray,
    fn: np.ndarray,
    base: np.ndarray,
    scale: np.ndarray,
    *,
    eps: float = 1e-20,
    hc_eps: float = 1e-6,
    post_alpha: float = 2.0,
    iters: int = 20,
) -> MhcCoefs:
    """Compute next site's (pre, post, comb) from flattened streams [R, 4*D]."""
    R, four_d = x_bf16.shape
    z = round_bf16(x_bf16).astype(np.float32)
    fn_f32 = np.asarray(fn, dtype=np.float32)
    base_f32 = np.asarray(base, dtype=np.float32)
    sc = np.asarray(scale, dtype=np.float32)

    ss = np.sum(z * z, axis=-1, keepdims=True, dtype=np.float32)
    rinv = np.float32(1.0) / np.sqrt(ss / np.float32(four_d) + np.float32(eps))
    # Per-row FP64 sum avoids BLAS sgemv-vs-sgemm non-associativity across batch sizes (G0 row-invariance)
    dots = np.sum(z[:, None, :].astype(np.float64) * fn_f32[None, :, :].astype(np.float64), axis=-1).astype(np.float32)
    mix = (dots * rinv).astype(np.float32)  # [R, 24]

    pre_l = mix[:, 0:4] * sc[0] + base_f32[0:4]
    post_l = mix[:, 4:8] * sc[1] + base_f32[4:8]
    cl = (mix[:, 8:24] * sc[2] + base_f32[8:24]).reshape(R, 4, 4)

    pre = (_sigmoid_f32(pre_l) + np.float32(hc_eps)).astype(np.float32)
    post = (_sigmoid_f32(post_l) * np.float32(post_alpha)).astype(np.float32)
    comb = mhc_sinkhorn20(cl, hc_eps=hc_eps, iters=iters)
    return MhcCoefs(pre=pre, post=post, comb=comb)


def mhc_post_update(
    x_streams: np.ndarray,
    partials: np.ndarray,
    prev: MhcCoefs,
) -> np.ndarray:
    """Apply mHC post update: x_streams [R, 4, D], partials [W, R, D] -> updated [R, 4, D] bf16-rounded."""
    # Fixed rank-order FP32 sum of TP partials, rounded once to BF16
    g = np.asarray(partials[0], dtype=np.float32).copy()
    for w in range(1, partials.shape[0]):
        g = (g + np.asarray(partials[w], dtype=np.float32)).astype(np.float32)
    branch = round_bf16(g)

    xs = round_bf16(x_streams)  # [R, 4, D]
    R, _, D = xs.shape
    out = np.empty((R, 4, D), dtype=np.float32)
    for j in range(4):
        acc = prev.comb[:, 0, j : j + 1] * xs[:, 0, :]
        acc = acc + prev.comb[:, 1, j : j + 1] * xs[:, 1, :]
        acc = acc + prev.comb[:, 2, j : j + 1] * xs[:, 2, :]
        acc = acc + prev.comb[:, 3, j : j + 1] * xs[:, 3, :]
        out[:, j, :] = round_bf16(prev.post[:, j : j + 1] * branch + acc)
    return out


def mhc_collapse_and_norm(
    x_streams: np.ndarray,
    pre: np.ndarray | None,
    norm_w: np.ndarray,
    *,
    eps: float = 1e-20,
) -> tuple[np.ndarray, np.ndarray]:
    """Collapse 4 streams with delayed `pre` (or stream 0 if None) and RMSNorm -> (hidden_c, normed_out)."""
    xs = round_bf16(x_streams)
    if pre is None:
        c = xs[:, 0, :].copy()
    else:
        acc = pre[:, 0:1] * xs[:, 0, :]
        acc = acc + pre[:, 1:2] * xs[:, 1, :]
        acc = acc + pre[:, 2:3] * xs[:, 2, :]
        acc = acc + pre[:, 3:4] * xs[:, 3, :]
        c = round_bf16(acc)
    D = c.shape[-1]
    ss = np.sum(c * c, axis=-1, keepdims=True, dtype=np.float32)
    rn = np.float32(1.0) / np.sqrt(ss / np.float32(D) + np.float32(eps))
    out = round_bf16((c * rn) * np.asarray(norm_w, dtype=np.float32))
    return c, out


def mhc_site(
    x_streams: np.ndarray,
    fn: np.ndarray,
    base: np.ndarray,
    scale: np.ndarray,
    norm_w: np.ndarray,
    pre_in: np.ndarray | None = None,
    *,
    eps: float = 1e-20,
    hc_eps: float = 1e-6,
    post_alpha: float = 2.0,
    iters: int = 20,
) -> tuple[np.ndarray, MhcCoefs]:
    """Entry / post-Engram site: returns (normed_sublayer_in [R, D], next_coefs)."""
    R, _, D = x_streams.shape
    _, out = mhc_collapse_and_norm(x_streams, pre_in, norm_w, eps=eps)
    coefs = _mhc_compute_coefs(
        x_streams.reshape(R, 4 * D), fn, base, scale,
        eps=eps, hc_eps=hc_eps, post_alpha=post_alpha, iters=iters,
    )
    return out, coefs


def mhc_boundary(
    x_streams: np.ndarray,
    partials: np.ndarray,
    prev: MhcCoefs,
    fn: np.ndarray,
    base: np.ndarray,
    scale: np.ndarray,
    norm_w: np.ndarray,
    *,
    need_tap: bool = False,
    eps: float = 1e-20,
    hc_eps: float = 1e-6,
    post_alpha: float = 2.0,
    iters: int = 20,
) -> tuple[np.ndarray, np.ndarray, MhcCoefs, np.ndarray | None]:
    """Single-Pass mHC boundary: post update -> delayed collapse+norm -> next coefs (+ optional tap)."""
    x_next = mhc_post_update(x_streams, partials, prev)
    R, _, D = x_next.shape
    _, out = mhc_collapse_and_norm(x_next, prev.pre, norm_w, eps=eps)
    coefs = _mhc_compute_coefs(
        x_next.reshape(R, 4 * D), fn, base, scale,
        eps=eps, hc_eps=hc_eps, post_alpha=post_alpha, iters=iters,
    )
    tap = None
    if need_tap:
        tap = round_bf16((((x_next[:, 0] + x_next[:, 1]) + x_next[:, 2]) + x_next[:, 3]) * np.float32(0.25))
    return x_next, out, coefs, tap


def mhc_final(
    x_streams: np.ndarray,
    partials: np.ndarray,
    prev: MhcCoefs,
    norm_w: np.ndarray,
    *,
    eps: float = 1e-20,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Final boundary: returns (x_next [R, 4, D], pre_norm_hidden [R, D], normed_out [R, D])."""
    x_next = mhc_post_update(x_streams, partials, prev)
    hidden, out = mhc_collapse_and_norm(x_next, prev.pre, norm_w, eps=eps)
    return x_next, hidden, out


# =============================================================================
# 3. CSA2 Attention, RoPE/YaRN, FP8 KV Codec & Hierarchical Indexer
# =============================================================================

KV_D = 512
KV_NOPE = 448
KV_ROPE = 64
KV_TILE = 64
KV_NT = KV_NOPE // KV_TILE  # 7
KV_VB = KV_NOPE + 2 * KV_ROPE  # 576
KV_SB = 8
KV_ROW_BYTES = KV_VB + KV_SB  # 584
KV_AMAX_FLOOR = 1e-4


def _yarn_correction_dim(num_rotations: float, dim: int, base: float, max_pos: int) -> float:
    return (dim * math.log(max_pos / (num_rotations * 2.0 * math.pi))) / (2.0 * math.log(base))


def rope_inv_freq(
    rope_dim: int = 64,
    base: float = 160000.0,
    *,
    factor: float = 16.0,
    original_max: int = 65536,
    beta_fast: float = 32.0,
    beta_slow: float = 1.0,
) -> np.ndarray:
    """[rope_dim // 2] float32 pair frequencies (factor=1.0 -> plain RoPE; >1 -> DeepSeek YaRN)."""
    pos_freqs = (base ** (np.arange(0, rope_dim, 2, dtype=np.float32) / np.float32(rope_dim))).astype(np.float32)
    extrap = (np.float32(1.0) / pos_freqs).astype(np.float32)
    if factor == 1.0:
        return extrap
    interp = (np.float32(1.0) / (np.float32(factor) * pos_freqs)).astype(np.float32)
    low = max(0, math.floor(_yarn_correction_dim(beta_fast, rope_dim, base, original_max)))
    high = min(rope_dim - 1, math.ceil(_yarn_correction_dim(beta_slow, rope_dim, base, original_max)))
    if low == high:
        high = high + 0.001
    ramp = np.clip((np.arange(rope_dim // 2, dtype=np.float32) - low) / (high - low), 0.0, 1.0).astype(np.float32)
    mask = np.float32(1.0) - ramp
    return (interp * (np.float32(1.0) - mask) + extrap * mask).astype(np.float32)


def rope_table(freqs: np.ndarray, max_pos: int) -> np.ndarray:
    """Build [max_pos, rope_dim] float32 cos/sin table (cos half then sin half)."""
    f = np.asarray(freqs, dtype=np.float32).reshape(-1)
    t = np.arange(max_pos, dtype=np.float32)[:, None]
    ang = t * f[None, :]
    return np.concatenate([np.cos(ang), np.sin(ang)], axis=1).astype(np.float32)


def apply_rope(x: np.ndarray, cs: np.ndarray, positions: np.ndarray, *, inverse: bool = False) -> np.ndarray:
    """GPT-J interleaved RoPE on the last `rope_dim` dims in float64."""
    rope_dim = cs.shape[1]
    half = rope_dim // 2
    out = np.asarray(x, dtype=np.float64).copy()
    pos = np.asarray(positions, dtype=np.int64).reshape(-1)
    c = cs[pos, :half].astype(np.float64)
    s = cs[pos, half:].astype(np.float64)
    if inverse:
        s = -s
    # Broadcast [T, 1, ..., half]
    bshape = (pos.size,) + (1,) * (out.ndim - 2) + (half,)
    c = c.reshape(bshape)
    s = s.reshape(bshape)
    lo = out.shape[-1] - rope_dim
    even = out[..., lo::2].copy()
    odd = out[..., lo + 1 :: 2].copy()
    out[..., lo::2] = even * c - odd * s
    out[..., lo + 1 :: 2] = odd * c + even * s
    return out


def tile_exponent(amax: np.ndarray) -> np.ndarray:
    """Smallest integer e with amax <= 448 * 2^e from IEEE float32 bits (matches csa2/fmt.py)."""
    bits = np.ascontiguousarray(amax, dtype=np.float32).view(np.int32)
    return ((bits >> 23) & 0xFF) - 135 + ((bits & 0x7FFFFF) > 0x600000).astype(np.int32)


def kv_quantize_rows(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize [n, 512] RoPE'd KV rows -> (values uint8 [n, 576], scales uint8 [n, 8])."""
    xf = np.asarray(x, dtype=np.float32)
    n = xf.shape[0]
    nope = xf[:, :KV_NOPE].reshape(n, KV_NT, KV_TILE)
    amax = np.maximum(np.max(np.abs(nope), axis=2), np.float32(KV_AMAX_FLOOR))
    e = tile_exponent(amax)
    inv = ((np.int32(127) - e) << np.int32(23)).view(np.float32)
    q = f32_to_fp8_e4m3fn(nope * inv[:, :, None]).reshape(n, KV_NOPE)
    rope_bytes = f32_to_bf16_u16(xf[:, KV_NOPE:]).view(np.uint8).reshape(n, 2 * KV_ROPE)
    values = np.concatenate([q, rope_bytes], axis=1)
    scales = np.zeros((n, KV_SB), dtype=np.uint8)
    scales[:, :KV_NT] = (e + 127).astype(np.uint8)
    return values, scales


def kv_dequantize_rows(values: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Dequantize (values [n, 576], scales [n, 8]) -> exact BF16-valued float32 [n, 512]."""
    n = values.shape[0]
    q = fp8_e4m3fn_to_f32(values[:, :KV_NOPE]).reshape(n, KV_NT, KV_TILE)
    s = ue8m0_to_f32(scales[:, :KV_NT])
    nope = (q * s[:, :, None]).reshape(n, KV_NOPE)
    rope = bf16_u16_to_f32(np.ascontiguousarray(values[:, KV_NOPE:]).view(np.uint16).reshape(n, KV_ROPE))
    return round_bf16(np.concatenate([nope, rope], axis=1))


def index_key_quantize(k: np.ndarray) -> np.ndarray:
    """Quantize [n, 128] index keys -> uint8 [n, 132] (128 E4M3 + 4 B fp32 2^e scale)."""
    xf = np.asarray(k, dtype=np.float32)
    amax = np.maximum(np.max(np.abs(xf), axis=-1), np.float32(KV_AMAX_FLOOR))
    e = tile_exponent(amax)
    scale = ((e + np.int32(127)) << np.int32(23)).view(np.float32)
    q = f32_to_fp8_e4m3fn(xf / scale[:, None])
    s_bytes = np.ascontiguousarray(scale).view(np.uint8).reshape(-1, 4)
    return np.concatenate([q, s_bytes], axis=1)


def index_key_dequantize(raw: np.ndarray) -> np.ndarray:
    """Dequantize uint8 [n, 132] index keys -> float32 [n, 128]."""
    q = fp8_e4m3fn_to_f32(raw[:, :128])
    scale = np.ascontiguousarray(raw[:, 128:132]).view(np.float32).reshape(-1, 1)
    return q * scale


def csa2_pool_norm(
    buf: np.ndarray,
    weight: np.ndarray,
    pos0: int,
    n: int,
    ratio: int,
    *,
    eps: float = 1e-20,
) -> dict[int, np.ndarray]:
    """Compressor pooling + RMSNorm (`ratio=2`: buf [n+1, 1024] with carry; `ratio=1`: [n, 512])."""
    out: dict[int, np.ndarray] = {}
    w = np.asarray(weight, dtype=np.float64)
    for r in range(n):
        q = pos0 + r
        if ratio == 2:
            if (q + 1) % 2 != 0:
                continue
            a = np.asarray(buf[r], dtype=np.float64)
            b = np.asarray(buf[r + 1], dtype=np.float64)
            ka, sa = a[:512], a[512:]
            kb, sb = b[:512], b[512:]
            peak = np.maximum(sa, sb)
            wa, wb = np.exp(sa - peak), np.exp(sb - peak)
            pooled = (ka * wa + kb * wb) / (wa + wb)
        elif ratio == 1:
            pooled = np.asarray(buf[r], dtype=np.float64)
        else:
            raise ValueError(f"ratio must be 1 or 2, got {ratio}")
        y = pooled / np.sqrt(np.mean(pooled * pooled) + eps) * w
        out[r] = y
    return out


def csa2_index_scores(
    qi: np.ndarray,
    w: np.ndarray,
    ik: np.ndarray,
    positions_list: Sequence[np.ndarray],
) -> list[np.ndarray]:
    """Lightning indexer scores: s_j = sum_h (w_h / sqrt(32)) * relu(qi_h . k_j / sqrt(128))."""
    nh = qi.shape[1]
    hd = qi.shape[2]
    ws = 1.0 / math.sqrt(nh)
    ks = 1.0 / math.sqrt(hd)
    out = []
    for r, js in enumerate(positions_list):
        k = np.asarray(ik[js], dtype=np.float64)  # [M, hd]
        dots = np.asarray(qi[r], dtype=np.float64) @ k.T * ks  # [nh, M]
        scores = np.sum((np.asarray(w[r], dtype=np.float64)[:, None] * ws) * np.maximum(dots, 0.0), axis=0)
        out.append(scores)
    return out


def csa2_select_topk(scores: np.ndarray, positions: np.ndarray, topk: int) -> np.ndarray:
    """Deterministic top-k by (score desc, position asc), returned sorted ascending."""
    s = np.asarray(scores, dtype=np.float64)
    p = np.asarray(positions, dtype=np.int64)
    order = sorted(range(s.size), key=lambda i: (-float(s[i]), int(p[i])))
    picked = sorted(int(p[i]) for i in order[:topk])
    return np.asarray(picked, dtype=np.int32)


def csa2_candidate_blocks(
    scores: np.ndarray,
    nvis: int,
    *,
    block_size: int = 8,
    topk_blocks: int = 2048,
) -> np.ndarray:
    """Layer 20 candidate blocks: max over each block of 8, newest block pinned to +inf."""
    if nvis <= 0:
        return np.zeros((0,), dtype=np.int32)
    nb = (nvis + block_size - 1) // block_size
    bscores = np.empty(nb, dtype=np.float64)
    last_b = (nvis - 1) // block_size
    for b in range(nb):
        if b == last_b:
            bscores[b] = float("inf")
        else:
            lo = b * block_size
            hi = min(lo + block_size, nvis)
            bscores[b] = float(np.max(scores[lo:hi]))
    return csa2_select_topk(bscores, np.arange(nb, dtype=np.int64), topk_blocks)


def csa2_attention(
    q: np.ndarray,
    comp_kv: np.ndarray | None,
    comp_tokens: Sequence[Sequence[int]],
    swa_kv: dict[int, np.ndarray],
    lo: Sequence[int],
    hi: Sequence[int],
    pos: Sequence[int],
    sink: np.ndarray,
    cs: np.ndarray,
    *,
    window: int = 128,
) -> np.ndarray:
    """CSA2 attention reference in FP64 with per-head sink and inverse RoPE on output.

    q: [R, H, 512], sink: [H], cs: [max_pos, 64] -> [R, H, 512] float64.
    """
    R, H, D = q.shape
    scale = 1.0 / math.sqrt(D)
    sink_f64 = np.asarray(sink, dtype=np.float64)
    out = np.empty((R, H, D), dtype=np.float64)
    for r in range(R):
        keys: list[np.ndarray] = []
        if comp_kv is not None:
            for t in comp_tokens[r]:
                if t >= 0:
                    keys.append(np.asarray(comp_kv[t], dtype=np.float64))
        a = max(int(lo[r]), int(hi[r]) - (window - 1), 0)
        for p in range(a, int(hi[r]) + 1):
            keys.append(np.asarray(swa_kv[p], dtype=np.float64))
        k = np.stack(keys, axis=0)  # [N_k, D]
        s = (np.asarray(q[r], dtype=np.float64) @ k.T) * scale  # [H, N_k]
        m = np.maximum(np.max(s, axis=1), sink_f64)
        p_exp = np.exp(s - m[:, None])
        den = np.sum(p_exp, axis=1) + np.exp(sink_f64 - m)
        o_raw = (p_exp @ k) / den[:, None]  # [H, D]
        # Inverse RoPE at query position pos[r]
        out[r] = apply_rope(o_raw, cs, np.full((H,), int(pos[r]), dtype=np.int64), inverse=True)
    return out


# =============================================================================
# 4. MoE (`sqrtsoftplus` + `noaux_tc` + Asymmetric `swiglu_limit = 10.0`)
# =============================================================================

def stable_softplus_f32(z: np.ndarray) -> np.ndarray:
    """Exact DeepSeek-V4.1 softplus matching router.py:_softplus (avoids 0/0 NaN for z < -16.6)."""
    zf = np.asarray(z, dtype=np.float32)
    e = np.exp(np.minimum(zf, np.float32(20.0))).astype(np.float32)
    tiny = (e - np.float32(0.5) * (e * e)).astype(np.float32)
    mid = np.log(np.float32(1.0) + e).astype(np.float32)
    return np.where(zf > np.float32(20.0), zf, np.where(zf < np.float32(-10.0), tiny, mid))


def moe_route(
    x: np.ndarray,
    gate_w: np.ndarray,
    gate_bias: np.ndarray,
    *,
    topk: int = 6,
    scale: float = 1.5,
    include_shared: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """DeepSeek-V4.1 MoE router: sqrt(softplus(logit)), top-k by score+bias, renormalized * scale."""
    xf = np.asarray(x, dtype=np.float64)
    wg = np.asarray(gate_w, dtype=np.float64)
    bias = np.asarray(gate_bias, dtype=np.float64)
    R, E = xf.shape[0], wg.shape[0]

    logits = (xf @ wg.T).astype(np.float32)
    sp = stable_softplus_f32(logits).astype(np.float64)
    scores = np.sqrt(sp)
    choice = scores + bias[None, :]

    slots = topk + (1 if include_shared else 0)
    picks = np.empty((R, slots), dtype=np.int32)
    weights = np.empty((R, slots), dtype=np.float64)
    for r in range(R):
        order = sorted(range(E), key=lambda e: (-float(choice[r, e]), e))[:topk]
        sv = scores[r, order]
        picks[r, :topk] = order
        weights[r, :topk] = scale * sv / np.sum(sv)
        if include_shared:
            picks[r, topk] = E
            weights[r, topk] = 1.0
    return picks, weights


def moe_swiglu(g: np.ndarray, u: np.ndarray, limit: float = 10.0) -> np.ndarray:
    """Asymmetric SwiGLU: g = min(w1(x), limit), u = clamp(w3(x), -limit, +limit), silu(g) * u."""
    gc = np.minimum(np.asarray(g, dtype=np.float64), limit)
    uc = np.clip(np.asarray(u, dtype=np.float64), -limit, limit)
    silu_g = gc / (1.0 + np.exp(-gc))
    return silu_g * uc


# =============================================================================
# 5. Engram (`layers 1, 14`) Hashing, Binary Parsers & Gated Stream Fusion
# =============================================================================

ENGRAM_SHARD_MAGIC = 0x31344E4531565344  # b"DSV1EN41" little-endian
ENGRAM_SHARD_HEADER_BYTES = 4096
ENGRAM_RECORD_BYTES = 264
ENGRAM_TOKEN_MAP_MAGIC = b"DSENGR01"
ENGRAM_DEAD = -1


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % p == 0:
            return n == p
    d, r = n - 1, 0
    while d % 2 == 0:
        d //= 2
        r += 1
    for a in (2, 7, 61):
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(r - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def engram_primes_and_offsets(
    layer_ids: Sequence[int] = (1, 14),
    *,
    max_ngram: int = 4,
    n_heads: int = 8,
    engram_vocab_size: int = 16000000,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact [n_layers, (max_ngram-1)*n_heads] primes and cumulative offsets."""
    seen: set[int] = set()
    primes_all = []
    offsets_all = []
    for _ in layer_ids:
        per = []
        for _ in range(max_ngram - 1):
            cur = engram_vocab_size - 1
            for _ in range(n_heads):
                cur += 1
                while not _is_prime(cur) or cur in seen:
                    cur += 1
                seen.add(cur)
                per.append(cur)
        primes_all.append(per)
        offsets_all.append(np.cumsum([0, *per[:-1]]).tolist())
    return np.asarray(primes_all, dtype=np.int64), np.asarray(offsets_all, dtype=np.int64)


def engram_multipliers(
    layer_ids: Sequence[int] = (1, 14),
    *,
    max_ngram: int = 4,
    compressed_vocab: int = 99092,
) -> np.ndarray:
    """Compute exact [n_layers, max_ngram] odd int64 multipliers via default_rng(10007 * layer_id)."""
    bound = max(1, (np.iinfo(np.int64).max // compressed_vocab) // 2)
    rows = []
    for lid in layer_ids:
        v = np.random.default_rng(10007 * int(lid)).integers(0, bound, size=(max_ngram,), dtype=np.int64)
        rows.append(v * 2 + 1)
    return np.stack(rows, axis=0)


def engram_hash_rows(
    ids: Sequence[int] | np.ndarray,
    token_map: np.ndarray,
    multipliers: np.ndarray,
    primes: np.ndarray,
    offsets: np.ndarray,
    pad_compressed: int,
    *,
    dead: Sequence[bool] | np.ndarray | None = None,
    lookback: Sequence[int] | np.ndarray | None = None,
    n_heads: int = 8,
    max_ngram: int = 4,
) -> np.ndarray:
    """Hash token ids (+ optional lookback of <= 3 compressed ids) -> [T, n_layers, 24] int64 global rows."""
    ids_a = np.asarray(ids, dtype=np.int64).reshape(-1)
    tmap = np.asarray(token_map, dtype=np.int64)
    past = ids_a >= tmap.size
    cur = tmap[np.minimum(ids_a, tmap.size - 1)]
    if dead is not None:
        past = past | np.asarray(dead, dtype=bool).reshape(-1)
    cur = np.where(past, ENGRAM_DEAD, cur)

    lb = np.zeros(0, dtype=np.int64) if lookback is None else np.asarray(lookback, dtype=np.int64).reshape(-1)
    src = np.concatenate([lb, cur])
    T = cur.size
    n_layers = multipliers.shape[0]
    cols = (max_ngram - 1) * n_heads
    out = np.empty((T, n_layers, cols), dtype=np.int64)
    idx = np.arange(T, dtype=np.int64) + lb.size

    with np.errstate(over="ignore"):
        for li in range(n_layers):
            blocked = np.zeros(T, dtype=bool)
            rolling = np.zeros(T, dtype=np.int64)
            for s in range(max_ngram):
                j = idx - s
                before = j < 0
                v = np.where(before, pad_compressed, src[np.maximum(j, 0)])
                blocked = blocked | before | (v == ENGRAM_DEAD)
                val = np.where(blocked, pad_compressed, v)
                rolling = rolling ^ (val * multipliers[li, s])
                if s > 0:
                    sl = slice((s - 1) * n_heads, s * n_heads)
                    # NumPy % on int64 is floor-mod (always in [0, prime))
                    out[:, li, sl] = (rolling[:, None] % primes[li, sl][None, :]) + offsets[li, sl][None, :]
    return out


def engram_dequant_records(raw_u8: np.ndarray) -> np.ndarray:
    """Dequantize [R, H, 264] uint8 Engram records -> [R, H * 256] BF16-rounded float32."""
    raw = np.asarray(raw_u8, dtype=np.uint8)
    R, H, rb = raw.shape
    if rb != ENGRAM_RECORD_BYTES:
        raise ValueError(f"expected 264-byte Engram records, got {rb}")
    vals = fp8_e4m3fn_to_f32(raw[:, :, :256]).reshape(R, H, 8, 32)
    scales = ue8m0_to_f32(raw[:, :, 256:264])  # [R, H, 8]
    out = (vals * scales[:, :, :, None]).reshape(R, H * 256)
    return round_bf16(out)


def engram_fuse(
    x_streams: np.ndarray,
    kv: np.ndarray,
    qk: np.ndarray,
    *,
    keep: np.ndarray | None = None,
    eps: float = 1e-20,
    clamp: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """In-place semantics for Engram gated fusion: returns (updated_streams [R, 4, D], gates [R, 4])."""
    xs = round_bf16(x_streams)  # [R, 4, D]
    R, _, D = xs.shape
    kv_f = round_bf16(kv).reshape(R, 5, D)
    keys = kv_f[:, :4, :]
    val = kv_f[:, 4, :]  # [R, D]
    qk_f = np.asarray(qk, dtype=np.float32)  # [4, D]

    dp = np.sum((xs * qk_f[None, :, :]) * keys, axis=-1, dtype=np.float32)  # [R, 4]
    rx = np.float32(1.0) / np.sqrt(np.sum(xs * xs, axis=-1, dtype=np.float32) / np.float32(D) + np.float32(eps))
    rk = np.float32(1.0) / np.sqrt(np.sum(keys * keys, axis=-1, dtype=np.float32) / np.float32(D) + np.float32(eps))
    dot = ((dp * rx) * rk) / np.float32(math.sqrt(D))
    g = np.sqrt(np.maximum(np.abs(dot), np.float32(clamp)))
    signed_g = np.where(dot < np.float32(0.0), -g, g)
    gate = _sigmoid_f32(signed_g)
    if keep is not None:
        gate = (gate * np.asarray(keep, dtype=np.float32)[:, None]).astype(np.float32)
    updated = round_bf16(xs + gate[:, :, None] * val[:, None, :])
    return updated, gate


def parse_engram_shard_header(header_48b: bytes) -> dict[str, int]:
    """Parse first 48 bytes of a `DSV1EN41` local-NVMe Engram shard."""
    magic, layer, lo, hi, total, row_bytes = struct.unpack("<6Q", header_48b[:48])
    if magic != ENGRAM_SHARD_MAGIC:
        raise ValueError(f"bad Engram shard magic: {magic:#x}")
    return {"layer": layer, "lo": lo, "hi": hi, "total": total, "row_bytes": row_bytes}


def parse_engram_token_map_bin(data: bytes) -> dict:
    """Parse `engram-token-map.bin` (`DSENGR01` format)."""
    magic, rv, cv, pad, order, heads, nlayers = struct.unpack_from("<8s6I", data, 0)
    if magic != ENGRAM_TOKEN_MAP_MAGIC:
        raise ValueError(f"bad token map magic: {magic!r}")
    tok_sha = data[32:64].hex()
    cfg_sha = data[64:96].hex()
    off = 96
    cols = (order - 1) * heads
    layers = []
    for _ in range(nlayers):
        lid, rows = struct.unpack_from("<II", data, off)
        off += 8
        mults = list(struct.unpack_from(f"<{order}Q", data, off))
        off += 8 * order
        primes = list(struct.unpack_from(f"<{cols}I", data, off))
        off += 4 * cols
        offsets = list(struct.unpack_from(f"<{cols}I", data, off))
        off += 4 * cols
        layers.append({"layer_id": lid, "rows": rows, "multipliers": mults, "primes": primes, "offsets": offsets})
    token_map = np.frombuffer(data, dtype=np.uint32, count=rv, offset=off).copy()
    return {
        "raw_vocab": rv, "compressed_vocab": cv, "pad": pad, "order": order, "heads": heads,
        "tokenizer_sha256": tok_sha, "config_sha256": cfg_sha, "layers": layers, "token_map": token_map,
    }


# =============================================================================
# 6. DSpark 3-Layer Drafter Helpers (Non-Causal Window, SplitMix64, Markov Chain)
# =============================================================================

def _splitmix64_mix(x: int) -> int:
    mask = 0xFFFFFFFFFFFFFFFF
    x &= mask
    x = (x ^ (x >> 30)) & mask
    x = (x * 0xBF58476D1CE4E5B9) & mask
    x = (x ^ (x >> 27)) & mask
    x = (x * 0x94D049BB133111EB) & mask
    return (x ^ (x >> 31)) & mask


def dspark_keyed_uniform(seed: int, pos: int, token_id: int) -> float:
    """Exact keyed uniform u(seed, pos, id) in (0, 1) float64 matching dspark.py:keyed_uniform."""
    mask = 0xFFFFFFFFFFFFFFFF
    x = _splitmix64_mix((seed + 0x9E3779B97F4A7C15) & mask)
    x = _splitmix64_mix(x ^ ((pos * 0xD1B54A32D192ED03) & mask))
    x = _splitmix64_mix(x ^ (token_id & mask))
    return float(x >> 11) * 1.1102230246251565e-16 + 5.551115123125783e-17


def dspark_attention_meta(pos: int, block_size: int = 5, window: int = 128) -> tuple[list[int], int, int]:
    """Non-causal DSpark draft window: context positions [max(P-window,0)..P-1] + block [P..P+N-1]."""
    ctx = list(range(max(pos - window, 0), pos))
    return ctx, pos, pos + block_size - 1


def dspark_markov_chain(
    cand_ids: np.ndarray,
    base_vals: np.ndarray,
    markov_w1: np.ndarray,
    markov_w2: np.ndarray,
    anchor: int,
    *,
    hidden: np.ndarray | None = None,
    conf_w: np.ndarray | None = None,
    temperature: float = 0.0,
    seed: int = 0,
    pos0: int = 1,
    top_k: int = 0,
    top_p: float = 1.0,
    min_p: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Single-slot DSpark sequential Markov chain over N draft rows x C candidates.

    Returns (draft_tokens [N], biased_logits [N, C], conf [N] or None).
    """
    N, C = cand_ids.shape
    w1 = round_bf16(markov_w1)
    w2 = round_bf16(markov_w2)
    z_out = np.empty((N, C), dtype=np.float32)
    drafts = np.empty((N,), dtype=np.int32)
    confs = np.empty((N,), dtype=np.float32) if (hidden is not None and conf_w is not None) else None

    prev = int(anchor)
    for i in range(N):
        ids = cand_ids[i]
        live = ids >= 0
        me = w1[prev]  # [R_markov]
        z = np.full((C,), -np.inf, dtype=np.float32)
        for c in range(C):
            if live[c]:
                bias_dot = float(np.dot(w2[int(ids[c])].astype(np.float32), me.astype(np.float32)))
                z[c] = np.float32(float(base_vals[i, c]) + bias_dot)
        z_out[i] = z

        # Rank by (z desc, id asc)
        valid_idx = [c for c in range(C) if live[c]]
        ordered = sorted(valid_idx, key=lambda c: (-float(z[c]), int(ids[c])))
        if temperature <= 0.0:
            tok = int(ids[ordered[0]])
        else:
            temp = max(float(temperature), 1e-6)
            kk = top_k if top_k > 0 else len(ordered)
            kept = ordered[:kk]
            sc = {c: float(z[c]) / temp for c in kept}
            top_sc = sc[kept[0]]
            if 0.0 < top_p < 1.0:
                exps = [math.exp(sc[c] - top_sc) for c in kept]
                tot = sum(exps)
                new_kept, cum = [], 0.0
                for idx_r, (c, ev) in enumerate(zip(kept, exps)):
                    if idx_r == 0 or (cum / tot) < top_p:
                        new_kept.append(c)
                    cum += ev
                kept = new_kept
            if min_p > 0.0:
                thresh = top_sc + math.log(max(min_p, 1e-300))
                kept = [c for c in kept if sc[c] >= thresh]
            best_score, tok = -float("inf"), int(ids[kept[0]])
            for c in kept:
                u = dspark_keyed_uniform(seed, pos0 + i, int(ids[c]))
                gumbel = sc[c] - math.log(-math.log(u))
                if gumbel > best_score:
                    best_score = gumbel
                    tok = int(ids[c])

        drafts[i] = tok
        if confs is not None:
            feat = np.concatenate([round_bf16(hidden[i]), me]).astype(np.float32)
            logit_c = float(np.dot(feat, np.asarray(conf_w, dtype=np.float32)))
            confs[i] = np.float32(1.0 / (1.0 + math.exp(-logit_c)))
        prev = tok
    return drafts, z_out, confs


def dspark_accept(window: Sequence[int], target_chosen: Sequence[int]) -> tuple[int, list[int]]:
    """Lossless acceptance: window = [anchor, d_1..d_k], target_chosen = [c_0..c_k]."""
    accepted = 0
    for d, c in zip(window[1:], target_chosen):
        if int(d) != int(c):
            break
        accepted += 1
    return accepted, [int(c) for c in target_chosen[: accepted + 1]]


# =============================================================================
# 7. Real-Weight Golden Vectors & Comprehensive Self-Test Suite
# =============================================================================

# Real 16x16 tile [0, 0] int16 words extracted from `/mnt/models/dsv41-1214/Mia-AiLab-EXL3-2.5bpw`
_REAL_EXL3_TILES = {
    (2.5, "layers.0.ffn.experts.0.w1"): (
        [
            -5091, 14387, -14195, -9472, -2625, -25982, 26541, 30877, -25727, -9088,
            9875, -4009, -3005, -11595, -10354, 2034, -5122, 24995, 21228, 6743,
            -7056, 31343, -1955, -9761, -1916, 25149, -13249, 23187, -3683, -12648,
            -5352, -27164, 15317, 31, -32622, 7441, -27239, -9567, -21793, 19418,
        ],
        [0.390625, -0.42822265625, -0.52978515625, -0.455322265625,
         1.2841796875, -0.2386474609375, 0.174072265625, -1.4365234375],
        [0.390625, 0.458251953125, 0.7626953125, -1.369140625,
         -1.7685546875, 0.91845703125, 0.00495147705078125, 0.410888671875],
        3.416877746582e+00,
        1.626133597806e+01,
    ),
    (3.0, "mtp.0.ffn.experts.0.w1"): (
        [
            -1798, 15155, 4577, 27089, -19641, -25471, 31692, 25256, 16353, 24834,
            -21758, -9605, -6051, 19024, -17487, 22412, 9812, 4419, 30575, -29015,
            -30675, 7579, 2324, -16803, 27731, -8568, 23241, -7380, -8271, 1532,
            49, -7263, -17947, -6377, -23924, 22648, 10593, 7442, 14327, -24158,
            1944, 10517, 10564, -25390, 28052, -12486, -9295, -9677,
        ],
        [-0.31982421875, -0.69189453125, -1.8154296875, 0.93212890625,
         -1.5517578125, -1.009765625, 1.17578125, -0.0830078125],
        [-0.31982421875, -0.306396484375, -0.10333251953125, -0.51611328125,
         -0.52294921875, -0.50244140625, -0.110107421875, 1.845703125],
        -1.417025756836e+01,
        1.474438254433e+01,
    ),
    (5.0, "layers.0.attn.wkv"): (
        [
            -16620, 5779, 28122, -5239, 24876, -3688, 26999, -8322, -7830, -26120,
            10066, -23330, -13712, 18918, 3244, -22408, -11957, -4812, 27685, 12294,
            30483, -31540, -16850, 15276, -30763, -31538, 26973, -755, 2339, -21112,
            15595, 26257, 21054, -16311, 27384, 16937, -25809, -32399, 3093, -9427,
            13070, 32113, -20248, 5253, 10405, 5917, -8384, 29498, 26113, -17983,
            13841, 4316, 27650, 4207, 32524, 539, 21951, -4048, 25862, -11685,
            13154, -11762, -25838, -23432, 1529, -30107, -8667, 27064, -4220, 22229,
            -1778, -24898, 5770, -9418, 26457, 195, -5119, -10490, 2034, 22714,
        ],
        [-0.455322265625, -0.658203125, 0.228271484375, 1.40625,
         0.086181640625, -0.2724609375, -0.61083984375, 1.337890625],
        [-0.455322265625, 1.541015625, -0.9287109375, 0.9794921875,
         0.56005859375, -0.658203125, -0.482177734375, -1.0166015625],
        8.403755187988e+00,
        1.369617684035e+01,
    ),
    (6.0, "head"): (
        [
            -11313, 28438, 26053, -31578, -4811, 28522, 4056, -12252, -28412, -24670,
            18795, -20749, -25268, -6062, -10811, 13144, -19891, 7504, 17365, -16205,
            24822, 20862, 4197, 10263, 22821, 21965, 6269, 6614, 7458, 18079,
            -20417, -6254, 5402, -7932, -8213, 13227, 17381, 29624, 17602, -27135,
            3694, 14525, -1493, 9643, 12605, -8701, -30809, 18049, -31777, 28168,
            19068, 21489, -814, 7979, 24224, 28020, -19860, -12547, 29771, -29057,
            -3686, 7529, -27803, -1208, -24549, -2700, -29939, -5268, 10343, 27521,
            13757, -32403, 20792, 29806, 3892, 27633, -11955, -9062, -5819, 12308,
            -2772, 7761, -521, -19199, -7836, -21967, -8795, 17210, 9723, -4604,
            -22499, -10457, -11959, -15748, -11519, 21357,
        ],
        [-0.062744140625, -0.6513671875, 1.5205078125, 0.65478515625,
         0.8037109375, 0.228271484375, 0.71533203125, -0.63134765625],
        [-0.062744140625, -0.31982421875, -0.448486328125, 0.465087890625,
         -0.1439208984375, -0.0491943359375, -0.13720703125, -0.387451171875],
        -7.995971679688e+00,
        8.616572280079e+00,
    ),
}


def _self_test() -> None:
    rng = np.random.default_rng(42)

    # 1. Real 1214 EXL3 mul1 tile unpack + Hadamard dequant + TP=2 slicing equivalence
    for (bpw, name), (tile_i16, exp_row0, exp_diag, exp_sum, exp_l2) in _REAL_EXL3_TILES.items():
        tr = np.asarray(tile_i16, dtype=np.int16).reshape(1, 1, -1)
        wq = exl3_unpack(tr, bpw, "mul1")
        assert wq.shape == (16, 16) and wq.dtype == np.float16
        assert np.array_equal(wq[0, :8].astype(np.float64), np.asarray(exp_row0)), f"row0 mismatch {name}"
        assert np.array_equal(np.diag(wq)[:8].astype(np.float64), np.asarray(exp_diag)), f"diag mismatch {name}"
        assert abs(float(wq.astype(np.float64).sum()) - exp_sum) < 1e-9, f"sum mismatch {name}"
        assert abs(float(np.linalg.norm(wq.astype(np.float64))) - exp_l2) < 1e-9, f"l2 mismatch {name}"

    # Verify EXL3 forward == x @ dequantize AND exact TP=2 col/row split across 256x256
    tr_full = rng.integers(-32768, 32767, size=(16, 16, 40), dtype=np.int16)  # 2.5 bpw, K=256, N=256
    suh_full = rng.standard_normal(256).astype(np.float16)
    svh_full = rng.standard_normal(256).astype(np.float16)
    W_full = exl3_dequantize(tr_full, suh_full, svh_full, 2.5, "mul1")
    x_in = rng.standard_normal((3, 256))
    y_ref = exl3_forward(x_in, tr_full, suh_full, svh_full, 2.5, "mul1")
    assert np.max(np.abs(y_ref - x_in @ W_full)) < 1e-12

    # Col split
    c0 = exl3_dequantize(*exl3_tp_slice(tr_full, suh_full, svh_full, "col", 0, 2), 2.5, "mul1")
    c1 = exl3_dequantize(*exl3_tp_slice(tr_full, suh_full, svh_full, "col", 1, 2), 2.5, "mul1")
    assert np.max(np.abs(np.concatenate([c0, c1], axis=1) - W_full)) < 1e-14

    # Row split (partial sum equivalence)
    r0_t, r0_u, r0_v = exl3_tp_slice(tr_full, suh_full, svh_full, "row", 0, 2)
    r1_t, r1_u, r1_v = exl3_tp_slice(tr_full, suh_full, svh_full, "row", 1, 2)
    y_tp_row = exl3_forward(x_in[:, :128], r0_t, r0_u, r0_v, 2.5, "mul1") + exl3_forward(
        x_in[:, 128:], r1_t, r1_u, r1_v, 2.5, "mul1"
    )
    assert np.max(np.abs(y_tp_row - y_ref)) < 1e-12

    # 2. Single-Pass Delayed 4-Stream mHC + Sinkhorn-20 + Row-Invariance
    D = 128
    xs = round_bf16(rng.standard_normal((4, 4, D)).astype(np.float32))
    fn = (rng.standard_normal((24, 4 * D)) * 0.02).astype(np.float32)
    base = rng.standard_normal(24).astype(np.float32) * 0.1
    scale = np.array([0.5, 0.5, 0.5], dtype=np.float32)
    nw = np.ones(D, dtype=np.float32)

    out_site, coefs0 = mhc_site(xs, fn, base, scale, nw, pre_in=None)
    # Doubly stochastic check on Sinkhorn-20 output
    row_sums = np.sum(coefs0.comb, axis=-1)
    col_sums = np.sum(coefs0.comb, axis=-2)
    assert np.max(np.abs(row_sums - 1.0)) < 1e-4 and np.max(np.abs(col_sums - 1.0)) < 1e-4
    # Row invariance: row 2 alone == row 2 in batch of 4
    partials = rng.standard_normal((2, 4, D)).astype(np.float32)
    x_next_b, out_b, coefs_b, tap_b = mhc_boundary(xs, partials, coefs0, fn, base, scale, nw, need_tap=True)
    c0_single = MhcCoefs(coefs0.pre[2:3], coefs0.post[2:3], coefs0.comb[2:3])
    x_next_1, out_1, coefs_1, tap_1 = mhc_boundary(
        xs[2:3], partials[:, 2:3, :], c0_single, fn, base, scale, nw, need_tap=True
    )
    assert np.array_equal(x_next_b[2:3], x_next_1)
    assert np.array_equal(out_b[2:3], out_1)
    assert np.array_equal(tap_b[2:3], tap_1)
    assert np.max(np.abs(coefs_b.comb[2:3] - coefs_1.comb)) == 0.0

    # 3. CSA2 RoPE/YaRN + FP8 KV 584B codec + Indexer + Attention (with inverse RoPE)
    freqs_yarn = rope_inv_freq(64, 160000.0, factor=16.0, original_max=65536, beta_fast=32.0, beta_slow=1.0)
    cs = rope_table(freqs_yarn, 32)
    v_test = rng.standard_normal((4, 512))
    v_rt = apply_rope(apply_rope(v_test, cs, np.array([0, 3, 7, 15]), inverse=False), cs, np.array([0, 3, 7, 15]), inverse=True)
    assert np.max(np.abs(v_rt - v_test)) < 1e-6

    kv_raw = (rng.standard_normal((5, 512)) * 2.0).astype(np.float32)
    vals_u8, scales_u8 = kv_quantize_rows(kv_raw)
    assert vals_u8.shape == (5, 576) and scales_u8.shape == (5, 8)
    kv_rec = kv_dequantize_rows(vals_u8, scales_u8)
    assert np.max(np.abs(kv_rec[:, 448:] - round_bf16(kv_raw[:, 448:]))) == 0.0
    assert np.max(np.abs(kv_rec[:, :448] - kv_raw[:, :448])) < 0.5

    ik_raw = rng.standard_normal((6, 128)).astype(np.float32)
    ik_q = index_key_quantize(ik_raw)
    assert ik_q.shape == (6, 132)
    assert np.max(np.abs(index_key_dequantize(ik_q) - ik_raw)) < 0.4

    # Candidate block newest-block pinning
    sc_test = np.zeros(20, dtype=np.float64)
    sc_test[0] = 100.0
    sc_test[16:20] = -50.0  # newest block b=2 has tiny score, must still be pinned to +inf!
    cblocks = csa2_candidate_blocks(sc_test, nvis=20, block_size=8, topk_blocks=2)
    assert cblocks.tolist() == [0, 2], f"newest block not pinned: {cblocks}"

    # CSA2 attention sanity
    q_a = rng.standard_normal((2, 4, 512))
    comp_a = rng.standard_normal((4, 512))
    swa_a = {p: rng.standard_normal(512) for p in range(6)}
    o_a = csa2_attention(q_a, comp_a, [[0, 2], [0, 1, 3]], swa_a, [0, 0], [4, 5], [4, 5], np.zeros(4), cs)
    assert o_a.shape == (2, 4, 512) and np.all(np.isfinite(o_a))

    # 4. MoE sqrtsoftplus (including extreme negative logits z = -50!) & asymmetric SwiGLU
    x_moe = np.ones((2, 64), dtype=np.float32)
    wg_moe = np.full((16, 64), -1.0, dtype=np.float32)  # logits = -64 (naive log1p underflows to 0!)
    wg_moe[3] = -0.5  # logits = -32
    bias_moe = np.zeros(16, dtype=np.float32)
    bias_moe[7] = 10.0  # forces expert 7 to be picked, without entering weights
    picks, wts = moe_route(x_moe, wg_moe, bias_moe, topk=6, scale=1.5)
    assert picks.shape == (2, 7) and np.all(np.isfinite(wts))
    assert 7 in picks[0, :6] and picks[0, 6] == 16 and wts[0, 6] == 1.0
    assert abs(float(np.sum(wts[0, :6])) - 1.5) < 1e-12

    # Asymmetric SwiGLU: g negative is NOT clamped below -10, u IS clamped to [-10, 10]
    g_val = np.array([-20.0, 20.0])
    u_val = np.array([-20.0, 20.0])
    act = moe_swiglu(g_val, u_val, limit=10.0)
    assert abs(act[0] - ((-20.0 / (1.0 + math.exp(20.0))) * (-10.0))) < 1e-12
    assert abs(act[1] - ((10.0 / (1.0 + math.exp(-10.0))) * 10.0)) < 1e-12

    # 5. Engram primes, offsets, multipliers (verified against spark1 engram-token-map.bin.json!)
    primes, offsets = engram_primes_and_offsets((1, 14), max_ngram=4, n_heads=8, engram_vocab_size=16000000)
    mults = engram_multipliers((1, 14), max_ngram=4, compressed_vocab=99092)
    assert int(primes[0, 0]) == 16000057 and int(primes[0, 23]) == 16000463
    assert int(primes[1, 0]) == 16000477 and int(primes[1, 23]) == 16000889
    assert int(primes[0].sum()) == 384006168 and int(primes[1].sum()) == 384016682
    assert int(offsets[0, 12]) == 192001740 and int(offsets[1, 12]) == 192007016
    assert mults[0].tolist() == [76632096046245, 4839876093313, 35959672319349, 73987337458391]
    assert mults[1].tolist() == [67716810739261, 51510806800915, 30921347202721, 82619226485591]

    # Lookback invariance: hashing [t0..t7] at once == [t0..t3] then [t4..t7] with lookback
    fake_tmap = np.arange(1000, dtype=np.int64)
    seq = np.array([10, 20, 30, 40, 50, 60, 70, 80], dtype=np.int64)
    h_full = engram_hash_rows(seq, fake_tmap, mults, primes, offsets, pad_compressed=2)
    h_p1 = engram_hash_rows(seq[:4], fake_tmap, mults, primes, offsets, pad_compressed=2)
    h_p2 = engram_hash_rows(seq[4:], fake_tmap, mults, primes, offsets, pad_compressed=2, lookback=fake_tmap[seq[1:4]])
    assert np.array_equal(h_full, np.concatenate([h_p1, h_p2], axis=0))
    assert np.all(h_full >= 0) and np.all(h_full[:, 0, :] < 384006168)

    # Engram record dequant + fuse
    raw_rec = rng.integers(0, 256, size=(2, 24, 264), dtype=np.uint8)
    raw_rec[:, :, :256] &= 0x7E  # avoid NaN
    raw_rec[:, :, 256:] = 127    # scale = 1.0
    deq_e = engram_dequant_records(raw_rec)
    assert deq_e.shape == (2, 6144) and np.all(np.isfinite(deq_e))
    x_e = round_bf16(rng.standard_normal((2, 4, 64)).astype(np.float32))
    kv_e = round_bf16(rng.standard_normal((2, 5 * 64)).astype(np.float32))
    qk_e = round_bf16(rng.standard_normal((4, 64)).astype(np.float32))
    x_upd, gates = engram_fuse(x_e, kv_e, qk_e, keep=np.array([1.0, 0.0], dtype=np.float32))
    assert np.all(gates[1] == 0.0) and np.array_equal(x_upd[1], x_e[1])

    # 6. DSpark Markov chain + SplitMix64 + lossless accept
    u0 = dspark_keyed_uniform(12345, 10, 42)
    assert 0.0 < u0 < 1.0
    ctx, lo_d, hi_d = dspark_attention_meta(200, block_size=5, window=128)
    assert len(ctx) == 128 and ctx[0] == 72 and ctx[-1] == 199 and lo_d == 200 and hi_d == 204
    cand_ids = np.array([[1, 2, 3, 4], [5, 6, 7, 8], [1, 3, 5, 7]], dtype=np.int32)
    base_vals = np.array([[0.1, 0.5, 0.2, 0.3], [0.4, 0.2, 0.9, 0.1], [0.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    mw1 = np.zeros((16, 16), dtype=np.float32)
    mw2 = np.zeros((16, 16), dtype=np.float32)
    drafts, _, confs = dspark_markov_chain(
        cand_ids, base_vals, mw1, mw2, anchor=0,
        hidden=np.zeros((3, 32), dtype=np.float32), conf_w=np.zeros(48, dtype=np.float32),
    )
    assert drafts.tolist() == [2, 7, 1]  # tie on row 2 broken by lowest token id = 1
    assert confs is not None and np.allclose(confs, 0.5)
    acc, emitted = dspark_accept([0, 2, 7, 1], [2, 7, 9, 4])
    assert acc == 2 and emitted == [2, 7, 9]

    print("dsv41_reference.py: ALL SELF-TESTS PASSED (EXL3 real 2.5/3/5/6 bpw, mHC, CSA2, MoE, Engram, DSpark)")


if __name__ == "__main__":
    _self_test()
