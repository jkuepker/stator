"""Shared low-level scalar and vectorized dtype codecs (CPU-only, bit-exact to the Metal/Rust/CUDA references).

Includes:
- IEEE bfloat16 (RNE) <-> float32
- OCP FP8 E4M3 (finite fn, max=448.0, 0x7F/0xFF=NaN) <-> float32
- UE8M0 power-of-two exponent scales <-> float32
- OCP/NVFP4 E2M1 (sign + 3-bit mag: 0, 0.5, 1, 1.5, 2, 3, 4, 6) <-> float32
- Row-wise FP8 E4M3 & block-16 NVFP4 (RTN / fouroversix_mae) quantizers
"""

from __future__ import annotations

import numpy as np

FP8_E4M3_MAX: float = 448.0
NVFP4_GROUP: int = 16
NVFP4_OUTER_DEN: float = 2688.0  # 6.0 * 448.0
MXFP8_GROUP: int = 32

E2M1_POS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)
E2M1_TABLE = np.concatenate([E2M1_POS, -E2M1_POS]).astype(np.float32)


def _build_fp8_e4m3_table() -> np.ndarray:
    """Build exact 256-entry OCP FP8 E4M3fn decode LUT matching `fp8_e4m3_to_f32`."""
    lut = np.empty(256, dtype=np.float32)
    for b in range(256):
        sign = -1.0 if (b & 0x80) else 1.0
        e = (b >> 3) & 0x0F
        m = b & 0x07
        if e == 0x0F and m == 7:
            lut[b] = np.float32(np.nan)
        elif e == 0:
            lut[b] = np.float32(sign * (m / 8.0) * (2.0 ** -6))
        else:
            lut[b] = np.float32(sign * (1.0 + m / 8.0) * (2.0 ** (e - 7)))
    return lut


FP8_E4M3_TABLE: np.ndarray = _build_fp8_e4m3_table()
# Finite non-negative E4M3 codes 0..126 in strictly increasing order (`t[126] == 448.0`).
_E4M3_POS: np.ndarray = FP8_E4M3_TABLE[:127].copy()
_E4M3_MIDS: np.ndarray = 0.5 * (_E4M3_POS[:-1] + _E4M3_POS[1:])
# RNE tie-breaks: lo wins when lo is even, else hi (`lo + (lo & 1)`).
_E4M3_TIE_IS_ODD: np.ndarray = (np.arange(126, dtype=np.uint8) & 1) != 0


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    """Decode raw uint16 bfloat16 bit patterns to float32 (bitwise exact)."""
    u = np.asarray(u16, dtype=np.uint16).astype(np.uint32) << 16
    return u.view(np.float32)


def f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    """Encode float32 array to uint16 bfloat16 bit patterns using IEEE round-to-nearest-even."""
    f = np.asarray(x, dtype=np.float32)
    u = f.view(np.uint32)
    is_nan = np.isnan(f)
    lsb = (u >> 16) & np.uint32(1)
    rounded = ((u + np.uint32(0x7FFF) + lsb) >> 16).astype(np.uint16)
    nan_bits = ((u >> 16) | np.uint32(0x0040)).astype(np.uint16)
    return np.where(is_nan, nan_bits, rounded)


def fp8_e4m3_to_f32(codes: np.ndarray) -> np.ndarray:
    """Decode uint8 OCP FP8 E4M3 codes to float32."""
    return FP8_E4M3_TABLE[np.asarray(codes, dtype=np.uint8)]


def f32_to_fp8_e4m3(x: np.ndarray) -> np.ndarray:
    """Encode float32 values to uint8 OCP FP8 E4M3fn (RNE, saturating at +-448, NaN->0x7F)."""
    f = np.asarray(x, dtype=np.float32)
    flat = f.ravel()
    u = flat.view(np.uint32)
    sign = ((u >> 24) & np.uint32(0x80)).astype(np.uint8)
    a = np.abs(flat)
    is_nan = np.isnan(flat)

    # Vectorized binary search across the 127 sorted magnitudes [0..448.0].
    # First index with _E4M3_POS[hi] >= a:
    hi = np.searchsorted(_E4M3_POS, a, side="left")
    hi_clamped = np.clip(hi, 1, 126)
    lo = hi_clamped - 1
    dl = a - _E4M3_POS[lo]
    dh = _E4M3_POS[hi_clamped] - a

    pick = np.where(
        dl < dh,
        lo,
        np.where(dh < dl, hi_clamped, np.where((lo & 1) == 0, lo, hi_clamped)),
    )
    code = np.where(a >= _E4M3_POS[126], 126, np.where(hi == 0, 0, pick)).astype(np.uint8)
    out = sign | code
    out = np.where(is_nan, np.uint8(0x7F), out)
    return out.reshape(f.shape)


def ue8m0_to_f32(u8: np.ndarray) -> np.ndarray:
    """Decode MXFP8 UE8M0 scale bytes to float32 (`2^(u - 127)`, 255 -> NaN)."""
    u = np.asarray(u8, dtype=np.uint8).astype(np.uint32)
    bits = np.where(u == 0, np.uint32(0x00400000), np.where(u == 255, np.uint32(0x7FC00000), u << 23))
    return bits.view(np.float32)


def f32_to_fp4_e2m1(x: np.ndarray) -> np.ndarray:
    """Encode float32 values to 4-bit E2M1 codes (0..15) using RNE ties-to-even."""
    f = np.asarray(x, dtype=np.float32)
    u = f.view(np.uint32)
    # Match Rust `x.is_sign_negative() && x != 0.0` (so -0.0 maps to code 0).
    sign = np.where(((u & np.uint32(0x80000000)) != 0) & (f != 0.0), np.uint8(8), np.uint8(0))
    a = np.abs(f)

    # Boundaries between [0, 0.5, 1, 1.5, 2, 3, 4, 6] with tie-up parity matching nvfp4.rs:46-54.
    code = np.zeros(f.shape, dtype=np.uint8)
    code = np.where(a > 0.25, np.uint8(1), code)
    code = np.where(a >= 0.75, np.uint8(2), code)   # tie rounds up to even code 2 (1.0)
    code = np.where(a > 1.25, np.uint8(3), code)
    code = np.where(a >= 1.75, np.uint8(4), code)   # tie rounds up to even code 4 (2.0)
    code = np.where(a > 2.5, np.uint8(5), code)
    code = np.where(a >= 3.5, np.uint8(6), code)    # tie rounds up to even code 6 (4.0)
    code = np.where(a > 5.0, np.uint8(7), code)
    return sign | code


def fp4_e2m1_to_f32(codes: np.ndarray) -> np.ndarray:
    """Decode 4-bit E2M1 codes (0..15) to float32."""
    return E2M1_TABLE[np.asarray(codes, dtype=np.uint8) & np.uint8(0x0F)]


def pack_e2m1_pairs(codes: np.ndarray) -> np.ndarray:
    """Pack `[..., K]` 4-bit E2M1 codes into `[..., K//2]` uint8 (even index in low nibble)."""
    c = np.asarray(codes, dtype=np.uint8)
    if c.shape[-1] % 2 != 0:
        raise ValueError(f"pack_e2m1_pairs: trailing dim {c.shape[-1]} must be even")
    lo = c[..., 0::2] & np.uint8(0x0F)
    hi = (c[..., 1::2] & np.uint8(0x0F)) << np.uint8(4)
    return (lo | hi).astype(np.uint8)


def unpack_e2m1_pairs(packed: np.ndarray) -> np.ndarray:
    """Unpack `[..., K//2]` uint8 NVFP4 bytes into `[..., K]` E2M1 codes (0..15)."""
    p = np.asarray(packed, dtype=np.uint8)
    out = np.empty(p.shape[:-1] + (p.shape[-1] * 2,), dtype=np.uint8)
    out[..., 0::2] = p & np.uint8(0x0F)
    out[..., 1::2] = (p >> np.uint8(4)) & np.uint8(0x0F)
    return out


def quantize_fp8_per_row(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize `[N, K]` weights to FP8 E4M3 with independent per-row scales `[N]` f32."""
    wf = np.asarray(w, dtype=np.float32)
    if wf.ndim != 2:
        raise ValueError(f"Expected 2D weight, got {wf.shape}")
    row_amax = np.max(np.abs(wf), axis=1)
    scales = np.where(row_amax > 0.0, row_amax / np.float32(FP8_E4M3_MAX), np.float32(1.0)).astype(np.float32)
    q = f32_to_fp8_e4m3(wf / scales[:, None])
    return q, scales


def dequant_fp8_per_row(q: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Dequantize per-row FP8 E4M3 `[N, K]` + `[N]` f32 scales to float32."""
    return fp8_e4m3_to_f32(q) * np.asarray(scales, dtype=np.float32)[:, None]


def _quantize_nvfp4_chunk(
    wf_blk: np.ndarray,
    gs: np.float32,
    fouroversix_mae: bool,
) -> tuple[np.ndarray, np.ndarray]:
    nr, k = wf_blk.shape
    blocks = wf_blk.reshape(nr, k // NVFP4_GROUP, NVFP4_GROUP)
    bmax = np.max(np.abs(blocks), axis=2)

    sc6 = f32_to_fp8_e4m3((bmax / np.float32(6.0)) / gs)
    sd6 = fp8_e4m3_to_f32(sc6) * gs
    q6 = np.where(sd6[..., None] > 0.0, f32_to_fp4_e2m1(blocks / np.where(sd6[..., None] > 0.0, sd6[..., None], 1.0)), np.uint8(0))
    if not fouroversix_mae:
        return pack_e2m1_pairs(q6.reshape(nr, k)), sc6

    sc4 = f32_to_fp8_e4m3((bmax / np.float32(4.0)) / gs)
    sd4 = fp8_e4m3_to_f32(sc4) * gs
    q4 = np.where(sd4[..., None] > 0.0, f32_to_fp4_e2m1(blocks / np.where(sd4[..., None] > 0.0, sd4[..., None], 1.0)), np.uint8(0))

    err6 = np.sum(np.abs(blocks - fp4_e2m1_to_f32(q6) * sd6[..., None]), axis=2)
    err4 = np.sum(np.abs(blocks - fp4_e2m1_to_f32(q4) * sd4[..., None]), axis=2)
    use4 = err4 < err6
    sc = np.where(use4, sc4, sc6)
    q = np.where(use4[..., None], q4, q6)
    return pack_e2m1_pairs(q.reshape(nr, k)), sc


def quantize_nvfp4(
    w: np.ndarray,
    fouroversix_mae: bool = True,
    chunk_rows: int = 8192,
) -> tuple[np.ndarray, np.ndarray, np.float32]:
    """Quantize `[N, K]` (`K % 16 == 0`) weights to ModelOpt-compatible NVFP4 (chunked low-RAM)."""
    wf = np.asarray(w, dtype=np.float32)
    if wf.ndim != 2 or wf.shape[1] % NVFP4_GROUP != 0:
        raise ValueError(f"Expected 2D weight with K % 16 == 0, got {wf.shape}")
    n, k = wf.shape
    amax = float(np.max(np.abs(wf))) if n > 0 and k > 0 else 0.0
    gs = np.float32(amax / NVFP4_OUTER_DEN if amax > 0.0 else 1.0)
    if n <= chunk_rows:
        return (*_quantize_nvfp4_chunk(wf, gs, fouroversix_mae), gs)
    packed = np.empty((n, k // 2), dtype=np.uint8)
    scales = np.empty((n, k // NVFP4_GROUP), dtype=np.uint8)
    for r0 in range(0, n, chunk_rows):
        r1 = min(n, r0 + chunk_rows)
        p_c, s_c = _quantize_nvfp4_chunk(wf[r0:r1], gs, fouroversix_mae)
        packed[r0:r1] = p_c
        scales[r0:r1] = s_c
    return packed, scales, gs


def quantize_nvfp4_bf16_u16(
    w_u16: np.ndarray,
    fouroversix_mae: bool = True,
    chunk_rows: int = 8192,
) -> tuple[np.ndarray, np.ndarray, np.float32]:
    """Quantize `[N, K]` BF16 uint16 weights directly to NVFP4 without full-matrix F32 materialization."""
    wu = np.asarray(w_u16, dtype=np.uint16)
    if wu.ndim != 2 or wu.shape[1] % NVFP4_GROUP != 0:
        raise ValueError(f"Expected 2D uint16 weight with K % 16 == 0, got {wu.shape}")
    n, k = wu.shape
    amax = 0.0
    for r0 in range(0, n, chunk_rows):
        r1 = min(n, r0 + chunk_rows)
        cmax = float(np.max(np.abs(bf16_u16_to_f32(wu[r0:r1]))))
        if cmax > amax:
            amax = cmax
    gs = np.float32(amax / NVFP4_OUTER_DEN if amax > 0.0 else 1.0)
    packed = np.empty((n, k // 2), dtype=np.uint8)
    scales = np.empty((n, k // NVFP4_GROUP), dtype=np.uint8)
    for r0 in range(0, n, chunk_rows):
        r1 = min(n, r0 + chunk_rows)
        p_c, s_c = _quantize_nvfp4_chunk(bf16_u16_to_f32(wu[r0:r1]), gs, fouroversix_mae)
        packed[r0:r1] = p_c
        scales[r0:r1] = s_c
    return packed, scales, gs


def dequant_nvfp4(packed: np.ndarray, block_scales: np.ndarray, global_scale: float) -> np.ndarray:
    """Dequantize NVFP4 `[N, K//2]` u8 + `[N, K//16]` e4m3 u8 + `global_scale` f32 to f32."""
    codes = unpack_e2m1_pairs(packed)
    vals = fp4_e2m1_to_f32(codes)
    n, k = vals.shape
    sc = fp8_e4m3_to_f32(block_scales)
    return vals * np.repeat(sc, NVFP4_GROUP, axis=1) * np.float32(global_scale)
