// src/models/qwen4/kernels/qw4_nvfp4_mma.cu — Qwen4 v0.4.x SM121 (`sm_121a`) NVFP4_G16 routed-expert GEMMs for
// prefill / batched passes (rows >= 8): expert grouping (count / scan / scatter) + W4A16 expert-grouped GEMMs on
// warp-level `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` (FP32 accumulate).
//
// Fast-math TU (`*_mma.cu`, CudaBlackwell.cmake: --use_fast_math). Every multiply that defines a contract value uses
// non-ftz inline PTX (`mul.rn.f32`, `mul.rn.f16x2`, `cvt.rn.*`), so the compile flags cannot change the weight
// dequantisation or the s_tensor scaling. No sm_100a-only tensor-memory instructions (sm_121a has none): only
// `mma.sync` (warp-level) + shared memory.
//
// W4A16 (activations are never quantised): each B tile element is dequantised in registers as
//     bf16(e4m3(sb[e, n, k / 16]) * e2m1(q[e, n, k]))
// which is LOSSLESS — the product has <= 6 significant bits (15 * 3 = 45) and magnitude in [2^-10, 2688], so it is a
// normal FP16 / FP32 whose low 16 FP32 bits are zero (truncating to BF16 is exact; never subnormal, so ftz is
// irrelevant). On SM120+ (`__CUDA_ARCH__ >= 1200`), we scrub `-0` E2M1 nibbles (`0x8` -> `0x0`) in integer SWAR and
// use hardware PTX `cvt.rn.f16x2.e2m1x2` + `cvt.rn.f16x2.e4m3x2` + `mul.rn.f16x2` + `cvt.rn.bf16x2.f32`.
//
// Tile geometry:
//   - rows <= 32: `qw4_nvfp4_moe_grouped_gemv` (tile_m = 4, 256 threads / 8 warps/block, zero B SMEM staging,
//     SMEM activation cache for K <= 2048; falls back to BM=16 MMA when STATOR_NO_V06_MOE_GROUPED_GEMV=1).
//   - rows > 32:  `qw4_nvfp4_moe_mma` with BN = 64, BK = 64 (LDS = 72 uint16 = 144 B/row, 16B-aligned, bank-conflict
//     free), adaptive BM = 32 (32 < rows <= 1024, 256 threads, 2x4 warps) and BM = 64 (rows > 1024, 256 threads,
//     2x4 warps), launched once per projection with zero double-launch overhead.
// B loader uses coalesced 16B `uint4` packed-weight loads (32 nibbles) + `uint16_t` block-scale pair loads (2 E4M3).
//
// v0.8.0 dense W4A8 prefill: `qw4_nvfp4_dequant_to_fp8_row` (NVFP4_G16 [N, K] -> E4M3 [N, K] + F32 row_scale [N],
// `cvt.rn.satfinite.e4m3x2.f32`) feeding fp8row::fp8row_gemm_mma (nvfp4_dense_gemm_w4a8 in qw4_nvfp4_dispatch.cpp).
//
// v0.10.0 MoE W4A8 prefill (rows > 32, default when !hw_fp4_mma_enabled() on sm_89+): `qw4_nvfp4_moe_mma_w4a8_bm{32,64}`
// on `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32` with online per-(row, 64-wide k-tile) E4M3 quantisation of
// both A (BF16) and B (NVFP4, relative to the row's max block scale). Rollback: STATOR_NO_V10_MOE_W4A8=1 -> W4A16 BF16.
// v0.10.0 grouped Warp-GEMV (rows <= 32): register prefetch (2-deep) of the packed weights / block scales with the
// identical per-lane FMA order (bit-identical output). Rollback: STATOR_NO_V10_GROUPED_GEMV=1 -> v0.6 loop.
// v0.11.0 (rows <= 32 default): `qw4_nvfp4_moe_grouped_gemv_v16` (16-byte `__ldcs` weight chunks, HW f16x2 dequant,
// nvfp4_grouped_v16_lanes(K) lanes / row, dynamic swizzled BF16 SMEM <= 16 KiB). Rollback: STATOR_NO_V11_GROUPED_V16=1
// -> the v0.6 / v0.10 kernel (then STATOR_NO_V10_GROUPED_GEMV applies). W4A8: rel_q = mul.rn(s_q, rcp.rn(smax) * 64)
// (one rcp per row half and k-tile, no fdiv). Rollback: STATOR_NO_V11_W4A8_FAST=1 -> fdiv.rn(s_q, smax) * 64.
// v0.20.0 MoE W4A8 V2 (rows > 1024, default on): x pre-quantised to E4M3 once per token row (`qw4_nvfp4_w4a8_quant_rows`,
// staged in y) + `qw4_nvfp4_moe_mma_w4a8_ring_bm64_v2` gate_up (ring_bm64 geometry, cp.async E4M3 A, one barrier per
// k-tile); down_ares n_group 8. BITWISE == v0.17.0. Rollback: STATOR_NO_V20_MOE_W4A8_V2=1 (v0.18.0 spelling).
// v0.22.0 native mxf4nvf4 MoE (rows > 1024, d_ff == 512, preserve_h == false, sm_120+, default on): A quantised ONCE
// per projection into T (STATOR_V22_MXF4_TERMS, default 2) residual E2M1 + UE4M3 terms + an FP32 row scale
// (`qw4_nvfp4_mxf4_quant_rows_v22`; x staged in y, h in place), raw NVFP4_G16 weights cp.async'd straight into the
// m16n8k64 B operand (zero weight conversion, block scales applied by the tensor core), gate_up
// `qw4_nvfp4_moe_mma_fp4_ring_bm64_v22`, down `qw4_nvfp4_moe_mma_fp4_down_ares_bm64_v22` (n_group 8). Rollback:
// STATOR_NO_V22_MXF4_MOE=1 (v0.18.0 spelling) -> the W4A8 path above. Not bitwise neutral (more accurate than W4A8).
// v0.24.0 (v0.18.0 spelling, re-read on every launch, never cached):
//   * TP = 2 (routed d_ff = 256 per rank): the A-resident down kernels are templated on the resident K
//     (`qw4_nvfp4_moe_mma_fp4_down_ares_bm64_v22<T, 256>`: 4 k-tiles, 23,552 / 32,768 B static SMEM for T = 1 / 2 with
//     a 3-slot raw B ring; `qw4_nvfp4_moe_mma_w4a8_down_ares_bm64<256>`: 28,416 B), and V22 accepts d_ff == 256
//     (in-place h record 148 / 292 / 436 B <= 512 B per row; gate_up ring_bm64_v22 grid.x = 4 BN = 64 blocks).
//     The K = 512 instantiations are the v0.17.0 / v0.22.0 kernels unchanged. Rollback STATOR_NO_V24_MXF4_TP2=1 ->
//     the v0.23 dispatch for d_ff == 256 (V22 declined; W4A8 down on the raw ring, BITWISE == down_ares<256>).
//   * 1K prefill: rows in [512, 1024] (BM = 32 tier: 16..32 average pairs per expert at E = 256, top_k = 8) take the
//     V22 MoE on BM = 64 tiles when eligible (one weight pass per expert tile, no per-tile B conversion, one A
//     quantisation per row). Rollback STATOR_NO_V24_MXF4_1K=1 -> the v0.23 BM = 32 W4A8 kernels. rows > 1024 and
//     rows < 512 are untouched.

#include "qw4_nvfp4_dispatch.hpp"

#include "qw4_common.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

namespace stator::qwen4::detail {

// ===============================================================================================================
// Non-ftz IEEE RN primitives (inline PTX is immune to --use_fast_math / --ftz=true).
// ===============================================================================================================
__device__ __forceinline__ float qw4nm_mul_rn(float a, float b) {
    float d;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
    return d;
}

// E2M1 code -> exact FP32 (== qw4n_e2m1_to_f32 in qw4_nvfp4_exact.cu; pure bit construction, flag independent).
__device__ __forceinline__ float qw4nm_e2m1_to_f32(uint32_t c) {
    const uint32_t m    = c & 7u;
    const uint32_t mag  = (m < 2u) ? (m == 1u ? 0x3F000000u : 0u) : (((126u + (m >> 1)) << 23) | ((m & 1u) << 22));
    const uint32_t sign = (m != 0u) ? ((c & 8u) << 28) : 0u;
    return __uint_as_float(mag | sign);
}

// One nibble times the decoded block scale -> BF16 bits (exact: <= 6 significant bits, never subnormal).
__device__ __forceinline__ uint32_t qw4nm_nib_bf16(uint32_t nib, float s) {
    return __float_as_uint(qw4nm_mul_rn(qw4nm_e2m1_to_f32(nib & 0xFu), s)) >> 16;
}

// Portable scalar dequant: 8 packed E2M1 x one E4M3 scale -> 8 BF16 in a uint4.
__device__ __forceinline__ uint4 qw4nm_dequant8(uint32_t packed, uint32_t sbyte) {
    const float s = qw4_e4m3_to_f32(sbyte & 0xFFu);
    uint4       o;
    o.x = qw4nm_nib_bf16(packed, s) | (qw4nm_nib_bf16(packed >> 4, s) << 16);
    o.y = qw4nm_nib_bf16(packed >> 8, s) | (qw4nm_nib_bf16(packed >> 12, s) << 16);
    o.z = qw4nm_nib_bf16(packed >> 16, s) | (qw4nm_nib_bf16(packed >> 20, s) << 16);
    o.w = qw4nm_nib_bf16(packed >> 24, s) | (qw4nm_nib_bf16(packed >> 28, s) << 16);
    return o;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
// SM120+/SM121 hardware PTX dequant:
// Convert 2 packed E4M3FN bytes (sb_pair: low = s0, high = s1) -> broadcast FP16x2 pairs s0_2 = (s0, s0), s1_2 = (s1, s1).
__device__ __forceinline__ void qw4nm_e4m3x2_to_h2(uint16_t sb_pair, uint32_t& s0_2, uint32_t& s1_2) {
    uint32_t s_f16x2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(s_f16x2) : "h"(sb_pair));
    __half2 s01;
    std::memcpy(&s01, &s_f16x2, sizeof(s01));
    const __half2 h0 = __low2half2(s01);
    const __half2 h1 = __high2half2(s01);
    std::memcpy(&s0_2, &h0, sizeof(s0_2));
    std::memcpy(&s1_2, &h1, sizeof(s1_2));
}

// Dequant 8 packed E2M1 nibbles (uint32_t wpack) x broadcast FP16x2 scale `s2_raw` -> 8 BF16 in uint4.
__device__ __forceinline__ uint4 qw4nm_dequant8_h2(uint32_t wpack, uint32_t s2_raw) {
    // Scrub -0 nibbles (0x8) -> +0 (0x0) in integer SWAR so e2m1(-0) decodes to +0 identically to scalar reference.
    const uint32_t nz    = ((wpack & 0x77777777u) + 0x77777777u) & 0x88888888u;
    const uint32_t clean = (wpack & 0x77777777u) | ((wpack & 0x88888888u) & nz);
    uint32_t       h01, h23, h45, h67;
    asm("{\n"
        "  .reg .b8 b0, b1, b2, b3;\n"
        "  mov.b32 {b0, b1, b2, b3}, %4;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "  cvt.rn.f16x2.e2m1x2 %3, b3;\n"
        "}\n"
        : "=r"(h01), "=r"(h23), "=r"(h45), "=r"(h67)
        : "r"(clean));

    auto scale_pack = [&](uint32_t hraw) -> uint32_t {
        uint32_t prod;
        asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(prod) : "r"(hraw), "r"(s2_raw));
        __half2 p;
        std::memcpy(&p, &prod, sizeof(p));
        const float2        f2 = __half22float2(p);
        const __nv_bfloat162 b2 = __float22bfloat162_rn(f2);
        uint32_t            out;
        std::memcpy(&out, &b2, sizeof(out));
        return out;
    };

    uint4 o;
    o.x = scale_pack(h01);
    o.y = scale_pack(h23);
    o.z = scale_pack(h45);
    o.w = scale_pack(h67);
    return o;
}
#endif

// Dequant 8 packed E2M1 nibbles (uint32_t wpack) x 1 E4M3 scale byte -> 8 exact FP32 weights.
// Immune to --use_fast_math / --ftz=true via hardware PTX cvt.rn.f16x2.{e2m1x2,e4m3x2} + mul.rn.f16x2 on SM120+.
__device__ __forceinline__ void qw4nm_dequant8_f32(uint32_t wpack, uint8_t sb_byte, float* wf) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    const uint32_t nz    = ((wpack & 0x77777777u) + 0x77777777u) & 0x88888888u;
    const uint32_t clean = (wpack & 0x77777777u) | ((wpack & 0x88888888u) & nz);

    uint32_t             h_sb_u;
    const unsigned short sb2 = static_cast<unsigned short>(uint32_t(sb_byte) | (uint32_t(sb_byte) << 8));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h_sb_u) : "h"(sb2));

    uint32_t h0, h1, h2, h3;
    asm("{\n"
        "  .reg .b8 b0, b1, b2, b3;\n"
        "  mov.b32 {b0, b1, b2, b3}, %4;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "  cvt.rn.f16x2.e2m1x2 %3, b3;\n"
        "}\n"
        : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3)
        : "r"(clean));

    auto mul_to_f2 = [&](uint32_t hraw) -> float2 {
        uint32_t prod;
        asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(prod) : "r"(hraw), "r"(h_sb_u));
        __half2 p;
        std::memcpy(&p, &prod, sizeof(p));
        return __half22float2(p);
    };

    const float2 f0 = mul_to_f2(h0);
    const float2 f1 = mul_to_f2(h1);
    const float2 f2 = mul_to_f2(h2);
    const float2 f3 = mul_to_f2(h3);
    wf[0]           = f0.x;
    wf[1]           = f0.y;
    wf[2]           = f1.x;
    wf[3]           = f1.y;
    wf[4]           = f2.x;
    wf[5]           = f2.y;
    wf[6]           = f3.x;
    wf[7]           = f3.y;
#else
    const float s = qw4_e4m3_to_f32(sb_byte);
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        wf[j] = qw4nm_mul_rn(qw4nm_e2m1_to_f32((wpack >> (4u * j)) & 0xFu), s);
    }
#endif
}

// Dequant 32 packed E2M1 nibbles (uint4: two 16-element blocks) x 2 E4M3 scales (uint16_t) -> 4 uint4 (32 BF16).
__device__ __forceinline__ void qw4nm_dequant32(uint4 wpack, uint16_t sb_pair, uint4& o0, uint4& o1, uint4& o2,
                                                uint4& o3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint32_t s0_2, s1_2;
    qw4nm_e4m3x2_to_h2(sb_pair, s0_2, s1_2);
    o0 = qw4nm_dequant8_h2(wpack.x, s0_2);
    o1 = qw4nm_dequant8_h2(wpack.y, s0_2);
    o2 = qw4nm_dequant8_h2(wpack.z, s1_2);
    o3 = qw4nm_dequant8_h2(wpack.w, s1_2);
#else
    const uint32_t s0 = sb_pair & 0xFFu;
    const uint32_t s1 = sb_pair >> 8;
    o0                = qw4nm_dequant8(wpack.x, s0);
    o1                = qw4nm_dequant8(wpack.y, s0);
    o2                = qw4nm_dequant8(wpack.z, s1);
    o3                = qw4nm_dequant8(wpack.w, s1);
#endif
}

__device__ __forceinline__ uint32_t qw4nm_ld32(const uint16_t* p) {
    return *reinterpret_cast<const uint32_t*>(p);
}

__device__ __forceinline__ void qw4nm_mma_bf16_16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, "
                 "{%8, %9}, {%0, %1, %2, %3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
__device__ __forceinline__ void qw4nm_mma_mxf4_16864(float* d, const uint32_t* a, const uint32_t* b, const float* c,
                                                     uint32_t sa, uint32_t sb) {
    asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, %14, {0, 0}, %15, {0, 0};\n"
                 : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "f"(c[0]), "f"(c[1]), "f"(c[2]),
                   "f"(c[3]), "r"(sa), "r"(sb));
}
#endif

// Probe kernel for SM121 mxf4nvf4.block_scale.scale_vec::4X.m16n8k64 fragment & scale operand layout.
__global__ void qw4_nvfp4_mxf4_mma_probe(uint32_t n_cases, const uint32_t* a_frags, const uint32_t* b_frags,
                                         const uint32_t* sa_regs, const uint32_t* sb_regs, const float* c_frags,
                                         float* d_frags) {
    const uint32_t cid  = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    if (cid >= n_cases || lane >= 32u) {
        return;
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    const uint32_t* ap = a_frags + uint64_t(cid) * 128u + lane * 4u;
    const uint32_t* bp = b_frags + uint64_t(cid) * 64u + lane * 2u;
    const uint32_t  sa = sa_regs[uint64_t(cid) * 32u + lane];
    const uint32_t  sb = sb_regs[uint64_t(cid) * 32u + lane];
    const uint32_t  a[4] = {ap[0], ap[1], ap[2], ap[3]};
    const uint32_t  b[2] = {bp[0], bp[1]};
    float           c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (c_frags != nullptr) {
        const float* cp = c_frags + uint64_t(cid) * 128u + lane * 4u;
        c[0]            = cp[0];
        c[1]            = cp[1];
        c[2]            = cp[2];
        c[3]            = cp[3];
    }
    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    qw4nm_mma_mxf4_16864(d, a, b, c, sa, sb);
    float* dp = d_frags + uint64_t(cid) * 128u + lane * 4u;
    dp[0]     = d[0];
    dp[1]     = d[1];
    dp[2]     = d[2];
    dp[3]     = d[3];
#else
    float* dp = d_frags + uint64_t(cid) * 128u + lane * 4u;
    dp[0]     = 0.0f;
    dp[1]     = 0.0f;
    dp[2]     = 0.0f;
    dp[3]     = 0.0f;
#endif
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
// Magnitude merge that preserves non-finite inputs (+Inf or NaN -> +Inf), since fmaxf drops NaNs.
__device__ __forceinline__ float qw4nm_abs_merge(float acc, float v) {
    return (!isfinite(v)) ? __uint_as_float(0x7F800000u) : fmaxf(acc, fabsf(v));
}

// Exact power-of-2 >= amax / 1024.0f, safe across full BF16 range (subnormals to ~3.3e38).
// Returns qNaN for non-finite `amax` so Inf/NaN input rows propagate cleanly without finite masking.
__device__ __forceinline__ float qw4nm_pow2_ceil_div1024(float amax) {
    if (!isfinite(amax)) {
        return __uint_as_float(0x7FC00000u);
    }
    if (!(amax > 0.0f)) {
        return 0.0f;
    }
    const bool     tiny = (amax < 3.01e-35f);
    const float    v    = tiny ? (amax * 16384.0f) : (amax * 0.0009765625f);
    const uint32_t u    = (__float_as_uint(v) + 0x007FFFFFu) & 0x7F800000u;
    const float    p    = __uint_as_float(u);
    return tiny ? (p * 5.960464477539063e-8f) : p;
}

// Smallest normal UE4M3 code in [8..126] (or 0 if v <= 0) whose value >= v.
// With s_row normalizing row max to (128, 256], dominant blocks stay in [2^-6, 448] without branches.
__device__ __forceinline__ uint32_t qw4nm_ue4m3_ceil(float v) {
    if (!(v > 0.0f)) {
        return 0u;
    }
    const float    vc = fminf(fmaxf(v, 0.015625f), 448.0f);
    const uint32_t u  = __float_as_uint(vc);
    const uint32_t c  = ((u + 0x000FFFFFu) >> 20) - 960u;
    return (c > 126u) ? 126u : c;
}

__device__ __forceinline__ float qw4nm_ue4m3_to_f32(uint32_t c) {
    return (c == 0u) ? 0.0f : __uint_as_float((c + 960u) << 20);
}

// Quantize 8 floats in r[0..7] (scaled by inv_sb) to 8 packed E2M1 nibbles via SM121 cvt.rn.satfinite.e2m1x2.f32,
// optionally subtracting q * s_blk from r[0..7] using hardware cvt.rn.f16x2.e2m1x2.
__device__ __forceinline__ uint32_t qw4nm_quant8_e2m1(float* r, float inv_sb, float s_blk, bool compute_res) {
    uint32_t packed;
    if (compute_res) {
        uint32_t h0, h1, h2, h3;
        asm("{\n"
            "  .reg .b8 q0, q1, q2, q3;\n"
            "  cvt.rn.satfinite.e2m1x2.f32 q0, %6, %5;\n"
            "  cvt.rn.satfinite.e2m1x2.f32 q1, %8, %7;\n"
            "  cvt.rn.satfinite.e2m1x2.f32 q2, %10, %9;\n"
            "  cvt.rn.satfinite.e2m1x2.f32 q3, %12, %11;\n"
            "  mov.b32 %0, {q0, q1, q2, q3};\n"
            "  cvt.rn.f16x2.e2m1x2 %1, q0;\n"
            "  cvt.rn.f16x2.e2m1x2 %2, q1;\n"
            "  cvt.rn.f16x2.e2m1x2 %3, q2;\n"
            "  cvt.rn.f16x2.e2m1x2 %4, q3;\n"
            "}\n"
            : "=r"(packed), "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3)
            : "f"(r[0] * inv_sb), "f"(r[1] * inv_sb), "f"(r[2] * inv_sb), "f"(r[3] * inv_sb), "f"(r[4] * inv_sb),
              "f"(r[5] * inv_sb), "f"(r[6] * inv_sb), "f"(r[7] * inv_sb));
        const uint32_t hs[4] = {h0, h1, h2, h3};
#pragma unroll
        for (uint32_t p = 0u; p < 4u; ++p) {
            __half2 hp;
            std::memcpy(&hp, &hs[p], sizeof(hp));
            const float2 qf = __half22float2(hp);
            r[p * 2u]       = fmaf(-qf.x, s_blk, r[p * 2u]);
            r[p * 2u + 1u]  = fmaf(-qf.y, s_blk, r[p * 2u + 1u]);
        }
    } else {
        asm("{\n"
            "  .reg .b8 q0, q1, q2, q3;\n"
            "  cvt.rn.satfinite.e2m1x2.f32 q0, %2, %1;\n"
            "  cvt.rn.satfinite.e2m1x2.f32 q1, %4, %3;\n"
            "  cvt.rn.satfinite.e2m1x2.f32 q2, %6, %5;\n"
            "  cvt.rn.satfinite.e2m1x2.f32 q3, %8, %7;\n"
            "  mov.b32 %0, {q0, q1, q2, q3};\n"
            "}\n"
            : "=r"(packed)
            : "f"(r[0] * inv_sb), "f"(r[1] * inv_sb), "f"(r[2] * inv_sb), "f"(r[3] * inv_sb), "f"(r[4] * inv_sb),
              "f"(r[5] * inv_sb), "f"(r[6] * inv_sb), "f"(r[7] * inv_sb));
    }
    return packed;
}
#endif

// Probe kernel for testing hardware PTX dequant vs scalar dequant across all (e2m1, e4m3) pairs.
__global__ void qw4_nvfp4_dequant_probe(const uint4* wpacks, const uint16_t* sb_pairs, uint32_t n_pairs,
                                        uint4* out_bf16, uint4* out_scalar_bf16) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_pairs) {
        return;
    }
    const uint4    wp = wpacks[i];
    const uint16_t sb = sb_pairs[i];
    uint4          o0, o1, o2, o3;
    qw4nm_dequant32(wp, sb, o0, o1, o2, o3);
    out_bf16[i * 4u + 0u] = o0;
    out_bf16[i * 4u + 1u] = o1;
    out_bf16[i * 4u + 2u] = o2;
    out_bf16[i * 4u + 3u] = o3;
    if (out_scalar_bf16 != nullptr) {
        const uint32_t s0                  = sb & 0xFFu;
        const uint32_t s1                  = sb >> 8;
        out_scalar_bf16[i * 4u + 0u]       = qw4nm_dequant8(wp.x, s0);
        out_scalar_bf16[i * 4u + 1u]       = qw4nm_dequant8(wp.y, s0);
        out_scalar_bf16[i * 4u + 2u]       = qw4nm_dequant8(wp.z, s1);
        out_scalar_bf16[i * 4u + 3u]       = qw4nm_dequant8(wp.w, s1);
    }
}

// ===============================================================================================================
// Routed-expert grouping: count -> scan (offsets + tile list) -> scatter (pairs grouped by expert).
// ===============================================================================================================
__global__ void qw4_nvfp4_moe_count(const int32_t* ids, uint32_t n_pairs, uint32_t n_experts, uint32_t* counts,
                                    uint16_t* y, uint32_t d_model) {
    const uint32_t pi = blockIdx.x * blockDim.x + threadIdx.x;
    if (pi >= n_pairs) {
        return;
    }
    const int32_t e = ids[pi];
    if (e >= 0 && uint32_t(e) < n_experts) {
        atomicAdd(&counts[uint32_t(e)], 1u);
    } else {
        // Invalid expert id: this pair contributes exactly 0 to the combine (deterministic, never garbage).
        uint16_t* yr = y + uint64_t(pi) * d_model;
        for (uint32_t d = 0u; d < d_model; ++d) {
            yr[d] = 0u;
        }
    }
}

// Single thread (E <= 1024): exclusive prefix + tile list in ascending expert order for the host-selected `tile_m`.
// `nvfp4_ws_layout` guarantees `t <= L.max_tiles` for every valid routing and every tile_m >= the layout's BM: with
// a = #non-empty experts <= min(E, P), t = sum ceil(c_e / tile_m) <= a + floor((P - a) / tile_m) <= the bound at
// min(E, P) (f(a) = a + floor((P - a) / tile_m) is non-decreasing in a) = nvfp4_tile_bound(P, E, tile_m), which is
// non-increasing in tile_m (v0.20.0 tile_m = 128 never needs more descriptors than tile_m = 64).
__global__ void qw4_nvfp4_moe_scan(const uint32_t* counts, uint32_t n_experts, uint32_t tile_m, uint32_t* offsets,
                                   uint32_t* n_tiles, uint32_t* tile_e, uint32_t* tile_m0) {
    if (threadIdx.x != 0u || blockIdx.x != 0u) {
        return;
    }
    uint32_t off = 0u;
    uint32_t t   = 0u;
    for (uint32_t e = 0u; e < n_experts; ++e) {
        const uint32_t c = counts[e];
        offsets[e]       = off;
        for (uint32_t m0 = 0u; m0 < c; m0 += tile_m) {
            tile_e[t]  = e;
            tile_m0[t] = m0;
            ++t;
        }
        off += c;
    }
    offsets[n_experts] = off;
    n_tiles[0]         = t;
}

__global__ void qw4_nvfp4_moe_scatter(const int32_t* ids, uint32_t n_pairs, uint32_t n_experts, const uint32_t* offsets,
                                      uint32_t* cursor, uint32_t* perm) {
    const uint32_t pi = blockIdx.x * blockDim.x + threadIdx.x;
    if (pi >= n_pairs) {
        return;
    }
    const int32_t e = ids[pi];
    if (e >= 0 && uint32_t(e) < n_experts) {
        const uint32_t slot                = atomicAdd(&cursor[uint32_t(e)], 1u);
        perm[offsets[uint32_t(e)] + slot] = pi;
    }
}

// ===============================================================================================================
// qw4_nvfp4_moe_mma<kGateUp, kBM>: expert-grouped NVFP4 W4A16 GEMM tile on mma.sync m16n8k16 BF16.
//   A rows are gathered per pair (gate_up: x[pair / top_k], down: h[pair]); B = packed E2M1 rows of expert e
//   dequantised losslessly with their block-16 E4M3 scale; accumulators hold the UNSCALED W . a, multiplied by
//   s_tensor[e] in the epilogue.
// ===============================================================================================================
struct Qw4Nvfp4MmaParams {
    uint32_t top_k;
    uint32_t k_dim;    // reduction dim: D (gate_up) | I (down)
    uint32_t n_dim;    // output dim:    I (gate_up) | D (down)
    uint32_t a_stride; // elements between gathered A rows: D (x) | I (h)
    uint32_t w4a8_fast; // v0.11.0: 1 => W4A8 B scaling by rcp.rn(smax) * 64 (no per-half fdiv); host-read flag
};

inline constexpr uint32_t kQw4NvBM     = ::stator::qwen4::nvfp4::kNvfp4MoeTileM;
inline constexpr uint32_t kQw4NvBN     = ::stator::qwen4::nvfp4::kNvfp4MoeTileN;
inline constexpr uint32_t kQw4NvBK     = ::stator::qwen4::nvfp4::kNvfp4MoeTileK;
inline constexpr uint32_t kQw4NvLDS    = kQw4NvBK + 8u; // 72 uint16 (144 B/row): 16B-aligned, bank-conflict free
inline constexpr uint32_t kQw4NvNoPair = 0xFFFFFFFFu;

static_assert(kQw4NvBM == 64u && kQw4NvBN == 64u && kQw4NvBK == 64u, "loader mapping assumes 64 x 64 x 64 max tiles");

template <bool kGateUp, uint32_t kBM>
__device__ __forceinline__ void qw4_nvfp4_moe_mma_impl(const uint16_t* asrc, const uint8_t* w0, const uint8_t* sb0,
                                                       const float* st0, const uint8_t* w1, const uint8_t* sb1,
                                                       const float* st1, const uint32_t* offsets,
                                                       const uint32_t* n_tiles, const uint32_t* tile_e,
                                                       const uint32_t* tile_m0, const uint32_t* perm,
                                                       const uint16_t* wts, uint16_t* out, Qw4Nvfp4MmaParams p) {
    static_assert(kBM == 16u || kBM == 32u || kBM == 64u, "BM must be 16, 32, or 64");
    constexpr uint32_t BM             = kBM;
    constexpr uint32_t BN             = kQw4NvBN;
    constexpr uint32_t BK             = kQw4NvBK;
    constexpr uint32_t LDS            = kQw4NvLDS;
    constexpr uint32_t NB             = kGateUp ? 2u : 1u;
    constexpr uint32_t kThreads       = (kBM == 16u) ? 128u : 256u;
    constexpr uint32_t kMT            = (kBM == 64u) ? 2u : 1u;
    constexpr uint32_t kARowsPerChunk = kThreads >> 3;
    constexpr uint32_t kAChunks       = kBM / kARowsPerChunk;

    const uint32_t tile = blockIdx.y;
    if (tile >= n_tiles[0]) {
        return; // block-uniform
    }

    __shared__ __align__(16) uint16_t sa[BM * LDS];
    __shared__ __align__(16) uint16_t sb[NB][BN * LDS];
    __shared__ uint32_t spair[BM];

    const uint32_t e    = tile_e[tile];
    const uint32_t m0   = tile_m0[tile];
    const uint32_t g0   = offsets[e];
    const uint32_t cnt  = offsets[e + 1u] - g0;
    const uint32_t n0   = blockIdx.x * BN;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wm   = (kThreads == 256u) ? (warp & 1u) : 0u;
    const uint32_t wn   = (kThreads == 256u) ? (warp >> 1u) : warp;
    const uint32_t gid  = lane >> 2;
    const uint32_t tig  = lane & 3u;

    if (tid < BM) {
        spair[tid] = (m0 + tid < cnt) ? perm[g0 + m0 + tid] : kQw4NvNoPair;
    }
    __syncthreads();

    // A loader: 8 threads/row x (kThreads/8) rows/chunk => 1 uint4 (8 BF16) per chunk; kAChunks = 1 (BM=16/32) or 2.
    const uint32_t  arow_l = tid >> 3;
    const uint32_t  ach_l  = tid & 7u;
    bool            a_ok[kAChunks];
    const uint16_t* arow[kAChunks];
#pragma unroll
    for (uint32_t ac = 0u; ac < kAChunks; ++ac) {
        const uint32_t lp       = spair[arow_l + ac * kARowsPerChunk];
        a_ok[ac]                = (lp != kQw4NvNoPair);
        const uint64_t arow_idx = a_ok[ac] ? (kGateUp ? uint64_t(lp / p.top_k) : uint64_t(lp)) : 0ull;
        arow[ac]                = asrc + arow_idx * p.a_stride + ach_l * 8u;
    }

    // B loader: BK = 64 -> 64 rows x 32 B = 128 coalesced uint4s + 128 uint16_t scale pairs per operand.
    //   * BM = 16 (128 threads): each thread loads 1 uint4 + 1 uint16_t per operand b in [0, NB).
    //   * BM = 32 / 64 (256 threads): for gate_up (NB=2), tid 0..127 load b=0 and tid 128..255 load b=1;
    //     for down (NB=1), tid 0..127 load b=0.
    const uint32_t b_slot   = (kThreads == 256u && kGateUp) ? (tid >> 7) : 0u;
    const bool     b_active = (kThreads == 256u && !kGateUp) ? (tid < 128u) : true;
    const uint32_t b_tid    = tid & 127u;
    const uint32_t brow_l   = b_tid >> 1;
    const uint32_t bhalf_l  = b_tid & 1u;
    const uint64_t brow_idx = uint64_t(e) * p.n_dim + n0 + brow_l;
    const uint64_t woff0    = brow_idx * uint64_t(p.k_dim >> 1) + bhalf_l * 16u;
    const uint64_t sboff0   = brow_idx * uint64_t(p.k_dim >> 4) + bhalf_l * 2u;

    const uint8_t* const brow0 = (b_slot == 0u ? w0 : w1) + woff0;
    const uint8_t* const bscl0 = (b_slot == 0u ? sb0 : sb1) + sboff0;
    const uint8_t* const brow1 = (kGateUp ? w1 : w0) + woff0;
    const uint8_t* const bscl1 = (kGateUp ? sb1 : sb0) + sboff0;

    float acc[NB][kMT][2][4];
#pragma unroll
    for (uint32_t b = 0u; b < NB; ++b) {
#pragma unroll
        for (uint32_t mt = 0u; mt < kMT; ++mt) {
#pragma unroll
            for (uint32_t nt_i = 0u; nt_i < 2u; ++nt_i) {
#pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    acc[b][mt][nt_i][i] = 0.0f;
                }
            }
        }
    }

    // Register prefetch of k-tile 0.
    uint4 ra[kAChunks];
#pragma unroll
    for (uint32_t ac = 0u; ac < kAChunks; ++ac) {
        ra[ac] = a_ok[ac] ? __ldg(reinterpret_cast<const uint4*>(arow[ac])) : make_uint4(0u, 0u, 0u, 0u);
    }
    constexpr uint32_t kBRegs = (kThreads == 256u) ? 1u : NB;
    uint4              rw[kBRegs];
    uint16_t           rs[kBRegs];
    if (b_active) {
        rw[0] = __ldg(reinterpret_cast<const uint4*>(brow0));
        rs[0] = __ldg(reinterpret_cast<const uint16_t*>(bscl0));
        if constexpr (kBRegs == 2u) {
            rw[1] = __ldg(reinterpret_cast<const uint4*>(brow1));
            rs[1] = __ldg(reinterpret_cast<const uint16_t*>(bscl1));
        }
    }

    const uint32_t nk = p.k_dim / BK;
    for (uint32_t kt = 0u; kt < nk; ++kt) {
        // Stage prefetched A and dequantised B tiles into shared memory.
#pragma unroll
        for (uint32_t ac = 0u; ac < kAChunks; ++ac) {
            *reinterpret_cast<uint4*>(&sa[(arow_l + ac * kARowsPerChunk) * LDS + ach_l * 8u]) = ra[ac];
        }
        if (b_active) {
            uint4 o0, o1, o2, o3;
            qw4nm_dequant32(rw[0], rs[0], o0, o1, o2, o3);
            uint16_t* const sbp0 = &sb[b_slot][brow_l * LDS + bhalf_l * 32u];
            *reinterpret_cast<uint4*>(sbp0 + 0u)  = o0;
            *reinterpret_cast<uint4*>(sbp0 + 8u)  = o1;
            *reinterpret_cast<uint4*>(sbp0 + 16u) = o2;
            *reinterpret_cast<uint4*>(sbp0 + 24u) = o3;
            if constexpr (kBRegs == 2u) {
                qw4nm_dequant32(rw[1], rs[1], o0, o1, o2, o3);
                uint16_t* const sbp1 = &sb[1u][brow_l * LDS + bhalf_l * 32u];
                *reinterpret_cast<uint4*>(sbp1 + 0u)  = o0;
                *reinterpret_cast<uint4*>(sbp1 + 8u)  = o1;
                *reinterpret_cast<uint4*>(sbp1 + 16u) = o2;
                *reinterpret_cast<uint4*>(sbp1 + 24u) = o3;
            }
        }
        __syncthreads();

        // Prefetch the next k-tile while this one is consumed.
        if (kt + 1u < nk) {
            const uint32_t k1 = (kt + 1u) * BK;
#pragma unroll
            for (uint32_t ac = 0u; ac < kAChunks; ++ac) {
                ra[ac] = a_ok[ac] ? __ldg(reinterpret_cast<const uint4*>(arow[ac] + k1)) : make_uint4(0u, 0u, 0u, 0u);
            }
            if (b_active) {
                const uint64_t kw = k1 >> 1;
                const uint64_t ks = k1 >> 4;
                rw[0]             = __ldg(reinterpret_cast<const uint4*>(brow0 + kw));
                rs[0]             = __ldg(reinterpret_cast<const uint16_t*>(bscl0 + ks));
                if constexpr (kBRegs == 2u) {
                    rw[1] = __ldg(reinterpret_cast<const uint4*>(brow1 + kw));
                    rs[1] = __ldg(reinterpret_cast<const uint16_t*>(bscl1 + ks));
                }
            }
        }

#pragma unroll
        for (uint32_t ks = 0u; ks < BK / 16u; ++ks) {
            const uint32_t kc = ks * 16u + tig * 2u;
            uint32_t       af[kMT][4];
#pragma unroll
            for (uint32_t mt = 0u; mt < kMT; ++mt) {
                const uint32_t r = wm * (kMT * 16u) + mt * 16u + gid;
                af[mt][0] = qw4nm_ld32(&sa[r * LDS + kc]);
                af[mt][1] = qw4nm_ld32(&sa[(r + 8u) * LDS + kc]);
                af[mt][2] = qw4nm_ld32(&sa[r * LDS + kc + 8u]);
                af[mt][3] = qw4nm_ld32(&sa[(r + 8u) * LDS + kc + 8u]);
            }
#pragma unroll
            for (uint32_t b = 0u; b < NB; ++b) {
#pragma unroll
                for (uint32_t nt_i = 0u; nt_i < 2u; ++nt_i) {
                    const uint32_t c  = wn * 16u + nt_i * 8u + gid;
                    const uint32_t b0 = qw4nm_ld32(&sb[b][c * LDS + kc]);
                    const uint32_t b1 = qw4nm_ld32(&sb[b][c * LDS + kc + 8u]);
#pragma unroll
                    for (uint32_t mt = 0u; mt < kMT; ++mt) {
                        qw4nm_mma_bf16_16816(acc[b][mt][nt_i], af[mt], b0, b1);
                    }
                }
            }
        }
        if (kt + 1u < nk) {
            __syncthreads(); // smem stage is overwritten next iteration
        }
    }

    // Epilogue: accumulator (half hf) covers local row gid + 8 hf, columns 2 tig, 2 tig + 1.
    const float                  sv0    = __ldg(&st0[e]);
    [[maybe_unused]] const float sv1    = kGateUp ? __ldg(&st1[e]) : sv0; // st1 is never read by the down GEMM
    const uint32_t               n_base = n0 + wn * 16u + tig * 2u;
#pragma unroll
    for (uint32_t mt = 0u; mt < kMT; ++mt) {
#pragma unroll
        for (uint32_t hf = 0u; hf < 2u; ++hf) {
            const uint32_t lr   = wm * (kMT * 16u) + mt * 16u + gid + hf * 8u;
            const uint32_t pair = spair[lr];
            if (pair == kQw4NvNoPair) {
                continue;
            }
            uint16_t* const              out_row = out + uint64_t(pair) * p.n_dim + n_base;
            [[maybe_unused]] const float wk      = kGateUp ? 0.0f : qw4_bf2f(__ldg(&wts[pair]));
#pragma unroll
            for (uint32_t nt_i = 0u; nt_i < 2u; ++nt_i) {
                uint32_t packed;
                if constexpr (kGateUp) {
                    uint32_t hb[2];
#pragma unroll
                    for (uint32_t j = 0u; j < 2u; ++j) {
                        const float g = qw4_rA(qw4nm_mul_rn(acc[0][mt][nt_i][hf * 2u + j], sv0));
                        const float u = qw4_rA(qw4nm_mul_rn(acc[NB - 1u][mt][nt_i][hf * 2u + j], sv1));
                        hb[j] = qw4_f2bf(qw4nm_mul_rn(qw4_rA(qw4_silu(g)), u));
                    }
                    packed = hb[0] | (hb[1] << 16);
                } else {
                    uint32_t yb[2];
#pragma unroll
                    for (uint32_t j = 0u; j < 2u; ++j) {
                        const float d = qw4_rA(qw4nm_mul_rn(acc[0][mt][nt_i][hf * 2u + j], sv0));
                        yb[j] = qw4_f2bf(qw4nm_mul_rn(d, wk));
                    }
                    packed = yb[0] | (yb[1] << 16);
                }
                *reinterpret_cast<uint32_t*>(out_row + nt_i * 8u) = packed;
            }
        }
    }
}

template <bool kGateUp>
__launch_bounds__(128)
__global__ void qw4_nvfp4_moe_mma_bm16(const uint16_t* asrc, const uint8_t* w0, const uint8_t* sb0, const float* st0,
                                       const uint8_t* w1, const uint8_t* sb1, const float* st1, const uint32_t* offsets,
                                       const uint32_t* n_tiles, const uint32_t* tile_e, const uint32_t* tile_m0,
                                       const uint32_t* perm, const uint16_t* wts, uint16_t* out, Qw4Nvfp4MmaParams p) {
    qw4_nvfp4_moe_mma_impl<kGateUp, 16u>(asrc, w0, sb0, st0, w1, sb1, st1, offsets, n_tiles, tile_e, tile_m0, perm,
                                         wts, out, p);
}

template <bool kGateUp>
__launch_bounds__(256)
__global__ void qw4_nvfp4_moe_mma_bm32(const uint16_t* asrc, const uint8_t* w0, const uint8_t* sb0, const float* st0,
                                       const uint8_t* w1, const uint8_t* sb1, const float* st1, const uint32_t* offsets,
                                       const uint32_t* n_tiles, const uint32_t* tile_e, const uint32_t* tile_m0,
                                       const uint32_t* perm, const uint16_t* wts, uint16_t* out, Qw4Nvfp4MmaParams p) {
    qw4_nvfp4_moe_mma_impl<kGateUp, 32u>(asrc, w0, sb0, st0, w1, sb1, st1, offsets, n_tiles, tile_e, tile_m0, perm,
                                         wts, out, p);
}

template <bool kGateUp>
__launch_bounds__(256)
__global__ void qw4_nvfp4_moe_mma_bm64(const uint16_t* asrc, const uint8_t* w0, const uint8_t* sb0, const float* st0,
                                       const uint8_t* w1, const uint8_t* sb1, const float* st1, const uint32_t* offsets,
                                       const uint32_t* n_tiles, const uint32_t* tile_e, const uint32_t* tile_m0,
                                       const uint32_t* perm, const uint16_t* wts, uint16_t* out, Qw4Nvfp4MmaParams p) {
    qw4_nvfp4_moe_mma_impl<kGateUp, 64u>(asrc, w0, sb0, st0, w1, sb1, st1, offsets, n_tiles, tile_e, tile_m0, perm,
                                         wts, out, p);
}

// ===============================================================================================================
// qw4_nvfp4_moe_mma_fp4<kGateUp, kBM>: SM121 native hardware mxf4nvf4.block_scale.scale_vec::4X.m16n8k64 FP4 MMA
//   for rows > 32 (kBM = 32 with BN = 128; kBM = 64 with BN = 64; BK = 64).
//   - B packed E2M1 (32 B/row) + UE4M3 block-16 scales (4 B/row) stage directly into SMEM (zero BF16 dequant!).
//   - A BF16 rows are online-quantized per 64-wide K-tile into a 3-term residual E2M1 + UE4M3 representation
//     normalized by a running per-row power-of-2 scale `s_row[m]` so all block scales remain strictly inside finite
//     UE4M3 without clipping or subnormal collapse.
//   - Epilogue multiplies FP32 accumulators by `s_row[m] * s_tensor[e]` before BF16 SwiGLU / weighted combine.
// ===============================================================================================================
template <bool kGateUp, uint32_t kBM>
__device__ __forceinline__ void qw4_nvfp4_moe_mma_fp4_impl(const uint16_t* asrc, const uint8_t* w0, const uint8_t* sb0,
                                                           const float* st0, const uint8_t* w1, const uint8_t* sb1,
                                                           const float* st1, const uint32_t* offsets,
                                                           const uint32_t* n_tiles, const uint32_t* tile_e,
                                                           const uint32_t* tile_m0, const uint32_t* perm,
                                                           const uint16_t* wts, uint16_t* out, Qw4Nvfp4MmaParams p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    static_assert(kBM == 32u || kBM == 64u, "FP4 MMA BM must be 32 or 64");
    constexpr uint32_t BM       = kBM;
    constexpr uint32_t BN       = (kBM == 32u || !kGateUp) ? 128u : 64u;
    constexpr uint32_t kNT      = BN / 32u; // n-subtiles (m16n8) per warp: 4 for BN=128, 2 for BN=64
    constexpr uint32_t NB       = kGateUp ? 2u : 1u;
    constexpr uint32_t kMT      = (kBM == 64u) ? 2u : 1u;
    constexpr uint32_t kQStride = 12u; // 12 uint32_t (48 B) per 32-B row: 16B-aligned and bank-conflict free
    constexpr uint32_t kTerms   = 3u;
    constexpr uint32_t kAUnits  = (kBM == 64u) ? 2u : 1u; // uint4 loads of A per thread per k-tile

    const uint32_t tile = blockIdx.y;
    if (tile >= n_tiles[0]) {
        return; // block-uniform
    }

    __shared__ __align__(16) uint32_t sa_q[kTerms][BM * kQStride];
    __shared__ __align__(16) uint32_t sa_s[kTerms][BM];
    __shared__ __align__(16) uint32_t sb_q[NB][BN * kQStride];
    __shared__ __align__(16) uint32_t sb_s[NB][BN];
    __shared__ float                  s_row[BM];
    __shared__ float                  s_rescale[BM];
    __shared__ uint32_t               spair[BM];

    const uint32_t e    = tile_e[tile];
    const uint32_t m0   = tile_m0[tile];
    const uint32_t g0   = offsets[e];
    const uint32_t cnt  = offsets[e + 1u] - g0;
    const uint32_t n0   = blockIdx.x * BN;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wm   = warp & 1u;
    const uint32_t wn   = warp >> 1;
    const uint32_t gid  = lane >> 2;
    const uint32_t tig  = lane & 3u;

    if (tid < BM) {
        spair[tid]     = (m0 + tid < cnt) ? perm[g0 + m0 + tid] : kQw4NvNoPair;
        s_row[tid]     = 0.0f;
        s_rescale[tid] = 1.0f;
    }
    __syncthreads();

    // A loader geometry:
    //   BM=32: 8 threads/row (ach_l = 0..7), 1 uint4 (8 BF16) per thread; 2 threads per block-16.
    //   BM=64: 4 threads/row (blk_l = 0..3), 2 uint4 (16 BF16) per thread; 1 thread per block-16.
    const uint32_t  arow_l        = (kBM == 64u) ? (tid >> 2) : (tid >> 3);
    const uint32_t  acol_l        = (kBM == 64u) ? ((tid & 3u) * 16u) : ((tid & 7u) * 8u);
    const bool      is_row_leader = (kBM == 64u) ? ((tid & 3u) == 0u) : ((tid & 7u) == 0u);
    const uint32_t  lp            = spair[arow_l];
    const bool      a_ok          = (lp != kQw4NvNoPair);
    const uint64_t  arow_idx      = a_ok ? (kGateUp ? uint64_t(lp / p.top_k) : uint64_t(lp)) : 0ull;
    const uint16_t* arow          = asrc + arow_idx * p.a_stride + acol_l;

    // B loader geometry:
    //   BN=64  (BM=64): 128 uint4s per operand. GateUp: tid 0..127 -> b=0, tid 128..255 -> b=1; Down: tid 0..127 -> b=0.
    //   BN=128: 256 uint4s per operand (all 256 threads active!). GateUp loads b=0 and b=1; Down loads b=0.
    const uint32_t b_tid    = (BN == 128u) ? tid : (tid & 127u);
    const uint32_t brow_l   = b_tid >> 1;
    const uint32_t bhalf_l  = b_tid & 1u;
    const uint32_t b_col    = n0 + brow_l;
    const bool     b_in_rng = (b_col < p.n_dim);
    const uint32_t b_slot0  = (BN == 64u && kGateUp) ? (tid >> 7) : 0u;
    const bool     b_act0   = (BN == 128u) ? b_in_rng : ((kGateUp || tid < 128u) && b_in_rng);
    const uint64_t brow_idx = b_in_rng ? (uint64_t(e) * p.n_dim + b_col) : 0ull;
    const uint64_t woff0    = brow_idx * uint64_t(p.k_dim >> 1) + bhalf_l * 16u;
    const uint64_t sboff0   = brow_idx * uint64_t(p.k_dim >> 4) + bhalf_l * 2u;
    const uint8_t* const brow0 = (b_slot0 == 0u ? w0 : w1) + woff0;
    const uint8_t* const bscl0 = (b_slot0 == 0u ? sb0 : sb1) + sboff0;
    const uint8_t* const brow1 = (kGateUp ? w1 : w0) + woff0;
    const uint8_t* const bscl1 = (kGateUp ? sb1 : sb0) + sboff0;
    constexpr uint32_t   kBUnits = (BN == 128u && kGateUp) ? 2u : 1u;

    float acc[NB][kMT][kNT][4];
#pragma unroll
    for (uint32_t b = 0u; b < NB; ++b) {
#pragma unroll
        for (uint32_t mt = 0u; mt < kMT; ++mt) {
#pragma unroll
            for (uint32_t nt_i = 0u; nt_i < kNT; ++nt_i) {
#pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    acc[b][mt][nt_i][i] = 0.0f;
                }
            }
        }
    }

    // Register prefetch of k-tile 0.
    uint4 ra[kAUnits];
#pragma unroll
    for (uint32_t u = 0u; u < kAUnits; ++u) {
        ra[u] = a_ok ? __ldg(reinterpret_cast<const uint4*>(arow + u * 8u)) : make_uint4(0u, 0u, 0u, 0u);
    }
    uint4    rw[kBUnits];
    uint16_t rs[kBUnits];
    if (b_act0) {
        rw[0] = __ldg(reinterpret_cast<const uint4*>(brow0));
        rs[0] = __ldg(reinterpret_cast<const uint16_t*>(bscl0));
        if constexpr (kBUnits == 2u) {
            rw[1] = __ldg(reinterpret_cast<const uint4*>(brow1));
            rs[1] = __ldg(reinterpret_cast<const uint16_t*>(bscl1));
        }
    } else {
        rw[0] = make_uint4(0u, 0u, 0u, 0u);
        rs[0] = 0u;
        if constexpr (kBUnits == 2u) {
            rw[1] = make_uint4(0u, 0u, 0u, 0u);
            rs[1] = 0u;
        }
    }

    float cur_s_row = 0.0f;
    const uint32_t nk = p.k_dim / kQw4NvBK;
    for (uint32_t kt = 0u; kt < nk; ++kt) {
        // Stage B packed E2M1 + UE4M3 block scales directly into SMEM (zero BF16 dequant).
        if (BN == 128u || kGateUp || tid < 128u) {
            *reinterpret_cast<uint4*>(&sb_q[b_slot0][brow_l * kQStride + bhalf_l * 4u]) = rw[0];
            *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(&sb_s[b_slot0][brow_l]) + bhalf_l * 2u) = rs[0];
            if constexpr (kBUnits == 2u) {
                *reinterpret_cast<uint4*>(&sb_q[1u][brow_l * kQStride + bhalf_l * 4u]) = rw[1];
                *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(&sb_s[1u][brow_l]) + bhalf_l * 2u) = rs[1];
            }
        }

        // Online-quantize A tile (kAUnits * 8 floats) into 3 residual E2M1 + UE4M3 terms.
        float xf[kAUnits * 8u];
        float am = 0.0f;
#pragma unroll
        for (uint32_t u = 0u; u < kAUnits; ++u) {
            qw4_unpack8(ra[u], &xf[u * 8u]);
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                am = qw4nm_abs_merge(am, xf[u * 8u + j]);
            }
        }
        float bmax, rmax;
        if constexpr (kBM == 32u) {
            bmax = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
            rmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 2));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 4));
        } else {
            bmax = am;
            rmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 1));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
        }

        const float old_s    = cur_s_row;
        const float needed_s = qw4nm_pow2_ceil_div1024(rmax);
        const float new_s =
            (!isfinite(old_s)) ? old_s : ((!isfinite(needed_s)) ? needed_s : fmaxf(old_s, needed_s));
        const bool row_grew =
            (kt > 0u) && ((!isfinite(new_s) && isfinite(old_s)) || (isfinite(new_s) && new_s > old_s));
        cur_s_row = new_s;
        if (is_row_leader) {
            s_rescale[arow_l] = (row_grew && isfinite(new_s)) ? (old_s * __frcp_rn(new_s)) : 1.0f;
            s_row[arow_l]     = new_s;
        }

        const float inv_row = (isfinite(new_s) && new_s > 0.0f) ? __frcp_rn(new_s) : 0.0f;
#pragma unroll
        for (uint32_t j = 0u; j < kAUnits * 8u; ++j) {
            xf[j] *= inv_row;
        }
        bmax *= inv_row;

#pragma unroll
        for (uint32_t t = 0u; t < kTerms; ++t) {
            if (t > 0u) {
                float am_t = 0.0f;
#pragma unroll
                for (uint32_t j = 0u; j < kAUnits * 8u; ++j) {
                    am_t = fmaxf(am_t, fabsf(xf[j]));
                }
                if constexpr (kBM == 32u) {
                    bmax = fmaxf(am_t, __shfl_xor_sync(0xffffffffu, am_t, 1));
                } else {
                    bmax = am_t;
                }
            }
            const uint32_t  sc     = qw4nm_ue4m3_ceil(bmax * (1.0f / 4.25f));
            const float     s_blk  = qw4nm_ue4m3_to_f32(sc);
            const float     inv_sb = (s_blk > 0.0f) ? (1.0f / s_blk) : 0.0f;
            const bool      do_res = (t + 1u < kTerms);

            if constexpr (kBM == 32u) {
                const uint32_t qword = qw4nm_quant8_e2m1(xf, inv_sb, s_blk, do_res);
                const uint32_t sub   = tid & 7u;
                sa_q[t][arow_l * kQStride + sub] = qword;
                if ((sub & 1u) == 0u) {
                    reinterpret_cast<uint8_t*>(&sa_s[t][arow_l])[sub >> 1] = static_cast<uint8_t>(sc);
                }
            } else {
                const uint32_t q0  = qw4nm_quant8_e2m1(&xf[0], inv_sb, s_blk, do_res);
                const uint32_t q1  = qw4nm_quant8_e2m1(&xf[8], inv_sb, s_blk, do_res);
                const uint32_t blk = tid & 3u;
                *reinterpret_cast<uint2*>(&sa_q[t][arow_l * kQStride + blk * 2u]) = make_uint2(q0, q1);
                reinterpret_cast<uint8_t*>(&sa_s[t][arow_l])[blk]                 = static_cast<uint8_t>(sc);
            }
        }
        const bool any_grew = (__syncthreads_or(row_grew ? 1 : 0) != 0);

        // Rescale existing accumulators only on k-tiles where at least one row grew its power-of-2 row scale.
        if (any_grew) {
#pragma unroll
            for (uint32_t mt = 0u; mt < kMT; ++mt) {
                const uint32_t r0   = wm * (kMT * 16u) + mt * 16u + gid;
                const float    rs_e = s_rescale[r0];
                const float    rs_o = s_rescale[r0 + 8u];
                if (rs_e != 1.0f) {
#pragma unroll
                    for (uint32_t b = 0u; b < NB; ++b) {
#pragma unroll
                        for (uint32_t nt_i = 0u; nt_i < kNT; ++nt_i) {
                            acc[b][mt][nt_i][0] *= rs_e;
                            acc[b][mt][nt_i][1] *= rs_e;
                        }
                    }
                }
                if (rs_o != 1.0f) {
#pragma unroll
                    for (uint32_t b = 0u; b < NB; ++b) {
#pragma unroll
                        for (uint32_t nt_i = 0u; nt_i < kNT; ++nt_i) {
                            acc[b][mt][nt_i][2] *= rs_o;
                            acc[b][mt][nt_i][3] *= rs_o;
                        }
                    }
                }
            }
        }

        // Prefetch the next k-tile while this one is consumed by tensor cores.
        if (kt + 1u < nk) {
            const uint32_t k1 = (kt + 1u) * kQw4NvBK;
#pragma unroll
            for (uint32_t u = 0u; u < kAUnits; ++u) {
                ra[u] = a_ok ? __ldg(reinterpret_cast<const uint4*>(arow + k1 + u * 8u))
                             : make_uint4(0u, 0u, 0u, 0u);
            }
            if (b_act0) {
                rw[0] = __ldg(reinterpret_cast<const uint4*>(brow0 + (k1 >> 1)));
                rs[0] = __ldg(reinterpret_cast<const uint16_t*>(bscl0 + (k1 >> 4)));
                if constexpr (kBUnits == 2u) {
                    rw[1] = __ldg(reinterpret_cast<const uint4*>(brow1 + (k1 >> 1)));
                    rs[1] = __ldg(reinterpret_cast<const uint16_t*>(bscl1 + (k1 >> 4)));
                }
            }
        }

        // Hardware m16n8k64 FP4 MMA across all 3 A-residual terms, caching B in registers to minimize LDS & regs.
        if constexpr (kMT == 1u) {
            const uint32_t r = wm * 16u + gid;
#pragma unroll
            for (uint32_t b = 0u; b < NB; ++b) {
                uint32_t bf[kNT][2];
                uint32_t sb_r[kNT];
#pragma unroll
                for (uint32_t nt_i = 0u; nt_i < kNT; ++nt_i) {
                    const uint32_t c = wn * (kNT * 8u) + nt_i * 8u + gid;
                    bf[nt_i][0]      = sb_q[b][c * kQStride + tig];
                    bf[nt_i][1]      = sb_q[b][c * kQStride + 4u + tig];
                    sb_r[nt_i]       = sb_s[b][c];
                }
#pragma unroll
                for (uint32_t t = 0u; t < kTerms; ++t) {
                    uint32_t af[4];
                    af[0]               = sa_q[t][r * kQStride + tig];
                    af[1]               = sa_q[t][(r + 8u) * kQStride + tig];
                    af[2]               = sa_q[t][r * kQStride + 4u + tig];
                    af[3]               = sa_q[t][(r + 8u) * kQStride + 4u + tig];
                    const uint32_t sa_r = sa_s[t][r + (tig & 1u) * 8u];
#pragma unroll
                    for (uint32_t nt_i = 0u; nt_i < kNT; ++nt_i) {
                        qw4nm_mma_mxf4_16864(acc[b][0][nt_i], af, bf[nt_i], acc[b][0][nt_i], sa_r, sb_r[nt_i]);
                    }
                }
            }
        } else if constexpr (!kGateUp && kBM == 64u) {
#pragma unroll
            for (uint32_t mt = 0u; mt < kMT; ++mt) {
                const uint32_t r = wm * (kMT * 16u) + mt * 16u + gid;
#pragma unroll
                for (uint32_t t = 0u; t < kTerms; ++t) {
                    uint32_t af[4];
                    af[0]               = sa_q[t][r * kQStride + tig];
                    af[1]               = sa_q[t][(r + 8u) * kQStride + tig];
                    af[2]               = sa_q[t][r * kQStride + 4u + tig];
                    af[3]               = sa_q[t][(r + 8u) * kQStride + 4u + tig];
                    const uint32_t sa_r = sa_s[t][r + (tig & 1u) * 8u];
#pragma unroll
                    for (uint32_t nt_i = 0u; nt_i < kNT; ++nt_i) {
                        const uint32_t c     = wn * (kNT * 8u) + nt_i * 8u + gid;
                        const uint32_t bf[2] = {sb_q[0][c * kQStride + tig], sb_q[0][c * kQStride + 4u + tig]};
                        const uint32_t sb_r  = sb_s[0][c];
                        qw4nm_mma_mxf4_16864(acc[0][mt][nt_i], af, bf, acc[0][mt][nt_i], sa_r, sb_r);
                    }
                }
            }
        } else {
            uint32_t bf[NB][kNT][2];
            uint32_t sb_r[NB][kNT];
#pragma unroll
            for (uint32_t b = 0u; b < NB; ++b) {
#pragma unroll
                for (uint32_t nt_i = 0u; nt_i < kNT; ++nt_i) {
                    const uint32_t c = wn * (kNT * 8u) + nt_i * 8u + gid;
                    bf[b][nt_i][0]   = sb_q[b][c * kQStride + tig];
                    bf[b][nt_i][1]   = sb_q[b][c * kQStride + 4u + tig];
                    sb_r[b][nt_i]    = sb_s[b][c];
                }
            }
#pragma unroll
            for (uint32_t mt = 0u; mt < kMT; ++mt) {
                const uint32_t r = wm * (kMT * 16u) + mt * 16u + gid;
#pragma unroll
                for (uint32_t t = 0u; t < kTerms; ++t) {
                    uint32_t af[4];
                    af[0]               = sa_q[t][r * kQStride + tig];
                    af[1]               = sa_q[t][(r + 8u) * kQStride + tig];
                    af[2]               = sa_q[t][r * kQStride + 4u + tig];
                    af[3]               = sa_q[t][(r + 8u) * kQStride + 4u + tig];
                    const uint32_t sa_r = sa_s[t][r + (tig & 1u) * 8u];
#pragma unroll
                    for (uint32_t b = 0u; b < NB; ++b) {
#pragma unroll
                        for (uint32_t nt_i = 0u; nt_i < kNT; ++nt_i) {
                            qw4nm_mma_mxf4_16864(acc[b][mt][nt_i], af, bf[b][nt_i], acc[b][mt][nt_i], sa_r,
                                                 sb_r[b][nt_i]);
                        }
                    }
                }
            }
        }

        if (kt + 1u < nk) {
            __syncthreads();
        }
    }

    // Epilogue: multiply FP32 accumulators by s_row[lr] * s_tensor[e] via non-ftz mul.rn.f32 before SwiGLU / combine.
    const float                  sv0    = __ldg(&st0[e]);
    [[maybe_unused]] const float sv1    = kGateUp ? __ldg(&st1[e]) : sv0;
    const uint32_t               n_base = n0 + wn * (kNT * 8u) + tig * 2u;
#pragma unroll
    for (uint32_t mt = 0u; mt < kMT; ++mt) {
#pragma unroll
        for (uint32_t hf = 0u; hf < 2u; ++hf) {
            const uint32_t lr   = wm * (kMT * 16u) + mt * 16u + gid + hf * 8u;
            const uint32_t pair = spair[lr];
            if (pair == kQw4NvNoPair) {
                continue;
            }
            const float                  sa_r   = s_row[lr];
            const float                  scale0 = qw4nm_mul_rn(sa_r, sv0);
            [[maybe_unused]] const float scale1 = kGateUp ? qw4nm_mul_rn(sa_r, sv1) : scale0;
            uint16_t* const              out_row = out + uint64_t(pair) * p.n_dim + n_base;
            [[maybe_unused]] const float wk      = kGateUp ? 0.0f : qw4_bf2f(__ldg(&wts[pair]));
#pragma unroll
            for (uint32_t nt_i = 0u; nt_i < kNT; ++nt_i) {
                if (n_base + nt_i * 8u >= p.n_dim) {
                    continue;
                }
                uint32_t packed;
                if constexpr (kGateUp) {
                    uint32_t hb[2];
#pragma unroll
                    for (uint32_t j = 0u; j < 2u; ++j) {
                        const float g = qw4_rA(qw4nm_mul_rn(acc[0][mt][nt_i][hf * 2u + j], scale0));
                        const float u = qw4_rA(qw4nm_mul_rn(acc[NB - 1u][mt][nt_i][hf * 2u + j], scale1));
                        hb[j] = qw4_f2bf(qw4nm_mul_rn(qw4_rA(qw4_silu(g)), u));
                    }
                    packed = hb[0] | (hb[1] << 16);
                } else {
                    uint32_t yb[2];
#pragma unroll
                    for (uint32_t j = 0u; j < 2u; ++j) {
                        const float d = qw4_rA(qw4nm_mul_rn(acc[0][mt][nt_i][hf * 2u + j], scale0));
                        yb[j] = qw4_f2bf(qw4nm_mul_rn(d, wk));
                    }
                    packed = yb[0] | (yb[1] << 16);
                }
                *reinterpret_cast<uint32_t*>(out_row + nt_i * 8u) = packed;
            }
        }
    }
#endif
}

template <bool kGateUp>
__launch_bounds__(256)
__global__ void qw4_nvfp4_moe_mma_fp4_bm32(const uint16_t* asrc, const uint8_t* w0, const uint8_t* sb0,
                                           const float* st0, const uint8_t* w1, const uint8_t* sb1, const float* st1,
                                           const uint32_t* offsets, const uint32_t* n_tiles, const uint32_t* tile_e,
                                           const uint32_t* tile_m0, const uint32_t* perm, const uint16_t* wts,
                                           uint16_t* out, Qw4Nvfp4MmaParams p) {
    qw4_nvfp4_moe_mma_fp4_impl<kGateUp, 32u>(asrc, w0, sb0, st0, w1, sb1, st1, offsets, n_tiles, tile_e, tile_m0,
                                             perm, wts, out, p);
}

template <bool kGateUp>
// (256, 2) => <= 128 registers / thread: the (256, 3) budget (<= 80) spilled 8..16 B to the local stack.
__launch_bounds__(256, 2)
__global__ void qw4_nvfp4_moe_mma_fp4_bm64(const uint16_t* asrc, const uint8_t* w0, const uint8_t* sb0,
                                           const float* st0, const uint8_t* w1, const uint8_t* sb1, const float* st1,
                                           const uint32_t* offsets, const uint32_t* n_tiles, const uint32_t* tile_e,
                                           const uint32_t* tile_m0, const uint32_t* perm, const uint16_t* wts,
                                           uint16_t* out, Qw4Nvfp4MmaParams p) {
    qw4_nvfp4_moe_mma_fp4_impl<kGateUp, 64u>(asrc, w0, sb0, st0, w1, sb1, st1, offsets, n_tiles, tile_e, tile_m0,
                                             perm, wts, out, p);
}

// ===============================================================================================================
// qw4_nvfp4_moe_grouped_gemv<kGateUp, kPrefetch>: grouped Warp-GEMV (tile_m = 4, 256 threads / 8 warps/block) for
//   rows <= 32. Zero B SMEM staging and zero K-loop __syncthreads(); caches up to 4 active x/h rows in 16 KiB SMEM
//   when k_dim <= 2048 (falls back to __ldg for larger k_dim).
//   kPrefetch (v0.10.0, rollback STATOR_NO_V10_GROUPED_GEMV=1 -> false): the packed weight words and block-scale
//   bytes of the next two 256-column chunks are loaded into a register ring ahead of use, so their DRAM latency
//   overlaps the dequant + FMAs of the current chunk. Every lane runs the SAME fmaf sequence in the SAME order on the
//   SAME values (only the load issue point moves), so the output is bit-identical to kPrefetch == false.
// ===============================================================================================================
template <bool kGateUp, bool kPrefetch = false>
__launch_bounds__(256)
__global__ void qw4_nvfp4_moe_grouped_gemv(const uint16_t* asrc, const uint8_t* w0, const uint8_t* sb0,
                                           const float* st0, [[maybe_unused]] const uint8_t* w1,
                                           [[maybe_unused]] const uint8_t* sb1, [[maybe_unused]] const float* st1,
                                           const uint32_t* offsets, const uint32_t* n_tiles, const uint32_t* tile_e,
                                           const uint32_t* tile_m0, const uint32_t* perm,
                                           [[maybe_unused]] const uint16_t* wts, uint16_t* out, Qw4Nvfp4MmaParams p) {
    const uint32_t tile = blockIdx.y;
    if (tile >= n_tiles[0]) {
        return; // block-uniform
    }

    __shared__ uint32_t spair[4];
    __shared__ uint4    sx[4][256]; // 16 KiB: covers k_dim <= 2048

    const uint32_t e            = tile_e[tile];
    const uint32_t m0           = tile_m0[tile];
    const uint32_t g0           = offsets[e];
    const uint32_t cnt          = offsets[e + 1u] - g0;
    const uint32_t active_pairs = qw4_minu(4u, cnt - m0); // 1..4, block/warp-uniform
    const uint32_t tid          = threadIdx.x;

    if (tid < active_pairs) {
        spair[tid] = perm[g0 + m0 + tid];
    }
    __syncthreads();

    const uint32_t kv       = p.k_dim >> 3;
    const bool     use_smem = (kv <= 256u);
    if (use_smem) {
        if (kv <= 64u) {
            const uint32_t pp = tid >> 6;
            const uint32_t i  = tid & 63u;
            if (pp < active_pairs && i < kv) {
                const uint32_t lp       = spair[pp];
                const uint64_t arow_idx = kGateUp ? uint64_t(lp / p.top_k) : uint64_t(lp);
                sx[pp][i] = __ldg(reinterpret_cast<const uint4*>(asrc + arow_idx * p.a_stride) + i);
            }
        } else {
            for (uint32_t pp = 0u; pp < active_pairs; ++pp) {
                const uint32_t lp       = spair[pp];
                const uint64_t arow_idx = kGateUp ? uint64_t(lp / p.top_k) : uint64_t(lp);
                const uint4*   arow4    = reinterpret_cast<const uint4*>(asrc + arow_idx * p.a_stride);
                if (tid < kv) {
                    sx[pp][tid] = __ldg(&arow4[tid]);
                }
            }
        }
        __syncthreads();
    }

    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n    = blockIdx.x * 8u + warp;
    if (n >= p.n_dim) {
        return; // warp-uniform
    }

    const uint16_t* arow[4] = {nullptr, nullptr, nullptr, nullptr};
    if (!use_smem) {
#pragma unroll
        for (uint32_t pp = 0u; pp < 4u; ++pp) {
            if (pp < active_pairs) {
                const uint32_t lp       = spair[pp];
                const uint64_t arow_idx = kGateUp ? uint64_t(lp / p.top_k) : uint64_t(lp);
                arow[pp]                = asrc + arow_idx * p.a_stride;
            }
        }
    }

    const uint64_t wrow_idx = uint64_t(e) * p.n_dim + n;
    const uint8_t* w0_r     = w0 + wrow_idx * uint64_t(p.k_dim >> 1);
    const uint8_t* sb0_r    = sb0 + wrow_idx * uint64_t(p.k_dim >> 4);
    const uint8_t* w1_r     = kGateUp ? (w1 + wrow_idx * uint64_t(p.k_dim >> 1)) : nullptr;
    const uint8_t* sb1_r    = kGateUp ? (sb1 + wrow_idx * uint64_t(p.k_dim >> 4)) : nullptr;

    float acc0[4]                          = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[kGateUp ? 4u : 1u]          = {};

    // Main 256-col K-loop (32 lanes x 8 nibbles = 1 uint32_t weight + 1 E4M3 scale byte).
    const uint32_t  nkb  = p.k_dim >> 8;
    const uint32_t  gl   = lane >> 1;
    const uint32_t* w0_4 = reinterpret_cast<const uint32_t*>(w0_r);
    const uint32_t* w1_4 = kGateUp ? reinterpret_cast<const uint32_t*>(w1_r) : nullptr;

    // kPrefetch register ring: slot `a` = chunk kb, slot `b` = chunk kb + 1 (loaded 2 chunks ahead of use).
    [[maybe_unused]] uint32_t pw0_a = 0u, pw0_b = 0u, pw1_a = 0u, pw1_b = 0u;
    [[maybe_unused]] uint8_t  ps0_a = 0u, ps0_b = 0u, ps1_a = 0u, ps1_b = 0u;
    if constexpr (kPrefetch) {
        if (nkb > 0u) {
            pw0_a = __ldg(&w0_4[lane]);
            ps0_a = __ldg(&sb0_r[gl]);
            if constexpr (kGateUp) {
                pw1_a = __ldg(&w1_4[lane]);
                ps1_a = __ldg(&sb1_r[gl]);
            }
        }
        if (nkb > 1u) {
            pw0_b = __ldg(&w0_4[32u + lane]);
            ps0_b = __ldg(&sb0_r[16u + gl]);
            if constexpr (kGateUp) {
                pw1_b = __ldg(&w1_4[32u + lane]);
                ps1_b = __ldg(&sb1_r[16u + gl]);
            }
        }
    }

    for (uint32_t kb = 0u; kb < nkb; ++kb) {
        float wf0[8];
        float wf1[kGateUp ? 8u : 1u];
        if constexpr (kPrefetch) {
            qw4nm_dequant8_f32(pw0_a, ps0_a, wf0);
            pw0_a = pw0_b;
            ps0_a = ps0_b;
            if constexpr (kGateUp) {
                qw4nm_dequant8_f32(pw1_a, ps1_a, wf1);
                pw1_a = pw1_b;
                ps1_a = ps1_b;
            }
            if (kb + 2u < nkb) {
                pw0_b = __ldg(&w0_4[uint64_t(kb + 2u) * 32u + lane]);
                ps0_b = __ldg(&sb0_r[uint64_t(kb + 2u) * 16u + gl]);
                if constexpr (kGateUp) {
                    pw1_b = __ldg(&w1_4[uint64_t(kb + 2u) * 32u + lane]);
                    ps1_b = __ldg(&sb1_r[uint64_t(kb + 2u) * 16u + gl]);
                }
            }
        } else {
            const uint32_t wpack0 = __ldg(&w0_4[uint64_t(kb) * 32u + lane]);
            const uint8_t  sb_b0  = __ldg(&sb0_r[uint64_t(kb) * 16u + gl]);
            qw4nm_dequant8_f32(wpack0, sb_b0, wf0);
            if constexpr (kGateUp) {
                const uint32_t wpack1 = __ldg(&w1_4[uint64_t(kb) * 32u + lane]);
                const uint8_t  sb_b1  = __ldg(&sb1_r[uint64_t(kb) * 16u + gl]);
                qw4nm_dequant8_f32(wpack1, sb_b1, wf1);
            }
        }

#pragma unroll
        for (uint32_t pp = 0u; pp < 4u; ++pp) {
            if (pp < active_pairs) {
                const uint4 xq = use_smem
                                     ? sx[pp][kb * 32u + lane]
                                     : __ldg(reinterpret_cast<const uint4*>(arow[pp] + uint64_t(kb) * 256u) + lane);
                float xf[8];
                qw4_unpack8(xq, xf);
                float a0 = acc0[pp];
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    a0 = fmaf(wf0[j], xf[j], a0);
                }
                acc0[pp] = a0;
                if constexpr (kGateUp) {
                    float a1 = acc1[pp];
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        a1 = fmaf(wf1[j], xf[j], a1);
                    }
                    acc1[pp] = a1;
                }
            }
        }
    }

    // Tail 64-col chunks (0..3 chunks when k_dim % 256 != 0; k_dim % 64 == 0 is guaranteed).
    const uint32_t rem_chunks = (p.k_dim & 255u) >> 6;
    for (uint32_t tc = 0u; tc < rem_chunks; ++tc) {
        const uint32_t k0   = (nkb << 8) + (tc << 6);
        const uint32_t glt  = lane >> 3;
        const uint32_t b0   = __ldg(&w0_r[uint64_t(k0 >> 1) + lane]);
        const float    sbv0 = qw4_e4m3_to_f32(__ldg(&sb0_r[uint64_t(k0 >> 4) + glt]));
        const float    w0a  = qw4nm_mul_rn(qw4nm_e2m1_to_f32(b0 & 0xFu), sbv0);
        const float    w0b  = qw4nm_mul_rn(qw4nm_e2m1_to_f32(b0 >> 4), sbv0);
        float          w1a = 0.0f, w1b = 0.0f;
        if constexpr (kGateUp) {
            const uint32_t b1   = __ldg(&w1_r[uint64_t(k0 >> 1) + lane]);
            const float    sbv1 = qw4_e4m3_to_f32(__ldg(&sb1_r[uint64_t(k0 >> 4) + glt]));
            w1a                 = qw4nm_mul_rn(qw4nm_e2m1_to_f32(b1 & 0xFu), sbv1);
            w1b                 = qw4nm_mul_rn(qw4nm_e2m1_to_f32(b1 >> 4), sbv1);
        }
#pragma unroll
        for (uint32_t pp = 0u; pp < 4u; ++pp) {
            if (pp < active_pairs) {
                const uint32_t xq = use_smem
                                        ? reinterpret_cast<const uint32_t*>(sx[pp])[(k0 >> 1) + lane]
                                        : __ldg(reinterpret_cast<const uint32_t*>(arow[pp] + k0) + lane);
                const float x0    = __uint_as_float(xq << 16);
                const float x1    = __uint_as_float(xq & 0xFFFF0000u);
                acc0[pp]          = fmaf(w0a, x0, acc0[pp]);
                acc0[pp]          = fmaf(w0b, x1, acc0[pp]);
                if constexpr (kGateUp) {
                    acc1[pp] = fmaf(w1a, x0, acc1[pp]);
                    acc1[pp] = fmaf(w1b, x1, acc1[pp]);
                }
            }
        }
    }

#pragma unroll
    for (uint32_t pp = 0u; pp < 4u; ++pp) {
        if (pp < active_pairs) {
            acc0[pp] = qw4_warp_sum(acc0[pp]);
            if constexpr (kGateUp) {
                acc1[pp] = qw4_warp_sum(acc1[pp]);
            }
        }
    }

    if (lane == 0u) {
        const float                  sv0 = __ldg(&st0[e]);
        [[maybe_unused]] const float sv1 = kGateUp ? __ldg(&st1[e]) : sv0;
#pragma unroll
        for (uint32_t pp = 0u; pp < 4u; ++pp) {
            if (pp < active_pairs) {
                const uint32_t pair = spair[pp];
                if constexpr (kGateUp) {
                    const float g                     = qw4_rA(qw4nm_mul_rn(acc0[pp], sv0));
                    const float u                     = qw4_rA(qw4nm_mul_rn(acc1[pp], sv1));
                    out[uint64_t(pair) * p.n_dim + n] = qw4_f2bf(qw4nm_mul_rn(qw4_rA(qw4_silu(g)), u));
                } else {
                    const float wk                    = qw4_bf2f(__ldg(&wts[pair]));
                    const float d                     = qw4_rA(qw4nm_mul_rn(acc0[pp], sv0));
                    out[uint64_t(pair) * p.n_dim + n] = qw4_f2bf(qw4nm_mul_rn(d, wk));
                }
            }
        }
    }
}

// ===============================================================================================================
// v0.11.0 qw4_nvfp4_moe_grouped_gemv_v16<kGateUp>: vec16 grouped Warp-GEMV (tile_m = 4 pairs per block, 256
//   threads) for rows <= 32 (rollback STATOR_NO_V11_GROUPED_V16=1 -> qw4_nvfp4_moe_grouped_gemv above).
//   * L = nvfp4_grouped_v16_lanes(K) lanes per output row (2..32, power of two), 256 / L rows per block.
//   * Lane li streams 32-element chunks c = li, li + L, ... : one 16-byte `__ldcs` (32 E2M1 nibbles) + one 2-byte
//     E4M3 pair per chunk and matrix, prefetched one chunk ahead in registers.
//   * Dequant per uint32_t quarter (8 nibbles, `wf[8]` per matrix): -0 scrub + cvt.rn.f16x2.e2m1x2 x 4 +
//     mul.rn.f16x2 by the cvt.rn.f16x2.e4m3x2 broadcast scale (== qw4n_v16_dq8_h2: exact products, 0-bit).
//   * Activations: the block's 1..4 gathered rows staged once as swizzled BF16 in DYNAMIC SMEM (4 * K * 2 B <= 16 KiB
//     at K <= 2048; launch passes 0 above that => `__ldg`), conflict-free 16-byte reads (qw4nm_v16_bf16_slot).
//   * Per (pair, matrix) one FP32 fmaf chain per lane, fixed L-lane xor tree; epilogue identical to the v0.6 kernel.
//   Every lane joins every shuffle (tail rows are clamped and never stored), so L < 32 (two+ rows per warp) is safe.
// ===============================================================================================================
__device__ __forceinline__ uint32_t qw4nm_dynamic_smem_bytes() {
    uint32_t v;
    asm("mov.u32 %0, %%dynamic_smem_size;" : "=r"(v));
    return v;
}

// BF16 uint4 j (elements 8 j..8 j + 7) of chunk c at c * 4 + (j ^ ((c >> 1) & 3)) (== qw4n_v16_bf16_slot).
__device__ __forceinline__ uint32_t qw4nm_v16_bf16_slot(uint32_t c, uint32_t j) {
    return c * 4u + (j ^ ((c >> 1) & 3u));
}

// E4M3 pair (low byte: elements 0..15, high byte: 16..31) -> per-half scale words: SM120+ broadcast FP16x2 bits,
// else FP32 bits.
__device__ __forceinline__ void qw4nm_v16_scales(uint16_t sc, uint32_t& s_lo, uint32_t& s_hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    qw4nm_e4m3x2_to_h2(sc, s_lo, s_hi);
#else
    s_lo = __float_as_uint(qw4_e4m3_to_f32(uint32_t(sc) & 0xFFu));
    s_hi = __float_as_uint(qw4_e4m3_to_f32(uint32_t(sc) >> 8));
#endif
}

// 8 packed E2M1 nibbles x one scale word (qw4nm_v16_scales) -> 8 exact FP32 weights (flag-immune inline PTX).
__device__ __forceinline__ void qw4nm_v16_dq8(uint32_t wpack, uint32_t s, float* wf) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    const uint32_t nz    = ((wpack & 0x77777777u) + 0x77777777u) & 0x88888888u;
    const uint32_t clean = (wpack & 0x77777777u) | ((wpack & 0x88888888u) & nz); // E2M1 -0 -> +0
    uint32_t       h0, h1, h2, h3;
    asm("{ .reg .b8 b0, b1, b2, b3;\n"
        "  mov.b32 {b0, b1, b2, b3}, %4;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "  cvt.rn.f16x2.e2m1x2 %3, b3; }\n"
        : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3)
        : "r"(clean));
    uint32_t p0, p1, p2, p3; // e2m1 * e4m3: <= 6 significant bits, |.| in [2^-10, 2688] => exact in FP16
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(p0) : "r"(h0), "r"(s));
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(p1) : "r"(h1), "r"(s));
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(p2) : "r"(h2), "r"(s));
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(p3) : "r"(h3), "r"(s));
    __half2 q0, q1, q2, q3;
    std::memcpy(&q0, &p0, sizeof(q0));
    std::memcpy(&q1, &p1, sizeof(q1));
    std::memcpy(&q2, &p2, sizeof(q2));
    std::memcpy(&q3, &p3, sizeof(q3));
    const float2 f0 = __half22float2(q0);
    const float2 f1 = __half22float2(q1);
    const float2 f2 = __half22float2(q2);
    const float2 f3 = __half22float2(q3);
    wf[0]           = f0.x;
    wf[1]           = f0.y;
    wf[2]           = f1.x;
    wf[3]           = f1.y;
    wf[4]           = f2.x;
    wf[5]           = f2.y;
    wf[6]           = f3.x;
    wf[7]           = f3.y;
#else
    const float sf = __uint_as_float(s);
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        wf[j] = qw4nm_mul_rn(qw4nm_e2m1_to_f32((wpack >> (4u * j)) & 0xFu), sf);
    }
#endif
}

template <bool kGateUp>
__launch_bounds__(256)
__global__ void qw4_nvfp4_moe_grouped_gemv_v16(const uint16_t* asrc, const uint8_t* w0, const uint8_t* sb0,
                                               const float* st0, [[maybe_unused]] const uint8_t* w1,
                                               [[maybe_unused]] const uint8_t* sb1, [[maybe_unused]] const float* st1,
                                               const uint32_t* offsets, const uint32_t* n_tiles,
                                               const uint32_t* tile_e, const uint32_t* tile_m0, const uint32_t* perm,
                                               [[maybe_unused]] const uint16_t* wts, uint16_t* out,
                                               Qw4Nvfp4MmaParams p, uint32_t lanes) {
    const uint32_t tile = blockIdx.y;
    if (tile >= n_tiles[0]) {
        return; // block-uniform
    }
    extern __shared__ uint4 sxv[]; // [active_pairs][K / 8] swizzled BF16 (0 bytes => `__ldg` path)
    __shared__ uint32_t     spair[4];

    const uint32_t e            = tile_e[tile];
    const uint32_t m0           = tile_m0[tile];
    const uint32_t g0           = offsets[e];
    const uint32_t cnt          = offsets[e + 1u] - g0;
    const uint32_t active_pairs = qw4_minu(4u, cnt - m0); // 1..4, block-uniform
    const uint32_t tid          = threadIdx.x;
    if (tid < active_pairs) {
        spair[tid] = perm[g0 + m0 + tid];
    }
    __syncthreads();

    const uint32_t kv       = p.k_dim >> 3; // uint4 (8 BF16) per activation row
    const bool     use_smem = uint64_t(4u) * kv * sizeof(uint4) <= uint64_t(qw4nm_dynamic_smem_bytes()); // uniform
    if (use_smem) {
        for (uint32_t pp = 0u; pp < active_pairs; ++pp) {
            const uint32_t lp  = spair[pp];
            const uint64_t ar  = kGateUp ? uint64_t(lp / p.top_k) : uint64_t(lp);
            const uint4*   src = reinterpret_cast<const uint4*>(asrc + ar * p.a_stride);
            uint4*         dst = sxv + pp * kv;
            for (uint32_t i = tid; i < kv; i += 256u) {
                dst[qw4nm_v16_bf16_slot(i >> 2, i & 3u)] = __ldg(src + i);
            }
        }
        __syncthreads();
    }

    const uint32_t L       = lanes;
    const uint32_t li      = tid & (L - 1u);
    const uint32_t n       = blockIdx.x * (256u / L) + tid / L;
    const uint32_t nc      = qw4_minu(n, p.n_dim - 1u); // tail groups recompute the last row (never stored)
    const uint32_t nchunks = p.k_dim >> 5;

    const uint16_t* arow[4] = {asrc, asrc, asrc, asrc};
    if (!use_smem) {
#pragma unroll
        for (uint32_t pp = 0u; pp < 4u; ++pp) {
            if (pp < active_pairs) {
                const uint32_t lp = spair[pp];
                arow[pp]          = asrc + (kGateUp ? uint64_t(lp / p.top_k) : uint64_t(lp)) * p.a_stride;
            }
        }
    }

    const uint64_t  wrow = uint64_t(e) * p.n_dim + nc;
    const uint4*    w0_4 = reinterpret_cast<const uint4*>(w0 + wrow * uint64_t(p.k_dim >> 1));
    const uint16_t* s0_2 = reinterpret_cast<const uint16_t*>(sb0 + wrow * uint64_t(p.k_dim >> 4));
    [[maybe_unused]] const uint4*    w1_4 =
        kGateUp ? reinterpret_cast<const uint4*>(w1 + wrow * uint64_t(p.k_dim >> 1)) : nullptr;
    [[maybe_unused]] const uint16_t* s1_2 =
        kGateUp ? reinterpret_cast<const uint16_t*>(sb1 + wrow * uint64_t(p.k_dim >> 4)) : nullptr;

    float                  acc0[4]                 = {0.0f, 0.0f, 0.0f, 0.0f};
    [[maybe_unused]] float acc1[kGateUp ? 4u : 1u] = {};

    // One chunk of every matrix in flight while the previous one is consumed.
    uint4                     qn0 = make_uint4(0u, 0u, 0u, 0u);
    [[maybe_unused]] uint4    qn1 = make_uint4(0u, 0u, 0u, 0u);
    uint16_t                  sn0 = 0u;
    [[maybe_unused]] uint16_t sn1 = 0u;
    if (li < nchunks) {
        qn0 = __ldcs(w0_4 + li);
        sn0 = __ldcs(s0_2 + li);
        if constexpr (kGateUp) {
            qn1 = __ldcs(w1_4 + li);
            sn1 = __ldcs(s1_2 + li);
        }
    }
    for (uint32_t c = li; c < nchunks; c += L) {
        const uint4                     qc0 = qn0;
        [[maybe_unused]] const uint4    qc1 = qn1;
        const uint16_t                  sc0 = sn0;
        [[maybe_unused]] const uint16_t sc1 = sn1;
        const uint32_t                  cn  = c + L;
        if (cn < nchunks) {
            qn0 = __ldcs(w0_4 + cn);
            sn0 = __ldcs(s0_2 + cn);
            if constexpr (kGateUp) {
                qn1 = __ldcs(w1_4 + cn);
                sn1 = __ldcs(s1_2 + cn);
            }
        }
        uint32_t                  s0[2] = {0u, 0u};
        [[maybe_unused]] uint32_t s1[2] = {0u, 0u};
        qw4nm_v16_scales(sc0, s0[0], s0[1]);
        if constexpr (kGateUp) {
            qw4nm_v16_scales(sc1, s1[0], s1[1]);
        }
        const uint32_t                  q0[4] = {qc0.x, qc0.y, qc0.z, qc0.w};
        [[maybe_unused]] const uint32_t q1[4] = {qc1.x, qc1.y, qc1.z, qc1.w};
#pragma unroll
        for (uint32_t q = 0u; q < 4u; ++q) {
            float                  wf0[8];
            [[maybe_unused]] float wf1[kGateUp ? 8u : 1u];
            qw4nm_v16_dq8(q0[q], s0[q >> 1], wf0);
            if constexpr (kGateUp) {
                qw4nm_v16_dq8(q1[q], s1[q >> 1], wf1);
            }
#pragma unroll
            for (uint32_t pp = 0u; pp < 4u; ++pp) {
                if (pp < active_pairs) { // block-uniform
                    const uint4 xq = use_smem ? sxv[pp * kv + qw4nm_v16_bf16_slot(c, q)]
                                              : __ldg(reinterpret_cast<const uint4*>(arow[pp] + uint64_t(c) * 32u +
                                                                                     q * 8u));
                    float xf[8];
                    qw4_unpack8(xq, xf);
                    float a0 = acc0[pp];
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        a0 = fmaf(wf0[j], xf[j], a0);
                    }
                    acc0[pp] = a0;
                    if constexpr (kGateUp) {
                        float a1 = acc1[pp];
#pragma unroll
                        for (uint32_t j = 0u; j < 8u; ++j) {
                            a1 = fmaf(wf1[j], xf[j], a1);
                        }
                        acc1[pp] = a1;
                    }
                }
            }
        }
    }

    // Fixed L-lane xor tree (all 32 lanes of every warp participate; L is block-uniform).
#pragma unroll
    for (uint32_t pp = 0u; pp < 4u; ++pp) {
        if (pp < active_pairs) {
            float t0 = acc0[pp];
            for (uint32_t off = L >> 1; off != 0u; off >>= 1) {
                t0 = __fadd_rn(t0, __shfl_xor_sync(0xffffffffu, t0, off));
            }
            acc0[pp] = t0;
            if constexpr (kGateUp) {
                float t1 = acc1[pp];
                for (uint32_t off = L >> 1; off != 0u; off >>= 1) {
                    t1 = __fadd_rn(t1, __shfl_xor_sync(0xffffffffu, t1, off));
                }
                acc1[pp] = t1;
            }
        }
    }

    if (li == 0u && n < p.n_dim) {
        const float                  sv0 = __ldg(&st0[e]);
        [[maybe_unused]] const float sv1 = kGateUp ? __ldg(&st1[e]) : sv0;
#pragma unroll
        for (uint32_t pp = 0u; pp < 4u; ++pp) {
            if (pp < active_pairs) {
                const uint32_t pair = spair[pp];
                if constexpr (kGateUp) {
                    const float g                     = qw4_rA(qw4nm_mul_rn(acc0[pp], sv0));
                    const float u                     = qw4_rA(qw4nm_mul_rn(acc1[pp], sv1));
                    out[uint64_t(pair) * p.n_dim + n] = qw4_f2bf(qw4nm_mul_rn(qw4_rA(qw4_silu(g)), u));
                } else {
                    const float wk                    = qw4_bf2f(__ldg(&wts[pair]));
                    const float d                     = qw4_rA(qw4nm_mul_rn(acc0[pp], sv0));
                    out[uint64_t(pair) * p.n_dim + n] = qw4_f2bf(qw4nm_mul_rn(d, wk));
                }
            }
        }
    }
}

// Quantize dense BF16 A [rows, k_dim] ONCE into coalesced 16B-aligned 3-term E2M1 + UE4M3 layout.
// Per (row, kt = 0..nk-1) slot at offset (row * nk + kt) * kRowWords uint32_t (kRowWords = 32 or 28):
//   words [0..7], [8..15], [16..23] : E2M1 packed words for terms 0, 1, 2
//   words [24..26]                   : UE4M3 packed scales (4 B/term) for terms 0, 1, 2
// When kInPlace is true (caller ensures k_dim <= 4096), all threads read row `r` before `__syncthreads()`, so writing
// quantized output back into `asrc` is race-free and fits in `rows * (1.75 * k_dim + 4)` <= `rows * 2 * k_dim`.
template <uint32_t kRowWords, bool kInPlace>
__launch_bounds__(256)
__global__ void qw4_nvfp4_quant_a_3term_w32(const uint16_t* asrc, uint32_t rows, uint32_t k_dim, uint32_t* xq,
                                            float* s_row_out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    if constexpr (kInPlace) {
        if (k_dim > 512u) {
            return;
        }
    }
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t r    = blockIdx.x * 8u + warp;
    if (r >= rows) {
        return; // warp-uniform
    }
    const uint32_t  nblk = k_dim >> 4;
    const uint32_t  nk   = k_dim >> 6;
    const uint16_t* rowp = asrc + uint64_t(r) * k_dim;

    float xf[16];
    float bmax = 0.0f;
    if (lane < nblk) {
        const uint4 v0 = __ldg(reinterpret_cast<const uint4*>(rowp + lane * 16u));
        const uint4 v1 = __ldg(reinterpret_cast<const uint4*>(rowp + lane * 16u + 8u));
        qw4_unpack8(v0, &xf[0]);
        qw4_unpack8(v1, &xf[8]);
#pragma unroll
        for (uint32_t j = 0u; j < 16u; ++j) {
            bmax = qw4nm_abs_merge(bmax, xf[j]);
        }
    }
    const float rmax      = qw4_warp_max(bmax);
    const float row_scale = qw4nm_pow2_ceil_div1024(rmax);
    __syncwarp(); // all lanes finished reading rowp[r] before in-place write

    if (!kInPlace && lane == 0u) {
        s_row_out[r] = row_scale;
    }
    const float    inv_row = (isfinite(row_scale) && row_scale > 0.0f) ? __frcp_rn(row_scale) : 0.0f;
    const bool     active  = (lane < nblk);
    const uint32_t kt      = lane >> 2;
    const uint32_t sub     = lane & 3u;
    const uint64_t row_u   = kInPlace ? (uint64_t(r) * (k_dim >> 1)) : (uint64_t(r) * nk * kRowWords);
    uint32_t* const base   = xq + row_u + uint64_t(kt) * kRowWords;
    if (kInPlace && lane == 0u) {
        base[27u] = __float_as_uint(row_scale);
    }
    if (active) {
#pragma unroll
        for (uint32_t j = 0u; j < 16u; ++j) {
            xf[j] *= inv_row;
        }
        bmax *= inv_row;
    }
#pragma unroll
    for (uint32_t t = 0u; t < 3u; ++t) {
        if (active && t > 0u) {
            float amt = 0.0f;
#pragma unroll
            for (uint32_t j = 0u; j < 16u; ++j) {
                amt = fmaxf(amt, fabsf(xf[j]));
            }
            bmax = amt;
        }
        const uint32_t sc     = active ? qw4nm_ue4m3_ceil(bmax * (1.0f / 4.25f)) : 0u;
        const float    s_blk  = qw4nm_ue4m3_to_f32(sc);
        const float    inv_sb = (s_blk > 0.0f) ? (1.0f / s_blk) : 0.0f;
        const bool     do_res = (t < 2u);
        if (active) {
            const uint32_t q0 = qw4nm_quant8_e2m1(&xf[0], inv_sb, s_blk, do_res);
            const uint32_t q1 = qw4nm_quant8_e2m1(&xf[8], inv_sb, s_blk, do_res);
            *reinterpret_cast<uint2*>(&base[t * 8u + sub * 2u]) = make_uint2(q0, q1);
        }
        const uint32_t s0 = sc & 0xFFu;
        const uint32_t s1 = __shfl_xor_sync(0xffffffffu, s0, 1);
        const uint32_t s2 = __shfl_xor_sync(0xffffffffu, s0, 2);
        const uint32_t s3 = __shfl_xor_sync(0xffffffffu, s2, 1);
        if (active && sub == 0u) {
            base[24u + t] = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
        }
    }
#endif
}

template <uint32_t kRowWords, bool kInPlace, uint32_t kBlockThreads = 256u>
__launch_bounds__(kBlockThreads)
__global__ void qw4_nvfp4_quant_a_3term(const uint16_t* asrc, uint32_t rows, uint32_t k_dim, uint32_t* xq,
                                        float* s_row_out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    if constexpr (kInPlace) {
        if (k_dim > kBlockThreads * 16u) {
            return;
        }
    }
    const uint32_t r = blockIdx.x;
    if (r >= rows) {
        return;
    }
    const uint32_t  tid    = threadIdx.x;
    const uint32_t  warp   = tid >> 5;
    const uint32_t  lane   = tid & 31u;
    const uint32_t  nblk   = k_dim >> 4;
    const uint32_t  nk     = k_dim >> 6;
    const uint16_t* rowp   = asrc + uint64_t(r) * k_dim;
    constexpr uint32_t kWarps = kBlockThreads >> 5;

    __shared__ float smax[kWarps];

    float xf_reg[16];
    float bmax_reg  = 0.0f;
    float local_max = 0.0f;
    if (kInPlace || nblk <= kBlockThreads) {
        if (tid < nblk) {
            const uint4 v0 = __ldg(reinterpret_cast<const uint4*>(rowp + tid * 16u));
            const uint4 v1 = __ldg(reinterpret_cast<const uint4*>(rowp + tid * 16u + 8u));
            qw4_unpack8(v0, &xf_reg[0]);
            qw4_unpack8(v1, &xf_reg[8]);
#pragma unroll
            for (uint32_t j = 0u; j < 16u; ++j) {
                bmax_reg = qw4nm_abs_merge(bmax_reg, xf_reg[j]);
            }
            local_max = bmax_reg;
        }
    } else {
        for (uint32_t blk = tid; blk < nblk; blk += kBlockThreads) {
            const uint4 v0 = __ldg(reinterpret_cast<const uint4*>(rowp + blk * 16u));
            const uint4 v1 = __ldg(reinterpret_cast<const uint4*>(rowp + blk * 16u + 8u));
            float       tmp[16];
            qw4_unpack8(v0, &tmp[0]);
            qw4_unpack8(v1, &tmp[8]);
#pragma unroll
            for (uint32_t j = 0u; j < 16u; ++j) {
                local_max = qw4nm_abs_merge(local_max, tmp[j]);
            }
        }
    }

    local_max = qw4_warp_max(local_max);
    if (lane == 0u) {
        smax[warp] = local_max;
    }
    __syncthreads(); // all loads from `asrc` finished before in-place writes begin

    float rmax = 0.0f;
#pragma unroll
    for (uint32_t w = 0u; w < kWarps; ++w) {
        rmax = fmaxf(rmax, smax[w]);
    }
    const float row_scale = qw4nm_pow2_ceil_div1024(rmax);
    if (!kInPlace && tid == 0u) {
        s_row_out[r] = row_scale;
    }
    const float inv_row = (isfinite(row_scale) && row_scale > 0.0f) ? __frcp_rn(row_scale) : 0.0f;

    auto emit_blk = [&](uint32_t blk, float* xf, float bmax) {
        const bool      active = (blk < nblk);
        const uint32_t  kt     = blk >> 2;
        const uint32_t  sub    = blk & 3u;
        const uint64_t  row_u  = kInPlace ? (uint64_t(r) * (k_dim >> 1)) : (uint64_t(r) * nk * kRowWords);
        uint32_t* const base   = xq + row_u + uint64_t(kt) * kRowWords;
        if (kInPlace && tid == 0u) {
            base[27u] = __float_as_uint(row_scale);
        }
        if (active) {
#pragma unroll
            for (uint32_t j = 0u; j < 16u; ++j) {
                xf[j] *= inv_row;
            }
            bmax *= inv_row;
        }
#pragma unroll
        for (uint32_t t = 0u; t < 3u; ++t) {
            if (active && t > 0u) {
                float amt = 0.0f;
#pragma unroll
                for (uint32_t j = 0u; j < 16u; ++j) {
                    amt = fmaxf(amt, fabsf(xf[j]));
                }
                bmax = amt;
            }
            const uint32_t sc     = active ? qw4nm_ue4m3_ceil(bmax * (1.0f / 4.25f)) : 0u;
            const float    s_blk  = qw4nm_ue4m3_to_f32(sc);
            const float    inv_sb = (s_blk > 0.0f) ? (1.0f / s_blk) : 0.0f;
            const bool     do_res = (t < 2u);
            if (active) {
                const uint32_t q0 = qw4nm_quant8_e2m1(&xf[0], inv_sb, s_blk, do_res);
                const uint32_t q1 = qw4nm_quant8_e2m1(&xf[8], inv_sb, s_blk, do_res);
                *reinterpret_cast<uint2*>(&base[t * 8u + sub * 2u]) = make_uint2(q0, q1);
            }
            const uint32_t s0 = sc & 0xFFu;
            const uint32_t s1 = __shfl_xor_sync(0xffffffffu, s0, 1);
            const uint32_t s2 = __shfl_xor_sync(0xffffffffu, s0, 2);
            const uint32_t s3 = __shfl_xor_sync(0xffffffffu, s2, 1);
            if (active && sub == 0u) {
                base[24u + t] = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
            }
        }
    };

    if (kInPlace || nblk <= kBlockThreads) {
        emit_blk(tid, xf_reg, bmax_reg);
    } else {
        for (uint32_t blk0 = 0u; blk0 < nblk; blk0 += kBlockThreads) {
            const uint32_t blk = blk0 + tid;
            float          xf[16];
            float          bm = 0.0f;
            if (blk < nblk) {
                const uint4 v0 = __ldg(reinterpret_cast<const uint4*>(rowp + blk * 16u));
                const uint4 v1 = __ldg(reinterpret_cast<const uint4*>(rowp + blk * 16u + 8u));
                qw4_unpack8(v0, &xf[0]);
                qw4_unpack8(v1, &xf[8]);
#pragma unroll
                for (uint32_t j = 0u; j < 16u; ++j) {
                    bm = qw4nm_abs_merge(bm, xf[j]);
                }
            }
            emit_blk(blk, xf, bm);
        }
    }
#endif
}

template <bool kGateUp, uint32_t kBM>
__device__ __forceinline__ void qw4_nvfp4_moe_mma_fp4_preq_impl(
    const uint32_t* xq, const float* s_row_in, const uint8_t* w0, const uint8_t* sb0, const float* st0,
    [[maybe_unused]] const uint8_t* w1, [[maybe_unused]] const uint8_t* sb1, [[maybe_unused]] const float* st1,
    const uint32_t* offsets, const uint32_t* n_tiles, const uint32_t* tile_e, const uint32_t* tile_m0,
    const uint32_t* perm, [[maybe_unused]] const uint16_t* wts, uint16_t* out, Qw4Nvfp4MmaParams p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    static_assert(kBM == 32u || kBM == 64u, "preq BM must be 32 or 64");
    constexpr uint32_t BM        = kBM;
    constexpr uint32_t BN        = (!kGateUp) ? 128u : 64u;
    constexpr uint32_t NB        = kGateUp ? 2u : 1u;
    constexpr uint32_t kNT       = BN / 32u;
    constexpr uint32_t kMT       = (kBM == 64u) ? 2u : 1u;
    constexpr uint32_t kQStride  = 12u;
    constexpr uint32_t kTerms    = 3u;
    constexpr uint32_t kQWords   = 32u;

    const uint32_t tile = blockIdx.y;
    if (tile >= n_tiles[0]) {
        return;
    }

    __shared__ __align__(16) uint32_t sa_q[kTerms][BM * kQStride];
    __shared__ __align__(16) uint32_t sa_s[kTerms][BM];
    __shared__ __align__(16) uint32_t sb_q[NB][BN * kQStride];
    __shared__ __align__(16) uint32_t sb_s[NB][BN];
    __shared__ float                  s_row[BM];
    __shared__ uint32_t               spair[BM];

    const uint32_t e    = tile_e[tile];
    const uint32_t m0   = tile_m0[tile];
    const uint32_t g0   = offsets[e];
    const uint32_t cnt  = offsets[e + 1u] - g0;
    const uint32_t n0   = blockIdx.x * BN;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wm   = warp & 1u;
    const uint32_t wn   = warp >> 1;
    const uint32_t gid  = lane >> 2;
    const uint32_t tig  = lane & 3u;

    const uint32_t nk        = p.k_dim / kQw4NvBK;
    const uint64_t row_words = uint64_t(nk) * kQWords;
    if (tid < BM) {
        const uint32_t lp = (m0 + tid < cnt) ? perm[g0 + m0 + tid] : kQw4NvNoPair;
        spair[tid]        = lp;
        if (lp != kQw4NvNoPair) {
            const uint32_t r = kGateUp ? (lp / p.top_k) : lp;
            s_row[tid] = kGateUp ? __ldg(&s_row_in[r]) : __uint_as_float(__ldg(&xq[uint64_t(r) * row_words + 27u]));
        } else {
            s_row[tid] = 0.0f;
        }
    }
    __syncthreads();

    const uint32_t b_slot   = kGateUp ? (tid >> 7) : 0u;
    const uint32_t b_tid    = (BN == 128u) ? tid : (tid & 127u);
    const uint32_t brow_l   = b_tid >> 1;
    const uint32_t bhalf_l  = b_tid & 1u;
    const uint32_t b_col    = n0 + brow_l;
    const bool     b_in_rng = (b_col < p.n_dim);
    const bool     b_act    = (BN == 128u) ? b_in_rng : ((kGateUp || tid < 128u) && b_in_rng);
    const uint64_t brow_idx = b_act ? (uint64_t(e) * p.n_dim + b_col) : 0ull;
    const uint8_t* const brow0 = (b_slot == 0u ? w0 : w1) + brow_idx * uint64_t(p.k_dim >> 1) + bhalf_l * 16u;
    const uint8_t* const bscl0 = (b_slot == 0u ? sb0 : sb1) + brow_idx * uint64_t(p.k_dim >> 4) + bhalf_l * 2u;

    // A loader geometry:
    //   BM=32: 8 threads/row (u_l = 0..6 load 7 uint4s = 112 B), 1 uint4/thread.
    //   BM=64: 4 threads/row (u_l = 0..3), 1st uint4 loads [0..15] (terms 0..1), 2nd uint4 (u_l<3) loads [16..27] (term 2 + scales).
    constexpr uint32_t kAIters = (kBM == 64u) ? 2u : 1u;
    const uint32_t     u_l     = (kBM == 64u) ? (tid & 3u) : (tid & 7u);
    const uint32_t     r_l     = (kBM == 64u) ? (tid >> 2) : (tid >> 3);
    const uint32_t     lp_a    = spair[r_l];
    const uint32_t* const arow_q =
        (lp_a != kQw4NvNoPair)
            ? (xq + uint64_t(kGateUp ? (lp_a / p.top_k) : lp_a) * row_words + u_l * 4u)
            : nullptr;

    float acc[NB][kMT][kNT][4];
#pragma unroll
    for (uint32_t b = 0u; b < NB; ++b) {
#pragma unroll
        for (uint32_t mt = 0u; mt < kMT; ++mt) {
#pragma unroll
            for (uint32_t nt_i = 0u; nt_i < kNT; ++nt_i) {
#pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    acc[b][mt][nt_i][i] = 0.0f;
                }
            }
        }
    }

    uint4    rw = b_act ? __ldg(reinterpret_cast<const uint4*>(brow0)) : make_uint4(0u, 0u, 0u, 0u);
    uint16_t rs = b_act ? __ldg(reinterpret_cast<const uint16_t*>(bscl0)) : 0u;
    uint4    rq[kAIters];
    if constexpr (kBM == 32u) {
        rq[0] = (arow_q != nullptr && u_l < 7u) ? __ldg(reinterpret_cast<const uint4*>(arow_q))
                                                : make_uint4(0u, 0u, 0u, 0u);
    } else {
        rq[0] = (arow_q != nullptr) ? __ldg(reinterpret_cast<const uint4*>(arow_q)) : make_uint4(0u, 0u, 0u, 0u);
        rq[1] = (arow_q != nullptr && u_l < 3u) ? __ldg(reinterpret_cast<const uint4*>(arow_q + 16u))
                                                : make_uint4(0u, 0u, 0u, 0u);
    }

    for (uint32_t kt = 0u; kt < nk; ++kt) {
        if (BN == 128u || kGateUp || tid < 128u) {
            *reinterpret_cast<uint4*>(&sb_q[b_slot][brow_l * kQStride + bhalf_l * 4u])                   = rw;
            *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(&sb_s[b_slot][brow_l]) + bhalf_l * 2u) = rs;
        }

        if constexpr (kBM == 32u) {
            if (u_l < 6u) {
                const uint32_t t_l    = u_l >> 1;
                const uint32_t half_i = u_l & 1u;
                *reinterpret_cast<uint4*>(&sa_q[t_l][r_l * kQStride + half_i * 4u]) = rq[0];
            } else if (u_l == 6u) {
                sa_s[0][r_l] = rq[0].x;
                sa_s[1][r_l] = rq[0].y;
                sa_s[2][r_l] = rq[0].z;
            }
        } else {
            const uint32_t t0 = u_l >> 1;
            const uint32_t h0 = u_l & 1u;
            *reinterpret_cast<uint4*>(&sa_q[t0][r_l * kQStride + h0 * 4u]) = rq[0];
            if (u_l < 2u) {
                *reinterpret_cast<uint4*>(&sa_q[2u][r_l * kQStride + u_l * 4u]) = rq[1];
            } else if (u_l == 2u) {
                sa_s[0][r_l] = rq[1].x;
                sa_s[1][r_l] = rq[1].y;
                sa_s[2][r_l] = rq[1].z;
            }
        }
        __syncthreads();

        if (kt + 1u < nk) {
            const uint32_t k1  = (kt + 1u) * kQw4NvBK;
            const uint32_t kt1 = kt + 1u;
            if (b_act) {
                rw = __ldg(reinterpret_cast<const uint4*>(brow0 + (k1 >> 1)));
                rs = __ldg(reinterpret_cast<const uint16_t*>(bscl0 + (k1 >> 4)));
            }
            if constexpr (kBM == 32u) {
                if (arow_q != nullptr && u_l < 7u) {
                    rq[0] = __ldg(reinterpret_cast<const uint4*>(arow_q + uint64_t(kt1) * kQWords));
                }
            } else if (arow_q != nullptr) {
                const uint32_t* p1 = arow_q + uint64_t(kt1) * kQWords;
                rq[0]              = __ldg(reinterpret_cast<const uint4*>(p1));
                if (u_l < 3u) {
                    rq[1] = __ldg(reinterpret_cast<const uint4*>(p1 + 16u));
                }
            }
        }

        if constexpr (!kGateUp && kBM == 64u) {
#pragma unroll
            for (uint32_t mt = 0u; mt < kMT; ++mt) {
                const uint32_t r = wm * (kMT * 16u) + mt * 16u + gid;
#pragma unroll
                for (uint32_t t = 0u; t < kTerms; ++t) {
                    uint32_t af[4];
                    af[0]               = sa_q[t][r * kQStride + tig];
                    af[1]               = sa_q[t][(r + 8u) * kQStride + tig];
                    af[2]               = sa_q[t][r * kQStride + 4u + tig];
                    af[3]               = sa_q[t][(r + 8u) * kQStride + 4u + tig];
                    const uint32_t sa_r = sa_s[t][r + (tig & 1u) * 8u];
#pragma unroll
                    for (uint32_t nt_i = 0u; nt_i < kNT; ++nt_i) {
                        const uint32_t c     = wn * (kNT * 8u) + nt_i * 8u + gid;
                        const uint32_t bf[2] = {sb_q[0][c * kQStride + tig], sb_q[0][c * kQStride + 4u + tig]};
                        const uint32_t sb_r  = sb_s[0][c];
                        qw4nm_mma_mxf4_16864(acc[0][mt][nt_i], af, bf, acc[0][mt][nt_i], sa_r, sb_r);
                    }
                }
            }
        } else if constexpr (kMT == 1u) {
            const uint32_t r = wm * 16u + gid;
            uint32_t       af[kTerms][4];
            uint32_t       sa_r[kTerms];
#pragma unroll
            for (uint32_t t = 0u; t < kTerms; ++t) {
                af[t][0] = sa_q[t][r * kQStride + tig];
                af[t][1] = sa_q[t][(r + 8u) * kQStride + tig];
                af[t][2] = sa_q[t][r * kQStride + 4u + tig];
                af[t][3] = sa_q[t][(r + 8u) * kQStride + 4u + tig];
                sa_r[t]  = sa_s[t][r + (tig & 1u) * 8u];
            }
#pragma unroll
            for (uint32_t b = 0u; b < NB; ++b) {
                uint32_t bf[kNT][2];
                uint32_t sb_r[kNT];
#pragma unroll
                for (uint32_t nt_i = 0u; nt_i < kNT; ++nt_i) {
                    const uint32_t c = wn * (kNT * 8u) + nt_i * 8u + gid;
                    bf[nt_i][0]      = sb_q[b][c * kQStride + tig];
                    bf[nt_i][1]      = sb_q[b][c * kQStride + 4u + tig];
                    sb_r[nt_i]       = sb_s[b][c];
                }
#pragma unroll
                for (uint32_t t = 0u; t < kTerms; ++t) {
#pragma unroll
                    for (uint32_t nt_i = 0u; nt_i < kNT; ++nt_i) {
                        qw4nm_mma_mxf4_16864(acc[b][0][nt_i], af[t], bf[nt_i], acc[b][0][nt_i], sa_r[t], sb_r[nt_i]);
                    }
                }
            }
        } else {
            // Process 2 N-subtiles per group so cached `bf` takes only 6 regs (fits <= 80 regs cleanly).
            constexpr uint32_t kNG = kNT / 2u;
#pragma unroll
            for (uint32_t b = 0u; b < NB; ++b) {
#pragma unroll
                for (uint32_t ng = 0u; ng < kNG; ++ng) {
                    uint32_t bf[2][2];
                    uint32_t sb_r[2];
#pragma unroll
                    for (uint32_t s = 0u; s < 2u; ++s) {
                        const uint32_t c = wn * (kNT * 8u) + (ng * 2u + s) * 8u + gid;
                        bf[s][0]         = sb_q[b][c * kQStride + tig];
                        bf[s][1]         = sb_q[b][c * kQStride + 4u + tig];
                        sb_r[s]          = sb_s[b][c];
                    }
#pragma unroll
                    for (uint32_t mt = 0u; mt < kMT; ++mt) {
                        const uint32_t r = wm * (kMT * 16u) + mt * 16u + gid;
#pragma unroll
                        for (uint32_t t = 0u; t < kTerms; ++t) {
                            uint32_t af[4];
                            af[0]               = sa_q[t][r * kQStride + tig];
                            af[1]               = sa_q[t][(r + 8u) * kQStride + tig];
                            af[2]               = sa_q[t][r * kQStride + 4u + tig];
                            af[3]               = sa_q[t][(r + 8u) * kQStride + 4u + tig];
                            const uint32_t sa_r = sa_s[t][r + (tig & 1u) * 8u];
#pragma unroll
                            for (uint32_t s = 0u; s < 2u; ++s) {
                                qw4nm_mma_mxf4_16864(acc[b][mt][ng * 2u + s], af, bf[s], acc[b][mt][ng * 2u + s],
                                                     sa_r, sb_r[s]);
                            }
                        }
                    }
                }
            }
        }
        if (kt + 1u < nk) {
            __syncthreads();
        }
    }

    const float                  sv0    = __ldg(&st0[e]);
    [[maybe_unused]] const float sv1    = kGateUp ? __ldg(&st1[e]) : sv0;
    const uint32_t               n_base = n0 + wn * (kNT * 8u) + tig * 2u;
#pragma unroll
    for (uint32_t mt = 0u; mt < kMT; ++mt) {
#pragma unroll
        for (uint32_t hf = 0u; hf < 2u; ++hf) {
            const uint32_t lr   = wm * (kMT * 16u) + mt * 16u + gid + hf * 8u;
            const uint32_t pair = spair[lr];
            if (pair == kQw4NvNoPair) {
                continue;
            }
            const float                  sa_r    = s_row[lr];
            const float                  scale0  = qw4nm_mul_rn(sa_r, sv0);
            [[maybe_unused]] const float scale1  = kGateUp ? qw4nm_mul_rn(sa_r, sv1) : scale0;
            uint16_t* const              out_row = out + uint64_t(pair) * p.n_dim + n_base;
            [[maybe_unused]] const float wk      = kGateUp ? 0.0f : qw4_bf2f(__ldg(&wts[pair]));
#pragma unroll
            for (uint32_t nt_i = 0u; nt_i < kNT; ++nt_i) {
                if (n_base + nt_i * 8u >= p.n_dim) {
                    continue;
                }
                uint32_t packed;
                if constexpr (kGateUp) {
                    uint32_t hb[2];
#pragma unroll
                    for (uint32_t j = 0u; j < 2u; ++j) {
                        const float g = qw4_rA(qw4nm_mul_rn(acc[0][mt][nt_i][hf * 2u + j], scale0));
                        const float u = qw4_rA(qw4nm_mul_rn(acc[1][mt][nt_i][hf * 2u + j], scale1));
                        hb[j]         = qw4_f2bf(qw4nm_mul_rn(qw4_rA(qw4_silu(g)), u));
                    }
                    packed = hb[0] | (hb[1] << 16);
                } else {
                    uint32_t yb[2];
#pragma unroll
                    for (uint32_t j = 0u; j < 2u; ++j) {
                        const float d = qw4_rA(qw4nm_mul_rn(acc[0][mt][nt_i][hf * 2u + j], scale0));
                        yb[j]         = qw4_f2bf(qw4nm_mul_rn(d, wk));
                    }
                    packed = yb[0] | (yb[1] << 16);
                }
                *reinterpret_cast<uint32_t*>(out_row + nt_i * 8u) = packed;
            }
        }
    }
#endif
}

template <bool kGateUp>
__launch_bounds__(256)
__global__ void qw4_nvfp4_moe_mma_fp4_preq_bm32(const uint32_t* xq, const float* s_row_in, const uint8_t* w0,
                                                const uint8_t* sb0, const float* st0, const uint8_t* w1,
                                                const uint8_t* sb1, const float* st1, const uint32_t* offsets,
                                                const uint32_t* n_tiles, const uint32_t* tile_e,
                                                const uint32_t* tile_m0, const uint32_t* perm, const uint16_t* wts,
                                                uint16_t* out, Qw4Nvfp4MmaParams p) {
    qw4_nvfp4_moe_mma_fp4_preq_impl<kGateUp, 32u>(xq, s_row_in, w0, sb0, st0, w1, sb1, st1, offsets, n_tiles, tile_e,
                                                  tile_m0, perm, wts, out, p);
}

template <bool kGateUp>
// (256, 2) => <= 128 registers / thread: the (256, 3) budget (<= 80) spilled 8..16 B to the local stack.
__launch_bounds__(256, 2)
__global__ void qw4_nvfp4_moe_mma_fp4_preq_bm64(const uint32_t* xq, const float* s_row_in, const uint8_t* w0,
                                                const uint8_t* sb0, const float* st0, const uint8_t* w1,
                                                const uint8_t* sb1, const float* st1, const uint32_t* offsets,
                                                const uint32_t* n_tiles, const uint32_t* tile_e,
                                                const uint32_t* tile_m0, const uint32_t* perm, const uint16_t* wts,
                                                uint16_t* out, Qw4Nvfp4MmaParams p) {
    qw4_nvfp4_moe_mma_fp4_preq_impl<kGateUp, 64u>(xq, s_row_in, w0, sb0, st0, w1, sb1, st1, offsets, n_tiles, tile_e,
                                                  tile_m0, perm, wts, out, p);
}

__global__ void qw4_nvfp4_moe_zero_invalid_y(const int32_t* ids, uint32_t n_pairs, uint32_t n_experts, uint16_t* y,
                                             uint32_t d_model) {
    const uint32_t pi = blockIdx.x * blockDim.x + threadIdx.x;
    if (pi >= n_pairs) {
        return;
    }
    const int32_t e = ids[pi];
    if (e < 0 || uint32_t(e) >= n_experts) {
        uint16_t* yr = y + uint64_t(pi) * d_model;
        for (uint32_t d = 0u; d < d_model; ++d) {
            yr[d] = 0u;
        }
    }
}

// ===============================================================================================================
// v0.8.0 dense W4A8: qw4_nvfp4_dequant_to_fp8_row — NVFP4_G16 [N, K] -> FP8 E4M3 [N, K] + F32 row_scale [N].
// Grid: ceil(N / 8) x 256 threads, one warp per output row n. Per row:
//   p[k]   = e4m3(sb[n, k / 16]) * e2m1(q[n, k])     exact FP32 (qw4nm_dequant8_f32: HW cvt + mul.rn, -0 scrubbed)
//   sc     = max(__fdiv_rn(amax_k |p[k]|, 448), 1e-30),  inv = __frcp_rn(sc)
//   w8[k]  = cvt.rn.satfinite.e4m3x2.f32(mul.rn(p[k], inv))  (|p * inv| <= 448 (+rounding) -> satfinite: never NaN)
//   row_scale[n] = mul.rn(sc, ts),  ts = s_tensor[0] (when non-null) else tensor_scale
// Every operation is correctly rounded and flag independent (no ftz-sensitive values: p >= 2^-10, sc >= 1e-30), so
// the output is reproducible bit-for-bit on the host. Lane l owns 16-element chunks c = l + 32 i (8 packed bytes + one
// block-scale byte -> one coalesced 16-byte E4M3 store). K <= 4096 (<= 8 chunks / lane): the packed chunks stay in
// registers (single DRAM read). K > 4096: pass 1 reduces amax, pass 2 re-reads w / s_block (L1/L2-hot) and stores.
// ===============================================================================================================
inline constexpr uint32_t kQw4NvDqRegChunks = 8u; // chunks per lane held in registers (K <= 32 * 8 * 16 = 4096)

__device__ __forceinline__ float qw4nm_amax16(uint2 wp, uint8_t sb, float amax) {
    float f[8];
    qw4nm_dequant8_f32(wp.x, sb, f);
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        amax = fmaxf(amax, fabsf(f[j]));
    }
    qw4nm_dequant8_f32(wp.y, sb, f);
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        amax = fmaxf(amax, fabsf(f[j]));
    }
    return amax;
}

// 4 floats * inv -> 4 E4M3 bytes (element 0 in the low byte).
__device__ __forceinline__ uint32_t qw4nm_e4m3x4(const float* v, float inv) {
    const __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(
        make_float2(qw4nm_mul_rn(v[0], inv), qw4nm_mul_rn(v[1], inv)), __NV_SATFINITE, __NV_E4M3);
    const __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(
        make_float2(qw4nm_mul_rn(v[2], inv), qw4nm_mul_rn(v[3], inv)), __NV_SATFINITE, __NV_E4M3);
    return uint32_t(lo) | (uint32_t(hi) << 16);
}

// One 16-element chunk (8 packed bytes, one block scale) -> 16 E4M3 bytes.
__device__ __forceinline__ uint4 qw4nm_quant16_e4m3(uint2 wp, uint8_t sb, float inv) {
    float a[8];
    float b[8];
    qw4nm_dequant8_f32(wp.x, sb, a);
    qw4nm_dequant8_f32(wp.y, sb, b);
    return make_uint4(qw4nm_e4m3x4(a, inv), qw4nm_e4m3x4(a + 4, inv), qw4nm_e4m3x4(b, inv),
                      qw4nm_e4m3x4(b + 4, inv));
}

__global__ void qw4_nvfp4_dequant_to_fp8_row(const uint8_t* w, const uint8_t* sbk, const float* st, float tensor_scale,
                                             uint32_t n_rows, uint32_t k, uint8_t* w_fp8, float* row_scale) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 8u + (threadIdx.x >> 5);
    if (row >= n_rows) {
        return; // warp-uniform
    }
    const uint32_t nc = k >> 4; // 16-element chunks == block-16 scales per row
    const uint2*   wr = reinterpret_cast<const uint2*>(w + uint64_t(row) * uint64_t(k >> 1));
    const uint8_t* sr = sbk + uint64_t(row) * uint64_t(nc);
    uint4*         dr = reinterpret_cast<uint4*>(w_fp8 + uint64_t(row) * uint64_t(k));

    float amax = 0.0f;
    if (nc <= 32u * kQw4NvDqRegChunks) {
        // Single read: the row's packed chunks stay in registers between the amax reduction and the stores.
        uint2   wp[kQw4NvDqRegChunks];
        uint8_t sb[kQw4NvDqRegChunks];
#pragma unroll
        for (uint32_t i = 0u; i < kQw4NvDqRegChunks; ++i) {
            const uint32_t c = lane + 32u * i;
            wp[i]            = make_uint2(0u, 0u);
            sb[i]            = 0u;
            if (c < nc) {
                wp[i] = __ldg(&wr[c]);
                sb[i] = __ldg(&sr[c]);
                amax  = qw4nm_amax16(wp[i], sb[i], amax);
            }
        }
        amax           = qw4_warp_max(amax);
        const float sc = fmaxf(__fdiv_rn(amax, 448.0f), 1.0e-30f);
        const float iv = __frcp_rn(sc);
#pragma unroll
        for (uint32_t i = 0u; i < kQw4NvDqRegChunks; ++i) {
            const uint32_t c = lane + 32u * i;
            if (c < nc) {
                dr[c] = qw4nm_quant16_e4m3(wp[i], sb[i], iv);
            }
        }
        if (lane == 0u) {
            row_scale[row] = qw4nm_mul_rn(sc, st != nullptr ? __ldg(st) : tensor_scale);
        }
        return;
    }
    // K > 4096: pass 1 (amax + row_scale), pass 2 (re-read + coalesced 16-byte stores).
    for (uint32_t c = lane; c < nc; c += 32u) {
        amax = qw4nm_amax16(__ldg(&wr[c]), __ldg(&sr[c]), amax);
    }
    amax           = qw4_warp_max(amax);
    const float sc = fmaxf(__fdiv_rn(amax, 448.0f), 1.0e-30f);
    const float iv = __frcp_rn(sc);
    if (lane == 0u) {
        row_scale[row] = qw4nm_mul_rn(sc, st != nullptr ? __ldg(st) : tensor_scale);
    }
    for (uint32_t c = lane; c < nc; c += 32u) {
        dr[c] = qw4nm_quant16_e4m3(__ldg(&wr[c]), __ldg(&sr[c]), iv);
    }
}

// ===============================================================================================================
// v0.10.0 qw4_nvfp4_moe_mma_w4a8<kGateUp, kBM>: expert-grouped NVFP4 W4A8 GEMM tile on warp-level FP8 tensor cores
//   `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32` (sm_89+, incl. GB10 sm_121a; 2.15x the BF16 m16n8k16
//   throughput) for rows > 32. kBM = 32 / 64, BK = 64, 256 threads = 2 (M) x 4 (N) warps, BN = 64 (gate_up, two bands)
//   or 128 (down, one band) so every thread converts exactly one 32-element B half-row per k-tile and each thread holds
//   <= 32 FP32 accumulators. Per 64-wide k-tile `t`:
//     A (online, per row m):  sa[m]  = mul.rn(amax_t(m), 1/448),  inv = fdiv.rn(448, amax_t(m)),
//                             qa[m, k] = cvt.rn.satfinite.e4m3(mul.rn(a[m, k], inv))
//     B (online, per row n):  s_q    = e4m3(sb[e, n, 4 t + q]) (q = 0..3),  smax = max_q |s_q|,
//                             rel_q  = mul.rn(fdiv.rn(s_q, smax), 64)  (|e2m1| * rel_q <= 384 < 448: never clips),
//                             qb[n, k] = cvt.rn.satfinite.e4m3(mul.rn(|e2m1(q[n, k])|, rel_q)) ^ sign  (-0 nibbles -> +0),
//                             sbt[n] = smax / 64  (smax == 0 -> qb = 0, sbt = 0)
//     acc[m, n] += (sum_k qa[m, k] * qb[n, k]) * mul.rn(sa[m], sbt[n])   (two k32 MMAs into a per-tile accumulator)
//   The B conversion builds an 8-entry E4M3 table of |e2m1| * rel_q per block (4 cvt.e4m3x2) and expands nibbles with
//   `prmt` (byte permute) + an XOR sign byte. Both operands live in SMEM rows of 80 B (64 E4M3 + 16 B pad): 16B-aligned
//   stores and bank-conflict-free fragment loads (row stride 20 words). The epilogue is identical to the W4A16 kernel
//   (non-ftz mul.rn by s_tensor[e], rA, SwiGLU / routing weight, BF16). Rollback: STATOR_NO_V10_MOE_W4A8=1.
// ===============================================================================================================
template <bool kGateUp>
inline constexpr uint32_t kQw4W4a8BN = kGateUp ? 64u : 128u;
inline constexpr uint32_t kQw4W4a8RowW = 20u; // 80 B per SMEM operand row (64 E4M3 + 16 B pad), in 32-bit words

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
// D += A (16 x 32 E4M3, row) * B (32 x 8 E4M3, col), FP32 accumulate. Fragments (gid = lane / 4, tig = lane % 4):
//   a0 = A[gid][4 tig .. +3], a1 = A[gid + 8][4 tig .. +3], a2 = A[gid][16 + 4 tig .. +3], a3 = A[gid + 8][16 + 4 tig ..]
//   b0 = B[4 tig .. +3][gid], b1 = B[16 + 4 tig .. +3][gid]          (lowest k in the low byte)
//   d0, d1 = D[gid][2 tig, 2 tig + 1], d2, d3 = D[gid + 8][2 tig, 2 tig + 1]
// (byte-for-byte the same register geometry as the BF16 m16n8k16 fragments of qw4nm_mma_bf16_16816).
__device__ __forceinline__ void qw4nm_mma_e4m3_16832(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, "
                 "{%8, %9}, {%0, %1, %2, %3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// |v| merged into a running max; non-finite inputs (Inf / NaN) force +Inf so they propagate instead of being dropped.
__device__ __forceinline__ float qw4nm_w4a8_absmax(float acc, float v) {
    const float a = fabsf(v);
    return (a <= 3.402823466e38f) ? fmaxf(acc, a) : __uint_as_float(0x7F800000u);
}

// E4M3 table of |e2m1(m)| * rel for m = 0..7 (byte m of {lut0, lut1}); exact products rounded once by cvt.rn.
__device__ __forceinline__ void qw4nm_w4a8_lut(float rel, uint32_t& lut0, uint32_t& lut1) {
    const float m_lo[4] = {0.0f, 0.5f, 1.0f, 1.5f};
    const float m_hi[4] = {2.0f, 3.0f, 4.0f, 6.0f};
    lut0                = qw4nm_e4m3x4(m_lo, rel);
    lut1                = qw4nm_e4m3x4(m_hi, rel);
}

// 8 packed E2M1 nibbles (element j in bits 4j..4j+3) -> 8 E4M3 bytes (element j in byte j of {x, y}). -0 nibbles
// (0x8) are scrubbed to +0; the sign is applied with XOR so cvt(-p) == cvt(p) ^ 0x80 holds for any table sign.
__device__ __forceinline__ uint2 qw4nm_w4a8_expand8(uint32_t w, uint32_t lut0, uint32_t lut1) {
    const uint32_t mag = w & 0x77777777u;
    const uint32_t nz  = (mag + 0x77777777u) & 0x88888888u;   // bit 3 of nibble j set <=> magnitude j != 0
    const uint32_t sgn = ((w & nz) >> 3) & 0x11111111u;       // nibble j = 1 <=> element j is negative and non-zero
    const uint32_t lo  = __byte_perm(lut0, lut1, mag) ^ __byte_perm(0x00008000u, 0u, sgn);
    const uint32_t hi  = __byte_perm(lut0, lut1, mag >> 16) ^ __byte_perm(0x00008000u, 0u, sgn >> 16);
    return make_uint2(lo, hi);
}
#endif

template <bool kGateUp, uint32_t kBM>
__device__ __forceinline__ void qw4_nvfp4_moe_mma_w4a8_impl(const uint16_t* asrc, const uint8_t* w0, const uint8_t* sb0,
                                                            const float* st0, const uint8_t* w1, const uint8_t* sb1,
                                                            const float* st1, const uint32_t* offsets,
                                                            const uint32_t* n_tiles, const uint32_t* tile_e,
                                                            const uint32_t* tile_m0, const uint32_t* perm,
                                                            const uint16_t* wts, uint16_t* out, Qw4Nvfp4MmaParams p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    static_assert(kBM == 32u || kBM == 64u, "W4A8 MMA BM must be 32 or 64");
    constexpr uint32_t BM      = kBM;
    constexpr uint32_t BN      = kQw4W4a8BN<kGateUp>;
    constexpr uint32_t NB      = kGateUp ? 2u : 1u;
    constexpr uint32_t kNT     = BN / 32u; // n8 subtiles per warp (4 N-warps): 2 (BN = 64) or 4 (BN = 128)
    constexpr uint32_t kMT     = BM / 32u; // m16 subtiles per warp (2 M-warps): 1 (BM = 32) or 2 (BM = 64)
    constexpr uint32_t RW      = kQw4W4a8RowW;
    constexpr uint32_t kAUnits = (kBM == 64u) ? 2u : 1u; // uint4 (8 BF16) A loads per thread per k-tile
    static_assert(NB * BN == 128u, "B converter maps exactly one 32-element half row per thread (256 threads)");
    static_assert(NB * kMT * kNT * 4u <= 32u, "<= 32 FP32 accumulators per thread");

    const uint32_t tile = blockIdx.y;
    if (tile >= n_tiles[0]) {
        return; // block-uniform
    }

    __shared__ __align__(16) uint32_t sa_q[BM * RW];
    __shared__ __align__(16) uint32_t sb_q[NB][BN * RW];
    __shared__ float                  sa_tile[BM];
    __shared__ __align__(8) float     sb_tile[NB][BN];
    __shared__ uint32_t               spair[BM];

    const uint32_t e    = tile_e[tile];
    const uint32_t m0   = tile_m0[tile];
    const uint32_t g0   = offsets[e];
    const uint32_t cnt  = offsets[e + 1u] - g0;
    const uint32_t n0   = blockIdx.x * BN;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wm   = warp & 1u;
    const uint32_t wn   = warp >> 1;
    const uint32_t gid  = lane >> 2;
    const uint32_t tig  = lane & 3u;

    if (tid < BM) {
        spair[tid] = (m0 + tid < cnt) ? perm[g0 + m0 + tid] : kQw4NvNoPair;
    }
    __syncthreads();

    // A loader (identical row addressing to qw4_nvfp4_moe_mma_impl: gate_up x[pair / top_k], down h[pair]):
    //   BM = 32: 8 threads / row x 8 BF16 (1 uint4);  BM = 64: 4 threads / row x 16 BF16 (2 uint4).
    //   The threads of one row are consecutive lanes of one warp (amax via __shfl_xor_sync over 8 / 4 lanes).
    const uint32_t  arow_l   = (kBM == 64u) ? (tid >> 2) : (tid >> 3);
    const uint32_t  asub     = (kBM == 64u) ? (tid & 3u) : (tid & 7u);
    const uint32_t  lp       = spair[arow_l];
    const bool      a_ok     = (lp != kQw4NvNoPair);
    const uint64_t  arow_idx = a_ok ? (kGateUp ? uint64_t(lp / p.top_k) : uint64_t(lp)) : 0ull;
    const uint16_t* arow     = asrc + arow_idx * p.a_stride + asub * (kAUnits * 8u);

    // B loader: 128 B rows (gate_up: 64 gate rows for tid < 128, 64 up rows for tid >= 128; down: 128 rows),
    // 2 threads per row (bhalf = 32-element half: 1 uint4 of nibbles + 2 block-scale bytes). Partner = lane ^ 1.
    const uint32_t       b_slot   = kGateUp ? (tid >> 7) : 0u;
    const uint32_t       b_tid    = kGateUp ? (tid & 127u) : tid;
    const uint32_t       brow_l   = b_tid >> 1;
    const uint32_t       bhalf_l  = b_tid & 1u;
    const uint32_t       b_col    = n0 + brow_l;
    const bool           b_in     = (b_col < p.n_dim);
    const uint64_t       brow_idx = b_in ? (uint64_t(e) * p.n_dim + b_col) : 0ull;
    const uint8_t* const wsrc     = (kGateUp && b_slot != 0u) ? w1 : w0;
    const uint8_t* const ssrc     = (kGateUp && b_slot != 0u) ? sb1 : sb0;
    const uint8_t* const brow     = wsrc + brow_idx * uint64_t(p.k_dim >> 1) + bhalf_l * 16u;
    const uint8_t* const bscl     = ssrc + brow_idx * uint64_t(p.k_dim >> 4) + bhalf_l * 2u;

    float acc[NB][kMT][kNT][4];
#pragma unroll
    for (uint32_t b = 0u; b < NB; ++b) {
#pragma unroll
        for (uint32_t mt = 0u; mt < kMT; ++mt) {
#pragma unroll
            for (uint32_t nt_i = 0u; nt_i < kNT; ++nt_i) {
#pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    acc[b][mt][nt_i][i] = 0.0f;
                }
            }
        }
    }

    // Register prefetch of k-tile 0 (out-of-range / padding rows read nothing and convert to exact zeros).
    uint4 ra[kAUnits];
#pragma unroll
    for (uint32_t u = 0u; u < kAUnits; ++u) {
        ra[u] = a_ok ? __ldg(reinterpret_cast<const uint4*>(arow + u * 8u)) : make_uint4(0u, 0u, 0u, 0u);
    }
    uint4    rw = b_in ? __ldg(reinterpret_cast<const uint4*>(brow)) : make_uint4(0u, 0u, 0u, 0u);
    uint16_t rs = b_in ? __ldg(reinterpret_cast<const uint16_t*>(bscl)) : uint16_t(0u);

    const uint32_t nk = p.k_dim / kQw4NvBK;
    for (uint32_t kt = 0u; kt < nk; ++kt) {
        // (1) A: BF16 -> E4M3 with one FP32 scale per (row, 64-wide k-tile). All 256 threads shuffle (no divergence).
        {
            float xf[kAUnits * 8u];
            float am = 0.0f;
#pragma unroll
            for (uint32_t u = 0u; u < kAUnits; ++u) {
                qw4_unpack8(ra[u], &xf[u * 8u]);
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    am = qw4nm_w4a8_absmax(am, xf[u * 8u + j]);
                }
            }
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
            if constexpr (kBM == 32u) {
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
            }
            const bool  fin   = (am <= 3.402823466e38f);
            const float inv_a = (fin && am > 0.0f) ? fminf(__fdiv_rn(448.0f, am), 1.0e38f) : 0.0f;
            if constexpr (kBM == 32u) {
                const uint2 q = make_uint2(qw4nm_e4m3x4(&xf[0], inv_a), qw4nm_e4m3x4(&xf[4], inv_a));
                *reinterpret_cast<uint2*>(&sa_q[arow_l * RW + asub * 2u]) = q;
            } else {
                const uint4 q = make_uint4(qw4nm_e4m3x4(&xf[0], inv_a), qw4nm_e4m3x4(&xf[4], inv_a),
                                           qw4nm_e4m3x4(&xf[8], inv_a), qw4nm_e4m3x4(&xf[12], inv_a));
                *reinterpret_cast<uint4*>(&sa_q[arow_l * RW + asub * 4u]) = q;
            }
            if (asub == 0u) {
                sa_tile[arow_l] = qw4nm_mul_rn(am, 1.0f / 448.0f); // amax == 0 -> 0; non-finite -> +Inf (propagates)
            }
        }

        // (2) B: NVFP4 -> E4M3 relative to the row's largest block scale of this k-tile (partner exchange, no clip).
        {
            const float s_lo = qw4_e4m3_to_f32(uint32_t(rs) & 0xFFu);
            const float s_hi = qw4_e4m3_to_f32(uint32_t(rs) >> 8);
            float       smax = fmaxf(fabsf(s_lo), fabsf(s_hi));
            smax             = fmaxf(smax, __shfl_xor_sync(0xffffffffu, smax, 1));
            uint4 o0         = make_uint4(0u, 0u, 0u, 0u);
            uint4 o1         = make_uint4(0u, 0u, 0u, 0u);
            if (smax > 0.0f) {
                uint32_t l0, l1, h0, h1;
                if (p.w4a8_fast != 0u) {
                    // v0.11.0: one rcp per (row half, k-tile) instead of two fdiv; * 64 (power of two) is exact.
                    // rel_q = s_q * (64 / smax) in [0, 64 (+1 ulp)]: |e2m1| * rel_q <= 384 (+) < 448, never clips.
                    const float scale64 = qw4nm_mul_rn(__frcp_rn(smax), 64.0f);
                    qw4nm_w4a8_lut(qw4nm_mul_rn(s_lo, scale64), l0, l1);
                    qw4nm_w4a8_lut(qw4nm_mul_rn(s_hi, scale64), h0, h1);
                } else {
                    qw4nm_w4a8_lut(qw4nm_mul_rn(__fdiv_rn(s_lo, smax), 64.0f), l0, l1);
                    qw4nm_w4a8_lut(qw4nm_mul_rn(__fdiv_rn(s_hi, smax), 64.0f), h0, h1);
                }
                const uint2 ex = qw4nm_w4a8_expand8(rw.x, l0, l1);
                const uint2 ey = qw4nm_w4a8_expand8(rw.y, l0, l1);
                const uint2 ez = qw4nm_w4a8_expand8(rw.z, h0, h1);
                const uint2 ew = qw4nm_w4a8_expand8(rw.w, h0, h1);
                o0             = make_uint4(ex.x, ex.y, ey.x, ey.y);
                o1             = make_uint4(ez.x, ez.y, ew.x, ew.y);
            }
            uint32_t* const dst                 = &sb_q[b_slot][brow_l * RW + bhalf_l * 8u];
            *reinterpret_cast<uint4*>(dst)      = o0;
            *reinterpret_cast<uint4*>(dst + 4u) = o1;
            if (bhalf_l == 0u) {
                sb_tile[b_slot][brow_l] = (smax > 0.0f) ? qw4nm_mul_rn(smax, 1.0f / 64.0f) : 0.0f;
            }
        }
        __syncthreads();

        // (3) Prefetch the next k-tile while this one is consumed by the tensor cores.
        if (kt + 1u < nk) {
            const uint32_t k1 = (kt + 1u) * kQw4NvBK;
#pragma unroll
            for (uint32_t u = 0u; u < kAUnits; ++u) {
                ra[u] = a_ok ? __ldg(reinterpret_cast<const uint4*>(arow + k1 + u * 8u)) : make_uint4(0u, 0u, 0u, 0u);
            }
            if (b_in) {
                rw = __ldg(reinterpret_cast<const uint4*>(brow + (k1 >> 1)));
                rs = __ldg(reinterpret_cast<const uint16_t*>(bscl + (k1 >> 4)));
            }
        }

        // (4) Two m16n8k32 E4M3 MMAs (k = 0..31, 32..63) per (band, m16, n8) into a per-tile FP32 accumulator, then
        //     acc += tile * (sa[row] * sbt[col]).
        uint32_t af[kMT][2][4];
        float    sa_r[kMT][2];
#pragma unroll
        for (uint32_t mt = 0u; mt < kMT; ++mt) {
            const uint32_t r = wm * (kMT * 16u) + mt * 16u + gid;
#pragma unroll
            for (uint32_t ks = 0u; ks < 2u; ++ks) {
                const uint32_t kw = ks * 8u + tig;
                af[mt][ks][0]     = sa_q[r * RW + kw];
                af[mt][ks][1]     = sa_q[(r + 8u) * RW + kw];
                af[mt][ks][2]     = sa_q[r * RW + kw + 4u];
                af[mt][ks][3]     = sa_q[(r + 8u) * RW + kw + 4u];
            }
            sa_r[mt][0] = sa_tile[r];
            sa_r[mt][1] = sa_tile[r + 8u];
        }
#pragma unroll
        for (uint32_t b = 0u; b < NB; ++b) {
#pragma unroll
            for (uint32_t nt_i = 0u; nt_i < kNT; ++nt_i) {
                const uint32_t c = wn * (kNT * 8u) + nt_i * 8u + gid;
                uint32_t       bq[2][2];
#pragma unroll
                for (uint32_t ks = 0u; ks < 2u; ++ks) {
                    bq[ks][0] = sb_q[b][c * RW + ks * 8u + tig];
                    bq[ks][1] = sb_q[b][c * RW + ks * 8u + 4u + tig];
                }
                const float2 sbc = *reinterpret_cast<const float2*>(&sb_tile[b][wn * (kNT * 8u) + nt_i * 8u + tig * 2u]);
#pragma unroll
                for (uint32_t mt = 0u; mt < kMT; ++mt) {
                    float t4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    qw4nm_mma_e4m3_16832(t4, af[mt][0], bq[0][0], bq[0][1]);
                    qw4nm_mma_e4m3_16832(t4, af[mt][1], bq[1][0], bq[1][1]);
                    float* const a4 = acc[b][mt][nt_i];
                    a4[0]           = fmaf(t4[0], qw4nm_mul_rn(sa_r[mt][0], sbc.x), a4[0]);
                    a4[1]           = fmaf(t4[1], qw4nm_mul_rn(sa_r[mt][0], sbc.y), a4[1]);
                    a4[2]           = fmaf(t4[2], qw4nm_mul_rn(sa_r[mt][1], sbc.x), a4[2]);
                    a4[3]           = fmaf(t4[3], qw4nm_mul_rn(sa_r[mt][1], sbc.y), a4[3]);
                }
            }
        }
        if (kt + 1u < nk) {
            __syncthreads(); // smem stage is overwritten next iteration
        }
    }

    // Epilogue (== qw4_nvfp4_moe_mma_impl): non-ftz mul.rn by s_tensor[e], rA, SwiGLU (gate_up) / routing weight (down).
    const float                  sv0    = __ldg(&st0[e]);
    [[maybe_unused]] const float sv1    = kGateUp ? __ldg(&st1[e]) : sv0; // st1 is never read by the down GEMM
    const uint32_t               n_base = n0 + wn * (kNT * 8u) + tig * 2u;
#pragma unroll
    for (uint32_t mt = 0u; mt < kMT; ++mt) {
#pragma unroll
        for (uint32_t hf = 0u; hf < 2u; ++hf) {
            const uint32_t lr   = wm * (kMT * 16u) + mt * 16u + gid + hf * 8u;
            const uint32_t pair = spair[lr];
            if (pair == kQw4NvNoPair) {
                continue;
            }
            uint16_t* const              out_row = out + uint64_t(pair) * p.n_dim + n_base;
            [[maybe_unused]] const float wk      = kGateUp ? 0.0f : qw4_bf2f(__ldg(&wts[pair]));
#pragma unroll
            for (uint32_t nt_i = 0u; nt_i < kNT; ++nt_i) {
                if (n_base + nt_i * 8u >= p.n_dim) {
                    continue; // n_dim % 8 == 0: an n8 subtile is either fully in range or fully out
                }
                uint32_t packed;
                if constexpr (kGateUp) {
                    uint32_t hb[2];
#pragma unroll
                    for (uint32_t j = 0u; j < 2u; ++j) {
                        const float g = qw4_rA(qw4nm_mul_rn(acc[0][mt][nt_i][hf * 2u + j], sv0));
                        const float u = qw4_rA(qw4nm_mul_rn(acc[NB - 1u][mt][nt_i][hf * 2u + j], sv1));
                        hb[j]         = qw4_f2bf(qw4nm_mul_rn(qw4_rA(qw4_silu(g)), u));
                    }
                    packed = hb[0] | (hb[1] << 16);
                } else {
                    uint32_t yb[2];
#pragma unroll
                    for (uint32_t j = 0u; j < 2u; ++j) {
                        const float d = qw4_rA(qw4nm_mul_rn(acc[0][mt][nt_i][hf * 2u + j], sv0));
                        yb[j]         = qw4_f2bf(qw4nm_mul_rn(d, wk));
                    }
                    packed = yb[0] | (yb[1] << 16);
                }
                *reinterpret_cast<uint32_t*>(out_row + nt_i * 8u) = packed;
            }
        }
    }
#elif defined(__CUDA_ARCH__)
    __trap(); // unreachable: the host dispatch is gated on device_supports_fp8_mma() (sm_89+)
#endif
}

template <bool kGateUp>
__launch_bounds__(256, 2)
__global__ void qw4_nvfp4_moe_mma_w4a8_bm32(const uint16_t* asrc, const uint8_t* w0, const uint8_t* sb0,
                                            const float* st0, const uint8_t* w1, const uint8_t* sb1, const float* st1,
                                            const uint32_t* offsets, const uint32_t* n_tiles, const uint32_t* tile_e,
                                            const uint32_t* tile_m0, const uint32_t* perm, const uint16_t* wts,
                                            uint16_t* out, Qw4Nvfp4MmaParams p) {
    qw4_nvfp4_moe_mma_w4a8_impl<kGateUp, 32u>(asrc, w0, sb0, st0, w1, sb1, st1, offsets, n_tiles, tile_e, tile_m0,
                                              perm, wts, out, p);
}

template <bool kGateUp>
__launch_bounds__(256, 2)
__global__ void qw4_nvfp4_moe_mma_w4a8_bm64(const uint16_t* asrc, const uint8_t* w0, const uint8_t* sb0,
                                            const float* st0, const uint8_t* w1, const uint8_t* sb1, const float* st1,
                                            const uint32_t* offsets, const uint32_t* n_tiles, const uint32_t* tile_e,
                                            const uint32_t* tile_m0, const uint32_t* perm, const uint16_t* wts,
                                            uint16_t* out, Qw4Nvfp4MmaParams p) {
    qw4_nvfp4_moe_mma_w4a8_impl<kGateUp, 64u>(asrc, w0, sb0, st0, w1, sb1, st1, offsets, n_tiles, tile_e, tile_m0,
                                              perm, wts, out, p);
}

// ===============================================================================================================
// v0.17.0 MoE W4A8 BM = 64 prefill variants. Both are BITWISE identical to qw4_nvfp4_moe_mma_w4a8_bm64<kGateUp>:
// the same per-(row, 64-wide k-tile) A / B E4M3 quantisation (same ops, same shuffle partners), the same MMA operand
// bytes, the same per-element k accumulation order (k-tile 0, 1, ...; two k32 MMAs per tile) and the same epilogue.
//  (a) qw4_nvfp4_moe_mma_w4a8_ring_bm64<kGateUp> (rollback STATOR_NO_V17_MOE_RAW_RING=1): the 1-tile register
//      prefetch of the raw B operand (rw / rs held across the MMAs) becomes a 3-stage cp.async ring in SMEM holding
//      the raw NVFP4 nibbles (16 B per thread) + the 4 block-scale bytes of every B row (13.5 KiB); each k-tile is
//      converted from the ring. A keeps its register prefetch. Needs 4-byte aligned block scales (host-gated).
//      29.5 KiB static SMEM, 2 blocks / SM.
//  (b) qw4_nvfp4_moe_mma_w4a8_down_ares_bm64 (down, K == 512; rollback STATOR_NO_V17_MOE_DOWN_ARES=1): the quantised
//      A tile (64 rows x 512 E4M3 = 32 KiB, unpadded rows with a 16-byte-chunk XOR swizzle chunk ^ (row & 7): bank-
//      conflict-free fragment loads) + its 64 x 8 FP32 k-tile scales (2 KiB) stay resident in SMEM while one CTA
//      walks `n_group` consecutive BN = 128 N-blocks (partial tail groups / N-blocks handled). A is gathered and
//      quantised once per n_group N-blocks; the B register prefetch crosses N-block boundaries. 44.75 KiB static
//      SMEM (no opt-in), 2 blocks / SM.
// ===============================================================================================================
inline constexpr uint32_t kQw4RingStages = 3u;                   // raw B cp.async ring depth
inline constexpr uint32_t kQw4AresK      = 512u;                 // resident K (E4M3 bytes per A row)
inline constexpr uint32_t kQw4AresKT     = kQw4AresK / kQw4NvBK; // 8 k-tiles
inline constexpr uint32_t kQw4AresRowW   = kQw4AresK / 4u;       // 128 words per resident A row (no padding)
inline constexpr uint32_t kQw4AresNGroup = 4u;                   // default BN = 128 N-blocks per CTA

inline constexpr uint32_t kQw4RingSmemBytes =
    64u * kQw4W4a8RowW * 4u + 128u * kQw4W4a8RowW * 4u + 64u * 4u + 128u * 4u + 64u * 4u + // baseline BM = 64 tiles
    kQw4RingStages * 256u * 16u + kQw4RingStages * 128u * 4u;                            // raw nibbles + scales
inline constexpr uint32_t kQw4AresSmemBytes = 64u * kQw4AresRowW * 4u + kQw4AresKT * 64u * 4u +
                                              128u * kQw4W4a8RowW * 4u + 128u * 4u + 64u * 4u;
static_assert(kQw4RingSmemBytes <= 32768u, "ring kernel: <= 32 KiB static SMEM (2 blocks / SM)");
static_assert(kQw4AresSmemBytes <= 47104u, "A-resident kernel: <= 46 KiB static SMEM (no opt-in, 2 blocks / SM)");
static_assert(kQw4AresK % kQw4NvBK == 0u && kQw4AresKT == 8u, "A-resident K = 512 = 8 k-tiles");

// v0.24.0: the A-resident down kernels (W4A8 qw4_nvfp4_moe_mma_w4a8_down_ares_bm64<kAresK> and mxf4nvf4
// qw4_nvfp4_moe_mma_fp4_down_ares_bm64_v22<T, kAresK>) are templated on the resident K: 512 (TP = 1, Qwen4 d_ff) and
// 256 (TP = 2: each rank's routed d_ff). The K = 512 instantiations are the v0.17.0 / v0.22.0 kernels unchanged.
inline constexpr uint32_t kQw4AresKTp2 = 256u; // TP = 2 resident K (4 k-tiles)
template <uint32_t kAresK>
inline constexpr uint32_t kQw4AresSmemBytesK = 64u * (kAresK / 4u) * 4u + (kAresK / kQw4NvBK) * 64u * 4u +
                                               128u * kQw4W4a8RowW * 4u + 128u * 4u + 64u * 4u;
static_assert(kQw4AresSmemBytesK<kQw4AresK> == kQw4AresSmemBytes && kQw4AresSmemBytes == 45824u,
              "W4A8 A-resident K = 512: 45,824 B static SMEM (v0.17.0 layout)");
static_assert(kQw4AresSmemBytesK<kQw4AresKTp2> == 28416u && kQw4AresSmemBytesK<kQw4AresKTp2> + 1024u <= 49152u,
              "W4A8 A-resident K = 256: 28,416 B static SMEM (16 KiB resident E4M3 A + 1 KiB scales + B tile)");
static_assert(kQw4AresKTp2 % kQw4NvBK == 0u && kQw4AresKTp2 / kQw4NvBK == 4u, "A-resident K = 256 = 4 k-tiles");

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
// cp.async with zero fill: src_bytes = 0 reads nothing and writes zeros (out-of-range B rows -> exact zeros).
__device__ __forceinline__ void qw4nm_cp_async16(void* smem, const void* gmem, uint32_t src_bytes) {
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    const uint64_t g = static_cast<uint64_t>(__cvta_generic_to_global(gmem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(g), "r"(src_bytes) : "memory");
}

__device__ __forceinline__ void qw4nm_cp_async4(void* smem, const void* gmem, uint32_t src_bytes) {
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    const uint64_t g = static_cast<uint64_t>(__cvta_generic_to_global(gmem));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(s), "l"(g), "r"(src_bytes) : "memory");
}

__device__ __forceinline__ void qw4nm_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int kPending> __device__ __forceinline__ void qw4nm_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(kPending) : "memory");
}

// Section (1) of qw4_nvfp4_moe_mma_w4a8_impl<*, 64> (identical ops and order): 16 BF16 of one A row (4 consecutive
// lanes per row) -> 16 E4M3 bytes + the row's k-tile scale `sa`.
__device__ __forceinline__ uint4 qw4nm_w4a8_quant_a16(uint4 r0, uint4 r1, float& sa) {
    float xf[16];
    float am = 0.0f;
    qw4_unpack8(r0, &xf[0]);
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        am = qw4nm_w4a8_absmax(am, xf[j]);
    }
    qw4_unpack8(r1, &xf[8]);
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        am = qw4nm_w4a8_absmax(am, xf[8u + j]);
    }
    am                = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    am                = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
    const bool  fin   = (am <= 3.402823466e38f);
    const float inv_a = (fin && am > 0.0f) ? fminf(__fdiv_rn(448.0f, am), 1.0e38f) : 0.0f;
    sa                = qw4nm_mul_rn(am, 1.0f / 448.0f); // amax == 0 -> 0; non-finite -> +Inf (propagates)
    return make_uint4(qw4nm_e4m3x4(&xf[0], inv_a), qw4nm_e4m3x4(&xf[4], inv_a), qw4nm_e4m3x4(&xf[8], inv_a),
                      qw4nm_e4m3x4(&xf[12], inv_a));
}

// Section (2) of qw4_nvfp4_moe_mma_w4a8_impl (identical ops): one 32-element B half row (16 nibble bytes `rw`, block
// scales `rs` = 2 E4M3 bytes in bits 0..15) -> 32 E4M3 bytes at dst[0..7] + the row's k-tile scale (even half writes
// *sbt). The partner half row is lane ^ 1: all 32 lanes must call it.
__device__ __forceinline__ void qw4nm_w4a8_cvt_b(uint4 rw, uint32_t rs, uint32_t fast, uint32_t* dst, float* sbt,
                                                 uint32_t bhalf) {
    const float s_lo = qw4_e4m3_to_f32(rs & 0xFFu);
    const float s_hi = qw4_e4m3_to_f32((rs >> 8) & 0xFFu);
    float       smax = fmaxf(fabsf(s_lo), fabsf(s_hi));
    smax             = fmaxf(smax, __shfl_xor_sync(0xffffffffu, smax, 1));
    uint4 o0         = make_uint4(0u, 0u, 0u, 0u);
    uint4 o1         = make_uint4(0u, 0u, 0u, 0u);
    if (smax > 0.0f) {
        uint32_t l0, l1, h0, h1;
        if (fast != 0u) {
            const float scale64 = qw4nm_mul_rn(__frcp_rn(smax), 64.0f);
            qw4nm_w4a8_lut(qw4nm_mul_rn(s_lo, scale64), l0, l1);
            qw4nm_w4a8_lut(qw4nm_mul_rn(s_hi, scale64), h0, h1);
        } else {
            qw4nm_w4a8_lut(qw4nm_mul_rn(__fdiv_rn(s_lo, smax), 64.0f), l0, l1);
            qw4nm_w4a8_lut(qw4nm_mul_rn(__fdiv_rn(s_hi, smax), 64.0f), h0, h1);
        }
        const uint2 ex = qw4nm_w4a8_expand8(rw.x, l0, l1);
        const uint2 ey = qw4nm_w4a8_expand8(rw.y, l0, l1);
        const uint2 ez = qw4nm_w4a8_expand8(rw.z, h0, h1);
        const uint2 ew = qw4nm_w4a8_expand8(rw.w, h0, h1);
        o0             = make_uint4(ex.x, ex.y, ey.x, ey.y);
        o1             = make_uint4(ez.x, ez.y, ew.x, ew.y);
    }
    *reinterpret_cast<uint4*>(dst)      = o0;
    *reinterpret_cast<uint4*>(dst + 4u) = o1;
    if (bhalf == 0u) {
        *sbt = (smax > 0.0f) ? qw4nm_mul_rn(smax, 1.0f / 64.0f) : 0.0f;
    }
}

// Section (4) of qw4_nvfp4_moe_mma_w4a8_impl after the A fragment loads (identical): B fragments from the padded
// sb_q bands ([NB][BN * kQw4W4a8RowW] words), two k32 MMAs per (band, m16, n8), acc += tile * (sa[row] * sbt[col]).
template <uint32_t NB, uint32_t kMT, uint32_t kNT>
__device__ __forceinline__ void qw4nm_w4a8_mma_b(float (&acc)[NB][kMT][kNT][4], const uint32_t (&af)[kMT][2][4],
                                                 const float (&sa_r)[kMT][2], const uint32_t* sb_q,
                                                 const float* sb_tile, uint32_t wn, uint32_t gid, uint32_t tig) {
    constexpr uint32_t BN = kNT * 32u;
    constexpr uint32_t RW = kQw4W4a8RowW;
#pragma unroll
    for (uint32_t b = 0u; b < NB; ++b) {
#pragma unroll
        for (uint32_t nt_i = 0u; nt_i < kNT; ++nt_i) {
            const uint32_t        c   = wn * (kNT * 8u) + nt_i * 8u + gid;
            const uint32_t* const brw = sb_q + b * (BN * RW) + c * RW;
            uint32_t              bq[2][2];
#pragma unroll
            for (uint32_t ks = 0u; ks < 2u; ++ks) {
                bq[ks][0] = brw[ks * 8u + tig];
                bq[ks][1] = brw[ks * 8u + 4u + tig];
            }
            const float2 sbc = *reinterpret_cast<const float2*>(&sb_tile[b * BN + wn * (kNT * 8u) + nt_i * 8u + tig * 2u]);
#pragma unroll
            for (uint32_t mt = 0u; mt < kMT; ++mt) {
                float t4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                qw4nm_mma_e4m3_16832(t4, af[mt][0], bq[0][0], bq[0][1]);
                qw4nm_mma_e4m3_16832(t4, af[mt][1], bq[1][0], bq[1][1]);
                float* const a4 = acc[b][mt][nt_i];
                a4[0]           = fmaf(t4[0], qw4nm_mul_rn(sa_r[mt][0], sbc.x), a4[0]);
                a4[1]           = fmaf(t4[1], qw4nm_mul_rn(sa_r[mt][0], sbc.y), a4[1]);
                a4[2]           = fmaf(t4[2], qw4nm_mul_rn(sa_r[mt][1], sbc.x), a4[2]);
                a4[3]           = fmaf(t4[3], qw4nm_mul_rn(sa_r[mt][1], sbc.y), a4[3]);
            }
        }
    }
}

// Epilogue of qw4_nvfp4_moe_mma_w4a8_impl (identical) for the BN-wide N-block starting at n0.
template <bool kGateUp, uint32_t NB, uint32_t kMT, uint32_t kNT>
__device__ __forceinline__ void qw4nm_w4a8_epilogue(const float (&acc)[NB][kMT][kNT][4], const uint32_t* spair,
                                                    uint16_t* out, const uint16_t* wts, float sv0, float sv1,
                                                    uint32_t n0, uint32_t n_dim, uint32_t wm, uint32_t wn,
                                                    uint32_t gid, uint32_t tig) {
    const uint32_t n_base = n0 + wn * (kNT * 8u) + tig * 2u;
#pragma unroll
    for (uint32_t mt = 0u; mt < kMT; ++mt) {
#pragma unroll
        for (uint32_t hf = 0u; hf < 2u; ++hf) {
            const uint32_t lr   = wm * (kMT * 16u) + mt * 16u + gid + hf * 8u;
            const uint32_t pair = spair[lr];
            if (pair == kQw4NvNoPair) {
                continue;
            }
            uint16_t* const              out_row = out + uint64_t(pair) * n_dim + n_base;
            [[maybe_unused]] const float wk      = kGateUp ? 0.0f : qw4_bf2f(__ldg(&wts[pair]));
#pragma unroll
            for (uint32_t nt_i = 0u; nt_i < kNT; ++nt_i) {
                if (n_base + nt_i * 8u >= n_dim) {
                    continue; // n_dim % 8 == 0: an n8 subtile is either fully in range or fully out
                }
                uint32_t packed;
                if constexpr (kGateUp) {
                    uint32_t hb[2];
#pragma unroll
                    for (uint32_t j = 0u; j < 2u; ++j) {
                        const float g = qw4_rA(qw4nm_mul_rn(acc[0][mt][nt_i][hf * 2u + j], sv0));
                        const float u = qw4_rA(qw4nm_mul_rn(acc[NB - 1u][mt][nt_i][hf * 2u + j], sv1));
                        hb[j]         = qw4_f2bf(qw4nm_mul_rn(qw4_rA(qw4_silu(g)), u));
                    }
                    packed = hb[0] | (hb[1] << 16);
                } else {
                    uint32_t yb[2];
#pragma unroll
                    for (uint32_t j = 0u; j < 2u; ++j) {
                        const float d = qw4_rA(qw4nm_mul_rn(acc[0][mt][nt_i][hf * 2u + j], sv0));
                        yb[j]         = qw4_f2bf(qw4nm_mul_rn(d, wk));
                    }
                    packed = yb[0] | (yb[1] << 16);
                }
                *reinterpret_cast<uint32_t*>(out_row + nt_i * 8u) = packed;
            }
        }
    }
}

// Word index of logical 16-byte chunk `chunk` (0..kRowW / 4 - 1) of resident A row r (XOR-16B swizzle, unpadded rows
// of kRowW words: 128 at K = 512, 64 at K = 256). chunk ^ (r & 7) stays inside the row (>= 8 chunks per row), and the
// 8 rows gid = 0..7 (r & 7 == gid) x 4 words tig of a fragment load hit banks 4 (c ^ gid) + tig: 32 distinct banks
// for every row width that is a multiple of 32 words.
template <uint32_t kRowW = kQw4AresRowW>
__device__ __forceinline__ uint32_t qw4nm_ares_word(uint32_t r, uint32_t chunk) {
    static_assert(kRowW % 32u == 0u && kRowW / 4u >= 8u, "XOR-8 swizzle inside a bank-aligned row");
    return r * kRowW + ((chunk ^ (r & 7u)) << 2);
}
#endif

template <bool kGateUp>
__device__ __forceinline__ void qw4_nvfp4_moe_mma_w4a8_ring_impl(const uint16_t* asrc, const uint8_t* w0,
                                                                 const uint8_t* sb0, const float* st0,
                                                                 const uint8_t* w1, const uint8_t* sb1,
                                                                 const float* st1, const uint32_t* offsets,
                                                                 const uint32_t* n_tiles, const uint32_t* tile_e,
                                                                 const uint32_t* tile_m0, const uint32_t* perm,
                                                                 const uint16_t* wts, uint16_t* out,
                                                                 Qw4Nvfp4MmaParams p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    constexpr uint32_t BM      = 64u;
    constexpr uint32_t BN      = kQw4W4a8BN<kGateUp>;
    constexpr uint32_t NB      = kGateUp ? 2u : 1u;
    constexpr uint32_t kNT     = BN / 32u;
    constexpr uint32_t kMT     = BM / 32u;
    constexpr uint32_t RW      = kQw4W4a8RowW;
    constexpr uint32_t kS      = kQw4RingStages;
    static_assert(NB * BN == 128u, "B converter maps exactly one 32-element half row per thread (256 threads)");
    static_assert(kS >= 2u, "ring depth");

    const uint32_t tile = blockIdx.y;
    if (tile >= n_tiles[0]) {
        return; // block-uniform
    }

    __shared__ __align__(16) uint32_t sa_q[BM * RW];
    __shared__ __align__(16) uint32_t sb_q[NB * BN * RW];
    __shared__ float                  sa_tile[BM];
    __shared__ __align__(8) float     sb_tile[NB * BN];
    __shared__ uint32_t               spair[BM];
    __shared__ __align__(16) uint4    ring_w[kS][256];     // raw nibbles: one 16-byte half row per thread
    __shared__ __align__(16) uint32_t ring_s[kS][NB * BN]; // raw block scales: 4 bytes per B row

    const uint32_t e    = tile_e[tile];
    const uint32_t m0   = tile_m0[tile];
    const uint32_t g0   = offsets[e];
    const uint32_t cnt  = offsets[e + 1u] - g0;
    const uint32_t n0   = blockIdx.x * BN;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wm   = warp & 1u;
    const uint32_t wn   = warp >> 1;
    const uint32_t gid  = lane >> 2;
    const uint32_t tig  = lane & 3u;

    if (tid < BM) {
        spair[tid] = (m0 + tid < cnt) ? perm[g0 + m0 + tid] : kQw4NvNoPair;
    }
    __syncthreads();

    // A loader (== baseline BM = 64): 4 threads / row x 16 BF16 (2 uint4).
    const uint32_t  arow_l   = tid >> 2;
    const uint32_t  asub     = tid & 3u;
    const uint32_t  lp       = spair[arow_l];
    const bool      a_ok     = (lp != kQw4NvNoPair);
    const uint64_t  arow_idx = a_ok ? (kGateUp ? uint64_t(lp / p.top_k) : uint64_t(lp)) : 0ull;
    const uint16_t* arow     = asrc + arow_idx * p.a_stride + asub * 16u;

    // B loader (== baseline): 2 threads per 128 B-row half; row scales copied by the even half.
    const uint32_t       b_slot   = kGateUp ? (tid >> 7) : 0u;
    const uint32_t       b_tid    = kGateUp ? (tid & 127u) : tid;
    const uint32_t       brow_l   = b_tid >> 1;
    const uint32_t       bhalf_l  = b_tid & 1u;
    const uint32_t       b_col    = n0 + brow_l;
    const bool           b_in     = (b_col < p.n_dim);
    const uint64_t       brow_idx = b_in ? (uint64_t(e) * p.n_dim + b_col) : 0ull;
    const uint8_t* const wsrc     = (kGateUp && b_slot != 0u) ? w1 : w0;
    const uint8_t* const ssrc     = (kGateUp && b_slot != 0u) ? sb1 : sb0;
    const uint8_t* const brow     = wsrc + brow_idx * uint64_t(p.k_dim >> 1) + bhalf_l * 16u;
    const uint8_t* const bscl     = ssrc + brow_idx * uint64_t(p.k_dim >> 4); // 4-byte aligned (host-gated)
    const uint32_t       srow     = b_slot * BN + brow_l;
    const uint32_t       w_bytes  = b_in ? 16u : 0u;
    const uint32_t       s_bytes  = b_in ? 4u : 0u;

    float acc[NB][kMT][kNT][4];
#pragma unroll
    for (uint32_t b = 0u; b < NB; ++b) {
#pragma unroll
        for (uint32_t mt = 0u; mt < kMT; ++mt) {
#pragma unroll
            for (uint32_t nt_i = 0u; nt_i < kNT; ++nt_i) {
#pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    acc[b][mt][nt_i][i] = 0.0f;
                }
            }
        }
    }

    const uint32_t nk = p.k_dim / kQw4NvBK;

    // Ring prologue: k-tiles 0 .. kS - 2 (one commit group each, empty past nk so the group count stays uniform).
#pragma unroll
    for (uint32_t s = 0u; s + 1u < kS; ++s) {
        if (s < nk) {
            const uint32_t k0 = s * kQw4NvBK;
            qw4nm_cp_async16(&ring_w[s][tid], brow + (k0 >> 1), w_bytes);
            if (bhalf_l == 0u) {
                qw4nm_cp_async4(&ring_s[s][srow], bscl + (k0 >> 4), s_bytes);
            }
        }
        qw4nm_cp_async_commit();
    }

    // A register prefetch of k-tile 0 (== baseline).
    uint4 ra0 = a_ok ? __ldg(reinterpret_cast<const uint4*>(arow)) : make_uint4(0u, 0u, 0u, 0u);
    uint4 ra1 = a_ok ? __ldg(reinterpret_cast<const uint4*>(arow + 8u)) : make_uint4(0u, 0u, 0u, 0u);

    uint32_t rd = 0u;      // ring slot of k-tile kt
    uint32_t wr = kS - 1u; // ring slot of k-tile kt + kS - 1
    for (uint32_t kt = 0u; kt < nk; ++kt) {
        // This thread's copies of k-tile kt have landed; the barrier publishes every thread's copies (row scales are
        // copied by the even half), retires the previous MMAs' reads of sa_q / sb_q and frees ring slot `wr`
        // (converted in iteration kt - 1, before that iteration's second barrier).
        qw4nm_cp_async_wait<int(kS) - 2>();
        __syncthreads();
        if (kt + kS - 1u < nk) {
            const uint32_t k0 = (kt + kS - 1u) * kQw4NvBK;
            qw4nm_cp_async16(&ring_w[wr][tid], brow + (k0 >> 1), w_bytes);
            if (bhalf_l == 0u) {
                qw4nm_cp_async4(&ring_s[wr][srow], bscl + (k0 >> 4), s_bytes);
            }
        }
        qw4nm_cp_async_commit();

        // (1) A: BF16 -> E4M3 per (row, k-tile) (== baseline).
        {
            float       sa;
            const uint4 q = qw4nm_w4a8_quant_a16(ra0, ra1, sa);
            *reinterpret_cast<uint4*>(&sa_q[arow_l * RW + asub * 4u]) = q;
            if (asub == 0u) {
                sa_tile[arow_l] = sa;
            }
        }
        // (2) B: raw NVFP4 from the ring -> E4M3 (== baseline).
        {
            const uint4    rw = ring_w[rd][tid];
            const uint32_t rs = uint32_t(reinterpret_cast<const uint16_t*>(&ring_s[rd][srow])[bhalf_l]);
            qw4nm_w4a8_cvt_b(rw, rs, p.w4a8_fast, &sb_q[b_slot * (BN * RW) + brow_l * RW + bhalf_l * 8u],
                             &sb_tile[b_slot * BN + brow_l], bhalf_l);
        }
        __syncthreads();

        // (3) A register prefetch of the next k-tile (== baseline).
        if (kt + 1u < nk) {
            const uint32_t k1 = (kt + 1u) * kQw4NvBK;
            ra0               = a_ok ? __ldg(reinterpret_cast<const uint4*>(arow + k1)) : make_uint4(0u, 0u, 0u, 0u);
            ra1 = a_ok ? __ldg(reinterpret_cast<const uint4*>(arow + k1 + 8u)) : make_uint4(0u, 0u, 0u, 0u);
        }

        // (4) MMAs (== baseline).
        uint32_t af[kMT][2][4];
        float    sa_r[kMT][2];
#pragma unroll
        for (uint32_t mt = 0u; mt < kMT; ++mt) {
            const uint32_t r = wm * (kMT * 16u) + mt * 16u + gid;
#pragma unroll
            for (uint32_t ks = 0u; ks < 2u; ++ks) {
                const uint32_t kw = ks * 8u + tig;
                af[mt][ks][0]     = sa_q[r * RW + kw];
                af[mt][ks][1]     = sa_q[(r + 8u) * RW + kw];
                af[mt][ks][2]     = sa_q[r * RW + kw + 4u];
                af[mt][ks][3]     = sa_q[(r + 8u) * RW + kw + 4u];
            }
            sa_r[mt][0] = sa_tile[r];
            sa_r[mt][1] = sa_tile[r + 8u];
        }
        qw4nm_w4a8_mma_b<NB, kMT, kNT>(acc, af, sa_r, sb_q, sb_tile, wn, gid, tig);

        rd = (rd + 1u == kS) ? 0u : rd + 1u;
        wr = (wr + 1u == kS) ? 0u : wr + 1u;
    }
    qw4nm_cp_async_wait<0>(); // every remaining commit group is empty; nothing may be in flight at exit

    const float sv0 = __ldg(&st0[e]);
    const float sv1 = kGateUp ? __ldg(&st1[e]) : sv0; // st1 is never read by the down GEMM
    qw4nm_w4a8_epilogue<kGateUp, NB, kMT, kNT>(acc, spair, out, wts, sv0, sv1, n0, p.n_dim, wm, wn, gid, tig);
#elif defined(__CUDA_ARCH__)
    __trap(); // unreachable: the host dispatch is gated on device_supports_fp8_mma() (sm_89+)
#endif
}

template <bool kGateUp>
__launch_bounds__(256, 2)
__global__ void qw4_nvfp4_moe_mma_w4a8_ring_bm64(const uint16_t* asrc, const uint8_t* w0, const uint8_t* sb0,
                                                 const float* st0, const uint8_t* w1, const uint8_t* sb1,
                                                 const float* st1, const uint32_t* offsets, const uint32_t* n_tiles,
                                                 const uint32_t* tile_e, const uint32_t* tile_m0, const uint32_t* perm,
                                                 const uint16_t* wts, uint16_t* out, Qw4Nvfp4MmaParams p) {
    qw4_nvfp4_moe_mma_w4a8_ring_impl<kGateUp>(asrc, w0, sb0, st0, w1, sb1, st1, offsets, n_tiles, tile_e, tile_m0,
                                              perm, wts, out, p);
}

// Down projection only (out = y [P, n_dim], A = h [P, kAresK]); p.k_dim == kAresK (host-gated: 512 = TP = 1, v0.17.0;
// 256 = TP = 2, v0.24.0). Block x serves the N-blocks [x * n_group, min((x + 1) * n_group, ceil(n_dim / 128))).
// Every k-tile runs the identical per-(row, 64-k) quantisation / conversion / MMA / fmaf sequence of
// qw4_nvfp4_moe_mma_w4a8_bm64<down>, so both instantiations stay BITWISE == the baseline / raw-ring kernels.
template <uint32_t kAresK>
__launch_bounds__(256, 2)
__global__ void qw4_nvfp4_moe_mma_w4a8_down_ares_bm64(const uint16_t* asrc, const uint8_t* w0, const uint8_t* sb0,
                                                      const float* st0, const uint32_t* offsets,
                                                      const uint32_t* n_tiles, const uint32_t* tile_e,
                                                      const uint32_t* tile_m0, const uint32_t* perm,
                                                      const uint16_t* wts, uint16_t* out, Qw4Nvfp4MmaParams p,
                                                      uint32_t n_group) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    static_assert(kAresK == kQw4AresK || kAresK == kQw4AresKTp2, "resident K = 512 (TP = 1) | 256 (TP = 2)");
    constexpr uint32_t BM  = 64u;
    constexpr uint32_t BN  = kQw4W4a8BN<false>; // 128
    constexpr uint32_t kNT = BN / 32u;          // 4
    constexpr uint32_t kMT = BM / 32u;          // 2
    constexpr uint32_t RW  = kQw4W4a8RowW;
    constexpr uint32_t KT  = kAresK / kQw4NvBK; // 8 | 4 k-tiles
    constexpr uint32_t ARW = kAresK / 4u;       // 128 | 64 words per resident A row (no padding)
    static_assert(BN == 128u, "one 32-element B half row per thread (256 threads)");

    const uint32_t tile = blockIdx.y;
    if (tile >= n_tiles[0]) {
        return; // block-uniform
    }
    const uint32_t nblk = (p.n_dim + BN - 1u) / BN;
    const uint32_t nb0  = blockIdx.x * n_group;
    if (n_group == 0u || nb0 >= nblk) {
        return; // block-uniform (never launched by the host)
    }
    const uint32_t n_local = (nblk - nb0 < n_group) ? (nblk - nb0) : n_group;

    __shared__ __align__(16) uint32_t sa_res[BM * ARW]; // 32 | 16 KiB resident E4M3 A (swizzled)
    __shared__ __align__(16) float    sa_scl[KT * BM];  // [k-tile][row] A scales
    __shared__ __align__(16) uint32_t sb_q[BN * RW];
    __shared__ __align__(8) float     sb_tile[BN];
    __shared__ uint32_t               spair[BM];
    static_assert(sizeof(sa_res) + sizeof(sa_scl) + sizeof(sb_q) + sizeof(sb_tile) + sizeof(spair) ==
                      kQw4AresSmemBytesK<kAresK>,
                  "kQw4AresSmemBytesK == the declared static SMEM");

    const uint32_t e    = tile_e[tile];
    const uint32_t m0   = tile_m0[tile];
    const uint32_t g0   = offsets[e];
    const uint32_t cnt  = offsets[e + 1u] - g0;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wm   = warp & 1u;
    const uint32_t wn   = warp >> 1;
    const uint32_t gid  = lane >> 2;
    const uint32_t tig  = lane & 3u;

    if (tid < BM) {
        spair[tid] = (m0 + tid < cnt) ? perm[g0 + m0 + tid] : kQw4NvNoPair;
    }
    __syncthreads();

    // A loader (== baseline down BM = 64): row h[pair], 4 threads / row x 16 BF16 per k-tile.
    const uint32_t  arow_l = tid >> 2;
    const uint32_t  asub   = tid & 3u;
    const uint32_t  lp     = spair[arow_l];
    const bool      a_ok   = (lp != kQw4NvNoPair);
    const uint16_t* arow   = asrc + (a_ok ? uint64_t(lp) : 0ull) * p.a_stride + asub * 16u;

    // B loader (== baseline down): 128 rows x 2 halves; register prefetch of (N-block, k-tile).
    const uint32_t brow_l  = tid >> 1;
    const uint32_t bhalf_l = tid & 1u;
    auto           load_b  = [&](uint32_t nb, uint32_t kt, uint4& rw, uint32_t& rs) {
        const uint32_t col = nb * BN + brow_l;
        if (col < p.n_dim) {
            const uint64_t ridx = uint64_t(e) * p.n_dim + col;
            rw = __ldg(reinterpret_cast<const uint4*>(w0 + ridx * uint64_t(kAresK >> 1) + bhalf_l * 16u + kt * 32u));
            rs = uint32_t(
                __ldg(reinterpret_cast<const uint16_t*>(sb0 + ridx * uint64_t(kAresK >> 4) + bhalf_l * 2u + kt * 4u)));
        } else {
            rw = make_uint4(0u, 0u, 0u, 0u);
            rs = 0u;
        }
    };
    uint4    rw;
    uint32_t rs;
    load_b(nb0, 0u, rw, rs); // in flight during the A prologue

    // A prologue: gather + quantise all KT (8 | 4) k-tiles once per CTA (2-deep register prefetch, fully unrolled).
    {
        uint4 ra0 = a_ok ? __ldg(reinterpret_cast<const uint4*>(arow)) : make_uint4(0u, 0u, 0u, 0u);
        uint4 ra1 = a_ok ? __ldg(reinterpret_cast<const uint4*>(arow + 8u)) : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (uint32_t kt = 0u; kt < KT; ++kt) {
            uint4 nx0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 nx1 = make_uint4(0u, 0u, 0u, 0u);
            if (kt + 1u < KT && a_ok) {
                nx0 = __ldg(reinterpret_cast<const uint4*>(arow + (kt + 1u) * kQw4NvBK));
                nx1 = __ldg(reinterpret_cast<const uint4*>(arow + (kt + 1u) * kQw4NvBK + 8u));
            }
            float       sa;
            const uint4 q = qw4nm_w4a8_quant_a16(ra0, ra1, sa);
            *reinterpret_cast<uint4*>(&sa_res[qw4nm_ares_word<ARW>(arow_l, kt * 4u + asub)]) = q;
            if (asub == 0u) {
                sa_scl[kt * BM + arow_l] = sa;
            }
            ra0 = nx0;
            ra1 = nx1;
        }
    }
    // (sa_res / sa_scl are published by the first barrier of the N-block loop below.)

    const float sv0 = __ldg(&st0[e]);
#pragma unroll 1
    for (uint32_t j = 0u; j < n_local; ++j) {
        const uint32_t nb = nb0 + j;
        float          acc[1][kMT][kNT][4];
#pragma unroll
        for (uint32_t mt = 0u; mt < kMT; ++mt) {
#pragma unroll
            for (uint32_t nt_i = 0u; nt_i < kNT; ++nt_i) {
#pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    acc[0][mt][nt_i][i] = 0.0f;
                }
            }
        }
#pragma unroll 1
        for (uint32_t kt = 0u; kt < KT; ++kt) {
            // (2) B: NVFP4 -> E4M3 (== baseline).
            qw4nm_w4a8_cvt_b(rw, rs, p.w4a8_fast, &sb_q[brow_l * RW + bhalf_l * 8u], &sb_tile[brow_l], bhalf_l);
            __syncthreads();

            // (3) B prefetch of the next k-tile, crossing into the next N-block of this CTA's group.
            if (kt + 1u < KT) {
                load_b(nb, kt + 1u, rw, rs);
            } else if (j + 1u < n_local) {
                load_b(nb + 1u, 0u, rw, rs);
            }

            // (4) MMAs: A fragments from the resident swizzled tile (same bytes as baseline sa_q).
            uint32_t af[kMT][2][4];
            float    sa_r[kMT][2];
#pragma unroll
            for (uint32_t mt = 0u; mt < kMT; ++mt) {
                const uint32_t r = wm * (kMT * 16u) + mt * 16u + gid;
#pragma unroll
                for (uint32_t ks = 0u; ks < 2u; ++ks) {
                    const uint32_t c = kt * 4u + ks * 2u; // logical 16-byte chunk of k = kt * 64 + ks * 32
                    af[mt][ks][0]    = sa_res[qw4nm_ares_word<ARW>(r, c) + tig];
                    af[mt][ks][1]    = sa_res[qw4nm_ares_word<ARW>(r + 8u, c) + tig];
                    af[mt][ks][2]    = sa_res[qw4nm_ares_word<ARW>(r, c + 1u) + tig];
                    af[mt][ks][3]    = sa_res[qw4nm_ares_word<ARW>(r + 8u, c + 1u) + tig];
                }
                sa_r[mt][0] = sa_scl[kt * BM + r];
                sa_r[mt][1] = sa_scl[kt * BM + r + 8u];
            }
            qw4nm_w4a8_mma_b<1u, kMT, kNT>(acc, af, sa_r, sb_q, sb_tile, wn, gid, tig);
            if (kt + 1u < KT || j + 1u < n_local) {
                __syncthreads(); // sb_q / sb_tile are overwritten by the next conversion (block-uniform condition)
            }
        }
        qw4nm_w4a8_epilogue<false, 1u, kMT, kNT>(acc, spair, out, wts, sv0, sv0, nb * BN, p.n_dim, wm, wn, gid, tig);
    }
#elif defined(__CUDA_ARCH__)
    __trap(); // unreachable: the host dispatch is gated on device_supports_fp8_mma() (sm_89+)
#endif
}

// ===============================================================================================================
// v0.20.0 MoE W4A8 V2 (rollback STATOR_NO_V20_MOE_W4A8_V2=1 -> v0.17.0 ring_bm64 + down_ares_bm64 with n_group 4).
//   (1) qw4_nvfp4_w4a8_quant_rows: x [rows, K] BF16 -> E4M3 [rows, K] + FP32 k-tile scales [rows, K / 64], ONCE per
//       token row (the host stages it in y). It runs qw4nm_w4a8_quant_a16 on the same 16 BF16 per thread with the
//       same 4-lane shuffle partners as every BM = 64 W4A8 kernel, so it produces the SAME E4M3 bytes / scales that
//       ring_bm64<gate_up> recomputes online top_k x ceil(I / 64) times per token row (A quantisation is ~3x the
//       per-element cost of the B conversion).
//   (2) qw4_nvfp4_moe_mma_w4a8_ring_bm64_v2 (gate_up): the ring_bm64 geometry (BM = 64, 2 (M) x 4 (N) warps, BN = 64
//       gate + 64 up, 32 FP32 accumulators / thread, the same 64-row tile list) with no A quantisation: the E4M3 A
//       tile (64 x 64 B, 16-byte chunks XOR-swizzled by (row >> 1) & 3: conflict-free fragment loads) + its scales
//       are cp.async'd from the staged x (half the bytes of BF16 A). Pipeline, ONE barrier per k-tile (ring_bm64: 2):
//         A: 2 slots, issued 1 k-tile ahead (== ring_bm64's register prefetch; staged x is L2-hot: read top_k x 8 times)
//         raw B: 3-slot ring, issued 3 k-tiles ahead and converted 1 ahead (2 k-tiles of latency, == ring_bm64)
//         converted B: 2 buffers (B(kt + 1) is converted while the MMAs consume B(kt)).
//       Iteration kt: wait_group<1> + barrier -> cp.async A(kt + 1) -> sa[(kt + 1) & 1], commit -> cp.async raw
//       B(kt + 3) -> ring[kt % 3], commit -> convert B(kt + 1): ring[(kt + 1) % 3] -> sb[(kt + 1) & 1] -> MMAs on
//       sa[kt & 1] x sb[kt & 1]. wait_group<1> at kt + 1 leaves only raw B(kt + 3) in flight. Every buffer written
//       after barrier kt was last read before it (MMAs of kt - 1: sa / sb[(kt + 1) & 1]; conversion of B(kt) in
//       iteration kt - 1: ring[kt % 3]) and nothing reads it again before barrier kt + 1.
//   BITWISE == ring_bm64<gate_up> per element: identical A bytes / scales, identical B conversion (qw4nm_w4a8_cvt_b,
//   same thread mapping), the same m16n8k32 operands at the same fragment positions, the same k order / per-tile fmaf
//   (qw4nm_w4a8_mma_b) and the same epilogue (qw4nm_w4a8_epilogue). Warps whose 32 rows all lie past the tile's rows
//   skip their MMAs (their rows are never stored). 44,288 B static SMEM -> 2 blocks / SM.
//   (3) down: qw4_nvfp4_moe_mma_w4a8_down_ares_bm64 with n_group 8 (h gathered + quantised once per 8 BN = 128
//       N-blocks instead of 4; N-blocks write disjoint columns, so outputs are BITWISE identical).
// ===============================================================================================================
inline constexpr uint32_t kQw4AresNGroupV2 = 8u; // down_ares N-blocks per CTA under V2
inline constexpr uint32_t kQw4V2RingB      = 3u; // raw B ring slots
inline constexpr uint32_t kQw4V2SmemBytes =
    64u * 4u +                               // spair
    2u * 64u * 64u + 2u * 64u * 4u +         // sa (E4M3 A, swizzled 64 B rows) + sa_s (A scales), 2 slots
    kQw4V2RingB * 256u * 16u +               // ring_w: raw nibbles, one 16-byte half row per thread
    kQw4V2RingB * 128u * 4u +                // ring_s: raw block scales, 4 bytes per B row
    2u * 128u * kQw4W4a8RowW * 4u +          // sb: E4M3 B (80 B rows), 2 buffers
    2u * 128u * 4u;                          // sb_t: B k-tile scales, 2 buffers
static_assert(kQw4V2SmemBytes == 44288u, "W4A8 V2 static SMEM layout");
static_assert(kQw4V2SmemBytes + 1024u <= 49152u, "W4A8 V2: <= 48 KiB static SMEM incl. the 1 KiB per-CTA reserve");

// 64 token rows x one 64-wide k-tile per 256-thread block, thread (row = tid / 4, asub = tid % 4) (== the BM = 64 A
// mapping). Rows past `rows` load zeros and store nothing (every lane takes part in the shuffles).
__launch_bounds__(256)
__global__ void qw4_nvfp4_w4a8_quant_rows(const uint16_t* x, uint32_t rows, uint32_t k_dim, uint8_t* xq, float* xs) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const uint32_t  row  = blockIdx.x * 64u + (threadIdx.x >> 2);
    const uint32_t  asub = threadIdx.x & 3u;
    const uint32_t  kt   = blockIdx.y;
    const bool      ok   = row < rows;
    const uint16_t* src  = x + uint64_t(ok ? row : 0u) * k_dim + kt * kQw4NvBK + asub * 16u;
    const uint4     r0   = ok ? __ldg(reinterpret_cast<const uint4*>(src)) : make_uint4(0u, 0u, 0u, 0u);
    const uint4     r1   = ok ? __ldg(reinterpret_cast<const uint4*>(src + 8u)) : make_uint4(0u, 0u, 0u, 0u);
    float           sa;
    const uint4     q = qw4nm_w4a8_quant_a16(r0, r1, sa);
    if (ok) {
        *reinterpret_cast<uint4*>(xq + uint64_t(row) * k_dim + kt * kQw4NvBK + asub * 16u) = q;
        if (asub == 0u) {
            xs[uint64_t(row) * (k_dim / kQw4NvBK) + kt] = sa;
        }
    }
#elif defined(__CUDA_ARCH__)
    __trap(); // unreachable: the host dispatch is gated on device_supports_fp8_mma() (sm_89+)
#endif
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
// Word index of 16-byte chunk c (0..3) of E4M3 A row r in a V2 A slot (64 B rows, chunk ^ ((r >> 1) & 3)): the 8 rows
// gid = 0..7 of an m16 fragment load (base row % 8 == 0) x 4 words tig hit 32 distinct banks.
__device__ __forceinline__ uint32_t qw4nm_v2_a_word(uint32_t r, uint32_t c) {
    return r * 16u + ((c ^ ((r >> 1) & 3u)) << 2);
}
#endif

// gate_up only: out = h [P, n_dim]; A = the staged E4M3 x (xq [rows, k_dim], xs [rows, k_dim / 64]), row pair / top_k.
// Tile list: the tile_m = 64 scan (== ring_bm64). Needs 4-byte aligned block scales (host-gated).
__launch_bounds__(256, 2)
__global__ void qw4_nvfp4_moe_mma_w4a8_ring_bm64_v2(const uint8_t* xq, const float* xs, const uint8_t* w0,
                                                    const uint8_t* sb0, const float* st0, const uint8_t* w1,
                                                    const uint8_t* sb1, const float* st1, const uint32_t* offsets,
                                                    const uint32_t* n_tiles, const uint32_t* tile_e,
                                                    const uint32_t* tile_m0, const uint32_t* perm, uint16_t* out,
                                                    Qw4Nvfp4MmaParams p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    constexpr uint32_t BM  = 64u;
    constexpr uint32_t BN  = kQw4W4a8BN<true>; // 64 per band
    constexpr uint32_t NB  = 2u;               // gate, up
    constexpr uint32_t kMT = BM / 32u;         // 2
    constexpr uint32_t kNT = BN / 32u;         // 2
    constexpr uint32_t RW  = kQw4W4a8RowW;
    constexpr uint32_t kRB = kQw4V2RingB;
    static_assert(NB * BN == 128u, "B converter maps exactly one 32-element half row per thread (256 threads)");
    static_assert(NB * kMT * kNT * 4u == 32u, "32 FP32 accumulators per thread (== ring_bm64)");
    static_assert(kRB == 3u, "slot arithmetic below: raw B issued 3 k-tiles ahead into ring[kt % 3]");

    const uint32_t tile = blockIdx.y;
    if (tile >= n_tiles[0]) {
        return; // block-uniform
    }

    __shared__ uint32_t               spair[BM];
    __shared__ __align__(16) uint32_t sa[2][BM * 16u];       // E4M3 A, 64 B rows (swizzled chunks)
    __shared__ __align__(16) float    sa_s[2][BM];           // A k-tile scales
    __shared__ __align__(16) uint4    ring_w[kRB][256];      // raw nibbles: one 16-byte half row per thread
    __shared__ __align__(16) uint32_t ring_s[kRB][NB * BN];  // raw block scales: 4 bytes per B row
    __shared__ __align__(16) uint32_t sb[2][NB * BN * RW];   // E4M3 B ([band][64 rows] of 80 B)
    __shared__ __align__(8) float     sb_t[2][NB * BN];      // B k-tile scales
    static_assert(sizeof(spair) + sizeof(sa) + sizeof(sa_s) + sizeof(ring_w) + sizeof(ring_s) + sizeof(sb) +
                          sizeof(sb_t) ==
                      kQw4V2SmemBytes,
                  "kQw4V2SmemBytes == the declared static SMEM");

    const uint32_t e     = tile_e[tile];
    const uint32_t m0    = tile_m0[tile]; // multiple of 64, < cnt (scan)
    const uint32_t g0    = offsets[e];
    const uint32_t cnt   = offsets[e + 1u] - g0;
    const uint32_t n0    = blockIdx.x * BN;
    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t wm    = warp & 1u;
    const uint32_t wn    = warp >> 1;
    const uint32_t gid   = lane >> 2;
    const uint32_t tig   = lane & 3u;
    const bool     w_act = (m0 + wm * 32u) < cnt; // warp-uniform: the warp's 32 rows hold >= 1 tile row

    if (tid < BM) {
        spair[tid] = (m0 + tid < cnt) ? perm[g0 + m0 + tid] : kQw4NvNoPair;
    }
    __syncthreads();

    // A copies: thread -> row tid / 4, 16-byte chunk tid % 4; scale of row tid (tid < 64). Padding rows copy 0 bytes
    // (zero fill == the baseline's zero A; never stored by the epilogue).
    const uint32_t       ar       = tid >> 2;
    const uint32_t       ach      = tid & 3u;
    const uint32_t       lpa      = spair[ar];
    const uint8_t* const a_src    = xq + uint64_t(lpa != kQw4NvNoPair ? lpa / p.top_k : 0u) * p.k_dim + ach * 16u;
    const uint32_t       a_bytes  = (lpa != kQw4NvNoPair) ? 16u : 0u;
    const uint32_t       a_dst    = qw4nm_v2_a_word(ar, ach);
    const uint32_t       lps      = spair[tid & (BM - 1u)];
    const float* const   s_src    = xs + uint64_t(lps != kQw4NvNoPair ? lps / p.top_k : 0u) * (p.k_dim / kQw4NvBK);
    const uint32_t       as_bytes = (lps != kQw4NvNoPair) ? 4u : 0u;

    // B loader / converter (== ring_bm64): gate rows for tid < 128, up rows for tid >= 128, 2 threads per 128-byte B
    // row half (partner = lane ^ 1); the row's 4 scale bytes copied by the even half.
    const uint32_t       b_slot   = tid >> 7;
    const uint32_t       b_tid    = tid & 127u;
    const uint32_t       brow_l   = b_tid >> 1;
    const uint32_t       bhalf_l  = b_tid & 1u;
    const uint32_t       b_col    = n0 + brow_l;
    const bool           b_in     = (b_col < p.n_dim);
    const uint64_t       brow_idx = b_in ? (uint64_t(e) * p.n_dim + b_col) : 0ull;
    const uint8_t* const brow     = (b_slot != 0u ? w1 : w0) + brow_idx * uint64_t(p.k_dim >> 1) + bhalf_l * 16u;
    const uint8_t* const bscl     = (b_slot != 0u ? sb1 : sb0) + brow_idx * uint64_t(p.k_dim >> 4); // 4-B aligned
    const uint32_t       srow     = b_slot * BN + brow_l;
    const uint32_t       w_bytes  = b_in ? 16u : 0u;
    const uint32_t       s_bytes  = b_in ? 4u : 0u;

    auto issue_a = [&](uint32_t kt, uint32_t buf) {
        qw4nm_cp_async16(&sa[buf][a_dst], a_src + kt * kQw4NvBK, a_bytes);
        if (tid < BM) {
            qw4nm_cp_async4(&sa_s[buf][tid], s_src + kt, as_bytes);
        }
    };
    auto issue_b = [&](uint32_t kt, uint32_t slot) {
        const uint32_t k0 = kt * kQw4NvBK;
        qw4nm_cp_async16(&ring_w[slot][tid], brow + (k0 >> 1), w_bytes);
        if (bhalf_l == 0u) {
            qw4nm_cp_async4(&ring_s[slot][srow], bscl + (k0 >> 4), s_bytes);
        }
    };
    auto convert_b = [&](uint32_t slot, uint32_t buf) {
        const uint4    rw = ring_w[slot][tid];
        const uint32_t rs = uint32_t(reinterpret_cast<const uint16_t*>(&ring_s[slot][srow])[bhalf_l]);
        qw4nm_w4a8_cvt_b(rw, rs, p.w4a8_fast, &sb[buf][srow * RW + bhalf_l * 8u], &sb_t[buf][srow], bhalf_l);
    };

    float acc[NB][kMT][kNT][4];
#pragma unroll
    for (uint32_t b = 0u; b < NB; ++b) {
#pragma unroll
        for (uint32_t mt = 0u; mt < kMT; ++mt) {
#pragma unroll
            for (uint32_t nt_i = 0u; nt_i < kNT; ++nt_i) {
#pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    acc[b][mt][nt_i][i] = 0.0f;
                }
            }
        }
    }

    // Prologue: group {A(0), raw B(0), raw B(1)}, group {raw B(2)}; wait for the first, convert B(0) into sb[0].
    // Copies past nk are skipped, commits never are (uniform group counting).
    const uint32_t nk = p.k_dim / kQw4NvBK;
    issue_a(0u, 0u);
    issue_b(0u, 0u);
    if (nk > 1u) {
        issue_b(1u, 1u);
    }
    qw4nm_cp_async_commit();
    if (nk > 2u) {
        issue_b(2u, 2u);
    }
    qw4nm_cp_async_commit();
    qw4nm_cp_async_wait<1>();
    __syncthreads();
    convert_b(0u, 0u);

    uint32_t rb_cvt = 1u; // ring slot of raw B(kt + 1) == (kt + 1) % 3
    uint32_t rb_iss = 0u; // ring slot of raw B(kt + 3) == kt % 3
#pragma unroll 1
    for (uint32_t kt = 0u; kt < nk; ++kt) {
        const uint32_t cur = kt & 1u;
        const uint32_t nxt = cur ^ 1u;
        // Groups in flight here: ..., {A(kt)} (or the prologue's first), {raw B(kt + 2)}; wait_group<1> completes all
        // but the newest: this thread's A(kt) and raw B(kt + 1) have landed. The barrier publishes them and sb[cur]
        // (converted in iteration kt - 1 / the prologue) and retires the MMAs of kt - 1 and the conversion of B(kt).
        qw4nm_cp_async_wait<1>();
        __syncthreads();
        if (kt + 1u < nk) {
            issue_a(kt + 1u, nxt); // sa[nxt]: last read by the MMAs of kt - 1
        }
        qw4nm_cp_async_commit();
        if (kt + 3u < nk) {
            issue_b(kt + 3u, rb_iss); // ring[kt % 3]: last read by the conversion of B(kt) (iteration kt - 1)
        }
        qw4nm_cp_async_commit();
        if (kt + 1u < nk) {
            convert_b(rb_cvt, nxt); // sb[nxt]: last read by the MMAs of kt - 1
        }
        if (w_act) {
            uint32_t af[kMT][2][4];
            float    sa_r[kMT][2];
#pragma unroll
            for (uint32_t mt = 0u; mt < kMT; ++mt) {
                const uint32_t r = wm * (kMT * 16u) + mt * 16u + gid;
#pragma unroll
                for (uint32_t ks = 0u; ks < 2u; ++ks) {
                    // == baseline sa_q words ks * 8 + tig (+ 4): 16-byte chunks 2 ks (+ 1), word tig.
                    af[mt][ks][0] = sa[cur][qw4nm_v2_a_word(r, 2u * ks) + tig];
                    af[mt][ks][1] = sa[cur][qw4nm_v2_a_word(r + 8u, 2u * ks) + tig];
                    af[mt][ks][2] = sa[cur][qw4nm_v2_a_word(r, 2u * ks + 1u) + tig];
                    af[mt][ks][3] = sa[cur][qw4nm_v2_a_word(r + 8u, 2u * ks + 1u) + tig];
                }
                sa_r[mt][0] = sa_s[cur][r];
                sa_r[mt][1] = sa_s[cur][r + 8u];
            }
            qw4nm_w4a8_mma_b<NB, kMT, kNT>(acc, af, sa_r, sb[cur], sb_t[cur], wn, gid, tig);
        }
        rb_cvt = (rb_cvt + 1u == kRB) ? 0u : rb_cvt + 1u;
        rb_iss = (rb_iss + 1u == kRB) ? 0u : rb_iss + 1u;
    }
    qw4nm_cp_async_wait<0>(); // every remaining commit group is empty; nothing may be in flight at exit

    const float sv0 = __ldg(&st0[e]);
    const float sv1 = __ldg(&st1[e]);
    qw4nm_w4a8_epilogue<true, NB, kMT, kNT>(acc, spair, out, nullptr, sv0, sv1, n0, p.n_dim, wm, wn, gid, tig);
#elif defined(__CUDA_ARCH__)
    __trap(); // unreachable: the host dispatch is gated on device_supports_fp8_mma() (sm_89+)
#endif
}

// ===============================================================================================================
// v0.22.0 native sm_121a mxf4nvf4 MoE (rollback STATOR_NO_V22_MXF4_MOE=1 -> the W4A8 path).
//   (A) qw4_nvfp4_mxf4_quant_rows_v22<T>: one warp per row. Row scale s_row = 2^ceil(log2(rmax / 1024)) (power of 2:
//       exact rcp; qNaN for a non-finite row, whose elements are then quantised as 0; 0 for an all-zero row). Each lane
//       owns one 16-element block per pass (lanes 4j..4j+3 = the 4 blocks of k-tile j); for t = 0..T-1 the block's
//       residual r (r_0 = x / s_row) is coded as s_t = ue4m3_ceil(max|r_t| / 6) (normal UE4M3, >= 2^-6) and
//       q_t = cvt.rn.satfinite.e2m1(r_t / s_t) (|r_t| / s_t <= 6: the whole E2M1 range, no clipping), r_{t+1} =
//       r_t - q_t s_t (exact FMA). x / s_row ~= sum_t s_t q_t. K <= 512: single pass with the block held in registers
//       (required for the in-place h record: every lane reads row p before __syncwarp, then writes inside row p's own
//       2 K bytes); K > 512: max pass + re-read pass (out of place only).
//   (B) MMA: acc[row, n] = sum_{k-tiles, t} mxf4nvf4(q_t, s_t ; raw W nibbles, raw W block scales): ONE FP32 product
//       acc * (s_row * s_tensor[e]) in the epilogue (same epilogue roundings as the W4A16 / v0.7 FP4 kernels). The
//       raw weight rows (32 B / k-tile) and their 4 block-scale bytes ARE the m16n8k64 B operand: cp.async'd unchanged
//       (the hardware decodes the -0 nibble 0x8 as 0, P9d).
//   SMEM operand rows (32 B = 8 words / k-tile) swizzle their two 16-byte halves by bit 2 of the row
//   (qw4nm_mxf4_q_word): the 8 rows gid x 4 words tig of an m16 / n8 fragment load hit 32 distinct banks, no padding.
//   The resident down A tile (64 rows x 8 k-tiles = 16 chunks of 16 B per row) swizzles chunk ^ (row & 7).
//   ring_bm64_v22<gate_up | down, T>: BM = 64, 2 (M) x 4 (N) warps, BN = 64 per band (gate_up: gate + up) or 128
//     (down), 32 FP32 accumulators / thread, 3-slot cp.async ring of A (T terms) + raw B, ONE barrier per k-tile:
//     iteration kt: wait_group<1> (groups 0..kt landed) + barrier (publishes slot kt % 3, retires the MMAs of kt - 1 on
//     slot (kt + 2) % 3) -> cp.async k-tile kt + 2 into slot (kt + 2) % 3 -> commit (always, possibly empty) -> MMAs on
//     slot kt % 3. Static SMEM 21,248 / 28,160 / 35,072 B for T = 1 / 2 / 3.
//   down_ares_bm64_v22<T in {1, 2}> (K == 512): the CTA's 64 x 512 A tile (T terms) cp.async'd ONCE into resident
//     SMEM, then n_group (8) BN = 128 N-blocks x 8 k-tiles = one continuous step sequence over a kS-slot raw B ring
//     (kS = 3 for T = 1, 2 for T = 2), one barrier per step (same slot argument as above with kS - 1 steps in flight),
//     epilogue at every 8th step. Static SMEM 32,768 / 46,592 B.
// ===============================================================================================================

// Pre-quantised A rows (see nvfp4_moe_v22_mxf4_scratch_bytes): row r's packed E2M1 at q + r * q_stride, its UE4M3
// scale words at s + r * s_stride, its FP32 row scale at r + r * r_stride (planar or in place: only the bases /
// strides differ).
struct Qw4Mxf4Rows {
    uint8_t* q;
    uint8_t* s;
    uint8_t* r;
    uint32_t q_stride;
    uint32_t s_stride;
    uint32_t r_stride;
};

inline constexpr uint32_t kQw4V22RingS  = 3u; // ring_bm64_v22 slots (A + B)
inline constexpr uint32_t kQw4V22NGroup = 8u; // down_ares_bm64_v22 BN = 128 N-blocks per CTA
// Raw B ring slots of down_ares_bm64_v22<T, K>: 3, except T = 2 at K = 512 (2: the 48 KiB static SMEM budget). At the
// v0.24.0 TP = 2 K = 256 the resident A halves, so T = 2 also gets the 3-slot ring (2 raw B steps in flight).
template <uint32_t kTerms, uint32_t kAresK = kQw4AresK>
inline constexpr uint32_t kQw4V22AresS = (kTerms == 1u || kAresK == kQw4AresKTp2) ? 3u : 2u;
template <uint32_t kTerms>
inline constexpr uint32_t kQw4V22RingSmem = 64u * 4u + 64u * 4u +                            // spair, s_row
                                            kQw4V22RingS * kTerms * 64u * 32u +             // sa_q (T terms)
                                            kQw4V22RingS * kTerms * 64u * 4u +              // sa_s
                                            kQw4V22RingS * 128u * 32u + kQw4V22RingS * 128u * 4u; // sb_q, sb_s
template <uint32_t kTerms, uint32_t kAresK = kQw4AresK>
inline constexpr uint32_t kQw4V22AresSmem = 64u * 4u + 64u * 4u +                                    // spair, s_row
                                            kTerms * 64u * kAresK / 2u +                            // resident E2M1 A
                                            kTerms * (kAresK / 64u) * 64u * 4u +                    // resident A scales
                                            kQw4V22AresS<kTerms, kAresK> * (128u * 32u + 128u * 4u); // raw B ring
static_assert(kQw4V22RingSmem<1> == 21248u && kQw4V22RingSmem<2> == 28160u && kQw4V22RingSmem<3> == 35072u,
              "ring_bm64_v22 static SMEM layout");
static_assert(kQw4V22AresSmem<1> == 32768u && kQw4V22AresSmem<2> == 46592u, "down_ares_bm64_v22 static SMEM layout");
static_assert(kQw4V22RingSmem<3> + 1024u <= 49152u && kQw4V22AresSmem<2> + 1024u <= 49152u,
              "every V22 kernel: <= 48 KiB static SMEM incl. the 1 KiB per-CTA reserve (no opt-in, 2 blocks / SM)");
static_assert(kQw4AresK == 512u && kQw4AresKT == 8u, "down_ares_bm64_v22: resident K = 512 = 8 k-tiles");
// v0.24.0 TP = 2 (K = 256, 4 k-tiles, 3-slot raw B ring for T = 1 and 2): 23,552 / 32,768 B. SMEM no longer limits
// residency to 2 CTAs / SM (3 x (32,768 + 1,024) = 101,376 B <= the 100 KiB sm_120 / sm_121 SM carve-out); the
// __launch_bounds__(256, 2) register budget (<= 128 regs) does, exactly as at K = 512.
static_assert(kQw4V22AresSmem<1, kQw4AresKTp2> == 23552u && kQw4V22AresSmem<2, kQw4AresKTp2> == 32768u,
              "down_ares_bm64_v22<T, 256> static SMEM layout");
static_assert(kQw4V22AresS<1, kQw4AresKTp2> == 3u && kQw4V22AresS<2, kQw4AresKTp2> == 3u &&
                  kQw4V22AresS<1> == 3u && kQw4V22AresS<2> == 2u,
              "raw B ring slots: K = 256 -> 3 for T <= 2; K = 512 -> 3 / 2 (v0.22.0)");
static_assert(3u * (kQw4V22AresSmem<2, kQw4AresKTp2> + 1024u) <= 102400u,
              "down_ares_bm64_v22<2, 256>: 3 CTAs / SM fit the SMEM carve-out");

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
// Word of 16-byte half `half` (0: k 0..31, 1: k 32..63) of 32-byte E2M1 row r in a one-k-tile operand (8 words / row).
__device__ __forceinline__ uint32_t qw4nm_mxf4_q_word(uint32_t r, uint32_t half) {
    return r * 8u + ((half ^ ((r >> 2) & 1u)) << 2);
}

// Word of 16-byte chunk c (= 2 kt + half, 0..kRowW / 4 - 1) of row r in the resident down A tile (kRowW words / row:
// 64 at K = 512, 32 at K = 256). The 8 rows gid (r & 7 == gid) x 4 words tig of a fragment load hit banks
// 4 (c ^ gid) + tig mod 32: conflict-free for both row widths.
template <uint32_t kRowW = 64u>
__device__ __forceinline__ uint32_t qw4nm_mxf4_ares_word(uint32_t r, uint32_t c) {
    static_assert(kRowW % 32u == 0u && kRowW / 4u >= 8u, "XOR-8 swizzle inside a bank-aligned row");
    return r * kRowW + ((c ^ (r & 7u)) << 2);
}

// T residual E2M1 terms of one 16-element block xs[0..15] (finite, already divided by s_row; consumed): q[t][0 | 1] =
// elements 0..7 | 8..15, sc[t] = UE4M3 code (0 for an all-zero residual). No shuffles inside.
template <uint32_t kTerms>
__device__ __forceinline__ void qw4nm_v22_quant_block(float (&xs)[16], uint32_t (&q)[kTerms][2],
                                                      uint32_t (&sc)[kTerms]) {
#pragma unroll
    for (uint32_t t = 0u; t < kTerms; ++t) {
        float am = 0.0f;
#pragma unroll
        for (uint32_t j = 0u; j < 16u; ++j) {
            am = fmaxf(am, fabsf(xs[j]));
        }
        const uint32_t c      = qw4nm_ue4m3_ceil(am * (1.0f / 6.0f));
        const float    s_blk  = qw4nm_ue4m3_to_f32(c);
        const float    inv_sb = (s_blk > 0.0f) ? __frcp_rn(s_blk) : 0.0f;
        const bool     do_res = (t + 1u < kTerms);
        q[t][0]               = qw4nm_quant8_e2m1(&xs[0], inv_sb, s_blk, do_res);
        q[t][1]               = qw4nm_quant8_e2m1(&xs[8], inv_sb, s_blk, do_res);
        sc[t]                 = c;
    }
}

// Epilogue of one (mt, nt) accumulator pair for row slot lr (identical roundings to qw4_nvfp4_moe_mma_fp4_impl).
template <bool kGateUp>
__device__ __forceinline__ uint32_t qw4nm_v22_epi_pair(const float* acc_g, const float* acc_u, uint32_t hf,
                                                       float scale0, float scale1, float wk) {
    uint32_t o[2];
#pragma unroll
    for (uint32_t j = 0u; j < 2u; ++j) {
        if constexpr (kGateUp) {
            const float g = qw4_rA(qw4nm_mul_rn(acc_g[hf * 2u + j], scale0));
            const float u = qw4_rA(qw4nm_mul_rn(acc_u[hf * 2u + j], scale1));
            o[j]          = qw4_f2bf(qw4nm_mul_rn(qw4_rA(qw4_silu(g)), u));
        } else {
            const float d = qw4_rA(qw4nm_mul_rn(acc_g[hf * 2u + j], scale0));
            o[j]          = qw4_f2bf(qw4nm_mul_rn(d, wk));
        }
    }
    return o[0] | (o[1] << 16);
}
#endif

// x [rows, k_dim] BF16 (16-byte aligned rows, k_dim % 64 == 0) -> T-term record rows `out`. One warp per row, 8 rows
// per 256-thread block. Every lane of a warp runs every pass (shuffles), inactive blocks quantise zeros.
template <uint32_t kTerms>
__launch_bounds__(256, 2)
__global__ void qw4_nvfp4_mxf4_quant_rows_v22(const uint16_t* x, uint32_t rows, uint32_t k_dim, Qw4Mxf4Rows out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    static_assert(kTerms >= 1u && kTerms <= 3u, "1..3 terms");
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 8u + (threadIdx.x >> 5);
    if (row >= rows) {
        return; // warp-uniform; no block-level barrier below
    }
    const uint32_t  nblk = k_dim >> 4; // multiple of 4
    const bool      one  = (nblk <= 32u);
    const uint16_t* rowp = x + uint64_t(row) * k_dim;

    // Pass 1: row max (non-finite -> +Inf). Plain loads: the in-place caller writes this row below.
    float xf[16];
#pragma unroll
    for (uint32_t j = 0u; j < 16u; ++j) {
        xf[j] = 0.0f;
    }
    float am = 0.0f;
    for (uint32_t b0 = 0u; b0 < nblk; b0 += 32u) {
        const uint32_t blk = b0 + lane;
        if (blk < nblk) {
            const uint4 v0 = *reinterpret_cast<const uint4*>(rowp + blk * 16u);
            const uint4 v1 = *reinterpret_cast<const uint4*>(rowp + blk * 16u + 8u);
            qw4_unpack8(v0, &xf[0]);
            qw4_unpack8(v1, &xf[8]);
#pragma unroll
            for (uint32_t j = 0u; j < 16u; ++j) {
                am = qw4nm_abs_merge(am, xf[j]);
            }
        }
    }
    const float rmax      = qw4_warp_max(am);
    const float row_scale = qw4nm_pow2_ceil_div1024(rmax);
    const float inv_row   = (isfinite(row_scale) && row_scale > 0.0f) ? __frcp_rn(row_scale) : 0.0f;
    __syncwarp(); // single pass (in place): every lane's reads of the row precede every lane's writes

    uint8_t* const qrow = out.q + uint64_t(row) * out.q_stride;
    uint8_t* const srow = out.s + uint64_t(row) * out.s_stride;
    if (lane == 0u) {
        *reinterpret_cast<float*>(out.r + uint64_t(row) * out.r_stride) = row_scale;
    }
    // Pass 2 (blk % 4 == lane % 4: lanes 4j..4j+3 hold the 4 blocks of one k-tile, all active or all inactive).
    const uint32_t sub = lane & 3u;
    for (uint32_t b0 = 0u; b0 < nblk; b0 += 32u) {
        const uint32_t blk = b0 + lane;
        const bool     act = (blk < nblk);
        if (!one && act) {
            const uint4 v0 = *reinterpret_cast<const uint4*>(rowp + blk * 16u);
            const uint4 v1 = *reinterpret_cast<const uint4*>(rowp + blk * 16u + 8u);
            qw4_unpack8(v0, &xf[0]);
            qw4_unpack8(v1, &xf[8]);
        }
        const bool live = act && (inv_row > 0.0f);
        float      xs[16];
#pragma unroll
        for (uint32_t j = 0u; j < 16u; ++j) {
            xs[j] = live ? qw4nm_mul_rn(xf[j], inv_row) : 0.0f;
        }
        uint32_t q[kTerms][2];
        uint32_t sc[kTerms];
        qw4nm_v22_quant_block<kTerms>(xs, q, sc);
        const uint32_t kt = blk >> 2;
#pragma unroll
        for (uint32_t t = 0u; t < kTerms; ++t) {
            uint32_t w = (sc[t] & 0xFFu) << (8u * sub);
            w |= __shfl_xor_sync(0xffffffffu, w, 1);
            w |= __shfl_xor_sync(0xffffffffu, w, 2);
            if (act) {
                const uint32_t rec = kt * kTerms + t;
                *reinterpret_cast<uint2*>(qrow + rec * 32u + sub * 8u) = make_uint2(q[t][0], q[t][1]);
                if (sub == 0u) {
                    *reinterpret_cast<uint32_t*>(srow + rec * 4u) = w;
                }
            }
        }
    }
#elif defined(__CUDA_ARCH__)
    __trap(); // unreachable: the host dispatch is gated on device_supports_hw_fp4_mma() (sm_120+)
#endif
}

// Expert-grouped BM = 64 mxf4nvf4 GEMM over pre-quantised A rows `a` (gate_up: row pair / top_k -> out = h [P, n_dim]
// with SwiGLU; down: row pair -> out = y [P, n_dim] weighted). Tile list: the tile_m = 64 scan. Needs n_dim % 8 == 0,
// k_dim % 64 == 0, 16-byte aligned weight rows and 4-byte aligned block-scale rows (host-gated).
template <bool kGateUp, uint32_t kTerms>
__launch_bounds__(256, 2)
__global__ void qw4_nvfp4_moe_mma_fp4_ring_bm64_v22(Qw4Mxf4Rows a, const uint8_t* w0, const uint8_t* sb0,
                                                    const float* st0, const uint8_t* w1, const uint8_t* sb1,
                                                    const float* st1, const uint32_t* offsets,
                                                    const uint32_t* n_tiles, const uint32_t* tile_e,
                                                    const uint32_t* tile_m0, const uint32_t* perm, const uint16_t* wts,
                                                    uint16_t* out, Qw4Nvfp4MmaParams p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    static_assert(kTerms >= 1u && kTerms <= 3u, "1..3 terms");
    constexpr uint32_t BM       = 64u;
    constexpr uint32_t NB       = kGateUp ? 2u : 1u;
    constexpr uint32_t BN       = kGateUp ? 64u : 128u;
    constexpr uint32_t kMT      = 2u;
    constexpr uint32_t kNT      = BN / 32u; // n8 subtiles per warp and band
    constexpr uint32_t kS       = kQw4V22RingS;
    constexpr uint32_t kAChunks = BM * kTerms * 2u; // 16-byte A chunks per k-tile
    constexpr uint32_t kAIter   = (kAChunks + 255u) / 256u;
    static_assert(NB * BN == 128u, "raw B: one 16-byte half row per thread (256 threads)");
    static_assert(NB * kMT * kNT * 4u == 32u, "32 FP32 accumulators per thread");

    const uint32_t tile = blockIdx.y;
    if (tile >= n_tiles[0]) {
        return; // block-uniform
    }

    __shared__ uint32_t               spair[BM];
    __shared__ float                  s_row[BM];
    __shared__ __align__(16) uint32_t sa_q[kS][kTerms * BM * 8u]; // [t][row] 32-byte E2M1 rows (swizzled halves)
    __shared__ __align__(16) uint32_t sa_s[kS][kTerms * BM];      // [t][row] UE4M3 scale words
    __shared__ __align__(16) uint32_t sb_q[kS][NB * BN * 8u];     // raw B rows ([band][BN rows], swizzled halves)
    __shared__ __align__(16) uint32_t sb_s[kS][NB * BN];          // raw B block-scale words
    static_assert(sizeof(spair) + sizeof(s_row) + sizeof(sa_q) + sizeof(sa_s) + sizeof(sb_q) + sizeof(sb_s) ==
                      kQw4V22RingSmem<kTerms>,
                  "kQw4V22RingSmem == the declared static SMEM");

    const uint32_t e     = tile_e[tile];
    const uint32_t m0    = tile_m0[tile]; // multiple of 64, < cnt
    const uint32_t g0    = offsets[e];
    const uint32_t cnt   = offsets[e + 1u] - g0;
    const uint32_t n0    = blockIdx.x * BN;
    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t wm    = warp & 1u;
    const uint32_t wn    = warp >> 1;
    const uint32_t gid   = lane >> 2;
    const uint32_t tig   = lane & 3u;
    const bool     w_act = (m0 + wm * 32u) < cnt; // warp-uniform: its 32 rows hold >= 1 tile row

    if (tid < BM) {
        const uint32_t lp = (m0 + tid < cnt) ? perm[g0 + m0 + tid] : kQw4NvNoPair;
        spair[tid]        = lp;
        float sr          = 0.0f;
        if (lp != kQw4NvNoPair) {
            const uint32_t r = kGateUp ? (lp / p.top_k) : lp;
            sr               = *reinterpret_cast<const float*>(a.r + uint64_t(r) * a.r_stride);
        }
        s_row[tid] = sr;
    }
    __syncthreads();

    // A copies: chunk idx -> (row idx / 2T, record chunk c = idx % 2T = 2 t + half); padding rows copy 0 bytes (zero
    // fill: q = 0 and scale 0 contribute exact zeros; never stored by the epilogue).
    const uint8_t* a_src[kAIter];
    uint32_t       a_dst[kAIter];
    uint32_t       a_bytes[kAIter];
    bool           a_in[kAIter];
#pragma unroll
    for (uint32_t i = 0u; i < kAIter; ++i) {
        const uint32_t idx = tid + i * 256u;
        a_in[i]            = (idx < kAChunks);
        const uint32_t row = a_in[i] ? idx / (2u * kTerms) : 0u;
        const uint32_t c   = idx % (2u * kTerms);
        const uint32_t lp  = spair[row];
        const bool     ok  = a_in[i] && (lp != kQw4NvNoPair);
        const uint32_t ar  = ok ? (kGateUp ? (lp / p.top_k) : lp) : 0u;
        a_src[i]           = a.q + uint64_t(ar) * a.q_stride + c * 16u;
        a_dst[i]           = (c >> 1) * (BM * 8u) + qw4nm_mxf4_q_word(row, c & 1u);
        a_bytes[i]         = ok ? 16u : 0u;
    }
    const bool           s_in    = (tid < BM * kTerms);
    const uint32_t       s_r     = s_in ? tid / kTerms : 0u;
    const uint32_t       s_t     = tid % kTerms;
    const uint32_t       s_lp    = spair[s_r];
    const bool           s_ok    = s_in && (s_lp != kQw4NvNoPair);
    const uint32_t       s_ar    = s_ok ? (kGateUp ? (s_lp / p.top_k) : s_lp) : 0u;
    const uint8_t* const s_src   = a.s + uint64_t(s_ar) * a.s_stride + s_t * 4u;
    const uint32_t       s_dst   = s_t * BM + s_r;
    const uint32_t       s_bytes = s_ok ? 4u : 0u;

    // Raw B: thread -> B row srow = tid / 2 ([band][BN]), 16-byte half bhalf; the even half also copies the row's
    // 4 block-scale bytes. Columns past n_dim copy 0 bytes (zero fill; never stored).
    const uint32_t       srow    = tid >> 1;
    const uint32_t       bhalf   = tid & 1u;
    const uint32_t       band    = srow / BN;
    const uint32_t       bcol    = n0 + (srow % BN);
    const bool           b_in    = (bcol < p.n_dim);
    const uint64_t       bidx    = b_in ? (uint64_t(e) * p.n_dim + bcol) : 0ull;
    const uint8_t* const b_w     = (band != 0u ? w1 : w0) + bidx * uint64_t(p.k_dim >> 1) + bhalf * 16u;
    const uint8_t* const b_s     = (band != 0u ? sb1 : sb0) + bidx * uint64_t(p.k_dim >> 4);
    const uint32_t       b_dst   = qw4nm_mxf4_q_word(srow, bhalf);
    const uint32_t       bw_size = b_in ? 16u : 0u;
    const uint32_t       bs_size = b_in ? 4u : 0u;

    auto issue = [&](uint32_t kt, uint32_t slot) {
#pragma unroll
        for (uint32_t i = 0u; i < kAIter; ++i) {
            if (a_in[i]) {
                qw4nm_cp_async16(&sa_q[slot][a_dst[i]], a_src[i] + kt * (kTerms * 32u), a_bytes[i]);
            }
        }
        if (s_in) {
            qw4nm_cp_async4(&sa_s[slot][s_dst], s_src + kt * (kTerms * 4u), s_bytes);
        }
        qw4nm_cp_async16(&sb_q[slot][b_dst], b_w + kt * 32u, bw_size);
        if (bhalf == 0u) {
            qw4nm_cp_async4(&sb_s[slot][srow], b_s + kt * 4u, bs_size);
        }
    };

    float acc[NB][kMT][kNT][4];
#pragma unroll
    for (uint32_t b = 0u; b < NB; ++b) {
#pragma unroll
        for (uint32_t mt = 0u; mt < kMT; ++mt) {
#pragma unroll
            for (uint32_t nt = 0u; nt < kNT; ++nt) {
#pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    acc[b][mt][nt][i] = 0.0f;
                }
            }
        }
    }

    // Prologue: k-tiles 0 and 1 in flight (commits are never skipped: uniform group counting).
    const uint32_t nk = p.k_dim / kQw4NvBK;
    issue(0u, 0u);
    qw4nm_cp_async_commit();
    if (nk > 1u) {
        issue(1u, 1u);
    }
    qw4nm_cp_async_commit();

    uint32_t rd = 0u; // slot of k-tile kt       == kt % 3
    uint32_t wr = 2u; // slot of k-tile kt + 2   == (kt + 2) % 3 == (kt - 1) % 3
#pragma unroll 1
    for (uint32_t kt = 0u; kt < nk; ++kt) {
        qw4nm_cp_async_wait<1>(); // groups 0..kt complete (2 + kt committed so far)
        __syncthreads();          // publish slot rd; retire every warp's MMAs of kt - 1 (slot wr)
        if (kt + 2u < nk) {
            issue(kt + 2u, wr);
        }
        qw4nm_cp_async_commit();
        if (w_act) {
            const uint32_t* const qa = sa_q[rd];
            const uint32_t* const qs = sa_s[rd];
            const uint32_t* const qb = sb_q[rd];
            const uint32_t* const bs = sb_s[rd];
            uint32_t              bf[NB][kNT][2];
            uint32_t              sbr[NB][kNT];
#pragma unroll
            for (uint32_t b = 0u; b < NB; ++b) {
#pragma unroll
                for (uint32_t nt = 0u; nt < kNT; ++nt) {
                    const uint32_t c = b * BN + wn * (kNT * 8u) + nt * 8u + gid;
                    bf[b][nt][0]     = qb[qw4nm_mxf4_q_word(c, 0u) + tig];
                    bf[b][nt][1]     = qb[qw4nm_mxf4_q_word(c, 1u) + tig];
                    sbr[b][nt]       = bs[c];
                }
            }
#pragma unroll
            for (uint32_t mt = 0u; mt < kMT; ++mt) {
                const uint32_t r = wm * (kMT * 16u) + mt * 16u + gid;
#pragma unroll
                for (uint32_t t = 0u; t < kTerms; ++t) {
                    const uint32_t* const qt = qa + t * (BM * 8u);
                    uint32_t              af[4];
                    af[0]               = qt[qw4nm_mxf4_q_word(r, 0u) + tig];
                    af[1]               = qt[qw4nm_mxf4_q_word(r + 8u, 0u) + tig];
                    af[2]               = qt[qw4nm_mxf4_q_word(r, 1u) + tig];
                    af[3]               = qt[qw4nm_mxf4_q_word(r + 8u, 1u) + tig];
                    const uint32_t sa_r = qs[t * BM + r + (tig & 1u) * 8u];
#pragma unroll
                    for (uint32_t b = 0u; b < NB; ++b) {
#pragma unroll
                        for (uint32_t nt = 0u; nt < kNT; ++nt) {
                            qw4nm_mma_mxf4_16864(acc[b][mt][nt], af, bf[b][nt], acc[b][mt][nt], sa_r, sbr[b][nt]);
                        }
                    }
                }
            }
        }
        rd = (rd + 1u == kS) ? 0u : rd + 1u;
        wr = (wr + 1u == kS) ? 0u : wr + 1u;
    }
    qw4nm_cp_async_wait<0>(); // every remaining group is empty; nothing may be in flight at exit

    // Epilogue: accumulator half hf covers local row gid + 8 hf, columns 2 tig, 2 tig + 1 of each n8 subtile.
    const float                  sv0    = __ldg(&st0[e]);
    [[maybe_unused]] const float sv1    = kGateUp ? __ldg(&st1[e]) : sv0;
    const uint32_t               n_base = n0 + wn * (kNT * 8u) + tig * 2u;
#pragma unroll
    for (uint32_t mt = 0u; mt < kMT; ++mt) {
#pragma unroll
        for (uint32_t hf = 0u; hf < 2u; ++hf) {
            const uint32_t lr   = wm * (kMT * 16u) + mt * 16u + gid + hf * 8u;
            const uint32_t pair = spair[lr];
            if (pair == kQw4NvNoPair) {
                continue;
            }
            const float     sa_r    = s_row[lr];
            const float     scale0  = qw4nm_mul_rn(sa_r, sv0);
            const float     scale1  = kGateUp ? qw4nm_mul_rn(sa_r, sv1) : scale0;
            const float     wk      = kGateUp ? 0.0f : qw4_bf2f(__ldg(&wts[pair]));
            uint16_t* const out_row = out + uint64_t(pair) * p.n_dim + n_base;
#pragma unroll
            for (uint32_t nt = 0u; nt < kNT; ++nt) {
                if (n_base + nt * 8u >= p.n_dim) {
                    continue;
                }
                *reinterpret_cast<uint32_t*>(out_row + nt * 8u) = qw4nm_v22_epi_pair<kGateUp>(
                    acc[0][mt][nt], acc[NB - 1u][mt][nt], hf, scale0, scale1, wk);
            }
        }
    }
#elif defined(__CUDA_ARCH__)
    __trap(); // unreachable: the host dispatch is gated on device_supports_hw_fp4_mma() (sm_120+)
#endif
}

// Down projection only (out = y [P, n_dim], A = pre-quantised h rows, K = kAresK, host-gated: 512 = TP = 1 (v0.22.0),
// 256 = TP = 2 (v0.24.0)): block x serves the N-blocks [x * n_group, min(x * n_group + n_group, ceil(n_dim / 128))).
// Tile list: the tile_m = 64 scan. The step sequence is (local N-block s / KT, k-tile s % KT); per output element the
// same mxf4nvf4 operands in the same k / term order as ring_bm64_v22<down, T> => BITWISE == it for both K.
template <uint32_t kTerms, uint32_t kAresK>
__launch_bounds__(256, 2)
__global__ void qw4_nvfp4_moe_mma_fp4_down_ares_bm64_v22(Qw4Mxf4Rows a, const uint8_t* w0, const uint8_t* sb0,
                                                         const float* st0, const uint32_t* offsets,
                                                         const uint32_t* n_tiles, const uint32_t* tile_e,
                                                         const uint32_t* tile_m0, const uint32_t* perm,
                                                         const uint16_t* wts, uint16_t* out, Qw4Nvfp4MmaParams p,
                                                         uint32_t n_group) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    static_assert(kTerms == 1u || kTerms == 2u, "resident A: T <= 2 fits 48 KiB static SMEM");
    static_assert(kAresK == kQw4AresK || kAresK == kQw4AresKTp2, "resident K = 512 (TP = 1) | 256 (TP = 2)");
    constexpr uint32_t BM       = 64u;
    constexpr uint32_t BN       = 128u;
    constexpr uint32_t KT       = kAresK / kQw4NvBK;      // 8 | 4 k-tiles of the resident K
    constexpr uint32_t kKTLog   = (KT == 8u) ? 3u : 2u;   // s / KT == s >> kKTLog
    constexpr uint32_t kRowW    = KT * 8u;                // words per resident A row and term (64 | 32)
    constexpr uint32_t kMT      = 2u;
    constexpr uint32_t kNT      = 4u;
    constexpr uint32_t kS       = kQw4V22AresS<kTerms, kAresK>;
    constexpr uint32_t kAChunks = BM * KT * kTerms * 2u; // 16-byte resident A chunks
    constexpr uint32_t kAWords  = BM * KT * kTerms;      // resident A scale words
    static_assert((1u << kKTLog) == KT, "KT is a power of two");
    static_assert(kAChunks % 256u == 0u && kAWords % 256u == 0u, "whole copy rounds per thread");
    static_assert(kS == 2u || kS == 3u, "kS - 1 raw B steps in flight");

    const uint32_t tile = blockIdx.y;
    if (tile >= n_tiles[0]) {
        return; // block-uniform
    }
    const uint32_t nblk = (p.n_dim + BN - 1u) / BN;
    const uint32_t nb0  = blockIdx.x * n_group;
    if (nb0 >= nblk) {
        return; // block-uniform (host grid: never)
    }
    const uint32_t n_local = (nblk - nb0 < n_group) ? (nblk - nb0) : n_group;

    __shared__ uint32_t               spair[BM];
    __shared__ float                  s_row[BM];
    __shared__ __align__(16) uint32_t sa_q[kTerms * BM * kRowW]; // [t][row][2 KT swizzled chunks]
    __shared__ __align__(16) uint32_t sa_s[kTerms * KT * BM];    // [t][kt][row]
    __shared__ __align__(16) uint32_t sb_q[kS][BN * 8u];
    __shared__ __align__(16) uint32_t sb_s[kS][BN];
    static_assert(sizeof(spair) + sizeof(s_row) + sizeof(sa_q) + sizeof(sa_s) + sizeof(sb_q) + sizeof(sb_s) ==
                      kQw4V22AresSmem<kTerms, kAresK>,
                  "kQw4V22AresSmem == the declared static SMEM");

    const uint32_t e     = tile_e[tile];
    const uint32_t m0    = tile_m0[tile];
    const uint32_t g0    = offsets[e];
    const uint32_t cnt   = offsets[e + 1u] - g0;
    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t wm    = warp & 1u;
    const uint32_t wn    = warp >> 1;
    const uint32_t gid   = lane >> 2;
    const uint32_t tig   = lane & 3u;
    const bool     w_act = (m0 + wm * 32u) < cnt;

    if (tid < BM) {
        const uint32_t lp = (m0 + tid < cnt) ? perm[g0 + m0 + tid] : kQw4NvNoPair;
        spair[tid]        = lp;
        s_row[tid] = (lp != kQw4NvNoPair) ? *reinterpret_cast<const float*>(a.r + uint64_t(lp) * a.r_stride) : 0.0f;
    }
    __syncthreads();

    // Resident A (commit group 0, with raw B step 0): chunk idx -> row idx / 2KT T, record chunk j = idx % 2KT T
    // (= (kt T + t) 2 + half: the record's byte offset is j * 16); scale word idx -> row idx / KT T, w = kt T + t.
    auto issue_a = [&]() {
#pragma unroll
        for (uint32_t i = 0u; i < kAChunks / 256u; ++i) {
            const uint32_t idx  = tid + i * 256u;
            const uint32_t row  = idx / (2u * KT * kTerms);
            const uint32_t j    = idx % (2u * KT * kTerms);
            const uint32_t kt   = j / (2u * kTerms);
            const uint32_t t    = (j >> 1) % kTerms;
            const uint32_t half = j & 1u;
            const uint32_t lp   = spair[row];
            const bool     ok   = (lp != kQw4NvNoPair);
            const uint8_t* src  = a.q + uint64_t(ok ? lp : 0u) * a.q_stride + j * 16u;
            qw4nm_cp_async16(&sa_q[t * (BM * kRowW) + qw4nm_mxf4_ares_word<kRowW>(row, kt * 2u + half)], src,
                             ok ? 16u : 0u);
        }
#pragma unroll
        for (uint32_t i = 0u; i < kAWords / 256u; ++i) {
            const uint32_t idx = tid + i * 256u;
            const uint32_t row = idx / (KT * kTerms);
            const uint32_t w   = idx % (KT * kTerms);
            const uint32_t kt  = w / kTerms;
            const uint32_t t   = w % kTerms;
            const uint32_t lp  = spair[row];
            const bool     ok  = (lp != kQw4NvNoPair);
            const uint8_t* src = a.s + uint64_t(ok ? lp : 0u) * a.s_stride + w * 4u;
            qw4nm_cp_async4(&sa_s[t * (KT * BM) + kt * BM + row], src, ok ? 4u : 0u);
        }
    };

    // Raw B step s = (local N-block s / KT, k-tile s % KT): thread -> B row tid / 2, 16-byte half tid % 2.
    const uint32_t srow  = tid >> 1;
    const uint32_t bhalf = tid & 1u;
    const uint32_t b_dst = qw4nm_mxf4_q_word(srow, bhalf);
    auto           issue_b = [&](uint32_t s, uint32_t slot) {
        const uint32_t nb   = nb0 + (s >> kKTLog);
        const uint32_t kt   = s & (KT - 1u);
        const uint32_t col  = nb * BN + srow;
        const bool     b_in = (col < p.n_dim);
        const uint64_t bidx = b_in ? (uint64_t(e) * p.n_dim + col) : 0ull;
        qw4nm_cp_async16(&sb_q[slot][b_dst], w0 + bidx * uint64_t(kAresK >> 1) + kt * 32u + bhalf * 16u,
                         b_in ? 16u : 0u);
        if (bhalf == 0u) {
            qw4nm_cp_async4(&sb_s[slot][srow], sb0 + bidx * uint64_t(kAresK >> 4) + kt * 4u, b_in ? 4u : 0u);
        }
    };

    float acc[kMT][kNT][4];
#pragma unroll
    for (uint32_t mt = 0u; mt < kMT; ++mt) {
#pragma unroll
        for (uint32_t nt = 0u; nt < kNT; ++nt) {
#pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                acc[mt][nt][i] = 0.0f;
            }
        }
    }

    // Prologue: group 0 = {resident A, B step 0}, then groups {B step 1} .. {B step kS - 2} (never skipped).
    const uint32_t total = n_local * KT;
    issue_a();
    issue_b(0u, 0u);
    qw4nm_cp_async_commit();
#pragma unroll
    for (uint32_t s = 1u; s + 1u < kS; ++s) {
        if (s < total) {
            issue_b(s, s);
        }
        qw4nm_cp_async_commit();
    }

    const float sv0 = __ldg(&st0[e]);
    uint32_t    rd  = 0u;      // slot of step s         == s % kS
    uint32_t    wr  = kS - 1u; // slot of step s + kS - 1 == (s - 1) % kS
#pragma unroll 1
    for (uint32_t s = 0u; s < total; ++s) {
        qw4nm_cp_async_wait<int(kS) - 2>(); // groups 0..s complete (kS - 1 + s committed so far)
        __syncthreads();                    // publish slot rd (+ resident A at s = 0); retire the MMAs of s - 1
        if (s + kS - 1u < total) {
            issue_b(s + kS - 1u, wr);
        }
        qw4nm_cp_async_commit();
        const uint32_t kt = s & (KT - 1u);
        if (w_act) {
            uint32_t bf[kNT][2];
            uint32_t sbr[kNT];
#pragma unroll
            for (uint32_t nt = 0u; nt < kNT; ++nt) {
                const uint32_t c = wn * (kNT * 8u) + nt * 8u + gid;
                bf[nt][0]        = sb_q[rd][qw4nm_mxf4_q_word(c, 0u) + tig];
                bf[nt][1]        = sb_q[rd][qw4nm_mxf4_q_word(c, 1u) + tig];
                sbr[nt]          = sb_s[rd][c];
            }
#pragma unroll
            for (uint32_t mt = 0u; mt < kMT; ++mt) {
                const uint32_t r = wm * (kMT * 16u) + mt * 16u + gid;
#pragma unroll
                for (uint32_t t = 0u; t < kTerms; ++t) {
                    const uint32_t* const qt = sa_q + t * (BM * kRowW);
                    uint32_t              af[4];
                    af[0]               = qt[qw4nm_mxf4_ares_word<kRowW>(r, kt * 2u) + tig];
                    af[1]               = qt[qw4nm_mxf4_ares_word<kRowW>(r + 8u, kt * 2u) + tig];
                    af[2]               = qt[qw4nm_mxf4_ares_word<kRowW>(r, kt * 2u + 1u) + tig];
                    af[3]               = qt[qw4nm_mxf4_ares_word<kRowW>(r + 8u, kt * 2u + 1u) + tig];
                    const uint32_t sa_r = sa_s[t * (KT * BM) + kt * BM + r + (tig & 1u) * 8u];
#pragma unroll
                    for (uint32_t nt = 0u; nt < kNT; ++nt) {
                        qw4nm_mma_mxf4_16864(acc[mt][nt], af, bf[nt], acc[mt][nt], sa_r, sbr[nt]);
                    }
                }
            }
        }
        if (kt == KT - 1u) {
            // Epilogue of local N-block s / KT (global stores only: no SMEM hazard), then restart the accumulators.
            const uint32_t n_base = (nb0 + (s >> kKTLog)) * BN + wn * (kNT * 8u) + tig * 2u;
#pragma unroll
            for (uint32_t mt = 0u; mt < kMT; ++mt) {
#pragma unroll
                for (uint32_t hf = 0u; hf < 2u; ++hf) {
                    const uint32_t lr   = wm * (kMT * 16u) + mt * 16u + gid + hf * 8u;
                    const uint32_t pair = spair[lr];
                    if (pair == kQw4NvNoPair) {
                        continue;
                    }
                    const float     scale0  = qw4nm_mul_rn(s_row[lr], sv0);
                    const float     wk      = qw4_bf2f(__ldg(&wts[pair]));
                    uint16_t* const out_row = out + uint64_t(pair) * p.n_dim + n_base;
#pragma unroll
                    for (uint32_t nt = 0u; nt < kNT; ++nt) {
                        if (n_base + nt * 8u >= p.n_dim) {
                            continue;
                        }
                        *reinterpret_cast<uint32_t*>(out_row + nt * 8u) =
                            qw4nm_v22_epi_pair<false>(acc[mt][nt], acc[mt][nt], hf, scale0, scale0, wk);
                    }
                }
            }
#pragma unroll
            for (uint32_t mt = 0u; mt < kMT; ++mt) {
#pragma unroll
                for (uint32_t nt = 0u; nt < kNT; ++nt) {
#pragma unroll
                    for (uint32_t i = 0u; i < 4u; ++i) {
                        acc[mt][nt][i] = 0.0f;
                    }
                }
            }
        }
        rd = (rd + 1u == kS) ? 0u : rd + 1u;
        wr = (wr + 1u == kS) ? 0u : wr + 1u;
    }
    qw4nm_cp_async_wait<0>(); // every remaining group is empty; nothing may be in flight at exit
#elif defined(__CUDA_ARCH__)
    __trap(); // unreachable: the host dispatch is gated on device_supports_hw_fp4_mma() (sm_120+)
#endif
}

} // namespace stator::qwen4::detail

// ===============================================================================================================
// Host launchers (declared in qw4_nvfp4_dispatch.hpp; arguments validated by qw4_nvfp4_dispatch.cpp)
// ===============================================================================================================
namespace stator::qwen4::nvfp4::detail {

namespace q4 = ::stator::qwen4::detail;

// v0.10.0 rollback flags (accepted spellings: env_value_disables). Re-read on EVERY call (never cached).
inline constexpr const char* kW4a8MoeDisableEnv        = "STATOR_NO_V10_MOE_W4A8";
inline constexpr const char* kGroupedGemvV10DisableEnv = "STATOR_NO_V10_GROUPED_GEMV";

// v0.20.0 MoE W4A8 V2 hooks. qw4_nvfp4_dispatch.hpp does not export them (the property test redeclares them, like
// test_qwen4_prefill_mma.cu does for the v0.10.0 probes); declared here so every definition has a prototype.
inline constexpr const char* kMoeW4a8V2DisableEnv = "STATOR_NO_V20_MOE_W4A8_V2";
bool                         moe_w4a8_v2_enabled() noexcept;
Status   launch_nvfp4_moe_w4a8_v2_for_test(void* stream, const Nvfp4GroupLaunch& m, void* scratch,
                                           uint64_t scratch_bytes);
uint64_t nvfp4_moe_w4a8_v2_scratch_bytes(uint32_t rows, uint32_t d_model) noexcept;
uint64_t nvfp4_moe_w4a8_v2_launches_for_test() noexcept;
Status nvfp4_mma_v20_w4a8_v2_probe_for_test(uint32_t* max_local, uint32_t* max_regs, uint32_t* max_static_smem,
                                          uint32_t* min_blocks_per_sm, uint32_t* n_kernels);

// v0.24.0 hooks (same pattern: not exported by qw4_nvfp4_dispatch.hpp; prop_nvfp4_kernels.cu redeclares them).
//   STATOR_NO_V24_MXF4_TP2: d_ff == 256 (TP = 2 per-rank routed intermediate) joins the A-resident down kernels
//     (V22 down_ares_bm64_v22<T, 256> via v22_mxf4_ok, W4A8 w4a8_down_ares_bm64<256> via w4a8_bm64_variant);
//     set => exactly the v0.23 dispatch for d_ff == 256 (V22 declined, W4A8 down on the raw ring / baseline).
//   STATOR_NO_V24_MXF4_1K: rows in [kV24Mxf41KMinRows, 1024] (BM = 32 tier) take the V22 MoE on BM = 64 tiles when
//     v22_mxf4_ok holds; set => exactly the v0.23 BM = 32 W4A8 path. rows > 1024 and rows < 512 never change.
// Same spelling as the v0.18.0 flags (unset or "0" keeps v0.24, any other value selects the rollback), re-read on
// EVERY call (CUDA Graph captures read them on the host at capture time), never cached in a static.
inline constexpr const char* kV24Mxf4Tp2DisableEnv = "STATOR_NO_V24_MXF4_TP2";
inline constexpr const char* kV24Mxf41KDisableEnv  = "STATOR_NO_V24_MXF4_1K";
inline constexpr uint32_t    kV24Mxf41KMinRows     = 512u;
static_assert(kV24Mxf41KMinRows > kNvfp4MoeBm4MaxRows && kV24Mxf41KMinRows <= kNvfp4MoeBm32MaxRows &&
                  nvfp4_moe_tile_m(kV24Mxf41KMinRows) == kNvfp4MoeTileM32,
              "v0.24 1K window lies inside the BM = 32 tier (rows <= 32 grouped GEMV untouched)");
bool   v24_mxf4_tp2_enabled() noexcept;
bool   v24_mxf4_1k_enabled() noexcept;
Status nvfp4_mma_v24_probe_for_test(uint32_t* max_local, uint32_t* max_regs, uint32_t* max_static_smem,
                                    uint32_t* min_blocks_per_sm, uint32_t* n_kernels);

namespace {
// File-local copy of qw4_nvfp4_dispatch.cpp's v18_env_disables (anonymous there): set && != "0" disables, i.e. unset
// or "0" keeps the v0.20.0 path, any other value ("1", "yes", "false", "" ...) selects the rollback.
bool v20_env_disables(const char* v) noexcept {
    return v != nullptr && std::strcmp(v, "0") != 0;
}
} // namespace

// v0.20.0 MoE W4A8 V2 enabled (staged E4M3 x + ring_bm64_v2 gate_up, down_ares n_group 8)? STATOR_NO_V20_MOE_W4A8_V2
// (v0.18.0 spelling) re-read on EVERY call (tests toggle it at runtime; CUDA Graph captures read it on the host at
// capture time), never cached in a static. Either value yields BITWISE identical h / y_experts.
bool moe_w4a8_v2_enabled() noexcept {
    return !v20_env_disables(std::getenv(kMoeW4a8V2DisableEnv));
}

bool v24_mxf4_tp2_enabled() noexcept {
    return !v20_env_disables(std::getenv(kV24Mxf4Tp2DisableEnv));
}

bool v24_mxf4_1k_enabled() noexcept {
    return !v20_env_disables(std::getenv(kV24Mxf41KDisableEnv));
}

// W4A8 FP8 MoE MMA (rows > 32) enabled? STATOR_NO_V10_MOE_W4A8=1 falls back to the W4A16 BF16 MMA.
bool w4a8_moe_mma_enabled() noexcept {
    return !env_value_disables(std::getenv(kW4a8MoeDisableEnv));
}

// Grouped Warp-GEMV register prefetch (rows <= 32) enabled? STATOR_NO_V10_GROUPED_GEMV=1 -> the v0.6 loop.
bool grouped_gemv_v10_enabled() noexcept {
    return !env_value_disables(std::getenv(kGroupedGemvV10DisableEnv));
}

// `mma.sync.aligned.m16n8k32 .e4m3` needs sm_89+ (Ada sm_89, Hopper sm_90, Blackwell sm_100 / sm_120 / sm_121).
// The compute capability of a device id is a static hardware attribute: cached per device (env flags never are).
bool device_supports_fp8_mma() noexcept {
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) {
        (void)cudaGetLastError();
        return false;
    }
    static constexpr int    kMaxCachedDevs = 16;
    static std::atomic<int> s_cc_plus_one[kMaxCachedDevs]{};
    int                     cc = -1;
    if (dev < kMaxCachedDevs) {
        const int cached = s_cc_plus_one[dev].load(std::memory_order_relaxed);
        if (cached > 0) {
            cc = cached - 1;
        }
    }
    if (cc < 0) {
        int maj = 0;
        int mnr = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        cc = maj * 10 + mnr;
        if (dev < kMaxCachedDevs) {
            s_cc_plus_one[dev].store(cc + 1, std::memory_order_relaxed);
        }
    }
    return cc >= 89; // major > 8 || (major == 8 && minor >= 9)
}

namespace {

inline cudaStream_t as_stream(void* s) noexcept {
    return static_cast<cudaStream_t>(s);
}

Status cuda_status(cudaError_t e, const char* what) {
    return Status::Err(ErrorCode::BackendError, std::string(what) + ": " + cudaGetErrorString(e));
}

Status last_launch(const char* what) {
    const cudaError_t e = cudaGetLastError();
    return e == cudaSuccess ? Status::Ok() : cuda_status(e, what);
}

// v0.10.0 W4A8 FP8 MoE MMA dispatch predicate (rows > 32 tiles only; callers check bm >= kNvfp4MoeTileM32):
// !hw_fp4 && !STATOR_NO_V10_MOE_W4A8 && n_dim % 8 == 0 && k_dim % 64 == 0 && sm_89+.
bool w4a8_moe_dispatch_ok(const q4::Qw4Nvfp4MmaParams& p) noexcept {
    return !hw_fp4_mma_enabled() && w4a8_moe_mma_enabled() && p.k_dim != 0u && (p.n_dim % 8u) == 0u &&
           (p.k_dim % 64u) == 0u && device_supports_fp8_mma();
}

// v0.17.0 raw cp.async ring: 4-byte block-scale copies need 4-byte aligned scale bases (rows are k / 16 bytes, a
// multiple of 4 because k % 64 == 0); the packed weights are already 16-byte aligned (baseline uint4 loads).
bool w4a8_ring_scales_ok(const uint8_t* sb0, const uint8_t* sb1, bool gate_up) noexcept {
    return (reinterpret_cast<uintptr_t>(sb0) & 3u) == 0u &&
           (!gate_up || (reinterpret_cast<uintptr_t>(sb1) & 3u) == 0u);
}

// v0.17.0 BM = 64 W4A8 variant for one projection (flags re-read on every call, never cached):
//   down && (k == 512 || (k == 256 && !STATOR_NO_V24_MXF4_TP2)) && !STATOR_NO_V17_MOE_DOWN_ARES -> A-resident
//   N-group kernel, else !STATOR_NO_V17_MOE_RAW_RING && 4-byte aligned scales -> raw cp.async ring, else the v0.10
//   kernel. Every variant is BITWISE identical, so the v0.24.0 k == 256 arm only changes speed.
template <bool kGateUp>
uint32_t w4a8_bm64_variant(const q4::Qw4Nvfp4MmaParams& p, const uint8_t* sb0, const uint8_t* sb1) noexcept {
    if (!kGateUp &&
        (p.k_dim == q4::kQw4AresK || (p.k_dim == q4::kQw4AresKTp2 && v24_mxf4_tp2_enabled())) &&
        moe_down_ares_enabled()) {
        return kNvfp4W4a8DownAres;
    }
    if (moe_raw_ring_enabled() && w4a8_ring_scales_ok(sb0, sb1, kGateUp)) {
        return kNvfp4W4a8RawRing;
    }
    return kNvfp4W4a8Baseline;
}

// Launch one BM = 64 W4A8 projection with an explicit variant (preconditions checked by the callers:
// w4a8_moe_dispatch_ok, DownAres only for down with k == 512 or k == 256, RawRing only with w4a8_ring_scales_ok).
// n_group: N-blocks per CTA of DownAres (0 => kQw4AresNGroup).
template <bool kGateUp>
Status launch_w4a8_bm64(cudaStream_t st, uint32_t variant, uint32_t n_group, uint32_t grid_tiles,
                        const uint16_t* asrc, const uint8_t* w0, const uint8_t* sb0, const float* st0,
                        const uint8_t* w1, const uint8_t* sb1, const float* st1, const uint32_t* offsets,
                        const uint32_t* n_tiles, const uint32_t* tile_e, const uint32_t* tile_m0,
                        const uint32_t* perm, const uint16_t* wts, uint16_t* out, const q4::Qw4Nvfp4MmaParams& p) {
    if constexpr (!kGateUp) {
        if (variant == kNvfp4W4a8DownAres) {
            const uint32_t g    = n_group == 0u ? q4::kQw4AresNGroup : n_group;
            const uint32_t nblk = q4::qw4_ceil_div(p.n_dim, q4::kQw4W4a8BN<false>);
            const dim3     grid_ar(q4::qw4_ceil_div(nblk, g), grid_tiles);
            if (p.k_dim == q4::kQw4AresKTp2) { // v0.24.0 TP = 2 (d_ff = 256)
                q4::qw4_nvfp4_moe_mma_w4a8_down_ares_bm64<q4::kQw4AresKTp2><<<grid_ar, dim3(256), 0, st>>>(
                    asrc, w0, sb0, st0, offsets, n_tiles, tile_e, tile_m0, perm, wts, out, p, g);
                return last_launch("qw4_nvfp4_moe_mma_w4a8_down_ares_bm64<256>");
            }
            q4::qw4_nvfp4_moe_mma_w4a8_down_ares_bm64<q4::kQw4AresK><<<grid_ar, dim3(256), 0, st>>>(
                asrc, w0, sb0, st0, offsets, n_tiles, tile_e, tile_m0, perm, wts, out, p, g);
            return last_launch("qw4_nvfp4_moe_mma_w4a8_down_ares_bm64");
        }
    }
    const dim3 grid_w8(q4::qw4_ceil_div(p.n_dim, q4::kQw4W4a8BN<kGateUp>), grid_tiles);
    if (variant == kNvfp4W4a8RawRing) {
        q4::qw4_nvfp4_moe_mma_w4a8_ring_bm64<kGateUp><<<grid_w8, dim3(256), 0, st>>>(
            asrc, w0, sb0, st0, w1, sb1, st1, offsets, n_tiles, tile_e, tile_m0, perm, wts, out, p);
        return last_launch(kGateUp ? "qw4_nvfp4_moe_mma_w4a8_ring_bm64<gate_up>" : "qw4_nvfp4_moe_mma_w4a8_ring_bm64<down>");
    }
    q4::qw4_nvfp4_moe_mma_w4a8_bm64<kGateUp><<<grid_w8, dim3(256), 0, st>>>(
        asrc, w0, sb0, st0, w1, sb1, st1, offsets, n_tiles, tile_e, tile_m0, perm, wts, out, p);
    return last_launch(kGateUp ? "qw4_nvfp4_moe_mma_w4a8_bm64<gate_up>" : "qw4_nvfp4_moe_mma_w4a8_bm64<down>");
}

// v0.20.0 host launch counter (test evidence that the V2 gate_up path was taken; its outputs are BITWISE identical).
std::atomic<uint64_t> g_w4a8_v2_launches{0};

// [lo, lo + n) and [lo2, lo2 + n2) disjoint?
bool qw4nm_disjoint(uintptr_t lo, uint64_t n, uintptr_t lo2, uint64_t n2) noexcept {
    return lo + n <= lo2 || lo2 + n2 <= lo;
}

// v0.20.0 V2 gate_up for one launch_nvfp4_moe_experts_mma call (`v2` = moe_w4a8_v2_enabled(), read once by the
// caller). Requires: BM = 64 tiles (rows > kNvfp4MoeBm32MaxRows), W4A8 dispatchable for gate_up (w4a8_moe_dispatch_ok:
// !hw_fp4, !STATOR_NO_V10_MOE_W4A8, n % 8 == 0, k % 64 == 0, sm_89+), 4-byte aligned gate / up block scales (cp.async
// 4-byte copies), and the E4M3 x staging area at align16(y) (inside y: rows * D * 17 / 16 + 15 <= P * D * 2 bytes for
// every top_k >= 1) disjoint from x and h.
bool w4a8_v2_gate_up_ok(bool v2, uint32_t bm, const q4::Qw4Nvfp4MmaParams& gp, const Nvfp4GroupLaunch& m,
                        uint64_t P64) noexcept {
    if (!v2 || bm != kNvfp4MoeTileM || !w4a8_moe_dispatch_ok(gp) || !w4a8_ring_scales_ok(m.w.sb_gate, m.w.sb_up, true) ||
        m.y == nullptr) {
        return false;
    }
    const uintptr_t y0 = reinterpret_cast<uintptr_t>(m.y);
    const uintptr_t ya = (y0 + 15u) & ~uintptr_t(15u);
    const uint64_t  sb = nvfp4_moe_w4a8_v2_scratch_bytes(m.rows, m.d_model);
    const uint64_t  yb = P64 * m.d_model * sizeof(uint16_t);
    return (ya - y0) + sb <= yb &&
           qw4nm_disjoint(ya, sb, reinterpret_cast<uintptr_t>(m.x), uint64_t(m.rows) * m.d_model * sizeof(uint16_t)) &&
           qw4nm_disjoint(ya, sb, reinterpret_cast<uintptr_t>(m.h), P64 * m.d_ff * sizeof(uint16_t));
}

// x -> staged E4M3 (xq [rows, D], xs [rows, D / 64] at xq + rows * D) + the V2 gate_up GEMM over the tile_m = 64 list
// (preconditions checked by the callers; grid_tiles = nvfp4_tile_bound(P, E, 64)).
Status launch_w4a8_gu_v2(cudaStream_t st, uint32_t grid_tiles, const Nvfp4GroupLaunch& m, uint8_t* xq,
                         const uint32_t* wsw, const Nvfp4WsLayout& L, const q4::Qw4Nvfp4MmaParams& p) {
    float* const xs = reinterpret_cast<float*>(xq + uint64_t(m.rows) * m.d_model);
    q4::qw4_nvfp4_w4a8_quant_rows<<<dim3(q4::qw4_ceil_div(m.rows, 64u), m.d_model / q4::kQw4NvBK), dim3(256), 0, st>>>(
        m.x, m.rows, m.d_model, xq, xs);
    {
        const Status s = last_launch("qw4_nvfp4_w4a8_quant_rows");
        if (!s.ok()) {
            return s;
        }
    }
    const dim3 grid(q4::qw4_ceil_div(p.n_dim, q4::kQw4W4a8BN<true>), grid_tiles);
    q4::qw4_nvfp4_moe_mma_w4a8_ring_bm64_v2<<<grid, dim3(256), 0, st>>>(
        xq, xs, m.w.w_gate, m.w.sb_gate, m.w.st_gate, m.w.w_up, m.w.sb_up, m.w.st_up, wsw + L.offsets, wsw + L.n_tiles,
        wsw + L.tile_e, wsw + L.tile_m0, wsw + L.perm, m.h, p);
    return last_launch("qw4_nvfp4_moe_mma_w4a8_ring_bm64_v2");
}

// ---------------------------------------------------------------------------------------------------------------
// v0.22.0 native mxf4nvf4 MoE host helpers.
// ---------------------------------------------------------------------------------------------------------------
std::atomic<uint64_t> g_v22_mxf4_launches{0};

// Planar record rows at `base` (16-byte aligned): aq [rows][nk T 32] | as [rows][nk T 4] | sr [rows].
q4::Qw4Mxf4Rows v22_planar_rows(void* base, uint32_t rows, uint32_t k_dim, uint32_t terms) noexcept {
    uint8_t* const  b  = static_cast<uint8_t*>(base);
    const uint64_t  nk = k_dim / kNvfp4MoeTileK;
    q4::Qw4Mxf4Rows d{};
    d.q        = b;
    d.q_stride = static_cast<uint32_t>(nk * terms * 32u);
    d.s        = b + uint64_t(rows) * d.q_stride;
    d.s_stride = static_cast<uint32_t>(nk * terms * 4u);
    d.r        = d.s + uint64_t(rows) * d.s_stride;
    d.r_stride = 4u;
    return d;
}

// In-place record rows of h [P, k_dim] BF16: row p's record inside row p's own 2 k_dim bytes.
q4::Qw4Mxf4Rows v22_inplace_rows(uint16_t* h, uint32_t k_dim, uint32_t terms) noexcept {
    uint8_t* const  b  = reinterpret_cast<uint8_t*>(h);
    const uint64_t  nk = k_dim / kNvfp4MoeTileK;
    q4::Qw4Mxf4Rows d{};
    d.q        = b;
    d.s        = b + nk * terms * 32u;
    d.r        = b + nk * terms * 36u;
    d.q_stride = k_dim * 2u;
    d.s_stride = k_dim * 2u;
    d.r_stride = k_dim * 2u;
    return d;
}

Status launch_v22_quant(cudaStream_t st, uint32_t terms, const uint16_t* x, uint32_t rows, uint32_t k_dim,
                        const q4::Qw4Mxf4Rows& out) {
    if (rows == 0u) {
        return Status::Ok();
    }
    const dim3 grid(q4::qw4_ceil_div(rows, 8u));
    if (terms == 1u) {
        q4::qw4_nvfp4_mxf4_quant_rows_v22<1u><<<grid, dim3(256), 0, st>>>(x, rows, k_dim, out);
    } else if (terms == 2u) {
        q4::qw4_nvfp4_mxf4_quant_rows_v22<2u><<<grid, dim3(256), 0, st>>>(x, rows, k_dim, out);
    } else {
        q4::qw4_nvfp4_mxf4_quant_rows_v22<3u><<<grid, dim3(256), 0, st>>>(x, rows, k_dim, out);
    }
    return last_launch("qw4_nvfp4_mxf4_quant_rows_v22");
}

// ring_bm64_v22: gate_up (A = staged x rows, B = gate / up, out = m.h) or down (A = h rows, B = down, out = m.y).
template <bool kGateUp>
Status launch_v22_ring(cudaStream_t st, uint32_t terms, uint32_t grid_tiles, const q4::Qw4Mxf4Rows& a,
                       const Nvfp4GroupLaunch& m, const uint32_t* wsw, const Nvfp4WsLayout& L,
                       const q4::Qw4Nvfp4MmaParams& p) {
    const dim3           grid(q4::qw4_ceil_div(p.n_dim, kGateUp ? 64u : 128u), grid_tiles);
    const uint8_t* const w0  = kGateUp ? m.w.w_gate : m.w.w_down;
    const uint8_t* const sb0 = kGateUp ? m.w.sb_gate : m.w.sb_down;
    const float* const   st0 = kGateUp ? m.w.st_gate : m.w.st_down;
    const uint8_t* const w1  = kGateUp ? m.w.w_up : nullptr;
    const uint8_t* const sb1 = kGateUp ? m.w.sb_up : nullptr;
    const float* const   st1 = kGateUp ? m.w.st_up : nullptr;
    uint16_t* const      out = kGateUp ? m.h : m.y;
    if (terms == 1u) {
        q4::qw4_nvfp4_moe_mma_fp4_ring_bm64_v22<kGateUp, 1u><<<grid, dim3(256), 0, st>>>(
            a, w0, sb0, st0, w1, sb1, st1, wsw + L.offsets, wsw + L.n_tiles, wsw + L.tile_e, wsw + L.tile_m0,
            wsw + L.perm, m.weights, out, p);
    } else if (terms == 2u) {
        q4::qw4_nvfp4_moe_mma_fp4_ring_bm64_v22<kGateUp, 2u><<<grid, dim3(256), 0, st>>>(
            a, w0, sb0, st0, w1, sb1, st1, wsw + L.offsets, wsw + L.n_tiles, wsw + L.tile_e, wsw + L.tile_m0,
            wsw + L.perm, m.weights, out, p);
    } else {
        q4::qw4_nvfp4_moe_mma_fp4_ring_bm64_v22<kGateUp, 3u><<<grid, dim3(256), 0, st>>>(
            a, w0, sb0, st0, w1, sb1, st1, wsw + L.offsets, wsw + L.n_tiles, wsw + L.tile_e, wsw + L.tile_m0,
            wsw + L.perm, m.weights, out, p);
    }
    return last_launch(kGateUp ? "qw4_nvfp4_moe_mma_fp4_ring_bm64_v22<gate_up>"
                               : "qw4_nvfp4_moe_mma_fp4_ring_bm64_v22<down>");
}

// down_ares_bm64_v22<T, K> (terms 1 | 2; p.k_dim == 512, or 256 since v0.24.0), n_group = kQw4V22NGroup N-blocks
// per CTA.
template <uint32_t kAresK>
Status launch_v22_ares_k(cudaStream_t st, uint32_t terms, const dim3& grid, const q4::Qw4Mxf4Rows& a,
                         const Nvfp4GroupLaunch& m, const uint32_t* wsw, const Nvfp4WsLayout& L,
                         const q4::Qw4Nvfp4MmaParams& p) {
    if (terms == 1u) {
        q4::qw4_nvfp4_moe_mma_fp4_down_ares_bm64_v22<1u, kAresK><<<grid, dim3(256), 0, st>>>(
            a, m.w.w_down, m.w.sb_down, m.w.st_down, wsw + L.offsets, wsw + L.n_tiles, wsw + L.tile_e,
            wsw + L.tile_m0, wsw + L.perm, m.weights, m.y, p, q4::kQw4V22NGroup);
    } else {
        q4::qw4_nvfp4_moe_mma_fp4_down_ares_bm64_v22<2u, kAresK><<<grid, dim3(256), 0, st>>>(
            a, m.w.w_down, m.w.sb_down, m.w.st_down, wsw + L.offsets, wsw + L.n_tiles, wsw + L.tile_e,
            wsw + L.tile_m0, wsw + L.perm, m.weights, m.y, p, q4::kQw4V22NGroup);
    }
    return last_launch(kAresK == q4::kQw4AresKTp2 ? "qw4_nvfp4_moe_mma_fp4_down_ares_bm64_v22<256>"
                                                  : "qw4_nvfp4_moe_mma_fp4_down_ares_bm64_v22");
}

// Is p.k_dim a resident K of the A-resident down kernels (512, or the v0.24.0 TP = 2 256)?
bool ares_k_ok(uint32_t k_dim) noexcept {
    return k_dim == q4::kQw4AresK || k_dim == q4::kQw4AresKTp2;
}

Status launch_v22_ares(cudaStream_t st, uint32_t terms, uint32_t grid_tiles, const q4::Qw4Mxf4Rows& a,
                       const Nvfp4GroupLaunch& m, const uint32_t* wsw, const Nvfp4WsLayout& L,
                       const q4::Qw4Nvfp4MmaParams& p) {
    const uint32_t nblk = q4::qw4_ceil_div(p.n_dim, 128u);
    const dim3     grid(q4::qw4_ceil_div(nblk, q4::kQw4V22NGroup), grid_tiles);
    return p.k_dim == q4::kQw4AresKTp2 ? launch_v22_ares_k<q4::kQw4AresKTp2>(st, terms, grid, a, m, wsw, L, p)
                                       : launch_v22_ares_k<q4::kQw4AresK>(st, terms, grid, a, m, wsw, L, p);
}

bool v22_aligned(const void* ptr, uintptr_t a) noexcept {
    return ptr != nullptr && (reinterpret_cast<uintptr_t>(ptr) & (a - 1u)) == 0u;
}

// Weight-side preconditions of the V22 kernels: 16-byte aligned packed rows (cp.async16), 4-byte aligned block-scale
// rows (cp.async4; rows are k / 16 bytes, a multiple of 4 as k % 64 == 0).
bool v22_weights_ok(const Nvfp4GroupLaunch& m, bool gate_up, bool down) noexcept {
    return (!gate_up || (v22_aligned(m.w.w_gate, 16u) && v22_aligned(m.w.w_up, 16u) &&
                         v22_aligned(m.w.sb_gate, 4u) && v22_aligned(m.w.sb_up, 4u) && m.w.st_gate != nullptr &&
                         m.w.st_up != nullptr)) &&
           (!down || (v22_aligned(m.w.w_down, 16u) && v22_aligned(m.w.sb_down, 4u) && m.w.st_down != nullptr));
}

// v0.22.0 V22 for one launch_nvfp4_moe_experts_mma call (`on` = v22_mxf4_moe_enabled(), `terms` = v22_mxf4_terms(),
// `tp2` = v24_mxf4_tp2_enabled(), all read once by the caller). Requires: BM = 64 tiles, W4A8 dispatchable for
// gate_up (w4a8_moe_dispatch_ok: !hw_fp4, !STATOR_NO_V10_MOE_W4A8, k % 64 == 0, n % 8 == 0), sm_120+, d_ff == 512
// (or, v0.24.0, d_ff == 256 = the TP = 2 per-rank shard when `tp2`), d_model % 8 == 0 (down n), preserve_h == false
// (h is quantised in place: 292 / 580 B of 1024 B per I = 512 row, 148 / 292 / 436 B of 512 B per I = 256 row for
// T = 1 / 2 / 3), 16-byte aligned x / h / weights, 4-byte aligned block scales, the planar x record at align16(y)
// inside y and disjoint from x and h, and h disjoint from x and y.
// gate_up at d_ff == 256: ring_bm64_v22<gate_up> grid.x = 256 / 64 = 4 N-blocks (every B row in range); down at K = 256:
// down_ares_bm64_v22<T, 256> (T <= 2) or ring_bm64_v22<down, 3>. The kernels write h / y_experts (m.y) only; the
// caller's moe_combine (shared expert, hc_fuse / y_discard, TP = 2 all-reduce afterwards) is unchanged.
bool v22_mxf4_ok(bool on, uint32_t terms, uint32_t bm, bool tp2, const q4::Qw4Nvfp4MmaParams& gp,
                 const q4::Qw4Nvfp4MmaParams& dp, const Nvfp4GroupLaunch& m, uint64_t P64) noexcept {
    const bool dff_ok = m.d_ff == q4::kQw4AresK || (tp2 && m.d_ff == q4::kQw4AresKTp2);
    if (!on || terms < 1u || terms > kV22Mxf4MaxTerms || bm != kNvfp4MoeTileM || m.preserve_h ||
        !dff_ok || (dp.n_dim % 8u) != 0u || !w4a8_moe_dispatch_ok(gp) ||
        !device_supports_hw_fp4_mma() || !v22_weights_ok(m, true, true) || !v22_aligned(m.x, 16u) ||
        !v22_aligned(m.h, 16u) || m.y == nullptr || m.weights == nullptr) {
        return false;
    }
    const uintptr_t x0 = reinterpret_cast<uintptr_t>(m.x);
    const uintptr_t h0 = reinterpret_cast<uintptr_t>(m.h);
    const uintptr_t y0 = reinterpret_cast<uintptr_t>(m.y);
    const uintptr_t ya = (y0 + 15u) & ~uintptr_t(15u);
    const uint64_t  xb = uint64_t(m.rows) * m.d_model * sizeof(uint16_t);
    const uint64_t  hb = P64 * m.d_ff * sizeof(uint16_t);
    const uint64_t  yb = P64 * m.d_model * sizeof(uint16_t);
    const uint64_t  sb = nvfp4_moe_v22_mxf4_scratch_bytes(m.rows, m.d_model, terms);
    return (ya - y0) + sb <= yb && qw4nm_disjoint(ya, sb, x0, xb) && qw4nm_disjoint(ya, sb, h0, hb) &&
           qw4nm_disjoint(h0, hb, x0, xb) && qw4nm_disjoint(h0, hb, y0, yb);
}

// The whole V22 MoE (preconditions: v22_mxf4_ok; the scan / scatter already ran with tile_m = 64).
Status launch_v22_moe(cudaStream_t st, uint32_t terms, uint32_t grid_tiles, const Nvfp4GroupLaunch& m,
                      const uint32_t* wsw, const Nvfp4WsLayout& L, const q4::Qw4Nvfp4MmaParams& gp,
                      const q4::Qw4Nvfp4MmaParams& dp) {
    const uint64_t  P64 = uint64_t(m.rows) * m.top_k;
    const uintptr_t y0  = reinterpret_cast<uintptr_t>(m.y);
    const uintptr_t ya  = (y0 + 15u) & ~uintptr_t(15u);
    // (A1) x -> planar record at align16(y); (B1) gate_up -> h.
    const q4::Qw4Mxf4Rows xa = v22_planar_rows(reinterpret_cast<void*>(ya), m.rows, m.d_model, terms);
    {
        const Status s = launch_v22_quant(st, terms, m.x, m.rows, m.d_model, xa);
        if (!s.ok()) {
            return s;
        }
    }
    {
        const Status s = launch_v22_ring<true>(st, terms, grid_tiles, xa, m, wsw, L, gp);
        if (!s.ok()) {
            return s;
        }
    }
    // (A2) h -> in-place records; (B2) down -> y.
    const q4::Qw4Mxf4Rows ha = v22_inplace_rows(m.h, m.d_ff, terms);
    {
        const Status s = launch_v22_quant(st, terms, m.h, static_cast<uint32_t>(P64), m.d_ff, ha);
        if (!s.ok()) {
            return s;
        }
    }
    {
        const Status s = (terms <= 2u && ares_k_ok(dp.k_dim))
                             ? launch_v22_ares(st, terms, grid_tiles, ha, m, wsw, L, dp)
                             : launch_v22_ring<false>(st, terms, grid_tiles, ha, m, wsw, L, dp);
        if (!s.ok()) {
            return s;
        }
    }
    g_v22_mxf4_launches.fetch_add(1u, std::memory_order_relaxed);
    // The x staging clobbered y rows [0, n_clob) only: down rewrote every valid pair's row; re-zero the invalid-id rows
    // among them (the count kernel zeroed them before the staging) — identical to the W4A8 V2 cleanup.
    const uint64_t clob   = (ya - y0) + nvfp4_moe_v22_mxf4_scratch_bytes(m.rows, m.d_model, terms);
    const uint64_t row_b  = uint64_t(m.d_model) * sizeof(uint16_t);
    const uint64_t n_clob = (clob + row_b - 1u) / row_b;
    const uint32_t nz     = n_clob < P64 ? static_cast<uint32_t>(n_clob) : static_cast<uint32_t>(P64);
    q4::qw4_nvfp4_moe_zero_invalid_y<<<dim3(q4::qw4_ceil_div(nz, 256u)), dim3(256), 0, st>>>(m.ids, nz, m.n_experts,
                                                                                            m.y, m.d_model);
    return last_launch("qw4_nvfp4_moe_zero_invalid_y");
}

// Expert grouping for the test hooks (== launch_nvfp4_moe_experts_mma): memset(counts + cursor) + count (zeroes the
// m.y rows of invalid expert ids) + scan with `tile_m` + scatter.
Status group_pairs_for_test(cudaStream_t st, const Nvfp4GroupLaunch& m, uint32_t P, uint32_t tile_m,
                            const Nvfp4WsLayout& L, uint32_t* wsw, const char* what) {
    {
        const cudaError_t ce = cudaMemsetAsync(wsw + L.counts, 0, uint64_t(2u) * m.n_experts * 4u, st);
        if (ce != cudaSuccess) {
            return cuda_status(ce, (std::string(what) + ": cudaMemsetAsync(counts)").c_str());
        }
    }
    const uint32_t pb = q4::qw4_ceil_div(P, 256u);
    q4::qw4_nvfp4_moe_count<<<dim3(pb), dim3(256), 0, st>>>(m.ids, P, m.n_experts, wsw + L.counts, m.y, m.d_model);
    {
        const Status s = last_launch("qw4_nvfp4_moe_count");
        if (!s.ok()) {
            return s;
        }
    }
    q4::qw4_nvfp4_moe_scan<<<dim3(1), dim3(32), 0, st>>>(wsw + L.counts, m.n_experts, tile_m, wsw + L.offsets,
                                                         wsw + L.n_tiles, wsw + L.tile_e, wsw + L.tile_m0);
    {
        const Status s = last_launch("qw4_nvfp4_moe_scan");
        if (!s.ok()) {
            return s;
        }
    }
    q4::qw4_nvfp4_moe_scatter<<<dim3(pb), dim3(256), 0, st>>>(m.ids, P, m.n_experts, wsw + L.offsets, wsw + L.cursor,
                                                              wsw + L.perm);
    return last_launch("qw4_nvfp4_moe_scatter");
}

template <bool kGateUp>
Status launch_mma_for_bm(cudaStream_t st, uint32_t bm, uint32_t grid_x, uint32_t grid_tiles, const uint16_t* asrc,
                         const uint8_t* w0, const uint8_t* sb0, const float* st0, const uint8_t* w1,
                         const uint8_t* sb1, const float* st1, const uint32_t* offsets, const uint32_t* n_tiles,
                         const uint32_t* tile_e, const uint32_t* tile_m0, const uint32_t* perm, const uint16_t* wts,
                         uint16_t* out, const q4::Qw4Nvfp4MmaParams& p, uint32_t ares_n_group = 0u) {
    const dim3 grid(grid_x, grid_tiles);
    if (bm == kNvfp4MoeTileM16) {
        q4::qw4_nvfp4_moe_mma_bm16<kGateUp><<<grid, dim3(128), 0, st>>>(
            asrc, w0, sb0, st0, w1, sb1, st1, offsets, n_tiles, tile_e, tile_m0, perm, wts, out, p);
        return last_launch(kGateUp ? "qw4_nvfp4_moe_mma_bm16<gate_up>" : "qw4_nvfp4_moe_mma_bm16<down>");
    }
    if (bm == kNvfp4MoeTileM32) {
        if (hw_fp4_mma_enabled()) {
            const dim3 grid_fp4(q4::qw4_ceil_div(p.n_dim, 128u), grid_tiles);
            q4::qw4_nvfp4_moe_mma_fp4_bm32<kGateUp><<<grid_fp4, dim3(256), 0, st>>>(
                asrc, w0, sb0, st0, w1, sb1, st1, offsets, n_tiles, tile_e, tile_m0, perm, wts, out, p);
            return last_launch(kGateUp ? "qw4_nvfp4_moe_mma_fp4_bm32<gate_up>" : "qw4_nvfp4_moe_mma_fp4_bm32<down>");
        }
        if (w4a8_moe_dispatch_ok(p)) {
            const dim3 grid_w8(q4::qw4_ceil_div(p.n_dim, q4::kQw4W4a8BN<kGateUp>), grid_tiles);
            q4::qw4_nvfp4_moe_mma_w4a8_bm32<kGateUp><<<grid_w8, dim3(256), 0, st>>>(
                asrc, w0, sb0, st0, w1, sb1, st1, offsets, n_tiles, tile_e, tile_m0, perm, wts, out, p);
            return last_launch(kGateUp ? "qw4_nvfp4_moe_mma_w4a8_bm32<gate_up>" : "qw4_nvfp4_moe_mma_w4a8_bm32<down>");
        }
        q4::qw4_nvfp4_moe_mma_bm32<kGateUp><<<grid, dim3(256), 0, st>>>(
            asrc, w0, sb0, st0, w1, sb1, st1, offsets, n_tiles, tile_e, tile_m0, perm, wts, out, p);
        return last_launch(kGateUp ? "qw4_nvfp4_moe_mma_bm32<gate_up>" : "qw4_nvfp4_moe_mma_bm32<down>");
    }
    if (hw_fp4_mma_enabled()) {
        const uint32_t bn_fp4   = kGateUp ? 64u : 128u;
        const dim3     grid_fp4(q4::qw4_ceil_div(p.n_dim, bn_fp4), grid_tiles);
        q4::qw4_nvfp4_moe_mma_fp4_bm64<kGateUp><<<grid_fp4, dim3(256), 0, st>>>(
            asrc, w0, sb0, st0, w1, sb1, st1, offsets, n_tiles, tile_e, tile_m0, perm, wts, out, p);
        return last_launch(kGateUp ? "qw4_nvfp4_moe_mma_fp4_bm64<gate_up>" : "qw4_nvfp4_moe_mma_fp4_bm64<down>");
    }
    if (w4a8_moe_dispatch_ok(p)) {
        // v0.17.0: A-resident down (K == 512) / raw cp.async ring / v0.10 kernel (flags re-read per launch).
        // ares_n_group: N-blocks per A-resident CTA (0 => kQw4AresNGroup; v0.20.0 V2 passes kQw4AresNGroupV2).
        return launch_w4a8_bm64<kGateUp>(st, w4a8_bm64_variant<kGateUp>(p, sb0, sb1), ares_n_group, grid_tiles, asrc,
                                         w0, sb0, st0, w1, sb1, st1, offsets, n_tiles, tile_e, tile_m0, perm, wts, out,
                                         p);
    }
    q4::qw4_nvfp4_moe_mma_bm64<kGateUp><<<grid, dim3(256), 0, st>>>(
        asrc, w0, sb0, st0, w1, sb1, st1, offsets, n_tiles, tile_e, tile_m0, perm, wts, out, p);
    return last_launch(kGateUp ? "qw4_nvfp4_moe_mma_bm64<gate_up>" : "qw4_nvfp4_moe_mma_bm64<down>");
}

} // namespace

Status launch_nvfp4_moe_experts_mma(void* stream, const Nvfp4GroupLaunch& m) {
    const cudaStream_t st  = as_stream(stream);
    const Nvfp4WsLayout L  = nvfp4_ws_layout(m.rows, m.top_k, m.n_experts);
    const uint64_t     P64 = uint64_t(m.rows) * m.top_k;
    const uint32_t     P   = m.rows * m.top_k;
    uint32_t*          wsw = static_cast<uint32_t*>(m.ws);

    // counts + cursor are contiguous (words [0, 2E)): one memset (graph-capturable memset node).
    {
        const cudaError_t ce = cudaMemsetAsync(wsw + L.counts, 0, uint64_t(2u) * m.n_experts * 4u, st);
        if (ce != cudaSuccess) {
            return cuda_status(ce, "nvfp4_moe_mma: cudaMemsetAsync(counts)");
        }
    }
    const uint32_t pb = q4::qw4_ceil_div(P, 256u);
    q4::qw4_nvfp4_moe_count<<<dim3(pb), dim3(256), 0, st>>>(m.ids, P, m.n_experts, wsw + L.counts, m.y, m.d_model);
    {
        const Status s = last_launch("qw4_nvfp4_moe_count");
        if (!s.ok()) {
            return s;
        }
    }
    const uint32_t w4a8_fast = w4a8_fast_enabled() ? 1u : 0u; // STATOR_NO_V11_W4A8_FAST, one read per call

    q4::Qw4Nvfp4MmaParams gp{};
    gp.top_k     = m.top_k;
    gp.k_dim     = m.d_model;
    gp.n_dim     = m.d_ff;
    gp.a_stride  = m.d_model;
    gp.w4a8_fast = w4a8_fast;

    q4::Qw4Nvfp4MmaParams dp{};
    dp.top_k     = m.top_k;
    dp.k_dim     = m.d_ff;
    dp.n_dim     = m.d_model;
    dp.a_stride  = m.d_ff;
    dp.w4a8_fast = w4a8_fast;

    uint32_t bm = nvfp4_moe_tile_m(m.rows);
    if (bm == kNvfp4MoeTileM4 && !grouped_gemv_enabled()) {
        bm = kNvfp4MoeTileM16;
    }
    // v0.20.0 W4A8 V2: STATOR_NO_V20_MOE_W4A8_V2 read ONCE per call (gate_up staging + down n_group decided together).
    const bool     v2         = moe_w4a8_v2_enabled();
    const bool     use_v2_gu  = w4a8_v2_gate_up_ok(v2, bm, gp, m, P64);
    // v0.22.0 V22: STATOR_NO_V22_MXF4_MOE + STATOR_V22_MXF4_TERMS read ONCE per call (never cached); when eligible it
    // replaces both projections (else everything below runs exactly as in v0.21.0).
    // v0.24.0: STATOR_NO_V24_MXF4_TP2 (d_ff == 256 eligible) and STATOR_NO_V24_MXF4_1K (rows in [512, 1024] run V22
    // on BM = 64 tiles instead of the BM = 32 W4A8 kernels) read ONCE per call. The tile list is re-tiled to 64 only
    // when V22 is actually taken (bm_scan), so every declined call keeps its v0.23 scan / grid exactly. Workspace:
    // nvfp4_ws_layout sizes rows <= 1024 for BM = 32 tiles, and nvfp4_tile_bound(P, E, 64) <= (P, E, 32).
    const uint32_t v22_terms  = v22_mxf4_terms();
    const bool     v24_tp2    = v24_mxf4_tp2_enabled();
    const uint32_t bm_v22     = (bm == kNvfp4MoeTileM32 && m.rows >= kV24Mxf41KMinRows && v24_mxf4_1k_enabled())
                                    ? kNvfp4MoeTileM
                                    : bm;
    const bool     use_v22    = v22_mxf4_ok(v22_mxf4_moe_enabled(), v22_terms, bm_v22, v24_tp2, gp, dp, m, P64);
    const uint32_t bm_scan    = use_v22 ? bm_v22 : bm;
    const uint32_t down_g     = v2 ? q4::kQw4AresNGroupV2 : 0u;
    const uint32_t grid_tiles = static_cast<uint32_t>(nvfp4_tile_bound(P64, m.n_experts, bm_scan));
    q4::qw4_nvfp4_moe_scan<<<dim3(1), dim3(32), 0, st>>>(wsw + L.counts, m.n_experts, bm_scan, wsw + L.offsets,
                                                         wsw + L.n_tiles, wsw + L.tile_e, wsw + L.tile_m0);
    {
        const Status s = last_launch("qw4_nvfp4_moe_scan");
        if (!s.ok()) {
            return s;
        }
    }
    q4::qw4_nvfp4_moe_scatter<<<dim3(pb), dim3(256), 0, st>>>(m.ids, P, m.n_experts, wsw + L.offsets, wsw + L.cursor,
                                                              wsw + L.perm);
    {
        const Status s = last_launch("qw4_nvfp4_moe_scatter");
        if (!s.ok()) {
            return s;
        }
    }

    if (use_v22) {
        return launch_v22_moe(st, v22_terms, grid_tiles, m, wsw, L, gp, dp);
    }

    if (use_v2_gu) {
        // gate_up: x -> E4M3 staged at align16(y) (checked disjoint from x / h), then ring_bm64_v2 over the same
        // tile_m = 64 list; down: the v0.17.0 dispatch with n_group 8.
        const uintptr_t y0 = reinterpret_cast<uintptr_t>(m.y);
        const uintptr_t ya = (y0 + 15u) & ~uintptr_t(15u);
        {
            const Status s = launch_w4a8_gu_v2(st, grid_tiles, m, reinterpret_cast<uint8_t*>(ya), wsw, L, gp);
            if (!s.ok()) {
                return s;
            }
        }
        g_w4a8_v2_launches.fetch_add(1u, std::memory_order_relaxed);
        {
            const Status s = launch_mma_for_bm<false>(st, bm, m.d_model / kNvfp4MoeTileN, grid_tiles, m.h, m.w.w_down,
                                                      m.w.sb_down, m.w.st_down, nullptr, nullptr, nullptr,
                                                      wsw + L.offsets, wsw + L.n_tiles, wsw + L.tile_e,
                                                      wsw + L.tile_m0, wsw + L.perm, m.weights, m.y, dp, down_g);
            if (!s.ok()) {
                return s;
            }
        }
        // The staging clobbered y rows [0, n_clob) only: down rewrote every valid pair's row; re-zero the invalid-id
        // rows among them (the count kernel zeroed them before the staging).
        const uint64_t clob   = (ya - y0) + nvfp4_moe_w4a8_v2_scratch_bytes(m.rows, m.d_model);
        const uint64_t row_b  = uint64_t(m.d_model) * sizeof(uint16_t);
        const uint64_t n_clob = (clob + row_b - 1u) / row_b;
        const uint32_t nz     = n_clob < P64 ? static_cast<uint32_t>(n_clob) : P;
        q4::qw4_nvfp4_moe_zero_invalid_y<<<dim3(q4::qw4_ceil_div(nz, 256u)), dim3(256), 0, st>>>(m.ids, nz, m.n_experts,
                                                                                                m.y, m.d_model);
        return last_launch("qw4_nvfp4_moe_zero_invalid_y");
    }

    if (bm == kNvfp4MoeTileM4 && grouped_v16_enabled()) {
        // v0.11.0 vec16 grouped Warp-GEMV (STATOR_NO_V11_GROUPED_V16 rollback below). Lanes / staging depend only on
        // the projection's K; dynamic SMEM <= 16 KiB (no opt-in attribute => CUDA-Graph capturable when cold).
        const uint32_t lg = nvfp4_grouped_v16_lanes(m.d_model);
        const dim3     grid_gp(q4::qw4_ceil_div(m.d_ff, 256u / lg), grid_tiles);
        q4::qw4_nvfp4_moe_grouped_gemv_v16<true><<<grid_gp, dim3(256), nvfp4_grouped_v16_smem_bytes(m.d_model), st>>>(
            m.x, m.w.w_gate, m.w.sb_gate, m.w.st_gate, m.w.w_up, m.w.sb_up, m.w.st_up, wsw + L.offsets,
            wsw + L.n_tiles, wsw + L.tile_e, wsw + L.tile_m0, wsw + L.perm, m.weights, m.h, gp, lg);
        {
            const Status s = last_launch("qw4_nvfp4_moe_grouped_gemv_v16<gate_up>");
            if (!s.ok()) {
                return s;
            }
        }
        const uint32_t ld = nvfp4_grouped_v16_lanes(m.d_ff);
        const dim3     grid_dp(q4::qw4_ceil_div(m.d_model, 256u / ld), grid_tiles);
        q4::qw4_nvfp4_moe_grouped_gemv_v16<false><<<grid_dp, dim3(256), nvfp4_grouped_v16_smem_bytes(m.d_ff), st>>>(
            m.h, m.w.w_down, m.w.sb_down, m.w.st_down, nullptr, nullptr, nullptr, wsw + L.offsets, wsw + L.n_tiles,
            wsw + L.tile_e, wsw + L.tile_m0, wsw + L.perm, m.weights, m.y, dp, ld);
        return last_launch("qw4_nvfp4_moe_grouped_gemv_v16<down>");
    }

    if (bm == kNvfp4MoeTileM4) {
        const bool v10     = grouped_gemv_v10_enabled(); // one read per call: both projections take the same path
        const dim3 grid_gp(q4::qw4_ceil_div(m.d_ff, 8u), grid_tiles);
        if (v10) {
            q4::qw4_nvfp4_moe_grouped_gemv<true, true><<<grid_gp, dim3(256), 0, st>>>(
                m.x, m.w.w_gate, m.w.sb_gate, m.w.st_gate, m.w.w_up, m.w.sb_up, m.w.st_up, wsw + L.offsets,
                wsw + L.n_tiles, wsw + L.tile_e, wsw + L.tile_m0, wsw + L.perm, m.weights, m.h, gp);
        } else {
            q4::qw4_nvfp4_moe_grouped_gemv<true><<<grid_gp, dim3(256), 0, st>>>(
                m.x, m.w.w_gate, m.w.sb_gate, m.w.st_gate, m.w.w_up, m.w.sb_up, m.w.st_up, wsw + L.offsets,
                wsw + L.n_tiles, wsw + L.tile_e, wsw + L.tile_m0, wsw + L.perm, m.weights, m.h, gp);
        }
        {
            const Status s = last_launch("qw4_nvfp4_moe_grouped_gemv<gate_up>");
            if (!s.ok()) {
                return s;
            }
        }
        const dim3 grid_dp(q4::qw4_ceil_div(m.d_model, 8u), grid_tiles);
        if (v10) {
            q4::qw4_nvfp4_moe_grouped_gemv<false, true><<<grid_dp, dim3(256), 0, st>>>(
                m.h, m.w.w_down, m.w.sb_down, m.w.st_down, nullptr, nullptr, nullptr, wsw + L.offsets,
                wsw + L.n_tiles, wsw + L.tile_e, wsw + L.tile_m0, wsw + L.perm, m.weights, m.y, dp);
        } else {
            q4::qw4_nvfp4_moe_grouped_gemv<false><<<grid_dp, dim3(256), 0, st>>>(
                m.h, m.w.w_down, m.w.sb_down, m.w.st_down, nullptr, nullptr, nullptr, wsw + L.offsets,
                wsw + L.n_tiles, wsw + L.tile_e, wsw + L.tile_m0, wsw + L.perm, m.weights, m.y, dp);
        }
        return last_launch("qw4_nvfp4_moe_grouped_gemv<down>");
    }

    const uintptr_t x0          = reinterpret_cast<uintptr_t>(m.x);
    const uintptr_t x1          = x0 + uint64_t(m.rows) * m.d_model * sizeof(uint16_t);
    const uintptr_t y0          = reinterpret_cast<uintptr_t>(m.y);
    const uintptr_t y1          = y0 + P64 * m.d_model * sizeof(uint16_t);
    const bool      y_non_alias = (x1 <= y0 || y1 <= x0);

    if (bm >= kNvfp4MoeTileM32 && m.top_k >= 2u && y_non_alias && hw_fp4_mma_enabled()) {
        const uintptr_t y_aligned = (reinterpret_cast<uintptr_t>(m.y) + 15u) & ~uintptr_t(15u);
        uint32_t* const xq        = reinterpret_cast<uint32_t*>(y_aligned);
        float* const    s_row_in  = reinterpret_cast<float*>(xq + uint64_t(m.rows) * (m.d_model >> 1));
        if (m.d_model <= 512u) {
            q4::qw4_nvfp4_quant_a_3term_w32<32u, false><<<dim3(q4::qw4_ceil_div(m.rows, 8u)), dim3(256), 0, st>>>(
                m.x, m.rows, m.d_model, xq, s_row_in);
        } else if (m.d_model <= 2048u) {
            q4::qw4_nvfp4_quant_a_3term<32u, false, 128u><<<dim3(m.rows), dim3(128), 0, st>>>(
                m.x, m.rows, m.d_model, xq, s_row_in);
        } else {
            q4::qw4_nvfp4_quant_a_3term<32u, false, 256u><<<dim3(m.rows), dim3(256), 0, st>>>(
                m.x, m.rows, m.d_model, xq, s_row_in);
        }
        {
            const Status s = last_launch("qw4_nvfp4_quant_a_3term<x>");
            if (!s.ok()) {
                return s;
            }
        }
        const dim3 grid_gu(m.d_ff / kNvfp4MoeTileN, grid_tiles);
        if (bm == kNvfp4MoeTileM32) {
            q4::qw4_nvfp4_moe_mma_fp4_preq_bm32<true><<<grid_gu, dim3(256), 0, st>>>(
                xq, s_row_in, m.w.w_gate, m.w.sb_gate, m.w.st_gate, m.w.w_up, m.w.sb_up, m.w.st_up, wsw + L.offsets,
                wsw + L.n_tiles, wsw + L.tile_e, wsw + L.tile_m0, wsw + L.perm, nullptr, m.h, gp);
        } else {
            q4::qw4_nvfp4_moe_mma_fp4_preq_bm64<true><<<grid_gu, dim3(256), 0, st>>>(
                xq, s_row_in, m.w.w_gate, m.w.sb_gate, m.w.st_gate, m.w.w_up, m.w.sb_up, m.w.st_up, wsw + L.offsets,
                wsw + L.n_tiles, wsw + L.tile_e, wsw + L.tile_m0, wsw + L.perm, nullptr, m.h, gp);
        }
        {
            const Status s = last_launch("qw4_nvfp4_moe_mma_fp4_preq<gate_up>");
            if (!s.ok()) {
                return s;
            }
        }
        if (bm == kNvfp4MoeTileM32 && !m.preserve_h && m.n_experts <= 64u && m.d_ff <= 4096u) {
            uint32_t* const hq = reinterpret_cast<uint32_t*>(m.h);
            if (m.d_ff <= 512u) {
                q4::qw4_nvfp4_quant_a_3term_w32<32u, true><<<dim3(q4::qw4_ceil_div(P, 8u)), dim3(256), 0, st>>>(
                    m.h, P, m.d_ff, hq, nullptr);
            } else if (m.d_ff <= 2048u) {
                q4::qw4_nvfp4_quant_a_3term<32u, true, 128u><<<dim3(P), dim3(128), 0, st>>>(
                    m.h, P, m.d_ff, hq, nullptr);
            } else {
                q4::qw4_nvfp4_quant_a_3term<32u, true, 256u><<<dim3(P), dim3(256), 0, st>>>(
                    m.h, P, m.d_ff, hq, nullptr);
            }
            {
                const Status s = last_launch("qw4_nvfp4_quant_a_3term<h>");
                if (!s.ok()) {
                    return s;
                }
            }
            const dim3 grid_dp(q4::qw4_ceil_div(m.d_model, 128u), grid_tiles);
            q4::qw4_nvfp4_moe_mma_fp4_preq_bm32<false><<<grid_dp, dim3(256), 0, st>>>(
                hq, nullptr, m.w.w_down, m.w.sb_down, m.w.st_down, nullptr, nullptr, nullptr, wsw + L.offsets,
                wsw + L.n_tiles, wsw + L.tile_e, wsw + L.tile_m0, wsw + L.perm, m.weights, m.y, dp);
            {
                const Status s = last_launch("qw4_nvfp4_moe_mma_fp4_preq<down>");
                if (!s.ok()) {
                    return s;
                }
            }
        } else {
            const Status s = launch_mma_for_bm<false>(st, bm, m.d_model / kNvfp4MoeTileN, grid_tiles, m.h, m.w.w_down,
                                                      m.w.sb_down, m.w.st_down, nullptr, nullptr, nullptr,
                                                      wsw + L.offsets, wsw + L.n_tiles, wsw + L.tile_e, wsw + L.tile_m0,
                                                      wsw + L.perm, m.weights, m.y, dp);
            if (!s.ok()) {
                return s;
            }
        }
        q4::qw4_nvfp4_moe_zero_invalid_y<<<dim3(pb), dim3(256), 0, st>>>(m.ids, P, m.n_experts, m.y, m.d_model);
        return last_launch("qw4_nvfp4_moe_zero_invalid_y");
    }

    {
        const Status s = launch_mma_for_bm<true>(st, bm, m.d_ff / kNvfp4MoeTileN, grid_tiles, m.x, m.w.w_gate,
                                                m.w.sb_gate, m.w.st_gate, m.w.w_up, m.w.sb_up, m.w.st_up,
                                                wsw + L.offsets, wsw + L.n_tiles, wsw + L.tile_e, wsw + L.tile_m0,
                                                wsw + L.perm, m.weights, m.h, gp);
        if (!s.ok()) {
            return s;
        }
    }
    return launch_mma_for_bm<false>(st, bm, m.d_model / kNvfp4MoeTileN, grid_tiles, m.h, m.w.w_down, m.w.sb_down,
                                      m.w.st_down, nullptr, nullptr, nullptr, wsw + L.offsets, wsw + L.n_tiles,
                                      wsw + L.tile_e, wsw + L.tile_m0, wsw + L.perm, m.weights, m.y, dp, down_g);
}

Status launch_nvfp4_moe_w4a8_bm64_for_test(void* stream, const Nvfp4GroupLaunch& m, bool gate_up, uint32_t variant,
                                           uint32_t n_group) {
    if (!device_supports_fp8_mma()) {
        return Status::Err(ErrorCode::Unsupported, "launch_nvfp4_moe_w4a8_bm64_for_test: needs sm_89+");
    }
    const uint32_t k        = gate_up ? m.d_model : m.d_ff;
    const uint32_t n        = gate_up ? m.d_ff : m.d_model;
    const uint64_t P64      = uint64_t(m.rows) * m.top_k;
    const bool     shape_ok = k != 0u && (k % kNvfp4MoeTileK) == 0u && n != 0u && (n % 8u) == 0u && m.rows != 0u &&
                          m.top_k != 0u && m.n_experts != 0u && P64 <= 0xFFFFFFFFull && m.ws != nullptr;
    const bool var_ok = variant == kNvfp4W4a8Baseline ||
                        (variant == kNvfp4W4a8RawRing &&
                         w4a8_ring_scales_ok(gate_up ? m.w.sb_gate : m.w.sb_down, m.w.sb_up, gate_up)) ||
                        (variant == kNvfp4W4a8DownAres && !gate_up && ares_k_ok(k)); // v0.24.0: k == 256 too
    if (!shape_ok || !var_ok) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_nvfp4_moe_w4a8_bm64_for_test: bad shape / variant");
    }
    const cudaStream_t  st  = as_stream(stream);
    const Nvfp4WsLayout L   = nvfp4_ws_layout(m.rows, m.top_k, m.n_experts);
    const uint32_t      P   = static_cast<uint32_t>(P64);
    uint32_t*           wsw = static_cast<uint32_t*>(m.ws);
    {
        const cudaError_t ce = cudaMemsetAsync(wsw + L.counts, 0, uint64_t(2u) * m.n_experts * 4u, st);
        if (ce != cudaSuccess) {
            return cuda_status(ce, "launch_nvfp4_moe_w4a8_bm64_for_test: cudaMemsetAsync(counts)");
        }
    }
    const uint32_t pb = q4::qw4_ceil_div(P, 256u);
    q4::qw4_nvfp4_moe_count<<<dim3(pb), dim3(256), 0, st>>>(m.ids, P, m.n_experts, wsw + L.counts, m.y, m.d_model);
    {
        const Status s = last_launch("qw4_nvfp4_moe_count");
        if (!s.ok()) {
            return s;
        }
    }
    // BM = 64 tiles regardless of rows (nvfp4_ws_layout's tile bound for any rows covers BM = 64).
    const uint32_t grid_tiles = static_cast<uint32_t>(nvfp4_tile_bound(P64, m.n_experts, kNvfp4MoeTileM));
    q4::qw4_nvfp4_moe_scan<<<dim3(1), dim3(32), 0, st>>>(wsw + L.counts, m.n_experts, kNvfp4MoeTileM, wsw + L.offsets,
                                                         wsw + L.n_tiles, wsw + L.tile_e, wsw + L.tile_m0);
    {
        const Status s = last_launch("qw4_nvfp4_moe_scan");
        if (!s.ok()) {
            return s;
        }
    }
    q4::qw4_nvfp4_moe_scatter<<<dim3(pb), dim3(256), 0, st>>>(m.ids, P, m.n_experts, wsw + L.offsets, wsw + L.cursor,
                                                              wsw + L.perm);
    {
        const Status s = last_launch("qw4_nvfp4_moe_scatter");
        if (!s.ok()) {
            return s;
        }
    }
    q4::Qw4Nvfp4MmaParams p{};
    p.top_k     = m.top_k;
    p.k_dim     = k;
    p.n_dim     = n;
    p.a_stride  = k;
    p.w4a8_fast = w4a8_fast_enabled() ? 1u : 0u; // == launch_nvfp4_moe_experts_mma
    if (gate_up) {
        return launch_w4a8_bm64<true>(st, variant, n_group, grid_tiles, m.x, m.w.w_gate, m.w.sb_gate, m.w.st_gate,
                                      m.w.w_up, m.w.sb_up, m.w.st_up, wsw + L.offsets, wsw + L.n_tiles,
                                      wsw + L.tile_e, wsw + L.tile_m0, wsw + L.perm, m.weights, m.h, p);
    }
    return launch_w4a8_bm64<false>(st, variant, n_group, grid_tiles, m.h, m.w.w_down, m.w.sb_down, m.w.st_down,
                                   nullptr, nullptr, nullptr, wsw + L.offsets, wsw + L.n_tiles, wsw + L.tile_e,
                                   wsw + L.tile_m0, wsw + L.perm, m.weights, m.y, p);
}

// v0.20.0 staged E4M3 x bytes for the V2 gate_up: xq [rows, d_model] + xs [rows, d_model / 64] FP32.
uint64_t nvfp4_moe_w4a8_v2_scratch_bytes(uint32_t rows, uint32_t d_model) noexcept {
    return uint64_t(rows) * d_model + uint64_t(rows) * (d_model / kNvfp4MoeTileK) * 4u;
}

uint64_t nvfp4_moe_w4a8_v2_launches_for_test() noexcept {
    return g_w4a8_v2_launches.load(std::memory_order_relaxed);
}

// Test-only (v0.20.0): the V2 W4A8 gate_up (A = m.x [rows, d_model] -> m.h [P, d_ff]) for ANY rows, env flags ignored
// except STATOR_NO_V11_W4A8_FAST (read exactly as launch_nvfp4_moe_experts_mma does): memset + count (zeroes the m.y
// rows [P, d_model] of invalid expert ids) + scan with tile_m = 64 (== launch_nvfp4_moe_w4a8_bm64_for_test) + scatter
// + x staging into `scratch` (16-B aligned, >= nvfp4_moe_w4a8_v2_scratch_bytes(rows, d_model)) + ring_bm64_v2.
// Unsupported without FP8 MMA (sm_89+); InvalidArgument for d_model % 64 != 0, d_ff % 8 != 0, empty shapes, block
// scales not 4-byte aligned, or a bad scratch. m.ws: nvfp4_group_ws_bytes(rows, top_k, n_experts).
Status launch_nvfp4_moe_w4a8_v2_for_test(void* stream, const Nvfp4GroupLaunch& m, void* scratch,
                                         uint64_t scratch_bytes) {
    if (!device_supports_fp8_mma()) {
        return Status::Err(ErrorCode::Unsupported, "launch_nvfp4_moe_w4a8_v2_for_test: needs sm_89+");
    }
    const uint32_t k        = m.d_model;
    const uint32_t n        = m.d_ff;
    const uint64_t P64      = uint64_t(m.rows) * m.top_k;
    const bool     shape_ok = k != 0u && (k % kNvfp4MoeTileK) == 0u && n != 0u && (n % 8u) == 0u && m.rows != 0u &&
                          m.top_k != 0u && m.n_experts != 0u && P64 <= 0xFFFFFFFFull && m.ws != nullptr;
    const bool     align_ok = w4a8_ring_scales_ok(m.w.sb_gate, m.w.sb_up, true);
    const bool     scr_ok   = scratch != nullptr && (reinterpret_cast<uintptr_t>(scratch) & 15u) == 0u &&
                        scratch_bytes >= nvfp4_moe_w4a8_v2_scratch_bytes(m.rows, k);
    if (!shape_ok || !align_ok || !scr_ok) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "launch_nvfp4_moe_w4a8_v2_for_test: bad shape / scales not 4-byte aligned / scratch");
    }
    const cudaStream_t  st  = as_stream(stream);
    const Nvfp4WsLayout L   = nvfp4_ws_layout(m.rows, m.top_k, m.n_experts);
    const uint32_t      P   = static_cast<uint32_t>(P64);
    uint32_t*           wsw = static_cast<uint32_t*>(m.ws);
    {
        const Status s = group_pairs_for_test(st, m, P, kNvfp4MoeTileM, L, wsw, "launch_nvfp4_moe_w4a8_v2_for_test");
        if (!s.ok()) {
            return s;
        }
    }
    const uint32_t grid_tiles = static_cast<uint32_t>(nvfp4_tile_bound(P64, m.n_experts, kNvfp4MoeTileM));
    q4::Qw4Nvfp4MmaParams p{};
    p.top_k     = m.top_k;
    p.k_dim     = k;
    p.n_dim     = n;
    p.a_stride  = k;
    p.w4a8_fast = w4a8_fast_enabled() ? 1u : 0u; // == launch_nvfp4_moe_experts_mma
    return launch_w4a8_gu_v2(st, grid_tiles, m, static_cast<uint8_t*>(scratch), wsw, L, p);
}

namespace {

// localSizeBytes of one kernel (max-accumulated into *mx); the first failure is kept in *st.
template <typename F> void probe_local_mma(F* fn, const char* name, uint32_t* mx, uint32_t* n, Status* st) {
    if (!st->ok()) {
        return;
    }
    cudaFuncAttributes fa{};
    const cudaError_t  e = cudaFuncGetAttributes(&fa, fn);
    if (e != cudaSuccess) {
        (void)cudaGetLastError();
        *st = cuda_status(e, name);
        return;
    }
    const uint32_t lb = fa.localSizeBytes > 0xFFFFFFFFull ? 0xFFFFFFFFu : static_cast<uint32_t>(fa.localSizeBytes);
    *mx               = lb > *mx ? lb : *mx;
    ++*n;
}

} // namespace

Status nvfp4_mma_v11_local_bytes_for_test(uint32_t* max_local, uint32_t* n_kernels) {
    uint32_t mx = 0u, n = 0u;
    Status   st = Status::Ok();
    probe_local_mma(q4::qw4_nvfp4_moe_grouped_gemv_v16<true>, "qw4_nvfp4_moe_grouped_gemv_v16<gate_up>", &mx, &n, &st);
    probe_local_mma(q4::qw4_nvfp4_moe_grouped_gemv_v16<false>, "qw4_nvfp4_moe_grouped_gemv_v16<down>", &mx, &n, &st);
    probe_local_mma(q4::qw4_nvfp4_moe_mma_w4a8_bm32<true>, "qw4_nvfp4_moe_mma_w4a8_bm32<gate_up>", &mx, &n, &st);
    probe_local_mma(q4::qw4_nvfp4_moe_mma_w4a8_bm32<false>, "qw4_nvfp4_moe_mma_w4a8_bm32<down>", &mx, &n, &st);
    probe_local_mma(q4::qw4_nvfp4_moe_mma_w4a8_bm64<true>, "qw4_nvfp4_moe_mma_w4a8_bm64<gate_up>", &mx, &n, &st);
    probe_local_mma(q4::qw4_nvfp4_moe_mma_w4a8_bm64<false>, "qw4_nvfp4_moe_mma_w4a8_bm64<down>", &mx, &n, &st);
    probe_local_mma(q4::qw4_nvfp4_moe_grouped_gemv<true, true>, "qw4_nvfp4_moe_grouped_gemv<gate_up, prefetch>", &mx,
                    &n, &st);
    probe_local_mma(q4::qw4_nvfp4_moe_grouped_gemv<false, true>, "qw4_nvfp4_moe_grouped_gemv<down, prefetch>", &mx, &n,
                    &st);
    if (max_local != nullptr) {
        *max_local = mx;
    }
    if (n_kernels != nullptr) {
        *n_kernels = n;
    }
    return st;
}

namespace {

// Resident 256-thread blocks per SM (min-accumulated into *mn); the first failure is kept in *st.
template <typename F> void probe_occupancy_mma(F* fn, const char* name, uint32_t* mn, Status* st) {
    if (!st->ok()) {
        return;
    }
    int               nb = 0;
    const cudaError_t e  = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, fn, 256, 0);
    if (e != cudaSuccess) {
        (void)cudaGetLastError();
        *st = cuda_status(e, name);
        return;
    }
    const uint32_t b = nb > 0 ? static_cast<uint32_t>(nb) : 0u;
    *mn              = b < *mn ? b : *mn;
}

} // namespace

Status nvfp4_mma_v17_local_bytes_for_test(uint32_t* max_local, uint32_t* n_kernels, uint32_t* min_blocks_per_sm) {
    uint32_t mx = 0u, n = 0u, mn = 0xFFFFFFFFu;
    Status   st = Status::Ok();
    probe_local_mma(q4::qw4_nvfp4_moe_mma_w4a8_ring_bm64<true>, "qw4_nvfp4_moe_mma_w4a8_ring_bm64<gate_up>", &mx, &n,
                    &st);
    probe_local_mma(q4::qw4_nvfp4_moe_mma_w4a8_ring_bm64<false>, "qw4_nvfp4_moe_mma_w4a8_ring_bm64<down>", &mx, &n,
                    &st);
    probe_local_mma(q4::qw4_nvfp4_moe_mma_w4a8_down_ares_bm64<q4::kQw4AresK>, "qw4_nvfp4_moe_mma_w4a8_down_ares_bm64",
                    &mx, &n, &st);
    probe_occupancy_mma(q4::qw4_nvfp4_moe_mma_w4a8_ring_bm64<true>, "occupancy ring_bm64<gate_up>", &mn, &st);
    probe_occupancy_mma(q4::qw4_nvfp4_moe_mma_w4a8_ring_bm64<false>, "occupancy ring_bm64<down>", &mn, &st);
    probe_occupancy_mma(q4::qw4_nvfp4_moe_mma_w4a8_down_ares_bm64<q4::kQw4AresK>, "occupancy down_ares_bm64", &mn,
                        &st);
    if (max_local != nullptr) {
        *max_local = mx;
    }
    if (n_kernels != nullptr) {
        *n_kernels = n;
    }
    if (min_blocks_per_sm != nullptr) {
        *min_blocks_per_sm = st.ok() ? mn : 0u;
    }
    return st;
}

namespace {

// numRegs / sharedSizeBytes (static SMEM) of one kernel (max-accumulated); the first failure is kept in *st.
template <typename F> void probe_regs_smem_mma(F* fn, const char* name, uint32_t* regs, uint32_t* smem, Status* st) {
    if (!st->ok()) {
        return;
    }
    cudaFuncAttributes fa{};
    const cudaError_t  e = cudaFuncGetAttributes(&fa, fn);
    if (e != cudaSuccess) {
        (void)cudaGetLastError();
        *st = cuda_status(e, name);
        return;
    }
    const uint32_t r = fa.numRegs > 0 ? static_cast<uint32_t>(fa.numRegs) : 0u;
    const uint32_t s = fa.sharedSizeBytes > 0xFFFFFFFFull ? 0xFFFFFFFFu : static_cast<uint32_t>(fa.sharedSizeBytes);
    *regs            = r > *regs ? r : *regs;
    *smem            = s > *smem ? s : *smem;
}

} // namespace

// Test-only (v0.20.0 `STACK: 0 / LOCAL: 0`, <= 128 registers, <= 48 KiB static SMEM, 2 blocks / SM evidence) over
// qw4_nvfp4_moe_mma_w4a8_ring_bm64_v2 + qw4_nvfp4_w4a8_quant_rows + qw4_nvfp4_moe_mma_w4a8_down_ares_bm64 (the V2
// kernels): max localSizeBytes, max numRegs, max static SMEM (cudaFuncAttributes::sharedSizeBytes), and the minimum
// cudaOccupancyMaxActiveBlocksPerMultiprocessor at 256 threads / 0 dynamic SMEM.
Status nvfp4_mma_v20_w4a8_v2_probe_for_test(uint32_t* max_local, uint32_t* max_regs, uint32_t* max_static_smem,
                                            uint32_t* min_blocks_per_sm, uint32_t* n_kernels) {
    uint32_t mx = 0u, n = 0u, mr = 0u, ms = 0u, mn = 0xFFFFFFFFu;
    Status   st = Status::Ok();
    probe_local_mma(q4::qw4_nvfp4_moe_mma_w4a8_ring_bm64_v2, "qw4_nvfp4_moe_mma_w4a8_ring_bm64_v2", &mx, &n, &st);
    probe_local_mma(q4::qw4_nvfp4_w4a8_quant_rows, "qw4_nvfp4_w4a8_quant_rows", &mx, &n, &st);
    probe_local_mma(q4::qw4_nvfp4_moe_mma_w4a8_down_ares_bm64<q4::kQw4AresK>, "qw4_nvfp4_moe_mma_w4a8_down_ares_bm64",
                    &mx, &n, &st);
    probe_regs_smem_mma(q4::qw4_nvfp4_moe_mma_w4a8_ring_bm64_v2, "regs ring_bm64_v2", &mr, &ms, &st);
    probe_regs_smem_mma(q4::qw4_nvfp4_w4a8_quant_rows, "regs quant_rows", &mr, &ms, &st);
    probe_regs_smem_mma(q4::qw4_nvfp4_moe_mma_w4a8_down_ares_bm64<q4::kQw4AresK>, "regs down_ares_bm64", &mr, &ms,
                        &st);
    probe_occupancy_mma(q4::qw4_nvfp4_moe_mma_w4a8_down_ares_bm64<q4::kQw4AresK>, "occupancy down_ares_bm64", &mn,
                        &st);
    probe_occupancy_mma(q4::qw4_nvfp4_moe_mma_w4a8_ring_bm64_v2, "occupancy ring_bm64_v2", &mn, &st);
    probe_occupancy_mma(q4::qw4_nvfp4_w4a8_quant_rows, "occupancy quant_rows", &mn, &st);
    if (max_local != nullptr) {
        *max_local = mx;
    }
    if (max_regs != nullptr) {
        *max_regs = mr;
    }
    if (max_static_smem != nullptr) {
        *max_static_smem = ms;
    }
    if (min_blocks_per_sm != nullptr) {
        *min_blocks_per_sm = st.ok() ? mn : 0u;
    }
    if (n_kernels != nullptr) {
        *n_kernels = n;
    }
    return st;
}

// ---------------------------------------------------------------------------------------------------------------
// v0.22.0 test hooks (declared in qw4_nvfp4_dispatch.hpp).
// ---------------------------------------------------------------------------------------------------------------
uint64_t nvfp4_moe_v22_mxf4_launches_for_test() noexcept {
    return g_v22_mxf4_launches.load(std::memory_order_relaxed);
}

Status launch_nvfp4_mxf4_quant_v22_for_test(void* stream, const uint16_t* x, uint32_t rows, uint32_t k_dim,
                                            uint32_t terms, void* out) {
    if (!device_supports_hw_fp4_mma()) {
        return Status::Err(ErrorCode::Unsupported, "launch_nvfp4_mxf4_quant_v22_for_test: needs sm_120+");
    }
    if (rows == 0u || k_dim == 0u || (k_dim % kNvfp4MoeTileK) != 0u || terms < 1u || terms > kV22Mxf4MaxTerms ||
        !v22_aligned(x, 16u) || !v22_aligned(out, 16u)) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_nvfp4_mxf4_quant_v22_for_test: bad shape / alignment");
    }
    return launch_v22_quant(as_stream(stream), terms, x, rows, k_dim, v22_planar_rows(out, rows, k_dim, terms));
}

// Test-only (v0.22.0): one V22 projection for ANY rows (see qw4_nvfp4_dispatch.hpp). Every precondition is checked
// BEFORE the first launch (InvalidArgument / Unsupported => nothing written).
Status launch_nvfp4_moe_v22_mxf4_for_test(void* stream, const Nvfp4GroupLaunch& m, bool gate_up, uint32_t terms,
                                          uint32_t down_variant, void* scratch, uint64_t scratch_bytes) {
    if (!device_supports_hw_fp4_mma()) {
        return Status::Err(ErrorCode::Unsupported, "launch_nvfp4_moe_v22_mxf4_for_test: needs sm_120+");
    }
    const uint32_t k        = gate_up ? m.d_model : m.d_ff;
    const uint32_t n        = gate_up ? m.d_ff : m.d_model;
    const uint64_t P64      = uint64_t(m.rows) * m.top_k;
    const bool     shape_ok = k != 0u && (k % kNvfp4MoeTileK) == 0u && n != 0u && (n % 8u) == 0u && m.rows != 0u &&
                          m.top_k != 0u && m.n_experts != 0u && P64 <= 0xFFFFFFFFull && m.ws != nullptr &&
                          terms >= 1u && terms <= kV22Mxf4MaxTerms && m.ids != nullptr && m.y != nullptr &&
                          (gate_up || m.weights != nullptr);
    const bool     var_ok   = gate_up || down_variant == kNvfp4V22DownRing || down_variant == kNvfp4V22DownInPlace ||
                        (down_variant == kNvfp4V22DownAres && ares_k_ok(k) && terms <= 2u); // v0.24.0: K == 256 too
    const bool     align_ok = v22_weights_ok(m, gate_up, !gate_up) && v22_aligned(m.h, 16u) &&
                          (!gate_up || v22_aligned(m.x, 16u));
    const bool     need_scr = gate_up || down_variant != kNvfp4V22DownInPlace;
    const uint64_t scr_need = nvfp4_moe_v22_mxf4_scratch_bytes(gate_up ? m.rows : static_cast<uint32_t>(P64), k, terms);
    const bool     scr_ok   = !need_scr || (v22_aligned(scratch, 16u) && scratch_bytes >= scr_need);
    if (!shape_ok || !var_ok || !align_ok || !scr_ok) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "launch_nvfp4_moe_v22_mxf4_for_test: bad shape / terms / variant / alignment / scratch");
    }
    const cudaStream_t  st  = as_stream(stream);
    const Nvfp4WsLayout L   = nvfp4_ws_layout(m.rows, m.top_k, m.n_experts);
    const uint32_t      P   = static_cast<uint32_t>(P64);
    uint32_t*           wsw = static_cast<uint32_t*>(m.ws);
    {
        const Status s = group_pairs_for_test(st, m, P, kNvfp4MoeTileM, L, wsw, "launch_nvfp4_moe_v22_mxf4_for_test");
        if (!s.ok()) {
            return s;
        }
    }
    const uint32_t        grid_tiles = static_cast<uint32_t>(nvfp4_tile_bound(P64, m.n_experts, kNvfp4MoeTileM));
    q4::Qw4Nvfp4MmaParams p{};
    p.top_k     = m.top_k;
    p.k_dim     = k;
    p.n_dim     = n;
    p.a_stride  = k;
    p.w4a8_fast = 0u; // unused by the V22 kernels
    if (gate_up) {
        const q4::Qw4Mxf4Rows xa = v22_planar_rows(scratch, m.rows, k, terms);
        const Status          s  = launch_v22_quant(st, terms, m.x, m.rows, k, xa);
        if (!s.ok()) {
            return s;
        }
        return launch_v22_ring<true>(st, terms, grid_tiles, xa, m, wsw, L, p);
    }
    const bool            in_place = (down_variant == kNvfp4V22DownInPlace);
    const q4::Qw4Mxf4Rows ha = in_place ? v22_inplace_rows(m.h, k, terms) : v22_planar_rows(scratch, P, k, terms);
    {
        const Status s = launch_v22_quant(st, terms, m.h, P, k, ha);
        if (!s.ok()) {
            return s;
        }
    }
    const bool ares = (down_variant == kNvfp4V22DownAres) ||
                      (in_place && ares_k_ok(k) && terms <= 2u); // == the production choice in place (flags ignored)
    return ares ? launch_v22_ares(st, terms, grid_tiles, ha, m, wsw, L, p)
                : launch_v22_ring<false>(st, terms, grid_tiles, ha, m, wsw, L, p);
}

namespace {

// All three probes of one kernel (first failure kept in *st).
template <typename F>
void probe_v22_mma(F* fn, const char* name, uint32_t* mx, uint32_t* n, uint32_t* mr, uint32_t* ms, uint32_t* mn,
                   Status* st) {
    probe_local_mma(fn, name, mx, n, st);
    probe_regs_smem_mma(fn, name, mr, ms, st);
    probe_occupancy_mma(fn, name, mn, st);
}

} // namespace

// Test-only (v0.22.0): STACK / LOCAL / registers / static SMEM / occupancy of every V22 kernel instantiation.
Status nvfp4_mma_v22_mxf4_probe_for_test(uint32_t* max_local, uint32_t* max_regs, uint32_t* max_static_smem,
                                         uint32_t* min_blocks_per_sm, uint32_t* n_kernels) {
    uint32_t mx = 0u, n = 0u, mr = 0u, ms = 0u, mn = 0xFFFFFFFFu;
    Status   st = Status::Ok();
    probe_v22_mma(q4::qw4_nvfp4_mxf4_quant_rows_v22<1u>, "qw4_nvfp4_mxf4_quant_rows_v22<1>", &mx, &n, &mr, &ms, &mn,
                  &st);
    probe_v22_mma(q4::qw4_nvfp4_mxf4_quant_rows_v22<2u>, "qw4_nvfp4_mxf4_quant_rows_v22<2>", &mx, &n, &mr, &ms, &mn,
                  &st);
    probe_v22_mma(q4::qw4_nvfp4_mxf4_quant_rows_v22<3u>, "qw4_nvfp4_mxf4_quant_rows_v22<3>", &mx, &n, &mr, &ms, &mn,
                  &st);
    probe_v22_mma(q4::qw4_nvfp4_moe_mma_fp4_ring_bm64_v22<true, 1u>, "ring_bm64_v22<gate_up, 1>", &mx, &n, &mr, &ms,
                  &mn, &st);
    probe_v22_mma(q4::qw4_nvfp4_moe_mma_fp4_ring_bm64_v22<true, 2u>, "ring_bm64_v22<gate_up, 2>", &mx, &n, &mr, &ms,
                  &mn, &st);
    probe_v22_mma(q4::qw4_nvfp4_moe_mma_fp4_ring_bm64_v22<true, 3u>, "ring_bm64_v22<gate_up, 3>", &mx, &n, &mr, &ms,
                  &mn, &st);
    probe_v22_mma(q4::qw4_nvfp4_moe_mma_fp4_ring_bm64_v22<false, 1u>, "ring_bm64_v22<down, 1>", &mx, &n, &mr, &ms,
                  &mn, &st);
    probe_v22_mma(q4::qw4_nvfp4_moe_mma_fp4_ring_bm64_v22<false, 2u>, "ring_bm64_v22<down, 2>", &mx, &n, &mr, &ms,
                  &mn, &st);
    probe_v22_mma(q4::qw4_nvfp4_moe_mma_fp4_ring_bm64_v22<false, 3u>, "ring_bm64_v22<down, 3>", &mx, &n, &mr, &ms,
                  &mn, &st);
    probe_v22_mma(q4::qw4_nvfp4_moe_mma_fp4_down_ares_bm64_v22<1u, q4::kQw4AresK>, "down_ares_bm64_v22<1>", &mx, &n,
                  &mr, &ms, &mn, &st);
    probe_v22_mma(q4::qw4_nvfp4_moe_mma_fp4_down_ares_bm64_v22<2u, q4::kQw4AresK>, "down_ares_bm64_v22<2>", &mx, &n,
                  &mr, &ms, &mn, &st);
    if (max_local != nullptr) {
        *max_local = mx;
    }
    if (max_regs != nullptr) {
        *max_regs = mr;
    }
    if (max_static_smem != nullptr) {
        *max_static_smem = ms;
    }
    if (min_blocks_per_sm != nullptr) {
        *min_blocks_per_sm = st.ok() ? mn : 0u;
    }
    if (n_kernels != nullptr) {
        *n_kernels = n;
    }
    return st;
}

// Test-only (v0.24.0 `STACK: 0 / LOCAL: 0`, <= 128 registers, <= 48 KiB static SMEM, >= 2 blocks / SM evidence) over
// the K = 256 (TP = 2) A-resident instantiations: down_ares_bm64_v22<1 | 2, 256> + w4a8_down_ares_bm64<256> (3 kernels;
// the K = 512 ones stay in the v0.17 / v0.20 / v0.22 probes). max_static_smem is the K = 256 maximum (32,768 B).
Status nvfp4_mma_v24_probe_for_test(uint32_t* max_local, uint32_t* max_regs, uint32_t* max_static_smem,
                                    uint32_t* min_blocks_per_sm, uint32_t* n_kernels) {
    uint32_t mx = 0u, n = 0u, mr = 0u, ms = 0u, mn = 0xFFFFFFFFu;
    Status   st = Status::Ok();
    probe_v22_mma(q4::qw4_nvfp4_moe_mma_fp4_down_ares_bm64_v22<1u, q4::kQw4AresKTp2>, "down_ares_bm64_v22<1, 256>",
                  &mx, &n, &mr, &ms, &mn, &st);
    probe_v22_mma(q4::qw4_nvfp4_moe_mma_fp4_down_ares_bm64_v22<2u, q4::kQw4AresKTp2>, "down_ares_bm64_v22<2, 256>",
                  &mx, &n, &mr, &ms, &mn, &st);
    probe_v22_mma(q4::qw4_nvfp4_moe_mma_w4a8_down_ares_bm64<q4::kQw4AresKTp2>, "w4a8_down_ares_bm64<256>", &mx, &n,
                  &mr, &ms, &mn, &st);
    if (max_local != nullptr) {
        *max_local = mx;
    }
    if (max_regs != nullptr) {
        *max_regs = mr;
    }
    if (max_static_smem != nullptr) {
        *max_static_smem = ms;
    }
    if (min_blocks_per_sm != nullptr) {
        *min_blocks_per_sm = st.ok() ? mn : 0u;
    }
    if (n_kernels != nullptr) {
        *n_kernels = n;
    }
    return st;
}

Status launch_nvfp4_dequant_probe(void* stream, const void* wpacks, const uint16_t* sb_pairs, uint32_t n_pairs,
                                  uint16_t* out_bf16, uint16_t* out_scalar_bf16) {
    if (n_pairs == 0u) {
        return Status::Ok();
    }
    const cudaStream_t st = as_stream(stream);
    const uint32_t     nb = q4::qw4_ceil_div(n_pairs, 128u);
    q4::qw4_nvfp4_dequant_probe<<<dim3(nb), dim3(128), 0, st>>>(
        static_cast<const uint4*>(wpacks), sb_pairs, n_pairs, reinterpret_cast<uint4*>(out_bf16),
        reinterpret_cast<uint4*>(out_scalar_bf16));
    return last_launch("qw4_nvfp4_dequant_probe");
}

Status launch_nvfp4_dequant_to_fp8_row(void* stream, const uint8_t* w, const uint8_t* s_block, const float* s_tensor,
                                       float tensor_scale, uint32_t n, uint32_t k, uint8_t* w_fp8, float* row_scale) {
    if (n == 0u || k == 0u) {
        return Status::Ok();
    }
    q4::qw4_nvfp4_dequant_to_fp8_row<<<dim3(q4::qw4_ceil_div(n, 8u)), dim3(256), 0, as_stream(stream)>>>(
        w, s_block, s_tensor, tensor_scale, n, k, w_fp8, row_scale);
    return last_launch("qw4_nvfp4_dequant_to_fp8_row");
}

bool device_supports_hw_fp4_mma() noexcept {
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) {
        (void)cudaGetLastError();
        return false;
    }
    static constexpr int    kMaxCachedDevs = 16;
    static std::atomic<int> s_major_plus_one[kMaxCachedDevs]{};
    if (dev < kMaxCachedDevs) {
        const int cached = s_major_plus_one[dev].load(std::memory_order_relaxed);
        if (cached > 0) {
            return (cached - 1) >= 12;
        }
    }
    int maj = 0;
    if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    if (dev < kMaxCachedDevs) {
        s_major_plus_one[dev].store(maj + 1, std::memory_order_relaxed);
    }
    return maj >= 12;
}

Status launch_nvfp4_mxf4_mma_probe(void* stream, uint32_t n_cases, const uint32_t* a_frags, const uint32_t* b_frags,
                                   const uint32_t* sa_regs, const uint32_t* sb_regs, const float* c_frags,
                                   float* d_frags) {
    if (n_cases == 0u) {
        return Status::Ok();
    }
    if (!device_supports_hw_fp4_mma()) {
        return Status::Err(ErrorCode::Unsupported, "mxf4nvf4 MMA probe requires sm_120+");
    }
    const cudaStream_t st = as_stream(stream);
    q4::qw4_nvfp4_mxf4_mma_probe<<<dim3(n_cases), dim3(32), 0, st>>>(n_cases, a_frags, b_frags, sa_regs, sb_regs,
                                                                     c_frags, d_frags);
    return last_launch("qw4_nvfp4_mxf4_mma_probe");
}

} // namespace stator::qwen4::nvfp4::detail
