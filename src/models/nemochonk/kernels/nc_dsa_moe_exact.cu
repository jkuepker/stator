// src/models/nemochonk/kernels/nc_dsa_moe_exact.cu — NemoChonk (`nc_*`) IEEE-strict CUDA (`sm_121a`) kernels for:
//   * Clamped ReLU^2 (`nc_clamped_relu2_bf16`)
//   * Sigmoid / logit-bias Top-K MoE Router (`nc_moe_router_topk`)
//   * OCP MXFP4 (E2M1 + UE8M0 block-32) Dequant (`nc_mxfp4_dequant_to_f32`)
//   * OCP MXFP4 Shortcut Latent MoE — rows-exact SIMT (`nc_mxfp4_moe_forward`) & small-M dedup (`nc_mxfp4_moe_small_dedup`)
//   * Paged DSA KV + Indexer-K Write, BF16 & FP8 E4M3FN (`nc_dsa_kv_cache_write`)
//   * Causal Lightning Indexer + exact MSB-first radix Top-K (`nc_dsa_indexer_topk`)
//   * Sparse / Dense MQA & fixed S=16 Split-K Decode MQA (`nc_dsa_sparse_mqa`, `nc_dsa_sparse_mqa_splitk`)
//
// IEEE-strict TU (`*_exact.cu`, CudaBlackwell.cmake: `--ftz=false --prec-div=true --prec-sqrt=true`):
//   * ZERO `__expf`, ZERO `__tanhf`, ZERO float atomics, ZERO `tcgen05` / TMEM.
//   * Explicit `__fadd_rn` / `__fmul_rn` for uncontracted ops and explicit `fmaf` for fused ops.
//   * `STACK:0 LOCAL:0` across every kernel (all local register arrays indexed strictly by compile-time unrolled indices).

#include "nc_dsa_moe.hpp"
#include "nc_dsa_gdp_prefill.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <string>

namespace stator::nemochonk {
namespace {

inline constexpr uint32_t kWarp     = 32u;
inline constexpr unsigned kFullMask = 0xFFFFFFFFu;
inline constexpr uint32_t kNoIdx    = 0xFFFFFFFFu;

// =====================================================================================================================
// Device helpers (IEEE-strict, STACK:0 LOCAL:0)
// =====================================================================================================================
__device__ __forceinline__ uint32_t nc_lane() {
    return threadIdx.x & (kWarp - 1u);
}

__device__ __forceinline__ float nc_inf() {
    return __uint_as_float(0x7F800000u);
}

__device__ __forceinline__ uint32_t nc_xor_u(uint32_t v, uint32_t m) {
    return __shfl_xor_sync(kFullMask, v, static_cast<int>(m));
}

__device__ __forceinline__ float nc_xor_f(float v, uint32_t m) {
    return __shfl_xor_sync(kFullMask, v, static_cast<int>(m));
}

__device__ __forceinline__ float nc_warp_sum(float v) {
#pragma unroll
    for (uint32_t m = 16u; m >= 1u; m >>= 1u) {
        v = __fadd_rn(v, __shfl_xor_sync(kFullMask, v, static_cast<int>(m)));
    }
    return v;
}

__device__ __forceinline__ uint32_t nc_warp_incl_scan(uint32_t v) {
    const uint32_t lane = nc_lane();
#pragma unroll
    for (uint32_t d = 1u; d < kWarp; d <<= 1u) {
        const uint32_t o = __shfl_up_sync(kFullMask, v, d);
        if (lane >= d) v += o;
    }
    return v;
}

// BF16 <-> F32 (BF16 stored as raw uint16 bits).
__device__ __forceinline__ float nc_bf16_lo(uint32_t u) {
    return __uint_as_float(u << 16);
}
__device__ __forceinline__ float nc_bf16_hi(uint32_t u) {
    return __uint_as_float(u & 0xFFFF0000u);
}
__device__ __forceinline__ float nc_bf16(uint16_t b) {
    return __uint_as_float(uint32_t(b) << 16);
}

__device__ __forceinline__ uint16_t nc_f2bf16(float f) {
    const uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u); // quiet NaN
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);                   // IEEE RNE
}

template <uint32_t kN>
__device__ __forceinline__ void nc_load_bf16(const uint16_t* p, float (&f)[kN]) {
    if constexpr (kN == 8u) {
        const uint4 u = *reinterpret_cast<const uint4*>(p);
        f[0] = nc_bf16_lo(u.x); f[1] = nc_bf16_hi(u.x);
        f[2] = nc_bf16_lo(u.y); f[3] = nc_bf16_hi(u.y);
        f[4] = nc_bf16_lo(u.z); f[5] = nc_bf16_hi(u.z);
        f[6] = nc_bf16_lo(u.w); f[7] = nc_bf16_hi(u.w);
    } else {
        static_assert(kN == 4u, "nc_load_bf16: 4 or 8 elements");
        const uint2 u = *reinterpret_cast<const uint2*>(p);
        f[0] = nc_bf16_lo(u.x); f[1] = nc_bf16_hi(u.x);
        f[2] = nc_bf16_lo(u.y); f[3] = nc_bf16_hi(u.y);
    }
}

// OCP E2M1 nibble -> F32 without a LUT (register-only, exact across all 16 codes including -0.0f).
// LUT: {0, 0.5, 1, 1.5, 2, 3, 4, 6, -0, -0.5, -1, -1.5, -2, -3, -4, -6}.
__device__ __forceinline__ float nc_e2m1(uint32_t nib) {
    const uint32_t mag  = nib & 7u;
    const uint32_t bits = (mag >= 2u) ? ((mag + 252u) << 22) : ((mag == 1u) ? 0x3F000000u : 0u);
    return __uint_as_float(bits | ((nib & 8u) << 28));
}

// UE8M0 scale taken literally: bit_cast<float>(u8 << 23) (u8=0 -> 0.0f, u8=255 -> +inf).
__device__ __forceinline__ float nc_ue8m0(uint32_t u8) {
    return __uint_as_float(u8 << 23);
}

// ---- FP8 E4M3FN (OCP) KV storage helpers: storage ONLY. Attention math stays FP32 on dequantized values. -------------
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 890
__device__ __forceinline__ float nc_fp8_sw(uint32_t b) {
    const uint32_t s = (b & 0x80u) << 24;
    const uint32_t e = (b >> 3) & 0xFu;
    const uint32_t m = b & 7u;
    if (e == 0xFu && m == 7u) return __uint_as_float(0x7FC00000u);
    if (e == 0u) {
        const float v = __fmul_rn(static_cast<float>(m), 0.001953125f); // m * 2^-9
        return s != 0u ? -v : v;
    }
    return __uint_as_float(s | ((e + 120u) << 23) | (m << 20));
}
#endif

// 4 E4M3FN bytes (one uint32) -> 4 exact F32 (hardware cvt.rn.f16x2.e4m3x2 on sm_89+ / sm_121a).
__device__ __forceinline__ void nc_fp8x4(uint32_t w, float& f0, float& f1, float& f2, float& f3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t h01, h23;
    const uint16_t lo = static_cast<uint16_t>(w & 0xFFFFu);
    const uint16_t hi = static_cast<uint16_t>(w >> 16);
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h01) : "h"(lo));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h23) : "h"(hi));
    const float2 p01 = __half22float2(*reinterpret_cast<const __half2*>(&h01));
    const float2 p23 = __half22float2(*reinterpret_cast<const __half2*>(&h23));
    f0 = p01.x;
    f1 = p01.y;
    f2 = p23.x;
    f3 = p23.y;
#else
    f0 = nc_fp8_sw(w & 0xFFu);
    f1 = nc_fp8_sw((w >> 8) & 0xFFu);
    f2 = nc_fp8_sw((w >> 16) & 0xFFu);
    f3 = nc_fp8_sw(w >> 24);
#endif
}

// Exact OCP FP8 E4M3FN encode from FP32 (IEEE RNE, saturating clamp at +-448.0f, NaN -> 0x7F).
__device__ __forceinline__ uint8_t nc_f32_to_e4m3fn(float f) {
    const uint32_t u    = __float_as_uint(f);
    const uint32_t sign = (u >> 24) & 0x80u;
    const uint32_t mag  = u & 0x7FFFFFFFu;
    if (mag > 0x7F800000u) return 0x7Fu;
    if (mag >= 0x43E00000u) return static_cast<uint8_t>(sign | 0x7Eu);
    if (mag <= 0x3A800000u) return static_cast<uint8_t>(sign);
    if (mag < 0x3C800000u) {
        const uint32_t exp   = mag >> 23;
        const uint32_t mant  = (mag & 0x7FFFFFu) | 0x800000u;
        const uint32_t shift = 141u - exp; // in [21, 24]
        uint32_t       q     = mant >> shift;
        const uint32_t rem   = mant & ((1u << shift) - 1u);
        const uint32_t half  = 1u << (shift - 1u);
        if (rem > half || (rem == half && (q & 1u) != 0u)) ++q;
        return static_cast<uint8_t>(sign | q);
    }
    const uint32_t lsb     = (mag >> 20) & 1u;
    const uint32_t rounded = (mag - (120u << 23)) + 0x7FFFFu + lsb;
    const uint32_t code    = rounded >> 20;
    return static_cast<uint8_t>(sign | code);
}

__device__ __forceinline__ uint32_t nc_pack_fp8x4(float a, float b, float c, float d) {
    const uint32_t b0 = nc_f32_to_e4m3fn(fminf(fmaxf(a, -448.0f), 448.0f));
    const uint32_t b1 = nc_f32_to_e4m3fn(fminf(fmaxf(b, -448.0f), 448.0f));
    const uint32_t b2 = nc_f32_to_e4m3fn(fminf(fmaxf(c, -448.0f), 448.0f));
    const uint32_t b3 = nc_f32_to_e4m3fn(fminf(fmaxf(d, -448.0f), 448.0f));
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

template <uint32_t kN, bool kFp8>
__device__ __forceinline__ void nc_load_kv(const void* slab, const float* scale, uint64_t row, uint32_t dim, uint32_t e0,
                                           float (&f)[kN]) {
    if constexpr (kFp8) {
        const uint8_t* p = static_cast<const uint8_t*>(slab) + row * dim + e0;
        const float    s = scale[row];
        if constexpr (kN == 8u) {
            const uint2 u = *reinterpret_cast<const uint2*>(p);
            nc_fp8x4(u.x, f[0], f[1], f[2], f[3]);
            nc_fp8x4(u.y, f[4], f[5], f[6], f[7]);
        } else {
            static_assert(kN == 4u, "nc_load_kv: 4 or 8 elements");
            nc_fp8x4(*reinterpret_cast<const uint32_t*>(p), f[0], f[1], f[2], f[3]);
        }
#pragma unroll
        for (uint32_t i = 0u; i < kN; ++i) f[i] = __fmul_rn(f[i], s);
    } else {
        (void)scale;
        nc_load_bf16<kN>(static_cast<const uint16_t*>(slab) + row * dim + e0, f);
    }
}

__device__ __forceinline__ float nc_clamped_relu2(float v, float c) {
    const float y = fmaxf(0.0f, __fmul_rn(c, tanhf(v / c)));
    return __fmul_rn(y, y);
}

__device__ __forceinline__ float nc_sigmoid(float x) {
    return 1.0f / __fadd_rn(1.0f, expf(-x));
}

// =====================================================================================================================
// 1. Clamped ReLU^2 (elementwise, grid-stride)
// =====================================================================================================================
inline constexpr uint32_t kEwThreads = 256u;

__launch_bounds__(kEwThreads)
__global__ void nc_clamped_relu2_kernel(const uint16_t* __restrict__ in, uint16_t* __restrict__ out, uint64_t n,
                                        float c) {
    const uint64_t step = uint64_t(gridDim.x) * kEwThreads;
    for (uint64_t i = uint64_t(blockIdx.x) * kEwThreads + threadIdx.x; i < n; i += step) {
        out[i] = nc_f2bf16(nc_clamped_relu2(nc_bf16(in[i]), c));
    }
}

// =====================================================================================================================
// 2. Router top-K: one warp per token, E/32 keys per lane in registers, topk rounds of a warp argmax. No barriers.
// =====================================================================================================================
inline constexpr uint32_t kRtThreads = 256u;
inline constexpr uint32_t kRtPerLane = kNcRouterMaxExperts / kWarp; // 16

// Strict total order on (key, id): key desc, id asc; kNoIdx never wins.
__device__ __forceinline__ bool nc_better(float ka, uint32_t ia, float kb, uint32_t ib) {
    if (ia == kNoIdx) return false;
    if (ib == kNoIdx) return true;
    return ka > kb || (ka == kb && ia < ib);
}

__launch_bounds__(kRtThreads)
__global__ void nc_moe_router_topk_kernel(const float* __restrict__ logits, const float* __restrict__ bias,
                                          int32_t* __restrict__ ids, float* __restrict__ wts, uint32_t T, uint32_t E,
                                          uint32_t topk, float scale, uint32_t bias_on_logits) {
    const uint32_t t = blockIdx.x * (kRtThreads / kWarp) + (threadIdx.x >> 5);
    if (t >= T) return; // warp-uniform; no barrier in this kernel
    const uint32_t lane = nc_lane();
    const float*   lg   = logits + uint64_t(t) * E;

    float    key[kRtPerLane];
    uint32_t avail = 0u;
#pragma unroll
    for (uint32_t i = 0u; i < kRtPerLane; ++i) {
        const uint32_t e = lane + i * kWarp;
        key[i]           = 0.0f;
        if (e < E) {
            const float x = lg[e];
            const float b = bias[e];
            float       k = (bias_on_logits != 0u) ? __fadd_rn(x, b) : __fadd_rn(nc_sigmoid(x), b);
            if (k != k) k = nc_inf();
            key[i] = k;
            avail |= 1u << i;
        }
    }

    uint32_t my_id = kNoIdx; // lane k holds the k-th winner
    for (uint32_t k = 0u; k < topk; ++k) {
        float    bk = 0.0f;
        uint32_t bi = kNoIdx;
#pragma unroll
        for (uint32_t i = 0u; i < kRtPerLane; ++i) {
            const uint32_t e = lane + i * kWarp;
            if (((avail >> i) & 1u) != 0u && nc_better(key[i], e, bk, bi)) {
                bk = key[i];
                bi = e;
            }
        }
#pragma unroll
        for (uint32_t m = 16u; m >= 1u; m >>= 1u) {
            const float    ok = nc_xor_f(bk, m);
            const uint32_t oi = nc_xor_u(bi, m);
            if (nc_better(ok, oi, bk, bi)) {
                bk = ok;
                bi = oi;
            }
        }
        if (bi != kNoIdx && (bi & (kWarp - 1u)) == lane) avail &= ~(1u << (bi >> 5));
        if (lane == k) my_id = bi;
    }

    const bool  mine  = lane < topk && my_id < E;
    const float score = mine ? nc_sigmoid(lg[my_id]) : 0.0f;
    float       sum   = 0.0f;
    for (uint32_t k = 0u; k < topk; ++k) { // sequential k-order sum, identical on every lane
        sum = __fadd_rn(sum, __shfl_sync(kFullMask, score, static_cast<int>(k)));
    }
    if (lane < topk) {
        const uint64_t o = uint64_t(t) * topk + lane;
        ids[o]           = mine ? static_cast<int32_t>(my_id) : -1;
        wts[o]           = (mine && sum > 0.0f) ? __fmul_rn(score / sum, scale) : 0.0f;
    }
}

// =====================================================================================================================
// 3. MXFP4 dequant -> F32: one thread per uint32 (8 outputs inside one 32-element scale block).
// =====================================================================================================================
__launch_bounds__(kEwThreads)
__global__ void nc_mxfp4_dequant_kernel(const uint32_t* __restrict__ packed, const uint8_t* __restrict__ scales,
                                        float* __restrict__ out, uint64_t rows, uint64_t words_per_row) {
    const uint64_t total = rows * words_per_row;
    const uint64_t bpr   = words_per_row / 4u; // scale blocks per row
    const uint64_t step  = uint64_t(gridDim.x) * kEwThreads;
    for (uint64_t g = uint64_t(blockIdx.x) * kEwThreads + threadIdx.x; g < total; g += step) {
        const uint64_t r = g / words_per_row;
        const uint64_t w = g - r * words_per_row;
        const uint32_t u = packed[g];
        const float    s = nc_ue8m0(scales[r * bpr + (w >> 2)]);
        float4         a, b;
        a.x            = __fmul_rn(nc_e2m1(u & 15u), s);
        a.y            = __fmul_rn(nc_e2m1((u >> 4) & 15u), s);
        a.z            = __fmul_rn(nc_e2m1((u >> 8) & 15u), s);
        a.w            = __fmul_rn(nc_e2m1((u >> 12) & 15u), s);
        b.x            = __fmul_rn(nc_e2m1((u >> 16) & 15u), s);
        b.y            = __fmul_rn(nc_e2m1((u >> 20) & 15u), s);
        b.z            = __fmul_rn(nc_e2m1((u >> 24) & 15u), s);
        b.w            = __fmul_rn(nc_e2m1(u >> 28), s);
        float4* o      = reinterpret_cast<float4*>(out + g * 8u);
        o[0]           = a;
        o[1]           = b;
    }
}

// =====================================================================================================================
// 4. MXFP4 Shortcut Latent MoE, IEEE-strict rows-exact SIMT path (three launches, deterministic, no atomics).
// =====================================================================================================================
inline constexpr uint32_t kMoeThreads = 256u;
inline constexpr uint32_t kMoeWarps   = kMoeThreads / kWarp; // 8
// Shared activation layout: 32-element chunk c (8 float4) lives at float4 [9*c, 9*c + 8) -> bank-conflict-free.
inline constexpr uint32_t kMoeXsChunk = 9u;
inline constexpr uint32_t kMoeXsF4    = kNcMoeMaxDim / 32u * kMoeXsChunk; // 1152 float4 = 18 KiB

__device__ __forceinline__ uint32_t nc_xs4(uint32_t i4) {
    return i4 + (i4 >> 3);
}

__device__ __forceinline__ void nc_unpack8_e2m1(uint32_t w, float4& a, float4& b) {
    a = make_float4(nc_e2m1(w & 15u), nc_e2m1((w >> 4) & 15u), nc_e2m1((w >> 8) & 15u), nc_e2m1((w >> 12) & 15u));
    b = make_float4(nc_e2m1((w >> 16) & 15u), nc_e2m1((w >> 20) & 15u), nc_e2m1((w >> 24) & 15u), nc_e2m1(w >> 28));
}

__device__ __forceinline__ float nc_fma8(const float4& wa, const float4& wb, const float4& xa, const float4& xb,
                                         float s) {
    s = fmaf(wa.x, xa.x, s);
    s = fmaf(wa.y, xa.y, s);
    s = fmaf(wa.z, xa.z, s);
    s = fmaf(wa.w, xa.w, s);
    s = fmaf(wb.x, xb.x, s);
    s = fmaf(wb.y, xb.y, s);
    s = fmaf(wb.z, xb.z, s);
    s = fmaf(wb.w, xb.w, s);
    return s;
}

// Dot of one 32-element MXFP4 block (uint4) with 32 F32 activations xs[0..7] (float4) — unscaled, fixed fmaf chain.
__device__ __forceinline__ float nc_dot32_e2m1(const uint4& w, const float4* xs) {
    float4 a, b;
    float  s = 0.0f;
    nc_unpack8_e2m1(w.x, a, b);
    s = nc_fma8(a, b, xs[0], xs[1], s);
    nc_unpack8_e2m1(w.y, a, b);
    s = nc_fma8(a, b, xs[2], xs[3], s);
    nc_unpack8_e2m1(w.z, a, b);
    s = nc_fma8(a, b, xs[4], xs[5], s);
    nc_unpack8_e2m1(w.w, a, b);
    s = nc_fma8(a, b, xs[6], xs[7], s);
    return s;
}

// ---- Wave 7: 4-wide activation-group skip for the ReLU^2-sparse stage-2 W2 -------------------------------------------
// Group j of a 32-chunk is float4 xs[j] with nibbles [4j, 4j+4). An all-zero group only ever adds +-0.0f (E2M1 weights
// are finite), which leaves any d != -0.0f unchanged, so it is skipped unless d is exactly -0.0f (0-bit identical).
__device__ __forceinline__ float4 nc_unpack4_e2m1(uint32_t h) {
    return make_float4(nc_e2m1(h & 15u), nc_e2m1((h >> 4) & 15u), nc_e2m1((h >> 8) & 15u), nc_e2m1((h >> 12) & 15u));
}

__device__ __forceinline__ float nc_fma4(const float4& w, const float4& x, float s) {
    s = fmaf(w.x, x.x, s);
    s = fmaf(w.y, x.y, s);
    s = fmaf(w.z, x.z, s);
    s = fmaf(w.w, x.w, s);
    return s;
}

// grp: one byte per 4-wide group of the chunk (nonzero byte = group has a nonzero activation).
template <uint32_t kM, uint32_t kRows, uint32_t kStride>
__device__ __forceinline__ void nc_dot32_e2m1_g4(const uint4& w, const float4 (&s_x)[kRows][kStride], uint32_t xo,
                                                 const uint2& grp, float (&d)[kM]) {
    const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        bool act = (((j < 4u ? grp.x : grp.y) >> ((j & 3u) * 8u)) & 0xFFu) != 0u;
#pragma unroll
        for (uint32_t m = 0u; m < kM; ++m) act = act || (__float_as_uint(d[m]) == 0x80000000u);
        if (act) {
            const float4 wq = nc_unpack4_e2m1(ww[j >> 1] >> ((j & 1u) * 16u));
#pragma unroll
            for (uint32_t m = 0u; m < kM; ++m) d[m] = nc_fma4(wq, s_x[m][xo + j], d[m]);
        }
    }
}

__device__ __forceinline__ float nc_dot32_e2m1_g4(const uint4& w, const float4* xs, const uint2& grp) {
    const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
    float          d     = 0.0f;
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        const bool act = (((j < 4u ? grp.x : grp.y) >> ((j & 3u) * 8u)) & 0xFFu) != 0u;
        if (act || __float_as_uint(d) == 0x80000000u) {
            d = nc_fma4(nc_unpack4_e2m1(ww[j >> 1] >> ((j & 1u) * 16u)), xs[j], d);
        }
    }
    return d;
}

template <uint32_t kLPR>
__device__ __forceinline__ float nc_mx_row_dot(const uint4* __restrict__ wr, const uint8_t* __restrict__ sr,
                                               const float4* xs, uint32_t C, uint32_t g, bool live) {
    float acc = 0.0f;
    if (live) {
        for (uint32_t c = g; c < C; c += kLPR) {
            const uint4 u  = wr[c];
            const float sc = nc_ue8m0(sr[c]);
            acc            = fmaf(nc_dot32_e2m1(u, xs + kMoeXsChunk * c), sc, acc);
        }
    }
#pragma unroll
    for (uint32_t m = kLPR >> 1; m >= 1u; m >>= 1u) {
        acc = __fadd_rn(acc, nc_xor_f(acc, m));
    }
    return acc;
}

template <uint32_t kLPR>
__launch_bounds__(kMoeThreads)
__global__ void nc_mxfp4_moe_s1_kernel(const uint16_t* __restrict__ x, const uint4* __restrict__ w1,
                                       const uint8_t* __restrict__ s1, const int32_t* __restrict__ ids,
                                       float* __restrict__ inter, uint32_t P, uint32_t E, uint32_t topk, uint32_t k_in,
                                       uint32_t n_inter, uint32_t row_tiles, float clamp_scale) {
    constexpr uint32_t kRP = kWarp / kLPR; // rows per warp
    __shared__ float4  s_x[kMoeXsF4];

    const uint32_t p = blockIdx.x / row_tiles;
    if (p >= P) return; // block-uniform
    const int32_t eid = ids[p];
    if (eid < 0 || static_cast<uint32_t>(eid) >= E) return; // block-uniform
    const uint32_t tile = blockIdx.x - p * row_tiles;
    const uint32_t wid  = threadIdx.x >> 5;
    const uint32_t lane = nc_lane();
    const uint32_t q    = lane / kLPR;
    const uint32_t g    = lane - q * kLPR;
    const uint32_t row  = tile * (kMoeWarps * kRP) + wid * kRP + q;

    const uint32_t  t  = p / topk;
    const uint32_t* xw = reinterpret_cast<const uint32_t*>(x + uint64_t(t) * k_in);
    for (uint32_t i4 = threadIdx.x; i4 < k_in / 4u; i4 += kMoeThreads) {
        const uint32_t a = xw[2u * i4];
        const uint32_t b = xw[2u * i4 + 1u];
        s_x[nc_xs4(i4)]  = make_float4(nc_bf16_lo(a), nc_bf16_hi(a), nc_bf16_lo(b), nc_bf16_hi(b));
    }
    __syncthreads();

    const uint32_t C     = k_in / 32u;
    const bool     live  = row < n_inter;
    const uint64_t rbase = uint64_t(static_cast<uint32_t>(eid)) * n_inter + (live ? row : 0u);
    const float    v     = nc_mx_row_dot<kLPR>(w1 + rbase * C, s1 + rbase * C, s_x, C, g, live);
    if (live && g == 0u) inter[uint64_t(p) * n_inter + row] = nc_clamped_relu2(v, clamp_scale);
}

template <uint32_t kLPR>
__device__ __forceinline__ float nc_mx_row_dot_s2(const uint4* __restrict__ wr, const uint8_t* __restrict__ sr,
                                                  const float4* xs, uint32_t C, uint32_t g, bool live, uint32_t m0,
                                                  uint32_t m1, uint32_t m2, uint32_t m3, const uint2* grp) {
    float acc = 0.0f;
    if (live) {
        for (uint32_t c = g; c < C; c += kLPR) {
            const uint32_t wi    = c >> 5;
            const uint32_t mword = (wi == 0u) ? m0 : ((wi == 1u) ? m1 : ((wi == 2u) ? m2 : m3));
            if (((mword >> (c & 31u)) & 1u) == 0u) {
                const uint8_t sc_u8 = sr[c];
                if (sc_u8 != 255u) {
                    acc = __fadd_rn(acc, 0.0f);
                    continue;
                }
            }
            const uint4 u  = wr[c];
            const float sc = nc_ue8m0(sr[c]);
            const float d  = (grp != nullptr) ? nc_dot32_e2m1_g4(u, xs + kMoeXsChunk * c, grp[c])
                                              : nc_dot32_e2m1(u, xs + kMoeXsChunk * c);
            acc            = fmaf(d, sc, acc);
        }
    }
#pragma unroll
    for (uint32_t m = kLPR >> 1; m >= 1u; m >>= 1u) {
        acc = __fadd_rn(acc, nc_xor_f(acc, m));
    }
    return acc;
}

template <uint32_t kLPR>
__launch_bounds__(kMoeThreads)
__global__ void nc_mxfp4_moe_s2_kernel(const float* __restrict__ inter, const uint4* __restrict__ w2,
                                       const uint8_t* __restrict__ s2, const int32_t* __restrict__ ids,
                                       float* __restrict__ part, uint32_t P, uint32_t E, uint32_t k_in,
                                       uint32_t n_inter, uint32_t row_tiles, uint32_t sparse_w2) {
    constexpr uint32_t kRP = kWarp / kLPR;
    __shared__ float4   s_x[kMoeXsF4];
    __shared__ uint32_t s_act_w[4][kMoeWarps];
    __shared__ __align__(8) uint8_t s_grp[kMoeXsF4 / kMoeXsChunk * 8u]; // one byte per 4-wide group

    const uint32_t p = blockIdx.x / row_tiles;
    if (p >= P) return; // block-uniform
    const int32_t eid = ids[p];
    if (eid < 0 || static_cast<uint32_t>(eid) >= E) return; // block-uniform
    const uint32_t tile = blockIdx.x - p * row_tiles;
    const uint32_t wid  = threadIdx.x >> 5;
    const uint32_t lane = nc_lane();
    const uint32_t q    = lane / kLPR;
    const uint32_t g    = lane - q * kLPR;
    const uint32_t row  = tile * (kMoeWarps * kRP) + wid * kRP + q;

    const float4*  src  = reinterpret_cast<const float4*>(inter + uint64_t(p) * n_inter);
    const uint32_t n_f4 = n_inter / 4u;
#pragma unroll
    for (uint32_t wi = 0u; wi < 4u; ++wi) {
        const uint32_t i  = wi * kMoeThreads + threadIdx.x;
        uint32_t       nz = 0u;
        if (i < n_f4) {
            const float4 v = src[i];
            s_x[nc_xs4(i)] = v;
            nz             = __float_as_uint(v.x) | __float_as_uint(v.y) | __float_as_uint(v.z) | __float_as_uint(v.w);
            s_grp[i]       = (nz != 0u) ? uint8_t(1) : uint8_t(0);
        }
        const uint32_t bmask = __ballot_sync(kFullMask, nz != 0u);
        if (lane == 0u) {
            const uint32_t w4 = ((bmask & 0x000000FFu) ? 1u : 0u) | ((bmask & 0x0000FF00u) ? 2u : 0u) |
                                ((bmask & 0x00FF0000u) ? 4u : 0u) | ((bmask & 0xFF000000u) ? 8u : 0u);
            s_act_w[wi][wid] = w4 << (wid * 4u);
        }
    }
    __syncthreads();

    uint32_t m0 = 0xFFFFFFFFu, m1 = 0xFFFFFFFFu, m2 = 0xFFFFFFFFu, m3 = 0xFFFFFFFFu;
    if (sparse_w2 != 0u) {
        m0 = s_act_w[0][0] | s_act_w[0][1] | s_act_w[0][2] | s_act_w[0][3] |
             s_act_w[0][4] | s_act_w[0][5] | s_act_w[0][6] | s_act_w[0][7];
        m1 = s_act_w[1][0] | s_act_w[1][1] | s_act_w[1][2] | s_act_w[1][3] |
             s_act_w[1][4] | s_act_w[1][5] | s_act_w[1][6] | s_act_w[1][7];
        m2 = s_act_w[2][0] | s_act_w[2][1] | s_act_w[2][2] | s_act_w[2][3] |
             s_act_w[2][4] | s_act_w[2][5] | s_act_w[2][6] | s_act_w[2][7];
        m3 = s_act_w[3][0] | s_act_w[3][1] | s_act_w[3][2] | s_act_w[3][3] |
             s_act_w[3][4] | s_act_w[3][5] | s_act_w[3][6] | s_act_w[3][7];
    }

    const uint32_t C     = n_inter / 32u;
    const bool     live  = row < k_in;
    const uint64_t rbase = uint64_t(static_cast<uint32_t>(eid)) * k_in + (live ? row : 0u);
    const uint2*   grp   = (sparse_w2 >= 2u) ? reinterpret_cast<const uint2*>(s_grp) : nullptr;
    const float    v     = nc_mx_row_dot_s2<kLPR>(w2 + rbase * C, s2 + rbase * C, s_x, C, g, live, m0, m1, m2, m3, grp);
    if (live && g == 0u) part[uint64_t(p) * k_in + row] = v;
}

__launch_bounds__(kEwThreads)
__global__ void nc_mxfp4_moe_reduce_kernel(const float* __restrict__ part, const int32_t* __restrict__ ids,
                                           const float* __restrict__ wts, uint16_t* __restrict__ out, uint32_t T,
                                           uint32_t E, uint32_t topk, uint32_t k_in) {
    const uint64_t i = uint64_t(blockIdx.x) * kEwThreads + threadIdx.x;
    if (i >= uint64_t(T) * k_in) return;
    const uint32_t t   = static_cast<uint32_t>(i / k_in);
    const uint32_t j   = static_cast<uint32_t>(i - uint64_t(t) * k_in);
    float          acc = 0.0f;
    for (uint32_t k = 0u; k < topk; ++k) {
        const uint32_t p   = t * topk + k;
        const int32_t  eid = ids[p];
        if (eid < 0 || static_cast<uint32_t>(eid) >= E) continue;
        acc = __fadd_rn(acc, __fmul_rn(wts[p], part[uint64_t(p) * k_in + j]));
    }
    out[i] = nc_f2bf16(acc);
}

// =====================================================================================================================
// 4b. Small-M (2 <= T <= 32) Expert-Deduplicated MXFP4 Decode MoE (0-bit identical to SIMT, CudaGraph-capturable).
// =====================================================================================================================
inline constexpr uint32_t kBkThreads  = 512u;
inline constexpr uint32_t kBkWarps    = kBkThreads / kWarp; // 16
inline constexpr uint32_t kDedupWinC  = 32u;                // multiple of all kLPR in {8, 16, 32}
inline constexpr uint32_t kDedupWinF4 = kDedupWinC * kMoeXsChunk; // 288 float4/row -> 4 rows = 18 KiB smem

__launch_bounds__(kBkThreads)
__global__ void nc_mxfp4_moe_small_dedup_bucket_kernel(const int32_t* __restrict__ ids, uint32_t P, uint32_t E,
                                                       uint32_t* __restrict__ unique_eid,
                                                       uint32_t* __restrict__ bucket_off,
                                                       uint32_t* __restrict__ bucket_cnt,
                                                       uint32_t* __restrict__ pair_list,
                                                       uint32_t* __restrict__ d_u_count) {
    __shared__ uint32_t s_cnt[kBkThreads];
    __shared__ uint32_t s_off[kBkThreads];
    __shared__ uint32_t s_pos[kNcMoeSmallDedupMaxPairs];
    __shared__ uint32_t s_wt[2][kBkWarps];

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = nc_lane();
    const uint32_t wid  = tid >> 5;

    s_cnt[tid] = 0u;
    __syncthreads();
    for (uint32_t p = tid; p < P; p += kBkThreads) {
        const uint32_t e = static_cast<uint32_t>(ids[p]); // negative ids wrap to >= E
        s_pos[p]         = (e < E) ? atomicAdd(&s_cnt[e], 1u) : kNoIdx;
    }
    __syncthreads();

    const uint32_t c      = (tid < E) ? s_cnt[tid] : 0u;
    const uint32_t active = (c > 0u) ? 1u : 0u;
    const uint32_t ic     = nc_warp_incl_scan(c);
    const uint32_t iu     = nc_warp_incl_scan(active);
    if (lane == kWarp - 1u) {
        s_wt[0][wid] = ic;
        s_wt[1][wid] = iu;
    }
    __syncthreads();

    uint32_t bc = 0u, bu = 0u, tot_u = 0u;
#pragma unroll
    for (uint32_t w = 0u; w < kBkWarps; ++w) {
        if (w < wid) {
            bc += s_wt[0][w];
            bu += s_wt[1][w];
        }
        tot_u += s_wt[1][w];
    }
    const uint32_t ex_c = bc + ic - c;
    const uint32_t ex_u = bu + iu - active;
    s_off[tid]          = ex_c;
    if (active != 0u) {
        unique_eid[ex_u] = tid;
        bucket_off[ex_u] = ex_c;
        bucket_cnt[ex_u] = c;
    }
    if (tid == 0u) {
        d_u_count[0] = tot_u;
        d_u_count[1] = 0u;
        d_u_count[2] = 0u;
        d_u_count[3] = 0u;
    }
    __syncthreads();

    for (uint32_t p = tid; p < P; p += kBkThreads) {
        const uint32_t pos = s_pos[p];
        if (pos != kNoIdx) pair_list[s_off[static_cast<uint32_t>(ids[p])] + pos] = p;
    }
}

template <uint32_t kLPR, uint32_t kM, bool kIsStage1>
__device__ __forceinline__ void nc_dedup_run_tile(const void* __restrict__ act, const uint4* __restrict__ wr,
                                                  const uint8_t* __restrict__ sr,
                                                  const uint32_t* __restrict__ pair_list, float* __restrict__ out,
                                                  float4 (&s_x)[kNcMoeSmallDedupTileM][kDedupWinF4],
                                                  uint32_t* s_win_act, uint8_t* s_win_grp, uint32_t sparse_w2,
                                                  uint32_t off,
                                                  uint32_t m0, uint32_t topk, uint32_t cols, uint32_t out_stride,
                                                  uint32_t row, uint32_t g, bool live, float clamp_scale) {
    const uint32_t tid = threadIdx.x;
    const uint32_t C   = cols / 32u;
    if constexpr (kIsStage1) {
        (void)s_win_act;
        (void)s_win_grp;
        (void)sparse_w2;
    }

    uint32_t pids[kM];
    uint32_t tids[kM];
#pragma unroll
    for (uint32_t m = 0u; m < kM; ++m) {
        pids[m] = pair_list[off + m0 + m];
        if constexpr (kIsStage1) {
            tids[m] = pids[m] / topk;
        } else {
            tids[m] = 0u;
        }
    }
    if constexpr (!kIsStage1) {
        (void)tids;
        (void)topk;
        (void)clamp_scale;
    }

    float acc[kM];
#pragma unroll
    for (uint32_t m = 0u; m < kM; ++m) acc[m] = 0.0f;

    for (uint32_t c0 = 0u; c0 < C; c0 += kDedupWinC) {
        const uint32_t win_c  = (C - c0 < kDedupWinC) ? (C - c0) : kDedupWinC;
        const uint32_t win_f4 = win_c * 8u; // <= 256 == kMoeThreads

        if constexpr (kIsStage1) {
            const uint16_t* x = static_cast<const uint16_t*>(act);
            if (tid < win_f4) {
                const uint32_t lds_i = nc_xs4(tid);
                const uint32_t e0    = c0 * 32u + tid * 4u;
#pragma unroll
                for (uint32_t m = 0u; m < kM; ++m) {
                    const uint32_t* xw = reinterpret_cast<const uint32_t*>(x + uint64_t(tids[m]) * cols + e0);
                    const uint32_t  a  = xw[0];
                    const uint32_t  b  = xw[1];
                    s_x[m][lds_i]      = make_float4(nc_bf16_lo(a), nc_bf16_hi(a), nc_bf16_lo(b), nc_bf16_hi(b));
                }
            }
        } else {
            const float* inter = static_cast<const float*>(act);
            uint32_t     nz    = 0u;
            if (tid < win_f4) {
                const uint32_t lds_i = nc_xs4(tid);
                const uint32_t i4    = c0 * 8u + tid;
#pragma unroll
                for (uint32_t m = 0u; m < kM; ++m) {
                    const float4 v = reinterpret_cast<const float4*>(inter + uint64_t(pids[m]) * cols)[i4];
                    s_x[m][lds_i]  = v;
                    nz |= __float_as_uint(v.x) | __float_as_uint(v.y) | __float_as_uint(v.z) | __float_as_uint(v.w);
                }
                s_win_grp[tid] = (nz != 0u) ? uint8_t(1) : uint8_t(0); // OR over the kM rows
            }
            const uint32_t bmask = __ballot_sync(kFullMask, nz != 0u);
            if ((tid & 31u) == 0u) {
                const uint32_t wid = tid >> 5;
                const uint32_t w4  = ((bmask & 0x000000FFu) ? 1u : 0u) | ((bmask & 0x0000FF00u) ? 2u : 0u) |
                                     ((bmask & 0x00FF0000u) ? 4u : 0u) | ((bmask & 0xFF000000u) ? 8u : 0u);
                s_win_act[wid] = w4 << (wid * 4u);
            }
        }
        __syncthreads();

        uint32_t win_mask = 0xFFFFFFFFu;
        if constexpr (!kIsStage1) {
            if (sparse_w2 != 0u) {
                win_mask = s_win_act[0] | s_win_act[1] | s_win_act[2] | s_win_act[3] |
                           s_win_act[4] | s_win_act[5] | s_win_act[6] | s_win_act[7];
            }
        }

        if (live) {
            for (uint32_t cw = g; cw < win_c; cw += kLPR) {
                const uint32_t c = c0 + cw;
                if constexpr (!kIsStage1) {
                    if (((win_mask >> cw) & 1u) == 0u) {
                        const uint8_t sc_u8 = sr[c];
                        if (sc_u8 != 255u) {
#pragma unroll
                            for (uint32_t m = 0u; m < kM; ++m) acc[m] = __fadd_rn(acc[m], 0.0f);
                            continue;
                        }
                    }
                }
                const uint4    u  = wr[c];
                const float    sc = nc_ue8m0(sr[c]);
                const uint32_t xo = kMoeXsChunk * cw;

                float d[kM];
#pragma unroll
                for (uint32_t m = 0u; m < kM; ++m) d[m] = 0.0f;

                bool grouped = false;
                if constexpr (!kIsStage1) {
                    if (sparse_w2 >= 2u) {
                        grouped = true;
                        nc_dot32_e2m1_g4(u, s_x, xo, reinterpret_cast<const uint2*>(s_win_grp)[cw], d);
                    }
                }
                if (!grouped) {
                    float4 wa, wb;
                    nc_unpack8_e2m1(u.x, wa, wb);
#pragma unroll
                    for (uint32_t m = 0u; m < kM; ++m) d[m] = nc_fma8(wa, wb, s_x[m][xo + 0u], s_x[m][xo + 1u], d[m]);

                    nc_unpack8_e2m1(u.y, wa, wb);
#pragma unroll
                    for (uint32_t m = 0u; m < kM; ++m) d[m] = nc_fma8(wa, wb, s_x[m][xo + 2u], s_x[m][xo + 3u], d[m]);

                    nc_unpack8_e2m1(u.z, wa, wb);
#pragma unroll
                    for (uint32_t m = 0u; m < kM; ++m) d[m] = nc_fma8(wa, wb, s_x[m][xo + 4u], s_x[m][xo + 5u], d[m]);

                    nc_unpack8_e2m1(u.w, wa, wb);
#pragma unroll
                    for (uint32_t m = 0u; m < kM; ++m) d[m] = nc_fma8(wa, wb, s_x[m][xo + 6u], s_x[m][xo + 7u], d[m]);
                }

#pragma unroll
                for (uint32_t m = 0u; m < kM; ++m) acc[m] = fmaf(d[m], sc, acc[m]);
            }
        }
        if (c0 + kDedupWinC < C) __syncthreads();
    }

#pragma unroll
    for (uint32_t m = 0u; m < kM; ++m) {
#pragma unroll
        for (uint32_t mask = kLPR >> 1; mask >= 1u; mask >>= 1u) {
            acc[m] = __fadd_rn(acc[m], nc_xor_f(acc[m], mask));
        }
        if (live && g == 0u) {
            if constexpr (kIsStage1) {
                out[uint64_t(pids[m]) * out_stride + row] = nc_clamped_relu2(acc[m], clamp_scale);
            } else {
                out[uint64_t(pids[m]) * out_stride + row] = acc[m];
            }
        }
    }
}

template <uint32_t kLPR>
__launch_bounds__(kMoeThreads, 1)
__global__ void nc_mxfp4_moe_dedup_s1_kernel(
    const uint16_t* __restrict__ x, const uint4* __restrict__ w1, const uint8_t* __restrict__ s1,
    const uint32_t* __restrict__ unique_eid, const uint32_t* __restrict__ bucket_off,
    const uint32_t* __restrict__ bucket_cnt, const uint32_t* __restrict__ pair_list,
    const uint32_t* __restrict__ d_u_count, float* __restrict__ inter, uint32_t max_u, uint32_t topk, uint32_t k_in,
    uint32_t n_inter, uint32_t row_tiles, float clamp_scale) {
    constexpr uint32_t kRP = kWarp / kLPR;
    __shared__ float4  s_x[kNcMoeSmallDedupTileM][kDedupWinF4];

    const uint32_t u = blockIdx.x / row_tiles;
    if (u >= max_u || u >= d_u_count[0]) return; // block-uniform early exit
    const uint32_t tile  = blockIdx.x - u * row_tiles;
    const uint32_t wid   = threadIdx.x >> 5;
    const uint32_t lane  = nc_lane();
    const uint32_t q     = lane / kLPR;
    const uint32_t g     = lane - q * kLPR;
    const uint32_t row   = tile * (kMoeWarps * kRP) + wid * kRP + q;
    const uint32_t C     = k_in / 32u;
    const bool     live  = row < n_inter;
    const uint32_t eid   = unique_eid[u];
    const uint32_t off   = bucket_off[u];
    const uint32_t cnt   = bucket_cnt[u];
    const uint64_t rbase = uint64_t(eid) * n_inter + (live ? row : 0u);
    const uint4*   wr    = w1 + rbase * C;
    const uint8_t* sr    = s1 + rbase * C;

    for (uint32_t m0 = 0u; m0 < cnt; m0 += kNcMoeSmallDedupTileM) {
        if (m0 > 0u) __syncthreads();
        const uint32_t rem = cnt - m0;
        if (rem >= 4u) {
            nc_dedup_run_tile<kLPR, 4u, true>(x, wr, sr, pair_list, inter, s_x, nullptr, nullptr, 0u, off, m0, topk, k_in,
                                              n_inter, row, g, live, clamp_scale);
        } else if (rem == 3u) {
            nc_dedup_run_tile<kLPR, 3u, true>(x, wr, sr, pair_list, inter, s_x, nullptr, nullptr, 0u, off, m0, topk, k_in,
                                              n_inter, row, g, live, clamp_scale);
        } else if (rem == 2u) {
            nc_dedup_run_tile<kLPR, 2u, true>(x, wr, sr, pair_list, inter, s_x, nullptr, nullptr, 0u, off, m0, topk, k_in,
                                              n_inter, row, g, live, clamp_scale);
        } else {
            nc_dedup_run_tile<kLPR, 1u, true>(x, wr, sr, pair_list, inter, s_x, nullptr, nullptr, 0u, off, m0, topk, k_in,
                                              n_inter, row, g, live, clamp_scale);
        }
    }
}

template <uint32_t kLPR>
__launch_bounds__(kMoeThreads, 2)
__global__ void nc_mxfp4_moe_dedup_s2_kernel(
    const float* __restrict__ inter, const uint4* __restrict__ w2, const uint8_t* __restrict__ s2,
    const uint32_t* __restrict__ unique_eid, const uint32_t* __restrict__ bucket_off,
    const uint32_t* __restrict__ bucket_cnt, const uint32_t* __restrict__ pair_list,
    const uint32_t* __restrict__ d_u_count, float* __restrict__ part, uint32_t max_u, uint32_t k_in, uint32_t n_inter,
    uint32_t row_tiles, uint32_t sparse_w2) {
    constexpr uint32_t kRP = kWarp / kLPR;
    __shared__ float4   s_x[kNcMoeSmallDedupTileM][kDedupWinF4];
    __shared__ uint32_t s_win_act[kMoeWarps];
    __shared__ __align__(8) uint8_t s_win_grp[kDedupWinF4 / kMoeXsChunk * 8u];

    const uint32_t u = blockIdx.x / row_tiles;
    if (u >= max_u || u >= d_u_count[0]) return; // block-uniform early exit
    const uint32_t tile  = blockIdx.x - u * row_tiles;
    const uint32_t wid   = threadIdx.x >> 5;
    const uint32_t lane  = nc_lane();
    const uint32_t q     = lane / kLPR;
    const uint32_t g     = lane - q * kLPR;
    const uint32_t row   = tile * (kMoeWarps * kRP) + wid * kRP + q;
    const uint32_t C     = n_inter / 32u;
    const bool     live  = row < k_in;
    const uint32_t eid   = unique_eid[u];
    const uint32_t off   = bucket_off[u];
    const uint32_t cnt   = bucket_cnt[u];
    const uint64_t rbase = uint64_t(eid) * k_in + (live ? row : 0u);
    const uint4*   wr    = w2 + rbase * C;
    const uint8_t* sr    = s2 + rbase * C;

    for (uint32_t m0 = 0u; m0 < cnt; m0 += kNcMoeSmallDedupTileM) {
        if (m0 > 0u) __syncthreads();
        const uint32_t rem = cnt - m0;
        if (rem >= 4u) {
            nc_dedup_run_tile<kLPR, 4u, false>(inter, wr, sr, pair_list, part, s_x, s_win_act, s_win_grp, sparse_w2, off, m0, 0u,
                                               n_inter, k_in, row, g, live, 0.0f);
        } else if (rem == 3u) {
            nc_dedup_run_tile<kLPR, 3u, false>(inter, wr, sr, pair_list, part, s_x, s_win_act, s_win_grp, sparse_w2, off, m0, 0u,
                                               n_inter, k_in, row, g, live, 0.0f);
        } else if (rem == 2u) {
            nc_dedup_run_tile<kLPR, 2u, false>(inter, wr, sr, pair_list, part, s_x, s_win_act, s_win_grp, sparse_w2, off, m0, 0u,
                                               n_inter, k_in, row, g, live, 0.0f);
        } else {
            nc_dedup_run_tile<kLPR, 1u, false>(inter, wr, sr, pair_list, part, s_x, s_win_act, s_win_grp, sparse_w2, off, m0, 0u,
                                               n_inter, k_in, row, g, live, 0.0f);
        }
    }
}

// Lanes per MXFP4 row: largest of {32, 16, 8} dividing the chunk count (else 8 for short test rows).
uint32_t nc_moe_lpr(uint32_t chunks) {
    for (uint32_t l : {32u, 16u, 8u}) {
        if (chunks % l == 0u) return l;
    }
    return 8u;
}

// =====================================================================================================================
// 5. Paged DSA KV + indexer-K write: one block per token.
// =====================================================================================================================
inline constexpr uint32_t kKvThreads = 64u;

__device__ __forceinline__ void nc_copy_row(uint16_t* __restrict__ dst, const uint16_t* __restrict__ src, uint32_t n,
                                            uint32_t vec) {
    if (vec != 0u) {
        uint4*       d = reinterpret_cast<uint4*>(dst);
        const uint4* s = reinterpret_cast<const uint4*>(src);
        for (uint32_t i = threadIdx.x; i < n / 8u; i += kKvThreads) d[i] = s[i];
    } else {
        for (uint32_t i = threadIdx.x; i < n; i += kKvThreads) dst[i] = src[i];
    }
}

__launch_bounds__(kKvThreads)
__global__ void nc_dsa_kv_write_bf16_kernel(
    const uint16_t* __restrict__ k, const uint16_t* __restrict__ v, const uint16_t* __restrict__ ik,
    uint16_t* __restrict__ k_slab, uint16_t* __restrict__ v_slab, uint16_t* __restrict__ ik_slab,
    const int32_t* __restrict__ page_table, const int32_t* __restrict__ tok_slot, const int32_t* __restrict__ tok_pos,
    uint32_t maxp, uint32_t ptok, uint32_t kvd, uint32_t idd, uint32_t num_pages, uint32_t num_slots, uint32_t vec) {
    const uint32_t t  = blockIdx.x;
    const int32_t  sl = tok_slot[t];
    const int32_t  ps = tok_pos[t];
    if (sl < 0 || static_cast<uint32_t>(sl) >= num_slots || ps < 0) return;
    const uint32_t pos = static_cast<uint32_t>(ps);
    const uint32_t lp  = pos / ptok;
    if (lp >= maxp) return;
    const int32_t pg = page_table[uint64_t(static_cast<uint32_t>(sl)) * maxp + lp];
    if (pg < 0 || static_cast<uint32_t>(pg) >= num_pages) return;
    const uint64_t row = uint64_t(static_cast<uint32_t>(pg)) * ptok + (pos - lp * ptok);
    nc_copy_row(k_slab + row * kvd, k + uint64_t(t) * kvd, kvd, vec);
    nc_copy_row(v_slab + row * kvd, v + uint64_t(t) * kvd, kvd, vec);
    nc_copy_row(ik_slab + row * idd, ik + uint64_t(t) * idd, idd, vec);
}

inline constexpr uint32_t kKv8Threads = 96u;

__device__ __forceinline__ void nc_quant_row_fp8(const uint16_t* __restrict__ src, uint8_t* __restrict__ dst,
                                                 float* __restrict__ scale, uint32_t n) {
    const uint32_t lane = nc_lane();
    const uint4*   s4   = reinterpret_cast<const uint4*>(src);
    float          amax = 0.0f;
    for (uint32_t i = lane; i < n / 8u; i += kWarp) {
        float f[8];
        nc_load_bf16<8u>(src + 8u * i, f);
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) amax = fmaxf(amax, fabsf(f[e]));
    }
#pragma unroll
    for (uint32_t m = 16u; m >= 1u; m >>= 1u) amax = fmaxf(amax, nc_xor_f(amax, m));
    const bool  ok  = amax > 0.0f && amax <= 3.4028234663852886e38f;
    const float inv = ok ? (448.0f / amax) : 0.0f;
    for (uint32_t i = lane; i < n / 8u; i += kWarp) {
        const uint4 u = s4[i];
        uint2       o;
        o.x = nc_pack_fp8x4(__fmul_rn(nc_bf16_lo(u.x), inv), __fmul_rn(nc_bf16_hi(u.x), inv),
                            __fmul_rn(nc_bf16_lo(u.y), inv), __fmul_rn(nc_bf16_hi(u.y), inv));
        o.y = nc_pack_fp8x4(__fmul_rn(nc_bf16_lo(u.z), inv), __fmul_rn(nc_bf16_hi(u.z), inv),
                            __fmul_rn(nc_bf16_lo(u.w), inv), __fmul_rn(nc_bf16_hi(u.w), inv));
        *reinterpret_cast<uint2*>(dst + 8u * i) = o;
    }
    if (lane == 0u) *scale = ok ? (amax / 448.0f) : 0.0f;
}

__launch_bounds__(kKv8Threads)
__global__ void nc_dsa_kv_write_fp8_kernel(
    const uint16_t* __restrict__ k, const uint16_t* __restrict__ v, const uint16_t* __restrict__ ik,
    uint8_t* __restrict__ k_slab, uint8_t* __restrict__ v_slab, uint8_t* __restrict__ ik_slab, float* __restrict__ ks,
    float* __restrict__ vs, float* __restrict__ iks, const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ tok_slot, const int32_t* __restrict__ tok_pos, uint32_t maxp, uint32_t ptok,
    uint32_t kvd, uint32_t idd, uint32_t num_pages, uint32_t num_slots) {
    const uint32_t t  = blockIdx.x;
    const int32_t  sl = tok_slot[t];
    const int32_t  ps = tok_pos[t];
    if (sl < 0 || static_cast<uint32_t>(sl) >= num_slots || ps < 0) return;
    const uint32_t pos = static_cast<uint32_t>(ps);
    const uint32_t lp  = pos / ptok;
    if (lp >= maxp) return;
    const int32_t pg = page_table[uint64_t(static_cast<uint32_t>(sl)) * maxp + lp];
    if (pg < 0 || static_cast<uint32_t>(pg) >= num_pages) return;
    const uint64_t row = uint64_t(static_cast<uint32_t>(pg)) * ptok + (pos - lp * ptok);
    const uint32_t wid = threadIdx.x >> 5; // warp-uniform; no barrier in this kernel
    if (wid == 0u) {
        nc_quant_row_fp8(k + uint64_t(t) * kvd, k_slab + row * kvd, ks + row, kvd);
    } else if (wid == 1u) {
        nc_quant_row_fp8(v + uint64_t(t) * kvd, v_slab + row * kvd, vs + row, kvd);
    } else {
        nc_quant_row_fp8(ik + uint64_t(t) * idd, ik_slab + row * idd, iks + row, idd);
    }
}

// =====================================================================================================================
// 6. Lightning indexer. Pass A: scores -> scratch (thread per position). Pass B: MSB-first radix top-k per token.
// =====================================================================================================================
inline constexpr uint32_t kIdxThreads = 256u;

__device__ __forceinline__ uint32_t nc_idx_len(int32_t ps, int32_t sl, uint32_t num_slots, uint32_t stride) {
    if (ps < 0 || sl < 0 || static_cast<uint32_t>(sl) >= num_slots) return 0u;
    const uint32_t l = static_cast<uint32_t>(ps) + 1u;
    return (l < stride) ? l : stride;
}

template <bool kFp8>
__launch_bounds__(kIdxThreads)
__global__ void nc_dsa_idx_scores_kernel(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ wq, const void* __restrict__ ik_slab,
    const float* __restrict__ ik_scale, const int32_t* __restrict__ page_table, const int32_t* __restrict__ tok_slot,
    const int32_t* __restrict__ tok_pos, float* __restrict__ scratch, uint32_t stride, uint32_t maxp, uint32_t ptok,
    uint32_t H, uint32_t D, uint32_t topk, float ws, uint32_t num_pages, uint32_t num_slots) {
    __shared__ float4 s_q[kNcIdxMaxHeads * kNcIdxMaxHeadDim / 4u]; // 8 KiB
    __shared__ float  s_w[kNcIdxMaxHeads];

    const uint32_t t  = blockIdx.x;
    const int32_t  sl = tok_slot[t];
    const uint32_t L  = nc_idx_len(tok_pos[t], sl, num_slots, stride);
    if (L <= topk) return; // pass B writes the trivial list
    const uint32_t j0 = blockIdx.y * kIdxThreads;
    if (j0 >= L) return; // block-uniform, before the barrier

    float*          sqf = reinterpret_cast<float*>(s_q);
    const uint16_t* qt  = q + uint64_t(t) * H * D;
    for (uint32_t i = threadIdx.x; i < H * D; i += kIdxThreads) sqf[i] = nc_bf16(qt[i]);
    if (threadIdx.x < H) s_w[threadIdx.x] = __fmul_rn(nc_bf16(wq[uint64_t(t) * H + threadIdx.x]), ws);
    __syncthreads();

    const uint32_t j = j0 + threadIdx.x;
    if (j >= L) return; // no barrier below

    float          score = -nc_inf();
    const uint32_t lp    = j / ptok;
    if (lp < maxp) {
        const int32_t pg = page_table[uint64_t(static_cast<uint32_t>(sl)) * maxp + lp];
        if (pg >= 0 && static_cast<uint32_t>(pg) < num_pages) {
            const uint64_t krow = uint64_t(static_cast<uint32_t>(pg)) * ptok + (j - lp * ptok);
            float          acc[kNcIdxMaxHeads];
#pragma unroll
            for (uint32_t h = 0u; h < kNcIdxMaxHeads; ++h) acc[h] = 0.0f;
            for (uint32_t c = 0u; c < D / 8u; ++c) {
                float kf[8];
                nc_load_kv<8u, kFp8>(ik_slab, ik_scale, krow, D, 8u * c, kf);
#pragma unroll
                for (uint32_t h = 0u; h < kNcIdxMaxHeads; ++h) {
                    if (h < H) {
                        const uint32_t qo = (h * D + 8u * c) / 4u;
                        const float4   qa = s_q[qo];
                        const float4   qb = s_q[qo + 1u];
                        float          s  = acc[h];
                        s                 = fmaf(qa.x, kf[0], s);
                        s                 = fmaf(qa.y, kf[1], s);
                        s                 = fmaf(qa.z, kf[2], s);
                        s                 = fmaf(qa.w, kf[3], s);
                        s                 = fmaf(qb.x, kf[4], s);
                        s                 = fmaf(qb.y, kf[5], s);
                        s                 = fmaf(qb.z, kf[6], s);
                        s                 = fmaf(qb.w, kf[7], s);
                        acc[h]            = s;
                    }
                }
            }
            score = 0.0f;
#pragma unroll
            for (uint32_t h = 0u; h < kNcIdxMaxHeads; ++h) {
                if (h < H) score = __fadd_rn(score, __fmul_rn(s_w[h], fmaxf(0.0f, acc[h])));
            }
        }
    }
    scratch[uint64_t(t) * stride + j] = score;
}

// Order-preserving key: larger score -> larger key. NaN -> 0 (below -inf), -0 -> +0.
__device__ __forceinline__ uint32_t nc_okey(float f) {
    if (f != f) return 0u;
    uint32_t u = __float_as_uint(f);
    if (f == 0.0f) u = 0u;
    return (u & 0x80000000u) != 0u ? ~u : (u | 0x80000000u);
}

inline constexpr uint32_t kSelThreads = 512u;
inline constexpr uint32_t kSelWarps   = kSelThreads / kWarp; // 16

__launch_bounds__(kSelThreads)
__global__ void nc_dsa_idx_select_kernel(const float* __restrict__ scratch, const int32_t* __restrict__ tok_slot,
                                         const int32_t* __restrict__ tok_pos, int32_t* __restrict__ out,
                                         uint32_t stride, uint32_t topk, uint32_t num_slots) {
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_sel[2]; // {digit, remaining}
    __shared__ uint32_t s_wsum[2][kSelWarps];

    const uint32_t t    = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = nc_lane();
    const uint32_t wid  = tid >> 5;
    int32_t*       o    = out + uint64_t(t) * topk;
    const uint32_t L    = nc_idx_len(tok_pos[t], tok_slot[t], num_slots, stride);

    if (L <= topk) { // block-uniform
        for (uint32_t i = tid; i < topk; i += kSelThreads) o[i] = (i < L) ? static_cast<int32_t>(i) : -1;
        return;
    }

    const float* sc = scratch + uint64_t(t) * stride;

    // 4 x 8-bit MSB-first radix select of the topk-th largest key (deterministic integer shared histograms).
    uint32_t prefix = 0u, mask = 0u, rem = topk;
    for (uint32_t pass = 0u; pass < 4u; ++pass) {
        const uint32_t shift = 24u - 8u * pass;
        if (tid < 256u) s_hist[tid] = 0u;
        __syncthreads();
        for (uint32_t j = tid; j < L; j += kSelThreads) {
            const uint32_t key = nc_okey(sc[j]);
            if ((key & mask) == prefix) atomicAdd(&s_hist[(key >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (wid == 0u) {
            // lane l owns digits 255 - 8*l - i (i = 0..7), scanning from highest digit down.
            uint32_t c[8];
            uint32_t tot = 0u;
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                c[i] = s_hist[255u - (lane * 8u + i)];
                tot += c[i];
            }
            const uint32_t incl = nc_warp_incl_scan(tot);
            const uint32_t excl = incl - tot;
            if (excl < rem && rem <= incl) { // exactly one lane
                uint32_t cum   = excl;
                bool     found = false;
#pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) {
                    if (!found) {
                        if (cum + c[i] >= rem) {
                            s_sel[0] = 255u - (lane * 8u + i);
                            s_sel[1] = rem - cum;
                            found    = true;
                        } else {
                            cum += c[i];
                        }
                    }
                }
            }
        }
        __syncthreads();
        prefix |= s_sel[0] << shift;
        mask |= 255u << shift;
        rem = s_sel[1];
    }
    const uint32_t thr    = prefix;
    const uint32_t rem_eq = rem;

    // Stable compaction in ascending position order: out index = #gt before j + min(#eq before j, rem_eq).
    uint32_t G = 0u, Q = 0u, tile = 0u;
    for (uint32_t base = 0u; base < L; base += kSelThreads, ++tile) {
        const uint32_t j      = base + tid;
        const bool     in     = j < L;
        const uint32_t key    = in ? nc_okey(sc[j]) : 0u;
        const uint32_t gt     = (in && key > thr) ? 1u : 0u;
        const uint32_t eq     = (in && key == thr) ? 1u : 0u;
        const uint32_t packed = gt | (eq << 16); // per-tile counts <= 512: no carry between 16-bit fields
        const uint32_t incl   = nc_warp_incl_scan(packed);
        uint32_t*      wsum   = s_wsum[tile & 1u]; // double-buffered: one barrier per tile
        if (lane == kWarp - 1u) wsum[wid] = incl;
        __syncthreads();
        uint32_t before = 0u, total = 0u;
#pragma unroll
        for (uint32_t w = 0u; w < kSelWarps; ++w) {
            const uint32_t v = wsum[w];
            if (w < wid) before += v;
            total += v;
        }
        const uint32_t excl     = before + incl - packed;
        const uint32_t g_before = G + (excl & 0xFFFFu);
        const uint32_t e_before = Q + (excl >> 16);
        if (gt != 0u) {
            o[g_before + (e_before < rem_eq ? e_before : rem_eq)] = static_cast<int32_t>(j);
        } else if (eq != 0u && e_before < rem_eq) {
            o[g_before + e_before] = static_cast<int32_t>(j);
        }
        G += total & 0xFFFFu;
        Q += total >> 16;
        if (G + (Q < rem_eq ? Q : rem_eq) >= topk) break; // uniform: all topk slots written
    }
}

// =====================================================================================================================
// 7. Sparse / dense BF16 MQA (NoPE): 512 threads (16 warps) per (token t, kHG heads), fixed-order merge.
// =====================================================================================================================
inline constexpr uint32_t kMqaThreads = 512u;
inline constexpr uint32_t kMqaWarps   = kMqaThreads / kWarp; // 16
inline constexpr uint32_t kMqaSlots   = kMqaWarps / 2u;      // 8 shared merge slots

template <uint32_t kHG, uint32_t kDPL, bool kFp8>
__launch_bounds__(kMqaThreads, 1)
__global__ void nc_dsa_mqa_kernel(
    const uint16_t* __restrict__ q, const void* __restrict__ k_slab, const void* __restrict__ v_slab,
    const float* __restrict__ k_scale, const float* __restrict__ v_scale, const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ tok_slot, const int32_t* __restrict__ tok_pos, const int32_t* __restrict__ topk_pos,
    uint16_t* __restrict__ out, uint32_t maxp, uint32_t ptok, uint32_t Hq, uint32_t topk, float attn_scale,
    uint32_t num_pages, uint32_t num_slots) {
    constexpr uint32_t kD = kDPL * kWarp;
    __shared__ float   s_m[kMqaWarps][kHG];
    __shared__ float   s_l[kMqaWarps][kHG];
    __shared__ float   s_acc[kMqaSlots][kHG * kD]; // <= 32 KiB

    const uint32_t t    = blockIdx.x;
    const uint32_t h0   = blockIdx.y * kHG;
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = nc_lane();
    const uint32_t wid  = tid >> 5;

    const int32_t  ps     = tok_pos[t];
    const int32_t  sl     = tok_slot[t];
    const bool     live   = ps >= 0 && sl >= 0 && static_cast<uint32_t>(sl) < num_slots;
    const uint32_t L      = live ? static_cast<uint32_t>(ps) + 1u : 0u;
    const bool     sparse = topk_pos != nullptr && L > topk;
    const uint32_t n_item = sparse ? topk : L;
    const uint32_t pmax   = live ? static_cast<uint32_t>(ps) : 0u;

    const uint64_t q_row = uint64_t(t) * Hq * kD;
    float          qf[kHG][kDPL];
#pragma unroll
    for (uint32_t g = 0u; g < kHG; ++g) nc_load_bf16<kDPL>(q + q_row + uint64_t(h0 + g) * kD + lane * kDPL, qf[g]);

    float m[kHG], l[kHG], acc[kHG][kDPL];
#pragma unroll
    for (uint32_t g = 0u; g < kHG; ++g) {
        m[g] = -nc_inf();
        l[g] = 0.0f;
#pragma unroll
        for (uint32_t e = 0u; e < kDPL; ++e) acc[g][e] = 0.0f;
    }

    const int32_t* tk  = sparse ? topk_pos + uint64_t(t) * topk : nullptr;
    const int32_t* ptr = page_table + uint64_t(live ? static_cast<uint32_t>(sl) : 0u) * maxp;

    for (uint32_t idx = wid; idx < n_item; idx += kMqaWarps) { // warp-uniform control flow
        uint32_t j = idx;
        if (sparse) {
            const int32_t jj = tk[idx];
            if (jj < 0 || static_cast<uint32_t>(jj) > pmax) continue;
            j = static_cast<uint32_t>(jj);
        }
        const uint32_t lp = j / ptok;
        if (lp >= maxp) continue;
        const int32_t pg = ptr[lp];
        if (pg < 0 || static_cast<uint32_t>(pg) >= num_pages) continue;
        const uint64_t krow = uint64_t(static_cast<uint32_t>(pg)) * ptok + (j - lp * ptok);
        float          kf[kDPL], vf[kDPL];
        nc_load_kv<kDPL, kFp8>(k_slab, k_scale, krow, kD, lane * kDPL, kf);
        nc_load_kv<kDPL, kFp8>(v_slab, v_scale, krow, kD, lane * kDPL, vf);
#pragma unroll
        for (uint32_t g = 0u; g < kHG; ++g) {
            float part = __fmul_rn(qf[g][0], kf[0]);
#pragma unroll
            for (uint32_t e = 1u; e < kDPL; ++e) part = fmaf(qf[g][e], kf[e], part);
            const float s  = __fmul_rn(nc_warp_sum(part), attn_scale);
            const float mn = fmaxf(m[g], s);
            if (mn != -nc_inf()) {
                const float a = expf(m[g] - mn); // m = -inf -> 0
                const float p = expf(s - mn);
                l[g]          = fmaf(l[g], a, p);
#pragma unroll
                for (uint32_t e = 0u; e < kDPL; ++e) acc[g][e] = fmaf(p, vf[e], __fmul_rn(acc[g][e], a));
                m[g] = mn;
            }
        }
    }

    // Merge the 16 warp partials in fixed ascending warp order.
    if (lane == 0u) {
#pragma unroll
        for (uint32_t g = 0u; g < kHG; ++g) {
            s_m[wid][g] = m[g];
            s_l[wid][g] = l[g];
        }
    }
    __syncthreads();

    float f_self[kHG], l_tot[kHG];
#pragma unroll
    for (uint32_t g = 0u; g < kHG; ++g) {
        float mx = -nc_inf();
#pragma unroll
        for (uint32_t w = 0u; w < kMqaWarps; ++w) mx = fmaxf(mx, s_m[w][g]);
        f_self[g] = 0.0f;
        l_tot[g]  = 0.0f;
#pragma unroll
        for (uint32_t w = 0u; w < kMqaWarps; ++w) {
            const float mw = s_m[w][g];
            const float f  = (mw == -nc_inf()) ? 0.0f : expf(mw - mx);
            l_tot[g]       = __fadd_rn(l_tot[g], __fmul_rn(s_l[w][g], f));
            if (w == wid) f_self[g] = f;
        }
    }

    const uint32_t slot = wid & (kMqaSlots - 1u);
    if (wid < kMqaSlots) {
#pragma unroll
        for (uint32_t g = 0u; g < kHG; ++g) {
#pragma unroll
            for (uint32_t e = 0u; e < kDPL; ++e) {
                s_acc[slot][g * kD + lane * kDPL + e] = __fmul_rn(acc[g][e], f_self[g]);
            }
        }
    }
    __syncthreads();
    if (wid >= kMqaSlots) {
#pragma unroll
        for (uint32_t g = 0u; g < kHG; ++g) {
#pragma unroll
            for (uint32_t e = 0u; e < kDPL; ++e) {
                const uint32_t o = g * kD + lane * kDPL + e;
                s_acc[slot][o]   = __fadd_rn(s_acc[slot][o], __fmul_rn(acc[g][e], f_self[g]));
            }
        }
    }
    __syncthreads();

    if (tid < kD) {
        uint16_t* dst = out + q_row + uint64_t(h0) * kD;
#pragma unroll
        for (uint32_t g = 0u; g < kHG; ++g) {
            const uint32_t o   = g * kD + tid;
            float          sum = s_acc[0][o];
#pragma unroll
            for (uint32_t s = 1u; s < kMqaSlots; ++s) sum = __fadd_rn(sum, s_acc[s][o]);
            dst[o] = nc_f2bf16(l_tot[g] > 0.0f ? (sum / l_tot[g]) : 0.0f);
        }
    }
}

// =====================================================================================================================
// 7b. Split-K DSA Decode MQA (1 <= T <= 16, fixed S = 16 splits -> 0-bit rows-exact across T = 1..16).
// =====================================================================================================================
inline constexpr uint32_t kSplitkThreads = 128u;
inline constexpr uint32_t kSplitkWarps   = kSplitkThreads / kWarp; // 4
inline constexpr uint32_t kSplitkSlots   = kSplitkWarps / 2u;      // 2 (<= 8 KiB smem)

template <uint32_t kHG, uint32_t kDPL, bool kFp8, uint32_t kSplits>
__launch_bounds__(kSplitkThreads, 1)
__global__ void nc_dsa_mqa_splitk_kernel(
    const uint16_t* __restrict__ q, const void* __restrict__ k_slab, const void* __restrict__ v_slab,
    const float* __restrict__ k_scale, const float* __restrict__ v_scale, const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ tok_slot, const int32_t* __restrict__ tok_pos, const int32_t* __restrict__ topk_pos,
    float* __restrict__ partial_o, float* __restrict__ partial_m, float* __restrict__ partial_l, uint32_t total_blocks,
    uint32_t hg_cnt, uint32_t maxp, uint32_t ptok, uint32_t Hq, uint32_t topk, float attn_scale, uint32_t num_pages,
    uint32_t num_slots) {
    constexpr uint32_t kD = kDPL * kWarp;
    __shared__ float   s_m[kSplitkWarps][kHG];
    __shared__ float   s_l[kSplitkWarps][kHG];
    __shared__ float   s_acc[kSplitkSlots][kHG * kD]; // <= 8 KiB

    const uint32_t blk = blockIdx.x;
    if (blk >= total_blocks) return; // block-uniform
    const uint32_t s   = blk % kSplits;
    const uint32_t th  = blk / kSplits;
    const uint32_t hgi = th % hg_cnt;
    const uint32_t t   = th / hg_cnt;
    const uint32_t h0  = hgi * kHG;
    const uint32_t tid = threadIdx.x;

    const int32_t  ps     = tok_pos[t];
    const int32_t  sl     = tok_slot[t];
    const bool     live   = ps >= 0 && sl >= 0 && static_cast<uint32_t>(sl) < num_slots;
    const uint32_t L      = live ? static_cast<uint32_t>(ps) + 1u : 0u;
    const bool     sparse = topk_pos != nullptr && L > topk;
    const uint32_t n_item = sparse ? topk : L;
    const uint32_t pmax   = live ? static_cast<uint32_t>(ps) : 0u;

    const uint32_t chunk       = (n_item / kSplits) + ((n_item % kSplits) != 0u ? 1u : 0u);
    const uint64_t idx_begin64 = uint64_t(s) * chunk;

    // Empty split or inactive/padding token: write m=-inf, l=0, o=0 cleanly (block-uniform, no barriers).
    if (!live || idx_begin64 >= n_item) {
        if (tid < kHG) {
            const uint64_t sh_idx = (uint64_t(t) * Hq + (h0 + tid)) * kSplits + s;
            partial_m[sh_idx]     = -nc_inf();
            partial_l[sh_idx]     = 0.0f;
        }
#pragma unroll
        for (uint32_t g = 0u; g < kHG; ++g) {
            const uint64_t sh_idx = (uint64_t(t) * Hq + (h0 + g)) * kSplits + s;
            float*         dst    = partial_o + sh_idx * kD;
            for (uint32_t d = tid; d < kD; d += kSplitkThreads) dst[d] = 0.0f;
        }
        return;
    }

    const uint32_t idx_begin = static_cast<uint32_t>(idx_begin64);
    const uint64_t idx_end64 = idx_begin64 + chunk;
    const uint32_t idx_end   = (idx_end64 < n_item) ? static_cast<uint32_t>(idx_end64) : n_item;

    const uint32_t lane  = nc_lane();
    const uint32_t wid   = tid >> 5;
    const uint64_t q_row = uint64_t(t) * Hq * kD;

    float qf[kHG][kDPL];
#pragma unroll
    for (uint32_t g = 0u; g < kHG; ++g) nc_load_bf16<kDPL>(q + q_row + uint64_t(h0 + g) * kD + lane * kDPL, qf[g]);

    float m[kHG], l[kHG], acc[kHG][kDPL];
#pragma unroll
    for (uint32_t g = 0u; g < kHG; ++g) {
        m[g] = -nc_inf();
        l[g] = 0.0f;
#pragma unroll
        for (uint32_t e = 0u; e < kDPL; ++e) acc[g][e] = 0.0f;
    }

    const int32_t* tk  = sparse ? topk_pos + uint64_t(t) * topk : nullptr;
    const int32_t* ptr = page_table + uint64_t(static_cast<uint32_t>(sl)) * maxp;

    for (uint32_t idx = idx_begin + wid; idx < idx_end; idx += kSplitkWarps) { // warp-uniform control flow
        uint32_t j = idx;
        if (sparse) {
            const int32_t jj = tk[idx];
            if (jj < 0 || static_cast<uint32_t>(jj) > pmax) continue;
            j = static_cast<uint32_t>(jj);
        }
        const uint32_t lp = j / ptok;
        if (lp >= maxp) continue;
        const int32_t pg = ptr[lp];
        if (pg < 0 || static_cast<uint32_t>(pg) >= num_pages) continue;
        const uint64_t krow = uint64_t(static_cast<uint32_t>(pg)) * ptok + (j - lp * ptok);
        float          kf[kDPL], vf[kDPL];
        nc_load_kv<kDPL, kFp8>(k_slab, k_scale, krow, kD, lane * kDPL, kf);
        nc_load_kv<kDPL, kFp8>(v_slab, v_scale, krow, kD, lane * kDPL, vf);
#pragma unroll
        for (uint32_t g = 0u; g < kHG; ++g) {
            float part = __fmul_rn(qf[g][0], kf[0]);
#pragma unroll
            for (uint32_t e = 1u; e < kDPL; ++e) part = fmaf(qf[g][e], kf[e], part);
            const float sc = __fmul_rn(nc_warp_sum(part), attn_scale);
            const float mn = fmaxf(m[g], sc);
            if (mn != -nc_inf()) {
                const float a = expf(m[g] - mn); // m = -inf -> 0
                const float p = expf(sc - mn);
                l[g]          = fmaf(l[g], a, p);
#pragma unroll
                for (uint32_t e = 0u; e < kDPL; ++e) acc[g][e] = fmaf(p, vf[e], __fmul_rn(acc[g][e], a));
                m[g] = mn;
            }
        }
    }

    // Merge the 4 warp partials in fixed ascending warp order.
    if (lane == 0u) {
#pragma unroll
        for (uint32_t g = 0u; g < kHG; ++g) {
            s_m[wid][g] = m[g];
            s_l[wid][g] = l[g];
        }
    }
    __syncthreads();

    float mx_g[kHG], f_self[kHG], l_tot[kHG];
#pragma unroll
    for (uint32_t g = 0u; g < kHG; ++g) {
        float mx = -nc_inf();
#pragma unroll
        for (uint32_t w = 0u; w < kSplitkWarps; ++w) mx = fmaxf(mx, s_m[w][g]);
        mx_g[g]   = mx;
        f_self[g] = 0.0f;
        l_tot[g]  = 0.0f;
#pragma unroll
        for (uint32_t w = 0u; w < kSplitkWarps; ++w) {
            const float mw = s_m[w][g];
            const float f  = (mw == -nc_inf()) ? 0.0f : expf(mw - mx);
            l_tot[g]       = __fadd_rn(l_tot[g], __fmul_rn(s_l[w][g], f));
            if (w == wid) f_self[g] = f;
        }
    }

    const uint32_t slot = wid & (kSplitkSlots - 1u);
    if (wid < kSplitkSlots) {
#pragma unroll
        for (uint32_t g = 0u; g < kHG; ++g) {
#pragma unroll
            for (uint32_t e = 0u; e < kDPL; ++e) {
                s_acc[slot][g * kD + lane * kDPL + e] = __fmul_rn(acc[g][e], f_self[g]);
            }
        }
    }
    __syncthreads();
    if (wid >= kSplitkSlots) {
#pragma unroll
        for (uint32_t g = 0u; g < kHG; ++g) {
#pragma unroll
            for (uint32_t e = 0u; e < kDPL; ++e) {
                const uint32_t o = g * kD + lane * kDPL + e;
                s_acc[slot][o]   = __fadd_rn(s_acc[slot][o], __fmul_rn(acc[g][e], f_self[g]));
            }
        }
    }
    __syncthreads();

    if (tid == 0u) {
#pragma unroll
        for (uint32_t g = 0u; g < kHG; ++g) {
            const uint64_t sh_idx = (uint64_t(t) * Hq + (h0 + g)) * kSplits + s;
            partial_m[sh_idx]     = mx_g[g];
            partial_l[sh_idx]     = l_tot[g];
        }
    }
#pragma unroll
    for (uint32_t g = 0u; g < kHG; ++g) {
        const uint64_t sh_idx = (uint64_t(t) * Hq + (h0 + g)) * kSplits + s;
        float*         dst    = partial_o + sh_idx * kD;
        for (uint32_t d = tid; d < kD; d += kSplitkThreads) {
            const uint32_t o = g * kD + d;
            dst[d]           = __fadd_rn(s_acc[0][o], s_acc[1][o]);
        }
    }
}

template <uint32_t kD, uint32_t kSplits>
__launch_bounds__(kD)
__global__ void nc_dsa_mqa_splitk_reduce_kernel(const float* __restrict__ partial_o,
                                                const float* __restrict__ partial_m,
                                                const float* __restrict__ partial_l, uint16_t* __restrict__ out,
                                                uint32_t total_heads) {
    __shared__ float s_m[kSplits];
    __shared__ float s_l[kSplits];
    __shared__ float s_f[kSplits];
    __shared__ float s_ltot;

    const uint32_t blk = blockIdx.x;
    if (blk >= total_heads) return; // block-uniform
    const uint32_t tid = threadIdx.x;
    const uint64_t sh0 = uint64_t(blk) * kSplits;

    if (tid < kSplits) {
        s_m[tid] = partial_m[sh0 + tid];
        s_l[tid] = partial_l[sh0 + tid];
    }
    __syncthreads();

    if (tid == 0u) {
        float mx = -nc_inf();
#pragma unroll
        for (uint32_t s = 0u; s < kSplits; ++s) mx = fmaxf(mx, s_m[s]);
        float lt = 0.0f;
#pragma unroll
        for (uint32_t s = 0u; s < kSplits; ++s) {
            const float ms = s_m[s];
            const float ls = s_l[s];
            const float fs = (ms == -nc_inf() || ls == 0.0f) ? 0.0f : expf(ms - mx);
            s_f[s]         = fs;
            lt             = __fadd_rn(lt, __fmul_rn(ls, fs));
        }
        s_ltot = lt;
    }
    __syncthreads();

    const float lt  = s_ltot;
    float       acc = 0.0f;
    if (lt > 0.0f) {
        const float* ob = partial_o + sh0 * kD + tid;
#pragma unroll
        for (uint32_t s = 0u; s < kSplits; ++s) {
            const float fs = s_f[s];
            if (fs != 0.0f) acc = __fadd_rn(acc, __fmul_rn(ob[uint64_t(s) * kD], fs));
        }
    }
    out[uint64_t(blk) * kD + tid] = nc_f2bf16(lt > 0.0f ? (acc / lt) : 0.0f);
}

// =====================================================================================================================
// Host helpers
// =====================================================================================================================
Status nc_cuda(cudaError_t err, const char* op) {
    if (err == cudaSuccess) return Status::Ok();
    const ErrorCode code = (err == cudaErrorMemoryAllocation) ? ErrorCode::OutOfMemory : ErrorCode::BackendError;
    return Status::Err(code, std::string(op) + " failed: " + cudaGetErrorString(err));
}

Status nc_bad(const char* fn, const char* msg) {
    return Status::Err(ErrorCode::InvalidArgument, std::string(fn) + ": " + msg);
}

bool nc_aligned(const BufferView& v, uint64_t a) noexcept {
    return (v.dev_addr & (a - 1u)) == 0u;
}

bool nc_holds(const BufferView& v, uint64_t bytes) noexcept {
    return v.valid() && v.size >= bytes;
}

cudaStream_t nc_stream(CudaStream& stream) noexcept {
    return static_cast<cudaStream_t>(stream.raw_stream());
}

inline constexpr uint64_t kMaxGridX = 0x7FFFFFFFull;
inline constexpr uint64_t kMaxGridY = 65535u;

Status nc_launch_moe_reduce(cudaStream_t st, const float* part, const BufferView& ids, const BufferView& wts,
                            const BufferView& out, uint32_t T, uint32_t E, uint32_t topk, uint32_t k_in,
                            const char* fn) {
    const uint64_t n      = uint64_t(T) * k_in;
    const uint64_t blocks = (n + kEwThreads - 1u) / kEwThreads;
    if (blocks > kMaxGridX) return nc_bad(fn, "reduce grid too large");
    nc_mxfp4_moe_reduce_kernel<<<dim3(static_cast<uint32_t>(blocks)), dim3(kEwThreads), 0, st>>>(
        part, ids.dev_ptr<const int32_t>(), wts.dev_ptr<const float>(), out.dev_ptr<uint16_t>(), T, E, topk, k_in);
    return nc_cuda(cudaGetLastError(), "nc_mxfp4_moe(reduce)");
}

uint32_t nc_num_slots(const BufferView& pt, uint32_t maxp) noexcept {
    if (!pt.valid() || maxp == 0u) return 0u;
    const uint64_t n = pt.size / (uint64_t(maxp) * 4u);
    return n > 0xFFFFFFFFull ? 0xFFFFFFFFu : static_cast<uint32_t>(n);
}

uint32_t nc_num_pages(const BufferView& slab, uint32_t ptok, uint32_t dim) noexcept {
    if (!slab.valid() || ptok == 0u || dim == 0u) return 0u;
    const uint64_t n = slab.size / (uint64_t(ptok) * dim * 2u);
    return n > 0xFFFFFFFFull ? 0xFFFFFFFFu : static_cast<uint32_t>(n);
}

uint32_t nc_num_pages_fp8(const BufferView& slab, const BufferView& scale, uint32_t ptok, uint32_t dim) noexcept {
    if (!slab.valid() || !scale.valid() || ptok == 0u || dim == 0u) return 0u;
    const uint64_t n = std::min<uint64_t>(slab.size / (uint64_t(ptok) * dim), scale.size / (uint64_t(ptok) * 4u));
    return n > 0xFFFFFFFFull ? 0xFFFFFFFFu : static_cast<uint32_t>(n);
}

struct NcKvArgs {
    const void*  k;
    const void*  v;
    const float* ks;
    const float* vs;
};

template <uint32_t kHG, uint32_t kDPL, bool kFp8>
Status nc_launch_mqa(cudaStream_t st, uint32_t T, uint32_t Hq, const BufferView& q, const NcKvArgs& kv,
                     const BufferView& pt, const BufferView& slot, const BufferView& pos, const int32_t* tk,
                     const BufferView& out, uint32_t maxp, uint32_t ptok, uint32_t topk, float scale,
                     uint32_t num_pages, uint32_t num_slots) {
    nc_dsa_mqa_kernel<kHG, kDPL, kFp8><<<dim3(T, Hq / kHG), dim3(kMqaThreads), 0, st>>>(
        q.dev_ptr<const uint16_t>(), kv.k, kv.v, kv.ks, kv.vs, pt.dev_ptr<const int32_t>(),
        slot.dev_ptr<const int32_t>(), pos.dev_ptr<const int32_t>(), tk, out.dev_ptr<uint16_t>(), maxp, ptok, Hq, topk,
        scale, num_pages, num_slots);
    return nc_cuda(cudaGetLastError(), "nc_dsa_sparse_mqa");
}

template <uint32_t kDPL, bool kFp8>
Status nc_launch_mqa_hg(uint32_t hg, cudaStream_t st, uint32_t T, uint32_t Hq, const BufferView& q, const NcKvArgs& kv,
                        const BufferView& pt, const BufferView& slot, const BufferView& pos, const int32_t* tk,
                        const BufferView& out, uint32_t maxp, uint32_t ptok, uint32_t topk, float scale,
                        uint32_t num_pages, uint32_t num_slots) {
    if (hg >= 2u && (Hq % 2u) == 0u) {
        return nc_launch_mqa<2u, kDPL, kFp8>(st, T, Hq, q, kv, pt, slot, pos, tk, out, maxp, ptok, topk, scale,
                                             num_pages, num_slots);
    }
    return nc_launch_mqa<1u, kDPL, kFp8>(st, T, Hq, q, kv, pt, slot, pos, tk, out, maxp, ptok, topk, scale, num_pages,
                                         num_slots);
}

// Rollback / opt-in env knobs (default enabled unless noted; STATOR_NO_NC_*=1 disables).
std::atomic<int> g_nc_mqa_splitk_override{-1};
std::atomic<int> g_nc_moe_dedup_override{-1};
std::atomic<int> g_nc_moe_sparse_w2_override{-1};
std::atomic<int> g_nc_moe_sparse_w2_4w_override{-1};

bool nc_env_set(const char* name) noexcept {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
}

bool nc_mqa_splitk_env() noexcept {
    static const bool on = !nc_env_set("STATOR_NO_NC_MQA_SPLITK");
    return on;
}

bool nc_moe_dedup_env() noexcept {
    static const bool on = !nc_env_set("STATOR_NO_NC_MOE_DEDUP");
    return on;
}

bool nc_moe_sparse_w2_env() noexcept {
    static const bool on = !nc_env_set("STATOR_NO_NC_SPARSE_W2");
    return on;
}

bool nc_moe_sparse_w2_4w_env() noexcept {
    static const bool on =
        nc_env_set("STATOR_NC_W7_SPARSE_W2_4W") && !nc_env_set("STATOR_NO_NC_W7_SPARSE_W2_4W");
    return on;
}

// Stage-2 kernel mode: 0 = dense, 1 = 32-wide block skip, 2 = block skip + 4-wide group skip.
uint32_t nc_moe_sparse_w2_mode(bool allow) noexcept {
    if (!allow || !nc_moe_sparse_w2_enabled()) return 0u;
    return nc_moe_sparse_w2_4w_enabled() ? 2u : 1u;
}

template <uint32_t kHG, uint32_t kDPL, bool kFp8>
Status nc_launch_mqa_splitk(cudaStream_t st, uint32_t T, uint32_t Hq, const BufferView& q, const NcKvArgs& kv,
                            const BufferView& pt, const BufferView& slot, const BufferView& pos, const int32_t* tk,
                            float* partial_o, float* partial_m, float* partial_l, const BufferView& out, uint32_t maxp,
                            uint32_t ptok, uint32_t topk, float scale, uint32_t num_pages, uint32_t num_slots) {
    constexpr uint32_t kSplits      = kNcMqaSplitkSplits;
    constexpr uint32_t kD           = kDPL * kWarp;
    const uint32_t     hg_cnt       = Hq / kHG;
    const uint64_t     total_blks64 = uint64_t(T) * hg_cnt * kSplits;
    const uint64_t     total_hds64  = uint64_t(T) * Hq;
    if (total_blks64 > kMaxGridX || total_hds64 > kMaxGridX) {
        return nc_bad("nc_dsa_sparse_mqa_splitk", "grid too large");
    }
    const uint32_t total_blks = static_cast<uint32_t>(total_blks64);
    const uint32_t total_hds  = static_cast<uint32_t>(total_hds64);

    nc_dsa_mqa_splitk_kernel<kHG, kDPL, kFp8, kSplits><<<dim3(total_blks), dim3(kSplitkThreads), 0, st>>>(
        q.dev_ptr<const uint16_t>(), kv.k, kv.v, kv.ks, kv.vs, pt.dev_ptr<const int32_t>(),
        slot.dev_ptr<const int32_t>(), pos.dev_ptr<const int32_t>(), tk, partial_o, partial_m, partial_l, total_blks,
        hg_cnt, maxp, ptok, Hq, topk, scale, num_pages, num_slots);
    const Status s = nc_cuda(cudaGetLastError(), "nc_dsa_sparse_mqa_splitk(pass1)");
    if (!s.ok()) return s;

    nc_dsa_mqa_splitk_reduce_kernel<kD, kSplits><<<dim3(total_hds), dim3(kD), 0, st>>>(
        partial_o, partial_m, partial_l, out.dev_ptr<uint16_t>(), total_hds);
    return nc_cuda(cudaGetLastError(), "nc_dsa_sparse_mqa_splitk(reduce)");
}

template <uint32_t kDPL, bool kFp8>
Status nc_launch_mqa_splitk_hg(uint32_t hg, cudaStream_t st, uint32_t T, uint32_t Hq, const BufferView& q,
                               const NcKvArgs& kv, const BufferView& pt, const BufferView& slot, const BufferView& pos,
                               const int32_t* tk, float* partial_o, float* partial_m, float* partial_l,
                               const BufferView& out, uint32_t maxp, uint32_t ptok, uint32_t topk, float scale,
                               uint32_t num_pages, uint32_t num_slots) {
    if (hg >= 2u && (Hq % 2u) == 0u) {
        return nc_launch_mqa_splitk<2u, kDPL, kFp8>(st, T, Hq, q, kv, pt, slot, pos, tk, partial_o, partial_m,
                                                    partial_l, out, maxp, ptok, topk, scale, num_pages, num_slots);
    }
    return nc_launch_mqa_splitk<1u, kDPL, kFp8>(st, T, Hq, q, kv, pt, slot, pos, tk, partial_o, partial_m, partial_l,
                                                out, maxp, ptok, topk, scale, num_pages, num_slots);
}

Status nc_launch_dsa_mqa_single(CudaStream& stream, BufferView q_bf16, BufferView k_slab, BufferView v_slab,
                                BufferView page_table_i32, BufferView tok_slot_i32, BufferView tok_pos_i32,
                                BufferView topk_pos_i32, BufferView out_bf16, uint32_t num_tokens,
                                uint32_t max_pages_per_slot, uint32_t page_tokens, uint32_t num_q_heads_local,
                                uint32_t kv_head_dim, uint32_t topk, float attn_scale, BufferView k_scale_f32,
                                BufferView v_scale_f32, const char* fn) {
    const bool fp8 = k_scale_f32.valid() || v_scale_f32.valid();
    if (fp8 && (!k_scale_f32.valid() || !v_scale_f32.valid())) return nc_bad(fn, "FP8 KV needs both K and V scales");
    if (num_tokens == 0u) return Status::Ok();
    if (kv_head_dim != 128u && kv_head_dim != 256u) {
        return Status::Err(ErrorCode::Unsupported, std::string(fn) + ": kv_head_dim must be 128 or 256");
    }
    if (num_q_heads_local == 0u || num_q_heads_local > kMaxGridY) return nc_bad(fn, "num_q_heads_local out of range");
    if (max_pages_per_slot == 0u || page_tokens == 0u) return nc_bad(fn, "max_pages_per_slot, page_tokens must be > 0");
    if (num_tokens > kMaxGridX) return nc_bad(fn, "num_tokens too large");
    const uint64_t T      = num_tokens;
    const uint64_t qbytes = T * num_q_heads_local * kv_head_dim * 2u;
    if (!nc_holds(q_bf16, qbytes) || !nc_holds(out_bf16, qbytes) || !nc_holds(tok_slot_i32, T * 4u) ||
        !nc_holds(tok_pos_i32, T * 4u)) {
        return nc_bad(fn, "views too small");
    }
    const bool sparse = topk_pos_i32.valid();
    if (sparse) {
        if (topk == 0u) return nc_bad(fn, "topk must be > 0 when topk_pos_i32 is given");
        if (topk_pos_i32.size < T * topk * 4u || !nc_aligned(topk_pos_i32, 4u)) return nc_bad(fn, "topk_pos_i32 too small");
    }
    const uint32_t num_slots = nc_num_slots(page_table_i32, max_pages_per_slot);
    const uint32_t num_pages =
        fp8 ? std::min(nc_num_pages_fp8(k_slab, k_scale_f32, page_tokens, kv_head_dim),
                       nc_num_pages_fp8(v_slab, v_scale_f32, page_tokens, kv_head_dim))
            : std::min(nc_num_pages(k_slab, page_tokens, kv_head_dim), nc_num_pages(v_slab, page_tokens, kv_head_dim));
    if (num_slots == 0u || num_pages == 0u) return nc_bad(fn, "page table / slabs smaller than one slot / page");
    const uint64_t kv_al = fp8 ? 8u : 16u;
    if (!nc_aligned(q_bf16, 16u) || !nc_aligned(k_slab, kv_al) || !nc_aligned(v_slab, kv_al) ||
        !nc_aligned(out_bf16, 2u) || !nc_aligned(page_table_i32, 4u) || !nc_aligned(tok_slot_i32, 4u) ||
        !nc_aligned(tok_pos_i32, 4u) || (fp8 && (!nc_aligned(k_scale_f32, 4u) || !nc_aligned(v_scale_f32, 4u)))) {
        return nc_bad(fn, "alignment (q 16 B, k/v 16 B BF16 / 8 B FP8, I32/F32 4 B) required");
    }
    uint32_t hg = 1u;
    if ((num_q_heads_local % 2u) == 0u && T * (num_q_heads_local / 2u) >= 96u) {
        hg = 2u;
    }
    const cudaStream_t st = nc_stream(stream);
    const int32_t*     tk = sparse ? topk_pos_i32.dev_ptr<const int32_t>() : nullptr;
    const NcKvArgs     kv{k_slab.dev_ptr<const void>(), v_slab.dev_ptr<const void>(),
                      fp8 ? k_scale_f32.dev_ptr<const float>() : nullptr,
                      fp8 ? v_scale_f32.dev_ptr<const float>() : nullptr};
#define NC_MQA(DPL, F8)                                                                                                  \
    return nc_launch_mqa_hg<DPL, F8>(hg, st, num_tokens, num_q_heads_local, q_bf16, kv, page_table_i32, tok_slot_i32,   \
                                     tok_pos_i32, tk, out_bf16, max_pages_per_slot, page_tokens, topk, attn_scale,       \
                                     num_pages, num_slots)
    if (kv_head_dim == 256u) {
        if (fp8) NC_MQA(8u, true);
        NC_MQA(8u, false);
    }
    if (fp8) NC_MQA(4u, true);
    NC_MQA(4u, false);
#undef NC_MQA
}

} // namespace

// =====================================================================================================================
// Public rollback / test-override knobs
// =====================================================================================================================
bool nc_mqa_splitk_enabled() noexcept {
    const int ov = g_nc_mqa_splitk_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    return nc_mqa_splitk_env();
}

void nc_set_mqa_splitk_override_for_test(int mode) noexcept {
    g_nc_mqa_splitk_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

bool nc_moe_dedup_enabled() noexcept {
    const int ov = g_nc_moe_dedup_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    return nc_moe_dedup_env();
}

void nc_set_moe_dedup_override_for_test(int mode) noexcept {
    g_nc_moe_dedup_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

bool nc_moe_sparse_w2_enabled() noexcept {
    const int ov = g_nc_moe_sparse_w2_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    return nc_moe_sparse_w2_env();
}

void nc_set_moe_sparse_w2_override_for_test(int mode) noexcept {
    g_nc_moe_sparse_w2_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

bool nc_moe_sparse_w2_4w_enabled() noexcept {
    const int ov = g_nc_moe_sparse_w2_4w_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    return nc_moe_sparse_w2_4w_env();
}

void nc_set_moe_sparse_w2_4w_override_for_test(int mode) noexcept {
    g_nc_moe_sparse_w2_4w_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

// =====================================================================================================================
// Public launchers
// =====================================================================================================================
Status nc_clamped_relu2_bf16(CudaStream& stream, BufferView in_bf16, BufferView out_bf16, uint64_t num_elems,
                             float clamp_scale) {
    constexpr const char* fn = "nc_clamped_relu2_bf16";
    if (num_elems == 0u) return Status::Ok();
    if (!(clamp_scale > 0.0f) || !std::isfinite(clamp_scale)) return nc_bad(fn, "clamp_scale must be finite > 0");
    if (num_elems > (~uint64_t(0) >> 2)) return nc_bad(fn, "num_elems too large");
    if (!nc_holds(in_bf16, num_elems * 2u) || !nc_holds(out_bf16, num_elems * 2u)) return nc_bad(fn, "views too small");
    if (!nc_aligned(in_bf16, 2u) || !nc_aligned(out_bf16, 2u)) return nc_bad(fn, "2 B alignment required");
    const uint64_t blocks = std::min<uint64_t>((num_elems + kEwThreads - 1u) / kEwThreads, 8192u);
    nc_clamped_relu2_kernel<<<dim3(static_cast<uint32_t>(blocks)), dim3(kEwThreads), 0, nc_stream(stream)>>>(
        in_bf16.dev_ptr<const uint16_t>(), out_bf16.dev_ptr<uint16_t>(), num_elems, clamp_scale);
    return nc_cuda(cudaGetLastError(), fn);
}

Status nc_moe_router_topk(CudaStream& stream, BufferView logits_f32, BufferView biases_f32, BufferView topk_ids_i32,
                          BufferView topk_weights_f32, uint32_t num_tokens, uint32_t num_experts, uint32_t topk,
                          float routed_scale, bool bias_on_logits) {
    constexpr const char* fn = "nc_moe_router_topk";
    if (num_tokens == 0u) return Status::Ok();
    if (num_experts == 0u || num_experts > kNcRouterMaxExperts) {
        return Status::Err(ErrorCode::Unsupported, std::string(fn) + ": num_experts must be in [1, 512]");
    }
    if (topk == 0u || topk > kNcRouterMaxTopk || topk > num_experts) return nc_bad(fn, "topk must be in [1, min(32, E)]");
    const uint64_t T = num_tokens;
    if (!nc_holds(logits_f32, T * num_experts * 4u) || !nc_holds(biases_f32, uint64_t(num_experts) * 4u) ||
        !nc_holds(topk_ids_i32, T * topk * 4u) || !nc_holds(topk_weights_f32, T * topk * 4u)) {
        return nc_bad(fn, "views too small");
    }
    if (!nc_aligned(logits_f32, 4u) || !nc_aligned(biases_f32, 4u) || !nc_aligned(topk_ids_i32, 4u) ||
        !nc_aligned(topk_weights_f32, 4u)) {
        return nc_bad(fn, "4 B alignment required");
    }
    constexpr uint32_t kTokPerBlock = kRtThreads / kWarp;
    const uint64_t     blocks       = (T + kTokPerBlock - 1u) / kTokPerBlock;
    if (blocks > kMaxGridX) return nc_bad(fn, "num_tokens too large");
    nc_moe_router_topk_kernel<<<dim3(static_cast<uint32_t>(blocks)), dim3(kRtThreads), 0, nc_stream(stream)>>>(
        logits_f32.dev_ptr<const float>(), biases_f32.dev_ptr<const float>(), topk_ids_i32.dev_ptr<int32_t>(),
        topk_weights_f32.dev_ptr<float>(), num_tokens, num_experts, topk, routed_scale, bias_on_logits ? 1u : 0u);
    return nc_cuda(cudaGetLastError(), fn);
}

Status nc_mxfp4_dequant_to_f32(CudaStream& stream, BufferView packed_u8, BufferView scales_ue8m0_u8, BufferView out_f32,
                               uint64_t rows, uint64_t packed_cols) {
    constexpr const char* fn = "nc_mxfp4_dequant_to_f32";
    if (rows == 0u || packed_cols == 0u) return Status::Ok();
    if (packed_cols % 16u != 0u) return nc_bad(fn, "packed_cols must be a multiple of 16 (whole 32-element blocks)");
    if (packed_cols > (uint64_t(1) << 32) || rows > (uint64_t(1) << 32) || rows * packed_cols > (uint64_t(1) << 56)) {
        return nc_bad(fn, "shape too large");
    }
    const uint64_t nbytes = rows * packed_cols;
    if (!nc_holds(packed_u8, nbytes) || !nc_holds(scales_ue8m0_u8, nbytes / 16u) || !nc_holds(out_f32, nbytes * 8u)) {
        return nc_bad(fn, "views too small");
    }
    if (!nc_aligned(packed_u8, 4u) || !nc_aligned(out_f32, 16u)) return nc_bad(fn, "packed 4 B / out 16 B alignment");
    const uint64_t words  = nbytes / 4u;
    const uint64_t blocks = std::min<uint64_t>((words + kEwThreads - 1u) / kEwThreads, 16384u);
    nc_mxfp4_dequant_kernel<<<dim3(static_cast<uint32_t>(blocks)), dim3(kEwThreads), 0, nc_stream(stream)>>>(
        packed_u8.dev_ptr<const uint32_t>(), scales_ue8m0_u8.dev_ptr<const uint8_t>(), out_f32.dev_ptr<float>(), rows,
        packed_cols / 4u);
    return nc_cuda(cudaGetLastError(), fn);
}

Status nc_mxfp4_moe_forward(CudaStream& stream, BufferView x_bf16, BufferView w1_packed_u8, BufferView w1_scale_u8,
                            BufferView w2_packed_u8, BufferView w2_scale_u8, BufferView topk_ids_i32,
                            BufferView topk_weights_f32, BufferView workspace_f32, BufferView out_bf16,
                            uint32_t num_tokens, uint32_t num_experts, uint32_t topk, uint32_t k_in,
                            uint32_t n_inter_local, float clamp_scale, bool allow_sparse_w2) {
    constexpr const char* fn = "nc_mxfp4_moe_forward";
    if (num_tokens == 0u) return Status::Ok();
    if (num_experts == 0u || topk == 0u) return nc_bad(fn, "num_experts and topk must be > 0");
    if (k_in == 0u || k_in % 32u != 0u || k_in > kNcMoeMaxDim) return nc_bad(fn, "k_in must be a multiple of 32 <= 4096");
    if (n_inter_local == 0u || n_inter_local % 32u != 0u || n_inter_local > kNcMoeMaxDim) {
        return nc_bad(fn, "n_inter_local must be a multiple of 32 <= 4096");
    }
    if (!(clamp_scale > 0.0f) || !std::isfinite(clamp_scale)) return nc_bad(fn, "clamp_scale must be finite > 0");
    const uint64_t T = num_tokens;
    const uint64_t P = T * topk;
    if (P > 0xFFFFFFFFull) return nc_bad(fn, "num_tokens * topk overflows");
    const uint64_t E = num_experts, K = k_in, N = n_inter_local;
    if (!nc_holds(x_bf16, T * K * 2u) || !nc_holds(w1_packed_u8, E * N * (K / 2u)) ||
        !nc_holds(w1_scale_u8, E * N * (K / 32u)) || !nc_holds(w2_packed_u8, E * K * (N / 2u)) ||
        !nc_holds(w2_scale_u8, E * K * (N / 32u)) || !nc_holds(topk_ids_i32, P * 4u) ||
        !nc_holds(topk_weights_f32, P * 4u) ||
        !nc_holds(workspace_f32, nc_mxfp4_moe_workspace_bytes(num_tokens, topk, n_inter_local, k_in)) ||
        !nc_holds(out_bf16, T * K * 2u)) {
        return nc_bad(fn, "views too small");
    }
    if (!nc_aligned(x_bf16, 4u) || !nc_aligned(w1_packed_u8, 16u) || !nc_aligned(w2_packed_u8, 16u) ||
        !nc_aligned(topk_ids_i32, 4u) || !nc_aligned(topk_weights_f32, 4u) || !nc_aligned(workspace_f32, 16u) ||
        !nc_aligned(out_bf16, 2u)) {
        return nc_bad(fn, "alignment (x/ids 4 B, packed weights + workspace 16 B) required");
    }
    const cudaStream_t st    = nc_stream(stream);
    float*             inter = workspace_f32.dev_ptr<float>();
    float*             part  = inter + P * N; // 16 B aligned: P * N * 4 % 16 == 0 (N % 32 == 0)

    const auto*    w1 = w1_packed_u8.dev_ptr<const uint4>();
    const auto*    w2 = w2_packed_u8.dev_ptr<const uint4>();
    const auto*    s1 = w1_scale_u8.dev_ptr<const uint8_t>();
    const auto*    s2 = w2_scale_u8.dev_ptr<const uint8_t>();
    const auto*    id = topk_ids_i32.dev_ptr<const int32_t>();
    const auto*    xb = x_bf16.dev_ptr<const uint16_t>();
    const uint32_t pp = static_cast<uint32_t>(P);

    for (uint32_t stage = 1u; stage <= 2u; ++stage) {
        const uint32_t rows  = (stage == 1u) ? n_inter_local : k_in;
        const uint32_t lpr   = nc_moe_lpr(((stage == 1u) ? k_in : n_inter_local) / 32u);
        const uint32_t tiles = rows / (kMoeWarps * (kWarp / lpr));
        const uint64_t g     = P * tiles;
        if (g > kMaxGridX) return nc_bad(fn, "MoE grid too large");
        const uint32_t gx = static_cast<uint32_t>(g);
        if (stage == 1u) {
            if (lpr == 32u) {
                nc_mxfp4_moe_s1_kernel<32u><<<dim3(gx), dim3(kMoeThreads), 0, st>>>(
                    xb, w1, s1, id, inter, pp, num_experts, topk, k_in, n_inter_local, tiles, clamp_scale);
            } else if (lpr == 16u) {
                nc_mxfp4_moe_s1_kernel<16u><<<dim3(gx), dim3(kMoeThreads), 0, st>>>(
                    xb, w1, s1, id, inter, pp, num_experts, topk, k_in, n_inter_local, tiles, clamp_scale);
            } else {
                nc_mxfp4_moe_s1_kernel<8u><<<dim3(gx), dim3(kMoeThreads), 0, st>>>(
                    xb, w1, s1, id, inter, pp, num_experts, topk, k_in, n_inter_local, tiles, clamp_scale);
            }
        } else {
            const uint32_t sp_w2 = nc_moe_sparse_w2_mode(allow_sparse_w2);
            if (lpr == 32u) {
                nc_mxfp4_moe_s2_kernel<32u><<<dim3(gx), dim3(kMoeThreads), 0, st>>>(
                    inter, w2, s2, id, part, pp, num_experts, k_in, n_inter_local, tiles, sp_w2);
            } else if (lpr == 16u) {
                nc_mxfp4_moe_s2_kernel<16u><<<dim3(gx), dim3(kMoeThreads), 0, st>>>(
                    inter, w2, s2, id, part, pp, num_experts, k_in, n_inter_local, tiles, sp_w2);
            } else {
                nc_mxfp4_moe_s2_kernel<8u><<<dim3(gx), dim3(kMoeThreads), 0, st>>>(
                    inter, w2, s2, id, part, pp, num_experts, k_in, n_inter_local, tiles, sp_w2);
            }
        }
        const Status s = nc_cuda(cudaGetLastError(), stage == 1u ? "nc_mxfp4_moe_forward(stage1)"
                                                                 : "nc_mxfp4_moe_forward(stage2)");
        if (!s.ok()) return s;
    }
    return nc_launch_moe_reduce(st, part, topk_ids_i32, topk_weights_f32, out_bf16, num_tokens, num_experts, topk, k_in,
                                fn);
}

Status nc_mxfp4_moe_small_dedup(CudaStream& stream, BufferView x_bf16, BufferView w1_packed_u8, BufferView w1_scale_u8,
                                BufferView w2_packed_u8, BufferView w2_scale_u8, BufferView topk_ids_i32,
                                BufferView topk_weights_f32, BufferView workspace_f32, BufferView dedup_scratch_u8,
                                BufferView out_bf16, uint32_t num_tokens, uint32_t num_experts, uint32_t topk,
                                uint32_t k_in, uint32_t n_inter_local, float clamp_scale, bool allow_sparse_w2) {
    constexpr const char* fn = "nc_mxfp4_moe_small_dedup";
    if (num_tokens == 0u) return Status::Ok();
    if (!nc_moe_dedup_enabled() || !nc_mxfp4_moe_small_dedup_supported(num_tokens, num_experts, topk) ||
        !dedup_scratch_u8.valid()) {
        return nc_mxfp4_moe_forward(stream, x_bf16, w1_packed_u8, w1_scale_u8, w2_packed_u8, w2_scale_u8, topk_ids_i32,
                                    topk_weights_f32, workspace_f32, out_bf16, num_tokens, num_experts, topk, k_in,
                                    n_inter_local, clamp_scale, allow_sparse_w2);
    }
    if (k_in == 0u || k_in % 32u != 0u || k_in > kNcMoeMaxDim) return nc_bad(fn, "k_in must be a multiple of 32 <= 4096");
    if (n_inter_local == 0u || n_inter_local % 32u != 0u || n_inter_local > kNcMoeMaxDim) {
        return nc_bad(fn, "n_inter_local must be a multiple of 32 <= 4096");
    }
    if (!(clamp_scale > 0.0f) || !std::isfinite(clamp_scale)) return nc_bad(fn, "clamp_scale must be finite > 0");
    const uint64_t T = num_tokens, P = T * topk, E = num_experts, K = k_in, N = n_inter_local;
    if (!nc_holds(x_bf16, T * K * 2u) || !nc_holds(w1_packed_u8, E * N * (K / 2u)) ||
        !nc_holds(w1_scale_u8, E * N * (K / 32u)) || !nc_holds(w2_packed_u8, E * K * (N / 2u)) ||
        !nc_holds(w2_scale_u8, E * K * (N / 32u)) || !nc_holds(topk_ids_i32, P * 4u) ||
        !nc_holds(topk_weights_f32, P * 4u) ||
        !nc_holds(workspace_f32, nc_mxfp4_moe_workspace_bytes(num_tokens, topk, n_inter_local, k_in)) ||
        !nc_holds(dedup_scratch_u8, nc_mxfp4_moe_small_dedup_scratch_bytes(num_tokens, topk)) ||
        !nc_holds(out_bf16, T * K * 2u)) {
        return nc_bad(fn, "views too small");
    }
    if (!nc_aligned(x_bf16, 4u) || !nc_aligned(w1_packed_u8, 16u) || !nc_aligned(w2_packed_u8, 16u) ||
        !nc_aligned(topk_ids_i32, 4u) || !nc_aligned(topk_weights_f32, 4u) || !nc_aligned(workspace_f32, 16u) ||
        !nc_aligned(dedup_scratch_u8, 16u) || !nc_aligned(out_bf16, 2u)) {
        return nc_bad(fn, "alignment (x/ids 4 B, packed weights + workspace + dedup_scratch 16 B) required");
    }

    uint8_t* base = dedup_scratch_u8.dev_ptr<uint8_t>();
    auto     take = [&](uint64_t bytes) {
        uint8_t* p = base;
        base += nc_moe_align256(bytes);
        return p;
    };
    uint32_t* unique_eid = reinterpret_cast<uint32_t*>(take(P * 4u));
    uint32_t* bucket_off = reinterpret_cast<uint32_t*>(take(P * 4u));
    uint32_t* bucket_cnt = reinterpret_cast<uint32_t*>(take(P * 4u));
    uint32_t* pair_list  = reinterpret_cast<uint32_t*>(take(P * 4u));
    uint32_t* d_u_count  = reinterpret_cast<uint32_t*>(take(16u));

    const cudaStream_t st    = nc_stream(stream);
    float*             inter = workspace_f32.dev_ptr<float>();
    float*             part  = inter + P * N;
    const uint32_t     pp    = static_cast<uint32_t>(P);
    const uint32_t     max_u = static_cast<uint32_t>(std::min<uint64_t>(P, E));

    nc_mxfp4_moe_small_dedup_bucket_kernel<<<dim3(1), dim3(kBkThreads), 0, st>>>(
        topk_ids_i32.dev_ptr<const int32_t>(), pp, num_experts, unique_eid, bucket_off, bucket_cnt, pair_list,
        d_u_count);
    Status st_err = nc_cuda(cudaGetLastError(), "nc_mxfp4_moe_small_dedup(bucket)");
    if (!st_err.ok()) return st_err;

    const auto* w1 = w1_packed_u8.dev_ptr<const uint4>();
    const auto* w2 = w2_packed_u8.dev_ptr<const uint4>();
    const auto* s1 = w1_scale_u8.dev_ptr<const uint8_t>();
    const auto* s2 = w2_scale_u8.dev_ptr<const uint8_t>();
    const auto* xb = x_bf16.dev_ptr<const uint16_t>();

    for (uint32_t stage = 1u; stage <= 2u; ++stage) {
        const uint32_t rows  = (stage == 1u) ? n_inter_local : k_in;
        const uint32_t lpr   = nc_moe_lpr(((stage == 1u) ? k_in : n_inter_local) / 32u);
        const uint32_t tiles = rows / (kMoeWarps * (kWarp / lpr));
        const uint64_t g     = uint64_t(max_u) * tiles;
        if (g > kMaxGridX) return nc_bad(fn, "MoE dedup grid too large");
        const uint32_t gx = static_cast<uint32_t>(g);
        if (stage == 1u) {
            if (lpr == 32u) {
                nc_mxfp4_moe_dedup_s1_kernel<32u><<<dim3(gx), dim3(kMoeThreads), 0, st>>>(
                    xb, w1, s1, unique_eid, bucket_off, bucket_cnt, pair_list, d_u_count, inter, max_u, topk, k_in,
                    n_inter_local, tiles, clamp_scale);
            } else if (lpr == 16u) {
                nc_mxfp4_moe_dedup_s1_kernel<16u><<<dim3(gx), dim3(kMoeThreads), 0, st>>>(
                    xb, w1, s1, unique_eid, bucket_off, bucket_cnt, pair_list, d_u_count, inter, max_u, topk, k_in,
                    n_inter_local, tiles, clamp_scale);
            } else {
                nc_mxfp4_moe_dedup_s1_kernel<8u><<<dim3(gx), dim3(kMoeThreads), 0, st>>>(
                    xb, w1, s1, unique_eid, bucket_off, bucket_cnt, pair_list, d_u_count, inter, max_u, topk, k_in,
                    n_inter_local, tiles, clamp_scale);
            }
        } else {
            const uint32_t sp_w2 = nc_moe_sparse_w2_mode(allow_sparse_w2);
            if (lpr == 32u) {
                nc_mxfp4_moe_dedup_s2_kernel<32u><<<dim3(gx), dim3(kMoeThreads), 0, st>>>(
                    inter, w2, s2, unique_eid, bucket_off, bucket_cnt, pair_list, d_u_count, part, max_u, k_in,
                    n_inter_local, tiles, sp_w2);
            } else if (lpr == 16u) {
                nc_mxfp4_moe_dedup_s2_kernel<16u><<<dim3(gx), dim3(kMoeThreads), 0, st>>>(
                    inter, w2, s2, unique_eid, bucket_off, bucket_cnt, pair_list, d_u_count, part, max_u, k_in,
                    n_inter_local, tiles, sp_w2);
            } else {
                nc_mxfp4_moe_dedup_s2_kernel<8u><<<dim3(gx), dim3(kMoeThreads), 0, st>>>(
                    inter, w2, s2, unique_eid, bucket_off, bucket_cnt, pair_list, d_u_count, part, max_u, k_in,
                    n_inter_local, tiles, sp_w2);
            }
        }
        st_err = nc_cuda(cudaGetLastError(), stage == 1u ? "nc_mxfp4_moe_small_dedup(stage1)"
                                                         : "nc_mxfp4_moe_small_dedup(stage2)");
        if (!st_err.ok()) return st_err;
    }
    return nc_launch_moe_reduce(st, part, topk_ids_i32, topk_weights_f32, out_bf16, num_tokens, num_experts, topk, k_in,
                                fn);
}

Status nc_dsa_kv_cache_write(CudaStream& stream, BufferView k_bf16, BufferView v_bf16, BufferView idx_k_bf16,
                             BufferView k_slab, BufferView v_slab, BufferView idx_k_slab, BufferView page_table_i32,
                             BufferView tok_slot_i32, BufferView tok_pos_i32, uint32_t num_tokens,
                             uint32_t max_pages_per_slot, uint32_t page_tokens, uint32_t kv_head_dim,
                             uint32_t idx_head_dim, BufferView k_scale_f32, BufferView v_scale_f32,
                             BufferView idx_k_scale_f32) {
    constexpr const char* fn = "nc_dsa_kv_cache_write";
    if (num_tokens == 0u) return Status::Ok();
    if (max_pages_per_slot == 0u || page_tokens == 0u || kv_head_dim == 0u || idx_head_dim == 0u) {
        return nc_bad(fn, "max_pages_per_slot, page_tokens, kv_head_dim, idx_head_dim must be > 0");
    }
    if (num_tokens > kMaxGridX) return nc_bad(fn, "num_tokens too large");
    const uint64_t T = num_tokens;
    if (!nc_holds(k_bf16, T * kv_head_dim * 2u) || !nc_holds(v_bf16, T * kv_head_dim * 2u) ||
        !nc_holds(idx_k_bf16, T * idx_head_dim * 2u) || !nc_holds(tok_slot_i32, T * 4u) ||
        !nc_holds(tok_pos_i32, T * 4u)) {
        return nc_bad(fn, "views too small");
    }
    const bool fp8 = k_scale_f32.valid() || v_scale_f32.valid() || idx_k_scale_f32.valid();
    if (fp8) {
        if (!k_scale_f32.valid() || !v_scale_f32.valid() || !idx_k_scale_f32.valid()) {
            return nc_bad(fn, "FP8 KV needs all three scale views (K, V, indexer K)");
        }
        if (kv_head_dim % 8u != 0u || idx_head_dim % 8u != 0u) return nc_bad(fn, "FP8 KV needs dims % 8 == 0");
        const uint32_t num_slots = nc_num_slots(page_table_i32, max_pages_per_slot);
        const uint32_t num_pages = std::min(nc_num_pages_fp8(k_slab, k_scale_f32, page_tokens, kv_head_dim),
                                            std::min(nc_num_pages_fp8(v_slab, v_scale_f32, page_tokens, kv_head_dim),
                                                     nc_num_pages_fp8(idx_k_slab, idx_k_scale_f32, page_tokens,
                                                                      idx_head_dim)));
        if (num_slots == 0u || num_pages == 0u) return nc_bad(fn, "page table / slabs smaller than one slot / page");
        if (!nc_aligned(k_bf16, 16u) || !nc_aligned(v_bf16, 16u) || !nc_aligned(idx_k_bf16, 16u) ||
            !nc_aligned(k_slab, 8u) || !nc_aligned(v_slab, 8u) || !nc_aligned(idx_k_slab, 8u) ||
            !nc_aligned(k_scale_f32, 4u) || !nc_aligned(v_scale_f32, 4u) || !nc_aligned(idx_k_scale_f32, 4u) ||
            !nc_aligned(page_table_i32, 4u) || !nc_aligned(tok_slot_i32, 4u) || !nc_aligned(tok_pos_i32, 4u)) {
            return nc_bad(fn, "alignment (k / v / ik 16 B, FP8 slabs 8 B, scales / I32 4 B) required");
        }
        nc_dsa_kv_write_fp8_kernel<<<dim3(num_tokens), dim3(kKv8Threads), 0, nc_stream(stream)>>>(
            k_bf16.dev_ptr<const uint16_t>(), v_bf16.dev_ptr<const uint16_t>(), idx_k_bf16.dev_ptr<const uint16_t>(),
            k_slab.dev_ptr<uint8_t>(), v_slab.dev_ptr<uint8_t>(), idx_k_slab.dev_ptr<uint8_t>(),
            k_scale_f32.dev_ptr<float>(), v_scale_f32.dev_ptr<float>(), idx_k_scale_f32.dev_ptr<float>(),
            page_table_i32.dev_ptr<const int32_t>(), tok_slot_i32.dev_ptr<const int32_t>(),
            tok_pos_i32.dev_ptr<const int32_t>(), max_pages_per_slot, page_tokens, kv_head_dim, idx_head_dim, num_pages,
            num_slots);
        return nc_cuda(cudaGetLastError(), fn);
    }
    const uint32_t num_slots = nc_num_slots(page_table_i32, max_pages_per_slot);
    const uint32_t np_k      = nc_num_pages(k_slab, page_tokens, kv_head_dim);
    const uint32_t np_v      = nc_num_pages(v_slab, page_tokens, kv_head_dim);
    const uint32_t np_i      = nc_num_pages(idx_k_slab, page_tokens, idx_head_dim);
    const uint32_t num_pages = std::min(np_k, std::min(np_v, np_i));
    if (num_slots == 0u || num_pages == 0u) return nc_bad(fn, "page table / slabs smaller than one slot / page");
    if (!nc_aligned(page_table_i32, 4u) || !nc_aligned(tok_slot_i32, 4u) || !nc_aligned(tok_pos_i32, 4u)) {
        return nc_bad(fn, "4 B alignment required for I32 views");
    }
    const bool vec = kv_head_dim % 8u == 0u && idx_head_dim % 8u == 0u && nc_aligned(k_bf16, 16u) &&
                     nc_aligned(v_bf16, 16u) && nc_aligned(idx_k_bf16, 16u) && nc_aligned(k_slab, 16u) &&
                     nc_aligned(v_slab, 16u) && nc_aligned(idx_k_slab, 16u);
    nc_dsa_kv_write_bf16_kernel<<<dim3(num_tokens), dim3(kKvThreads), 0, nc_stream(stream)>>>(
        k_bf16.dev_ptr<const uint16_t>(), v_bf16.dev_ptr<const uint16_t>(), idx_k_bf16.dev_ptr<const uint16_t>(),
        k_slab.dev_ptr<uint16_t>(), v_slab.dev_ptr<uint16_t>(), idx_k_slab.dev_ptr<uint16_t>(),
        page_table_i32.dev_ptr<const int32_t>(), tok_slot_i32.dev_ptr<const int32_t>(),
        tok_pos_i32.dev_ptr<const int32_t>(), max_pages_per_slot, page_tokens, kv_head_dim, idx_head_dim, num_pages,
        num_slots, vec ? 1u : 0u);
    return nc_cuda(cudaGetLastError(), fn);
}

Status nc_dsa_indexer_topk(CudaStream& stream, BufferView q_idx_bf16, BufferView w_idx_bf16, BufferView idx_k_slab,
                           BufferView page_table_i32, BufferView tok_slot_i32, BufferView tok_pos_i32,
                           BufferView scores_scratch_f32, uint32_t scores_stride, BufferView out_topk_pos_i32,
                           uint32_t num_tokens, uint32_t max_pages_per_slot, uint32_t page_tokens,
                           uint32_t idx_n_heads, uint32_t idx_head_dim, uint32_t topk, float weights_scale,
                           BufferView idx_k_scale_f32, bool allow_mma) {
    constexpr const char* fn  = "nc_dsa_indexer_topk";
    const bool            fp8 = idx_k_scale_f32.valid();
    if (num_tokens == 0u) return Status::Ok();
    if (idx_n_heads == 0u || idx_n_heads > kNcIdxMaxHeads) return nc_bad(fn, "idx_n_heads must be in [1, 8]");
    if (idx_head_dim == 0u || idx_head_dim % 8u != 0u || idx_head_dim > kNcIdxMaxHeadDim) {
        return nc_bad(fn, "idx_head_dim must be a multiple of 8 <= 256");
    }
    if (topk == 0u || scores_stride == 0u || max_pages_per_slot == 0u || page_tokens == 0u) {
        return nc_bad(fn, "topk, scores_stride, max_pages_per_slot, page_tokens must be > 0");
    }
    if (num_tokens > kMaxGridX) return nc_bad(fn, "num_tokens too large");
    const uint64_t jtiles = (uint64_t(scores_stride) + kIdxThreads - 1u) / kIdxThreads;
    if (jtiles > kMaxGridY) return nc_bad(fn, "scores_stride too large (> 65535 * 256)");
    const uint64_t T = num_tokens;
    if (!nc_holds(q_idx_bf16, T * idx_n_heads * idx_head_dim * 2u) || !nc_holds(w_idx_bf16, T * idx_n_heads * 2u) ||
        !nc_holds(tok_slot_i32, T * 4u) || !nc_holds(tok_pos_i32, T * 4u) ||
        !nc_holds(scores_scratch_f32, T * scores_stride * 4u) || !nc_holds(out_topk_pos_i32, T * topk * 4u)) {
        return nc_bad(fn, "views too small");
    }
    const uint32_t num_slots = nc_num_slots(page_table_i32, max_pages_per_slot);
    const uint32_t num_pages = fp8 ? nc_num_pages_fp8(idx_k_slab, idx_k_scale_f32, page_tokens, idx_head_dim)
                                   : nc_num_pages(idx_k_slab, page_tokens, idx_head_dim);
    if (num_slots == 0u || num_pages == 0u) return nc_bad(fn, "page table / idx_k_slab smaller than one slot / page");
    if (!nc_aligned(q_idx_bf16, 2u) || !nc_aligned(w_idx_bf16, 2u) || !nc_aligned(idx_k_slab, fp8 ? 8u : 16u) ||
        !nc_aligned(page_table_i32, 4u) || !nc_aligned(tok_slot_i32, 4u) || !nc_aligned(tok_pos_i32, 4u) ||
        !nc_aligned(scores_scratch_f32, 4u) || !nc_aligned(out_topk_pos_i32, 4u) ||
        (fp8 && !nc_aligned(idx_k_scale_f32, 4u))) {
        return nc_bad(fn, "alignment (idx_k_slab 16 B BF16 / 8 B FP8, I32/F32 4 B) required");
    }
    const cudaStream_t st = nc_stream(stream);
    const auto*        ts = tok_slot_i32.dev_ptr<const int32_t>();
    const auto*        tp = tok_pos_i32.dev_ptr<const int32_t>();
    if (allow_mma && num_tokens >= 64u && nc_dsa_idx_scores_mma_supported(idx_n_heads, idx_head_dim) &&
        nc_dsa_idx_mma_enabled()) {
        const Status sm = nc_dsa_idx_scores_mma(stream, q_idx_bf16, w_idx_bf16, idx_k_slab, page_table_i32,
                                                tok_slot_i32, tok_pos_i32, scores_scratch_f32, scores_stride,
                                                num_tokens, max_pages_per_slot, page_tokens, idx_n_heads, idx_head_dim,
                                                topk, weights_scale, idx_k_scale_f32);
        if (!sm.ok()) return sm;
    } else {
        const dim3  grid(num_tokens, static_cast<uint32_t>(jtiles));
        const auto* qp = q_idx_bf16.dev_ptr<const uint16_t>();
        const auto* wp = w_idx_bf16.dev_ptr<const uint16_t>();
        const auto* sc = fp8 ? idx_k_scale_f32.dev_ptr<const float>() : nullptr;
        const auto* pt = page_table_i32.dev_ptr<const int32_t>();
        auto*       so = scores_scratch_f32.dev_ptr<float>();
        if (fp8) {
            nc_dsa_idx_scores_kernel<true><<<grid, dim3(kIdxThreads), 0, st>>>(
                qp, wp, idx_k_slab.dev_ptr<const void>(), sc, pt, ts, tp, so, scores_stride, max_pages_per_slot,
                page_tokens, idx_n_heads, idx_head_dim, topk, weights_scale, num_pages, num_slots);
        } else {
            nc_dsa_idx_scores_kernel<false><<<grid, dim3(kIdxThreads), 0, st>>>(
                qp, wp, idx_k_slab.dev_ptr<const void>(), sc, pt, ts, tp, so, scores_stride, max_pages_per_slot,
                page_tokens, idx_n_heads, idx_head_dim, topk, weights_scale, num_pages, num_slots);
        }
        const Status s = nc_cuda(cudaGetLastError(), "nc_dsa_indexer_topk(scores)");
        if (!s.ok()) return s;
    }
    nc_dsa_idx_select_kernel<<<dim3(num_tokens), dim3(kSelThreads), 0, st>>>(
        scores_scratch_f32.dev_ptr<const float>(), ts, tp, out_topk_pos_i32.dev_ptr<int32_t>(), scores_stride, topk,
        num_slots);
    return nc_cuda(cudaGetLastError(), "nc_dsa_indexer_topk(select)");
}

Status nc_dsa_sparse_mqa(CudaStream& stream, BufferView q_bf16, BufferView k_slab, BufferView v_slab,
                         BufferView page_table_i32, BufferView tok_slot_i32, BufferView tok_pos_i32,
                         BufferView topk_pos_i32, BufferView out_bf16, uint32_t num_tokens,
                         uint32_t max_pages_per_slot, uint32_t page_tokens, uint32_t num_q_heads_local,
                         uint32_t kv_head_dim, uint32_t topk, float attn_scale, BufferView k_scale_f32,
                         BufferView v_scale_f32, BufferView splitk_scratch_f32) {
    if (splitk_scratch_f32.valid() && num_tokens > 0u && num_tokens <= kNcMqaSplitkMaxTokens &&
        nc_mqa_splitk_enabled()) {
        return nc_dsa_sparse_mqa_splitk(stream, q_bf16, k_slab, v_slab, page_table_i32, tok_slot_i32, tok_pos_i32,
                                        topk_pos_i32, splitk_scratch_f32, out_bf16, num_tokens, max_pages_per_slot,
                                        page_tokens, num_q_heads_local, kv_head_dim, topk, attn_scale, k_scale_f32,
                                        v_scale_f32);
    }
    return nc_launch_dsa_mqa_single(stream, q_bf16, k_slab, v_slab, page_table_i32, tok_slot_i32, tok_pos_i32,
                                    topk_pos_i32, out_bf16, num_tokens, max_pages_per_slot, page_tokens,
                                    num_q_heads_local, kv_head_dim, topk, attn_scale, k_scale_f32, v_scale_f32,
                                    "nc_dsa_sparse_mqa");
}

Status nc_dsa_sparse_mqa_splitk(CudaStream& stream, BufferView q_bf16, BufferView k_slab, BufferView v_slab,
                                BufferView page_table_i32, BufferView tok_slot_i32, BufferView tok_pos_i32,
                                BufferView topk_pos_i32, BufferView scratch_f32, BufferView out_bf16,
                                uint32_t num_tokens, uint32_t max_pages_per_slot, uint32_t page_tokens,
                                uint32_t num_q_heads_local, uint32_t kv_head_dim, uint32_t topk, float attn_scale,
                                BufferView k_scale_f32, BufferView v_scale_f32) {
    constexpr const char* fn = "nc_dsa_sparse_mqa_splitk";
    if (num_tokens == 0u) return Status::Ok();
    if (!nc_mqa_splitk_enabled() || num_tokens > kNcMqaSplitkMaxTokens || !scratch_f32.valid()) {
        return nc_launch_dsa_mqa_single(stream, q_bf16, k_slab, v_slab, page_table_i32, tok_slot_i32, tok_pos_i32,
                                        topk_pos_i32, out_bf16, num_tokens, max_pages_per_slot, page_tokens,
                                        num_q_heads_local, kv_head_dim, topk, attn_scale, k_scale_f32, v_scale_f32, fn);
    }
    const bool fp8 = k_scale_f32.valid() || v_scale_f32.valid();
    if (fp8 && (!k_scale_f32.valid() || !v_scale_f32.valid())) return nc_bad(fn, "FP8 KV needs both K and V scales");
    if (kv_head_dim != 128u && kv_head_dim != 256u) {
        return Status::Err(ErrorCode::Unsupported, std::string(fn) + ": kv_head_dim must be 128 or 256");
    }
    if (num_q_heads_local == 0u || num_q_heads_local > kMaxGridY) return nc_bad(fn, "num_q_heads_local out of range");
    if (max_pages_per_slot == 0u || page_tokens == 0u) return nc_bad(fn, "max_pages_per_slot, page_tokens must be > 0");
    const uint64_t T      = num_tokens;
    const uint64_t qbytes = T * num_q_heads_local * kv_head_dim * 2u;
    const uint64_t sbytes = nc_dsa_mqa_splitk_scratch_bytes(num_tokens, num_q_heads_local, kv_head_dim);
    if (!nc_holds(q_bf16, qbytes) || !nc_holds(out_bf16, qbytes) || !nc_holds(tok_slot_i32, T * 4u) ||
        !nc_holds(tok_pos_i32, T * 4u) || !nc_holds(scratch_f32, sbytes)) {
        return nc_bad(fn, "views too small");
    }
    const bool sparse = topk_pos_i32.valid();
    if (sparse) {
        if (topk == 0u) return nc_bad(fn, "topk must be > 0 when topk_pos_i32 is given");
        if (topk_pos_i32.size < T * topk * 4u || !nc_aligned(topk_pos_i32, 4u)) return nc_bad(fn, "topk_pos_i32 too small");
    }
    const uint32_t num_slots = nc_num_slots(page_table_i32, max_pages_per_slot);
    const uint32_t num_pages =
        fp8 ? std::min(nc_num_pages_fp8(k_slab, k_scale_f32, page_tokens, kv_head_dim),
                       nc_num_pages_fp8(v_slab, v_scale_f32, page_tokens, kv_head_dim))
            : std::min(nc_num_pages(k_slab, page_tokens, kv_head_dim), nc_num_pages(v_slab, page_tokens, kv_head_dim));
    if (num_slots == 0u || num_pages == 0u) return nc_bad(fn, "page table / slabs smaller than one slot / page");
    const uint64_t kv_al = fp8 ? 8u : 16u;
    if (!nc_aligned(q_bf16, 16u) || !nc_aligned(k_slab, kv_al) || !nc_aligned(v_slab, kv_al) ||
        !nc_aligned(out_bf16, 2u) || !nc_aligned(scratch_f32, 16u) || !nc_aligned(page_table_i32, 4u) ||
        !nc_aligned(tok_slot_i32, 4u) || !nc_aligned(tok_pos_i32, 4u) ||
        (fp8 && (!nc_aligned(k_scale_f32, 4u) || !nc_aligned(v_scale_f32, 4u)))) {
        return nc_bad(fn, "alignment (q/scratch 16 B, k/v 16 B BF16 / 8 B FP8, I32/F32 4 B) required");
    }

    // Amortize K/V reads across up to 4 heads while keeping >= 64 CTAs (>= 48 GB10 SMs saturated).
    // kHG never alters the FP32 arithmetic of any head -> 0-bit rows-exact holds across all T = 1..16.
    uint32_t hg = 1u;
    if ((num_q_heads_local % 2u) == 0u &&
        T * (num_q_heads_local / 2u) * uint64_t(kNcMqaSplitkSplits) >= 64u) {
        hg = 2u;
    }
    const cudaStream_t st    = nc_stream(stream);
    const int32_t*     tk    = sparse ? topk_pos_i32.dev_ptr<const int32_t>() : nullptr;
    const NcKvArgs     kv{k_slab.dev_ptr<const void>(), v_slab.dev_ptr<const void>(),
                      fp8 ? k_scale_f32.dev_ptr<const float>() : nullptr,
                      fp8 ? v_scale_f32.dev_ptr<const float>() : nullptr};
    const uint64_t     slots = T * num_q_heads_local * kNcMqaSplitkSplits;
    uint8_t*           sbase = scratch_f32.dev_ptr<uint8_t>();
    auto               take  = [&](uint64_t bytes) {
        uint8_t* p = sbase;
        sbase += nc_moe_align256(bytes);
        return p;
    };
    float* partial_o = reinterpret_cast<float*>(take(slots * kv_head_dim * 4u));
    float* partial_m = reinterpret_cast<float*>(take(slots * 4u));
    float* partial_l = reinterpret_cast<float*>(take(slots * 4u));

#define NC_MQA_SPLITK(DPL, F8)                                                                                           \
    return nc_launch_mqa_splitk_hg<DPL, F8>(hg, st, num_tokens, num_q_heads_local, q_bf16, kv, page_table_i32,           \
                                            tok_slot_i32, tok_pos_i32, tk, partial_o, partial_m, partial_l, out_bf16,    \
                                            max_pages_per_slot, page_tokens, topk, attn_scale, num_pages, num_slots)
    if (kv_head_dim == 256u) {
        if (fp8) NC_MQA_SPLITK(8u, true);
        NC_MQA_SPLITK(8u, false);
    }
    if (fp8) NC_MQA_SPLITK(4u, true);
    NC_MQA_SPLITK(4u, false);
#undef NC_MQA_SPLITK
}

} // namespace stator::nemochonk
