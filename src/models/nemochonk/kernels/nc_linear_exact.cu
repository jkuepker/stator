// src/models/nemochonk/kernels/nc_linear_exact.cu — NemoChonk trunk linear ops, OCP E4M3FN FP8 & MSE-clipped
// asymmetric INT4-g32 quantize/dequant, grouped multi-segment decode GEMV (M <= 16, 0-bit rows-exact), BF16
// residual add, device greedy argmax, and device-side MTP draft chaining (sm_121a warp-32 CUDA, IEEE-strict).
//
// Compiled IEEE-strict (`*_exact.cu`: --ftz=false --prec-div=true --prec-sqrt=true). Explicit IEEE RNE intrinsics
// (__fmul_rn / __fadd_rn / __fdiv_rn / __fmaf_rn) prevent nvcc FMA contraction and preserve 0-bit rows-exact across
// R = 1..16. Zero tcgen05 / TMEM; STACK:0 LOCAL:0 (all per-thread register arrays indexed only by compile-time
// unrolled indices; by-value kernel parameter segments selected via an unrolled constant-index scan).

#include "nc_linear.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <string_view>

namespace stator::nemochonk {
namespace {

constexpr uint32_t kFullMask = 0xFFFFFFFFu;
constexpr uint32_t kWarp     = 32u;
constexpr uint32_t kNone     = 0xFFFFFFFFu;

// =====================================================================================================================
// Device primitives (IEEE-strict, zero fast-math intrinsics)
// =====================================================================================================================
__device__ __forceinline__ uint32_t nc_lane() { return threadIdx.x & (kWarp - 1u); }

__device__ __forceinline__ uint32_t nc_xor_u(uint32_t v, uint32_t m) {
    return __shfl_xor_sync(kFullMask, v, static_cast<int>(m));
}

__device__ __forceinline__ float nc_xor_f(float v, uint32_t m) {
    return __shfl_xor_sync(kFullMask, v, static_cast<int>(m));
}

__device__ __forceinline__ float nc_bf16_lo(uint32_t u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float nc_bf16_hi(uint32_t u) { return __uint_as_float(u & 0xFFFF0000u); }

__device__ __forceinline__ uint32_t nc_f2bf16(float f) {
    const uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (u >> 16) | 0x0040u;  // quiet NaN
    return (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;                    // RNE
}

__device__ __forceinline__ uint32_t nc_pack_bf16x2(float lo, float hi) {
    return nc_f2bf16(lo) | (nc_f2bf16(hi) << 16);
}

// 8 BF16 (uint4) -> 8 F32.
__device__ __forceinline__ void nc_bf16x8(const uint4& u, float (&f)[8]) {
    f[0] = nc_bf16_lo(u.x);
    f[1] = nc_bf16_hi(u.x);
    f[2] = nc_bf16_lo(u.y);
    f[3] = nc_bf16_hi(u.y);
    f[4] = nc_bf16_lo(u.z);
    f[5] = nc_bf16_hi(u.z);
    f[6] = nc_bf16_lo(u.w);
    f[7] = nc_bf16_hi(u.w);
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 890
// Software OCP E4M3FN decode (exact; 0x7F / 0xFF -> quiet NaN; 0x80 -> -0.0f).
__device__ __forceinline__ float nc_fp8_decode_sw(uint32_t b) {
    const uint32_t s = (b & 0x80u) << 24;
    const uint32_t e = (b >> 3) & 0xFu;
    const uint32_t m = b & 7u;
    if (e == 0xFu && m == 7u) return __uint_as_float(0x7FC00000u | s);
    if (e == 0u) {
        const float v = __fmul_rn(static_cast<float>(m), 1.0f / 512.0f);
        return s != 0u ? -v : v;
    }
    return __uint_as_float(s | ((e + 120u) << 23) | (m << 20));
}

// Software OCP E4M3FN encode (RNE, saturating to +-448.0f, NaN -> 0x7F / 0xFF, -0.0f -> 0x80).
__device__ __forceinline__ uint32_t nc_fp8_encode_sw(float f) {
    const uint32_t u   = __float_as_uint(f);
    const uint32_t s   = (u >> 24) & 0x80u;
    const uint32_t mag = u & 0x7FFFFFFFu;
    if (mag > 0x7F800000u) return s | 0x7Fu;
    if (mag >= 0x43E00000u) return s | 0x7Eu;  // |f| >= 448.0f -> saturate to max finite
    if (mag < 0x3C800000u) {                   // |f| < 2^-6: subnormal (step 2^-9) or rounds to 0x08
        const float    scaled = __fmul_rn(__uint_as_float(mag), 512.0f);
        const uint32_t m      = static_cast<uint32_t>(rintf(scaled));
        return s | m;
    }
    const uint32_t e32        = (mag >> 23) & 0xFFu;
    const uint32_t m32        = mag & 0x7FFFFFu;
    const uint32_t shifted    = ((e32 - 120u) << 23) | m32;
    const uint32_t round_bias = 0x7FFFFu + ((shifted >> 20) & 1u);
    uint32_t       res        = (shifted + round_bias) >> 20;
    if (res > 0x7Eu) res = 0x7Eu;
    return s | res;
}
#endif

// 4 packed OCP E4M3FN bytes (byte j = element j) -> 4 exact F32.
// On sm_89+ (incl. sm_121a), cvt.rn.f16x2.e4m3x2 + cvt.f32.f16 is exact for every E4M3FN value
// (including subnormals and -0.0f; 0x7F / 0xFF -> quiet NaN).
__device__ __forceinline__ void nc_fp8x4(uint32_t w, float& a, float& b, float& c, float& d) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    asm("{\n"
        "  .reg .b16 c01, c23, h0, h1, h2, h3;\n"
        "  .reg .b32 p01, p23;\n"
        "  mov.b32 {c01, c23}, %4;\n"
        "  cvt.rn.f16x2.e4m3x2 p01, c01;\n"
        "  cvt.rn.f16x2.e4m3x2 p23, c23;\n"
        "  mov.b32 {h0, h1}, p01;\n"
        "  mov.b32 {h2, h3}, p23;\n"
        "  cvt.f32.f16 %0, h0;\n"
        "  cvt.f32.f16 %1, h1;\n"
        "  cvt.f32.f16 %2, h2;\n"
        "  cvt.f32.f16 %3, h3;\n"
        "}\n"
        : "=f"(a), "=f"(b), "=f"(c), "=f"(d)
        : "r"(w));
#else
    a = nc_fp8_decode_sw(w & 0xFFu);
    b = nc_fp8_decode_sw((w >> 8) & 0xFFu);
    c = nc_fp8_decode_sw((w >> 16) & 0xFFu);
    d = nc_fp8_decode_sw(w >> 24);
#endif
}

// 4 F32 (already scaled into +-448) -> 4 packed OCP E4M3FN bytes (RNE, saturating to +-448).
// PTX cvt.rn.satfinite.e4m3x2.f32 places its FIRST source in the UPPER byte of the .b16 output,
// so each pair is passed (odd, even).
__device__ __forceinline__ uint32_t nc_pack_fp8x4(float a, float b, float c, float d) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t packed = 0u;
    asm("{\n"
        "  .reg .b16 p01, p23;\n"
        "  cvt.rn.satfinite.e4m3x2.f32 p01, %2, %1;\n"
        "  cvt.rn.satfinite.e4m3x2.f32 p23, %4, %3;\n"
        "  mov.b32 %0, {p01, p23};\n"
        "}\n"
        : "=r"(packed)
        : "f"(a), "f"(b), "f"(c), "f"(d));
    return packed;
#else
    return nc_fp8_encode_sw(a) | (nc_fp8_encode_sw(b) << 8) | (nc_fp8_encode_sw(c) << 16) |
           (nc_fp8_encode_sw(d) << 24);
#endif
}

// =====================================================================================================================
// 1. Per-row FP8 quantization (one 256-thread block per row) and FP8 -> BF16 dequant (grid-stride, 16 / thread).
// =====================================================================================================================
constexpr uint32_t kQThreads = 256u;

__launch_bounds__(kQThreads)
__global__ void nc_fp8_quantize_rows(const uint4* __restrict__ w, uint4* __restrict__ q,
                                     float* __restrict__ scale, uint32_t cols) {
    __shared__ float s_max[kQThreads / kWarp];
    __shared__ int   s_bad[kQThreads / kWarp];
    const uint32_t row  = blockIdx.x;
    const uint32_t c8   = cols / 8u;
    const uint32_t c16  = cols / 16u;
    const uint4*   wr   = w + uint64_t(row) * c8;
    float          amax = 0.0f;
    int            bad  = 0;
    for (uint32_t i = threadIdx.x; i < c8; i += kQThreads) {
        float f[8];
        nc_bf16x8(wr[i], f);
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            if (!isfinite(f[j])) bad = 1;
            amax = fmaxf(amax, fabsf(f[j]));
        }
    }
#pragma unroll
    for (uint32_t m = 16u; m >= 1u; m >>= 1u) {
        amax = fmaxf(amax, nc_xor_f(amax, m));
        bad |= __shfl_xor_sync(0xFFFFFFFFu, bad, m);
    }
    if (nc_lane() == 0u) {
        s_max[threadIdx.x >> 5] = amax;
        s_bad[threadIdx.x >> 5] = bad;
    }
    __syncthreads();
    amax = s_max[0];
    bad  = s_bad[0];
#pragma unroll
    for (uint32_t i = 1u; i < kQThreads / kWarp; ++i) {
        amax = fmaxf(amax, s_max[i]);
        bad |= s_bad[i];
    }
    const bool  ok  = (bad == 0) && (amax > 0.0f) && (amax <= 3.4028234663852886e38f);
    const float inv = ok ? __fdiv_rn(448.0f, amax) : 0.0f;
    if (threadIdx.x == 0u) scale[row] = ok ? __fdiv_rn(amax, 448.0f) : 0.0f;
    uint4* qr = q + uint64_t(row) * c16;
    for (uint32_t i = threadIdx.x; i < c16; i += kQThreads) {
        if (!ok) {
            qr[i] = make_uint4(0u, 0u, 0u, 0u);
            continue;
        }
        float a[8], b[8];
        nc_bf16x8(wr[2u * i], a);
        nc_bf16x8(wr[2u * i + 1u], b);
        uint4 o;
        o.x   = nc_pack_fp8x4(__fmul_rn(a[0], inv), __fmul_rn(a[1], inv), __fmul_rn(a[2], inv), __fmul_rn(a[3], inv));
        o.y   = nc_pack_fp8x4(__fmul_rn(a[4], inv), __fmul_rn(a[5], inv), __fmul_rn(a[6], inv), __fmul_rn(a[7], inv));
        o.z   = nc_pack_fp8x4(__fmul_rn(b[0], inv), __fmul_rn(b[1], inv), __fmul_rn(b[2], inv), __fmul_rn(b[3], inv));
        o.w   = nc_pack_fp8x4(__fmul_rn(b[4], inv), __fmul_rn(b[5], inv), __fmul_rn(b[6], inv), __fmul_rn(b[7], inv));
        qr[i] = o;
    }
}

__launch_bounds__(kQThreads)
__global__ void nc_fp8_dequant_bf16(const uint4* __restrict__ q, const float* __restrict__ scale,
                                    uint4* __restrict__ out, uint64_t chunks, uint32_t c16) {
    const uint64_t step = uint64_t(gridDim.x) * kQThreads;
    for (uint64_t g = uint64_t(blockIdx.x) * kQThreads + threadIdx.x; g < chunks; g += step) {
        const uint64_t row = g / c16;
        const float    s   = scale[row];
        const uint4    u   = q[g];
        float          f[16];
        nc_fp8x4(u.x, f[0], f[1], f[2], f[3]);
        nc_fp8x4(u.y, f[4], f[5], f[6], f[7]);
        nc_fp8x4(u.z, f[8], f[9], f[10], f[11]);
        nc_fp8x4(u.w, f[12], f[13], f[14], f[15]);
        uint4 a, b;
        a.x              = nc_pack_bf16x2(__fmul_rn(f[0], s), __fmul_rn(f[1], s));
        a.y              = nc_pack_bf16x2(__fmul_rn(f[2], s), __fmul_rn(f[3], s));
        a.z              = nc_pack_bf16x2(__fmul_rn(f[4], s), __fmul_rn(f[5], s));
        a.w              = nc_pack_bf16x2(__fmul_rn(f[6], s), __fmul_rn(f[7], s));
        b.x              = nc_pack_bf16x2(__fmul_rn(f[8], s), __fmul_rn(f[9], s));
        b.y              = nc_pack_bf16x2(__fmul_rn(f[10], s), __fmul_rn(f[11], s));
        b.z              = nc_pack_bf16x2(__fmul_rn(f[12], s), __fmul_rn(f[13], s));
        b.w              = nc_pack_bf16x2(__fmul_rn(f[14], s), __fmul_rn(f[15], s));
        out[2u * g]      = a;
        out[2u * g + 1u] = b;
    }
}

// =====================================================================================================================
// 1b. MSE-clipped asymmetric INT4-g32 quantization (1 warp per 32-element group, 0 SMEM, 0 local arrays -> STACK:0)
//     and vectorized INT4-g32 -> BF16 dequant (1 thread per 32-element group).
// =====================================================================================================================
constexpr uint32_t kInt4QWarps = kQThreads / kWarp;

__device__ __forceinline__ uint32_t nc_int4_deq_bf16x2(uint32_t pair, float zp_f, float scale) {
    const float a = __fmul_rn(__fsub_rn(static_cast<float>(pair & 0xFu), zp_f), scale);
    const float b = __fmul_rn(__fsub_rn(static_cast<float>((pair >> 4) & 0xFu), zp_f), scale);
    return nc_pack_bf16x2(a, b);
}

__device__ __forceinline__ uint4 nc_int4_deq_u32_to_bf16x8(uint32_t word, float zp_f, float scale) {
    uint4 o;
    o.x = nc_int4_deq_bf16x2(word, zp_f, scale);
    o.y = nc_int4_deq_bf16x2(word >> 8, zp_f, scale);
    o.z = nc_int4_deq_bf16x2(word >> 16, zp_f, scale);
    o.w = nc_int4_deq_bf16x2(word >> 24, zp_f, scale);
    return o;
}

__device__ __forceinline__ float nc_int4_clip(uint32_t ci) {
    return ci == 0u ? 1.00f
         : ci == 1u ? 0.96f
         : ci == 2u ? 0.92f
         : ci == 3u ? 0.88f
         : ci == 4u ? 0.84f
         : ci == 5u ? 0.80f
                    : 0.76f;
}

__launch_bounds__(kQThreads)
__global__ void nc_int4_quantize_g32(const uint16_t* __restrict__ w, uint4* __restrict__ q,
                                     uint32_t* __restrict__ meta, uint64_t groups) {
    const uint32_t lane = nc_lane();
    const uint32_t wid  = threadIdx.x >> 5;
    const uint64_t step = uint64_t(gridDim.x) * kInt4QWarps;
    for (uint64_t g = uint64_t(blockIdx.x) * kInt4QWarps + wid; g < groups; g += step) {
        const float wf       = __uint_as_float(static_cast<uint32_t>(w[g * kNcInt4GroupSize + lane]) << 16);
        const bool  any_bad  = (__any_sync(kFullMask, !isfinite(wf)) != 0);
        const bool  all_zero = (__all_sync(kFullMask, wf == 0.0f) != 0);
        if (any_bad || all_zero) {
            if (lane == 0u) {
                q[g]    = make_uint4(0u, 0u, 0u, 0u);
                meta[g] = 0u;
            }
            continue;
        }
        float lo = wf;
        float hi = wf;
#pragma unroll
        for (uint32_t m = 16u; m >= 1u; m >>= 1u) {
            lo = fminf(lo, nc_xor_f(lo, m));
            hi = fmaxf(hi, nc_xor_f(hi, m));
        }
        lo = fminf(0.0f, lo);
        hi = fmaxf(0.0f, hi);

        float    best_err   = __uint_as_float(0x7F800000u);  // +inf
        uint32_t best_sbf16 = 0u;
        uint32_t best_zp    = 0u;
        uint32_t best_q     = 0u;

#pragma unroll
        for (uint32_t ci = 0u; ci < 7u; ++ci) {
            const float    s          = nc_int4_clip(ci);
            const float    lo_s       = __fmul_rn(lo, s);
            const float    hi_s       = __fmul_rn(hi, s);
            const float    raw_scale  = fmaxf(__fdiv_rn(__fsub_rn(hi_s, lo_s), 15.0f), 1e-8f);
            const uint32_t scale_bf16 = nc_f2bf16(raw_scale);
            const float    scale      = __uint_as_float(scale_bf16 << 16);
            const float    zp_f       = fminf(fmaxf(rintf(__fdiv_rn(-lo_s, scale)), 0.0f), 15.0f);
            const int      zp_i       = static_cast<int>(zp_f);
            const float    q_f        = fminf(fmaxf(rintf(__fdiv_rn(wf, scale)), -16.0f), 16.0f);
            int            q_i        = static_cast<int>(q_f) + zp_i;
            if (q_i < 0) q_i = 0;
            if (q_i > 15) q_i = 15;
            const float w_hat = __fmul_rn(static_cast<float>(q_i - zp_i), scale);
            const float diff  = __fsub_rn(w_hat, wf);
            float       err   = __fmul_rn(diff, diff);
#pragma unroll
            for (uint32_t m = 16u; m >= 1u; m >>= 1u) err = __fadd_rn(err, nc_xor_f(err, m));
            if (ci == 0u || err < best_err) {
                best_err   = err;
                best_sbf16 = scale_bf16;
                best_zp    = static_cast<uint32_t>(zp_i);
                best_q     = static_cast<uint32_t>(q_i);
            }
        }

        uint32_t packed = best_q << ((lane & 7u) * 4u);
        packed |= nc_xor_u(packed, 1u);
        packed |= nc_xor_u(packed, 2u);
        packed |= nc_xor_u(packed, 4u);
        const uint32_t w0 = __shfl_sync(kFullMask, packed, 0);
        const uint32_t w1 = __shfl_sync(kFullMask, packed, 8);
        const uint32_t w2 = __shfl_sync(kFullMask, packed, 16);
        const uint32_t w3 = __shfl_sync(kFullMask, packed, 24);
        if (lane == 0u) {
            q[g]    = make_uint4(w0, w1, w2, w3);
            meta[g] = best_sbf16 | (best_zp << 16);
        }
    }
}

__launch_bounds__(kQThreads)
__global__ void nc_int4_dequant_bf16(const uint4* __restrict__ q, const uint32_t* __restrict__ meta,
                                     uint4* __restrict__ out, uint64_t groups) {
    const uint64_t step = uint64_t(gridDim.x) * kQThreads;
    for (uint64_t g = uint64_t(blockIdx.x) * kQThreads + threadIdx.x; g < groups; g += step) {
        const uint4    u     = q[g];
        const uint32_t m     = meta[g];
        const float    scale = __uint_as_float((m & 0xFFFFu) << 16);
        const float    zp_f  = static_cast<float>((m >> 16) & 0xFu);
        out[4u * g + 0u]     = nc_int4_deq_u32_to_bf16x8(u.x, zp_f, scale);
        out[4u * g + 1u]     = nc_int4_deq_u32_to_bf16x8(u.y, zp_f, scale);
        out[4u * g + 2u]     = nc_int4_deq_u32_to_bf16x8(u.z, zp_f, scale);
        out[4u * g + 3u]     = nc_int4_deq_u32_to_bf16x8(u.w, zp_f, scale);
    }
}

__device__ __forceinline__ void nc_int4_u32_minmax(uint32_t w, uint32_t& lo, uint32_t& hi) {
#pragma unroll
    for (uint32_t s = 0u; s < 32u; s += 4u) {
        const uint32_t v = (w >> s) & 0xFu;
        if (v < lo) lo = v;
        if (v > hi) hi = v;
    }
}

__device__ __forceinline__ uint2 nc_int4_u32_to_fp8x8(uint32_t word, float zp_f, float eff_s) {
    const float f0 = __fmul_rn(__fsub_rn(static_cast<float>((word >> 0) & 0xFu), zp_f), eff_s);
    const float f1 = __fmul_rn(__fsub_rn(static_cast<float>((word >> 4) & 0xFu), zp_f), eff_s);
    const float f2 = __fmul_rn(__fsub_rn(static_cast<float>((word >> 8) & 0xFu), zp_f), eff_s);
    const float f3 = __fmul_rn(__fsub_rn(static_cast<float>((word >> 12) & 0xFu), zp_f), eff_s);
    const float f4 = __fmul_rn(__fsub_rn(static_cast<float>((word >> 16) & 0xFu), zp_f), eff_s);
    const float f5 = __fmul_rn(__fsub_rn(static_cast<float>((word >> 20) & 0xFu), zp_f), eff_s);
    const float f6 = __fmul_rn(__fsub_rn(static_cast<float>((word >> 24) & 0xFu), zp_f), eff_s);
    const float f7 = __fmul_rn(__fsub_rn(static_cast<float>((word >> 28) & 0xFu), zp_f), eff_s);
    return make_uint2(nc_pack_fp8x4(f0, f1, f2, f3), nc_pack_fp8x4(f4, f5, f6, f7));
}

// Wave 10: One 128-thread CTA per output row; for cols <= 4096 (ng <= 128) holds each group's (uint4, meta) in 5
// registers across the block amax reduction -> single global read of q_int4/meta, coalesced 32 B E4M3 writes.
constexpr uint32_t kInt4Fp8Threads = 128u;
constexpr uint32_t kInt4Fp8Warps   = kInt4Fp8Threads / kWarp;

__launch_bounds__(kInt4Fp8Threads, 4)
__global__ void nc_int4_dequant_fp8(const uint4* __restrict__ q, const uint32_t* __restrict__ meta,
                                    uint4* __restrict__ out_fp8, float* __restrict__ out_scale, uint32_t ng) {
    __shared__ float s_max[kInt4Fp8Warps];
    __shared__ int   s_bad[kInt4Fp8Warps];

    const uint32_t row  = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint64_t r0   = uint64_t(row) * ng;
    const uint4*   qr   = q + r0;
    const uint32_t* mr  = meta + r0;
    uint4*         outr = out_fp8 + r0 * 2u;

    float amax = 0.0f;
    int   bad  = 0;

    uint4    u0 = make_uint4(0u, 0u, 0u, 0u);
    uint32_t m0 = 0u;
    if (ng <= kInt4Fp8Threads) {
        if (tid < ng) {
            u0                = qr[tid];
            m0                = mr[tid];
            const float scale = __uint_as_float((m0 & 0xFFFFu) << 16);
            if (!isfinite(scale)) {
                bad = 1;
            } else if (scale != 0.0f) {
                uint32_t lo = 15u, hi = 0u;
                nc_int4_u32_minmax(u0.x, lo, hi);
                nc_int4_u32_minmax(u0.y, lo, hi);
                nc_int4_u32_minmax(u0.z, lo, hi);
                nc_int4_u32_minmax(u0.w, lo, hi);
                const uint32_t zp   = (m0 >> 16) & 0xFu;
                const uint32_t d_hi = (hi > zp) ? (hi - zp) : (zp - hi);
                const uint32_t d_lo = (lo > zp) ? (lo - zp) : (zp - lo);
                const uint32_t dmax = (d_hi > d_lo) ? d_hi : d_lo;
                amax                = fmaxf(amax, __fmul_rn(static_cast<float>(dmax), fabsf(scale)));
            }
        }
    } else {
        for (uint32_t g = tid; g < ng; g += kInt4Fp8Threads) {
            const uint4    u     = qr[g];
            const uint32_t m     = mr[g];
            const float    scale = __uint_as_float((m & 0xFFFFu) << 16);
            if (!isfinite(scale)) {
                bad = 1;
            } else if (scale != 0.0f) {
                uint32_t lo = 15u, hi = 0u;
                nc_int4_u32_minmax(u.x, lo, hi);
                nc_int4_u32_minmax(u.y, lo, hi);
                nc_int4_u32_minmax(u.z, lo, hi);
                nc_int4_u32_minmax(u.w, lo, hi);
                const uint32_t zp   = (m >> 16) & 0xFu;
                const uint32_t d_hi = (hi > zp) ? (hi - zp) : (zp - hi);
                const uint32_t d_lo = (lo > zp) ? (lo - zp) : (zp - lo);
                const uint32_t dmax = (d_hi > d_lo) ? d_hi : d_lo;
                amax                = fmaxf(amax, __fmul_rn(static_cast<float>(dmax), fabsf(scale)));
            }
        }
    }

#pragma unroll
    for (uint32_t off = 16u; off >= 1u; off >>= 1u) {
        amax = fmaxf(amax, nc_xor_f(amax, off));
        bad |= __shfl_xor_sync(kFullMask, bad, off);
    }
    if (nc_lane() == 0u) {
        s_max[tid >> 5] = amax;
        s_bad[tid >> 5] = bad;
    }
    __syncthreads();
    amax = s_max[0];
    bad  = s_bad[0];
#pragma unroll
    for (uint32_t w = 1u; w < kInt4Fp8Warps; ++w) {
        amax = fmaxf(amax, s_max[w]);
        bad |= s_bad[w];
    }

    const bool  ok      = (bad == 0) && (amax > 0.0f) && (amax <= 3.4028234663852886e38f);
    const float inv_row = ok ? __fdiv_rn(448.0f, amax) : 0.0f;
    if (tid == 0u) out_scale[row] = ok ? __fdiv_rn(amax, 448.0f) : 0.0f;

    if (ng <= kInt4Fp8Threads) {
        if (tid < ng) {
            if (!ok) {
                outr[2u * tid + 0u] = make_uint4(0u, 0u, 0u, 0u);
                outr[2u * tid + 1u] = make_uint4(0u, 0u, 0u, 0u);
            } else {
                const float scale = __uint_as_float((m0 & 0xFFFFu) << 16);
                const float zp_f  = static_cast<float>((m0 >> 16) & 0xFu);
                const float eff_s = __fmul_rn(scale, inv_row);
                const uint2 a     = nc_int4_u32_to_fp8x8(u0.x, zp_f, eff_s);
                const uint2 b     = nc_int4_u32_to_fp8x8(u0.y, zp_f, eff_s);
                const uint2 c     = nc_int4_u32_to_fp8x8(u0.z, zp_f, eff_s);
                const uint2 d     = nc_int4_u32_to_fp8x8(u0.w, zp_f, eff_s);
                outr[2u * tid + 0u] = make_uint4(a.x, a.y, b.x, b.y);
                outr[2u * tid + 1u] = make_uint4(c.x, c.y, d.x, d.y);
            }
        }
    } else {
        for (uint32_t g = tid; g < ng; g += kInt4Fp8Threads) {
            if (!ok) {
                outr[2u * g + 0u] = make_uint4(0u, 0u, 0u, 0u);
                outr[2u * g + 1u] = make_uint4(0u, 0u, 0u, 0u);
            } else {
                const uint4    u     = qr[g];
                const uint32_t m     = mr[g];
                const float    scale = __uint_as_float((m & 0xFFFFu) << 16);
                const float    zp_f  = static_cast<float>((m >> 16) & 0xFu);
                const float    eff_s = __fmul_rn(scale, inv_row);
                const uint2    a     = nc_int4_u32_to_fp8x8(u.x, zp_f, eff_s);
                const uint2    b     = nc_int4_u32_to_fp8x8(u.y, zp_f, eff_s);
                const uint2    c     = nc_int4_u32_to_fp8x8(u.z, zp_f, eff_s);
                const uint2    d     = nc_int4_u32_to_fp8x8(u.w, zp_f, eff_s);
                outr[2u * g + 0u]    = make_uint4(a.x, a.y, b.x, b.y);
                outr[2u * g + 1u]    = make_uint4(c.x, c.y, d.x, d.y);
            }
        }
    }
}

// =====================================================================================================================
// 2. Grouped multi-segment decode GEMV (M <= 16, 0-bit rows-exact).
//    Block = 8 warps of ONE segment. A row is owned by a group of L = seg.lpr lanes (L in {8, 16, 32}, a function
//    of the segment's K only); a warp holds (32 / L) groups x kRW rows each. Lane g of a group accumulates the
//    16-element chunks c = g, g + L, ... of its rows in ascending order (elements 0..15 ascending inside a chunk)
//    using explicit __fmaf_rn, then reduces via a fixed xor butterfly over the L lanes.
// =====================================================================================================================
constexpr uint32_t kGvThreads  = 256u;
constexpr uint32_t kGvWarps    = kGvThreads / kWarp;
constexpr uint32_t kGvLdsElems = 16384u;  // BF16 elements of SMEM x staging (32 KiB) at kM = 16

struct NcGemvDevSeg {
    const void*     w;
    const void*     scale;      // F32 [N] (FP8) or U32 [N, K/32] (INT4-g32)
    void*           out;
    const uint16_t* x;
    uint32_t        K;
    uint32_t        n;
    uint32_t        ldc;
    uint32_t        fmt;        // kGvFmtBf16 | kGvFmtFp8 | kGvFmtInt4
    uint32_t        out_f32;
    uint32_t        lpr;        // lanes per row (8 / 16 / 32)
    uint32_t        blk_begin;
    uint32_t        rpb;        // rows per block = 8 * (32 / lpr) * kRW
};

constexpr uint32_t kGvFmtBf16 = 0u;
constexpr uint32_t kGvFmtFp8  = 1u;
constexpr uint32_t kGvFmtInt4 = 2u;

struct NcGemvDevParams {
    uint32_t        M;
    uint32_t        nseg;
    uint32_t        total_blocks;
    float           clamp_scale;
    const uint32_t* d_active_m;
    NcGemvDevSeg    seg[kNcGemvMaxSegs];
};

__host__ __device__ __forceinline__ uint32_t nc_gemv_lpr(uint32_t K) noexcept {
    return K >= 1536u ? 32u : (K >= 512u ? 16u : 8u);
}

// Exact IEEE-754 float(nib) for nib in 0..15 without I2F SFU bottleneck (0-bit identical to static_cast<float>(nib)).
__device__ __forceinline__ float nc_u4_to_f32(uint32_t nib) {
    return __fsub_rn(__uint_as_float(0x4B000000u | nib), 8388608.0f);
}

// Shared INT4-g32 32-element group inner accumulator (guarantees 0-bit parity between legacy and W4 pipelined,
// and 0-bit G0 rows-exact across R = 1..16).
// For kM >= 2, q = 0..3 is outer so every INT4 nibble is unpacked ONCE per weight row and reused across all kM
// rows while preserving the exact ascending j = 0..31 __fadd_rn / __fmaf_rn evaluation order for every (r, m).
template <uint32_t kM, uint32_t kRW, bool kLds>
__device__ __forceinline__ void nc_gemv_int4_accum(uint32_t eff_M, const NcGemvDevSeg& sg,
                                                   const uint4* s_x, uint32_t kc8, uint32_t c, uint32_t c_loc,
                                                   const uint4 (&cur_q)[kRW], const uint32_t (&cur_m)[kRW],
                                                   float (&acc)[kRW][kM]) {
    (void)eff_M;
    (void)sg;
    (void)s_x;
    (void)kc8;
    (void)c;
    (void)c_loc;

    float sum_x[kM];
    float dot_q[kRW][kM];
#pragma unroll
    for (uint32_t m = 0u; m < kM; ++m) {
        sum_x[m] = 0.0f;
#pragma unroll
        for (uint32_t r = 0u; r < kRW; ++r) dot_q[r][m] = 0.0f;
    }

    if constexpr (kM == 1u) {
#pragma unroll
        for (uint32_t q = 0u; q < 4u; ++q) {
            uint4 xv;
            if constexpr (kLds) {
                const uint32_t u = 4u * c_loc + q;
                xv               = s_x[u ^ ((u >> 3) & 7u)];
            } else {
                xv = reinterpret_cast<const uint4*>(sg.x + kNcInt4GroupSize * c)[q];
            }
            float xf[8];
            nc_bf16x8(xv, xf);
            float sx = sum_x[0];
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) sx = __fadd_rn(sx, xf[j]);
            sum_x[0] = sx;
#pragma unroll
            for (uint32_t r = 0u; r < kRW; ++r) {
                const uint32_t wq = (q == 0u) ? cur_q[r].x
                                              : ((q == 1u) ? cur_q[r].y : ((q == 2u) ? cur_q[r].z : cur_q[r].w));
                float dq = dot_q[r][0];
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const float nf = nc_u4_to_f32((wq >> (4u * j)) & 0xFu);
                    dq             = __fmaf_rn(nf, xf[j], dq);
                }
                dot_q[r][0] = dq;
            }
        }
    } else if constexpr (kRW == 1u) {
        // Unpack 8 nibbles once per (r, q) into w8[1][8] (8 regs), then reuse across all active rows with
        // bank-conflict-free 128-bit swizzled SMEM loads (kLds) or vectorized global loads (!kLds).
#pragma unroll
        for (uint32_t q = 0u; q < 4u; ++q) {
            float w8[kRW][8];
#pragma unroll
            for (uint32_t r = 0u; r < kRW; ++r) {
                const uint32_t wq = (q == 0u) ? cur_q[r].x
                                              : ((q == 1u) ? cur_q[r].y : ((q == 2u) ? cur_q[r].z : cur_q[r].w));
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) w8[r][j] = nc_u4_to_f32((wq >> (4u * j)) & 0xFu);
            }
            uint32_t u_swiz = 0u;
            if constexpr (kLds) {
                const uint32_t u = 4u * c_loc + q;
                u_swiz           = u ^ ((u >> 3) & 7u);
            }
            (void)u_swiz;
#pragma unroll
            for (uint32_t m = 0u; m < kM; ++m) {
                if (m >= eff_M) continue;
                uint4 xv;
                if constexpr (kLds) {
                    xv = s_x[uint64_t(m) * kc8 + u_swiz];
                } else {
                    xv = reinterpret_cast<const uint4*>(sg.x + uint64_t(m) * sg.K + kNcInt4GroupSize * c)[q];
                }
                float xf[8];
                nc_bf16x8(xv, xf);
                float sx = sum_x[m];
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) sx = __fadd_rn(sx, xf[j]);
                sum_x[m] = sx;
#pragma unroll
                for (uint32_t r = 0u; r < kRW; ++r) {
                    float dq = dot_q[r][m];
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) dq = __fmaf_rn(w8[r][j], xf[j], dq);
                    dot_q[r][m] = dq;
                }
            }
        }
    } else {
        // kM >= 2 && kRW >= 2: unpack 4 nibbles at a time into w4[kRW][4] (<= 16 regs) to preserve STACK:0 LOCAL:0.
#pragma unroll
        for (uint32_t q = 0u; q < 4u; ++q) {
            uint32_t u_swiz = 0u;
            if constexpr (kLds) {
                const uint32_t u = 4u * c_loc + q;
                u_swiz           = u ^ ((u >> 3) & 7u);
            }
            (void)u_swiz;
#pragma unroll
            for (uint32_t h = 0u; h < 2u; ++h) {
                float w4[kRW][4];
#pragma unroll
                for (uint32_t r = 0u; r < kRW; ++r) {
                    const uint32_t wq = (q == 0u) ? cur_q[r].x
                                                  : ((q == 1u) ? cur_q[r].y : ((q == 2u) ? cur_q[r].z : cur_q[r].w));
                    const uint32_t wh = (h == 0u) ? wq : (wq >> 16);
#pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) w4[r][j] = nc_u4_to_f32((wh >> (4u * j)) & 0xFu);
                }
#pragma unroll
                for (uint32_t m = 0u; m < kM; ++m) {
                    if (m >= eff_M) continue;
                    uint2 x2;
                    if constexpr (kLds) {
                        x2 = reinterpret_cast<const uint2*>(s_x)[(uint64_t(m) * kc8 + u_swiz) * 2u + h];
                    } else {
                        x2 = reinterpret_cast<const uint2*>(
                            sg.x + uint64_t(m) * sg.K + kNcInt4GroupSize * c)[2u * q + h];
                    }
                    const float x0  = nc_bf16_lo(x2.x);
                    const float x1  = nc_bf16_hi(x2.x);
                    const float x2f = nc_bf16_lo(x2.y);
                    const float x3  = nc_bf16_hi(x2.y);
                    float       sx  = sum_x[m];
                    sx              = __fadd_rn(sx, x0);
                    sx              = __fadd_rn(sx, x1);
                    sx              = __fadd_rn(sx, x2f);
                    sx              = __fadd_rn(sx, x3);
                    sum_x[m]        = sx;
#pragma unroll
                    for (uint32_t r = 0u; r < kRW; ++r) {
                        float dq    = dot_q[r][m];
                        dq          = __fmaf_rn(w4[r][0], x0, dq);
                        dq          = __fmaf_rn(w4[r][1], x1, dq);
                        dq          = __fmaf_rn(w4[r][2], x2f, dq);
                        dq          = __fmaf_rn(w4[r][3], x3, dq);
                        dot_q[r][m] = dq;
                    }
                }
            }
        }
    }

#pragma unroll
    for (uint32_t r = 0u; r < kRW; ++r) {
        const float scale_f32 = __uint_as_float((cur_m[r] & 0xFFFFu) << 16);
        const float zp_f32    = nc_u4_to_f32((cur_m[r] >> 16) & 0xFu);
#pragma unroll
        for (uint32_t m = 0u; m < kM; ++m) {
            if (m >= eff_M) continue;
            const float grp = __fmaf_rn(-zp_f32, sum_x[m], dot_q[r][m]);
            acc[r][m]       = __fmaf_rn(grp, scale_f32, acc[r][m]);
        }
    }
}

// Legacy (unpipelined) INT4-g32 GEMV body.
template <uint32_t kM, uint32_t kRW, bool kLds>
__device__ __forceinline__ void nc_gemv_int4_body(uint32_t eff_M, const NcGemvDevSeg& sg, uint4* s_x,
                                                  uint32_t row0, uint32_t g, float (&acc)[kRW][kM]) {
    static_assert(!kLds || ((kGvLdsElems / kM) % (kNcInt4GroupSize * kWarp) == 0u),
                  "SMEM tile width must align to L * 32 for 0-bit rows-exact INT4-g32 GEMV");
    const uint32_t K   = sg.K;
    const uint32_t L   = sg.lpr;
    const uint32_t KC  = kLds ? (K < kGvLdsElems / kM ? K : kGvLdsElems / kM) : K;
    const uint32_t kc8 = ((KC / 8u) + 7u) & ~7u;
    (void)s_x;
    (void)kc8;
    for (uint32_t kc0 = 0u; kc0 < K; kc0 += KC) {
        const uint32_t len = (K - kc0 < KC) ? (K - kc0) : KC;  // multiple of 32
        if constexpr (kLds) {
            const uint32_t l8 = len / 8u;
            if (kc0 != 0u) __syncthreads();
            for (uint32_t i = threadIdx.x; i < eff_M * l8; i += kGvThreads) {
                const uint32_t m = i / l8;
                const uint32_t c = i - m * l8;
                const uint4    v = *reinterpret_cast<const uint4*>(sg.x + uint64_t(m) * K + kc0 + 8u * c);
                s_x[m * kc8 + (c ^ ((c >> 3) & 7u))] = v;
            }
            __syncthreads();
        }
        const uint32_t cb = kc0 / kNcInt4GroupSize;
        const uint32_t ce = cb + len / kNcInt4GroupSize;
#pragma unroll 1
        for (uint32_t c = cb + g; c < ce; c += L) {
            uint4    cur_q[kRW];
            uint32_t cur_m[kRW];
#pragma unroll
            for (uint32_t r = 0u; r < kRW; ++r) {
                const uint32_t row = (row0 + r < sg.n) ? (row0 + r) : (sg.n - 1u);
                cur_q[r] = reinterpret_cast<const uint4*>(
                    static_cast<const uint8_t*>(sg.w) + uint64_t(row) * (K / 2u))[c];
                cur_m[r] = static_cast<const uint32_t*>(sg.scale)[uint64_t(row) * (K / kNcInt4GroupSize) + c];
            }
            nc_gemv_int4_accum<kM, kRW, kLds>(eff_M, sg, s_x, kc8, c, c - cb, cur_q, cur_m, acc);
        }
    }
}

// Software-pipelined streamed-decode INT4-g32 GEMV body (0-bit-diff vs nc_gemv_int4_body).
template <uint32_t kM, uint32_t kRW, bool kLds>
__device__ __forceinline__ void nc_gemv_int4_w4_body(uint32_t eff_M, const NcGemvDevSeg& sg, uint4* s_x,
                                                     uint32_t row0, uint32_t g, float (&acc)[kRW][kM]) {
    static_assert(!kLds || ((kGvLdsElems / kM) % (kNcInt4GroupSize * kWarp) == 0u),
                  "SMEM tile width must align to L * 32 for 0-bit rows-exact INT4-g32 GEMV");
    const uint32_t K   = sg.K;
    const uint32_t L   = sg.lpr;
    const uint32_t KC  = kLds ? (K < kGvLdsElems / kM ? K : kGvLdsElems / kM) : K;
    const uint32_t kc8 = ((KC / 8u) + 7u) & ~7u;
    (void)s_x;
    (void)kc8;

    const uint4*    wp[kRW];
    const uint32_t* mp[kRW];
#pragma unroll
    for (uint32_t r = 0u; r < kRW; ++r) {
        const uint32_t row = (row0 + r < sg.n) ? (row0 + r) : (sg.n - 1u);
        wp[r] = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(sg.w) + uint64_t(row) * (K / 2u));
        mp[r] = static_cast<const uint32_t*>(sg.scale) + uint64_t(row) * (K / kNcInt4GroupSize);
    }

    for (uint32_t kc0 = 0u; kc0 < K; kc0 += KC) {
        const uint32_t len = (K - kc0 < KC) ? (K - kc0) : KC;
        if constexpr (kLds) {
            const uint32_t l8 = len / 8u;
            if (kc0 != 0u) __syncthreads();
            for (uint32_t i = threadIdx.x; i < eff_M * l8; i += kGvThreads) {
                const uint32_t m = i / l8;
                const uint32_t c = i - m * l8;
                const uint4    v = *reinterpret_cast<const uint4*>(sg.x + uint64_t(m) * K + kc0 + 8u * c);
                s_x[m * kc8 + (c ^ ((c >> 3) & 7u))] = v;
            }
            __syncthreads();
        }
        const uint32_t cb = kc0 / kNcInt4GroupSize;
        const uint32_t ce = cb + len / kNcInt4GroupSize;
        uint32_t       c  = cb + g;
        if (c >= ce) continue;

        uint4    cur_q[kRW];
        uint32_t cur_m[kRW];
#pragma unroll
        for (uint32_t r = 0u; r < kRW; ++r) {
            cur_q[r] = wp[r][c];
            cur_m[r] = mp[r][c];
        }
        for (; c < ce; c += L) {
            uint4      nxt_q[kRW];
            uint32_t   nxt_m[kRW];
            const bool more = (c + L) < ce;
#pragma unroll
            for (uint32_t r = 0u; r < kRW; ++r) {
                nxt_q[r] = cur_q[r];
                nxt_m[r] = cur_m[r];
            }
            if (more) {
#pragma unroll
                for (uint32_t r = 0u; r < kRW; ++r) {
                    nxt_q[r] = wp[r][c + L];
                    nxt_m[r] = mp[r][c + L];
                }
            }

            nc_gemv_int4_accum<kM, kRW, kLds>(eff_M, sg, s_x, kc8, c, c - cb, cur_q, cur_m, acc);

#pragma unroll
            for (uint32_t r = 0u; r < kRW; ++r) {
                cur_q[r] = nxt_q[r];
                cur_m[r] = nxt_m[r];
            }
        }
    }
}

// Legacy (unpipelined) GEMV body.
template <uint32_t kM, uint32_t kRW, bool kFp8, bool kLds>
__device__ __forceinline__ void nc_gemv_body(uint32_t eff_M, const NcGemvDevSeg& sg, uint4* s_x,
                                             uint32_t row0, uint32_t g, float (&acc)[kRW][kM]) {
    const uint32_t K   = sg.K;
    const uint32_t L   = sg.lpr;
    const uint32_t KC  = kLds ? (K < kGvLdsElems / kM ? K : kGvLdsElems / kM) : K;
    const uint32_t kc8 = KC / 8u;
    (void)s_x;
    (void)kc8;
    for (uint32_t kc0 = 0u; kc0 < K; kc0 += KC) {
        const uint32_t len = (K - kc0 < KC) ? (K - kc0) : KC;  // multiple of 16
        if constexpr (kLds) {
            const uint32_t l8 = len / 8u;
            if (kc0 != 0u) __syncthreads();
            for (uint32_t i = threadIdx.x; i < eff_M * l8; i += kGvThreads) {
                const uint32_t m = i / l8;
                const uint32_t c = i - m * l8;
                const uint4    v = *reinterpret_cast<const uint4*>(sg.x + uint64_t(m) * K + kc0 + 8u * c);
                s_x[m * kc8 + c] = v;
            }
            __syncthreads();
        }
#pragma unroll 2
        for (uint32_t c16 = g; c16 < len / 16u; c16 += L) {
            const uint32_t k = kc0 + 16u * c16;
            float          wf[kRW][16];
#pragma unroll
            for (uint32_t r = 0u; r < kRW; ++r) {
                const uint32_t row = row0 + r;
                if (row < sg.n) {
                    if constexpr (kFp8) {
                        const uint4 u = *reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(sg.w) +
                                                                        uint64_t(row) * K + k);
                        nc_fp8x4(u.x, wf[r][0], wf[r][1], wf[r][2], wf[r][3]);
                        nc_fp8x4(u.y, wf[r][4], wf[r][5], wf[r][6], wf[r][7]);
                        nc_fp8x4(u.z, wf[r][8], wf[r][9], wf[r][10], wf[r][11]);
                        nc_fp8x4(u.w, wf[r][12], wf[r][13], wf[r][14], wf[r][15]);
                    } else {
                        const uint4* p = reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(sg.w) +
                                                                        uint64_t(row) * K + k);
                        float a[8], b[8];
                        nc_bf16x8(p[0], a);
                        nc_bf16x8(p[1], b);
#pragma unroll
                        for (uint32_t j = 0u; j < 8u; ++j) {
                            wf[r][j]      = a[j];
                            wf[r][8u + j] = b[j];
                        }
                    }
                } else {
#pragma unroll
                    for (uint32_t j = 0u; j < 16u; ++j) wf[r][j] = 0.0f;
                }
            }
#pragma unroll
            for (uint32_t m = 0u; m < kM; ++m) {
                if (m >= eff_M) continue;
                float xa[8], xb[8];
                if constexpr (kLds) {
                    nc_bf16x8(s_x[m * kc8 + 2u * c16], xa);
                    nc_bf16x8(s_x[m * kc8 + 2u * c16 + 1u], xb);
                } else {
                    const uint4* xp = reinterpret_cast<const uint4*>(sg.x + uint64_t(m) * K + k);
                    nc_bf16x8(xp[0], xa);
                    nc_bf16x8(xp[1], xb);
                }
#pragma unroll
                for (uint32_t r = 0u; r < kRW; ++r) {
                    float s = acc[r][m];
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) s = __fmaf_rn(wf[r][j], xa[j], s);
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) s = __fmaf_rn(wf[r][8u + j], xb[j], s);
                    acc[r][m] = s;
                }
            }
        }
    }
}

template <uint32_t kM, uint32_t kRW, bool kLds, uint32_t kFmt>
__launch_bounds__(kGvThreads, 1)
__global__ void nc_gemv_exact(const NcGemvDevParams prm) {
    extern __shared__ uint4 s_gv[];
    const uint32_t b = blockIdx.x;
    if (b >= prm.total_blocks) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize(); // PDL: no global read/write before this (no-op without the launch attribute)
#endif
    const uint32_t eff_M = (prm.d_active_m != nullptr) ? min(prm.M, __ldg(prm.d_active_m)) : prm.M;
    if (eff_M == 0u) return;
    NcGemvDevSeg sg = prm.seg[0];
#pragma unroll
    for (uint32_t i = 1u; i < kNcGemvMaxSegs; ++i) {
        if (i < prm.nseg && prm.seg[i].blk_begin <= b) sg = prm.seg[i];
    }
    const uint32_t wid  = threadIdx.x >> 5;
    const uint32_t lane = nc_lane();
    const uint32_t L    = sg.lpr;
    const uint32_t q    = lane / L;
    const uint32_t g    = lane - q * L;
    const uint32_t rpw  = (kWarp / L) * kRW;
    const uint32_t row0 = (b - sg.blk_begin) * sg.rpb + wid * rpw + q * kRW;

    float acc[kRW][kM];
#pragma unroll
    for (uint32_t r = 0u; r < kRW; ++r) {
#pragma unroll
        for (uint32_t m = 0u; m < kM; ++m) acc[r][m] = 0.0f;
    }
    if constexpr (kFmt == kGvFmtInt4) {
        nc_gemv_int4_body<kM, kRW, kLds>(eff_M, sg, s_gv, row0, g, acc);
    } else if constexpr (kFmt == kGvFmtFp8) {
        nc_gemv_body<kM, kRW, true, kLds>(eff_M, sg, s_gv, row0, g, acc);
    } else {
        nc_gemv_body<kM, kRW, false, kLds>(eff_M, sg, s_gv, row0, g, acc);
    }

    const uint32_t ldc = sg.ldc;
#pragma unroll
    for (uint32_t r = 0u; r < kRW; ++r) {
        const uint32_t row = row0 + r;
#pragma unroll
        for (uint32_t m = 0u; m < kM; ++m) {
            if (m >= eff_M) continue;
            float v = acc[r][m];
            for (uint32_t msk = L >> 1; msk >= 1u; msk >>= 1u) v = __fadd_rn(v, nc_xor_f(v, msk));
            if (g == ((r * kM + m) & (L - 1u)) && row < sg.n) {
                float y = v;
                if constexpr (kFmt == kGvFmtFp8) y = __fmul_rn(v, static_cast<const float*>(sg.scale)[row]);
                const uint64_t o = uint64_t(m) * ldc + row;
                if (sg.out_f32 != 0u) {
                    static_cast<float*>(sg.out)[o] = y;
                } else {
                    static_cast<uint16_t*>(sg.out)[o] = static_cast<uint16_t>(nc_f2bf16(y));
                }
            }
        }
    }
}

// Software-pipelined streamed-decode GEMV body (0-bit-diff vs nc_gemv_body for every M, kRW, and segment mix).
template <uint32_t kM, uint32_t kRW, bool kFp8, bool kLds>
__device__ __forceinline__ void nc_gemv_w4_body(uint32_t eff_M, const NcGemvDevSeg& sg, uint4* s_x,
                                                uint32_t row0, uint32_t g, float (&acc)[kRW][kM]) {
    constexpr uint32_t kU4 = kFp8 ? 1u : 2u;
    const uint32_t     K   = sg.K;
    const uint32_t     L   = sg.lpr;
    const uint32_t     KC  = kLds ? (K < kGvLdsElems / kM ? K : kGvLdsElems / kM) : K;
    const uint32_t     kc8 = KC / 8u;
    (void)s_x;
    (void)kc8;

    const uint4* wp[kRW];
#pragma unroll
    for (uint32_t r = 0u; r < kRW; ++r) {
        const uint32_t row = (row0 + r < sg.n) ? (row0 + r) : (sg.n - 1u);
        wp[r] = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(sg.w) + uint64_t(row) * K * (kFp8 ? 1u : 2u));
    }

    for (uint32_t kc0 = 0u; kc0 < K; kc0 += KC) {
        const uint32_t len = (K - kc0 < KC) ? (K - kc0) : KC;
        if constexpr (kLds) {
            const uint32_t l8 = len / 8u;
            if (kc0 != 0u) __syncthreads();
            for (uint32_t i = threadIdx.x; i < eff_M * l8; i += kGvThreads) {
                const uint32_t m = i / l8;
                const uint32_t c = i - m * l8;
                const uint4    v = *reinterpret_cast<const uint4*>(sg.x + uint64_t(m) * K + kc0 + 8u * c);
                s_x[m * kc8 + c] = v;
            }
            __syncthreads();
        }
        const uint32_t cb = kc0 / 16u;
        const uint32_t ce = cb + len / 16u;
        uint32_t       c  = cb + g;
        if (c >= ce) continue;

        uint4 cur[kRW][kU4];
#pragma unroll
        for (uint32_t r = 0u; r < kRW; ++r) {
#pragma unroll
            for (uint32_t u = 0u; u < kU4; ++u) cur[r][u] = wp[r][uint64_t(c) * kU4 + u];
        }
        for (; c < ce; c += L) {
            uint4      nxt[kRW][kU4];
            const bool more = (c + L) < ce;
#pragma unroll
            for (uint32_t r = 0u; r < kRW; ++r) {
#pragma unroll
                for (uint32_t u = 0u; u < kU4; ++u) nxt[r][u] = cur[r][u];
            }
            if (more) {
#pragma unroll
                for (uint32_t r = 0u; r < kRW; ++r) {
#pragma unroll
                    for (uint32_t u = 0u; u < kU4; ++u) nxt[r][u] = wp[r][uint64_t(c + L) * kU4 + u];
                }
            }

            [[maybe_unused]] uint4 xg[kLds ? 1u : kM][2];
            (void)xg;
            if constexpr (!kLds) {
#pragma unroll
                for (uint32_t m = 0u; m < kM; ++m) {
                    if (m < eff_M) {
                        const uint4* xp = reinterpret_cast<const uint4*>(sg.x + uint64_t(m) * K + 16u * c);
                        xg[m][0] = xp[0];
                        xg[m][1] = xp[1];
                    } else {
                        xg[m][0] = make_uint4(0u, 0u, 0u, 0u);
                        xg[m][1] = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            }
            [[maybe_unused]] const uint2* xl = reinterpret_cast<const uint2*>(s_x) + uint64_t(c - cb) * 4u;
            (void)xl;

#pragma unroll
            for (uint32_t q = 0u; q < 4u; ++q) {
                float w[kRW][4];
#pragma unroll
                for (uint32_t r = 0u; r < kRW; ++r) {
                    if constexpr (kFp8) {
                        const uint4    u  = cur[r][0];
                        const uint32_t wq = (q == 0u) ? u.x : ((q == 1u) ? u.y : ((q == 2u) ? u.z : u.w));
                        nc_fp8x4(wq, w[r][0], w[r][1], w[r][2], w[r][3]);
                    } else {
                        const uint4    u = cur[r][q >> 1];
                        const uint32_t a = ((q & 1u) == 0u) ? u.x : u.z;
                        const uint32_t b = ((q & 1u) == 0u) ? u.y : u.w;
                        w[r][0]          = nc_bf16_lo(a);
                        w[r][1]          = nc_bf16_hi(a);
                        w[r][2]          = nc_bf16_lo(b);
                        w[r][3]          = nc_bf16_hi(b);
                    }
                }
#pragma unroll
                for (uint32_t m = 0u; m < kM; ++m) {
                    if (m >= eff_M) continue;
                    uint32_t xa, xb;
                    if constexpr (kLds) {
                        const uint2 v = xl[uint64_t(m) * (2u * kc8) + q];
                        xa            = v.x;
                        xb            = v.y;
                    } else {
                        const uint4 v = xg[m][q >> 1];
                        xa            = ((q & 1u) == 0u) ? v.x : v.z;
                        xb            = ((q & 1u) == 0u) ? v.y : v.w;
                    }
                    const float x0 = nc_bf16_lo(xa);
                    const float x1 = nc_bf16_hi(xa);
                    const float x2 = nc_bf16_lo(xb);
                    const float x3 = nc_bf16_hi(xb);
#pragma unroll
                    for (uint32_t r = 0u; r < kRW; ++r) {
                        float s = acc[r][m];
                        s       = __fmaf_rn(w[r][0], x0, s);
                        s       = __fmaf_rn(w[r][1], x1, s);
                        s       = __fmaf_rn(w[r][2], x2, s);
                        s       = __fmaf_rn(w[r][3], x3, s);
                        acc[r][m] = s;
                    }
                }
            }

#pragma unroll
            for (uint32_t r = 0u; r < kRW; ++r) {
#pragma unroll
                for (uint32_t u = 0u; u < kU4; ++u) cur[r][u] = nxt[r][u];
            }
        }
    }
}

template <uint32_t kM, uint32_t kRW, bool kLds, uint32_t kFmt>
__launch_bounds__(kGvThreads, 1)
__global__ void nc_gemv_exact_w4(const NcGemvDevParams prm) {
    extern __shared__ uint4 s_gv[];
    const uint32_t b = blockIdx.x;
    if (b >= prm.total_blocks) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize(); // PDL: no global read/write before this (no-op without the launch attribute)
#endif
    const uint32_t eff_M = (prm.d_active_m != nullptr) ? min(prm.M, __ldg(prm.d_active_m)) : prm.M;
    if (eff_M == 0u) return;
    NcGemvDevSeg sg = prm.seg[0];
#pragma unroll
    for (uint32_t i = 1u; i < kNcGemvMaxSegs; ++i) {
        if (i < prm.nseg && prm.seg[i].blk_begin <= b) sg = prm.seg[i];
    }
    const uint32_t wid  = threadIdx.x >> 5;
    const uint32_t lane = nc_lane();
    const uint32_t L    = sg.lpr;
    const uint32_t q    = lane / L;
    const uint32_t g    = lane - q * L;
    const uint32_t rpw  = (kWarp / L) * kRW;
    const uint32_t row0 = (b - sg.blk_begin) * sg.rpb + wid * rpw + q * kRW;

    float acc[kRW][kM];
#pragma unroll
    for (uint32_t r = 0u; r < kRW; ++r) {
#pragma unroll
        for (uint32_t m = 0u; m < kM; ++m) acc[r][m] = 0.0f;
    }
    if constexpr (kFmt == kGvFmtInt4) {
        nc_gemv_int4_w4_body<kM, kRW, kLds>(eff_M, sg, s_gv, row0, g, acc);
    } else if constexpr (kFmt == kGvFmtFp8) {
        nc_gemv_w4_body<kM, kRW, true, kLds>(eff_M, sg, s_gv, row0, g, acc);
    } else {
        nc_gemv_w4_body<kM, kRW, false, kLds>(eff_M, sg, s_gv, row0, g, acc);
    }

    const uint32_t ldc = sg.ldc;
#pragma unroll
    for (uint32_t r = 0u; r < kRW; ++r) {
        const uint32_t row = row0 + r;
#pragma unroll
        for (uint32_t m = 0u; m < kM; ++m) {
            if (m >= eff_M) continue;
            float v = acc[r][m];
            for (uint32_t msk = L >> 1; msk >= 1u; msk >>= 1u) v = __fadd_rn(v, nc_xor_f(v, msk));
            if (g == ((r * kM + m) & (L - 1u)) && row < sg.n) {
                float y = v;
                if constexpr (kFmt == kGvFmtFp8) y = __fmul_rn(v, static_cast<const float*>(sg.scale)[row]);
                const uint64_t o = uint64_t(m) * ldc + row;
                if (sg.out_f32 != 0u) {
                    static_cast<float*>(sg.out)[o] = y;
                } else {
                    static_cast<uint16_t*>(sg.out)[o] = static_cast<uint16_t>(nc_f2bf16(y));
                }
            }
        }
    }
}

// =====================================================================================================================
// 3. Residual adds: out = bf16(a + (b + c)) element-wise (grid-stride; 8 / thread when vectorized).
// =====================================================================================================================
__device__ __forceinline__ float nc_add3(float a, float b, float c, bool has_c) {
    return has_c ? __fadd_rn(a, __fadd_rn(b, c)) : __fadd_rn(a, b);
}

template <bool kVec>
__launch_bounds__(256)
__global__ void nc_add_bf16(const uint16_t* a, const uint16_t* __restrict__ b,
                            const uint16_t* __restrict__ c, uint16_t* out, uint64_t n) {
    const bool     has_c = c != nullptr;
    const uint64_t step  = uint64_t(gridDim.x) * 256u;
    if constexpr (kVec) {
        const uint64_t n8 = n / 8u;
        for (uint64_t i = uint64_t(blockIdx.x) * 256u + threadIdx.x; i < n8; i += step) {
            float fa[8], fb[8], fc[8];
            nc_bf16x8(reinterpret_cast<const uint4*>(a)[i], fa);
            nc_bf16x8(reinterpret_cast<const uint4*>(b)[i], fb);
            if (has_c) {
                nc_bf16x8(reinterpret_cast<const uint4*>(c)[i], fc);
            } else {
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) fc[j] = 0.0f;
            }
            uint4 o;
            o.x = nc_pack_bf16x2(nc_add3(fa[0], fb[0], fc[0], has_c), nc_add3(fa[1], fb[1], fc[1], has_c));
            o.y = nc_pack_bf16x2(nc_add3(fa[2], fb[2], fc[2], has_c), nc_add3(fa[3], fb[3], fc[3], has_c));
            o.z = nc_pack_bf16x2(nc_add3(fa[4], fb[4], fc[4], has_c), nc_add3(fa[5], fb[5], fc[5], has_c));
            o.w = nc_pack_bf16x2(nc_add3(fa[6], fb[6], fc[6], has_c), nc_add3(fa[7], fb[7], fc[7], has_c));
            reinterpret_cast<uint4*>(out)[i] = o;
        }
    } else {
        for (uint64_t i = uint64_t(blockIdx.x) * 256u + threadIdx.x; i < n; i += step) {
            const float fa = __uint_as_float(static_cast<uint32_t>(a[i]) << 16);
            const float fb = __uint_as_float(static_cast<uint32_t>(b[i]) << 16);
            const float fc = has_c ? __uint_as_float(static_cast<uint32_t>(c[i]) << 16) : 0.0f;
            out[i]         = static_cast<uint16_t>(nc_f2bf16(nc_add3(fa, fb, fc, has_c)));
        }
    }
}

// =====================================================================================================================
// 4. Device argmax: one 512-thread block per row. Order: value desc (NaN -> -inf), lowest index wins ties.
// =====================================================================================================================
constexpr uint32_t kAmThreads = 512u;
constexpr uint32_t kAmWarps   = kAmThreads / kWarp;

__device__ __forceinline__ float nc_neg_inf() { return __uint_as_float(0xFF800000u); }

__device__ __forceinline__ bool nc_am_better(float v, uint32_t i, float bv, uint32_t bi) {
    if (i == kNone) return false;
    if (bi == kNone) return true;
    return (v > bv) || (v == bv && i < bi);
}

__device__ __forceinline__ void nc_am_take(float v, uint32_t i, float& bv, uint32_t& bi) {
    const float c = (v != v) ? nc_neg_inf() : v;
    if (nc_am_better(c, i, bv, bi)) {
        bv = c;
        bi = i;
    }
}

__launch_bounds__(kAmThreads)
__global__ void nc_argmax_f32(const float* __restrict__ lg, uint32_t cols, uint32_t ld,
                              uint32_t vec4, int32_t* __restrict__ ids,
                              float* __restrict__ vals, const uint32_t* __restrict__ d_active_m) {
    __shared__ float    s_v[kAmWarps];
    __shared__ uint32_t s_i[kAmWarps];
    const uint32_t row = blockIdx.x;
    if (d_active_m != nullptr && row >= __ldg(d_active_m)) {
        if (threadIdx.x == 0u) {
            ids[row]  = -1;
            vals[row] = nc_neg_inf();
        }
        return;
    }
    const float*   p   = lg + uint64_t(row) * ld;
    float          bv  = nc_neg_inf();
    uint32_t       bi  = kNone;
    if (vec4 != 0u) {
        const float4* p4 = reinterpret_cast<const float4*>(p);
        for (uint32_t q = threadIdx.x; q < cols / 4u; q += kAmThreads) {
            const float4 v = p4[q];
            nc_am_take(v.x, 4u * q, bv, bi);
            nc_am_take(v.y, 4u * q + 1u, bv, bi);
            nc_am_take(v.z, 4u * q + 2u, bv, bi);
            nc_am_take(v.w, 4u * q + 3u, bv, bi);
        }
    } else {
        for (uint32_t i = threadIdx.x; i < cols; i += kAmThreads) nc_am_take(p[i], i, bv, bi);
    }
#pragma unroll
    for (uint32_t m = 16u; m >= 1u; m >>= 1u) {
        const float    ov = nc_xor_f(bv, m);
        const uint32_t oi = nc_xor_u(bi, m);
        if (nc_am_better(ov, oi, bv, bi)) {
            bv = ov;
            bi = oi;
        }
    }
    const uint32_t wid  = threadIdx.x >> 5;
    const uint32_t lane = nc_lane();
    if (lane == 0u) {
        s_v[wid] = bv;
        s_i[wid] = bi;
    }
    __syncthreads();
    if (wid == 0u) {
        bv = (lane < kAmWarps) ? s_v[lane] : nc_neg_inf();
        bi = (lane < kAmWarps) ? s_i[lane] : kNone;
#pragma unroll
        for (uint32_t m = 16u; m >= 1u; m >>= 1u) {
            const float    ov = nc_xor_f(bv, m);
            const uint32_t oi = nc_xor_u(bi, m);
            if (nc_am_better(ov, oi, bv, bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0u) {
            ids[row]  = (bi == kNone) ? 0 : static_cast<int32_t>(bi);
            vals[row] = bv;
        }
    }
}

// =====================================================================================================================
// 2c. Wave 9 Fused Clamped-ReLU^2 + 0-bit Rows-Exact Activation-Sparse Decode/Verify GEMV (M <= 16, STACK:0 LOCAL:0)
// =====================================================================================================================
constexpr uint32_t kGvNzMaskWords = kGvLdsElems / (kNcInt4GroupSize * 32u); // 16 words = up to 512 groups of 32 / tile

__device__ __forceinline__ float nc_clamped_relu2_exact(float v, float c) {
    const float y = fmaxf(0.0f, __fmul_rn(c, tanhf(v / c)));
    return __fmul_rn(y, y);
}

__device__ __forceinline__ uint32_t nc_clamped_relu2_bf16x2(uint32_t pair_bf16, float c) {
    const float v0 = nc_clamped_relu2_exact(nc_bf16_lo(pair_bf16), c);
    const float v1 = nc_clamped_relu2_exact(nc_bf16_hi(pair_bf16), c);
    return nc_pack_bf16x2(v0, v1);
}

__device__ __forceinline__ uint4 nc_clamped_relu2_u4(const uint4& u, float c) {
    uint4 o;
    o.x = nc_clamped_relu2_bf16x2(u.x, c);
    o.y = nc_clamped_relu2_bf16x2(u.y, c);
    o.z = nc_clamped_relu2_bf16x2(u.z, c);
    o.w = nc_clamped_relu2_bf16x2(u.w, c);
    return o;
}

template <bool kSwizzle>
__device__ __forceinline__ void nc_gemv_relu2_stage_lds(uint32_t eff_M, const uint16_t* x_base, uint32_t K,
                                                        uint32_t kc0, uint32_t len, uint32_t kc8, float clamp_scale,
                                                        uint4* s_x, uint32_t* s_nz_mask) {
    if (kc0 != 0u) __syncthreads();
    if (threadIdx.x < kGvNzMaskWords) s_nz_mask[threadIdx.x] = 0u;
    __syncthreads();
    const uint32_t l8  = len / 8u;
    const uint32_t tot = eff_M * l8;
    for (uint32_t i = threadIdx.x; i < tot; i += kGvThreads) {
        const uint32_t m   = i / l8;
        const uint32_t c8  = i - m * l8;
        const uint4    raw = *reinterpret_cast<const uint4*>(x_base + uint64_t(m) * K + kc0 + 8u * c8);
        const uint4    v   = nc_clamped_relu2_u4(raw, clamp_scale);
        if constexpr (kSwizzle) {
            s_x[m * kc8 + (c8 ^ ((c8 >> 3) & 7u))] = v;
        } else {
            s_x[m * kc8 + c8] = v;
        }
        if (((v.x | v.y | v.z | v.w) & 0x7FFF7FFFu) != 0u) {
            const uint32_t g_loc = c8 >> 2;
            atomicOr(&s_nz_mask[g_loc >> 5], 1u << (g_loc & 31u));
        }
    }
    __syncthreads();
}

template <uint32_t kM, uint32_t kRW>
__device__ __forceinline__ void nc_gemv_int4_w4_relu2_sparse_body(uint32_t eff_M, const NcGemvDevSeg& sg,
                                                                  float clamp_scale, uint4* s_x, uint32_t* s_nz_mask,
                                                                  uint32_t row0, uint32_t g, float (&acc)[kRW][kM]) {
    static_assert((kGvLdsElems / kM) % (kNcInt4GroupSize * kWarp) == 0u,
                  "SMEM tile width must align to L * 32 for 0-bit rows-exact INT4-g32 GEMV");
    const uint32_t K   = sg.K;
    const uint32_t L   = sg.lpr;
    const uint32_t KC  = (K < kGvLdsElems / kM) ? K : (kGvLdsElems / kM);
    const uint32_t kc8 = ((KC / 8u) + 7u) & ~7u;

    const uint4*    wp[kRW];
    const uint32_t* mp[kRW];
#pragma unroll
    for (uint32_t r = 0u; r < kRW; ++r) {
        const uint32_t row = (row0 + r < sg.n) ? (row0 + r) : (sg.n - 1u);
        wp[r]              = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(sg.w) + uint64_t(row) * (K / 2u));
        mp[r]              = static_cast<const uint32_t*>(sg.scale) + uint64_t(row) * (K / kNcInt4GroupSize);
    }

    for (uint32_t kc0 = 0u; kc0 < K; kc0 += KC) {
        const uint32_t len = (K - kc0 < KC) ? (K - kc0) : KC;
        nc_gemv_relu2_stage_lds<true>(eff_M, sg.x, K, kc0, len, kc8, clamp_scale, s_x, s_nz_mask);

        const uint32_t cb      = kc0 / kNcInt4GroupSize;
        const uint32_t n_grp   = len / kNcInt4GroupSize;
        uint32_t       my_mask = 0u;
        for (uint32_t t = 0u, g_loc = g; g_loc < n_grp; ++t, g_loc += L) {
            if (((s_nz_mask[g_loc >> 5] >> (g_loc & 31u)) & 1u) != 0u) {
                my_mask |= (1u << t);
            }
        }
        if (my_mask == 0u) continue;

        const uint32_t t0 = static_cast<uint32_t>(__ffs(static_cast<int>(my_mask)) - 1);
        my_mask &= (my_mask - 1u);
        uint32_t c = cb + g + t0 * L;

        uint4    cur_q[kRW];
        uint32_t cur_m[kRW];
#pragma unroll
        for (uint32_t r = 0u; r < kRW; ++r) {
            cur_q[r] = wp[r][c];
            cur_m[r] = mp[r][c];
        }
        for (;;) {
            const bool more  = (my_mask != 0u);
            uint32_t   c_nxt = c;
            if (more) {
                const uint32_t t_nxt = static_cast<uint32_t>(__ffs(static_cast<int>(my_mask)) - 1);
                my_mask &= (my_mask - 1u);
                c_nxt = cb + g + t_nxt * L;
            }
            uint4    nxt_q[kRW];
            uint32_t nxt_m[kRW];
#pragma unroll
            for (uint32_t r = 0u; r < kRW; ++r) {
                nxt_q[r] = cur_q[r];
                nxt_m[r] = cur_m[r];
            }
            if (more) {
#pragma unroll
                for (uint32_t r = 0u; r < kRW; ++r) {
                    nxt_q[r] = wp[r][c_nxt];
                    nxt_m[r] = mp[r][c_nxt];
                }
            }

            nc_gemv_int4_accum<kM, kRW, true>(eff_M, sg, s_x, kc8, c, c - cb, cur_q, cur_m, acc);

            if (!more) break;
            c = c_nxt;
#pragma unroll
            for (uint32_t r = 0u; r < kRW; ++r) {
                cur_q[r] = nxt_q[r];
                cur_m[r] = nxt_m[r];
            }
        }
    }
}

template <uint32_t kM, uint32_t kRW, bool kFp8>
__device__ __forceinline__ void nc_gemv_w4_relu2_sparse_body(uint32_t eff_M, const NcGemvDevSeg& sg, float clamp_scale,
                                                             uint4* s_x, uint32_t* s_nz_mask, uint32_t row0,
                                                             uint32_t g, float (&acc)[kRW][kM]) {
    constexpr uint32_t kU4 = kFp8 ? 1u : 2u;
    const uint32_t     K   = sg.K;
    const uint32_t     L   = sg.lpr;
    const uint32_t     KC  = (K < kGvLdsElems / kM) ? K : (kGvLdsElems / kM);
    const uint32_t     kc8 = KC / 8u;

    const uint4* wp[kRW];
#pragma unroll
    for (uint32_t r = 0u; r < kRW; ++r) {
        const uint32_t row = (row0 + r < sg.n) ? (row0 + r) : (sg.n - 1u);
        wp[r]              = reinterpret_cast<const uint4*>(
            static_cast<const uint8_t*>(sg.w) + uint64_t(row) * K * (kFp8 ? 1u : 2u));
    }

    for (uint32_t kc0 = 0u; kc0 < K; kc0 += KC) {
        const uint32_t len = (K - kc0 < KC) ? (K - kc0) : KC;
        nc_gemv_relu2_stage_lds<false>(eff_M, sg.x, K, kc0, len, kc8, clamp_scale, s_x, s_nz_mask);

        const uint32_t cb      = kc0 / 16u;
        const uint32_t n_c16   = len / 16u;
        uint32_t       my_mask = 0u;
        for (uint32_t t = 0u, c16_loc = g; c16_loc < n_c16; ++t, c16_loc += L) {
            const uint32_t g32 = c16_loc >> 1;
            if (((s_nz_mask[g32 >> 5] >> (g32 & 31u)) & 1u) != 0u) {
                my_mask |= (1u << t);
            }
        }
        if (my_mask == 0u) continue;

        const uint32_t t0 = static_cast<uint32_t>(__ffs(static_cast<int>(my_mask)) - 1);
        my_mask &= (my_mask - 1u);
        uint32_t c = cb + g + t0 * L;

        uint4 cur[kRW][kU4];
#pragma unroll
        for (uint32_t r = 0u; r < kRW; ++r) {
#pragma unroll
            for (uint32_t u = 0u; u < kU4; ++u) cur[r][u] = wp[r][uint64_t(c) * kU4 + u];
        }
        for (;;) {
            const bool more  = (my_mask != 0u);
            uint32_t   c_nxt = c;
            if (more) {
                const uint32_t t_nxt = static_cast<uint32_t>(__ffs(static_cast<int>(my_mask)) - 1);
                my_mask &= (my_mask - 1u);
                c_nxt = cb + g + t_nxt * L;
            }
            uint4 nxt[kRW][kU4];
#pragma unroll
            for (uint32_t r = 0u; r < kRW; ++r) {
#pragma unroll
                for (uint32_t u = 0u; u < kU4; ++u) nxt[r][u] = cur[r][u];
            }
            if (more) {
#pragma unroll
                for (uint32_t r = 0u; r < kRW; ++r) {
#pragma unroll
                    for (uint32_t u = 0u; u < kU4; ++u) nxt[r][u] = wp[r][uint64_t(c_nxt) * kU4 + u];
                }
            }

            const uint2* xl = reinterpret_cast<const uint2*>(s_x) + uint64_t(c - cb) * 4u;
#pragma unroll
            for (uint32_t q = 0u; q < 4u; ++q) {
                float w[kRW][4];
#pragma unroll
                for (uint32_t r = 0u; r < kRW; ++r) {
                    if constexpr (kFp8) {
                        const uint4    u  = cur[r][0];
                        const uint32_t wq = (q == 0u) ? u.x : ((q == 1u) ? u.y : ((q == 2u) ? u.z : u.w));
                        nc_fp8x4(wq, w[r][0], w[r][1], w[r][2], w[r][3]);
                    } else {
                        const uint4    u = cur[r][q >> 1];
                        const uint32_t a = ((q & 1u) == 0u) ? u.x : u.z;
                        const uint32_t b = ((q & 1u) == 0u) ? u.y : u.w;
                        w[r][0]          = nc_bf16_lo(a);
                        w[r][1]          = nc_bf16_hi(a);
                        w[r][2]          = nc_bf16_lo(b);
                        w[r][3]          = nc_bf16_hi(b);
                    }
                }
#pragma unroll
                for (uint32_t m = 0u; m < kM; ++m) {
                    if (m >= eff_M) continue;
                    const uint2 v  = xl[uint64_t(m) * (2u * kc8) + q];
                    const float x0 = nc_bf16_lo(v.x);
                    const float x1 = nc_bf16_hi(v.x);
                    const float x2 = nc_bf16_lo(v.y);
                    const float x3 = nc_bf16_hi(v.y);
#pragma unroll
                    for (uint32_t r = 0u; r < kRW; ++r) {
                        float s = acc[r][m];
                        s       = __fmaf_rn(w[r][0], x0, s);
                        s       = __fmaf_rn(w[r][1], x1, s);
                        s       = __fmaf_rn(w[r][2], x2, s);
                        s       = __fmaf_rn(w[r][3], x3, s);
                        acc[r][m] = s;
                    }
                }
            }

            if (!more) break;
            c = c_nxt;
#pragma unroll
            for (uint32_t r = 0u; r < kRW; ++r) {
#pragma unroll
                for (uint32_t u = 0u; u < kU4; ++u) cur[r][u] = nxt[r][u];
            }
        }
    }
}

template <uint32_t kM, uint32_t kRW, uint32_t kFmt>
__launch_bounds__(kGvThreads, 1)
__global__ void nc_gemv_exact_w4_relu2_sparse(const NcGemvDevParams prm) {
    extern __shared__ uint4 s_gv[];
    __shared__ uint32_t     s_nz_mask[kGvNzMaskWords];
    const uint32_t          b = blockIdx.x;
    if (b >= prm.total_blocks) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
#endif
    const uint32_t eff_M = (prm.d_active_m != nullptr) ? min(prm.M, __ldg(prm.d_active_m)) : prm.M;
    if (eff_M == 0u) return;
    const NcGemvDevSeg sg   = prm.seg[0];
    const uint32_t     wid  = threadIdx.x >> 5;
    const uint32_t     lane = nc_lane();
    const uint32_t     L    = sg.lpr;
    const uint32_t     q    = lane / L;
    const uint32_t     g    = lane - q * L;
    const uint32_t     rpw  = (kWarp / L) * kRW;
    const uint32_t     row0 = (b - sg.blk_begin) * sg.rpb + wid * rpw + q * kRW;

    float acc[kRW][kM];
#pragma unroll
    for (uint32_t r = 0u; r < kRW; ++r) {
#pragma unroll
        for (uint32_t m = 0u; m < kM; ++m) acc[r][m] = 0.0f;
    }
    if constexpr (kFmt == kGvFmtInt4) {
        nc_gemv_int4_w4_relu2_sparse_body<kM, kRW>(eff_M, sg, prm.clamp_scale, s_gv, s_nz_mask, row0, g, acc);
    } else if constexpr (kFmt == kGvFmtFp8) {
        nc_gemv_w4_relu2_sparse_body<kM, kRW, true>(eff_M, sg, prm.clamp_scale, s_gv, s_nz_mask, row0, g, acc);
    } else {
        nc_gemv_w4_relu2_sparse_body<kM, kRW, false>(eff_M, sg, prm.clamp_scale, s_gv, s_nz_mask, row0, g, acc);
    }

    const uint32_t ldc = sg.ldc;
#pragma unroll
    for (uint32_t r = 0u; r < kRW; ++r) {
        const uint32_t row = row0 + r;
#pragma unroll
        for (uint32_t m = 0u; m < kM; ++m) {
            if (m >= eff_M) continue;
            float v = acc[r][m];
            for (uint32_t msk = L >> 1; msk >= 1u; msk >>= 1u) v = __fadd_rn(v, nc_xor_f(v, msk));
            if (g == ((r * kM + m) & (L - 1u)) && row < sg.n) {
                float y = v;
                if constexpr (kFmt == kGvFmtFp8) y = __fmul_rn(v, static_cast<const float*>(sg.scale)[row]);
                const uint64_t o = uint64_t(m) * ldc + row;
                if (sg.out_f32 != 0u) {
                    static_cast<float*>(sg.out)[o] = y;
                } else {
                    static_cast<uint16_t*>(sg.out)[o] = static_cast<uint16_t>(nc_f2bf16(y));
                }
            }
        }
    }
}

// =====================================================================================================================
// 4b. Symmetric 2-bit per-row quantization & MTP draft lm_head screener + exact INT4-g32 rescorer
// =====================================================================================================================
constexpr uint32_t kScreenThreads   = 256u;
constexpr uint32_t kScreenWarps     = kScreenThreads / kWarp;  // 8
constexpr uint32_t kScreenHalfWarps = kScreenThreads / 16u;    // 16
constexpr uint32_t kScreenLdsElems  = 16384u;                  // 32 KiB BF16 SMEM budget

static_assert(kNcInt2PackCols == 16u, "16 2-bit codes per uint32");
static_assert(kNcLmHeadScreenPerCta == 4u, "top-4 per CTA layout");
static_assert(kNcLmHeadScreenDefaultCand == kNcLmHeadScreenMaxCtas * kNcLmHeadScreenPerCta,
              "default candidate count matches max_ctas * per_cta");

__device__ __forceinline__ uint32_t nc_int2_code(float w, float scale) {
    const float v = __fdiv_rn(w, scale);
    return (v < -2.0f) ? 0u : ((v < 0.0f) ? 1u : ((v < 2.0f) ? 2u : 3u));
}

__device__ __forceinline__ uint32_t nc_pack_int2x16(const uint4& u0, const uint4& u1, float scale) {
    float a[8], b[8];
    nc_bf16x8(u0, a);
    nc_bf16x8(u1, b);
    uint32_t word = 0u;
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) word |= nc_int2_code(a[j], scale) << (2u * j);
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) word |= nc_int2_code(b[j], scale) << (16u + 2u * j);
    return word;
}

__launch_bounds__(kQThreads)
__global__ void nc_int2_quantize_rows(const uint4* __restrict__ w, uint4* __restrict__ q,
                                      float* __restrict__ scale_out, uint32_t K) {
    __shared__ float s_max[kQThreads / kWarp];
    __shared__ int   s_bad[kQThreads / kWarp];
    const uint32_t row  = blockIdx.x;
    const uint32_t c8   = K / 8u;
    const uint32_t c64  = K / 64u;
    const uint4*   wr   = w + uint64_t(row) * c8;
    float          amax = 0.0f;
    int            bad  = 0;
    for (uint32_t i = threadIdx.x; i < c8; i += kQThreads) {
        float f[8];
        nc_bf16x8(wr[i], f);
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            if (!isfinite(f[j])) bad = 1;
            amax = fmaxf(amax, fabsf(f[j]));
        }
    }
#pragma unroll
    for (uint32_t m = 16u; m >= 1u; m >>= 1u) {
        amax = fmaxf(amax, nc_xor_f(amax, m));
        bad |= __shfl_xor_sync(kFullMask, bad, static_cast<int>(m));
    }
    if (nc_lane() == 0u) {
        s_max[threadIdx.x >> 5] = amax;
        s_bad[threadIdx.x >> 5] = bad;
    }
    __syncthreads();
    amax = s_max[0];
    bad  = s_bad[0];
#pragma unroll
    for (uint32_t i = 1u; i < kQThreads / kWarp; ++i) {
        amax = fmaxf(amax, s_max[i]);
        bad |= s_bad[i];
    }
    const bool  ok0   = (bad == 0) && (amax > 0.0f) && isfinite(amax);
    const float scale = ok0 ? __fdiv_rn(amax, 3.0f) : 0.0f;
    const bool  ok    = ok0 && (scale > 0.0f) && isfinite(scale);
    if (threadIdx.x == 0u) scale_out[row] = ok ? scale : 0.0f;
    uint4* qr = q + uint64_t(row) * c64;
    for (uint32_t i = threadIdx.x; i < c64; i += kQThreads) {
        if (!ok) {
            qr[i] = make_uint4(0u, 0u, 0u, 0u);
            continue;
        }
        uint4 o;
        o.x   = nc_pack_int2x16(wr[8u * i + 0u], wr[8u * i + 1u], scale);
        o.y   = nc_pack_int2x16(wr[8u * i + 2u], wr[8u * i + 3u], scale);
        o.z   = nc_pack_int2x16(wr[8u * i + 4u], wr[8u * i + 5u], scale);
        o.w   = nc_pack_int2x16(wr[8u * i + 6u], wr[8u * i + 7u], scale);
        qr[i] = o;
    }
}

// Decode 2-bit code c at bits [2*kJ .. 2*kJ+1] into f(c) = 1.0f + 0.25f * c in {1.00, 1.25, 1.50, 1.75} via a
// single shift + LOP3 (zero I2F, zero FADD): 2*c - 3 == 8.0f * f(c) - 11.0f (exact for all c in {0, 1, 2, 3}).
template <uint32_t kJ>
__device__ __forceinline__ float nc_int2_lane_f(uint32_t w) {
    static_assert(kJ < 16u);
    constexpr uint32_t kBit = 2u * kJ;
    uint32_t           bits;
    if constexpr (kBit < 21u) {
        bits = (w << (21u - kBit)) & 0x00600000u;
    } else {
        bits = (w >> (kBit - 21u)) & 0x00600000u;
    }
    return __uint_as_float(0x3F800000u | bits);
}

template <bool kHi>
__device__ __forceinline__ void nc_int2_unpack8(uint32_t w, float (&wf)[8]) {
    constexpr uint32_t kOff = kHi ? 8u : 0u;
    wf[0]                   = nc_int2_lane_f<kOff + 0u>(w);
    wf[1]                   = nc_int2_lane_f<kOff + 1u>(w);
    wf[2]                   = nc_int2_lane_f<kOff + 2u>(w);
    wf[3]                   = nc_int2_lane_f<kOff + 3u>(w);
    wf[4]                   = nc_int2_lane_f<kOff + 4u>(w);
    wf[5]                   = nc_int2_lane_f<kOff + 5u>(w);
    wf[6]                   = nc_int2_lane_f<kOff + 6u>(w);
    wf[7]                   = nc_int2_lane_f<kOff + 7u>(w);
}

__device__ __forceinline__ void nc_screen_top4_insert(float score, uint32_t row, float* tv, uint32_t* ti) {
    const float c = (score != score) ? nc_neg_inf() : score;
    if (!nc_am_better(c, row, tv[3], ti[3])) return;
    const float    v0 = tv[0], v1 = tv[1], v2 = tv[2];
    const uint32_t i0 = ti[0], i1 = ti[1], i2 = ti[2];
    if (nc_am_better(c, row, v0, i0)) {
        tv[3] = v2; ti[3] = i2;
        tv[2] = v1; ti[2] = i1;
        tv[1] = v0; ti[1] = i0;
        tv[0] = c;  ti[0] = row;
    } else if (nc_am_better(c, row, v1, i1)) {
        tv[3] = v2; ti[3] = i2;
        tv[2] = v1; ti[2] = i1;
        tv[1] = c;  ti[1] = row;
    } else if (nc_am_better(c, row, v2, i2)) {
        tv[3] = v2; ti[3] = i2;
        tv[2] = c;  ti[2] = row;
    } else {
        tv[3] = c;  ti[3] = row;
    }
}

template <uint32_t kM, bool kLdsAll>
__launch_bounds__(kScreenThreads)
__global__ void nc_lmhead_screen_2bit_kernel(const uint4* __restrict__ x4, const uint4* __restrict__ q_int2_u4,
                                             const float* __restrict__ scale_int2, int32_t* __restrict__ cand_out,
                                             uint32_t V_loc, uint32_t K, uint32_t num_cand) {
    extern __shared__ uint4 s_x[];
    (void)s_x;
    __shared__ float        s_sx[kScreenWarps][kM];
    __shared__ float        s_hw_v[kScreenHalfWarps][kM][kNcLmHeadScreenPerCta];
    __shared__ uint32_t     s_hw_i[kScreenHalfWarps][kM][kNcLmHeadScreenPerCta];

    const uint32_t k8      = K / 8u;
    const uint32_t c64     = K / 64u;
    const uint32_t wid     = threadIdx.x >> 5;
    const uint32_t lane    = nc_lane();
    const uint32_t hw      = threadIdx.x >> 4;
    const uint32_t g       = threadIdx.x & 15u;
    const uint32_t hw_mask = ((lane & 16u) == 0u) ? 0x0000FFFFu : 0xFFFF0000u;

    if (g == 0u) {
#pragma unroll
        for (uint32_t m = 0u; m < kM; ++m) {
#pragma unroll
            for (uint32_t k = 0u; k < kNcLmHeadScreenPerCta; ++k) {
                s_hw_v[hw][m][k] = nc_neg_inf();
                s_hw_i[hw][m][k] = kNone;
            }
        }
    }

    // Stage x[0..kM-1] into swizzled bank-conflict-free SMEM (when kLdsAll) and compute sum_x[m] once per CTA.
    float sx_loc[kM];
#pragma unroll
    for (uint32_t m = 0u; m < kM; ++m) sx_loc[m] = 0.0f;
    for (uint32_t u = threadIdx.x; u < k8; u += kScreenThreads) {
#pragma unroll
        for (uint32_t m = 0u; m < kM; ++m) {
            const uint4 xv = x4[uint64_t(m) * k8 + u];
            if constexpr (kLdsAll) s_x[uint64_t(m) * k8 + (u ^ ((u >> 3) & 7u))] = xv;
            float xf[8];
            nc_bf16x8(xv, xf);
            float s = sx_loc[m];
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) s = __fadd_rn(s, xf[j]);
            sx_loc[m] = s;
        }
    }
#pragma unroll
    for (uint32_t m = 0u; m < kM; ++m) {
        float s = sx_loc[m];
#pragma unroll
        for (uint32_t msk = 16u; msk >= 1u; msk >>= 1u) s = __fadd_rn(s, nc_xor_f(s, msk));
        if (lane == 0u) s_sx[wid][m] = s;
    }
    __syncthreads();

    float sum_x[kM];
#pragma unroll
    for (uint32_t m = 0u; m < kM; ++m) {
        float s = s_sx[0][m];
#pragma unroll
        for (uint32_t w = 1u; w < kScreenWarps; ++w) s = __fadd_rn(s, s_sx[w][m]);
        sum_x[m] = s;
    }

    const uint32_t stride = gridDim.x * kScreenHalfWarps;
    if constexpr (kM == 1u) {
        // M = 1 hot path (single MTP draft): 2 rows per half-warp, sharing x loads and doubling __ldcs MLP.
        for (uint32_t row0 = blockIdx.x * kScreenHalfWarps + hw; row0 < V_loc; row0 += 2u * stride) {
            const uint32_t row1 = row0 + stride;
            const bool     has1 = row1 < V_loc;
            const uint4*   wp0  = q_int2_u4 + uint64_t(row0) * c64;
            const uint4*   wp1  = has1 ? (q_int2_u4 + uint64_t(row1) * c64) : wp0;
            float          dot0 = 0.0f;
            float          dot1 = 0.0f;
            if (g < c64) {
                uint4 cur0 = __ldcs(wp0 + g);
                uint4 cur1 = has1 ? __ldcs(wp1 + g) : make_uint4(0u, 0u, 0u, 0u);
                for (uint32_t c = g; c < c64; c += 16u) {
                    const bool  more = (c + 16u) < c64;
                    const uint4 nxt0 = more ? __ldcs(wp0 + c + 16u) : cur0;
                    const uint4 nxt1 = (more && has1) ? __ldcs(wp1 + c + 16u) : cur1;
#pragma unroll
                    for (uint32_t wi = 0u; wi < 4u; ++wi) {
                        const uint32_t w0 = (wi == 0u) ? cur0.x : ((wi == 1u) ? cur0.y : ((wi == 2u) ? cur0.z : cur0.w));
                        const uint32_t w1 = (wi == 0u) ? cur1.x : ((wi == 1u) ? cur1.y : ((wi == 2u) ? cur1.z : cur1.w));
                        {
                            const uint32_t u = 8u * c + 2u * wi;
                            uint4          xv;
                            if constexpr (kLdsAll) {
                                xv = s_x[u ^ ((u >> 3) & 7u)];
                            } else {
                                xv = __ldg(x4 + u);
                            }
                            float xf[8], wf[8];
                            nc_bf16x8(xv, xf);
                            nc_int2_unpack8<false>(w0, wf);
#pragma unroll
                            for (uint32_t j = 0u; j < 8u; ++j) dot0 = __fmaf_rn(wf[j], xf[j], dot0);
                            if (has1) {
                                nc_int2_unpack8<false>(w1, wf);
#pragma unroll
                                for (uint32_t j = 0u; j < 8u; ++j) dot1 = __fmaf_rn(wf[j], xf[j], dot1);
                            }
                        }
                        {
                            const uint32_t u = 8u * c + 2u * wi + 1u;
                            uint4          xv;
                            if constexpr (kLdsAll) {
                                xv = s_x[u ^ ((u >> 3) & 7u)];
                            } else {
                                xv = __ldg(x4 + u);
                            }
                            float xf[8], wf[8];
                            nc_bf16x8(xv, xf);
                            nc_int2_unpack8<true>(w0, wf);
#pragma unroll
                            for (uint32_t j = 0u; j < 8u; ++j) dot0 = __fmaf_rn(wf[j], xf[j], dot0);
                            if (has1) {
                                nc_int2_unpack8<true>(w1, wf);
#pragma unroll
                                for (uint32_t j = 0u; j < 8u; ++j) dot1 = __fmaf_rn(wf[j], xf[j], dot1);
                            }
                        }
                    }
                    cur0 = nxt0;
                    cur1 = nxt1;
                }
            }
#pragma unroll
            for (uint32_t msk = 8u; msk >= 1u; msk >>= 1u) {
                dot0 = __fadd_rn(dot0, __shfl_xor_sync(hw_mask, dot0, static_cast<int>(msk)));
                dot1 = __fadd_rn(dot1, __shfl_xor_sync(hw_mask, dot1, static_cast<int>(msk)));
            }
            if (g == 0u) {
                const bool  sx_ok = isfinite(sum_x[0]);
                const float s0    = __ldcs(scale_int2 + row0);
                const float sc0   = (s0 == 0.0f && sx_ok)
                                        ? 0.0f
                                        : __fmul_rn(s0, __fmaf_rn(8.0f, dot0, __fmul_rn(-11.0f, sum_x[0])));
                nc_screen_top4_insert(sc0, row0, s_hw_v[hw][0], s_hw_i[hw][0]);
                if (has1) {
                    const float s1  = __ldcs(scale_int2 + row1);
                    const float sc1 = (s1 == 0.0f && sx_ok)
                                          ? 0.0f
                                          : __fmul_rn(s1, __fmaf_rn(8.0f, dot1, __fmul_rn(-11.0f, sum_x[0])));
                    nc_screen_top4_insert(sc1, row1, s_hw_v[hw][0], s_hw_i[hw][0]);
                }
            }
        }
    } else {
        // M = 2..4 batched MTP draft: unpack 2-bit weights once per 8-elem chunk and reuse across all kM rows.
        for (uint32_t row = blockIdx.x * kScreenHalfWarps + hw; row < V_loc; row += stride) {
            const uint4* wp = q_int2_u4 + uint64_t(row) * c64;
            float        dot[kM];
#pragma unroll
            for (uint32_t m = 0u; m < kM; ++m) dot[m] = 0.0f;
            if (g < c64) {
                uint4 cur = __ldcs(wp + g);
                for (uint32_t c = g; c < c64; c += 16u) {
                    const bool  more = (c + 16u) < c64;
                    const uint4 nxt  = more ? __ldcs(wp + c + 16u) : cur;
#pragma unroll
                    for (uint32_t wi = 0u; wi < 4u; ++wi) {
                        const uint32_t word = (wi == 0u) ? cur.x : ((wi == 1u) ? cur.y : ((wi == 2u) ? cur.z : cur.w));
                        {
                            const uint32_t u = 8u * c + 2u * wi;
                            float          wf[8];
                            nc_int2_unpack8<false>(word, wf);
#pragma unroll
                            for (uint32_t m = 0u; m < kM; ++m) {
                                uint4 xv;
                                if constexpr (kLdsAll) {
                                    xv = s_x[uint64_t(m) * k8 + (u ^ ((u >> 3) & 7u))];
                                } else {
                                    xv = __ldg(x4 + uint64_t(m) * k8 + u);
                                }
                                float xf[8];
                                nc_bf16x8(xv, xf);
                                float d = dot[m];
#pragma unroll
                                for (uint32_t j = 0u; j < 8u; ++j) d = __fmaf_rn(wf[j], xf[j], d);
                                dot[m] = d;
                            }
                        }
                        {
                            const uint32_t u = 8u * c + 2u * wi + 1u;
                            float          wf[8];
                            nc_int2_unpack8<true>(word, wf);
#pragma unroll
                            for (uint32_t m = 0u; m < kM; ++m) {
                                uint4 xv;
                                if constexpr (kLdsAll) {
                                    xv = s_x[uint64_t(m) * k8 + (u ^ ((u >> 3) & 7u))];
                                } else {
                                    xv = __ldg(x4 + uint64_t(m) * k8 + u);
                                }
                                float xf[8];
                                nc_bf16x8(xv, xf);
                                float d = dot[m];
#pragma unroll
                                for (uint32_t j = 0u; j < 8u; ++j) d = __fmaf_rn(wf[j], xf[j], d);
                                dot[m] = d;
                            }
                        }
                    }
                    cur = nxt;
                }
            }
#pragma unroll
            for (uint32_t m = 0u; m < kM; ++m) {
                float d = dot[m];
#pragma unroll
                for (uint32_t msk = 8u; msk >= 1u; msk >>= 1u) {
                    d = __fadd_rn(d, __shfl_xor_sync(hw_mask, d, static_cast<int>(msk)));
                }
                dot[m] = d;
            }
            if (g == 0u) {
                const float sc = __ldcs(scale_int2 + row);
#pragma unroll
                for (uint32_t m = 0u; m < kM; ++m) {
                    const float val = (sc == 0.0f && isfinite(sum_x[m]))
                                          ? 0.0f
                                          : __fmul_rn(sc, __fmaf_rn(8.0f, dot[m], __fmul_rn(-11.0f, sum_x[m])));
                    nc_screen_top4_insert(val, row, s_hw_v[hw][m], s_hw_i[hw][m]);
                }
            }
        }
    }

    __syncthreads();

    // CTA-level Top-4 merge: warp `m` (m < kM) reduces all 16 * 4 = 64 half-warp candidates to top-4.
    if (wid < kM) {
        const uint32_t m  = wid;
        const uint32_t h  = lane >> 1;
        const uint32_t e0 = (lane & 1u) * 2u;
        float          v0 = s_hw_v[h][m][e0];
        uint32_t       i0 = s_hw_i[h][m][e0];
        float          v1 = s_hw_v[h][m][e0 + 1u];
        uint32_t       i1 = s_hw_i[h][m][e0 + 1u];
#pragma unroll
        for (uint32_t k = 0u; k < kNcLmHeadScreenPerCta; ++k) {
            float    bv = v0;
            uint32_t bi = i0;
            if (nc_am_better(v1, i1, bv, bi)) {
                bv = v1;
                bi = i1;
            }
#pragma unroll
            for (uint32_t msk = 16u; msk >= 1u; msk >>= 1u) {
                const float    ov = nc_xor_f(bv, msk);
                const uint32_t oi = nc_xor_u(bi, msk);
                if (nc_am_better(ov, oi, bv, bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0u) {
                cand_out[uint64_t(m) * num_cand + uint64_t(blockIdx.x) * kNcLmHeadScreenPerCta + k] =
                    (bi == kNone) ? -1 : static_cast<int32_t>(bi);
            }
            if (i0 == bi) {
                v0 = nc_neg_inf();
                i0 = kNone;
            }
            if (i1 == bi) {
                v1 = nc_neg_inf();
                i1 = kNone;
            }
        }
    }
}

template <bool kLdsAll>
__launch_bounds__(kScreenThreads)
__global__ void nc_lmhead_rescore_int4_kernel(const uint4* __restrict__ x4, const uint4* __restrict__ q_int4_u4,
                                              const uint32_t* __restrict__ meta_int4,
                                              const int32_t* __restrict__ cand_in, int32_t* __restrict__ out_ids,
                                              float* __restrict__ out_vals, uint32_t V_loc, uint32_t K,
                                              uint32_t num_cand) {
    extern __shared__ uint4 s_x[];
    (void)s_x;
    __shared__ float        s_v[kWarp];
    __shared__ uint32_t     s_i[kWarp];

    const uint32_t m      = blockIdx.x;
    const uint32_t k8     = K / 8u;
    const uint32_t n_grp  = K / kNcInt4GroupSize;
    const uint4*   x_row4 = x4 + uint64_t(m) * k8;
    if constexpr (kLdsAll) {
        for (uint32_t u = threadIdx.x; u < k8; u += kScreenThreads) {
            s_x[u ^ ((u >> 3) & 7u)] = x_row4[u];
        }
        __syncthreads();
    }

    const uint32_t wid      = threadIdx.x >> 5;
    const uint32_t lane     = nc_lane();
    const uint32_t L        = nc_gemv_lpr(K);
    const uint32_t q_grp    = lane / L;
    const uint32_t g        = lane - q_grp * L;
    const uint32_t gpw      = kWarp / L;
    const uint32_t ngrp     = kScreenWarps * gpw;
    const uint32_t grp_id   = wid * gpw + q_grp;
    const uint32_t grp_mask = (L == kWarp) ? kFullMask : (((1u << L) - 1u) << (q_grp * L));
    const int32_t* cands    = cand_in + uint64_t(m) * num_cand;

    float    best_v = nc_neg_inf();
    uint32_t best_i = kNone;

    for (uint32_t ci = grp_id; ci < num_cand; ci += ngrp) {
        const int32_t row_i = cands[ci];
        if (row_i < 0 || static_cast<uint32_t>(row_i) >= V_loc) continue;
        const uint32_t  row = static_cast<uint32_t>(row_i);
        const uint4*    wp  = q_int4_u4 + uint64_t(row) * n_grp;
        const uint32_t* mp  = meta_int4 + uint64_t(row) * n_grp;
        float           acc = 0.0f;
        for (uint32_t c = g; c < n_grp; c += L) {
            const uint4    cur_q = wp[c];
            const uint32_t cur_m = mp[c];
            float          sum_x = 0.0f;
            float          dot_q = 0.0f;
#pragma unroll
            for (uint32_t q = 0u; q < 4u; ++q) {
                const uint32_t u = 4u * c + q;
                uint4          xv;
                if constexpr (kLdsAll) {
                    xv = s_x[u ^ ((u >> 3) & 7u)];
                } else {
                    xv = __ldg(x_row4 + u);
                }
                float xf[8];
                nc_bf16x8(xv, xf);
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) sum_x = __fadd_rn(sum_x, xf[j]);
                const uint32_t wq = (q == 0u) ? cur_q.x : ((q == 1u) ? cur_q.y : ((q == 2u) ? cur_q.z : cur_q.w));
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    dot_q = __fmaf_rn(nc_u4_to_f32((wq >> (4u * j)) & 0xFu), xf[j], dot_q);
                }
            }
            const float scale_f32 = __uint_as_float((cur_m & 0xFFFFu) << 16);
            const float zp_f32    = nc_u4_to_f32((cur_m >> 16) & 0xFu);
            const float grp       = __fmaf_rn(-zp_f32, sum_x, dot_q);
            acc                   = __fmaf_rn(grp, scale_f32, acc);
        }
        for (uint32_t msk = L >> 1; msk >= 1u; msk >>= 1u) {
            acc = __fadd_rn(acc, __shfl_xor_sync(grp_mask, acc, static_cast<int>(msk)));
        }
        if (g == 0u) nc_am_take(acc, row, best_v, best_i);
    }

    if (g == 0u) {
        s_v[grp_id] = best_v;
        s_i[grp_id] = best_i;
    }
    __syncthreads();

    if (wid == 0u) {
        float    bv = (lane < ngrp) ? s_v[lane] : nc_neg_inf();
        uint32_t bi = (lane < ngrp) ? s_i[lane] : kNone;
#pragma unroll
        for (uint32_t msk = 16u; msk >= 1u; msk >>= 1u) {
            const float    ov = nc_xor_f(bv, msk);
            const uint32_t oi = nc_xor_u(bi, msk);
            if (nc_am_better(ov, oi, bv, bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0u) {
            out_ids[m]  = (bi == kNone) ? 0 : static_cast<int32_t>(bi);
            out_vals[m] = bv;
        }
    }
}

// =====================================================================================================================
// 4c. CUDA-Graph-Safe Speculative Prefix Early-Rejection `lm_head` Seed Verifier (0-bit exact vs launch_nc_gemv)
// =====================================================================================================================
template <uint32_t kFmt, bool kLdsAll>
__device__ __forceinline__ float nc_seed_exact_row_dot(const uint4* __restrict__ x_row4,
                                                       const uint4* __restrict__ s_x_row4,
                                                       const void* __restrict__ w_raw,
                                                       const void* __restrict__ scale_raw,
                                                       uint32_t row, uint32_t K, uint32_t L,
                                                       uint32_t g, uint32_t grp_mask) {
    (void)x_row4;
    (void)s_x_row4;
    (void)scale_raw;
    float acc = 0.0f;
    if constexpr (kFmt == kGvFmtInt4) {
        const uint32_t  n_grp = K / kNcInt4GroupSize;
        const uint4*    wp    = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(w_raw) + uint64_t(row) * (K / 2u));
        const uint32_t* mp    = static_cast<const uint32_t*>(scale_raw) + uint64_t(row) * n_grp;
        for (uint32_t c = g; c < n_grp; c += L) {
            const uint4    cur_q = wp[c];
            const uint32_t cur_m = mp[c];
            float          sum_x = 0.0f;
            float          dot_q = 0.0f;
#pragma unroll
            for (uint32_t q = 0u; q < 4u; ++q) {
                const uint32_t u = 4u * c + q;
                uint4          xv;
                if constexpr (kLdsAll) {
                    xv = s_x_row4[u ^ ((u >> 3) & 7u)];
                } else {
                    xv = __ldg(x_row4 + u);
                }
                float xf[8];
                nc_bf16x8(xv, xf);
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) sum_x = __fadd_rn(sum_x, xf[j]);
                const uint32_t wq = (q == 0u) ? cur_q.x : ((q == 1u) ? cur_q.y : ((q == 2u) ? cur_q.z : cur_q.w));
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    dot_q = __fmaf_rn(nc_u4_to_f32((wq >> (4u * j)) & 0xFu), xf[j], dot_q);
                }
            }
            const float scale_f32 = __uint_as_float((cur_m & 0xFFFFu) << 16);
            const float zp_f32    = nc_u4_to_f32((cur_m >> 16) & 0xFu);
            const float grp       = __fmaf_rn(-zp_f32, sum_x, dot_q);
            acc                   = __fmaf_rn(grp, scale_f32, acc);
        }
        for (uint32_t msk = L >> 1; msk >= 1u; msk >>= 1u) {
            acc = __fadd_rn(acc, __shfl_xor_sync(grp_mask, acc, static_cast<int>(msk)));
        }
        return acc;
    } else if constexpr (kFmt == kGvFmtFp8) {
        const uint32_t n_c16 = K / 16u;
        const uint8_t* w_row = static_cast<const uint8_t*>(w_raw) + uint64_t(row) * K;
        for (uint32_t c16 = g; c16 < n_c16; c16 += L) {
            const uint4 u = *reinterpret_cast<const uint4*>(w_row + 16u * c16);
            float       wf[16];
            nc_fp8x4(u.x, wf[0], wf[1], wf[2], wf[3]);
            nc_fp8x4(u.y, wf[4], wf[5], wf[6], wf[7]);
            nc_fp8x4(u.z, wf[8], wf[9], wf[10], wf[11]);
            nc_fp8x4(u.w, wf[12], wf[13], wf[14], wf[15]);
            const uint32_t u0 = 2u * c16;
            const uint32_t u1 = 2u * c16 + 1u;
            uint4          xv0, xv1;
            if constexpr (kLdsAll) {
                xv0 = s_x_row4[u0 ^ ((u0 >> 3) & 7u)];
                xv1 = s_x_row4[u1 ^ ((u1 >> 3) & 7u)];
            } else {
                xv0 = __ldg(x_row4 + u0);
                xv1 = __ldg(x_row4 + u1);
            }
            float xa[8], xb[8];
            nc_bf16x8(xv0, xa);
            nc_bf16x8(xv1, xb);
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) acc = __fmaf_rn(wf[j], xa[j], acc);
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) acc = __fmaf_rn(wf[8u + j], xb[j], acc);
        }
        for (uint32_t msk = L >> 1; msk >= 1u; msk >>= 1u) {
            acc = __fadd_rn(acc, __shfl_xor_sync(grp_mask, acc, static_cast<int>(msk)));
        }
        return __fmul_rn(acc, static_cast<const float*>(scale_raw)[row]);
    } else {
        const uint32_t  n_c16 = K / 16u;
        const uint16_t* w_row = static_cast<const uint16_t*>(w_raw) + uint64_t(row) * K;
        for (uint32_t c16 = g; c16 < n_c16; c16 += L) {
            const uint4* p = reinterpret_cast<const uint4*>(w_row + 16u * c16);
            float        wa[8], wb[8];
            nc_bf16x8(p[0], wa);
            nc_bf16x8(p[1], wb);
            const uint32_t u0 = 2u * c16;
            const uint32_t u1 = 2u * c16 + 1u;
            uint4          xv0, xv1;
            if constexpr (kLdsAll) {
                xv0 = s_x_row4[u0 ^ ((u0 >> 3) & 7u)];
                xv1 = s_x_row4[u1 ^ ((u1 >> 3) & 7u)];
            } else {
                xv0 = __ldg(x_row4 + u0);
                xv1 = __ldg(x_row4 + u1);
            }
            float xa[8], xb[8];
            nc_bf16x8(xv0, xa);
            nc_bf16x8(xv1, xb);
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) acc = __fmaf_rn(wa[j], xa[j], acc);
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) acc = __fmaf_rn(wb[j], xb[j], acc);
        }
        for (uint32_t msk = L >> 1; msk >= 1u; msk >>= 1u) {
            acc = __fadd_rn(acc, __shfl_xor_sync(grp_mask, acc, static_cast<int>(msk)));
        }
        return acc;
    }
}

template <uint32_t kFmt, bool kLdsAll>
__launch_bounds__(kScreenThreads, 1)
__global__ void nc_lmhead_early_reject_seed_kernel(const uint4* __restrict__ x4, const void* __restrict__ w_raw,
                                                   const void* __restrict__ scale_raw,
                                                   const int32_t* __restrict__ draft_ids,
                                                   const int32_t* __restrict__ seed_ids, uint32_t num_seeds,
                                                   uint32_t* __restrict__ d_active_rows, uint32_t R, uint32_t V_loc,
                                                   uint32_t K) {
    extern __shared__ uint4 s_x[];
    (void)s_x;
    __shared__ float    s_dm_val;
    __shared__ uint32_t s_rejected;

    const uint32_t k_drafts = R - 1u;
    const uint32_t k8       = K / 8u;
    if constexpr (kLdsAll) {
        const uint32_t tot_u4 = k_drafts * k8;
        for (uint32_t idx = threadIdx.x; idx < tot_u4; idx += kScreenThreads) {
            const uint32_t m = idx / k8;
            const uint32_t u = idx - m * k8;
            s_x[uint64_t(m) * k8 + (u ^ ((u >> 3) & 7u))] = x4[uint64_t(m) * k8 + u];
        }
        __syncthreads();
    }

    const uint32_t wid       = threadIdx.x >> 5;
    const uint32_t lane      = nc_lane();
    const uint32_t L         = nc_gemv_lpr(K);
    const uint32_t q_grp     = lane / L;
    const uint32_t g         = lane - q_grp * L;
    const uint32_t gpw       = kWarp / L;
    const uint32_t ngrp      = kScreenWarps * gpw;
    const uint32_t grp_id    = wid * gpw + q_grp;
    const uint32_t grp_mask  = (L == kWarp) ? kFullMask : (((1u << L) - 1u) << (q_grp * L));
    const uint32_t tot_cands = num_seeds + 1u;  // idx == 0 tests token 0 (NaN / all-neg-inf fallback tie-breaker)

    for (uint32_t m = 0u; m < k_drafts; ++m) {
        const int32_t dm_i = draft_ids[m];
        if (dm_i < 0 || static_cast<uint32_t>(dm_i) >= V_loc) {
            if (threadIdx.x == 0u) *d_active_rows = m + 1u;
            return;
        }
        const uint32_t u_dm     = static_cast<uint32_t>(dm_i);
        const uint4*   x_row4   = x4 + uint64_t(m) * k8;
        const uint4*   s_x_row4 = kLdsAll ? (s_x + uint64_t(m) * k8) : nullptr;

        if (grp_id == 0u) {
            const float raw_dm =
                nc_seed_exact_row_dot<kFmt, kLdsAll>(x_row4, s_x_row4, w_raw, scale_raw, u_dm, K, L, g, grp_mask);
            if (g == 0u) {
                s_dm_val   = (raw_dm != raw_dm) ? nc_neg_inf() : raw_dm;
                s_rejected = 0u;
            }
        }
        __syncthreads();

        const float c_dm = s_dm_val;
        for (uint32_t idx = grp_id; idx < tot_cands; idx += ngrp) {
            const int32_t sid_i = (idx == 0u) ? 0 : seed_ids[idx - 1u];
            if (sid_i < 0 || static_cast<uint32_t>(sid_i) >= V_loc) continue;
            const uint32_t u_c = static_cast<uint32_t>(sid_i);
            if (u_c == u_dm) continue;
            const float raw_c =
                nc_seed_exact_row_dot<kFmt, kLdsAll>(x_row4, s_x_row4, w_raw, scale_raw, u_c, K, L, g, grp_mask);
            if (g == 0u) {
                const float c_val = (raw_c != raw_c) ? nc_neg_inf() : raw_c;
                if (nc_am_better(c_val, u_c, c_dm, u_dm)) {
                    atomicOr(&s_rejected, 1u);
                }
            }
        }
        __syncthreads();

        if (s_rejected != 0u) {
            if (threadIdx.x == 0u) *d_active_rows = m + 1u;
            return;
        }
    }

    if (threadIdx.x == 0u) *d_active_rows = R;
}

// =====================================================================================================================
// 5. Device-side MTP draft chaining (no barriers, no SMEM, zero local arrays -> STACK:0 LOCAL:0)
// =====================================================================================================================
constexpr uint32_t kMtpThreads = 256u;
constexpr uint32_t kMtpPackThr = 64u;
constexpr uint32_t kMtpMaxRows = 65536u;

static_assert(kMtpPackThr >= kNcMtpChainMaxSeqs, "pack kernel: one thread per sequence");

template <bool kVec>
__device__ __forceinline__ void mtp_copy_row(const uint16_t* __restrict__ src, uint16_t* __restrict__ dst,
                                             uint32_t dim) {
    if constexpr (kVec) {
        const uint32_t n = dim >> 3;
        uint4*         d = reinterpret_cast<uint4*>(dst);
        if (src != nullptr) {
            const uint4* s = reinterpret_cast<const uint4*>(src);
            for (uint32_t k = threadIdx.x; k < n; k += kMtpThreads) d[k] = s[k];
        } else {
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);
            for (uint32_t k = threadIdx.x; k < n; k += kMtpThreads) d[k] = z;
        }
    } else {
        if (src != nullptr) {
            for (uint32_t k = threadIdx.x; k < dim; k += kMtpThreads) dst[k] = src[k];
        } else {
            for (uint32_t k = threadIdx.x; k < dim; k += kMtpThreads) dst[k] = uint16_t(0u);
        }
    }
}

template <bool kVec>
__launch_bounds__(kMtpThreads)
__global__ void nc_mtp_gather_h(const uint16_t* __restrict__ hn, uint32_t hn_rows,
                                const uint16_t* __restrict__ hnext, uint32_t hnext_rows,
                                const int32_t* __restrict__ code,
                                uint16_t* __restrict__ dst, uint32_t rows, uint32_t dim) {
    const uint32_t t = blockIdx.x;
    if (t >= rows) return;
    const int32_t   c   = code[t];
    const uint16_t* src = nullptr;
    if (c >= 0) {
        if (static_cast<uint32_t>(c) < hn_rows) src = hn + uint64_t(static_cast<uint32_t>(c)) * dim;
    } else {
        const uint32_t r = static_cast<uint32_t>(-(c + 1));  // c = -r - 1 (no overflow for INT32_MIN)
        if (r < hnext_rows) src = hnext + uint64_t(r) * dim;
    }
    mtp_copy_row<kVec>(src, dst + uint64_t(t) * dim, dim);
}

__launch_bounds__(kMtpPackThr)
__global__ void nc_mtp_argmax_pack(const int32_t* __restrict__ ids,
                                   const float* __restrict__ vals, uint32_t S,
                                   uint32_t rank, uint32_t n_ranks, uint32_t vocab_begin,
                                   float2* __restrict__ xchg) {
    const uint32_t i = threadIdx.x;
    if (i >= S) return;
    const float2 mine = make_float2(vals[i], static_cast<float>(static_cast<int32_t>(vocab_begin) + ids[i]));
    const float2 zero = make_float2(0.0f, 0.0f);
    for (uint32_t r = 0u; r < n_ranks; ++r) xchg[uint64_t(r) * S + i] = (r == rank) ? mine : zero;
}

struct NcMtpChainDev {
    const int32_t*  am_ids;        // single-rank mode (xchg == nullptr)
    const float*    xchg;          // merge mode: [n_ranks][S][2]
    int32_t*        out_drafts;    // [chain_depth * S]
    int32_t*        tok_ids_next;  // [S]                     (advance only)
    const int32_t*  tok_pos;       // [prev_rows]             (advance, depth 0)
    int32_t*        tok_pos_next;  // [S]                     (advance)
    const int32_t*  cu;            // [S + 1] or nullptr      (advance, depth 0)
    const uint16_t* hnext;         // [prev_rows, dim]        (advance)
    uint16_t*       hin;           // [S, dim]                (advance)
    uint32_t        vocab_begin;
    uint32_t        n_ranks;
    uint32_t        S;
    uint32_t        dim;
    uint32_t        prev_rows;
    uint32_t        depth;
    uint32_t        advance;       // depth + 1 < chain_depth
};

__device__ __forceinline__ int32_t mtp_draft_id(const NcMtpChainDev& p, uint32_t i) {
    if (p.xchg != nullptr) {
        float best = p.xchg[uint64_t(i) * 2u];
        float bid  = p.xchg[uint64_t(i) * 2u + 1u];
        for (uint32_t r = 1u; r < p.n_ranks; ++r) {
            const uint64_t o = (uint64_t(r) * p.S + i) * 2u;
            const float    v = p.xchg[o];
            if (v > best) {
                best = v;
                bid  = p.xchg[o + 1u];
            }
        }
        return static_cast<int32_t>(bid);
    }
    return static_cast<int32_t>(p.vocab_begin) + p.am_ids[i];
}

template <bool kVec>
__launch_bounds__(kMtpThreads)
__global__ void nc_mtp_chain_advance(NcMtpChainDev p) {
    const uint32_t i = blockIdx.x;
    if (threadIdx.x == 0u) {
        const int32_t gid                         = mtp_draft_id(p, i);
        p.out_drafts[uint64_t(p.depth) * p.S + i] = gid;
        if (p.advance != 0u) p.tok_ids_next[i] = gid;
    }
    if (p.advance == 0u) return;
    uint32_t last = i;
    if (p.depth == 0u && p.cu != nullptr) {
        const int32_t e = p.cu[i + 1u];
        last            = (e >= 1) ? static_cast<uint32_t>(e - 1) : kNone;
    }
    const bool in_range = last < p.prev_rows;
    if (threadIdx.x == 0u) {
        int32_t pos = 0;
        if (p.depth == 0u) {
            pos = in_range ? (p.tok_pos[last] + 1) : 0;
        } else {
            pos = p.tok_pos_next[i] + 1;  // in place: this block is the only reader / writer of entry i
        }
        p.tok_pos_next[i] = pos;
    }
    mtp_copy_row<kVec>(in_range ? (p.hnext + uint64_t(last) * p.dim) : nullptr, p.hin + uint64_t(i) * p.dim, p.dim);
}

// =====================================================================================================================
// Host helpers & GEMV dispatch
// =====================================================================================================================
Status nc_cuda(cudaError_t err, const char* op) {
    if (err == cudaSuccess) return Status::Ok();
    return Status::Err(err == cudaErrorMemoryAllocation ? ErrorCode::OutOfMemory : ErrorCode::BackendError,
                       std::string(op) + " failed: " + cudaGetErrorString(err));
}

Status nc_bad(const char* fn, const char* msg) {
    return Status::Err(ErrorCode::InvalidArgument, std::string(fn) + ": " + msg);
}

bool nc_aligned(const BufferView& v, uint64_t a) noexcept { return (v.dev_addr & (a - 1u)) == 0u; }
bool nc_holds(const BufferView& v, uint64_t bytes) noexcept { return v.valid() && v.size >= bytes; }
cudaStream_t nc_stream(CudaStream& stream) noexcept { return static_cast<cudaStream_t>(stream.raw_stream()); }

bool nc_overlap(const BufferView& a, uint64_t na, const BufferView& b, uint64_t nb) noexcept {
    if (!a.valid() || !b.valid() || na == 0u || nb == 0u) return false;
    const uint64_t pa = a.dev_addr;
    const uint64_t pb = b.dev_addr;
    return pa < pb + nb && pb < pa + na;
}

constexpr uint64_t kMaxGridX = 0x7FFFFFFFull;

std::atomic<int> g_nc_pdl_override{-1};

bool nc_pdl_device_ok() noexcept {
    int dev = 0, major = 0;
    return cudaGetDevice(&dev) == cudaSuccess &&
           cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && major >= 9;
}

// Launch with Programmatic Dependent Launch allowed. Only for kernels that call cudaGridDependencySynchronize()
// before their first global access. Captured as a programmatic edge inside CUDA Graphs.
template <class Fn>
cudaError_t nc_launch_pdl(Fn kernel, cudaStream_t st, uint32_t gx, size_t lds, const NcGemvDevParams& prm) {
    cudaLaunchAttribute attr{};
    attr.id                                         = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;

    cudaLaunchConfig_t cfg{};
    cfg.gridDim          = dim3(gx);
    cfg.blockDim         = dim3(kGvThreads);
    cfg.dynamicSmemBytes = lds;
    cfg.stream           = st;
    cfg.attrs            = &attr;
    cfg.numAttrs         = (nc_gemv_pdl_enabled() && nc_pdl_device_ok()) ? 1u : 0u;
    return cudaLaunchKernelEx(&cfg, kernel, prm);
}

template <uint32_t kM, uint32_t kRW, uint32_t kFmt>
Status nc_launch_gemv_t(cudaStream_t st, uint32_t gx, uint32_t max_k, const NcGemvDevParams& prm) {
    constexpr bool kLds = kM >= 4u;
    size_t         lds  = 0u;
    if constexpr (kLds) {
        const uint32_t tile_k = std::min<uint32_t>(max_k, kGvLdsElems / kM);
        if constexpr (kFmt == kGvFmtInt4) {
            const uint32_t kc8_pad = ((tile_k / 8u) + 7u) & ~7u;
            lds                    = size_t(kM) * size_t(kc8_pad) * 16u;
        } else {
            lds = size_t(kM) * size_t(tile_k) * 2u;
        }
    }
    return nc_cuda(nc_launch_pdl(nc_gemv_exact<kM, kRW, kLds, kFmt>, st, gx, lds, prm), "launch_nc_gemv");
}

template <uint32_t kM, uint32_t kFmt>
Status nc_launch_gemv_f(uint32_t rw, cudaStream_t st, uint32_t gx, uint32_t max_k, const NcGemvDevParams& prm) {
    if constexpr (kM <= 4u) {
        if (rw >= 4u) return nc_launch_gemv_t<kM, 4u, kFmt>(st, gx, max_k, prm);
    }
    if (rw >= 2u) return nc_launch_gemv_t<kM, 2u, kFmt>(st, gx, max_k, prm);
    return nc_launch_gemv_t<kM, 1u, kFmt>(st, gx, max_k, prm);
}

template <uint32_t kM>
Status nc_launch_gemv_m(uint32_t rw, uint32_t fmt, cudaStream_t st, uint32_t gx, uint32_t max_k,
                        const NcGemvDevParams& prm) {
    if (fmt == kGvFmtInt4) return nc_launch_gemv_f<kM, kGvFmtInt4>(rw, st, gx, max_k, prm);
    if (fmt == kGvFmtFp8) return nc_launch_gemv_f<kM, kGvFmtFp8>(rw, st, gx, max_k, prm);
    return nc_launch_gemv_f<kM, kGvFmtBf16>(rw, st, gx, max_k, prm);
}

std::atomic<int> g_nc_gemv_w4_override{-1};     // -1 = env / default (on), 0 = legacy, 1 = W4
std::atomic<int> g_nc_gemv_w4_rw_override{-1};  // -1 = env, 0 = heuristic, 1 | 2 | 4 | 8 = that kRW

bool nc_gemv_w4_env() noexcept {
    static const bool on = []() {
        const char* e = std::getenv("STATOR_NO_NC_GEMV_W4");
        return !(e != nullptr && std::string_view(e) == "1");
    }();
    return on;
}

uint32_t nc_gemv_w4_rw_env() noexcept {
    static const uint32_t rw = []() -> uint32_t {
        const char* e = std::getenv("STATOR_NC_GEMV_W4_RW");
        if (e == nullptr) return 0u;
        const std::string_view v(e);
        return v == "1" ? 1u : (v == "2" ? 2u : (v == "4" ? 4u : (v == "8" ? 8u : 0u)));
    }();
    return rw;
}

uint32_t nc_gemv_w4_rw_cap(uint32_t kM, bool all_fp8) noexcept {
    if (kM == 1u) return all_fp8 ? 8u : 4u;
    return kM <= 4u ? 4u : 2u;
}

uint32_t nc_gemv_w4_rw_fit(uint32_t rw, uint32_t cap) noexcept {
    rw = std::min(rw, cap);
    return rw >= 8u ? 8u : (rw >= 4u ? 4u : (rw >= 2u ? 2u : 1u));
}

bool nc_gemv_w4_rw_has_override() noexcept {
    const int ov = g_nc_gemv_w4_rw_override.load(std::memory_order_relaxed);
    return ov > 0 || (ov < 0 && nc_gemv_w4_rw_env() != 0u);
}

template <uint32_t kM, uint32_t kRW, uint32_t kFmt>
Status nc_launch_gemv_w4_t(cudaStream_t st, uint32_t gx, uint32_t max_k, const NcGemvDevParams& prm) {
    constexpr bool kLds = kM >= 4u;
    size_t         lds  = 0u;
    if constexpr (kLds) {
        const uint32_t tile_k = std::min<uint32_t>(max_k, kGvLdsElems / kM);
        if constexpr (kFmt == kGvFmtInt4) {
            const uint32_t kc8_pad = ((tile_k / 8u) + 7u) & ~7u;
            lds                    = size_t(kM) * size_t(kc8_pad) * 16u;
        } else {
            lds = size_t(kM) * size_t(tile_k) * 2u;
        }
    }
    return nc_cuda(nc_launch_pdl(nc_gemv_exact_w4<kM, kRW, kLds, kFmt>, st, gx, lds, prm), "launch_nc_gemv(w4)");
}

template <uint32_t kM, uint32_t kFmt>
Status nc_launch_gemv_w4_f(uint32_t rw, cudaStream_t st, uint32_t gx, uint32_t max_k, const NcGemvDevParams& prm) {
    if constexpr (kM == 1u && kFmt == kGvFmtFp8) {
        if (rw == 8u) return nc_launch_gemv_w4_t<kM, 8u, kFmt>(st, gx, max_k, prm);
    }
    if constexpr (kM <= 4u) {
        if (rw >= 4u) return nc_launch_gemv_w4_t<kM, 4u, kFmt>(st, gx, max_k, prm);
    }
    if (rw >= 2u) return nc_launch_gemv_w4_t<kM, 2u, kFmt>(st, gx, max_k, prm);
    return nc_launch_gemv_w4_t<kM, 1u, kFmt>(st, gx, max_k, prm);
}

template <uint32_t kM>
Status nc_launch_gemv_w4_m(uint32_t rw, uint32_t fmt, cudaStream_t st, uint32_t gx, uint32_t max_k,
                           const NcGemvDevParams& prm) {
    if (fmt == kGvFmtInt4) return nc_launch_gemv_w4_f<kM, kGvFmtInt4>(rw, st, gx, max_k, prm);
    if (fmt == kGvFmtFp8) return nc_launch_gemv_w4_f<kM, kGvFmtFp8>(rw, st, gx, max_k, prm);
    return nc_launch_gemv_w4_f<kM, kGvFmtBf16>(rw, st, gx, max_k, prm);
}

std::atomic<int> g_nc_w9_sparse_ffn_override{-1};
std::atomic<int> g_nc_w9_group_gemv_override{-1};

bool nc_yes_env_flag(const char* name) noexcept {
    const char* e = std::getenv(name);
    return e != nullptr && e[0] != '\0' && std::string_view(e) != "0";
}

bool nc_no_env_flag(const char* name) noexcept {
    return !nc_yes_env_flag(name);
}

template <uint32_t kM, uint32_t kRW, uint32_t kFmt>
Status nc_launch_gemv_relu2_sparse_t(cudaStream_t st, uint32_t gx, uint32_t max_k, const NcGemvDevParams& prm) {
    const uint32_t tile_k = std::min<uint32_t>(max_k, kGvLdsElems / kM);
    size_t         lds    = 0u;
    if constexpr (kFmt == kGvFmtInt4) {
        const uint32_t kc8_pad = ((tile_k / 8u) + 7u) & ~7u;
        lds                    = size_t(kM) * size_t(kc8_pad) * 16u;
    } else {
        lds = size_t(kM) * size_t(tile_k) * 2u;
    }
    return nc_cuda(nc_launch_pdl(nc_gemv_exact_w4_relu2_sparse<kM, kRW, kFmt>, st, gx, lds, prm),
                   "launch_nc_gemv_relu2_sparse");
}

template <uint32_t kM, uint32_t kFmt>
Status nc_launch_gemv_relu2_sparse_f(uint32_t rw, cudaStream_t st, uint32_t gx, uint32_t max_k,
                                     const NcGemvDevParams& prm) {
    if constexpr (kM <= 4u) {
        if (rw >= 4u) return nc_launch_gemv_relu2_sparse_t<kM, 4u, kFmt>(st, gx, max_k, prm);
    }
    if (rw >= 2u) return nc_launch_gemv_relu2_sparse_t<kM, 2u, kFmt>(st, gx, max_k, prm);
    return nc_launch_gemv_relu2_sparse_t<kM, 1u, kFmt>(st, gx, max_k, prm);
}

template <uint32_t kM>
Status nc_launch_gemv_relu2_sparse_m(uint32_t rw, uint32_t fmt, cudaStream_t st, uint32_t gx, uint32_t max_k,
                                     const NcGemvDevParams& prm) {
    if (fmt == kGvFmtInt4) return nc_launch_gemv_relu2_sparse_f<kM, kGvFmtInt4>(rw, st, gx, max_k, prm);
    if (fmt == kGvFmtFp8) return nc_launch_gemv_relu2_sparse_f<kM, kGvFmtFp8>(rw, st, gx, max_k, prm);
    return nc_launch_gemv_relu2_sparse_f<kM, kGvFmtBf16>(rw, st, gx, max_k, prm);
}

template <uint32_t kM>
Status nc_launch_lmhead_screen_p1(cudaStream_t st, uint32_t num_ctas, bool p1_lds, size_t p1_smem,
                                  const uint4* x4, const uint4* q2_4, const float* sc2, int32_t* cands,
                                  uint32_t V_loc, uint32_t K, uint32_t num_cand) {
    if (p1_lds) {
        nc_lmhead_screen_2bit_kernel<kM, true><<<dim3(num_ctas), dim3(kScreenThreads), p1_smem, st>>>(
            x4, q2_4, sc2, cands, V_loc, K, num_cand);
    } else {
        nc_lmhead_screen_2bit_kernel<kM, false><<<dim3(num_ctas), dim3(kScreenThreads), 0u, st>>>(
            x4, q2_4, sc2, cands, V_loc, K, num_cand);
    }
    return nc_cuda(cudaGetLastError(), "launch_nc_lmhead_screen_int4_draft(pass1)");
}

} // namespace

// =====================================================================================================================
// Public GEMV knobs
// =====================================================================================================================
bool nc_gemv_w4_enabled() noexcept {
    const int ov = g_nc_gemv_w4_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    return nc_gemv_w4_env();
}

void nc_set_gemv_w4_override_for_test(int mode) noexcept {
    g_nc_gemv_w4_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

void nc_set_gemv_w4_rw_override_for_test(int rw) noexcept {
    g_nc_gemv_w4_rw_override.store(rw < 0 ? -1 : rw, std::memory_order_relaxed);
}

uint32_t nc_gemv_w4_rows_per_lane(uint32_t M, uint64_t total_rows, bool all_fp8) noexcept {
    const uint32_t kM   = M <= 1u ? 1u : (M <= 2u ? 2u : (M <= 4u ? 4u : (M <= 8u ? 8u : 16u)));
    const uint32_t cap  = nc_gemv_w4_rw_cap(kM, all_fp8);
    const int      ov   = g_nc_gemv_w4_rw_override.load(std::memory_order_relaxed);
    const uint32_t knob = ov >= 0 ? static_cast<uint32_t>(ov) : nc_gemv_w4_rw_env();
    if (knob != 0u) return nc_gemv_w4_rw_fit(knob, cap);
    uint32_t rw = total_rows >= 16384u ? 4u : (total_rows >= 2048u ? 2u : 1u);
    if (kM == 1u && all_fp8 && total_rows >= 65536u) rw = 8u;
    return nc_gemv_w4_rw_fit(rw, cap);
}

// =====================================================================================================================
// Public launchers — FP8, GEMV, Add, Argmax
// =====================================================================================================================
Status launch_nc_fp8_quantize_rows(CudaStream& stream, BufferView w_bf16, BufferView q_fp8, BufferView scale_f32,
                                   uint32_t rows, uint32_t cols) {
    constexpr const char* fn = "launch_nc_fp8_quantize_rows";
    if (rows == 0u || cols == 0u) return Status::Ok();
    if (cols % 16u != 0u) return nc_bad(fn, "cols must be a multiple of 16");
    if (rows > kMaxGridX) return nc_bad(fn, "rows too large");
    const uint64_t n = uint64_t(rows) * cols;
    if (!nc_holds(w_bf16, n * 2u) || !nc_holds(q_fp8, n) || !nc_holds(scale_f32, uint64_t(rows) * 4u)) {
        return nc_bad(fn, "views too small");
    }
    if (!nc_aligned(w_bf16, 16u) || !nc_aligned(q_fp8, 16u) || !nc_aligned(scale_f32, 4u)) {
        return nc_bad(fn, "alignment (w / q 16 B, scale 4 B) required");
    }
    nc_fp8_quantize_rows<<<dim3(rows), dim3(kQThreads), 0, nc_stream(stream)>>>(
        w_bf16.dev_ptr<const uint4>(), q_fp8.dev_ptr<uint4>(), scale_f32.dev_ptr<float>(), cols);
    return nc_cuda(cudaGetLastError(), fn);
}

Status launch_nc_fp8_dequant_bf16(CudaStream& stream, BufferView q_fp8, BufferView scale_f32, BufferView out_bf16,
                                  uint32_t rows, uint32_t cols) {
    constexpr const char* fn = "launch_nc_fp8_dequant_bf16";
    if (rows == 0u || cols == 0u) return Status::Ok();
    if (cols % 16u != 0u) return nc_bad(fn, "cols must be a multiple of 16");
    const uint64_t n = uint64_t(rows) * cols;
    if (!nc_holds(q_fp8, n) || !nc_holds(scale_f32, uint64_t(rows) * 4u) || !nc_holds(out_bf16, n * 2u)) {
        return nc_bad(fn, "views too small");
    }
    if (!nc_aligned(q_fp8, 16u) || !nc_aligned(out_bf16, 16u) || !nc_aligned(scale_f32, 4u)) {
        return nc_bad(fn, "alignment (q / out 16 B, scale 4 B) required");
    }
    const uint64_t chunks = n / 16u;
    const uint32_t gx     = static_cast<uint32_t>(std::min<uint64_t>((chunks + kQThreads - 1u) / kQThreads, 16384u));
    nc_fp8_dequant_bf16<<<dim3(gx), dim3(kQThreads), 0, nc_stream(stream)>>>(
        q_fp8.dev_ptr<const uint4>(), scale_f32.dev_ptr<const float>(), out_bf16.dev_ptr<uint4>(), chunks, cols / 16u);
    return nc_cuda(cudaGetLastError(), fn);
}

Status launch_nc_int4_quantize_g32(CudaStream& stream, BufferView w_bf16, BufferView q_int4, BufferView meta_u32,
                                   uint32_t rows, uint32_t cols) {
    constexpr const char* fn = "launch_nc_int4_quantize_g32";
    if (rows == 0u || cols == 0u) return Status::Ok();
    if (cols % kNcInt4GroupSize != 0u) return nc_bad(fn, "cols must be a multiple of 32");
    const uint64_t n      = uint64_t(rows) * cols;
    const uint64_t groups = n / kNcInt4GroupSize;
    if (!nc_holds(w_bf16, n * 2u) || !nc_holds(q_int4, n / 2u) || !nc_holds(meta_u32, groups * 4u)) {
        return nc_bad(fn, "views too small");
    }
    if (!nc_aligned(w_bf16, 16u) || !nc_aligned(q_int4, 16u) || !nc_aligned(meta_u32, 4u)) {
        return nc_bad(fn, "alignment (w / q 16 B, meta 4 B) required");
    }
    const uint32_t gx =
        static_cast<uint32_t>(std::min<uint64_t>((groups + kInt4QWarps - 1u) / kInt4QWarps, 16384u));
    nc_int4_quantize_g32<<<dim3(gx), dim3(kQThreads), 0, nc_stream(stream)>>>(
        w_bf16.dev_ptr<const uint16_t>(), q_int4.dev_ptr<uint4>(), meta_u32.dev_ptr<uint32_t>(), groups);
    return nc_cuda(cudaGetLastError(), fn);
}

Status launch_nc_int4_dequant_bf16(CudaStream& stream, BufferView q_int4, BufferView meta_u32, BufferView out_bf16,
                                   uint32_t rows, uint32_t cols) {
    constexpr const char* fn = "launch_nc_int4_dequant_bf16";
    if (rows == 0u || cols == 0u) return Status::Ok();
    if (cols % kNcInt4GroupSize != 0u) return nc_bad(fn, "cols must be a multiple of 32");
    const uint64_t n      = uint64_t(rows) * cols;
    const uint64_t groups = n / kNcInt4GroupSize;
    if (!nc_holds(q_int4, n / 2u) || !nc_holds(meta_u32, groups * 4u) || !nc_holds(out_bf16, n * 2u)) {
        return nc_bad(fn, "views too small");
    }
    if (!nc_aligned(q_int4, 16u) || !nc_aligned(out_bf16, 16u) || !nc_aligned(meta_u32, 4u)) {
        return nc_bad(fn, "alignment (q / out 16 B, meta 4 B) required");
    }
    const uint32_t gx = static_cast<uint32_t>(std::min<uint64_t>((groups + kQThreads - 1u) / kQThreads, 16384u));
    nc_int4_dequant_bf16<<<dim3(gx), dim3(kQThreads), 0, nc_stream(stream)>>>(
        q_int4.dev_ptr<const uint4>(), meta_u32.dev_ptr<const uint32_t>(), out_bf16.dev_ptr<uint4>(), groups);
    return nc_cuda(cudaGetLastError(), fn);
}

Status launch_nc_int4_dequant_fp8(CudaStream& stream, BufferView q_int4, BufferView meta_u32, BufferView out_fp8,
                                  BufferView out_scale_f32, uint32_t rows, uint32_t cols) {
    constexpr const char* fn = "launch_nc_int4_dequant_fp8";
    if (rows == 0u || cols == 0u) return Status::Ok();
    if (cols % kNcInt4GroupSize != 0u) return nc_bad(fn, "cols must be a multiple of 32");
    if (rows > kMaxGridX) return nc_bad(fn, "rows too large");
    const uint64_t n      = uint64_t(rows) * cols;
    const uint64_t groups = n / kNcInt4GroupSize;
    if (!nc_holds(q_int4, n / 2u) || !nc_holds(meta_u32, groups * 4u) || !nc_holds(out_fp8, n) ||
        !nc_holds(out_scale_f32, uint64_t(rows) * 4u)) {
        return nc_bad(fn, "views too small");
    }
    if (!nc_aligned(q_int4, 16u) || !nc_aligned(out_fp8, 16u) || !nc_aligned(meta_u32, 4u) ||
        !nc_aligned(out_scale_f32, 4u)) {
        return nc_bad(fn, "alignment (q / out_fp8 16 B, meta / out_scale 4 B) required");
    }
    nc_int4_dequant_fp8<<<dim3(rows), dim3(kInt4Fp8Threads), 0, nc_stream(stream)>>>(
        q_int4.dev_ptr<const uint4>(), meta_u32.dev_ptr<const uint32_t>(), out_fp8.dev_ptr<uint4>(),
        out_scale_f32.dev_ptr<float>(), cols / kNcInt4GroupSize);
    return nc_cuda(cudaGetLastError(), fn);
}

Status launch_nc_int2_quantize_rows(CudaStream& stream, BufferView w_bf16, BufferView q_int2_u8, BufferView scale_f32,
                                    uint32_t rows, uint32_t K) {
    constexpr const char* fn = "launch_nc_int2_quantize_rows";
    if (rows == 0u || K == 0u) return Status::Ok();
    if (K % 64u != 0u) return nc_bad(fn, "K must be a multiple of 64");
    if (rows > kMaxGridX) return nc_bad(fn, "rows too large");
    const uint64_t n = uint64_t(rows) * K;
    if (!nc_holds(w_bf16, n * 2u) || !nc_holds(q_int2_u8, n / 4u) || !nc_holds(scale_f32, uint64_t(rows) * 4u)) {
        return nc_bad(fn, "views too small");
    }
    if (!nc_aligned(w_bf16, 16u) || !nc_aligned(q_int2_u8, 16u) || !nc_aligned(scale_f32, 4u)) {
        return nc_bad(fn, "alignment (w / q_int2 16 B, scale 4 B) required");
    }
    nc_int2_quantize_rows<<<dim3(rows), dim3(kQThreads), 0, nc_stream(stream)>>>(
        w_bf16.dev_ptr<const uint4>(), q_int2_u8.dev_ptr<uint4>(), scale_f32.dev_ptr<float>(), K);
    return nc_cuda(cudaGetLastError(), fn);
}

uint64_t nc_lmhead_screen_workspace_bytes(uint32_t max_rows, uint32_t max_ctas) noexcept {
    if (max_rows == 0u || max_ctas == 0u) return 0u;
    const uint64_t raw =
        uint64_t(max_rows) * uint64_t(max_ctas) * uint64_t(kNcLmHeadScreenPerCta) * sizeof(int32_t);
    return (raw + 255u) & ~uint64_t(255u);
}

Status launch_nc_lmhead_screen_int4_draft(CudaStream& stream, BufferView x_bf16, BufferView q_int2_u8,
                                          BufferView scale_int2_f32, BufferView q_int4_u8, BufferView meta_int4_u32,
                                          BufferView workspace_u8, BufferView out_ids_i32, BufferView out_vals_f32,
                                          uint32_t rows, uint32_t V_loc, uint32_t K) {
    constexpr const char* fn = "launch_nc_lmhead_screen_int4_draft";
    if (rows == 0u) return Status::Ok();
    if (rows > 4u) return nc_bad(fn, "rows must be 1..4");
    if (V_loc == 0u) return nc_bad(fn, "V_loc must be > 0");
    if (K == 0u || K % 64u != 0u) return nc_bad(fn, "K must be a non-zero multiple of 64");

    const uint32_t num_ctas = std::min<uint32_t>(kNcLmHeadScreenMaxCtas, (V_loc + 255u) / 256u);
    const uint32_t num_cand = num_ctas * kNcLmHeadScreenPerCta;
    const uint64_t ws_need  = nc_lmhead_screen_workspace_bytes(rows, num_ctas);

    if (!nc_holds(x_bf16, uint64_t(rows) * K * 2u) || !nc_aligned(x_bf16, 16u)) {
        return nc_bad(fn, "x_bf16 too small / not 16 B aligned");
    }
    if (!nc_holds(q_int2_u8, uint64_t(V_loc) * (K / 4u)) || !nc_aligned(q_int2_u8, 16u)) {
        return nc_bad(fn, "q_int2_u8 too small / not 16 B aligned");
    }
    if (!nc_holds(scale_int2_f32, uint64_t(V_loc) * 4u) || !nc_aligned(scale_int2_f32, 4u)) {
        return nc_bad(fn, "scale_int2_f32 too small / not 4 B aligned");
    }
    if (!nc_holds(q_int4_u8, uint64_t(V_loc) * (K / 2u)) || !nc_aligned(q_int4_u8, 16u)) {
        return nc_bad(fn, "q_int4_u8 too small / not 16 B aligned");
    }
    if (!nc_holds(meta_int4_u32, uint64_t(V_loc) * (K / kNcInt4GroupSize) * 4u) || !nc_aligned(meta_int4_u32, 4u)) {
        return nc_bad(fn, "meta_int4_u32 too small / not 4 B aligned");
    }
    if (!nc_holds(workspace_u8, ws_need) || !nc_aligned(workspace_u8, 16u)) {
        return nc_bad(fn, "workspace_u8 too small / not 16 B aligned");
    }
    if (!nc_holds(out_ids_i32, uint64_t(rows) * 4u) || !nc_holds(out_vals_f32, uint64_t(rows) * 4u) ||
        !nc_aligned(out_ids_i32, 4u) || !nc_aligned(out_vals_f32, 4u)) {
        return nc_bad(fn, "out_ids_i32 / out_vals_f32 too small / not 4 B aligned");
    }

    const cudaStream_t st        = nc_stream(stream);
    const uint4*       x4        = x_bf16.dev_ptr<const uint4>();
    const uint4*       q2_4      = q_int2_u8.dev_ptr<const uint4>();
    const float*       sc2       = scale_int2_f32.dev_ptr<const float>();
    const uint4*       q4_4      = q_int4_u8.dev_ptr<const uint4>();
    const uint32_t*    m4        = meta_int4_u32.dev_ptr<const uint32_t>();
    int32_t*           cands     = workspace_u8.dev_ptr<int32_t>();
    int32_t*           ids_out   = out_ids_i32.dev_ptr<int32_t>();
    float*             vals_out  = out_vals_f32.dev_ptr<float>();
    const bool         p1_lds    = (uint64_t(rows) * K) <= kScreenLdsElems;
    const size_t       p1_smem   = p1_lds ? size_t(rows) * size_t(K) * 2u : 0u;

    Status s1 = Status::Ok();
    switch (rows) {
        case 1u:
            s1 = nc_launch_lmhead_screen_p1<1u>(st, num_ctas, p1_lds, p1_smem, x4, q2_4, sc2, cands, V_loc, K, num_cand);
            break;
        case 2u:
            s1 = nc_launch_lmhead_screen_p1<2u>(st, num_ctas, p1_lds, p1_smem, x4, q2_4, sc2, cands, V_loc, K, num_cand);
            break;
        case 3u:
            s1 = nc_launch_lmhead_screen_p1<3u>(st, num_ctas, p1_lds, p1_smem, x4, q2_4, sc2, cands, V_loc, K, num_cand);
            break;
        default:
            s1 = nc_launch_lmhead_screen_p1<4u>(st, num_ctas, p1_lds, p1_smem, x4, q2_4, sc2, cands, V_loc, K, num_cand);
            break;
    }
    if (!s1.ok()) return s1;

    const bool   p2_lds  = K <= kScreenLdsElems;
    const size_t p2_smem = p2_lds ? size_t(K) * 2u : 0u;
    if (p2_lds) {
        nc_lmhead_rescore_int4_kernel<true><<<dim3(rows), dim3(kScreenThreads), p2_smem, st>>>(
            x4, q4_4, m4, cands, ids_out, vals_out, V_loc, K, num_cand);
    } else {
        nc_lmhead_rescore_int4_kernel<false><<<dim3(rows), dim3(kScreenThreads), 0u, st>>>(
            x4, q4_4, m4, cands, ids_out, vals_out, V_loc, K, num_cand);
    }
    return nc_cuda(cudaGetLastError(), "launch_nc_lmhead_screen_int4_draft(pass2)");
}

bool nc_gemv_pdl_enabled() noexcept {
    const int ov = g_nc_pdl_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool on = []() {
        const char* e = std::getenv("STATOR_NO_NC_W7_PDL");
        return e == nullptr || e[0] == '\0' || std::string_view(e) == "0";
    }();
    return on;
}

void nc_set_gemv_pdl_override_for_test(int mode) noexcept {
    g_nc_pdl_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

Status launch_nc_gemv(CudaStream& stream, BufferView x_bf16, uint32_t M, uint32_t K, const NcGemvSeg* segs,
                      uint32_t nseg, BufferView active_rows_u32) {
    constexpr const char* fn = "launch_nc_gemv";
    if (M == 0u || nseg == 0u) return Status::Ok();
    if (M > kNcGemvMaxRows) return nc_bad(fn, "M must be <= 16");
    if (segs == nullptr || nseg > kNcGemvMaxSegs) return nc_bad(fn, "1 <= nseg <= 10 segments required");
    const bool has_active = active_rows_u32.dev_addr != 0u;
    if (has_active && (!nc_holds(active_rows_u32, 4u) || !nc_aligned(active_rows_u32, 4u))) {
        return nc_bad(fn, "active_rows_u32 must hold 1 U32 (4 B aligned)");
    }
    const uint32_t* d_active_m = has_active ? active_rows_u32.dev_ptr<const uint32_t>() : nullptr;
    const uint32_t  kM         = M <= 1u ? 1u : (M <= 2u ? 2u : (M <= 4u ? 4u : (M <= 8u ? 8u : 16u)));

    // Validate every segment up front and partition into up to 3 homogeneous sub-batches (INT4-g32, FP8, BF16).
    uint32_t sub_idx[3][kNcGemvMaxSegs]{};
    uint32_t sub_cnt[3] = {0u, 0u, 0u};
    for (uint32_t s = 0u; s < nseg; ++s) {
        const NcGemvSeg&  g   = segs[s];
        const BufferView& xv  = (g.x.dev_addr != 0u) ? g.x : x_bf16;
        const uint32_t    Ks  = (g.k != 0u) ? g.k : K;
        const uint32_t    ldc = (g.ldc == 0u) ? g.n : g.ldc;
        const uint64_t    eb  = g.out_f32 ? 4u : 2u;
        if (g.fp8 && g.int4_g32) return nc_bad(fn, "segment cannot set both fp8 and int4_g32");
        if (g.int4_g32) {
            if (Ks == 0u || Ks % kNcInt4GroupSize != 0u) {
                return nc_bad(fn, "INT4-g32 K must be a non-zero multiple of 32");
            }
        } else {
            if (Ks == 0u || Ks % 16u != 0u) return nc_bad(fn, "K must be a non-zero multiple of 16");
        }
        if (!nc_holds(xv, uint64_t(M) * Ks * 2u) || !nc_aligned(xv, 16u)) return nc_bad(fn, "x too small / unaligned");
        if (g.n == 0u) return nc_bad(fn, "segment with n == 0");
        if (ldc < g.n) return nc_bad(fn, "ldc must be >= n");
        if (g.int4_g32) {
            if (!nc_holds(g.w, uint64_t(g.n) * (Ks / 2u)) || !nc_aligned(g.w, 16u)) {
                return nc_bad(fn, "segment INT4-g32 weights too small / not 16 B aligned");
            }
            if (!nc_holds(g.scale, uint64_t(g.n) * (Ks / kNcInt4GroupSize) * 4u) || !nc_aligned(g.scale, 4u)) {
                return nc_bad(fn, "segment INT4-g32 meta_u32 too small / unaligned");
            }
        } else if (g.fp8) {
            if (!nc_holds(g.w, uint64_t(g.n) * Ks) || !nc_aligned(g.w, 16u)) {
                return nc_bad(fn, "segment weights too small / not 16 B aligned");
            }
            if (!nc_holds(g.scale, uint64_t(g.n) * 4u) || !nc_aligned(g.scale, 4u)) {
                return nc_bad(fn, "segment FP8 scale too small / unaligned");
            }
        } else {
            if (!nc_holds(g.w, uint64_t(g.n) * Ks * 2u) || !nc_aligned(g.w, 16u)) {
                return nc_bad(fn, "segment weights too small / not 16 B aligned");
            }
        }
        if (!nc_holds(g.out, (uint64_t(M - 1u) * ldc + g.n) * eb) || !nc_aligned(g.out, eb)) {
            return nc_bad(fn, "segment output too small / unaligned");
        }
        const uint32_t bucket = g.int4_g32 ? 0u : (g.fp8 ? 1u : 2u);
        sub_idx[bucket][sub_cnt[bucket]++] = s;
    }

    const bool w4 = nc_gemv_w4_enabled() &&
                    (kM <= 8u || g_nc_gemv_w4_override.load(std::memory_order_relaxed) == 1);
    const cudaStream_t st = nc_stream(stream);
    constexpr uint32_t kBucketFmt[3] = {kGvFmtInt4, kGvFmtFp8, kGvFmtBf16};

    // Build and check grid sizes for all non-empty buckets before launching any kernel.
    NcGemvDevParams prms[3]{};
    uint32_t        rws[3]   = {1u, 1u, 1u};
    uint32_t        max_ks[3] = {0u, 0u, 0u};
    for (uint32_t b = 0u; b < 3u; ++b) {
        const uint32_t cnt = sub_cnt[b];
        if (cnt == 0u) continue;
        const uint32_t fmt = kBucketFmt[b];
        uint64_t       total_rows = 0u;
        for (uint32_t i = 0u; i < cnt; ++i) total_rows += segs[sub_idx[b][i]].n;
        uint32_t rw = total_rows >= 16384u ? 4u : (total_rows >= 2048u ? 2u : 1u);
        if (kM > 4u && rw > 2u) rw = 2u;
        if (w4) {
            rw = nc_gemv_w4_rows_per_lane(M, total_rows, fmt == kGvFmtFp8);
            // Cap INT4-g32 rw <= 2 across all M (avoids REG:214 1-CTA/SM occupancy cliff at M=1 rw=4; keeps <= 128 regs).
            if (fmt == kGvFmtInt4 && rw > 2u && !nc_gemv_w4_rw_has_override()) rw = 2u;
        } else if (fmt == kGvFmtInt4 && rw > 2u) {
            rw = 2u;
        }
        rws[b] = rw;

        NcGemvDevParams& prm = prms[b];
        prm.M                = M;
        prm.nseg             = cnt;
        prm.d_active_m       = d_active_m;
        uint64_t blocks      = 0u;
        uint32_t max_k       = 0u;
        for (uint32_t i = 0u; i < cnt; ++i) {
            const NcGemvSeg&  g   = segs[sub_idx[b][i]];
            const BufferView& xv  = (g.x.dev_addr != 0u) ? g.x : x_bf16;
            const uint32_t    Ks  = (g.k != 0u) ? g.k : K;
            const uint32_t    ldc = (g.ldc == 0u) ? g.n : g.ldc;
            NcGemvDevSeg&     d   = prm.seg[i];
            d.w                   = g.w.dev_ptr<const void>();
            d.scale               = (fmt != kGvFmtBf16) ? g.scale.dev_ptr<const void>() : nullptr;
            d.out                 = g.out.dev_ptr<void>();
            d.x                   = xv.dev_ptr<const uint16_t>();
            d.K                   = Ks;
            d.n                   = g.n;
            d.ldc                 = ldc;
            d.fmt                 = fmt;
            d.out_f32             = g.out_f32 ? 1u : 0u;
            d.lpr                 = nc_gemv_lpr(Ks);
            d.rpb                 = kGvWarps * (kWarp / d.lpr) * rw;
            d.blk_begin           = static_cast<uint32_t>(blocks);
            blocks += (uint64_t(g.n) + d.rpb - 1u) / d.rpb;
            max_k = std::max(max_k, Ks);
        }
        if (blocks > kMaxGridX) return nc_bad(fn, "grid too large");
        prm.total_blocks = static_cast<uint32_t>(blocks);
        max_ks[b]        = max_k;
    }

    for (uint32_t b = 0u; b < 3u; ++b) {
        if (sub_cnt[b] == 0u) continue;
        const uint32_t fmt = kBucketFmt[b];
        const uint32_t gx  = prms[b].total_blocks;
        Status         res = Status::Ok();
        if (w4) {
            switch (kM) {
                case 1u:  res = nc_launch_gemv_w4_m<1u>(rws[b], fmt, st, gx, max_ks[b], prms[b]); break;
                case 2u:  res = nc_launch_gemv_w4_m<2u>(rws[b], fmt, st, gx, max_ks[b], prms[b]); break;
                case 4u:  res = nc_launch_gemv_w4_m<4u>(rws[b], fmt, st, gx, max_ks[b], prms[b]); break;
                case 8u:  res = nc_launch_gemv_w4_m<8u>(rws[b], fmt, st, gx, max_ks[b], prms[b]); break;
                default:  res = nc_launch_gemv_w4_m<16u>(rws[b], fmt, st, gx, max_ks[b], prms[b]); break;
            }
        } else {
            switch (kM) {
                case 1u:  res = nc_launch_gemv_m<1u>(rws[b], fmt, st, gx, max_ks[b], prms[b]); break;
                case 2u:  res = nc_launch_gemv_m<2u>(rws[b], fmt, st, gx, max_ks[b], prms[b]); break;
                case 4u:  res = nc_launch_gemv_m<4u>(rws[b], fmt, st, gx, max_ks[b], prms[b]); break;
                case 8u:  res = nc_launch_gemv_m<8u>(rws[b], fmt, st, gx, max_ks[b], prms[b]); break;
                default:  res = nc_launch_gemv_m<16u>(rws[b], fmt, st, gx, max_ks[b], prms[b]); break;
            }
        }
        if (!res.ok()) return res;
    }
    return Status::Ok();
}

bool nc_w9_sparse_ffn_enabled() noexcept {
    const int ov = g_nc_w9_sparse_ffn_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    return nc_yes_env_flag("STATOR_NC_W9_SPARSE_FFN") && nc_no_env_flag("STATOR_NO_NC_W9_SPARSE_FFN");
}

void nc_set_w9_sparse_ffn_override_for_test(int mode) noexcept {
    g_nc_w9_sparse_ffn_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

bool nc_w9_group_gemv_enabled() noexcept {
    const int ov = g_nc_w9_group_gemv_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    return nc_no_env_flag("STATOR_NO_NC_W9_GROUP_GEMV");
}

void nc_set_w9_group_gemv_override_for_test(int mode) noexcept {
    g_nc_w9_group_gemv_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

Status launch_nc_gemv_relu2_sparse(CudaStream& stream, BufferView x_pre_act_bf16, uint32_t M, uint32_t K,
                                   float clamp_scale, const NcGemvSeg& seg, BufferView active_rows_u32) {
    constexpr const char* fn = "launch_nc_gemv_relu2_sparse";
    if (M == 0u) return Status::Ok();
    if (M > kNcGemvMaxRows) return nc_bad(fn, "M must be <= 16");
    if (!(clamp_scale > 0.0f) || !std::isfinite(clamp_scale)) return nc_bad(fn, "clamp_scale must be finite > 0");
    const bool has_active = active_rows_u32.dev_addr != 0u;
    if (has_active && (!nc_holds(active_rows_u32, 4u) || !nc_aligned(active_rows_u32, 4u))) {
        return nc_bad(fn, "active_rows_u32 must hold 1 U32 (4 B aligned)");
    }

    const BufferView& xv  = (seg.x.dev_addr != 0u) ? seg.x : x_pre_act_bf16;
    const uint32_t    Ks  = (seg.k != 0u) ? seg.k : K;
    const uint32_t    ldc = (seg.ldc == 0u) ? seg.n : seg.ldc;
    const uint64_t    eb  = seg.out_f32 ? 4u : 2u;
    if (seg.fp8 && seg.int4_g32) return nc_bad(fn, "segment cannot set both fp8 and int4_g32");
    if (Ks == 0u || Ks % kNcInt4GroupSize != 0u) return nc_bad(fn, "K must be a non-zero multiple of 32");
    if (!nc_holds(xv, uint64_t(M) * Ks * 2u) || !nc_aligned(xv, 16u)) return nc_bad(fn, "x too small / unaligned");
    if (seg.n == 0u) return nc_bad(fn, "segment with n == 0");
    if (ldc < seg.n) return nc_bad(fn, "ldc must be >= n");
    if (seg.int4_g32) {
        if (!nc_holds(seg.w, uint64_t(seg.n) * (Ks / 2u)) || !nc_aligned(seg.w, 16u)) {
            return nc_bad(fn, "segment INT4-g32 weights too small / not 16 B aligned");
        }
        if (!nc_holds(seg.scale, uint64_t(seg.n) * (Ks / kNcInt4GroupSize) * 4u) || !nc_aligned(seg.scale, 4u)) {
            return nc_bad(fn, "segment INT4-g32 meta_u32 too small / unaligned");
        }
    } else if (seg.fp8) {
        if (!nc_holds(seg.w, uint64_t(seg.n) * Ks) || !nc_aligned(seg.w, 16u)) {
            return nc_bad(fn, "segment weights too small / not 16 B aligned");
        }
        if (!nc_holds(seg.scale, uint64_t(seg.n) * 4u) || !nc_aligned(seg.scale, 4u)) {
            return nc_bad(fn, "segment FP8 scale too small / unaligned");
        }
    } else {
        if (!nc_holds(seg.w, uint64_t(seg.n) * Ks * 2u) || !nc_aligned(seg.w, 16u)) {
            return nc_bad(fn, "segment weights too small / not 16 B aligned");
        }
    }
    if (!nc_holds(seg.out, (uint64_t(M - 1u) * ldc + seg.n) * eb) || !nc_aligned(seg.out, eb)) {
        return nc_bad(fn, "segment output too small / unaligned");
    }

    const uint32_t kM  = M <= 1u ? 1u : (M <= 2u ? 2u : (M <= 4u ? 4u : (M <= 8u ? 8u : 16u)));
    const uint32_t fmt = seg.int4_g32 ? kGvFmtInt4 : (seg.fp8 ? kGvFmtFp8 : kGvFmtBf16);
    uint32_t       rw  = nc_gemv_w4_rows_per_lane(M, seg.n, fmt == kGvFmtFp8);
    if (rw > 4u) rw = 4u;
    if (kM > 4u && rw > 2u) rw = 2u;
    if (fmt == kGvFmtInt4 && rw > 2u && !nc_gemv_w4_rw_has_override()) rw = 2u;

    NcGemvDevParams prm{};
    prm.M           = M;
    prm.nseg        = 1u;
    prm.clamp_scale = clamp_scale;
    prm.d_active_m  = has_active ? active_rows_u32.dev_ptr<const uint32_t>() : nullptr;
    NcGemvDevSeg& d = prm.seg[0];
    d.w             = seg.w.dev_ptr<const void>();
    d.scale         = (fmt != kGvFmtBf16) ? seg.scale.dev_ptr<const void>() : nullptr;
    d.out           = seg.out.dev_ptr<void>();
    d.x             = xv.dev_ptr<const uint16_t>();
    d.K             = Ks;
    d.n             = seg.n;
    d.ldc           = ldc;
    d.fmt           = fmt;
    d.out_f32       = seg.out_f32 ? 1u : 0u;
    d.lpr           = nc_gemv_lpr(Ks);
    d.rpb           = kGvWarps * (kWarp / d.lpr) * rw;
    d.blk_begin     = 0u;
    const uint64_t blocks = (uint64_t(seg.n) + d.rpb - 1u) / d.rpb;
    if (blocks > kMaxGridX) return nc_bad(fn, "grid too large");
    prm.total_blocks = static_cast<uint32_t>(blocks);

    const cudaStream_t st = nc_stream(stream);
    const uint32_t     gx = prm.total_blocks;
    switch (kM) {
        case 1u: return nc_launch_gemv_relu2_sparse_m<1u>(rw, fmt, st, gx, Ks, prm);
        case 2u: return nc_launch_gemv_relu2_sparse_m<2u>(rw, fmt, st, gx, Ks, prm);
        case 4u: return nc_launch_gemv_relu2_sparse_m<4u>(rw, fmt, st, gx, Ks, prm);
        case 8u: return nc_launch_gemv_relu2_sparse_m<8u>(rw, fmt, st, gx, Ks, prm);
        default: return nc_launch_gemv_relu2_sparse_m<16u>(rw, fmt, st, gx, Ks, prm);
    }
}

Status launch_nc_add_bf16(CudaStream& stream, BufferView a_bf16, BufferView b_bf16, BufferView c_bf16,
                          BufferView out_bf16, uint64_t n) {
    constexpr const char* fn = "launch_nc_add_bf16";
    if (n == 0u) return Status::Ok();
    const bool has_c = c_bf16.dev_addr != 0u;
    if (!nc_holds(a_bf16, n * 2u) || !nc_holds(b_bf16, n * 2u) || !nc_holds(out_bf16, n * 2u) ||
        (has_c && !nc_holds(c_bf16, n * 2u))) {
        return nc_bad(fn, "views too small");
    }
    const bool vec = (n % 8u == 0u) && nc_aligned(a_bf16, 16u) && nc_aligned(b_bf16, 16u) &&
                     nc_aligned(out_bf16, 16u) && (!has_c || nc_aligned(c_bf16, 16u));
    const uint64_t     work = vec ? (n / 8u) : n;
    const uint32_t     gx   = static_cast<uint32_t>(std::min<uint64_t>((work + 255u) / 256u, 8192u));
    const auto*        a    = a_bf16.dev_ptr<const uint16_t>();
    const auto*        b    = b_bf16.dev_ptr<const uint16_t>();
    const auto*        c    = has_c ? c_bf16.dev_ptr<const uint16_t>() : nullptr;
    auto*              o    = out_bf16.dev_ptr<uint16_t>();
    const cudaStream_t st   = nc_stream(stream);
    if (vec) {
        nc_add_bf16<true><<<dim3(gx), dim3(256), 0, st>>>(a, b, c, o, n);
    } else {
        nc_add_bf16<false><<<dim3(gx), dim3(256), 0, st>>>(a, b, c, o, n);
    }
    return nc_cuda(cudaGetLastError(), fn);
}

Status launch_nc_argmax_f32(CudaStream& stream, BufferView logits_f32, uint32_t rows, uint32_t cols, uint32_t ld,
                            BufferView out_ids_i32, BufferView out_vals_f32, BufferView active_rows_u32) {
    constexpr const char* fn = "launch_nc_argmax_f32";
    if (rows == 0u) return Status::Ok();
    if (cols == 0u || ld < cols) return nc_bad(fn, "need 0 < cols <= ld");
    if (rows > kMaxGridX) return nc_bad(fn, "rows too large");
    if (!nc_holds(logits_f32, (uint64_t(rows - 1u) * ld + cols) * 4u) || !nc_holds(out_ids_i32, uint64_t(rows) * 4u) ||
        !nc_holds(out_vals_f32, uint64_t(rows) * 4u)) {
        return nc_bad(fn, "views too small");
    }
    if (!nc_aligned(logits_f32, 4u) || !nc_aligned(out_ids_i32, 4u) || !nc_aligned(out_vals_f32, 4u)) {
        return nc_bad(fn, "4 B alignment required");
    }
    const bool has_active = active_rows_u32.dev_addr != 0u;
    if (has_active && (!nc_holds(active_rows_u32, 4u) || !nc_aligned(active_rows_u32, 4u))) {
        return nc_bad(fn, "active_rows_u32 must hold 1 U32 (4 B aligned)");
    }
    const uint32_t* d_active_m = has_active ? active_rows_u32.dev_ptr<const uint32_t>() : nullptr;
    const bool      vec4       = (cols % 4u == 0u) && (ld % 4u == 0u) && nc_aligned(logits_f32, 16u);
    nc_argmax_f32<<<dim3(rows), dim3(kAmThreads), 0, nc_stream(stream)>>>(
        logits_f32.dev_ptr<const float>(), cols, ld, vec4 ? 1u : 0u,
        out_ids_i32.dev_ptr<int32_t>(), out_vals_f32.dev_ptr<float>(), d_active_m);
    return nc_cuda(cudaGetLastError(), fn);
}

Status launch_nc_lmhead_early_reject_seed(CudaStream& stream, BufferView x_bf16, const NcGemvSeg& lm_seg,
                                          BufferView draft_ids_i32, BufferView seed_ids_i32, uint32_t num_seeds,
                                          BufferView out_active_rows_u32, uint32_t R, uint32_t K) {
    constexpr const char* fn = "launch_nc_lmhead_early_reject_seed";
    if (R < 2u || R > 4u) return nc_bad(fn, "R must be 2..4");
    if (num_seeds > kNcEarlyRejectMaxSeeds) return nc_bad(fn, "num_seeds must be <= 64");
    if (lm_seg.fp8 && lm_seg.int4_g32) return nc_bad(fn, "lm_seg cannot set both fp8 and int4_g32");
    if (!lm_seg.out_f32) return nc_bad(fn, "lm_seg must set out_f32 = true");
    const uint32_t    Ks    = (lm_seg.k != 0u) ? lm_seg.k : K;
    const uint32_t    V_loc = lm_seg.n;
    const BufferView& xv    = (lm_seg.x.dev_addr != 0u) ? lm_seg.x : x_bf16;
    if (V_loc == 0u) return nc_bad(fn, "V_loc must be > 0");
    if (lm_seg.int4_g32) {
        if (Ks == 0u || Ks % kNcInt4GroupSize != 0u) return nc_bad(fn, "INT4-g32 K must be a multiple of 32");
        if (!nc_holds(lm_seg.w, uint64_t(V_loc) * (Ks / 2u)) || !nc_aligned(lm_seg.w, 16u)) {
            return nc_bad(fn, "INT4-g32 weights too small / not 16 B aligned");
        }
        if (!nc_holds(lm_seg.scale, uint64_t(V_loc) * (Ks / kNcInt4GroupSize) * 4u) || !nc_aligned(lm_seg.scale, 4u)) {
            return nc_bad(fn, "INT4-g32 meta_u32 too small / not 4 B aligned");
        }
    } else if (lm_seg.fp8) {
        if (Ks == 0u || Ks % 16u != 0u) return nc_bad(fn, "FP8 K must be a multiple of 16");
        if (!nc_holds(lm_seg.w, uint64_t(V_loc) * Ks) || !nc_aligned(lm_seg.w, 16u)) {
            return nc_bad(fn, "FP8 weights too small / not 16 B aligned");
        }
        if (!nc_holds(lm_seg.scale, uint64_t(V_loc) * 4u) || !nc_aligned(lm_seg.scale, 4u)) {
            return nc_bad(fn, "FP8 scale too small / not 4 B aligned");
        }
    } else {
        if (Ks == 0u || Ks % 16u != 0u) return nc_bad(fn, "BF16 K must be a multiple of 16");
        if (!nc_holds(lm_seg.w, uint64_t(V_loc) * Ks * 2u) || !nc_aligned(lm_seg.w, 16u)) {
            return nc_bad(fn, "BF16 weights too small / not 16 B aligned");
        }
    }
    if (!nc_holds(xv, uint64_t(R) * Ks * 2u) || !nc_aligned(xv, 16u)) {
        return nc_bad(fn, "x_bf16 too small / not 16 B aligned");
    }
    if (!nc_holds(draft_ids_i32, uint64_t(R - 1u) * 4u) || !nc_aligned(draft_ids_i32, 4u)) {
        return nc_bad(fn, "draft_ids_i32 too small / not 4 B aligned");
    }
    if (num_seeds > 0u && (!nc_holds(seed_ids_i32, uint64_t(num_seeds) * 4u) || !nc_aligned(seed_ids_i32, 4u))) {
        return nc_bad(fn, "seed_ids_i32 too small / not 4 B aligned");
    }
    if (!nc_holds(out_active_rows_u32, 4u) || !nc_aligned(out_active_rows_u32, 4u)) {
        return nc_bad(fn, "out_active_rows_u32 must hold 1 U32 (4 B aligned)");
    }

    const uint4*       x4      = xv.dev_ptr<const uint4>();
    const void*        w_raw   = lm_seg.w.dev_ptr<const void>();
    const void*        sc_raw  = (lm_seg.int4_g32 || lm_seg.fp8) ? lm_seg.scale.dev_ptr<const void>() : nullptr;
    const int32_t*     d_ids   = draft_ids_i32.dev_ptr<const int32_t>();
    const int32_t*     s_ids   = (num_seeds > 0u) ? seed_ids_i32.dev_ptr<const int32_t>() : nullptr;
    uint32_t*          act_out = out_active_rows_u32.dev_ptr<uint32_t>();
    const bool         lds_all = (uint64_t(R - 1u) * Ks) <= kScreenLdsElems;
    const size_t       smem    = lds_all ? size_t(R - 1u) * size_t(Ks) * 2u : 0u;
    const cudaStream_t st      = nc_stream(stream);

    if (lm_seg.int4_g32) {
        if (lds_all) {
            nc_lmhead_early_reject_seed_kernel<kGvFmtInt4, true><<<dim3(1u), dim3(kScreenThreads), smem, st>>>(
                x4, w_raw, sc_raw, d_ids, s_ids, num_seeds, act_out, R, V_loc, Ks);
        } else {
            nc_lmhead_early_reject_seed_kernel<kGvFmtInt4, false><<<dim3(1u), dim3(kScreenThreads), 0u, st>>>(
                x4, w_raw, sc_raw, d_ids, s_ids, num_seeds, act_out, R, V_loc, Ks);
        }
    } else if (lm_seg.fp8) {
        if (lds_all) {
            nc_lmhead_early_reject_seed_kernel<kGvFmtFp8, true><<<dim3(1u), dim3(kScreenThreads), smem, st>>>(
                x4, w_raw, sc_raw, d_ids, s_ids, num_seeds, act_out, R, V_loc, Ks);
        } else {
            nc_lmhead_early_reject_seed_kernel<kGvFmtFp8, false><<<dim3(1u), dim3(kScreenThreads), 0u, st>>>(
                x4, w_raw, sc_raw, d_ids, s_ids, num_seeds, act_out, R, V_loc, Ks);
        }
    } else {
        if (lds_all) {
            nc_lmhead_early_reject_seed_kernel<kGvFmtBf16, true><<<dim3(1u), dim3(kScreenThreads), smem, st>>>(
                x4, w_raw, sc_raw, d_ids, s_ids, num_seeds, act_out, R, V_loc, Ks);
        } else {
            nc_lmhead_early_reject_seed_kernel<kGvFmtBf16, false><<<dim3(1u), dim3(kScreenThreads), 0u, st>>>(
                x4, w_raw, sc_raw, d_ids, s_ids, num_seeds, act_out, R, V_loc, Ks);
        }
    }
    return nc_cuda(cudaGetLastError(), fn);
}

// =====================================================================================================================
// Public launchers — Device-side MTP draft chaining
// =====================================================================================================================
Status launch_nc_mtp_gather_h(CudaStream& stream, BufferView hn_bf16, uint32_t hn_rows, BufferView hnext_bf16,
                              uint32_t hnext_rows, BufferView src_code_i32, BufferView dst_bf16, uint32_t rows,
                              uint32_t dim) {
    constexpr const char* fn = "launch_nc_mtp_gather_h";
    if (rows == 0u) return Status::Ok();
    if (dim == 0u) return nc_bad(fn, "dim must be > 0");
    if (rows > kMtpMaxRows) return nc_bad(fn, "rows must be <= 65536");
    const uint64_t rb = uint64_t(dim) * 2u;
    if (!hn_bf16.valid()) hn_rows = 0u;
    if (!hnext_bf16.valid()) hnext_rows = 0u;
    if (hn_rows == 0u && hnext_rows == 0u) return nc_bad(fn, "no source rows (hn and hnext both empty)");
    if (hn_rows > 0u && !nc_holds(hn_bf16, uint64_t(hn_rows) * rb)) return nc_bad(fn, "hn smaller than hn_rows rows");
    if (hnext_rows > 0u && !nc_holds(hnext_bf16, uint64_t(hnext_rows) * rb)) {
        return nc_bad(fn, "hnext smaller than hnext_rows rows");
    }
    if (!nc_holds(src_code_i32, uint64_t(rows) * 4u) || !nc_aligned(src_code_i32, 4u)) {
        return nc_bad(fn, "src_code too small / not 4 B aligned");
    }
    if (!nc_holds(dst_bf16, uint64_t(rows) * rb)) return nc_bad(fn, "dst too small");
    if (!nc_aligned(dst_bf16, 2u) || (hn_rows > 0u && !nc_aligned(hn_bf16, 2u)) ||
        (hnext_rows > 0u && !nc_aligned(hnext_bf16, 2u))) {
        return nc_bad(fn, "BF16 views must be 2 B aligned");
    }
    if (nc_overlap(dst_bf16, uint64_t(rows) * rb, hn_bf16, uint64_t(hn_rows) * rb) ||
        nc_overlap(dst_bf16, uint64_t(rows) * rb, hnext_bf16, uint64_t(hnext_rows) * rb) ||
        nc_overlap(dst_bf16, uint64_t(rows) * rb, src_code_i32, uint64_t(rows) * 4u)) {
        return nc_bad(fn, "dst overlaps a source");
    }
    const bool vec = (dim % 8u == 0u) && nc_aligned(dst_bf16, 16u) && (hn_rows == 0u || nc_aligned(hn_bf16, 16u)) &&
                     (hnext_rows == 0u || nc_aligned(hnext_bf16, 16u));
    const auto*        hn  = (hn_rows > 0u) ? hn_bf16.dev_ptr<const uint16_t>() : nullptr;
    const auto*        hx  = (hnext_rows > 0u) ? hnext_bf16.dev_ptr<const uint16_t>() : nullptr;
    const auto*        cd  = src_code_i32.dev_ptr<const int32_t>();
    auto*              dst = dst_bf16.dev_ptr<uint16_t>();
    const cudaStream_t st  = nc_stream(stream);
    if (vec) {
        nc_mtp_gather_h<true><<<dim3(rows), dim3(kMtpThreads), 0, st>>>(hn, hn_rows, hx, hnext_rows, cd, dst, rows, dim);
    } else {
        nc_mtp_gather_h<false><<<dim3(rows), dim3(kMtpThreads), 0, st>>>(hn, hn_rows, hx, hnext_rows, cd, dst, rows, dim);
    }
    return nc_cuda(cudaGetLastError(), fn);
}

Status launch_nc_mtp_argmax_pack(CudaStream& stream, BufferView am_ids_i32, BufferView am_vals_f32, uint32_t S,
                                 uint32_t rank, uint32_t n_ranks, uint32_t vocab_begin, BufferView xchg_f32) {
    constexpr const char* fn = "launch_nc_mtp_argmax_pack";
    if (S == 0u) return Status::Ok();
    if (S > kNcMtpChainMaxSeqs) return nc_bad(fn, "S must be <= 64");
    if (n_ranks == 0u || n_ranks > kNcMtpChainMaxRanks || rank >= n_ranks) {
        return nc_bad(fn, "need rank < n_ranks <= 2");
    }
    if (vocab_begin >= (1u << 24)) return nc_bad(fn, "vocab_begin must be < 2^24 (ids travel as exact F32)");
    if (!nc_holds(am_ids_i32, uint64_t(S) * 4u) || !nc_holds(am_vals_f32, uint64_t(S) * 4u) ||
        !nc_aligned(am_ids_i32, 4u) || !nc_aligned(am_vals_f32, 4u)) {
        return nc_bad(fn, "am_ids / am_vals too small / not 4 B aligned");
    }
    const uint64_t xb = uint64_t(n_ranks) * S * 8u;
    if (!nc_holds(xchg_f32, xb) || !nc_aligned(xchg_f32, 8u)) return nc_bad(fn, "xchg too small / not 8 B aligned");
    if (nc_overlap(xchg_f32, xb, am_ids_i32, uint64_t(S) * 4u) ||
        nc_overlap(xchg_f32, xb, am_vals_f32, uint64_t(S) * 4u)) {
        return nc_bad(fn, "xchg overlaps am_ids / am_vals");
    }
    nc_mtp_argmax_pack<<<dim3(1), dim3(kMtpPackThr), 0, nc_stream(stream)>>>(
        am_ids_i32.dev_ptr<const int32_t>(), am_vals_f32.dev_ptr<const float>(), S, rank, n_ranks, vocab_begin,
        xchg_f32.dev_ptr<float2>());
    return nc_cuda(cudaGetLastError(), fn);
}

Status launch_nc_mtp_chain_advance(CudaStream& stream, const NcMtpChainArgs& a) {
    constexpr const char* fn = "launch_nc_mtp_chain_advance";
    const uint32_t        S  = a.S;
    if (S == 0u) return Status::Ok();
    if (S > kNcMtpChainMaxSeqs) return nc_bad(fn, "S must be <= 64");
    if (a.chain_depth == 0u || a.depth >= a.chain_depth) return nc_bad(fn, "need depth < chain_depth");
    const uint64_t sb    = uint64_t(S) * 4u;
    const bool     merge = a.xchg.dev_addr != 0u;
    if (merge) {
        if (a.n_ranks == 0u || a.n_ranks > kNcMtpChainMaxRanks) return nc_bad(fn, "merge mode: n_ranks must be 1..2");
        if (!nc_holds(a.xchg, uint64_t(a.n_ranks) * S * 8u) || !nc_aligned(a.xchg, 4u)) {
            return nc_bad(fn, "xchg too small / not 4 B aligned");
        }
    } else if (!nc_holds(a.am_ids, sb) || !nc_aligned(a.am_ids, 4u)) {
        return nc_bad(fn, "am_ids too small / not 4 B aligned (or pass xchg)");
    }
    const uint64_t ob = uint64_t(a.chain_depth) * sb;
    if (!nc_holds(a.out_drafts, ob) || !nc_aligned(a.out_drafts, 4u)) {
        return nc_bad(fn, "out_drafts must hold chain_depth * S I32 (4 B aligned)");
    }
    const bool advance = (a.depth + 1u) < a.chain_depth;
    bool       vec     = false;
    if (advance) {
        if (a.dim == 0u) return nc_bad(fn, "dim must be > 0");
        if (a.prev_rows == 0u || a.prev_rows > kMtpMaxRows) return nc_bad(fn, "prev_rows must be 1..65536");
        if (a.depth >= 1u && a.prev_rows < S) {
            return nc_bad(fn, "depth >= 1: prev_rows must be >= S (one row per seq)");
        }
        const uint64_t rb = uint64_t(a.dim) * 2u;
        if (!nc_holds(a.tok_ids_next, sb) || !nc_holds(a.tok_pos_next, sb) || !nc_aligned(a.tok_ids_next, 4u) ||
            !nc_aligned(a.tok_pos_next, 4u)) {
            return nc_bad(fn, "tok_ids_next / tok_pos_next must hold S I32 (4 B aligned)");
        }
        if (!nc_holds(a.hnext, uint64_t(a.prev_rows) * rb) || !nc_holds(a.hin, uint64_t(S) * rb) ||
            !nc_aligned(a.hnext, 2u) || !nc_aligned(a.hin, 2u)) {
            return nc_bad(fn, "hnext must hold prev_rows rows / hin S rows (BF16, 2 B aligned)");
        }
        if (nc_overlap(a.hin, uint64_t(S) * rb, a.hnext, uint64_t(a.prev_rows) * rb)) {
            return nc_bad(fn, "hin overlaps hnext");
        }
        if (nc_overlap(a.tok_ids_next, sb, a.tok_pos_next, sb) ||
            nc_overlap(a.out_drafts, ob, a.tok_ids_next, sb) ||
            nc_overlap(a.out_drafts, ob, a.tok_pos_next, sb)) {
            return nc_bad(fn, "out_drafts / tok_ids_next / tok_pos_next overlap");
        }
        if (a.depth == 0u) {
            const uint64_t pb     = uint64_t(a.prev_rows) * 4u;
            const bool     has_cu = a.cu_seqlens.dev_addr != 0u;
            if (!nc_holds(a.tok_pos, pb) || !nc_aligned(a.tok_pos, 4u)) {
                return nc_bad(fn, "depth 0: tok_pos must hold prev_rows I32 (4 B aligned)");
            }
            if (has_cu && (!nc_holds(a.cu_seqlens, sb + 4u) || !nc_aligned(a.cu_seqlens, 4u))) {
                return nc_bad(fn, "depth 0: cu_seqlens must hold S + 1 I32 (4 B aligned)");
            }
            const uint64_t cb = has_cu ? (sb + 4u) : 0u;
            if (nc_overlap(a.tok_pos_next, sb, a.tok_pos, pb) || nc_overlap(a.tok_ids_next, sb, a.tok_pos, pb) ||
                nc_overlap(a.tok_pos_next, sb, a.cu_seqlens, cb) || nc_overlap(a.tok_ids_next, sb, a.cu_seqlens, cb) ||
                nc_overlap(a.out_drafts, ob, a.tok_pos, pb) || nc_overlap(a.out_drafts, ob, a.cu_seqlens, cb)) {
                return nc_bad(fn, "depth 0: next-step descriptor must not overlap catch-up descriptor");
            }
        }
        vec = (a.dim % 8u == 0u) && nc_aligned(a.hnext, 16u) && nc_aligned(a.hin, 16u);
    }

    NcMtpChainDev p{};
    p.am_ids       = merge ? nullptr : a.am_ids.dev_ptr<const int32_t>();
    p.xchg         = merge ? a.xchg.dev_ptr<const float>() : nullptr;
    p.out_drafts   = a.out_drafts.dev_ptr<int32_t>();
    p.tok_ids_next = advance ? a.tok_ids_next.dev_ptr<int32_t>() : nullptr;
    p.tok_pos      = (advance && a.depth == 0u) ? a.tok_pos.dev_ptr<const int32_t>() : nullptr;
    p.tok_pos_next = advance ? a.tok_pos_next.dev_ptr<int32_t>() : nullptr;
    p.cu           = (advance && a.depth == 0u && a.cu_seqlens.dev_addr != 0u) ? a.cu_seqlens.dev_ptr<const int32_t>()
                                                                               : nullptr;
    p.hnext        = advance ? a.hnext.dev_ptr<const uint16_t>() : nullptr;
    p.hin          = advance ? a.hin.dev_ptr<uint16_t>() : nullptr;
    p.vocab_begin  = a.vocab_begin;
    p.n_ranks      = merge ? a.n_ranks : 1u;
    p.S            = S;
    p.dim          = a.dim;
    p.prev_rows    = a.prev_rows;
    p.depth        = a.depth;
    p.advance      = advance ? 1u : 0u;

    const cudaStream_t st = nc_stream(stream);
    if (vec) {
        nc_mtp_chain_advance<true><<<dim3(S), dim3(kMtpThreads), 0, st>>>(p);
    } else {
        nc_mtp_chain_advance<false><<<dim3(S), dim3(kMtpThreads), 0, st>>>(p);
    }
    return nc_cuda(cudaGetLastError(), fn);
}

} // namespace stator::nemochonk
