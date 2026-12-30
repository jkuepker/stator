// src/models/nemochonk/kernels/nc_wide_gdp_exact.cu — NemoChonk wide residual, trunk norms, TP embedding gather, and
// GDP (Gated Delta Product) mixer kernels (sm_121a warp-32 CUDA, IEEE-strict).
//
//   nc_wide_init             : streams[t, s, :] = embed[t, :]                        (block / token, uint4 fast path)
//   nc_wide_read_rmsnorm     : sum_s sigmoid(read_logit[s]) * streams -> RMSNorm     (block / token, SMEM block sum)
//   nc_wide_write            : streams = streams * r[s] + (update + extra) * w[s]    (block / token, in place)
//   nc_wide_fused            : fused write + 0..2 read_rmsnorms (incl. chained read) (block / token, uint4, 1 pass)
//   nc_rmsnorm / nc_layernorm: warp / row (dim <= 256) or block / row (dim > 256)
//   nc_embed_gather_tp       : vocab-sharded gather, zero rows outside [vocab_begin, vocab_end)
//   nc_pack_qkv / nc_split_qkv : dense q | k | v <-> packed [T, q_dim + k_dim + v_dim] rows (bit-exact copies)
//   nc_gdp_conv{,_parallel,_state_update} : depthwise causal conv1d (K = 4) + SiLU over packed q|k|v, per-slot history
//   nc_gdp_householder<HR>   : rank-HR Householder delta-product recurrence, FP32 S[64, 128] per (seq, head) in regs
//   nc_gdp_gated_rmsnorm     : x * silu(gate) -> per-head RMSNorm * weight           (warp / (token, head))
//
// Compiled IEEE-strict (`*_exact.cu`: --ftz=false --prec-div=true --prec-sqrt=true). All arithmetic whose rounding
// matters uses explicit IEEE RNE intrinsics (__fmul_rn / __fadd_rn / __fsub_rn / __fdiv_rn / __fsqrt_rn / __fmaf_rn)
// so nvcc never contracts uncontracted multiply-adds or re-associates reductions, matching FP64 CPU oracle and
// guaranteeing 0-bit rows-exact across R = 1..4. Zero tcgen05 / TMEM; STACK:0 LOCAL:0 (all per-thread register arrays
// indexed exclusively by compile-time unrolled indices).

#include "nc_wide_gdp.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <string>

namespace stator::nemochonk {
namespace {

constexpr uint32_t kFullMask     = 0xFFFFFFFFu;
constexpr uint32_t kMaxStreams   = 8u;     // wide-residual streams staged in SMEM (NemoChonk uses 3)
constexpr uint32_t kGdpDk        = 128u;
constexpr uint32_t kGdpDv        = 64u;
constexpr uint32_t kGdpMaxHr     = 3u;
constexpr uint32_t kGdpConvK     = 4u;
constexpr uint32_t kConvChunk    = 32u;    // chunk-parallel conv prefill (>= K - 1, <= warp width)
constexpr uint32_t kMaxGridX     = 0x7FFFFFFFu;
constexpr uint32_t kMaxGridY     = 65535u;
constexpr float    kInvSqrtDk    = 0.0883883476483184405f;  // 1 / sqrt(128), correctly rounded FP32

// =====================================================================================================================
// Device primitives (IEEE-strict, zero fast-math intrinsics)
// =====================================================================================================================
__device__ __forceinline__ float bf2f(uint16_t b) { return __uint_as_float(static_cast<uint32_t>(b) << 16); }
__device__ __forceinline__ float bf_lo(uint32_t u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float bf_hi(uint32_t u) { return __uint_as_float(u & 0xFFFF0000u); }

// IEEE RNE FP32 -> BF16 (NaN stays NaN and is quietened).
__device__ __forceinline__ uint16_t f2bf_rne(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

__device__ __forceinline__ uint32_t bf_pack2(float lo, float hi) {
    return static_cast<uint32_t>(f2bf_rne(lo)) | (static_cast<uint32_t>(f2bf_rne(hi)) << 16);
}

__device__ __forceinline__ float sigmoid_f32(float v) { return __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-v))); }
__device__ __forceinline__ float silu_f32(float v) { return __fdiv_rn(v, __fadd_rn(1.0f, expf(-v))); }
__device__ __forceinline__ float softplus_f32(float v) { return (v < 20.0f) ? log1pf(expf(v)) : v; }

// Deterministic warp-32 butterfly sum: identical bits in all 32 lanes (IEEE add is commutative).
__device__ __forceinline__ float warp32_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = __fadd_rn(v, __shfl_xor_sync(kFullMask, v, off));
    }
    return v;
}

// Deterministic 256-thread block sum: warp-32 butterfly, then 8 warp partials summed in ascending order by every
// thread. Ends with __syncthreads() so `red` can be reused immediately.
__device__ __forceinline__ float block256_sum(float v, float* red) {
    v = warp32_sum(v);
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wid  = threadIdx.x >> 5;
    if (lane == 0u) red[wid] = v;
    __syncthreads();
    float s = red[0];
#pragma unroll
    for (uint32_t i = 1u; i < 8u; ++i) s = __fadd_rn(s, red[i]);
    __syncthreads();
    return s;
}

// Quad (4-lane) butterfly sum: identical bits in all 4 lanes.
__device__ __forceinline__ float quad_sum(float v) {
    v = __fadd_rn(v, __shfl_xor_sync(kFullMask, v, 1));
    v = __fadd_rn(v, __shfl_xor_sync(kFullMask, v, 2));
    return v;
}

// =====================================================================================================================
// 1. Wide residual
// =====================================================================================================================
template <bool kVec8>
__launch_bounds__(256)
__global__ void nc_wide_init(const uint16_t* __restrict__ embed, uint16_t* __restrict__ streams,
                             uint32_t T, uint32_t S, uint32_t D) {
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    const uint16_t* src = embed + uint64_t(t) * D;
    uint16_t*       dst = streams + uint64_t(t) * S * D;
    if constexpr (kVec8) {
        const uint32_t n8 = D >> 3;
        for (uint32_t i = threadIdx.x; i < n8; i += 256u) {
            const uint4 v = reinterpret_cast<const uint4*>(src)[i];
            for (uint32_t s = 0u; s < S; ++s) reinterpret_cast<uint4*>(dst + uint64_t(s) * D)[i] = v;
        }
    } else {
        for (uint32_t d = threadIdx.x; d < D; d += 256u) {
            const uint16_t v = src[d];
            for (uint32_t s = 0u; s < S; ++s) dst[uint64_t(s) * D + d] = v;
        }
    }
}

// mix = sum_s w[s] * stream_s[d], s ascending, single fmaf chain (same expression in both passes).
__device__ __forceinline__ float wide_mix(const uint16_t* row, const float* s_w, uint32_t S, uint32_t D, uint32_t d) {
    float acc = 0.0f;
    for (uint32_t s = 0u; s < S; ++s) acc = __fmaf_rn(s_w[s], bf2f(row[uint64_t(s) * D + d]), acc);
    return acc;
}

__launch_bounds__(256)
__global__ void nc_wide_read_rmsnorm(const uint16_t* __restrict__ streams,
                                     const float* __restrict__ read_logit,
                                     const uint16_t* __restrict__ norm_w,
                                     uint16_t* __restrict__ out, uint32_t T, uint32_t S,
                                     uint32_t D, float eps) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaTriggerProgrammaticLaunchCompletion(); // PDL: a dependent GEMV may launch; it syncs before reading
#endif
    __shared__ float s_w[kMaxStreams];
    __shared__ float red[8];
    const uint32_t t = blockIdx.x;
    if (t >= T) return;  // block-uniform, before any barrier
    const uint32_t tid = threadIdx.x;
    if (tid < S) s_w[tid] = sigmoid_f32(read_logit[tid]);
    __syncthreads();

    const uint16_t* row = streams + uint64_t(t) * S * D;
    float           ss  = 0.0f;
    for (uint32_t d = tid; d < D; d += 256u) {
        const float m = wide_mix(row, s_w, S, D, d);
        ss            = __fmaf_rn(m, m, ss);
    }
    ss            = block256_sum(ss, red);
    const float r = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(ss, static_cast<float>(D)), eps)));

    uint16_t* orow = out + uint64_t(t) * D;
    for (uint32_t d = tid; d < D; d += 256u) {
        const float m = wide_mix(row, s_w, S, D, d);
        orow[d]       = f2bf_rne(__fmul_rn(__fmul_rn(m, r), bf2f(norm_w[d])));
    }
}

// new = x * r + u * w (two products, one add; strictly uncontracted).
__device__ __forceinline__ float wide_write1(float x, float u, float r, float w) {
    const float a = __fmul_rn(x, r);
    const float b = __fmul_rn(u, w);
    return __fadd_rn(a, b);
}

__device__ __forceinline__ float2 wide_upd2(uint32_t uw, uint32_t ew, bool has_extra) {
    float lo = bf_lo(uw);
    float hi = bf_hi(uw);
    if (has_extra) {
        lo = __fadd_rn(lo, bf_lo(ew));
        hi = __fadd_rn(hi, bf_hi(ew));
    }
    return make_float2(lo, hi);
}

__device__ __forceinline__ uint32_t wide_write2(uint32_t sw, float2 u, float r, float w) {
    return bf_pack2(wide_write1(bf_lo(sw), u.x, r, w), wide_write1(bf_hi(sw), u.y, r, w));
}

template <bool kVec8>
__launch_bounds__(256)
__global__ void nc_wide_write(uint16_t* __restrict__ streams, const uint16_t* __restrict__ upd,
                              const uint16_t* __restrict__ extra,
                              const float* __restrict__ write_logit,
                              const float* __restrict__ retention_logit, float max_forget,
                              uint32_t T, uint32_t S, uint32_t D) {
    __shared__ float s_r[kMaxStreams];
    __shared__ float s_w[kMaxStreams];
    const uint32_t t = blockIdx.x;
    if (t >= T) return;  // block-uniform, before any barrier
    const uint32_t tid = threadIdx.x;
    if (tid < S) {
        s_r[tid] = __fsub_rn(1.0f, __fmul_rn(max_forget, sigmoid_f32(-retention_logit[tid])));
        s_w[tid] = __fmul_rn(2.0f, sigmoid_f32(write_logit[tid]));
    }
    __syncthreads();

    const bool      has_extra = extra != nullptr;  // block-uniform
    const uint64_t  ub        = uint64_t(t) * D;
    uint16_t* const row       = streams + uint64_t(t) * S * D;
    if constexpr (kVec8) {
        const uint32_t n8 = D >> 3;
        const uint4*   u4 = reinterpret_cast<const uint4*>(upd + ub);
        const uint4*   e4 = has_extra ? reinterpret_cast<const uint4*>(extra + ub) : nullptr;
        for (uint32_t i = tid; i < n8; i += 256u) {
            const uint4  uv = u4[i];
            const uint4  ev = has_extra ? e4[i] : make_uint4(0u, 0u, 0u, 0u);
            const float2 u0 = wide_upd2(uv.x, ev.x, has_extra);
            const float2 u1 = wide_upd2(uv.y, ev.y, has_extra);
            const float2 u2 = wide_upd2(uv.z, ev.z, has_extra);
            const float2 u3 = wide_upd2(uv.w, ev.w, has_extra);
            for (uint32_t s = 0u; s < S; ++s) {
                uint4* const sp = reinterpret_cast<uint4*>(row + uint64_t(s) * D) + i;
                const uint4  sv = *sp;
                const float  r  = s_r[s];
                const float  w  = s_w[s];
                *sp = make_uint4(wide_write2(sv.x, u0, r, w), wide_write2(sv.y, u1, r, w),
                                 wide_write2(sv.z, u2, r, w), wide_write2(sv.w, u3, r, w));
            }
        }
    } else {
        for (uint32_t d = tid; d < D; d += 256u) {
            float u = bf2f(upd[ub + d]);
            if (has_extra) u = __fadd_rn(u, bf2f(extra[ub + d]));
            for (uint32_t s = 0u; s < S; ++s) {
                uint16_t* const sp = row + uint64_t(s) * D + d;
                *sp                = f2bf_rne(wide_write1(bf2f(*sp), u, s_r[s], s_w[s]));
            }
        }
    }
}

// =====================================================================================================================
// 1b. Fused wide-residual write + 0..2 read_rmsnorms (vectorized: D % 8 == 0, D <= 4096, 16 B aligned).
// Thread tid owns 8-element chunks i = tid + 256 * j (j = 0, 1). All register arrays are strictly compile-time indexed
// via #pragma unroll (LOCAL:0). launch_wide_residual_read_rmsnorm also routes here so fused and standalone are 0-bit.
// =====================================================================================================================
constexpr uint32_t kWideFusedChunks = 2u;
constexpr uint32_t kWideFusedMaxD   = 256u * 8u * kWideFusedChunks;  // 4096

__device__ __forceinline__ void unpack8(const uint4& u, float (&x)[8]) {
    x[0] = bf_lo(u.x);
    x[1] = bf_hi(u.x);
    x[2] = bf_lo(u.y);
    x[3] = bf_hi(u.y);
    x[4] = bf_lo(u.z);
    x[5] = bf_hi(u.z);
    x[6] = bf_lo(u.w);
    x[7] = bf_hi(u.w);
}

template <bool kWrite, uint32_t kNR>
__launch_bounds__(256)
__global__ void nc_wide_fused(uint16_t* __restrict__ streams, const uint16_t* __restrict__ upd,
                              const uint16_t* __restrict__ extra,
                              const float* __restrict__ write_logit,
                              const float* __restrict__ retention_logit, float max_forget,
                              const float* __restrict__ rd0, const uint16_t* __restrict__ nw0,
                              uint16_t* __restrict__ out0, const float* __restrict__ rd1,
                              const uint16_t* __restrict__ nw1, uint16_t* __restrict__ out1,
                              uint32_t T, uint32_t S, uint32_t D, float eps, uint32_t chain1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaTriggerProgrammaticLaunchCompletion(); // PDL: a dependent GEMV may launch; it syncs before reading
#endif
    __shared__ float s_r[kMaxStreams];
    __shared__ float s_w[kMaxStreams];
    __shared__ float s_a[2][kMaxStreams];
    __shared__ float red[8];
    (void)s_r;
    (void)s_w;
    (void)s_a;
    (void)red;
    const uint32_t t = blockIdx.x;
    if (t >= T) return;  // block-uniform, before any barrier
    const uint32_t tid = threadIdx.x;
    if (tid < S) {
        if constexpr (kWrite) {
            s_r[tid] = __fsub_rn(1.0f, __fmul_rn(max_forget, sigmoid_f32(-retention_logit[tid])));
            s_w[tid] = __fmul_rn(2.0f, sigmoid_f32(write_logit[tid]));
        }
        if constexpr (kNR >= 1u) s_a[0][tid] = sigmoid_f32(rd0[tid]);
        if constexpr (kNR >= 2u) s_a[1][tid] = (chain1 != 0u) ? 0.0f : sigmoid_f32(rd1[tid]);
    }
    __syncthreads();

    const uint32_t     n8        = D >> 3;
    uint16_t* const    row       = streams + uint64_t(t) * S * D;
    const uint64_t     ub        = uint64_t(t) * D;
    const bool         has_extra = kWrite && (extra != nullptr);  // block-uniform
    (void)has_extra;
    constexpr uint32_t kR        = kNR > 0u ? kNR : 1u;
    float              mix[kR][kWideFusedChunks][8];
#pragma unroll
    for (uint32_t r = 0u; r < kR; ++r) {
#pragma unroll
        for (uint32_t j = 0u; j < kWideFusedChunks; ++j) {
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) mix[r][j][e] = 0.0f;
        }
    }
#pragma unroll
    for (uint32_t j = 0u; j < kWideFusedChunks; ++j) {
        const uint32_t i = tid + 256u * j;
        if (i >= n8) continue;
        float2 u0 = make_float2(0.0f, 0.0f), u1 = u0, u2 = u0, u3 = u0;
        (void)u0;
        (void)u1;
        (void)u2;
        (void)u3;
        if constexpr (kWrite) {
            const uint4 uv = reinterpret_cast<const uint4*>(upd + ub)[i];
            const uint4 ev = has_extra ? reinterpret_cast<const uint4*>(extra + ub)[i] : make_uint4(0u, 0u, 0u, 0u);
            u0 = wide_upd2(uv.x, ev.x, has_extra);
            u1 = wide_upd2(uv.y, ev.y, has_extra);
            u2 = wide_upd2(uv.z, ev.z, has_extra);
            u3 = wide_upd2(uv.w, ev.w, has_extra);
        }
        for (uint32_t s = 0u; s < S; ++s) {
            uint4* const sp = reinterpret_cast<uint4*>(row + uint64_t(s) * D) + i;
            uint4        sv = *sp;
            if constexpr (kWrite) {
                const float r = s_r[s];
                const float w = s_w[s];
                sv = make_uint4(wide_write2(sv.x, u0, r, w), wide_write2(sv.y, u1, r, w),
                                wide_write2(sv.z, u2, r, w), wide_write2(sv.w, u3, r, w));
                *sp = sv;
            }
            if constexpr (kNR > 0u) {
                float x[8];
                unpack8(sv, x);
#pragma unroll
                for (uint32_t r = 0u; r < kNR; ++r) {
                    const float a = s_a[r][s];
#pragma unroll
                    for (uint32_t e = 0u; e < 8u; ++e) mix[r][j][e] = __fmaf_rn(a, x[e], mix[r][j][e]);
                }
            }
        }
    }
    if constexpr (kNR > 0u) {
#pragma unroll
        for (uint32_t r = 0u; r < kNR; ++r) {
            float ss = 0.0f;
#pragma unroll
            for (uint32_t j = 0u; j < kWideFusedChunks; ++j) {
                if (tid + 256u * j < n8) {
#pragma unroll
                    for (uint32_t e = 0u; e < 8u; ++e) ss = __fmaf_rn(mix[r][j][e], mix[r][j][e], ss);
                }
            }
            ss                     = block256_sum(ss, red);
            const float     rn     = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(ss, static_cast<float>(D)), eps)));
            const uint16_t* nw     = (r == 0u) ? nw0 : nw1;
            uint16_t*       o      = ((r == 0u) ? out0 : out1) + ub;
#pragma unroll
            for (uint32_t j = 0u; j < kWideFusedChunks; ++j) {
                const uint32_t i = tid + 256u * j;
                if (i >= n8) continue;
                float w[8];
                unpack8(reinterpret_cast<const uint4*>(nw)[i], w);
                float y[8];
#pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) y[e] = __fmul_rn(__fmul_rn(mix[r][j][e], rn), w[e]);
                const uint4 ov = make_uint4(bf_pack2(y[0], y[1]), bf_pack2(y[2], y[3]),
                                            bf_pack2(y[4], y[5]), bf_pack2(y[6], y[7]));
                reinterpret_cast<uint4*>(o)[i] = ov;
                if constexpr (kNR >= 2u) {
                    if (r == 0u && chain1 != 0u) unpack8(ov, mix[1][j]);
                }
            }
        }
    }
}

// =====================================================================================================================
// 2. Trunk norms (warp / row for dim <= 256, else block / row). Every element is read and written by the same thread,
//    so x and y may alias.
// =====================================================================================================================
template <bool kBlock>
__device__ __forceinline__ float row_sum(float v, float* red) {
    if constexpr (kBlock) {
        return block256_sum(v, red);
    } else {
        (void)red;
        return warp32_sum(v);
    }
}

template <bool kBlock>
__launch_bounds__(256)
__global__ void nc_rmsnorm(const uint16_t* x, const uint16_t* __restrict__ w, uint16_t* y,
                           uint32_t T, uint32_t D, float eps) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaTriggerProgrammaticLaunchCompletion(); // PDL: a dependent GEMV may launch; it syncs before reading
#endif
    __shared__ float red[8];
    const uint32_t row = kBlock ? blockIdx.x : (blockIdx.x * 8u + (threadIdx.x >> 5));
    if (row >= T) return;  // block-uniform (kBlock) / warp-uniform (no barriers)
    const uint32_t i0   = kBlock ? threadIdx.x : (threadIdx.x & 31u);
    const uint32_t step = kBlock ? 256u : 32u;
    const uint64_t base = uint64_t(row) * D;

    float ss = 0.0f;
    for (uint32_t d = i0; d < D; d += step) {
        const float v = bf2f(x[base + d]);
        ss            = __fmaf_rn(v, v, ss);
    }
    ss            = row_sum<kBlock>(ss, red);
    const float r = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(ss, static_cast<float>(D)), eps)));
    for (uint32_t d = i0; d < D; d += step) {
        const float v = bf2f(x[base + d]);
        y[base + d]   = f2bf_rne(__fmul_rn(__fmul_rn(v, r), bf2f(w[d])));
    }
}

template <bool kBlock>
__launch_bounds__(256)
__global__ void nc_layernorm(const uint16_t* x, const uint16_t* __restrict__ w,
                             const uint16_t* __restrict__ b, uint16_t* y, uint32_t T,
                             uint32_t D, float eps) {
    __shared__ float red[8];
    const uint32_t row = kBlock ? blockIdx.x : (blockIdx.x * 8u + (threadIdx.x >> 5));
    if (row >= T) return;  // block-uniform (kBlock) / warp-uniform (no barriers)
    const uint32_t i0   = kBlock ? threadIdx.x : (threadIdx.x & 31u);
    const uint32_t step = kBlock ? 256u : 32u;
    const uint64_t base = uint64_t(row) * D;

    float sx = 0.0f;
    for (uint32_t d = i0; d < D; d += step) sx = __fadd_rn(sx, bf2f(x[base + d]));
    sx               = row_sum<kBlock>(sx, red);
    const float mean = __fdiv_rn(sx, static_cast<float>(D));

    float ss = 0.0f;
    for (uint32_t d = i0; d < D; d += step) {
        const float c = __fsub_rn(bf2f(x[base + d]), mean);
        ss            = __fmaf_rn(c, c, ss);
    }
    ss               = row_sum<kBlock>(ss, red);
    const float rstd = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(ss, static_cast<float>(D)), eps)));

    for (uint32_t d = i0; d < D; d += step) {
        const float n = __fmul_rn(__fsub_rn(bf2f(x[base + d]), mean), rstd);
        const float o = __fmul_rn(n, bf2f(w[d]));
        y[base + d]   = f2bf_rne(__fadd_rn(o, bf2f(b[d])));
    }
}

// =====================================================================================================================
// 3. TP vocab-sharded embedding gather (block / token)
// =====================================================================================================================
template <bool kVec8>
__launch_bounds__(256)
__global__ void nc_embed_gather_tp(const int32_t* __restrict__ tok_ids,
                                   const uint16_t* __restrict__ embed,
                                   uint16_t* __restrict__ out, uint32_t T, uint32_t D,
                                   uint32_t vocab_begin, uint32_t vocab_end) {
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    const int64_t   tok   = tok_ids[t];
    const bool      local = tok >= int64_t(vocab_begin) && tok < int64_t(vocab_end);
    const uint16_t* src   = embed + (local ? uint64_t(tok - int64_t(vocab_begin)) * D : 0u);
    uint16_t*       dst   = out + uint64_t(t) * D;
    if constexpr (kVec8) {
        const uint32_t n8 = D >> 3;
        for (uint32_t i = threadIdx.x; i < n8; i += 256u) {
            reinterpret_cast<uint4*>(dst)[i] = local ? reinterpret_cast<const uint4*>(src)[i] : make_uint4(0u, 0u, 0u, 0u);
        }
    } else {
        for (uint32_t d = threadIdx.x; d < D; d += 256u) dst[d] = local ? src[d] : uint16_t(0u);
    }
}

// =====================================================================================================================
// 3b. GDP q | k | v pack / split (block / token, bit-exact copies, no SMEM, no barriers).
// =====================================================================================================================
template <bool kVec8>
__device__ __forceinline__ void nc_copy_row(const uint16_t* __restrict__ src, uint16_t* __restrict__ dst, uint32_t n) {
    if constexpr (kVec8) {
        const uint32_t n8 = n >> 3;
        for (uint32_t i = threadIdx.x; i < n8; i += 256u) {
            reinterpret_cast<uint4*>(dst)[i] = reinterpret_cast<const uint4*>(src)[i];
        }
    } else {
        for (uint32_t i = threadIdx.x; i < n; i += 256u) dst[i] = src[i];
    }
}

template <bool kVec8>
__launch_bounds__(256)
__global__ void nc_pack_qkv(const uint16_t* __restrict__ q, const uint16_t* __restrict__ k,
                            const uint16_t* __restrict__ v, uint16_t* __restrict__ out,
                            uint32_t T, uint32_t qd, uint32_t kd, uint32_t vd) {
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    const uint64_t C   = uint64_t(qd) + kd + vd;
    uint16_t*      row = out + uint64_t(t) * C;
    nc_copy_row<kVec8>(q + uint64_t(t) * qd, row, qd);
    nc_copy_row<kVec8>(k + uint64_t(t) * kd, row + qd, kd);
    nc_copy_row<kVec8>(v + uint64_t(t) * vd, row + qd + kd, vd);
}

template <bool kVec8>
__launch_bounds__(256)
__global__ void nc_split_qkv(const uint16_t* __restrict__ in, uint16_t* __restrict__ q,
                             uint16_t* __restrict__ k, uint16_t* __restrict__ v, uint32_t T,
                             uint32_t qd, uint32_t kd, uint32_t vd) {
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    const uint64_t  C   = uint64_t(qd) + kd + vd;
    const uint16_t* row = in + uint64_t(t) * C;
    nc_copy_row<kVec8>(row, q + uint64_t(t) * qd, qd);
    nc_copy_row<kVec8>(row + qd, k + uint64_t(t) * kd, kd);
    nc_copy_row<kVec8>(row + qd + kd, v + uint64_t(t) * vd, vd);
}

// =====================================================================================================================
// 4a. GDP depthwise causal conv1d (K = 4) + SiLU over packed q|k|v channels.
// Records: BF16 [3, C] = last three raw inputs, oldest first. Weight row [4]: w[0]*x[t-3] .. w[3]*x[t].
// =====================================================================================================================
struct ConvW {
    float w0, w1, w2, w3;
};

__device__ __forceinline__ ConvW conv_weights(const uint16_t* __restrict__ wq, const uint16_t* __restrict__ wk,
                                              const uint16_t* __restrict__ wv, uint32_t c, uint32_t qd, uint32_t kd) {
    const uint16_t* p = (c < qd) ? (wq + uint64_t(c) * kGdpConvK)
                                 : ((c < qd + kd) ? (wk + uint64_t(c - qd) * kGdpConvK)
                                                  : (wv + uint64_t(c - qd - kd) * kGdpConvK));
    ConvW w;
    w.w0 = bf2f(p[0]);
    w.w1 = bf2f(p[1]);
    w.w2 = bf2f(p[2]);
    w.w3 = bf2f(p[3]);
    return w;
}

__device__ __forceinline__ uint16_t conv_step(const ConvW& w, uint16_t h0, uint16_t h1, uint16_t h2, uint16_t xr) {
    float a = __fmul_rn(w.w0, bf2f(h0));
    a       = __fmaf_rn(w.w1, bf2f(h1), a);
    a       = __fmaf_rn(w.w2, bf2f(h2), a);
    a       = __fmaf_rn(w.w3, bf2f(xr), a);
    return f2bf_rne(silu_f32(a));
}

// Conv output destination: packed [T, C] rows (`split == 0`, base = q) or dense q [T, qd] | k [T, kd] | v [T, vd].
struct ConvOut {
    uint16_t* q;
    uint16_t* k;
    uint16_t* v;
    uint32_t  qd, kd, vd;
    uint32_t  split;
};

__device__ __forceinline__ uint16_t* conv_dst(const ConvOut& o, uint64_t t, uint32_t c, uint32_t C) {
    if (o.split == 0u) return o.q + t * C + c;
    if (c < o.qd) return o.q + t * o.qd + c;
    if (c < o.qd + o.kd) return o.k + t * o.kd + (c - o.qd);
    return o.v + t * o.vd + (c - o.qd - o.kd);
}

// Serial (decode / verify / short prefill): grid (ceil(C / 256), num_seqs), thread -> (channel c, sequence).
__launch_bounds__(256)
__global__ void nc_gdp_conv(const uint16_t* __restrict__ in, const uint16_t* __restrict__ wq,
                            const uint16_t* __restrict__ wk, const uint16_t* __restrict__ wv,
                            const ConvOut out, uint16_t* state, uint64_t rec_elems,
                            const int32_t* __restrict__ cu_seqlens,
                            const int32_t* __restrict__ seq_in,
                            const int32_t* __restrict__ tok_out, uint32_t qd, uint32_t kd,
                            uint32_t C) {
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    const uint32_t s = blockIdx.y;
    if (c >= C) return;
    const int32_t t0  = cu_seqlens[s];
    const int32_t t1  = cu_seqlens[s + 1u];
    const int32_t rin = seq_in[s];

    uint16_t h0 = 0u, h1 = 0u, h2 = 0u;  // oldest .. newest
    if (rin >= 0 && t0 < t1) {
        const uint16_t* sp = state + uint64_t(rin) * rec_elems;
        h0                 = sp[c];
        h1                 = sp[C + c];
        h2                 = sp[2u * C + c];
    }
    const ConvW w = conv_weights(wq, wk, wv, c, qd, kd);
    for (int32_t t = t0; t < t1; ++t) {
        const uint16_t xr                 = in[uint64_t(t) * C + c];
        *conv_dst(out, uint64_t(t), c, C) = conv_step(w, h0, h1, h2, xr);
        h0                                = h1;
        h1                                = h2;
        h2                                = xr;
        const int32_t ro                  = tok_out[t];
        if (ro >= 0) {
            uint16_t* op   = state + uint64_t(ro) * rec_elems;
            op[c]          = h0;
            op[C + c]      = h1;
            op[2u * C + c] = h2;
        }
    }
}

// Flattened chunk index g -> (sequence, sequence start, chunk [c0, c1)); false for padding chunks.
__device__ __forceinline__ bool locate_conv_chunk(const int32_t* __restrict__ cu, uint32_t num_seqs, uint32_t g,
                                                  int32_t& s_out, int32_t& t0_out, int32_t& c0_out, int32_t& c1_out) {
    uint32_t acc = 0u;
    for (uint32_t s = 0u; s < num_seqs; ++s) {
        const int32_t  t0  = cu[s];
        const int32_t  t1  = cu[s + 1u];
        const uint32_t len = t1 > t0 ? static_cast<uint32_t>(t1 - t0) : 0u;
        const uint32_t cs  = (len + kConvChunk - 1u) / kConvChunk;
        if (g < acc + cs) {
            const int32_t c0 = t0 + static_cast<int32_t>((g - acc) * kConvChunk);
            const int32_t ce = c0 + static_cast<int32_t>(kConvChunk);
            s_out            = static_cast<int32_t>(s);
            t0_out           = t0;
            c0_out           = c0;
            c1_out           = ce < t1 ? ce : t1;
            return true;
        }
        acc += cs;
    }
    return false;
}

__device__ __forceinline__ void conv_chunk_hist(const uint16_t* __restrict__ in, const uint16_t* state,
                                                uint64_t rec_elems, int32_t rin, int32_t t0, int32_t c0, uint32_t C,
                                                uint32_t c, uint16_t& h0, uint16_t& h1, uint16_t& h2) {
    h0 = 0u;
    h1 = 0u;
    h2 = 0u;
    if (c0 == t0) {
        if (rin >= 0) {
            const uint16_t* sp = state + uint64_t(rin) * rec_elems;
            h0                 = sp[c];
            h1                 = sp[C + c];
            h2                 = sp[2u * C + c];
        }
    } else {
        h0 = in[uint64_t(c0 - 3) * C + c];
        h1 = in[uint64_t(c0 - 2) * C + c];
        h2 = in[uint64_t(c0 - 1) * C + c];
    }
}

// Pass 1 (T >= 64): read-only on state, chunk-parallel over time; bit-identical outputs to nc_gdp_conv.
__launch_bounds__(256)
__global__ void nc_gdp_conv_parallel(const uint16_t* __restrict__ in,
                                     const uint16_t* __restrict__ wq,
                                     const uint16_t* __restrict__ wk,
                                     const uint16_t* __restrict__ wv, const ConvOut out,
                                     const uint16_t* __restrict__ state, uint64_t rec_elems,
                                     const int32_t* __restrict__ cu_seqlens, uint32_t num_seqs,
                                     const int32_t* __restrict__ seq_in, uint32_t qd,
                                     uint32_t kd, uint32_t C) {
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    if (c >= C) return;
    int32_t s = 0, t0 = 0, c0 = 0, c1 = 0;
    if (!locate_conv_chunk(cu_seqlens, num_seqs, blockIdx.y, s, t0, c0, c1)) return;
    uint16_t h0, h1, h2;
    conv_chunk_hist(in, state, rec_elems, seq_in[s], t0, c0, C, c, h0, h1, h2);
    const ConvW w = conv_weights(wq, wk, wv, c, qd, kd);
    for (int32_t t = c0; t < c1; ++t) {
        const uint16_t xr                 = in[uint64_t(t) * C + c];
        *conv_dst(out, uint64_t(t), c, C) = conv_step(w, h0, h1, h2, xr);
        h0                                = h1;
        h1                                = h2;
        h2                                = xr;
    }
}

__device__ __forceinline__ uint32_t conv_step_pair(uint2 w_a, uint2 w_b, uint32_t h0, uint32_t h1, uint32_t h2,
                                                   uint32_t xr) {
    ConvW wa{bf2f(static_cast<uint16_t>(w_a.x & 0xFFFFu)), bf2f(static_cast<uint16_t>(w_a.x >> 16)),
             bf2f(static_cast<uint16_t>(w_a.y & 0xFFFFu)), bf2f(static_cast<uint16_t>(w_a.y >> 16))};
    ConvW wb{bf2f(static_cast<uint16_t>(w_b.x & 0xFFFFu)), bf2f(static_cast<uint16_t>(w_b.x >> 16)),
             bf2f(static_cast<uint16_t>(w_b.y & 0xFFFFu)), bf2f(static_cast<uint16_t>(w_b.y >> 16))};
    const uint32_t y0 = conv_step(wa, static_cast<uint16_t>(h0 & 0xFFFFu), static_cast<uint16_t>(h1 & 0xFFFFu),
                                  static_cast<uint16_t>(h2 & 0xFFFFu), static_cast<uint16_t>(xr & 0xFFFFu));
    const uint32_t y1 = conv_step(wb, static_cast<uint16_t>(h0 >> 16), static_cast<uint16_t>(h1 >> 16),
                                  static_cast<uint16_t>(h2 >> 16), static_cast<uint16_t>(xr >> 16));
    return y0 | (y1 << 16);
}

// Wave 10 Pass 1 (T >= 64, 16 B aligned dims % 8 == 0): 8 channels / thread with coalesced uint4 loads & stores
// and hoisted destination pointer (0-bit identical to nc_gdp_conv_parallel; STACK:0 LOCAL:0).
__launch_bounds__(256)
__global__ void nc_gdp_conv_parallel_vec8(const uint4* __restrict__ in, const uint2* __restrict__ wq,
                                          const uint2* __restrict__ wk, const uint2* __restrict__ wv,
                                          const ConvOut out, const uint4* __restrict__ state, uint64_t rec_v8,
                                          const int32_t* __restrict__ cu_seqlens, uint32_t num_seqs,
                                          const int32_t* __restrict__ seq_in, uint32_t qd8, uint32_t kd8,
                                          uint32_t C8) {
    const uint32_t c8 = blockIdx.x * 256u + threadIdx.x;
    if (c8 >= C8) return;
    int32_t s = 0, t0 = 0, c0 = 0, c1 = 0;
    if (!locate_conv_chunk(cu_seqlens, num_seqs, blockIdx.y, s, t0, c0, c1)) return;

    uint4 h0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 h1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 h2 = make_uint4(0u, 0u, 0u, 0u);
    if (c0 == t0) {
        const int32_t rin = seq_in[s];
        if (rin >= 0) {
            const uint4* sp = state + uint64_t(rin) * rec_v8;
            h0              = __ldg(sp + c8);
            h1              = __ldg(sp + C8 + c8);
            h2              = __ldg(sp + 2u * C8 + c8);
        }
    } else {
        h0 = __ldg(in + uint64_t(c0 - 3) * C8 + c8);
        h1 = __ldg(in + uint64_t(c0 - 2) * C8 + c8);
        h2 = __ldg(in + uint64_t(c0 - 1) * C8 + c8);
    }

    const uint2* wp = (c8 < qd8) ? (wq + uint64_t(c8) * 8u)
                                 : ((c8 < qd8 + kd8) ? (wk + uint64_t(c8 - qd8) * 8u)
                                                     : (wv + uint64_t(c8 - qd8 - kd8) * 8u));
    const uint2  w0 = __ldg(wp + 0u);
    const uint2  w1 = __ldg(wp + 1u);
    const uint2  w2 = __ldg(wp + 2u);
    const uint2  w3 = __ldg(wp + 3u);
    const uint2  w4 = __ldg(wp + 4u);
    const uint2  w5 = __ldg(wp + 5u);
    const uint2  w6 = __ldg(wp + 6u);
    const uint2  w7 = __ldg(wp + 7u);

    uint4*   dst_base   = nullptr;
    uint64_t dst_stride = 0u;
    if (out.split == 0u) {
        dst_base   = reinterpret_cast<uint4*>(out.q) + c8;
        dst_stride = C8;
    } else if (c8 < qd8) {
        dst_base   = reinterpret_cast<uint4*>(out.q) + c8;
        dst_stride = qd8;
    } else if (c8 < qd8 + kd8) {
        dst_base   = reinterpret_cast<uint4*>(out.k) + (c8 - qd8);
        dst_stride = kd8;
    } else {
        dst_base   = reinterpret_cast<uint4*>(out.v) + (c8 - qd8 - kd8);
        dst_stride = out.vd >> 3;
    }

    for (int32_t t = c0; t < c1; ++t) {
        const uint4 xr = __ldg(in + uint64_t(t) * C8 + c8);
        uint4       yo;
        yo.x                                = conv_step_pair(w0, w1, h0.x, h1.x, h2.x, xr.x);
        yo.y                                = conv_step_pair(w2, w3, h0.y, h1.y, h2.y, xr.y);
        yo.z                                = conv_step_pair(w4, w5, h0.z, h1.z, h2.z, xr.z);
        yo.w                                = conv_step_pair(w6, w7, h0.w, h1.w, h2.w, xr.w);
        dst_base[uint64_t(t) * dst_stride]  = yo;
        h0                                  = h1;
        h1                                  = h2;
        h2                                  = xr;
    }
}

// Pass 2 (T >= 64): persist trailing 3 raw inputs for every tok_out[t] >= 0. Lanes with c >= C stay in the loop
// to participate in __ballot_sync(kFullMask, ...) while skipping memory traffic.
__launch_bounds__(256)
__global__ void nc_gdp_conv_state_update(const uint16_t* __restrict__ in, uint16_t* state,
                                         uint64_t rec_elems,
                                         const int32_t* __restrict__ cu_seqlens,
                                         const int32_t* __restrict__ seq_in,
                                         const int32_t* __restrict__ tok_out, uint32_t C) {
    const uint32_t c      = blockIdx.x * 256u + threadIdx.x;
    const uint32_t lane   = threadIdx.x & 31u;
    const uint32_t s      = blockIdx.y;
    const int32_t  t0     = cu_seqlens[s];
    const int32_t  t1     = cu_seqlens[s + 1u];
    const bool     active = c < C;
    if (t0 >= t1) return;  // block-uniform
    const int32_t rin = seq_in[s];
    uint16_t      r1 = 0u, r2 = 0u;  // record rows 1, 2 = raw inputs at t0 - 2, t0 - 1
    if (active && rin >= 0) {
        const uint16_t* sp = state + uint64_t(rin) * rec_elems;
        r1                 = sp[C + c];
        r2                 = sp[2u * C + c];
    }
    for (int32_t tb = t0; tb < t1; tb += 32) {
        const int32_t tl   = tb + static_cast<int32_t>(lane);
        const bool    wr   = (tl < t1) && (tok_out[tl] >= 0);
        uint32_t      mask = __ballot_sync(kFullMask, wr ? 1 : 0);  // warp-uniform
        while (mask != 0u) {
            const int32_t bit = __ffs(static_cast<int>(mask)) - 1;
            const int32_t t   = tb + bit;
            mask &= mask - 1u;
            if (!active) continue;
            const int32_t  ro = tok_out[t];
            const uint16_t h2 = in[uint64_t(t) * C + c];
            const uint16_t h1 = (t - 1 >= t0) ? in[uint64_t(t - 1) * C + c] : r2;
            const uint16_t h0 = (t - 2 >= t0) ? in[uint64_t(t - 2) * C + c] : ((t - 2 == t0 - 1) ? r2 : r1);
            uint16_t*      op = state + uint64_t(ro) * rec_elems;
            op[c]             = h0;
            op[C + c]         = h1;
            op[2u * C + c]    = h2;
        }
    }
}

// =====================================================================================================================
// 4b. Rank-HR Householder Gated Delta Product step.
//     Eight 32-thread blocks per (seq, head) -> 8 rows per warp, 4 lanes per row (quad), 32 FP32 state elements per
//     thread kept 100% in registers (`float s[32]`, compile-time unrolled indices only => STACK:0 LOCAL:0). Zero SMEM,
//     zero barriers.
// =====================================================================================================================
__device__ __forceinline__ void load_bf32(const uint16_t* __restrict__ p, uint32_t (&w)[16]) {
    const uint4* p4 = reinterpret_cast<const uint4*>(p);
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const uint4 a  = p4[i];
        w[4u * i + 0u] = a.x;
        w[4u * i + 1u] = a.y;
        w[4u * i + 2u] = a.z;
        w[4u * i + 3u] = a.w;
    }
}

// Element j (compile-time constant after unrolling) of a 16-word BF16 pack.
__device__ __forceinline__ float bf_elem(const uint32_t (&w)[16], uint32_t j) {
    return (j & 1u) ? bf_hi(w[j >> 1]) : bf_lo(w[j >> 1]);
}

// 1 / sqrtf(sum(x^2) + eps) over the quad's 128 elements (per-thread 32-term fmaf chain, then quad butterfly).
__device__ __forceinline__ float quad_l2_rnorm(const uint32_t (&w)[16], float eps) {
    float ss = 0.0f;
#pragma unroll
    for (uint32_t j = 0u; j < 32u; ++j) {
        const float x = bf_elem(w, j);
        ss            = __fmaf_rn(x, x, ss);
    }
    ss = quad_sum(ss);
    return __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(ss, eps)));
}

constexpr uint32_t kGdpRowGroups = 8u;

template <uint32_t kHr, uint32_t kRG>
__launch_bounds__(256 / kRG)
__global__ void nc_gdp_householder(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const uint16_t* __restrict__ decay, const uint16_t* __restrict__ beta, const float* __restrict__ a_log,
    const float* __restrict__ dt_bias, float* state, uint64_t rec_f32, const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ seq_in, const int32_t* __restrict__ tok_out, uint16_t* __restrict__ out, uint32_t nh,
    float eps) {
    static_assert(kHr >= 1u && kHr <= kGdpMaxHr, "num_householder must be in [1, 3]");
    static_assert(kGdpDv % kRG == 0u && (kGdpDv / kRG) * 4u >= 32u, "row groups must keep >= 1 full warp");
    const uint32_t h  = blockIdx.x / kRG;
    const uint32_t rg = blockIdx.x - h * kRG;
    if (h >= nh) return;
    const uint32_t sq = blockIdx.y;
    const int32_t  t0 = cu_seqlens[sq];
    const int32_t  t1 = cu_seqlens[sq + 1u];
    if (t0 >= t1) return;

    const uint32_t tid  = threadIdx.x;
    const uint32_t vr   = rg * (kGdpDv / kRG) + (tid >> 2);  // state row (v index), 0..63
    const uint32_t kc   = (tid & 3u) * 32u;                  // first k column of this thread's segment
    const uint64_t soff = (uint64_t(h) * kGdpDv + vr) * kGdpDk + kc;
    const int32_t  rin  = seq_in[sq];

    float s[32];
    if (rin >= 0) {
        const float4* sp = reinterpret_cast<const float4*>(state + uint64_t(rin) * rec_f32 + soff);
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            const float4 a = sp[i];
            s[4u * i + 0u] = a.x;
            s[4u * i + 1u] = a.y;
            s[4u * i + 2u] = a.z;
            s[4u * i + 3u] = a.w;
        }
    } else {
#pragma unroll
        for (uint32_t j = 0u; j < 32u; ++j) s[j] = 0.0f;
    }

    const float neg_a = -expf(a_log[h]);
    const float dtb   = dt_bias[h];

    for (int32_t t = t0; t < t1; ++t) {
        const uint64_t th = uint64_t(t) * nh + h;
        const float    ld = __fmul_rn(neg_a, softplus_f32(__fadd_rn(bf2f(decay[th]), dtb)));
        const float    eg = expf(ld);

#pragma unroll
        for (uint32_t r = 0u; r < kHr; ++r) {
            const uint64_t thr = th * kHr + r;
            uint32_t       kw[16];
            load_bf32(k + thr * kGdpDk + kc, kw);
            const float vt = bf2f(v[thr * kGdpDv + vr]);
            const float bt = sigmoid_f32(bf2f(beta[thr]));
            const float rk = quad_l2_rnorm(kw, eps);

            if (r == 0u) {
#pragma unroll
                for (uint32_t j = 0u; j < 32u; ++j) s[j] = __fmul_rn(s[j], eg);
            }
            float vp = 0.0f;
#pragma unroll
            for (uint32_t j = 0u; j < 32u; ++j) vp = __fmaf_rn(s[j], __fmul_rn(bf_elem(kw, j), rk), vp);
            vp                = quad_sum(vp);
            const float delta = __fmul_rn(bt, __fsub_rn(vt, vp));
#pragma unroll
            for (uint32_t j = 0u; j < 32u; ++j) s[j] = __fmaf_rn(__fmul_rn(bf_elem(kw, j), rk), delta, s[j]);
        }

        uint32_t qw[16];
        load_bf32(q + th * kGdpDk + kc, qw);
        const float rq = quad_l2_rnorm(qw, eps);
        float       o  = 0.0f;
#pragma unroll
        for (uint32_t j = 0u; j < 32u; ++j) {
            o = __fmaf_rn(s[j], __fmul_rn(__fmul_rn(bf_elem(qw, j), rq), kInvSqrtDk), o);
        }
        o = quad_sum(o);
        if ((tid & 3u) == 0u) out[th * kGdpDv + vr] = f2bf_rne(o);

        const int32_t ro = tok_out[t];
        if (ro >= 0) {
            float4* dp = reinterpret_cast<float4*>(state + uint64_t(ro) * rec_f32 + soff);
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                dp[i] = make_float4(s[4u * i + 0u], s[4u * i + 1u], s[4u * i + 2u], s[4u * i + 3u]);
            }
        }
    }
}

// =====================================================================================================================
// 4c. Gated RMSNorm (norm_before_gate = False): one warp per (token, head) group, 8 groups per block, no barriers.
// =====================================================================================================================
__launch_bounds__(256)
__global__ void nc_gdp_gated_rmsnorm(const uint16_t* x, const uint16_t* __restrict__ gate,
                                     const uint16_t* __restrict__ w, uint16_t* y,
                                     uint64_t groups, uint32_t nh, uint32_t hd, float eps,
                                     uint32_t w_per_channel) {
    const uint64_t g = uint64_t(blockIdx.x) * 8u + (threadIdx.x >> 5);
    if (g >= groups) return;  // warp-uniform
    const uint32_t lane  = threadIdx.x & 31u;
    const uint64_t base  = g * hd;
    const uint64_t wbase = w_per_channel ? uint64_t(g % nh) * hd : 0u;

    float ss = 0.0f;
    for (uint32_t c = lane; c < hd; c += 32u) {
        const float gv = __fmul_rn(bf2f(x[base + c]), silu_f32(bf2f(gate[base + c])));
        ss             = __fmaf_rn(gv, gv, ss);
    }
    ss            = warp32_sum(ss);
    const float r = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(ss, static_cast<float>(hd)), eps)));
    for (uint32_t c = lane; c < hd; c += 32u) {
        const float gv = __fmul_rn(bf2f(x[base + c]), silu_f32(bf2f(gate[base + c])));
        y[base + c]    = f2bf_rne(__fmul_rn(__fmul_rn(gv, r), bf2f(w[wbase + c])));
    }
}

// =====================================================================================================================
// Host helpers
// =====================================================================================================================
Status cuda_err(cudaError_t err, const char* op) {
    if (err == cudaSuccess) return Status::Ok();
    return Status::Err(err == cudaErrorMemoryAllocation ? ErrorCode::OutOfMemory : ErrorCode::BackendError,
                       std::string(op) + " failed: " + cudaGetErrorString(err));
}

Status bad(const char* what) {
    return Status::Err(ErrorCode::InvalidArgument, std::string("nc_wide_gdp: ") + what);
}

bool fits(const BufferView& v, uint64_t bytes) noexcept { return v.valid() && v.size >= bytes; }
bool aligned16(uint64_t addr) noexcept { return (addr & 15u) == 0u; }
bool finite_f32(float x) noexcept { return std::isfinite(x); }

// Vectorized fused wide-residual path: D % 8 == 0, D <= 4096, every address 16 B aligned (0 allowed).
bool wide_vec_ok(uint32_t D, std::initializer_list<uint64_t> addrs) noexcept {
    if (D == 0u || (D & 7u) != 0u || D > kWideFusedMaxD) return false;
    for (uint64_t a : addrs) {
        if (!aligned16(a)) return false;
    }
    return true;
}

bool overlap(const BufferView& a, uint64_t abytes, const BufferView& b, uint64_t bbytes) noexcept {
    if (!a.valid() || !b.valid() || abytes == 0u || bbytes == 0u) return false;
    const uint64_t a0 = a.dev_addr;
    const uint64_t b0 = b.dev_addr;
    return a0 < b0 + bbytes && b0 < a0 + abytes;
}

cudaStream_t native_stream(CudaStream& stream) noexcept {
    return static_cast<cudaStream_t>(stream.raw_stream());
}

Status check_state(const SlotStateView& sv, uint64_t rec_bytes, uint64_t align) {
    if (!sv.base.valid()) return bad("state base is invalid");
    if ((sv.base.dev_addr & (align - 1u)) != 0u) return bad("state base unaligned");
    if (sv.stride_bytes < rec_bytes || (sv.stride_bytes % align) != 0u) return bad("state stride too small / unaligned");
    if (sv.base.size < rec_bytes) return bad("state view too small");
    return Status::Ok();
}

Status check_ragged(const BufferView& cu, const BufferView& seq_in, const BufferView& tok_out, uint32_t num_tokens,
                    uint32_t num_seqs) {
    if (num_seqs == 0u || num_seqs > kMaxGridY) return bad("num_seqs must be in [1, 65535]");
    if (num_tokens > static_cast<uint32_t>(INT32_MAX)) return bad("num_tokens exceeds INT32_MAX");
    if (!fits(cu, uint64_t(num_seqs + 1u) * 4u)) return bad("cu_seqlens too small");
    if (!fits(seq_in, uint64_t(num_seqs) * 4u)) return bad("seq_state_in too small");
    if (!fits(tok_out, uint64_t(num_tokens) * 4u)) return bad("tok_state_out too small");
    return Status::Ok();
}

Status gdp_conv_impl(CudaStream& stream, BufferView in_qkv_bf16, BufferView w_q_bf16, BufferView w_k_bf16,
                     BufferView w_v_bf16, const ConvOut& out, SlotStateView conv_state, BufferView cu_seqlens_i32,
                     BufferView seq_state_in_i32, BufferView tok_state_out_i32, uint32_t num_tokens, uint32_t num_seqs,
                     uint32_t q_dim, uint32_t k_dim, uint32_t v_dim, uint32_t C) {
    Status s = check_ragged(cu_seqlens_i32, seq_state_in_i32, tok_state_out_i32, num_tokens, num_seqs);
    if (!s.ok()) return s;
    if (!fits(w_q_bf16, uint64_t(q_dim) * kGdpConvK * 2u) ||
        !fits(w_k_bf16, uint64_t(k_dim) * kGdpConvK * 2u) ||
        !fits(w_v_bf16, uint64_t(v_dim) * kGdpConvK * 2u)) {
        return bad("gdp_conv: conv weights too small");
    }
    s = check_state(conv_state, uint64_t(kGdpConvK - 1u) * C * 2u, 2u);
    if (!s.ok()) return s;

    const cudaStream_t st  = native_stream(stream);
    const auto*        ip  = in_qkv_bf16.dev_ptr<const uint16_t>();
    const auto*        wq  = w_q_bf16.dev_ptr<const uint16_t>();
    const auto*        wk  = w_k_bf16.dev_ptr<const uint16_t>();
    const auto*        wv  = w_v_bf16.dev_ptr<const uint16_t>();
    auto*              stp = conv_state.base.dev_ptr<uint16_t>();
    const uint64_t     rec = conv_state.stride_bytes / 2u;
    const auto*        cu  = cu_seqlens_i32.dev_ptr<const int32_t>();
    const auto*        sin = seq_state_in_i32.dev_ptr<const int32_t>();
    const auto*        tot = tok_state_out_i32.dev_ptr<const int32_t>();
    const uint32_t     gc  = (C + 255u) / 256u;

    const uint64_t max_chunks = (uint64_t(num_tokens) + kConvChunk - 1u) / kConvChunk + num_seqs;
    if (num_tokens >= 64u && max_chunks <= kMaxGridY) {
        const uint32_t gy = static_cast<uint32_t>(max_chunks);
        const bool out_al16 =
            ((reinterpret_cast<uintptr_t>(out.q) & 15u) == 0u) &&
            (out.split == 0u || (((reinterpret_cast<uintptr_t>(out.k) & 15u) == 0u) &&
                                 ((reinterpret_cast<uintptr_t>(out.v) & 15u) == 0u)));
        const bool use_vec8 = nc_gdp_w10_opt_enabled() && ((C & 7u) == 0u) && ((q_dim & 7u) == 0u) &&
                              ((k_dim & 7u) == 0u) && ((v_dim & 7u) == 0u) && ((in_qkv_bf16.dev_addr & 15u) == 0u) &&
                              out_al16 && ((conv_state.base.dev_addr & 15u) == 0u) &&
                              ((conv_state.stride_bytes & 15u) == 0u) && ((w_q_bf16.dev_addr & 7u) == 0u) &&
                              ((w_k_bf16.dev_addr & 7u) == 0u) && ((w_v_bf16.dev_addr & 7u) == 0u);
        // Pass 1 never writes state; pass 2 (stream-ordered after it) is the only state writer.
        if (use_vec8) {
            const uint32_t C8  = C >> 3;
            const uint32_t gc8 = (C8 + 255u) / 256u;
            nc_gdp_conv_parallel_vec8<<<dim3(gc8, gy), dim3(256), 0, st>>>(
                reinterpret_cast<const uint4*>(ip), reinterpret_cast<const uint2*>(wq),
                reinterpret_cast<const uint2*>(wk), reinterpret_cast<const uint2*>(wv), out,
                reinterpret_cast<const uint4*>(stp), conv_state.stride_bytes / 16u, cu, num_seqs, sin, q_dim >> 3,
                k_dim >> 3, C8);
        } else {
            nc_gdp_conv_parallel<<<dim3(gc, gy), dim3(256), 0, st>>>(
                ip, wq, wk, wv, out, static_cast<const uint16_t*>(stp), rec, cu, num_seqs, sin, q_dim, k_dim, C);
        }
        s = cuda_err(cudaGetLastError(), "launch_gdp_conv1d_silu(parallel)");
        if (!s.ok()) return s;
        nc_gdp_conv_state_update<<<dim3(gc, num_seqs), dim3(256), 0, st>>>(ip, stp, rec, cu, sin, tot, C);
        return cuda_err(cudaGetLastError(), "launch_gdp_conv1d_silu(state_update)");
    }
    nc_gdp_conv<<<dim3(gc, num_seqs), dim3(256), 0, st>>>(ip, wq, wk, wv, out, stp, rec, cu, sin, tot, q_dim, k_dim, C);
    return cuda_err(cudaGetLastError(), "launch_gdp_conv1d_silu");
}

std::atomic<int> g_nc_gdp_w10_opt_override{-1};

bool nc_gdp_w10_opt_env() noexcept {
    static const bool on = []() {
        const char* off = std::getenv("STATOR_NO_NC_W10_GDP_OPT");
        if (off != nullptr && off[0] != '\0' && std::strcmp(off, "0") != 0) return false;
        const char* e = std::getenv("STATOR_NC_W10_GDP_OPT");
        return e != nullptr && e[0] != '\0' && std::strcmp(e, "0") != 0;
    }();
    return on;
}

} // namespace

bool nc_gdp_w10_opt_enabled() noexcept {
    const int ov = g_nc_gdp_w10_opt_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    return nc_gdp_w10_opt_env();
}

void nc_set_gdp_w10_opt_override_for_test(int mode) noexcept {
    g_nc_gdp_w10_opt_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

// =====================================================================================================================
// 1. Wide residual launchers
// =====================================================================================================================
Status launch_wide_residual_init(CudaStream& stream, BufferView embed_bf16, BufferView streams_bf16,
                                 uint32_t num_tokens, uint32_t num_streams, uint32_t hidden_size) {
    if (num_tokens == 0u) return Status::Ok();
    if (num_streams == 0u || hidden_size == 0u) return bad("wide_init: num_streams / hidden_size == 0");
    if (num_tokens > kMaxGridX) return bad("wide_init: num_tokens exceeds grid");
    const uint64_t row = uint64_t(num_tokens) * hidden_size * 2u;
    if (!fits(embed_bf16, row)) return bad("wide_init: embed too small");
    if (!fits(streams_bf16, row * num_streams)) return bad("wide_init: streams too small");
    if (overlap(embed_bf16, row, streams_bf16, row * num_streams)) return bad("wide_init: embed and streams overlap");
    const bool  vec8 = (hidden_size & 7u) == 0u && aligned16(embed_bf16.dev_addr) && aligned16(streams_bf16.dev_addr);
    const auto* src  = embed_bf16.dev_ptr<const uint16_t>();
    auto*       dst  = streams_bf16.dev_ptr<uint16_t>();
    const cudaStream_t st = native_stream(stream);
    if (vec8) {
        nc_wide_init<true><<<dim3(num_tokens), dim3(256), 0, st>>>(src, dst, num_tokens, num_streams, hidden_size);
    } else {
        nc_wide_init<false><<<dim3(num_tokens), dim3(256), 0, st>>>(src, dst, num_tokens, num_streams, hidden_size);
    }
    return cuda_err(cudaGetLastError(), "launch_wide_residual_init");
}

Status launch_wide_residual_read_rmsnorm(CudaStream& stream, BufferView streams_bf16, BufferView read_logit_f32,
                                         BufferView norm_w_bf16, BufferView out_bf16, uint32_t num_tokens,
                                         uint32_t num_streams, uint32_t hidden_size, float eps) {
    if (num_tokens == 0u) return Status::Ok();
    if (num_streams == 0u || num_streams > kMaxStreams) return bad("wide_read: num_streams must be in [1, 8]");
    if (hidden_size == 0u) return bad("wide_read: hidden_size == 0");
    if (num_tokens > kMaxGridX) return bad("wide_read: num_tokens exceeds grid");
    if (!(eps > 0.0f) || !finite_f32(eps)) return bad("wide_read: eps must be finite and > 0");
    const uint64_t row = uint64_t(num_tokens) * hidden_size * 2u;
    if (!fits(streams_bf16, row * num_streams)) return bad("wide_read: streams too small");
    if (!fits(read_logit_f32, uint64_t(num_streams) * 4u)) return bad("wide_read: read_logit too small");
    if (!fits(norm_w_bf16, uint64_t(hidden_size) * 2u)) return bad("wide_read: norm_w too small");
    if (!fits(out_bf16, row)) return bad("wide_read: out too small");
    if (overlap(streams_bf16, row * num_streams, out_bf16, row)) return bad("wide_read: out overlaps streams");
    const cudaStream_t st = native_stream(stream);
    if (wide_vec_ok(hidden_size, {streams_bf16.dev_addr, norm_w_bf16.dev_addr, out_bf16.dev_addr})) {
        nc_wide_fused<false, 1u><<<dim3(num_tokens), dim3(256), 0, st>>>(
            streams_bf16.dev_ptr<uint16_t>(), nullptr, nullptr, nullptr, nullptr, 0.0f,
            read_logit_f32.dev_ptr<const float>(), norm_w_bf16.dev_ptr<const uint16_t>(),
            out_bf16.dev_ptr<uint16_t>(), nullptr, nullptr, nullptr, num_tokens, num_streams, hidden_size, eps, 0u);
        return cuda_err(cudaGetLastError(), "launch_wide_residual_read_rmsnorm");
    }
    nc_wide_read_rmsnorm<<<dim3(num_tokens), dim3(256), 0, st>>>(
        streams_bf16.dev_ptr<const uint16_t>(), read_logit_f32.dev_ptr<const float>(),
        norm_w_bf16.dev_ptr<const uint16_t>(), out_bf16.dev_ptr<uint16_t>(), num_tokens, num_streams, hidden_size, eps);
    return cuda_err(cudaGetLastError(), "launch_wide_residual_read_rmsnorm");
}

Status launch_wide_residual_write(CudaStream& stream, BufferView streams_bf16, BufferView update_bf16,
                                  BufferView extra_update_bf16, BufferView write_logit_f32,
                                  BufferView retention_logit_f32, float max_forget, uint32_t num_tokens,
                                  uint32_t num_streams, uint32_t hidden_size) {
    if (num_tokens == 0u) return Status::Ok();
    if (num_streams == 0u || num_streams > kMaxStreams) return bad("wide_write: num_streams must be in [1, 8]");
    if (hidden_size == 0u) return bad("wide_write: hidden_size == 0");
    if (num_tokens > kMaxGridX) return bad("wide_write: num_tokens exceeds grid");
    if (!finite_f32(max_forget) || max_forget < 0.0f || max_forget > 1.0f) {
        return bad("wide_write: max_forget must be in [0, 1]");
    }
    const uint64_t row = uint64_t(num_tokens) * hidden_size * 2u;
    if (!fits(streams_bf16, row * num_streams)) return bad("wide_write: streams too small");
    if (!fits(update_bf16, row)) return bad("wide_write: update too small");
    const bool has_extra = extra_update_bf16.dev_addr != 0u;
    if (has_extra && !fits(extra_update_bf16, row)) return bad("wide_write: extra_update too small");
    if (!fits(write_logit_f32, uint64_t(num_streams) * 4u) ||
        !fits(retention_logit_f32, uint64_t(num_streams) * 4u)) {
        return bad("wide_write: write / retention logits too small");
    }
    if (overlap(streams_bf16, row * num_streams, update_bf16, row) ||
        (has_extra && overlap(streams_bf16, row * num_streams, extra_update_bf16, row))) {
        return bad("wide_write: update / extra_update overlap streams");
    }
    const bool vec8 = (hidden_size & 7u) == 0u && aligned16(streams_bf16.dev_addr) && aligned16(update_bf16.dev_addr) &&
                      (!has_extra || aligned16(extra_update_bf16.dev_addr));
    auto*       sp = streams_bf16.dev_ptr<uint16_t>();
    const auto* up = update_bf16.dev_ptr<const uint16_t>();
    const auto* ep = has_extra ? extra_update_bf16.dev_ptr<const uint16_t>() : nullptr;
    const auto* wl = write_logit_f32.dev_ptr<const float>();
    const auto* rl = retention_logit_f32.dev_ptr<const float>();
    const cudaStream_t st = native_stream(stream);
    if (vec8) {
        nc_wide_write<true><<<dim3(num_tokens), dim3(256), 0, st>>>(
            sp, up, ep, wl, rl, max_forget, num_tokens, num_streams, hidden_size);
    } else {
        nc_wide_write<false><<<dim3(num_tokens), dim3(256), 0, st>>>(
            sp, up, ep, wl, rl, max_forget, num_tokens, num_streams, hidden_size);
    }
    return cuda_err(cudaGetLastError(), "launch_wide_residual_write");
}

Status launch_wide_residual_fused(CudaStream& stream, BufferView streams_bf16, const NcWideWrite* write,
                                  const NcWideRead* reads, uint32_t num_reads, uint32_t num_tokens,
                                  uint32_t num_streams, uint32_t hidden_size, float eps) {
    if (num_tokens == 0u) return Status::Ok();
    if (num_reads > kNcWideMaxReads || (num_reads > 0u && reads == nullptr)) return bad("wide_fused: 0..2 reads");
    if (write == nullptr && num_reads == 0u) return Status::Ok();
    if (num_reads > 0u && reads[0].chain_prev) return bad("wide_fused: only the second read can be chained");
    const bool chain1 = (num_reads == 2u) && reads[1].chain_prev;

    bool vec = wide_vec_ok(hidden_size, {streams_bf16.dev_addr}) && num_streams <= kMaxStreams;
    if (write != nullptr) {
        vec = vec && wide_vec_ok(hidden_size, {write->update.dev_addr}) &&
              (write->extra.dev_addr == 0u || wide_vec_ok(hidden_size, {write->extra.dev_addr}));
    }
    for (uint32_t i = 0u; i < num_reads; ++i) {
        vec = vec && wide_vec_ok(hidden_size, {reads[i].norm_w.dev_addr, reads[i].out.dev_addr});
    }
    if (!vec) {
        if (write != nullptr) {
            Status s = launch_wide_residual_write(stream, streams_bf16, write->update, write->extra,
                                                  write->write_logit, write->retention_logit, write->max_forget,
                                                  num_tokens, num_streams, hidden_size);
            if (!s.ok()) return s;
        }
        for (uint32_t i = 0u; i < num_reads; ++i) {
            Status s = (i == 1u && chain1)
                           ? launch_rmsnorm_bf16(stream, reads[0].out, reads[1].norm_w, reads[1].out, num_tokens,
                                                 hidden_size, eps)
                           : launch_wide_residual_read_rmsnorm(stream, streams_bf16, reads[i].read_logit,
                                                               reads[i].norm_w, reads[i].out, num_tokens, num_streams,
                                                               hidden_size, eps);
            if (!s.ok()) return s;
        }
        return Status::Ok();
    }

    if (num_streams == 0u) return bad("wide_fused: num_streams must be in [1, 8]");
    if (num_tokens > kMaxGridX) return bad("wide_fused: num_tokens exceeds grid");
    if (num_reads > 0u && (!(eps > 0.0f) || !finite_f32(eps))) return bad("wide_fused: eps must be finite and > 0");
    const uint64_t row = uint64_t(num_tokens) * hidden_size * 2u;
    if (!fits(streams_bf16, row * num_streams)) return bad("wide_fused: streams too small");
    if (write != nullptr) {
        if (!finite_f32(write->max_forget) || write->max_forget < 0.0f || write->max_forget > 1.0f) {
            return bad("wide_fused: max_forget must be in [0, 1]");
        }
        if (!fits(write->update, row)) return bad("wide_fused: update too small");
        if (write->extra.dev_addr != 0u && !fits(write->extra, row)) return bad("wide_fused: extra too small");
        if (!fits(write->write_logit, uint64_t(num_streams) * 4u) ||
            !fits(write->retention_logit, uint64_t(num_streams) * 4u)) {
            return bad("wide_fused: write / retention logits too small");
        }
        if (overlap(streams_bf16, row * num_streams, write->update, row) ||
            (write->extra.dev_addr != 0u && overlap(streams_bf16, row * num_streams, write->extra, row))) {
            return bad("wide_fused: update / extra overlap streams");
        }
    }
    for (uint32_t i = 0u; i < num_reads; ++i) {
        if (!(i == 1u && chain1) && !fits(reads[i].read_logit, uint64_t(num_streams) * 4u)) {
            return bad("wide_fused: read_logit too small");
        }
        if (i == 1u && chain1 && overlap(reads[0].out, row, reads[1].out, row)) {
            return bad("wide_fused: chained outputs overlap");
        }
        if (!fits(reads[i].norm_w, uint64_t(hidden_size) * 2u)) return bad("wide_fused: norm_w too small");
        if (!fits(reads[i].out, row)) return bad("wide_fused: out too small");
        if (overlap(streams_bf16, row * num_streams, reads[i].out, row)) return bad("wide_fused: out overlaps streams");
        if (write != nullptr && (overlap(write->update, row, reads[i].out, row) ||
                                 (write->extra.dev_addr != 0u && overlap(write->extra, row, reads[i].out, row)))) {
            return bad("wide_fused: out overlaps update / extra");
        }
    }

    auto*        sp = streams_bf16.dev_ptr<uint16_t>();
    const auto*  up = write ? write->update.dev_ptr<const uint16_t>() : nullptr;
    const auto*  ep = (write && write->extra.dev_addr != 0u) ? write->extra.dev_ptr<const uint16_t>() : nullptr;
    const auto*  wl = write ? write->write_logit.dev_ptr<const float>() : nullptr;
    const auto*  rl = write ? write->retention_logit.dev_ptr<const float>() : nullptr;
    const float  mf = write ? write->max_forget : 0.0f;
    const auto*  r0 = num_reads > 0u ? reads[0].read_logit.dev_ptr<const float>() : nullptr;
    const auto*  n0 = num_reads > 0u ? reads[0].norm_w.dev_ptr<const uint16_t>() : nullptr;
    auto*        o0 = num_reads > 0u ? reads[0].out.dev_ptr<uint16_t>() : nullptr;
    const auto*  r1 = (num_reads > 1u && !chain1) ? reads[1].read_logit.dev_ptr<const float>() : nullptr;
    const auto*  n1 = num_reads > 1u ? reads[1].norm_w.dev_ptr<const uint16_t>() : nullptr;
    auto*        o1 = num_reads > 1u ? reads[1].out.dev_ptr<uint16_t>() : nullptr;
    const cudaStream_t st = native_stream(stream);
#define NC_WF(W, R)                                                                                                   \
    nc_wide_fused<W, R><<<dim3(num_tokens), dim3(256), 0, st>>>(                                                      \
        sp, up, ep, wl, rl, mf, r0, n0, o0, r1, n1, o1, num_tokens, num_streams, hidden_size, eps, chain1 ? 1u : 0u)
    if (write != nullptr) {
        if (num_reads == 0u) {
            NC_WF(true, 0u);
        } else if (num_reads == 1u) {
            NC_WF(true, 1u);
        } else {
            NC_WF(true, 2u);
        }
    } else if (num_reads == 1u) {
        NC_WF(false, 1u);
    } else {
        NC_WF(false, 2u);
    }
#undef NC_WF
    return cuda_err(cudaGetLastError(), "launch_wide_residual_fused");
}

// =====================================================================================================================
// 2. Trunk norms launchers
// =====================================================================================================================
Status launch_rmsnorm_bf16(CudaStream& stream, BufferView x_bf16, BufferView weight_bf16, BufferView out_bf16,
                           uint32_t num_tokens, uint32_t dim, float eps) {
    if (num_tokens == 0u) return Status::Ok();
    if (dim == 0u) return bad("rmsnorm: dim == 0");
    if (!(eps > 0.0f) || !finite_f32(eps)) return bad("rmsnorm: eps must be finite and > 0");
    const uint64_t bytes = uint64_t(num_tokens) * dim * 2u;
    if (!fits(x_bf16, bytes) || !fits(out_bf16, bytes)) return bad("rmsnorm: x / out too small");
    if (!fits(weight_bf16, uint64_t(dim) * 2u)) return bad("rmsnorm: weight too small");
    if (x_bf16.dev_addr != out_bf16.dev_addr && overlap(x_bf16, bytes, out_bf16, bytes)) {
        return bad("rmsnorm: out must equal x or not overlap it");
    }
    const auto*        xp = x_bf16.dev_ptr<const uint16_t>();
    const auto*        wp = weight_bf16.dev_ptr<const uint16_t>();
    auto*              yp = out_bf16.dev_ptr<uint16_t>();
    const cudaStream_t st = native_stream(stream);
    if (dim <= 256u) {
        const uint64_t gx = (uint64_t(num_tokens) + 7u) / 8u;
        if (gx > kMaxGridX) return bad("rmsnorm: num_tokens exceeds grid");
        nc_rmsnorm<false><<<dim3(static_cast<uint32_t>(gx)), dim3(256), 0, st>>>(xp, wp, yp, num_tokens, dim, eps);
    } else {
        if (num_tokens > kMaxGridX) return bad("rmsnorm: num_tokens exceeds grid");
        nc_rmsnorm<true><<<dim3(num_tokens), dim3(256), 0, st>>>(xp, wp, yp, num_tokens, dim, eps);
    }
    return cuda_err(cudaGetLastError(), "launch_rmsnorm_bf16");
}

Status launch_layernorm_bf16(CudaStream& stream, BufferView x_bf16, BufferView weight_bf16, BufferView bias_bf16,
                             BufferView out_bf16, uint32_t num_tokens, uint32_t dim, float eps) {
    if (num_tokens == 0u) return Status::Ok();
    if (dim == 0u) return bad("layernorm: dim == 0");
    if (!(eps > 0.0f) || !finite_f32(eps)) return bad("layernorm: eps must be finite and > 0");
    const uint64_t bytes = uint64_t(num_tokens) * dim * 2u;
    if (!fits(x_bf16, bytes) || !fits(out_bf16, bytes)) return bad("layernorm: x / out too small");
    if (!fits(weight_bf16, uint64_t(dim) * 2u) || !fits(bias_bf16, uint64_t(dim) * 2u)) {
        return bad("layernorm: weight / bias too small");
    }
    if (x_bf16.dev_addr != out_bf16.dev_addr && overlap(x_bf16, bytes, out_bf16, bytes)) {
        return bad("layernorm: out must equal x or not overlap it");
    }
    const auto*        xp = x_bf16.dev_ptr<const uint16_t>();
    const auto*        wp = weight_bf16.dev_ptr<const uint16_t>();
    const auto*        bp = bias_bf16.dev_ptr<const uint16_t>();
    auto*              yp = out_bf16.dev_ptr<uint16_t>();
    const cudaStream_t st = native_stream(stream);
    if (dim <= 256u) {
        const uint64_t gx = (uint64_t(num_tokens) + 7u) / 8u;
        if (gx > kMaxGridX) return bad("layernorm: num_tokens exceeds grid");
        nc_layernorm<false><<<dim3(static_cast<uint32_t>(gx)), dim3(256), 0, st>>>(xp, wp, bp, yp, num_tokens, dim, eps);
    } else {
        if (num_tokens > kMaxGridX) return bad("layernorm: num_tokens exceeds grid");
        nc_layernorm<true><<<dim3(num_tokens), dim3(256), 0, st>>>(xp, wp, bp, yp, num_tokens, dim, eps);
    }
    return cuda_err(cudaGetLastError(), "launch_layernorm_bf16");
}

// =====================================================================================================================
// 3. TP vocab-sharded embedding gather launcher
// =====================================================================================================================
Status launch_embed_gather_tp(CudaStream& stream, BufferView tok_ids_i32, BufferView embed_bf16, BufferView out_bf16,
                              uint32_t num_tokens, uint32_t hidden_size, uint32_t vocab_begin, uint32_t vocab_end) {
    if (num_tokens == 0u) return Status::Ok();
    if (hidden_size == 0u) return bad("embed_gather: hidden_size == 0");
    if (num_tokens > kMaxGridX) return bad("embed_gather: num_tokens exceeds grid");
    if (vocab_end <= vocab_begin) return bad("embed_gather: empty vocab shard");
    if (vocab_end > static_cast<uint32_t>(INT32_MAX)) return bad("embed_gather: vocab_end exceeds INT32_MAX");
    if (!fits(tok_ids_i32, uint64_t(num_tokens) * 4u)) return bad("embed_gather: tok_ids too small");
    if (!fits(embed_bf16, uint64_t(vocab_end - vocab_begin) * hidden_size * 2u)) {
        return bad("embed_gather: embed shard too small");
    }
    if (!fits(out_bf16, uint64_t(num_tokens) * hidden_size * 2u)) return bad("embed_gather: out too small");
    const bool vec8 = (hidden_size & 7u) == 0u && aligned16(embed_bf16.dev_addr) && aligned16(out_bf16.dev_addr);
    const auto*        ip = tok_ids_i32.dev_ptr<const int32_t>();
    const auto*        ep = embed_bf16.dev_ptr<const uint16_t>();
    auto*              op = out_bf16.dev_ptr<uint16_t>();
    const cudaStream_t st = native_stream(stream);
    if (vec8) {
        nc_embed_gather_tp<true><<<dim3(num_tokens), dim3(256), 0, st>>>(
            ip, ep, op, num_tokens, hidden_size, vocab_begin, vocab_end);
    } else {
        nc_embed_gather_tp<false><<<dim3(num_tokens), dim3(256), 0, st>>>(
            ip, ep, op, num_tokens, hidden_size, vocab_begin, vocab_end);
    }
    return cuda_err(cudaGetLastError(), "launch_embed_gather_tp");
}

// =====================================================================================================================
// 3b. GDP q | k | v pack / split launchers
// =====================================================================================================================
Status launch_pack_qkv_bf16(CudaStream& stream, BufferView q_bf16, BufferView k_bf16, BufferView v_bf16,
                            BufferView out_qkv_bf16, uint32_t num_tokens, uint32_t q_dim, uint32_t k_dim,
                            uint32_t v_dim) {
    if (num_tokens == 0u) return Status::Ok();
    if (q_dim == 0u || k_dim == 0u || v_dim == 0u) return bad("pack_qkv: q_dim / k_dim / v_dim must be > 0");
    if (num_tokens > kMaxGridX) return bad("pack_qkv: num_tokens exceeds grid");
    const uint64_t qb = uint64_t(num_tokens) * q_dim * 2u;
    const uint64_t kb = uint64_t(num_tokens) * k_dim * 2u;
    const uint64_t vb = uint64_t(num_tokens) * v_dim * 2u;
    const uint64_t ob = qb + kb + vb;
    if (!fits(q_bf16, qb) || !fits(k_bf16, kb) || !fits(v_bf16, vb)) return bad("pack_qkv: q / k / v too small");
    if (!fits(out_qkv_bf16, ob)) return bad("pack_qkv: out too small");
    if (overlap(out_qkv_bf16, ob, q_bf16, qb) || overlap(out_qkv_bf16, ob, k_bf16, kb) ||
        overlap(out_qkv_bf16, ob, v_bf16, vb)) {
        return bad("pack_qkv: out overlaps an input");
    }
    const bool vec8 = ((q_dim | k_dim | v_dim) & 7u) == 0u && aligned16(q_bf16.dev_addr) && aligned16(k_bf16.dev_addr) &&
                      aligned16(v_bf16.dev_addr) && aligned16(out_qkv_bf16.dev_addr);
    const auto*        qp = q_bf16.dev_ptr<const uint16_t>();
    const auto*        kp = k_bf16.dev_ptr<const uint16_t>();
    const auto*        vp = v_bf16.dev_ptr<const uint16_t>();
    auto*              op = out_qkv_bf16.dev_ptr<uint16_t>();
    const cudaStream_t st = native_stream(stream);
    if (vec8) {
        nc_pack_qkv<true><<<dim3(num_tokens), dim3(256), 0, st>>>(qp, kp, vp, op, num_tokens, q_dim, k_dim, v_dim);
    } else {
        nc_pack_qkv<false><<<dim3(num_tokens), dim3(256), 0, st>>>(qp, kp, vp, op, num_tokens, q_dim, k_dim, v_dim);
    }
    return cuda_err(cudaGetLastError(), "launch_pack_qkv_bf16");
}

Status launch_split_qkv_bf16(CudaStream& stream, BufferView in_qkv_bf16, BufferView q_bf16, BufferView k_bf16,
                             BufferView v_bf16, uint32_t num_tokens, uint32_t q_dim, uint32_t k_dim, uint32_t v_dim) {
    if (num_tokens == 0u) return Status::Ok();
    if (q_dim == 0u || k_dim == 0u || v_dim == 0u) return bad("split_qkv: q_dim / k_dim / v_dim must be > 0");
    if (num_tokens > kMaxGridX) return bad("split_qkv: num_tokens exceeds grid");
    const uint64_t qb = uint64_t(num_tokens) * q_dim * 2u;
    const uint64_t kb = uint64_t(num_tokens) * k_dim * 2u;
    const uint64_t vb = uint64_t(num_tokens) * v_dim * 2u;
    const uint64_t ib = qb + kb + vb;
    if (!fits(in_qkv_bf16, ib)) return bad("split_qkv: in too small");
    if (!fits(q_bf16, qb) || !fits(k_bf16, kb) || !fits(v_bf16, vb)) return bad("split_qkv: q / k / v too small");
    if (overlap(in_qkv_bf16, ib, q_bf16, qb) || overlap(in_qkv_bf16, ib, k_bf16, kb) ||
        overlap(in_qkv_bf16, ib, v_bf16, vb)) {
        return bad("split_qkv: an output overlaps in");
    }
    if (overlap(q_bf16, qb, k_bf16, kb) || overlap(q_bf16, qb, v_bf16, vb) || overlap(k_bf16, kb, v_bf16, vb)) {
        return bad("split_qkv: outputs overlap each other");
    }
    const bool vec8 = ((q_dim | k_dim | v_dim) & 7u) == 0u && aligned16(in_qkv_bf16.dev_addr) &&
                      aligned16(q_bf16.dev_addr) && aligned16(k_bf16.dev_addr) && aligned16(v_bf16.dev_addr);
    const auto*        ip = in_qkv_bf16.dev_ptr<const uint16_t>();
    auto*              qp = q_bf16.dev_ptr<uint16_t>();
    auto*              kp = k_bf16.dev_ptr<uint16_t>();
    auto*              vp = v_bf16.dev_ptr<uint16_t>();
    const cudaStream_t st = native_stream(stream);
    if (vec8) {
        nc_split_qkv<true><<<dim3(num_tokens), dim3(256), 0, st>>>(ip, qp, kp, vp, num_tokens, q_dim, k_dim, v_dim);
    } else {
        nc_split_qkv<false><<<dim3(num_tokens), dim3(256), 0, st>>>(ip, qp, kp, vp, num_tokens, q_dim, k_dim, v_dim);
    }
    return cuda_err(cudaGetLastError(), "launch_split_qkv_bf16");
}

// =====================================================================================================================
// 4. GDP mixer launchers
// =====================================================================================================================
Status launch_gdp_conv1d_silu_split(CudaStream& stream, BufferView in_qkv_bf16, BufferView w_q_bf16,
                                    BufferView w_k_bf16, BufferView w_v_bf16, BufferView out_q_bf16,
                                    BufferView out_k_bf16, BufferView out_v_bf16, SlotStateView conv_state,
                                    BufferView cu_seqlens_i32, BufferView seq_state_in_i32,
                                    BufferView tok_state_out_i32, uint32_t num_tokens, uint32_t num_seqs,
                                    uint32_t q_dim, uint32_t k_dim, uint32_t v_dim, uint32_t conv_k) {
    if (num_tokens == 0u) return Status::Ok();
    if (conv_k != kGdpConvK) return bad("gdp_conv: conv_k must be 4");
    if (q_dim == 0u || k_dim == 0u || v_dim == 0u) return bad("gdp_conv: q_dim / k_dim / v_dim must be > 0");
    const uint64_t C64 = uint64_t(q_dim) + k_dim + v_dim;
    if (C64 > (uint64_t(1) << 24)) return bad("gdp_conv: too many channels");
    const uint64_t T  = num_tokens;
    const uint64_t ib = T * C64 * 2u;
    const uint64_t qb = T * q_dim * 2u;
    const uint64_t kb = T * k_dim * 2u;
    const uint64_t vb = T * v_dim * 2u;
    if (!fits(in_qkv_bf16, ib)) return bad("gdp_conv: in too small");
    if (!fits(out_q_bf16, qb) || !fits(out_k_bf16, kb) || !fits(out_v_bf16, vb)) return bad("gdp_conv: q / k / v too small");
    if (overlap(in_qkv_bf16, ib, out_q_bf16, qb) || overlap(in_qkv_bf16, ib, out_k_bf16, kb) ||
        overlap(in_qkv_bf16, ib, out_v_bf16, vb) || overlap(out_q_bf16, qb, out_k_bf16, kb) ||
        overlap(out_q_bf16, qb, out_v_bf16, vb) || overlap(out_k_bf16, kb, out_v_bf16, vb)) {
        return bad("gdp_conv: outputs overlap the input or each other");
    }
    ConvOut o{out_q_bf16.dev_ptr<uint16_t>(), out_k_bf16.dev_ptr<uint16_t>(), out_v_bf16.dev_ptr<uint16_t>(),
              q_dim, k_dim, v_dim, 1u};
    return gdp_conv_impl(stream, in_qkv_bf16, w_q_bf16, w_k_bf16, w_v_bf16, o, conv_state, cu_seqlens_i32,
                         seq_state_in_i32, tok_state_out_i32, num_tokens, num_seqs, q_dim, k_dim, v_dim,
                         static_cast<uint32_t>(C64));
}

Status launch_gdp_conv1d_silu(CudaStream& stream, BufferView in_qkv_bf16, BufferView w_q_bf16, BufferView w_k_bf16,
                              BufferView w_v_bf16, BufferView out_qkv_bf16, SlotStateView conv_state,
                              BufferView cu_seqlens_i32, BufferView seq_state_in_i32, BufferView tok_state_out_i32,
                              uint32_t num_tokens, uint32_t num_seqs, uint32_t q_dim, uint32_t k_dim, uint32_t v_dim,
                              uint32_t conv_k) {
    if (num_tokens == 0u) return Status::Ok();
    if (conv_k != kGdpConvK) return bad("gdp_conv: conv_k must be 4");
    if (q_dim == 0u || k_dim == 0u || v_dim == 0u) return bad("gdp_conv: q_dim / k_dim / v_dim must be > 0");
    const uint64_t C64 = uint64_t(q_dim) + k_dim + v_dim;
    if (C64 > (uint64_t(1) << 24)) return bad("gdp_conv: too many channels");
    const uint64_t bytes = uint64_t(num_tokens) * C64 * 2u;
    if (!fits(in_qkv_bf16, bytes) || !fits(out_qkv_bf16, bytes)) return bad("gdp_conv: in / out too small");
    if (overlap(in_qkv_bf16, bytes, out_qkv_bf16, bytes)) return bad("gdp_conv: out overlaps in");
    ConvOut o{out_qkv_bf16.dev_ptr<uint16_t>(), nullptr, nullptr, q_dim, k_dim, v_dim, 0u};
    return gdp_conv_impl(stream, in_qkv_bf16, w_q_bf16, w_k_bf16, w_v_bf16, o, conv_state, cu_seqlens_i32,
                         seq_state_in_i32, tok_state_out_i32, num_tokens, num_seqs, q_dim, k_dim, v_dim,
                         static_cast<uint32_t>(C64));
}

Status launch_gdp_householder_step(CudaStream& stream, BufferView q_bf16, BufferView k_bf16, BufferView v_bf16,
                                   BufferView decay_bf16, BufferView beta_bf16, BufferView a_log_f32,
                                   BufferView dt_bias_f32, SlotStateView ssm_state, BufferView cu_seqlens_i32,
                                   BufferView seq_state_in_i32, BufferView tok_state_out_i32, BufferView out_bf16,
                                   uint32_t num_tokens, uint32_t num_seqs, uint32_t num_heads,
                                   uint32_t num_householder, uint32_t dk, uint32_t dv, float l2_eps) {
    if (num_tokens == 0u) return Status::Ok();
    if (dk != kGdpDk || dv != kGdpDv) return bad("gdp_householder: requires dk == 128 and dv == 64");
    if (num_householder == 0u || num_householder > kGdpMaxHr) {
        return bad("gdp_householder: num_householder must be in [1, 3]");
    }
    if (num_heads == 0u || num_heads > 4096u) return bad("gdp_householder: num_heads must be in [1, 4096]");
    if (!(l2_eps > 0.0f) || !finite_f32(l2_eps)) return bad("gdp_householder: l2_eps must be finite and > 0");
    Status s = check_ragged(cu_seqlens_i32, seq_state_in_i32, tok_state_out_i32, num_tokens, num_seqs);
    if (!s.ok()) return s;
    const uint64_t th  = uint64_t(num_tokens) * num_heads;
    const uint64_t thr = th * num_householder;
    if (!fits(q_bf16, th * kGdpDk * 2u)) return bad("gdp_householder: q too small");
    if (!fits(k_bf16, thr * kGdpDk * 2u)) return bad("gdp_householder: k too small");
    if (!fits(v_bf16, thr * kGdpDv * 2u)) return bad("gdp_householder: v too small");
    if (!fits(decay_bf16, th * 2u)) return bad("gdp_householder: decay too small");
    if (!fits(beta_bf16, thr * 2u)) return bad("gdp_householder: beta too small");
    if (!fits(a_log_f32, uint64_t(num_heads) * 4u) || !fits(dt_bias_f32, uint64_t(num_heads) * 4u)) {
        return bad("gdp_householder: a_log / dt_bias too small");
    }
    if (!fits(out_bf16, th * kGdpDv * 2u)) return bad("gdp_householder: out too small");
    if (!aligned16(q_bf16.dev_addr) || !aligned16(k_bf16.dev_addr)) {
        return bad("gdp_householder: q / k must be 16 B aligned");
    }
    s = check_state(ssm_state, uint64_t(num_heads) * kGdpDv * kGdpDk * 4u, 16u);
    if (!s.ok()) return s;

    const uint32_t     gx = num_heads * kGdpRowGroups;
    const cudaStream_t st = native_stream(stream);
#define NC_GDP_HH_LAUNCH(HR)                                                                                        \
    nc_gdp_householder<HR, kGdpRowGroups><<<dim3(gx, num_seqs), dim3(256u / kGdpRowGroups), 0, st>>>(               \
        q_bf16.dev_ptr<const uint16_t>(), k_bf16.dev_ptr<const uint16_t>(), v_bf16.dev_ptr<const uint16_t>(),       \
        decay_bf16.dev_ptr<const uint16_t>(), beta_bf16.dev_ptr<const uint16_t>(), a_log_f32.dev_ptr<const float>(),\
        dt_bias_f32.dev_ptr<const float>(), ssm_state.base.dev_ptr<float>(), ssm_state.stride_bytes / 4u,           \
        cu_seqlens_i32.dev_ptr<const int32_t>(), seq_state_in_i32.dev_ptr<const int32_t>(),                         \
        tok_state_out_i32.dev_ptr<const int32_t>(), out_bf16.dev_ptr<uint16_t>(), num_heads, l2_eps)
    if (num_householder == 1u) {
        NC_GDP_HH_LAUNCH(1u);
    } else if (num_householder == 2u) {
        NC_GDP_HH_LAUNCH(2u);
    } else {
        NC_GDP_HH_LAUNCH(3u);
    }
#undef NC_GDP_HH_LAUNCH
    return cuda_err(cudaGetLastError(), "launch_gdp_householder_step");
}

Status launch_gdp_gated_rmsnorm(CudaStream& stream, BufferView x_bf16, BufferView gate_bf16, BufferView weight_bf16,
                                BufferView out_bf16, uint32_t num_tokens, uint32_t num_heads, uint32_t head_dim,
                                float eps) {
    if (num_tokens == 0u) return Status::Ok();
    if (num_heads == 0u || head_dim == 0u) return bad("gdp_gated_rmsnorm: num_heads / head_dim == 0");
    if (!(eps > 0.0f) || !finite_f32(eps)) return bad("gdp_gated_rmsnorm: eps must be finite and > 0");
    const uint64_t groups = uint64_t(num_tokens) * num_heads;
    const uint64_t bytes  = groups * head_dim * 2u;
    if (!fits(x_bf16, bytes) || !fits(gate_bf16, bytes) || !fits(out_bf16, bytes)) {
        return bad("gdp_gated_rmsnorm: x / gate / out too small");
    }
    if (x_bf16.dev_addr != out_bf16.dev_addr && overlap(x_bf16, bytes, out_bf16, bytes)) {
        return bad("gdp_gated_rmsnorm: out must equal x or not overlap it");
    }
    if (overlap(gate_bf16, bytes, out_bf16, bytes)) return bad("gdp_gated_rmsnorm: out overlaps gate");
    const uint64_t wfull         = uint64_t(num_heads) * head_dim * 2u;
    uint32_t       w_per_channel = 0u;
    if (fits(weight_bf16, wfull)) {
        w_per_channel = 1u;
    } else if (!fits(weight_bf16, uint64_t(head_dim) * 2u)) {
        return bad("gdp_gated_rmsnorm: weight too small");
    }
    const uint64_t blocks = (groups + 7u) / 8u;
    if (blocks > kMaxGridX) return bad("gdp_gated_rmsnorm: too many groups");
    const cudaStream_t st = native_stream(stream);
    nc_gdp_gated_rmsnorm<<<dim3(static_cast<uint32_t>(blocks)), dim3(256), 0, st>>>(
        x_bf16.dev_ptr<const uint16_t>(), gate_bf16.dev_ptr<const uint16_t>(), weight_bf16.dev_ptr<const uint16_t>(),
        out_bf16.dev_ptr<uint16_t>(), groups, num_heads, head_dim, eps, w_per_channel);
    return cuda_err(cudaGetLastError(), "launch_gdp_gated_rmsnorm");
}

} // namespace stator::nemochonk
