// src/models/deepseek_v41/kernels/ds41_mhc_exact.cu — DeepSeek-V4.1-Flash-1214 IEEE-strict
// FP64 RMSNorm & Single-Pass Delayed 4-Stream mHC kernels (sm_121a).
// Vectorized uint4/float4 aligned paths (8x fewer DRAM transactions) with exact G0 bit-invariance.
// Authoritative contract: docs/plans/2026-12-16-deepseek-v41-math-contracts.md §2.

#include "dsv41_kernels.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <string>
#include <type_traits>

namespace stator::deepseek_v41::kernels {

namespace {

inline constexpr unsigned kFullMask = 0xffffffffu;
// Wave 7 tiled prefill path: 256 rows of BF16 streams = 10 MiB, inside GB10's 24 MiB L2.
inline constexpr uint32_t kMhcSliceRows = 256u;
inline constexpr uint32_t kProjRows = 4u;  // rows per projection CTA
inline constexpr uint32_t kProjCoefs = 4u; // coefficient rows per projection CTA (8 spills at 128 registers)
inline constexpr uint32_t kProjRed = kProjRows * (kProjCoefs + 1u);
static_assert((kHcMixDim % kProjCoefs) == 0u && (kMhcSliceRows % kProjRows) == 0u, "projection tiling");

inline Status cuda_err(cudaError_t e, const char* what) {
    const ErrorCode code = (e == cudaErrorMemoryAllocation) ? ErrorCode::OutOfMemory : ErrorCode::BackendError;
    return Status::Err(code, std::string(what) + ": " + cudaGetErrorString(e));
}

__host__ __device__ __forceinline__ uint32_t ceil_div(uint32_t a, uint32_t b) {
    return (a + b - 1u) / b;
}

__device__ __forceinline__ float ds41_bf2f(uint16_t b) {
    return __uint_as_float(uint32_t(b) << 16);
}

// IEEE-754 round-to-nearest-even FP32 -> BF16 (NaN quietened to 0x7FC0).
__device__ __forceinline__ uint16_t ds41_f2bf(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return uint16_t(0x7FC0u);
    }
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

__device__ __forceinline__ void ds41_unpack8_bf16(uint4 q, float out[8]) {
    out[0] = __uint_as_float(q.x << 16);
    out[1] = __uint_as_float(q.x & 0xFFFF0000u);
    out[2] = __uint_as_float(q.y << 16);
    out[3] = __uint_as_float(q.y & 0xFFFF0000u);
    out[4] = __uint_as_float(q.z << 16);
    out[5] = __uint_as_float(q.z & 0xFFFF0000u);
    out[6] = __uint_as_float(q.w << 16);
    out[7] = __uint_as_float(q.w & 0xFFFF0000u);
}

__device__ __forceinline__ uint4 ds41_pack8_bf16(const uint16_t b[8]) {
    uint4 q;
    q.x = static_cast<uint32_t>(b[0]) | (static_cast<uint32_t>(b[1]) << 16);
    q.y = static_cast<uint32_t>(b[2]) | (static_cast<uint32_t>(b[3]) << 16);
    q.z = static_cast<uint32_t>(b[4]) | (static_cast<uint32_t>(b[5]) << 16);
    q.w = static_cast<uint32_t>(b[6]) | (static_cast<uint32_t>(b[7]) << 16);
    return q;
}

__device__ __forceinline__ float ds41_sigmoid(float x) {
    return __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-x)));
}

__device__ __forceinline__ float ds41_warp_sum_f32(float v) {
    v = __fadd_rn(v, __shfl_xor_sync(kFullMask, v, 16));
    v = __fadd_rn(v, __shfl_xor_sync(kFullMask, v, 8));
    v = __fadd_rn(v, __shfl_xor_sync(kFullMask, v, 4));
    v = __fadd_rn(v, __shfl_xor_sync(kFullMask, v, 2));
    v = __fadd_rn(v, __shfl_xor_sync(kFullMask, v, 1));
    return v;
}

__device__ __forceinline__ double ds41_warp_sum_f64(double v) {
    v = __dadd_rn(v, __shfl_xor_sync(kFullMask, v, 16));
    v = __dadd_rn(v, __shfl_xor_sync(kFullMask, v, 8));
    v = __dadd_rn(v, __shfl_xor_sync(kFullMask, v, 4));
    v = __dadd_rn(v, __shfl_xor_sync(kFullMask, v, 2));
    v = __dadd_rn(v, __shfl_xor_sync(kFullMask, v, 1));
    return v;
}

__device__ __forceinline__ float ds41_block_sum256_f32(float v, float* red, uint32_t sg, uint32_t lane) {
    v = ds41_warp_sum_f32(v);
    if (lane == 0u) {
        red[sg] = v;
    }
    __syncthreads();
    float s = red[0];
#pragma unroll
    for (uint32_t i = 1u; i < 8u; ++i) {
        s = __fadd_rn(s, red[i]);
    }
    __syncthreads();
    return s;
}

__device__ __forceinline__ double ds41_block_sum256_f64(double v, double* red, uint32_t sg, uint32_t lane) {
    v = ds41_warp_sum_f64(v);
    if (lane == 0u) {
        red[sg] = v;
    }
    __syncthreads();
    double s = red[0];
#pragma unroll
    for (uint32_t i = 1u; i < 8u; ++i) {
        s = __dadd_rn(s, red[i]);
    }
    __syncthreads();
    return s;
}

__device__ __forceinline__ bool ds41_is_16b_aligned(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

// Scalar per-element mHC post update (contract §2.2 Step A).
__device__ __forceinline__ void ds41_mhc_post_elem(uint16_t* streams,
                                                   const void* partials,
                                                   const float* prev_post,
                                                   const float* prev_comb,
                                                   uint16_t* tap_out,
                                                   uint32_t r,
                                                   uint32_t d,
                                                   uint32_t rows,
                                                   uint32_t d_model,
                                                   uint32_t tp_world,
                                                   bool partials_f32,
                                                   float x_out[4],
                                                   uint16_t x_out_bf[4]) {
    float g = 0.0f;
    const uint64_t row_off = uint64_t(r) * d_model + d;
    const uint64_t rank_stride = uint64_t(rows) * d_model;
    if (partials_f32) {
        const float* pf = static_cast<const float*>(partials);
        g = pf[row_off];
        for (uint32_t w = 1u; w < tp_world; ++w) {
            g = __fadd_rn(g, pf[uint64_t(w) * rank_stride + row_off]);
        }
    } else {
        const uint16_t* pb = static_cast<const uint16_t*>(partials);
        g = ds41_bf2f(pb[row_off]);
        for (uint32_t w = 1u; w < tp_world; ++w) {
            g = __fadd_rn(g, ds41_bf2f(pb[uint64_t(w) * rank_stride + row_off]));
        }
    }
    const float branch = ds41_bf2f(ds41_f2bf(g));

    const uint64_t s_base = uint64_t(r) * (4u * d_model);
    const float x0 = ds41_bf2f(streams[s_base + 0u * d_model + d]);
    const float x1 = ds41_bf2f(streams[s_base + 1u * d_model + d]);
    const float x2 = ds41_bf2f(streams[s_base + 2u * d_model + d]);
    const float x3 = ds41_bf2f(streams[s_base + 3u * d_model + d]);

    const float* post_r = prev_post + uint64_t(r) * 4u;
    const float* comb_r = prev_comb + uint64_t(r) * 16u;

#pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        float acc = __fmul_rn(comb_r[0u * 4u + j], x0);
        acc = __fadd_rn(acc, __fmul_rn(comb_r[1u * 4u + j], x1));
        acc = __fadd_rn(acc, __fmul_rn(comb_r[2u * 4u + j], x2));
        acc = __fadd_rn(acc, __fmul_rn(comb_r[3u * 4u + j], x3));
        const float val = __fadd_rn(__fmul_rn(post_r[j], branch), acc);
        const uint16_t bf = ds41_f2bf(val);
        streams[s_base + uint64_t(j) * d_model + d] = bf;
        x_out_bf[j] = bf;
        x_out[j] = ds41_bf2f(bf);
    }

    if (tap_out != nullptr) {
        const float sum01 = __fadd_rn(x_out[0], x_out[1]);
        const float sum012 = __fadd_rn(sum01, x_out[2]);
        const float sum0123 = __fadd_rn(sum012, x_out[3]);
        tap_out[row_off] = ds41_f2bf(__fmul_rn(sum0123, 0.25f));
    }
}

// Vectorized 8-element mHC post update (bit-identical to 8x ds41_mhc_post_elem; 16B aligned).
__device__ __forceinline__ void ds41_mhc_post_vec8(uint16_t* streams,
                                                   const void* partials,
                                                   const float* prev_post,
                                                   const float* prev_comb,
                                                   uint16_t* tap_out,
                                                   uint32_t r,
                                                   uint32_t v,
                                                   uint32_t rows,
                                                   uint32_t d_model,
                                                   uint32_t tp_world,
                                                   bool partials_f32,
                                                   float x_out[4][8],
                                                   uint16_t x_out_bf[4][8]) {
    const uint32_t d0 = v << 3;
    const uint64_t row_off = uint64_t(r) * d_model + d0;
    const uint64_t rank_stride = uint64_t(rows) * d_model;
    float g[8];
    if (partials_f32) {
        const float* pf = static_cast<const float*>(partials);
        const float4 a0 = __ldg(reinterpret_cast<const float4*>(pf + row_off));
        const float4 b0 = __ldg(reinterpret_cast<const float4*>(pf + row_off + 4u));
        g[0] = a0.x; g[1] = a0.y; g[2] = a0.z; g[3] = a0.w;
        g[4] = b0.x; g[5] = b0.y; g[6] = b0.z; g[7] = b0.w;
        for (uint32_t w = 1u; w < tp_world; ++w) {
            const uint64_t off = uint64_t(w) * rank_stride + row_off;
            const float4 aw = __ldg(reinterpret_cast<const float4*>(pf + off));
            const float4 bw = __ldg(reinterpret_cast<const float4*>(pf + off + 4u));
            g[0] = __fadd_rn(g[0], aw.x); g[1] = __fadd_rn(g[1], aw.y);
            g[2] = __fadd_rn(g[2], aw.z); g[3] = __fadd_rn(g[3], aw.w);
            g[4] = __fadd_rn(g[4], bw.x); g[5] = __fadd_rn(g[5], bw.y);
            g[6] = __fadd_rn(g[6], bw.z); g[7] = __fadd_rn(g[7], bw.w);
        }
    } else {
        const uint16_t* pb = static_cast<const uint16_t*>(partials);
        ds41_unpack8_bf16(__ldg(reinterpret_cast<const uint4*>(pb + row_off)), g);
        for (uint32_t w = 1u; w < tp_world; ++w) {
            float gw[8];
            ds41_unpack8_bf16(__ldg(reinterpret_cast<const uint4*>(pb + uint64_t(w) * rank_stride + row_off)), gw);
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                g[e] = __fadd_rn(g[e], gw[e]);
            }
        }
    }

    float branch[8];
#pragma unroll
    for (uint32_t e = 0u; e < 8u; ++e) {
        branch[e] = ds41_bf2f(ds41_f2bf(g[e]));
    }

    const uint64_t s_base = uint64_t(r) * (4u * d_model) + d0;
    float xs[4][8];
#pragma unroll
    for (uint32_t s = 0u; s < 4u; ++s) {
        ds41_unpack8_bf16(*reinterpret_cast<const uint4*>(streams + s_base + uint64_t(s) * d_model), xs[s]);
    }

    const float* post_r = prev_post + uint64_t(r) * 4u;
    const float* comb_r = prev_comb + uint64_t(r) * 16u;

#pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        const float c0 = comb_r[0u * 4u + j];
        const float c1 = comb_r[1u * 4u + j];
        const float c2 = comb_r[2u * 4u + j];
        const float c3 = comb_r[3u * 4u + j];
        const float pj = post_r[j];
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            float acc = __fmul_rn(c0, xs[0][e]);
            acc = __fadd_rn(acc, __fmul_rn(c1, xs[1][e]));
            acc = __fadd_rn(acc, __fmul_rn(c2, xs[2][e]));
            acc = __fadd_rn(acc, __fmul_rn(c3, xs[3][e]));
            const uint16_t bf = ds41_f2bf(__fadd_rn(__fmul_rn(pj, branch[e]), acc));
            x_out_bf[j][e] = bf;
            x_out[j][e] = ds41_bf2f(bf);
        }
        *reinterpret_cast<uint4*>(streams + s_base + uint64_t(j) * d_model) = ds41_pack8_bf16(x_out_bf[j]);
    }

    if (tap_out != nullptr) {
        uint16_t tap_bf[8];
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            const float sum01 = __fadd_rn(x_out[0][e], x_out[1][e]);
            const float sum012 = __fadd_rn(sum01, x_out[2][e]);
            const float sum0123 = __fadd_rn(sum012, x_out[3][e]);
            tap_bf[e] = ds41_f2bf(__fmul_rn(sum0123, 0.25f));
        }
        *reinterpret_cast<uint4*>(tap_out + row_off) = ds41_pack8_bf16(tap_bf);
    }
}

__device__ __forceinline__ uint16_t ds41_mhc_collapse_elem(const float x_in[4],
                                                           const uint16_t x_in_bf[4],
                                                           const float* prev_pre_r) {
    if (prev_pre_r == nullptr) {
        return x_in_bf[0];
    }
    float acc = __fmul_rn(prev_pre_r[0], x_in[0]);
    acc = __fadd_rn(acc, __fmul_rn(prev_pre_r[1], x_in[1]));
    acc = __fadd_rn(acc, __fmul_rn(prev_pre_r[2], x_in[2]));
    acc = __fadd_rn(acc, __fmul_rn(prev_pre_r[3], x_in[3]));
    return ds41_f2bf(acc);
}

inline Status infer_d_from_norm(const BufferView& norm_w_f32, uint32_t* out_d) {
    if (!norm_w_f32.valid() || (norm_w_f32.size % sizeof(float)) != 0u) {
        return Status::Err(ErrorCode::InvalidArgument, "mHC: invalid norm_w_f32 buffer");
    }
    const uint64_t d = norm_w_f32.size / sizeof(float);
    if (d == 0u || d > 65536u) {
        return Status::Err(ErrorCode::InvalidArgument, "mHC: invalid inferred d_model");
    }
    *out_d = static_cast<uint32_t>(d);
    return Status::Ok();
}

inline Status infer_d_for_post(const BufferView& streams_bf16,
                               const BufferView& gathered_partials,
                               uint32_t rows,
                               uint32_t tp_world,
                               bool partials_f32,
                               uint32_t* out_d) {
    const uint64_t part_elem_bytes = partials_f32 ? sizeof(float) : sizeof(uint16_t);
    const uint64_t default_stream_bytes = uint64_t(rows) * kHcStreams * kHiddenSize * sizeof(uint16_t);
    const uint64_t default_part_bytes = uint64_t(tp_world) * rows * kHiddenSize * part_elem_bytes;
    if (streams_bf16.size >= default_stream_bytes && gathered_partials.size >= default_part_bytes) {
        *out_d = kHiddenSize;
        return Status::Ok();
    }
    const uint64_t denom = uint64_t(rows) * kHcStreams * sizeof(uint16_t);
    if (denom == 0u || (streams_bf16.size % denom) != 0u) {
        return Status::Err(ErrorCode::InvalidArgument, "mhc_post_only: cannot infer d_model from streams_bf16");
    }
    const uint64_t d = streams_bf16.size / denom;
    if (d == 0u || gathered_partials.size < uint64_t(tp_world) * rows * d * part_elem_bytes) {
        return Status::Err(ErrorCode::InvalidArgument, "mhc_post_only: buffer size mismatch");
    }
    *out_d = static_cast<uint32_t>(d);
    return Status::Ok();
}

} // namespace

// ============================================================================
// 1. Exact FP64-accumulation RMSNorm (contract §2.3, vectorized uint4/float4)
// ============================================================================
__launch_bounds__(256)
__global__ void ds41_rmsnorm_fp64(const uint16_t* x,
                                  const float* __restrict__ w,
                                  uint16_t* y,
                                  uint32_t dim,
                                  float eps) {
    __shared__ double red[8];
    const uint32_t r = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t sg = tid >> 5;
    const uint32_t lane = tid & 31u;

    const uint16_t* x_row = x + uint64_t(r) * dim;
    uint16_t* y_row = y + uint64_t(r) * dim;

    const bool vec_ok = (dim <= 8192u) && ((dim & 7u) == 0u) &&
                        ds41_is_16b_aligned(x_row) && ds41_is_16b_aligned(y_row) && ds41_is_16b_aligned(w);
    if (vec_ok) {
        const uint32_t n_vec = dim >> 3; // <= 1024 -> <= 4 uint4 chunks/thread
        float xv[4][8];
        double ss = 0.0;
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t v = tid + i * 256u;
            if (v < n_vec) {
                ds41_unpack8_bf16(*reinterpret_cast<const uint4*>(x_row + (v << 3)), xv[i]);
#pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) {
                    const double vd = static_cast<double>(xv[i][e]);
                    ss = __dadd_rn(ss, __dmul_rn(vd, vd));
                }
            }
        }
        const double total = ds41_block_sum256_f64(ss, red, sg, lane);
        const double mean = __ddiv_rn(total, static_cast<double>(dim));
        const double inv_rms = __ddiv_rn(1.0, sqrt(__dadd_rn(mean, static_cast<double>(eps))));
        const float4* w4 = reinterpret_cast<const float4*>(w);
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t v = tid + i * 256u;
            if (v < n_vec) {
                const float4 wa = __ldg(w4 + (v << 1));
                const float4 wb = __ldg(w4 + (v << 1) + 1u);
                const float wf[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
                uint16_t ob[8];
#pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) {
                    const double norm_v = __dmul_rn(static_cast<double>(xv[i][e]), inv_rms);
                    const double scaled = __dmul_rn(norm_v, static_cast<double>(wf[e]));
                    ob[e] = ds41_f2bf(static_cast<float>(scaled));
                }
                *reinterpret_cast<uint4*>(y_row + (v << 3)) = ds41_pack8_bf16(ob);
            }
        }
        return;
    }

    if (dim <= 8192u) {
        float xv[4][8];
        double ss = 0.0;
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t c0 = (tid + i * 256u) << 3;
            if (c0 < dim) {
#pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) {
                    const uint32_t c = c0 + e;
                    if (c < dim) {
                        const float v = ds41_bf2f(x_row[c]);
                        xv[i][e] = v;
                        const double vd = static_cast<double>(v);
                        ss = __dadd_rn(ss, __dmul_rn(vd, vd));
                    }
                }
            }
        }
        const double total = ds41_block_sum256_f64(ss, red, sg, lane);
        const double mean = __ddiv_rn(total, static_cast<double>(dim));
        const double inv_rms = __ddiv_rn(1.0, sqrt(__dadd_rn(mean, static_cast<double>(eps))));
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t c0 = (tid + i * 256u) << 3;
            if (c0 < dim) {
#pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) {
                    const uint32_t c = c0 + e;
                    if (c < dim) {
                        const double norm_v = __dmul_rn(static_cast<double>(xv[i][e]), inv_rms);
                        const double scaled = __dmul_rn(norm_v, static_cast<double>(__ldg(w + c)));
                        y_row[c] = ds41_f2bf(static_cast<float>(scaled));
                    }
                }
            }
        }
        return;
    }

    double ss = 0.0;
    for (uint32_t v = tid; (v << 3) < dim; v += 256u) {
        const uint32_t c0 = v << 3;
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            const uint32_t c = c0 + e;
            if (c < dim) {
                const double vd = static_cast<double>(ds41_bf2f(x_row[c]));
                ss = __dadd_rn(ss, __dmul_rn(vd, vd));
            }
        }
    }
    const double total = ds41_block_sum256_f64(ss, red, sg, lane);
    const double mean = __ddiv_rn(total, static_cast<double>(dim));
    const double inv_rms = __ddiv_rn(1.0, sqrt(__dadd_rn(mean, static_cast<double>(eps))));
    for (uint32_t v = tid; (v << 3) < dim; v += 256u) {
        const uint32_t c0 = v << 3;
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            const uint32_t c = c0 + e;
            if (c < dim) {
                const double vd = static_cast<double>(ds41_bf2f(x_row[c]));
                const double scaled = __dmul_rn(__dmul_rn(vd, inv_rms), static_cast<double>(__ldg(w + c)));
                y_row[c] = ds41_f2bf(static_cast<float>(scaled));
            }
        }
    }
}

// ============================================================================
// 2. mHC stream replication: embed [rows, D] -> streams [rows, 4*D]
// ============================================================================
__launch_bounds__(256)
__global__ void ds41_mhc_init_streams(const uint16_t* __restrict__ embed,
                                      uint16_t* __restrict__ streams,
                                      uint32_t d_model) {
    const uint32_t r = blockIdx.y;
    const uint32_t idx = blockIdx.x * 256u + threadIdx.x;
    if (((d_model & 7u) == 0u) && ds41_is_16b_aligned(embed) && ds41_is_16b_aligned(streams)) {
        const uint32_t n_vec = d_model >> 3;
        if (idx >= n_vec) {
            return;
        }
        const uint4 val = __ldg(reinterpret_cast<const uint4*>(embed + uint64_t(r) * d_model) + idx);
        uint4* dst = reinterpret_cast<uint4*>(streams + uint64_t(r) * (4u * d_model));
        dst[0u * n_vec + idx] = val;
        dst[1u * n_vec + idx] = val;
        dst[2u * n_vec + idx] = val;
        dst[3u * n_vec + idx] = val;
        return;
    }
    if (idx >= d_model) {
        return;
    }
    const uint16_t val = embed[uint64_t(r) * d_model + idx];
    const uint64_t base = uint64_t(r) * (4u * d_model) + idx;
    streams[base + 0u * d_model] = val;
    streams[base + 1u * d_model] = val;
    streams[base + 2u * d_model] = val;
    streams[base + 3u * d_model] = val;
}

// ============================================================================
// 3. mHC post-only update (+ optional DSpark stream-mean tap)
// ============================================================================
__launch_bounds__(256)
__global__ void ds41_mhc_post_only(uint16_t* __restrict__ streams,
                                   const void* __restrict__ partials,
                                   const float* __restrict__ prev_post,
                                   const float* __restrict__ prev_comb,
                                   uint16_t* __restrict__ tap_out,
                                   uint32_t rows,
                                   uint32_t d_model,
                                   uint32_t tp_world,
                                   bool partials_f32) {
    const uint32_t r = blockIdx.y;
    const uint32_t idx = blockIdx.x * 256u + threadIdx.x;
    const bool vec_ok = ((d_model & 7u) == 0u) && ds41_is_16b_aligned(streams) &&
                        ds41_is_16b_aligned(partials) && (tap_out == nullptr || ds41_is_16b_aligned(tap_out));
    if (vec_ok) {
        const uint32_t n_vec = d_model >> 3;
        if (idx >= n_vec) {
            return;
        }
        float x_out[4][8];
        uint16_t x_out_bf[4][8];
        ds41_mhc_post_vec8(streams, partials, prev_post, prev_comb, tap_out,
                           r, idx, rows, d_model, tp_world, partials_f32, x_out, x_out_bf);
        return;
    }
    if (idx >= d_model) {
        return;
    }
    float x_out[4];
    uint16_t x_out_bf[4];
    ds41_mhc_post_elem(streams, partials, prev_post, prev_comb, tap_out,
                       r, idx, rows, d_model, tp_world, partials_f32, x_out, x_out_bf);
}

// ============================================================================
// 4. Fused post + optional tap + delayed pre collapse + RMSNorm (vectorized uint4/float4)
//    Used by mhc_site_only (DoPost=false), mhc_boundary_fused (DoPost=true),
//    and mhc_final_boundary (DoPost=true, WriteHidden=true, UseFp64Norm=true).
// ============================================================================
template <bool DoPost, bool WriteHidden, bool UseFp64Norm>
__launch_bounds__(256)
__global__ void ds41_mhc_post_collapse_norm(uint16_t* __restrict__ streams,
                                            const void* __restrict__ partials,
                                            const float* __restrict__ prev_pre,
                                            const float* __restrict__ prev_post,
                                            const float* __restrict__ prev_comb,
                                            const float* __restrict__ norm_w,
                                            uint16_t* __restrict__ tap_out,
                                            uint16_t* __restrict__ hidden_out,
                                            uint16_t* __restrict__ u_out,
                                            uint32_t rows,
                                            uint32_t d_model,
                                            uint32_t tp_world,
                                            bool partials_f32) {
    using AccT = typename std::conditional<UseFp64Norm, double, float>::type;
    __shared__ AccT red[8];
    const uint32_t r = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t sg = tid >> 5;
    const uint32_t lane = tid & 31u;

    const float* pre_r = (prev_pre != nullptr) ? (prev_pre + uint64_t(r) * 4u) : nullptr;
    const uint64_t s_base = uint64_t(r) * (4u * d_model);
    const uint64_t r_base = uint64_t(r) * d_model;

    const bool vec_ok = (d_model <= 8192u) && ((d_model & 7u) == 0u) &&
                        ds41_is_16b_aligned(streams) && ds41_is_16b_aligned(norm_w) && ds41_is_16b_aligned(u_out) &&
                        (!DoPost || (ds41_is_16b_aligned(partials) && (tap_out == nullptr || ds41_is_16b_aligned(tap_out)))) &&
                        (!WriteHidden || ds41_is_16b_aligned(hidden_out));
    if (vec_ok) {
        const uint32_t n_vec = d_model >> 3; // <= 1024 -> <= 4 uint4 chunks/thread
        float cv[4][8];
        AccT ss = AccT(0);
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t v = tid + i * 256u;
            if (v < n_vec) {
                float xs[4][8];
                uint16_t xs_bf[4][8];
                if constexpr (DoPost) {
                    ds41_mhc_post_vec8(streams, partials, prev_post, prev_comb, tap_out,
                                       r, v, rows, d_model, tp_world, partials_f32, xs, xs_bf);
                } else {
#pragma unroll
                    for (uint32_t s = 0u; s < 4u; ++s) {
                        const uint4 q = *reinterpret_cast<const uint4*>(streams + s_base + uint64_t(s) * d_model + (v << 3));
                        xs_bf[s][0] = static_cast<uint16_t>(q.x & 0xFFFFu);
                        xs_bf[s][1] = static_cast<uint16_t>(q.x >> 16);
                        xs_bf[s][2] = static_cast<uint16_t>(q.y & 0xFFFFu);
                        xs_bf[s][3] = static_cast<uint16_t>(q.y >> 16);
                        xs_bf[s][4] = static_cast<uint16_t>(q.z & 0xFFFFu);
                        xs_bf[s][5] = static_cast<uint16_t>(q.z >> 16);
                        xs_bf[s][6] = static_cast<uint16_t>(q.w & 0xFFFFu);
                        xs_bf[s][7] = static_cast<uint16_t>(q.w >> 16);
                        ds41_unpack8_bf16(q, xs[s]);
                    }
                }
                uint16_t c_bf_arr[8];
#pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) {
                    const float xe[4] = {xs[0][e], xs[1][e], xs[2][e], xs[3][e]};
                    const uint16_t xbe[4] = {xs_bf[0][e], xs_bf[1][e], xs_bf[2][e], xs_bf[3][e]};
                    const uint16_t c_bf = ds41_mhc_collapse_elem(xe, xbe, pre_r);
                    c_bf_arr[e] = c_bf;
                    const float cf = ds41_bf2f(c_bf);
                    cv[i][e] = cf;
                    if constexpr (UseFp64Norm) {
                        const double cd = static_cast<double>(cf);
                        ss = __dadd_rn(ss, __dmul_rn(cd, cd));
                    } else {
                        ss = fmaf(cf, cf, ss);
                    }
                }
                if constexpr (WriteHidden) {
                    *reinterpret_cast<uint4*>(hidden_out + r_base + (v << 3)) = ds41_pack8_bf16(c_bf_arr);
                }
            }
        }

        const float4* w4 = reinterpret_cast<const float4*>(norm_w);
        if constexpr (UseFp64Norm) {
            const double total = ds41_block_sum256_f64(ss, red, sg, lane);
            const double inv_rms = __ddiv_rn(1.0, sqrt(__dadd_rn(__ddiv_rn(total, static_cast<double>(d_model)),
                                                                  static_cast<double>(kRmsNormEps))));
#pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                const uint32_t v = tid + i * 256u;
                if (v < n_vec) {
                    const float4 wa = __ldg(w4 + (v << 1));
                    const float4 wb = __ldg(w4 + (v << 1) + 1u);
                    const float wf[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
                    uint16_t ob[8];
#pragma unroll
                    for (uint32_t e = 0u; e < 8u; ++e) {
                        const double val = __dmul_rn(__dmul_rn(static_cast<double>(cv[i][e]), inv_rms),
                                                     static_cast<double>(wf[e]));
                        ob[e] = ds41_f2bf(static_cast<float>(val));
                    }
                    *reinterpret_cast<uint4*>(u_out + r_base + (v << 3)) = ds41_pack8_bf16(ob);
                }
            }
        } else {
            const float total = ds41_block_sum256_f32(ss, red, sg, lane);
            const float inv_rms = rsqrtf(__fadd_rn(__fdiv_rn(total, static_cast<float>(d_model)), kRmsNormEps));
#pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                const uint32_t v = tid + i * 256u;
                if (v < n_vec) {
                    const float4 wa = __ldg(w4 + (v << 1));
                    const float4 wb = __ldg(w4 + (v << 1) + 1u);
                    const float wf[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
                    uint16_t ob[8];
#pragma unroll
                    for (uint32_t e = 0u; e < 8u; ++e) {
                        ob[e] = ds41_f2bf(__fmul_rn(__fmul_rn(cv[i][e], inv_rms), wf[e]));
                    }
                    *reinterpret_cast<uint4*>(u_out + r_base + (v << 3)) = ds41_pack8_bf16(ob);
                }
            }
        }
        return;
    }

    if (d_model <= 8192u) {
        float cv[4][8];
        AccT ss = AccT(0);
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t d0 = (tid + i * 256u) << 3;
            if (d0 < d_model) {
#pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) {
                    const uint32_t d = d0 + e;
                    if (d < d_model) {
                        float xs[4];
                        uint16_t xs_bf[4];
                        if constexpr (DoPost) {
                            ds41_mhc_post_elem(streams, partials, prev_post, prev_comb, tap_out,
                                               r, d, rows, d_model, tp_world, partials_f32, xs, xs_bf);
                        } else {
#pragma unroll
                            for (uint32_t j = 0u; j < 4u; ++j) {
                                xs_bf[j] = streams[s_base + uint64_t(j) * d_model + d];
                                xs[j] = ds41_bf2f(xs_bf[j]);
                            }
                        }
                        const uint16_t c_bf = ds41_mhc_collapse_elem(xs, xs_bf, pre_r);
                        if constexpr (WriteHidden) {
                            hidden_out[r_base + d] = c_bf;
                        }
                        const float cf = ds41_bf2f(c_bf);
                        cv[i][e] = cf;
                        if constexpr (UseFp64Norm) {
                            const double cd = static_cast<double>(cf);
                            ss = __dadd_rn(ss, __dmul_rn(cd, cd));
                        } else {
                            ss = fmaf(cf, cf, ss);
                        }
                    }
                }
            }
        }
        if constexpr (UseFp64Norm) {
            const double total = ds41_block_sum256_f64(ss, red, sg, lane);
            const double inv_rms = __ddiv_rn(1.0, sqrt(__dadd_rn(__ddiv_rn(total, static_cast<double>(d_model)),
                                                                  static_cast<double>(kRmsNormEps))));
#pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                const uint32_t d0 = (tid + i * 256u) << 3;
                if (d0 < d_model) {
#pragma unroll
                    for (uint32_t e = 0u; e < 8u; ++e) {
                        const uint32_t d = d0 + e;
                        if (d < d_model) {
                            const double val = __dmul_rn(__dmul_rn(static_cast<double>(cv[i][e]), inv_rms),
                                                         static_cast<double>(__ldg(norm_w + d)));
                            u_out[r_base + d] = ds41_f2bf(static_cast<float>(val));
                        }
                    }
                }
            }
        } else {
            const float total = ds41_block_sum256_f32(ss, red, sg, lane);
            const float inv_rms = rsqrtf(__fadd_rn(__fdiv_rn(total, static_cast<float>(d_model)), kRmsNormEps));
#pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                const uint32_t d0 = (tid + i * 256u) << 3;
                if (d0 < d_model) {
#pragma unroll
                    for (uint32_t e = 0u; e < 8u; ++e) {
                        const uint32_t d = d0 + e;
                        if (d < d_model) {
                            const float val = __fmul_rn(__fmul_rn(cv[i][e], inv_rms), __ldg(norm_w + d));
                            u_out[r_base + d] = ds41_f2bf(val);
                        }
                    }
                }
            }
        }
        return;
    }

    // General fallback for d_model > 8192
    AccT ss = AccT(0);
    for (uint32_t v = tid; (v << 3) < d_model; v += 256u) {
        const uint32_t d0 = v << 3;
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            const uint32_t d = d0 + e;
            if (d < d_model) {
                float xs[4];
                uint16_t xs_bf[4];
                if constexpr (DoPost) {
                    ds41_mhc_post_elem(streams, partials, prev_post, prev_comb, tap_out,
                                       r, d, rows, d_model, tp_world, partials_f32, xs, xs_bf);
                } else {
#pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        xs_bf[j] = streams[s_base + uint64_t(j) * d_model + d];
                        xs[j] = ds41_bf2f(xs_bf[j]);
                    }
                }
                const uint16_t c_bf = ds41_mhc_collapse_elem(xs, xs_bf, pre_r);
                if constexpr (WriteHidden) {
                    hidden_out[r_base + d] = c_bf;
                }
                u_out[r_base + d] = c_bf;
                const float cf = ds41_bf2f(c_bf);
                if constexpr (UseFp64Norm) {
                    const double cd = static_cast<double>(cf);
                    ss = __dadd_rn(ss, __dmul_rn(cd, cd));
                } else {
                    ss = fmaf(cf, cf, ss);
                }
            }
        }
    }
    if constexpr (UseFp64Norm) {
        const double total = ds41_block_sum256_f64(ss, red, sg, lane);
        const double inv_rms = __ddiv_rn(1.0, sqrt(__dadd_rn(__ddiv_rn(total, static_cast<double>(d_model)),
                                                              static_cast<double>(kRmsNormEps))));
        for (uint32_t v = tid; (v << 3) < d_model; v += 256u) {
            const uint32_t d0 = v << 3;
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const uint32_t d = d0 + e;
                if (d < d_model) {
                    const double cd = static_cast<double>(ds41_bf2f(u_out[r_base + d]));
                    const double val = __dmul_rn(__dmul_rn(cd, inv_rms), static_cast<double>(__ldg(norm_w + d)));
                    u_out[r_base + d] = ds41_f2bf(static_cast<float>(val));
                }
            }
        }
    } else {
        const float total = ds41_block_sum256_f32(ss, red, sg, lane);
        const float inv_rms = rsqrtf(__fadd_rn(__fdiv_rn(total, static_cast<float>(d_model)), kRmsNormEps));
        for (uint32_t v = tid; (v << 3) < d_model; v += 256u) {
            const uint32_t d0 = v << 3;
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const uint32_t d = d0 + e;
                if (d < d_model) {
                    const float cf = ds41_bf2f(u_out[r_base + d]);
                    const float val = __fmul_rn(__fmul_rn(cf, inv_rms), __ldg(norm_w + d));
                    u_out[r_base + d] = ds41_f2bf(val);
                }
            }
        }
    }
}

// ============================================================================
// 5. Next-site coefficient projection: grid = (24, rows), block = (256)
// ============================================================================
__launch_bounds__(256)
__global__ void ds41_mhc_fn_proj(const uint16_t* __restrict__ streams,
                                 const float* __restrict__ fn,
                                 const float* __restrict__ base,
                                 const float* __restrict__ scale,
                                 float* __restrict__ next_pre,
                                 float* __restrict__ next_post,
                                 float* __restrict__ next_comb,
                                 uint32_t four_d) {
    __shared__ float red_dot[8];
    __shared__ float red_ss[8];
    const uint32_t m = blockIdx.x;
    const uint32_t r = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t sg = tid >> 5;
    const uint32_t lane = tid & 31u;

    const uint16_t* z_row = streams + uint64_t(r) * four_d;
    const float* fn_row = fn + uint64_t(m) * four_d;

    float dot = 0.0f;
    float ss = 0.0f;

    const bool vec_ok = ((four_d & 7u) == 0u) && ds41_is_16b_aligned(z_row) && ds41_is_16b_aligned(fn_row);
    if (vec_ok) {
        const uint32_t n_vec = four_d >> 3;
        const uint4* z8 = reinterpret_cast<const uint4*>(z_row);
        const float4* f4 = reinterpret_cast<const float4*>(fn_row);
        for (uint32_t v = tid; v < n_vec; v += 256u) {
            const uint4 zv = __ldg(z8 + v);
            const float4 fa = __ldg(f4 + (v << 1));
            const float4 fb = __ldg(f4 + (v << 1) + 1u);
            const float z0 = __uint_as_float(zv.x << 16);
            const float z1 = __uint_as_float(zv.x & 0xFFFF0000u);
            const float z2 = __uint_as_float(zv.y << 16);
            const float z3 = __uint_as_float(zv.y & 0xFFFF0000u);
            const float z4 = __uint_as_float(zv.z << 16);
            const float z5 = __uint_as_float(zv.z & 0xFFFF0000u);
            const float z6 = __uint_as_float(zv.w << 16);
            const float z7 = __uint_as_float(zv.w & 0xFFFF0000u);
            ss = fmaf(z0, z0, ss);
            ss = fmaf(z1, z1, ss);
            ss = fmaf(z2, z2, ss);
            ss = fmaf(z3, z3, ss);
            ss = fmaf(z4, z4, ss);
            ss = fmaf(z5, z5, ss);
            ss = fmaf(z6, z6, ss);
            ss = fmaf(z7, z7, ss);
            dot = fmaf(z0, fa.x, dot);
            dot = fmaf(z1, fa.y, dot);
            dot = fmaf(z2, fa.z, dot);
            dot = fmaf(z3, fa.w, dot);
            dot = fmaf(z4, fb.x, dot);
            dot = fmaf(z5, fb.y, dot);
            dot = fmaf(z6, fb.z, dot);
            dot = fmaf(z7, fb.w, dot);
        }
    } else {
        for (uint32_t v = tid; (v << 3) < four_d; v += 256u) {
            const uint32_t k0 = v << 3;
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const uint32_t k = k0 + e;
                if (k < four_d) {
                    const float zk = ds41_bf2f(__ldg(z_row + k));
                    const float fk = __ldg(fn_row + k);
                    ss = fmaf(zk, zk, ss);
                    dot = fmaf(zk, fk, dot);
                }
            }
        }
    }

    const float total_dot = ds41_block_sum256_f32(dot, red_dot, sg, lane);
    const float total_ss = ds41_block_sum256_f32(ss, red_ss, sg, lane);

    if (tid == 0u) {
        const float rinv = rsqrtf(__fadd_rn(__fdiv_rn(total_ss, static_cast<float>(four_d)), kRmsNormEps));
        const float mix = __fmul_rn(total_dot, rinv);
        const float b = base[m];
        if (m < 4u) {
            const float logit = __fadd_rn(__fmul_rn(mix, scale[0]), b);
            next_pre[uint64_t(r) * 4u + m] = __fadd_rn(ds41_sigmoid(logit), kHcEps);
        } else if (m < 8u) {
            const float logit = __fadd_rn(__fmul_rn(mix, scale[1]), b);
            next_post[uint64_t(r) * 4u + (m - 4u)] = __fmul_rn(kHcPostAlpha, ds41_sigmoid(logit));
        } else {
            const float logit = __fadd_rn(__fmul_rn(mix, scale[2]), b);
            next_comb[uint64_t(r) * 16u + (m - 8u)] = logit;
        }
    }
}

// ============================================================================
// 5b. Wave 7 register-blocked projection: grid = (6, ceil(rows / 4)), block = (256)
//     CTA (g, y) computes the raw dots of rows [4y, 4y + 4) with coefficient rows [4g, 4g + 4): fn is read once per 4
//     rows and each stream row 6x instead of 24x. Group 0 also accumulates the row's sum of squares, once per row.
//     Thread -> element ownership, the fmaf chains and the 256-thread reduction match ds41_mhc_fn_proj exactly, so
//     every dot and rinv is bit-identical to it. Raw dots go to next_pre / next_post / next_comb;
//     ds41_mhc_coef_finalize turns them into coefficients. Requires four_d % 8 == 0 and 16 B aligned streams / fn.
// ============================================================================
__launch_bounds__(256, 2)
__global__ void ds41_mhc_fn_proj_tile(const uint16_t* __restrict__ streams,
                                      const float* __restrict__ fn,
                                      float* __restrict__ next_pre,
                                      float* __restrict__ next_post,
                                      float* __restrict__ next_comb,
                                      float* __restrict__ rinv,
                                      uint32_t rows,
                                      uint32_t four_d) {
    __shared__ float red[8u * kProjRed];
    const uint32_t grp = blockIdx.x;
    const uint32_t r0 = blockIdx.y * kProjRows;
    const uint32_t cnt = (rows - r0 < kProjRows) ? (rows - r0) : kProjRows;
    const uint32_t tid = threadIdx.x;
    const uint32_t sg = tid >> 5;
    const uint32_t lane = tid & 31u;
    const bool do_ss = (grp == 0u);

    const uint32_t n_vec = four_d >> 3;
    const uint4* z8 = reinterpret_cast<const uint4*>(streams) + uint64_t(r0) * n_vec;
    const float4* f4 = reinterpret_cast<const float4*>(fn + uint64_t(grp) * kProjCoefs * four_d);
    const uint32_t f_stride = four_d >> 2;

    float dot[kProjRows][kProjCoefs];
    float ss[kProjRows];
#pragma unroll
    for (uint32_t i = 0u; i < kProjRows; ++i) {
        ss[i] = 0.0f;
#pragma unroll
        for (uint32_t m = 0u; m < kProjCoefs; ++m) {
            dot[i][m] = 0.0f;
        }
    }

    for (uint32_t v = tid; v < n_vec; v += 256u) {
        float z[kProjRows][8];
#pragma unroll
        for (uint32_t i = 0u; i < kProjRows; ++i) {
            const uint32_t ri = (i < cnt) ? i : 0u; // absent rows repeat row 0 and are never stored
            ds41_unpack8_bf16(__ldg(z8 + uint64_t(ri) * n_vec + v), z[i]);
        }
        if (do_ss) {
#pragma unroll
            for (uint32_t i = 0u; i < kProjRows; ++i) {
#pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) {
                    ss[i] = fmaf(z[i][e], z[i][e], ss[i]);
                }
            }
        }
#pragma unroll
        for (uint32_t m = 0u; m < kProjCoefs; ++m) {
            const float4* fm = f4 + uint64_t(m) * f_stride + (v << 1);
            const float4 fa = __ldg(fm);
            const float4 fb = __ldg(fm + 1u);
#pragma unroll
            for (uint32_t i = 0u; i < kProjRows; ++i) {
                float d = dot[i][m];
                d = fmaf(z[i][0], fa.x, d);
                d = fmaf(z[i][1], fa.y, d);
                d = fmaf(z[i][2], fa.z, d);
                d = fmaf(z[i][3], fa.w, d);
                d = fmaf(z[i][4], fb.x, d);
                d = fmaf(z[i][5], fb.y, d);
                d = fmaf(z[i][6], fb.z, d);
                d = fmaf(z[i][7], fb.w, d);
                dot[i][m] = d;
            }
        }
    }

#pragma unroll
    for (uint32_t i = 0u; i < kProjRows; ++i) {
#pragma unroll
        for (uint32_t m = 0u; m <= kProjCoefs; ++m) {
            const float s = ds41_warp_sum_f32((m < kProjCoefs) ? dot[i][m % kProjCoefs] : ss[i]);
            if (lane == 0u) {
                red[sg * kProjRed + i * (kProjCoefs + 1u) + m] = s;
            }
        }
    }
    __syncthreads();

    if (tid < kProjRed) {
        const uint32_t i = tid / (kProjCoefs + 1u);
        const uint32_t m = tid % (kProjCoefs + 1u);
        if (i < cnt) {
            float s = red[tid];
#pragma unroll
            for (uint32_t w = 1u; w < 8u; ++w) {
                s = __fadd_rn(s, red[w * kProjRed + tid]);
            }
            const uint64_t r = uint64_t(r0) + i;
            if (m == kProjCoefs) {
                if (do_ss) {
                    rinv[r] = rsqrtf(__fadd_rn(__fdiv_rn(s, static_cast<float>(four_d)), kRmsNormEps));
                }
            } else {
                const uint32_t c = grp * kProjCoefs + m;
                if (c < 4u) {
                    next_pre[r * 4u + c] = s;
                } else if (c < 8u) {
                    next_post[r * 4u + (c - 4u)] = s;
                } else {
                    next_comb[r * 16u + (c - 8u)] = s;
                }
            }
        }
    }
}

// Raw dots -> coefficients, in place (same arithmetic as the tail of ds41_mhc_fn_proj). One warp per row.
__launch_bounds__(256, 2)
__global__ void ds41_mhc_coef_finalize(const float* __restrict__ rinv,
                                       const float* __restrict__ base,
                                       const float* __restrict__ scale,
                                       float* __restrict__ next_pre,
                                       float* __restrict__ next_post,
                                       float* __restrict__ next_comb,
                                       uint32_t rows) {
    const uint32_t r = blockIdx.x * 8u + (threadIdx.x >> 5);
    const uint32_t m = threadIdx.x & 31u;
    if (r >= rows || m >= kHcMixDim) {
        return;
    }
    const uint32_t kind = (m < 4u) ? 0u : ((m < 8u) ? 1u : 2u);
    float* p = (kind == 0u) ? (next_pre + uint64_t(r) * 4u + m)
                            : ((kind == 1u) ? (next_post + uint64_t(r) * 4u + (m - 4u))
                                            : (next_comb + uint64_t(r) * 16u + (m - 8u)));
    const float mix = __fmul_rn(*p, rinv[r]);
    const float logit = __fadd_rn(__fmul_rn(mix, scale[kind]), base[m]);
    if (kind == 0u) {
        *p = __fadd_rn(ds41_sigmoid(logit), kHcEps);
    } else if (kind == 1u) {
        *p = __fmul_rn(kHcPostAlpha, ds41_sigmoid(logit));
    } else {
        *p = logit;
    }
}

// ============================================================================
// 6. Exact 20-step Sinkhorn-Knopp on 4x4 comb logits in-place (contract §2.2)
// ============================================================================
__launch_bounds__(32)
__global__ void ds41_mhc_sinkhorn20(float* __restrict__ comb) {
    const uint32_t r = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    float* c_row = comb + uint64_t(r) * 16u;

    const uint32_t i = (lane >> 2) & 3u;
    const uint32_t j = lane & 3u;
    const uint32_t row_base = i << 2;

    float v = (lane < 16u) ? c_row[lane] : 0.0f;

    const float r0 = __shfl_sync(kFullMask, v, row_base + 0u);
    const float r1 = __shfl_sync(kFullMask, v, row_base + 1u);
    const float r2 = __shfl_sync(kFullMask, v, row_base + 2u);
    const float r3 = __shfl_sync(kFullMask, v, row_base + 3u);
    const float rmax = fmaxf(fmaxf(r0, r1), fmaxf(r2, r3));

    const float e = expf(__fadd_rn(v, -rmax));
    const float e0 = __shfl_sync(kFullMask, e, row_base + 0u);
    const float e1 = __shfl_sync(kFullMask, e, row_base + 1u);
    const float e2 = __shfl_sync(kFullMask, e, row_base + 2u);
    const float e3 = __shfl_sync(kFullMask, e, row_base + 3u);
    const float esum = __fadd_rn(__fadd_rn(__fadd_rn(e0, e1), e2), e3);

    float m = __fadd_rn(__fdiv_rn(e, esum), kHcEps);

    {
        const float c0 = __shfl_sync(kFullMask, m, 0u + j);
        const float c1 = __shfl_sync(kFullMask, m, 4u + j);
        const float c2 = __shfl_sync(kFullMask, m, 8u + j);
        const float c3 = __shfl_sync(kFullMask, m, 12u + j);
        const float csum = __fadd_rn(__fadd_rn(__fadd_rn(c0, c1), c2), c3);
        m = __fdiv_rn(m, __fadd_rn(csum, kHcEps));
    }

#pragma unroll
    for (uint32_t it = 1u; it < kHcSinkhornIters; ++it) {
        const float m0 = __shfl_sync(kFullMask, m, row_base + 0u);
        const float m1 = __shfl_sync(kFullMask, m, row_base + 1u);
        const float m2 = __shfl_sync(kFullMask, m, row_base + 2u);
        const float m3 = __shfl_sync(kFullMask, m, row_base + 3u);
        const float rsum = __fadd_rn(__fadd_rn(__fadd_rn(m0, m1), m2), m3);
        m = __fdiv_rn(m, __fadd_rn(rsum, kHcEps));

        const float c0 = __shfl_sync(kFullMask, m, 0u + j);
        const float c1 = __shfl_sync(kFullMask, m, 4u + j);
        const float c2 = __shfl_sync(kFullMask, m, 8u + j);
        const float c3 = __shfl_sync(kFullMask, m, 12u + j);
        const float csum = __fadd_rn(__fadd_rn(__fadd_rn(c0, c1), c2), c3);
        m = __fdiv_rn(m, __fadd_rn(csum, kHcEps));
    }

    if (lane < 16u) {
        c_row[lane] = m;
    }
}

// ============================================================================
// Public Launchers
// ============================================================================

namespace {

// Wave 7: collapse / post kernel + projection per 256-row slice, then finalize + Sinkhorn over all rows.
struct MhcTiledArgs {
    uint16_t*       streams;
    const uint8_t*  partials; // nullptr: site only (no post update)
    const float*    prev_pre; // nullptr: stream 0
    const float*    prev_post;
    const float*    prev_comb;
    const float*    norm_w;
    const float*    fn;
    const float*    base;
    const float*    scale;
    uint16_t*       tap;      // optional
    uint16_t*       u;
    float*          next_pre;
    float*          next_post;
    float*          next_comb;
    float*          rinv;
    uint32_t        rows;
    uint32_t        d_model;
    uint32_t        tp_world;
    bool            partials_f32;
};

bool mhc_tiled_ok(const BufferView& streams, const BufferView& fn, uint32_t d_model) {
    return ((kHcStreams * d_model) & 7u) == 0u && (streams.dev_addr & 15u) == 0u && (fn.dev_addr & 15u) == 0u;
}

cudaError_t launch_mhc_tiled(cudaStream_t s, const MhcTiledArgs& a) {
    const uint32_t four_d = kHcStreams * a.d_model;
    const uint64_t part_row = uint64_t(a.d_model) * (a.partials_f32 ? sizeof(float) : sizeof(uint16_t));
    for (uint32_t r0 = 0u; r0 < a.rows; r0 += kMhcSliceRows) {
        const uint32_t n = (a.rows - r0 < kMhcSliceRows) ? (a.rows - r0) : kMhcSliceRows;
        uint16_t* streams = a.streams + uint64_t(r0) * four_d;
        const float* prev_pre = a.prev_pre != nullptr ? a.prev_pre + uint64_t(r0) * 4u : nullptr;
        uint16_t* u = a.u + uint64_t(r0) * a.d_model;
        if (a.partials != nullptr) {
            // The kernel's `rows` is only the rank stride of the [W, rows, D] partials: pass the TOTAL row count.
            ds41_mhc_post_collapse_norm<true, false, false><<<dim3(n), dim3(256u), 0, s>>>(
                streams, a.partials + uint64_t(r0) * part_row, prev_pre, a.prev_post + uint64_t(r0) * 4u,
                a.prev_comb + uint64_t(r0) * 16u, a.norm_w,
                a.tap != nullptr ? a.tap + uint64_t(r0) * a.d_model : nullptr, nullptr, u, a.rows, a.d_model,
                a.tp_world, a.partials_f32);
        } else {
            ds41_mhc_post_collapse_norm<false, false, false><<<dim3(n), dim3(256u), 0, s>>>(
                streams, nullptr, prev_pre, nullptr, nullptr, a.norm_w, nullptr, nullptr, u, a.rows, a.d_model, 0u,
                false);
        }
        ds41_mhc_fn_proj_tile<<<dim3(kHcMixDim / kProjCoefs, ceil_div(n, kProjRows)), dim3(256u), 0, s>>>(
            streams, a.fn, a.next_pre + uint64_t(r0) * 4u, a.next_post + uint64_t(r0) * 4u,
            a.next_comb + uint64_t(r0) * 16u, a.rinv + r0, n, four_d);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            return e;
        }
    }
    ds41_mhc_coef_finalize<<<dim3(ceil_div(a.rows, 8u)), dim3(256u), 0, s>>>(
        a.rinv, a.base, a.scale, a.next_pre, a.next_post, a.next_comb, a.rows);
    ds41_mhc_sinkhorn20<<<dim3(a.rows), dim3(32u), 0, s>>>(a.next_comb);
    return cudaGetLastError();
}

} // namespace

Status rmsnorm_fp64_exact(CudaStream& stream,
                          const BufferView& x_bf16,
                          const BufferView& w_f32,
                          const BufferView& y_bf16,
                          uint32_t rows,
                          uint32_t dim,
                          float eps) {
    if (rows == 0u) {
        return Status::Ok();
    }
    if (dim == 0u || !x_bf16.valid() || !w_f32.valid() || !y_bf16.valid()) {
        return Status::Err(ErrorCode::InvalidArgument, "rmsnorm_fp64_exact: invalid argument");
    }
    if (x_bf16.size < uint64_t(rows) * dim * sizeof(uint16_t) ||
        y_bf16.size < uint64_t(rows) * dim * sizeof(uint16_t) ||
        w_f32.size < uint64_t(dim) * sizeof(float)) {
        return Status::Err(ErrorCode::InvalidArgument, "rmsnorm_fp64_exact: buffer too small");
    }
    cudaStream_t s = static_cast<cudaStream_t>(stream.raw_stream());
    ds41_rmsnorm_fp64<<<dim3(rows), dim3(256u), 0, s>>>(
        x_bf16.dev_ptr<uint16_t>(), w_f32.dev_ptr<float>(), y_bf16.dev_ptr<uint16_t>(), dim, eps);
    const cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? Status::Ok() : cuda_err(err, "rmsnorm_fp64_exact");
}

Status mhc_init_streams(CudaStream& stream,
                        const BufferView& embed_bf16,
                        const BufferView& streams_bf16,
                        uint32_t rows,
                        uint32_t d_model) {
    if (rows == 0u) {
        return Status::Ok();
    }
    if (d_model == 0u || !embed_bf16.valid() || !streams_bf16.valid()) {
        return Status::Err(ErrorCode::InvalidArgument, "mhc_init_streams: invalid argument");
    }
    if (embed_bf16.size < uint64_t(rows) * d_model * sizeof(uint16_t) ||
        streams_bf16.size < uint64_t(rows) * kHcStreams * d_model * sizeof(uint16_t)) {
        return Status::Err(ErrorCode::InvalidArgument, "mhc_init_streams: buffer too small");
    }
    cudaStream_t s = static_cast<cudaStream_t>(stream.raw_stream());
    const bool vec_ok = ((d_model & 7u) == 0u) && ((embed_bf16.dev_addr & 15u) == 0u) &&
                        ((streams_bf16.dev_addr & 15u) == 0u);
    const uint32_t work = vec_ok ? (d_model >> 3) : d_model;
    ds41_mhc_init_streams<<<dim3(ceil_div(work, 256u), rows), dim3(256u), 0, s>>>(
        embed_bf16.dev_ptr<uint16_t>(), streams_bf16.dev_ptr<uint16_t>(), d_model);
    const cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? Status::Ok() : cuda_err(err, "mhc_init_streams");
}

Status mhc_post_only(CudaStream& stream,
                     const BufferView& streams_bf16,
                     const BufferView& gathered_partials,
                     const BufferView& prev_post_f32,
                     const BufferView& prev_comb_f32,
                     const BufferView& tap_out_bf16,
                     uint32_t rows,
                     uint32_t tp_world,
                     bool partials_f32) {
    if (rows == 0u) {
        return Status::Ok();
    }
    if (tp_world == 0u || !streams_bf16.valid() || !gathered_partials.valid() ||
        !prev_post_f32.valid() || !prev_comb_f32.valid()) {
        return Status::Err(ErrorCode::InvalidArgument, "mhc_post_only: invalid argument");
    }
    uint32_t d_model = 0u;
    const Status st = infer_d_for_post(streams_bf16, gathered_partials, rows, tp_world, partials_f32, &d_model);
    if (!st.ok()) {
        return st;
    }
    if (prev_post_f32.size < uint64_t(rows) * 4u * sizeof(float) ||
        prev_comb_f32.size < uint64_t(rows) * 16u * sizeof(float)) {
        return Status::Err(ErrorCode::InvalidArgument, "mhc_post_only: coef buffer too small");
    }
    if (tap_out_bf16.valid() && tap_out_bf16.size < uint64_t(rows) * d_model * sizeof(uint16_t)) {
        return Status::Err(ErrorCode::InvalidArgument, "mhc_post_only: tap_out_bf16 too small");
    }
    cudaStream_t s = static_cast<cudaStream_t>(stream.raw_stream());
    const bool vec_ok = ((d_model & 7u) == 0u) && ((streams_bf16.dev_addr & 15u) == 0u) &&
                        ((gathered_partials.dev_addr & 15u) == 0u) &&
                        (!tap_out_bf16.valid() || ((tap_out_bf16.dev_addr & 15u) == 0u));
    const uint32_t work = vec_ok ? (d_model >> 3) : d_model;
    ds41_mhc_post_only<<<dim3(ceil_div(work, 256u), rows), dim3(256u), 0, s>>>(
        streams_bf16.dev_ptr<uint16_t>(),
        gathered_partials.dev_ptr<void>(),
        prev_post_f32.dev_ptr<float>(),
        prev_comb_f32.dev_ptr<float>(),
        tap_out_bf16.valid() ? tap_out_bf16.dev_ptr<uint16_t>() : nullptr,
        rows,
        d_model,
        tp_world,
        partials_f32);
    const cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? Status::Ok() : cuda_err(err, "mhc_post_only");
}

Status mhc_site_only(CudaStream& stream,
                     const BufferView& streams_bf16,
                     const BufferView& prev_pre_f32,
                     const BufferView& norm_w_f32,
                     const BufferView& fn_f32,
                     const BufferView& base_f32,
                     const BufferView& scale_f32,
                     const BufferView& u_out_bf16,
                     const BufferView& next_pre_f32,
                     const BufferView& next_post_f32,
                     const BufferView& next_comb_f32,
                     uint32_t rows,
                     const BufferView& rinv_scratch_f32) {
    if (rows == 0u) {
        return Status::Ok();
    }
    if (!streams_bf16.valid() || !norm_w_f32.valid() || !fn_f32.valid() || !base_f32.valid() ||
        !scale_f32.valid() || !u_out_bf16.valid() || !next_pre_f32.valid() ||
        !next_post_f32.valid() || !next_comb_f32.valid()) {
        return Status::Err(ErrorCode::InvalidArgument, "mhc_site_only: invalid argument");
    }
    uint32_t d_model = 0u;
    const Status st = infer_d_from_norm(norm_w_f32, &d_model);
    if (!st.ok()) {
        return st;
    }
    const uint32_t four_d = kHcStreams * d_model;
    if (streams_bf16.size < uint64_t(rows) * four_d * sizeof(uint16_t) ||
        u_out_bf16.size < uint64_t(rows) * d_model * sizeof(uint16_t) ||
        fn_f32.size < uint64_t(kHcMixDim) * four_d * sizeof(float) ||
        base_f32.size < uint64_t(kHcMixDim) * sizeof(float) ||
        scale_f32.size < 3u * sizeof(float) ||
        next_pre_f32.size < uint64_t(rows) * 4u * sizeof(float) ||
        next_post_f32.size < uint64_t(rows) * 4u * sizeof(float) ||
        next_comb_f32.size < uint64_t(rows) * 16u * sizeof(float)) {
        return Status::Err(ErrorCode::InvalidArgument, "mhc_site_only: buffer too small");
    }
    if (prev_pre_f32.valid() && prev_pre_f32.size < uint64_t(rows) * 4u * sizeof(float)) {
        return Status::Err(ErrorCode::InvalidArgument, "mhc_site_only: prev_pre_f32 too small");
    }

    cudaStream_t s = static_cast<cudaStream_t>(stream.raw_stream());
    if (rinv_scratch_f32.valid() && mhc_tiled_ok(streams_bf16, fn_f32, d_model)) {
        if (rinv_scratch_f32.size < uint64_t(rows) * sizeof(float)) {
            return Status::Err(ErrorCode::InvalidArgument, "mhc_site_only: rinv_scratch_f32 too small");
        }
        MhcTiledArgs a{};
        a.streams = streams_bf16.dev_ptr<uint16_t>();
        a.prev_pre = prev_pre_f32.valid() ? prev_pre_f32.dev_ptr<float>() : nullptr;
        a.norm_w = norm_w_f32.dev_ptr<float>();
        a.fn = fn_f32.dev_ptr<float>();
        a.base = base_f32.dev_ptr<float>();
        a.scale = scale_f32.dev_ptr<float>();
        a.u = u_out_bf16.dev_ptr<uint16_t>();
        a.next_pre = next_pre_f32.dev_ptr<float>();
        a.next_post = next_post_f32.dev_ptr<float>();
        a.next_comb = next_comb_f32.dev_ptr<float>();
        a.rinv = rinv_scratch_f32.dev_ptr<float>();
        a.rows = rows;
        a.d_model = d_model;
        const cudaError_t te = launch_mhc_tiled(s, a);
        return (te == cudaSuccess) ? Status::Ok() : cuda_err(te, "mhc_site_only(tiled)");
    }
    ds41_mhc_post_collapse_norm<false, false, false><<<dim3(rows), dim3(256u), 0, s>>>(
        streams_bf16.dev_ptr<uint16_t>(),
        nullptr,
        prev_pre_f32.valid() ? prev_pre_f32.dev_ptr<float>() : nullptr,
        nullptr,
        nullptr,
        norm_w_f32.dev_ptr<float>(),
        nullptr,
        nullptr,
        u_out_bf16.dev_ptr<uint16_t>(),
        rows,
        d_model,
        0u,
        false);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return cuda_err(err, "mhc_site_only(collapse_norm)");
    }

    ds41_mhc_fn_proj<<<dim3(kHcMixDim, rows), dim3(256u), 0, s>>>(
        streams_bf16.dev_ptr<uint16_t>(),
        fn_f32.dev_ptr<float>(),
        base_f32.dev_ptr<float>(),
        scale_f32.dev_ptr<float>(),
        next_pre_f32.dev_ptr<float>(),
        next_post_f32.dev_ptr<float>(),
        next_comb_f32.dev_ptr<float>(),
        four_d);
    err = cudaGetLastError();
    if (err != cudaSuccess) {
        return cuda_err(err, "mhc_site_only(fn_proj)");
    }

    ds41_mhc_sinkhorn20<<<dim3(rows), dim3(32u), 0, s>>>(next_comb_f32.dev_ptr<float>());
    err = cudaGetLastError();
    return (err == cudaSuccess) ? Status::Ok() : cuda_err(err, "mhc_site_only(sinkhorn20)");
}

Status mhc_boundary_fused(CudaStream& stream,
                          const BufferView& streams_bf16,
                          const BufferView& gathered_partials,
                          const BufferView& prev_pre_f32,
                          const BufferView& prev_post_f32,
                          const BufferView& prev_comb_f32,
                          const BufferView& norm_w_f32,
                          const BufferView& fn_f32,
                          const BufferView& base_f32,
                          const BufferView& scale_f32,
                          const BufferView& u_out_bf16,
                          const BufferView& next_pre_f32,
                          const BufferView& next_post_f32,
                          const BufferView& next_comb_f32,
                          const BufferView& tap_out_bf16,
                          uint32_t rows,
                          uint32_t tp_world,
                          bool partials_f32,
                          const BufferView& rinv_scratch_f32) {
    if (rows == 0u) {
        return Status::Ok();
    }
    if (tp_world == 0u || !streams_bf16.valid() || !gathered_partials.valid() ||
        !prev_post_f32.valid() || !prev_comb_f32.valid() || !norm_w_f32.valid() ||
        !fn_f32.valid() || !base_f32.valid() || !scale_f32.valid() ||
        !u_out_bf16.valid() || !next_pre_f32.valid() || !next_post_f32.valid() ||
        !next_comb_f32.valid()) {
        return Status::Err(ErrorCode::InvalidArgument, "mhc_boundary_fused: invalid argument");
    }
    uint32_t d_model = 0u;
    const Status st = infer_d_from_norm(norm_w_f32, &d_model);
    if (!st.ok()) {
        return st;
    }
    const uint32_t four_d = kHcStreams * d_model;
    const uint64_t part_elem_bytes = partials_f32 ? sizeof(float) : sizeof(uint16_t);
    if (streams_bf16.size < uint64_t(rows) * four_d * sizeof(uint16_t) ||
        gathered_partials.size < uint64_t(tp_world) * rows * d_model * part_elem_bytes ||
        prev_post_f32.size < uint64_t(rows) * 4u * sizeof(float) ||
        prev_comb_f32.size < uint64_t(rows) * 16u * sizeof(float) ||
        u_out_bf16.size < uint64_t(rows) * d_model * sizeof(uint16_t) ||
        fn_f32.size < uint64_t(kHcMixDim) * four_d * sizeof(float) ||
        base_f32.size < uint64_t(kHcMixDim) * sizeof(float) ||
        scale_f32.size < 3u * sizeof(float) ||
        next_pre_f32.size < uint64_t(rows) * 4u * sizeof(float) ||
        next_post_f32.size < uint64_t(rows) * 4u * sizeof(float) ||
        next_comb_f32.size < uint64_t(rows) * 16u * sizeof(float)) {
        return Status::Err(ErrorCode::InvalidArgument, "mhc_boundary_fused: buffer too small");
    }
    if (prev_pre_f32.valid() && prev_pre_f32.size < uint64_t(rows) * 4u * sizeof(float)) {
        return Status::Err(ErrorCode::InvalidArgument, "mhc_boundary_fused: prev_pre_f32 too small");
    }
    if (tap_out_bf16.valid() && tap_out_bf16.size < uint64_t(rows) * d_model * sizeof(uint16_t)) {
        return Status::Err(ErrorCode::InvalidArgument, "mhc_boundary_fused: tap_out_bf16 too small");
    }

    cudaStream_t s = static_cast<cudaStream_t>(stream.raw_stream());
    if (rinv_scratch_f32.valid() && mhc_tiled_ok(streams_bf16, fn_f32, d_model)) {
        if (rinv_scratch_f32.size < uint64_t(rows) * sizeof(float)) {
            return Status::Err(ErrorCode::InvalidArgument, "mhc_boundary_fused: rinv_scratch_f32 too small");
        }
        MhcTiledArgs a{};
        a.streams = streams_bf16.dev_ptr<uint16_t>();
        a.prev_pre = prev_pre_f32.valid() ? prev_pre_f32.dev_ptr<float>() : nullptr;
        a.norm_w = norm_w_f32.dev_ptr<float>();
        a.fn = fn_f32.dev_ptr<float>();
        a.base = base_f32.dev_ptr<float>();
        a.scale = scale_f32.dev_ptr<float>();
        a.u = u_out_bf16.dev_ptr<uint16_t>();
        a.next_pre = next_pre_f32.dev_ptr<float>();
        a.next_post = next_post_f32.dev_ptr<float>();
        a.next_comb = next_comb_f32.dev_ptr<float>();
        a.rinv = rinv_scratch_f32.dev_ptr<float>();
        a.rows = rows;
        a.d_model = d_model;
        a.partials = gathered_partials.dev_ptr<uint8_t>();
        a.prev_post = prev_post_f32.dev_ptr<float>();
        a.prev_comb = prev_comb_f32.dev_ptr<float>();
        a.tap = tap_out_bf16.valid() ? tap_out_bf16.dev_ptr<uint16_t>() : nullptr;
        a.tp_world = tp_world;
        a.partials_f32 = partials_f32;
        const cudaError_t te = launch_mhc_tiled(s, a);
        return (te == cudaSuccess) ? Status::Ok() : cuda_err(te, "mhc_boundary_fused(tiled)");
    }
    ds41_mhc_post_collapse_norm<true, false, false><<<dim3(rows), dim3(256u), 0, s>>>(
        streams_bf16.dev_ptr<uint16_t>(),
        gathered_partials.dev_ptr<void>(),
        prev_pre_f32.valid() ? prev_pre_f32.dev_ptr<float>() : nullptr,
        prev_post_f32.dev_ptr<float>(),
        prev_comb_f32.dev_ptr<float>(),
        norm_w_f32.dev_ptr<float>(),
        tap_out_bf16.valid() ? tap_out_bf16.dev_ptr<uint16_t>() : nullptr,
        nullptr,
        u_out_bf16.dev_ptr<uint16_t>(),
        rows,
        d_model,
        tp_world,
        partials_f32);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return cuda_err(err, "mhc_boundary_fused(post_collapse_norm)");
    }

    ds41_mhc_fn_proj<<<dim3(kHcMixDim, rows), dim3(256u), 0, s>>>(
        streams_bf16.dev_ptr<uint16_t>(),
        fn_f32.dev_ptr<float>(),
        base_f32.dev_ptr<float>(),
        scale_f32.dev_ptr<float>(),
        next_pre_f32.dev_ptr<float>(),
        next_post_f32.dev_ptr<float>(),
        next_comb_f32.dev_ptr<float>(),
        four_d);
    err = cudaGetLastError();
    if (err != cudaSuccess) {
        return cuda_err(err, "mhc_boundary_fused(fn_proj)");
    }

    ds41_mhc_sinkhorn20<<<dim3(rows), dim3(32u), 0, s>>>(next_comb_f32.dev_ptr<float>());
    err = cudaGetLastError();
    return (err == cudaSuccess) ? Status::Ok() : cuda_err(err, "mhc_boundary_fused(sinkhorn20)");
}

Status mhc_final_boundary(CudaStream& stream,
                          const BufferView& streams_bf16,
                          const BufferView& gathered_partials,
                          const BufferView& prev_pre_f32,
                          const BufferView& prev_post_f32,
                          const BufferView& prev_comb_f32,
                          const BufferView& final_norm_w_f32,
                          const BufferView& hidden_out_bf16,
                          const BufferView& normed_out_bf16,
                          uint32_t rows,
                          uint32_t tp_world,
                          bool partials_f32) {
    if (rows == 0u) {
        return Status::Ok();
    }
    if (tp_world == 0u || !streams_bf16.valid() || !gathered_partials.valid() ||
        !prev_post_f32.valid() || !prev_comb_f32.valid() || !final_norm_w_f32.valid() ||
        !hidden_out_bf16.valid() || !normed_out_bf16.valid()) {
        return Status::Err(ErrorCode::InvalidArgument, "mhc_final_boundary: invalid argument");
    }
    uint32_t d_model = 0u;
    const Status st = infer_d_from_norm(final_norm_w_f32, &d_model);
    if (!st.ok()) {
        return st;
    }
    const uint64_t part_elem_bytes = partials_f32 ? sizeof(float) : sizeof(uint16_t);
    if (streams_bf16.size < uint64_t(rows) * kHcStreams * d_model * sizeof(uint16_t) ||
        gathered_partials.size < uint64_t(tp_world) * rows * d_model * part_elem_bytes ||
        prev_post_f32.size < uint64_t(rows) * 4u * sizeof(float) ||
        prev_comb_f32.size < uint64_t(rows) * 16u * sizeof(float) ||
        hidden_out_bf16.size < uint64_t(rows) * d_model * sizeof(uint16_t) ||
        normed_out_bf16.size < uint64_t(rows) * d_model * sizeof(uint16_t)) {
        return Status::Err(ErrorCode::InvalidArgument, "mhc_final_boundary: buffer too small");
    }
    if (prev_pre_f32.valid() && prev_pre_f32.size < uint64_t(rows) * 4u * sizeof(float)) {
        return Status::Err(ErrorCode::InvalidArgument, "mhc_final_boundary: prev_pre_f32 too small");
    }

    cudaStream_t s = static_cast<cudaStream_t>(stream.raw_stream());
    ds41_mhc_post_collapse_norm<true, true, true><<<dim3(rows), dim3(256u), 0, s>>>(
        streams_bf16.dev_ptr<uint16_t>(),
        gathered_partials.dev_ptr<void>(),
        prev_pre_f32.valid() ? prev_pre_f32.dev_ptr<float>() : nullptr,
        prev_post_f32.dev_ptr<float>(),
        prev_comb_f32.dev_ptr<float>(),
        final_norm_w_f32.dev_ptr<float>(),
        nullptr,
        hidden_out_bf16.dev_ptr<uint16_t>(),
        normed_out_bf16.dev_ptr<uint16_t>(),
        rows,
        d_model,
        tp_world,
        partials_f32);
    const cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? Status::Ok() : cuda_err(err, "mhc_final_boundary");
}

// ============================================================================
// 7. Vectorized IEEE RNE F32 -> BF16 Cast (for TP=2 BF16 MoE AllGather)
// ============================================================================
__launch_bounds__(256)
__global__ void ds41_cast_f32_to_bf16(const float* __restrict__ in_f32,
                                      uint16_t* __restrict__ out_bf16,
                                      uint64_t count) {
    const uint64_t gid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    const bool aligned = ((reinterpret_cast<uintptr_t>(in_f32) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(out_bf16) & 7u) == 0u);
    if (aligned) {
        const uint64_t n_vec = count >> 2;
        const float4* __restrict__ in4 = reinterpret_cast<const float4*>(in_f32);
        uint2* __restrict__ out2 = reinterpret_cast<uint2*>(out_bf16);
        for (uint64_t v = gid; v < n_vec; v += stride) {
            const float4 f = __ldg(in4 + v);
            const uint16_t b0 = ds41_f2bf(f.x);
            const uint16_t b1 = ds41_f2bf(f.y);
            const uint16_t b2 = ds41_f2bf(f.z);
            const uint16_t b3 = ds41_f2bf(f.w);
            uint2 q;
            q.x = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
            q.y = static_cast<uint32_t>(b2) | (static_cast<uint32_t>(b3) << 16);
            out2[v] = q;
        }
        const uint64_t tail_start = n_vec << 2;
        if (tail_start + gid < count) {
            out_bf16[tail_start + gid] = ds41_f2bf(__ldg(in_f32 + tail_start + gid));
        }
        return;
    }
    for (uint64_t i = gid; i < count; i += stride) {
        out_bf16[i] = ds41_f2bf(__ldg(in_f32 + i));
    }
}

Status cast_f32_to_bf16(CudaStream& stream,
                        const BufferView& in_f32,
                        const BufferView& out_bf16,
                        uint64_t count) {
    if (count == 0u) {
        return Status::Ok();
    }
    if (!in_f32.valid() || !out_bf16.valid()) {
        return Status::Err(ErrorCode::InvalidArgument, "cast_f32_to_bf16: invalid argument");
    }
    if (count > (UINT64_MAX / sizeof(float)) ||
        in_f32.size < count * sizeof(float) ||
        out_bf16.size < count * sizeof(uint16_t)) {
        return Status::Err(ErrorCode::InvalidArgument, "cast_f32_to_bf16: buffer too small");
    }
    uint64_t blocks = (count + 1023u) / 1024u;
    if (blocks > 65535u) {
        blocks = 65535u;
    }
    cudaStream_t s = static_cast<cudaStream_t>(stream.raw_stream());
    ds41_cast_f32_to_bf16<<<dim3(static_cast<uint32_t>(blocks)), dim3(256u), 0, s>>>(
        in_f32.dev_ptr<float>(), out_bf16.dev_ptr<uint16_t>(), count);
    const cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? Status::Ok() : cuda_err(err, "cast_f32_to_bf16");
}

} // namespace stator::deepseek_v41::kernels
