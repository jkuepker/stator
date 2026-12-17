// src/models/deepseek_v41/kernels/ds41_mhc_exact.cu — DeepSeek-V4.1-Flash-1214 IEEE-strict
// FP64 RMSNorm & Single-Pass Delayed 4-Stream mHC kernels (sm_121a).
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

inline Status cuda_err(cudaError_t e, const char* what) {
    const ErrorCode code = (e == cudaErrorMemoryAllocation) ? ErrorCode::OutOfMemory : ErrorCode::CudaError;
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

// Shared per-element mHC post update (contract §2.2 Step A):
//   branch = bf16(sum_{w=0..tp_world-1} fp32(partials[w, r, d]))
//   X'_j   = bf16(post[j] * branch + (((comb[0,j]*X_0 + comb[1,j]*X_1) + comb[2,j]*X_2) + comb[3,j]*X_3))
// Updates `streams` in-place and returns the 4 updated BF16-rounded values in `x_out[0..3]`.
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
// 1. Exact FP64-accumulation RMSNorm (contract §2.3)
// ============================================================================
__launch_bounds__(256)
__global__ void ds41_rmsnorm_fp64(const uint16_t* __restrict__ x,
                                  const float* __restrict__ w,
                                  uint16_t* __restrict__ y,
                                  uint32_t dim,
                                  float eps) {
    __shared__ double red[8];
    const uint32_t r = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t sg = tid >> 5;
    const uint32_t lane = tid & 31u;

    const uint16_t* x_row = x + uint64_t(r) * dim;
    uint16_t* y_row = y + uint64_t(r) * dim;

    if (dim <= 8192u) {
        float xv[32];
        double ss = 0.0;
#pragma unroll
        for (uint32_t i = 0u; i < 32u; ++i) {
            const uint32_t c = tid + i * 256u;
            if (c < dim) {
                const float v = ds41_bf2f(x_row[c]);
                xv[i] = v;
                const double vd = static_cast<double>(v);
                ss = __dadd_rn(ss, __dmul_rn(vd, vd));
            }
        }
        const double total = ds41_block_sum256_f64(ss, red, sg, lane);
        const double mean = __ddiv_rn(total, static_cast<double>(dim));
        const double inv_rms = __ddiv_rn(1.0, sqrt(__dadd_rn(mean, static_cast<double>(eps))));
#pragma unroll
        for (uint32_t i = 0u; i < 32u; ++i) {
            const uint32_t c = tid + i * 256u;
            if (c < dim) {
                const double norm_v = __dmul_rn(static_cast<double>(xv[i]), inv_rms);
                const double scaled = __dmul_rn(norm_v, static_cast<double>(__ldg(w + c)));
                y_row[c] = ds41_f2bf(static_cast<float>(scaled));
            }
        }
        return;
    }

    double ss = 0.0;
    for (uint32_t c = tid; c < dim; c += 256u) {
        const double vd = static_cast<double>(ds41_bf2f(x_row[c]));
        ss = __dadd_rn(ss, __dmul_rn(vd, vd));
    }
    const double total = ds41_block_sum256_f64(ss, red, sg, lane);
    const double mean = __ddiv_rn(total, static_cast<double>(dim));
    const double inv_rms = __ddiv_rn(1.0, sqrt(__dadd_rn(mean, static_cast<double>(eps))));
    for (uint32_t c = tid; c < dim; c += 256u) {
        const double vd = static_cast<double>(ds41_bf2f(x_row[c]));
        const double scaled = __dmul_rn(__dmul_rn(vd, inv_rms), static_cast<double>(__ldg(w + c)));
        y_row[c] = ds41_f2bf(static_cast<float>(scaled));
    }
}

// ============================================================================
// 2. mHC stream replication: embed [rows, D] -> streams [rows, 4*D]
// ============================================================================
__launch_bounds__(256)
__global__ void ds41_mhc_init_streams(const uint16_t* __restrict__ embed,
                                      uint16_t* __restrict__ streams,
                                      uint32_t d_model) {
    const uint32_t d = blockIdx.x * 256u + threadIdx.x;
    const uint32_t r = blockIdx.y;
    if (d >= d_model) {
        return;
    }
    const uint16_t val = embed[uint64_t(r) * d_model + d];
    const uint64_t base = uint64_t(r) * (4u * d_model) + d;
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
    const uint32_t d = blockIdx.x * 256u + threadIdx.x;
    const uint32_t r = blockIdx.y;
    if (d >= d_model) {
        return;
    }
    float x_out[4];
    uint16_t x_out_bf[4];
    ds41_mhc_post_elem(streams, partials, prev_post, prev_comb, tap_out,
                       r, d, rows, d_model, tp_world, partials_f32, x_out, x_out_bf);
}

// ============================================================================
// 4. Fused post + optional tap + delayed pre collapse + RMSNorm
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

    if (d_model <= 8192u) {
        float cv[32];
        AccT ss = AccT(0);
#pragma unroll
        for (uint32_t i = 0u; i < 32u; ++i) {
            const uint32_t d = tid + i * 256u;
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
                cv[i] = cf;
                if constexpr (UseFp64Norm) {
                    const double cd = static_cast<double>(cf);
                    ss = __dadd_rn(ss, __dmul_rn(cd, cd));
                } else {
                    ss = fmaf(cf, cf, ss);
                }
            }
        }
        if constexpr (UseFp64Norm) {
            const double total = ds41_block_sum256_f64(ss, red, sg, lane);
            const double inv_rms = __ddiv_rn(1.0, sqrt(__dadd_rn(__ddiv_rn(total, static_cast<double>(d_model)),
                                                                  static_cast<double>(kRmsNormEps))));
#pragma unroll
            for (uint32_t i = 0u; i < 32u; ++i) {
                const uint32_t d = tid + i * 256u;
                if (d < d_model) {
                    const double val = __dmul_rn(__dmul_rn(static_cast<double>(cv[i]), inv_rms),
                                                 static_cast<double>(__ldg(norm_w + d)));
                    u_out[r_base + d] = ds41_f2bf(static_cast<float>(val));
                }
            }
        } else {
            const float total = ds41_block_sum256_f32(ss, red, sg, lane);
            const float inv_rms = rsqrtf(__fadd_rn(__fdiv_rn(total, static_cast<float>(d_model)), kRmsNormEps));
#pragma unroll
            for (uint32_t i = 0u; i < 32u; ++i) {
                const uint32_t d = tid + i * 256u;
                if (d < d_model) {
                    const float val = __fmul_rn(__fmul_rn(cv[i], inv_rms), __ldg(norm_w + d));
                    u_out[r_base + d] = ds41_f2bf(val);
                }
            }
        }
        return;
    }

    // General fallback for d_model > 8192
    AccT ss = AccT(0);
    for (uint32_t d = tid; d < d_model; d += 256u) {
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
    if constexpr (UseFp64Norm) {
        const double total = ds41_block_sum256_f64(ss, red, sg, lane);
        const double inv_rms = __ddiv_rn(1.0, sqrt(__dadd_rn(__ddiv_rn(total, static_cast<double>(d_model)),
                                                              static_cast<double>(kRmsNormEps))));
        for (uint32_t d = tid; d < d_model; d += 256u) {
            const double cd = static_cast<double>(ds41_bf2f(u_out[r_base + d]));
            const double val = __dmul_rn(__dmul_rn(cd, inv_rms), static_cast<double>(__ldg(norm_w + d)));
            u_out[r_base + d] = ds41_f2bf(static_cast<float>(val));
        }
    } else {
        const float total = ds41_block_sum256_f32(ss, red, sg, lane);
        const float inv_rms = rsqrtf(__fadd_rn(__fdiv_rn(total, static_cast<float>(d_model)), kRmsNormEps));
        for (uint32_t d = tid; d < d_model; d += 256u) {
            const float cf = ds41_bf2f(u_out[r_base + d]);
            const float val = __fmul_rn(__fmul_rn(cf, inv_rms), __ldg(norm_w + d));
            u_out[r_base + d] = ds41_f2bf(val);
        }
    }
}

// ============================================================================
// 5. Next-site coefficient projection: grid = (24, rows), block = (256)
//    Computes mix[m] = (z . fn[m]) * rsqrt(mean(z^2) + eps) and writes:
//      m in [0, 4)  -> next_pre[r, m]
//      m in [4, 8)  -> next_post[r, m - 4]
//      m in [8, 24) -> next_comb[r, m - 8] (raw logits C^{(0)}, refined in-place by Sinkhorn20)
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

    const bool vec_ok = ((four_d & 7u) == 0u) &&
                        ((reinterpret_cast<uintptr_t>(z_row) & 15u) == 0u) &&
                        ((reinterpret_cast<uintptr_t>(fn_row) & 15u) == 0u);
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
        for (uint32_t k = tid; k < four_d; k += 256u) {
            const float zk = ds41_bf2f(__ldg(z_row + k));
            const float fk = __ldg(fn_row + k);
            ss = fmaf(zk, zk, ss);
            dot = fmaf(zk, fk, dot);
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
// 6. Exact 20-step Sinkhorn-Knopp on 4x4 comb logits in-place (contract §2.2)
//    Grid = (rows), Block = (32). Lanes 0..15 hold M[i, j] with i = lane >> 2, j = lane & 3.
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

    // Iteration 1: row-softmax + hc_eps, then col-norm (+ hc_eps)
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

    // Iterations 2..20 (19 times): row-norm (+ hc_eps) then col-norm (+ hc_eps)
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
    ds41_mhc_init_streams<<<dim3(ceil_div(d_model, 256u), rows), dim3(256u), 0, s>>>(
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
    ds41_mhc_post_only<<<dim3(ceil_div(d_model, 256u), rows), dim3(256u), 0, s>>>(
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
                     uint32_t rows) {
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
                          bool partials_f32) {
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

} // namespace stator::deepseek_v41::kernels
