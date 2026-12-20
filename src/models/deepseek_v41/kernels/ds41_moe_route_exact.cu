// src/models/deepseek_v41/kernels/ds41_moe_route_exact.cu — DeepSeek-V4.1-Flash-1214 IEEE-strict
// MoE sqrtsoftplus+noaux_tc router and plain F16/BF16 linear (rows-exact GEMV + tiled GEMM).
// Authoritative contract: docs/plans/2026-12-16-deepseek-v41-math-contracts.md §0.2 & §4.1.

#include "dsv41_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <string>

namespace stator::deepseek_v41::kernels {

namespace {

inline constexpr unsigned kFullMask = 0xffffffffu;
inline constexpr uint32_t kRouteMaxSmemExperts = 1024u;
inline constexpr uint32_t kRouteMaxSmemK = 5120u;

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

__device__ __forceinline__ float ds41_f16_to_f(uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

template <bool WIsF16>
__device__ __forceinline__ float ds41_w2f(uint16_t w) {
    if constexpr (WIsF16) {
        return ds41_f16_to_f(w);
    } else {
        return ds41_bf2f(w);
    }
}

__device__ __forceinline__ uint16_t ds41_f2bf(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return uint16_t(0x7FC0u);
    }
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

__device__ __forceinline__ bool ds41_isnan(float f) {
    return (__float_as_uint(f) & 0x7FFFFFFFu) > 0x7F800000u;
}

__device__ __forceinline__ float ds41_warp_sum_f32(float v) {
    v = __fadd_rn(v, __shfl_xor_sync(kFullMask, v, 16));
    v = __fadd_rn(v, __shfl_xor_sync(kFullMask, v, 8));
    v = __fadd_rn(v, __shfl_xor_sync(kFullMask, v, 4));
    v = __fadd_rn(v, __shfl_xor_sync(kFullMask, v, 2));
    v = __fadd_rn(v, __shfl_xor_sync(kFullMask, v, 1));
    return v;
}

// Stable softplus (contract §4.1):
//   z >  20.0 -> z
//   z < -10.0 -> e^z - 0.5 * e^(2z)   (prevents log(1 + exp(z)) underflow to 0 for z < -16.6)
//   otherwise -> log(1 + e^z)
__device__ __forceinline__ float ds41_stable_softplus(float z) {
    if (z > 20.0f) {
        return z;
    }
    if (z < -10.0f) {
        const float e = expf(z);
        return __fadd_rn(e, __fmul_rn(-0.5f, __fmul_rn(e, e)));
    }
    return logf(__fadd_rn(1.0f, expf(z)));
}

// Deterministic tie-breaking comparator: higher finite value wins; ties break by lower expert id; NaN loses.
__device__ __forceinline__ bool ds41_better_choice(float va, uint32_t ia, float vb, uint32_t ib) {
    if (ia == 0xFFFFFFFFu) {
        return false;
    }
    if (ib == 0xFFFFFFFFu) {
        return true;
    }
    const bool na = ds41_isnan(va);
    const bool nb = ds41_isnan(vb);
    if (na != nb) {
        return !na;
    }
    if (na) {
        return ia < ib;
    }
    if (va != vb) {
        return va > vb;
    }
    return ia < ib;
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

template <bool WIsF16>
__device__ __forceinline__ void ds41_unpack8_w(uint4 q, float out[8]) {
    if constexpr (WIsF16) {
        const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&q.x));
        const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&q.y));
        const float2 p2 = __half22float2(*reinterpret_cast<const __half2*>(&q.z));
        const float2 p3 = __half22float2(*reinterpret_cast<const __half2*>(&q.w));
        out[0] = p0.x;
        out[1] = p0.y;
        out[2] = p1.x;
        out[3] = p1.y;
        out[4] = p2.x;
        out[5] = p2.y;
        out[6] = p3.x;
        out[7] = p3.y;
    } else {
        ds41_unpack8_bf16(q, out);
    }
}

template <bool OutIsF32>
__device__ __forceinline__ void ds41_store_y(void* y_out, uint64_t idx, float val) {
    if constexpr (OutIsF32) {
        static_cast<float*>(y_out)[idx] = val;
    } else {
        static_cast<uint16_t*>(y_out)[idx] = ds41_f2bf(val);
    }
}

} // namespace

// ============================================================================
// 1. MoE Router: sqrtsoftplus + noaux_tc (contract §4.1)
//    Grid = (rows), Block = (512) (16 warps per row). G0 rows-exact.
// ============================================================================
__launch_bounds__(512)
__global__ void ds41_moe_route_sqrtsoftplus(const uint16_t* __restrict__ x,
                                            const uint16_t* __restrict__ gate_w,
                                            const float* __restrict__ gate_bias,
                                            int32_t* __restrict__ topk_ids,
                                            float* __restrict__ topk_wts,
                                            uint32_t k_dim,
                                            uint32_t num_experts,
                                            uint32_t top_k,
                                            float scaling_factor) {
    __shared__ __align__(16) uint16_t s_x[kRouteMaxSmemK];
    __shared__ float s_scores[kRouteMaxSmemExperts];
    __shared__ float s_choice[kRouteMaxSmemExperts];
    __shared__ uint8_t s_used[kRouteMaxSmemExperts];
    __shared__ float s_wv[16];
    __shared__ uint32_t s_wi[16];

    const uint32_t r = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane = tid & 31u;

    const uint16_t* x_row = x + uint64_t(r) * k_dim;
    const bool use_smem_x = (k_dim <= kRouteMaxSmemK);
    if (use_smem_x) {
        for (uint32_t c = tid; c < k_dim; c += 512u) {
            s_x[c] = x_row[c];
        }
        __syncthreads();
    }

    const uint16_t* x_src = use_smem_x ? s_x : x_row;
    const bool vec_ok = ((k_dim & 7u) == 0u) &&
                        ((reinterpret_cast<uintptr_t>(x_src) & 15u) == 0u) &&
                        ((reinterpret_cast<uintptr_t>(gate_w) & 15u) == 0u);
    const uint32_t n_vec = k_dim >> 3;

    // 16 warps compute router logits + stable sqrt(softplus(z)) + choice = score + bias.
    for (uint32_t e = warp_id; e < num_experts; e += 16u) {
        const uint16_t* w_row = gate_w + uint64_t(e) * k_dim;
        float acc = 0.0f;
        if (vec_ok) {
            const uint4* xv = reinterpret_cast<const uint4*>(x_src);
            const uint4* wv = reinterpret_cast<const uint4*>(w_row);
            for (uint32_t v = lane; v < n_vec; v += 32u) {
                float xf[8];
                float wf[8];
                ds41_unpack8_bf16(xv[v], xf);
                ds41_unpack8_bf16(__ldg(wv + v), wf);
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    acc = fmaf(xf[j], wf[j], acc);
                }
            }
        } else {
            for (uint32_t c = lane; c < k_dim; c += 32u) {
                acc = fmaf(ds41_bf2f(x_src[c]), ds41_bf2f(__ldg(w_row + c)), acc);
            }
        }
        const float logit = ds41_warp_sum_f32(acc);
        if (lane == 0u) {
            const float sp = ds41_stable_softplus(logit);
            const float sc = sqrtf(fmaxf(sp, 0.0f));
            s_scores[e] = sc;
            s_choice[e] = __fadd_rn(sc, __ldg(gate_bias + e));
            s_used[e] = 0u;
        }
    }
    __syncthreads();

    // Deterministic iterative top-k selection by (choice desc, expert_id asc).
    int32_t* out_ids = topk_ids + uint64_t(r) * top_k;
    float* out_wts = topk_wts + uint64_t(r) * top_k;

    for (uint32_t slot = 0u; slot < top_k; ++slot) {
        float bv = __uint_as_float(0xFF800000u);
        uint32_t bi = 0xFFFFFFFFu;
        for (uint32_t e = tid; e < num_experts; e += 512u) {
            if (s_used[e] == 0u) {
                const float cv = s_choice[e];
                if (ds41_better_choice(cv, e, bv, bi)) {
                    bv = cv;
                    bi = e;
                }
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(kFullMask, bv, off);
            const uint32_t oi = __shfl_xor_sync(kFullMask, bi, off);
            if (ds41_better_choice(ov, oi, bv, bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0u) {
            s_wv[warp_id] = bv;
            s_wi[warp_id] = bi;
        }
        __syncthreads();

        if (tid == 0u) {
            float gv = s_wv[0];
            uint32_t gi = s_wi[0];
            for (uint32_t w = 1u; w < 16u; ++w) {
                if (ds41_better_choice(s_wv[w], s_wi[w], gv, gi)) {
                    gv = s_wv[w];
                    gi = s_wi[w];
                }
            }
            if (gi < num_experts) {
                s_used[gi] = 1u;
                out_ids[slot] = static_cast<int32_t>(gi);
                out_wts[slot] = s_scores[gi]; // raw score (bias excluded!)
            } else {
                out_ids[slot] = -1;
                out_wts[slot] = 0.0f;
            }
        }
        __syncthreads();
    }

    // Normalize selected raw scores (bias excluded!) and multiply by scaling_factor (1.5).
    if (tid == 0u) {
        double denom = 0.0;
        for (uint32_t slot = 0u; slot < top_k; ++slot) {
            denom = __dadd_rn(denom, static_cast<double>(out_wts[slot]));
        }
        const double sc_d = static_cast<double>(scaling_factor);
        for (uint32_t slot = 0u; slot < top_k; ++slot) {
            if (denom > 0.0) {
                out_wts[slot] = static_cast<float>(__dmul_rn(sc_d, __ddiv_rn(static_cast<double>(out_wts[slot]), denom)));
            } else {
                out_wts[slot] = 0.0f;
            }
        }
    }
}

// ============================================================================
// 2. Plain F16/BF16 Linear y = x @ W^T (rows <= 8: G0 rows-exact GEMV)
// ============================================================================

// Standard GEMV: 8 warps per block, 1 warp per output feature n.
template <bool WIsF16, bool OutIsF32, uint32_t R>
__launch_bounds__(256)
__global__ void ds41_plain_linear_gemv(const uint16_t* __restrict__ x,
                                       const uint16_t* __restrict__ w,
                                       void* __restrict__ y,
                                       uint32_t k,
                                       uint32_t n) {
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t out_n = blockIdx.x * 8u + warp_id;
    if (out_n >= n) {
        return;
    }

    const uint16_t* w_row = w + uint64_t(out_n) * k;
    float acc[R];
#pragma unroll
    for (uint32_t r = 0u; r < R; ++r) {
        acc[r] = 0.0f;
    }

    const bool vec_ok = ((k & 7u) == 0u) &&
                        ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) &&
                        ((reinterpret_cast<uintptr_t>(w_row) & 15u) == 0u);
    if (vec_ok) {
        const uint32_t kv = k >> 3;
        const uint4* wv = reinterpret_cast<const uint4*>(w_row);
        const uint4* xv = reinterpret_cast<const uint4*>(x);
        for (uint32_t v = lane; v < kv; v += 32u) {
            float wf[8];
            ds41_unpack8_w<WIsF16>(__ldg(wv + v), wf);
#pragma unroll
            for (uint32_t r = 0u; r < R; ++r) {
                float xf[8];
                ds41_unpack8_bf16(__ldg(xv + uint64_t(r) * kv + v), xf);
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    acc[r] = fmaf(wf[j], xf[j], acc[r]);
                }
            }
        }
    } else {
        for (uint32_t c = lane; c < k; c += 32u) {
            const float wval = ds41_w2f<WIsF16>(__ldg(w_row + c));
#pragma unroll
            for (uint32_t r = 0u; r < R; ++r) {
                const float xval = ds41_bf2f(__ldg(x + uint64_t(r) * k + c));
                acc[r] = fmaf(wval, xval, acc[r]);
            }
        }
    }

#pragma unroll
    for (uint32_t r = 0u; r < R; ++r) {
        const float sum = ds41_warp_sum_f32(acc[r]);
        if (lane == 0u) {
            ds41_store_y<OutIsF32>(y, uint64_t(r) * n + out_n, sum);
        }
    }
}

// Small-N GEMV (n <= 128 && k >= 1024, e.g. indexer.weights_proj [32, 5120]):
// 1 block of 8 warps per output n; reduced in fixed ascending warp order 0..7 (G0 bit-exact).
template <bool WIsF16, bool OutIsF32, uint32_t R>
__launch_bounds__(256)
__global__ void ds41_plain_linear_gemv_smalln(const uint16_t* __restrict__ x,
                                              const uint16_t* __restrict__ w,
                                              void* __restrict__ y,
                                              uint32_t k,
                                              uint32_t n) {
    __shared__ float red[8][R];
    const uint32_t out_n = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane = tid & 31u;

    const uint16_t* w_row = w + uint64_t(out_n) * k;
    float acc[R];
#pragma unroll
    for (uint32_t r = 0u; r < R; ++r) {
        acc[r] = 0.0f;
    }

    const bool vec_ok = ((k & 7u) == 0u) &&
                        ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) &&
                        ((reinterpret_cast<uintptr_t>(w_row) & 15u) == 0u);
    if (vec_ok) {
        const uint32_t kv = k >> 3;
        const uint4* wv = reinterpret_cast<const uint4*>(w_row);
        const uint4* xv = reinterpret_cast<const uint4*>(x);
        for (uint32_t v = tid; v < kv; v += 256u) {
            float wf[8];
            ds41_unpack8_w<WIsF16>(__ldg(wv + v), wf);
#pragma unroll
            for (uint32_t r = 0u; r < R; ++r) {
                float xf[8];
                ds41_unpack8_bf16(__ldg(xv + uint64_t(r) * kv + v), xf);
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    acc[r] = fmaf(wf[j], xf[j], acc[r]);
                }
            }
        }
    } else {
        for (uint32_t c = tid; c < k; c += 256u) {
            const float wval = ds41_w2f<WIsF16>(__ldg(w_row + c));
#pragma unroll
            for (uint32_t r = 0u; r < R; ++r) {
                const float xval = ds41_bf2f(__ldg(x + uint64_t(r) * k + c));
                acc[r] = fmaf(wval, xval, acc[r]);
            }
        }
    }

#pragma unroll
    for (uint32_t r = 0u; r < R; ++r) {
        const float wsum = ds41_warp_sum_f32(acc[r]);
        if (lane == 0u) {
            red[warp_id][r] = wsum;
        }
    }
    __syncthreads();

    if (warp_id == 0u && lane < R) {
        float total = red[0][lane];
#pragma unroll
        for (uint32_t wi = 1u; wi < 8u; ++wi) {
            total = __fadd_rn(total, red[wi][lane]);
        }
        ds41_store_y<OutIsF32>(y, uint64_t(lane) * n + out_n, total);
    }
}

// ============================================================================
// 3. Plain F16/BF16 Linear Prefill Tiled GEMM (rows > 8)
//    Tile: BM=64, BN=128, BK=16, block=(16, 16) = 256 threads (each 4x8 outputs).
// ============================================================================
template <bool WIsF16, bool OutIsF32>
__launch_bounds__(256)
__global__ void ds41_plain_linear_gemm(const uint16_t* __restrict__ x,
                                       const uint16_t* __restrict__ w,
                                       void* __restrict__ y,
                                       uint32_t rows,
                                       uint32_t k,
                                       uint32_t n) {
    constexpr uint32_t kBM = 64u;
    constexpr uint32_t kBN = 128u;
    constexpr uint32_t kBK = 16u;

    __shared__ float sA[kBK][kBM + 1u]; // transposed for coalesced broadcast
    __shared__ float sB[kBK][kBN + 1u];

    const uint32_t tx = threadIdx.x; // 0..15
    const uint32_t ty = threadIdx.y; // 0..15
    const uint32_t tid = ty * 16u + tx;

    const uint32_t m0 = blockIdx.y * kBM;
    const uint32_t n0 = blockIdx.x * kBN;

    float acc[4][8];
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            acc[i][j] = 0.0f;
        }
    }

    for (uint32_t k0 = 0u; k0 < k; k0 += kBK) {
        // Load A tile [kBM, kBK] -> sA[bk][bm]: 64 * 16 = 1024 elems (4 per thread)
#pragma unroll
        for (uint32_t step = 0u; step < 4u; ++step) {
            const uint32_t idx = tid + step * 256u;
            const uint32_t bm = idx >> 4;
            const uint32_t bk = idx & 15u;
            const uint32_t gm = m0 + bm;
            const uint32_t gk = k0 + bk;
            sA[bk][bm] = (gm < rows && gk < k) ? ds41_bf2f(__ldg(x + uint64_t(gm) * k + gk)) : 0.0f;
        }
        // Load B tile W[n0..n0+127, k0..k0+15] -> sB[bk][bn]: 128 * 16 = 2048 elems (8 per thread)
#pragma unroll
        for (uint32_t step = 0u; step < 8u; ++step) {
            const uint32_t idx = tid + step * 256u;
            const uint32_t bn = idx >> 4;
            const uint32_t bk = idx & 15u;
            const uint32_t gn = n0 + bn;
            const uint32_t gk = k0 + bk;
            sB[bk][bn] = (gn < n && gk < k) ? ds41_w2f<WIsF16>(__ldg(w + uint64_t(gn) * k + gk)) : 0.0f;
        }
        __syncthreads();

#pragma unroll
        for (uint32_t bk = 0u; bk < kBK; ++bk) {
            float a_reg[4];
            float b_reg[8];
#pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                a_reg[i] = sA[bk][ty * 4u + i];
            }
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                b_reg[j] = sB[bk][tx * 8u + j];
            }
#pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    acc[i][j] = fmaf(a_reg[i], b_reg[j], acc[i][j]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const uint32_t gm = m0 + ty * 4u + i;
        if (gm < rows) {
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t gn = n0 + tx * 8u + j;
                if (gn < n) {
                    ds41_store_y<OutIsF32>(y, uint64_t(gm) * n + gn, acc[i][j]);
                }
            }
        }
    }
}

namespace {

template <bool WIsF16, bool OutIsF32, uint32_t R>
cudaError_t dispatch_gemv_r(cudaStream_t s,
                            const uint16_t* x,
                            const uint16_t* w,
                            void* y,
                            uint32_t k,
                            uint32_t n) {
    if (n <= 128u && k >= 1024u) {
        ds41_plain_linear_gemv_smalln<WIsF16, OutIsF32, R><<<dim3(n), dim3(256u), 0, s>>>(x, w, y, k, n);
    } else {
        ds41_plain_linear_gemv<WIsF16, OutIsF32, R><<<dim3(ceil_div(n, 8u)), dim3(256u), 0, s>>>(x, w, y, k, n);
    }
    return cudaGetLastError();
}

template <bool WIsF16, bool OutIsF32>
cudaError_t dispatch_plain_linear_typed(cudaStream_t s,
                                        const uint16_t* x,
                                        const uint16_t* w,
                                        void* y,
                                        uint32_t rows,
                                        uint32_t k,
                                        uint32_t n) {
    switch (rows) {
        case 1u: return dispatch_gemv_r<WIsF16, OutIsF32, 1u>(s, x, w, y, k, n);
        case 2u: return dispatch_gemv_r<WIsF16, OutIsF32, 2u>(s, x, w, y, k, n);
        case 3u: return dispatch_gemv_r<WIsF16, OutIsF32, 3u>(s, x, w, y, k, n);
        case 4u: return dispatch_gemv_r<WIsF16, OutIsF32, 4u>(s, x, w, y, k, n);
        case 5u: return dispatch_gemv_r<WIsF16, OutIsF32, 5u>(s, x, w, y, k, n);
        case 6u: return dispatch_gemv_r<WIsF16, OutIsF32, 6u>(s, x, w, y, k, n);
        case 7u: return dispatch_gemv_r<WIsF16, OutIsF32, 7u>(s, x, w, y, k, n);
        case 8u: return dispatch_gemv_r<WIsF16, OutIsF32, 8u>(s, x, w, y, k, n);
        default: {
            const dim3 grid(ceil_div(n, 128u), ceil_div(rows, 64u));
            const dim3 block(16u, 16u);
            ds41_plain_linear_gemm<WIsF16, OutIsF32><<<grid, block, 0, s>>>(x, w, y, rows, k, n);
            return cudaGetLastError();
        }
    }
}

} // namespace

// ============================================================================
// Public Launchers
// ============================================================================

Status moe_route_sqrtsoftplus(CudaStream& stream,
                              const BufferView& x_bf16,
                              const BufferView& gate_w_bf16,
                              const BufferView& gate_bias_f32,
                              const BufferView& topk_ids_i32,
                              const BufferView& topk_wts_f32,
                              uint32_t rows,
                              uint32_t num_experts,
                              uint32_t top_k,
                              float scaling_factor) {
    if (rows == 0u) {
        return Status::Ok();
    }
    if (num_experts == 0u || num_experts > kRouteMaxSmemExperts || top_k == 0u || top_k > num_experts ||
        !x_bf16.valid() || !gate_w_bf16.valid() || !gate_bias_f32.valid() ||
        !topk_ids_i32.valid() || !topk_wts_f32.valid()) {
        return Status::Err(ErrorCode::InvalidArgument, "moe_route_sqrtsoftplus: invalid argument");
    }
    const uint64_t denom = uint64_t(num_experts) * sizeof(uint16_t);
    if ((gate_w_bf16.size % denom) != 0u) {
        return Status::Err(ErrorCode::InvalidArgument, "moe_route_sqrtsoftplus: gate_w_bf16 size not divisible by E");
    }
    const uint32_t k_dim = static_cast<uint32_t>(gate_w_bf16.size / denom);
    if (k_dim == 0u ||
        x_bf16.size < uint64_t(rows) * k_dim * sizeof(uint16_t) ||
        gate_bias_f32.size < uint64_t(num_experts) * sizeof(float) ||
        topk_ids_i32.size < uint64_t(rows) * top_k * sizeof(int32_t) ||
        topk_wts_f32.size < uint64_t(rows) * top_k * sizeof(float)) {
        return Status::Err(ErrorCode::InvalidArgument, "moe_route_sqrtsoftplus: buffer too small");
    }

    cudaStream_t s = static_cast<cudaStream_t>(stream.raw_stream());
    ds41_moe_route_sqrtsoftplus<<<dim3(rows), dim3(512u), 0, s>>>(
        x_bf16.dev_ptr<uint16_t>(),
        gate_w_bf16.dev_ptr<uint16_t>(),
        gate_bias_f32.dev_ptr<float>(),
        topk_ids_i32.dev_ptr<int32_t>(),
        topk_wts_f32.dev_ptr<float>(),
        k_dim,
        num_experts,
        top_k,
        scaling_factor);
    const cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? Status::Ok() : cuda_err(err, "moe_route_sqrtsoftplus");
}

Status plain_linear(CudaStream& stream,
                    const BufferView& x_bf16,
                    const BufferView& w_mat,
                    const BufferView& y_out,
                    uint32_t rows,
                    uint32_t k,
                    uint32_t n,
                    bool w_is_f16,
                    bool out_is_f32) {
    if (rows == 0u || n == 0u) {
        return Status::Ok();
    }
    if (k == 0u || !x_bf16.valid() || !w_mat.valid() || !y_out.valid()) {
        return Status::Err(ErrorCode::InvalidArgument, "plain_linear: invalid argument");
    }
    const uint64_t y_elem_bytes = out_is_f32 ? sizeof(float) : sizeof(uint16_t);
    if (x_bf16.size < uint64_t(rows) * k * sizeof(uint16_t) ||
        w_mat.size < uint64_t(n) * k * sizeof(uint16_t) ||
        y_out.size < uint64_t(rows) * n * y_elem_bytes) {
        return Status::Err(ErrorCode::InvalidArgument, "plain_linear: buffer too small");
    }

    cudaStream_t s = static_cast<cudaStream_t>(stream.raw_stream());
    const uint16_t* xp = x_bf16.dev_ptr<uint16_t>();
    const uint16_t* wp = w_mat.dev_ptr<uint16_t>();
    void* yp = y_out.dev_ptr<void>();

    cudaError_t err = cudaSuccess;
    if (w_is_f16 && out_is_f32) {
        err = dispatch_plain_linear_typed<true, true>(s, xp, wp, yp, rows, k, n);
    } else if (w_is_f16 && !out_is_f32) {
        err = dispatch_plain_linear_typed<true, false>(s, xp, wp, yp, rows, k, n);
    } else if (!w_is_f16 && out_is_f32) {
        err = dispatch_plain_linear_typed<false, true>(s, xp, wp, yp, rows, k, n);
    } else {
        err = dispatch_plain_linear_typed<false, false>(s, xp, wp, yp, rows, k, n);
    }
    return (err == cudaSuccess) ? Status::Ok() : cuda_err(err, "plain_linear");
}

} // namespace stator::deepseek_v41::kernels
