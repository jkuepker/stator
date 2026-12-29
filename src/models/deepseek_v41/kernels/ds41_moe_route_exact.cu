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
inline constexpr uint32_t kRouteTcPerLane = 12u;                       // W7 router: experts per lane (registers)
inline constexpr uint32_t kRouteTcMaxExperts = kRouteTcPerLane * 32u;  // 384
inline constexpr uint32_t kRouteTcMaxTopK = 32u;                       // one winner per lane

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

template <bool OutIsF32>
__device__ __forceinline__ void ds41_store_y2(void* y_out,
                                              uint64_t idx0,
                                              uint32_t c0,
                                              uint32_t n,
                                              float v0,
                                              float v1,
                                              bool vec2_ok) {
    if (vec2_ok && (c0 + 1u < n)) {
        if constexpr (OutIsF32) {
            float2 p;
            p.x = v0;
            p.y = v1;
            *reinterpret_cast<float2*>(static_cast<float*>(y_out) + idx0) = p;
        } else {
            const uint32_t p = static_cast<uint32_t>(ds41_f2bf(v0)) |
                               (static_cast<uint32_t>(ds41_f2bf(v1)) << 16);
            *reinterpret_cast<uint32_t*>(static_cast<uint16_t*>(y_out) + idx0) = p;
        }
        return;
    }
    if (c0 < n) ds41_store_y<OutIsF32>(y_out, idx0, v0);
    if (c0 + 1u < n) ds41_store_y<OutIsF32>(y_out, idx0 + 1u, v1);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void ds41_ldmatrix_x4(uint32_t& r0,
                                                 uint32_t& r1,
                                                 uint32_t& r2,
                                                 uint32_t& r3,
                                                 const void* smem_addr) {
    const uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(smem_addr));
    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(sa));
}
#endif

__device__ __forceinline__ void ds41_cp_async16(void* smem, const void* gmem, bool pred) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    const uint32_t src = pred ? 16u : 0u;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sa), "l"(gmem), "r"(src) : "memory");
#else
    uint4 v = {0u, 0u, 0u, 0u};
    if (pred) {
        v = *reinterpret_cast<const uint4*>(gmem);
    }
    *reinterpret_cast<uint4*>(smem) = v;
#endif
}

__device__ __forceinline__ void ds41_cp_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void ds41_cp_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
#endif
}

template <bool IsF16>
__device__ __forceinline__ void ds41_mma_m16n8k16(float (&d)[4],
                                                  uint32_t a0,
                                                  uint32_t a1,
                                                  uint32_t a2,
                                                  uint32_t a3,
                                                  uint32_t b0,
                                                  uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (IsF16) {
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, "
                     "{%8, %9}, {%0, %1, %2, %3};\n"
                     : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                     : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    } else {
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, "
                     "{%8, %9}, {%0, %1, %2, %3};\n"
                     : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                     : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
#else
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t t = lane & 3u;
    float res[4];
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const uint32_t row = g + 8u * (i >> 1);
        const uint32_t col = 2u * t + (i & 1u);
        float sum = d[i];
        for (uint32_t kk = 0u; kk < 16u; ++kk) {
            const uint32_t la = (row & 7u) * 4u + ((kk & 7u) >> 1);
            const uint32_t ra = (row >> 3) + 2u * (kk >> 3);
            const uint32_t x0 = __shfl_sync(kFullMask, a0, la);
            const uint32_t x1 = __shfl_sync(kFullMask, a1, la);
            const uint32_t x2 = __shfl_sync(kFullMask, a2, la);
            const uint32_t x3 = __shfl_sync(kFullMask, a3, la);
            const uint32_t ar = (ra == 0u) ? x0 : ((ra == 1u) ? x1 : ((ra == 2u) ? x2 : x3));
            const uint32_t lb = col * 4u + ((kk & 7u) >> 1);
            const uint32_t y0 = __shfl_sync(kFullMask, b0, lb);
            const uint32_t y1 = __shfl_sync(kFullMask, b1, lb);
            const uint32_t br = ((kk >> 3) != 0u) ? y1 : y0;
            const uint16_t ah = static_cast<uint16_t>(((kk & 1u) != 0u) ? (ar >> 16) : (ar & 0xFFFFu));
            const uint16_t bh = static_cast<uint16_t>(((kk & 1u) != 0u) ? (br >> 16) : (br & 0xFFFFu));
            const float af = ds41_w2f<IsF16>(ah);
            const float bf = ds41_w2f<IsF16>(bh);
            sum = fmaf(af, bf, sum);
        }
        res[i] = sum;
    }
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        d[i] = res[i];
    }
#endif
}

__device__ __forceinline__ uint16_t ds41_bf16_to_f16_u16(uint16_t bf) {
    const __half h = __float2half_rn(ds41_bf2f(bf));
    return __half_as_ushort(h);
}

__device__ __forceinline__ uint32_t ds41_bf16x2_to_f16x2(uint32_t bf2) {
    const float f0 = __uint_as_float(bf2 << 16);
    const float f1 = __uint_as_float(bf2 & 0xFFFF0000u);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t out;
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(f0), "f"(f1));
    return out;
#else
    const uint16_t h0 = __half_as_ushort(__float2half_rn(f0));
    const uint16_t h1 = __half_as_ushort(__float2half_rn(f1));
    return static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
#endif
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
// 1b. Wave 7 prefill router, second half: top-k over precomputed F32 logits [rows, E]
//     (the logits come from the BF16 tensor-core GEMM below, rows > 8 only).
//     One warp per row, 8 rows per CTA, no SMEM. Same score / choice / tie-break / FP64 normalisation as
//     ds41_moe_route_sqrtsoftplus, so equal logits give bit-equal ids and weights.
//     Each round takes the best expert ranked strictly after the previous winner in the total order of
//     ds41_better_choice, which replaces the "used" flags.
// ============================================================================
__launch_bounds__(256, 2)
__global__ void ds41_moe_route_topk_logits(const float* __restrict__ logits,
                                           const float* __restrict__ gate_bias,
                                           int32_t* __restrict__ topk_ids,
                                           float* __restrict__ topk_wts,
                                           uint32_t rows,
                                           uint32_t num_experts,
                                           uint32_t top_k,
                                           float scaling_factor) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r = blockIdx.x * 8u + (threadIdx.x >> 5);
    if (r >= rows) {
        return; // warp-uniform
    }
    const float* z_row = logits + uint64_t(r) * num_experts;

    float choice[kRouteTcPerLane];
#pragma unroll
    for (uint32_t i = 0u; i < kRouteTcPerLane; ++i) {
        const uint32_t e = lane + i * 32u;
        choice[i] = 0.0f;
        if (e < num_experts) {
            const float sp = ds41_stable_softplus(__ldg(z_row + e));
            choice[i] = __fadd_rn(sqrtf(fmaxf(sp, 0.0f)), __ldg(gate_bias + e));
        }
    }

    float pv = 0.0f;
    uint32_t pi = 0xFFFFFFFFu;
    int32_t my_id = -1;     // lane s keeps the winner of slot s (top_k <= 32)
    float my_score = 0.0f;
    for (uint32_t slot = 0u; slot < top_k; ++slot) {
        float bv = __uint_as_float(0xFF800000u);
        uint32_t bi = 0xFFFFFFFFu;
#pragma unroll
        for (uint32_t i = 0u; i < kRouteTcPerLane; ++i) {
            const uint32_t e = lane + i * 32u;
            const bool open = (e < num_experts) && (slot == 0u || ds41_better_choice(pv, pi, choice[i], e));
            if (open && ds41_better_choice(choice[i], e, bv, bi)) {
                bv = choice[i];
                bi = e;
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
        if (lane == slot && bi < num_experts) {
            my_id = static_cast<int32_t>(bi);
            my_score = sqrtf(fmaxf(ds41_stable_softplus(__ldg(z_row + bi)), 0.0f)); // raw score (bias excluded!)
        }
        pv = bv;
        pi = bi;
    }

    double denom = 0.0;
    for (uint32_t slot = 0u; slot < top_k; ++slot) {
        denom = __dadd_rn(denom, static_cast<double>(__shfl_sync(kFullMask, my_score, slot)));
    }
    if (lane < top_k) {
        const uint64_t o = uint64_t(r) * top_k + lane;
        topk_ids[o] = my_id;
        topk_wts[o] = (denom > 0.0)
                          ? static_cast<float>(__dmul_rn(static_cast<double>(scaling_factor),
                                                         __ddiv_rn(static_cast<double>(my_score), denom)))
                          : 0.0f;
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
// 3. Plain F16/BF16 Linear Prefill Tensor Core MMA GEMM (rows > 8, sm_121a)
//    Tile: BM=64, BN=128, BK=32, Stride=40 (80 B/row: 16B aligned + 0 bank conflicts).
//    8 warps (2x4), each computes 32x32 via ldmatrix.x4 + mma.sync.aligned.m16n8k16 (NO tcgen05/TMEM).
//    L2-cache serpentine M-major CTA swizzling (group_n = 8 or 4 N-tiles resident in GB10 24 MB L2).
//    Double-buffered SMEM (30 KiB) with cp.async for aligned loads + safe scalar tail.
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
    constexpr uint32_t kBK = 32u;
    constexpr uint32_t kStride = 40u; // 80 bytes/row -> 16B aligned & 0-way SMEM bank conflicts

    __shared__ __align__(16) uint16_t sA[2][kBM * kStride];
    __shared__ __align__(16) uint16_t sB[2][kBN * kStride];

    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wm = warp_id >> 2;  // 0..1 (32 rows each)
    const uint32_t wn = warp_id & 3u;  // 0..3 (32 cols each)
    const uint32_t g = lane >> 2;      // 0..7
    const uint32_t t = lane & 3u;      // 0..3

    // L2-cache serpentine M-major CTA swizzle: keep `group_n` N-tiles of W <= 14 MB (hot in 24 MB L2)
    // across all M-tiles so W is fetched from LPDDR5X once instead of M_tiles times.
    const uint32_t m_tiles = (rows + kBM - 1u) / kBM;
    const uint32_t n_tiles_n = (n + kBN - 1u) / kBN;
    const uint32_t group_n = (uint64_t(k) * uint64_t(kBN) * 2u * 8u <= 14u * 1024u * 1024u) ? 8u : 4u;
    const uint32_t bid = blockIdx.x;
    const uint32_t group_size = group_n * m_tiles;
    const uint32_t group_id = bid / group_size;
    const uint32_t n_start = group_id * group_n;
    const uint32_t g_width = (n_tiles_n - n_start < group_n) ? (n_tiles_n - n_start) : group_n;
    const uint32_t in_group = bid - group_id * group_size;
    const uint32_t n_tile = n_start + (in_group % g_width);
    const uint32_t m_raw = in_group / g_width;
    const uint32_t m_tile = ((group_id & 1u) != 0u) ? (m_tiles - 1u - m_raw) : m_raw;

    const uint32_t m0 = m_tile * kBM;
    const uint32_t n0 = n_tile * kBN;

    float acc[2][4][4];
#pragma unroll
    for (uint32_t mi = 0u; mi < 2u; ++mi) {
#pragma unroll
        for (uint32_t ni = 0u; ni < 4u; ++ni) {
#pragma unroll
            for (uint32_t e = 0u; e < 4u; ++e) {
                acc[mi][ni][e] = 0.0f;
            }
        }
    }

    const bool fast_aligned = ((k & 7u) == 0u) &&
                              ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) &&
                              ((reinterpret_cast<uintptr_t>(w) & 15u) == 0u);
    const uint32_t n_tiles = (k + kBK - 1u) / kBK;

    auto stage_tile = [&](uint32_t tile_idx, uint32_t buf) {
        const uint32_t k0 = tile_idx * kBK;
        // Stage B (W[n0..n0+127, k0..k0+31]): 128 * 32 = 4096 u16 = 512 uint4 (2 per thread)
        if (fast_aligned) {
#pragma unroll
            for (uint32_t step = 0u; step < 2u; ++step) {
                const uint32_t seg = tid + step * 256u;
                const uint32_t bn = seg >> 2;
                const uint32_t ck = (seg & 3u) << 3;
                const uint32_t gn = n0 + bn;
                const uint32_t gk = k0 + ck;
                const bool ok = (gn < n) && (gk < k);
                const uint16_t* src = ok ? (w + uint64_t(gn) * k + gk) : w;
                ds41_cp_async16(&sB[buf][bn * kStride + ck], src, ok);
            }
        } else {
#pragma unroll
            for (uint32_t step = 0u; step < 16u; ++step) {
                const uint32_t idx = tid + step * 256u;
                const uint32_t bn = idx >> 5;
                const uint32_t bk = idx & 31u;
                const uint32_t gn = n0 + bn;
                const uint32_t gk = k0 + bk;
                sB[buf][bn * kStride + bk] = (gn < n && gk < k) ? __ldg(w + uint64_t(gn) * k + gk) : 0u;
            }
        }

        // Stage A (x[m0..m0+63, k0..k0+31]): 64 * 32 = 2048 u16 = 256 uint4 (1 per thread)
        if constexpr (!WIsF16) {
            if (fast_aligned) {
                const uint32_t bm = tid >> 2;
                const uint32_t ck = (tid & 3u) << 3;
                const uint32_t gm = m0 + bm;
                const uint32_t gk = k0 + ck;
                const bool ok = (gm < rows) && (gk < k);
                const uint16_t* src = ok ? (x + uint64_t(gm) * k + gk) : x;
                ds41_cp_async16(&sA[buf][bm * kStride + ck], src, ok);
            } else {
#pragma unroll
                for (uint32_t step = 0u; step < 8u; ++step) {
                    const uint32_t idx = tid + step * 256u;
                    const uint32_t bm = idx >> 5;
                    const uint32_t bk = idx & 31u;
                    const uint32_t gm = m0 + bm;
                    const uint32_t gk = k0 + bk;
                    sA[buf][bm * kStride + bk] = (gm < rows && gk < k) ? __ldg(x + uint64_t(gm) * k + gk) : 0u;
                }
            }
        } else {
            // W is F16, x is BF16 -> convert x BF16 -> F16 on SMEM load (overlaps with sB cp.async!)
            if (fast_aligned) {
                const uint32_t bm = tid >> 2;
                const uint32_t ck = (tid & 3u) << 3;
                const uint32_t gm = m0 + bm;
                const uint32_t gk = k0 + ck;
                uint4 out4 = {0u, 0u, 0u, 0u};
                if (gm < rows && gk < k) {
                    const uint4 in4 = __ldg(reinterpret_cast<const uint4*>(x + uint64_t(gm) * k + gk));
                    out4.x = ds41_bf16x2_to_f16x2(in4.x);
                    out4.y = ds41_bf16x2_to_f16x2(in4.y);
                    out4.z = ds41_bf16x2_to_f16x2(in4.z);
                    out4.w = ds41_bf16x2_to_f16x2(in4.w);
                }
                *reinterpret_cast<uint4*>(&sA[buf][bm * kStride + ck]) = out4;
            } else {
#pragma unroll
                for (uint32_t step = 0u; step < 8u; ++step) {
                    const uint32_t idx = tid + step * 256u;
                    const uint32_t bm = idx >> 5;
                    const uint32_t bk = idx & 31u;
                    const uint32_t gm = m0 + bm;
                    const uint32_t gk = k0 + bk;
                    sA[buf][bm * kStride + bk] =
                        (gm < rows && gk < k) ? ds41_bf16_to_f16_u16(__ldg(x + uint64_t(gm) * k + gk)) : 0u;
                }
            }
        }
    };

    stage_tile(0u, 0u);
    if (fast_aligned) {
        ds41_cp_commit();
    }

    for (uint32_t tile = 0u; tile < n_tiles; ++tile) {
        const uint32_t cur = tile & 1u;
        const uint32_t nxt = cur ^ 1u;
        if (tile + 1u < n_tiles) {
            stage_tile(tile + 1u, nxt);
            if (fast_aligned) {
                ds41_cp_commit();
                ds41_cp_wait<1>();
            }
        } else if (fast_aligned) {
            ds41_cp_wait<0>();
        }
        __syncthreads();

#pragma unroll
        for (uint32_t ks = 0u; ks < 2u; ++ks) {
            const uint32_t koff = ks * 16u;
            uint32_t a_reg[2][4];
            uint32_t b_reg[4][2];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            const uint32_t ld_sub = lane >> 3;
            const uint32_t ld_row = lane & 7u;
            const uint32_t ld_col_a = koff + ((ld_sub >> 1) << 3);
            const uint32_t ld_row_a0 = wm * 32u + ((ld_sub & 1u) << 3) + ld_row;
            ds41_ldmatrix_x4(a_reg[0][0], a_reg[0][1], a_reg[0][2], a_reg[0][3],
                             &sA[cur][ld_row_a0 * kStride + ld_col_a]);
            ds41_ldmatrix_x4(a_reg[1][0], a_reg[1][1], a_reg[1][2], a_reg[1][3],
                             &sA[cur][(ld_row_a0 + 16u) * kStride + ld_col_a]);

            const uint32_t ld_col_b = koff + ((ld_sub & 1u) << 3);
            const uint32_t ld_row_b0 = wn * 32u + ((ld_sub >> 1) << 3) + ld_row;
            ds41_ldmatrix_x4(b_reg[0][0], b_reg[0][1], b_reg[1][0], b_reg[1][1],
                             &sB[cur][ld_row_b0 * kStride + ld_col_b]);
            ds41_ldmatrix_x4(b_reg[2][0], b_reg[2][1], b_reg[3][0], b_reg[3][1],
                             &sB[cur][(ld_row_b0 + 16u) * kStride + ld_col_b]);
#else
#pragma unroll
            for (uint32_t mi = 0u; mi < 2u; ++mi) {
                const uint32_t mr = wm * 32u + mi * 16u + g;
                a_reg[mi][0] = *reinterpret_cast<const uint32_t*>(&sA[cur][mr * kStride + koff + 2u * t]);
                a_reg[mi][1] = *reinterpret_cast<const uint32_t*>(&sA[cur][(mr + 8u) * kStride + koff + 2u * t]);
                a_reg[mi][2] = *reinterpret_cast<const uint32_t*>(&sA[cur][mr * kStride + koff + 8u + 2u * t]);
                a_reg[mi][3] = *reinterpret_cast<const uint32_t*>(&sA[cur][(mr + 8u) * kStride + koff + 8u + 2u * t]);
            }
#pragma unroll
            for (uint32_t ni = 0u; ni < 4u; ++ni) {
                const uint32_t nr = wn * 32u + ni * 8u + g;
                b_reg[ni][0] = *reinterpret_cast<const uint32_t*>(&sB[cur][nr * kStride + koff + 2u * t]);
                b_reg[ni][1] = *reinterpret_cast<const uint32_t*>(&sB[cur][nr * kStride + koff + 8u + 2u * t]);
            }
#endif
#pragma unroll
            for (uint32_t mi = 0u; mi < 2u; ++mi) {
#pragma unroll
                for (uint32_t ni = 0u; ni < 4u; ++ni) {
                    ds41_mma_m16n8k16<WIsF16>(acc[mi][ni],
                                              a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3],
                                              b_reg[ni][0], b_reg[ni][1]);
                }
            }
        }
        __syncthreads();
    }

    const uint32_t y_align_mask = OutIsF32 ? 7u : 3u;
    const bool vec2_ok = ((n & 1u) == 0u) && ((reinterpret_cast<uintptr_t>(y) & y_align_mask) == 0u);

#pragma unroll
    for (uint32_t mi = 0u; mi < 2u; ++mi) {
        const uint32_t r0 = m0 + wm * 32u + mi * 16u + g;
        const uint32_t r1 = r0 + 8u;
#pragma unroll
        for (uint32_t ni = 0u; ni < 4u; ++ni) {
            const uint32_t c0 = n0 + wn * 32u + ni * 8u + 2u * t;
            if (r0 < rows) {
                ds41_store_y2<OutIsF32>(y, uint64_t(r0) * n + c0, c0, n, acc[mi][ni][0], acc[mi][ni][1], vec2_ok);
            }
            if (r1 < rows) {
                ds41_store_y2<OutIsF32>(y, uint64_t(r1) * n + c0, c0, n, acc[mi][ni][2], acc[mi][ni][3], vec2_ok);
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
            const uint32_t m_tiles = ceil_div(rows, 64u);
            const uint32_t n_tiles_n = ceil_div(n, 128u);
            const dim3 grid(m_tiles * n_tiles_n);
            const dim3 block(256u);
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

Status moe_route_sqrtsoftplus_tc(CudaStream& stream,
                                 const BufferView& x_bf16,
                                 const BufferView& gate_w_bf16,
                                 const BufferView& gate_bias_f32,
                                 const BufferView& logits_scratch_f32,
                                 const BufferView& topk_ids_i32,
                                 const BufferView& topk_wts_f32,
                                 uint32_t rows,
                                 uint32_t num_experts,
                                 uint32_t top_k,
                                 float scaling_factor) {
    if (rows <= kMaxTokensPerStep || num_experts > kRouteTcMaxExperts || top_k > kRouteTcMaxTopK) {
        return moe_route_sqrtsoftplus(stream, x_bf16, gate_w_bf16, gate_bias_f32, topk_ids_i32, topk_wts_f32, rows,
                                      num_experts, top_k, scaling_factor);
    }
    if (num_experts == 0u || top_k == 0u || top_k > num_experts || !x_bf16.valid() || !gate_w_bf16.valid() ||
        !gate_bias_f32.valid() || !logits_scratch_f32.valid() || !topk_ids_i32.valid() || !topk_wts_f32.valid()) {
        return Status::Err(ErrorCode::InvalidArgument, "moe_route_sqrtsoftplus_tc: invalid argument");
    }
    const uint64_t denom = uint64_t(num_experts) * sizeof(uint16_t);
    if ((gate_w_bf16.size % denom) != 0u) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "moe_route_sqrtsoftplus_tc: gate_w_bf16 size not divisible by E");
    }
    const uint32_t k_dim = static_cast<uint32_t>(gate_w_bf16.size / denom);
    if (gate_bias_f32.size < uint64_t(num_experts) * sizeof(float) ||
        topk_ids_i32.size < uint64_t(rows) * top_k * sizeof(int32_t) ||
        topk_wts_f32.size < uint64_t(rows) * top_k * sizeof(float)) {
        return Status::Err(ErrorCode::InvalidArgument, "moe_route_sqrtsoftplus_tc: buffer too small");
    }
    // rows > 8: BF16 m16n8k16 GEMM -> F32 logits (validates the x / logits sizes).
    const Status st = plain_linear(stream, x_bf16, gate_w_bf16, logits_scratch_f32, rows, k_dim, num_experts,
                                   false, true);
    if (!st.ok()) {
        return st;
    }
    cudaStream_t s = static_cast<cudaStream_t>(stream.raw_stream());
    ds41_moe_route_topk_logits<<<dim3(ceil_div(rows, 8u)), dim3(256u), 0, s>>>(
        logits_scratch_f32.dev_ptr<float>(),
        gate_bias_f32.dev_ptr<float>(),
        topk_ids_i32.dev_ptr<int32_t>(),
        topk_wts_f32.dev_ptr<float>(),
        rows,
        num_experts,
        top_k,
        scaling_factor);
    const cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? Status::Ok() : cuda_err(err, "moe_route_sqrtsoftplus_tc");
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
