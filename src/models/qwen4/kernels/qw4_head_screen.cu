// src/models/qwen4/kernels/qw4_head_screen.cu — Qwen4 FP8 HeadScreen (screening stages), sm_121a.
//
// Compiled with --use_fast_math (*_screen.cu rule; implies -ftz=true), which is acceptable ONLY because:
//   * the screening arithmetic that feeds the error bound is emitted as explicit NON-.ftz PTX (fma.rn.f32 /
//     add.rn.f32 / mul.rn.f32), so subnormal activations / weights are never flushed inside the FP8 dot products;
//   * every norm / error coefficient is accumulated in DOUBLE (unaffected by -ftz / -prec-*) and rounded UP;
//   * the candidate test is conservative (`!(ub < T)`: NaN counts as candidate) with a relative + absolute slack;
//   * the EXACT stages (threshold dot, candidate verification, full-vocab fallback, which must match the eager BF16
//     GEMV bit for bit) live in the IEEE-strict qw4_decode_graph.cu (host launchers in qw4_graph_ctrl.cuh).
//
// Bound (see qw4_graph_ctrl.cuh): |exact_fp32(v) - approx(v)| <= coeff[v] * ||x||_2 with
//   coeff[v] = 1.001 * ( ||E_v||_2 (1 + g) + 2 g ||W_v||_2 ),  g = 1.01 (D + 4) 2^-24,  E = W - scale * e4m3(code).
// T = exact logit of the approximate argmax row is an achievable logit, so rows with upper bound < T can neither
// win nor tie. Pipeline (all device-side, zero host branches => CUDA-graph capturable):
//   prep -> pass1 (FP8 dot + approx argmax) -> exact_best (T) -> collect (<= 64 ids, true count kept)
//        -> exact_verify (candidates, or the whole vocabulary when count > 64) -> finalize.

#include "qw4_common.cuh"
#include "qw4_graph_ctrl.cuh"

#include "models/qwen4/qwen4_batch_decode.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <utility>

namespace stator::qwen4 {
static_assert(kMaxHeadScreenBatch == kMaxBatchDecode, "kMaxHeadScreenBatch must equal kMaxBatchDecode");
} // namespace stator::qwen4

namespace stator::qwen4::detail {

// ---- non-.ftz IEEE-RN single precision (explicit PTX; unaffected by --use_fast_math) -------------------------------
__device__ __forceinline__ float hs_fma(float a, float b, float c) {
    float r;
    asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c));
    return r;
}
__device__ __forceinline__ float hs_add(float a, float b) {
    float r;
    asm("add.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}
__device__ __forceinline__ float hs_mul(float a, float b) {
    float r;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
// Hardware SM120+/SM121 FP8 E4M3x2 -> F16x2 -> F32x2 decode (exact for all finite E4M3, non-.ftz).
__device__ __forceinline__ void hs_decode4(uint32_t word, float* out) {
    asm("{\n\t"
        ".reg .b16 b01, b23, h0, h1, h2, h3;\n\t"
        ".reg .b32 p01, p23;\n\t"
        "mov.b32 {b01, b23}, %4;\n\t"
        "cvt.rn.f16x2.e4m3x2 p01, b01;\n\t"
        "cvt.rn.f16x2.e4m3x2 p23, b23;\n\t"
        "mov.b32 {h0, h1}, p01;\n\t"
        "mov.b32 {h2, h3}, p23;\n\t"
        "cvt.f32.f16 %0, h0;\n\t"
        "cvt.f32.f16 %1, h1;\n\t"
        "cvt.f32.f16 %2, h2;\n\t"
        "cvt.f32.f16 %3, h3;\n\t"
        "}\n"
        : "=f"(out[0]), "=f"(out[1]), "=f"(out[2]), "=f"(out[3])
        : "r"(word));
}
#endif

__device__ __forceinline__ void hs_decode16(uint4 wq4, const float* lut, float* wf) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    (void)lut;
    hs_decode4(wq4.x, &wf[0]);
    hs_decode4(wq4.y, &wf[4]);
    hs_decode4(wq4.z, &wf[8]);
    hs_decode4(wq4.w, &wf[12]);
#else
    const uint32_t w0 = wq4.x;
    const uint32_t w1 = wq4.y;
    const uint32_t w2 = wq4.z;
    const uint32_t w3 = wq4.w;
    wf[0]  = lut[w0 & 0xFFu];
    wf[1]  = lut[(w0 >> 8) & 0xFFu];
    wf[2]  = lut[(w0 >> 16) & 0xFFu];
    wf[3]  = lut[w0 >> 24];
    wf[4]  = lut[w1 & 0xFFu];
    wf[5]  = lut[(w1 >> 8) & 0xFFu];
    wf[6]  = lut[(w1 >> 16) & 0xFFu];
    wf[7]  = lut[w1 >> 24];
    wf[8]  = lut[w2 & 0xFFu];
    wf[9]  = lut[(w2 >> 8) & 0xFFu];
    wf[10] = lut[(w2 >> 16) & 0xFFu];
    wf[11] = lut[w2 >> 24];
    wf[12] = lut[w3 & 0xFFu];
    wf[13] = lut[(w3 >> 8) & 0xFFu];
    wf[14] = lut[(w3 >> 16) & 0xFFu];
    wf[15] = lut[w3 >> 24];
#endif
}

__device__ __forceinline__ float hs_warp_sum(float v) {
    v = hs_add(v, __shfl_xor_sync(kQw4FullMask, v, 16));
    v = hs_add(v, __shfl_xor_sync(kQw4FullMask, v, 8));
    v = hs_add(v, __shfl_xor_sync(kQw4FullMask, v, 4));
    v = hs_add(v, __shfl_xor_sync(kQw4FullMask, v, 2));
    v = hs_add(v, __shfl_xor_sync(kQw4FullMask, v, 1));
    return v;
}

// 256-thread block reductions (all threads must call; `red` holds >= 8 elements).
__device__ __forceinline__ float hs_block_max(float v, float* red) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(kQw4FullMask, v, off));
    }
    if ((threadIdx.x & 31u) == 0u) {
        red[threadIdx.x >> 5] = v;
    }
    __syncthreads();
    float r = red[0];
#pragma unroll
    for (uint32_t i = 1u; i < 8u; ++i) {
        r = fmaxf(r, red[i]);
    }
    __syncthreads();
    return r;
}

__device__ __forceinline__ double hs_block_sum(double v, double* red) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(kQw4FullMask, v, off);
    }
    if ((threadIdx.x & 31u) == 0u) {
        red[threadIdx.x >> 5] = v;
    }
    __syncthreads();
    double r = red[0];
#pragma unroll
    for (uint32_t i = 1u; i < 8u; ++i) {
        r += red[i];
    }
    __syncthreads();
    return r;
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_head_screen_quant. Grid V x 256: one block per lm_head row.
//   scale = absmax / 448; code = e4m3_satfinite(w / scale); coeff from double-precision ||E||_2, ||W||_2.
// ---------------------------------------------------------------------------------------------------------------
__global__ void qw4_head_screen_quant(const uint16_t* w, uint8_t* wq, float* scale_out, float* coeff_out, uint32_t dim) {
    __shared__ float  red_f[8];
    __shared__ double red_d[8];
    const uint32_t  row = blockIdx.x;
    const uint32_t  tid = threadIdx.x;
    const uint16_t* wr  = w + uint64_t(row) * dim;
    uint8_t*        qr  = wq + uint64_t(row) * dim;

    float amax = 0.0f;
    for (uint32_t d = tid; d < dim; d += 256u) {
        amax = fmaxf(amax, fabsf(qw4_bf2f(wr[d])));
    }
    amax = hs_block_max(amax, red_f);
    // max(amax / 448, 1e-30): |w| / scale <= 448 always (all-zero / tiny rows get a harmless positive scale).
    const float scale = fmaxf(__double2float_rn(static_cast<double>(amax) / 448.0), 1.0e-30f);

    double sum_e = 0.0;
    double sum_w = 0.0;
    for (uint32_t d = tid; d < dim; d += 256u) {
        const float                wv   = qw4_bf2f(wr[d]);
        const __nv_fp8_storage_t   code = __nv_cvt_float_to_fp8(wv / scale, __NV_SATFINITE, __NV_E4M3);
        qr[d]                           = static_cast<uint8_t>(code);
        // fp8 (4 significant bits) x fp32 scale (24 bits) is exact in double.
        const double dec = static_cast<double>(qw4_e4m3_to_f32(static_cast<uint32_t>(code))) * static_cast<double>(scale);
        const double e   = static_cast<double>(wv) - dec;
        sum_e += e * e;
        sum_w += static_cast<double>(wv) * static_cast<double>(wv);
    }
    sum_e = hs_block_sum(sum_e, red_d);
    sum_w = hs_block_sum(sum_w, red_d);
    if (tid == 0u) {
        const double g  = 1.01 * (static_cast<double>(dim) + 4.0) * (1.0 / 16777216.0);
        const double e2 = sqrt(sum_e) * (1.0 + 1.0e-6);
        const double w2 = sqrt(sum_w) * (1.0 + 1.0e-6);
        scale_out[row]  = scale;
        coeff_out[row]  = __double2float_ru((e2 * (1.0 + g) + 2.0 * g * w2) * 1.001);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_head_screen_prep. Grid 1 x 256: reset the work block, ||x||_2 upper bound (double accumulation, rounded up).
// ---------------------------------------------------------------------------------------------------------------
__global__ void qw4_head_screen_prep(Qw4HeadScreenWork* work, const uint16_t* x, uint32_t dim, uint32_t force_fallback) {
    __shared__ double red_d[8];
    double s = 0.0;
    for (uint32_t d = threadIdx.x; d < dim; d += 256u) {
        const double xv = static_cast<double>(qw4_bf2f(x[d]));
        s += xv * xv;
    }
    s = hs_block_sum(s, red_d);
    if (threadIdx.x == 0u) {
        work->approx_best_key = 0ull;
        work->best_key        = 0ull;
        work->num_cand        = 0u;
        work->force_fallback  = force_fallback;
        work->x_l2            = __double2float_ru(sqrt(s) * (1.0 + 1.0e-9));
        work->threshold       = 0.0f;
        work->out_token       = -1;
        work->out_logit       = 0.0f;
        work->used_fallback   = 0u;
        work->approx_row      = 0u;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_head_screen_pass1. Grid min(ceil(V / 8), 4096) x 256: warp per row (grid-stride), vectorized 16-byte FP8
// loads (`uint4`) + SM120/SM121 PTX e4m3x2 decode (SMEM LUT fallback for < sm_120), non-.ftz FP32 accumulation.
// ---------------------------------------------------------------------------------------------------------------
__global__ void qw4_head_screen_pass1(const uint8_t* wq, const float* scale, const uint16_t* x, float* approx,
                                      Qw4HeadScreenWork* work, uint32_t vocab, uint32_t dim) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 1200
    __shared__ float lut[256];
    lut[tid] = qw4_e4m3_to_f32(tid);
    __syncthreads();
    const float* lut_ptr = lut;
#else
    const float* lut_ptr = nullptr;
#endif

    __shared__ unsigned long long warp_best[8];
    unsigned long long            local_best = 0ull;

    const uint32_t nvec = dim >> 4;
    const uint4*   x4   = reinterpret_cast<const uint4*>(x);

    for (uint32_t row = blockIdx.x * 8u + warp; row < vocab; row += gridDim.x * 8u) {
        const uint4* wr  = reinterpret_cast<const uint4*>(wq + uint64_t(row) * dim);
        float        acc = 0.0f;
        for (uint32_t i = lane; i < nvec; i += 32u) {
            float wf[16];
            float xf[8];
            hs_decode16(__ldg(&wr[i]), lut_ptr, wf);
            qw4_unpack8(__ldg(&x4[2u * i]), xf);
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                acc = hs_fma(wf[j], xf[j], acc);
            }
            qw4_unpack8(__ldg(&x4[2u * i + 1u]), xf);
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                acc = hs_fma(wf[8u + j], xf[j], acc);
            }
        }
        const float sum = hs_warp_sum(acc);
        if (lane == 0u) {
            const float              a = hs_mul(__ldg(&scale[row]), sum);
            approx[row]                = a;
            const unsigned long long k = qw4_hs_pack(a, row);
            if (k > local_best) {
                local_best = k;
            }
        }
    }

    if (lane == 0u) {
        warp_best[warp] = local_best;
    }
    __syncthreads();
    if (tid == 0u) {
        unsigned long long best = warp_best[0];
#pragma unroll
        for (uint32_t w = 1u; w < 8u; ++w) {
            if (warp_best[w] > best) {
                best = warp_best[w];
            }
        }
        if (best != 0ull) {
            atomicMax(&work->approx_best_key, best);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_head_screen_candidates. Grid ceil(V / 256) x 256: every row whose upper bound is not provably below T.
// ---------------------------------------------------------------------------------------------------------------
__global__ void qw4_head_screen_candidates(const float* approx, const float* coeff, Qw4HeadScreenWork* work, uint32_t vocab) {
    const uint32_t v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= vocab || work->force_fallback != 0u) {
        return;
    }
    const float a  = approx[v];
    const float c  = coeff[v];
    const float xl = work->x_l2;
    // Any non-finite screening quantity (e.g. pass1 overflow to +-inf / NaN before the row scale is applied) cannot
    // bound the row: it is a candidate unconditionally.
    const bool nonfinite = ((__float_as_uint(a) & 0x7F800000u) == 0x7F800000u) ||
                           ((__float_as_uint(c) & 0x7F800000u) == 0x7F800000u) ||
                           ((__float_as_uint(xl) & 0x7F800000u) == 0x7F800000u);
    bool candidate = nonfinite || v == work->approx_row;
    if (!candidate) {
        // Upper bound in double (unaffected by --use_fast_math / -ftz): finite floats convert exactly and the
        // double expression cannot overflow, so only the relative slack below is needed.
        double ub = static_cast<double>(a) + static_cast<double>(c) * static_cast<double>(xl);
        ub        = ub + (fabs(ub) * 1.0e-6 + 1.0e-30);
        candidate = !(ub < static_cast<double>(work->threshold)); // NaN threshold => candidate
    }
    if (candidate) {
        const uint32_t idx = atomicAdd(&work->num_cand, 1u);
        if (idx < kMaxHeadScreenCandidates) {
            work->cand_ids[idx] = v;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_head_screen_finalize. Grid 1 x 1.
// ---------------------------------------------------------------------------------------------------------------
__global__ void qw4_head_screen_finalize(Qw4HeadScreenWork* work, int32_t* out_token, float* out_logit) {
    const unsigned long long key = work->best_key;
    const int32_t            tok = static_cast<int32_t>(qw4_hs_unpack_row(key));
    const float              lg  = qw4_hs_unpack_logit(key);
    work->out_token     = tok;
    work->out_logit     = lg;
    work->used_fallback = (work->force_fallback != 0u || work->num_cand > kMaxHeadScreenCandidates) ? 1u : 0u;
    if (out_token != nullptr) {
        *out_token = tok;
    }
    if (out_logit != nullptr) {
        *out_logit = lg;
    }
}

// ===================================================================================================================
// Batched HeadScreen screening kernels (c = 1..16, CUDA-Graph capturable via device-resident Qw4BatchCtrl)
// ===================================================================================================================

// qw4_head_screen_prep_batch. Grid (batch_bucket) x 256: reset work[b] and compute ||x[b]||_2 upper bound.
__global__ void qw4_head_screen_prep_batch(const Qw4BatchCtrl* ctrl, Qw4HeadScreenWork* work_arr, const uint16_t* x,
                                           uint32_t batch_bucket, uint32_t dim, uint32_t force_fallback) {
    const uint32_t b = blockIdx.x;
    if (b >= qw4_minu(ctrl->active_count, batch_bucket)) {
        return; // block-uniform, before any barrier
    }
    __shared__ double red_d[8];
    const uint16_t*   xb = x + uint64_t(b) * dim;
    double            s  = 0.0;
    for (uint32_t d = threadIdx.x; d < dim; d += 256u) {
        const double xv = static_cast<double>(qw4_bf2f(xb[d]));
        s += xv * xv;
    }
    s = hs_block_sum(s, red_d);
    if (threadIdx.x == 0u) {
        Qw4HeadScreenWork* work = &work_arr[b];
        work->approx_best_key   = 0ull;
        work->best_key          = 0ull;
        work->num_cand          = 0u;
        work->force_fallback    = force_fallback;
        work->x_l2              = __double2float_ru(sqrt(s) * (1.0 + 1.0e-9));
        work->threshold         = 0.0f;
        work->out_token         = -1;
        work->out_logit         = 0.0f;
        work->used_fallback     = 0u;
        work->approx_row        = 0u;
    }
}

// qw4_head_screen_pass1_batch<kBucket>. Grid min(ceil(V / 8), 4096) x 256: loads each 16-byte FP8 weight chunk ONCE,
// dequantises to 16 floats, and dots against all live rows b < active_count (x served via L1 __ldg broadcast).
template <uint32_t kBucket>
__global__ void qw4_head_screen_pass1_batch(const Qw4BatchCtrl* ctrl, const uint8_t* wq, const float* scale,
                                            const uint16_t* x, float* approx, Qw4HeadScreenWork* work_arr,
                                            uint32_t batch_bucket, uint32_t vocab, uint32_t dim) {
    const uint32_t B = qw4_minu(ctrl->active_count, qw4_minu(batch_bucket, kBucket));
    if (B == 0u) {
        return; // block-uniform, before any barrier
    }
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 1200
    __shared__ float lut[256];
    lut[tid] = qw4_e4m3_to_f32(tid);
    __syncthreads();
    const float* lut_ptr = lut;
#else
    const float* lut_ptr = nullptr;
#endif

    __shared__ unsigned long long warp_best[8][kBucket];
    if (lane == 0u) {
#pragma unroll
        for (uint32_t b = 0u; b < kBucket; ++b) {
            if (b < B) {
                warp_best[warp][b] = 0ull;
            }
        }
    }

    const uint32_t nvec      = dim >> 4;
    const uint64_t x_row_vec = uint64_t(dim >> 3); // uint4 (8 BF16) chunks per row of x
    const uint4*   x4        = reinterpret_cast<const uint4*>(x);

    for (uint32_t row = blockIdx.x * 8u + warp; row < vocab; row += gridDim.x * 8u) {
        const uint4* wr = reinterpret_cast<const uint4*>(wq + uint64_t(row) * dim);
        float        acc[kBucket];
#pragma unroll
        for (uint32_t b = 0u; b < kBucket; ++b) {
            acc[b] = 0.0f;
        }
        for (uint32_t i = lane; i < nvec; i += 32u) {
            float wf[16];
            hs_decode16(__ldg(&wr[i]), lut_ptr, wf);
#pragma unroll
            for (uint32_t b = 0u; b < kBucket; ++b) {
                if (b < B) {
                    const uint64_t xoff = uint64_t(b) * x_row_vec + uint64_t(2u * i);
                    float          xf[8];
                    float          a = acc[b];
                    qw4_unpack8(__ldg(&x4[xoff]), xf);
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        a = hs_fma(wf[j], xf[j], a);
                    }
                    qw4_unpack8(__ldg(&x4[xoff + 1u]), xf);
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        a = hs_fma(wf[8u + j], xf[j], a);
                    }
                    acc[b] = a;
                }
            }
        }
        const float rscale = __ldg(&scale[row]);
#pragma unroll
        for (uint32_t b = 0u; b < kBucket; ++b) {
            if (b < B) {
                const float sum = hs_warp_sum(acc[b]);
                if (lane == 0u) {
                    const float              a = hs_mul(rscale, sum);
                    approx[uint64_t(b) * vocab + row] = a;
                    const unsigned long long k        = qw4_hs_pack(a, row);
                    if (k > warp_best[warp][b]) {
                        warp_best[warp][b] = k;
                    }
                }
            }
        }
    }

    __syncthreads();
    if (tid < B) {
        unsigned long long best = warp_best[0][tid];
#pragma unroll
        for (uint32_t w = 1u; w < 8u; ++w) {
            const unsigned long long k = warp_best[w][tid];
            if (k > best) {
                best = k;
            }
        }
        if (best != 0ull) {
            atomicMax(&work_arr[tid].approx_best_key, best);
        }
    }
}

// qw4_head_screen_candidates_batch. Grid (ceil(V / 256), batch_bucket) x 256.
__global__ void qw4_head_screen_candidates_batch(const Qw4BatchCtrl* ctrl, const float* approx, const float* coeff,
                                                 Qw4HeadScreenWork* work_arr, uint32_t batch_bucket, uint32_t vocab) {
    const uint32_t b = blockIdx.y;
    if (b >= qw4_minu(ctrl->active_count, batch_bucket)) {
        return; // block-uniform
    }
    Qw4HeadScreenWork* work = &work_arr[b];
    const uint32_t     v    = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= vocab || work->force_fallback != 0u) {
        return;
    }
    const float a  = approx[uint64_t(b) * vocab + v];
    const float c  = coeff[v];
    const float xl = work->x_l2;
    const bool  nonfinite = ((__float_as_uint(a) & 0x7F800000u) == 0x7F800000u) ||
                            ((__float_as_uint(c) & 0x7F800000u) == 0x7F800000u) ||
                            ((__float_as_uint(xl) & 0x7F800000u) == 0x7F800000u);
    bool candidate = nonfinite || v == work->approx_row;
    if (!candidate) {
        double ub = static_cast<double>(a) + static_cast<double>(c) * static_cast<double>(xl);
        ub        = ub + (fabs(ub) * 1.0e-6 + 1.0e-30);
        candidate = !(ub < static_cast<double>(work->threshold)); // NaN threshold => candidate
    }
    if (candidate) {
        const uint32_t idx = atomicAdd(&work->num_cand, 1u);
        if (idx < kMaxHeadScreenCandidates) {
            work->cand_ids[idx] = v;
        }
    }
}

// qw4_head_screen_finalize_batch. Grid (1, batch_bucket) x 1.
__global__ void qw4_head_screen_finalize_batch(const Qw4BatchCtrl* ctrl, Qw4HeadScreenWork* work_arr,
                                               uint32_t batch_bucket, int32_t* out_tokens) {
    const uint32_t b = blockIdx.y;
    if (b >= qw4_minu(ctrl->active_count, batch_bucket)) {
        return;
    }
    Qw4HeadScreenWork*       work = &work_arr[b];
    const unsigned long long key  = work->best_key;
    const int32_t            tok  = static_cast<int32_t>(qw4_hs_unpack_row(key));
    const float              lg   = qw4_hs_unpack_logit(key);
    work->out_token               = tok;
    work->out_logit               = lg;
    work->used_fallback = (work->force_fallback != 0u || work->num_cand > kMaxHeadScreenCandidates) ? 1u : 0u;
    if (out_tokens != nullptr) {
        out_tokens[b] = tok;
    }
}

} // namespace stator::qwen4::detail

// ===================================================================================================================
// Host side
// ===================================================================================================================
namespace stator::qwen4 {
namespace {

inline Status hs_bad(const char* msg) { return Status::Err(ErrorCode::InvalidArgument, msg); }

inline Status hs_cuda_fail(cudaError_t e, const char* what) {
    return Status::Err(ErrorCode::CudaError, std::string(what) + ": " + cudaGetErrorString(e));
}

inline cudaStream_t hs_raw(CudaStream& s) noexcept { return static_cast<cudaStream_t>(s.raw_stream()); }

} // namespace

Status head_screen_build(CudaDevice& dev, CudaStream& s, const BufferView& lm_head, uint32_t vocab, uint32_t dim,
                         HeadScreenState* out) {
    if (out == nullptr) return hs_bad("head_screen_build: null out");
    if (vocab == 0 || dim == 0 || (dim % 16u) != 0 || dim > kHeadScreenMaxDim) return hs_bad("head_screen_build: need V > 0, D % 16 == 0, D <= 8192");
    if (!lm_head.valid() || lm_head.size < uint64_t(vocab) * dim * 2u || (lm_head.dev_addr % 16u) != 0u) {
        return hs_bad("head_screen_build: lm_head view too small / not 16-byte aligned");
    }
    HeadScreenState st;
    st.vocab = vocab;
    st.dim   = dim;
    Status r = dev.alloc_device(uint64_t(vocab) * dim, 256, &st.w_fp8);
    if (!r.ok()) return r;
    r = dev.alloc_device(uint64_t(vocab) * 4u, 256, &st.row_scale);
    if (!r.ok()) return r;
    r = dev.alloc_device(uint64_t(vocab) * 4u, 256, &st.row_coeff);
    if (!r.ok()) return r;
    r = dev.alloc_device(uint64_t(vocab) * 4u, 256, &st.approx);
    if (!r.ok()) return r;
    r = dev.alloc_device(sizeof(Qw4HeadScreenWork), 256, &st.work);
    if (!r.ok()) return r;
    r = dev.alloc_device(uint64_t(kMaxHeadScreenBatch) * vocab * 4u, 256, &st.batch_approx);
    if (!r.ok()) return r;
    r = dev.alloc_device(uint64_t(kMaxHeadScreenBatch) * sizeof(Qw4HeadScreenWork), 256, &st.batch_work);
    if (!r.ok()) return r;

    detail::qw4_head_screen_quant<<<dim3(vocab), dim3(256), 0, hs_raw(s)>>>(
        lm_head.dev_ptr<const uint16_t>(), st.w_fp8.view().dev_ptr<uint8_t>(), st.row_scale.view().dev_ptr<float>(),
        st.row_coeff.view().dev_ptr<float>(), dim);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return hs_cuda_fail(e, "qw4_head_screen_quant");
    r = s.synchronize();
    if (!r.ok()) return r;
    *out = std::move(st);
    return Status::Ok();
}

Status qw4_head_screen_candidates(CudaStream& s, const HeadScreenState& st, const BufferView& lm_head,
                                  const BufferView& x, const BufferView& out_token, const BufferView& out_logit) {
    if (!st.valid()) return hs_bad("qw4_head_screen_candidates: state not built");
    const uint32_t V = st.vocab;
    const uint32_t D = st.dim;
    if (!lm_head.valid() || lm_head.size < uint64_t(V) * D * 2u || (lm_head.dev_addr % 16u) != 0u) {
        return hs_bad("head_screen_greedy: lm_head view too small / not 16-byte aligned");
    }
    if (!x.valid() || x.size < uint64_t(D) * 2u || (x.dev_addr % 16u) != 0u) {
        return hs_bad("head_screen_greedy: x view too small / not 16-byte aligned");
    }
    if (!out_token.valid() || out_token.size < 4u) return hs_bad("head_screen_greedy: out_token view too small");
    if (out_logit.valid() && out_logit.size < 4u) return hs_bad("head_screen_greedy: out_logit view too small");

    const bool        screen = head_screen_enabled(); // env read at record time (frozen into a captured graph)
    Qw4HeadScreenWork* work  = st.work.view().dev_ptr<Qw4HeadScreenWork>();
    const uint16_t*   w      = lm_head.dev_ptr<const uint16_t>();
    const uint16_t*   xp     = x.dev_ptr<const uint16_t>();
    const cudaStream_t cs    = hs_raw(s);

    detail::qw4_head_screen_prep<<<dim3(1), dim3(256), 0, cs>>>(work, xp, D, screen ? 0u : 1u);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return hs_cuda_fail(e, "qw4_head_screen_prep");

    if (screen) {
        const uint32_t g1 = std::min<uint32_t>((V + 7u) / 8u, 4096u);
        detail::qw4_head_screen_pass1<<<dim3(g1), dim3(256), 0, cs>>>(
            st.w_fp8.view().dev_ptr<const uint8_t>(), st.row_scale.view().dev_ptr<const float>(), xp,
            st.approx.view().dev_ptr<float>(), work, V, D);
        e = cudaGetLastError();
        if (e != cudaSuccess) return hs_cuda_fail(e, "qw4_head_screen_pass1");

        Status r = detail::head_exact_best_launch(s.raw_stream(), w, xp, work, D);
        if (!r.ok()) return r;

        detail::qw4_head_screen_candidates<<<dim3((V + 255u) / 256u), dim3(256), 0, cs>>>(
            st.approx.view().dev_ptr<const float>(), st.row_coeff.view().dev_ptr<const float>(), work, V);
        e = cudaGetLastError();
        if (e != cudaSuccess) return hs_cuda_fail(e, "qw4_head_screen_candidates");
    }

    Status r = detail::head_exact_verify_launch(s.raw_stream(), w, xp, work, V, D);
    if (!r.ok()) return r;

    detail::qw4_head_screen_finalize<<<dim3(1), dim3(1), 0, cs>>>(
        work, out_token.dev_ptr<int32_t>(), out_logit.valid() ? out_logit.dev_ptr<float>() : nullptr);
    e = cudaGetLastError();
    if (e != cudaSuccess) return hs_cuda_fail(e, "qw4_head_screen_finalize");
    return Status::Ok();
}

Status qw4_head_screen_batch(CudaStream& s, const HeadScreenState& st, const Qw4BatchCtrl* d_ctrl,
                             const BufferView& lm_head, const BufferView& x, uint32_t batch_bucket,
                             const BufferView& out_tokens) {
    if (!st.valid()) return hs_bad("qw4_head_screen_batch: state not built");
    if (d_ctrl == nullptr) return hs_bad("qw4_head_screen_batch: null d_ctrl");
    if (batch_bucket == 0u || batch_bucket > kMaxHeadScreenBatch) {
        return hs_bad("qw4_head_screen_batch: batch_bucket must be in 1..16");
    }
    const uint32_t V = st.vocab;
    const uint32_t D = st.dim;
    if (!lm_head.valid() || lm_head.size < uint64_t(V) * D * 2u || (lm_head.dev_addr % 16u) != 0u) {
        return hs_bad("qw4_head_screen_batch: lm_head view too small / not 16-byte aligned");
    }
    if (!x.valid() || x.size < uint64_t(batch_bucket) * D * 2u || (x.dev_addr % 16u) != 0u) {
        return hs_bad("qw4_head_screen_batch: x view too small / not 16-byte aligned");
    }
    if (!out_tokens.valid() || out_tokens.size < uint64_t(batch_bucket) * 4u) {
        return hs_bad("qw4_head_screen_batch: out_tokens view too small");
    }

    const bool         screen   = head_screen_enabled(); // env read at record time (frozen into a captured graph)
    Qw4HeadScreenWork* work_arr = st.batch_work.view().dev_ptr<Qw4HeadScreenWork>();
    const uint16_t*    w        = lm_head.dev_ptr<const uint16_t>();
    const uint16_t*    xp       = x.dev_ptr<const uint16_t>();
    const cudaStream_t cs       = hs_raw(s);

    detail::qw4_head_screen_prep_batch<<<dim3(batch_bucket), dim3(256), 0, cs>>>(
        d_ctrl, work_arr, xp, batch_bucket, D, screen ? 0u : 1u);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return hs_cuda_fail(e, "qw4_head_screen_prep_batch");

    if (screen) {
        const uint32_t g1     = std::min<uint32_t>((V + 7u) / 8u, 4096u);
        const uint8_t* wq     = st.w_fp8.view().dev_ptr<const uint8_t>();
        const float*   sc     = st.row_scale.view().dev_ptr<const float>();
        float*         approx = st.batch_approx.view().dev_ptr<float>();
        if (batch_bucket <= 2u) {
            detail::qw4_head_screen_pass1_batch<2u><<<dim3(g1), dim3(256), 0, cs>>>(
                d_ctrl, wq, sc, xp, approx, work_arr, batch_bucket, V, D);
        } else if (batch_bucket <= 4u) {
            detail::qw4_head_screen_pass1_batch<4u><<<dim3(g1), dim3(256), 0, cs>>>(
                d_ctrl, wq, sc, xp, approx, work_arr, batch_bucket, V, D);
        } else if (batch_bucket <= 8u) {
            detail::qw4_head_screen_pass1_batch<8u><<<dim3(g1), dim3(256), 0, cs>>>(
                d_ctrl, wq, sc, xp, approx, work_arr, batch_bucket, V, D);
        } else {
            detail::qw4_head_screen_pass1_batch<16u><<<dim3(g1), dim3(256), 0, cs>>>(
                d_ctrl, wq, sc, xp, approx, work_arr, batch_bucket, V, D);
        }
        e = cudaGetLastError();
        if (e != cudaSuccess) return hs_cuda_fail(e, "qw4_head_screen_pass1_batch");

        Status r = detail::head_exact_best_batch_launch(s.raw_stream(), d_ctrl, w, xp, work_arr, batch_bucket, D);
        if (!r.ok()) return r;

        detail::qw4_head_screen_candidates_batch<<<dim3((V + 255u) / 256u, batch_bucket), dim3(256), 0, cs>>>(
            d_ctrl, st.batch_approx.view().dev_ptr<const float>(), st.row_coeff.view().dev_ptr<const float>(),
            work_arr, batch_bucket, V);
        e = cudaGetLastError();
        if (e != cudaSuccess) return hs_cuda_fail(e, "qw4_head_screen_candidates_batch");
    }

    Status r = detail::head_exact_verify_batch_launch(s.raw_stream(), d_ctrl, w, xp, work_arr, batch_bucket, V, D);
    if (!r.ok()) return r;

    detail::qw4_head_screen_finalize_batch<<<dim3(1u, batch_bucket), dim3(1), 0, cs>>>(
        d_ctrl, work_arr, batch_bucket, out_tokens.dev_ptr<int32_t>());
    e = cudaGetLastError();
    if (e != cudaSuccess) return hs_cuda_fail(e, "qw4_head_screen_finalize_batch");
    return Status::Ok();
}

Status head_screen_read_work(CudaStream& s, const HeadScreenState& st, Qw4HeadScreenWork* out) {
    if (out == nullptr || !st.valid()) return hs_bad("head_screen_read_work: bad arguments");
    Status r = s.copy_d2h_async(out, st.work.view(0, sizeof(Qw4HeadScreenWork)), sizeof(Qw4HeadScreenWork));
    if (!r.ok()) return r;
    return s.synchronize();
}

} // namespace stator::qwen4
