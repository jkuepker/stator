// src/models/qwen4/kernels/qw4_head_screen.cu — Qwen4 2-Tier NVFP4-First HeadScreen (screening stages), sm_121a.
//
// Compiled with --use_fast_math (*_screen.cu rule; implies -ftz=true), which is acceptable ONLY because:
//   * the screening arithmetic that feeds the error bound is emitted as explicit NON-.ftz PTX (fma.rn.f32 /
//     add.rn.f32 / mul.rn.f32, cvt.rn.f16x2.{e4m3x2,e2m1x2}), so subnormal activations / weights are never flushed
//     inside the NVFP4 / FP8 dot products;
//   * every norm / error coefficient is accumulated in DOUBLE (unaffected by -ftz / -prec-*) and rounded UP;
//   * the candidate test is conservative (`!(ub < T)`: NaN counts as candidate) with a relative + absolute slack;
//   * the EXACT stages (threshold dot, candidate verification, full-vocab fallback, which must match the eager BF16
//     GEMV bit for bit) live in the IEEE-strict qw4_decode_graph.cu (host launchers in qw4_graph_ctrl.cuh).
//
// 2-Tier Pipeline (all device-side, zero host branches => CUDA-graph capturable):
//   prep -> Tier 1 (NVFP4 pass1 + exact_best + candidates_nvfp4 with 4-chunk coeff4)
//        -> prep_tier2 -> Tier 2 conditional FP8 (pass1 + exact_best + candidates ONLY for slots with used_tier2 == 1)
//        -> exact_verify (candidates <= 4096, or full vocab when > 4096 / force_fallback) -> finalize.
//
// v0.7/v0.8 also hosts the NVFP4 DRAFT head (qw4_head_screen_draft_*): an approximate single-pass argmax used only
// for MTP draft tokens (rollback STATOR_NO_V07_NVFP4_DRAFT_HEAD=1). Fast math is harmless there by construction: the
// dequantisation is explicit exact PTX and any draft error only lowers acceptance, never changes target tokens.
//
// v0.9: Tier-1 capacity 4096 candidates; NVFP4 pass1 / draft pass dequantise one 32-element chunk per lane with
// hs_nvfp4_dequant32 (ONE e4m3x2 cvt for both block scales, explicit non-.ftz PTX, numerics identical to
// hs_nvfp4_dequant8) and stream lm_head codes / scales with __ldcs (evict-first: ~286 MB must not thrash L2); the
// batched pass1 stages x[0..B-1] in padded SMEM for buckets <= 4; the draft pass supports a vocabulary shortlist
// [0, N) U [V - kDraftShortlistTailRows, V) (rollback STATOR_NO_V09_DRAFT_SHORTLIST=1).
//
// v0.12 (rollback STATOR_NO_V12_HEADSCREEN_FAST=1, read per launcher call): Tier-1 pass1_nvfp4_v12 /
// pass1_nvfp4_batch_v12<2|4|8|16> split each lane's FMA chain into 2 independent non-.ftz accumulators (shallower
// summation tree => the coeff4 bound still holds), stage x as swizzled BF16 in SMEM for EVERY bucket (bucket 16 at
// D = 2048 via a 64 KiB opt-in armed on an uncaptured stream; refused / cold-capture / too large => __ldg), and clamp
// the persistent grid to the co-resident block budget.
//
// v0.17 (rollback STATOR_NO_V17_HS_B16=1, read per launcher call): batch buckets 9..16 run the 512-thread
// qw4_head_screen_pass1_nvfp4_b16_v17 (16 warps/SM on ONE staged 64 KiB x copy instead of 8; zero per-slot predicates
// when active_count == 16), approx bitwise == the v0.12 kernel; every batched launcher call prewarms the opt-in cap /
// occupancy cache once per (device, D) on its first uncaptured call so a captured bucket-16 graph never freezes __ldg.

#include "qw4_common.cuh"
#include "qw4_graph_ctrl.cuh"

#include "models/qwen4/qwen4_batch_decode.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <mutex>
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
__device__ __forceinline__ float hs_abs(float f) {
    return __uint_as_float(__float_as_uint(f) & 0x7FFFFFFFu);
}
__device__ __forceinline__ float hs_fmax_nonneg(float a, float b) {
    const uint32_t ua = __float_as_uint(a);
    const uint32_t ub = __float_as_uint(b);
    if (ua > 0x7F800000u) return b;
    if (ub > 0x7F800000u) return a;
    return __uint_as_float(ua >= ub ? ua : ub);
}
// Explicit non-.ftz IEEE conversions (unaffected by --use_fast_math / -ftz=true).
__device__ __forceinline__ double hs_f2d(float f) {
    double r;
    asm("cvt.f64.f32 %0, %1;" : "=d"(r) : "f"(f));
    return r;
}
__device__ __forceinline__ float hs_d2f_rn(double d) {
    float r;
    asm("cvt.rn.f32.f64 %0, %1;" : "=f"(r) : "d"(d));
    return r;
}
__device__ __forceinline__ float hs_d2f_ru(double d) {
    float r;
    asm("cvt.rp.f32.f64 %0, %1;" : "=f"(r) : "d"(d));
    return r;
}
__device__ __forceinline__ float hs_nextafter_up(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u || u == 0x7F800000u) {
        return f; // NaN or +inf stays as-is
    }
    if (u == 0x80000000u) {
        u = 0u;
    }
    if ((u & 0x80000000u) != 0u) {
        --u;
    } else {
        ++u;
    }
    return __uint_as_float(u);
}

__device__ __forceinline__ bool hs_nonfinite(float f) {
    return (__float_as_uint(f) & 0x7F800000u) == 0x7F800000u;
}

// Partition nblk (= dim / 16) blocks cleanly into 4 block-16-aligned chunks.
// When dim % 64 == 0 (nblk % 4 == 0), chunks cover [c*(D/4), (c+1)*(D/4)) exactly.
__device__ __forceinline__ uint32_t hs_blk_chunk(uint32_t b, uint32_t nblk) {
    if (b < (nblk >> 2)) return 0u;
    if (b < (nblk >> 1)) return 1u;
    if (b < ((3u * nblk) >> 2)) return 2u;
    return 3u;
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

// 256-thread block reductions for non-negative values (all threads must call; `red` holds >= 8 elements).
__device__ __forceinline__ float hs_block_max(float v, float* red) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = hs_fmax_nonneg(v, __shfl_xor_sync(kQw4FullMask, v, off));
    }
    if ((threadIdx.x & 31u) == 0u) {
        red[threadIdx.x >> 5] = v;
    }
    __syncthreads();
    float r = red[0];
#pragma unroll
    for (uint32_t i = 1u; i < 8u; ++i) {
        r = hs_fmax_nonneg(r, red[i]);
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
        amax = hs_fmax_nonneg(amax, hs_abs(qw4_bf2f(wr[d])));
    }
    amax = hs_block_max(amax, red_f);
    // max(amax / 448, 1e-30): |w| / scale <= 448 always (all-zero / tiny rows get a harmless positive scale).
    const float scale = hs_fmax_nonneg(hs_d2f_rn(hs_f2d(amax) / 448.0), 1.0e-30f);

    double sum_e = 0.0;
    double sum_w = 0.0;
    for (uint32_t d = tid; d < dim; d += 256u) {
        const float                wv   = qw4_bf2f(wr[d]);
        const __nv_fp8_storage_t   code = __nv_cvt_float_to_fp8(hs_d2f_rn(hs_f2d(wv) / hs_f2d(scale)), __NV_SATFINITE, __NV_E4M3);
        qr[d]                           = static_cast<uint8_t>(code);
        // fp8 (4 significant bits) x fp32 scale (24 bits) is exact in double.
        const double wvd = hs_f2d(wv);
        const double dec = hs_f2d(qw4_e4m3_to_f32(static_cast<uint32_t>(code))) * hs_f2d(scale);
        const double e   = wvd - dec;
        sum_e += e * e;
        sum_w += wvd * wvd;
    }
    sum_e = hs_block_sum(sum_e, red_d);
    sum_w = hs_block_sum(sum_w, red_d);
    if (tid == 0u) {
        const double eff_d = static_cast<double>(dim < 32u ? 32u : dim);
        const double g     = 1.01 * (eff_d + 6.0) * (1.0 / 16777216.0);
        const double e2    = sqrt(sum_e) * (1.0 + 1.0e-6);
        const double w2    = sqrt(sum_w) * (1.0 + 1.0e-6);
        scale_out[row]     = scale;
        coeff_out[row]     = hs_nextafter_up(hs_d2f_ru((e2 * (1.0 + g) + 2.0 * g * w2) * 1.001));
    }
}

// acc[chunk] += v for a runtime chunk in 0..3 with compile-time register indices only (a runtime-indexed acc[] would be
// demoted to the local stack). The selected accumulator still sees exactly one FP64 add per call, in the same order.
__device__ __forceinline__ void hs_chunk_add(double (&acc)[4], uint32_t chunk, double v) {
#pragma unroll
    for (uint32_t c = 0u; c < 4u; ++c) {
        acc[c] = (c == chunk) ? acc[c] + v : acc[c];
    }
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_head_screen_prep. Grid 1 x 256: reset the work block, ||x||_2 and 4-chunk ||x_c||_2 upper bounds (double
// accumulation, rounded up via 1.001).
// ---------------------------------------------------------------------------------------------------------------
__global__ void qw4_head_screen_prep(Qw4HeadScreenWork* work, const uint16_t* x, uint32_t dim, uint32_t force_fallback) {
    __shared__ double red_d[8];
    const uint32_t    nblk        = dim >> 4;
    double            s_chunk[4]  = {0.0, 0.0, 0.0, 0.0};
    for (uint32_t d = threadIdx.x; d < dim; d += 256u) {
        const double xv = hs_f2d(qw4_bf2f(x[d]));
        hs_chunk_add(s_chunk, hs_blk_chunk(d >> 4, nblk), xv * xv);
    }
    double s = 0.0;
#pragma unroll
    for (uint32_t c = 0u; c < 4u; ++c) {
        s_chunk[c] = hs_block_sum(s_chunk[c], red_d);
        s += s_chunk[c];
    }
    if (threadIdx.x == 0u) {
        work->approx_best_key  = 0ull;
        work->best_key         = 0ull;
        work->num_cand         = 0u;
        work->force_fallback   = force_fallback;
        work->x_l2             = hs_d2f_ru(sqrt(s) * 1.001);
        work->threshold        = 0.0f;
        work->out_token        = -1;
        work->out_logit        = 0.0f;
        work->used_fallback    = 0u;
        work->approx_row       = 0u;
#pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
            work->x_l2_chunk[c] = hs_d2f_ru(sqrt(s_chunk[c]) * 1.001);
        }
        work->used_tier2       = 0u;
        work->tier1_cand_count = 0u;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_head_screen_pass1<kTier2Cond>. Grid min(ceil(V / 8), 4096) x 256: warp per row (grid-stride), vectorized
// 16-byte FP8 loads (`uint4`) + SM120/SM121 PTX e4m3x2 decode (SMEM LUT fallback for < sm_120), non-.ftz FP32
// accumulation. When kTier2Cond is true, exits on line 1 in < 1 us if used_tier2 == 0 or force_fallback != 0.
// ---------------------------------------------------------------------------------------------------------------
template <bool kTier2Cond>
__global__ void qw4_head_screen_pass1(const uint8_t* wq, const float* scale, const uint16_t* x, float* approx,
                                      Qw4HeadScreenWork* work, uint32_t vocab, uint32_t dim) {
    if constexpr (kTier2Cond) {
        if (work->used_tier2 == 0u || work->force_fallback != 0u) {
            return; // block-uniform, before any barrier
        }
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
// qw4_head_screen_candidates<kTier2Cond>. Grid ceil(V / 256) x 256: every row whose upper bound is not below T.
// ---------------------------------------------------------------------------------------------------------------
template <bool kTier2Cond>
__global__ void qw4_head_screen_candidates(const float* approx, const float* coeff, Qw4HeadScreenWork* work, uint32_t vocab) {
    if constexpr (kTier2Cond) {
        if (work->used_tier2 == 0u) {
            return;
        }
    }
    const uint32_t v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= vocab || work->force_fallback != 0u) {
        return;
    }
    const float a  = approx[v];
    const float c  = coeff[v];
    const float xl = work->x_l2;
    // Any non-finite screening quantity (e.g. pass1 overflow to +-inf / NaN before the row scale is applied) cannot
    // bound the row: it is a candidate unconditionally.
    const bool nonfinite = hs_nonfinite(a) || hs_nonfinite(c) || hs_nonfinite(xl);
    bool candidate = nonfinite || v == work->approx_row;
    if (!candidate) {
        // Upper bound in double (non-.ftz explicit PTX widening): finite floats convert exactly and the
        // double expression cannot overflow, so only the relative slack below is needed.
        double ub = hs_f2d(a) + hs_f2d(c) * hs_f2d(xl);
        ub        = ub + (fabs(ub) * 1.0e-6 + 1.0e-30);
        candidate = !(ub < hs_f2d(work->threshold)); // NaN threshold => candidate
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

// qw4_head_screen_prep_batch. Grid (batch_bucket) x 256: reset work[b] and compute ||x[b]||_2 and 4-chunk bounds.
__global__ void qw4_head_screen_prep_batch(const Qw4BatchCtrl* ctrl, Qw4HeadScreenWork* work_arr, const uint16_t* x,
                                           uint32_t batch_bucket, uint32_t dim, uint32_t force_fallback) {
    const uint32_t b = blockIdx.x;
    if (b >= qw4_minu(ctrl->active_count, batch_bucket)) {
        return; // block-uniform, before any barrier
    }
    __shared__ double red_d[8];
    const uint32_t    nblk       = dim >> 4;
    const uint16_t*   xb         = x + uint64_t(b) * dim;
    double            s_chunk[4] = {0.0, 0.0, 0.0, 0.0};
    for (uint32_t d = threadIdx.x; d < dim; d += 256u) {
        const double xv = hs_f2d(qw4_bf2f(xb[d]));
        hs_chunk_add(s_chunk, hs_blk_chunk(d >> 4, nblk), xv * xv);
    }
    double s = 0.0;
#pragma unroll
    for (uint32_t c = 0u; c < 4u; ++c) {
        s_chunk[c] = hs_block_sum(s_chunk[c], red_d);
        s += s_chunk[c];
    }
    if (threadIdx.x == 0u) {
        Qw4HeadScreenWork* work = &work_arr[b];
        work->approx_best_key   = 0ull;
        work->best_key          = 0ull;
        work->num_cand          = 0u;
        work->force_fallback    = force_fallback;
        work->x_l2              = hs_d2f_ru(sqrt(s) * 1.001);
        work->threshold         = 0.0f;
        work->out_token         = -1;
        work->out_logit         = 0.0f;
        work->used_fallback     = 0u;
        work->approx_row        = 0u;
#pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
            work->x_l2_chunk[c] = hs_d2f_ru(sqrt(s_chunk[c]) * 1.001);
        }
        work->used_tier2        = 0u;
        work->tier1_cand_count  = 0u;
    }
}

// qw4_head_screen_pass1_batch<kBucket, kTier2Cond>. Grid min(ceil(V / 8), 4096) x 256: loads each 16-byte FP8
// weight chunk ONCE, dequantises to 16 floats, and dots against live rows b < active_count (skipping slots with
// used_tier2 == 0 when kTier2Cond is true; if NO slot needs Tier 2, exits on line 1 in < 1 us).
template <uint32_t kBucket, bool kTier2Cond>
__global__ void qw4_head_screen_pass1_batch(const Qw4BatchCtrl* ctrl, const uint8_t* wq, const float* scale,
                                            const uint16_t* x, float* approx, Qw4HeadScreenWork* work_arr,
                                            uint32_t batch_bucket, uint32_t vocab, uint32_t dim) {
    const uint32_t B = qw4_minu(ctrl->active_count, qw4_minu(batch_bucket, kBucket));
    if (B == 0u) {
        return; // block-uniform, before any barrier
    }
    uint32_t live_mask = (1u << B) - 1u;
    if constexpr (kTier2Cond) {
        uint32_t m = 0u;
        for (uint32_t b = 0u; b < B; ++b) {
            if (work_arr[b].used_tier2 != 0u && work_arr[b].force_fallback == 0u) {
                m |= (1u << b);
            }
        }
        if (m == 0u) {
            return; // block-uniform: no slot needs Tier 2 -> exit before any barrier or weight load
        }
        live_mask = m;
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
            if ((live_mask & (1u << b)) != 0u) {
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
                if ((live_mask & (1u << b)) != 0u) {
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
            if ((live_mask & (1u << b)) != 0u) {
                const float sum = hs_warp_sum(acc[b]);
                if (lane == 0u) {
                    const float              a        = hs_mul(rscale, sum);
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
    if (tid < B && (live_mask & (1u << tid)) != 0u) {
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

// qw4_head_screen_candidates_batch<kTier2Cond>. Grid (ceil(V / 256), batch_bucket) x 256.
template <bool kTier2Cond>
__global__ void qw4_head_screen_candidates_batch(const Qw4BatchCtrl* ctrl, const float* approx, const float* coeff,
                                                 Qw4HeadScreenWork* work_arr, uint32_t batch_bucket, uint32_t vocab) {
    const uint32_t b = blockIdx.y;
    if (b >= qw4_minu(ctrl->active_count, batch_bucket)) {
        return; // block-uniform
    }
    Qw4HeadScreenWork* work = &work_arr[b];
    if constexpr (kTier2Cond) {
        if (work->used_tier2 == 0u) {
            return; // block-uniform: slot solved in Tier 1
        }
    }
    const uint32_t v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= vocab || work->force_fallback != 0u) {
        return;
    }
    const float a         = approx[uint64_t(b) * vocab + v];
    const float c         = coeff[v];
    const float xl        = work->x_l2;
    const bool  nonfinite = hs_nonfinite(a) || hs_nonfinite(c) || hs_nonfinite(xl);
    bool candidate = nonfinite || v == work->approx_row;
    if (!candidate) {
        double ub = hs_f2d(a) + hs_f2d(c) * hs_f2d(xl);
        ub        = ub + (fabs(ub) * 1.0e-6 + 1.0e-30);
        candidate = !(ub < hs_f2d(work->threshold)); // NaN threshold => candidate
    }
    if (candidate) {
        const uint32_t idx = atomicAdd(&work->num_cand, 1u);
        if (idx < kMaxHeadScreenCandidates) {
            work->cand_ids[idx] = v;
        }
    }
}

// qw4_head_screen_finalize_batch. Grid (1, batch_bucket) x 1.
// v24 TP2_HEADSCREEN: out_logits (nullptr => the pre-v24 kernel behaviour) receives the winning exact logit of every
// live slot (the SAME qw4_hs_unpack_logit(best_key) value as work->out_logit / single-row out_logit); dead slots
// b in [active_count, batch_bucket) then get the mode-A "no candidate" record (token -1, logit qNaN) so a
// rows = batch_bucket vocab-parallel all-reduce never packs stale ids (deterministic under any replayed active_count).
__global__ void qw4_head_screen_finalize_batch(const Qw4BatchCtrl* ctrl, Qw4HeadScreenWork* work_arr,
                                               uint32_t batch_bucket, int32_t* out_tokens, float* out_logits) {
    const uint32_t b = blockIdx.y;
    if (b >= batch_bucket) {
        return;
    }
    if (b >= qw4_minu(ctrl->active_count, batch_bucket)) {
        if (out_logits != nullptr) {
            out_logits[b] = __int_as_float(0x7FC00000);
            if (out_tokens != nullptr) {
                out_tokens[b] = -1;
            }
        }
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
    if (out_logits != nullptr) {
        out_logits[b] = lg;
    }
}

// ===================================================================================================================
// v0.7 NVFP4 draft head (APPROXIMATE argmax, MTP draft tokens only; see qw4_graph_ctrl.cuh)
// ===================================================================================================================

// E2M1 magnitude code -> value: {0, 0.5, 1, 1.5, 2, 3, 4, 6} (bit 3 = sign). Exact under any math flags.
__device__ __forceinline__ float hs_e2m1_to_f32(uint32_t n) {
    const uint32_t m = n & 7u;
    const uint32_t e = m >> 1;
    const float    f = (m & 1u) != 0u ? 1.5f : 1.0f;
    const float    v = e == 0u ? ((m & 1u) != 0u ? 0.5f : 0.0f) : static_cast<float>(1u << e) * 0.5f * f;
    return (n & 8u) != 0u ? -v : v;
}

// Round-to-nearest-even onto the E2M1 grid, saturating at 6; NaN -> 0. Never returns the -0 nibble (0x8).
__device__ __forceinline__ uint32_t hs_f32_to_e2m1(float r) {
    const float a = fabsf(r);
    uint32_t    m;
    if (!(a > 0.25f)) {
        m = 0u;
    } else if (a < 0.75f) {
        m = 1u;
    } else if (a <= 1.25f) {
        m = 2u;
    } else if (a < 1.75f) {
        m = 3u;
    } else if (a <= 2.5f) {
        m = 4u;
    } else if (a < 3.5f) {
        m = 5u;
    } else if (a <= 5.0f) {
        m = 6u;
    } else {
        m = 7u;
    }
    return (m != 0u && r < 0.0f) ? (m | 8u) : m;
}

// 8 packed E2M1 nibbles (element e at nibble e) x one E4M3 block-scale byte -> 8 exact FP32 weights.
// SM120+: -0 nibble scrub (SWAR) + cvt.rn.f16x2.{e2m1x2,e4m3x2} + mul.rn.f16x2 (exact: <= 6 significant bits, never
// subnormal) + cvt.f32.f16, i.e. the qw4_nvfp4_mma.cu dequant (unaffected by --use_fast_math).
__device__ __forceinline__ void hs_nvfp4_dequant8(uint32_t wpack, uint32_t sb_byte, float* wf) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    const uint32_t nz    = ((wpack & 0x77777777u) + 0x77777777u) & 0x88888888u;
    const uint32_t clean = (wpack & 0x77777777u) | ((wpack & 0x88888888u) & nz);

    uint32_t             h_sb;
    const unsigned short sb2 = static_cast<unsigned short>((sb_byte & 0xFFu) | ((sb_byte & 0xFFu) << 8));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h_sb) : "h"(sb2));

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

    const uint32_t hh[4] = {h0, h1, h2, h3};
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        uint32_t prod;
        asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(prod) : "r"(hh[i]), "r"(h_sb));
        asm("{\n"
            "  .reg .b16 lo, hi;\n"
            "  mov.b32 {lo, hi}, %2;\n"
            "  cvt.f32.f16 %0, lo;\n"
            "  cvt.f32.f16 %1, hi;\n"
            "}\n"
            : "=f"(wf[2u * i]), "=f"(wf[2u * i + 1u])
            : "r"(prod));
    }
#else
    const float s = qw4_e4m3_to_f32(sb_byte & 0xFFu);
#pragma unroll
    for (uint32_t e = 0u; e < 8u; ++e) {
        wf[e] = hs_mul(hs_e2m1_to_f32((wpack >> (4u * e)) & 0xFu), s);
    }
#endif
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
// -0 nibble scrub (SWAR): clear the sign bit of every zero-magnitude E2M1 nibble (identical to hs_nvfp4_dequant8).
__device__ __forceinline__ uint32_t hs_e2m1_scrub(uint32_t wpack) {
    const uint32_t nz = ((wpack & 0x77777777u) + 0x77777777u) & 0x88888888u;
    return (wpack & 0x77777777u) | ((wpack & 0x88888888u) & nz);
}

// 8 scrubbed E2M1 nibbles x a broadcast F16x2 block scale -> 8 exact FP32 weights (cvt.rn.f16x2.e2m1x2 +
// mul.rn.f16x2 + cvt.f32.f16; the exact instruction sequence of hs_nvfp4_dequant8 after its scale conversion).
__device__ __forceinline__ void hs_e2m1x8_scale(uint32_t clean, uint32_t h_sb, float* wf) {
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

    const uint32_t hh[4] = {h0, h1, h2, h3};
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        uint32_t prod;
        asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(prod) : "r"(hh[i]), "r"(h_sb));
        asm("{\n"
            "  .reg .b16 lo, hi;\n"
            "  mov.b32 {lo, hi}, %2;\n"
            "  cvt.f32.f16 %0, lo;\n"
            "  cvt.f32.f16 %1, hi;\n"
            "}\n"
            : "=f"(wf[2u * i]), "=f"(wf[2u * i + 1u])
            : "r"(prod));
    }
}
#endif

// Swizzled float4 SMEM slot for 32-element chunk c and float4 j in 0..7: conflict-free LDS.128 across a warp.
__device__ __forceinline__ uint32_t hs_f32_slot(uint32_t c, uint32_t j) {
    return c * 8u + (j ^ (c & 7u));
}

// Decode two E4M3FN block-scale bytes packed in low 16 bits of s2 (elements 0..15 / 16..31) once per chunk.
__device__ __forceinline__ void hs_nvfp4_dequant_scales(uint32_t s2, uint32_t& h_sb0, uint32_t& h_sb1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    const unsigned short sb2 = static_cast<unsigned short>(s2 & 0xFFFFu);
    asm("{\n"
        "  .reg .b16 slo, shi;\n"
        "  .reg .b32 hs;\n"
        "  cvt.rn.f16x2.e4m3x2 hs, %2;\n"
        "  mov.b32 {slo, shi}, hs;\n"
        "  mov.b32 %0, {slo, slo};\n"
        "  mov.b32 %1, {shi, shi};\n"
        "}\n"
        : "=r"(h_sb0), "=r"(h_sb1)
        : "h"(sb2));
#else
    h_sb0 = s2 & 0xFFu;
    h_sb1 = (s2 >> 8) & 0xFFu;
#endif
}

// One 8-element quarter of a 32-element NVFP4 chunk using a pre-decoded block scale from hs_nvfp4_dequant_scales.
__device__ __forceinline__ void hs_nvfp4_dequant8_q(uint32_t wpack, uint32_t h_sb, float* wf) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    hs_e2m1x8_scale(hs_e2m1_scrub(wpack), h_sb, wf);
#else
    hs_nvfp4_dequant8(wpack, h_sb, wf);
#endif
}

// qw4_head_screen_draft_quant. Grid V x 256: one block per lm_head row (startup only).
// Refined NVFP4 block-16 quantization (bmax/6 vs bmax/4 by L1 error) + 4-chunk exact FP64 error-bound coeff4.
__global__ void qw4_head_screen_draft_quant(const uint16_t* w, uint8_t* wq, uint8_t* sb, float* s_row,
                                            float4* coeff4_out, uint32_t dim) {
    __shared__ float  red_f[8];
    __shared__ double red_d[8];
    const uint32_t    row = blockIdx.x;
    const uint32_t    tid = threadIdx.x;
    const uint16_t*   wr  = w + uint64_t(row) * dim;

    float amax = 0.0f;
    for (uint32_t d = tid; d < dim; d += 256u) {
        amax = hs_fmax_nonneg(amax, hs_abs(qw4_bf2f(wr[d])));
    }
    amax = hs_block_max(amax, red_f);
    // amax / (6 * 448): every block scale fits E4M3 (satfinite guards the rounding edge); tiny / zero rows get a
    // harmless positive scale.
    const float srow = hs_fmax_nonneg(hs_d2f_rn(hs_f2d(amax) / 2688.0), 1.0e-30f);

    const uint32_t nblk   = dim >> 4;
    double         se[4]  = {0.0, 0.0, 0.0, 0.0};
    double         sw[4]  = {0.0, 0.0, 0.0, 0.0};

    for (uint32_t b = tid; b < nblk; b += 256u) {
        const uint16_t* wb = wr + uint64_t(b) * 16u;
        float           wv[16];
        float           bmax = 0.0f;
#pragma unroll
        for (uint32_t e = 0u; e < 16u; ++e) {
            wv[e] = qw4_bf2f(wb[e]);
            bmax  = hs_fmax_nonneg(bmax, hs_abs(wv[e]));
        }

        const double dsrow = hs_f2d(srow);
        const double dbmax = hs_f2d(bmax);

        // Candidate 1: bmax / 6
        const __nv_fp8_storage_t c6 =
            __nv_cvt_float_to_fp8(hs_d2f_rn(dbmax / (6.0 * dsrow)), __NV_SATFINITE, __NV_E4M3);
        const float  sdec6  = qw4_e4m3_to_f32(static_cast<uint32_t>(c6));
        const double denom6 = hs_f2d(sdec6) * dsrow;
        uint32_t     lo6 = 0u, hi6 = 0u;
        double       err6 = 0.0;
        if (denom6 > 0.0) {
            const double inv6 = 1.0 / denom6;
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const uint32_t q_lo = hs_f32_to_e2m1(hs_d2f_rn(hs_f2d(wv[e]) * inv6));
                const uint32_t q_hi = hs_f32_to_e2m1(hs_d2f_rn(hs_f2d(wv[8u + e]) * inv6));
                lo6 |= q_lo << (4u * e);
                hi6 |= q_hi << (4u * e);
                err6 += fabs(hs_f2d(wv[e]) - hs_f2d(hs_e2m1_to_f32(q_lo)) * denom6);
                err6 += fabs(hs_f2d(wv[8u + e]) - hs_f2d(hs_e2m1_to_f32(q_hi)) * denom6);
            }
        } else {
#pragma unroll
            for (uint32_t e = 0u; e < 16u; ++e) {
                err6 += hs_f2d(hs_abs(wv[e]));
            }
        }

        // Candidate 2: bmax / 4 (L1-error selection)
        const __nv_fp8_storage_t c4 =
            __nv_cvt_float_to_fp8(hs_d2f_rn(dbmax / (4.0 * dsrow)), __NV_SATFINITE, __NV_E4M3);
        __nv_fp8_storage_t best_code = c6;
        uint32_t           best_lo   = lo6;
        uint32_t           best_hi   = hi6;
        float              best_sdec = sdec6;
        if (c4 != c6) {
            const float  sdec4  = qw4_e4m3_to_f32(static_cast<uint32_t>(c4));
            const double denom4 = hs_f2d(sdec4) * dsrow;
            uint32_t     lo4 = 0u, hi4 = 0u;
            double       err4 = 0.0;
            if (denom4 > 0.0) {
                const double inv4 = 1.0 / denom4;
#pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) {
                    const uint32_t q_lo = hs_f32_to_e2m1(hs_d2f_rn(hs_f2d(wv[e]) * inv4));
                    const uint32_t q_hi = hs_f32_to_e2m1(hs_d2f_rn(hs_f2d(wv[8u + e]) * inv4));
                    lo4 |= q_lo << (4u * e);
                    hi4 |= q_hi << (4u * e);
                    err4 += fabs(hs_f2d(wv[e]) - hs_f2d(hs_e2m1_to_f32(q_lo)) * denom4);
                    err4 += fabs(hs_f2d(wv[8u + e]) - hs_f2d(hs_e2m1_to_f32(q_hi)) * denom4);
                }
            } else {
#pragma unroll
                for (uint32_t e = 0u; e < 16u; ++e) {
                    err4 += hs_f2d(hs_abs(wv[e]));
                }
            }
            if (err4 < err6) {
                best_code = c4;
                best_lo   = lo4;
                best_hi   = hi4;
                best_sdec = sdec4;
            }
        }

        reinterpret_cast<uint2*>(wq + uint64_t(row) * (dim >> 1))[b] = make_uint2(best_lo, best_hi);
        sb[uint64_t(row) * nblk + b] = static_cast<uint8_t>(best_code);

        const uint32_t chunk = hs_blk_chunk(b, nblk);
        const double   dsb   = hs_f2d(best_sdec) * dsrow;
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            const uint32_t n0   = (best_lo >> (4u * e)) & 0xFu;
            const uint32_t n1   = (best_hi >> (4u * e)) & 0xFu;
            const double   w0   = hs_f2d(wv[e]);
            const double   w1   = hs_f2d(wv[8u + e]);
            const double   e0   = w0 - hs_f2d(hs_e2m1_to_f32(n0)) * dsb;
            const double   e1   = w1 - hs_f2d(hs_e2m1_to_f32(n1)) * dsb;
            hs_chunk_add(se, chunk, e0 * e0 + e1 * e1);
            hs_chunk_add(sw, chunk, w0 * w0 + w1 * w1);
        }
    }

#pragma unroll
    for (uint32_t c = 0u; c < 4u; ++c) {
        se[c] = hs_block_sum(se[c], red_d);
        sw[c] = hs_block_sum(sw[c], red_d);
    }

    if (tid == 0u) {
        const double eff_d = static_cast<double>(dim < 32u ? 32u : dim);
        const double g     = 1.01 * (eff_d + 6.0) * (1.0 / 16777216.0);
        float        c_out[4];
#pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
            const double e2  = sqrt(se[c]);
            const double w2  = sqrt(sw[c]);
            const double val = 1.002 * (e2 * (1.0 + g) + 2.0 * g * w2);
            c_out[c]         = hs_nextafter_up(hs_d2f_ru(val));
        }
        s_row[row]      = srow;
        coeff4_out[row] = make_float4(c_out[0], c_out[1], c_out[2], c_out[3]);
    }
}

// ===================================================================================================================
// v0.8 Tier-1 NVFP4 Exact Screening Kernels (explicit non-.ftz PTX arithmetic)
// ===================================================================================================================

// qw4_head_screen_pass1_nvfp4. Grid min(ceil(V / 8), 288) x 256 (persistent 6 blocks/SM), dynamic SMEM D floats.
// Layout (D % 32 == 0, enforced by head_screen_build_draft_nvfp4): row r holds D / 32 chunks of 16 B codes (uint4,
// 16-byte aligned: row stride D / 2 is a multiple of 16) + 2 scale bytes (uint16_t, row stride D / 16 is even); lane l
// handles chunks c = l, l + 32, ... so any valid D (32, 96, ..., 8192) is covered with no tail, overlapping chunk-0
// __ldcs prefetches across persistent row steps.
__global__ void qw4_head_screen_pass1_nvfp4(const uint8_t* wq, const uint8_t* sb, const float* s_row,
                                            const uint16_t* x, float* approx, Qw4HeadScreenWork* work,
                                            uint32_t vocab, uint32_t dim) {
    extern __shared__ float hs_draft_xs[];
    __shared__ unsigned long long warp_best[8];
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    const uint32_t  nf4 = dim >> 2;
    float4*         ds  = reinterpret_cast<float4*>(hs_draft_xs);
    const uint32_t* x32 = reinterpret_cast<const uint32_t*>(x);
    for (uint32_t i = tid; i < nf4; i += 256u) {
        const uint32_t lo = __ldg(&x32[2u * i]);
        const uint32_t hi = __ldg(&x32[2u * i + 1u]);
        ds[hs_f32_slot(i >> 3, i & 7u)] =
            make_float4(__uint_as_float(lo << 16), __uint_as_float(lo & 0xFFFF0000u),
                        __uint_as_float(hi << 16), __uint_as_float(hi & 0xFFFF0000u));
    }
    __syncthreads();

    const float4*      df         = reinterpret_cast<const float4*>(hs_draft_xs);
    const uint32_t     nchunk     = dim >> 5;
    const uint64_t     q_stride   = uint64_t(dim >> 1);
    const uint64_t     sb_stride  = uint64_t(dim >> 4);
    const uint32_t     row_step   = gridDim.x * 8u;
    const uint32_t     row0       = blockIdx.x * 8u + warp;
    unsigned long long local_best = 0ull;

    uint4    qn = make_uint4(0u, 0u, 0u, 0u);
    uint32_t sn = 0u;
    if (row0 < vocab && lane < nchunk) {
        qn = __ldcs(reinterpret_cast<const uint4*>(wq + uint64_t(row0) * q_stride) + lane);
        sn = __ldcs(reinterpret_cast<const uint16_t*>(sb + uint64_t(row0) * sb_stride) + lane);
    }

    for (uint32_t row = row0; row < vocab; row += row_step) {
        const uint32_t  row_next = row + row_step;
        const uint4*    wr       = reinterpret_cast<const uint4*>(wq + uint64_t(row) * q_stride);
        const uint16_t* sr       = reinterpret_cast<const uint16_t*>(sb + uint64_t(row) * sb_stride);
        float           acc      = 0.0f;
        for (uint32_t c = lane; c < nchunk; c += 32u) {
            const uint4    q  = qn;
            const uint32_t s2 = sn;
            const uint32_t cn = c + 32u;
            if (cn < nchunk) {
                qn = __ldcs(&wr[cn]);
                sn = __ldcs(&sr[cn]);
            } else if (row_next < vocab) {
                qn = __ldcs(reinterpret_cast<const uint4*>(wq + uint64_t(row_next) * q_stride) + lane);
                sn = __ldcs(reinterpret_cast<const uint16_t*>(sb + uint64_t(row_next) * sb_stride) + lane);
            }
            uint32_t h_sb0, h_sb1;
            hs_nvfp4_dequant_scales(s2, h_sb0, h_sb1);
            const uint32_t qp[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
            for (uint32_t qtr = 0u; qtr < 4u; ++qtr) {
                float wf[8];
                hs_nvfp4_dequant8_q(qp[qtr], (qtr < 2u) ? h_sb0 : h_sb1, wf);
                const float4 lo = df[hs_f32_slot(c, 2u * qtr)];
                const float4 hi = df[hs_f32_slot(c, 2u * qtr + 1u)];
                // Fixed accumulation order (elements 0..31 of the chunk), explicit non-.ftz fma.rn.f32.
                acc = hs_fma(wf[0], lo.x, acc);
                acc = hs_fma(wf[1], lo.y, acc);
                acc = hs_fma(wf[2], lo.z, acc);
                acc = hs_fma(wf[3], lo.w, acc);
                acc = hs_fma(wf[4], hi.x, acc);
                acc = hs_fma(wf[5], hi.y, acc);
                acc = hs_fma(wf[6], hi.z, acc);
                acc = hs_fma(wf[7], hi.w, acc);
            }
        }
        const float sum = hs_warp_sum(acc);
        if (lane == 0u) {
            const float              a = hs_mul(__ldg(&s_row[row]), sum);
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

// qw4_head_screen_candidates_nvfp4. Grid ceil(V / 256) x 256: 4-chunk exact double upper bound.
__global__ void qw4_head_screen_candidates_nvfp4(const float* approx, const float4* coeff4, Qw4HeadScreenWork* work,
                                                 uint32_t vocab) {
    const uint32_t v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= vocab || work->force_fallback != 0u) {
        return;
    }
    const float  a  = approx[v];
    const float4 c  = coeff4[v];
    const float  x0 = work->x_l2_chunk[0];
    const float  x1 = work->x_l2_chunk[1];
    const float  x2 = work->x_l2_chunk[2];
    const float  x3 = work->x_l2_chunk[3];
    const bool   nonfinite = hs_nonfinite(a) || hs_nonfinite(c.x) || hs_nonfinite(c.y) || hs_nonfinite(c.z) ||
                             hs_nonfinite(c.w) || hs_nonfinite(x0) || hs_nonfinite(x1) || hs_nonfinite(x2) ||
                             hs_nonfinite(x3);
    bool candidate = nonfinite || v == work->approx_row;
    if (!candidate) {
        const double err = hs_f2d(c.x) * hs_f2d(x0) + hs_f2d(c.y) * hs_f2d(x1) +
                           hs_f2d(c.z) * hs_f2d(x2) + hs_f2d(c.w) * hs_f2d(x3);
        double ub = hs_f2d(a) + err;
        ub        = ub + (fabs(ub) * 1.0e-6 + 1.0e-30);
        candidate = !(ub < hs_f2d(work->threshold)); // NaN threshold => candidate
    }
    if (candidate) {
        const uint32_t idx = atomicAdd(&work->num_cand, 1u);
        if (idx < kMaxHeadScreenCandidates) {
            work->cand_ids[idx] = v;
        }
    }
}

// qw4_head_screen_prep_tier2. Grid 1 x 1: zero-host-branch trigger for Tier-2 FP8 fallback.
__global__ void qw4_head_screen_prep_tier2(Qw4HeadScreenWork* work) {
    work->tier1_cand_count = work->num_cand;
    if (work->force_fallback != 0u || work->num_cand <= kMaxHeadScreenCandidates) {
        return;
    }
    work->used_tier2      = 1u;
    work->num_cand        = 0u;
    work->approx_best_key = 0ull;
    work->best_key        = 0ull;
}

// qw4_head_screen_pass1_nvfp4_batch<kBucket>. Grid min(ceil(V / 8), 288|192) x 256.
// xs_bytes > 0 (only passed for kBucket <= 4 when B * D floats fit in dynamic SMEM, see qw4_head_screen_batch):
// x[0..B-1] is staged once per block as swizzled float4 in dynamic SMEM (conflict-free LDS.128). Otherwise
// (kBucket > 4 or xs_bytes == 0) x is read via __ldg. Both paths feed the SAME FP32 values (exact BF16 -> FP32)
// in the SAME hs_fma order, overlapping chunk-0 __ldcs prefetches across persistent row steps.
template <uint32_t kBucket>
__global__ void qw4_head_screen_pass1_nvfp4_batch(const Qw4BatchCtrl* ctrl, const uint8_t* wq, const uint8_t* sb,
                                                  const float* s_row, const uint16_t* x, float* approx,
                                                  Qw4HeadScreenWork* work_arr, uint32_t batch_bucket, uint32_t vocab,
                                                  uint32_t dim, uint32_t xs_bytes) {
    extern __shared__ float hs_draft_xs[];
    const uint32_t B = qw4_minu(ctrl->active_count, qw4_minu(batch_bucket, kBucket));
    if (B == 0u) {
        return; // block-uniform, before any barrier
    }
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    // Block-uniform staging decision (compile-time false for kBucket > 4: the dynamic SMEM array is never touched).
    const uint32_t nf4    = dim >> 2;
    const bool     use_xs = (kBucket <= 4u) && (xs_bytes != 0u) &&
                            (uint64_t(B) * dim * sizeof(float) <= uint64_t(xs_bytes));
    if (use_xs) {
        float4* ds = reinterpret_cast<float4*>(hs_draft_xs);
        for (uint32_t b = 0u; b < B; ++b) {
            const uint32_t* x32 = reinterpret_cast<const uint32_t*>(x + uint64_t(b) * dim);
            float4*         dr  = ds + uint64_t(b) * nf4;
            for (uint32_t i = tid; i < nf4; i += 256u) {
                const uint32_t lo = __ldg(&x32[2u * i]);
                const uint32_t hi = __ldg(&x32[2u * i + 1u]);
                dr[hs_f32_slot(i >> 3, i & 7u)] =
                    make_float4(__uint_as_float(lo << 16), __uint_as_float(lo & 0xFFFF0000u),
                                __uint_as_float(hi << 16), __uint_as_float(hi & 0xFFFF0000u));
            }
        }
        __syncthreads();
    }

    __shared__ unsigned long long warp_best[8][kBucket];
    if (lane == 0u) {
#pragma unroll
        for (uint32_t b = 0u; b < kBucket; ++b) {
            if (b < B) {
                warp_best[warp][b] = 0ull;
            }
        }
    }

    const float4*  df        = reinterpret_cast<const float4*>(hs_draft_xs);
    const uint32_t nchunk    = dim >> 5;
    const uint64_t q_stride  = uint64_t(dim >> 1);
    const uint64_t sb_stride = uint64_t(dim >> 4);
    const uint64_t x_row_vec = uint64_t(dim >> 3); // uint4 (8 BF16) chunks per row of x
    const uint4*   x4        = reinterpret_cast<const uint4*>(x);
    const uint32_t row_step  = gridDim.x * 8u;
    const uint32_t row0      = blockIdx.x * 8u + warp;

    uint4    qn = make_uint4(0u, 0u, 0u, 0u);
    uint32_t sn = 0u;
    if (row0 < vocab && lane < nchunk) {
        qn = __ldcs(reinterpret_cast<const uint4*>(wq + uint64_t(row0) * q_stride) + lane);
        sn = __ldcs(reinterpret_cast<const uint16_t*>(sb + uint64_t(row0) * sb_stride) + lane);
    }

    for (uint32_t row = row0; row < vocab; row += row_step) {
        const uint32_t  row_next = row + row_step;
        const uint4*    wr       = reinterpret_cast<const uint4*>(wq + uint64_t(row) * q_stride);
        const uint16_t* sr       = reinterpret_cast<const uint16_t*>(sb + uint64_t(row) * sb_stride);
        float           acc[kBucket];
#pragma unroll
        for (uint32_t b = 0u; b < kBucket; ++b) {
            acc[b] = 0.0f;
        }
        for (uint32_t c = lane; c < nchunk; c += 32u) {
            const uint4    q  = qn;
            const uint32_t s2 = sn;
            const uint32_t cn = c + 32u;
            if (cn < nchunk) {
                qn = __ldcs(&wr[cn]);
                sn = __ldcs(&sr[cn]);
            } else if (row_next < vocab) {
                qn = __ldcs(reinterpret_cast<const uint4*>(wq + uint64_t(row_next) * q_stride) + lane);
                sn = __ldcs(reinterpret_cast<const uint16_t*>(sb + uint64_t(row_next) * sb_stride) + lane);
            }
            uint32_t h_sb0, h_sb1;
            hs_nvfp4_dequant_scales(s2, h_sb0, h_sb1);
            const uint32_t qp[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
            for (uint32_t qtr = 0u; qtr < 4u; ++qtr) {
                float wf[8];
                hs_nvfp4_dequant8_q(qp[qtr], (qtr < 2u) ? h_sb0 : h_sb1, wf);
#pragma unroll
                for (uint32_t b = 0u; b < kBucket; ++b) {
                    if (b < B) {
                        float a = acc[b];
                        if (use_xs) {
                            const float4* rb = df + uint64_t(b) * nf4;
                            const float4  lo = rb[hs_f32_slot(c, 2u * qtr)];
                            const float4  hi = rb[hs_f32_slot(c, 2u * qtr + 1u)];
                            a                = hs_fma(wf[0], lo.x, a);
                            a                = hs_fma(wf[1], lo.y, a);
                            a                = hs_fma(wf[2], lo.z, a);
                            a                = hs_fma(wf[3], lo.w, a);
                            a                = hs_fma(wf[4], hi.x, a);
                            a                = hs_fma(wf[5], hi.y, a);
                            a                = hs_fma(wf[6], hi.z, a);
                            a                = hs_fma(wf[7], hi.w, a);
                        } else {
                            float xf[8];
                            qw4_unpack8(__ldg(&x4[uint64_t(b) * x_row_vec + uint64_t(4u * c) + qtr]), xf);
#pragma unroll
                            for (uint32_t j = 0u; j < 8u; ++j) {
                                a = hs_fma(wf[j], xf[j], a);
                            }
                        }
                        acc[b] = a;
                    }
                }
            }
        }
        const float rscale = __ldg(&s_row[row]);
#pragma unroll
        for (uint32_t b = 0u; b < kBucket; ++b) {
            if (b < B) {
                const float sum = hs_warp_sum(acc[b]);
                if (lane == 0u) {
                    const float              a        = hs_mul(rscale, sum);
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

// qw4_head_screen_candidates_nvfp4_batch. Grid (ceil(V / 256), batch_bucket) x 256.
__global__ void qw4_head_screen_candidates_nvfp4_batch(const Qw4BatchCtrl* ctrl, const float* approx,
                                                       const float4* coeff4, Qw4HeadScreenWork* work_arr,
                                                       uint32_t batch_bucket, uint32_t vocab) {
    const uint32_t b = blockIdx.y;
    if (b >= qw4_minu(ctrl->active_count, batch_bucket)) {
        return; // block-uniform
    }
    Qw4HeadScreenWork* work = &work_arr[b];
    const uint32_t     v    = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= vocab || work->force_fallback != 0u) {
        return;
    }
    const float  a  = approx[uint64_t(b) * vocab + v];
    const float4 c  = coeff4[v];
    const float  x0 = work->x_l2_chunk[0];
    const float  x1 = work->x_l2_chunk[1];
    const float  x2 = work->x_l2_chunk[2];
    const float  x3 = work->x_l2_chunk[3];
    const bool   nonfinite = hs_nonfinite(a) || hs_nonfinite(c.x) || hs_nonfinite(c.y) || hs_nonfinite(c.z) ||
                             hs_nonfinite(c.w) || hs_nonfinite(x0) || hs_nonfinite(x1) || hs_nonfinite(x2) ||
                             hs_nonfinite(x3);
    bool candidate = nonfinite || v == work->approx_row;
    if (!candidate) {
        const double err = hs_f2d(c.x) * hs_f2d(x0) + hs_f2d(c.y) * hs_f2d(x1) +
                           hs_f2d(c.z) * hs_f2d(x2) + hs_f2d(c.w) * hs_f2d(x3);
        double ub = hs_f2d(a) + err;
        ub        = ub + (fabs(ub) * 1.0e-6 + 1.0e-30);
        candidate = !(ub < hs_f2d(work->threshold)); // NaN threshold => candidate
    }
    if (candidate) {
        const uint32_t idx = atomicAdd(&work->num_cand, 1u);
        if (idx < kMaxHeadScreenCandidates) {
            work->cand_ids[idx] = v;
        }
    }
}

// qw4_head_screen_prep_tier2_batch. Grid (batch_bucket) x 1: zero-host-branch Tier-2 trigger per live slot.
__global__ void qw4_head_screen_prep_tier2_batch(const Qw4BatchCtrl* ctrl, Qw4HeadScreenWork* work_arr,
                                                 uint32_t batch_bucket) {
    const uint32_t b = blockIdx.x;
    if (b >= qw4_minu(ctrl->active_count, batch_bucket)) {
        return;
    }
    Qw4HeadScreenWork* work = &work_arr[b];
    work->tier1_cand_count  = work->num_cand;
    if (work->force_fallback != 0u || work->num_cand <= kMaxHeadScreenCandidates) {
        return;
    }
    work->used_tier2      = 1u;
    work->num_cand        = 0u;
    work->approx_best_key = 0ull;
    work->best_key        = 0ull;
}

// ===================================================================================================================
// v0.12 fast Tier-1 NVFP4 screening (rollback STATOR_NO_V12_HEADSCREEN_FAST=1 => the v0.8/v0.9 kernels above)
// ===================================================================================================================
//
// Same dequantisation, same explicit non-.ftz fma.rn / add.rn / mul.rn arithmetic, same SMEM / __ldg FP32 inputs (exact
// BF16 -> FP32) as qw4_head_screen_pass1_nvfp4{,_batch}; only the per-lane accumulation tree changes: quarters 0..1
// of every 32-element chunk feed acc0 and quarters 2..3 feed acc1 (two independent fma.rn chains => 2x FMA ILP), joined
// by ONE add.rn.f32 per row before the (unchanged) 5-level hs_warp_sum and the s_row hs_mul.
//
// Error budget (exact top-1 contract unchanged): coeff4 bounds |exact_fp32 - approx| with gamma terms built from
// g = 1.01 * (max(D, 32) + 6) * 2^-24, i.e. any FP32 summation tree of depth <= max(D, 32) + 6 roundings per term. Per
// lane each chain holds 16 * ceil(nchunk / 32) <= D / 2 FMAs, + 1 add.rn (acc0 + acc1) + 5 shuffle add.rn + 1 mul.rn:
// depth <= D / 2 + 7 <= D + 6 (D >= 32), strictly SHALLOWER than the v0.8 single chain (32 * ceil(nchunk / 32) + 6).
// candidates_nvfp4 keeps its double upper bound + 1e-6 * |ub| + 1e-30 slack, so pass2 exact BF16 verification still
// sees every row that can be the argmax.

// SMEM slot (in uint4 = 8 BF16 units) of quarter q (0..3) of 32-element chunk c inside one staged x row. Within any
// quarter-warp LDS.128 phase (lanes 8k .. 8k + 7 => chunks c0 + j, c0 % 8 == 0, j = 0..7) the 16-byte bank group
// (4c + (q ^ ((c >> 1) & 3))) mod 8 = 4 (j & 1) + (q ^ (j >> 1)) is a bijection of j: conflict-free for every q,
// independent of the (uniform) row base, so any D % 32 == 0 works with no padding. Staging stores (consecutive units)
// permute within one 64-byte chunk: also conflict-free.
__device__ __forceinline__ uint32_t hs_x16_slot(uint32_t c, uint32_t q) {
    return (c << 2) | (q ^ ((c >> 1) & 3u));
}

// qw4_head_screen_pass1_nvfp4_v12. Grid min(ceil(V / 8), 288, resident blocks) x 256, dynamic SMEM D floats (same
// swizzled float4 staging as qw4_head_screen_pass1_nvfp4).
__launch_bounds__(256)
__global__ void qw4_head_screen_pass1_nvfp4_v12(const uint8_t* wq, const uint8_t* sb, const float* s_row,
                                                const uint16_t* x, float* approx, Qw4HeadScreenWork* work,
                                                uint32_t vocab, uint32_t dim) {
    extern __shared__ float hs_draft_xs[];
    __shared__ unsigned long long warp_best[8];
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    const uint32_t  nf4 = dim >> 2;
    float4*         ds  = reinterpret_cast<float4*>(hs_draft_xs);
    const uint32_t* x32 = reinterpret_cast<const uint32_t*>(x);
    for (uint32_t i = tid; i < nf4; i += 256u) {
        const uint32_t lo = __ldg(&x32[2u * i]);
        const uint32_t hi = __ldg(&x32[2u * i + 1u]);
        ds[hs_f32_slot(i >> 3, i & 7u)] =
            make_float4(__uint_as_float(lo << 16), __uint_as_float(lo & 0xFFFF0000u),
                        __uint_as_float(hi << 16), __uint_as_float(hi & 0xFFFF0000u));
    }
    __syncthreads();

    const float4*      df         = reinterpret_cast<const float4*>(hs_draft_xs);
    const uint32_t     nchunk     = dim >> 5;
    const uint64_t     q_stride   = uint64_t(dim >> 1);
    const uint64_t     sb_stride  = uint64_t(dim >> 4);
    const uint32_t     row_step   = gridDim.x * 8u;
    const uint32_t     row0       = blockIdx.x * 8u + warp;
    unsigned long long local_best = 0ull;

    uint4    qn = make_uint4(0u, 0u, 0u, 0u);
    uint32_t sn = 0u;
    if (row0 < vocab && lane < nchunk) {
        qn = __ldcs(reinterpret_cast<const uint4*>(wq + uint64_t(row0) * q_stride) + lane);
        sn = __ldcs(reinterpret_cast<const uint16_t*>(sb + uint64_t(row0) * sb_stride) + lane);
    }

    for (uint32_t row = row0; row < vocab; row += row_step) {
        const uint32_t  row_next = row + row_step;
        const uint4*    wr       = reinterpret_cast<const uint4*>(wq + uint64_t(row) * q_stride);
        const uint16_t* sr       = reinterpret_cast<const uint16_t*>(sb + uint64_t(row) * sb_stride);
        float           acc0     = 0.0f; // quarters 0..1 (elements 0..15 of every chunk, block scale 0)
        float           acc1     = 0.0f; // quarters 2..3 (elements 16..31 of every chunk, block scale 1)
        for (uint32_t c = lane; c < nchunk; c += 32u) {
            const uint4    q  = qn;
            const uint32_t s2 = sn;
            const uint32_t cn = c + 32u;
            if (cn < nchunk) {
                qn = __ldcs(&wr[cn]);
                sn = __ldcs(&sr[cn]);
            } else if (row_next < vocab) {
                qn = __ldcs(reinterpret_cast<const uint4*>(wq + uint64_t(row_next) * q_stride) + lane);
                sn = __ldcs(reinterpret_cast<const uint16_t*>(sb + uint64_t(row_next) * sb_stride) + lane);
            }
            uint32_t h_sb0, h_sb1;
            hs_nvfp4_dequant_scales(s2, h_sb0, h_sb1);
            const uint32_t qp[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
            for (uint32_t qtr = 0u; qtr < 4u; ++qtr) {
                float wf[8];
                hs_nvfp4_dequant8_q(qp[qtr], (qtr < 2u) ? h_sb0 : h_sb1, wf);
                const float4 lo = df[hs_f32_slot(c, 2u * qtr)];
                const float4 hi = df[hs_f32_slot(c, 2u * qtr + 1u)];
                float        a  = (qtr < 2u) ? acc0 : acc1; // qtr is a compile-time constant (unrolled)
                a               = hs_fma(wf[0], lo.x, a);
                a               = hs_fma(wf[1], lo.y, a);
                a               = hs_fma(wf[2], lo.z, a);
                a               = hs_fma(wf[3], lo.w, a);
                a               = hs_fma(wf[4], hi.x, a);
                a               = hs_fma(wf[5], hi.y, a);
                a               = hs_fma(wf[6], hi.z, a);
                a               = hs_fma(wf[7], hi.w, a);
                if (qtr < 2u) {
                    acc0 = a;
                } else {
                    acc1 = a;
                }
            }
        }
        const float sum = hs_warp_sum(hs_add(acc0, acc1));
        if (lane == 0u) {
            const float              a = hs_mul(__ldg(&s_row[row]), sum);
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

// ===================================================================================================================
// v0.21 HEAD_R1_V2 c = 1 Tier-1 screening (rollback STATOR_NO_V21_HEAD_R1_V2=1 => qw4_head_screen_pass1_nvfp4_v12)
// ===================================================================================================================
//
// qw4_head_screen_pass1_nvfp4_v21. Host-eligible iff D % 64 == 0, D <= kHsV21MaxDim (<= 2 chunks per lane) and the
// block-scale base is 4-byte aligned. approx[row] and approx_best_key are BITWISE == qw4_head_screen_pass1_nvfp4_v12:
// same FP32 x staging (hs_f32_slot), lane `l` owns chunks l and l + 32, quarters 0..1 -> acc0 / 2..3 -> acc1 with the
// same explicit non-.ftz hs_fma chains (chunk l fully before chunk l + 32), one hs_add, hs_warp_sum, hs_mul(s_row).
// Only the memory pipeline changes:
//   (a) the WHOLE next row (both 16-byte chunks + its scale word + s_row) is issued before the current row's FMAs
//       (row 0's before the staging barrier), instead of one 16-byte chunk per lane in flight;
//   (b) block scales: ONE coalesced 4-byte `__ldcs` per lane and row (word w = pairs of chunks 2 w, 2 w + 1; lane l
//       loads word l iff 2 l < nchunk) instead of two 2-byte loads; chunk c's pair is shuffled from word c >> 1,
//       halfword c & 1 (all 32 lanes, the row loop is warp-uniform => converged);
//   (c) grid = the co-resident block budget of THIS kernel (min with ceil(V / 8)), not the v0.8 288-block cap.
inline constexpr uint32_t kHsV21MaxDim = 2048u;

// One 32-element chunk c into acc0 / acc1 (== one iteration of qw4_head_screen_pass1_nvfp4_v12's chunk loop).
__device__ __forceinline__ void hs_v21_chunk(const uint4& q, uint32_t s2, uint32_t c, const float4* df, float& acc0,
                                             float& acc1) {
    uint32_t h_sb0, h_sb1;
    hs_nvfp4_dequant_scales(s2, h_sb0, h_sb1);
    const uint32_t qp[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
    for (uint32_t qtr = 0u; qtr < 4u; ++qtr) {
        float wf[8];
        hs_nvfp4_dequant8_q(qp[qtr], (qtr < 2u) ? h_sb0 : h_sb1, wf);
        const float4 lo = df[hs_f32_slot(c, 2u * qtr)];
        const float4 hi = df[hs_f32_slot(c, 2u * qtr + 1u)];
        float        a  = (qtr < 2u) ? acc0 : acc1; // qtr is a compile-time constant (unrolled)
        a               = hs_fma(wf[0], lo.x, a);
        a               = hs_fma(wf[1], lo.y, a);
        a               = hs_fma(wf[2], lo.z, a);
        a               = hs_fma(wf[3], lo.w, a);
        a               = hs_fma(wf[4], hi.x, a);
        a               = hs_fma(wf[5], hi.y, a);
        a               = hs_fma(wf[6], hi.z, a);
        a               = hs_fma(wf[7], hi.w, a);
        if (qtr < 2u) {
            acc0 = a;
        } else {
            acc1 = a;
        }
    }
}

// Grid min(ceil(V / 8), resident blocks) x 256 (persistent warp-per-row grid stride), dynamic SMEM D floats.
// __launch_bounds__(256, 3) => <= 80 registers (no array is runtime-indexed; live set ~60).
__launch_bounds__(256, 3)
__global__ void qw4_head_screen_pass1_nvfp4_v21(const uint8_t* wq, const uint8_t* sb, const float* s_row,
                                                const uint16_t* x, float* approx, Qw4HeadScreenWork* work,
                                                uint32_t vocab, uint32_t dim) {
    extern __shared__ float hs_draft_xs[];
    __shared__ unsigned long long warp_best[8];
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    const uint32_t  nchunk    = dim >> 5; // even, <= 64 (host-checked)
    const uint64_t  q_stride  = uint64_t(dim >> 1);
    const uint64_t  sw_stride = uint64_t(dim >> 6); // 4-byte scale words per row
    const uint32_t  row_step  = gridDim.x * 8u;
    const uint32_t  row0      = blockIdx.x * 8u + warp;
    const bool      has0      = lane < nchunk;
    const bool      has1      = lane + 32u < nchunk;
    const bool      hasw      = 2u * lane < nchunk;
    const uint32_t* sw32      = reinterpret_cast<const uint32_t*>(sb);

    // (a) row 0 in flight across the staging barrier.
    uint4    q0 = make_uint4(0u, 0u, 0u, 0u);
    uint4    q1 = make_uint4(0u, 0u, 0u, 0u);
    uint32_t sw = 0u;
    float    rs = 0.0f;
    if (row0 < vocab) {
        const uint4* wr = reinterpret_cast<const uint4*>(wq + uint64_t(row0) * q_stride);
        if (has0) {
            q0 = __ldcs(wr + lane);
        }
        if (has1) {
            q1 = __ldcs(wr + lane + 32u);
        }
        if (hasw) {
            sw = __ldcs(sw32 + uint64_t(row0) * sw_stride + lane);
        }
        if (lane == 0u) {
            rs = __ldg(&s_row[row0]);
        }
    }

    // x staged once per block as FP32 (== qw4_head_screen_pass1_nvfp4_v12's staging).
    const uint32_t  nf4 = dim >> 2;
    float4*         ds  = reinterpret_cast<float4*>(hs_draft_xs);
    const uint32_t* x32 = reinterpret_cast<const uint32_t*>(x);
    for (uint32_t i = tid; i < nf4; i += 256u) {
        const uint32_t lo = __ldg(&x32[2u * i]);
        const uint32_t hi = __ldg(&x32[2u * i + 1u]);
        ds[hs_f32_slot(i >> 3, i & 7u)] =
            make_float4(__uint_as_float(lo << 16), __uint_as_float(lo & 0xFFFF0000u),
                        __uint_as_float(hi << 16), __uint_as_float(hi & 0xFFFF0000u));
    }
    __syncthreads();

    const float4*      df         = reinterpret_cast<const float4*>(hs_draft_xs);
    const int          src0       = int(lane >> 1);         // word of chunk lane      (bytes 2 lane .. 2 lane + 1)
    const int          src1       = int(16u + (lane >> 1)); // word of chunk lane + 32 (bytes 64 + 2 lane ..)
    const uint32_t     hsh        = (lane & 1u) << 4;       // halfword (chunk & 1)
    unsigned long long local_best = 0ull;

    for (uint32_t row = row0; row < vocab; row += row_step) { // warp-uniform
        const uint32_t row_next = row + row_step;
        uint4          n0       = make_uint4(0u, 0u, 0u, 0u);
        uint4          n1       = make_uint4(0u, 0u, 0u, 0u);
        uint32_t       nw       = 0u;
        float          nrs      = 0.0f;
        if (row_next < vocab) {
            const uint4* wr = reinterpret_cast<const uint4*>(wq + uint64_t(row_next) * q_stride);
            if (has0) {
                n0 = __ldcs(wr + lane);
            }
            if (has1) {
                n1 = __ldcs(wr + lane + 32u);
            }
            if (hasw) {
                nw = __ldcs(sw32 + uint64_t(row_next) * sw_stride + lane);
            }
            if (lane == 0u) {
                nrs = __ldg(&s_row[row_next]);
            }
        }
        const uint32_t s0   = (__shfl_sync(kQw4FullMask, sw, src0) >> hsh) & 0xFFFFu;
        const uint32_t s1   = (__shfl_sync(kQw4FullMask, sw, src1) >> hsh) & 0xFFFFu;
        float          acc0 = 0.0f; // quarters 0..1 (elements 0..15 of every chunk, block scale 0)
        float          acc1 = 0.0f; // quarters 2..3 (elements 16..31 of every chunk, block scale 1)
        if (has0) {
            hs_v21_chunk(q0, s0, lane, df, acc0, acc1);
        }
        if (has1) {
            hs_v21_chunk(q1, s1, lane + 32u, df, acc0, acc1);
        }
        const float sum = hs_warp_sum(hs_add(acc0, acc1));
        if (lane == 0u) {
            const float              a = hs_mul(rs, sum);
            approx[row]                = a; // L2-resident for candidates_nvfp4 (no streaming hint)
            const unsigned long long k = qw4_hs_pack(a, row);
            if (k > local_best) {
                local_best = k;
            }
        }
        q0 = n0;
        q1 = n1;
        sw = nw;
        rs = nrs;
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

// qw4_head_screen_pass1_nvfp4_batch_v12<kBucket>. Grid min(ceil(V / 8), 288|192, resident blocks) x 256.
// xs_bytes > 0 (any bucket, chosen by the host so that it never exceeds the accepted dynamic-SMEM limit): x[0..B-1] is
// staged ONCE per block as raw BF16 uint4 in the swizzled hs_x16_slot layout (B * D * 2 bytes: B = 8, D = 2048 =>
// 32 KiB default SMEM; B = 16 => 64 KiB opt-in). Otherwise (xs_bytes == 0 or B * D * 2 > xs_bytes) x is read via
// __ldg. Both paths unpack the SAME BF16 words to the SAME FP32 values in the SAME hs_fma order. Staging removes the
// v0.9 kBucket = 16 cliff, where every warp re-read the whole 64 KiB x block through L1 (thrashed by the streaming
// weights) for every vocabulary row.
//
// Per-batch-row accumulators as a recursive list of SCALAR members. Every access is resolved by template recursion, so
// no array is ever indexed (not even by an about-to-be-unrolled loop counter) and the frame always decomposes into
// registers: the former float acc0[kBucket] / acc1[kBucket] left kBucket * 4 B on the local stack for kBucket 2, 4, 16.
template <uint32_t kN>
struct HsV12Acc {
    float             a0 = 0.0f;
    float             a1 = 0.0f;
    HsV12Acc<kN - 1u> next;
};
template <>
struct HsV12Acc<0u> {};

// Quarter `qtr` of chunk `c` against batch rows kB .. kBucket - 1 (ascending, live rows only): == the former
// `for b { if (b < B) { a = acc[b]; for j { a = hs_fma(wf[j], xf[j], a); } acc[b] = a; } }`.
template <uint32_t kB, uint32_t kBucket, bool kXs, bool kFirst>
__device__ __forceinline__ void hs_v12_dot_rows(HsV12Acc<kBucket - kB>& acc, const uint4* xsrc, uint32_t nx4,
                                                uint32_t c, uint32_t qtr, const float (&wf)[8], uint32_t B) {
    if constexpr (kB < kBucket) {
        if (kB < B) {
            uint4 xv;
            if constexpr (kXs) {
                xv = xsrc[kB * nx4 + hs_x16_slot(c, qtr)]; // swizzled SMEM unit
            } else {
                xv = __ldg(&xsrc[uint64_t(kB) * nx4 + ((c << 2) | qtr)]); // linear global unit
            }
            float xf[8];
            qw4_unpack8(xv, xf);
            float a;
            if constexpr (kFirst) {
                a = acc.a0;
            } else {
                a = acc.a1;
            }
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                a = hs_fma(wf[j], xf[j], a);
            }
            if constexpr (kFirst) {
                acc.a0 = a;
            } else {
                acc.a1 = a;
            }
        }
        hs_v12_dot_rows<kB + 1u, kBucket, kXs, kFirst>(acc.next, xsrc, nx4, c, qtr, wf, B);
    }
}

// Row epilogue: hs_add(acc0, acc1), warp reduction, s_row scale, approx store and the per-warp best key.
template <uint32_t kB, uint32_t kBucket>
__device__ __forceinline__ void hs_v12_finish_rows(const HsV12Acc<kBucket - kB>& acc, float* approx,
                                                   unsigned long long (*warp_best)[kBucket], float rscale,
                                                   uint32_t row, uint32_t vocab, uint32_t B, uint32_t warp,
                                                   uint32_t lane) {
    if constexpr (kB < kBucket) {
        if (kB < B) { // block-uniform
            const float sum = hs_warp_sum(hs_add(acc.a0, acc.a1));
            if (lane == 0u) {
                const float a                      = hs_mul(rscale, sum);
                approx[uint64_t(kB) * vocab + row] = a;
                const unsigned long long k         = qw4_hs_pack(a, row);
                if (k > warp_best[warp][kB]) {
                    warp_best[warp][kB] = k;
                }
            }
        }
        hs_v12_finish_rows<kB + 1u, kBucket>(acc.next, approx, warp_best, rscale, row, vocab, B, warp, lane);
    }
}

// Row loop of qw4_head_screen_pass1_nvfp4_batch_v12 (warp per vocabulary row, grid-stride). kXs: `xsrc` is the
// swizzled SMEM copy (plain LDS.128 at hs_x16_slot); !kXs: `xsrc` is global x read via __ldg at the linear unit. Split
// at compile time so each instantiation issues exactly ONE kind of x load (no speculated dual loads).
template <uint32_t kBucket, bool kXs>
__device__ __forceinline__ void hs_nvfp4_batch_v12_rows(const uint8_t* wq, const uint8_t* sb, const float* s_row,
                                                        const uint4* xsrc, float* approx,
                                                        unsigned long long (*warp_best)[kBucket], uint32_t B,
                                                        uint32_t vocab, uint32_t dim, uint32_t warp, uint32_t lane) {
    const uint32_t nx4       = dim >> 3; // uint4 (8 BF16) units per x row (multiple of 4: D % 32 == 0)
    const uint32_t nchunk    = dim >> 5;
    const uint64_t q_stride  = uint64_t(dim >> 1);
    const uint64_t sb_stride = uint64_t(dim >> 4);
    const uint32_t row_step  = gridDim.x * 8u;
    const uint32_t row0      = blockIdx.x * 8u + warp;

    uint4    qn = make_uint4(0u, 0u, 0u, 0u);
    uint32_t sn = 0u;
    if (row0 < vocab && lane < nchunk) {
        qn = __ldcs(reinterpret_cast<const uint4*>(wq + uint64_t(row0) * q_stride) + lane);
        sn = __ldcs(reinterpret_cast<const uint16_t*>(sb + uint64_t(row0) * sb_stride) + lane);
    }

    for (uint32_t row = row0; row < vocab; row += row_step) {
        const uint32_t  row_next = row + row_step;
        const uint4*    wr       = reinterpret_cast<const uint4*>(wq + uint64_t(row) * q_stride);
        const uint16_t* sr       = reinterpret_cast<const uint16_t*>(sb + uint64_t(row) * sb_stride);
        HsV12Acc<kBucket> acc; // zero-initialised scalars, one (acc0, acc1) pair per batch row
        for (uint32_t c = lane; c < nchunk; c += 32u) {
            const uint4    q  = qn;
            const uint32_t s2 = sn;
            const uint32_t cn = c + 32u;
            if (cn < nchunk) {
                qn = __ldcs(&wr[cn]);
                sn = __ldcs(&sr[cn]);
            } else if (row_next < vocab) {
                qn = __ldcs(reinterpret_cast<const uint4*>(wq + uint64_t(row_next) * q_stride) + lane);
                sn = __ldcs(reinterpret_cast<const uint16_t*>(sb + uint64_t(row_next) * sb_stride) + lane);
            }
            uint32_t h_sb0, h_sb1;
            hs_nvfp4_dequant_scales(s2, h_sb0, h_sb1);
            float wf[8];
            hs_nvfp4_dequant8_q(q.x, h_sb0, wf);
            hs_v12_dot_rows<0u, kBucket, kXs, true>(acc, xsrc, nx4, c, 0u, wf, B);
            hs_nvfp4_dequant8_q(q.y, h_sb0, wf);
            hs_v12_dot_rows<0u, kBucket, kXs, true>(acc, xsrc, nx4, c, 1u, wf, B);
            hs_nvfp4_dequant8_q(q.z, h_sb1, wf);
            hs_v12_dot_rows<0u, kBucket, kXs, false>(acc, xsrc, nx4, c, 2u, wf, B);
            hs_nvfp4_dequant8_q(q.w, h_sb1, wf);
            hs_v12_dot_rows<0u, kBucket, kXs, false>(acc, xsrc, nx4, c, 3u, wf, B);
        }
        const float rscale = __ldg(&s_row[row]);
        hs_v12_finish_rows<0u, kBucket>(acc, approx, warp_best, rscale, row, vocab, B, warp, lane);
    }
}

template <uint32_t kBucket>
__launch_bounds__(256, kBucket <= 4u ? 2 : 1)
__global__ void qw4_head_screen_pass1_nvfp4_batch_v12(const Qw4BatchCtrl* ctrl, const uint8_t* wq, const uint8_t* sb,
                                                      const float* s_row, const uint16_t* x, float* approx,
                                                      Qw4HeadScreenWork* work_arr, uint32_t batch_bucket,
                                                      uint32_t vocab, uint32_t dim, uint32_t xs_bytes) {
    static_assert(kBucket >= 1u && kBucket <= 16u, "kBucket must be in 1..16");
    extern __shared__ float hs_draft_xs[];
    const uint32_t B = qw4_minu(ctrl->active_count, qw4_minu(batch_bucket, kBucket));
    if (B == 0u) {
        return; // block-uniform, before any barrier
    }
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    const uint32_t nx4    = dim >> 3;
    const uint4*   x4     = reinterpret_cast<const uint4*>(x);
    uint4*         xs     = reinterpret_cast<uint4*>(hs_draft_xs);
    // Block-uniform: B <= batch_bucket and the host sizes xs_bytes = batch_bucket * D * 2 (or 0), so this only fails
    // when the host chose the __ldg path.
    const bool     use_xs = (xs_bytes != 0u) && (uint64_t(B) * dim * 2u <= uint64_t(xs_bytes));
    if (use_xs) {
        for (uint32_t b = 0u; b < B; ++b) {
            const uint4* xr = x4 + uint64_t(b) * nx4;
            uint4*       sr = xs + b * nx4;
            for (uint32_t u = tid; u < nx4; u += 256u) {
                sr[hs_x16_slot(u >> 2, u & 3u)] = __ldg(&xr[u]);
            }
        }
    }

    __shared__ unsigned long long warp_best[8][kBucket];
    if (lane == 0u) {
#pragma unroll
        for (uint32_t b = 0u; b < kBucket; ++b) {
            if (b < B) {
                warp_best[warp][b] = 0ull;
            }
        }
    }
    __syncthreads(); // x staging visible to every warp (unconditional: block-uniform anyway)

    if (use_xs) {
        hs_nvfp4_batch_v12_rows<kBucket, true>(wq, sb, s_row, xs, approx, warp_best, B, vocab, dim, warp, lane);
    } else {
        hs_nvfp4_batch_v12_rows<kBucket, false>(wq, sb, s_row, x4, approx, warp_best, B, vocab, dim, warp, lane);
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

// ===================================================================================================================
// v0.21 Wave 2 HEAD_VERIFY_V2 (rollback STATOR_NO_V20_HEAD_VERIFY_V2=1 => qw4_head_screen_pass1_nvfp4_batch_v12<2|4|8>)
// ===================================================================================================================
//
// qw4_head_screen_pass1_nvfp4_batch_v20<kR>: the batched verify Tier-1 NVFP4 screen (k = D = 2048 -> V = 248,320 at
// R = batch_bucket = kR = 1..8; ~286 MB of codes + block scales per call, i.e. a DRAM-streaming kernel already at
// ~88% of the 273 GB/s peak in v12). Writes EXACTLY what batch_v12 writes -- approx[b * V + row] for b < B, row < V and
// atomicMax(&work_arr[b].approx_best_key, max_row qw4_hs_pack(approx, row)) -- with the SAME per-(row, b) arithmetic:
// warp per vocabulary row, lane `lane` owns chunks lane, lane + 32 (D <= kHsV20MaxDim => at most 2 per lane, in that
// order), hs_nvfp4_dequant_scales + hs_nvfp4_dequant8_q weights, the SAME staged BF16 x words (hs_x16_slot), explicit
// non-.ftz hs_fma chains (quarters 0..1 -> acc0, 2..3 -> acc1), hs_add(acc0, acc1), the 5-level xor hs_warp_sum and
// hs_mul(s_row, sum). approx is therefore BITWISE == batch_v12 (and G0: row b of a kR-row call == the 1-row call on x
// row b); approx_best_key is an exact integer max, independent of the row -> warp mapping and of the grid.
// What changes (memory-level parallelism / overheads only):
//   (a) whole-row software pipeline: BOTH chunks (2 x 16 B codes + 2 x 2 B scales per lane) of the warp's NEXT row are
//       issued before the current row's FMAs (batch_v12 keeps one chunk in flight), and row 0's chunks are issued
//       before the x staging barrier;
//   (b) exact-R instantiations (no accumulator registers / predicates for bucket rows that can never be live: R = 3 no
//       longer runs bucket 4, R = 5..7 no longer bucket 8);
//   (c) persistent grid = the co-resident block budget (queried once per (device, kR, D) on an uncaptured stream;
//       batch_v12 additionally capped it at 192 / 288 blocks); cold + capturing => the batch_v12 legacy grid.
// Always stages x (kR * D * 2 <= 32 KiB + 512 B static, no opt-in); otherwise the launcher keeps batch_v12.
// __launch_bounds__(256, 2) => <= 128 registers; every register array is indexed by unrolled compile-time constants.
inline constexpr uint32_t kHsV20MaxR   = 8u;
inline constexpr uint32_t kHsV20MaxDim = 2048u; // <= 2 chunks per lane (32 lanes x 2 x 32 elements)

// One 32-element chunk c of the warp's current row for every live batch row b < B: == one iteration of the
// hs_nvfp4_batch_v12_rows<kBucket, true> chunk loop (same scale decode, quarter dequant, SMEM words, hs_fma order).
template <uint32_t kR>
__device__ __forceinline__ void hs_v20_chunk(const uint4& q, uint32_t s2, uint32_t c, const uint4* xs, uint32_t nx4,
                                             uint32_t B, float (&acc0)[kR], float (&acc1)[kR]) {
    uint32_t h_sb0, h_sb1;
    hs_nvfp4_dequant_scales(s2, h_sb0, h_sb1);
    const uint32_t qp[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
    for (uint32_t qtr = 0u; qtr < 4u; ++qtr) {
        float wf[8];
        hs_nvfp4_dequant8_q(qp[qtr], (qtr < 2u) ? h_sb0 : h_sb1, wf);
#pragma unroll
        for (uint32_t b = 0u; b < kR; ++b) {
            if (b < B) { // block-uniform
                float xf[8];
                qw4_unpack8(xs[b * nx4 + hs_x16_slot(c, qtr)], xf); // swizzled SMEM unit (== batch_v12 kXs)
                float a = (qtr < 2u) ? acc0[b] : acc1[b];           // compile-time indices (fully unrolled)
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    a = hs_fma(wf[j], xf[j], a);
                }
                if (qtr < 2u) {
                    acc0[b] = a;
                } else {
                    acc1[b] = a;
                }
            }
        }
    }
}

template <uint32_t kR>
__launch_bounds__(256, 2)
__global__ void qw4_head_screen_pass1_nvfp4_batch_v20(const Qw4BatchCtrl* ctrl, const uint8_t* wq, const uint8_t* sb,
                                                      const float* s_row, const uint16_t* x, float* approx,
                                                      Qw4HeadScreenWork* work_arr, uint32_t batch_bucket,
                                                      uint32_t vocab, uint32_t dim) {
    static_assert(kR >= 1u && kR <= kHsV20MaxR, "kR must be in 1..8");
    extern __shared__ float hs_draft_xs[];
    __shared__ unsigned long long warp_best[8][kR];
    const uint32_t B = qw4_minu(ctrl->active_count, qw4_minu(batch_bucket, kR));
    if (B == 0u) {
        return; // block-uniform, before any barrier
    }
    const uint32_t tid       = threadIdx.x;
    const uint32_t warp      = tid >> 5;
    const uint32_t lane      = tid & 31u;
    const uint32_t nx4       = dim >> 3; // uint4 (8 BF16) units per x row
    const uint32_t nchunk    = dim >> 5; // <= 64 (host-checked D <= kHsV20MaxDim)
    const uint64_t q_stride  = uint64_t(dim >> 1);
    const uint64_t sb_stride = uint64_t(dim >> 4);
    const uint32_t row_step  = gridDim.x * 8u;
    const uint32_t row0      = blockIdx.x * 8u + warp;
    const bool     has0      = lane < nchunk;       // chunk lane       (first iteration of batch_v12's chunk loop)
    const bool     has1      = lane + 32u < nchunk; // chunk lane + 32  (second iteration)

    // (a) row 0's chunks in flight across the staging barrier.
    uint4    q0 = make_uint4(0u, 0u, 0u, 0u);
    uint4    q1 = make_uint4(0u, 0u, 0u, 0u);
    uint32_t s0 = 0u;
    uint32_t s1 = 0u;
    if (row0 < vocab) {
        const uint4*    wr = reinterpret_cast<const uint4*>(wq + uint64_t(row0) * q_stride);
        const uint16_t* sr = reinterpret_cast<const uint16_t*>(sb + uint64_t(row0) * sb_stride);
        if (has0) {
            q0 = __ldcs(wr + lane);
            s0 = __ldcs(sr + lane);
        }
        if (has1) {
            q1 = __ldcs(wr + lane + 32u);
            s1 = __ldcs(sr + lane + 32u);
        }
    }

    // x[0..B-1] staged once per block as raw BF16 units in the hs_x16_slot layout (== batch_v12's staging).
    const uint4* x4 = reinterpret_cast<const uint4*>(x);
    uint4*       xs = reinterpret_cast<uint4*>(hs_draft_xs);
    for (uint32_t b = 0u; b < B; ++b) {
        const uint4* xr = x4 + uint64_t(b) * nx4;
        uint4*       sr = xs + b * nx4;
        for (uint32_t u = tid; u < nx4; u += 256u) {
            sr[hs_x16_slot(u >> 2, u & 3u)] = __ldg(&xr[u]);
        }
    }
    if (lane == 0u) {
#pragma unroll
        for (uint32_t b = 0u; b < kR; ++b) {
            if (b < B) {
                warp_best[warp][b] = 0ull;
            }
        }
    }
    __syncthreads();

    for (uint32_t row = row0; row < vocab; row += row_step) {
        const uint32_t row_next = row + row_step;
        // (a) the next row's chunks, issued before this row's FMAs.
        uint4    n0 = make_uint4(0u, 0u, 0u, 0u);
        uint4    n1 = make_uint4(0u, 0u, 0u, 0u);
        uint32_t t0 = 0u;
        uint32_t t1 = 0u;
        if (row_next < vocab) {
            const uint4*    wr = reinterpret_cast<const uint4*>(wq + uint64_t(row_next) * q_stride);
            const uint16_t* sr = reinterpret_cast<const uint16_t*>(sb + uint64_t(row_next) * sb_stride);
            if (has0) {
                n0 = __ldcs(wr + lane);
                t0 = __ldcs(sr + lane);
            }
            if (has1) {
                n1 = __ldcs(wr + lane + 32u);
                t1 = __ldcs(sr + lane + 32u);
            }
        }
        float acc0[kR];
        float acc1[kR];
#pragma unroll
        for (uint32_t b = 0u; b < kR; ++b) {
            acc0[b] = 0.0f;
            acc1[b] = 0.0f;
        }
        if (has0) {
            hs_v20_chunk<kR>(q0, s0, lane, xs, nx4, B, acc0, acc1);
        }
        if (has1) {
            hs_v20_chunk<kR>(q1, s1, lane + 32u, xs, nx4, B, acc0, acc1);
        }
        const float rscale = __ldg(&s_row[row]);
#pragma unroll
        for (uint32_t b = 0u; b < kR; ++b) {
            if (b < B) { // block-uniform: all 32 lanes join every shuffle
                const float sum = hs_warp_sum(hs_add(acc0[b], acc1[b]));
                if (lane == 0u) {
                    const float              a        = hs_mul(rscale, sum);
                    approx[uint64_t(b) * vocab + row] = a;
                    const unsigned long long k        = qw4_hs_pack(a, row);
                    if (k > warp_best[warp][b]) {
                        warp_best[warp][b] = k;
                    }
                }
            }
        }
        q0 = n0;
        q1 = n1;
        s0 = t0;
        s1 = t1;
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

// ===================================================================================================================
// v0.17 bucket-16 Tier-1 screening (rollback STATOR_NO_V17_HS_B16=1 => qw4_head_screen_pass1_nvfp4_batch_v12<16>)
// ===================================================================================================================
//
// qw4_head_screen_pass1_nvfp4_b16_v17. Grid min(ceil(V / 16), 192, resident blocks) x 512, dynamic SMEM
// batch_bucket * D * 2 bytes (ALWAYS staged: the host only selects this kernel when the staged plan is launchable, else
// it keeps the v0.12 256-thread kernel). At bucket 16 / D = 2048 the 64 KiB x copy allowed only ONE 256-thread block
// (8 warps) per SM; 512 threads put 16 warps (__launch_bounds__(512, 1) => <= 128 registers / thread) on the SAME
// single x buffer. Rows are still warp-per-row, grid-stride (row0 = block * 16 + warp, step = grid * 16); each row runs
// EXACTLY hs_nvfp4_batch_v12_rows' sequence (same SMEM BF16 words at hs_x16_slot, same hs_nvfp4_dequant8_q weights,
// same acc0 (quarters 0..1) / acc1 (quarters 2..3) hs_fma chains in ascending chunk order, same hs_add + hs_warp_sum +
// hs_mul), so approx[b * V + row] is BITWISE that of the 256-thread kernel (which warp / block owns a row never enters
// the arithmetic) and the per-slot approx_best_key (atomicMax of packed keys: order-independent) is identical.
// active_count == 16 (block-uniform, read on the device => correct under CUDA-graph replay with any active_count)
// takes the kExact instantiation: zero per-slot predicates, 16 independent FMA chain pairs per weight quarter.
// Explicit non-.ftz PTX arithmetic + integer ops only (the file is fast-math by the *_screen.cu rule).
inline constexpr uint32_t kHsB16V17Warps   = 16u;
inline constexpr uint32_t kHsB16V17Threads = kHsB16V17Warps * 32u;
inline constexpr uint32_t kHsB16V17Bucket  = 16u;

template <bool kExact>
__device__ __forceinline__ void hs_nvfp4_b16_v17_rows(const uint8_t* wq, const uint8_t* sb, const float* s_row,
                                                      const uint4* xs, float* approx,
                                                      unsigned long long (*warp_best)[kHsB16V17Bucket], uint32_t B,
                                                      uint32_t vocab, uint32_t dim, uint32_t warp, uint32_t lane) {
    constexpr uint32_t kB        = kHsB16V17Bucket;
    const uint32_t     nx4       = dim >> 3; // uint4 (8 BF16) units per staged x row
    const uint32_t     nchunk    = dim >> 5;
    const uint64_t     q_stride  = uint64_t(dim >> 1);
    const uint64_t     sb_stride = uint64_t(dim >> 4);
    const uint32_t     row_step  = gridDim.x * kHsB16V17Warps;
    const uint32_t     row0      = blockIdx.x * kHsB16V17Warps + warp;

    uint4    qn = make_uint4(0u, 0u, 0u, 0u);
    uint32_t sn = 0u;
    if (row0 < vocab && lane < nchunk) {
        qn = __ldcs(reinterpret_cast<const uint4*>(wq + uint64_t(row0) * q_stride) + lane);
        sn = __ldcs(reinterpret_cast<const uint16_t*>(sb + uint64_t(row0) * sb_stride) + lane);
    }

    for (uint32_t row = row0; row < vocab; row += row_step) {
        const uint32_t  row_next = row + row_step;
        const uint4*    wr       = reinterpret_cast<const uint4*>(wq + uint64_t(row) * q_stride);
        const uint16_t* sr       = reinterpret_cast<const uint16_t*>(sb + uint64_t(row) * sb_stride);
        float           acc0[kB];
        float           acc1[kB];
#pragma unroll
        for (uint32_t b = 0u; b < kB; ++b) {
            acc0[b] = 0.0f;
            acc1[b] = 0.0f;
        }
        for (uint32_t c = lane; c < nchunk; c += 32u) {
            const uint4    q  = qn;
            const uint32_t s2 = sn;
            const uint32_t cn = c + 32u;
            if (cn < nchunk) {
                qn = __ldcs(&wr[cn]);
                sn = __ldcs(&sr[cn]);
            } else if (row_next < vocab) {
                qn = __ldcs(reinterpret_cast<const uint4*>(wq + uint64_t(row_next) * q_stride) + lane);
                sn = __ldcs(reinterpret_cast<const uint16_t*>(sb + uint64_t(row_next) * sb_stride) + lane);
            }
            uint32_t h_sb0, h_sb1;
            hs_nvfp4_dequant_scales(s2, h_sb0, h_sb1);
            const uint32_t qp[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
            for (uint32_t qtr = 0u; qtr < 4u; ++qtr) {
                float wf[8];
                hs_nvfp4_dequant8_q(qp[qtr], (qtr < 2u) ? h_sb0 : h_sb1, wf);
                uint32_t si = hs_x16_slot(c, qtr); // 32-bit SMEM unit index of slot b (advanced by nx4 per slot)
#pragma unroll
                for (uint32_t b = 0u; b < kB; ++b) {
                    if (kExact || b < B) { // kExact: compile-time true (no predicate); else block-uniform
                        float xf[8];
                        qw4_unpack8(xs[si], xf);
                        float a = (qtr < 2u) ? acc0[b] : acc1[b]; // compile-time indices (fully unrolled)
#pragma unroll
                        for (uint32_t j = 0u; j < 8u; ++j) {
                            a = hs_fma(wf[j], xf[j], a);
                        }
                        if (qtr < 2u) {
                            acc0[b] = a;
                        } else {
                            acc1[b] = a;
                        }
                    }
                    si += nx4;
                }
            }
        }
        const float rscale = __ldg(&s_row[row]);
#pragma unroll
        for (uint32_t b = 0u; b < kB; ++b) {
            if (kExact || b < B) {
                const float sum = hs_warp_sum(hs_add(acc0[b], acc1[b]));
                if (lane == 0u) {
                    const float              a        = hs_mul(rscale, sum);
                    approx[uint64_t(b) * vocab + row] = a;
                    const unsigned long long k        = qw4_hs_pack(a, row);
                    if (k > warp_best[warp][b]) {
                        warp_best[warp][b] = k;
                    }
                }
            }
        }
    }
}

__launch_bounds__(512, 1)
__global__ void qw4_head_screen_pass1_nvfp4_b16_v17(const Qw4BatchCtrl* ctrl, const uint8_t* wq, const uint8_t* sb,
                                                    const float* s_row, const uint16_t* x, float* approx,
                                                    Qw4HeadScreenWork* work_arr, uint32_t batch_bucket, uint32_t vocab,
                                                    uint32_t dim) {
    static_assert(kHsB16V17Threads == 512u, "launch bounds below assume 512 threads");
    extern __shared__ float hs_draft_xs[];
    __shared__ unsigned long long warp_best[kHsB16V17Warps][kHsB16V17Bucket];
    const uint32_t B = qw4_minu(ctrl->active_count, qw4_minu(batch_bucket, kHsB16V17Bucket));
    if (B == 0u) {
        return; // block-uniform, before any barrier
    }
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    // Stage x[0..B-1] once per block (host: dynamic SMEM == batch_bucket * D * 2 >= B * D * 2), same swizzle as v0.12.
    const uint32_t nx4 = dim >> 3;
    const uint4*   x4  = reinterpret_cast<const uint4*>(x);
    uint4*         xs  = reinterpret_cast<uint4*>(hs_draft_xs);
    for (uint32_t b = 0u; b < B; ++b) {
        const uint4* xr = x4 + uint64_t(b) * nx4;
        uint4*       sr = xs + b * nx4;
        for (uint32_t u = tid; u < nx4; u += kHsB16V17Threads) {
            sr[hs_x16_slot(u >> 2, u & 3u)] = __ldg(&xr[u]);
        }
    }
    if (lane == 0u) {
#pragma unroll
        for (uint32_t b = 0u; b < kHsB16V17Bucket; ++b) {
            warp_best[warp][b] = 0ull;
        }
    }
    __syncthreads(); // x staging + warp_best init visible to every warp

    if (B == kHsB16V17Bucket) { // block-uniform
        hs_nvfp4_b16_v17_rows<true>(wq, sb, s_row, xs, approx, warp_best, B, vocab, dim, warp, lane);
    } else {
        hs_nvfp4_b16_v17_rows<false>(wq, sb, s_row, xs, approx, warp_best, B, vocab, dim, warp, lane);
    }

    __syncthreads();
    if (tid < B) {
        unsigned long long best = warp_best[0][tid];
#pragma unroll
        for (uint32_t w = 1u; w < kHsB16V17Warps; ++w) {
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

// qw4_head_screen_draft_nvfp4_pass. Grid min(ceil(n_rows / 8), kDraftNvfp4MaxBlocks) x 256, dynamic SMEM
// D floats (swizzled float4 layout: conflict-free LDS.128 across a warp). Warp per row (grid-stride); lane handles
// one 32-element chunk (one uint4 of codes + 2 block-scale bytes, streamed via __ldcs, quarter-decoded by
// hs_nvfp4_dequant8_q) per iteration, overlapping chunk-0 __ldcs prefetches across persistent row steps.
// v0.9 shortlist: warps iterate VIRTUAL indices idx in [0, n_rows) mapped to
//   row = (idx < head_n) ? idx : tail_base + (idx - head_n)
// Full vocabulary: n_rows = head_n = V. Shortlist: n_rows = N + kDraftShortlistTailRows, head_n = N,
// tail_base = V - kDraftShortlistTailRows. Keys always carry the REAL row id (ties -> lowest real token id).
// v24 explicit (head, tail) ranges (qw4_draft_scan_plan) reuse the same map: head-only => n_rows = head_n = H,
// tail-only => head_n = 0, tail_base = V - T; the plan never produces overlapping ranges.
//
// v0.19 MTP_CONF_DEPTH (kTop2 = true; kTop2 = false keeps exactly the v0.18 loads / reduction / writes): every lane-0
// additionally keeps the best DISTINCT-row runner-up key; blocks write their top-2 (partial[b], partial2[b]). Zero
// extra weight / activation reads. Each virtual index is visited by exactly one warp of the grid and maps to a unique
// real row ([0, head_n) and [tail_base, V) are disjoint), so all keys are distinct and every key is > 0 (the low word
// is ~row != 0, the order key of NaN is the -inf key): key 0 is a safe "none" sentinel, and the global top-2 is the
// top-2 of the per-block top-2 lists (a max-reduction over exact integer keys: grid / order independent, BITWISE).
struct Qw4HsTop2 {
    unsigned long long k1; // best
    unsigned long long k2; // best distinct-row runner-up (0 => none)
};

__device__ __forceinline__ void qw4_hs_top2_push(Qw4HsTop2& t, unsigned long long k) {
    if (k > t.k1) {
        t.k2 = t.k1;
        t.k1 = k;
    } else if (k > t.k2) {
        t.k2 = k;
    }
}

// Body of qw4_head_screen_draft_nvfp4_pass (shared verbatim with the v0.20 fused kernel): every block ends with thread
// 0 writing partial[blockIdx.x] (+ partial2[blockIdx.x] for kTop2). `warp_best` is the caller's __shared__ array of
// kTop2 ? 16 : 8 keys; `hs_draft_xs` the dynamic x staging (dim floats).
template <bool kTop2>
__device__ __forceinline__ void qw4_hs_draft_pass_body(const uint8_t* wq, const uint8_t* sb, const float* s_row,
                                                       const uint16_t* x, unsigned long long* partial,
                                                       unsigned long long* partial2, uint32_t n_rows, uint32_t head_n,
                                                       uint32_t tail_base, uint32_t dim, float* hs_draft_xs,
                                                       unsigned long long* warp_best) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    const uint32_t  nf4 = dim >> 2;
    float4*         ds  = reinterpret_cast<float4*>(hs_draft_xs);
    const uint32_t* x32 = reinterpret_cast<const uint32_t*>(x);
    for (uint32_t i = tid; i < nf4; i += 256u) {
        const uint32_t lo = __ldg(&x32[2u * i]);
        const uint32_t hi = __ldg(&x32[2u * i + 1u]);
        ds[hs_f32_slot(i >> 3, i & 7u)] =
            make_float4(__uint_as_float(lo << 16), __uint_as_float(lo & 0xFFFF0000u),
                        __uint_as_float(hi << 16), __uint_as_float(hi & 0xFFFF0000u));
    }
    __syncthreads();

    const float4*      df         = reinterpret_cast<const float4*>(hs_draft_xs);
    const uint32_t     nchunk     = dim >> 5;
    const uint64_t     q_stride   = uint64_t(dim >> 1);
    const uint64_t     sb_stride  = uint64_t(dim >> 4);
    const uint32_t     idx_step   = gridDim.x * 8u;
    const uint32_t     idx0       = blockIdx.x * 8u + warp;
    Qw4HsTop2          local{0ull, 0ull}; // .k2 is only maintained by the kTop2 instantiation

    uint4    qn = make_uint4(0u, 0u, 0u, 0u);
    uint32_t sn = 0u;
    if (idx0 < n_rows && lane < nchunk) {
        const uint32_t row0 = (idx0 < head_n) ? idx0 : tail_base + (idx0 - head_n);
        qn = __ldcs(reinterpret_cast<const uint4*>(wq + uint64_t(row0) * q_stride) + lane);
        sn = __ldcs(reinterpret_cast<const uint16_t*>(sb + uint64_t(row0) * sb_stride) + lane);
    }

    for (uint32_t idx = idx0; idx < n_rows; idx += idx_step) {
        const uint32_t  row      = (idx < head_n) ? idx : tail_base + (idx - head_n);
        const uint32_t  idx_next = idx + idx_step;
        const uint4*    wr       = reinterpret_cast<const uint4*>(wq + uint64_t(row) * q_stride);
        const uint16_t* sr       = reinterpret_cast<const uint16_t*>(sb + uint64_t(row) * sb_stride);
        float           acc      = 0.0f;
        for (uint32_t c = lane; c < nchunk; c += 32u) {
            const uint4    q  = qn;
            const uint32_t s2 = sn;
            const uint32_t cn = c + 32u;
            if (cn < nchunk) {
                qn = __ldcs(&wr[cn]);
                sn = __ldcs(&sr[cn]);
            } else if (idx_next < n_rows) {
                const uint32_t row_next = (idx_next < head_n) ? idx_next : tail_base + (idx_next - head_n);
                qn = __ldcs(reinterpret_cast<const uint4*>(wq + uint64_t(row_next) * q_stride) + lane);
                sn = __ldcs(reinterpret_cast<const uint16_t*>(sb + uint64_t(row_next) * sb_stride) + lane);
            }
            uint32_t h_sb0, h_sb1;
            hs_nvfp4_dequant_scales(s2, h_sb0, h_sb1);
            const uint32_t qp[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
            for (uint32_t qtr = 0u; qtr < 4u; ++qtr) {
                float wf[8];
                hs_nvfp4_dequant8_q(qp[qtr], (qtr < 2u) ? h_sb0 : h_sb1, wf);
                const float4 lo = df[hs_f32_slot(c, 2u * qtr)];
                const float4 hi = df[hs_f32_slot(c, 2u * qtr + 1u)];
                acc             = fmaf(wf[0], lo.x, acc);
                acc             = fmaf(wf[1], lo.y, acc);
                acc             = fmaf(wf[2], lo.z, acc);
                acc             = fmaf(wf[3], lo.w, acc);
                acc             = fmaf(wf[4], hi.x, acc);
                acc             = fmaf(wf[5], hi.y, acc);
                acc             = fmaf(wf[6], hi.z, acc);
                acc             = fmaf(wf[7], hi.w, acc);
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc += __shfl_xor_sync(kQw4FullMask, acc, off);
        }
        if (lane == 0u) {
            const unsigned long long k = qw4_hs_pack(acc * __ldg(&s_row[row]), row);
            if constexpr (kTop2) {
                qw4_hs_top2_push(local, k);
            } else if (k > local.k1) {
                local.k1 = k;
            }
        }
    }

    if (lane == 0u) {
        warp_best[warp] = local.k1;
        if constexpr (kTop2) {
            warp_best[8u + warp] = local.k2;
        }
    }
    __syncthreads();
    if (tid == 0u) {
        if constexpr (kTop2) {
            Qw4HsTop2 t{0ull, 0ull};
#pragma unroll
            for (uint32_t w = 0u; w < 16u; ++w) {
                qw4_hs_top2_push(t, warp_best[w]); // distinct keys (or 0, which never displaces anything)
            }
            partial[blockIdx.x]  = t.k1;
            partial2[blockIdx.x] = t.k2;
        } else {
            unsigned long long best = warp_best[0];
#pragma unroll
            for (uint32_t w = 1u; w < 8u; ++w) {
                if (warp_best[w] > best) {
                    best = warp_best[w];
                }
            }
            partial[blockIdx.x] = best;
        }
    }
}

template <bool kTop2>
__global__ void qw4_head_screen_draft_nvfp4_pass(const uint8_t* wq, const uint8_t* sb, const float* s_row,
                                                 const uint16_t* x, unsigned long long* partial,
                                                 unsigned long long* partial2, uint32_t n_rows, uint32_t head_n,
                                                 uint32_t tail_base, uint32_t dim) {
    extern __shared__ float hs_draft_xs[];
    __shared__ unsigned long long warp_best[kTop2 ? 16 : 8]; // [8 + w]: warp w's runner-up (kTop2 only)
    qw4_hs_draft_pass_body<kTop2>(wq, sb, s_row, x, partial, partial2, n_rows, head_n, tail_base, dim, hs_draft_xs,
                                  warp_best);
}

// Partial-key load of the final reduction: plain (v0.19 two-kernel path, the pass kernel's writes are visible across
// the launch boundary) or L2-coherent `__ldcg` (v0.20 fused path: written by OTHER blocks of the same launch, ordered
// by __threadfence() + the done-counter ticket; never served from a stale L1 line). Same 64-bit values either way.
template <bool kL2>
__device__ __forceinline__ unsigned long long qw4_hs_draft_ld(const unsigned long long* p) {
    if constexpr (kL2) {
        return __ldcg(p);
    } else {
        return *p;
    }
}

// v24 TP2_HEADSCREEN: the scan's rank-local Qw4DraftTop2 record from its global top-2 keys (key 0 => none; keys are
// distinct, so k2 != 0 implies a DISTINCT runner-up row, whose logit equals v1 on an intra-scan tie). Integer-only
// decode (qw4_hs_unpack_*): identical under any math flags.
__device__ __forceinline__ void qw4_hs_draft_write_top2(Qw4DraftTop2* out, unsigned long long k1,
                                                        unsigned long long k2) {
    Qw4DraftTop2 r;
    r.v1    = k1 != 0ull ? qw4_hs_unpack_logit(k1) : __uint_as_float(0xFF800000u);
    r.id1   = k1 != 0ull ? qw4_hs_unpack_row(k1) : kQw4DraftTop2NoId;
    r.v2    = k2 != 0ull ? qw4_hs_unpack_logit(k2) : __uint_as_float(0xFF800000u);
    r.flags = (k1 != 0ull ? kQw4DraftTop2HasTop1 : 0u) | (k2 != 0ull ? kQw4DraftTop2HasRunnerUp : 0u);
    *out    = r;
}

// Body of qw4_head_screen_draft_nvfp4_final (256 threads; shared with the v0.20 fused kernel's last block).
// v24: out_top2 (kTop2 only; nullptr => not written) receives the Qw4DraftTop2 record of the same keys.
template <bool kTop2, bool kL2>
__device__ __forceinline__ void qw4_hs_draft_final_body(const unsigned long long* partial,
                                                        const unsigned long long* partial2, uint32_t n_partial,
                                                        int32_t* out_token, float* out_margin, Qw4DraftTop2* out_top2,
                                                        unsigned long long* warp_best) {
    Qw4HsTop2 t{0ull, 0ull};
    for (uint32_t i = threadIdx.x; i < n_partial; i += 256u) {
        if constexpr (kTop2) {
            qw4_hs_top2_push(t, qw4_hs_draft_ld<kL2>(partial + i));
            qw4_hs_top2_push(t, qw4_hs_draft_ld<kL2>(partial2 + i));
        } else {
            const unsigned long long k = qw4_hs_draft_ld<kL2>(partial + i);
            if (k > t.k1) {
                t.k1 = k;
            }
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const unsigned long long o1 = __shfl_xor_sync(kQw4FullMask, t.k1, off);
        if constexpr (kTop2) {
            const unsigned long long o2 = __shfl_xor_sync(kQw4FullMask, t.k2, off);
            // Lanes i and i ^ off hold top-2 lists of DISJOINT partial sets => the merge is the union's top-2.
            qw4_hs_top2_push(t, o1);
            qw4_hs_top2_push(t, o2);
        } else if (o1 > t.k1) {
            t.k1 = o1;
        }
    }
    if ((threadIdx.x & 31u) == 0u) {
        warp_best[threadIdx.x >> 5] = t.k1;
        if constexpr (kTop2) {
            warp_best[8u + (threadIdx.x >> 5)] = t.k2;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        if constexpr (kTop2) {
            Qw4HsTop2 g{0ull, 0ull};
#pragma unroll
            for (uint32_t w = 0u; w < 16u; ++w) {
                qw4_hs_top2_push(g, warp_best[w]);
            }
            *out_token = g.k1 == 0ull ? 0 : static_cast<int32_t>(qw4_hs_unpack_row(g.k1));
            if (out_margin != nullptr) {
                *out_margin = (g.k2 == 0ull) ? __int_as_float(0x7F800000)
                                             : qw4_hs_unpack_logit(g.k1) - qw4_hs_unpack_logit(g.k2);
            }
            if (out_top2 != nullptr) {
                qw4_hs_draft_write_top2(out_top2, g.k1, g.k2);
            }
        } else {
            unsigned long long b = warp_best[0];
#pragma unroll
            for (uint32_t w = 1u; w < 8u; ++w) {
                if (warp_best[w] > b) {
                    b = warp_best[w];
                }
            }
            *out_token = b == 0ull ? 0 : static_cast<int32_t>(qw4_hs_unpack_row(b));
        }
    }
}

// qw4_head_screen_draft_nvfp4_final. Grid 1 x 256: argmax over the `n_partial` per-block keys -> out_token[0].
// kTop2 (v0.19 MTP_CONF_DEPTH): also merges the per-block runner-ups (partial2) into the global distinct-row top-2 and
// writes out_margin[0] = logit(top-1) - logit(runner-up) (FP32, >= 0 for finite logits; +inf when there is no
// runner-up, i.e. a 1-row scan; NaN-keyed rows rank as -inf, so inf - inf may yield NaN: consumers must sanitize,
// see mtp_margin_milli). out_token is BITWISE the kTop2 = false result (same top-1 key).
template <bool kTop2>
__global__ void qw4_head_screen_draft_nvfp4_final(const unsigned long long* partial,
                                                  const unsigned long long* partial2, uint32_t n_partial,
                                                  int32_t* out_token, float* out_margin, Qw4DraftTop2* out_top2) {
    __shared__ unsigned long long warp_best[kTop2 ? 16 : 8]; // [8 + w]: warp w's runner-up (kTop2 only)
    qw4_hs_draft_final_body<kTop2, false>(partial, partial2, n_partial, out_token, out_margin, out_top2, warp_best);
}

// v0.20 MTP_DRAFT_V2 (rollback STATOR_NO_V20_MTP_DRAFT_V2=1 => the two kernels above): pass + final in ONE launch.
// Every block runs the unchanged pass body (same rows, same per-row fmaf order, same per-block top-1 / top-2 keys in
// partial / partial2), then thread 0 publishes its keys (__threadfence) and takes a ticket from `done` (a u32 in the
// draft_partial tail slot, zero at build time). The block drawing the LAST ticket (gridDim.x - 1) runs the unchanged
// final body over all gridDim.x partial lists (L2-coherent loads) and resets `done` to 0 (self-cleaning: every later
// launch / CUDA-graph replay starts from 0; no block ever waits on another, so co-residency is never required).
// The reduction is a max over exact, distinct integer keys => token and margin are BITWISE the two-kernel result.
template <bool kTop2>
__global__ void qw4_head_screen_draft_nvfp4_fused(const uint8_t* wq, const uint8_t* sb, const float* s_row,
                                                  const uint16_t* x, unsigned long long* partial,
                                                  unsigned long long* partial2, unsigned int* done, uint32_t n_rows,
                                                  uint32_t head_n, uint32_t tail_base, uint32_t dim,
                                                  int32_t* out_token, float* out_margin, Qw4DraftTop2* out_top2) {
    extern __shared__ float       hs_draft_xs[];
    __shared__ unsigned long long warp_best[kTop2 ? 16 : 8];
    __shared__ unsigned int       s_last;
    qw4_hs_draft_pass_body<kTop2>(wq, sb, s_row, x, partial, partial2, n_rows, head_n, tail_base, dim, hs_draft_xs,
                                  warp_best);
    if (threadIdx.x == 0u) {
        __threadfence(); // this block's partial / partial2 stores are device-visible before its ticket
        const unsigned int ticket = atomicAdd(done, 1u);
        s_last                    = (ticket == gridDim.x - 1u) ? 1u : 0u;
    }
    __syncthreads(); // also retires the pass body's last warp_best read before the final body reuses it
    if (s_last == 0u) {
        return; // block-uniform
    }
    __threadfence(); // the last ticket observed every other block's fenced partial stores
    qw4_hs_draft_final_body<kTop2, true>(partial, partial2, gridDim.x, out_token, out_margin, out_top2, warp_best);
    if (threadIdx.x == 0u) {
        *done = 0u; // all gridDim.x tickets drawn: reset for the next launch / graph replay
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
    return Status::Err(ErrorCode::BackendError, std::string(what) + ": " + cudaGetErrorString(e));
}

inline cudaStream_t hs_raw(CudaStream& s) noexcept { return static_cast<cudaStream_t>(s.raw_stream()); }

// ---- v0.12 fast Tier-1 NVFP4 screening ----------------------------------------------------------------------------
// Read on EVERY launcher call (never cached; frozen into a captured graph at record time like every other HeadScreen
// flag). STATOR_NO_V12_HEADSCREEN_FAST=1 restores the v0.8/v0.9 pass1_nvfp4{,_batch} kernels and launch geometry.
inline bool hs_env_flag_set(const char* name) noexcept { return qw4_env_flag_set(name); }
inline bool hs_v12_fast_enabled() noexcept { return !hs_env_flag_set("STATOR_NO_V12_HEADSCREEN_FAST"); }
// v0.17 (read on EVERY launcher call via std::getenv, never cached): STATOR_NO_V17_HS_B16=1 restores the v0.12 256-thread
// bucket-16 Tier-1 kernel and drops the dispatch-time prewarm.
inline bool hs_v17_b16_enabled() noexcept { return !hs_env_flag_set("STATOR_NO_V17_HS_B16"); }
// v0.21 Wave 2 (read on EVERY launcher call via std::getenv, never cached; frozen into a captured graph at record time
// like every other HeadScreen flag): STATOR_NO_V20_HEAD_VERIFY_V2=1 restores the v0.12 batch_v12<2|4|8> Tier-1 kernel
// for batch buckets 1..8 (approx / approx_best_key BITWISE identical either way).
inline bool hs_v20_head_verify_enabled() noexcept { return !hs_env_flag_set("STATOR_NO_V20_HEAD_VERIFY_V2"); }
// v0.21 HEAD_R1_V2 (read on EVERY launcher call via std::getenv, never cached; frozen into a captured graph at record
// time like every other HeadScreen flag): STATOR_NO_V21_HEAD_R1_V2=1 restores qw4_head_screen_pass1_nvfp4_v12 for the
// c = 1 Tier-1 pass (approx / approx_best_key BITWISE identical either way). Only consulted when the v0.12 path is on.
inline bool hs_v21_head_r1_enabled() noexcept { return !hs_env_flag_set("STATOR_NO_V21_HEAD_R1_V2"); }

constexpr uint32_t kHsXsOptIn       = 65536u;      // 16 rows * 2048 cols * 2 B (BF16 x staging, bucket 16)
constexpr uint64_t kHsDefaultSmem   = 48u * 1024u; // static + dynamic SMEM available without any opt-in
constexpr int      kHsMaxCachedDevs = 16;
constexpr uint32_t kHsVarC1         = 1u;   // occupancy-cache variant: qw4_head_screen_pass1_nvfp4_v12
constexpr uint32_t kHsVarBatchBase  = 100u; // + kBucket: qw4_head_screen_pass1_nvfp4_batch_v12<kBucket>
constexpr uint32_t kHsVarB16V17     = 200u; // qw4_head_screen_pass1_nvfp4_b16_v17 (512 threads)
constexpr uint32_t kHsVarDraftTop1  = 300u; // v0.19: qw4_head_screen_draft_nvfp4_pass<false>
constexpr uint32_t kHsVarDraftTop2  = 301u; // v0.19: qw4_head_screen_draft_nvfp4_pass<true>
constexpr uint32_t kHsVarDraftFusedTop1 = 302u; // v0.20: qw4_head_screen_draft_nvfp4_fused<false>
constexpr uint32_t kHsVarDraftFusedTop2 = 303u; // v0.20: qw4_head_screen_draft_nvfp4_fused<true>
static_assert(kHsVarDraftTop1 > kHsVarB16V17 && kHsVarDraftTop1 > kHsVarBatchBase + kMaxHeadScreenBatch &&
                  kHsVarDraftTop2 != kHsVarDraftTop1 && kHsVarDraftFusedTop1 > kHsVarDraftTop2 &&
                  kHsVarDraftFusedTop2 > kHsVarDraftFusedTop1,
              "occupancy-cache variant ids must not collide");
constexpr uint32_t kHsVarBatchV20Base = 400u; // v0.21: + kR: qw4_head_screen_pass1_nvfp4_batch_v20<kR>
static_assert(kHsVarBatchV20Base > kHsVarDraftFusedTop2 && kHsVarBatchV20Base + detail::kHsV20MaxR < 1000u &&
                  detail::kHsV20MaxR <= kMaxHeadScreenBatch,
              "v0.21 occupancy-cache variant ids must not collide");
constexpr uint32_t kHsVarC1V21 = 500u; // v0.21 HEAD_R1_V2: qw4_head_screen_pass1_nvfp4_v21
static_assert(kHsVarC1V21 > kHsVarBatchV20Base + detail::kHsV20MaxR, "v0.21 HEAD_R1_V2 occupancy-cache variant id");

std::atomic<uint32_t> g_hs_xs_cap_plus_one[kHsMaxCachedDevs]{}; // 0 = not armed, else accepted cap + 1

bool hs_current_device(int* dev) noexcept {
    if (cudaGetDevice(dev) != cudaSuccess || *dev < 0) {
        (void)cudaGetLastError();
        return false;
    }
    return true;
}

// True only when `stream` is provably NOT capturing (unknown => false: no attribute / occupancy calls, no caching).
bool hs_stream_uncaptured(cudaStream_t stream) noexcept {
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    const cudaError_t       ce     = cudaStreamIsCapturing(stream, &cap_st);
    if (ce != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    return cap_st == cudaStreamCaptureStatusNone;
}

// Requests the 64 KiB dynamic-SMEM opt-in for one kernel and returns min(cap, its ACCEPTED dynamic limit): a refused
// opt-in reads back the default limit minus the kernel's static SMEM, so a launch is never sized beyond what the driver
// accepts (no cudaErrorInvalidValue).
template <typename F> uint32_t hs_arm_opt_in(F* fn, uint32_t cap) noexcept {
    if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kHsXsOptIn)) !=
        cudaSuccess) {
        (void)cudaGetLastError(); // refused (e.g. < 64 KiB opt-in SMEM): keep the default limit
    }
    cudaFuncAttributes fa{};
    uint32_t           c = 0u;
    if (cudaFuncGetAttributes(&fa, fn) == cudaSuccess) {
        c = fa.maxDynamicSharedSizeBytes > 0 ? static_cast<uint32_t>(fa.maxDynamicSharedSizeBytes) : 0u;
    } else {
        (void)cudaGetLastError();
    }
    return c < cap ? c : cap;
}

// Accepted dynamic-SMEM cap (bytes) shared by every qw4_head_screen_pass1_nvfp4_batch_v12<kBucket> on the current
// device (minimum over the 4 instantiations + the v0.17 512-thread bucket-16 kernel). Armed once per device on an UNCAPTURED stream (head_screen_build_draft_nvfp4
// prewarm, or the first uncaptured launch); afterwards a lock-free atomic load after cudaGetDevice (capture-safe). A
// cold call on a capturing stream returns 0 WITHOUT caching (=> default-SMEM staging or the __ldg path).
uint32_t hs_xs_dyn_cap(cudaStream_t stream) noexcept {
    int dev = -1;
    if (!hs_current_device(&dev)) {
        return 0u;
    }
    if (dev < kHsMaxCachedDevs) {
        const uint32_t cached = g_hs_xs_cap_plus_one[dev].load(std::memory_order_acquire);
        if (cached != 0u) {
            return cached - 1u;
        }
    }
    if (!hs_stream_uncaptured(stream)) {
        return 0u;
    }
    uint32_t cap = kHsXsOptIn;
    cap          = hs_arm_opt_in(detail::qw4_head_screen_pass1_nvfp4_batch_v12<2u>, cap);
    cap          = hs_arm_opt_in(detail::qw4_head_screen_pass1_nvfp4_batch_v12<4u>, cap);
    cap          = hs_arm_opt_in(detail::qw4_head_screen_pass1_nvfp4_batch_v12<8u>, cap);
    cap          = hs_arm_opt_in(detail::qw4_head_screen_pass1_nvfp4_batch_v12<16u>, cap);
    cap          = hs_arm_opt_in(detail::qw4_head_screen_pass1_nvfp4_b16_v17, cap); // v0.17: same 64 KiB opt-in
    if (dev < kHsMaxCachedDevs) {
        g_hs_xs_cap_plus_one[dev].store(cap + 1u, std::memory_order_release);
    }
    return cap;
}

// Co-resident block budget (blocks/SM x SMs at `threads` threads (256; v0.17 bucket-16 kernel: 512), `smem` dynamic
// bytes) per (device, variant, smem); every variant id has exactly one block size.
// Returns -1 when unknown (query failed, or cold on a capturing stream: no queries during capture, nothing cached),
// 0 when the configuration cannot be resident at all, else the budget. Sizing a persistent grid-stride grid to the
// budget avoids a partial second wave (e.g. bucket 16 with 64 KiB staging fits 1 block/SM, not the v0.9 4).
struct HsOccEntry {
    int      dev;
    uint32_t variant;
    uint32_t smem;
    uint32_t blocks;
};
constexpr uint32_t kHsOccSlots = 256u;
std::mutex         g_hs_occ_mu;
HsOccEntry         g_hs_occ[kHsOccSlots]{};
uint32_t           g_hs_occ_n = 0u;

template <typename F>
int64_t hs_resident_blocks(F* fn, uint32_t variant, uint32_t smem, cudaStream_t stream, int threads = 256) noexcept {
    int dev = -1;
    if (!hs_current_device(&dev)) {
        return -1;
    }
    {
        std::lock_guard<std::mutex> lk(g_hs_occ_mu);
        for (uint32_t i = 0u; i < g_hs_occ_n; ++i) {
            const HsOccEntry& e = g_hs_occ[i];
            if (e.dev == dev && e.variant == variant && e.smem == smem) {
                return static_cast<int64_t>(e.blocks);
            }
        }
    }
    if (!hs_stream_uncaptured(stream)) {
        return -1;
    }
    int per_sm = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, fn, threads, static_cast<size_t>(smem)) != cudaSuccess) {
        (void)cudaGetLastError();
        return -1;
    }
    int sms = 0;
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sms <= 0) {
        (void)cudaGetLastError();
        return -1;
    }
    const uint32_t blocks = per_sm > 0 ? static_cast<uint32_t>(per_sm) * static_cast<uint32_t>(sms) : 0u;
    {
        std::lock_guard<std::mutex> lk(g_hs_occ_mu);
        if (g_hs_occ_n < kHsOccSlots) {
            g_hs_occ[g_hs_occ_n++] = HsOccEntry{dev, variant, smem, blocks};
        }
    }
    return static_cast<int64_t>(blocks);
}

// Grid of a persistent warp-per-row screening pass: min(legacy, resident budget) when the budget is known.
inline uint32_t hs_fit_grid(uint32_t legacy, int64_t resident) noexcept {
    return (resident > 0 && resident < static_cast<int64_t>(legacy)) ? static_cast<uint32_t>(resident) : legacy;
}

inline uint32_t hs_c1_v12_grid(cudaStream_t cs, uint32_t V, uint32_t D) noexcept {
    const uint32_t legacy = std::min<uint32_t>((V + 7u) / 8u, 288u);
    return hs_fit_grid(legacy, hs_resident_blocks(detail::qw4_head_screen_pass1_nvfp4_v12, kHsVarC1,
                                                  D * static_cast<uint32_t>(sizeof(float)), cs));
}

// v0.21 HEAD_R1_V2 launch plan of qw4_head_screen_pass1_nvfp4_v21 (the flag is NOT read here): eligible iff V > 0,
// D % 64 == 0 (4-byte scale words per row), D <= kHsV21MaxDim (<= 2 chunks per lane), the block-scale base is 4-byte
// aligned and the configuration can be resident. Grid: min(ceil(V / 8), co-resident budget) when the budget is known
// (cached per (device, D) by the uncaptured build-time / dispatch prewarm), else the v0.12 legacy min(ceil(V / 8), 288).
// Returns 0 => not eligible (the caller keeps v12).
uint32_t hs_plan_c1_v21(cudaStream_t cs, uint32_t V, uint32_t D, const void* sb) noexcept {
    if (V == 0u || D == 0u || (D % 64u) != 0u || D > detail::kHsV21MaxDim ||
        (reinterpret_cast<uintptr_t>(sb) & 3u) != 0u) {
        return 0u;
    }
    const uint32_t all = (V + 7u) / 8u;
    const int64_t  r   = hs_resident_blocks(detail::qw4_head_screen_pass1_nvfp4_v21, kHsVarC1V21,
                                            D * static_cast<uint32_t>(sizeof(float)), cs);
    if (r == 0) {
        return 0u; // cannot be resident => v12
    }
    return (r > 0) ? static_cast<uint32_t>(std::min<int64_t>(r, static_cast<int64_t>(all)))
                   : std::min<uint32_t>(all, 288u);
}

// v0.19 MTP_DRAFT_FAST: grid of qw4_head_screen_draft_nvfp4_pass<top2> over n_rows virtual rows. Legacy (fit = false,
// the v0.18 geometry): min(ceil(n_rows / 8), kDraftNvfp4MaxBlocks) -- e.g. 768 blocks for the 33,280-row shortlist,
// i.e. ~2.7 waves at 6 x 256-thread blocks / SM on 48 SMs with a 2/3-full tail wave. fit = true: clamped to the
// co-resident budget (blocks/SM x SMs, queried once per (device, variant, D) on an UNCAPTURED stream: the build-time
// prewarm, so CUDA-graph captures only hit the cache; cold + capturing => the legacy grid). Every row's dot product
// is computed by one warp in a fixed lane order and the block / final reductions are max-reductions over exact
// integer keys, so token AND margin are BITWISE independent of the grid.
// v0.20 `fused`: the same geometry for qw4_head_screen_draft_nvfp4_fused<top2> (its own occupancy-cache variant; the
// grid never exceeds kDraftNvfp4MaxBlocks, so the partial lists and the done-ticket count always fit).
inline uint32_t hs_draft_grid(cudaStream_t cs, uint32_t n_rows, uint32_t D, bool top2, bool fit,
                              bool fused = false) noexcept {
    const uint32_t legacy = std::min<uint32_t>((n_rows + 7u) / 8u, kDraftNvfp4MaxBlocks);
    if (!fit) {
        return legacy;
    }
    const uint32_t smem = D * static_cast<uint32_t>(sizeof(float));
    int64_t        r    = -1;
    if (fused) {
        r = top2 ? hs_resident_blocks(detail::qw4_head_screen_draft_nvfp4_fused<true>, kHsVarDraftFusedTop2, smem, cs)
                 : hs_resident_blocks(detail::qw4_head_screen_draft_nvfp4_fused<false>, kHsVarDraftFusedTop1, smem, cs);
    } else {
        r = top2 ? hs_resident_blocks(detail::qw4_head_screen_draft_nvfp4_pass<true>, kHsVarDraftTop2, smem, cs)
                 : hs_resident_blocks(detail::qw4_head_screen_draft_nvfp4_pass<false>, kHsVarDraftTop1, smem, cs);
    }
    return hs_fit_grid(legacy, r);
}

struct HsBatchPlan {
    uint32_t xs_bytes = 0u; // dynamic SMEM bytes (== batch_bucket * D * 2) or 0 => __ldg path
    uint32_t grid     = 1u;
};

// Launch plan of qw4_head_screen_pass1_nvfp4_batch_v12<kB> for `batch_bucket` (<= kB) live-capable rows:
//   * B*D*2 + static warp_best <= 48 KiB          => default-SMEM staging (no opt-in needed);
//   * else B*D*2 <= accepted opt-in cap            => opt-in staging (cap is what cudaFuncGetAttributes reported);
//   * else (refused / cold capture / D too large)  => xs_bytes = 0, __ldg path (bit-identical results).
// The dynamic size therefore NEVER exceeds the accepted limit (no cudaErrorInvalidValue at launch / graph replay).
template <uint32_t kB>
HsBatchPlan hs_plan_nvfp4_batch_v12(cudaStream_t cs, uint32_t batch_bucket, uint32_t V, uint32_t D) noexcept {
    auto* const    fn       = detail::qw4_head_screen_pass1_nvfp4_batch_v12<kB>;
    const uint32_t legacy   = std::min<uint32_t>((V + 7u) / 8u, (batch_bucket <= 2u) ? 288u : 192u);
    const uint64_t need     = uint64_t(batch_bucket) * D * 2u;
    const uint64_t static_b = uint64_t(8u) * kB * sizeof(unsigned long long);
    HsBatchPlan    p;
    if (need + static_b <= kHsDefaultSmem || need <= uint64_t(hs_xs_dyn_cap(cs))) {
        const uint32_t xs = static_cast<uint32_t>(need);
        const int64_t  r  = hs_resident_blocks(fn, kHsVarBatchBase + kB, xs, cs);
        if (r != 0) { // known budget, or unknown (cap already validated => launchable)
            p.xs_bytes = xs;
            p.grid     = hs_fit_grid(legacy, r);
            return p;
        }
        // r == 0: the staged configuration cannot be resident => fall through to the __ldg path.
    }
    p.xs_bytes = 0u;
    p.grid     = hs_fit_grid(legacy, hs_resident_blocks(fn, kHsVarBatchBase + kB, 0u, cs));
    return p;
}

template <uint32_t kB>
void hs_launch_nvfp4_batch_v12(cudaStream_t cs, const Qw4BatchCtrl* d_ctrl, const uint8_t* nwq, const uint8_t* nsb,
                               const float* nsr, const uint16_t* xp, float* approx, Qw4HeadScreenWork* work_arr,
                               uint32_t batch_bucket, uint32_t V, uint32_t D) noexcept {
    const HsBatchPlan p = hs_plan_nvfp4_batch_v12<kB>(cs, batch_bucket, V, D);
    detail::qw4_head_screen_pass1_nvfp4_batch_v12<kB><<<dim3(p.grid), dim3(256), p.xs_bytes, cs>>>(
        d_ctrl, nwq, nsb, nsr, xp, approx, work_arr, batch_bucket, V, D, p.xs_bytes);
}

// v0.21 launch plan of qw4_head_screen_pass1_nvfp4_batch_v20<kR> (batch_bucket == kR): eligible iff D % 32 == 0,
// D <= kHsV20MaxDim and the ALWAYS-staged kR * D * 2 bytes + static warp_best fit the default 48 KiB (no opt-in, so a
// cold capture can never freeze an __ldg fallback into a graph) and the configuration can be resident. xs_bytes == 0
// => not eligible (the caller keeps batch_v12). Grid: min(ceil(V / 8), co-resident budget) when the budget is known
// (cached per (device, kR, D) by the uncaptured build-time prewarm), else the batch_v12 legacy grid.
template <uint32_t kR>
HsBatchPlan hs_plan_nvfp4_batch_v20(cudaStream_t cs, uint32_t V, uint32_t D) noexcept {
    HsBatchPlan    p;
    const uint64_t need     = uint64_t(kR) * D * 2u;
    const uint64_t static_b = uint64_t(8u) * kR * sizeof(unsigned long long);
    p.xs_bytes              = 0u;
    p.grid                  = 0u;
    if (V == 0u || D == 0u || (D % 32u) != 0u || D > detail::kHsV20MaxDim || need + static_b > kHsDefaultSmem) {
        return p;
    }
    const int64_t r = hs_resident_blocks(detail::qw4_head_screen_pass1_nvfp4_batch_v20<kR>, kHsVarBatchV20Base + kR,
                                         static_cast<uint32_t>(need), cs);
    if (r == 0) {
        return p; // cannot be resident => batch_v12
    }
    const uint32_t all    = (V + 7u) / 8u;
    const uint32_t legacy = std::min<uint32_t>(all, (kR <= 2u) ? 288u : 192u);
    p.xs_bytes            = static_cast<uint32_t>(need);
    p.grid                = (r > 0) ? static_cast<uint32_t>(std::min<int64_t>(r, static_cast<int64_t>(all))) : legacy;
    return p;
}

template <uint32_t kR>
bool hs_try_launch_nvfp4_batch_v20(cudaStream_t cs, const Qw4BatchCtrl* d_ctrl, const uint8_t* nwq, const uint8_t* nsb,
                                   const float* nsr, const uint16_t* xp, float* approx, Qw4HeadScreenWork* work_arr,
                                   uint32_t V, uint32_t D) noexcept {
    const HsBatchPlan p = hs_plan_nvfp4_batch_v20<kR>(cs, V, D);
    if (p.xs_bytes == 0u) {
        return false;
    }
    detail::qw4_head_screen_pass1_nvfp4_batch_v20<kR><<<dim3(p.grid), dim3(256), p.xs_bytes, cs>>>(
        d_ctrl, nwq, nsb, nsr, xp, approx, work_arr, kR, V, D);
    return true;
}

// v0.21: true when batch_bucket (1..8) was launched on qw4_head_screen_pass1_nvfp4_batch_v20<batch_bucket> (launch
// errors are left to the caller's cudaGetLastError), false => nothing launched (the caller keeps batch_v12).
bool hs_launch_nvfp4_batch_v20(cudaStream_t cs, const Qw4BatchCtrl* d_ctrl, const uint8_t* nwq, const uint8_t* nsb,
                               const float* nsr, const uint16_t* xp, float* approx, Qw4HeadScreenWork* work_arr,
                               uint32_t batch_bucket, uint32_t V, uint32_t D) noexcept {
    switch (batch_bucket) {
        case 1u: return hs_try_launch_nvfp4_batch_v20<1u>(cs, d_ctrl, nwq, nsb, nsr, xp, approx, work_arr, V, D);
        case 2u: return hs_try_launch_nvfp4_batch_v20<2u>(cs, d_ctrl, nwq, nsb, nsr, xp, approx, work_arr, V, D);
        case 3u: return hs_try_launch_nvfp4_batch_v20<3u>(cs, d_ctrl, nwq, nsb, nsr, xp, approx, work_arr, V, D);
        case 4u: return hs_try_launch_nvfp4_batch_v20<4u>(cs, d_ctrl, nwq, nsb, nsr, xp, approx, work_arr, V, D);
        case 5u: return hs_try_launch_nvfp4_batch_v20<5u>(cs, d_ctrl, nwq, nsb, nsr, xp, approx, work_arr, V, D);
        case 6u: return hs_try_launch_nvfp4_batch_v20<6u>(cs, d_ctrl, nwq, nsb, nsr, xp, approx, work_arr, V, D);
        case 7u: return hs_try_launch_nvfp4_batch_v20<7u>(cs, d_ctrl, nwq, nsb, nsr, xp, approx, work_arr, V, D);
        case 8u: return hs_try_launch_nvfp4_batch_v20<8u>(cs, d_ctrl, nwq, nsb, nsr, xp, approx, work_arr, V, D);
        default: return false;
    }
}

// v0.21: whether batch_bucket would take batch_v20 (eligibility only; the flag is read by the caller) + its grid.
bool hs_v20_plan_for(cudaStream_t cs, uint32_t batch_bucket, uint32_t V, uint32_t D, uint32_t* grid) noexcept {
    HsBatchPlan p;
    p.xs_bytes = 0u;
    switch (batch_bucket) {
        case 1u: p = hs_plan_nvfp4_batch_v20<1u>(cs, V, D); break;
        case 2u: p = hs_plan_nvfp4_batch_v20<2u>(cs, V, D); break;
        case 3u: p = hs_plan_nvfp4_batch_v20<3u>(cs, V, D); break;
        case 4u: p = hs_plan_nvfp4_batch_v20<4u>(cs, V, D); break;
        case 5u: p = hs_plan_nvfp4_batch_v20<5u>(cs, V, D); break;
        case 6u: p = hs_plan_nvfp4_batch_v20<6u>(cs, V, D); break;
        case 7u: p = hs_plan_nvfp4_batch_v20<7u>(cs, V, D); break;
        case 8u: p = hs_plan_nvfp4_batch_v20<8u>(cs, V, D); break;
        default: break;
    }
    if (grid != nullptr) {
        *grid = p.xs_bytes != 0u ? p.grid : 0u;
    }
    return p.xs_bytes != 0u;
}

// v0.17 launch plan of qw4_head_screen_pass1_nvfp4_b16_v17 (batch_bucket 9..16, 512 threads). The kernel ALWAYS stages
// x, so the plan is either staged (xs_bytes = batch_bucket * D * 2 within the default budget or the accepted opt-in
// cap, and the 512-thread configuration can be resident) or xs_bytes = 0 => the caller keeps the v0.12 256-thread
// kernel (bit-identical approx). Legacy grid min(ceil(V / 16), 192), clamped to the co-resident budget (1 block/SM).
HsBatchPlan hs_plan_nvfp4_b16_v17(cudaStream_t cs, uint32_t batch_bucket, uint32_t V, uint32_t D) noexcept {
    auto* const    fn       = detail::qw4_head_screen_pass1_nvfp4_b16_v17;
    const uint32_t legacy   = std::min<uint32_t>((V + detail::kHsB16V17Warps - 1u) / detail::kHsB16V17Warps, 192u);
    const uint64_t need     = uint64_t(batch_bucket) * D * 2u;
    const uint64_t static_b = uint64_t(detail::kHsB16V17Warps) * detail::kHsB16V17Bucket * sizeof(unsigned long long);
    HsBatchPlan    p;
    p.xs_bytes = 0u;
    p.grid     = legacy;
    if (need == 0u || (need + static_b > kHsDefaultSmem && need > uint64_t(hs_xs_dyn_cap(cs)))) {
        return p; // refused / cold capture / D too large => v0.12 kernel
    }
    const uint32_t xs = static_cast<uint32_t>(need);
    const int64_t  r  = hs_resident_blocks(fn, kHsVarB16V17, xs, cs, static_cast<int>(detail::kHsB16V17Threads));
    if (r == 0) {
        return p; // cannot be resident at 512 threads => v0.12 kernel
    }
    p.xs_bytes = xs; // known budget, or unknown (cap validated => launchable)
    p.grid     = hs_fit_grid(legacy, r);
    return p;
}

// Startup prewarm on an UNCAPTURED stream: arms the opt-in cap and fills the occupancy cache for the c = 1 pass and
// every batch_bucket 1..16 at this (V, D) (v0.17: + the 512-thread bucket-16 kernel for 9..16), so later CUDA-graph
// captures only perform cache lookups. Pure performance: any failure here just leaves the lazy / legacy paths in place.
void hs_v12_prewarm(cudaStream_t cs, uint32_t V, uint32_t D) noexcept {
    (void)hs_xs_dyn_cap(cs);
    (void)hs_c1_v12_grid(cs, V, D);
    // v0.21 HEAD_R1_V2: the c = 1 v21 budget at D (a 4-byte aligned dummy scale base: only V / D gate the query).
    (void)hs_plan_c1_v21(cs, V, D, nullptr);
    // v0.19 MTP_DRAFT_FAST: both draft-pass instantiations' co-resident budgets at D (independent of n_rows).
    (void)hs_draft_grid(cs, V, D, false, true);
    (void)hs_draft_grid(cs, V, D, true, true);
    // v0.20 MTP_DRAFT_V2: the fused single-launch instantiations (captured graphs then only hit the cache).
    (void)hs_draft_grid(cs, V, D, false, true, true);
    (void)hs_draft_grid(cs, V, D, true, true, true);
    for (uint32_t bb = 1u; bb <= kMaxHeadScreenBatch; ++bb) {
        // v0.21 HEAD_VERIFY_V2: the exact-R batch_v20<bb> budgets (bb 1..8; independent of the flag's state).
        (void)hs_v20_plan_for(cs, bb, V, D, nullptr);
        if (bb <= 2u) {
            (void)hs_plan_nvfp4_batch_v12<2u>(cs, bb, V, D);
        } else if (bb <= 4u) {
            (void)hs_plan_nvfp4_batch_v12<4u>(cs, bb, V, D);
        } else if (bb <= 8u) {
            (void)hs_plan_nvfp4_batch_v12<8u>(cs, bb, V, D);
        } else {
            (void)hs_plan_nvfp4_batch_v12<16u>(cs, bb, V, D);
            (void)hs_plan_nvfp4_b16_v17(cs, bb, V, D);
        }
    }
}

// v0.17 dispatch-time prewarm: the build-time prewarm (head_screen_build_draft_nvfp4) may have run on another device,
// before a cache reset, or never armed the v0.17 kernel; a bucket-16 plan made cold on a capturing stream would freeze
// the __ldg path into the graph. Every batched launcher call therefore re-runs hs_v12_prewarm once per (device, D) on
// the first UNCAPTURED call (afterwards: cudaGetDevice + one atomic load, capture-safe). Cold + capturing => no-op.
std::atomic<uint32_t> g_hs_v17_prewarm_d_plus_one[kHsMaxCachedDevs]{};

void hs_v17_dispatch_prewarm(cudaStream_t cs, uint32_t V, uint32_t D) noexcept {
    int dev = -1;
    if (!hs_current_device(&dev) || dev >= kHsMaxCachedDevs) {
        return;
    }
    if (g_hs_v17_prewarm_d_plus_one[dev].load(std::memory_order_acquire) == D + 1u) {
        return;
    }
    if (!hs_stream_uncaptured(cs)) {
        return;
    }
    hs_v12_prewarm(cs, V, D);
    g_hs_v17_prewarm_d_plus_one[dev].store(D + 1u, std::memory_order_release);
}

// Tier-1 batched NVFP4 screening pass of qw4_head_screen_batch (writes approx [B, V] + work_arr[b].approx_best_key;
// every flag read here, per call). *kernel: 20 = batch_v20 (v0.21), 17 = b16_v17, 12 = batch_v12, 9 = v0.8/v0.9.
Status hs_tier1_nvfp4_batch(cudaStream_t cs, const HeadScreenState& st, const Qw4BatchCtrl* d_ctrl,
                            const uint16_t* xp, float* approx, Qw4HeadScreenWork* work_arr, uint32_t batch_bucket,
                            uint32_t V, uint32_t D, uint32_t* kernel) {
    const uint8_t* nwq = st.draft_w_q.view().dev_ptr<const uint8_t>();
    const uint8_t* nsb = st.draft_sb.view().dev_ptr<const uint8_t>();
    const float*   nsr = st.draft_s_row.view().dev_ptr<const float>();
    cudaError_t    e   = cudaSuccess;
    if (hs_v12_fast_enabled()) {
        // v0.21 HEAD_VERIFY_V2 (STATOR_NO_V20_HEAD_VERIFY_V2 rollback): exact-R batch_v20 for buckets 1..8 when eligible.
        if (batch_bucket <= detail::kHsV20MaxR && hs_v20_head_verify_enabled() &&
            hs_launch_nvfp4_batch_v20(cs, d_ctrl, nwq, nsb, nsr, xp, approx, work_arr, batch_bucket, V, D)) {
            *kernel = 20u;
            e       = cudaGetLastError();
            if (e != cudaSuccess) return hs_cuda_fail(e, "qw4_head_screen_pass1_nvfp4_batch_v20");
            return Status::Ok();
        }
        // v0.12: BF16 x staging for EVERY bucket (default SMEM, 64 KiB opt-in, or __ldg; see hs_plan_nvfp4_batch_v12),
        // 2-accumulator ILP, grid clamped to the co-resident block budget.
        *kernel = 12u;
        if (batch_bucket <= 2u) {
            hs_launch_nvfp4_batch_v12<2u>(cs, d_ctrl, nwq, nsb, nsr, xp, approx, work_arr, batch_bucket, V, D);
        } else if (batch_bucket <= 4u) {
            hs_launch_nvfp4_batch_v12<4u>(cs, d_ctrl, nwq, nsb, nsr, xp, approx, work_arr, batch_bucket, V, D);
        } else if (batch_bucket <= 8u) {
            hs_launch_nvfp4_batch_v12<8u>(cs, d_ctrl, nwq, nsb, nsr, xp, approx, work_arr, batch_bucket, V, D);
        } else if (hs_v17_b16_enabled()) {
            // v0.17: 512-thread bucket-16 kernel on the shared staged x (bit-identical approx); the v0.12 kernel
            // whenever the staged 512-thread plan is not launchable.
            hs_v17_dispatch_prewarm(cs, V, D);
            const HsBatchPlan p17 = hs_plan_nvfp4_b16_v17(cs, batch_bucket, V, D);
            if (p17.xs_bytes != 0u) {
                *kernel = 17u;
                detail::qw4_head_screen_pass1_nvfp4_b16_v17<<<dim3(p17.grid), dim3(detail::kHsB16V17Threads),
                                                              p17.xs_bytes, cs>>>(d_ctrl, nwq, nsb, nsr, xp, approx,
                                                                                  work_arr, batch_bucket, V, D);
                e = cudaGetLastError();
                if (e != cudaSuccess) return hs_cuda_fail(e, "qw4_head_screen_pass1_nvfp4_b16_v17");
            } else {
                hs_launch_nvfp4_batch_v12<16u>(cs, d_ctrl, nwq, nsb, nsr, xp, approx, work_arr, batch_bucket, V, D);
            }
        } else {
            hs_launch_nvfp4_batch_v12<16u>(cs, d_ctrl, nwq, nsb, nsr, xp, approx, work_arr, batch_bucket, V, D);
        }
        e = cudaGetLastError();
        if (e != cudaSuccess) return hs_cuda_fail(e, "qw4_head_screen_pass1_nvfp4_batch_v12");
        return Status::Ok();
    }
    // Buckets <= 4: stage x[0..bucket-1] in swizzled dynamic SMEM when it fits the default 48 KiB budget
    // alongside the static warp_best[8][4] table (sized on the capture-time bucket >= any live active_count).
    *kernel              = 9u;
    const uint32_t g1_nv = std::min<uint32_t>((V + 7u) / 8u, (batch_bucket <= 2u) ? 288u : 192u);
    uint32_t       xs_bytes = 0u;
    if (batch_bucket <= 4u) {
        const uint64_t need     = uint64_t(batch_bucket) * D * sizeof(float);
        const uint64_t static_b = uint64_t(8u) * 4u * sizeof(unsigned long long);
        if (need + static_b <= 48u * 1024u) {
            xs_bytes = static_cast<uint32_t>(need);
        }
    }
    if (batch_bucket <= 2u) {
        detail::qw4_head_screen_pass1_nvfp4_batch<2u><<<dim3(g1_nv), dim3(256), xs_bytes, cs>>>(
            d_ctrl, nwq, nsb, nsr, xp, approx, work_arr, batch_bucket, V, D, xs_bytes);
    } else if (batch_bucket <= 4u) {
        detail::qw4_head_screen_pass1_nvfp4_batch<4u><<<dim3(g1_nv), dim3(256), xs_bytes, cs>>>(
            d_ctrl, nwq, nsb, nsr, xp, approx, work_arr, batch_bucket, V, D, xs_bytes);
    } else if (batch_bucket <= 8u) {
        detail::qw4_head_screen_pass1_nvfp4_batch<8u><<<dim3(g1_nv), dim3(256), 0, cs>>>(
            d_ctrl, nwq, nsb, nsr, xp, approx, work_arr, batch_bucket, V, D, 0u);
    } else {
        detail::qw4_head_screen_pass1_nvfp4_batch<16u><<<dim3(g1_nv), dim3(256), 0, cs>>>(
            d_ctrl, nwq, nsb, nsr, xp, approx, work_arr, batch_bucket, V, D, 0u);
    }
    e = cudaGetLastError();
    if (e != cudaSuccess) return hs_cuda_fail(e, "qw4_head_screen_pass1_nvfp4_batch");
    return Status::Ok();
}

// Tier-1 c = 1 NVFP4 screening pass of qw4_head_screen_candidates (writes approx [V] + work->approx_best_key; every
// flag read here, per call). *kernel: 21 = v21 (v0.21 HEAD_R1_V2), 12 = v12, 8 = v0.8. D * 4 <= 48 KiB (caller-checked).
Status hs_tier1_nvfp4_c1(cudaStream_t cs, const HeadScreenState& st, const uint16_t* xp, float* approx,
                         Qw4HeadScreenWork* work, uint32_t V, uint32_t D, uint32_t* kernel) {
    const uint8_t* nwq  = st.draft_w_q.view().dev_ptr<const uint8_t>();
    const uint8_t* nsb  = st.draft_sb.view().dev_ptr<const uint8_t>();
    const float*   nsr  = st.draft_s_row.view().dev_ptr<const float>();
    const size_t   smem = size_t(D) * sizeof(float);
    cudaError_t    e    = cudaSuccess;
    if (hs_v12_fast_enabled()) {
        // v0.21 HEAD_R1_V2 (STATOR_NO_V21_HEAD_R1_V2 rollback): whole-row prefetch + coalesced scale words when eligible.
        const uint32_t g21 = hs_v21_head_r1_enabled() ? hs_plan_c1_v21(cs, V, D, nsb) : 0u;
        if (g21 != 0u) {
            *kernel = 21u;
            detail::qw4_head_screen_pass1_nvfp4_v21<<<dim3(g21), dim3(256), smem, cs>>>(nwq, nsb, nsr, xp, approx, work,
                                                                                        V, D);
            e = cudaGetLastError();
            if (e != cudaSuccess) return hs_cuda_fail(e, "qw4_head_screen_pass1_nvfp4_v21");
            return Status::Ok();
        }
        // v0.12: 2-accumulator ILP, grid clamped to the co-resident block budget.
        *kernel = 12u;
        detail::qw4_head_screen_pass1_nvfp4_v12<<<dim3(hs_c1_v12_grid(cs, V, D)), dim3(256), smem, cs>>>(
            nwq, nsb, nsr, xp, approx, work, V, D);
        e = cudaGetLastError();
        if (e != cudaSuccess) return hs_cuda_fail(e, "qw4_head_screen_pass1_nvfp4_v12");
        return Status::Ok();
    }
    *kernel              = 8u;
    const uint32_t g1_nv = std::min<uint32_t>((V + 7u) / 8u, 288u);
    detail::qw4_head_screen_pass1_nvfp4<<<dim3(g1_nv), dim3(256), smem, cs>>>(nwq, nsb, nsr, xp, approx, work, V, D);
    e = cudaGetLastError();
    if (e != cudaSuccess) return hs_cuda_fail(e, "qw4_head_screen_pass1_nvfp4");
    return Status::Ok();
}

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

    const bool         screen    = head_screen_enabled(); // env read at record time (frozen into a captured graph)
    const bool         use_nvfp4 = screen && st.draft_valid() && st.draft_vocab == V && st.draft_dim == D &&
                                   nvfp4_head_screen_enabled();
    Qw4HeadScreenWork* work      = st.work.view().dev_ptr<Qw4HeadScreenWork>();
    const uint16_t*    w         = lm_head.dev_ptr<const uint16_t>();
    const uint16_t*    xp        = x.dev_ptr<const uint16_t>();
    const cudaStream_t cs        = hs_raw(s);

    detail::qw4_head_screen_prep<<<dim3(1), dim3(256), 0, cs>>>(work, xp, D, screen ? 0u : 1u);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return hs_cuda_fail(e, "qw4_head_screen_prep");

    if (use_nvfp4) {
        const uint32_t g1    = std::min<uint32_t>((V + 7u) / 8u, 4096u);
        const size_t   smem  = size_t(D) * sizeof(float);
        if (smem > 48u * 1024u) return hs_bad("qw4_head_screen_candidates: x staging exceeds 48 KiB");
        float* const approx = st.approx.view().dev_ptr<float>();

        // Tier 1: NVFP4 pass + exact threshold + 4-chunk exact candidate collection.
        uint32_t tier1_kernel = 0u;
        Status   t1           = hs_tier1_nvfp4_c1(cs, st, xp, approx, work, V, D, &tier1_kernel);
        if (!t1.ok()) return t1;

        Status r = detail::head_exact_best_launch(s.raw_stream(), w, xp, work, D, 0u);
        if (!r.ok()) return r;

        detail::qw4_head_screen_candidates_nvfp4<<<dim3((V + 255u) / 256u), dim3(256), 0, cs>>>(
            approx, st.draft_row_coeff4.view().dev_ptr<const float4>(), work, V);
        e = cudaGetLastError();
        if (e != cudaSuccess) return hs_cuda_fail(e, "qw4_head_screen_candidates_nvfp4");

        // Tier 2: zero-host-branch conditional FP8 fallback.
        detail::qw4_head_screen_prep_tier2<<<dim3(1), dim3(1), 0, cs>>>(work);
        e = cudaGetLastError();
        if (e != cudaSuccess) return hs_cuda_fail(e, "qw4_head_screen_prep_tier2");

        detail::qw4_head_screen_pass1<true><<<dim3(g1), dim3(256), 0, cs>>>(
            st.w_fp8.view().dev_ptr<const uint8_t>(), st.row_scale.view().dev_ptr<const float>(), xp, approx, work, V, D);
        e = cudaGetLastError();
        if (e != cudaSuccess) return hs_cuda_fail(e, "qw4_head_screen_pass1 (tier2)");

        r = detail::head_exact_best_launch(s.raw_stream(), w, xp, work, D, 1u);
        if (!r.ok()) return r;

        detail::qw4_head_screen_candidates<true><<<dim3((V + 255u) / 256u), dim3(256), 0, cs>>>(
            approx, st.row_coeff.view().dev_ptr<const float>(), work, V);
        e = cudaGetLastError();
        if (e != cudaSuccess) return hs_cuda_fail(e, "qw4_head_screen_candidates (tier2)");
    } else if (screen) {
        const uint32_t g1 = std::min<uint32_t>((V + 7u) / 8u, 4096u);
        detail::qw4_head_screen_pass1<false><<<dim3(g1), dim3(256), 0, cs>>>(
            st.w_fp8.view().dev_ptr<const uint8_t>(), st.row_scale.view().dev_ptr<const float>(), xp,
            st.approx.view().dev_ptr<float>(), work, V, D);
        e = cudaGetLastError();
        if (e != cudaSuccess) return hs_cuda_fail(e, "qw4_head_screen_pass1");

        Status r = detail::head_exact_best_launch(s.raw_stream(), w, xp, work, D, 0u);
        if (!r.ok()) return r;

        detail::qw4_head_screen_candidates<false><<<dim3((V + 255u) / 256u), dim3(256), 0, cs>>>(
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
                             const BufferView& out_tokens, const BufferView& out_logits) {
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
    // v24 TP2_HEADSCREEN: optional per-slot winning exact logits (validated before any launch).
    if (out_logits.valid() && (out_logits.size < uint64_t(batch_bucket) * 4u || (out_logits.dev_addr % 4u) != 0u)) {
        return hs_bad("qw4_head_screen_batch: out_logits view too small / not 4-byte aligned");
    }

    const bool         screen    = head_screen_enabled(); // env read at record time (frozen into a captured graph)
    const bool         use_nvfp4 = screen && st.draft_valid() && st.draft_vocab == V && st.draft_dim == D &&
                                   nvfp4_head_screen_enabled();
    Qw4HeadScreenWork* work_arr  = st.batch_work.view().dev_ptr<Qw4HeadScreenWork>();
    const uint16_t*    w         = lm_head.dev_ptr<const uint16_t>();
    const uint16_t*    xp        = x.dev_ptr<const uint16_t>();
    const cudaStream_t cs        = hs_raw(s);

    detail::qw4_head_screen_prep_batch<<<dim3(batch_bucket), dim3(256), 0, cs>>>(
        d_ctrl, work_arr, xp, batch_bucket, D, screen ? 0u : 1u);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return hs_cuda_fail(e, "qw4_head_screen_prep_batch");

    if (use_nvfp4) {
        const uint32_t g1     = std::min<uint32_t>((V + 7u) / 8u, 4096u);
        float* const   approx = st.batch_approx.view().dev_ptr<float>();

        // Tier 1: NVFP4 pass + exact threshold + 4-chunk exact candidate collection.
        uint32_t t1_kernel = 0u;
        Status   r = hs_tier1_nvfp4_batch(cs, st, d_ctrl, xp, approx, work_arr, batch_bucket, V, D, &t1_kernel);
        if (!r.ok()) return r;

        r = detail::head_exact_best_batch_launch(s.raw_stream(), d_ctrl, w, xp, work_arr, batch_bucket, D, 0u);
        if (!r.ok()) return r;

        detail::qw4_head_screen_candidates_nvfp4_batch<<<dim3((V + 255u) / 256u, batch_bucket), dim3(256), 0, cs>>>(
            d_ctrl, approx, st.draft_row_coeff4.view().dev_ptr<const float4>(), work_arr, batch_bucket, V);
        e = cudaGetLastError();
        if (e != cudaSuccess) return hs_cuda_fail(e, "qw4_head_screen_candidates_nvfp4_batch");

        // Tier 2: zero-host-branch conditional FP8 fallback per live slot.
        detail::qw4_head_screen_prep_tier2_batch<<<dim3(batch_bucket), dim3(1), 0, cs>>>(d_ctrl, work_arr,
                                                                                          batch_bucket);
        e = cudaGetLastError();
        if (e != cudaSuccess) return hs_cuda_fail(e, "qw4_head_screen_prep_tier2_batch");

        const uint8_t* wq = st.w_fp8.view().dev_ptr<const uint8_t>();
        const float*   sc = st.row_scale.view().dev_ptr<const float>();
        if (batch_bucket <= 2u) {
            detail::qw4_head_screen_pass1_batch<2u, true><<<dim3(g1), dim3(256), 0, cs>>>(
                d_ctrl, wq, sc, xp, approx, work_arr, batch_bucket, V, D);
        } else if (batch_bucket <= 4u) {
            detail::qw4_head_screen_pass1_batch<4u, true><<<dim3(g1), dim3(256), 0, cs>>>(
                d_ctrl, wq, sc, xp, approx, work_arr, batch_bucket, V, D);
        } else if (batch_bucket <= 8u) {
            detail::qw4_head_screen_pass1_batch<8u, true><<<dim3(g1), dim3(256), 0, cs>>>(
                d_ctrl, wq, sc, xp, approx, work_arr, batch_bucket, V, D);
        } else {
            detail::qw4_head_screen_pass1_batch<16u, true><<<dim3(g1), dim3(256), 0, cs>>>(
                d_ctrl, wq, sc, xp, approx, work_arr, batch_bucket, V, D);
        }
        e = cudaGetLastError();
        if (e != cudaSuccess) return hs_cuda_fail(e, "qw4_head_screen_pass1_batch (tier2)");

        r = detail::head_exact_best_batch_launch(s.raw_stream(), d_ctrl, w, xp, work_arr, batch_bucket, D, 1u);
        if (!r.ok()) return r;

        detail::qw4_head_screen_candidates_batch<true><<<dim3((V + 255u) / 256u, batch_bucket), dim3(256), 0, cs>>>(
            d_ctrl, approx, st.row_coeff.view().dev_ptr<const float>(), work_arr, batch_bucket, V);
        e = cudaGetLastError();
        if (e != cudaSuccess) return hs_cuda_fail(e, "qw4_head_screen_candidates_batch (tier2)");
    } else if (screen) {
        const uint32_t g1     = std::min<uint32_t>((V + 7u) / 8u, 4096u);
        const uint8_t* wq     = st.w_fp8.view().dev_ptr<const uint8_t>();
        const float*   sc     = st.row_scale.view().dev_ptr<const float>();
        float*         approx = st.batch_approx.view().dev_ptr<float>();
        if (batch_bucket <= 2u) {
            detail::qw4_head_screen_pass1_batch<2u, false><<<dim3(g1), dim3(256), 0, cs>>>(
                d_ctrl, wq, sc, xp, approx, work_arr, batch_bucket, V, D);
        } else if (batch_bucket <= 4u) {
            detail::qw4_head_screen_pass1_batch<4u, false><<<dim3(g1), dim3(256), 0, cs>>>(
                d_ctrl, wq, sc, xp, approx, work_arr, batch_bucket, V, D);
        } else if (batch_bucket <= 8u) {
            detail::qw4_head_screen_pass1_batch<8u, false><<<dim3(g1), dim3(256), 0, cs>>>(
                d_ctrl, wq, sc, xp, approx, work_arr, batch_bucket, V, D);
        } else {
            detail::qw4_head_screen_pass1_batch<16u, false><<<dim3(g1), dim3(256), 0, cs>>>(
                d_ctrl, wq, sc, xp, approx, work_arr, batch_bucket, V, D);
        }
        e = cudaGetLastError();
        if (e != cudaSuccess) return hs_cuda_fail(e, "qw4_head_screen_pass1_batch");

        Status r = detail::head_exact_best_batch_launch(s.raw_stream(), d_ctrl, w, xp, work_arr, batch_bucket, D, 0u);
        if (!r.ok()) return r;

        detail::qw4_head_screen_candidates_batch<false><<<dim3((V + 255u) / 256u, batch_bucket), dim3(256), 0, cs>>>(
            d_ctrl, st.batch_approx.view().dev_ptr<const float>(), st.row_coeff.view().dev_ptr<const float>(),
            work_arr, batch_bucket, V);
        e = cudaGetLastError();
        if (e != cudaSuccess) return hs_cuda_fail(e, "qw4_head_screen_candidates_batch");
    }

    Status r = detail::head_exact_verify_batch_launch(s.raw_stream(), d_ctrl, w, xp, work_arr, batch_bucket, V, D);
    if (!r.ok()) return r;

    detail::qw4_head_screen_finalize_batch<<<dim3(1u, batch_bucket), dim3(1), 0, cs>>>(
        d_ctrl, work_arr, batch_bucket, out_tokens.dev_ptr<int32_t>(),
        out_logits.valid() ? out_logits.dev_ptr<float>() : nullptr);
    e = cudaGetLastError();
    if (e != cudaSuccess) return hs_cuda_fail(e, "qw4_head_screen_finalize_batch");
    return Status::Ok();
}

Status head_screen_build_draft_nvfp4(CudaDevice& dev, CudaStream& s, const BufferView& lm_head, uint32_t vocab,
                                     uint32_t dim, HeadScreenState* st) {
    if (st == nullptr) return hs_bad("head_screen_build_draft_nvfp4: null state");
    if (vocab == 0 || dim == 0 || (dim % 32u) != 0 || dim > kHeadScreenMaxDim) {
        return hs_bad("head_screen_build_draft_nvfp4: need V > 0, D % 32 == 0, D <= 8192");
    }
    if (!lm_head.valid() || lm_head.size < uint64_t(vocab) * dim * 2u || (lm_head.dev_addr % 16u) != 0u) {
        return hs_bad("head_screen_build_draft_nvfp4: lm_head view too small / not 16-byte aligned");
    }
    CudaBuffer wq, sb, srow, coeff4, partial;
    Status     r = dev.alloc_device(uint64_t(vocab) * (dim / 2u), 256, &wq);
    if (!r.ok()) return r;
    r = dev.alloc_device(uint64_t(vocab) * (dim / 16u), 256, &sb);
    if (!r.ok()) return r;
    r = dev.alloc_device(uint64_t(vocab) * 4u, 256, &srow);
    if (!r.ok()) return r;
    r = dev.alloc_device(uint64_t(vocab) * 16u, 256, &coeff4);
    if (!r.ok()) return r;
    // v0.19: + runner-up keys; v0.20: + the fused head's done-ticket slot.
    r = dev.alloc_device(kDraftNvfp4PartialBytes, 256, &partial);
    if (!r.ok()) return r;
    // v0.20 MTP_DRAFT_V2: the done-ticket counter must start at 0 (every fused launch leaves it at 0 again).
    cudaError_t e = cudaMemsetAsync(partial.view().dev_ptr<void>(), 0, size_t(kDraftNvfp4PartialBytes), hs_raw(s));
    if (e != cudaSuccess) return hs_cuda_fail(e, "cudaMemsetAsync(draft_partial)");

    detail::qw4_head_screen_draft_quant<<<dim3(vocab), dim3(256), 0, hs_raw(s)>>>(
        lm_head.dev_ptr<const uint16_t>(), wq.view().dev_ptr<uint8_t>(), sb.view().dev_ptr<uint8_t>(),
        srow.view().dev_ptr<float>(), coeff4.view().dev_ptr<float4>(), dim);
    e = cudaGetLastError();
    if (e != cudaSuccess) return hs_cuda_fail(e, "qw4_head_screen_draft_quant");
    r = s.synchronize();
    if (!r.ok()) return r;
    // v0.12: `s` was just synchronised outside any capture => arm the 64 KiB x-staging opt-in and the occupancy-derived
    // grids here (the HeadScreen prewarm), so CUDA-graph captures of the fast Tier-1 pass never need attribute calls.
    hs_v12_prewarm(hs_raw(s), vocab, dim);
    st->draft_w_q        = std::move(wq);
    st->draft_sb         = std::move(sb);
    st->draft_s_row      = std::move(srow);
    st->draft_row_coeff4 = std::move(coeff4);
    st->draft_partial    = std::move(partial);
    st->draft_vocab      = vocab;
    st->draft_dim        = dim;
    return Status::Ok();
}

Status qw4_head_screen_draft_nvfp4(CudaStream& s, const HeadScreenState& st, const BufferView& x,
                                   const BufferView& out_token, uint32_t shortlist_n, const BufferView& out_margin,
                                   bool fit_grid, bool fused_in, const BufferView& out_top2_view,
                                   uint32_t tail_rows) {
    if (!st.draft_valid()) return hs_bad("qw4_head_screen_draft_nvfp4: draft head not built");
    const uint32_t V = st.draft_vocab;
    const uint32_t D = st.draft_dim;
    if (!x.valid() || x.size < uint64_t(D) * 2u || (x.dev_addr % 16u) != 0u) {
        return hs_bad("qw4_head_screen_draft_nvfp4: x view too small / not 16-byte aligned");
    }
    if (!out_token.valid() || out_token.size < 4u) return hs_bad("qw4_head_screen_draft_nvfp4: out_token view too small");
    // v0.19: optional runner-up margin (BufferView{} => the v0.18 top-1 kernels, nothing else written).
    if (out_margin.valid() && (out_margin.size < 4u || (out_margin.dev_addr % 4u) != 0u)) {
        return hs_bad("qw4_head_screen_draft_nvfp4: out_margin view too small / not 4-byte aligned");
    }
    // v24 TP2_HEADSCREEN: optional rank-local top-2 record (also needs the top-2 kernels).
    if (out_top2_view.valid() &&
        (out_top2_view.size < sizeof(Qw4DraftTop2) || (out_top2_view.dev_addr % alignof(Qw4DraftTop2)) != 0u)) {
        return hs_bad("qw4_head_screen_draft_nvfp4: out_top2 view too small / not 16-byte aligned");
    }
    const bool top2 = out_margin.valid() || out_top2_view.valid();
    if (top2 && st.draft_partial.size < uint64_t(kDraftNvfp4PartialSlots) * 8u) {
        return hs_bad("qw4_head_screen_draft_nvfp4: draft_partial too small for the runner-up keys");
    }
    float* const        margin_p = out_margin.valid() ? out_margin.dev_ptr<float>() : nullptr;
    Qw4DraftTop2* const top2_p   = out_top2_view.valid() ? out_top2_view.dev_ptr<Qw4DraftTop2>() : nullptr;

    // v0.9 shortlist [0, N) U [V - kDraftShortlistTailRows, V) iff 0 < N and N + tail < V, else the full vocabulary
    // (tail_rows == kDraftScanLegacyTail); v24 explicit (head, tail) ranges otherwise. Every row at most once.
    const Qw4DraftScanPlan plan      = qw4_draft_scan_plan(V, shortlist_n, tail_rows);
    const uint32_t         n_rows    = plan.n_rows;
    const uint32_t         head_n    = plan.head_n;
    const uint32_t         tail_base = plan.tail_base;

    const cudaStream_t  cs       = hs_raw(s);
    unsigned long long* partial  = st.draft_partial.view().dev_ptr<unsigned long long>();
    unsigned long long* partial2 = top2 ? partial + kDraftNvfp4MaxBlocks : nullptr;
    // v0.20: the fused path needs the done-ticket tail slot (every head built by head_screen_build_draft_nvfp4 has it).
    const bool          fused    = fused_in && st.draft_partial.size >= kDraftNvfp4PartialBytes;
    const uint32_t      g        = hs_draft_grid(cs, n_rows, D, top2, fit_grid, fused);
    const size_t        smem     = size_t(D) * sizeof(float);
    if (smem > 48u * 1024u) return hs_bad("qw4_head_screen_draft_nvfp4: x staging exceeds 48 KiB");
    const uint8_t*  wq = st.draft_w_q.view().dev_ptr<const uint8_t>();
    const uint8_t*  sb = st.draft_sb.view().dev_ptr<const uint8_t>();
    const float*    sr = st.draft_s_row.view().dev_ptr<const float>();
    const uint16_t* xp = x.dev_ptr<const uint16_t>();
    if (fused) {
        // v0.20 MTP_DRAFT_V2: ONE launch (BITWISE == the pass + final pair below).
        unsigned int* done = reinterpret_cast<unsigned int*>(partial + kDraftNvfp4DoneSlot);
        if (top2) {
            detail::qw4_head_screen_draft_nvfp4_fused<true><<<dim3(g), dim3(256), smem, cs>>>(
                wq, sb, sr, xp, partial, partial2, done, n_rows, head_n, tail_base, D, out_token.dev_ptr<int32_t>(),
                margin_p, top2_p);
        } else {
            detail::qw4_head_screen_draft_nvfp4_fused<false><<<dim3(g), dim3(256), smem, cs>>>(
                wq, sb, sr, xp, partial, nullptr, done, n_rows, head_n, tail_base, D, out_token.dev_ptr<int32_t>(),
                nullptr, nullptr);
        }
        const cudaError_t fe = cudaGetLastError();
        if (fe != cudaSuccess) return hs_cuda_fail(fe, "qw4_head_screen_draft_nvfp4_fused");
        return Status::Ok();
    }
    if (top2) {
        detail::qw4_head_screen_draft_nvfp4_pass<true><<<dim3(g), dim3(256), smem, cs>>>(
            wq, sb, sr, xp, partial, partial2, n_rows, head_n, tail_base, D);
    } else {
        detail::qw4_head_screen_draft_nvfp4_pass<false><<<dim3(g), dim3(256), smem, cs>>>(
            wq, sb, sr, xp, partial, nullptr, n_rows, head_n, tail_base, D);
    }
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return hs_cuda_fail(e, "qw4_head_screen_draft_nvfp4_pass");
    if (top2) {
        detail::qw4_head_screen_draft_nvfp4_final<true><<<dim3(1), dim3(256), 0, cs>>>(
            partial, partial2, g, out_token.dev_ptr<int32_t>(), margin_p, top2_p);
    } else {
        detail::qw4_head_screen_draft_nvfp4_final<false><<<dim3(1), dim3(256), 0, cs>>>(
            partial, nullptr, g, out_token.dev_ptr<int32_t>(), nullptr, nullptr);
    }
    e = cudaGetLastError();
    if (e != cudaSuccess) return hs_cuda_fail(e, "qw4_head_screen_draft_nvfp4_final");
    return Status::Ok();
}

Status qw4_head_screen_draft_grid_for_test(const HeadScreenState& st, CudaStream& s, uint32_t shortlist_n,
                                           bool top2, bool fit_grid, uint32_t* grid, bool fused, uint32_t tail_rows) {
    if (grid == nullptr || !st.draft_valid()) return hs_bad("qw4_head_screen_draft_grid_for_test: bad arguments");
    const uint32_t n_rows = qw4_draft_scan_plan(st.draft_vocab, shortlist_n, tail_rows).n_rows;
    *grid                 = hs_draft_grid(hs_raw(s), n_rows, st.draft_dim, top2, fit_grid, fused);
    return Status::Ok();
}

Status head_screen_read_work(CudaStream& s, const HeadScreenState& st, Qw4HeadScreenWork* out) {
    if (out == nullptr || !st.valid()) return hs_bad("head_screen_read_work: bad arguments");
    Status r = s.copy_d2h_async(out, st.work.view(0, sizeof(Qw4HeadScreenWork)), sizeof(Qw4HeadScreenWork));
    if (!r.ok()) return r;
    return s.synchronize();
}

// Test-only (v0.17 `LOCAL: 0` / register-budget runtime evidence, declared by the property test that uses it):
// cudaFuncAttributes of qw4_head_screen_pass1_nvfp4_b16_v17 (localSizeBytes, numRegs, maxThreadsPerBlock).
Status head_screen_v17_b16_attrs_for_test(uint32_t* local_bytes, uint32_t* num_regs, uint32_t* max_threads) {
    cudaFuncAttributes fa{};
    const cudaError_t  e = cudaFuncGetAttributes(&fa, detail::qw4_head_screen_pass1_nvfp4_b16_v17);
    if (e != cudaSuccess) {
        (void)cudaGetLastError();
        return hs_cuda_fail(e, "cudaFuncGetAttributes(qw4_head_screen_pass1_nvfp4_b16_v17)");
    }
    if (local_bytes != nullptr) {
        *local_bytes = fa.localSizeBytes > 0xFFFFFFFFull ? 0xFFFFFFFFu : static_cast<uint32_t>(fa.localSizeBytes);
    }
    if (num_regs != nullptr) {
        *num_regs = fa.numRegs > 0 ? static_cast<uint32_t>(fa.numRegs) : 0u;
    }
    if (max_threads != nullptr) {
        *max_threads = fa.maxThreadsPerBlock > 0 ? static_cast<uint32_t>(fa.maxThreadsPerBlock) : 0u;
    }
    return Status::Ok();
}

// ---- v0.21 Wave 2 HEAD_VERIFY_V2 test-only hooks (declared by the property test that uses them) -----------------
namespace {

template <typename F>
void hs_probe_attrs(F* fn, const char* name, uint32_t* ml, uint32_t* mr, uint32_t* ms, uint32_t* n, Status* st) {
    if (!st->ok()) {
        return;
    }
    cudaFuncAttributes fa{};
    const cudaError_t  e = cudaFuncGetAttributes(&fa, fn);
    if (e != cudaSuccess) {
        (void)cudaGetLastError();
        *st = hs_cuda_fail(e, name);
        return;
    }
    const uint32_t lb = fa.localSizeBytes > 0xFFFFFFFFull ? 0xFFFFFFFFu : static_cast<uint32_t>(fa.localSizeBytes);
    const uint32_t rg = fa.numRegs > 0 ? static_cast<uint32_t>(fa.numRegs) : 0u;
    const uint32_t sm = fa.sharedSizeBytes > 0xFFFFFFFFull ? 0xFFFFFFFFu : static_cast<uint32_t>(fa.sharedSizeBytes);
    *ml               = lb > *ml ? lb : *ml;
    *mr               = rg > *mr ? rg : *mr;
    *ms               = sm > *ms ? sm : *ms;
    ++*n;
}

} // namespace

// cudaFuncAttributes of qw4_head_screen_pass1_nvfp4_batch_v20<1..8> (8 kernels): max localSizeBytes, max numRegs, max
// static sharedSizeBytes and how many were inspected.
Status head_screen_v20_verify_attrs_for_test(uint32_t* max_local, uint32_t* max_regs, uint32_t* max_static_smem,
                                             uint32_t* n_kernels) {
    uint32_t ml = 0u, mr = 0u, ms = 0u, n = 0u;
    Status   st = Status::Ok();
    hs_probe_attrs(detail::qw4_head_screen_pass1_nvfp4_batch_v20<1u>, "batch_v20<1>", &ml, &mr, &ms, &n, &st);
    hs_probe_attrs(detail::qw4_head_screen_pass1_nvfp4_batch_v20<2u>, "batch_v20<2>", &ml, &mr, &ms, &n, &st);
    hs_probe_attrs(detail::qw4_head_screen_pass1_nvfp4_batch_v20<3u>, "batch_v20<3>", &ml, &mr, &ms, &n, &st);
    hs_probe_attrs(detail::qw4_head_screen_pass1_nvfp4_batch_v20<4u>, "batch_v20<4>", &ml, &mr, &ms, &n, &st);
    hs_probe_attrs(detail::qw4_head_screen_pass1_nvfp4_batch_v20<5u>, "batch_v20<5>", &ml, &mr, &ms, &n, &st);
    hs_probe_attrs(detail::qw4_head_screen_pass1_nvfp4_batch_v20<6u>, "batch_v20<6>", &ml, &mr, &ms, &n, &st);
    hs_probe_attrs(detail::qw4_head_screen_pass1_nvfp4_batch_v20<7u>, "batch_v20<7>", &ml, &mr, &ms, &n, &st);
    hs_probe_attrs(detail::qw4_head_screen_pass1_nvfp4_batch_v20<8u>, "batch_v20<8>", &ml, &mr, &ms, &n, &st);
    if (max_local != nullptr) {
        *max_local = ml;
    }
    if (max_regs != nullptr) {
        *max_regs = mr;
    }
    if (max_static_smem != nullptr) {
        *max_static_smem = ms;
    }
    if (n_kernels != nullptr) {
        *n_kernels = n;
    }
    return st;
}

// Exactly the batched Tier-1 pass of qw4_head_screen_batch (prep_batch resets the live work slots, then the SAME
// hs_tier1_nvfp4_batch dispatch with the LIVE flags): writes st.batch_approx [B, V] and batch_work[b].approx_best_key
// only (no exact / candidate / Tier-2 stage). *kernel: 20 = batch_v20, 17 = b16_v17, 12 = batch_v12, 9 = v0.8/v0.9.
// Requires the NVFP4 head (head_screen_build + head_screen_build_draft_nvfp4 at the same V / D).
Status head_screen_pass1_batch_for_test(CudaStream& s, const HeadScreenState& st, const Qw4BatchCtrl* d_ctrl,
                                        const BufferView& x, uint32_t batch_bucket, uint32_t* kernel) {
    if (kernel == nullptr || d_ctrl == nullptr || !st.valid() || !st.draft_valid() || st.draft_vocab != st.vocab ||
        st.draft_dim != st.dim) {
        return hs_bad("head_screen_pass1_batch_for_test: bad arguments / NVFP4 head not built");
    }
    if (batch_bucket == 0u || batch_bucket > kMaxHeadScreenBatch) {
        return hs_bad("head_screen_pass1_batch_for_test: batch_bucket must be in 1..16");
    }
    const uint32_t V = st.vocab;
    const uint32_t D = st.dim;
    if (!x.valid() || x.size < uint64_t(batch_bucket) * D * 2u || (x.dev_addr % 16u) != 0u) {
        return hs_bad("head_screen_pass1_batch_for_test: x view too small / not 16-byte aligned");
    }
    const cudaStream_t cs       = hs_raw(s);
    Qw4HeadScreenWork* work_arr = st.batch_work.view().dev_ptr<Qw4HeadScreenWork>();
    const uint16_t*    xp       = x.dev_ptr<const uint16_t>();
    detail::qw4_head_screen_prep_batch<<<dim3(batch_bucket), dim3(256), 0, cs>>>(d_ctrl, work_arr, xp, batch_bucket, D,
                                                                                 0u);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return hs_cuda_fail(e, "qw4_head_screen_prep_batch");
    return hs_tier1_nvfp4_batch(cs, st, d_ctrl, xp, st.batch_approx.view().dev_ptr<float>(), work_arr, batch_bucket, V,
                                D, kernel);
}

// Eligibility (1) and grid of batch_v20<batch_bucket> at the state's (V, D) on `s` (the flag is NOT read here).
Status head_screen_v20_plan_for_test(CudaStream& s, const HeadScreenState& st, uint32_t batch_bucket,
                                     uint32_t* eligible, uint32_t* grid) {
    if (eligible == nullptr || st.vocab == 0u || st.dim == 0u) {
        return hs_bad("head_screen_v20_plan_for_test: bad arguments");
    }
    *eligible = hs_v20_plan_for(hs_raw(s), batch_bucket, st.vocab, st.dim, grid) ? 1u : 0u;
    return Status::Ok();
}

// ---- v0.21 HEAD_R1_V2 test-only hooks (declared by the property test that uses them) ------------------------------
// cudaFuncAttributes of qw4_head_screen_pass1_nvfp4_v21: localSizeBytes, numRegs, static sharedSizeBytes.
Status head_screen_v21_r1_attrs_for_test(uint32_t* local_bytes, uint32_t* num_regs, uint32_t* static_smem) {
    uint32_t ml = 0u, mr = 0u, ms = 0u, n = 0u;
    Status   st = Status::Ok();
    hs_probe_attrs(detail::qw4_head_screen_pass1_nvfp4_v21, "qw4_head_screen_pass1_nvfp4_v21", &ml, &mr, &ms, &n, &st);
    if (local_bytes != nullptr) {
        *local_bytes = ml;
    }
    if (num_regs != nullptr) {
        *num_regs = mr;
    }
    if (static_smem != nullptr) {
        *static_smem = ms;
    }
    return st;
}

// Exactly the c = 1 Tier-1 pass of qw4_head_screen_candidates (qw4_head_screen_prep resets the work slot, then the SAME
// hs_tier1_nvfp4_c1 dispatch with the LIVE flags): writes st.approx [V] and work->approx_best_key only (no exact /
// candidate / Tier-2 stage). *kernel: 21 = v21, 12 = v12, 8 = v0.8. Requires the NVFP4 head at the same V / D.
Status head_screen_pass1_c1_for_test(CudaStream& s, const HeadScreenState& st, const BufferView& x, uint32_t* kernel) {
    if (kernel == nullptr || !st.valid() || !st.draft_valid() || st.draft_vocab != st.vocab || st.draft_dim != st.dim) {
        return hs_bad("head_screen_pass1_c1_for_test: bad arguments / NVFP4 head not built");
    }
    const uint32_t V = st.vocab;
    const uint32_t D = st.dim;
    if (!x.valid() || x.size < uint64_t(D) * 2u || (x.dev_addr % 16u) != 0u) {
        return hs_bad("head_screen_pass1_c1_for_test: x view too small / not 16-byte aligned");
    }
    if (uint64_t(D) * sizeof(float) > 48u * 1024u) {
        return hs_bad("head_screen_pass1_c1_for_test: x staging exceeds 48 KiB");
    }
    const cudaStream_t cs   = hs_raw(s);
    Qw4HeadScreenWork* work = st.work.view().dev_ptr<Qw4HeadScreenWork>();
    const uint16_t*    xp   = x.dev_ptr<const uint16_t>();
    detail::qw4_head_screen_prep<<<dim3(1), dim3(256), 0, cs>>>(work, xp, D, 0u);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return hs_cuda_fail(e, "qw4_head_screen_prep");
    return hs_tier1_nvfp4_c1(cs, st, xp, st.approx.view().dev_ptr<float>(), work, V, D, kernel);
}

// Eligibility (1) and grid of the c = 1 v21 plan at the state's (V, D) on `s` (the flag is NOT read here).
Status head_screen_v21_r1_plan_for_test(CudaStream& s, const HeadScreenState& st, uint32_t* eligible, uint32_t* grid) {
    if (eligible == nullptr || !st.draft_valid()) {
        return hs_bad("head_screen_v21_r1_plan_for_test: bad arguments / NVFP4 head not built");
    }
    const uint32_t g = hs_plan_c1_v21(hs_raw(s), st.draft_vocab, st.draft_dim,
                                      st.draft_sb.view().dev_ptr<const uint8_t>());
    *eligible        = g != 0u ? 1u : 0u;
    if (grid != nullptr) {
        *grid = g;
    }
    return Status::Ok();
}

} // namespace stator::qwen4
