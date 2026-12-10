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
//
// v0.18 (rollback STATOR_NO_V18_HEAD_2BIT=1, read per launcher call): for c = 1 and batch buckets <= 4, Tier 1 starts
// with a 2-bit coarse pass (~0.29 B / weight incl. scales + bounds, ~149 MB at V = 248320, D = 2048), an exact threshold T2, and a provable
// prune (approx2 + coeff2 . ||x_c|| < T2); the NVFP4 pass then runs on the survivors only (bitwise the v0.12 approx for
// those rows; full scan when the survivor list overflows). See the v0.18 section for the bound and the 0-bit argument.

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
        s_chunk[hs_blk_chunk(d >> 4, nblk)] += xv * xv;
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
        s_chunk[hs_blk_chunk(d >> 4, nblk)] += xv * xv;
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
            se[chunk] += e0 * e0 + e1 * e1;
            sw[chunk] += w0 * w0 + w1 * w1;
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

// qw4_head_screen_pass1_nvfp4_batch_v12<kBucket>. Grid min(ceil(V / 8), 288|192, resident blocks) x 256.
// xs_bytes > 0 (any bucket, chosen by the host so that it never exceeds the accepted dynamic-SMEM limit): x[0..B-1] is
// staged ONCE per block as raw BF16 uint4 in the swizzled hs_x16_slot layout (B * D * 2 bytes: B = 8, D = 2048 =>
// 32 KiB default SMEM; B = 16 => 64 KiB opt-in). Otherwise (xs_bytes == 0 or B * D * 2 > xs_bytes) x is read via
// __ldg. Both paths unpack the SAME BF16 words to the SAME FP32 values in the SAME hs_fma order. Staging removes the
// v0.9 kBucket = 16 cliff, where every warp re-read the whole 64 KiB x block through L1 (thrashed by the streaming
// weights) for every vocabulary row.
//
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
        float           acc0[kBucket];
        float           acc1[kBucket];
#pragma unroll
        for (uint32_t b = 0u; b < kBucket; ++b) {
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
#pragma unroll
                for (uint32_t b = 0u; b < kBucket; ++b) {
                    if (b < B) {
                        uint4 xv;
                        if constexpr (kXs) {
                            xv = xsrc[b * nx4 + hs_x16_slot(c, qtr)]; // swizzled SMEM unit
                        } else {
                            xv = __ldg(&xsrc[uint64_t(b) * nx4 + ((c << 2) | qtr)]); // linear global unit
                        }
                        float xf[8];
                        qw4_unpack8(xv, xf);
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
                }
            }
        }
        const float rscale = __ldg(&s_row[row]);
#pragma unroll
        for (uint32_t b = 0u; b < kBucket; ++b) {
            if (b < B) {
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

template <uint32_t kBucket>
__launch_bounds__(256)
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

// ===================================================================================================================
// v0.18 lossless 2-bit coarse pre-screen (rollback STATOR_NO_V18_HEAD_2BIT=1, read per launcher call)
// ===================================================================================================================
//
// Quantisation (startup, qw4_head_screen_quant_2bit_v18): W2[v, d] = s2[v] * h[v, g] * c[v, d], g = d / 32,
// h = e4m3_satfinite(alpha * bmax_g / (3 * s2)) (alpha = 1 - k / 16, k = 0..7, minimal FP64 L2 error), c = 2q - 3 in
// {-3, -1, 1, 3}, s2 = max(amax_row / 1344, 1e-30). coeff2[v, c] = nextafter_up(1.002 (||E_c|| (1 + g) + 2 g ||W_c||)),
// E = W - W2 accumulated EXACTLY in FP64 (c * e4m3 * s2 fits 30 bits), per 4-chunk of 16-blocks (hs_blk_chunk, the
// x_l2_chunk partition), g = 1.01 (max(D, 32) + 6) 2^-24: the NVFP4 coeff4 formula.
//
// approx2 (qw4_head_screen_pass0_2bit_v18): per 64-element lane chunk, each 16-code word w feeds its own non-.ftz
// fma.rn chain S_w = sum c_e x_e (c_e built EXACTLY: f = 2^22 + q from bits, fma.rn(f, 2, -(2^23 + 3)) = 2q - 3), the
// two words of a 32-group are joined by add.rn, then acc_{0|1} = fma.rn(h_g, S_g, acc) (exact product inside the fma),
// acc0 + acc1, 5-level hs_warp_sum, mul.rn by s2. Every rounding sits on a path of depth <= 16 + 1 + D / 2048 + 1 + 1 +
// 5 + 1 <= D + 6 (D >= 64), so |approx2 - W2 . x| <= gamma_{D+6} sum |W2_d x_d| <= g sum_c ||W2_c|| ||x_c|| and with
// ||W2_c|| <= ||W_c|| + ||E_c|| the same Cauchy-Schwarz argument as coeff4 gives
//   |exact_fp32(v) - approx2(v)| <= sum_c coeff2[v, c] ||x_c||  (+ gradual-underflow slack, below).
// Underflow: every subnormal rounding adds <= 2^-150 absolutely; inner-chain errors are scaled by h <= 448, then all
// by s2 => uf(v) = 1.01 * s2 * (480 D + 128) * 2^-150 is added to the bound (matters only for huge-weight rows).
//
// Select (qw4_head_screen_select_2bit_v18) after T2 = exact FP32 logit of the 2-bit argmax row (the eager
// qw4_head_exact_best): row v survives for slot b iff any screening quantity is non-finite, v == approx_row, or
// !(ub < T2) with ub = approx2 + err + uf + 1e-6 |ub| + 1e-30 (FP64), or err >= 2 g 2^126 (its exact FP32 dot could
// overflow mid-sum, where the bound says nothing). A pruned row has exact(v) <= ub < T2 <= max
// exact logit: STRICTLY below a real row, so it can neither be the argmax nor tie with it (ties -> lowest id are
// therefore untouched). Pruned rows (no live slot keeps them) get approx[b, v] = -FLT_MAX in every live slot: the
// unchanged candidates_nvfp4 test then rejects them whenever T is finite (and admits them otherwise: conservative).
// Survivors are appended (warp-aggregated atomics, order irrelevant) to a list of capacity hs2_cap; slots whose T2
// was non-finite were already forced to the full exact fallback by qw4_head_exact_best and keep no rows.
//
// Survivor NVFP4 pass (qw4_head_screen_pass1_nvfp4_surv_v18<kB>): the exact hs_nvfp4_batch_v12_rows<kB, true>
// arithmetic (same BF16 SMEM words at hs_x16_slot, same dequant, same acc0 / acc1 fma.rn chains, same hs_add +
// hs_warp_sum + hs_mul) on the survivor rows only, so every survivor's approx is BITWISE the v0.12 approx; the per-slot
// approx_best_key (reset by select) restarts from survivors. count > hs2_cap => the list is ignored and every row is
// scanned (bitwise the v0.12 Tier-1 state). From there on the v0.17 pipeline runs unchanged (exact T, candidates_nvfp4,
// Tier 2 FP8, exact verify, finalize), and the exact verify is the sole producer of out_token / out_logit: the result
// is the exact argmax whenever every row that can be it is a candidate, which the two bounds above guarantee.
// Explicit non-.ftz PTX arithmetic + integer ops + FP64 only (the file is fast-math by the *_screen.cu rule).

// Swizzled SMEM slot (uint4 = 8 BF16) of unit u (0..7) of 64-element chunk k inside one staged x row: within any
// quarter-warp LDS.128 phase (8 consecutive chunks k0 .. k0 + 7, k0 % 8 == 0) the 16-byte bank group u ^ (k & 7) is a
// bijection; staging stores permute within one 128-byte chunk. Row bases (b * D / 8, D % 64 == 0) keep the phase.
__device__ __forceinline__ uint32_t hs2_x16_slot(uint32_t k, uint32_t u) {
    return (k << 3) | (u ^ (k & 7u));
}

// Live slots: c = 1 (ctrl == nullptr) => 1, else min(active_count, batch_bucket, kmax) (block-uniform).
__device__ __forceinline__ uint32_t hs2_live(const Qw4BatchCtrl* ctrl, uint32_t batch_bucket, uint32_t kmax) {
    return ctrl == nullptr ? 1u : qw4_minu(ctrl->active_count, qw4_minu(batch_bucket, kmax));
}

// Two E4M3 group scales (low byte: first 32-group of the chunk) -> exact FP32 (non-.ftz cvt; E4M3 is a normal FP16).
__device__ __forceinline__ void hs2_scales(uint32_t s2, float& s0, float& s1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    const unsigned short sb2 = static_cast<unsigned short>(s2 & 0xFFFFu);
    asm("{\n"
        "  .reg .b16 slo, shi;\n"
        "  .reg .b32 hs;\n"
        "  cvt.rn.f16x2.e4m3x2 hs, %2;\n"
        "  mov.b32 {slo, shi}, hs;\n"
        "  cvt.f32.f16 %0, slo;\n"
        "  cvt.f32.f16 %1, shi;\n"
        "}\n"
        : "=f"(s0), "=f"(s1)
        : "h"(sb2));
#else
    s0 = qw4_e4m3_to_f32(s2 & 0xFFu);
    s1 = qw4_e4m3_to_f32((s2 >> 8) & 0xFFu);
#endif
}

// 2-bit code e (0..15) of word w -> 2q - 3 in {-3, -1, 1, 3}, EXACT under any math flags: 0x4A800000 | (q << 1) is
// 2^22 + q (ulp(2^22) = 0.5) and fma.rn(2^22 + q, 2, -(2^23 + 3)) = 2q - 3 (exact operands, exactly representable).
__device__ __forceinline__ float hs2_code(uint32_t w, uint32_t e) {
    const uint32_t q2 = ((w >> (2u * e)) << 1) & 6u;
    return hs_fma(__uint_as_float(0x4A800000u | q2), 2.0f, -8388611.0f);
}

// Row loop of qw4_head_screen_pass0_2bit_v18 (warp per vocabulary row, grid-stride, next-row chunk prefetch).
template <uint32_t kB>
__device__ __forceinline__ void hs2_pass0_rows(const uint8_t* q2, const uint8_t* sb2, const float* s_row2,
                                               const uint4* xs, float* approx,
                                               unsigned long long (*warp_best)[kB], uint32_t B, uint32_t vocab,
                                               uint32_t dim, uint32_t warp, uint32_t lane) {
    const uint32_t nx4       = dim >> 3; // uint4 (8 BF16) units per staged x row (multiple of 8: D % 64 == 0)
    const uint32_t nk        = dim >> 6; // 64-element chunks per row
    const uint64_t q_stride  = uint64_t(dim >> 2);
    const uint64_t sb_stride = uint64_t(dim >> 5);
    const uint32_t row_step  = gridDim.x * 8u;
    const uint32_t row0      = blockIdx.x * 8u + warp;

    uint4    qn = make_uint4(0u, 0u, 0u, 0u);
    uint32_t sn = 0u;
    if (row0 < vocab && lane < nk) {
        qn = __ldcs(reinterpret_cast<const uint4*>(q2 + uint64_t(row0) * q_stride) + lane);
        sn = __ldcs(reinterpret_cast<const uint16_t*>(sb2 + uint64_t(row0) * sb_stride) + lane);
    }

    for (uint32_t row = row0; row < vocab; row += row_step) {
        const uint32_t  row_next = row + row_step;
        const uint4*    wr       = reinterpret_cast<const uint4*>(q2 + uint64_t(row) * q_stride);
        const uint16_t* sr       = reinterpret_cast<const uint16_t*>(sb2 + uint64_t(row) * sb_stride);
        float           acc0[kB]; // first 32-group of every chunk
        float           acc1[kB]; // second 32-group of every chunk
#pragma unroll
        for (uint32_t b = 0u; b < kB; ++b) {
            acc0[b] = 0.0f;
            acc1[b] = 0.0f;
        }
        for (uint32_t k = lane; k < nk; k += 32u) {
            const uint4    q  = qn;
            const uint32_t s2 = sn;
            const uint32_t kn = k + 32u;
            if (kn < nk) {
                qn = __ldcs(&wr[kn]);
                sn = __ldcs(&sr[kn]);
            } else if (row_next < vocab) {
                qn = __ldcs(reinterpret_cast<const uint4*>(q2 + uint64_t(row_next) * q_stride) + lane);
                sn = __ldcs(reinterpret_cast<const uint16_t*>(sb2 + uint64_t(row_next) * sb_stride) + lane);
            }
            // Register-lean form (no STACK frame at kB = 2): 8 decoded codes live at a time (not 16), per-slot partials
            // in compile-time-indexed scalars. Per slot b the arithmetic is unchanged: for each 16-code word w,
            // s = fma chain over elements 0..15 in order from 0; group g = add.rn(s_{2g}, s_{2g+1}); then the h-scaled
            // fma into acc_g. Every array index below is a compile-time constant (all loops fully unrolled).
            float h0, h1;
            hs2_scales(s2, h0, h1);
            float sg0[kB]; // 32-group 0 of this chunk: add.rn(S_word0, S_word1)
            float sg1[kB]; // 32-group 1: add.rn(S_word2, S_word3)
#pragma unroll
            for (uint32_t b = 0u; b < kB; ++b) {
                sg0[b] = 0.0f; // overwritten at wi == 0 for every live slot (no numerical effect)
                sg1[b] = 0.0f;
            }
#pragma unroll
            for (uint32_t wi = 0u; wi < 4u; ++wi) {
                const uint32_t qwrd = wi == 0u ? q.x : (wi == 1u ? q.y : (wi == 2u ? q.z : q.w));
                float          sw[kB];
#pragma unroll
                for (uint32_t b = 0u; b < kB; ++b) {
                    sw[b] = 0.0f;
                }
#pragma unroll
                for (uint32_t hf = 0u; hf < 2u; ++hf) {
                    float cf[8];
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        cf[j] = hs2_code(qwrd, 8u * hf + j);
                    }
#pragma unroll
                    for (uint32_t b = 0u; b < kB; ++b) {
                        if (b < B) {
                            float xf[8];
                            qw4_unpack8(xs[b * nx4 + hs2_x16_slot(k, 2u * wi + hf)], xf);
                            float s = sw[b];
#pragma unroll
                            for (uint32_t j = 0u; j < 8u; ++j) {
                                s = hs_fma(cf[j], xf[j], s);
                            }
                            sw[b] = s;
                        }
                    }
                }
#pragma unroll
                for (uint32_t b = 0u; b < kB; ++b) {
                    if (b < B) {
                        if (wi == 0u) {
                            sg0[b] = sw[b];
                        } else if (wi == 1u) {
                            sg0[b] = hs_add(sg0[b], sw[b]);
                        } else if (wi == 2u) {
                            sg1[b] = sw[b];
                        } else {
                            sg1[b] = hs_add(sg1[b], sw[b]);
                        }
                    }
                }
            }
#pragma unroll
            for (uint32_t b = 0u; b < kB; ++b) {
                if (b < B) {
                    acc0[b] = hs_fma(h0, sg0[b], acc0[b]);
                    acc1[b] = hs_fma(h1, sg1[b], acc1[b]);
                }
            }
        }
        const float rscale = __ldg(&s_row2[row]);
#pragma unroll
        for (uint32_t b = 0u; b < kB; ++b) {
            if (b < B) {
                const float sum = hs_warp_sum(hs_add(acc0[b], acc1[b]));
                if (lane == 0u) {
                    const float              a        = hs_mul(rscale, sum);
                    approx[uint64_t(b) * vocab + row] = a;
                    const unsigned long long key      = qw4_hs_pack(a, row);
                    if (key > warp_best[warp][b]) {
                        warp_best[warp][b] = key;
                    }
                }
            }
        }
    }
}

// qw4_head_screen_pass0_2bit_v18<kB>. Grid min(ceil(V / 8), 288, resident blocks) x 256, dynamic SMEM kB * D * 2 bytes
// (BF16 x staged once per block at hs2_x16_slot). ctrl == nullptr => c = 1 (one slot, work_arr = the single work
// block). Writes approx[b, v] = approx2 for every live slot / row and atomicMax'es approx_best_key; block 0 resets the
// survivor count consumed by the later select launch.
template <uint32_t kB>
__launch_bounds__(256)
__global__ void qw4_head_screen_pass0_2bit_v18(const Qw4BatchCtrl* ctrl, const uint8_t* q2, const uint8_t* sb2,
                                               const float* s_row2, const uint16_t* x, float* approx,
                                               Qw4HeadScreenWork* work_arr, uint32_t* list, uint32_t batch_bucket,
                                               uint32_t vocab, uint32_t dim) {
    static_assert(kB >= 1u && kB <= kHs2MaxBatch, "kB must be in 1..kHs2MaxBatch");
    extern __shared__ float hs_draft_xs[];
    __shared__ unsigned long long warp_best[8][kB];
    const uint32_t B = hs2_live(ctrl, batch_bucket, kB);
    if (B == 0u) {
        return; // block-uniform, before any barrier (select / survivor launches see B == 0 as well)
    }
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    if (blockIdx.x == 0u && tid == 0u) {
        list[0] = 0u; // survivor count (stream-ordered before qw4_head_screen_select_2bit_v18)
    }

    const uint32_t nx4 = dim >> 3;
    const uint4*   x4  = reinterpret_cast<const uint4*>(x);
    uint4*         xs  = reinterpret_cast<uint4*>(hs_draft_xs);
    for (uint32_t b = 0u; b < B; ++b) {
        const uint4* xr = x4 + uint64_t(b) * nx4;
        uint4*       sr = xs + b * nx4;
        for (uint32_t u = tid; u < nx4; u += 256u) {
            sr[hs2_x16_slot(u >> 3, u & 7u)] = __ldg(&xr[u]);
        }
    }
    if (lane == 0u) {
#pragma unroll
        for (uint32_t b = 0u; b < kB; ++b) {
            warp_best[warp][b] = 0ull;
        }
    }
    __syncthreads();

    hs2_pass0_rows<kB>(q2, sb2, s_row2, xs, approx, warp_best, B, vocab, dim, warp, lane);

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

// qw4_head_screen_select_2bit_v18. Grid ceil(V / 256) x 256 (runs after qw4_head_exact_best{,_batch} set T2 /
// approx_row). Union survivor test over live slots, warp-aggregated append (ids beyond `cap` are dropped but still
// counted => the survivor pass falls back to the full scan), -FLT_MAX for pruned rows, approx_best_key reset.
__launch_bounds__(256)
__global__ void qw4_head_screen_select_2bit_v18(const Qw4BatchCtrl* ctrl, float* approx, const float4* coeff2,
                                                const float* s_row2, Qw4HeadScreenWork* work_arr, uint32_t* list,
                                                uint32_t cap, uint32_t batch_bucket, uint32_t vocab, uint32_t dim) {
    const uint32_t B = hs2_live(ctrl, batch_bucket, kHs2MaxBatch);
    if (B == 0u) {
        return; // block-uniform
    }
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    if (blockIdx.x == 0u && tid < B) {
        // Nothing in this launch reads approx_best_key (T2 / approx_row were consumed by qw4_head_exact_best); the
        // survivor pass re-maximises it over the survivors only.
        work_arr[tid].approx_best_key = 0ull;
    }
    const uint32_t v    = blockIdx.x * 256u + tid;
    bool           keep = false;
    if (v < vocab) {
        const float4 c  = __ldg(&coeff2[v]);
        const double uf = hs_f2d(__ldg(&s_row2[v])) * (480.0 * double(dim) + 128.0) * 0x1p-150 * 1.01;
        // Overflow guard: coeff2 >= 2.004 g ||W_c|| => S = sum_c ||W_c|| ||x_c|| < err / (2 g). err < 2 g 2^126 =>
        // every partial sum of the exact FP32 dot (and of approx2) stays < 2^127: exact_fp32(v) is finite and the bound
        // holds. Otherwise (a row whose exact dot could overflow mid-sum) the row is kept unconditionally.
        const double ovf = 2.0 * (1.01 * (double(dim < 32u ? 32u : dim) + 6.0) * 0x1p-24) * 0x1p126;
        for (uint32_t b = 0u; b < B; ++b) {
            const Qw4HeadScreenWork* w = &work_arr[b];
            if (w->force_fallback != 0u) {
                continue; // slot already on the full exact fallback (forced, or non-finite T2): needs no rows
            }
            const float a  = approx[uint64_t(b) * vocab + v];
            const float x0 = w->x_l2_chunk[0];
            const float x1 = w->x_l2_chunk[1];
            const float x2 = w->x_l2_chunk[2];
            const float x3 = w->x_l2_chunk[3];
            bool k = hs_nonfinite(a) || hs_nonfinite(c.x) || hs_nonfinite(c.y) || hs_nonfinite(c.z) ||
                     hs_nonfinite(c.w) || hs_nonfinite(x0) || hs_nonfinite(x1) || hs_nonfinite(x2) ||
                     hs_nonfinite(x3) || !(uf <= 1.0e300) || v == w->approx_row;
            if (!k) {
                const double err = hs_f2d(c.x) * hs_f2d(x0) + hs_f2d(c.y) * hs_f2d(x1) +
                                   hs_f2d(c.z) * hs_f2d(x2) + hs_f2d(c.w) * hs_f2d(x3);
                double ub = hs_f2d(a) + err + uf;
                ub        = ub + (fabs(ub) * 1.0e-6 + 1.0e-30);
                k         = !(ub < hs_f2d(w->threshold)) || !(err < ovf); // NaN threshold => survivor
            }
            keep = keep || k;
        }
    }
    const uint32_t m = __ballot_sync(kQw4FullMask, keep);
    if (m != 0u) { // warp-uniform
        uint32_t base = 0u;
        if (lane == 0u) {
            base = atomicAdd(&list[0], static_cast<uint32_t>(__popc(m)));
        }
        base = __shfl_sync(kQw4FullMask, base, 0);
        if (keep) {
            const uint32_t idx = base + static_cast<uint32_t>(__popc(m & ((1u << lane) - 1u)));
            if (idx < cap) {
                list[kHs2ListHeader + idx] = v;
            }
        }
    }
    if (v < vocab && !keep) {
        for (uint32_t b = 0u; b < B; ++b) {
            approx[uint64_t(b) * vocab + v] = __uint_as_float(0xFF7FFFFFu); // -FLT_MAX: rejected by candidates_nvfp4
        }
    }
}

// qw4_head_screen_pass1_nvfp4_surv_v18<kB>. Grid min(ceil(V / 8), 288, resident blocks) x 256, dynamic SMEM
// kB * D * 2 bytes. Rows: list[kHs2ListHeader + i] for i < count (count <= cap), else every row (full scan). Blocks
// whose first slot is beyond the row count exit before staging (block-uniform), so a short list costs a few blocks.
template <uint32_t kB>
__launch_bounds__(256)
__global__ void qw4_head_screen_pass1_nvfp4_surv_v18(const Qw4BatchCtrl* ctrl, const uint8_t* wq, const uint8_t* sb,
                                                     const float* s_row, const uint16_t* x, float* approx,
                                                     Qw4HeadScreenWork* work_arr, const uint32_t* list, uint32_t cap,
                                                     uint32_t batch_bucket, uint32_t vocab, uint32_t dim) {
    static_assert(kB >= 1u && kB <= kHs2MaxBatch, "kB must be in 1..kHs2MaxBatch");
    extern __shared__ float hs_draft_xs[];
    __shared__ unsigned long long warp_best[8][kB];
    const uint32_t B = hs2_live(ctrl, batch_bucket, kB);
    if (B == 0u) {
        return; // block-uniform
    }
    const uint32_t n     = list[0];
    const bool     full  = n > cap;
    const uint32_t limit = full ? vocab : n;
    if (blockIdx.x * 8u >= limit) {
        return; // block-uniform: no row for any warp of this block
    }
    const uint32_t  tid      = threadIdx.x;
    const uint32_t  warp     = tid >> 5;
    const uint32_t  lane     = tid & 31u;
    const uint32_t* ids      = list + kHs2ListHeader;

    const uint32_t nx4 = dim >> 3;
    const uint4*   x4  = reinterpret_cast<const uint4*>(x);
    uint4*         xs  = reinterpret_cast<uint4*>(hs_draft_xs);
    for (uint32_t b = 0u; b < B; ++b) {
        const uint4* xr = x4 + uint64_t(b) * nx4;
        uint4*       sr = xs + b * nx4;
        for (uint32_t u = tid; u < nx4; u += 256u) {
            sr[hs_x16_slot(u >> 2, u & 3u)] = __ldg(&xr[u]); // the v0.12 batch staging layout
        }
    }
    if (lane == 0u) {
#pragma unroll
        for (uint32_t b = 0u; b < kB; ++b) {
            warp_best[warp][b] = 0ull;
        }
    }
    __syncthreads();

    // ---- hs_nvfp4_batch_v12_rows<kB, true> arithmetic over the mapped rows ----
    const uint32_t nchunk    = dim >> 5;
    const uint64_t q_stride  = uint64_t(dim >> 1);
    const uint64_t sb_stride = uint64_t(dim >> 4);
    const uint32_t idx_step  = gridDim.x * 8u;
    const uint32_t idx0      = blockIdx.x * 8u + warp;

    uint32_t row = 0u;
    uint4    qn  = make_uint4(0u, 0u, 0u, 0u);
    uint32_t sn  = 0u;
    if (idx0 < limit) {
        row = full ? idx0 : __ldg(&ids[idx0]);
        if (lane < nchunk) {
            qn = __ldcs(reinterpret_cast<const uint4*>(wq + uint64_t(row) * q_stride) + lane);
            sn = __ldcs(reinterpret_cast<const uint16_t*>(sb + uint64_t(row) * sb_stride) + lane);
        }
    }

    for (uint32_t idx = idx0; idx < limit; idx += idx_step) {
        const uint32_t  idx_next = idx + idx_step;
        const bool      has_next = idx_next < limit;
        const uint32_t  row_next = has_next ? (full ? idx_next : __ldg(&ids[idx_next])) : 0u;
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
            } else if (has_next) {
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
                for (uint32_t b = 0u; b < kB; ++b) {
                    if (b < B) {
                        float xf[8];
                        qw4_unpack8(xs[b * nx4 + hs_x16_slot(c, qtr)], xf);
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
                }
            }
        }
        const float rscale = __ldg(&s_row[row]);
#pragma unroll
        for (uint32_t b = 0u; b < kB; ++b) {
            if (b < B) {
                const float sum = hs_warp_sum(hs_add(acc0[b], acc1[b]));
                if (lane == 0u) {
                    const float              a        = hs_mul(rscale, sum);
                    approx[uint64_t(b) * vocab + row] = a;
                    const unsigned long long key      = qw4_hs_pack(a, row);
                    if (key > warp_best[warp][b]) {
                        warp_best[warp][b] = key;
                    }
                }
            }
        }
        row = row_next;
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

// qw4_head_screen_quant_2bit_v18. Grid V x 256: one block per lm_head row (startup only), one 32-group per thread
// iteration. 8 candidate group scales alpha * bmax / 3 (alpha = 1 - k / 16), the minimal FP64 L2 error wins; codes are
// the nearest of {-3, -1, 1, 3} * h. coeff2 as documented above (FP64, rounded up).
__global__ void qw4_head_screen_quant_2bit_v18(const uint16_t* w, uint8_t* q2, uint8_t* sb2, float* s_row2,
                                               float4* coeff_out, uint32_t dim) {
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
    // amax / (3 * 448): every group scale h / s2 <= bmax / (3 s2) <= 448 fits E4M3 (satfinite guards the rounding
    // edge); tiny / zero rows get a harmless positive scale (h rounds to 0 => W2 = 0, E = W: still a valid bound).
    const float  srow  = hs_fmax_nonneg(hs_d2f_rn(hs_f2d(amax) / 1344.0), 1.0e-30f);
    const double dsrow = hs_f2d(srow);

    const uint32_t ngrp  = dim >> 5;
    const uint32_t nblk  = dim >> 4;
    double         se[4] = {0.0, 0.0, 0.0, 0.0};
    double         sw[4] = {0.0, 0.0, 0.0, 0.0};

    for (uint32_t g = tid; g < ngrp; g += 256u) {
        const uint16_t* wg = wr + uint64_t(g) * 32u;
        float           wv[32];
        float           bmax = 0.0f;
#pragma unroll
        for (uint32_t e = 0u; e < 32u; ++e) {
            wv[e] = qw4_bf2f(wg[e]);
            bmax  = hs_fmax_nonneg(bmax, hs_abs(wv[e]));
        }
        const double dbmax     = hs_f2d(bmax);
        double       best_err  = 0.0;
        uint32_t     best_code = 0u;
        uint32_t     best_lo   = 0xAAAAAAAAu; // q = 2 (c = +1) everywhere: W2 = 0 when h == 0
        uint32_t     best_hi   = 0xAAAAAAAAu;
        for (uint32_t kc = 0u; kc < 8u; ++kc) {
            const double             alpha = 1.0 - double(kc) * 0.0625;
            const __nv_fp8_storage_t code =
                __nv_cvt_float_to_fp8(hs_d2f_rn(alpha * dbmax / (3.0 * dsrow)), __NV_SATFINITE, __NV_E4M3);
            const double h   = hs_f2d(qw4_e4m3_to_f32(static_cast<uint32_t>(code))) * dsrow; // exact (<= 28 bits)
            uint32_t     lo  = 0xAAAAAAAAu;
            uint32_t     hi  = 0xAAAAAAAAu;
            double       err = 0.0;
            if (h > 0.0) {
                const double inv = 1.0 / h;
                lo = 0u;
                hi = 0u;
#pragma unroll
                for (uint32_t e = 0u; e < 32u; ++e) {
                    const double   t  = hs_f2d(wv[e]) * inv;
                    const uint32_t q  = t < -2.0 ? 0u : (t < 0.0 ? 1u : (t < 2.0 ? 2u : 3u));
                    const double   de = hs_f2d(wv[e]) - double(int32_t(2u * q) - 3) * h;
                    err += de * de;
                    if (e < 16u) {
                        lo |= q << (2u * e);
                    } else {
                        hi |= q << (2u * (e - 16u));
                    }
                }
            } else {
#pragma unroll
                for (uint32_t e = 0u; e < 32u; ++e) {
                    err += hs_f2d(wv[e]) * hs_f2d(wv[e]);
                }
            }
            if (kc == 0u || err < best_err) {
                best_err  = err;
                best_code = static_cast<uint32_t>(code);
                best_lo   = lo;
                best_hi   = hi;
            }
        }
        reinterpret_cast<uint2*>(q2 + uint64_t(row) * (dim >> 2))[g] = make_uint2(best_lo, best_hi);
        sb2[uint64_t(row) * ngrp + g]                                = static_cast<uint8_t>(best_code);

        // Exact FP64 residual of the stored codes (c * e4m3 * s2 is exact; one FP64 rounding in the difference).
        // se / sw are only ever indexed by compile-time constants (predicated per-chunk updates) so they stay in
        // registers (a runtime-indexed se[chunk] forces the 8 doubles into a 64-byte local stack frame). Each se[c] /
        // sw[c] receives exactly the same sequence of FP64 adds as a direct se[chunk] += ... (bitwise-identical coeff2).
        const double   h      = hs_f2d(qw4_e4m3_to_f32(best_code)) * dsrow;
        const uint32_t ch_lo  = hs_blk_chunk(2u * g, nblk);      // 16-block of elements 0..15 of this 32-group
        const uint32_t ch_hi  = hs_blk_chunk(2u * g + 1u, nblk); // 16-block of elements 16..31
#pragma unroll
        for (uint32_t e = 0u; e < 32u; ++e) {
            const uint32_t q     = ((e < 16u ? best_lo : best_hi) >> (2u * (e & 15u))) & 3u;
            const double   wd    = hs_f2d(wv[e]);
            const double   de    = wd - double(int32_t(2u * q) - 3) * h;
            const uint32_t chunk = e < 16u ? ch_lo : ch_hi;
#pragma unroll
            for (uint32_t c = 0u; c < 4u; ++c) {
                if (c == chunk) {
                    se[c] += de * de;
                    sw[c] += wd * wd;
                }
            }
        }
    }

#pragma unroll
    for (uint32_t c = 0u; c < 4u; ++c) {
        se[c] = hs_block_sum(se[c], red_d);
        sw[c] = hs_block_sum(sw[c], red_d);
    }

    if (tid == 0u) {
        const double eff_d = static_cast<double>(dim < 32u ? 32u : dim);
        const double gam   = 1.01 * (eff_d + 6.0) * (1.0 / 16777216.0);
        float        c_out[4];
#pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
            const double e2  = sqrt(se[c]);
            const double w2  = sqrt(sw[c]);
            const double val = 1.002 * (e2 * (1.0 + gam) + 2.0 * gam * w2);
            c_out[c]         = hs_nextafter_up(hs_d2f_ru(val));
        }
        s_row2[row]    = srow;
        coeff_out[row] = make_float4(c_out[0], c_out[1], c_out[2], c_out[3]);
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
__global__ void qw4_head_screen_draft_nvfp4_pass(const uint8_t* wq, const uint8_t* sb, const float* s_row,
                                                 const uint16_t* x, unsigned long long* partial, uint32_t n_rows,
                                                 uint32_t head_n, uint32_t tail_base, uint32_t dim) {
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
    const uint32_t     idx_step   = gridDim.x * 8u;
    const uint32_t     idx0       = blockIdx.x * 8u + warp;
    unsigned long long local_best = 0ull;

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
        partial[blockIdx.x] = best;
    }
}

// qw4_head_screen_draft_nvfp4_final. Grid 1 x 256: argmax over the `n_partial` per-block keys -> out_token[0].
__global__ void qw4_head_screen_draft_nvfp4_final(const unsigned long long* partial, uint32_t n_partial,
                                                  int32_t* out_token) {
    __shared__ unsigned long long warp_best[8];
    unsigned long long            best = 0ull;
    for (uint32_t i = threadIdx.x; i < n_partial; i += 256u) {
        const unsigned long long k = partial[i];
        if (k > best) {
            best = k;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const unsigned long long o = __shfl_xor_sync(kQw4FullMask, best, off);
        if (o > best) {
            best = o;
        }
    }
    if ((threadIdx.x & 31u) == 0u) {
        warp_best[threadIdx.x >> 5] = best;
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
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

// ---- v0.12 fast Tier-1 NVFP4 screening ----------------------------------------------------------------------------
// Read on EVERY launcher call (never cached; frozen into a captured graph at record time like every other HeadScreen
// flag). STATOR_NO_V12_HEADSCREEN_FAST=1 restores the v0.8/v0.9 pass1_nvfp4{,_batch} kernels and launch geometry.
inline bool hs_env_flag_set(const char* name) noexcept { return qw4_env_flag_set(name); }
inline bool hs_v12_fast_enabled() noexcept { return !hs_env_flag_set("STATOR_NO_V12_HEADSCREEN_FAST"); }
// v0.17 (read on EVERY launcher call via std::getenv, never cached): STATOR_NO_V17_HS_B16=1 restores the v0.12 256-thread
// bucket-16 Tier-1 kernel and drops the dispatch-time prewarm.
inline bool hs_v17_b16_enabled() noexcept { return !hs_env_flag_set("STATOR_NO_V17_HS_B16"); }

constexpr uint32_t kHsXsOptIn       = 65536u;      // 16 rows * 2048 cols * 2 B (BF16 x staging, bucket 16)
constexpr uint64_t kHsDefaultSmem   = 48u * 1024u; // static + dynamic SMEM available without any opt-in
constexpr int      kHsMaxCachedDevs = 16;
constexpr uint32_t kHsVarC1         = 1u;   // occupancy-cache variant: qw4_head_screen_pass1_nvfp4_v12
constexpr uint32_t kHsVarBatchBase  = 100u; // + kBucket: qw4_head_screen_pass1_nvfp4_batch_v12<kBucket>
constexpr uint32_t kHsVarB16V17     = 200u; // qw4_head_screen_pass1_nvfp4_b16_v17 (512 threads)
constexpr uint32_t kHsVar2BitBase   = 300u; // + kB: qw4_head_screen_pass0_2bit_v18<kB>
constexpr uint32_t kHsVarSurvBase   = 310u; // + kB: qw4_head_screen_pass1_nvfp4_surv_v18<kB>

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

// ---- v0.18 2-bit coarse pre-screen ----------------------------------------------------------------------------------
// Dynamic SMEM of both v0.18 passes: kB staged BF16 x rows (always within the default 48 KiB budget: hs2_usable).
template <uint32_t kB> constexpr uint64_t hs2_smem_bytes(uint32_t D) noexcept { return uint64_t(kB) * D * 2u; }
template <uint32_t kB> constexpr uint64_t hs2_static_bytes() noexcept {
    return uint64_t(8u) * kB * sizeof(unsigned long long);
}

// Persistent grids: min(ceil(V / 8), 288), clamped to the co-resident budget (cache lookups once prewarmed).
template <uint32_t kB> uint32_t hs2_pass0_grid(cudaStream_t cs, uint32_t V, uint32_t D) noexcept {
    const uint32_t legacy = std::min<uint32_t>((V + 7u) / 8u, 288u);
    return hs_fit_grid(legacy, hs_resident_blocks(detail::qw4_head_screen_pass0_2bit_v18<kB>, kHsVar2BitBase + kB,
                                                  static_cast<uint32_t>(hs2_smem_bytes<kB>(D)), cs));
}
template <uint32_t kB> uint32_t hs2_surv_grid(cudaStream_t cs, uint32_t V, uint32_t D) noexcept {
    const uint32_t legacy = std::min<uint32_t>((V + 7u) / 8u, 288u);
    return hs_fit_grid(legacy, hs_resident_blocks(detail::qw4_head_screen_pass1_nvfp4_surv_v18<kB>,
                                                  kHsVarSurvBase + kB, static_cast<uint32_t>(hs2_smem_bytes<kB>(D)),
                                                  cs));
}

void hs_v18_prewarm(cudaStream_t cs, uint32_t V, uint32_t D) noexcept {
    if ((D % 64u) != 0u || D == 0u || V < kHs2MinVocab) {
        return; // never built for this shape (see head_screen_build)
    }
    (void)hs2_pass0_grid<1u>(cs, V, D);
    (void)hs2_surv_grid<1u>(cs, V, D);
    if (hs2_smem_bytes<2u>(D) + hs2_static_bytes<2u>() <= kHsDefaultSmem) {
        (void)hs2_pass0_grid<2u>(cs, V, D);
        (void)hs2_surv_grid<2u>(cs, V, D);
    }
    if (hs2_smem_bytes<4u>(D) + hs2_static_bytes<4u>() <= kHsDefaultSmem) {
        (void)hs2_pass0_grid<4u>(cs, V, D);
        (void)hs2_surv_grid<4u>(cs, V, D);
    }
}

// Record-time gate (env re-read on EVERY launcher call): 2-bit screen built for this (V, D), the v0.12 fast Tier-1
// arithmetic active (the survivor pass reproduces it bitwise; STATOR_NO_V12_HEADSCREEN_FAST=1 keeps the pure v0.8 path),
// and kB staged x rows fit the default dynamic SMEM budget (no opt-in needed: capture-safe).
template <uint32_t kB> bool hs2_usable(const HeadScreenState& st, uint32_t V, uint32_t D) noexcept {
    return head_2bit_screen_enabled() && hs_v12_fast_enabled() && st.hs2_valid() &&
           st.hs2_vocab == V && st.hs2_dim == D && hs2_smem_bytes<kB>(D) + hs2_static_bytes<kB>() <= kHsDefaultSmem;
}

// Enqueue the v0.18 front end of Tier 1 (replaces the NVFP4 pass1 launch): pass0 (2-bit) -> exact T2 -> select ->
// NVFP4 survivor pass. d_ctrl == nullptr => c = 1 (work_arr = the single work block, batch_bucket = 1).
template <uint32_t kB>
Status hs2_launch(CudaStream& s, const HeadScreenState& st, const Qw4BatchCtrl* d_ctrl, const uint16_t* w,
                  const uint16_t* xp, float* approx, Qw4HeadScreenWork* work_arr, const CudaBuffer& list_buf,
                  uint32_t batch_bucket, uint32_t V, uint32_t D) {
    const cudaStream_t cs   = hs_raw(s);
    const size_t       smem = static_cast<size_t>(hs2_smem_bytes<kB>(D));
    uint32_t* const    list = list_buf.view().dev_ptr<uint32_t>();

    detail::qw4_head_screen_pass0_2bit_v18<kB><<<dim3(hs2_pass0_grid<kB>(cs, V, D)), dim3(256), smem, cs>>>(
        d_ctrl, st.hs2_q.view().dev_ptr<const uint8_t>(), st.hs2_sb.view().dev_ptr<const uint8_t>(),
        st.hs2_s_row.view().dev_ptr<const float>(), xp, approx, work_arr, list, batch_bucket, V, D);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return hs_cuda_fail(e, "qw4_head_screen_pass0_2bit_v18");

    Status r = d_ctrl == nullptr
                   ? detail::head_exact_best_launch(s.raw_stream(), w, xp, work_arr, D, 0u)
                   : detail::head_exact_best_batch_launch(s.raw_stream(), d_ctrl, w, xp, work_arr, batch_bucket, D, 0u);
    if (!r.ok()) return r;

    detail::qw4_head_screen_select_2bit_v18<<<dim3((V + 255u) / 256u), dim3(256), 0, cs>>>(
        d_ctrl, approx, st.hs2_coeff4.view().dev_ptr<const float4>(), st.hs2_s_row.view().dev_ptr<const float>(),
        work_arr, list, st.hs2_cap, batch_bucket, V, D);
    e = cudaGetLastError();
    if (e != cudaSuccess) return hs_cuda_fail(e, "qw4_head_screen_select_2bit_v18");

    detail::qw4_head_screen_pass1_nvfp4_surv_v18<kB><<<dim3(hs2_surv_grid<kB>(cs, V, D)), dim3(256), smem, cs>>>(
        d_ctrl, st.draft_w_q.view().dev_ptr<const uint8_t>(), st.draft_sb.view().dev_ptr<const uint8_t>(),
        st.draft_s_row.view().dev_ptr<const float>(), xp, approx, work_arr, list, st.hs2_cap, batch_bucket, V, D);
    e = cudaGetLastError();
    if (e != cudaSuccess) return hs_cuda_fail(e, "qw4_head_screen_pass1_nvfp4_surv_v18");
    return Status::Ok();
}

// Startup build of the 2-bit screen into `st` (already holding vocab / dim). Eligibility (V, D, footprint) is checked
// by the caller. Allocation failure => hs2 members stay empty (hs2_valid() false, the v0.17 path runs) and Ok is
// returned; a kernel launch failure is reported. Does NOT synchronise (head_screen_build does).
Status hs2_build(CudaDevice& dev, CudaStream& s, const BufferView& lm_head, uint32_t V, uint32_t D,
                 HeadScreenState* st) {
    const uint32_t cap = head_screen_2bit_cap(V);
    CudaBuffer     q2, sb2, srow, coeff, list, list_b;
    const uint64_t list_bytes = (uint64_t(kHs2ListHeader) + cap) * 4u;
    if (!dev.alloc_device(uint64_t(V) * (D / 4u), 256, &q2).ok() ||
        !dev.alloc_device(uint64_t(V) * (D / 32u), 256, &sb2).ok() ||
        !dev.alloc_device(uint64_t(V) * 4u, 256, &srow).ok() || !dev.alloc_device(uint64_t(V) * 16u, 256, &coeff).ok() ||
        !dev.alloc_device(list_bytes, 256, &list).ok() || !dev.alloc_device(list_bytes, 256, &list_b).ok()) {
        (void)cudaGetLastError();
        return Status::Ok(); // optional accelerator: keep the v0.17 path
    }
    Status r = s.memset_async(list.view(), 0, list_bytes);
    if (r.ok()) r = s.memset_async(list_b.view(), 0, list_bytes);
    if (!r.ok()) return r;
    detail::qw4_head_screen_quant_2bit_v18<<<dim3(V), dim3(256), 0, hs_raw(s)>>>(
        lm_head.dev_ptr<const uint16_t>(), q2.view().dev_ptr<uint8_t>(), sb2.view().dev_ptr<uint8_t>(),
        srow.view().dev_ptr<float>(), coeff.view().dev_ptr<float4>(), D);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return hs_cuda_fail(e, "qw4_head_screen_quant_2bit_v18");
    st->hs2_q          = std::move(q2);
    st->hs2_sb         = std::move(sb2);
    st->hs2_s_row      = std::move(srow);
    st->hs2_coeff4     = std::move(coeff);
    st->hs2_list       = std::move(list);
    st->hs2_list_batch = std::move(list_b);
    st->hs2_cap        = cap;
    st->hs2_vocab      = V;
    st->hs2_dim        = D;
    return Status::Ok();
}

// Startup prewarm on an UNCAPTURED stream: arms the opt-in cap and fills the occupancy cache for the c = 1 pass and
// every batch_bucket 1..16 at this (V, D) (v0.17: + the 512-thread bucket-16 kernel for 9..16), so later CUDA-graph
// captures only perform cache lookups. Pure performance: any failure here just leaves the lazy / legacy paths in place.
void hs_v12_prewarm(cudaStream_t cs, uint32_t V, uint32_t D) noexcept {
    (void)hs_xs_dyn_cap(cs);
    (void)hs_c1_v12_grid(cs, V, D);
    hs_v18_prewarm(cs, V, D); // v0.18 2-bit pass0 / survivor pass grids (c = 1, buckets 2 / 4)
    for (uint32_t bb = 1u; bb <= kMaxHeadScreenBatch; ++bb) {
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
    // v0.18: 2-bit coarse pre-screen (built regardless of STATOR_NO_V18_HEAD_2BIT so the rollback stays a live toggle).
    if (vocab >= kHs2MinVocab && (dim % 64u) == 0u && head_screen_2bit_bytes(vocab, dim) <= kHs2MaxBytes) {
        r = hs2_build(dev, s, lm_head, vocab, dim, &st);
        if (!r.ok()) return r;
    }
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
        const uint32_t g1_nv = std::min<uint32_t>((V + 7u) / 8u, 288u);
        const uint32_t g1    = std::min<uint32_t>((V + 7u) / 8u, 4096u);
        const size_t   smem  = size_t(D) * sizeof(float);
        if (smem > 48u * 1024u) return hs_bad("qw4_head_screen_candidates: x staging exceeds 48 KiB");
        float* const approx = st.approx.view().dev_ptr<float>();

        // Tier 1: NVFP4 pass + exact threshold + 4-chunk exact candidate collection.
        if (hs2_usable<1u>(st, V, D)) {
            // v0.18: 2-bit pass0 -> exact T2 -> select -> NVFP4 pass on the survivors (full scan on overflow).
            Status r2 = hs2_launch<1u>(s, st, nullptr, w, xp, approx, work, st.hs2_list, 1u, V, D);
            if (!r2.ok()) return r2;
        } else if (hs_v12_fast_enabled()) {
            // v0.12: 2-accumulator ILP, grid clamped to the co-resident block budget.
            detail::qw4_head_screen_pass1_nvfp4_v12<<<dim3(hs_c1_v12_grid(cs, V, D)), dim3(256), smem, cs>>>(
                st.draft_w_q.view().dev_ptr<const uint8_t>(), st.draft_sb.view().dev_ptr<const uint8_t>(),
                st.draft_s_row.view().dev_ptr<const float>(), xp, approx, work, V, D);
            e = cudaGetLastError();
            if (e != cudaSuccess) return hs_cuda_fail(e, "qw4_head_screen_pass1_nvfp4_v12");
        } else {
            detail::qw4_head_screen_pass1_nvfp4<<<dim3(g1_nv), dim3(256), smem, cs>>>(
                st.draft_w_q.view().dev_ptr<const uint8_t>(), st.draft_sb.view().dev_ptr<const uint8_t>(),
                st.draft_s_row.view().dev_ptr<const float>(), xp, approx, work, V, D);
            e = cudaGetLastError();
            if (e != cudaSuccess) return hs_cuda_fail(e, "qw4_head_screen_pass1_nvfp4");
        }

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
        const uint32_t g1_nv  = std::min<uint32_t>((V + 7u) / 8u, (batch_bucket <= 2u) ? 288u : 192u);
        const uint32_t g1     = std::min<uint32_t>((V + 7u) / 8u, 4096u);
        float* const   approx = st.batch_approx.view().dev_ptr<float>();

        // Tier 1: NVFP4 pass + exact threshold + 4-chunk exact candidate collection.
        const uint8_t* nwq = st.draft_w_q.view().dev_ptr<const uint8_t>();
        const uint8_t* nsb = st.draft_sb.view().dev_ptr<const uint8_t>();
        const float*   nsr = st.draft_s_row.view().dev_ptr<const float>();
        if (batch_bucket <= 2u && hs2_usable<2u>(st, V, D)) {
            // v0.18: 2-bit pass0 -> exact T2 per slot -> union select -> NVFP4 pass on the survivors (R = 2 verify).
            Status r2 = hs2_launch<2u>(s, st, d_ctrl, w, xp, approx, work_arr, st.hs2_list_batch, batch_bucket, V, D);
            if (!r2.ok()) return r2;
        } else if (batch_bucket > 2u && batch_bucket <= kHs2MaxBatch && hs2_usable<4u>(st, V, D)) {
            // v0.18: same pipeline for buckets 3..4 (R = 3..4 verify).
            Status r2 = hs2_launch<4u>(s, st, d_ctrl, w, xp, approx, work_arr, st.hs2_list_batch, batch_bucket, V, D);
            if (!r2.ok()) return r2;
        } else if (hs_v12_fast_enabled()) {
            // v0.12: BF16 x staging for EVERY bucket (default SMEM, 64 KiB opt-in, or __ldg; see hs_plan_nvfp4_batch_v12),
            // 2-accumulator ILP, grid clamped to the co-resident block budget.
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
        } else {
            // Buckets <= 4: stage x[0..bucket-1] in swizzled dynamic SMEM when it fits the default 48 KiB budget
            // alongside the static warp_best[8][4] table (sized on the capture-time bucket >= any live active_count).
            uint32_t xs_bytes = 0u;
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
        }

        Status r = detail::head_exact_best_batch_launch(s.raw_stream(), d_ctrl, w, xp, work_arr, batch_bucket, D, 0u);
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
        d_ctrl, work_arr, batch_bucket, out_tokens.dev_ptr<int32_t>());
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
    r = dev.alloc_device(uint64_t(kDraftNvfp4MaxBlocks) * 8u, 256, &partial);
    if (!r.ok()) return r;

    detail::qw4_head_screen_draft_quant<<<dim3(vocab), dim3(256), 0, hs_raw(s)>>>(
        lm_head.dev_ptr<const uint16_t>(), wq.view().dev_ptr<uint8_t>(), sb.view().dev_ptr<uint8_t>(),
        srow.view().dev_ptr<float>(), coeff4.view().dev_ptr<float4>(), dim);
    const cudaError_t e = cudaGetLastError();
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
                                   const BufferView& out_token, uint32_t shortlist_n) {
    if (!st.draft_valid()) return hs_bad("qw4_head_screen_draft_nvfp4: draft head not built");
    const uint32_t V = st.draft_vocab;
    const uint32_t D = st.draft_dim;
    if (!x.valid() || x.size < uint64_t(D) * 2u || (x.dev_addr % 16u) != 0u) {
        return hs_bad("qw4_head_screen_draft_nvfp4: x view too small / not 16-byte aligned");
    }
    if (!out_token.valid() || out_token.size < 4u) return hs_bad("qw4_head_screen_draft_nvfp4: out_token view too small");

    // Shortlist [0, N) U [V - tail, V) iff 0 < N and N + tail < V (written overflow-free); else the full vocabulary.
    const bool     shortlist = shortlist_n > 0u && V > kDraftShortlistTailRows && shortlist_n < V - kDraftShortlistTailRows;
    const uint32_t n_rows    = shortlist ? shortlist_n + kDraftShortlistTailRows : V;
    const uint32_t head_n    = shortlist ? shortlist_n : V;
    const uint32_t tail_base = shortlist ? V - kDraftShortlistTailRows : 0u;

    const cudaStream_t  cs      = hs_raw(s);
    unsigned long long* partial = st.draft_partial.view().dev_ptr<unsigned long long>();
    const uint32_t      g       = std::min<uint32_t>((n_rows + 7u) / 8u, kDraftNvfp4MaxBlocks);
    const size_t        smem    = size_t(D) * sizeof(float);
    if (smem > 48u * 1024u) return hs_bad("qw4_head_screen_draft_nvfp4: x staging exceeds 48 KiB");
    detail::qw4_head_screen_draft_nvfp4_pass<<<dim3(g), dim3(256), smem, cs>>>(
        st.draft_w_q.view().dev_ptr<const uint8_t>(), st.draft_sb.view().dev_ptr<const uint8_t>(),
        st.draft_s_row.view().dev_ptr<const float>(), x.dev_ptr<const uint16_t>(), partial, n_rows, head_n, tail_base,
        D);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return hs_cuda_fail(e, "qw4_head_screen_draft_nvfp4_pass");
    detail::qw4_head_screen_draft_nvfp4_final<<<dim3(1), dim3(256), 0, cs>>>(partial, g,
                                                                           out_token.dev_ptr<int32_t>());
    e = cudaGetLastError();
    if (e != cudaSuccess) return hs_cuda_fail(e, "qw4_head_screen_draft_nvfp4_final");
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

// Test-only (v0.18 `LOCAL: 0` runtime evidence, declared by the property test that uses it): the maximum
// localSizeBytes / numRegs over every v0.18 kernel instantiation (pass0 <1|2|4>, select, survivor <1|2|4>, quant).
Status head_screen_v18_2bit_attrs_for_test(uint32_t* max_local_bytes, uint32_t* max_regs) {
    uint64_t lmax = 0u;
    uint32_t rmax = 0u;
    auto     one  = [&](auto* fn, const char* name) -> Status {
        cudaFuncAttributes fa{};
        const cudaError_t  e = cudaFuncGetAttributes(&fa, fn);
        if (e != cudaSuccess) {
            (void)cudaGetLastError();
            return hs_cuda_fail(e, name);
        }
        lmax = std::max<uint64_t>(lmax, static_cast<uint64_t>(fa.localSizeBytes));
        rmax = std::max<uint32_t>(rmax, fa.numRegs > 0 ? static_cast<uint32_t>(fa.numRegs) : 0u);
        return Status::Ok();
    };
    Status r = one(detail::qw4_head_screen_pass0_2bit_v18<1u>, "pass0_2bit_v18<1>");
    if (r.ok()) r = one(detail::qw4_head_screen_pass0_2bit_v18<2u>, "pass0_2bit_v18<2>");
    if (r.ok()) r = one(detail::qw4_head_screen_pass0_2bit_v18<4u>, "pass0_2bit_v18<4>");
    if (r.ok()) r = one(detail::qw4_head_screen_select_2bit_v18, "select_2bit_v18");
    if (r.ok()) r = one(detail::qw4_head_screen_pass1_nvfp4_surv_v18<1u>, "surv_v18<1>");
    if (r.ok()) r = one(detail::qw4_head_screen_pass1_nvfp4_surv_v18<2u>, "surv_v18<2>");
    if (r.ok()) r = one(detail::qw4_head_screen_pass1_nvfp4_surv_v18<4u>, "surv_v18<4>");
    if (r.ok()) r = one(detail::qw4_head_screen_quant_2bit_v18, "quant_2bit_v18");
    if (!r.ok()) return r;
    if (max_local_bytes != nullptr) {
        *max_local_bytes = lmax > 0xFFFFFFFFull ? 0xFFFFFFFFu : static_cast<uint32_t>(lmax);
    }
    if (max_regs != nullptr) {
        *max_regs = rmax;
    }
    return Status::Ok();
}

} // namespace stator::qwen4
