// src/models/qwen4/kernels/qw4_fp8row_exact.cu — Qwen4 dense FP8_Row GEMV (decode / verify, R = 1..8 & chunked),
// IEEE-strict (sm_121a; `--ftz=false --prec-div=true --prec-sqrt=true`, never fast-math intrinsics).
//
// Weights: E4M3FN U8 [n, k] + F32 row_scale [n]:
//     y[r, n] = rA( row_scale[n] * sum_k e4m3(W[n, k]) * float(x[r, k]) )
// (or the unrounded FP32 product `row_scale[n] * sum_k ...` when `out_f32` is true).
//
// Rows-exact (G0): `r1` and multi-row `R = 2..8` share the exact same lane K-chunk assignment (`c` = 16-element chunk),
// ascending `j = 0..15` `fmaf` order, `qw4_warp_sum` butterfly, ascending `widx = 0..7` warp reduction (`smalln`),
// and `__fmul_rn(sum, row_scale[n])`, so `R = 1` vs `R = 2..8` is 0-bit-diff identical (`memcmp == 0`).

#include "qw4_fp8row_dispatch.hpp"

#include "qw4_common.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <string>

namespace stator::qwen4::detail {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
// Hardware SM120+/SM121 FP8 E4M3x2 -> F16x2 -> F32 decode (exact for all 256 codes, non-.ftz).
__device__ __forceinline__ void qw4f_decode4(uint32_t word, float* out) {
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

__device__ __forceinline__ void qw4f_decode16(uint4 wq, const float* lut, float* wf) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    (void)lut;
    qw4f_decode4(wq.x, &wf[0]);
    qw4f_decode4(wq.y, &wf[4]);
    qw4f_decode4(wq.z, &wf[8]);
    qw4f_decode4(wq.w, &wf[12]);
#else
    const uint32_t w0 = wq.x;
    const uint32_t w1 = wq.y;
    const uint32_t w2 = wq.z;
    const uint32_t w3 = wq.w;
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

__device__ __forceinline__ float qw4f_dot16(uint4 wq, uint4 xq_lo, uint4 xq_hi, const float* lut, float acc) {
    float wf[16];
    float xf[8];
    qw4f_decode16(wq, lut, wf);
    qw4_unpack8(xq_lo, xf);
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        acc = fmaf(wf[j], xf[j], acc);
    }
    qw4_unpack8(xq_hi, xf);
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        acc = fmaf(wf[8u + j], xf[j], acc);
    }
    return acc;
}

__device__ __forceinline__ void qw4f_gemv_store(uint32_t n, uint32_t r, float scaled, void* y, uint16_t* hc_x,
                                                const uint16_t* hc_inj, const Qw4GemvParams& p) {
    if (p.out_f32 != 0u) {
        reinterpret_cast<float*>(y)[uint64_t(r) * p.y_stride + n] = scaled;
    } else {
        const uint16_t yb = qw4_f2bf(scaled);
        reinterpret_cast<uint16_t*>(y)[uint64_t(r) * p.y_stride + n] = yb;
        if (p.hc_fuse != 0u) {
            const float yv = qw4_bf2f(yb);
            for (uint32_t st = 0u; st < p.hc_count; ++st) {
                const uint64_t xi  = uint64_t(r) * p.hc_row_stride + uint64_t(st) * p.n + n;
                const float    inj = qw4_bf2f(hc_inj[uint64_t(r) * p.inj_stride + st]);
                hc_x[xi] = qw4_hc_write_elem(hc_x[xi], yv, inj);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Small-N R = 1 (n <= 512 && k >= 1024): 8 warps/block (256 threads) per output feature n, 2-way K unroll.
// ---------------------------------------------------------------------------------------------------------------
__global__ void qw4_fp8row_gemv_smalln_r1(const uint16_t* x, const uint8_t* w, const float* row_scale, void* y,
                                          uint16_t* hc_x, const uint16_t* hc_inj, Qw4GemvParams p) {
    __shared__ float ws[8];
#if !(defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200)
    __shared__ float lut[256];
    lut[threadIdx.x] = qw4_e4m3_to_f32(threadIdx.x);
    __syncthreads();
#else
    const float* lut = nullptr;
#endif

    const uint32_t sg   = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n    = blockIdx.x;
    if (n >= p.n) {
        return; // block-uniform
    }
    const uint32_t kv16 = p.k >> 4;
    const uint4*   x4   = reinterpret_cast<const uint4*>(x);
    const uint4*   w4   = reinterpret_cast<const uint4*>(w) + uint64_t(n) * uint64_t(kv16);

    float    acc = 0.0f;
    uint32_t c   = sg * 32u + lane;
    for (; c + 256u < kv16; c += 512u) {
        const uint4 wq0   = __ldg(&w4[c]);
        const uint4 wq1   = __ldg(&w4[c + 256u]);
        const uint4 xq0_l = __ldg(&x4[c * 2u]);
        const uint4 xq0_h = __ldg(&x4[c * 2u + 1u]);
        const uint4 xq1_l = __ldg(&x4[(c + 256u) * 2u]);
        const uint4 xq1_h = __ldg(&x4[(c + 256u) * 2u + 1u]);
        acc = qw4f_dot16(wq0, xq0_l, xq0_h, lut, acc);
        acc = qw4f_dot16(wq1, xq1_l, xq1_h, lut, acc);
    }
    if (c < kv16) {
        acc = qw4f_dot16(__ldg(&w4[c]), __ldg(&x4[c * 2u]), __ldg(&x4[c * 2u + 1u]), lut, acc);
    }

    const float s = qw4_warp_sum(acc);
    if (lane == 0u) {
        ws[sg] = s;
    }
    __syncthreads();

    if (sg == 0u && lane == 0u) {
        float sum = ws[0];
#pragma unroll
        for (uint32_t widx = 1u; widx < 8u; ++widx) {
            sum = __fadd_rn(sum, ws[widx]);
        }
        const float scaled = __fmul_rn(sum, __ldg(&row_scale[n]));
        qw4f_gemv_store(n, 0u, scaled, y, hc_x, hc_inj, p);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Small-N R = 2..8 (n <= 512 && k >= 1024): 8 warps/block (256 threads) per output feature n.
// ---------------------------------------------------------------------------------------------------------------
__global__ void qw4_fp8row_gemv_smalln(const uint16_t* x, const uint8_t* w, const float* row_scale, void* y,
                                       uint16_t* hc_x, const uint16_t* hc_inj, Qw4GemvParams p) {
    __shared__ float ws[8][QW4_MAX_ROWS];
#if !(defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200)
    __shared__ float lut[256];
    lut[threadIdx.x] = qw4_e4m3_to_f32(threadIdx.x);
    __syncthreads();
#else
    const float* lut = nullptr;
#endif

    const uint32_t sg   = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n    = blockIdx.x;
    if (n >= p.n) {
        return; // block-uniform
    }
    const uint32_t R    = qw4_minu(p.rows, QW4_MAX_ROWS);
    const uint32_t kv16 = p.k >> 4;
    const uint4*   w4   = reinterpret_cast<const uint4*>(w) + uint64_t(n) * uint64_t(kv16);

    float acc[QW4_MAX_ROWS];
#pragma unroll
    for (uint32_t r = 0u; r < QW4_MAX_ROWS; ++r) {
        acc[r] = 0.0f;
    }

    for (uint32_t c = sg * 32u + lane; c < kv16; c += 256u) {
        float wf[16];
        qw4f_decode16(__ldg(&w4[c]), lut, wf);
#pragma unroll
        for (uint32_t r = 0u; r < QW4_MAX_ROWS; ++r) {
            if (r < R) {
                const uint4* x4    = reinterpret_cast<const uint4*>(x + uint64_t(r) * uint64_t(p.x_stride));
                const uint4  xq_lo = __ldg(&x4[c * 2u]);
                const uint4  xq_hi = __ldg(&x4[c * 2u + 1u]);
                float        xf[8];
                float        a = acc[r];
                qw4_unpack8(xq_lo, xf);
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    a = fmaf(wf[j], xf[j], a);
                }
                qw4_unpack8(xq_hi, xf);
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    a = fmaf(wf[8u + j], xf[j], a);
                }
                acc[r] = a;
            }
        }
    }

#pragma unroll
    for (uint32_t r = 0u; r < QW4_MAX_ROWS; ++r) {
        if (r < R) { // warp-uniform
            const float s = qw4_warp_sum(acc[r]);
            if (lane == 0u) {
                ws[sg][r] = s;
            }
        }
    }
    __syncthreads();

    if (sg == 0u && lane == 0u) {
        const float rs = __ldg(&row_scale[n]);
#pragma unroll 1
        for (uint32_t r = 0u; r < R; ++r) {
            float s = ws[0][r];
#pragma unroll
            for (uint32_t widx = 1u; widx < 8u; ++widx) {
                s = __fadd_rn(s, ws[widx][r]);
            }
            qw4f_gemv_store(n, r, __fmul_rn(s, rs), y, hc_x, hc_inj, p);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Large-N R = 1: 8 warps/block (256 threads, 8 outputs/block), cooperative SMEM sx[512] for k <= 4096, 2-way unroll.
// ---------------------------------------------------------------------------------------------------------------
__global__ void qw4_fp8row_gemv_r1(const uint16_t* x, const uint8_t* w, const float* row_scale, void* y, uint16_t* hc_x,
                                   const uint16_t* hc_inj, Qw4GemvParams p) {
    __shared__ uint4 sx[512]; // 8 KiB: covers k <= 4096 (kv8 <= 512)
#if !(defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200)
    __shared__ float lut[256];
    lut[threadIdx.x] = qw4_e4m3_to_f32(threadIdx.x);
#else
    const float* lut = nullptr;
#endif

    const uint32_t kv8      = p.k >> 3;
    const uint32_t kv16     = p.k >> 4;
    const bool     use_smem = (kv8 <= 512u);
    if (use_smem) {
        const uint4* x4 = reinterpret_cast<const uint4*>(x);
        for (uint32_t i = threadIdx.x; i < kv8; i += 256u) {
            sx[i] = __ldg(&x4[i]);
        }
    }
#if !(defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200)
    __syncthreads();
#else
    if (use_smem) {
        __syncthreads();
    }
#endif

    const uint32_t sg   = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n    = blockIdx.x * 8u + sg;
    if (n >= p.n) {
        return; // warp-uniform
    }
    const uint4* w4  = reinterpret_cast<const uint4*>(w) + uint64_t(n) * uint64_t(kv16);
    float        acc = 0.0f;
    uint32_t     c   = lane;
    if (use_smem) {
        for (; c + 32u < kv16; c += 64u) {
            const uint4 wq0   = __ldg(&w4[c]);
            const uint4 wq1   = __ldg(&w4[c + 32u]);
            const uint4 xq0_l = sx[c * 2u];
            const uint4 xq0_h = sx[c * 2u + 1u];
            const uint4 xq1_l = sx[(c + 32u) * 2u];
            const uint4 xq1_h = sx[(c + 32u) * 2u + 1u];
            acc = qw4f_dot16(wq0, xq0_l, xq0_h, lut, acc);
            acc = qw4f_dot16(wq1, xq1_l, xq1_h, lut, acc);
        }
        if (c < kv16) {
            acc = qw4f_dot16(__ldg(&w4[c]), sx[c * 2u], sx[c * 2u + 1u], lut, acc);
        }
    } else {
        const uint4* x4 = reinterpret_cast<const uint4*>(x);
        for (; c + 32u < kv16; c += 64u) {
            const uint4 wq0   = __ldg(&w4[c]);
            const uint4 wq1   = __ldg(&w4[c + 32u]);
            const uint4 xq0_l = __ldg(&x4[c * 2u]);
            const uint4 xq0_h = __ldg(&x4[c * 2u + 1u]);
            const uint4 xq1_l = __ldg(&x4[(c + 32u) * 2u]);
            const uint4 xq1_h = __ldg(&x4[(c + 32u) * 2u + 1u]);
            acc = qw4f_dot16(wq0, xq0_l, xq0_h, lut, acc);
            acc = qw4f_dot16(wq1, xq1_l, xq1_h, lut, acc);
        }
        if (c < kv16) {
            acc = qw4f_dot16(__ldg(&w4[c]), __ldg(&x4[c * 2u]), __ldg(&x4[c * 2u + 1u]), lut, acc);
        }
    }

    const float sum = qw4_warp_sum(acc);
    if (lane == 0u) {
        const float scaled = __fmul_rn(sum, __ldg(&row_scale[n]));
        qw4f_gemv_store(n, 0u, scaled, y, hc_x, hc_inj, p);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Large-N R = 2..8, k <= 4096: 8 warps/block (256 threads, 8 outputs/block). The R x K activation block is staged
// through SMEM in K-tiles of 64 chunks (64 * 16 = 1024 elements; sx[8][128] uint4 = 16 KiB, lo/hi halves split so
// the lane-strided reads are bank-conflict free) and shared by all 8 warps. Each lane still visits chunks
// c = lane, lane + 32, ... in ascending order and issues the identical ascending-j fmaf sequence per row, so the
// result is bit-identical to qw4_fp8row_gemv_r1 (R = 1) and to the large-k kernel below. All warps (even
// n >= p.n) take part in every __syncthreads.
// ---------------------------------------------------------------------------------------------------------------
constexpr uint32_t kGemvTileChunks = 64u; // 16-element chunks per K-tile (2 per lane)

__global__ void qw4_fp8row_gemv(const uint16_t* x, const uint8_t* w, const float* row_scale, void* y, uint16_t* hc_x,
                                const uint16_t* hc_inj, Qw4GemvParams p) {
    __shared__ uint4 sx[QW4_MAX_ROWS][2u * kGemvTileChunks];
#if !(defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200)
    __shared__ float lut[256];
    lut[threadIdx.x] = qw4_e4m3_to_f32(threadIdx.x);
    __syncthreads();
#else
    const float* lut = nullptr;
#endif

    const uint32_t sg    = threadIdx.x >> 5;
    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t n     = blockIdx.x * 8u + sg;
    const bool     valid = n < p.n;
    const uint32_t R     = qw4_minu(p.rows, QW4_MAX_ROWS);
    const uint32_t kv16  = p.k >> 4;
    const uint4*   w4    = reinterpret_cast<const uint4*>(w) + uint64_t(valid ? n : 0u) * uint64_t(kv16);

    float acc[QW4_MAX_ROWS];
#pragma unroll
    for (uint32_t r = 0u; r < QW4_MAX_ROWS; ++r) {
        acc[r] = 0.0f;
    }

    for (uint32_t t0 = 0u; t0 < kv16; t0 += kGemvTileChunks) {
        const uint32_t tc  = qw4_minu(kv16 - t0, kGemvTileChunks);
        const uint32_t c0  = t0 + lane;
        const uint32_t c1  = t0 + lane + 32u;
        const bool     h0  = valid && (lane < tc);
        const bool     h1  = valid && (lane + 32u < tc);
        // Weight prefetch (independent of the activation tile) before the cooperative SMEM fill.
        uint4 wq0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 wq1 = make_uint4(0u, 0u, 0u, 0u);
        if (h0) {
            wq0 = __ldg(&w4[c0]);
        }
        if (h1) {
            wq1 = __ldg(&w4[c1]);
        }

        __syncthreads(); // previous tile fully consumed
        for (uint32_t i = threadIdx.x; i < R * 2u * tc; i += 256u) {
            const uint32_t r   = i / (2u * tc);
            const uint32_t j   = i - r * (2u * tc); // uint4 index inside the tile row: chunk lc = j / 2, half = j & 1
            const uint4*   x4  = reinterpret_cast<const uint4*>(x + uint64_t(r) * uint64_t(p.x_stride));
            sx[r][(j & 1u) * kGemvTileChunks + (j >> 1)] = __ldg(&x4[uint64_t(t0) * 2u + j]);
        }
        __syncthreads();

        if (h0) {
            float wf[16];
            qw4f_decode16(wq0, lut, wf);
#pragma unroll
            for (uint32_t r = 0u; r < QW4_MAX_ROWS; ++r) {
                if (r < R) {
                    float xf[8];
                    float a = acc[r];
                    qw4_unpack8(sx[r][lane], xf);
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        a = fmaf(wf[j], xf[j], a);
                    }
                    qw4_unpack8(sx[r][kGemvTileChunks + lane], xf);
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        a = fmaf(wf[8u + j], xf[j], a);
                    }
                    acc[r] = a;
                }
            }
        }
        if (h1) {
            float wf[16];
            qw4f_decode16(wq1, lut, wf);
#pragma unroll
            for (uint32_t r = 0u; r < QW4_MAX_ROWS; ++r) {
                if (r < R) {
                    float xf[8];
                    float a = acc[r];
                    qw4_unpack8(sx[r][lane + 32u], xf);
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        a = fmaf(wf[j], xf[j], a);
                    }
                    qw4_unpack8(sx[r][kGemvTileChunks + lane + 32u], xf);
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        a = fmaf(wf[8u + j], xf[j], a);
                    }
                    acc[r] = a;
                }
            }
        }
    }

    if (!valid) {
        return; // warp-uniform; no further block-level sync below
    }
    float sums[QW4_MAX_ROWS];
#pragma unroll
    for (uint32_t r = 0u; r < QW4_MAX_ROWS; ++r) {
        if (r < R) { // warp-uniform
            sums[r] = qw4_warp_sum(acc[r]);
        }
    }
    if (lane == 0u) {
        const float rs = __ldg(&row_scale[n]);
        // Fully unrolled so sums[] is only ever indexed by compile-time constants (registers, no local stack frame).
#pragma unroll
        for (uint32_t r = 0u; r < QW4_MAX_ROWS; ++r) {
            if (r < R) {
                qw4f_gemv_store(n, r, __fmul_rn(sums[r], rs), y, hc_x, hc_inj, p);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Large-N R = 2..8, k > 4096: 4 warps/block (128 threads, 4 outputs/block), 2-way K unroll, exact per-lane fmaf order.
// ---------------------------------------------------------------------------------------------------------------
__global__ void qw4_fp8row_gemv_bigk(const uint16_t* x, const uint8_t* w, const float* row_scale, void* y,
                                     uint16_t* hc_x, const uint16_t* hc_inj, Qw4GemvParams p) {
#if !(defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200)
    __shared__ float lut[256];
    lut[threadIdx.x]        = qw4_e4m3_to_f32(threadIdx.x);
    lut[threadIdx.x + 128u] = qw4_e4m3_to_f32(threadIdx.x + 128u);
    __syncthreads();
#else
    const float* lut = nullptr;
#endif

    const uint32_t sg   = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n    = blockIdx.x * 4u + sg;
    if (n >= p.n) {
        return; // warp-uniform
    }
    const uint32_t R    = qw4_minu(p.rows, QW4_MAX_ROWS);
    const uint32_t kv16 = p.k >> 4;
    const uint4*   w4   = reinterpret_cast<const uint4*>(w) + uint64_t(n) * uint64_t(kv16);

    float acc[QW4_MAX_ROWS];
#pragma unroll
    for (uint32_t r = 0u; r < QW4_MAX_ROWS; ++r) {
        acc[r] = 0.0f;
    }

    uint32_t c = lane;
    for (; c + 32u < kv16; c += 64u) {
        float wf0[16];
        float wf1[16];
        qw4f_decode16(__ldg(&w4[c]), lut, wf0);
        qw4f_decode16(__ldg(&w4[c + 32u]), lut, wf1);
#pragma unroll
        for (uint32_t r = 0u; r < QW4_MAX_ROWS; ++r) {
            if (r < R) {
                const uint4* x4    = reinterpret_cast<const uint4*>(x + uint64_t(r) * uint64_t(p.x_stride));
                const uint4  xq0_l = __ldg(&x4[c * 2u]);
                const uint4  xq0_h = __ldg(&x4[c * 2u + 1u]);
                const uint4  xq1_l = __ldg(&x4[(c + 32u) * 2u]);
                const uint4  xq1_h = __ldg(&x4[(c + 32u) * 2u + 1u]);
                float        xf[8];
                float        a = acc[r];
                qw4_unpack8(xq0_l, xf);
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    a = fmaf(wf0[j], xf[j], a);
                }
                qw4_unpack8(xq0_h, xf);
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    a = fmaf(wf0[8u + j], xf[j], a);
                }
                qw4_unpack8(xq1_l, xf);
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    a = fmaf(wf1[j], xf[j], a);
                }
                qw4_unpack8(xq1_h, xf);
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    a = fmaf(wf1[8u + j], xf[j], a);
                }
                acc[r] = a;
            }
        }
    }
    if (c < kv16) {
        float wf[16];
        qw4f_decode16(__ldg(&w4[c]), lut, wf);
#pragma unroll
        for (uint32_t r = 0u; r < QW4_MAX_ROWS; ++r) {
            if (r < R) {
                const uint4* x4    = reinterpret_cast<const uint4*>(x + uint64_t(r) * uint64_t(p.x_stride));
                const uint4  xq_lo = __ldg(&x4[c * 2u]);
                const uint4  xq_hi = __ldg(&x4[c * 2u + 1u]);
                float        xf[8];
                float        a = acc[r];
                qw4_unpack8(xq_lo, xf);
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    a = fmaf(wf[j], xf[j], a);
                }
                qw4_unpack8(xq_hi, xf);
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    a = fmaf(wf[8u + j], xf[j], a);
                }
                acc[r] = a;
            }
        }
    }

    float sums[QW4_MAX_ROWS];
#pragma unroll
    for (uint32_t r = 0u; r < QW4_MAX_ROWS; ++r) {
        if (r < R) { // warp-uniform
            sums[r] = qw4_warp_sum(acc[r]);
        }
    }
    if (lane == 0u) {
        const float rs = __ldg(&row_scale[n]);
        // Fully unrolled so sums[] is only ever indexed by compile-time constants (registers, no local stack frame).
#pragma unroll
        for (uint32_t r = 0u; r < QW4_MAX_ROWS; ++r) {
            if (r < R) {
                qw4f_gemv_store(n, r, __fmul_rn(sums[r], rs), y, hc_x, hc_inj, p);
            }
        }
    }
}

static cudaError_t launch_fp8row_gemv(cudaStream_t s, const Qw4GemvParams& p, const uint16_t* x, const uint8_t* w,
                                      const float* row_scale, void* y, uint16_t* hc_x, const uint16_t* hc_inj) {
    if (p.n <= 512u && p.k >= 1024u) {
        if (p.rows == 1u) {
            qw4_fp8row_gemv_smalln_r1<<<dim3(p.n), dim3(256), 0, s>>>(x, w, row_scale, y, hc_x, hc_inj, p);
        } else {
            qw4_fp8row_gemv_smalln<<<dim3(p.n), dim3(256), 0, s>>>(x, w, row_scale, y, hc_x, hc_inj, p);
        }
    } else {
        if (p.rows == 1u) {
            qw4_fp8row_gemv_r1<<<dim3(qw4_ceil_div(p.n, 8u)), dim3(256), 0, s>>>(x, w, row_scale, y, hc_x, hc_inj, p);
        } else {
            if (p.k <= 4096u) {
                qw4_fp8row_gemv<<<dim3(qw4_ceil_div(p.n, 8u)), dim3(256), 0, s>>>(x, w, row_scale, y, hc_x, hc_inj, p);
            } else {
                qw4_fp8row_gemv_bigk<<<dim3(qw4_ceil_div(p.n, 4u)), dim3(128), 0, s>>>(x, w, row_scale, y, hc_x,
                                                                                         hc_inj, p);
            }
        }
    }
    return cudaGetLastError();
}

} // namespace stator::qwen4::detail

namespace stator::qwen4::fp8row {

namespace {

inline uint32_t or_default(uint32_t v, uint32_t d) noexcept {
    return v != 0u ? v : d;
}

inline uint64_t span(uint32_t rows, uint32_t stride, uint32_t width, uint32_t elem) noexcept {
    return rows == 0u ? 0u : (uint64_t(rows - 1u) * stride + width) * elem;
}

inline bool has(const BufferView& v, uint64_t bytes) noexcept {
    return v.valid() && v.size >= bytes;
}

inline bool aligned(const BufferView& v, uint64_t align) noexcept {
    return (v.dev_addr % align) == 0u;
}

inline Status bad(const char* msg) {
    return Status::Err(ErrorCode::InvalidArgument, msg);
}

#define QW4FE_REQUIRE(cond, msg) \
    do {                         \
        if (!(cond)) {           \
            return bad(msg);     \
        }                        \
    } while (0)

} // namespace

Status fp8row_gemv_exact(CudaStream& s, const Fp8RowGemvArgs& a) {
    const uint32_t xs = or_default(a.x_stride, a.k);
    const uint32_t ys = or_default(a.y_stride, a.n);
    const uint32_t hs = or_default(a.hc_row_stride, a.hc_count * a.n);
    const uint32_t is = or_default(a.inj_stride, a.hc_count);
    QW4FE_REQUIRE(a.rows > 0u && a.n > 0u && a.k > 0u, "fp8row_gemv_exact: empty shape");
    QW4FE_REQUIRE((a.k % 16u) == 0u && (xs % 8u) == 0u,
                  "fp8row_gemv_exact: k must be a multiple of 16 and x_stride a multiple of 8");
    QW4FE_REQUIRE(xs >= a.k && ys >= a.n, "fp8row_gemv_exact: stride smaller than row");
    QW4FE_REQUIRE(!(a.hc_fuse && a.out_f32), "fp8row_gemv_exact: hc_fuse requires BF16 output");
    const uint32_t yb = a.out_f32 ? 4u : 2u;
    QW4FE_REQUIRE(has(a.w, uint64_t(a.n) * a.k), "fp8row_gemv_exact: weight view too small");
    QW4FE_REQUIRE(has(a.row_scale, uint64_t(a.n) * 4u), "fp8row_gemv_exact: row_scale view too small");
    QW4FE_REQUIRE(has(a.x, span(a.rows, xs, a.k, 2u)), "fp8row_gemv_exact: x view too small");
    QW4FE_REQUIRE(has(a.y, span(a.rows, ys, a.n, yb)), "fp8row_gemv_exact: y view too small");
    QW4FE_REQUIRE(aligned(a.x, 16u) && aligned(a.w, 16u) && aligned(a.row_scale, 4u),
                  "fp8row_gemv_exact: x / w must be 16-byte and row_scale 4-byte aligned");
    if (a.hc_fuse) {
        QW4FE_REQUIRE(a.hc_count > 0u && a.hc_count <= 8u, "fp8row_gemv_exact: hc_count out of range");
        QW4FE_REQUIRE(has(a.hc_x, span(a.rows, hs, a.hc_count * a.n, 2u)),
                      "fp8row_gemv_exact: hc_x view too small");
        QW4FE_REQUIRE(has(a.hc_inj, span(a.rows, is, a.hc_count, 2u)),
                      "fp8row_gemv_exact: hc_inj view too small");
    }

    const cudaStream_t st = static_cast<cudaStream_t>(s.raw_stream());
    for (uint32_t r0 = 0u; r0 < a.rows; r0 += QW4_MAX_ROWS) {
        const uint32_t rr = std::min<uint32_t>(QW4_MAX_ROWS, a.rows - r0);
        Qw4GemvParams p{};
        p.n             = a.n;
        p.k             = a.k;
        p.rows          = rr;
        p.x_stride      = xs;
        p.y_stride      = ys;
        p.out_f32       = a.out_f32 ? 1u : 0u;
        p.hc_fuse       = a.hc_fuse ? 1u : 0u;
        p.hc_count      = a.hc_count;
        p.hc_row_stride = hs;
        p.inj_stride    = is;
        const BufferView xv = a.x.slice(uint64_t(r0) * xs * 2u, span(rr, xs, a.k, 2u));
        const BufferView yv = a.y.slice(uint64_t(r0) * ys * yb, span(rr, ys, a.n, yb));
        uint16_t*        hx = a.hc_fuse ? a.hc_x.slice(uint64_t(r0) * hs * 2u, span(rr, hs, a.hc_count * a.n, 2u))
                                              .dev_ptr<uint16_t>()
                                        : nullptr;
        const uint16_t*  hi = a.hc_fuse ? a.hc_inj.slice(uint64_t(r0) * is * 2u, span(rr, is, a.hc_count, 2u))
                                              .dev_ptr<const uint16_t>()
                                        : nullptr;
        const cudaError_t ce = stator::qwen4::detail::launch_fp8row_gemv(
            st, p, xv.dev_ptr<const uint16_t>(), a.w.dev_ptr<const uint8_t>(), a.row_scale.dev_ptr<const float>(),
            yv.dev_ptr<void>(), hx, hi);
        if (ce != cudaSuccess) {
            return Status::Err(ErrorCode::BackendError, std::string("fp8row_gemv_exact: ") + cudaGetErrorString(ce));
        }
    }
    return Status::Ok();
}

Status fp8row_gemv_exact_chunked(CudaStream& s, const Fp8RowGemvArgs& a) {
    return fp8row_gemv_exact(s, a);
}

#undef QW4FE_REQUIRE

} // namespace stator::qwen4::fp8row
