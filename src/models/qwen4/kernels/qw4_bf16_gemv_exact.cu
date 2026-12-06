// src/models/qwen4/kernels/qw4_bf16_gemv_exact.cu — Qwen4 dense BF16 GEMV (decode / verify, R = 1..8),
// IEEE-strict (sm_121a). 1:1 port of Metal `shaders/qwen4/qw4_bf16_gemv.metal`.
//
// Contract §0.5 / roadmap §9.4: every dense BF16 projection (GDN in/out proj, attention q/k/v/o, QSA
// index_qk_proj, HC W_dn / W_up / W_inj, shared expert, router, PLE key/value, lm_head):
//     y[r, n] = rA( sum_k float(W[n, k]) * float(x[r, k]) )      (FP32 accumulate, one BF16 rounding)
// or the raw FP32 sum when `out_f32 = 1` (logits).
//
// Rows-exact (G0): one warp owns output n for ALL rows. Lane l accumulates the 8-element chunks
// c = l, l + 32, ... with a fixed `fmaf` chain per row, then the fixed xor-butterfly tree. The per-row
// arithmetic is the same instruction sequence for every R, so row r of an R-row call is bit-identical to a
// 1-row call on that row.
//
// Optional fused HcWrite epilogue (`hc_fuse = 1`, contract §3.5): X_s <- rA(X_s + rA(y * inj_s)) for all
// streams, sharing `qw4_hc_write_elem` with the unfused `qw4_hc_write` (fused == unfused bitwise).
//
// Grid:
//   * p.n <= 512 && p.k >= 1024 (`qw4_bf16_gemv_smalln`): p.n blocks of 256 threads (8 warps cooperate per output
//     feature n; warp sums reduced in ascending w = 0..7 order for G0 R=1..8 rows-exact parity).
//   * otherwise (`qw4_bf16_gemv`): ceil(N / 4) blocks of 128 threads (4 warps, one output feature each, 2-way K unroll).
// x / W rows are read as uint4 (8 BF16) via __ldg; the dispatcher guarantees 16-byte alignment (K % 8 == 0,
// x_stride % 8 == 0, 16 B base addresses).

#include "qw4_common.cuh"

namespace stator::qwen4::detail {

__device__ __forceinline__ void qw4_bf16_gemv_store(uint32_t n, uint32_t r, float s, void* y, uint16_t* hc_x,
                                                    const uint16_t* hc_inj, const Qw4GemvParams& p) {
    if (p.out_f32 != 0u) {
        reinterpret_cast<float*>(y)[uint64_t(r) * p.y_stride + n] = s;
    } else {
        const uint16_t yb = qw4_f2bf(s);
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

__global__ void qw4_bf16_gemv_smalln(const uint16_t* x, const uint16_t* w, void* y, uint16_t* hc_x, const uint16_t* hc_inj, Qw4GemvParams p) {
    __shared__ float ws[8][QW4_MAX_ROWS];

    const uint32_t sg   = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n    = blockIdx.x;
    if (n >= p.n) {
        return; // block-uniform
    }
    const uint32_t R  = qw4_minu(p.rows, QW4_MAX_ROWS);
    const uint32_t kv = p.k >> 3;
    const uint4*   w4 = reinterpret_cast<const uint4*>(w) + uint64_t(n) * uint64_t(kv);

    float acc[QW4_MAX_ROWS];
#pragma unroll
    for (uint32_t r = 0u; r < QW4_MAX_ROWS; ++r) {
        acc[r] = 0.0f;
    }

    for (uint32_t c = sg * 32u + lane; c < kv; c += 256u) {
        float wf[8];
        qw4_unpack8(__ldg(&w4[c]), wf);
#pragma unroll
        for (uint32_t r = 0u; r < QW4_MAX_ROWS; ++r) {
            if (r < R) {
                const uint4* x4 = reinterpret_cast<const uint4*>(x + uint64_t(r) * uint64_t(p.x_stride));
                float xf[8];
                qw4_unpack8(__ldg(&x4[c]), xf);
                float a = acc[r];
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    a = fmaf(wf[j], xf[j], a);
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
#pragma unroll 1
        for (uint32_t r = 0u; r < R; ++r) {
            float s = ws[0][r];
#pragma unroll
            for (uint32_t widx = 1u; widx < 8u; ++widx) {
                s = __fadd_rn(s, ws[widx][r]);
            }
            qw4_bf16_gemv_store(n, r, s, y, hc_x, hc_inj, p);
        }
    }
}

__global__ void qw4_bf16_gemv(const uint16_t* x, const uint16_t* w, void* y, uint16_t* hc_x, const uint16_t* hc_inj, Qw4GemvParams p) {
    const uint32_t sg   = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n    = blockIdx.x * 4u + sg;
    if (n >= p.n) {
        return; // warp-uniform (n depends only on the warp index)
    }
    const uint32_t R  = qw4_minu(p.rows, QW4_MAX_ROWS);
    const uint32_t kv = p.k >> 3;
    const uint4*   w4 = reinterpret_cast<const uint4*>(w) + uint64_t(n) * uint64_t(kv);

    float acc[QW4_MAX_ROWS];
#pragma unroll
    for (uint32_t r = 0u; r < QW4_MAX_ROWS; ++r) {
        acc[r] = 0.0f;
    }

    uint32_t c = lane;
    for (; c + 32u < kv; c += 64u) {
        const uint4 wq0 = __ldg(&w4[c]);
        const uint4 wq1 = __ldg(&w4[c + 32u]);
#pragma unroll
        for (uint32_t r = 0u; r < QW4_MAX_ROWS; ++r) {
            if (r < R) {
                const uint4* x4  = reinterpret_cast<const uint4*>(x + uint64_t(r) * uint64_t(p.x_stride));
                const uint4  xq0 = __ldg(&x4[c]);
                const uint4  xq1 = __ldg(&x4[c + 32u]);
                float wf[8];
                float xf[8];
                float a = acc[r];
                qw4_unpack8(wq0, wf);
                qw4_unpack8(xq0, xf);
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    a = fmaf(wf[j], xf[j], a);
                }
                qw4_unpack8(wq1, wf);
                qw4_unpack8(xq1, xf);
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    a = fmaf(wf[j], xf[j], a);
                }
                acc[r] = a;
            }
        }
    }
    if (c < kv) {
        float wf[8];
        qw4_unpack8(__ldg(&w4[c]), wf);
#pragma unroll
        for (uint32_t r = 0u; r < QW4_MAX_ROWS; ++r) {
            if (r < R) {
                const uint4* x4 = reinterpret_cast<const uint4*>(x + uint64_t(r) * uint64_t(p.x_stride));
                float xf[8];
                qw4_unpack8(__ldg(&x4[c]), xf);
                float a = acc[r];
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    a = fmaf(wf[j], xf[j], a);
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
#pragma unroll 1
        for (uint32_t r = 0u; r < R; ++r) {
            qw4_bf16_gemv_store(n, r, sums[r], y, hc_x, hc_inj, p);
        }
    }
}

__device__ __forceinline__ float qw4_bf16_dot8(uint4 wq, uint4 xq, float acc) {
    float wf[8], xf[8];
    qw4_unpack8(wq, wf);
    qw4_unpack8(xq, xf);
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        acc = fmaf(wf[j], xf[j], acc);
    }
    return acc;
}

__global__ void qw4_bf16_gemv_smalln_r1(const uint16_t* x, const uint16_t* w, void* y, uint16_t* hc_x, const uint16_t* hc_inj, Qw4GemvParams p) {
    __shared__ float ws[8];

    const uint32_t sg   = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n    = blockIdx.x;
    if (n >= p.n) {
        return; // block-uniform
    }
    const uint32_t kv = p.k >> 3;
    const uint4*   x4 = reinterpret_cast<const uint4*>(x);
    const uint4*   w4 = reinterpret_cast<const uint4*>(w) + uint64_t(n) * uint64_t(kv);

    float    acc = 0.0f;
    uint32_t c   = sg * 32u + lane;
    for (; c + 256u < kv; c += 512u) {
        const uint4 wq0 = __ldg(&w4[c]);
        const uint4 wq1 = __ldg(&w4[c + 256u]);
        const uint4 xq0 = __ldg(&x4[c]);
        const uint4 xq1 = __ldg(&x4[c + 256u]);
        acc = qw4_bf16_dot8(wq0, xq0, acc);
        acc = qw4_bf16_dot8(wq1, xq1, acc);
    }
    if (c < kv) {
        acc = qw4_bf16_dot8(__ldg(&w4[c]), __ldg(&x4[c]), acc);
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
        qw4_bf16_gemv_store(n, 0u, sum, y, hc_x, hc_inj, p);
    }
}

__global__ void qw4_bf16_gemv_r1(const uint16_t* x, const uint16_t* w, void* y, uint16_t* hc_x, const uint16_t* hc_inj, Qw4GemvParams p) {
    __shared__ uint4 sx[512]; // 8 KiB: covers K <= 4096 (kv <= 512)

    const uint32_t kv       = p.k >> 3;
    const bool     use_smem = (kv <= 512u);
    if (use_smem) {
        const uint4* x4 = reinterpret_cast<const uint4*>(x);
        for (uint32_t i = threadIdx.x; i < kv; i += 256u) {
            sx[i] = __ldg(&x4[i]);
        }
        __syncthreads();
    }

    const uint32_t sg   = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n    = blockIdx.x * 8u + sg;
    if (n >= p.n) {
        return; // warp-uniform
    }
    const uint4* w4  = reinterpret_cast<const uint4*>(w) + uint64_t(n) * uint64_t(kv);
    float        acc = 0.0f;
    uint32_t     c   = lane;
    if (use_smem) {
        for (; c + 32u < kv; c += 64u) {
            const uint4 wq0 = __ldg(&w4[c]);
            const uint4 wq1 = __ldg(&w4[c + 32u]);
            const uint4 xq0 = sx[c];
            const uint4 xq1 = sx[c + 32u];
            acc = qw4_bf16_dot8(wq0, xq0, acc);
            acc = qw4_bf16_dot8(wq1, xq1, acc);
        }
        if (c < kv) {
            acc = qw4_bf16_dot8(__ldg(&w4[c]), sx[c], acc);
        }
    } else {
        const uint4* x4 = reinterpret_cast<const uint4*>(x);
        for (; c + 32u < kv; c += 64u) {
            const uint4 wq0 = __ldg(&w4[c]);
            const uint4 wq1 = __ldg(&w4[c + 32u]);
            const uint4 xq0 = __ldg(&x4[c]);
            const uint4 xq1 = __ldg(&x4[c + 32u]);
            acc = qw4_bf16_dot8(wq0, xq0, acc);
            acc = qw4_bf16_dot8(wq1, xq1, acc);
        }
        if (c < kv) {
            acc = qw4_bf16_dot8(__ldg(&w4[c]), __ldg(&x4[c]), acc);
        }
    }

    const float sum = qw4_warp_sum(acc);
    if (lane == 0u) {
        qw4_bf16_gemv_store(n, 0u, sum, y, hc_x, hc_inj, p);
    }
}

cudaError_t launch_bf16_gemv(cudaStream_t s, const Qw4GemvParams& p, const uint16_t* x, const uint16_t* w, void* y,
                             uint16_t* hc_x, const uint16_t* hc_inj) {
    if (p.n <= 512u && p.k >= 1024u) {
        if (p.rows == 1u) {
            qw4_bf16_gemv_smalln_r1<<<dim3(p.n), dim3(256), 0, s>>>(x, w, y, hc_x, hc_inj, p);
        } else {
            qw4_bf16_gemv_smalln<<<dim3(p.n), dim3(256), 0, s>>>(x, w, y, hc_x, hc_inj, p);
        }
    } else {
        if (p.rows == 1u) {
            qw4_bf16_gemv_r1<<<dim3(qw4_ceil_div(p.n, 8u)), dim3(256), 0, s>>>(x, w, y, hc_x, hc_inj, p);
        } else {
            qw4_bf16_gemv<<<dim3(qw4_ceil_div(p.n, 4u)), dim3(128), 0, s>>>(x, w, y, hc_x, hc_inj, p);
        }
    }
    return cudaGetLastError();
}

} // namespace stator::qwen4::detail
