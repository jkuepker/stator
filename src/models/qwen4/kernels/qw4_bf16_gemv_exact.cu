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
// Grid: ceil(N / 8) blocks of 256 threads (8 warps, one output feature each). x / W rows are read as uint4
// (8 BF16); the dispatcher guarantees 16-byte alignment (K % 8 == 0, x_stride % 8 == 0, 16 B base addresses).

#include "qw4_common.cuh"

namespace stator::qwen4::detail {

__global__ void qw4_bf16_gemv(const uint16_t* x, const uint16_t* w, void* y, uint16_t* hc_x, const uint16_t* hc_inj, Qw4GemvParams p) {
    const uint32_t sg   = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n    = blockIdx.x * 8u + sg;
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

    for (uint32_t c = lane; c < kv; c += 32u) {
        float wf[8];
        qw4_unpack8(w4[c], wf);
#pragma unroll
        for (uint32_t r = 0u; r < QW4_MAX_ROWS; ++r) {
            if (r < R) {
                const uint4* x4 = reinterpret_cast<const uint4*>(x + uint64_t(r) * uint64_t(p.x_stride));
                float xf[8];
                qw4_unpack8(x4[c], xf);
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
        }
    }
}

cudaError_t launch_bf16_gemv(cudaStream_t s, const Qw4GemvParams& p, const uint16_t* x, const uint16_t* w, void* y,
                             uint16_t* hc_x, const uint16_t* hc_inj) {
    qw4_bf16_gemv<<<dim3(qw4_ceil_div(p.n, 8u)), dim3(256), 0, s>>>(x, w, y, hc_x, hc_inj, p);
    return cudaGetLastError();
}

} // namespace stator::qwen4::detail
