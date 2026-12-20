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
//   * p.n <= 512 && p.k >= 1024 (`qw4_bf16_gemv_smalln*`): p.n blocks of 256 threads (8 warps cooperate per output
//     feature n, 2-way K unroll; warp sums reduced in ascending w = 0..7 order for G0 R=1..8 rows-exact parity).
//   * otherwise (`qw4_bf16_gemv*`): ceil(N / 8) blocks of 256 threads (8 warps, one output feature each, 2-way K
//     unroll, cooperative SMEM activation caching `sx` up to 32 KiB for R = 2..8 and 8 KiB for R = 1).
// x / W rows are read as uint4 (8 BF16) via __ldg; the dispatcher guarantees 16-byte alignment (K % 8 == 0,
// x_stride % 8 == 0, 16 B base addresses).
//
// v0.12.0 (`qw4_bf16_gemv_fast<R>`, STATOR_NO_V12_BF16_GEMV_FAST=1 rollback -> `qw4_bf16_gemv_r1` /
// `qw4_bf16_gemv<R>`): the non-small-N branch (e.g. P.key / P.value [8192, 1024]) streams each warp's weight row with
// `__ldcs` in groups of kQw4Bf16FastDepth = 4 chunks per lane (c, c + 32, c + 64, c + 96), the first group issued BEFORE
// the activation staging barrier and the next group while the current one is consumed (K = 1024: the whole 2 KiB row
// is in flight at once). Same warp -> row and lane -> chunk mapping, same ascending fmaf chain per row, same xor tree
// => BITWISE identical to the rollback kernels and R = 1 == R = 2..8 (G0), fused HcWrite unchanged.

#include "qw4_nvfp4_dispatch.hpp"

#include "qw4_common.cuh"

#include <cuda_runtime.h>

#include <cstdlib>
#include <cstring>
#include <string>

namespace stator::qwen4::detail {

// Re-read on every launch (std::getenv per call via bf16_gemv_fast_enabled, never cached).
inline bool bf16_gemv_fast_disabled() noexcept {
    return !::stator::qwen4::nvfp4::bf16_gemv_fast_enabled();
}

// v0.18 rollback (re-read on every launch, never cached): STATOR_NO_V18_BF16_GEMV_V2 set, non-empty and != "0".
inline bool bf16_gemv_v2_disabled() noexcept {
    const char* v = std::getenv("STATOR_NO_V18_BF16_GEMV_V2");
    return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
}

inline constexpr uint32_t kQw4Bf16SmemMaxVec = 2048u; // 32 KiB (<= 48 KiB default dynamic SMEM limit)

__host__ __device__ __forceinline__ uint32_t qw4_bf16_smem_vecs(uint32_t rows, uint32_t k) {
    const uint32_t kv    = k >> 3;
    const uint32_t total = rows * kv;
    return (kv > 0u && total <= kQw4Bf16SmemMaxVec) ? total : 0u;
}

__device__ __forceinline__ float qw4_bf16_dot8_wf(const float* wf, uint4 xq, float acc) {
    float xf[8];
    qw4_unpack8(xq, xf);
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        acc = fmaf(wf[j], xf[j], acc);
    }
    return acc;
}

__device__ __forceinline__ float qw4_bf16_dot8(uint4 wq, uint4 xq, float acc) {
    float wf[8];
    qw4_unpack8(wq, wf);
    return qw4_bf16_dot8_wf(wf, xq, acc);
}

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

// v0.18 (kParRed = true, rollback STATOR_NO_V18_BF16_GEMV_V2=1 -> kParRed = false): the cross-warp epilogue of the
// small-N / pair GEMV used ONE thread (warp 0 lane 0) to run, for every row r in sequence, the 7 dependent adds
// ws[0][r] + ws[1][r] + .. + ws[7][r] and the (optionally HcWrite-fused) store. With kParRed, lane r < R of warp 0 does
// exactly that sequence for row r, so the R rows' tails overlap instead of serialising (R = 3..8 verify steps).
// Per-row arithmetic is untouched (same warp_sum tree, same ascending w = 0..7 order, same store) => BITWISE identical.
template <uint32_t MAX_R, bool kParRed = false>
__device__ __forceinline__ void qw4_bf16_gemv_smalln_impl(const uint16_t* x, const uint16_t* w, void* y,
                                                          uint16_t* hc_x, const uint16_t* hc_inj,
                                                          const Qw4GemvParams& p, uint32_t n, float (*ws)[MAX_R]) {
    const uint32_t sg   = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t R    = qw4_minu(p.rows, MAX_R);
    const uint32_t kv   = p.k >> 3;
    const uint4*   w4   = reinterpret_cast<const uint4*>(w) + uint64_t(n) * uint64_t(kv);

    float acc[MAX_R];
#pragma unroll
    for (uint32_t r = 0u; r < MAX_R; ++r) {
        acc[r] = 0.0f;
    }

    uint32_t c = sg * 32u + lane;
    for (; c + 256u < kv; c += 512u) {
        const uint4 wq0 = __ldg(&w4[c]);
        const uint4 wq1 = __ldg(&w4[c + 256u]);
        float       wf0[8];
        float       wf1[8];
        qw4_unpack8(wq0, wf0);
        qw4_unpack8(wq1, wf1);
#pragma unroll
        for (uint32_t r = 0u; r < MAX_R; ++r) {
            if (r < R) {
                const uint4* x4  = reinterpret_cast<const uint4*>(x + uint64_t(r) * uint64_t(p.x_stride));
                const uint4  xq0 = __ldg(&x4[c]);
                const uint4  xq1 = __ldg(&x4[c + 256u]);
                float        a   = acc[r];
                a                = qw4_bf16_dot8_wf(wf0, xq0, a);
                a                = qw4_bf16_dot8_wf(wf1, xq1, a);
                acc[r]           = a;
            }
        }
    }
    if (c < kv) {
        float wf[8];
        qw4_unpack8(__ldg(&w4[c]), wf);
#pragma unroll
        for (uint32_t r = 0u; r < MAX_R; ++r) {
            if (r < R) {
                const uint4* x4 = reinterpret_cast<const uint4*>(x + uint64_t(r) * uint64_t(p.x_stride));
                acc[r]          = qw4_bf16_dot8_wf(wf, __ldg(&x4[c]), acc[r]);
            }
        }
    }

#pragma unroll
    for (uint32_t r = 0u; r < MAX_R; ++r) {
        if (r < R) { // warp-uniform
            const float s = qw4_warp_sum(acc[r]);
            if (lane == 0u) {
                ws[sg][r] = s;
            }
        }
    }
    __syncthreads();

    if constexpr (kParRed) {
        if (sg == 0u && lane < R) {
            float s = ws[0][lane];
#pragma unroll
            for (uint32_t widx = 1u; widx < 8u; ++widx) {
                s = __fadd_rn(s, ws[widx][lane]);
            }
            qw4_bf16_gemv_store(n, lane, s, y, hc_x, hc_inj, p);
        }
    } else {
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
}

template <uint32_t MAX_R, bool kParRed = false>
__global__ void qw4_bf16_gemv_smalln(const uint16_t* x, const uint16_t* w, void* y, uint16_t* hc_x, const uint16_t* hc_inj, Qw4GemvParams p) {
    __shared__ float ws[8][MAX_R];

    const uint32_t n = blockIdx.x;
    if (n >= p.n) {
        return; // block-uniform
    }
    qw4_bf16_gemv_smalln_impl<MAX_R, kParRed>(x, w, y, hc_x, hc_inj, p, n, ws);
}

template <uint32_t MAX_R, bool kParRed = false>
__global__ void qw4_bf16_gemv_pair(const uint16_t* x, const uint16_t* w0, const uint16_t* w1, uint16_t* y0, uint16_t* y1, Qw4GemvPairParams pair) {
    __shared__ float ws[8][MAX_R];

    const bool     is_w1 = blockIdx.x >= pair.n0;
    const uint32_t n     = is_w1 ? (blockIdx.x - pair.n0) : blockIdx.x;
    const uint32_t n_lim = is_w1 ? pair.n1 : pair.n0;
    if (n >= n_lim) {
        return; // block-uniform
    }
    Qw4GemvParams p{};
    p.n        = n_lim;
    p.k        = pair.k;
    p.rows     = pair.rows;
    p.x_stride = pair.x_stride;
    p.y_stride = is_w1 ? pair.y1_stride : pair.y0_stride;
    qw4_bf16_gemv_smalln_impl<MAX_R, kParRed>(x, is_w1 ? w1 : w0, is_w1 ? y1 : y0, nullptr, nullptr, p, n, ws);
}

template <uint32_t MAX_R>
__global__ void qw4_bf16_gemv(const uint16_t* x, const uint16_t* w, void* y, uint16_t* hc_x, const uint16_t* hc_inj, Qw4GemvParams p) {
    extern __shared__ uint4 sx[];

    const uint32_t R        = qw4_minu(p.rows, MAX_R);
    const uint32_t kv       = p.k >> 3;
    const bool     use_smem = qw4_bf16_smem_vecs(R, p.k) > 0u;
    if (use_smem) {
        for (uint32_t r = 0u; r < R; ++r) {
            const uint4* x4  = reinterpret_cast<const uint4*>(x + uint64_t(r) * uint64_t(p.x_stride));
            uint4*       dst = sx + uint64_t(r) * uint64_t(kv);
            for (uint32_t i = threadIdx.x; i < kv; i += 256u) {
                dst[i] = __ldg(&x4[i]);
            }
        }
        __syncthreads();
    }

    const uint32_t sg   = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n    = blockIdx.x * 8u + sg;
    if (n >= p.n) {
        return; // warp-uniform (n depends only on the warp index)
    }
    const uint4* w4 = reinterpret_cast<const uint4*>(w) + uint64_t(n) * uint64_t(kv);

    float acc[MAX_R];
#pragma unroll
    for (uint32_t r = 0u; r < MAX_R; ++r) {
        acc[r] = 0.0f;
    }

    uint32_t c = lane;
    if (use_smem) {
        for (; c + 32u < kv; c += 64u) {
            const uint4 wq0 = __ldg(&w4[c]);
            const uint4 wq1 = __ldg(&w4[c + 32u]);
            float       wf0[8];
            float       wf1[8];
            qw4_unpack8(wq0, wf0);
            qw4_unpack8(wq1, wf1);
#pragma unroll
            for (uint32_t r = 0u; r < MAX_R; ++r) {
                if (r < R) {
                    const uint4* sr  = sx + uint64_t(r) * uint64_t(kv);
                    const uint4  xq0 = sr[c];
                    const uint4  xq1 = sr[c + 32u];
                    float        a   = acc[r];
                    a                = qw4_bf16_dot8_wf(wf0, xq0, a);
                    a                = qw4_bf16_dot8_wf(wf1, xq1, a);
                    acc[r]           = a;
                }
            }
        }
        if (c < kv) {
            float wf[8];
            qw4_unpack8(__ldg(&w4[c]), wf);
#pragma unroll
            for (uint32_t r = 0u; r < MAX_R; ++r) {
                if (r < R) {
                    acc[r] = qw4_bf16_dot8_wf(wf, sx[uint64_t(r) * uint64_t(kv) + c], acc[r]);
                }
            }
        }
    } else {
        for (; c + 32u < kv; c += 64u) {
            const uint4 wq0 = __ldg(&w4[c]);
            const uint4 wq1 = __ldg(&w4[c + 32u]);
            float       wf0[8];
            float       wf1[8];
            qw4_unpack8(wq0, wf0);
            qw4_unpack8(wq1, wf1);
#pragma unroll
            for (uint32_t r = 0u; r < MAX_R; ++r) {
                if (r < R) {
                    const uint4* x4  = reinterpret_cast<const uint4*>(x + uint64_t(r) * uint64_t(p.x_stride));
                    const uint4  xq0 = __ldg(&x4[c]);
                    const uint4  xq1 = __ldg(&x4[c + 32u]);
                    float        a   = acc[r];
                    a                = qw4_bf16_dot8_wf(wf0, xq0, a);
                    a                = qw4_bf16_dot8_wf(wf1, xq1, a);
                    acc[r]           = a;
                }
            }
        }
        if (c < kv) {
            float wf[8];
            qw4_unpack8(__ldg(&w4[c]), wf);
#pragma unroll
            for (uint32_t r = 0u; r < MAX_R; ++r) {
                if (r < R) {
                    const uint4* x4 = reinterpret_cast<const uint4*>(x + uint64_t(r) * uint64_t(p.x_stride));
                    acc[r]          = qw4_bf16_dot8_wf(wf, __ldg(&x4[c]), acc[r]);
                }
            }
        }
    }

    __shared__ float ep_sums[8][MAX_R];
#pragma unroll
    for (uint32_t r = 0u; r < MAX_R; ++r) {
        if (r < R) { // warp-uniform
            const float s = qw4_warp_sum(acc[r]);
            if (lane == 0u) {
                ep_sums[sg][r] = s;
            }
        }
    }
    if (lane == 0u) {
#pragma unroll 1
        for (uint32_t r = 0u; r < R; ++r) {
            qw4_bf16_gemv_store(n, r, ep_sums[sg][r], y, hc_x, hc_inj, p);
        }
    }
}

__device__ __forceinline__ void qw4_bf16_gemv_smalln_r1_impl(const uint16_t* x, const uint16_t* w, void* y,
                                                             uint16_t* hc_x, const uint16_t* hc_inj,
                                                             const Qw4GemvParams& p, uint32_t n, float* ws) {
    const uint32_t sg   = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t kv   = p.k >> 3;
    const uint4*   x4   = reinterpret_cast<const uint4*>(x);
    const uint4*   w4   = reinterpret_cast<const uint4*>(w) + uint64_t(n) * uint64_t(kv);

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

__global__ void qw4_bf16_gemv_smalln_r1(const uint16_t* x, const uint16_t* w, void* y, uint16_t* hc_x, const uint16_t* hc_inj, Qw4GemvParams p) {
    __shared__ float ws[8];

    const uint32_t n = blockIdx.x;
    if (n >= p.n) {
        return; // block-uniform
    }
    qw4_bf16_gemv_smalln_r1_impl(x, w, y, hc_x, hc_inj, p, n, ws);
}

__global__ void qw4_bf16_gemv_pair_r1(const uint16_t* x, const uint16_t* w0, const uint16_t* w1, uint16_t* y0, uint16_t* y1, Qw4GemvPairParams pair) {
    __shared__ float ws[8];

    const bool     is_w1 = blockIdx.x >= pair.n0;
    const uint32_t n     = is_w1 ? (blockIdx.x - pair.n0) : blockIdx.x;
    const uint32_t n_lim = is_w1 ? pair.n1 : pair.n0;
    if (n >= n_lim) {
        return; // block-uniform
    }
    Qw4GemvParams p{};
    p.n        = n_lim;
    p.k        = pair.k;
    p.rows     = 1u;
    p.x_stride = pair.x_stride;
    p.y_stride = is_w1 ? pair.y1_stride : pair.y0_stride;
    qw4_bf16_gemv_smalln_r1_impl(x, is_w1 ? w1 : w0, is_w1 ? y1 : y0, nullptr, nullptr, p, n, ws);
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

// ---------------------------------------------------------------------------------------------------------------
// v0.12.0 qw4_bf16_gemv_fast<MAX_R> (R = 1..MAX_R): one warp per output feature n (8 per block), lane l owns chunks
// c = l, l + 32, ... (ascending) exactly like qw4_bf16_gemv_r1 / qw4_bf16_gemv. Dynamic SMEM: R * K * 2 bytes of
// activations when qw4_bf16_smem_vecs(R, K) > 0 (<= 32 KiB), else 0 (`__ldg`, same values).
// ---------------------------------------------------------------------------------------------------------------
inline constexpr uint32_t kQw4Bf16FastDepth = 4u; // weight chunks per lane in flight per group

// Chunks c0 + 32 i (i < kQw4Bf16FastDepth, c0 + 32 i < kv) of a weight row (others zeroed, never consumed).
__device__ __forceinline__ void qw4_bf16_fast_load(const uint4* w4, uint32_t c0, uint32_t kv,
                                                   uint4 (&wq)[kQw4Bf16FastDepth]) {
#pragma unroll
    for (uint32_t i = 0u; i < kQw4Bf16FastDepth; ++i) {
        const uint32_t c = c0 + 32u * i;
        if (c < kv) {
            wq[i] = __ldcs(&w4[c]);
        } else {
            wq[i] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

template <uint32_t MAX_R>
__global__ void qw4_bf16_gemv_fast(const uint16_t* x, const uint16_t* w, void* y, uint16_t* hc_x, const uint16_t* hc_inj, Qw4GemvParams p) {
    extern __shared__ uint4 sx[];

    const uint32_t R    = (MAX_R == 1u) ? 1u : qw4_minu(p.rows, MAX_R);
    const uint32_t kv   = p.k >> 3;
    const uint32_t sg   = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n    = blockIdx.x * 8u + sg;
    const bool     live = n < p.n; // warp-uniform
    const uint4*   w4   = reinterpret_cast<const uint4*>(w) + uint64_t(live ? n : 0u) * uint64_t(kv);

    // First weight group in flight while the activations are staged (dead warps load nothing).
    uint4 wn[kQw4Bf16FastDepth];
    qw4_bf16_fast_load(w4, lane, live ? kv : 0u, wn);

    const bool use_smem = qw4_bf16_smem_vecs(R, p.k) > 0u; // == the launcher's dynamic SMEM size test
    if (use_smem) {
        for (uint32_t r = 0u; r < R; ++r) {
            const uint4* x4  = reinterpret_cast<const uint4*>(x + uint64_t(r) * uint64_t(p.x_stride));
            uint4*       dst = sx + r * kv;
            for (uint32_t i = threadIdx.x; i < kv; i += 256u) {
                dst[i] = __ldg(&x4[i]);
            }
        }
        __syncthreads();
    }
    if (!live) {
        return; // warp-uniform, after the only barrier
    }

    float acc[MAX_R];
#pragma unroll
    for (uint32_t r = 0u; r < MAX_R; ++r) {
        acc[r] = 0.0f;
    }
    constexpr uint32_t kGroup = 32u * kQw4Bf16FastDepth;
    for (uint32_t c0 = lane; c0 < kv; c0 += kGroup) {
        uint4 wc[kQw4Bf16FastDepth];
#pragma unroll
        for (uint32_t i = 0u; i < kQw4Bf16FastDepth; ++i) {
            wc[i] = wn[i];
        }
        if (c0 + kGroup < kv) {
            qw4_bf16_fast_load(w4, c0 + kGroup, kv, wn); // next group in flight while this one is consumed
        }
#pragma unroll
        for (uint32_t i = 0u; i < kQw4Bf16FastDepth; ++i) {
            const uint32_t c = c0 + 32u * i;
            if (c < kv) {
                float wf[8];
                qw4_unpack8(wc[i], wf);
#pragma unroll
                for (uint32_t r = 0u; r < MAX_R; ++r) {
                    if (r < R) {
                        const uint4 xq =
                            use_smem ? sx[r * kv + c]
                                     : __ldg(reinterpret_cast<const uint4*>(x + uint64_t(r) * uint64_t(p.x_stride)) + c);
                        acc[r] = qw4_bf16_dot8_wf(wf, xq, acc[r]);
                    }
                }
            }
        }
    }

    if constexpr (MAX_R == 1u) {
        const float sum = qw4_warp_sum(acc[0]);
        if (lane == 0u) {
            qw4_bf16_gemv_store(n, 0u, sum, y, hc_x, hc_inj, p);
        }
    } else {
        __shared__ float ep_sums[8][MAX_R];
#pragma unroll
        for (uint32_t r = 0u; r < MAX_R; ++r) {
            if (r < R) { // warp-uniform
                const float s = qw4_warp_sum(acc[r]);
                if (lane == 0u) {
                    ep_sums[sg][r] = s;
                }
            }
        }
        if (lane == 0u) {
#pragma unroll 1
            for (uint32_t r = 0u; r < R; ++r) {
                qw4_bf16_gemv_store(n, r, ep_sums[sg][r], y, hc_x, hc_inj, p);
            }
        }
    }
}

// The single predicate that picks the parallel-epilogue small-N / pair kernels (exported for the live-toggle test).
bool qw4_v18_bf16_gemv_par_selected() { return !bf16_gemv_v2_disabled(); }

cudaError_t launch_bf16_gemv(cudaStream_t s, const Qw4GemvParams& p, const uint16_t* x, const uint16_t* w, void* y,
                             uint16_t* hc_x, const uint16_t* hc_inj) {
    const uint32_t R = qw4_minu(p.rows, QW4_MAX_ROWS);
    if (p.n <= 512u && p.k >= 1024u) {
        const bool par = qw4_v18_bf16_gemv_par_selected(); // v0.18 parallel cross-warp epilogue (0-bit identical)
        if (R == 1u) {
            qw4_bf16_gemv_smalln_r1<<<dim3(p.n), dim3(256), 0, s>>>(x, w, y, hc_x, hc_inj, p);
        } else if (R <= 2u) {
            if (par) {
                qw4_bf16_gemv_smalln<2u, true><<<dim3(p.n), dim3(256), 0, s>>>(x, w, y, hc_x, hc_inj, p);
            } else {
                qw4_bf16_gemv_smalln<2u><<<dim3(p.n), dim3(256), 0, s>>>(x, w, y, hc_x, hc_inj, p);
            }
        } else if (R <= 4u) {
            if (par) {
                qw4_bf16_gemv_smalln<4u, true><<<dim3(p.n), dim3(256), 0, s>>>(x, w, y, hc_x, hc_inj, p);
            } else {
                qw4_bf16_gemv_smalln<4u><<<dim3(p.n), dim3(256), 0, s>>>(x, w, y, hc_x, hc_inj, p);
            }
        } else if (par) {
            qw4_bf16_gemv_smalln<QW4_MAX_ROWS, true><<<dim3(p.n), dim3(256), 0, s>>>(x, w, y, hc_x, hc_inj, p);
        } else {
            qw4_bf16_gemv_smalln<QW4_MAX_ROWS><<<dim3(p.n), dim3(256), 0, s>>>(x, w, y, hc_x, hc_inj, p);
        }
    } else {
        const dim3 grid(qw4_ceil_div(p.n, 8u));
        if (!bf16_gemv_fast_disabled()) {
            // v0.12.0: <= 32 KiB dynamic SMEM (never an opt-in / attribute call: CUDA Graph capture safe).
            const size_t smem_bytes = size_t(qw4_bf16_smem_vecs(R, p.k)) * sizeof(uint4);
            if (R == 1u) {
                qw4_bf16_gemv_fast<1u><<<grid, dim3(256), smem_bytes, s>>>(x, w, y, hc_x, hc_inj, p);
            } else if (R <= 2u) {
                qw4_bf16_gemv_fast<2u><<<grid, dim3(256), smem_bytes, s>>>(x, w, y, hc_x, hc_inj, p);
            } else if (R <= 4u) {
                qw4_bf16_gemv_fast<4u><<<grid, dim3(256), smem_bytes, s>>>(x, w, y, hc_x, hc_inj, p);
            } else {
                qw4_bf16_gemv_fast<QW4_MAX_ROWS><<<grid, dim3(256), smem_bytes, s>>>(x, w, y, hc_x, hc_inj, p);
            }
        } else if (R == 1u) {
            qw4_bf16_gemv_r1<<<grid, dim3(256), 0, s>>>(x, w, y, hc_x, hc_inj, p);
        } else {
            const size_t smem_bytes = size_t(qw4_bf16_smem_vecs(R, p.k)) * sizeof(uint4);
            if (R <= 2u) {
                qw4_bf16_gemv<2u><<<grid, dim3(256), smem_bytes, s>>>(x, w, y, hc_x, hc_inj, p);
            } else if (R <= 4u) {
                qw4_bf16_gemv<4u><<<grid, dim3(256), smem_bytes, s>>>(x, w, y, hc_x, hc_inj, p);
            } else {
                qw4_bf16_gemv<QW4_MAX_ROWS><<<grid, dim3(256), smem_bytes, s>>>(x, w, y, hc_x, hc_inj, p);
            }
        }
    }
    return cudaGetLastError();
}

cudaError_t launch_bf16_gemv_pair(cudaStream_t s, const Qw4GemvPairParams& p, const uint16_t* x, const uint16_t* w0,
                                  const uint16_t* w1, uint16_t* y0, uint16_t* y1) {
    const uint32_t R = qw4_minu(p.rows, QW4_MAX_ROWS);
    const dim3     grid(p.n0 + p.n1);
    const bool     par = qw4_v18_bf16_gemv_par_selected(); // v0.18 parallel cross-warp epilogue (0-bit identical)
    if (R == 1u) {
        qw4_bf16_gemv_pair_r1<<<grid, dim3(256), 0, s>>>(x, w0, w1, y0, y1, p);
    } else if (R <= 2u) {
        if (par) {
            qw4_bf16_gemv_pair<2u, true><<<grid, dim3(256), 0, s>>>(x, w0, w1, y0, y1, p);
        } else {
            qw4_bf16_gemv_pair<2u><<<grid, dim3(256), 0, s>>>(x, w0, w1, y0, y1, p);
        }
    } else if (R <= 4u) {
        if (par) {
            qw4_bf16_gemv_pair<4u, true><<<grid, dim3(256), 0, s>>>(x, w0, w1, y0, y1, p);
        } else {
            qw4_bf16_gemv_pair<4u><<<grid, dim3(256), 0, s>>>(x, w0, w1, y0, y1, p);
        }
    } else if (par) {
        qw4_bf16_gemv_pair<QW4_MAX_ROWS, true><<<grid, dim3(256), 0, s>>>(x, w0, w1, y0, y1, p);
    } else {
        qw4_bf16_gemv_pair<QW4_MAX_ROWS><<<grid, dim3(256), 0, s>>>(x, w0, w1, y0, y1, p);
    }
    return cudaGetLastError();
}

// Test hook (no -rdc: only this TU can name the kernel symbols): max localSizeBytes over every v0.18 variant.
cudaError_t qw4_v18_bf16_gemv_local_bytes(uint32_t* max_local, uint32_t* n_kernels) {
    uint32_t           mx = 0u;
    uint32_t           n  = 0u;
    cudaFuncAttributes fa{};
    const auto         probe = [&](auto* fn) -> cudaError_t {
        const cudaError_t e = cudaFuncGetAttributes(&fa, fn);
        if (e != cudaSuccess) {
            (void)cudaGetLastError();
            return e;
        }
        const uint32_t lb = fa.localSizeBytes > 0xFFFFFFFFull ? 0xFFFFFFFFu : static_cast<uint32_t>(fa.localSizeBytes);
        mx                = lb > mx ? lb : mx;
        ++n;
        return cudaSuccess;
    };
    cudaError_t e = probe(qw4_bf16_gemv_smalln<2u, true>);
    if (e == cudaSuccess) {
        e = probe(qw4_bf16_gemv_smalln<4u, true>);
    }
    if (e == cudaSuccess) {
        e = probe(qw4_bf16_gemv_smalln<QW4_MAX_ROWS, true>);
    }
    if (e == cudaSuccess) {
        e = probe(qw4_bf16_gemv_pair<2u, true>);
    }
    if (e == cudaSuccess) {
        e = probe(qw4_bf16_gemv_pair<4u, true>);
    }
    if (e == cudaSuccess) {
        e = probe(qw4_bf16_gemv_pair<QW4_MAX_ROWS, true>);
    }
    if (e == cudaSuccess) {
        *max_local = mx;
        *n_kernels = n;
    }
    return e;
}

} // namespace stator::qwen4::detail

namespace stator::qwen4::nvfp4::detail {

namespace {

template <typename F> void probe_local_bf16(F* fn, const char* name, uint32_t* mx, uint32_t* n, Status* st) {
    if (!st->ok()) {
        return;
    }
    cudaFuncAttributes fa{};
    const cudaError_t  e = cudaFuncGetAttributes(&fa, fn);
    if (e != cudaSuccess) {
        (void)cudaGetLastError();
        *st = Status::Err(ErrorCode::BackendError, std::string(name) + ": " + cudaGetErrorString(e));
        return;
    }
    const uint32_t lb = fa.localSizeBytes > 0xFFFFFFFFull ? 0xFFFFFFFFu : static_cast<uint32_t>(fa.localSizeBytes);
    *mx               = lb > *mx ? lb : *mx;
    ++*n;
}

} // namespace

Status bf16_gemv_v12_local_bytes_for_test(uint32_t* max_local, uint32_t* n_kernels) {
    namespace q4 = ::stator::qwen4::detail;
    uint32_t mx = 0u, n = 0u;
    Status   st = Status::Ok();
    probe_local_bf16(q4::qw4_bf16_gemv_fast<1u>, "qw4_bf16_gemv_fast<1>", &mx, &n, &st);
    probe_local_bf16(q4::qw4_bf16_gemv_fast<2u>, "qw4_bf16_gemv_fast<2>", &mx, &n, &st);
    probe_local_bf16(q4::qw4_bf16_gemv_fast<4u>, "qw4_bf16_gemv_fast<4>", &mx, &n, &st);
    probe_local_bf16(q4::qw4_bf16_gemv_fast<QW4_MAX_ROWS>, "qw4_bf16_gemv_fast<8>", &mx, &n, &st);
    if (max_local != nullptr) {
        *max_local = mx;
    }
    if (n_kernels != nullptr) {
        *n_kernels = n;
    }
    return st;
}

} // namespace stator::qwen4::nvfp4::detail
