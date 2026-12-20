// src/models/qwen4/kernels/qw4_prefill_mma.cu — Qwen4 v0.2.0 SM121 (`sm_121a`) tensor-core PROMPT prefill:
// cuBLASLt BF16 GEMM, HcWrite epilogue, single-launch any-rows exact GEMV replica, and the expert-grouped
// FP8_Block128 routed-MoE GEMMs on warp-level `mma.sync.aligned.m16n8k16` BF16 (FP32 accumulate).
//
// Fast-math TU (`*_mma.cu`, CudaBlackwell.cmake: --use_fast_math => ftz / approximate div & exp). Every op that must
// stay bitwise identical to the IEEE-strict exact kernels (the GEMV replica and the HcWrite element update) uses
// non-ftz inline PTX (`fma.rn.f32`, `add.rn.f32`, `mul.rn.f32`) so the compile flags cannot change their results.
//
// No sm_100a-only tensor-memory instructions (sm_121a has none): the MoE GEMMs use only `mma.sync` (warp-level) + shared memory.
//
// Row-major -> column-major cuBLASLt mapping for y[rows, N] = x[rows, K] . W[N, K]^T:
//   W  row-major [N, K] (ld K)        == col-major [K, N]    (ld K)        -> A, transa = T  => op(A) = [N, K]
//   x  row-major [rows, K] (ld xs)    == col-major [K, rows] (ld xs)       -> B, transb = N  => op(B) = [K, rows]
//   y  row-major [rows, N] (ld ys)    == col-major [N, rows] (ld ys)       -> C = D,  m = N, n = rows, k = K.

#include "qw4_prefill_dispatch.hpp"

#include "qw4_common.cuh"

#include <cublasLt.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <map>
#include <mutex>
#include <string>
#include <tuple>
#include <utility>

namespace stator::qwen4::detail {

// ===============================================================================================================
// Non-ftz IEEE RN primitives (inline PTX is immune to --use_fast_math / --ftz=true).
// ===============================================================================================================
__device__ __forceinline__ float qw4m_fma_rn(float a, float b, float c) {
    float d;
    asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(d) : "f"(a), "f"(b), "f"(c));
    return d;
}

__device__ __forceinline__ float qw4m_add_rn(float a, float b) {
    float d;
    asm("add.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
    return d;
}

__device__ __forceinline__ float qw4m_mul_rn(float a, float b) {
    float d;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
    return d;
}

// == qw4_warp_sum (same xor tree 16, 8, 4, 2, 1), non-ftz adds.
__device__ __forceinline__ float qw4m_warp_sum(float v) {
    v = qw4m_add_rn(v, __shfl_xor_sync(kQw4FullMask, v, 16));
    v = qw4m_add_rn(v, __shfl_xor_sync(kQw4FullMask, v, 8));
    v = qw4m_add_rn(v, __shfl_xor_sync(kQw4FullMask, v, 4));
    v = qw4m_add_rn(v, __shfl_xor_sync(kQw4FullMask, v, 2));
    v = qw4m_add_rn(v, __shfl_xor_sync(kQw4FullMask, v, 1));
    return v;
}

// == qw4_hc_write_elem: X_s <- rA(X_s + rA(y * inj_s)), non-ftz.
__device__ __forceinline__ uint16_t qw4m_hc_write_elem(uint16_t x_bits, float y, float inj) {
    const float t = qw4_rA(qw4m_mul_rn(y, inj));
    return qw4_f2bf(qw4m_add_rn(qw4_bf2f(x_bits), t));
}

// == qw4m_gemv_store_row: exact scalar store + optional fused HcWrite (lane 0 only).
__device__ __forceinline__ void qw4m_gemv_store_row(void* y, uint16_t* hc_x, const uint16_t* hc_inj,
                                                      const Qw4GemvParams& p, uint64_t rr, uint32_t n, float s) {
    if (p.out_f32 != 0u) {
        reinterpret_cast<float*>(y)[rr * p.y_stride + n] = s;
        return;
    }
    const uint16_t yb = qw4_f2bf(s);
    reinterpret_cast<uint16_t*>(y)[rr * p.y_stride + n] = yb;
    if (p.hc_fuse != 0u) {
        const float yv = qw4_bf2f(yb);
        for (uint32_t st = 0u; st < p.hc_count; ++st) {
            const uint64_t xi  = rr * p.hc_row_stride + uint64_t(st) * p.n + n;
            const float    inj = qw4_bf2f(hc_inj[rr * p.inj_stride + st]);
            hc_x[xi]           = qw4m_hc_write_elem(hc_x[xi], yv, inj);
        }
    }
}

// ===============================================================================================================
// qw4_prefill_gemv_rows: bitwise replica of qw4_bf16_gemv over ANY row count in one launch.
// Grid (ceil(N / 8), ceil(rows / 8)) x 256: block (bx, by) == the exact kernel's block bx of the 8-row chunk by.
// ===============================================================================================================
__global__ void qw4_prefill_gemv_rows(const uint16_t* x, const uint16_t* w, void* y, uint16_t* hc_x, const uint16_t* hc_inj, Qw4GemvParams p) {
    const uint32_t sg   = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n    = blockIdx.x * 8u + sg;
    const uint32_t r0   = blockIdx.y * QW4_MAX_ROWS;
    if (n >= p.n || r0 >= p.rows) {
        return; // warp-uniform
    }
    const uint32_t  R  = qw4_minu(p.rows - r0, QW4_MAX_ROWS);
    const uint32_t  kv = p.k >> 3;
    const uint4*    w4 = reinterpret_cast<const uint4*>(w) + uint64_t(n) * uint64_t(kv);
    const uint16_t* xb = x + uint64_t(r0) * uint64_t(p.x_stride);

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
                const uint4* x4 = reinterpret_cast<const uint4*>(xb + uint64_t(r) * uint64_t(p.x_stride));
                float xf[8];
                qw4_unpack8(x4[c], xf);
                float a = acc[r];
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    a = qw4m_fma_rn(wf[j], xf[j], a);
                }
                acc[r] = a;
            }
        }
    }
#pragma unroll
    for (uint32_t r = 0u; r < QW4_MAX_ROWS; ++r) {
        if (r < R) { // warp-uniform
            const float    s  = qw4m_warp_sum(acc[r]);
            const uint64_t rr = uint64_t(r0) + r;
            if (lane == 0u) {
                qw4m_gemv_store_row(y, hc_x, hc_inj, p, rr, n, s);
            }
        }
    }
}

// ===============================================================================================================
// qw4_prefill_gemv_smalln_le8 / qw4_prefill_gemv_smalln_smem<kNPasses> (v0.15):
//   Vectorized small-N prefill GEMV for N <= 64 that preserves the EXACT IEEE RN FMA sequence of qw4_bf16_gemv
//   (c = lane, lane+32, ..., j = 0..7, qw4m_warp_sum) => 0-bit diff, LOCAL: 0, while reading x ONCE per CTA!
//   * le8 (1 <= N <= 8): 8 warps/CTA, 1 row per warp -> 100% warp active, single x load across all N cols.
//   * smem<1|2> (9 <= N <= 64): 2 rows/CTA x 4 col-warps/row sharing 1 KiB SMEM x tile -> 1x x read + 4-way reuse.
// ===============================================================================================================
__launch_bounds__(256)
__global__ void qw4_prefill_gemv_smalln_le8(const uint16_t* x, const uint16_t* w, void* y, uint16_t* hc_x,
                                            const uint16_t* hc_inj, Qw4GemvParams p) {
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t rr   = blockIdx.y * 8u + warp;
    if (rr >= p.rows) {
        return; // warp-uniform
    }
    const uint32_t kv = p.k >> 3;
    const uint4*   x4 = reinterpret_cast<const uint4*>(x + uint64_t(rr) * uint64_t(p.x_stride));
    const uint4*   w4 = reinterpret_cast<const uint4*>(w);

    float acc[8];
#pragma unroll
    for (uint32_t n = 0u; n < 8u; ++n) {
        acc[n] = 0.0f;
    }
    for (uint32_t c = lane; c < kv; c += 32u) {
        float xf[8];
        qw4_unpack8(__ldg(&x4[c]), xf);
#pragma unroll
        for (uint32_t n = 0u; n < 8u; ++n) {
            if (n < p.n) {
                float wf[8];
                qw4_unpack8(__ldg(&w4[uint64_t(n) * uint64_t(kv) + c]), wf);
                float a = acc[n];
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    a = qw4m_fma_rn(wf[j], xf[j], a);
                }
                acc[n] = a;
            }
        }
    }
#pragma unroll
    for (uint32_t n = 0u; n < 8u; ++n) {
        if (n < p.n) {
            const float s = qw4m_warp_sum(acc[n]);
            if (lane == 0u) {
                qw4m_gemv_store_row(y, hc_x, hc_inj, p, uint64_t(rr), n, s);
            }
        }
    }
}

template <uint32_t kNPasses>
__launch_bounds__(256)
__global__ void qw4_prefill_gemv_smalln_smem(const uint16_t* x, const uint16_t* w, void* y, uint16_t* hc_x,
                                             const uint16_t* hc_inj, Qw4GemvParams p) {
    static_assert(kNPasses == 1u || kNPasses == 2u, "kNPasses must be 1 or 2");
    __shared__ __align__(16) uint4 smem_x[2u][32u]; // 1,024 B: 2 rows x 32 lanes (256 BF16 elements)

    const uint32_t warp  = threadIdx.x >> 5;
    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t r_loc = warp >> 2;  // 0..1
    const uint32_t w_col = warp & 3u;  // 0..3 (8 cols per warp = 32 cols per pass)
    const uint32_t rr    = blockIdx.y * 2u + r_loc;
    const bool     r_ok  = (rr < p.rows);
    const uint32_t kv    = p.k >> 3;
    const uint4*   x4    = r_ok ? reinterpret_cast<const uint4*>(x + uint64_t(rr) * uint64_t(p.x_stride)) : nullptr;
    const uint4*   w4    = reinterpret_cast<const uint4*>(w);

    float acc[kNPasses][8];
#pragma unroll
    for (uint32_t ps = 0u; ps < kNPasses; ++ps) {
#pragma unroll
        for (uint32_t sub = 0u; sub < 8u; ++sub) {
            acc[ps][sub] = 0.0f;
        }
    }

    for (uint32_t c0 = 0u; c0 < kv; c0 += 32u) {
        const uint32_t c = c0 + lane;
        if (w_col == 0u) {
            smem_x[r_loc][lane] = (r_ok && c < kv) ? __ldg(&x4[c]) : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();
        if (r_ok && c < kv) {
            float xf[8];
            qw4_unpack8(smem_x[r_loc][lane], xf);
#pragma unroll
            for (uint32_t ps = 0u; ps < kNPasses; ++ps) {
#pragma unroll
                for (uint32_t sub = 0u; sub < 8u; ++sub) {
                    const uint32_t n = ps * 32u + w_col * 8u + sub;
                    if (n < p.n) {
                        float wf[8];
                        qw4_unpack8(__ldg(&w4[uint64_t(n) * uint64_t(kv) + c]), wf);
                        float a = acc[ps][sub];
#pragma unroll
                        for (uint32_t j = 0u; j < 8u; ++j) {
                            a = qw4m_fma_rn(wf[j], xf[j], a);
                        }
                        acc[ps][sub] = a;
                    }
                }
            }
        }
        __syncthreads();
    }

    if (r_ok) {
#pragma unroll
        for (uint32_t ps = 0u; ps < kNPasses; ++ps) {
#pragma unroll
            for (uint32_t sub = 0u; sub < 8u; ++sub) {
                const uint32_t n = ps * 32u + w_col * 8u + sub;
                if (n < p.n) {
                    const float s = qw4m_warp_sum(acc[ps][sub]);
                    if (lane == 0u) {
                        qw4m_gemv_store_row(y, hc_x, hc_inj, p, uint64_t(rr), n, s);
                    }
                }
            }
        }
    }
}

// ===============================================================================================================
// qw4_prefill_hc_write: HcWrite epilogue after the cuBLASLt GEMM. Grid (ceil(N / 256), rows) x 256.
// Same indexing as the fused GEMV epilogue: X[r * hc_row_stride + s * N + n].
// ===============================================================================================================
__global__ void qw4_prefill_hc_write(uint16_t* hx, const uint16_t* y, const uint16_t* inj, Qw4HcWriteParams p) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r = blockIdx.y;
    if (c >= p.d_model || r >= p.rows) {
        return;
    }
    const float yv = qw4_bf2f(y[uint64_t(r) * p.y_stride + c]);
    for (uint32_t s = 0u; s < p.hc_count; ++s) {
        const uint64_t xi = uint64_t(r) * p.x_row_stride + uint64_t(s) * p.d_model + c;
        hx[xi] = qw4m_hc_write_elem(hx[xi], yv, qw4_bf2f(inj[uint64_t(r) * p.inj_stride + s]));
    }
}

// ===============================================================================================================
// Routed-expert grouping: count -> scan (offsets + tile list) -> scatter (pairs grouped by expert).
// ===============================================================================================================
__global__ void qw4_prefill_moe_count(const int32_t* ids, uint32_t n_pairs, uint32_t n_experts, uint32_t* counts, uint16_t* y, uint32_t d_model) {
    const uint32_t pi = blockIdx.x * blockDim.x + threadIdx.x;
    if (pi >= n_pairs) {
        return;
    }
    const int32_t e = ids[pi];
    if (e >= 0 && uint32_t(e) < n_experts) {
        atomicAdd(&counts[uint32_t(e)], 1u);
    } else {
        // Invalid expert id: this pair contributes exactly 0 to the combine (deterministic, never garbage).
        uint16_t* yr = y + uint64_t(pi) * d_model;
        for (uint32_t d = 0u; d < d_model; ++d) {
            yr[d] = 0u;
        }
    }
}

// Single thread (E <= 1024, tiles <= ceil(P / 64) + E): exclusive prefix + tile list in ascending expert order.
__global__ void qw4_prefill_moe_scan(const uint32_t* counts, uint32_t n_experts, uint32_t tile_m, uint32_t* offsets, uint32_t* n_tiles, uint32_t* tile_e, uint32_t* tile_m0) {
    if (threadIdx.x != 0u || blockIdx.x != 0u) {
        return;
    }
    uint32_t off = 0u;
    uint32_t t   = 0u;
    for (uint32_t e = 0u; e < n_experts; ++e) {
        const uint32_t c = counts[e];
        offsets[e]       = off;
        for (uint32_t m0 = 0u; m0 < c; m0 += tile_m) {
            tile_e[t]  = e;
            tile_m0[t] = m0;
            ++t;
        }
        off += c;
    }
    offsets[n_experts] = off;
    n_tiles[0]         = t;
}

__global__ void qw4_prefill_moe_scatter(const int32_t* ids, uint32_t n_pairs, uint32_t n_experts, const uint32_t* offsets, uint32_t* cursor, uint32_t* perm) {
    const uint32_t pi = blockIdx.x * blockDim.x + threadIdx.x;
    if (pi >= n_pairs) {
        return;
    }
    const int32_t e = ids[pi];
    if (e >= 0 && uint32_t(e) < n_experts) {
        const uint32_t slot = atomicAdd(&cursor[uint32_t(e)], 1u);
        perm[offsets[uint32_t(e)] + slot] = pi;
    }
}

// ===============================================================================================================
// qw4_prefill_fp8b128_moe_mma<kGateUp>: expert-grouped FP8_Block128 GEMM tile on mma.sync m16n8k16 BF16.
//   Block = one (expert tile of BM = 64 token-pairs) x (BN = 64 output features); 256 threads = 8 warps in a 2 (M) x
//   4 (N) grid, each warp 32 x 16 = 2 x 2 m16n8 accumulator tiles. BK = 32, register-prefetched single smem stage.
//   A rows are gathered per pair (gate_up: x[pair / top_k], down: h[pair]); B = e4m3 weight rows dequantised EXACTLY
//   to BF16 (e4m3 has a 3-bit mantissa) and the F32 block scale is applied per 128-wide K block:
//       tot = fma(S[n / 128, kb], partial_kb, tot)     (BN = 64 never straddles a 128-row scale block)
//   gate_up (two B operands): h = rA(rA(silu(rA(g))) * rA(u)) -> h[pair, n]
//   down:                     y = rA(rA(acc) * w[pair])         -> y[pair, n]
// ===============================================================================================================
struct Qw4PrefillMoeParams {
    uint32_t top_k;
    uint32_t k_dim;    // reduction dim: D (gate_up) | I (down)
    uint32_t n_dim;    // output dim:    I (gate_up) | D (down)
    uint32_t a_stride; // elements between gathered A rows: D (x) | I (h)
};

inline constexpr uint32_t kQw4MoeBM  = 64u;
inline constexpr uint32_t kQw4MoeBN  = 64u;
inline constexpr uint32_t kQw4MoeBK  = 32u;
inline constexpr uint32_t kQw4MoeLDS = kQw4MoeBK + 8u; // padded smem row (80 B): conflict-free fragment loads
inline constexpr uint32_t kQw4NoPair = 0xFFFFFFFFu;

__device__ __forceinline__ uint32_t qw4m_ld32(const uint16_t* p) {
    return *reinterpret_cast<const uint32_t*>(p);
}

// e4m3 byte -> BF16 bits (exact: the E4M3 value has <= 4 significant bits; NaN stays NaN).
__device__ __forceinline__ uint32_t qw4m_e4m3_bf16(uint32_t v) {
    return __float_as_uint(qw4_e4m3_to_f32(v & 0xFFu)) >> 16;
}

// 8 e4m3 bytes (lo, hi words) -> 8 BF16 packed in a uint4 (element 2i = low half of word i).
__device__ __forceinline__ uint4 qw4m_dequant8(uint32_t lo, uint32_t hi) {
    uint4 o;
    o.x = qw4m_e4m3_bf16(lo) | (qw4m_e4m3_bf16(lo >> 8) << 16);
    o.y = qw4m_e4m3_bf16(lo >> 16) | (qw4m_e4m3_bf16(lo >> 24) << 16);
    o.z = qw4m_e4m3_bf16(hi) | (qw4m_e4m3_bf16(hi >> 8) << 16);
    o.w = qw4m_e4m3_bf16(hi >> 16) | (qw4m_e4m3_bf16(hi >> 24) << 16);
    return o;
}

__device__ __forceinline__ void qw4m_mma_bf16_16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, "
                 "{%8, %9}, {%0, %1, %2, %3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

template <bool kGateUp>
__launch_bounds__(256)
__global__ void qw4_prefill_fp8b128_moe_mma(const uint16_t* asrc, const uint8_t* w0, const float* s0, const uint8_t* w1, const float* s1, const uint32_t* offsets, const uint32_t* n_tiles, const uint32_t* tile_e, const uint32_t* tile_m0, const uint32_t* perm, const uint16_t* wts, uint16_t* out, Qw4PrefillMoeParams p) {
    constexpr uint32_t BM  = kQw4MoeBM;
    constexpr uint32_t BN  = kQw4MoeBN;
    constexpr uint32_t BK  = kQw4MoeBK;
    constexpr uint32_t LDS = kQw4MoeLDS;
    constexpr uint32_t NB  = kGateUp ? 2u : 1u;

    __shared__ __align__(16) uint16_t sa[BM * LDS];
    __shared__ __align__(16) uint16_t sb[NB][BN * LDS];
    __shared__ uint32_t spair[BM];

    const uint32_t tile = blockIdx.y;
    if (tile >= n_tiles[0]) {
        return; // block-uniform
    }
    const uint32_t e    = tile_e[tile];
    const uint32_t m0   = tile_m0[tile];
    const uint32_t g0   = offsets[e];
    const uint32_t cnt  = offsets[e + 1u] - g0;
    const uint32_t n0   = blockIdx.x * BN;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wm   = warp & 1u;  // 32-row half
    const uint32_t wn   = warp >> 1u; // 16-col quarter
    const uint32_t gid  = lane >> 2;
    const uint32_t tig  = lane & 3u;

    if (tid < BM) {
        spair[tid] = (m0 + tid < cnt) ? perm[g0 + m0 + tid] : kQw4NoPair;
    }
    __syncthreads();

    // Loader mapping: thread -> (row = tid / 4, 8-element chunk = tid % 4) of the 64 x 32 A and B tiles.
    const uint32_t lrow = tid >> 2;
    const uint32_t lch  = tid & 3u;
    const uint32_t lp   = spair[lrow];
    const bool     a_ok = lp != kQw4NoPair;
    const uint64_t arow_idx = a_ok ? (kGateUp ? uint64_t(lp / p.top_k) : uint64_t(lp)) : 0u;
    const uint16_t* arow = asrc + arow_idx * p.a_stride + lch * 8u;
    const uint64_t  wrow = (uint64_t(e) * p.n_dim + n0 + lrow) * uint64_t(p.k_dim) + lch * 8u;
    const uint32_t  nkb  = p.k_dim >> 7;
    const uint64_t  srow = (uint64_t(e) * (p.n_dim >> 7) + (n0 >> 7)) * uint64_t(nkb);
    // Operand b (< NB) weight row / scale row; slot 1 aliases slot 0 for the single-operand down GEMM.
    const uint8_t* const brow[2] = {w0 + wrow, (kGateUp ? w1 : w0) + wrow};
    const float* const   srw[2]  = {s0 + srow, (kGateUp ? s1 : s0) + srow};

    float part[NB][2][2][4];
    float tot[NB][2][2][4];
#pragma unroll
    for (uint32_t b = 0u; b < NB; ++b) {
#pragma unroll
        for (uint32_t mt = 0u; mt < 2u; ++mt) {
#pragma unroll
            for (uint32_t nt = 0u; nt < 2u; ++nt) {
#pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    part[b][mt][nt][i] = 0.0f;
                    tot[b][mt][nt][i]  = 0.0f;
                }
            }
        }
    }

    // Register prefetch of k-tile 0.
    uint4    ra = a_ok ? *reinterpret_cast<const uint4*>(arow) : make_uint4(0u, 0u, 0u, 0u);
    uint32_t rb[NB][2];
#pragma unroll
    for (uint32_t b = 0u; b < NB; ++b) {
        rb[b][0] = *reinterpret_cast<const uint32_t*>(brow[b]);
        rb[b][1] = *reinterpret_cast<const uint32_t*>(brow[b] + 4u);
    }

    const uint32_t nk = p.k_dim / BK;
    for (uint32_t kt = 0u; kt < nk; ++kt) {
        // Stage the prefetched tile (B dequantised exactly to BF16).
        *reinterpret_cast<uint4*>(&sa[lrow * LDS + lch * 8u]) = ra;
#pragma unroll
        for (uint32_t b = 0u; b < NB; ++b) {
            *reinterpret_cast<uint4*>(&sb[b][lrow * LDS + lch * 8u]) = qw4m_dequant8(rb[b][0], rb[b][1]);
        }
        __syncthreads();

        // Prefetch the next k-tile while this one is consumed.
        if (kt + 1u < nk) {
            const uint32_t k1 = (kt + 1u) * BK;
            ra = a_ok ? *reinterpret_cast<const uint4*>(arow + k1) : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
            for (uint32_t b = 0u; b < NB; ++b) {
                rb[b][0] = *reinterpret_cast<const uint32_t*>(brow[b] + k1);
                rb[b][1] = *reinterpret_cast<const uint32_t*>(brow[b] + k1 + 4u);
            }
        }

#pragma unroll
        for (uint32_t ks = 0u; ks < BK / 16u; ++ks) {
            const uint32_t kc = ks * 16u + tig * 2u;
            uint32_t       af[2][4];
#pragma unroll
            for (uint32_t mt = 0u; mt < 2u; ++mt) {
                const uint32_t r = wm * 32u + mt * 16u + gid;
                af[mt][0] = qw4m_ld32(&sa[r * LDS + kc]);
                af[mt][1] = qw4m_ld32(&sa[(r + 8u) * LDS + kc]);
                af[mt][2] = qw4m_ld32(&sa[r * LDS + kc + 8u]);
                af[mt][3] = qw4m_ld32(&sa[(r + 8u) * LDS + kc + 8u]);
            }
#pragma unroll
            for (uint32_t b = 0u; b < NB; ++b) {
#pragma unroll
                for (uint32_t nt = 0u; nt < 2u; ++nt) {
                    const uint32_t c  = wn * 16u + nt * 8u + gid;
                    const uint32_t b0 = qw4m_ld32(&sb[b][c * LDS + kc]);
                    const uint32_t b1 = qw4m_ld32(&sb[b][c * LDS + kc + 8u]);
#pragma unroll
                    for (uint32_t mt = 0u; mt < 2u; ++mt) {
                        qw4m_mma_bf16_16816(part[b][mt][nt], af[mt], b0, b1);
                    }
                }
            }
        }

        // Close a 128-wide K block: tot += S * partial.
        if ((kt & 3u) == 3u) {
            const uint32_t kb    = kt >> 2;
            const float    sv[2] = {srw[0][kb], srw[1][kb]};
#pragma unroll
            for (uint32_t b = 0u; b < NB; ++b) {
#pragma unroll
                for (uint32_t mt = 0u; mt < 2u; ++mt) {
#pragma unroll
                    for (uint32_t nt = 0u; nt < 2u; ++nt) {
#pragma unroll
                        for (uint32_t i = 0u; i < 4u; ++i) {
                            tot[b][mt][nt][i]  = fmaf(part[b][mt][nt][i], sv[b], tot[b][mt][nt][i]);
                            part[b][mt][nt][i] = 0.0f;
                        }
                    }
                }
            }
        }
        __syncthreads(); // smem stage is overwritten next iteration
    }

    // Epilogue: accumulator (half h) covers local row gid + 8h, columns 2 tig, 2 tig + 1.
#pragma unroll
    for (uint32_t mt = 0u; mt < 2u; ++mt) {
#pragma unroll
        for (uint32_t hf = 0u; hf < 2u; ++hf) {
            const uint32_t lr   = wm * 32u + mt * 16u + gid + hf * 8u;
            const uint32_t pair = spair[lr];
            if (pair == kQw4NoPair) {
                continue;
            }
#pragma unroll
            for (uint32_t nt = 0u; nt < 2u; ++nt) {
                const uint32_t n = n0 + wn * 16u + nt * 8u + tig * 2u;
                uint32_t       packed;
                if constexpr (kGateUp) {
                    uint32_t hb[2];
#pragma unroll
                    for (uint32_t j = 0u; j < 2u; ++j) {
                        const float g = qw4_rA(tot[0][mt][nt][hf * 2u + j]);
                        const float u = qw4_rA(tot[NB - 1u][mt][nt][hf * 2u + j]);
                        hb[j] = qw4_f2bf(qw4_rA(qw4_silu(g)) * u);
                    }
                    packed = hb[0] | (hb[1] << 16);
                } else {
                    const float wk = qw4_bf2f(wts[pair]);
                    uint32_t    yb[2];
#pragma unroll
                    for (uint32_t j = 0u; j < 2u; ++j) {
                        yb[j] = qw4_f2bf(qw4_rA(tot[0][mt][nt][hf * 2u + j]) * wk);
                    }
                    packed = yb[0] | (yb[1] << 16);
                }
                *reinterpret_cast<uint32_t*>(out + uint64_t(pair) * p.n_dim + n) = packed;
            }
        }
    }
}

} // namespace stator::qwen4::detail

namespace stator::qwen4::prefill::detail {

namespace q4 = ::stator::qwen4::detail;

namespace {

inline cudaStream_t as_stream(void* s) noexcept {
    return static_cast<cudaStream_t>(s);
}

Status cuda_status(cudaError_t e, const char* what) {
    return Status::Err(ErrorCode::BackendError, std::string(what) + ": " + cudaGetErrorString(e));
}

Status last_launch(const char* what) {
    const cudaError_t e = cudaGetLastError();
    return e == cudaSuccess ? Status::Ok() : cuda_status(e, what);
}

// ---------------------------------------------------------------------------------------------------------------
// cuBLASLt resources: one handle per device, one fixed workspace per (device, stream), heuristic cache per shape.
// Intentionally heap-allocated and never destroyed by static destructors (the CUDA context may already be gone at
// exit); release_resources() frees everything explicitly.
// ---------------------------------------------------------------------------------------------------------------
constexpr uint64_t kLtWorkspaceBytes = 8ull << 20;

struct LtWorkspace {
    void*    ptr   = nullptr;
    uint64_t bytes = 0;
};

struct LtAlgo {
    bool                  ok = false;
    cublasLtMatmulAlgo_t  algo{};
    uint64_t              ws = 0;
};

using LtKey = std::tuple<int, uint64_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t>;

struct LtState {
    std::mutex                                     mu;
    std::map<int, cublasLtHandle_t>                handles;
    std::map<std::pair<int, uintptr_t>, LtWorkspace> workspaces;
    std::map<LtKey, LtAlgo>                        algos;
};

LtState& lt_state() {
    static LtState* st = new LtState();
    return *st;
}

uint32_t ptr_align(const void* p) noexcept {
    const uintptr_t v = reinterpret_cast<uintptr_t>(p);
    if (v == 0u) {
        return 256u;
    }
    const uintptr_t low = v & (~v + 1u);
    return low >= 256u ? 256u : static_cast<uint32_t>(low);
}

const char* lt_status_name(cublasStatus_t st) noexcept {
    switch (st) {
    case CUBLAS_STATUS_SUCCESS: return "CUBLAS_STATUS_SUCCESS";
    case CUBLAS_STATUS_NOT_INITIALIZED: return "CUBLAS_STATUS_NOT_INITIALIZED";
    case CUBLAS_STATUS_ALLOC_FAILED: return "CUBLAS_STATUS_ALLOC_FAILED";
    case CUBLAS_STATUS_INVALID_VALUE: return "CUBLAS_STATUS_INVALID_VALUE";
    case CUBLAS_STATUS_ARCH_MISMATCH: return "CUBLAS_STATUS_ARCH_MISMATCH";
    case CUBLAS_STATUS_EXECUTION_FAILED: return "CUBLAS_STATUS_EXECUTION_FAILED";
    case CUBLAS_STATUS_INTERNAL_ERROR: return "CUBLAS_STATUS_INTERNAL_ERROR";
    case CUBLAS_STATUS_NOT_SUPPORTED: return "CUBLAS_STATUS_NOT_SUPPORTED";
    default: return "CUBLAS_STATUS_<other>";
    }
}

Status lt_err(cublasStatus_t st, const char* what) {
    return Status::Err(ErrorCode::BackendError, std::string(what) + ": " + lt_status_name(st));
}

// RAII for the per-call descriptors (cheap host objects).
struct LtDescs {
    cublasLtMatmulDesc_t       op   = nullptr;
    cublasLtMatrixLayout_t     a    = nullptr;
    cublasLtMatrixLayout_t     b    = nullptr;
    cublasLtMatrixLayout_t     c    = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;

    LtDescs() = default;
    LtDescs(const LtDescs&) = delete;
    LtDescs& operator=(const LtDescs&) = delete;
    ~LtDescs() {
        if (pref != nullptr) {
            cublasLtMatmulPreferenceDestroy(pref);
        }
        if (c != nullptr) {
            cublasLtMatrixLayoutDestroy(c);
        }
        if (b != nullptr) {
            cublasLtMatrixLayoutDestroy(b);
        }
        if (a != nullptr) {
            cublasLtMatrixLayoutDestroy(a);
        }
        if (op != nullptr) {
            cublasLtMatmulDescDestroy(op);
        }
    }
};

#define QW4P_LT(expr, what)                         \
    do {                                            \
        const cublasStatus_t _ls = (expr);          \
        if (_ls != CUBLAS_STATUS_SUCCESS) {         \
            return lt_err(_ls, (what));             \
        }                                           \
    } while (0)

} // namespace

static Status lt_gemm_bf16_impl(void* stream, const uint16_t* x, uint32_t x_stride, const uint16_t* w, void* y,
                                uint32_t y_stride, uint32_t rows, uint32_t n, uint32_t k, bool out_f32, bool launch,
                                bool* handled) {
    *handled = false;
    int dev = 0;
    {
        const cudaError_t ce = cudaGetDevice(&dev);
        if (ce != cudaSuccess) {
            return cuda_status(ce, "prefill_bf16_gemm: cudaGetDevice");
        }
    }
    const cudaStream_t st = as_stream(stream);

    // Handle + workspace (created once per device / (device, stream)).
    cublasLtHandle_t handle = nullptr;
    LtWorkspace      ws{};
    LtState&         S = lt_state();
    {
        std::lock_guard<std::mutex> lk(S.mu);
        auto hit = S.handles.find(dev);
        if (hit == S.handles.end()) {
            cublasLtHandle_t h = nullptr;
            QW4P_LT(cublasLtCreate(&h), "prefill_bf16_gemm: cublasLtCreate");
            hit = S.handles.emplace(dev, h).first;
        }
        handle = hit->second;
        const std::pair<int, uintptr_t> wk{dev, reinterpret_cast<uintptr_t>(st)};
        auto wit = S.workspaces.find(wk);
        if (wit == S.workspaces.end()) {
            LtWorkspace nw{};
            if (cudaMalloc(&nw.ptr, kLtWorkspaceBytes) == cudaSuccess) {
                nw.bytes = kLtWorkspaceBytes;
            } else {
                (void)cudaGetLastError(); // clear the allocation error; run without a workspace
                nw.ptr   = nullptr;
                nw.bytes = 0;
            }
            wit = S.workspaces.emplace(wk, nw).first;
        }
        ws = wit->second;
    }

    const uint32_t al_a = ptr_align(w);
    const uint32_t al_b = ptr_align(x);
    const uint32_t al_c = ptr_align(y);
    const uint32_t align_key = al_a | (al_b << 9) | (al_c << 18);

    LtDescs d;
    QW4P_LT(cublasLtMatmulDescCreate(&d.op, CUBLAS_COMPUTE_32F, CUDA_R_32F), "prefill_bf16_gemm: MatmulDescCreate");
    const cublasOperation_t op_t = CUBLAS_OP_T;
    const cublasOperation_t op_n = CUBLAS_OP_N;
    QW4P_LT(cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t)),
            "prefill_bf16_gemm: TRANSA");
    QW4P_LT(cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n)),
            "prefill_bf16_gemm: TRANSB");
    // A = W as col-major [K, N] (ld K), B = x as col-major [K, rows] (ld xs), C = D = y as col-major [N, rows] (ld ys).
    QW4P_LT(cublasLtMatrixLayoutCreate(&d.a, CUDA_R_16BF, k, n, int64_t(k)), "prefill_bf16_gemm: layout A");
    QW4P_LT(cublasLtMatrixLayoutCreate(&d.b, CUDA_R_16BF, k, rows, int64_t(x_stride)), "prefill_bf16_gemm: layout B");
    QW4P_LT(cublasLtMatrixLayoutCreate(&d.c, out_f32 ? CUDA_R_32F : CUDA_R_16BF, n, rows, int64_t(y_stride)),
            "prefill_bf16_gemm: layout C");

    const LtKey key{dev, ws.bytes, rows, n, k, x_stride, y_stride, out_f32 ? 1u : 0u, align_key};
    LtAlgo algo{};
    bool   cached = false;
    {
        std::lock_guard<std::mutex> lk(S.mu);
        auto it = S.algos.find(key);
        if (it != S.algos.end()) {
            algo   = it->second;
            cached = true;
        }
    }
    if (!cached) {
        QW4P_LT(cublasLtMatmulPreferenceCreate(&d.pref), "prefill_bf16_gemm: PreferenceCreate");
        const uint64_t ws_bytes = ws.bytes;
        QW4P_LT(cublasLtMatmulPreferenceSetAttribute(d.pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes,
                                                     sizeof(ws_bytes)),
                "prefill_bf16_gemm: MAX_WORKSPACE_BYTES");
        // One BF16 rounding: split-K partials must be reduced in the FP32 compute type (never in-place / in BF16).
        const uint32_t red_mask = static_cast<uint32_t>(CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE);
        QW4P_LT(cublasLtMatmulPreferenceSetAttribute(d.pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &red_mask,
                                                     sizeof(red_mask)),
                "prefill_bf16_gemm: REDUCTION_SCHEME_MASK");
        QW4P_LT(cublasLtMatmulPreferenceSetAttribute(d.pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, &al_a,
                                                     sizeof(al_a)),
                "prefill_bf16_gemm: MIN_ALIGNMENT_A");
        QW4P_LT(cublasLtMatmulPreferenceSetAttribute(d.pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES, &al_b,
                                                     sizeof(al_b)),
                "prefill_bf16_gemm: MIN_ALIGNMENT_B");
        QW4P_LT(cublasLtMatmulPreferenceSetAttribute(d.pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, &al_c,
                                                     sizeof(al_c)),
                "prefill_bf16_gemm: MIN_ALIGNMENT_C");
        QW4P_LT(cublasLtMatmulPreferenceSetAttribute(d.pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES, &al_c,
                                                     sizeof(al_c)),
                "prefill_bf16_gemm: MIN_ALIGNMENT_D");
        cublasLtMatmulHeuristicResult_t res{};
        int                             n_res = 0;
        const cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(handle, d.op, d.a, d.b, d.c, d.c, d.pref, 1, &res,
                                                                 &n_res);
        if (hs == CUBLAS_STATUS_SUCCESS && n_res > 0 && res.state == CUBLAS_STATUS_SUCCESS) {
            algo.ok   = true;
            algo.algo = res.algo;
            algo.ws   = static_cast<uint64_t>(res.workspaceSize);
        } else if (hs != CUBLAS_STATUS_SUCCESS && hs != CUBLAS_STATUS_NOT_SUPPORTED) {
            return lt_err(hs, "prefill_bf16_gemm: cublasLtMatmulAlgoGetHeuristic");
        }
        std::lock_guard<std::mutex> lk(S.mu);
        S.algos[key] = algo; // negative results are cached too (shape not supported => fallback, no re-query)
    }
    if (!algo.ok || algo.ws > ws.bytes) {
        return Status::Ok(); // not handled: caller falls back to the exact kernels
    }
    if (!launch) {
        *handled = true;
        return Status::Ok();
    }

    const float alpha = 1.0f;
    const float beta  = 0.0f;
    const cublasStatus_t ms = cublasLtMatmul(handle, d.op, &alpha, w, d.a, x, d.b, &beta, y, d.c, y, d.c, &algo.algo,
                                             ws.ptr, static_cast<size_t>(ws.bytes), st);
    if (ms == CUBLAS_STATUS_NOT_SUPPORTED) {
        return Status::Ok(); // nothing was launched: not handled
    }
    if (ms != CUBLAS_STATUS_SUCCESS) {
        return lt_err(ms, "prefill_bf16_gemm: cublasLtMatmul");
    }
    *handled = true;
    return last_launch("prefill_bf16_gemm: cublasLtMatmul launch");
}

Status lt_gemm_bf16(void* stream, const uint16_t* x, uint32_t x_stride, const uint16_t* w, void* y, uint32_t y_stride,
                    uint32_t rows, uint32_t n, uint32_t k, bool out_f32, bool* handled) {
    return lt_gemm_bf16_impl(stream, x, x_stride, w, y, y_stride, rows, n, k, out_f32, true, handled);
}

Status lt_prewarm_bf16(void* stream, const uint16_t* x, uint32_t x_stride, const uint16_t* w, const void* y,
                       uint32_t y_stride, uint32_t rows, uint32_t n, uint32_t k, bool out_f32, bool* handled) {
    return lt_gemm_bf16_impl(stream, x, x_stride, w, const_cast<void*>(y), y_stride, rows, n, k, out_f32, false,
                             handled);
}

#undef QW4P_LT

Status launch_prefill_hc_write(void* stream, uint16_t* hc_x, const uint16_t* y, const uint16_t* inj, uint32_t rows,
                               uint32_t n, uint32_t y_stride, uint32_t hc_count, uint32_t hc_row_stride,
                               uint32_t inj_stride) {
    Qw4HcWriteParams p{};
    p.rows         = rows;
    p.d_model      = n;
    p.hc_count     = hc_count;
    p.x_row_stride = hc_row_stride;
    p.y_stride     = y_stride;
    p.inj_stride   = inj_stride;
    q4::qw4_prefill_hc_write<<<dim3(q4::qw4_ceil_div(n, 256u), rows), dim3(256), 0, as_stream(stream)>>>(hc_x, y, inj,
                                                                                                       p);
    return last_launch("qw4_prefill_hc_write");
}

Status launch_prefill_gemv_rows(void* stream, const Qw4GemvParams& p, const uint16_t* x, const uint16_t* w, void* y,
                                uint16_t* hc_x, const uint16_t* hc_inj) {
    if (p.rows >= 32u && p.n >= 1u && p.n <= 64u && (p.k & 7u) == 0u && (p.x_stride & 7u) == 0u &&
        (reinterpret_cast<uintptr_t>(x) & 15u) == 0u && (reinterpret_cast<uintptr_t>(w) & 15u) == 0u &&
        !stator::qwen4::prefill::env_value_disables(std::getenv("STATOR_NO_V15_ROUTER_TC"))) {
        if (p.n <= 8u) {
            const dim3 grid(1u, q4::qw4_ceil_div(p.rows, 8u));
            q4::qw4_prefill_gemv_smalln_le8<<<grid, dim3(256), 0, as_stream(stream)>>>(x, w, y, hc_x, hc_inj, p);
            return last_launch("qw4_prefill_gemv_smalln_le8");
        }
        const dim3 grid(1u, q4::qw4_ceil_div(p.rows, 2u));
        if (p.n <= 32u) {
            q4::qw4_prefill_gemv_smalln_smem<1u><<<grid, dim3(256), 0, as_stream(stream)>>>(x, w, y, hc_x, hc_inj, p);
            return last_launch("qw4_prefill_gemv_smalln_smem<1>");
        }
        q4::qw4_prefill_gemv_smalln_smem<2u><<<grid, dim3(256), 0, as_stream(stream)>>>(x, w, y, hc_x, hc_inj, p);
        return last_launch("qw4_prefill_gemv_smalln_smem<2>");
    }
    const dim3 grid(q4::qw4_ceil_div(p.n, 8u), q4::qw4_ceil_div(p.rows, QW4_MAX_ROWS));
    q4::qw4_prefill_gemv_rows<<<grid, dim3(256), 0, as_stream(stream)>>>(x, w, y, hc_x, hc_inj, p);
    return last_launch("qw4_prefill_gemv_rows");
}

template <typename F>
static void probe_local_v15(F* fn, const char* name, uint32_t* mx, uint32_t* n, Status* st) {
    if (!st->ok()) return;
    cudaFuncAttributes fa{};
    const cudaError_t e = cudaFuncGetAttributes(&fa, fn);
    if (e != cudaSuccess) {
        (void)cudaGetLastError();
        *st = Status::Err(ErrorCode::BackendError, std::string(name) + ": " + cudaGetErrorString(e));
        return;
    }
    const uint32_t lb = fa.localSizeBytes > 0xFFFFFFFFull ? 0xFFFFFFFFu : static_cast<uint32_t>(fa.localSizeBytes);
    *mx = lb > *mx ? lb : *mx;
    ++*n;
}

Status prefill_v15_local_bytes_for_test(uint32_t* max_local, uint32_t* n_kernels) {
    uint32_t mx = 0u, n = 0u;
    Status   st = Status::Ok();
    probe_local_v15(q4::qw4_prefill_gemv_smalln_le8, "qw4_prefill_gemv_smalln_le8", &mx, &n, &st);
    probe_local_v15(q4::qw4_prefill_gemv_smalln_smem<1u>, "qw4_prefill_gemv_smalln_smem<1>", &mx, &n, &st);
    probe_local_v15(q4::qw4_prefill_gemv_smalln_smem<2u>, "qw4_prefill_gemv_smalln_smem<2>", &mx, &n, &st);
    if (max_local != nullptr) *max_local = mx;
    if (n_kernels != nullptr) *n_kernels = n;
    return st;
}

Status launch_prefill_moe_experts(void* stream, const MoeGroupLaunch& m) {
    const cudaStream_t st  = as_stream(stream);
    const MoeWsLayout  L   = moe_ws_layout(m.rows, m.top_k, m.n_experts);
    const uint32_t     P   = m.rows * m.top_k;
    uint32_t*          wsw = static_cast<uint32_t*>(m.ws);

    // counts + cursor are contiguous (words [0, 2E)).
    {
        const cudaError_t ce = cudaMemsetAsync(wsw + L.counts, 0, uint64_t(2u) * m.n_experts * 4u, st);
        if (ce != cudaSuccess) {
            return cuda_status(ce, "prefill_moe: cudaMemsetAsync(counts)");
        }
    }
    const uint32_t pb = q4::qw4_ceil_div(P, 256u);
    q4::qw4_prefill_moe_count<<<dim3(pb), dim3(256), 0, st>>>(m.ids, P, m.n_experts, wsw + L.counts, m.y, m.d_model);
    {
        const Status s = last_launch("qw4_prefill_moe_count");
        if (!s.ok()) {
            return s;
        }
    }
    q4::qw4_prefill_moe_scan<<<dim3(1), dim3(32), 0, st>>>(wsw + L.counts, m.n_experts, kMoeTileM, wsw + L.offsets,
                                                           wsw + L.n_tiles, wsw + L.tile_e, wsw + L.tile_m0);
    {
        const Status s = last_launch("qw4_prefill_moe_scan");
        if (!s.ok()) {
            return s;
        }
    }
    q4::qw4_prefill_moe_scatter<<<dim3(pb), dim3(256), 0, st>>>(m.ids, P, m.n_experts, wsw + L.offsets,
                                                                wsw + L.cursor, wsw + L.perm);
    {
        const Status s = last_launch("qw4_prefill_moe_scatter");
        if (!s.ok()) {
            return s;
        }
    }

    q4::Qw4PrefillMoeParams gp{};
    gp.top_k    = m.top_k;
    gp.k_dim    = m.d_model;
    gp.n_dim    = m.d_ff;
    gp.a_stride = m.d_model;
    q4::qw4_prefill_fp8b128_moe_mma<true><<<dim3(m.d_ff / kMoeTileN, L.max_tiles), dim3(256), 0, st>>>(
        m.x, m.w_gate, m.s_gate, m.w_up, m.s_up, wsw + L.offsets, wsw + L.n_tiles, wsw + L.tile_e, wsw + L.tile_m0,
        wsw + L.perm, m.weights, m.h, gp);
    {
        const Status s = last_launch("qw4_prefill_fp8b128_moe_mma<gate_up>");
        if (!s.ok()) {
            return s;
        }
    }

    q4::Qw4PrefillMoeParams dp{};
    dp.top_k    = m.top_k;
    dp.k_dim    = m.d_ff;
    dp.n_dim    = m.d_model;
    dp.a_stride = m.d_ff;
    q4::qw4_prefill_fp8b128_moe_mma<false><<<dim3(m.d_model / kMoeTileN, L.max_tiles), dim3(256), 0, st>>>(
        m.h, m.w_down, m.s_down, nullptr, nullptr, wsw + L.offsets, wsw + L.n_tiles, wsw + L.tile_e, wsw + L.tile_m0,
        wsw + L.perm, m.weights, m.y, dp);
    return last_launch("qw4_prefill_fp8b128_moe_mma<down>");
}

} // namespace stator::qwen4::prefill::detail

namespace stator::qwen4::prefill {

void release_resources() noexcept {
    detail::LtState& S = detail::lt_state();
    std::lock_guard<std::mutex> lk(S.mu);
    for (auto& kv : S.workspaces) {
        if (kv.second.ptr != nullptr) {
            int cur = 0;
            if (cudaGetDevice(&cur) == cudaSuccess && cur != kv.first.first) {
                (void)cudaSetDevice(kv.first.first);
                (void)cudaFree(kv.second.ptr);
                (void)cudaSetDevice(cur);
            } else {
                (void)cudaFree(kv.second.ptr);
            }
        }
    }
    S.workspaces.clear();
    for (auto& kv : S.handles) {
        (void)cublasLtDestroy(kv.second);
    }
    S.handles.clear();
    S.algos.clear();
    (void)cudaGetLastError();
}

} // namespace stator::qwen4::prefill
