// src/models/qwen4/kernels/qw4_qsa_prefill.cu — Qwen4 v0.2.0 SM121 (`sm_121a`) gated (Q)SA attention PROMPT prefill.
// Fast-math TU (`*_prefill.cu`). Warp-level SIMT + shared memory only (no sm_100a-only tensor-memory ops).
//
// qw4_qsa_attn_prefill: FlashAttention-style shared-memory KV tiling with an FP32 online softmax (log2 domain).
//   * Block = (KV head kvh, head chunk, row tile). It owns up to 16 query vectors (row, head) that all read the SAME
//     KV head (GQA: query head h reads KV head h / (H / Hk)): HG = min(G, 16) heads of the group x BR = 16 / HG rows
//     (dense) or 1 row (sparse: the visible set is row specific). 8 warps x 2 vectors.
//   * Keys are streamed in tiles of Bc = 32 positions: the 32 positions (dense causal range, or the exact qw4_visible
//     enumeration of the QSA selection) are resolved once into smem (paged 64-bit KV addressing), then K / V rows are
//     loaded cooperatively with 16-byte vector loads into smem and shared by every vector of the block.
//   * Per tile and vector: lane j scores key j (FP32 FMA dot over head_dim, conflict-free odd-stride K rows),
//     m_new = max(m, max_j s_j), l = l * 2^(m - m_new) + sum_j 2^(s_j - m_new), o = o * 2^(m - m_new) + sum_j p_j v_j
//     (lane owns dims lane + 32 i; p_j broadcast with __shfl_sync).
//   * Epilogue == contract §6.3: out = rA(rA(o / l) * rA(sigmoid(gate))). Empty visible set => 0 (never NaN).
// Visibility: dense: key pos <= pos0 + r. Sparse: {4 sel[r][i] + o} U {4 cg .. t}, selections outside [0, cg) masked.

#include "qw4_prefill_dispatch.hpp"

#include "qw4_common.cuh"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>

namespace stator::qwen4::detail {

inline constexpr uint32_t kQw4ApBc      = 32u;                          // keys per smem tile (== warp width)
inline constexpr uint32_t kQw4ApVecs    = 16u;                          // query vectors per block
inline constexpr uint32_t kQw4ApMaxD    = QW4_ATTN_MAX_HEAD_DIM;        // 256
inline constexpr uint32_t kQw4ApKStride = kQw4ApMaxD / 2u + 1u;         // max K smem row stride in u32 words (odd)
inline constexpr float    kQw4ApLog2e   = 1.4426950408889634f;

static_assert(kQw4ApBc == 32u, "one key per lane");
static_assert(kQw4ApBc == ::stator::qwen4::prefill::kAttnTileKeys, "tile keys mirror the dispatch header");
static_assert(kQw4ApVecs == ::stator::qwen4::prefill::kAttnVecs, "vectors per block mirror the dispatch header");

// Block geometry (computed on the host from the head grouping).
struct Qw4AttnPrefillTile {
    uint32_t group;     // G = heads / hk
    uint32_t hg;        // heads per block (<= 16)
    uint32_t n_hchunks; // ceil(G / hg)
    uint32_t br;        // rows per block (hg * br <= 16; 1 when sparse)
};

// Paged pool element offset of (pos, kvh, 0): ((page * page_tokens + slot) * Hk + kvh) * head_dim (64-bit).
__device__ __forceinline__ uint64_t qw4a_kv_addr(const int32_t* page_table, uint32_t pos, uint32_t page_tokens,
                                                 uint32_t hk, uint32_t kvh, uint32_t head_dim) {
    const uint64_t page = uint64_t(uint32_t(page_table[pos / page_tokens]));
    const uint64_t slot = uint64_t(pos % page_tokens);
    return ((page * uint64_t(page_tokens) + slot) * uint64_t(hk) + uint64_t(kvh)) * uint64_t(head_dim);
}

__launch_bounds__(256)
__global__ void qw4_qsa_attn_prefill(const uint16_t* q, const uint16_t* gate, const uint16_t* k_pool, const uint16_t* v_pool, const int32_t* page_table, const int32_t* sel, const uint32_t* sel_count, uint16_t* out, Qw4AttnParams p, Qw4AttnPrefillTile tl) {
    __shared__ __align__(16) uint16_t qs[kQw4ApVecs * kQw4ApMaxD];   //  8 KB  query vectors (BF16)
    __shared__ __align__(16) uint32_t ks[kQw4ApBc * kQw4ApKStride];  // 16.1 KB K tile (odd word stride)
    __shared__ __align__(16) uint16_t vs[kQw4ApBc * kQw4ApMaxD];     // 16 KB  V tile
    __shared__ int32_t  kpos[kQw4ApBc];
    __shared__ uint64_t kbase[kQw4ApBc];

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t hd   = p.head_dim;
    const uint32_t per  = hd >> 5;       // dims per lane (1..8)
    const uint32_t hw   = hd >> 1;       // u32 words per row
    const uint32_t KS   = hw + 1u;       // odd K row stride (words)
    const uint32_t c8   = hd >> 3;       // uint4 chunks per row

    const uint32_t kvh  = blockIdx.y / tl.n_hchunks;
    const uint32_t hch  = blockIdx.y % tl.n_hchunks;
    const uint32_t hl0  = hch * tl.hg;
    const uint32_t nh   = qw4_minu(tl.hg, tl.group - hl0);
    const uint32_t h0   = kvh * tl.group + hl0;
    const uint32_t r_lo = blockIdx.x * tl.br;
    if (r_lo >= p.rows || nh == 0u) {
        return; // block-uniform
    }
    const uint32_t nr = qw4_minu(tl.br, p.rows - r_lo);
    const uint32_t nv = nr * nh; // <= 16

    // ---- query vectors -> smem ----
    for (uint32_t idx = tid; idx < nv * hd; idx += blockDim.x) {
        const uint32_t v = idx / hd;
        const uint32_t d = idx - v * hd;
        const uint32_t r = r_lo + v / nh;
        const uint32_t h = h0 + v % nh;
        qs[v * kQw4ApMaxD + d] = q[uint64_t(r) * p.q_row_stride + uint64_t(h) * p.q_head_stride + d];
    }

    // ---- per-warp vector state (vectors warp, warp + 8) ----
    uint32_t vt[2];   // absolute position of the vector's row
    bool     vact[2]; // vector exists
    float    m[2];
    float    l[2];
    float    o[2][8];
#pragma unroll
    for (uint32_t vi = 0u; vi < 2u; ++vi) {
        const uint32_t v = warp + 8u * vi;
        vact[vi] = v < nv;
        vt[vi]   = p.pos0 + r_lo + (vact[vi] ? v / nh : 0u);
        m[vi]    = -qw4_inf();
        l[vi]    = 0.0f;
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            o[vi][i] = 0.0f;
        }
    }
    const float sl2 = p.scale * kQw4ApLog2e;

    // ---- key enumeration ----
    const bool sparse = p.sparse != 0u;
    uint32_t       n_keys = 0u;
    uint32_t       nsel4  = 0u;
    uint32_t       tail0  = 0u;
    uint32_t       cg     = 0u;
    const int32_t* selrow = nullptr;
    if (sparse) {
        const uint32_t t    = p.pos0 + r_lo; // br == 1
        cg                  = (t + 1u) / QW4_QSA_RATIO;
        const uint32_t nsel = qw4_minu(sel_count[r_lo], p.sel_stride);
        selrow              = sel + uint64_t(r_lo) * p.sel_stride;
        nsel4               = nsel * QW4_QSA_RATIO;
        tail0               = cg * QW4_QSA_RATIO;
        n_keys              = nsel4 + (t + 1u - tail0);
    } else {
        n_keys = p.pos0 + r_lo + nr; // keys 0 .. t_max
    }

    const uint32_t* qs32 = reinterpret_cast<const uint32_t*>(qs);

    for (uint32_t j0 = 0u; j0 < n_keys; j0 += kQw4ApBc) {
        __syncthreads(); // previous tile fully consumed (and q staged on the first trip)
        if (tid < kQw4ApBc) {
            const uint32_t i   = j0 + tid;
            int32_t        pos = -1;
            if (i < n_keys) {
                if (!sparse) {
                    pos = int32_t(i);
                } else if (i < nsel4) {
                    const int32_t g = selrow[i / QW4_QSA_RATIO];
                    if (g >= 0 && uint32_t(g) < cg) {
                        pos = g * int32_t(QW4_QSA_RATIO) + int32_t(i % QW4_QSA_RATIO);
                    }
                } else {
                    pos = int32_t(tail0 + (i - nsel4));
                }
            }
            kpos[tid]  = pos;
            kbase[tid] = pos >= 0 ? qw4a_kv_addr(page_table, uint32_t(pos), p.page_tokens, p.hk, kvh, hd) : 0u;
        }
        __syncthreads();

        // Cooperative K / V tile load (16-byte vectors; masked keys are zero-filled so 0 * V never sees garbage).
        for (uint32_t idx = tid; idx < kQw4ApBc * c8; idx += blockDim.x) {
            const uint32_t j  = idx / c8;
            const uint32_t c  = idx - j * c8;
            uint4          k4 = make_uint4(0u, 0u, 0u, 0u);
            uint4          v4 = make_uint4(0u, 0u, 0u, 0u);
            if (kpos[j] >= 0) {
                k4 = reinterpret_cast<const uint4*>(k_pool + kbase[j])[c];
                v4 = reinterpret_cast<const uint4*>(v_pool + kbase[j])[c];
            }
            uint32_t* kr = ks + j * KS + c * 4u;
            kr[0] = k4.x;
            kr[1] = k4.y;
            kr[2] = k4.z;
            kr[3] = k4.w;
            *reinterpret_cast<uint4*>(&vs[j * kQw4ApMaxD + c * 8u]) = v4;
        }
        __syncthreads();

        // Scores (lane = key) + online-softmax update.
        const int32_t mypos = kpos[lane];
        float         pv[2];
#pragma unroll
        for (uint32_t vi = 0u; vi < 2u; ++vi) {
            pv[vi] = 0.0f;
            if (!vact[vi]) {
                continue; // warp-uniform
            }
            const uint32_t v   = warp + 8u * vi;
            const bool     vis = mypos >= 0 && (sparse || uint32_t(mypos) <= vt[vi]);
            float          s   = -qw4_inf();
            if (vis) {
                const uint32_t* kr  = ks + lane * KS;
                const uint32_t* qr  = qs32 + v * (kQw4ApMaxD / 2u);
                float           dot = 0.0f;
                for (uint32_t w = 0u; w < hw; ++w) {
                    const uint32_t kw = kr[w];
                    const uint32_t qw = qr[w];
                    dot = fmaf(__uint_as_float(qw << 16), __uint_as_float(kw << 16), dot);
                    dot = fmaf(__uint_as_float(qw & 0xFFFF0000u), __uint_as_float(kw & 0xFFFF0000u), dot);
                }
                s = dot * sl2;
            }
            const float mt = qw4_warp_max(s);
            const float mn = fmaxf(m[vi], mt);
            float       corr;
            float       pe;
            if (mn == -qw4_inf()) {
                corr = 1.0f;
                pe   = 0.0f;
            } else {
                // Exactly 1 when the running max is unchanged (a fully masked tile is a bitwise no-op, so a row's
                // result never depends on which other rows share its block); m == -inf -> 0.
                corr = (mn == m[vi]) ? 1.0f : exp2f(m[vi] - mn);
                pe   = vis ? exp2f(s - mn) : 0.0f;
            }
            l[vi] = fmaf(l[vi], corr, qw4_warp_sum(pe));
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                o[vi][i] *= corr;
            }
            m[vi]  = mn;
            pv[vi] = pe;
        }

        // o += P V (V rows read once per key for both vectors of the warp).
        if (vact[0]) { // warp-uniform (vact[1] implies vact[0])
            for (uint32_t j = 0u; j < kQw4ApBc; ++j) {
                const float p0 = __shfl_sync(kQw4FullMask, pv[0], int(j));
                const float p1 = __shfl_sync(kQw4FullMask, pv[1], int(j));
                if (p0 == 0.0f && p1 == 0.0f) {
                    continue; // warp-uniform (shuffled values are identical in every lane)
                }
                const uint16_t* vr = vs + j * kQw4ApMaxD + lane;
                float           vv[8];
#pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) {
                    vv[i] = (i < per) ? qw4_bf2f(vr[32u * i]) : 0.0f;
                }
                // p == 0 keys are skipped per vector (warp-uniform): no 0 * v terms ever touch o.
                if (p0 != 0.0f) {
#pragma unroll
                    for (uint32_t i = 0u; i < 8u; ++i) {
                        o[0][i] = fmaf(p0, vv[i], o[0][i]);
                    }
                }
                if (p1 != 0.0f) {
#pragma unroll
                    for (uint32_t i = 0u; i < 8u; ++i) {
                        o[1][i] = fmaf(p1, vv[i], o[1][i]);
                    }
                }
            }
        }
    }

    // ---- epilogue: out = rA(rA(o / l) * rA(sigmoid(gate))) ----
#pragma unroll
    for (uint32_t vi = 0u; vi < 2u; ++vi) {
        if (!vact[vi]) {
            continue;
        }
        const uint32_t v   = warp + 8u * vi;
        const uint32_t r   = r_lo + v / nh;
        const uint32_t h   = h0 + v % nh;
        const float    inv = l[vi] > 0.0f ? 1.0f / l[vi] : 0.0f;
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            if (i < per) {
                const uint32_t d  = lane + 32u * i;
                const float    ov = qw4_rA(o[vi][i] * inv);
                const float    gv =
                    qw4_rA(qw4_sigmoid(qw4_bf2f(gate[uint64_t(r) * p.g_row_stride + uint64_t(h) * p.g_head_stride + d])));
                out[uint64_t(r) * p.o_row_stride + uint64_t(h) * p.o_head_stride + d] = qw4_f2bf(ov * gv);
            }
        }
    }
}

} // namespace stator::qwen4::detail

namespace stator::qwen4::prefill::detail {

Status launch_qsa_attn_prefill(void* stream, const Qw4AttnParams& p, const uint16_t* q, const uint16_t* gate,
                               const uint16_t* k_pool, const uint16_t* v_pool, const int32_t* page_table,
                               const int32_t* sel, const uint32_t* sel_count, uint16_t* out) {
    namespace q4 = ::stator::qwen4::detail;
    q4::Qw4AttnPrefillTile tl{};
    tl.group     = p.heads / p.hk;
    tl.hg        = tl.group < kAttnVecs ? tl.group : kAttnVecs;
    tl.n_hchunks = q4::qw4_ceil_div(tl.group, tl.hg);
    tl.br        = p.sparse != 0u ? 1u : (kAttnVecs / tl.hg);
    const dim3 grid(q4::qw4_ceil_div(p.rows, tl.br), p.hk * tl.n_hchunks);
    q4::qw4_qsa_attn_prefill<<<grid, dim3(256), 0, static_cast<cudaStream_t>(stream)>>>(
        q, gate, k_pool, v_pool, page_table, sel, sel_count, out, p, tl);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        return Status::Err(ErrorCode::CudaError, std::string("qw4_qsa_attn_prefill: ") + cudaGetErrorString(e));
    }
    return Status::Ok();
}

} // namespace stator::qwen4::prefill::detail
