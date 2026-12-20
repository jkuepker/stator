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

#include <atomic>
#include <cstdint>
#include <cstdlib>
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

// ===============================================================================================================
// qw4_qsa_attn_prefill_tc: SM121 warp-level mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 FlashAttention
// for dense causal (kSparse=false) and QSA-sparse (kSparse=true, tl.br == 1) prefill
// (head_dim % 16 == 0 && head_dim <= QW4_ATTN_MAX_HEAD_DIM).
//   * 256 threads (8 warps), Bc = 64 keys/tile, M = 16 query vectors.
//   * Static SMEM = 48,000 B (46.875 KiB <= 48 KiB default, 0 opt-in SMEM, >= 2 CTAs/SM):
//       qs[16*256] (8,192 B) + kv_union[64*256] (32,768 B) + s_scores[16*64] (4,096 B) +
//       ps[16*64] (2,048 B) + kbase[64] (512 B) + kpos[64] (256 B) + l_smem[16] (64 B) + corr_smem[16] (64 B).
//   * XOR bank-conflict-free swizzling on qs, kv (K and V), s_scores, and ps; ldmatrix.m8n8.x2.trans for V.
//   * Epilogue == contract §6.3: out = rA(rA(o / l) * rA(sigmoid(gate))). Empty visible set => 0 (never NaN).
// ===============================================================================================================
inline constexpr uint32_t kQw4ApTcBc = 64u;
static_assert(kQw4ApMaxD == 256u && kQw4ApTcBc == 64u, "TC swizzle shifts assume 256 max head_dim and 64 keys");

__device__ __forceinline__ uint32_t qw4a_ld32(const uint16_t* p) {
    return *reinterpret_cast<const uint32_t*>(p);
}

__device__ __forceinline__ void qw4a_mma_bf16_16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, "
                 "{%8, %9}, {%0, %1, %2, %3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void qw4a_ldmatrix_x2_trans(uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1)
                 : "r"(addr));
}

__device__ __forceinline__ uint4 qw4a_ld_kv16(const uint16_t* p, bool al16) {
    if (al16) {
        return *reinterpret_cast<const uint4*>(p);
    }
    return make_uint4(uint32_t(p[0]) | (uint32_t(p[1]) << 16), uint32_t(p[2]) | (uint32_t(p[3]) << 16),
                      uint32_t(p[4]) | (uint32_t(p[5]) << 16), uint32_t(p[6]) | (uint32_t(p[7]) << 16));
}

__device__ __forceinline__ void qw4a_cp_async_cg_l2_128(void* smem_ptr, const void* gmem_ptr, int src_bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    const uint64_t gaddr = static_cast<uint64_t>(__cvta_generic_to_global(gmem_ptr));
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n"
                 :: "r"(saddr), "l"(gaddr), "r"(src_bytes)
                 : "memory");
#else
    if (src_bytes == 16) {
        *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
    } else {
        *reinterpret_cast<uint4*>(smem_ptr) = make_uint4(0u, 0u, 0u, 0u);
    }
#endif
}

__device__ __forceinline__ void qw4a_cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void qw4a_cp_async_wait0() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}

template <uint32_t kBc>
__device__ __forceinline__ void qw4a_load_kv_tile_n(uint16_t* kv, const uint16_t* pool, const int32_t* kpos,
                                                    const uint64_t* kbase, uint32_t c8, uint32_t tid,
                                                    uint32_t warp, uint32_t lane) {
    const bool al16 = (reinterpret_cast<uintptr_t>(pool) & 15u) == 0u;
    if (c8 == 32u) {
        const uint32_t c = lane;
        for (uint32_t j = warp; j < kBc; j += 8u) {
            const uint4    v4 = (kpos[j] >= 0) ? qw4a_ld_kv16(pool + kbase[j] + (c << 3), al16)
                                               : make_uint4(0u, 0u, 0u, 0u);
            const uint32_t sc = (c ^ (j & 7u)) << 3;
            *reinterpret_cast<uint4*>(&kv[(j << 8) + sc]) = v4;
        }
    } else if (c8 == 16u) {
        const uint32_t j_off = lane >> 4;
        const uint32_t c     = lane & 15u;
        for (uint32_t j0 = warp * 2u; j0 < kBc; j0 += 16u) {
            const uint32_t j  = j0 + j_off;
            const uint4    v4 = (kpos[j] >= 0) ? qw4a_ld_kv16(pool + kbase[j] + (c << 3), al16)
                                               : make_uint4(0u, 0u, 0u, 0u);
            const uint32_t sc = (c ^ (j & 7u)) << 3;
            *reinterpret_cast<uint4*>(&kv[(j << 8) + sc]) = v4;
        }
    } else {
        for (uint32_t idx = tid; idx < kBc * c8; idx += 256u) {
            const uint32_t j  = idx / c8;
            const uint32_t c  = idx - j * c8;
            const uint4    v4 = (kpos[j] >= 0) ? qw4a_ld_kv16(pool + kbase[j] + (c << 3), al16)
                                               : make_uint4(0u, 0u, 0u, 0u);
            const uint32_t sc = (c ^ (j & 7u)) << 3;
            *reinterpret_cast<uint4*>(&kv[(j << 8) + sc]) = v4;
        }
    }
}

template <uint32_t kBc>
__device__ __forceinline__ void qw4a_load_kv_tile_async_n(uint16_t* kv, const uint16_t* pool, const int32_t* kpos,
                                                          const uint64_t* kbase, uint32_t c8, uint32_t tid,
                                                          uint32_t warp, uint32_t lane) {
    if (c8 == 32u) {
        const uint32_t c = lane;
        for (uint32_t j = warp; j < kBc; j += 8u) {
            const bool        valid = (kpos[j] >= 0);
            const void* const gptr  = valid ? static_cast<const void*>(pool + kbase[j] + (c << 3))
                                            : static_cast<const void*>(pool);
            const uint32_t    sc    = (c ^ (j & 7u)) << 3;
            qw4a_cp_async_cg_l2_128(&kv[(j << 8) + sc], gptr, valid ? 16 : 0);
        }
    } else if (c8 == 16u) {
        const uint32_t j_off = lane >> 4;
        const uint32_t c     = lane & 15u;
        for (uint32_t j0 = warp * 2u; j0 < kBc; j0 += 16u) {
            const uint32_t    j     = j0 + j_off;
            const bool        valid = (kpos[j] >= 0);
            const void* const gptr  = valid ? static_cast<const void*>(pool + kbase[j] + (c << 3))
                                            : static_cast<const void*>(pool);
            const uint32_t    sc    = (c ^ (j & 7u)) << 3;
            qw4a_cp_async_cg_l2_128(&kv[(j << 8) + sc], gptr, valid ? 16 : 0);
        }
    } else {
        for (uint32_t idx = tid; idx < kBc * c8; idx += 256u) {
            const uint32_t    j     = idx / c8;
            const uint32_t    c     = idx - j * c8;
            const bool        valid = (kpos[j] >= 0);
            const void* const gptr  = valid ? static_cast<const void*>(pool + kbase[j] + (c << 3))
                                            : static_cast<const void*>(pool);
            const uint32_t    sc    = (c ^ (j & 7u)) << 3;
            qw4a_cp_async_cg_l2_128(&kv[(j << 8) + sc], gptr, valid ? 16 : 0);
        }
    }
}

__device__ __forceinline__ void qw4a_load_kv_tile(uint16_t* kv, const uint16_t* pool, const int32_t* kpos,
                                                  const uint64_t* kbase, uint32_t c8, uint32_t tid,
                                                  uint32_t warp, uint32_t lane) {
    qw4a_load_kv_tile_n<kQw4ApTcBc>(kv, pool, kpos, kbase, c8, tid, warp, lane);
}

__device__ __forceinline__ void qw4a_load_kv_tile_async(uint16_t* kv, const uint16_t* pool, const int32_t* kpos,
                                                        const uint64_t* kbase, uint32_t c8, uint32_t tid,
                                                        uint32_t warp, uint32_t lane) {
    qw4a_load_kv_tile_async_n<kQw4ApTcBc>(kv, pool, kpos, kbase, c8, tid, warp, lane);
}

template <bool kSparse, bool kUseAsync>
__launch_bounds__(256)
__global__ void qw4_qsa_attn_prefill_tc(const uint16_t* q, const uint16_t* gate, const uint16_t* k_pool, const uint16_t* v_pool, const int32_t* page_table, const int32_t* sel, const uint32_t* sel_count, uint16_t* out, Qw4AttnParams p, Qw4AttnPrefillTile tl) {
    __shared__ __align__(16) uint16_t qs[kQw4ApVecs * kQw4ApMaxD];     //  8,192 B
    __shared__ __align__(16) uint16_t kv[kQw4ApTcBc * kQw4ApMaxD];     // 32,768 B (shared K/V union)
    __shared__ __align__(16) float    s_scores[kQw4ApVecs * kQw4ApTcBc]; //  4,096 B
    __shared__ __align__(16) uint16_t ps[kQw4ApVecs * kQw4ApTcBc];     //  2,048 B
    __shared__ __align__(16) uint64_t kbase[kQw4ApTcBc];                //    512 B
    __shared__ __align__(16) int32_t  kpos[kQw4ApTcBc];                 //    256 B
    __shared__ __align__(16) float    l_smem[kQw4ApVecs];               //     64 B
    __shared__ __align__(16) float    corr_smem[kQw4ApVecs];            //     64 B
    static_assert(sizeof(qs) + sizeof(kv) + sizeof(s_scores) + sizeof(ps) + sizeof(kbase) + sizeof(kpos) +
                          sizeof(l_smem) + sizeof(corr_smem) <= 48000u,
                  "qw4_qsa_attn_prefill_tc static SMEM must fit within 48,000 B (0 opt-in, >=2 CTAs/SM)");

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;
    const uint32_t tig  = lane & 3u;
    const uint32_t hd   = p.head_dim;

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
    const uint32_t nv = nr * nh; // 1 .. 16

    // ---- query vectors -> swizzled smem (zero-pad v >= nv) ----
    for (uint32_t idx = tid; idx < kQw4ApVecs * hd; idx += blockDim.x) {
        const uint32_t v  = idx / hd;
        const uint32_t d  = idx - v * hd;
        uint16_t       qv = 0u;
        if (v < nv) {
            const uint32_t r = r_lo + v / nh;
            const uint32_t h = h0 + v % nh;
            qv               = q[uint64_t(r) * p.q_row_stride + uint64_t(h) * p.q_head_stride + d];
        }
        const uint32_t sc = ((d >> 3) ^ (v & 7u)) << 3;
        qs[(v << 8) + sc + (d & 7u)] = qv;
    }

    // ---- per-warp softmax state for vectors (warp, warp + 8) ----
    uint32_t vt[2];
    bool     vact[2];
    float    m[2];
    float    l[2];
#pragma unroll
    for (uint32_t vi = 0u; vi < 2u; ++vi) {
        const uint32_t v = warp + 8u * vi;
        vact[vi] = v < nv;
        vt[vi]   = p.pos0 + r_lo + (vact[vi] ? (v / nh) : 0u);
        m[vi]    = -qw4_inf();
        l[vi]    = 0.0f;
    }

    // ---- O accumulators: warp owns N=8 subtiles n_sub = warp + 8*s (s = 0..3) across all 16 query vectors ----
    float o[4][4];
#pragma unroll
    for (uint32_t s = 0u; s < 4u; ++s) {
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            o[s][i] = 0.0f;
        }
    }

    uint32_t       n_keys = 0u;
    uint32_t       nsel4  = 0u;
    uint32_t       tail0  = 0u;
    uint32_t       cg     = 0u;
    const int32_t* selrow = nullptr;
    if constexpr (kSparse) {
        const uint32_t t    = p.pos0 + r_lo; // tl.br == 1
        cg                  = (t + 1u) / QW4_QSA_RATIO;
        const uint32_t nsel = qw4_minu(sel_count[r_lo], p.sel_stride);
        selrow              = sel + uint64_t(r_lo) * p.sel_stride;
        nsel4               = nsel * QW4_QSA_RATIO;
        tail0               = cg * QW4_QSA_RATIO;
        n_keys              = nsel4 + (t + 1u - tail0);
    } else {
        n_keys = p.pos0 + r_lo + nr;
    }

    if (tid < kQw4ApVecs) {
        l_smem[tid]    = 0.0f;
        corr_smem[tid] = 1.0f;
    }
    if (n_keys == 0u) {
        __syncthreads();
    }

    const uint32_t c8     = hd >> 3;
    const uint32_t n_subs = c8;
    const float    sl2    = p.scale * kQw4ApLog2e;

    for (uint32_t j0 = 0u; j0 < n_keys; j0 += kQw4ApTcBc) {
        __syncthreads(); // previous tile consumed (and qs staged on first trip)
        if (tid < kQw4ApTcBc) {
            const uint32_t i   = j0 + tid;
            int32_t        pos = -1;
            if (i < n_keys) {
                if constexpr (!kSparse) {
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
            kbase[tid] = (pos >= 0) ? qw4a_kv_addr(page_table, uint32_t(pos), p.page_tokens, p.hk, kvh, hd) : 0u;
        }
        __syncthreads();

        // Cooperative K load into shared KV buffer.
        if constexpr (kUseAsync) {
            qw4a_load_kv_tile_async(kv, k_pool, kpos, kbase, c8, tid, warp, lane);
            qw4a_cp_async_commit();
            qw4a_cp_async_wait0();
        } else {
            qw4a_load_kv_tile(kv, k_pool, kpos, kbase, c8, tid, warp, lane);
        }
        __syncthreads();

        // Step A: S[16, 64] = (Q[16, hd] @ K[64, hd]^T) * sl2.
        {
            float          acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const uint32_t k_row  = warp * 8u + gid;
            for (uint32_t k0 = 0u; k0 < hd; k0 += 16u) {
                const uint32_t c0 = k0 >> 3;
                const uint32_t c1 = c0 + 1u;
                uint32_t       a[4];
                a[0] = qw4a_ld32(&qs[(gid << 8) + ((c0 ^ gid) << 3) + (tig << 1)]);
                a[1] = qw4a_ld32(&qs[((gid + 8u) << 8) + ((c0 ^ gid) << 3) + (tig << 1)]);
                a[2] = qw4a_ld32(&qs[(gid << 8) + ((c1 ^ gid) << 3) + (tig << 1)]);
                a[3] = qw4a_ld32(&qs[((gid + 8u) << 8) + ((c1 ^ gid) << 3) + (tig << 1)]);

                const uint32_t b0 = qw4a_ld32(&kv[(k_row << 8) + ((c0 ^ gid) << 3) + (tig << 1)]);
                const uint32_t b1 = qw4a_ld32(&kv[(k_row << 8) + ((c1 ^ gid) << 3) + (tig << 1)]);
                qw4a_mma_bf16_16816(acc, a, b0, b1);
            }
            const uint32_t scol = ((warp * 4u + tig) ^ (gid << 2)) << 1;
            *reinterpret_cast<float2*>(&s_scores[(gid << 6) + scol])        = make_float2(acc[0] * sl2, acc[1] * sl2);
            *reinterpret_cast<float2*>(&s_scores[((gid + 8u) << 6) + scol]) = make_float2(acc[2] * sl2, acc[3] * sl2);
        }
        __syncthreads(); // s_scores ready and K consumed before kv is overwritten with V

        // Cooperative V load into shared KV buffer (with kUseAsync, gather overlaps online softmax below).
        if constexpr (kUseAsync) {
            qw4a_load_kv_tile_async(kv, v_pool, kpos, kbase, c8, tid, warp, lane);
            qw4a_cp_async_commit();
        } else {
            qw4a_load_kv_tile(kv, v_pool, kpos, kbase, c8, tid, warp, lane);
        }

        // Online softmax across 64 keys: warp owns vectors `warp` and `warp + 8`.
        {
            const int32_t pos_a = kpos[2u * lane];
            const int32_t pos_b = kpos[2u * lane + 1u];
#pragma unroll
            for (uint32_t vi = 0u; vi < 2u; ++vi) {
                const uint32_t v     = warp + 8u * vi;
                const uint32_t pc_sw = (lane >> 2) ^ (v & 7u);
                if (!vact[vi]) {
                    if (lane == 0u) {
                        corr_smem[v] = 1.0f;
                        l_smem[v]    = 0.0f;
                    }
                    *reinterpret_cast<uint32_t*>(&ps[(v << 6) + (pc_sw << 3) + ((lane & 3u) << 1)]) = 0u;
                    continue; // warp-uniform
                }
                const uint32_t scol  = (lane ^ ((v & 7u) << 2)) << 1;
                const float2   sv    = *reinterpret_cast<const float2*>(&s_scores[(v << 6) + scol]);
                const bool     vis_a = (pos_a >= 0) && (kSparse || uint32_t(pos_a) <= vt[vi]);
                const bool     vis_b = (pos_b >= 0) && (kSparse || uint32_t(pos_b) <= vt[vi]);
                const float    sa    = vis_a ? sv.x : -qw4_inf();
                const float    sb    = vis_b ? sv.y : -qw4_inf();

                const float mt = qw4_warp_max(fmaxf(sa, sb));
                const float mn = fmaxf(m[vi], mt);
                float       corr;
                float       pe_a;
                float       pe_b;
                if (mn == -qw4_inf()) {
                    corr = 1.0f;
                    pe_a = 0.0f;
                    pe_b = 0.0f;
                } else {
                    corr = (m[vi] == -qw4_inf() || mn == m[vi]) ? 1.0f : exp2f(m[vi] - mn);
                    pe_a = vis_a ? exp2f(sa - mn) : 0.0f;
                    pe_b = vis_b ? exp2f(sb - mn) : 0.0f;
                }
                if (mt != -qw4_inf()) {
                    l[vi] = fmaf(l[vi], corr, qw4_warp_sum(pe_a + pe_b));
                    m[vi] = mn;
                }
                if (lane == 0u) {
                    corr_smem[v] = corr;
                    l_smem[v]    = l[vi];
                }
                const uint32_t p_packed = uint32_t(qw4_f2bf(pe_a)) | (uint32_t(qw4_f2bf(pe_b)) << 16);
                *reinterpret_cast<uint32_t*>(&ps[(v << 6) + (pc_sw << 3) + ((lane & 3u) << 1)]) = p_packed;
            }
        }
        if constexpr (kUseAsync) {
            qw4a_cp_async_wait0();
        }
        __syncthreads(); // V, ps, corr_smem, l_smem ready

        // Step B: O[16, hd] = O * corr + P[16, 64] @ V[64, hd].
        {
            const float corr0 = corr_smem[gid];
            const float corr1 = corr_smem[gid + 8u];
#pragma unroll
            for (uint32_t s = 0u; s < 4u; ++s) {
                if (corr0 != 1.0f) {
                    o[s][0] *= corr0;
                    o[s][1] *= corr0;
                }
                if (corr1 != 1.0f) {
                    o[s][2] *= corr1;
                    o[s][3] *= corr1;
                }
            }
            const uint32_t valid_k = qw4_minu(kQw4ApTcBc, n_keys - j0);
            for (uint32_t k0 = 0u; k0 < valid_k; k0 += 16u) {
                const uint32_t c0 = k0 >> 3;
                const uint32_t c1 = c0 + 1u;
                uint32_t       pa[4];
                pa[0] = qw4a_ld32(&ps[(gid << 6) + ((c0 ^ gid) << 3) + (tig << 1)]);
                pa[1] = qw4a_ld32(&ps[((gid + 8u) << 6) + ((c0 ^ gid) << 3) + (tig << 1)]);
                pa[2] = qw4a_ld32(&ps[(gid << 6) + ((c1 ^ gid) << 3) + (tig << 1)]);
                pa[3] = qw4a_ld32(&ps[((gid + 8u) << 6) + ((c1 ^ gid) << 3) + (tig << 1)]);

#pragma unroll
                for (uint32_t s = 0u; s < 4u; ++s) {
                    const uint32_t n_sub = warp + 8u * s;
                    if (n_sub < n_subs) {
                        const uint32_t v_row    = k0 + (lane & 15u);
                        const uint32_t v_col_sw = (n_sub ^ (v_row & 7u)) << 3;
                        uint32_t       vb0;
                        uint32_t       vb1;
                        qw4a_ldmatrix_x2_trans(vb0, vb1, &kv[(v_row << 8) + v_col_sw]);
                        qw4a_mma_bf16_16816(o[s], pa, vb0, vb1);
                    }
                }
            }
        }
    }

    // ---- epilogue: out = rA(rA(o / l) * rA(sigmoid(gate))) ----
    const uint32_t v0     = gid;
    const uint32_t v1     = gid + 8u;
    const float    inv0   = (v0 < nv && l_smem[v0] > 0.0f) ? (1.0f / l_smem[v0]) : 0.0f;
    const float    inv1   = (v1 < nv && l_smem[v1] > 0.0f) ? (1.0f / l_smem[v1]) : 0.0f;
    const uint32_t r0_abs = r_lo + v0 / nh;
    const uint32_t h0_abs = h0 + v0 % nh;
    const uint32_t r1_abs = r_lo + v1 / nh;
    const uint32_t h1_abs = h0 + v1 % nh;

#pragma unroll
    for (uint32_t s = 0u; s < 4u; ++s) {
        const uint32_t n_sub = warp + 8u * s;
        if (n_sub < n_subs) {
            const uint32_t d0 = n_sub * 8u + tig * 2u;
            if (v0 < nv) {
                const uint64_t goff0 = uint64_t(r0_abs) * p.g_row_stride + uint64_t(h0_abs) * p.g_head_stride + d0;
                const uint64_t ooff0 = uint64_t(r0_abs) * p.o_row_stride + uint64_t(h0_abs) * p.o_head_stride + d0;
                const float    ov0   = qw4_rA(o[s][0] * inv0);
                const float    ov1   = qw4_rA(o[s][1] * inv0);
                const float    gv0   = qw4_rA(qw4_sigmoid(qw4_bf2f(gate[goff0])));
                const float    gv1   = qw4_rA(qw4_sigmoid(qw4_bf2f(gate[goff0 + 1u])));
                out[ooff0]           = qw4_f2bf(ov0 * gv0);
                out[ooff0 + 1u]      = qw4_f2bf(ov1 * gv1);
            }
            if (v1 < nv) {
                const uint64_t goff1 = uint64_t(r1_abs) * p.g_row_stride + uint64_t(h1_abs) * p.g_head_stride + d0;
                const uint64_t ooff1 = uint64_t(r1_abs) * p.o_row_stride + uint64_t(h1_abs) * p.o_head_stride + d0;
                const float    ov2   = qw4_rA(o[s][2] * inv1);
                const float    ov3   = qw4_rA(o[s][3] * inv1);
                const float    gv2   = qw4_rA(qw4_sigmoid(qw4_bf2f(gate[goff1])));
                const float    gv3   = qw4_rA(qw4_sigmoid(qw4_bf2f(gate[goff1 + 1u])));
                out[ooff1]           = qw4_f2bf(ov2 * gv2);
                out[ooff1 + 1u]      = qw4_f2bf(ov3 * gv3);
            }
        }
    }
}

// ===============================================================================================================
// v0.16 P2: Multi-row union sparse QSA prefill (qw4_qsa_build_union + sparse_union_br{2,4}).
//   * Builds per-block deduplicated 4-token key-group union + per-row bitmask (including partial causal tails)
//     so 2 or 4 adjacent query rows share every KV load and saturate m16n8k16 M-lanes (16 or 32 active query vecs).
// ===============================================================================================================
template <uint32_t kBR>
__launch_bounds__(256)
__global__ void qw4_qsa_build_union(const int32_t* sel, const uint32_t* sel_count, uint32_t rows, uint32_t pos0,
                                    uint32_t sel_stride, uint32_t u_stride, int32_t* union_groups,
                                    uint8_t* union_mask, uint32_t* union_count) {
    constexpr uint32_t H = (kBR == 2u) ? 2048u : 4096u;
    static_assert((H & (H - 1u)) == 0u, "hash size must be power of two");

    __shared__ int32_t  h_key[H];
    __shared__ uint32_t h_mask[H];
    __shared__ uint32_t u_cnt;

    const uint32_t blk  = blockIdx.x;
    const uint32_t r_lo = blk * kBR;
    if (r_lo >= rows) {
        return;
    }
    const uint32_t nr  = qw4_minu(kBR, rows - r_lo);
    const uint32_t tid = threadIdx.x;

    for (uint32_t idx = tid; idx < H; idx += 256u) {
        h_key[idx]  = -1;
        h_mask[idx] = 0u;
    }
    if (tid == 0u) {
        u_cnt = 0u;
    }
    __syncthreads();

    auto insert_group = [&](int32_t g, uint32_t bit) {
        uint32_t slot = (uint32_t(g) * 2654435761u) & (H - 1u);
        for (uint32_t probe = 0u; probe < H; ++probe) {
            const int32_t cur = *reinterpret_cast<const volatile int32_t*>(&h_key[slot]);
            if (cur == g) {
                atomicOr(&h_mask[slot], bit);
                return;
            }
            if (cur == -1) {
                const int32_t prev = atomicCAS(&h_key[slot], -1, g);
                if (prev == -1 || prev == g) {
                    atomicOr(&h_mask[slot], bit);
                    return;
                }
            }
            slot = (slot + 1u) & (H - 1u);
        }
    };

    for (uint32_t b = 0u; b < nr; ++b) {
        const uint32_t t_b    = pos0 + r_lo + b;
        const uint32_t cg_b   = (t_b + 1u) / QW4_QSA_RATIO;
        const uint32_t nsel_b = qw4_minu(sel_count[r_lo + b], sel_stride);
        const int32_t* sel_b  = sel + uint64_t(r_lo + b) * sel_stride;
        const uint32_t bit    = 1u << b;
        for (uint32_t i = tid; i < nsel_b; i += 256u) {
            const int32_t g = sel_b[i];
            if (g >= 0 && uint32_t(g) < cg_b) {
                insert_group(g, bit);
            }
        }
        if (tid == 0u && (t_b + 1u) > cg_b * QW4_QSA_RATIO) {
            insert_group(int32_t(cg_b), bit);
        }
    }
    __syncthreads();

    for (uint32_t idx = tid; idx < H; idx += 256u) {
        const int32_t g = h_key[idx];
        if (g >= 0) {
            const uint32_t dst                           = atomicAdd(&u_cnt, 1u);
            union_groups[uint64_t(blk) * u_stride + dst] = g;
            union_mask[uint64_t(blk) * u_stride + dst]   = static_cast<uint8_t>(h_mask[idx]);
        }
    }
    __syncthreads();
    if (tid == 0u) {
        union_count[blk] = u_cnt;
    }
}

template <bool kUseAsync>
__launch_bounds__(256)
__global__ void qw4_qsa_attn_prefill_sparse_union_br2(const uint16_t* q, const uint16_t* gate, const uint16_t* k_pool,
                                                      const uint16_t* v_pool, const int32_t* page_table,
                                                      const int32_t* union_groups, const uint8_t* union_mask,
                                                      const uint32_t* union_count, uint32_t u_stride, uint16_t* out,
                                                      Qw4AttnParams p, Qw4AttnPrefillTile tl) {
    __shared__ __align__(16) uint16_t qs[kQw4ApVecs * kQw4ApMaxD];       //  8,192 B
    __shared__ __align__(16) uint16_t kv[kQw4ApTcBc * kQw4ApMaxD];       // 32,768 B
    __shared__ __align__(16) float    s_scores[kQw4ApVecs * kQw4ApTcBc]; //  4,096 B
    __shared__ __align__(16) uint16_t ps[kQw4ApVecs * kQw4ApTcBc];       //  2,048 B
    __shared__ __align__(16) uint64_t kbase[kQw4ApTcBc];                 //    512 B
    __shared__ __align__(16) int32_t  kpos[kQw4ApTcBc];                  //    256 B
    __shared__ __align__(16) float    l_smem[kQw4ApVecs];                //     64 B
    __shared__ __align__(16) float    corr_smem[kQw4ApVecs];             //     64 B
    __shared__ __align__(16) uint8_t  kmask[kQw4ApTcBc / QW4_QSA_RATIO]; //     16 B
    static_assert(sizeof(qs) + sizeof(kv) + sizeof(s_scores) + sizeof(ps) + sizeof(kbase) + sizeof(kpos) +
                          sizeof(l_smem) + sizeof(corr_smem) + sizeof(kmask) <= 49152u,
                  "qw4_qsa_attn_prefill_sparse_union_br2 static SMEM must fit within 48 KiB (49,152 B)");

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;
    const uint32_t tig  = lane & 3u;
    const uint32_t hd   = p.head_dim;

    const uint32_t kvh  = blockIdx.y / tl.n_hchunks;
    const uint32_t hch  = blockIdx.y % tl.n_hchunks;
    const uint32_t hl0  = hch * tl.hg;
    const uint32_t nh   = qw4_minu(tl.hg, tl.group - hl0);
    const uint32_t h0   = kvh * tl.group + hl0;
    const uint32_t blk  = blockIdx.x;
    const uint32_t r_lo = blk * 2u;
    if (r_lo >= p.rows || nh == 0u) {
        return;
    }
    const uint32_t nr = qw4_minu(2u, p.rows - r_lo);
    const uint32_t nv = nr * nh;

    for (uint32_t idx = tid; idx < kQw4ApVecs * hd; idx += blockDim.x) {
        const uint32_t v  = idx / hd;
        const uint32_t d  = idx - v * hd;
        uint16_t       qv = 0u;
        if (v < nv) {
            const uint32_t r = r_lo + v / nh;
            const uint32_t h = h0 + v % nh;
            qv               = q[uint64_t(r) * p.q_row_stride + uint64_t(h) * p.q_head_stride + d];
        }
        const uint32_t sc = ((d >> 3) ^ (v & 7u)) << 3;
        qs[(v << 8) + sc + (d & 7u)] = qv;
    }

    uint32_t vt[2];
    bool     vact[2];
    float    m[2];
    float    l[2];
#pragma unroll
    for (uint32_t vi = 0u; vi < 2u; ++vi) {
        const uint32_t v = warp + 8u * vi;
        vact[vi] = v < nv;
        vt[vi]   = p.pos0 + r_lo + (vact[vi] ? (v / nh) : 0u);
        m[vi]    = -qw4_inf();
        l[vi]    = 0.0f;
    }

    float o[4][4];
#pragma unroll
    for (uint32_t s = 0u; s < 4u; ++s) {
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            o[s][i] = 0.0f;
        }
    }

    const uint32_t u_cnt  = union_count[blk];
    const int32_t* ug_row = union_groups + uint64_t(blk) * u_stride;
    const uint8_t* um_row = union_mask + uint64_t(blk) * u_stride;
    const uint32_t n_keys = u_cnt * QW4_QSA_RATIO;

    if (tid < kQw4ApVecs) {
        l_smem[tid]    = 0.0f;
        corr_smem[tid] = 1.0f;
    }
    if (n_keys == 0u) {
        __syncthreads();
    }

    const uint32_t c8     = hd >> 3;
    const uint32_t n_subs = c8;
    const float    sl2    = p.scale * kQw4ApLog2e;

    for (uint32_t j0 = 0u; j0 < n_keys; j0 += kQw4ApTcBc) {
        __syncthreads();
        if (tid < kQw4ApTcBc) {
            const uint32_t i   = j0 + tid;
            int32_t        pos = -1;
            if (i < n_keys) {
                const uint32_t u = i >> 2;
                const int32_t  g = ug_row[u];
                pos              = g * int32_t(QW4_QSA_RATIO) + int32_t(i & 3u);
                if ((tid & 3u) == 0u) {
                    kmask[tid >> 2] = um_row[u];
                }
            } else if ((tid & 3u) == 0u) {
                kmask[tid >> 2] = 0u;
            }
            // Tail-group keys past t_max (invisible to both rows) may lie beyond the last page_table entry when
            // page_tokens % 4 != 0: mask them before qw4a_kv_addr (P22c[14..15] regression).
            if (pos > int32_t(p.pos0 + r_lo + nr - 1u)) pos = -1;
            kpos[tid]  = pos;
            kbase[tid] = (pos >= 0) ? qw4a_kv_addr(page_table, uint32_t(pos), p.page_tokens, p.hk, kvh, hd) : 0u;
        }
        __syncthreads();

        if constexpr (kUseAsync) {
            qw4a_load_kv_tile_async(kv, k_pool, kpos, kbase, c8, tid, warp, lane);
            qw4a_cp_async_commit();
            qw4a_cp_async_wait0();
        } else {
            qw4a_load_kv_tile(kv, k_pool, kpos, kbase, c8, tid, warp, lane);
        }
        __syncthreads();

        {
            float          acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const uint32_t k_row  = warp * 8u + gid;
            for (uint32_t k0 = 0u; k0 < hd; k0 += 16u) {
                const uint32_t c0 = k0 >> 3;
                const uint32_t c1 = c0 + 1u;
                uint32_t       a[4];
                a[0] = qw4a_ld32(&qs[(gid << 8) + ((c0 ^ gid) << 3) + (tig << 1)]);
                a[1] = qw4a_ld32(&qs[((gid + 8u) << 8) + ((c0 ^ gid) << 3) + (tig << 1)]);
                a[2] = qw4a_ld32(&qs[(gid << 8) + ((c1 ^ gid) << 3) + (tig << 1)]);
                a[3] = qw4a_ld32(&qs[((gid + 8u) << 8) + ((c1 ^ gid) << 3) + (tig << 1)]);

                const uint32_t b0 = qw4a_ld32(&kv[(k_row << 8) + ((c0 ^ gid) << 3) + (tig << 1)]);
                const uint32_t b1 = qw4a_ld32(&kv[(k_row << 8) + ((c1 ^ gid) << 3) + (tig << 1)]);
                qw4a_mma_bf16_16816(acc, a, b0, b1);
            }
            const uint32_t scol = ((warp * 4u + tig) ^ (gid << 2)) << 1;
            *reinterpret_cast<float2*>(&s_scores[(gid << 6) + scol])        = make_float2(acc[0] * sl2, acc[1] * sl2);
            *reinterpret_cast<float2*>(&s_scores[((gid + 8u) << 6) + scol]) = make_float2(acc[2] * sl2, acc[3] * sl2);
        }
        __syncthreads();

        if constexpr (kUseAsync) {
            qw4a_load_kv_tile_async(kv, v_pool, kpos, kbase, c8, tid, warp, lane);
            qw4a_cp_async_commit();
        } else {
            qw4a_load_kv_tile(kv, v_pool, kpos, kbase, c8, tid, warp, lane);
        }

        {
            const int32_t pos_a = kpos[2u * lane];
            const int32_t pos_b = kpos[2u * lane + 1u];
            const uint8_t mbyte = kmask[lane >> 1];
#pragma unroll
            for (uint32_t vi = 0u; vi < 2u; ++vi) {
                const uint32_t v     = warp + 8u * vi;
                const uint32_t pc_sw = (lane >> 2) ^ (v & 7u);
                if (!vact[vi]) {
                    if (lane == 0u) {
                        corr_smem[v] = 1.0f;
                        l_smem[v]    = 0.0f;
                    }
                    *reinterpret_cast<uint32_t*>(&ps[(v << 6) + (pc_sw << 3) + ((lane & 3u) << 1)]) = 0u;
                    continue;
                }
                const uint32_t vrow  = v / nh;
                const bool     gvis  = ((mbyte >> vrow) & 1u) != 0u;
                const uint32_t scol  = (lane ^ ((v & 7u) << 2)) << 1;
                const float2   sv    = *reinterpret_cast<const float2*>(&s_scores[(v << 6) + scol]);
                const bool     vis_a = gvis && (pos_a >= 0) && (uint32_t(pos_a) <= vt[vi]);
                const bool     vis_b = gvis && (pos_b >= 0) && (uint32_t(pos_b) <= vt[vi]);
                const float    sa    = vis_a ? sv.x : -qw4_inf();
                const float    sb    = vis_b ? sv.y : -qw4_inf();

                const float mt = qw4_warp_max(fmaxf(sa, sb));
                const float mn = fmaxf(m[vi], mt);
                float       corr, pe_a, pe_b;
                if (mn == -qw4_inf()) {
                    corr = 1.0f;
                    pe_a = 0.0f;
                    pe_b = 0.0f;
                } else {
                    corr = (m[vi] == -qw4_inf() || mn == m[vi]) ? 1.0f : exp2f(m[vi] - mn);
                    pe_a = vis_a ? exp2f(sa - mn) : 0.0f;
                    pe_b = vis_b ? exp2f(sb - mn) : 0.0f;
                }
                if (mt != -qw4_inf()) {
                    l[vi] = fmaf(l[vi], corr, qw4_warp_sum(pe_a + pe_b));
                    m[vi] = mn;
                }
                if (lane == 0u) {
                    corr_smem[v] = corr;
                    l_smem[v]    = l[vi];
                }
                const uint32_t p_packed = uint32_t(qw4_f2bf(pe_a)) | (uint32_t(qw4_f2bf(pe_b)) << 16);
                *reinterpret_cast<uint32_t*>(&ps[(v << 6) + (pc_sw << 3) + ((lane & 3u) << 1)]) = p_packed;
            }
        }
        if constexpr (kUseAsync) {
            qw4a_cp_async_wait0();
        }
        __syncthreads();

        {
            const float corr0 = corr_smem[gid];
            const float corr1 = corr_smem[gid + 8u];
#pragma unroll
            for (uint32_t s = 0u; s < 4u; ++s) {
                if (corr0 != 1.0f) {
                    o[s][0] *= corr0;
                    o[s][1] *= corr0;
                }
                if (corr1 != 1.0f) {
                    o[s][2] *= corr1;
                    o[s][3] *= corr1;
                }
            }
            const uint32_t valid_k = qw4_minu(kQw4ApTcBc, n_keys - j0);
            for (uint32_t k0 = 0u; k0 < valid_k; k0 += 16u) {
                const uint32_t c0 = k0 >> 3;
                const uint32_t c1 = c0 + 1u;
                uint32_t       pa[4];
                pa[0] = qw4a_ld32(&ps[(gid << 6) + ((c0 ^ gid) << 3) + (tig << 1)]);
                pa[1] = qw4a_ld32(&ps[((gid + 8u) << 6) + ((c0 ^ gid) << 3) + (tig << 1)]);
                pa[2] = qw4a_ld32(&ps[(gid << 6) + ((c1 ^ gid) << 3) + (tig << 1)]);
                pa[3] = qw4a_ld32(&ps[((gid + 8u) << 6) + ((c1 ^ gid) << 3) + (tig << 1)]);

#pragma unroll
                for (uint32_t s = 0u; s < 4u; ++s) {
                    const uint32_t n_sub = warp + 8u * s;
                    if (n_sub < n_subs) {
                        const uint32_t v_row    = k0 + (lane & 15u);
                        const uint32_t v_col_sw = (n_sub ^ (v_row & 7u)) << 3;
                        uint32_t       vb0, vb1;
                        qw4a_ldmatrix_x2_trans(vb0, vb1, &kv[(v_row << 8) + v_col_sw]);
                        qw4a_mma_bf16_16816(o[s], pa, vb0, vb1);
                    }
                }
            }
        }
    }

    const uint32_t v0     = gid;
    const uint32_t v1     = gid + 8u;
    const float    inv0   = (v0 < nv && l_smem[v0] > 0.0f) ? (1.0f / l_smem[v0]) : 0.0f;
    const float    inv1   = (v1 < nv && l_smem[v1] > 0.0f) ? (1.0f / l_smem[v1]) : 0.0f;
    const uint32_t r0_abs = r_lo + v0 / nh;
    const uint32_t h0_abs = h0 + v0 % nh;
    const uint32_t r1_abs = r_lo + v1 / nh;
    const uint32_t h1_abs = h0 + v1 % nh;

#pragma unroll
    for (uint32_t s = 0u; s < 4u; ++s) {
        const uint32_t n_sub = warp + 8u * s;
        if (n_sub < n_subs) {
            const uint32_t d0 = n_sub * 8u + tig * 2u;
            if (v0 < nv) {
                const uint64_t goff0 = uint64_t(r0_abs) * p.g_row_stride + uint64_t(h0_abs) * p.g_head_stride + d0;
                const uint64_t ooff0 = uint64_t(r0_abs) * p.o_row_stride + uint64_t(h0_abs) * p.o_head_stride + d0;
                const float    ov0   = qw4_rA(o[s][0] * inv0);
                const float    ov1   = qw4_rA(o[s][1] * inv0);
                const float    gv0   = qw4_rA(qw4_sigmoid(qw4_bf2f(gate[goff0])));
                const float    gv1   = qw4_rA(qw4_sigmoid(qw4_bf2f(gate[goff0 + 1u])));
                out[ooff0]           = qw4_f2bf(ov0 * gv0);
                out[ooff0 + 1u]      = qw4_f2bf(ov1 * gv1);
            }
            if (v1 < nv) {
                const uint64_t goff1 = uint64_t(r1_abs) * p.g_row_stride + uint64_t(h1_abs) * p.g_head_stride + d0;
                const uint64_t ooff1 = uint64_t(r1_abs) * p.o_row_stride + uint64_t(h1_abs) * p.o_head_stride + d0;
                const float    ov2   = qw4_rA(o[s][2] * inv1);
                const float    ov3   = qw4_rA(o[s][3] * inv1);
                const float    gv2   = qw4_rA(qw4_sigmoid(qw4_bf2f(gate[goff1])));
                const float    gv3   = qw4_rA(qw4_sigmoid(qw4_bf2f(gate[goff1 + 1u])));
                out[ooff1]           = qw4_f2bf(ov2 * gv2);
                out[ooff1 + 1u]      = qw4_f2bf(ov3 * gv3);
            }
        }
    }
}

// ===============================================================================================================
// v0.21.0 QSA sparse union BR=2 V3 (qw4_qsa_attn_prefill_sparse_union_br2_v21). STATOR_NO_V21_QSA_BR2_V3=1 => V1.
// Taken only for head_dim == 256, group == 8 (one head chunk), page_tokens % 4 == 0 and the async (cp.async) path.
// Same union (qw4_qsa_build_union<2>), same grid (row pair fastest, KV head in y), same TcBc = 64-key tiles at the FULL
// head_dim (no half-dim stages), same m16n8k16 S / P / O fragments, same FP32 log2-domain online softmax / BF16 P /
// contract epilogue as V1. V1 exposes the whole K gather latency (commit + wait_group 0 back to back) plus a dependent
// union_groups -> page_table -> address chain behind 2 of its 5 barriers per tile. V3 instead:
//   * K never touches SMEM: in V1 every K row is read by exactly one warp (k_row = warp * 8 + gid), so V3 loads the
//     B fragments straight from global (ld.global.cg.v4, 8 x 16 B per lane = 32 regs) for tile n + 1 right after the S
//     barrier of tile n: the gather is in flight during softmax(n) + PV(n). The head_dim reduction is k-permuted
//     (step 2i + h, lane tig: b0 / b1 = dims 8 (4i + tig) + 4h + {0,1} / {2,3}) so each quad reads 64 contiguous bytes
//     of its key row and Q is read with one LDS.128 per row per two MMAs (Q smem: 16 B chunk c of row v stored at
//     c ^ ((v & 1) << 2) => conflict-free 128-bit phases).
//   * V keeps V1's 32 KiB swizzled tile + ldmatrix (x4.trans: 2 n-subtiles per instruction); V(n) is issued with
//     cp.async.cg at the top of tile n and lands during QK(n) + softmax(n). Keys visible to neither row (tail-group
//     tokens past t_max, padding past the union) are zero-filled (src-size 0) and K is zeroed in registers.
//   * Per-group metadata (64-bit KV base of token 0 + 8-bit row x token visibility) is resolved TWO tiles ahead into a
//     double buffer with the dependent loads spread over the tile: union_groups / union_mask at the top, page_table after
//     the S barrier, the store after the P barrier. One page_table lookup per 4-token group (page_tokens % 4 == 0 =>
//     the 4 tokens share a page and 4 g <= t_max keeps the index in range, P22d).
//   * 3 barriers per tile (V-buffer WAR / metadata publish, S ready, V + P ready) vs V1's 5, none waiting on a K load.
//   * Static SMEM = 47,616 B (qs 8,192 + V 32,768 + S 4,096 + P 2,048 + meta 384 + l / corr 128) <= 48,128 B,
//     __launch_bounds__(256, 2): REG <= 128, 2 CTAs / SM like V1.
// ===============================================================================================================
inline constexpr uint32_t kQw4V21Hd     = 256u;                          // specialised head_dim
inline constexpr uint32_t kQw4V21Group  = 8u;                            // query heads per KV head (one head chunk)
inline constexpr uint32_t kQw4V21Keys   = kQw4ApTcBc;                    // 64 keys per tile (V1 TcBc)
inline constexpr uint32_t kQw4V21Groups = kQw4V21Keys / QW4_QSA_RATIO;   // 16 union groups per tile
static_assert(kQw4V21Hd == kQw4ApMaxD && kQw4V21Keys == 64u && kQw4V21Groups == 16u, "V3 tile geometry");
static_assert(kQw4V21Group * 2u == kQw4ApVecs, "V3: 2 rows x 8 heads == 16 query vectors");

__device__ __forceinline__ uint4 qw4v3_ldg_cg_v4(const uint16_t* p) {
    uint4          r;
    const uint64_t gaddr = static_cast<uint64_t>(__cvta_generic_to_global(p));
    asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(gaddr));
    return r;
}

__device__ __forceinline__ void qw4v3_ldmatrix_x4_trans(uint32_t (&r)[4], const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

// Visibility byte of union group g: bit r = token 4 g + r visible to row 0 (union bit 0 AND pos <= t0), bit 4 + r =
// visible to row 1. 0 for padding entries (mk == 0).
__device__ __forceinline__ uint32_t qw4v3_group_vis(uint32_t g, uint32_t mk, uint32_t t0, uint32_t t1) {
    uint32_t vis = 0u;
#pragma unroll
    for (uint32_t r = 0u; r < QW4_QSA_RATIO; ++r) {
        const uint32_t pos = g * QW4_QSA_RATIO + r;
        vis |= ((mk & 1u) != 0u && pos <= t0) ? (1u << r) : 0u;
        vis |= ((mk & 2u) != 0u && pos <= t1) ? (16u << r) : 0u;
    }
    return vis;
}

// Pool element offset of (token 4 g, kvh, 0); token 4 g + r sits r * hk * 256 elements further (same page).
__device__ __forceinline__ uint64_t qw4v3_group_base(uint32_t page, uint32_t g, uint32_t pt, uint32_t hk,
                                                     uint32_t kvh) {
    const uint32_t tok0 = g * QW4_QSA_RATIO;
    return ((uint64_t(page) * pt + uint64_t(tok0 % pt)) * hk + kvh) * uint64_t(kQw4V21Hd);
}

// K B-fragments of one key row (k-permuted, see above). Keys visible to neither row are zero (never read).
__device__ __forceinline__ void qw4v3_load_k(uint4 (&kr)[8], const uint16_t* k_row, bool vis, uint32_t tig) {
    if (vis) {
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            kr[i] = qw4v3_ldg_cg_v4(k_row + ((4u * i + tig) << 3));
        }
    } else {
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            kr[i] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

__launch_bounds__(256, 2)
__global__ void qw4_qsa_attn_prefill_sparse_union_br2_v21(const uint16_t* q, const uint16_t* gate,
                                                          const uint16_t* k_pool, const uint16_t* v_pool,
                                                          const int32_t* page_table, const int32_t* union_groups,
                                                          const uint8_t* union_mask, const uint32_t* union_count,
                                                          uint32_t u_stride, uint16_t* out, Qw4AttnParams p) {
    __shared__ __align__(16) uint4    qs4[kQw4ApVecs * (kQw4V21Hd / 8u)];   //  8,192 B
    __shared__ __align__(16) uint16_t vs[kQw4V21Keys * kQw4V21Hd];          // 32,768 B
    __shared__ __align__(16) float    s_scores[kQw4ApVecs * kQw4V21Keys];   //  4,096 B
    __shared__ __align__(16) uint16_t ps[kQw4ApVecs * kQw4V21Keys];         //  2,048 B
    __shared__ __align__(16) uint64_t mbase[2][kQw4V21Groups];              //    256 B
    __shared__ __align__(16) uint32_t mvis[2][kQw4V21Groups];               //    128 B
    __shared__ __align__(16) float    l_smem[kQw4ApVecs];                   //     64 B
    __shared__ __align__(16) float    corr_smem[kQw4ApVecs];                //     64 B
    static_assert(sizeof(qs4) + sizeof(vs) + sizeof(s_scores) + sizeof(ps) + sizeof(mbase) + sizeof(mvis) +
                          sizeof(l_smem) + sizeof(corr_smem) <= 48128u,
                  "qw4_qsa_attn_prefill_sparse_union_br2_v21 static SMEM must leave 1 KiB ptxas headroom (<= 48,128 B)");

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;
    const uint32_t tig  = lane & 3u;

    const uint32_t kvh  = blockIdx.y;
    const uint32_t h0   = kvh * kQw4V21Group;
    const uint32_t blk  = blockIdx.x;
    const uint32_t r_lo = blk * 2u;
    if (r_lo >= p.rows) {
        return; // block-uniform
    }
    const uint32_t nr   = qw4_minu(2u, p.rows - r_lo);
    const uint32_t nv   = nr * kQw4V21Group; // 8 or 16
    const bool     act1 = nr == 2u;          // vector warp + 8 (row 1) exists; vector warp (row 0) always does
    const uint32_t t0   = p.pos0 + r_lo;
    const uint32_t t1   = t0 + nr - 1u;      // == t0 when nr == 1 (row-1 union bits are never set then)

    // ---- Q -> smem, 16 B chunk c of vector v at c ^ ((v & 1) << 2) (zero for v >= nv) ----
    {
        const bool q_al16 = ((reinterpret_cast<uintptr_t>(q) & 15u) == 0u) && ((p.q_row_stride & 7u) == 0u) &&
                            ((p.q_head_stride & 7u) == 0u);
        for (uint32_t idx = tid; idx < kQw4ApVecs * (kQw4V21Hd / 8u); idx += 256u) {
            const uint32_t v  = idx >> 5;
            const uint32_t c  = idx & 31u;
            uint4          q4 = make_uint4(0u, 0u, 0u, 0u);
            if (v < nv) {
                const uint16_t* src = q + uint64_t(r_lo + (v >> 3)) * p.q_row_stride +
                                      uint64_t(h0 + (v & 7u)) * p.q_head_stride + (c << 3);
                q4 = qw4a_ld_kv16(src, q_al16);
            }
            qs4[(v << 5) + (c ^ ((v & 1u) << 2))] = q4;
        }
    }

    const uint32_t u_cnt   = union_count[blk];
    const uint32_t n_keys  = u_cnt * QW4_QSA_RATIO;
    const uint32_t n_tiles = (u_cnt + kQw4V21Groups - 1u) / kQw4V21Groups;
    const int32_t* ug_row  = union_groups + uint64_t(blk) * u_stride;
    const uint8_t* um_row  = union_mask + uint64_t(blk) * u_stride;
    const uint32_t pt      = p.page_tokens;
    const uint64_t tok_str = uint64_t(p.hk) * kQw4V21Hd; // elements between consecutive slots of one page

    // ---- metadata of tiles 0 and 1 (union entries 0 .. 31) ----
    if (tid < 2u * kQw4V21Groups) {
        uint32_t vis  = 0u;
        uint64_t base = 0u;
        if (tid < u_cnt) {
            const uint32_t g = uint32_t(ug_row[tid]);
            vis              = qw4v3_group_vis(g, um_row[tid], t0, t1);
            if (vis != 0u) {
                base = qw4v3_group_base(uint32_t(page_table[(g * QW4_QSA_RATIO) / pt]), g, pt, p.hk, kvh);
            }
        }
        mbase[tid >> 4][tid & 15u] = base;
        mvis[tid >> 4][tid & 15u]  = vis;
    }
    if (tid < kQw4ApVecs) {
        l_smem[tid]    = 0.0f;
        corr_smem[tid] = 1.0f;
    }
    __syncthreads(); // qs4, metadata of tiles 0 / 1, l / corr published

    float m[2] = {-qw4_inf(), -qw4_inf()};
    float l[2] = {0.0f, 0.0f};
    float o[4][4];
#pragma unroll
    for (uint32_t s = 0u; s < 4u; ++s) {
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            o[s][i] = 0.0f;
        }
    }

    // This lane's K row (B-fragment column n = gid of the warp's 8 keys): tile key warp * 8 + gid.
    const uint32_t k_grp = (warp * 8u + gid) >> 2;
    const uint32_t k_tok = gid & 3u;
    uint4          kr[8];
    {
        const uint32_t mv = mvis[0][k_grp];
        qw4v3_load_k(kr, k_pool + mbase[0][k_grp] + uint64_t(k_tok) * tok_str,
                     n_tiles > 0u && (((mv | (mv >> 4)) >> k_tok) & 1u) != 0u, tig);
    }

    const float sl2 = p.scale * kQw4ApLog2e;
    uint32_t    nx_g = 0u, nx_m = 0u, nx_vis = 0u, nx_pg = 0u; // tile + 2 metadata in flight (tid < 16 only)

    for (uint32_t tile = 0u; tile < n_tiles; ++tile) {
        const uint32_t cur  = tile & 1u;
        const bool     pre2 = tile + 2u < n_tiles; // block-uniform
        if (tile > 0u) {
            __syncthreads(); // PV(tile - 1) done with vs / ps / corr; metadata of tile + 1 published
        }

        // V(tile) -> vs (cp.async.cg; keys visible to neither row zero-filled, never read).
        for (uint32_t j = warp; j < kQw4V21Keys; j += 8u) {
            const uint32_t    g     = j >> 2;
            const uint32_t    r     = j & 3u;
            const uint32_t    mv    = mvis[cur][g];
            const bool        valid = (((mv | (mv >> 4)) >> r) & 1u) != 0u;
            const void* const gptr  = valid ? static_cast<const void*>(v_pool + mbase[cur][g] + uint64_t(r) * tok_str +
                                                                       (lane << 3))
                                            : static_cast<const void*>(v_pool);
            qw4a_cp_async_cg_l2_128(&vs[(j << 8) + ((lane ^ (j & 7u)) << 3)], gptr, valid ? 16 : 0);
        }
        qw4a_cp_async_commit();

        // Metadata of tile + 2, step 1: union entries (consumed after the S barrier).
        if (pre2 && tid < kQw4V21Groups) {
            const uint32_t u = (tile + 2u) * kQw4V21Groups + tid;
            nx_g             = u < u_cnt ? uint32_t(ug_row[u]) : 0u;
            nx_m             = u < u_cnt ? uint32_t(um_row[u]) : 0u;
        }

        // S[16, 64] = Q K^T * sl2: this warp's 8 keys, K B-fragments from registers.
        {
            float          acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const uint32_t qsw    = (gid & 1u) << 2;
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                const uint32_t cq = (4u * i + tig) ^ qsw;
                const uint4    qa = qs4[(gid << 5) + cq];
                const uint4    qb = qs4[((gid + 8u) << 5) + cq];
                uint32_t       a[4];
                a[0] = qa.x;
                a[1] = qb.x;
                a[2] = qa.y;
                a[3] = qb.y;
                qw4a_mma_bf16_16816(acc, a, kr[i].x, kr[i].y);
                a[0] = qa.z;
                a[1] = qb.z;
                a[2] = qa.w;
                a[3] = qb.w;
                qw4a_mma_bf16_16816(acc, a, kr[i].z, kr[i].w);
            }
            const uint32_t scol = ((warp * 4u + tig) ^ (gid << 2)) << 1;
            *reinterpret_cast<float2*>(&s_scores[(gid << 6) + scol])        = make_float2(acc[0] * sl2, acc[1] * sl2);
            *reinterpret_cast<float2*>(&s_scores[((gid + 8u) << 6) + scol]) = make_float2(acc[2] * sl2, acc[3] * sl2);
        }
        __syncthreads(); // S ready

        // K(tile + 1) -> registers: in flight during softmax(tile) + PV(tile).
        if (tile + 1u < n_tiles) {
            const uint32_t nb = cur ^ 1u;
            const uint32_t mv = mvis[nb][k_grp];
            qw4v3_load_k(kr, k_pool + mbase[nb][k_grp] + uint64_t(k_tok) * tok_str,
                         (((mv | (mv >> 4)) >> k_tok) & 1u) != 0u, tig);
        }

        // Metadata of tile + 2, step 2: visibility + page_table lookup (one per 4-token group, 4 g <= t_max).
        if (pre2 && tid < kQw4V21Groups) {
            nx_vis = qw4v3_group_vis(nx_g, nx_m, t0, t1);
            nx_pg  = nx_vis != 0u ? uint32_t(page_table[(nx_g * QW4_QSA_RATIO) / pt]) : 0u;
        }

        // Online softmax across 64 keys (V1 order and semantics): warp owns vectors `warp` (row 0), `warp + 8` (row 1).
        {
            const uint32_t mv = mvis[cur][lane >> 1];  // keys 2 lane, 2 lane + 1 share union group lane / 2
            const uint32_t ra = (lane & 1u) << 1;      // token of key 2 lane inside its group
#pragma unroll
            for (uint32_t vi = 0u; vi < 2u; ++vi) {
                const uint32_t v     = warp + 8u * vi;
                const uint32_t pc_sw = (lane >> 2) ^ (v & 7u);
                if (vi == 1u && !act1) {
                    if (lane == 0u) {
                        corr_smem[v] = 1.0f;
                        l_smem[v]    = 0.0f;
                    }
                    *reinterpret_cast<uint32_t*>(&ps[(v << 6) + (pc_sw << 3) + ((lane & 3u) << 1)]) = 0u;
                    continue; // warp-uniform
                }
                const uint32_t scol  = (lane ^ ((v & 7u) << 2)) << 1;
                const float2   sv    = *reinterpret_cast<const float2*>(&s_scores[(v << 6) + scol]);
                const uint32_t vb    = mv >> (4u * vi + ra);
                const bool     vis_a = (vb & 1u) != 0u;
                const bool     vis_b = (vb & 2u) != 0u;
                const float    sa    = vis_a ? sv.x : -qw4_inf();
                const float    sb    = vis_b ? sv.y : -qw4_inf();

                const float mt = qw4_warp_max(fmaxf(sa, sb));
                const float mn = fmaxf(m[vi], mt);
                float       corr, pe_a, pe_b;
                if (mn == -qw4_inf()) {
                    corr = 1.0f;
                    pe_a = 0.0f;
                    pe_b = 0.0f;
                } else {
                    corr = (m[vi] == -qw4_inf() || mn == m[vi]) ? 1.0f : exp2f(m[vi] - mn);
                    pe_a = vis_a ? exp2f(sa - mn) : 0.0f;
                    pe_b = vis_b ? exp2f(sb - mn) : 0.0f;
                }
                if (mt != -qw4_inf()) {
                    l[vi] = fmaf(l[vi], corr, qw4_warp_sum(pe_a + pe_b));
                    m[vi] = mn;
                }
                if (lane == 0u) {
                    corr_smem[v] = corr;
                    l_smem[v]    = l[vi];
                }
                const uint32_t p_packed = uint32_t(qw4_f2bf(pe_a)) | (uint32_t(qw4_f2bf(pe_b)) << 16);
                *reinterpret_cast<uint32_t*>(&ps[(v << 6) + (pc_sw << 3) + ((lane & 3u) << 1)]) = p_packed;
            }
        }
        qw4a_cp_async_wait0();
        __syncthreads(); // V(tile), P, corr, l ready; every reader of metadata buffer `cur` is done

        // Metadata of tile + 2, step 3: publish into buffer `cur` (visible after the next tile's first barrier).
        if (pre2 && tid < kQw4V21Groups) {
            mbase[cur][tid] = nx_vis != 0u ? qw4v3_group_base(nx_pg, nx_g, pt, p.hk, kvh) : 0u;
            mvis[cur][tid]  = nx_vis;
        }

        // O[16, 256] = O * corr + P[16, 64] @ V[64, 256]: warp owns n-subtiles warp + 8 s (s = 0..3).
        {
            const float corr0 = corr_smem[gid];
            const float corr1 = corr_smem[gid + 8u];
#pragma unroll
            for (uint32_t s = 0u; s < 4u; ++s) {
                if (corr0 != 1.0f) {
                    o[s][0] *= corr0;
                    o[s][1] *= corr0;
                }
                if (corr1 != 1.0f) {
                    o[s][2] *= corr1;
                    o[s][3] *= corr1;
                }
            }
            const uint32_t valid_k = qw4_minu(kQw4V21Keys, n_keys - tile * kQw4V21Keys);
            for (uint32_t k0 = 0u; k0 < valid_k; k0 += 16u) {
                const uint32_t c0 = k0 >> 3;
                const uint32_t c1 = c0 + 1u;
                uint32_t       pa[4];
                pa[0] = qw4a_ld32(&ps[(gid << 6) + ((c0 ^ gid) << 3) + (tig << 1)]);
                pa[1] = qw4a_ld32(&ps[((gid + 8u) << 6) + ((c0 ^ gid) << 3) + (tig << 1)]);
                pa[2] = qw4a_ld32(&ps[(gid << 6) + ((c1 ^ gid) << 3) + (tig << 1)]);
                pa[3] = qw4a_ld32(&ps[((gid + 8u) << 6) + ((c1 ^ gid) << 3) + (tig << 1)]);

                const uint32_t v_row = k0 + (lane & 15u);
#pragma unroll
                for (uint32_t sp = 0u; sp < 2u; ++sp) {
                    // lanes 0..15 address n-subtile warp + 16 sp (o[2 sp]), lanes 16..31 warp + 16 sp + 8 (o[2 sp + 1])
                    const uint32_t n_sub = warp + 16u * sp + ((lane >> 4) << 3);
                    uint32_t       vb[4];
                    qw4v3_ldmatrix_x4_trans(vb, &vs[(v_row << 8) + ((n_sub ^ (v_row & 7u)) << 3)]);
                    qw4a_mma_bf16_16816(o[2u * sp], pa, vb[0], vb[1]);
                    qw4a_mma_bf16_16816(o[2u * sp + 1u], pa, vb[2], vb[3]);
                }
            }
        }
    }

    // ---- epilogue: out = rA(rA(o / l) * rA(sigmoid(gate))) (V1) ----
    const uint32_t v0     = gid;
    const uint32_t v1     = gid + 8u;
    const float    inv0   = l_smem[v0] > 0.0f ? (1.0f / l_smem[v0]) : 0.0f;
    const float    inv1   = (v1 < nv && l_smem[v1] > 0.0f) ? (1.0f / l_smem[v1]) : 0.0f;
    const uint32_t hh_abs = h0 + gid; // vectors gid (row r_lo) and gid + 8 (row r_lo + 1) share head h0 + gid

#pragma unroll
    for (uint32_t s = 0u; s < 4u; ++s) {
        const uint32_t d0    = (warp + 8u * s) * 8u + tig * 2u;
        const uint64_t goff0 = uint64_t(r_lo) * p.g_row_stride + uint64_t(hh_abs) * p.g_head_stride + d0;
        const uint64_t ooff0 = uint64_t(r_lo) * p.o_row_stride + uint64_t(hh_abs) * p.o_head_stride + d0;
        const float    ov0   = qw4_rA(o[s][0] * inv0);
        const float    ov1   = qw4_rA(o[s][1] * inv0);
        const float    gv0   = qw4_rA(qw4_sigmoid(qw4_bf2f(gate[goff0])));
        const float    gv1   = qw4_rA(qw4_sigmoid(qw4_bf2f(gate[goff0 + 1u])));
        out[ooff0]           = qw4_f2bf(ov0 * gv0);
        out[ooff0 + 1u]      = qw4_f2bf(ov1 * gv1);
        if (v1 < nv) {
            const uint64_t goff1 = goff0 + p.g_row_stride;
            const uint64_t ooff1 = ooff0 + p.o_row_stride;
            const float    ov2   = qw4_rA(o[s][2] * inv1);
            const float    ov3   = qw4_rA(o[s][3] * inv1);
            const float    gv2   = qw4_rA(qw4_sigmoid(qw4_bf2f(gate[goff1])));
            const float    gv3   = qw4_rA(qw4_sigmoid(qw4_bf2f(gate[goff1 + 1u])));
            out[ooff1]           = qw4_f2bf(ov2 * gv2);
            out[ooff1 + 1u]      = qw4_f2bf(ov3 * gv3);
        }
    }
}

// ===============================================================================================================
// qw4_qsa_score_tc: SM121 warp-level mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 QSA indexer scorer.
// Tile: BM = 64 query rows x BN = 64 key groups x K = 128 across h = 0..n_heads-1.
//   * 256 threads (8 warps); warp w owns N-tile w*8..w*8+7 across all 4 M-tiles (m = 0..3).
//   * Static SMEM = 32,768 B (32 KiB <= 48 KiB default): ks[64 * 128] (16 KiB, loaded ONCE) + qs[64 * 128] (16 KiB).
//   * Causal early exit: if g0 >= cg(r_last), skip head loop and write -inf across tile.
// ===============================================================================================================
inline constexpr uint32_t kQw4QsTcBm     = 64u;
inline constexpr uint32_t kQw4QsTcBn     = 64u;
inline constexpr float    kQw4QsInvSqrtD = 0.08838834764831845f; // 1 / sqrt(128)
static_assert(QW4_QSA_DIM == 128u, "qw4_qsa_score_tc assumes QW4_QSA_DIM == 128");

__launch_bounds__(256)
__global__ void qw4_qsa_score_tc(const uint16_t* q, const uint16_t* pool, float* scores, Qw4QsaScoreParams p) {
    __shared__ __align__(16) uint16_t ks[kQw4QsTcBn * QW4_QSA_DIM]; // 16,384 B (shared across all heads)
    __shared__ __align__(16) uint16_t qs[kQw4QsTcBm * QW4_QSA_DIM]; // 16,384 B

    const uint32_t g0 = blockIdx.x * kQw4QsTcBn;
    const uint32_t r0 = blockIdx.y * kQw4QsTcBm;
    if (r0 >= p.rows || g0 >= p.n_groups) {
        return; // block-uniform
    }

    const uint32_t tid   = threadIdx.x;
    const uint32_t r_end = qw4_minu(r0 + kQw4QsTcBm, p.rows);
    const uint32_t g_end = qw4_minu(g0 + kQw4QsTcBn, p.n_groups);
    const uint32_t cg_last = (p.pos0 + r_end) / QW4_QSA_RATIO; // cg(r_end - 1) == (pos0 + (r_end - 1) + 1) / 4
    const float    neg_inf = -qw4_inf();

    if (g0 >= cg_last) { // block-uniform causal tile skip
        const uint32_t ng_tile = g_end - g0;
        const uint32_t nr_tile = r_end - r0;
        for (uint32_t idx = tid; idx < nr_tile * ng_tile; idx += 256u) {
            const uint32_t lr = idx / ng_tile;
            const uint32_t lg = idx - lr * ng_tile;
            scores[uint64_t(r0 + lr) * p.score_stride + (g0 + lg)] = neg_inf;
        }
        return;
    }

    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;
    const uint32_t tig  = lane & 3u;

    // Load K[64, 128] once into XOR-swizzled SMEM (1024 uint4 chunks / 256 threads = 4 iters).
    const bool pool_al16 = (reinterpret_cast<uintptr_t>(pool) & 15u) == 0u;
#pragma unroll
    for (uint32_t it = 0u; it < 4u; ++it) {
        const uint32_t idx = tid + it * 256u;
        const uint32_t j   = idx >> 4;
        const uint32_t c   = idx & 15u;
        const uint32_t g   = g0 + j;
        uint4          v4  = make_uint4(0u, 0u, 0u, 0u);
        if (g < p.n_groups) {
            const uint16_t* kg = pool + uint64_t(g) * QW4_QSA_DIM + (c << 3);
            if (pool_al16) {
                v4 = *reinterpret_cast<const uint4*>(kg);
            } else {
                v4 = make_uint4(uint32_t(kg[0]) | (uint32_t(kg[1]) << 16),
                                uint32_t(kg[2]) | (uint32_t(kg[3]) << 16),
                                uint32_t(kg[4]) | (uint32_t(kg[5]) << 16),
                                uint32_t(kg[6]) | (uint32_t(kg[7]) << 16));
            }
        }
        const uint32_t sc = (c ^ (j & 7u)) << 3;
        *reinterpret_cast<uint4*>(&ks[(j << 7) + sc]) = v4;
    }

    float tot[4][4];
#pragma unroll
    for (uint32_t m = 0u; m < 4u; ++m) {
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            tot[m][i] = 0.0f;
        }
    }

    const bool q_al16 = ((reinterpret_cast<uintptr_t>(q) & 15u) == 0u) && ((p.q_row_stride & 7u) == 0u) &&
                        ((p.q_head_stride & 7u) == 0u);

    for (uint32_t h = 0u; h < p.n_heads; ++h) {
        if (h > 0u) {
            __syncthreads(); // previous head's qs consumed
        }
#pragma unroll
        for (uint32_t it = 0u; it < 4u; ++it) {
            const uint32_t idx = tid + it * 256u;
            const uint32_t j   = idx >> 4;
            const uint32_t c   = idx & 15u;
            const uint32_t r   = r0 + j;
            uint4          v4  = make_uint4(0u, 0u, 0u, 0u);
            if (r < p.rows) {
                const uint16_t* qh = q + uint64_t(r) * p.q_row_stride + uint64_t(h) * p.q_head_stride + (c << 3);
                if (q_al16) {
                    v4 = *reinterpret_cast<const uint4*>(qh);
                } else {
                    v4 = make_uint4(uint32_t(qh[0]) | (uint32_t(qh[1]) << 16),
                                    uint32_t(qh[2]) | (uint32_t(qh[3]) << 16),
                                    uint32_t(qh[4]) | (uint32_t(qh[5]) << 16),
                                    uint32_t(qh[6]) | (uint32_t(qh[7]) << 16));
                }
            }
            const uint32_t sc = (c ^ (j & 7u)) << 3;
            *reinterpret_cast<uint4*>(&qs[(j << 7) + sc]) = v4;
        }
        __syncthreads();

        float dot[4][4];
#pragma unroll
        for (uint32_t m = 0u; m < 4u; ++m) {
#pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                dot[m][i] = 0.0f;
            }
        }
        for (uint32_t k0 = 0u; k0 < QW4_QSA_DIM; k0 += 16u) {
            const uint32_t c0    = k0 >> 3;
            const uint32_t c1    = c0 + 1u;
            const uint32_t n_row = warp * 8u + gid;
            const uint32_t b0    = qw4a_ld32(&ks[(n_row << 7) + ((c0 ^ gid) << 3) + (tig << 1)]);
            const uint32_t b1    = qw4a_ld32(&ks[(n_row << 7) + ((c1 ^ gid) << 3) + (tig << 1)]);
#pragma unroll
            for (uint32_t m = 0u; m < 4u; ++m) {
                const uint32_t m_row = m * 16u + gid;
                uint32_t       a[4];
                a[0] = qw4a_ld32(&qs[(m_row << 7) + ((c0 ^ gid) << 3) + (tig << 1)]);
                a[1] = qw4a_ld32(&qs[((m_row + 8u) << 7) + ((c0 ^ gid) << 3) + (tig << 1)]);
                a[2] = qw4a_ld32(&qs[(m_row << 7) + ((c1 ^ gid) << 3) + (tig << 1)]);
                a[3] = qw4a_ld32(&qs[((m_row + 8u) << 7) + ((c1 ^ gid) << 3) + (tig << 1)]);
                qw4a_mma_bf16_16816(dot[m], a, b0, b1);
            }
        }
#pragma unroll
        for (uint32_t m = 0u; m < 4u; ++m) {
            tot[m][0] += fmaxf(dot[m][0], 0.0f);
            tot[m][1] += fmaxf(dot[m][1], 0.0f);
            tot[m][2] += fmaxf(dot[m][2], 0.0f);
            tot[m][3] += fmaxf(dot[m][3], 0.0f);
        }
    }

    const uint32_t ga         = g0 + warp * 8u + tig * 2u;
    const uint32_t gb         = ga + 1u;
    const bool     scores_al8 = ((reinterpret_cast<uintptr_t>(scores) & 7u) == 0u) && ((p.score_stride & 1u) == 0u);
    if (ga >= p.n_groups) {
        return;
    }
#pragma unroll
    for (uint32_t m = 0u; m < 4u; ++m) {
        const uint32_t ra = r0 + m * 16u + gid;
        const uint32_t rb = ra + 8u;
        if (ra < p.rows) {
            const uint32_t cg_a = (p.pos0 + ra + 1u) / QW4_QSA_RATIO;
            const float    va0  = (ga < cg_a) ? (tot[m][0] * kQw4QsInvSqrtD) : neg_inf;
            const float    va1  = (gb < cg_a) ? (tot[m][1] * kQw4QsInvSqrtD) : neg_inf;
            if (scores_al8 && gb < p.n_groups) {
                *reinterpret_cast<float2*>(&scores[uint64_t(ra) * p.score_stride + ga]) = make_float2(va0, va1);
            } else {
                scores[uint64_t(ra) * p.score_stride + ga] = va0;
                if (gb < p.n_groups) {
                    scores[uint64_t(ra) * p.score_stride + gb] = va1;
                }
            }
        }
        if (rb < p.rows) {
            const uint32_t cg_b = (p.pos0 + rb + 1u) / QW4_QSA_RATIO;
            const float    vb0  = (ga < cg_b) ? (tot[m][2] * kQw4QsInvSqrtD) : neg_inf;
            const float    vb1  = (gb < cg_b) ? (tot[m][3] * kQw4QsInvSqrtD) : neg_inf;
            if (scores_al8 && gb < p.n_groups) {
                *reinterpret_cast<float2*>(&scores[uint64_t(rb) * p.score_stride + ga]) = make_float2(vb0, vb1);
            } else {
                scores[uint64_t(rb) * p.score_stride + ga] = vb0;
                if (gb < p.n_groups) {
                    scores[uint64_t(rb) * p.score_stride + gb] = vb1;
                }
            }
        }
    }
}

// ===============================================================================================================
// v0.20.0 qw4_qsa_topk_v20: exact top-min(budget, cg) by (score desc, g asc), ascending group ids — 0-bit identical
// to qw4_qsa_topk (the selected SET is unique, and both emit it in ascending g).
//   * Score bits are loaded as uint32 / uint4 and mapped with integer ops only (NaN -> -inf key, then sign flip ==
//     qw4_order_key), so --use_fast_math / FTZ can never touch subnormals, -0.0f or NaN payloads.
//   * 256 threads. cg <= 8192: the row is read from global ONCE (uint4 when 16 B aligned) into a 32 KiB smem key cache
//     while the pass-0 (bits 31..24) histogram is built; passes 1..3 re-scan smem. cg > 8192: same code, keys are
//     re-read (coalesced) from global each pass.
//   * 8 per-warp private 256-bin histograms + __match_any_sync aggregation (one atomic per distinct bin per warp
//     instruction: the top byte is shared by almost every score). One warp finds the threshold bucket with a
//     warp-parallel exclusive scan (lane L owns bins 255 - 8L .. 248 - 8L): 2 barriers per pass.
//   * Extraction: warp w owns a contiguous g range; ballot / popc counts, one 8-entry cross-warp prefix, then an
//     in-order re-walk writes g at gt_before + min(eq_before, need_eq).
//   * Static SMEM = 41,032 B (keys 32,768 + hist 8,192 + 72) <= 48,128 B.
// ===============================================================================================================
inline constexpr uint32_t kQw4TkSmemKeys = 8192u;

__device__ __forceinline__ uint32_t qw4_tk_key_bits(uint32_t u) {
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        u = 0xFF800000u; // NaN -> -inf (qw4_order_key)
    }
    return (u & 0x80000000u) != 0u ? ~u : (u | 0x80000000u);
}

// Must be called by all 32 lanes (warp-uniform control flow).
__device__ __forceinline__ void qw4_tk_hist_add(uint32_t* hw, uint32_t key, bool ok, uint32_t mask, uint32_t prefix,
                                                uint32_t shift, uint32_t lane) {
    const bool     hit  = ok && ((key & mask) == prefix);
    const uint32_t bin  = hit ? ((key >> shift) & 0xFFu) : 0x100u;
    const uint32_t peer = __match_any_sync(kQw4FullMask, bin);
    if (hit && lane == uint32_t(__ffs(int(peer)) - 1)) {
        atomicAdd(&hw[bin], uint32_t(__popc(peer)));
    }
}

__device__ __forceinline__ uint32_t qw4_tk_key_at(const uint32_t* keys, const uint32_t* row, bool fast, uint32_t g) {
    return fast ? keys[g] : qw4_tk_key_bits(__ldg(row + g));
}

__launch_bounds__(256, 2)
__global__ void qw4_qsa_topk_v20(const uint32_t* scores, int32_t* sel, uint32_t* sel_count, Qw4QsaTopkParams p) {
    __shared__ __align__(16) uint32_t keys[kQw4TkSmemKeys]; // 32,768 B
    __shared__ __align__(16) uint32_t hist[8][256];         //  8,192 B (per-warp private)
    __shared__ uint32_t               st[2];                // threshold prefix, remaining
    __shared__ uint32_t               wcnt[2][8];           // per-warp gt / eq counts
    static_assert(sizeof(keys) + sizeof(hist) + sizeof(st) + sizeof(wcnt) <= 48128u,
                  "qw4_qsa_topk_v20 static SMEM must leave 1 KiB ptxas headroom");

    const uint32_t r    = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t t    = p.pos0 + r;
    const uint32_t cg   = (t + 1u) / QW4_QSA_RATIO;
    const uint32_t K    = p.budget_groups;
    int32_t*       outp = sel + uint64_t(r) * p.sel_stride;

    if (cg <= K) { // block-uniform; identical to qw4_qsa_topk (scores never read)
        for (uint32_t g = tid; g < cg; g += 256u) {
            outp[g] = int32_t(g);
        }
        if (tid == 0u) {
            sel_count[r] = cg;
        }
        return;
    }
    const uint32_t* row  = scores + uint64_t(r) * p.score_stride;
    const bool      fast = cg <= kQw4TkSmemKeys;
    const bool      al   = (reinterpret_cast<uintptr_t>(row) & 15u) == 0u;

    for (uint32_t i = tid; i < 8u * 256u; i += 256u) {
        hist[i >> 8][i & 255u] = 0u;
    }
    __syncthreads();
    uint32_t* hw = hist[warp];

    // Pass 0 (bits 31..24), fused with the single global read (+ smem key cache on the fast path).
    {
        const uint32_t n4 = (cg + 3u) / 4u;
        for (uint32_t b4 = 0u; b4 < n4; b4 += 256u) { // warp-uniform trip count
            const uint32_t g0 = (b4 + tid) * 4u;
            uint32_t       k4[4];
            bool           ok[4];
            if (al && g0 + 3u < cg) {
                const uint4 v = __ldg(reinterpret_cast<const uint4*>(row + g0));
                k4[0]         = qw4_tk_key_bits(v.x);
                k4[1]         = qw4_tk_key_bits(v.y);
                k4[2]         = qw4_tk_key_bits(v.z);
                k4[3]         = qw4_tk_key_bits(v.w);
                ok[0] = ok[1] = ok[2] = ok[3] = true;
            } else {
#pragma unroll
                for (uint32_t e = 0u; e < 4u; ++e) {
                    ok[e] = g0 + e < cg;
                    k4[e] = ok[e] ? qw4_tk_key_bits(__ldg(row + g0 + e)) : 0u;
                }
            }
#pragma unroll
            for (uint32_t e = 0u; e < 4u; ++e) {
                if (fast && ok[e]) {
                    keys[g0 + e] = k4[e];
                }
                qw4_tk_hist_add(hw, k4[e], ok[e], 0u, 0u, 24u, lane);
            }
        }
    }

    uint32_t prefix = 0u;
    uint32_t rem    = K;
    uint32_t mask   = 0u;
    for (uint32_t pass = 0u; pass < 4u; ++pass) {
        const uint32_t shift = 24u - 8u * pass;
        if (pass > 0u) {
            for (uint32_t b = 0u; b < cg; b += 256u) { // warp-uniform trip count
                const uint32_t g  = b + tid;
                const bool     ok = g < cg;
                const uint32_t k  = ok ? qw4_tk_key_at(keys, row, fast, g) : 0u;
                qw4_tk_hist_add(hw, k, ok, mask, prefix, shift, lane);
            }
        }
        __syncthreads(); // histograms complete
        if (warp == 0u) {
            uint32_t h[8];
            uint32_t lsum = 0u;
#pragma unroll
            for (uint32_t k = 0u; k < 8u; ++k) {
                const uint32_t bin = 255u - 8u * lane - k;
                uint32_t       v   = 0u;
#pragma unroll
                for (uint32_t w = 0u; w < 8u; ++w) {
                    v += hist[w][bin];
                    hist[w][bin] = 0u; // ready for the next pass
                }
                h[k] = v;
                lsum += v;
            }
            const uint32_t before = qw4_warp_excl_scan(lsum, lane);
            if (before < rem && rem <= before + lsum) { // exactly one lane
                uint32_t cum   = before;
                bool     found = false;
#pragma unroll
                for (uint32_t k = 0u; k < 8u; ++k) {
                    if (!found && cum + h[k] >= rem) {
                        st[0] = prefix | ((255u - 8u * lane - k) << shift);
                        st[1] = rem - cum;
                        found = true;
                    }
                    cum += h[k];
                }
            }
        }
        __syncthreads(); // threshold published (and histograms cleared)
        prefix = st[0];
        rem    = st[1];
        mask |= 0xFFu << shift;
    }
    const uint32_t T       = prefix;
    const uint32_t need_eq = rem;

    // Extraction: warp w owns [w * chunk, (w + 1) * chunk) (chunk a multiple of 32).
    const uint32_t chunk = ((cg + 255u) / 256u) * 32u;
    const uint32_t g_beg = warp * chunk;
    uint32_t       c_gt  = 0u;
    uint32_t       c_eq  = 0u;
    for (uint32_t g0 = g_beg; g0 < g_beg + chunk; g0 += 32u) {
        const uint32_t g  = g0 + lane;
        const bool     ok = g < cg;
        const uint32_t k  = ok ? qw4_tk_key_at(keys, row, fast, g) : 0u;
        c_gt += uint32_t(__popc(__ballot_sync(kQw4FullMask, ok && k > T)));
        c_eq += uint32_t(__popc(__ballot_sync(kQw4FullMask, ok && k == T)));
    }
    if (lane == 0u) {
        wcnt[0][warp] = c_gt;
        wcnt[1][warp] = c_eq;
    }
    __syncthreads();
    uint32_t base_gt = 0u;
    uint32_t base_eq = 0u;
    for (uint32_t w = 0u; w < warp; ++w) {
        base_gt += wcnt[0][w];
        base_eq += wcnt[1][w];
    }
    const uint32_t lt = (1u << lane) - 1u;
    for (uint32_t g0 = g_beg; g0 < g_beg + chunk; g0 += 32u) {
        const uint32_t g   = g0 + lane;
        const bool     ok  = g < cg;
        const uint32_t k   = ok ? qw4_tk_key_at(keys, row, fast, g) : 0u;
        const bool     igt = ok && k > T;
        const bool     ieq = ok && k == T;
        const uint32_t bgt = __ballot_sync(kQw4FullMask, igt);
        const uint32_t beq = __ballot_sync(kQw4FullMask, ieq);
        const uint32_t gb  = base_gt + uint32_t(__popc(bgt & lt));
        const uint32_t eb  = base_eq + uint32_t(__popc(beq & lt));
        if (igt) {
            outp[gb + qw4_minu(eb, need_eq)] = int32_t(g);
        } else if (ieq && eb < need_eq) {
            outp[gb + eb] = int32_t(g);
        }
        base_gt += uint32_t(__popc(bgt));
        base_eq += uint32_t(__popc(beq));
    }
    if (tid == 0u) {
        sel_count[r] = K;
    }
}

} // namespace stator::qwen4::detail

namespace stator::qwen4::prefill::detail {

namespace {

inline bool qsa_tc_enabled() noexcept {
    return !::stator::qwen4::prefill::env_value_disables(std::getenv("STATOR_NO_V10_QSA_TC"));
}

inline bool qsa_sparse_tc_enabled() noexcept {
    return !::stator::qwen4::prefill::env_value_disables(std::getenv("STATOR_NO_V11_QSA_SPARSE_TC"));
}

inline bool qsa_async_enabled() noexcept {
    return !::stator::qwen4::prefill::env_value_disables(std::getenv("STATOR_NO_V13_QSA_ASYNC"));
}

template <typename F> void probe_local_qsa(F* fn, const char* name, uint32_t* mx, uint32_t* n, Status* st) {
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

std::atomic<uint64_t> g_qsa_topk_v2_launches{0u};
std::atomic<uint64_t> g_qsa_union_v1_launches{0u};
std::atomic<uint64_t> g_qsa_union_v3_launches{0u};

} // namespace

Status launch_qsa_attn_prefill(void* stream, const Qw4AttnParams& p, const uint16_t* q, const uint16_t* gate,
                               const uint16_t* k_pool, const uint16_t* v_pool, const int32_t* page_table,
                               const int32_t* sel, const uint32_t* sel_count, uint16_t* out,
                               uint32_t union_br, uint32_t union_stride, int32_t* union_groups,
                               uint8_t* union_mask, uint32_t* union_count, bool qsa_union_v21) {
    namespace q4 = ::stator::qwen4::detail;
    q4::Qw4AttnPrefillTile tl{};
    tl.group     = p.heads / p.hk;
    tl.hg        = tl.group < kAttnVecs ? tl.group : kAttnVecs;
    tl.n_hchunks = q4::qw4_ceil_div(tl.group, tl.hg);
    tl.br        = p.sparse != 0u ? 1u : (kAttnVecs / tl.hg);
    const bool tc_geom = (p.head_dim >= 16u) && ((p.head_dim % 16u) == 0u) && (p.head_dim <= QW4_ATTN_MAX_HEAD_DIM);
    const bool use_dense_tc  = (p.sparse == 0u) && tc_geom && qsa_tc_enabled();
    const bool use_sparse_tc = (p.sparse != 0u) && tc_geom && qsa_sparse_tc_enabled();
    const bool use_union     = use_sparse_tc && union_br == 2u && union_groups != nullptr &&
                               union_mask != nullptr && union_count != nullptr && union_stride > 0u &&
                               tl.group == 8u && tl.n_hchunks == 1u;
    const bool use_async =
        qsa_async_enabled() &&
        (((reinterpret_cast<uintptr_t>(k_pool) | reinterpret_cast<uintptr_t>(v_pool)) & 15u) == 0u) &&
        ((p.head_dim & 7u) == 0u);
    const char* kernel_name = "qw4_qsa_attn_prefill: ";
    if (use_dense_tc) {
        const dim3 grid(q4::qw4_ceil_div(p.rows, tl.br), p.hk * tl.n_hchunks);
        if (use_async) {
            kernel_name = "qw4_qsa_attn_prefill_tc<dense, async>: ";
            q4::qw4_qsa_attn_prefill_tc<false, true><<<grid, dim3(256), 0, static_cast<cudaStream_t>(stream)>>>(
                q, gate, k_pool, v_pool, page_table, nullptr, nullptr, out, p, tl);
        } else {
            kernel_name = "qw4_qsa_attn_prefill_tc<dense, sync>: ";
            q4::qw4_qsa_attn_prefill_tc<false, false><<<grid, dim3(256), 0, static_cast<cudaStream_t>(stream)>>>(
                q, gate, k_pool, v_pool, page_table, nullptr, nullptr, out, p, tl);
        }
    } else if (use_union) {
        cudaStream_t   cs   = static_cast<cudaStream_t>(stream);
        const uint32_t nblk = q4::qw4_ceil_div(p.rows, 2u);
        const dim3     grid(nblk, p.hk);
        tl.br = 2u;
        q4::qw4_qsa_build_union<2u><<<dim3(nblk), dim3(256), 0, cs>>>(
            sel, sel_count, p.rows, p.pos0, p.sel_stride, union_stride, union_groups, union_mask, union_count);
        const cudaError_t be = cudaGetLastError();
        if (be != cudaSuccess) {
            return Status::Err(ErrorCode::BackendError, std::string("qw4_qsa_build_union<2>: ") + cudaGetErrorString(be));
        }
        if (qsa_union_v21 && use_async && p.head_dim == q4::kQw4V21Hd && (p.page_tokens % QW4_QSA_RATIO) == 0u) {
            // v0.21.0 V3 (STATOR_NO_V21_QSA_BR2_V3 clear: decided per call by prefill_qsa_attn). Same grid as V1.
            g_qsa_union_v3_launches.fetch_add(1u, std::memory_order_relaxed);
            kernel_name = "qw4_qsa_attn_prefill_sparse_union_br2_v21: ";
            q4::qw4_qsa_attn_prefill_sparse_union_br2_v21<<<grid, dim3(256), 0, cs>>>(
                q, gate, k_pool, v_pool, page_table, union_groups, union_mask, union_count, union_stride, out, p);
        } else if (use_async) {
            g_qsa_union_v1_launches.fetch_add(1u, std::memory_order_relaxed);
            kernel_name = "qw4_qsa_attn_prefill_sparse_union_br2<async>: ";
            q4::qw4_qsa_attn_prefill_sparse_union_br2<true><<<grid, dim3(256), 0, cs>>>(
                q, gate, k_pool, v_pool, page_table, union_groups, union_mask, union_count, union_stride, out, p, tl);
        } else {
            g_qsa_union_v1_launches.fetch_add(1u, std::memory_order_relaxed);
            kernel_name = "qw4_qsa_attn_prefill_sparse_union_br2<sync>: ";
            q4::qw4_qsa_attn_prefill_sparse_union_br2<false><<<grid, dim3(256), 0, cs>>>(
                q, gate, k_pool, v_pool, page_table, union_groups, union_mask, union_count, union_stride, out, p, tl);
        }
    } else if (use_sparse_tc) {
        const dim3 grid(q4::qw4_ceil_div(p.rows, tl.br), p.hk * tl.n_hchunks);
        if (use_async) {
            kernel_name = "qw4_qsa_attn_prefill_tc<sparse, async>: ";
            q4::qw4_qsa_attn_prefill_tc<true, true><<<grid, dim3(256), 0, static_cast<cudaStream_t>(stream)>>>(
                q, gate, k_pool, v_pool, page_table, sel, sel_count, out, p, tl);
        } else {
            kernel_name = "qw4_qsa_attn_prefill_tc<sparse, sync>: ";
            q4::qw4_qsa_attn_prefill_tc<true, false><<<grid, dim3(256), 0, static_cast<cudaStream_t>(stream)>>>(
                q, gate, k_pool, v_pool, page_table, sel, sel_count, out, p, tl);
        }
    } else {
        const dim3 grid(q4::qw4_ceil_div(p.rows, tl.br), p.hk * tl.n_hchunks);
        q4::qw4_qsa_attn_prefill<<<grid, dim3(256), 0, static_cast<cudaStream_t>(stream)>>>(
            q, gate, k_pool, v_pool, page_table, sel, sel_count, out, p, tl);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        return Status::Err(ErrorCode::BackendError, std::string(kernel_name) + cudaGetErrorString(e));
    }
    return Status::Ok();
}

Status qsa_prefill_v16_local_bytes_for_test(uint32_t* max_local, uint32_t* n_kernels) {
    namespace q4 = ::stator::qwen4::detail;
    uint32_t mx = 0u, n = 0u;
    Status   st = Status::Ok();
    probe_local_qsa(q4::qw4_qsa_build_union<2u>, "qw4_qsa_build_union<2>", &mx, &n, &st);
    probe_local_qsa(q4::qw4_qsa_attn_prefill_sparse_union_br2<false>,
                    "qw4_qsa_attn_prefill_sparse_union_br2<false>", &mx, &n, &st);
    probe_local_qsa(q4::qw4_qsa_attn_prefill_sparse_union_br2<true>,
                    "qw4_qsa_attn_prefill_sparse_union_br2<true>", &mx, &n, &st);
    if (max_local != nullptr) {
        *max_local = mx;
    }
    if (n_kernels != nullptr) {
        *n_kernels = n;
    }
    return st;
}

Status qsa_prefill_v13_local_bytes_for_test(uint32_t* max_local, uint32_t* n_kernels) {
    namespace q4 = ::stator::qwen4::detail;
    uint32_t mx = 0u, n = 0u;
    Status   st = Status::Ok();
    probe_local_qsa(q4::qw4_qsa_attn_prefill, "qw4_qsa_attn_prefill", &mx, &n, &st);
    probe_local_qsa(q4::qw4_qsa_attn_prefill_tc<false, false>, "qw4_qsa_attn_prefill_tc<false, false>", &mx, &n, &st);
    probe_local_qsa(q4::qw4_qsa_attn_prefill_tc<false, true>, "qw4_qsa_attn_prefill_tc<false, true>", &mx, &n, &st);
    probe_local_qsa(q4::qw4_qsa_attn_prefill_tc<true, false>, "qw4_qsa_attn_prefill_tc<true, false>", &mx, &n, &st);
    probe_local_qsa(q4::qw4_qsa_attn_prefill_tc<true, true>, "qw4_qsa_attn_prefill_tc<true, true>", &mx, &n, &st);
    probe_local_qsa(q4::qw4_qsa_score_tc, "qw4_qsa_score_tc", &mx, &n, &st);
    if (max_local != nullptr) {
        *max_local = mx;
    }
    if (n_kernels != nullptr) {
        *n_kernels = n;
    }
    return st;
}

Status launch_qsa_score_tc(void* stream, const Qw4QsaScoreParams& p, const uint16_t* q, const uint16_t* pool,
                           float* scores) {
    namespace q4 = ::stator::qwen4::detail;
    const dim3 grid(q4::qw4_ceil_div(p.n_groups, q4::kQw4QsTcBn),
                    q4::qw4_ceil_div(p.rows, q4::kQw4QsTcBm));
    q4::qw4_qsa_score_tc<<<grid, dim3(256), 0, static_cast<cudaStream_t>(stream)>>>(q, pool, scores, p);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        return Status::Err(ErrorCode::BackendError, std::string("qw4_qsa_score_tc: ") + cudaGetErrorString(e));
    }
    return Status::Ok();
}

Status launch_qsa_topk_v20(void* stream, const Qw4QsaTopkParams& p, const uint32_t* scores, int32_t* sel,
                           uint32_t* sel_count) {
    namespace q4 = ::stator::qwen4::detail;
    q4::qw4_qsa_topk_v20<<<dim3(p.rows), dim3(256), 0, static_cast<cudaStream_t>(stream)>>>(scores, sel, sel_count,
                                                                                            p);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        return Status::Err(ErrorCode::BackendError, std::string("qw4_qsa_topk_v20: ") + cudaGetErrorString(e));
    }
    g_qsa_topk_v2_launches.fetch_add(1u, std::memory_order_relaxed);
    return Status::Ok();
}

uint64_t qsa_topk_v20_launches_for_test() noexcept {
    return g_qsa_topk_v2_launches.load(std::memory_order_relaxed);
}

uint64_t qsa_union_v21_launches_for_test() noexcept {
    return g_qsa_union_v3_launches.load(std::memory_order_relaxed);
}

uint64_t qsa_union_v1_launches_for_test() noexcept {
    return g_qsa_union_v1_launches.load(std::memory_order_relaxed);
}

Status qsa_v21_attrs_for_test(QsaV21Attrs* out) {
    namespace q4 = ::stator::qwen4::detail;
    QsaV21Attrs        a{};
    cudaFuncAttributes fa{};
    Status             st = Status::Ok();
    cudaError_t        e  = cudaFuncGetAttributes(&fa, q4::qw4_qsa_attn_prefill_sparse_union_br2_v21);
    int                nb = 0;
    if (e == cudaSuccess) {
        e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, q4::qw4_qsa_attn_prefill_sparse_union_br2_v21, 256, 0);
    }
    if (e != cudaSuccess) {
        (void)cudaGetLastError();
        st = Status::Err(ErrorCode::BackendError,
                         std::string("qw4_qsa_attn_prefill_sparse_union_br2_v21: ") + cudaGetErrorString(e));
    } else {
        a.max_local = fa.localSizeBytes > 0xFFFFFFFFull ? 0xFFFFFFFFu : static_cast<uint32_t>(fa.localSizeBytes);
        a.max_regs  = fa.numRegs > 0 ? static_cast<uint32_t>(fa.numRegs) : 0u;
        a.max_smem  = fa.sharedSizeBytes > 0xFFFFFFFFull ? 0xFFFFFFFFu : static_cast<uint32_t>(fa.sharedSizeBytes);
        a.blocks    = nb > 0 ? static_cast<uint32_t>(nb) : 0u;
        a.n_kernels = 1u;
    }
    if (out != nullptr) {
        *out = a;
    }
    return st;
}

Status qsa_v20_attrs_for_test(QsaV20Attrs* out) {
    namespace q4 = ::stator::qwen4::detail;
    QsaV20Attrs a{};
    a.topk_blocks = 0xFFFFFFFFu;
    auto probe    = [&](auto* fn, const char* name) -> Status {
        cudaFuncAttributes fa{};
        cudaError_t        e = cudaFuncGetAttributes(&fa, fn);
        if (e != cudaSuccess) {
            (void)cudaGetLastError();
            return Status::Err(ErrorCode::BackendError, std::string(name) + ": " + cudaGetErrorString(e));
        }
        int nb = 0;
        e      = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, fn, 256, 0);
        if (e != cudaSuccess) {
            (void)cudaGetLastError();
            return Status::Err(ErrorCode::BackendError, std::string(name) + " occupancy: " + cudaGetErrorString(e));
        }
        const uint32_t lb = fa.localSizeBytes > 0xFFFFFFFFull ? 0xFFFFFFFFu : static_cast<uint32_t>(fa.localSizeBytes);
        const uint32_t sb = fa.sharedSizeBytes > 0xFFFFFFFFull ? 0xFFFFFFFFu : static_cast<uint32_t>(fa.sharedSizeBytes);
        const uint32_t rg = fa.numRegs > 0 ? static_cast<uint32_t>(fa.numRegs) : 0u;
        const uint32_t bl = nb > 0 ? static_cast<uint32_t>(nb) : 0u;
        a.max_local       = lb > a.max_local ? lb : a.max_local;
        a.max_regs        = rg > a.max_regs ? rg : a.max_regs;
        a.max_smem        = sb > a.max_smem ? sb : a.max_smem; // + 0 B dynamic SMEM at launch
        a.topk_blocks     = bl < a.topk_blocks ? bl : a.topk_blocks;
        ++a.n_kernels;
        return Status::Ok();
    };
    const Status st = probe(q4::qw4_qsa_topk_v20, "qw4_qsa_topk_v20");
    if (a.topk_blocks == 0xFFFFFFFFu) {
        a.topk_blocks = 0u;
    }
    if (out != nullptr) {
        *out = a;
    }
    return st;
}

} // namespace stator::qwen4::prefill::detail
