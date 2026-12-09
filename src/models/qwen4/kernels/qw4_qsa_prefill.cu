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
// v0.17 P3 (rollback STATOR_NO_V17_QSA_PIPE=1 -> the v0.16 kernels above, unchanged):
//   * qw4_qsa_build_union_sorted<BR>: same dedup hash as qw4_qsa_build_union, then an in-SMEM bitonic sort of the
//     whole hash table (empty slots hold -1 == 0xFFFFFFFF as u32 and sink to the end), so the union is emitted in
//     ASCENDING group order: run-to-run deterministic (v0.16 compaction order depended on atomicAdd order) and
//     sequential in KV position. Optionally writes the paged KV element offset of (4 g, kvh = 0) per union entry
//     (page_tokens % 4 == 0 => all 4 tokens of a group share one page), removing the dependent
//     ug_row -> page_table chase from the attention kernel.
//   * qw4_qsa_attn_prefill_sparse_union_br2_pipe<async>: bitwise the v0.16 BR=2 arithmetic, with double-buffered
//     tile indices (kpos / kbase / kmask, +784 B SMEM) whose tile j+1 resolution is issued right after tile j's K
//     cp.async (global index loads overlap the KV gather), saving one block barrier per 64-key tile. Keys of the
//     union tail group past the block's last row (pos > pos0 + r_lo + nr - 1) are zero-filled instead of read (they
//     are invisible to every row: identical softmax / PV terms, and no page-table read past the last valid page).
// ===============================================================================================================
struct Qw4QsaUnionParams {
    uint32_t rows;
    uint32_t pos0;
    uint32_t sel_stride;
    uint32_t u_stride;
    uint32_t page_tokens;
    uint32_t hk;
    uint32_t head_dim;
    uint32_t _pad0;
};

template <uint32_t kBR>
__launch_bounds__(256)
__global__ void qw4_qsa_build_union_sorted(const int32_t* sel, const uint32_t* sel_count, const int32_t* page_table,
                                           Qw4QsaUnionParams up, int32_t* union_groups, uint8_t* union_mask,
                                           uint32_t* union_count, uint64_t* union_base) {
    constexpr uint32_t H = (kBR == 2u) ? 2048u : 4096u;
    static_assert((H & (H - 1u)) == 0u, "hash / bitonic size must be a power of two");
    static_assert(H >= kBR * (512u + 1u), "hash must hold BR rows x (sel_stride <= 512 groups + 1 tail group)");
    static_assert(kBR <= 8u, "union_mask is 8 bits per entry");

    __shared__ int32_t  h_key[H];
    __shared__ uint32_t h_mask[H];
    __shared__ uint32_t u_cnt;

    const uint32_t blk  = blockIdx.x;
    const uint32_t r_lo = blk * kBR;
    if (r_lo >= up.rows) {
        return; // block-uniform
    }
    const uint32_t nr  = qw4_minu(kBR, up.rows - r_lo);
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
        const uint32_t t_b    = up.pos0 + r_lo + b;
        const uint32_t cg_b   = (t_b + 1u) / QW4_QSA_RATIO;
        const uint32_t nsel_b = qw4_minu(sel_count[r_lo + b], up.sel_stride);
        const int32_t* sel_b  = sel + uint64_t(r_lo + b) * up.sel_stride;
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

    // Bitonic sort of (key as u32, mask) over the whole table: valid keys are unique and < 2^31, empty slots are
    // 0xFFFFFFFF with mask 0 (equal keys are interchangeable), so the result is fully deterministic.
    uint32_t* skey = reinterpret_cast<uint32_t*>(h_key);
    for (uint32_t k = 2u; k <= H; k <<= 1) {
        for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
            for (uint32_t i = tid; i < H / 2u; i += 256u) {
                const uint32_t lo  = ((i & ~(j - 1u)) << 1) | (i & (j - 1u));
                const uint32_t hi  = lo | j;
                const uint32_t ka  = skey[lo];
                const uint32_t kb  = skey[hi];
                const bool     asc = (lo & k) == 0u;
                if ((ka > kb) == asc && ka != kb) {
                    skey[lo]           = kb;
                    skey[hi]           = ka;
                    const uint32_t mlo = h_mask[lo];
                    h_mask[lo]         = h_mask[hi];
                    h_mask[hi]         = mlo;
                }
            }
            __syncthreads();
        }
    }

    uint32_t n_local = 0u;
    for (uint32_t idx = tid; idx < H; idx += 256u) {
        const uint32_t g = skey[idx];
        if (g != 0xFFFFFFFFu) {
            ++n_local;
            const uint64_t dst = uint64_t(blk) * up.u_stride + idx;
            union_groups[dst]  = int32_t(g);
            union_mask[dst]    = static_cast<uint8_t>(h_mask[idx]);
            if (union_base != nullptr) {
                union_base[dst] = qw4a_kv_addr(page_table, g * QW4_QSA_RATIO, up.page_tokens, up.hk, 0u, up.head_dim);
            }
        }
    }
    if (n_local != 0u) {
        atomicAdd(&u_cnt, n_local); // integer sum: order independent
    }
    __syncthreads();
    if (tid == 0u) {
        union_count[blk] = u_cnt;
    }
}

// Resolve 64 union keys [j0, j0 + 64) into (kpos, kbase, kmask) (threads tid < 64; warps 0-1).
__device__ __forceinline__ void qw4a_union_tile_idx(uint32_t tid, uint32_t j0, uint32_t n_keys, uint32_t t_max,
                                                    const int32_t* ug_row, const uint8_t* um_row,
                                                    const uint64_t* ub_row, const int32_t* page_table,
                                                    uint32_t page_tokens, uint32_t hk, uint32_t head_dim,
                                                    uint32_t kvh, int32_t* kpos, uint64_t* kbase, uint8_t* kmask) {
    const uint32_t i    = j0 + tid;
    int32_t        pos  = -1;
    uint64_t       base = 0u;
    if (i < n_keys) {
        const uint32_t u  = i >> 2;
        const uint32_t o  = i & 3u;
        const uint32_t g  = uint32_t(ug_row[u]);
        const uint32_t pk = g * QW4_QSA_RATIO + o;
        if (pk <= t_max) {
            pos  = int32_t(pk);
            base = (ub_row != nullptr)
                       ? ub_row[u] + (uint64_t(o) * uint64_t(hk) + uint64_t(kvh)) * uint64_t(head_dim)
                       : qw4a_kv_addr(page_table, pk, page_tokens, hk, kvh, head_dim);
        }
        if (o == 0u) {
            kmask[tid >> 2] = um_row[u];
        }
    } else if ((tid & 3u) == 0u) {
        kmask[tid >> 2] = 0u;
    }
    kpos[tid]  = pos;
    kbase[tid] = base;
}

template <bool kUseAsync>
__launch_bounds__(256)
__global__ void qw4_qsa_attn_prefill_sparse_union_br2_pipe(const uint16_t* q, const uint16_t* gate,
                                                           const uint16_t* k_pool, const uint16_t* v_pool,
                                                           const int32_t* page_table, const int32_t* union_groups,
                                                           const uint8_t* union_mask, const uint32_t* union_count,
                                                           const uint64_t* union_base, uint32_t u_stride,
                                                           uint16_t* out, Qw4AttnParams p, Qw4AttnPrefillTile tl) {
    constexpr uint32_t kGpt = kQw4ApTcBc / QW4_QSA_RATIO; // 16 union groups per 64-key tile
    __shared__ __align__(16) uint16_t qs[kQw4ApVecs * kQw4ApMaxD];       //  8,192 B
    __shared__ __align__(16) uint16_t kv[kQw4ApTcBc * kQw4ApMaxD];       // 32,768 B
    __shared__ __align__(16) float    s_scores[kQw4ApVecs * kQw4ApTcBc]; //  4,096 B
    __shared__ __align__(16) uint16_t ps[kQw4ApVecs * kQw4ApTcBc];       //  2,048 B
    __shared__ __align__(16) uint64_t kbase[2][kQw4ApTcBc];              //  1,024 B (double-buffered)
    __shared__ __align__(16) int32_t  kpos[2][kQw4ApTcBc];               //    512 B (double-buffered)
    __shared__ __align__(16) float    l_smem[kQw4ApVecs];                //     64 B
    __shared__ __align__(16) float    corr_smem[kQw4ApVecs];             //     64 B
    __shared__ __align__(16) uint8_t  kmask[2][kGpt];                    //     32 B (double-buffered)
    static_assert(sizeof(qs) + sizeof(kv) + sizeof(s_scores) + sizeof(ps) + sizeof(kbase) + sizeof(kpos) +
                          sizeof(l_smem) + sizeof(corr_smem) + sizeof(kmask) <= 49152u,
                  "qw4_qsa_attn_prefill_sparse_union_br2_pipe static SMEM must fit within 48 KiB (2 CTAs/SM)");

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
        return; // block-uniform
    }
    const uint32_t nr    = qw4_minu(2u, p.rows - r_lo);
    const uint32_t nv    = nr * nh;
    const uint32_t t_max = p.pos0 + r_lo + nr - 1u; // last query position of the block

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

    const uint32_t  u_cnt  = union_count[blk];
    const int32_t*  ug_row = union_groups + uint64_t(blk) * u_stride;
    const uint8_t*  um_row = union_mask + uint64_t(blk) * u_stride;
    const uint64_t* ub_row = (union_base != nullptr) ? (union_base + uint64_t(blk) * u_stride) : nullptr;
    const uint32_t  n_keys = u_cnt * QW4_QSA_RATIO;

    if (tid < kQw4ApVecs) {
        l_smem[tid]    = 0.0f;
        corr_smem[tid] = 1.0f;
    }
    // Prologue: tile 0 indices (published by the first loop barrier).
    if (n_keys != 0u && tid < kQw4ApTcBc) {
        qw4a_union_tile_idx(tid, 0u, n_keys, t_max, ug_row, um_row, ub_row, page_table, p.page_tokens, p.hk, hd,
                            kvh, kpos[0], kbase[0], kmask[0]);
    }
    if (n_keys == 0u) {
        __syncthreads();
    }

    const uint32_t c8     = hd >> 3;
    const uint32_t n_subs = c8;
    const float    sl2    = p.scale * kQw4ApLog2e;

    uint32_t buf = 0u;
    for (uint32_t j0 = 0u; j0 < n_keys; j0 += kQw4ApTcBc, buf ^= 1u) {
        // (A) tile j indices visible; tile j-1 PV finished reading kv.
        __syncthreads();
        const int32_t*  kp = kpos[buf];
        const uint64_t* kb = kbase[buf];

        if constexpr (kUseAsync) {
            qw4a_load_kv_tile_async(kv, k_pool, kp, kb, c8, tid, warp, lane);
            qw4a_cp_async_commit();
        } else {
            qw4a_load_kv_tile(kv, k_pool, kp, kb, c8, tid, warp, lane);
        }
        // Prefetch tile j+1 indices into the other buffer while the K gather is in flight. Its previous readers
        // (tile j-1 K / V issue and softmax) all completed before tile j-1's barrier (D).
        if (j0 + kQw4ApTcBc < n_keys && tid < kQw4ApTcBc) {
            qw4a_union_tile_idx(tid, j0 + kQw4ApTcBc, n_keys, t_max, ug_row, um_row, ub_row, page_table,
                                p.page_tokens, p.hk, hd, kvh, kpos[buf ^ 1u], kbase[buf ^ 1u], kmask[buf ^ 1u]);
        }
        if constexpr (kUseAsync) {
            qw4a_cp_async_wait0();
        }
        __syncthreads(); // (B) K tile ready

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
        __syncthreads(); // (C) s_scores ready, K consumed

        if constexpr (kUseAsync) {
            qw4a_load_kv_tile_async(kv, v_pool, kp, kb, c8, tid, warp, lane);
            qw4a_cp_async_commit();
        } else {
            qw4a_load_kv_tile(kv, v_pool, kp, kb, c8, tid, warp, lane);
        }

        {
            const int32_t pos_a = kp[2u * lane];
            const int32_t pos_b = kp[2u * lane + 1u];
            const uint8_t mbyte = kmask[buf][lane >> 1];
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
        __syncthreads(); // (D) V, ps, corr_smem, l_smem ready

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

// Test hook: precomputed union bases vs qw4a_kv_addr for every (block, entry, o, kvh). Grid n_blks x 256.
__launch_bounds__(256)
__global__ void qw4_qsa_union_base_check(const int32_t* union_groups, const uint64_t* union_base,
                                         const uint32_t* union_count, const int32_t* page_table, uint32_t u_stride,
                                         uint32_t page_tokens, uint32_t hk, uint32_t head_dim, uint32_t max_pos,
                                         uint32_t* mismatches) {
    const uint32_t  blk  = blockIdx.x;
    const uint32_t  cnt  = union_count[blk];
    const int32_t*  ug   = union_groups + uint64_t(blk) * u_stride;
    const uint64_t* ub   = union_base + uint64_t(blk) * u_stride;
    const uint32_t  per  = QW4_QSA_RATIO * hk;
    uint32_t        bad  = 0u;
    for (uint32_t idx = threadIdx.x; idx < cnt * per; idx += blockDim.x) {
        const uint32_t i   = idx / per;
        const uint32_t r   = idx - i * per;
        const uint32_t o   = r / hk;
        const uint32_t kvh = r - o * hk;
        const uint32_t pos = uint32_t(ug[i]) * QW4_QSA_RATIO + o;
        if (pos > max_pos) {
            continue;
        }
        const uint64_t got = ub[i] + (uint64_t(o) * uint64_t(hk) + uint64_t(kvh)) * uint64_t(head_dim);
        const uint64_t ref = qw4a_kv_addr(page_table, pos, page_tokens, hk, kvh, head_dim);
        bad += (got != ref) ? 1u : 0u;
    }
    if (bad != 0u) {
        atomicAdd(mismatches, bad);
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
        *st = Status::Err(ErrorCode::CudaError, std::string(name) + ": " + cudaGetErrorString(e));
        return;
    }
    const uint32_t lb = fa.localSizeBytes > 0xFFFFFFFFull ? 0xFFFFFFFFu : static_cast<uint32_t>(fa.localSizeBytes);
    *mx               = lb > *mx ? lb : *mx;
    ++*n;
}

} // namespace

Status launch_qsa_attn_prefill(void* stream, const Qw4AttnParams& p, const uint16_t* q, const uint16_t* gate,
                               const uint16_t* k_pool, const uint16_t* v_pool, const int32_t* page_table,
                               const int32_t* sel, const uint32_t* sel_count, uint16_t* out,
                               uint32_t union_br, uint32_t union_stride, int32_t* union_groups,
                               uint8_t* union_mask, uint32_t* union_count, uint64_t* union_base,
                               uint32_t union_pipe) {
    namespace q4 = ::stator::qwen4::detail;
    q4::Qw4AttnPrefillTile tl{};
    tl.group     = p.heads / p.hk;
    tl.hg        = tl.group < kAttnVecs ? tl.group : kAttnVecs;
    tl.n_hchunks = q4::qw4_ceil_div(tl.group, tl.hg);
    tl.br        = p.sparse != 0u ? 1u : (kAttnVecs / tl.hg);
    const bool tc_geom = (p.head_dim >= 16u) && ((p.head_dim % 16u) == 0u) && (p.head_dim <= QW4_ATTN_MAX_HEAD_DIM);
    const bool use_dense_tc  = (p.sparse == 0u) && tc_geom && qsa_tc_enabled();
    const bool use_sparse_tc = (p.sparse != 0u) && tc_geom && qsa_sparse_tc_enabled();
    // sel_stride <= 512 bounds the union to 2 x 513 entries (hash capacity 2048, u_stride >= 2 (sel_stride + 1)).
    const bool use_union     = use_sparse_tc && union_br == 2u && union_groups != nullptr &&
                               union_mask != nullptr && union_count != nullptr && p.sel_stride <= 512u &&
                               union_stride >= 2u * (p.sel_stride + 1u) && tl.group == 8u && tl.n_hchunks == 1u;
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
    } else if (use_union && union_pipe != 0u) {
        cudaStream_t   cs   = static_cast<cudaStream_t>(stream);
        const uint32_t nblk = q4::qw4_ceil_div(p.rows, 2u);
        const dim3     grid(nblk, p.hk);
        tl.br = 2u;
        // Precomputed bases need each 4-token group inside one page.
        uint64_t* ub = ((p.page_tokens % QW4_QSA_RATIO) == 0u) ? union_base : nullptr;
        q4::Qw4QsaUnionParams up{};
        up.rows        = p.rows;
        up.pos0        = p.pos0;
        up.sel_stride  = p.sel_stride;
        up.u_stride    = union_stride;
        up.page_tokens = p.page_tokens;
        up.hk          = p.hk;
        up.head_dim    = p.head_dim;
        q4::qw4_qsa_build_union_sorted<2u><<<dim3(nblk), dim3(256), 0, cs>>>(
            sel, sel_count, page_table, up, union_groups, union_mask, union_count, ub);
        const cudaError_t be = cudaGetLastError();
        if (be != cudaSuccess) {
            return Status::Err(ErrorCode::CudaError,
                               std::string("qw4_qsa_build_union_sorted<2>: ") + cudaGetErrorString(be));
        }
        if (use_async) {
            kernel_name = "qw4_qsa_attn_prefill_sparse_union_br2_pipe<async>: ";
            q4::qw4_qsa_attn_prefill_sparse_union_br2_pipe<true><<<grid, dim3(256), 0, cs>>>(
                q, gate, k_pool, v_pool, page_table, union_groups, union_mask, union_count, ub, union_stride, out,
                p, tl);
        } else {
            kernel_name = "qw4_qsa_attn_prefill_sparse_union_br2_pipe<sync>: ";
            q4::qw4_qsa_attn_prefill_sparse_union_br2_pipe<false><<<grid, dim3(256), 0, cs>>>(
                q, gate, k_pool, v_pool, page_table, union_groups, union_mask, union_count, ub, union_stride, out,
                p, tl);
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
            return Status::Err(ErrorCode::CudaError, std::string("qw4_qsa_build_union<2>: ") + cudaGetErrorString(be));
        }
        if (use_async) {
            kernel_name = "qw4_qsa_attn_prefill_sparse_union_br2<async>: ";
            q4::qw4_qsa_attn_prefill_sparse_union_br2<true><<<grid, dim3(256), 0, cs>>>(
                q, gate, k_pool, v_pool, page_table, union_groups, union_mask, union_count, union_stride, out, p, tl);
        } else {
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
        return Status::Err(ErrorCode::CudaError, std::string(kernel_name) + cudaGetErrorString(e));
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

Status qsa_prefill_v17_local_bytes_for_test(uint32_t* max_local, uint32_t* n_kernels) {
    namespace q4 = ::stator::qwen4::detail;
    uint32_t mx = 0u, n = 0u;
    Status   st = Status::Ok();
    probe_local_qsa(q4::qw4_qsa_build_union_sorted<2u>, "qw4_qsa_build_union_sorted<2>", &mx, &n, &st);
    probe_local_qsa(q4::qw4_qsa_attn_prefill_sparse_union_br2_pipe<false>,
                    "qw4_qsa_attn_prefill_sparse_union_br2_pipe<false>", &mx, &n, &st);
    probe_local_qsa(q4::qw4_qsa_attn_prefill_sparse_union_br2_pipe<true>,
                    "qw4_qsa_attn_prefill_sparse_union_br2_pipe<true>", &mx, &n, &st);
    if (max_local != nullptr) {
        *max_local = mx;
    }
    if (n_kernels != nullptr) {
        *n_kernels = n;
    }
    return st;
}

Status qsa_prefill_v17_occupancy_for_test(int* min_blocks_per_sm) {
    namespace q4 = ::stator::qwen4::detail;
    int               b0 = 0;
    int               b1 = 0;
    const cudaError_t e0 = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &b0, q4::qw4_qsa_attn_prefill_sparse_union_br2_pipe<false>, 256, 0);
    const cudaError_t e1 = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &b1, q4::qw4_qsa_attn_prefill_sparse_union_br2_pipe<true>, 256, 0);
    if (e0 != cudaSuccess || e1 != cudaSuccess) {
        (void)cudaGetLastError();
        return Status::Err(ErrorCode::CudaError, std::string("qw4_qsa_attn_prefill_sparse_union_br2_pipe occupancy: ") +
                                                     cudaGetErrorString(e0 != cudaSuccess ? e0 : e1));
    }
    if (min_blocks_per_sm != nullptr) {
        *min_blocks_per_sm = b0 < b1 ? b0 : b1;
    }
    return Status::Ok();
}

Status qsa_union_base_check_for_test(void* stream, const int32_t* union_groups, const uint64_t* union_base,
                                     const uint32_t* union_count, const int32_t* page_table, uint32_t n_blks,
                                     uint32_t u_stride, uint32_t page_tokens, uint32_t hk, uint32_t head_dim,
                                     uint32_t max_pos, uint32_t* d_mismatches) {
    namespace q4 = ::stator::qwen4::detail;
    if (n_blks == 0u) {
        return Status::Ok();
    }
    q4::qw4_qsa_union_base_check<<<dim3(n_blks), dim3(256), 0, static_cast<cudaStream_t>(stream)>>>(
        union_groups, union_base, union_count, page_table, u_stride, page_tokens, hk, head_dim, max_pos, d_mismatches);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        return Status::Err(ErrorCode::CudaError, std::string("qw4_qsa_union_base_check: ") + cudaGetErrorString(e));
    }
    return Status::Ok();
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
        return Status::Err(ErrorCode::CudaError, std::string("qw4_qsa_score_tc: ") + cudaGetErrorString(e));
    }
    return Status::Ok();
}

} // namespace stator::qwen4::prefill::detail
