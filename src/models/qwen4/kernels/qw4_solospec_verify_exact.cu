// src/models/qwen4/kernels/qw4_solospec_verify_exact.cu — Qwen4 SoloSpec TreePlan32 (R <= 32) IEEE-strict
// verification kernels (sm_121a; `--ftz=false --prec-div=true --prec-sqrt=true`, never fast math).
//
// Bit-exactness guarantee: every per-row operation mirrors `qw4_attn_decode` / `qw4_gdn_recurrent` / `qw4_gdn_conv`
// / `qw4_tree_spec_exact.cu` verbatim (same FMA chains, same warp butterflies, same rounding points), generalized to
// 32-bit `TreePlan32::anc_mask` and 4 transient GDN scratch slots (8 MiB shared across all 30 GDN layers).
//
// Kernels (all `qw4_*`):
//   qw4_solospec_tree32_attn_exact<8|16>
//   qw4_solospec_tree32_gdn_conv_exact
//   qw4_solospec_tree32_gdn_conv_commit_exact
//   qw4_solospec_tree32_gdn_recurrent_exact<8|4>
//   qw4_solospec_tree32_gdn_commit_exact<8|4>
//   qw4_solospec_tree32_kv_compact_exact
//   qw4_solospec_tree32_verdict_exact
//   qw4_solospec_qsa_key_copy_exact

#include "qw4_common.cuh"
#include "qw4_solospec_kernels.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string>

namespace stator::qwen4::detail {

inline constexpr float    kQw4sExactLog2e   = 1.4426950408889634f;
inline constexpr float    kQw4sL2Eps        = 1e-6f;
inline constexpr float    kQw4sQScale       = 0.08838834764831845f; // 128^-0.5
inline constexpr uint32_t kQw4sTagHedge     = 0x53534847u;          // 'SSHG' (matches build_solospec_marginal_tree)
inline constexpr uint32_t kQw4sPlanWords    = uint32_t(sizeof(TreePlan32) / 4u);
inline constexpr uint32_t kQw4sSlotOut      = 7u;                   // shared slot-table index of state_out (pong)
inline constexpr uint32_t kQw4sVerdictThrds = 1024u;

static_assert(sizeof(TreePlan32) % 4u == 0u && kQw4sPlanWords <= 256u, "TreePlan32 loads in one 256-thread pass");

struct Qw4sConvCommitParams {
    uint32_t channels;
    uint32_t rows;
    uint32_t src_row_bytes;
    uint32_t src_off_bytes;
};

struct Qw4sKvCompactParams {
    uint32_t rows;
    uint32_t kv_len;
    uint32_t hk;
    uint32_t head_dim;
    uint32_t page_tokens;
};

struct Qw4sVerdictParams {
    uint32_t rows;
    uint32_t vocab;
    uint32_t logit_stride;
    float    inv_temp;
    uint32_t seed_lo;
    uint32_t seed_hi;
    uint32_t pos0;
    uint32_t greedy;
    uint32_t has_argmax;
};

// ---------------------------------------------------------------------------------------------------------------
// Plan & addressing helpers
// ---------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ void qw4s_load_plan(const TreePlan32* src, TreePlan32* dst, uint32_t tid) {
    if (tid < kQw4sPlanWords) {
        reinterpret_cast<uint32_t*>(dst)[tid] = reinterpret_cast<const uint32_t*>(src)[tid];
    }
}

__device__ __forceinline__ uint32_t qw4s_rows(const TreePlan32& p, uint32_t cap) {
    const int32_t  n = p.num_nodes;
    const uint32_t r = n < 1 ? 1u : (n > int32_t(kSoloSpecMaxTreeNodes) ? kSoloSpecMaxTreeNodes : uint32_t(n));
    return r < cap ? r : cap;
}

// Index of the n-th (0-based) set bit of a 32-bit mask (0 when absent).
__device__ __forceinline__ uint32_t qw4s_nth_bit(uint32_t mask, uint32_t n) {
    uint32_t seen = 0u;
    uint32_t res  = 0u;
#pragma unroll
    for (uint32_t i = 0u; i < kSoloSpecMaxTreeNodes; ++i) {
        if (((mask >> i) & 1u) != 0u) {
            if (seen == n) res = i;
            ++seen;
        }
    }
    return res;
}

__device__ __forceinline__ uint64_t qw4s_exact_kv_addr(const int32_t* page_table, uint32_t pos, uint32_t page_tokens,
                                                       uint32_t hk, uint32_t kvh, uint32_t head_dim) {
    const uint64_t page = uint64_t(uint32_t(page_table[pos / page_tokens]));
    const uint64_t slot = uint64_t(pos % page_tokens);
    return ((page * uint64_t(page_tokens) + slot) * uint64_t(hk) + uint64_t(kvh)) * uint64_t(head_dim);
}

__device__ __forceinline__ uint32_t qw4s_phys(uint32_t pos, uint32_t kv_len, const uint32_t* path) {
    return pos < kv_len ? pos : kv_len + path[pos - kv_len];
}

// ===============================================================================================================
// 1. FullAttn Tree32 Verify (0-bit identical to R = 1 decode along every root-to-node path)
// ===============================================================================================================
struct Qw4sVisible {
    uint32_t       nvis;
    uint32_t       nsel4;
    uint32_t       tail0;
    const int32_t* selrow;
};

__device__ __forceinline__ Qw4sVisible qw4s_visible(const Qw4AttnParams& p, const int32_t* sel,
                                                    const uint32_t* sel_count, uint32_t r, uint32_t t) {
    Qw4sVisible v;
    if (p.sparse != 0u) {
        const uint32_t cg   = (t + 1u) / QW4_QSA_RATIO;
        const uint32_t nsel = sel_count[r];
        v.selrow            = sel + uint64_t(r) * p.sel_stride;
        v.nsel4             = nsel * QW4_QSA_RATIO;
        v.tail0             = cg * QW4_QSA_RATIO;
        v.nvis              = v.nsel4 + (t + 1u - v.tail0);
    } else {
        v.selrow = nullptr;
        v.nsel4  = 0u;
        v.tail0  = 0u;
        v.nvis   = t + 1u;
    }
    return v;
}

__device__ __forceinline__ uint32_t qw4s_visible_pos(const Qw4sVisible& v, uint32_t i) {
    if (i < v.nsel4) {
        return uint32_t(v.selrow[i / QW4_QSA_RATIO]) * QW4_QSA_RATIO + (i % QW4_QSA_RATIO);
    }
    return v.tail0 + (i - v.nsel4);
}

template <uint32_t kStreams>
__launch_bounds__(kStreams * 32u, kStreams == 8u ? 2 : 1)
__global__ void qw4_solospec_tree32_attn_exact(const TreePlan32* plan, const uint16_t* q, const uint16_t* gate,
                                               const uint16_t* k_pool, const uint16_t* v_pool,
                                               const int32_t* page_table, const int32_t* sel,
                                               const uint32_t* sel_count, uint16_t* out, Qw4AttnParams p) {
    static_assert(kStreams == 8u || kStreams == 16u, "kStreams must be 8 or 16");
    __shared__ TreePlan32 tg_plan;
    __shared__ uint32_t   tg_path[kSoloSpecMaxTreeNodes];
    __shared__ float      tg_m[kStreams];
    __shared__ float      tg_l[kStreams];
    __shared__ float      tg_o[kStreams][QW4_ATTN_MAX_HEAD_DIM];

    const uint32_t tid  = threadIdx.x;
    const uint32_t sg   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t h    = blockIdx.x;
    const uint32_t r    = blockIdx.y;
    qw4s_load_plan(plan, &tg_plan, tid);
    __syncthreads();
    if (r >= qw4s_rows(tg_plan, p.rows)) return;
    if (tid < kSoloSpecMaxTreeNodes) {
        tg_path[tid] = qw4s_nth_bit(tg_plan.anc_mask[r], tid);
    }
    __syncthreads();

    const uint32_t    kv_len = p.pos0;
    const uint32_t    t      = kv_len + uint32_t(tg_plan.depth[r]);
    const uint32_t    kvh    = h / qw4_maxu(p.heads / p.hk, 1u);
    const uint16_t*   qr     = q + uint64_t(r) * p.q_row_stride + uint64_t(h) * p.q_head_stride;
    const float       sl2    = __fmul_rn(p.scale, kQw4sExactLog2e);
    const Qw4sVisible vis    = qw4s_visible(p, sel, sel_count, r, t);
    float qf[8];
    float o[8];
    float m = -qw4_inf();
    float l = 0.0f;

    if constexpr (kStreams == 8u) {
        const uint32_t per = p.head_dim / 32u;
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            qf[i] = (i < per) ? qw4_bf2f(qr[lane + 32u * i]) : 0.0f;
            o[i]  = 0.0f;
        }

        for (uint32_t i = sg; i < vis.nvis; i += 8u) {
            const uint32_t pos = qw4s_phys(qw4s_visible_pos(vis, i), kv_len, tg_path);
            const uint64_t a   = qw4s_exact_kv_addr(page_table, pos, p.page_tokens, p.hk, kvh, p.head_dim);
            float          acc = 0.0f;
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                if (e < per) {
                    acc = fmaf(qf[e], qw4_bf2f(k_pool[a + lane + 32u * e]), acc);
                }
            }
            const float s2   = __fmul_rn(qw4_warp_sum(acc), sl2);
            const float mn   = fmaxf(m, s2);
            const float corr = exp2f(__fsub_rn(m, mn));
            const float pe   = exp2f(__fsub_rn(s2, mn));
            l                = fmaf(l, corr, pe);
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                if (e < per) {
                    o[e] = fmaf(pe, qw4_bf2f(v_pool[a + lane + 32u * e]), __fmul_rn(o[e], corr));
                }
            }
            m = mn;
        }

        if (lane == 0u) {
            tg_m[sg] = m;
            tg_l[sg] = l;
        }
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            if (e < per) tg_o[sg][lane + 32u * e] = o[e];
        }
        __syncthreads();

        const uint16_t* gr = gate + uint64_t(r) * p.g_row_stride + uint64_t(h) * p.g_head_stride;
        uint16_t*       oo = out + uint64_t(r) * p.o_row_stride + uint64_t(h) * p.o_head_stride;
        for (uint32_t d = tid; d < p.head_dim; d += 256u) {
            float M = tg_m[0];
#pragma unroll
            for (uint32_t s = 1u; s < 8u; ++s) M = fmaxf(M, tg_m[s]);
            float L = 0.0f;
            float O = 0.0f;
#pragma unroll
            for (uint32_t s = 0u; s < 8u; ++s) {
                const float f = (tg_m[s] == -qw4_inf()) ? 0.0f : exp2f(__fsub_rn(tg_m[s], M));
                L             = fmaf(tg_l[s], f, L);
                O             = fmaf(tg_o[s][d], f, O);
            }
            const float attn_v = (L > 0.0f) ? (O / L) : 0.0f;
            const float gv     = qw4_sigmoid(qw4_bf2f(gr[d]));
            oo[d]              = qw4_f2bf(__fmul_rn(qw4_rA(attn_v), qw4_rA(gv)));
        }
    } else {
        // ---- == qw4_attn_decode_ctrl_vec256 / _v2 (16 warps / streams, head_dim 256, dims lane * 8 + e) ----
        qw4_unpack8(__ldg(reinterpret_cast<const uint4*>(qr + lane * 8u)), qf);
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            o[e] = 0.0f;
        }
        for (uint32_t i = sg; i < vis.nvis; i += 16u) {
            const uint32_t pos = qw4s_phys(qw4s_visible_pos(vis, i), kv_len, tg_path);
            const uint64_t a   = qw4s_exact_kv_addr(page_table, pos, p.page_tokens, p.hk, kvh, 256u);
            const uint4    kv  = __ldg(reinterpret_cast<const uint4*>(k_pool + a + lane * 8u));
            const uint4    vv  = __ldg(reinterpret_cast<const uint4*>(v_pool + a + lane * 8u));
            float          kf[8];
            float          vf[8];
            qw4_unpack8(kv, kf);
            qw4_unpack8(vv, vf);
            float acc = 0.0f;
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                acc = fmaf(qf[e], kf[e], acc);
            }
            const float s2   = __fmul_rn(qw4_warp_sum(acc), sl2);
            const float mn   = fmaxf(m, s2);
            const float corr = exp2f(__fsub_rn(m, mn));
            const float pe   = exp2f(__fsub_rn(s2, mn));
            l                = fmaf(l, corr, pe);
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                o[e] = fmaf(pe, vf[e], __fmul_rn(o[e], corr));
            }
            m = mn;
        }
        if (lane == 0u) {
            tg_m[sg] = m;
            tg_l[sg] = l;
        }
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            tg_o[sg][lane * 8u + e] = o[e];
        }
        __syncthreads();

        if (tid < 256u) {
            const uint32_t d = tid;
            float          M = tg_m[0];
#pragma unroll
            for (uint32_t s = 1u; s < 16u; ++s) M = fmaxf(M, tg_m[s]);
            float L = 0.0f;
            float O = 0.0f;
#pragma unroll
            for (uint32_t s = 0u; s < 16u; ++s) {
                const float f = (tg_m[s] == -qw4_inf()) ? 0.0f : exp2f(__fsub_rn(tg_m[s], M));
                L             = fmaf(tg_l[s], f, L);
                O             = fmaf(tg_o[s][d], f, O);
            }
            const float ov = qw4_rA((L > 0.0f) ? (O / L) : 0.0f);
            const float gv = qw4_rA(
                qw4_sigmoid(qw4_bf2f(gate[uint64_t(r) * p.g_row_stride + uint64_t(h) * p.g_head_stride + d])));
            out[uint64_t(r) * p.o_row_stride + uint64_t(h) * p.o_head_stride + d] = qw4_f2bf(__fmul_rn(ov, gv));
        }
    }
}

// ===============================================================================================================
// 2. GDN Tree32 Path-Aware Causal Conv & Commit (exact)
// ===============================================================================================================
__launch_bounds__(256)
__global__ void qw4_solospec_tree32_gdn_conv_exact(const TreePlan32* plan, const uint16_t* mixed,
                                                   const uint16_t* state_in, const uint16_t* w, uint16_t* y,
                                                   uint8_t* tape, Qw4GdnConvParams p) {
    __shared__ TreePlan32 tg_plan;
    __shared__ uint32_t   tg_path[kSoloSpecMaxTreeNodes];
    const uint32_t        tid = threadIdx.x;
    const uint32_t        r   = blockIdx.y;
    qw4s_load_plan(plan, &tg_plan, tid);
    __syncthreads();
    if (r >= qw4s_rows(tg_plan, p.rows)) return;
    if (tid < kSoloSpecMaxTreeNodes) {
        tg_path[tid] = qw4s_nth_bit(tg_plan.anc_mask[r], tid);
    }
    __syncthreads();

    const uint32_t ch = blockIdx.x * blockDim.x + tid;
    const uint32_t C  = p.channels;
    if (ch >= C) return;

    const int32_t d   = int32_t(tg_plan.depth[r]);
    float         acc = 0.0f;
#pragma unroll
    for (uint32_t j = 0u; j < QW4_GDN_CONV_K; ++j) {
        const int32_t src = d - 3 + int32_t(j);
        const float   v   = (src >= 0) ? qw4_bf2f(mixed[uint64_t(tg_path[src]) * p.x_stride + ch])
                                       : qw4_bf2f(state_in[uint64_t(3 + src) * C + ch]);
        acc               = fmaf(qw4_bf2f(w[uint64_t(ch) * 4u + j]), v, acc);
    }
    y[uint64_t(r) * p.y_stride + ch] = qw4_f2bf(qw4_silu(qw4_rA(acc)));
    if (p.write_tape != 0u) {
        uint16_t* t = reinterpret_cast<uint16_t*>(tape + uint64_t(r) * p.tape_row_bytes + p.tape_mixed_off);
        t[ch]       = mixed[uint64_t(r) * p.x_stride + ch];
    }
}

__launch_bounds__(256)
__global__ void qw4_solospec_tree32_gdn_conv_commit_exact(const TreePlan32* plan, const TreeVerdict32* verdict,
                                                          const uint16_t* old_state, const uint8_t* rows,
                                                          uint16_t* new_state, Qw4sConvCommitParams p) {
    __shared__ TreePlan32 tg_plan;
    __shared__ uint32_t   tg_path[kSoloSpecMaxTreeNodes];
    const uint32_t        tid = threadIdx.x;
    qw4s_load_plan(plan, &tg_plan, tid);
    __syncthreads();
    const uint32_t R   = qw4s_rows(tg_plan, p.rows);
    const int32_t  win = verdict->win_end_node;
    if (win < 0 || uint32_t(win) >= R) return;
    if (tid < kSoloSpecMaxTreeNodes) {
        tg_path[tid] = qw4s_nth_bit(tg_plan.anc_mask[win], tid);
    }
    __syncthreads();

    const uint32_t ch = blockIdx.x * blockDim.x + tid;
    const uint32_t i  = blockIdx.y;
    if (ch >= p.channels || i >= QW4_GDN_CONV_K - 1u) return;

    const uint32_t a   = uint32_t(tg_plan.depth[win]) + 1u;
    const uint32_t idx = a + i;
    uint16_t       v;
    if (idx < QW4_GDN_CONV_K - 1u) {
        v = old_state[uint64_t(idx) * p.channels + ch];
    } else {
        const uint32_t  node = tg_path[idx - (QW4_GDN_CONV_K - 1u)];
        const uint16_t* src  = reinterpret_cast<const uint16_t*>(rows + uint64_t(node) * p.src_row_bytes + p.src_off_bytes);
        v                    = src[ch];
    }
    new_state[uint64_t(i) * p.channels + ch] = v;
}

// ===============================================================================================================
// 3. GDN Tree32 4-Slot DFS Recurrent & Winning-Chain Commit (exact, 0-bit == qw4_gdn_recurrent)
// ===============================================================================================================
__device__ __forceinline__ uint32_t qw4s_tape_v_off(uint32_t hk) { return hk * QW4_GDN_DK * 2u; }
__device__ __forceinline__ uint32_t qw4s_tape_g_off(uint32_t hk, uint32_t hv) {
    return qw4s_tape_v_off(hk) + hv * QW4_GDN_DV * 2u;
}
__device__ __forceinline__ uint32_t qw4s_tape_b_off(uint32_t hk, uint32_t hv) {
    return qw4s_tape_g_off(hk, hv) + hv * 4u;
}

__device__ __forceinline__ void qw4s_load_bf16_pair(const uint16_t* ptr, uint16_t& b0, uint16_t& b1) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 3u) == 0u) {
        const uint32_t vp = *reinterpret_cast<const uint32_t*>(ptr);
        b0                = uint16_t(vp & 0xFFFFu);
        b1                = uint16_t(vp >> 16);
    } else {
        b0 = ptr[0];
        b1 = ptr[1];
    }
}

__device__ __forceinline__ void qw4s_store_bf16_pair(uint16_t* ptr, uint16_t b0, uint16_t b1) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 3u) == 0u) {
        *reinterpret_cast<uint32_t*>(ptr) = uint32_t(b0) | (uint32_t(b1) << 16);
    } else {
        ptr[0] = b0;
        ptr[1] = b1;
    }
}

__device__ __forceinline__ void qw4s_gdn_load_kq_fused8(float kraw, float qraw, float* khat, float* qhat, float* red,
                                                        uint32_t tid, uint32_t sgi, uint32_t lane) {
    if (sgi < 4u) {
        const float sk = qw4_warp_sum(__fmul_rn(kraw, kraw));
        const float sq = qw4_warp_sum(__fmul_rn(qraw, qraw));
        if (lane == 0u) {
            red[sgi]      = sk;
            red[4u + sgi] = sq;
        }
    }
    __syncthreads();
    if (tid < QW4_GDN_DK) {
        const float ssk = __fadd_rn(__fadd_rn(__fadd_rn(red[0], red[1]), red[2]), red[3]);
        const float ssq = __fadd_rn(__fadd_rn(__fadd_rn(red[4], red[5]), red[6]), red[7]);
        khat[tid]       = __fmul_rn(kraw, rsqrtf(__fadd_rn(ssk, kQw4sL2Eps)));
        qhat[tid]       = __fmul_rn(__fmul_rn(qraw, rsqrtf(__fadd_rn(ssq, kQw4sL2Eps))), kQw4sQScale);
    }
}

__device__ __forceinline__ void qw4s_gdn_load_k8(float kraw, float* khat, float* red, uint32_t tid, uint32_t sgi,
                                                 uint32_t lane) {
    if (sgi < 4u) {
        const float sk = qw4_warp_sum(__fmul_rn(kraw, kraw));
        if (lane == 0u) red[sgi] = sk;
    }
    __syncthreads();
    if (tid < QW4_GDN_DK) {
        const float ssk = __fadd_rn(__fadd_rn(__fadd_rn(red[0], red[1]), red[2]), red[3]);
        khat[tid]       = __fmul_rn(kraw, rsqrtf(__fadd_rn(ssk, kQw4sL2Eps)));
    }
}

__device__ __forceinline__ void qw4s_gdn_update2_w8(float* S0, float* S1, const float* khat, uint32_t kb, float v0_val,
                                                    float v1_val, float beta, float decay, float (*part)[64],
                                                    uint32_t sgi, uint32_t lane) {
    float acc0 = 0.0f;
    float acc1 = 0.0f;
#pragma unroll
    for (uint32_t i = 0u; i < 16u; ++i) {
        const float kh = khat[kb + i];
        S0[i]          = __fmul_rn(S0[i], decay);
        S1[i]          = __fmul_rn(S1[i], decay);
        acc0           = fmaf(S0[i], kh, acc0);
        acc1           = fmaf(S1[i], kh, acc1);
    }
    part[sgi][lane]       = acc0;
    part[sgi][32u + lane] = acc1;
    __syncthreads();
    const float p01_0 = __fadd_rn(part[0][lane], part[1][lane]);
    const float p23_0 = __fadd_rn(part[2][lane], part[3][lane]);
    const float p45_0 = __fadd_rn(part[4][lane], part[5][lane]);
    const float p67_0 = __fadd_rn(part[6][lane], part[7][lane]);
    const float kv0   = __fadd_rn(__fadd_rn(p01_0, p23_0), __fadd_rn(p45_0, p67_0));
    const float p01_1 = __fadd_rn(part[0][32u + lane], part[1][32u + lane]);
    const float p23_1 = __fadd_rn(part[2][32u + lane], part[3][32u + lane]);
    const float p45_1 = __fadd_rn(part[4][32u + lane], part[5][32u + lane]);
    const float p67_1 = __fadd_rn(part[6][32u + lane], part[7][32u + lane]);
    const float kv1   = __fadd_rn(__fadd_rn(p01_1, p23_1), __fadd_rn(p45_1, p67_1));
    __syncthreads();
    const float delta0 = __fmul_rn(__fsub_rn(v0_val, kv0), beta);
    const float delta1 = __fmul_rn(__fsub_rn(v1_val, kv1), beta);
#pragma unroll
    for (uint32_t i = 0u; i < 16u; ++i) {
        const float kh = khat[kb + i];
        S0[i]          = fmaf(kh, delta0, S0[i]);
        S1[i]          = fmaf(kh, delta1, S1[i]);
    }
}

__device__ __forceinline__ void qw4s_gdn_update_rg4(float* S, const float* khat, uint32_t kb, float v_val, float beta,
                                                    float decay, float (*part)[64], uint32_t tid) {
    float acc = 0.0f;
#pragma unroll
    for (uint32_t i = 0u; i < 32u; ++i) {
        const float kh = khat[kb + i];
        S[i]           = __fmul_rn(S[i], decay);
        acc            = fmaf(S[i], kh, acc);
    }
    part[tid >> 6][tid & 63u] = acc;
    __syncthreads();
    const uint32_t c  = tid & 63u;
    const float    kv = __fadd_rn(__fadd_rn(__fadd_rn(part[0][c], part[1][c]), part[2][c]), part[3][c]);
    __syncthreads();
    const float delta = __fmul_rn(__fsub_rn(v_val, kv), beta);
#pragma unroll
    for (uint32_t i = 0u; i < 32u; ++i) {
        S[i] = fmaf(khat[kb + i], delta, S[i]);
    }
}

template <uint32_t kWarps>
__device__ __forceinline__ void qw4s_gdn_load_state(const float* st, uint64_t sbase, uint32_t kb, uint32_t v,
                                                    float* S) {
    if constexpr (kWarps == 8u) {
        if ((reinterpret_cast<uintptr_t>(st) & 7u) == 0u) {
#pragma unroll
            for (uint32_t i = 0u; i < 16u; ++i) {
                const float2 sv = __ldcs(reinterpret_cast<const float2*>(st + sbase + uint64_t(kb + i) * QW4_GDN_DV + v));
                S[i]            = sv.x;
                S[16u + i]      = sv.y;
            }
        } else {
#pragma unroll
            for (uint32_t i = 0u; i < 16u; ++i) {
                const uint64_t off = sbase + uint64_t(kb + i) * QW4_GDN_DV + v;
                S[i]               = __ldcs(&st[off]);
                S[16u + i]         = __ldcs(&st[off + 1u]);
            }
        }
    } else {
#pragma unroll
        for (uint32_t i = 0u; i < 32u; ++i) {
            S[i] = __ldcs(&st[sbase + uint64_t(kb + i) * QW4_GDN_DV + v]);
        }
    }
}

template <uint32_t kWarps>
__device__ __forceinline__ void qw4s_gdn_store_state(float* st, uint64_t sbase, uint32_t kb, uint32_t v,
                                                     const float* S) {
    if constexpr (kWarps == 8u) {
        if ((reinterpret_cast<uintptr_t>(st) & 7u) == 0u) {
#pragma unroll
            for (uint32_t i = 0u; i < 16u; ++i) {
                __stcs(reinterpret_cast<float2*>(st + sbase + uint64_t(kb + i) * QW4_GDN_DV + v),
                       make_float2(S[i], S[16u + i]));
            }
        } else {
#pragma unroll
            for (uint32_t i = 0u; i < 16u; ++i) {
                const uint64_t off = sbase + uint64_t(kb + i) * QW4_GDN_DV + v;
                __stcs(&st[off], S[i]);
                __stcs(&st[off + 1u], S[16u + i]);
            }
        }
    } else {
#pragma unroll
        for (uint32_t i = 0u; i < 32u; ++i) {
            __stcs(&st[sbase + uint64_t(kb + i) * QW4_GDN_DV + v], S[i]);
        }
    }
}

template <uint32_t kWarps>
__launch_bounds__(256, 2)
__global__ void qw4_solospec_tree32_gdn_recurrent_exact(const TreePlan32* plan, const uint16_t* qkv, const float* beta,
                                                        const float* g, const float* state_base, float* state_out,
                                                        float* scr0, float* scr1, float* scr2, float* scr3,
                                                        uint16_t* out, uint8_t* tape, Qw4GdnParams p) {
    static_assert(kWarps == 4u || kWarps == 8u, "kWarps must be 4 or 8");
    __shared__ TreePlan32 tg_plan;
    __shared__ float*     tg_slot[kQw4sSlotOut + 1u];
    __shared__ float      tg_k[QW4_GDN_DK];
    __shared__ float      tg_q[QW4_GDN_DK];
    __shared__ float      tg_red[8];
    __shared__ float      tg_part[kWarps][64];

    const uint32_t tid   = threadIdx.x;
    const uint32_t sgi   = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t slice = blockIdx.x;
    const uint32_t j     = blockIdx.y;
    const uint32_t grp   = qw4_maxu(p.hv / p.hk, 1u);
    const uint32_t hk    = j / grp;
    const uint32_t vcol  = slice * 64u + (kWarps == 8u ? lane * 2u : (tid & 63u));
    const uint32_t kb    = (kWarps == 8u) ? sgi * 16u : (tid >> 6) * 32u;
    const uint64_t sbase = uint64_t(j) * QW4_GDN_DK * QW4_GDN_DV;

    qw4s_load_plan(plan, &tg_plan, tid);
    if (tid == 0u) {
        tg_slot[0]                   = nullptr;
        tg_slot[kTree32SlotRegs]     = nullptr;
        tg_slot[kTree32SlotBase]     = const_cast<float*>(state_base);
        tg_slot[kTree32SlotScratch0] = scr0;
        tg_slot[kTree32SlotScratch1] = scr1;
        tg_slot[kTree32SlotScratch2] = scr2;
        tg_slot[kTree32SlotScratch3] = scr3;
        tg_slot[kQw4sSlotOut]        = state_out;
    }
    __syncthreads();
    const uint32_t R = qw4s_rows(tg_plan, p.rows);

    float S[32];
#pragma unroll
    for (uint32_t i = 0u; i < 32u; ++i) S[i] = 0.0f;

    for (uint32_t s = 0u; s < R; ++s) {
        const uint32_t node = qw4_minu(uint32_t(tg_plan.gdn_order[s]), R - 1u);
        const uint32_t ld   = tg_plan.gdn_load[node];
        if (ld >= kTree32SlotBase && ld <= kTree32SlotScratch3) {
            const float* src = tg_slot[ld];
            if (src != nullptr) qw4s_gdn_load_state<kWarps>(src, sbase, kb, vcol, S);
        }

        const uint16_t* row   = qkv + uint64_t(node) * p.qkv_stride;
        const uint16_t* vrow  = row + 2u * p.hk * QW4_GDN_DK + j * QW4_GDN_DV;
        const uint16_t  kbits = tid < QW4_GDN_DK ? row[p.hk * QW4_GDN_DK + hk * QW4_GDN_DK + tid] : uint16_t(0u);
        const uint16_t  qbits = tid < QW4_GDN_DK ? row[hk * QW4_GDN_DK + tid] : uint16_t(0u);
        qw4s_gdn_load_kq_fused8(qw4_bf2f(kbits), qw4_bf2f(qbits), tg_k, tg_q, tg_red, tid, sgi, lane);
        __syncthreads();

        const float bt   = beta[uint64_t(node) * p.hv + j];
        const float gt   = g[uint64_t(node) * p.hv + j];
        uint8_t*    trow = (p.write_tape != 0u) ? (tape + uint64_t(node) * p.tape_row_bytes) : nullptr;
        if constexpr (kWarps == 8u) {
            uint16_t vbits0, vbits1;
            qw4s_load_bf16_pair(vrow + vcol, vbits0, vbits1);
            qw4s_gdn_update2_w8(S, S + 16, tg_k, kb, qw4_bf2f(vbits0), qw4_bf2f(vbits1), bt, expf(gt), tg_part, sgi,
                                lane);
            if (p.write_out != 0u) {
                float acc0 = 0.0f;
                float acc1 = 0.0f;
#pragma unroll
                for (uint32_t i = 0u; i < 16u; ++i) {
                    const float qh = tg_q[kb + i];
                    acc0           = fmaf(S[i], qh, acc0);
                    acc1           = fmaf(S[16u + i], qh, acc1);
                }
                tg_part[sgi][lane]       = acc0;
                tg_part[sgi][32u + lane] = acc1;
                __syncthreads();
                if (sgi == 0u) {
                    const float o0 =
                        __fadd_rn(__fadd_rn(__fadd_rn(tg_part[0][lane], tg_part[1][lane]),
                                            __fadd_rn(tg_part[2][lane], tg_part[3][lane])),
                                  __fadd_rn(__fadd_rn(tg_part[4][lane], tg_part[5][lane]),
                                            __fadd_rn(tg_part[6][lane], tg_part[7][lane])));
                    const float o1 =
                        __fadd_rn(__fadd_rn(__fadd_rn(tg_part[0][32u + lane], tg_part[1][32u + lane]),
                                            __fadd_rn(tg_part[2][32u + lane], tg_part[3][32u + lane])),
                                  __fadd_rn(__fadd_rn(tg_part[4][32u + lane], tg_part[5][32u + lane]),
                                            __fadd_rn(tg_part[6][32u + lane], tg_part[7][32u + lane])));
                    qw4s_store_bf16_pair(out + (uint64_t(node) * p.hv + j) * QW4_GDN_DV + vcol, qw4_f2bf(o0),
                                         qw4_f2bf(o1));
                }
            }
            if (p.write_tape != 0u && sgi == 0u) {
                uint16_t* tv = reinterpret_cast<uint16_t*>(trow + qw4s_tape_v_off(p.hk)) + j * QW4_GDN_DV + vcol;
                qw4s_store_bf16_pair(tv, vbits0, vbits1);
                if ((j % grp) == 0u) {
                    uint16_t k0, k1;
                    qw4s_load_bf16_pair(row + p.hk * QW4_GDN_DK + hk * QW4_GDN_DK + vcol, k0, k1);
                    qw4s_store_bf16_pair(reinterpret_cast<uint16_t*>(trow) + hk * QW4_GDN_DK + vcol, k0, k1);
                }
            }
        } else {
            const uint16_t vbits = vrow[vcol];
            qw4s_gdn_update_rg4(S, tg_k, kb, qw4_bf2f(vbits), bt, expf(gt), tg_part, tid);
            if (p.write_out != 0u) {
                float acc = 0.0f;
#pragma unroll
                for (uint32_t i = 0u; i < 32u; ++i) acc = fmaf(S[i], tg_q[kb + i], acc);
                tg_part[tid >> 6][tid & 63u] = acc;
                __syncthreads();
                if (tid < 64u) {
                    const float o = __fadd_rn(__fadd_rn(__fadd_rn(tg_part[0][tid], tg_part[1][tid]), tg_part[2][tid]),
                                              tg_part[3][tid]);
                    out[(uint64_t(node) * p.hv + j) * QW4_GDN_DV + vcol] = qw4_f2bf(o);
                }
            }
            if (p.write_tape != 0u && tid < 64u) {
                reinterpret_cast<uint16_t*>(trow + qw4s_tape_v_off(p.hk))[j * QW4_GDN_DV + vcol] = vbits;
                if ((j % grp) == 0u) {
                    reinterpret_cast<uint16_t*>(trow)[hk * QW4_GDN_DK + vcol] =
                        row[p.hk * QW4_GDN_DK + hk * QW4_GDN_DK + vcol];
                }
            }
        }
        if (p.write_tape != 0u && slice == 0u && tid == 0u) {
            reinterpret_cast<float*>(trow + qw4s_tape_g_off(p.hk, p.hv))[j] = gt;
            reinterpret_cast<float*>(trow + qw4s_tape_b_off(p.hk, p.hv))[j] = bt;
        }

        const uint32_t sv = tg_plan.gdn_save[node];
        if (sv >= kTree32SlotScratch0 && sv <= kTree32SlotScratch3) {
            float* dst = tg_slot[sv];
            if (dst != nullptr) qw4s_gdn_store_state<kWarps>(dst, sbase, kb, vcol, S);
        }
        if (int32_t(node) == tg_plan.keep_node && tg_slot[kQw4sSlotOut] != nullptr) {
            qw4s_gdn_store_state<kWarps>(tg_slot[kQw4sSlotOut], sbase, kb, vcol, S);
        }
        if (s + 1u < R) __syncthreads();
    }
}

template <uint32_t kWarps>
__launch_bounds__(256, 2)
__global__ void qw4_solospec_tree32_gdn_commit_exact(const TreePlan32* plan, const TreeVerdict32* verdict,
                                                     const uint8_t* tape, const float* state_base, float* state_out,
                                                     Qw4GdnParams p) {
    static_assert(kWarps == 4u || kWarps == 8u, "kWarps must be 4 or 8");
    __shared__ TreePlan32 tg_plan;
    __shared__ uint32_t   tg_path[kSoloSpecMaxTreeNodes];
    __shared__ float      tg_k[QW4_GDN_DK];
    __shared__ float      tg_red[4];
    __shared__ float      tg_part[kWarps][64];

    const uint32_t tid   = threadIdx.x;
    const uint32_t sgi   = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t slice = blockIdx.x;
    const uint32_t j     = blockIdx.y;
    const uint32_t hk    = j / qw4_maxu(p.hv / p.hk, 1u);
    const uint32_t vcol  = slice * 64u + (kWarps == 8u ? lane * 2u : (tid & 63u));
    const uint32_t kb    = (kWarps == 8u) ? sgi * 16u : (tid >> 6) * 32u;
    const uint64_t sbase = uint64_t(j) * QW4_GDN_DK * QW4_GDN_DV;

    qw4s_load_plan(plan, &tg_plan, tid);
    __syncthreads();
    const uint32_t R   = qw4s_rows(tg_plan, p.rows);
    const int32_t  win = verdict->win_end_node;
    if (win < 0 || uint32_t(win) >= R || win == tg_plan.keep_node) return;
    if (tid < kSoloSpecMaxTreeNodes) {
        tg_path[tid] = qw4s_nth_bit(tg_plan.anc_mask[win], tid);
    }
    __syncthreads();
    const uint32_t n = uint32_t(tg_plan.depth[win]) + 1u;

    float S[32];
    qw4s_gdn_load_state<kWarps>(state_base, sbase, kb, vcol, S);
    for (uint32_t r = 0u; r < n; ++r) {
        const uint8_t*  trow  = tape + uint64_t(tg_path[r]) * p.tape_row_bytes;
        const uint16_t* tvrow = reinterpret_cast<const uint16_t*>(trow + qw4s_tape_v_off(p.hk)) + j * QW4_GDN_DV;
        const uint16_t  kbits =
            (tid < QW4_GDN_DK) ? reinterpret_cast<const uint16_t*>(trow)[hk * QW4_GDN_DK + tid] : uint16_t(0u);
        const float gt = reinterpret_cast<const float*>(trow + qw4s_tape_g_off(p.hk, p.hv))[j];
        const float bt = reinterpret_cast<const float*>(trow + qw4s_tape_b_off(p.hk, p.hv))[j];
        qw4s_gdn_load_k8(qw4_bf2f(kbits), tg_k, tg_red, tid, sgi, lane);
        __syncthreads();
        if constexpr (kWarps == 8u) {
            uint16_t vbits0, vbits1;
            qw4s_load_bf16_pair(tvrow + vcol, vbits0, vbits1);
            qw4s_gdn_update2_w8(S, S + 16, tg_k, kb, qw4_bf2f(vbits0), qw4_bf2f(vbits1), bt, expf(gt), tg_part, sgi,
                                lane);
        } else {
            qw4s_gdn_update_rg4(S, tg_k, kb, qw4_bf2f(tvrow[vcol]), bt, expf(gt), tg_part, tid);
        }
        if (r + 1u < n) __syncthreads();
    }
    qw4s_gdn_store_state<kWarps>(state_out, sbase, kb, vcol, S);
}

// ===============================================================================================================
// 4. Tree32 Winning-Chain KV Compaction (exact)
// ===============================================================================================================
// Grid: (hk), Block: 256. Moves winning chain rows node_ids[1..m] to contiguous pool positions kv_len + 1..m.
// Because parent < child => node_ids[d] >= d, ascending d never overwrites a not-yet-read source row.
__launch_bounds__(256, 2)
__global__ void qw4_solospec_tree32_kv_compact_exact(const TreeVerdict32* verdict, uint16_t* k_pool, uint16_t* v_pool,
                                                     const int32_t* page_table, Qw4sKvCompactParams p) {
    const uint32_t kvh = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    if (kvh >= p.hk) return;
    const int32_t m = verdict->accepted_drafts;
    if (m <= 0 || uint32_t(m) >= p.rows) return;

    for (uint32_t d = 1u; d <= uint32_t(m); ++d) {
        const int32_t src_node = verdict->node_ids[d];
        if (src_node <= int32_t(d) || uint32_t(src_node) >= p.rows) continue;
        const uint64_t s_addr = qw4s_exact_kv_addr(page_table, p.kv_len + uint32_t(src_node), p.page_tokens, p.hk, kvh,
                                                   p.head_dim);
        const uint64_t d_addr =
            qw4s_exact_kv_addr(page_table, p.kv_len + d, p.page_tokens, p.hk, kvh, p.head_dim);
        for (uint32_t i = tid; i < p.head_dim; i += 256u) {
            k_pool[d_addr + i] = k_pool[s_addr + i];
            v_pool[d_addr + i] = v_pool[s_addr + i];
        }
        __syncthreads();
    }
}

// ===============================================================================================================
// 5. Tree32 Exact Verdict (T = 0 greedy & T > 0 Philox4x32-10 sample-and-match)
// ===============================================================================================================
__device__ __forceinline__ bool qw4s_better(float va, uint32_t ia, float vb, uint32_t ib) {
    const bool na = qw4_isnan(va);
    const bool nb = qw4_isnan(vb);
    if (na != nb) return !na;
    if (na) return ia < ib;
    return (va != vb) ? (va > vb) : (ia < ib);
}

// Single block (1024 threads) walks from root = 0 down matching children until rejection or leaf.
__launch_bounds__(kQw4sVerdictThrds, 1)
__global__ void qw4_solospec_tree32_verdict_exact(const TreePlan32* plan, const float* logits,
                                                  const int32_t* target_argmax, TreeVerdict32* out,
                                                  Qw4sVerdictParams p) {
    __shared__ TreePlan32 tg_plan;
    __shared__ float      tg_wval[32];
    __shared__ uint32_t   tg_wid[32];
    __shared__ int32_t    tg_sampled;
    __shared__ int32_t    tg_cur;
    __shared__ int32_t    tg_done;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    qw4s_load_plan(plan, &tg_plan, tid);
    if (tid == 0u) {
        out->accepted_drafts = 0;
        out->emitted_count   = 1;
        out->win_end_node    = 0;
        out->bonus_tok       = 0;
        for (uint32_t i = 0u; i < kSoloSpecMaxTreeNodes; ++i) {
            out->node_ids[i] = kSoloSpecVerdictPad;
            out->tokens[i]   = kSoloSpecVerdictPad;
        }
        out->node_ids[0] = 0;
        tg_cur           = 0;
        tg_done          = 0;
    }
    __syncthreads();

    const uint32_t R   = qw4s_rows(tg_plan, p.rows);
    const uint2    key = make_uint2(p.seed_lo, p.seed_hi);

    for (uint32_t depth = 0u; depth < R; ++depth) {
        if (tg_done != 0) break;
        const uint32_t cur = uint32_t(tg_cur);

        if (p.greedy != 0u && p.has_argmax != 0u) {
            if (tid == 0u) tg_sampled = target_argmax[cur];
            __syncthreads();
        } else {
            const float* row  = logits + uint64_t(cur) * p.logit_stride;
            float        bval = -qw4_inf();
            uint32_t     bid  = 0u;
            bool         have = false;
            const uint32_t pos = p.pos0 + uint32_t(tg_plan.depth[cur]);

            for (uint32_t v = tid; v < p.vocab; v += kQw4sVerdictThrds) {
                float score = row[v];
                if (p.greedy == 0u) {
                    const uint4 rnd = qw4_philox4x32_10(make_uint4(v, pos, 0u, kQw4sTagHedge), key);
                    score           = __fadd_rn(__fmul_rn(score, p.inv_temp), qw4_gumbel(rnd.x));
                }
                if (!have || qw4s_better(score, v, bval, bid)) {
                    bval = score;
                    bid  = v;
                    have = true;
                }
            }
            if (!have) bval = -qw4_inf();
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float    ov = __shfl_xor_sync(kQw4FullMask, bval, off);
                const uint32_t oi = __shfl_xor_sync(kQw4FullMask, bid, off);
                if (qw4s_better(ov, oi, bval, bid)) {
                    bval = ov;
                    bid  = oi;
                }
            }
            if (lane == 0u) {
                tg_wval[warp] = bval;
                tg_wid[warp]  = bid;
            }
            __syncthreads();
            if (tid == 0u) {
                float    best_v = tg_wval[0];
                uint32_t best_i = tg_wid[0];
                for (uint32_t w = 1u; w < 32u; ++w) {
                    if (qw4s_better(tg_wval[w], tg_wid[w], best_v, best_i)) {
                        best_v = tg_wval[w];
                        best_i = tg_wid[w];
                    }
                }
                tg_sampled = int32_t(best_i);
            }
            __syncthreads();
        }

        if (tid == 0u) {
            const int32_t tok = tg_sampled;
            int32_t       hit = -1;
            for (uint32_t r = cur + 1u; r < R; ++r) {
                if (int32_t(tg_plan.parent[r]) == int32_t(cur) && tg_plan.token_ids[r] == tok) {
                    hit = int32_t(r);
                    break; // lowest-index matching child
                }
            }
            if (hit >= 0) {
                out->tokens[depth]        = tok;
                out->node_ids[depth + 1u] = hit;
                out->accepted_drafts      = int32_t(depth + 1u);
                out->emitted_count        = int32_t(depth + 2u);
                out->win_end_node         = hit;
                tg_cur                    = hit;
            } else {
                out->tokens[depth]   = tok;
                out->bonus_tok       = tok;
                out->accepted_drafts = int32_t(depth);
                out->emitted_count   = int32_t(depth + 1u);
                out->win_end_node    = int32_t(cur);
                tg_done              = 1;
            }
        }
        __syncthreads();
    }
}

// ===============================================================================================================
// 6. GPU-stream-ordered BF16 Copy (for unwired/ATS qsa_keys save/restore without CPU staging races)
// ===============================================================================================================
__launch_bounds__(128, 4)
__global__ void qw4_solospec_qsa_key_copy_exact(uint16_t* __restrict__ dst, const uint16_t* __restrict__ src,
                                                uint32_t count_u16) {
    const uint32_t i = blockIdx.x * 128u + threadIdx.x;
    if (i < count_u16) {
        dst[i] = src[i];
    }
}

} // namespace stator::qwen4::detail

namespace stator::qwen4 {

namespace {
Status vrf_bad(const char* msg) { return Status::Err(ErrorCode::InvalidArgument, msg); }
Status vrf_cuda(cudaError_t e, const char* what) {
    return Status::Err(ErrorCode::BackendError, std::string(what) + ": " + cudaGetErrorString(e));
}
cudaStream_t vrf_raw(CudaStream& s) noexcept { return static_cast<cudaStream_t>(s.raw_stream()); }

bool gdn_fast_warps8() noexcept {
    const char* v = std::getenv("STATOR_NO_V11_GDN_FAST");
    return v == nullptr || v[0] == '\0' || (v[0] == '0' && v[1] == '\0');
}
} // namespace

Status dispatch_solospec_tree32_attn_exact(CudaStream& s, const SoloSpecTree32AttnArgs& a) {
    if (a.rows == 0u || a.rows > kSoloSpecMaxTreeNodes || a.heads == 0u || a.hk == 0u || a.head_dim == 0u ||
        a.head_dim > QW4_ATTN_MAX_HEAD_DIM || (a.head_dim % 32u) != 0u || a.page_tokens == 0u) {
        return vrf_bad("solospec_tree32_attn: invalid dimensions");
    }
    if (!a.plan.valid() || a.plan.size < sizeof(TreePlan32) || !a.q.valid() || !a.gate.valid() || !a.k_pool.valid() ||
        !a.v_pool.valid() || !a.page_table.valid() || !a.out.valid()) {
        return vrf_bad("solospec_tree32_attn: invalid buffer view");
    }
    Qw4AttnParams p{};
    p.rows          = a.rows;
    p.pos0          = a.kv_len;
    p.heads         = a.heads;
    p.hk            = a.hk;
    p.head_dim      = a.head_dim;
    p.page_tokens   = a.page_tokens;
    p.q_row_stride  = a.q_row_stride;
    p.q_head_stride = a.q_head_stride;
    p.g_row_stride  = a.g_row_stride;
    p.g_head_stride = a.g_head_stride;
    p.o_row_stride  = a.o_row_stride;
    p.o_head_stride = a.o_head_stride;
    p.sparse        = a.sparse ? 1u : 0u;
    p.sel_stride    = a.sel_stride;
    p.scale         = 1.0f / std::sqrt(static_cast<float>(a.head_dim));

    const bool vec16 = a.head_dim == 256u && (a.q.dev_addr & 15u) == 0u && (a.q_row_stride & 7u) == 0u &&
                       (a.q_head_stride & 7u) == 0u && (a.k_pool.dev_addr & 15u) == 0u &&
                       (a.v_pool.dev_addr & 15u) == 0u;
    bool use16 = false;
    switch (a.variant) {
    case TreeAttnVariant::Auto: use16 = vec16; break;
    case TreeAttnVariant::Streams8: use16 = false; break;
    case TreeAttnVariant::Streams16:
        if (!vec16) {
            return vrf_bad("solospec_tree32_attn: Streams16 needs head_dim 256 and 16 B aligned q / pools / strides");
        }
        use16 = true;
        break;
    default: return vrf_bad("solospec_tree32_attn: unknown variant");
    }
    const dim3 g(a.heads, a.rows, 1u);
    if (use16) {
        detail::qw4_solospec_tree32_attn_exact<16u><<<g, 512u, 0, vrf_raw(s)>>>(
            reinterpret_cast<const TreePlan32*>(a.plan.dev_addr), reinterpret_cast<const uint16_t*>(a.q.dev_addr),
            reinterpret_cast<const uint16_t*>(a.gate.dev_addr), reinterpret_cast<const uint16_t*>(a.k_pool.dev_addr),
            reinterpret_cast<const uint16_t*>(a.v_pool.dev_addr),
            reinterpret_cast<const int32_t*>(a.page_table.dev_addr),
            a.sel.valid() ? reinterpret_cast<const int32_t*>(a.sel.dev_addr) : nullptr,
            a.sel_count.valid() ? reinterpret_cast<const uint32_t*>(a.sel_count.dev_addr) : nullptr,
            reinterpret_cast<uint16_t*>(a.out.dev_addr), p);
    } else {
        detail::qw4_solospec_tree32_attn_exact<8u><<<g, 256u, 0, vrf_raw(s)>>>(
            reinterpret_cast<const TreePlan32*>(a.plan.dev_addr), reinterpret_cast<const uint16_t*>(a.q.dev_addr),
            reinterpret_cast<const uint16_t*>(a.gate.dev_addr), reinterpret_cast<const uint16_t*>(a.k_pool.dev_addr),
            reinterpret_cast<const uint16_t*>(a.v_pool.dev_addr),
            reinterpret_cast<const int32_t*>(a.page_table.dev_addr),
            a.sel.valid() ? reinterpret_cast<const int32_t*>(a.sel.dev_addr) : nullptr,
            a.sel_count.valid() ? reinterpret_cast<const uint32_t*>(a.sel_count.dev_addr) : nullptr,
            reinterpret_cast<uint16_t*>(a.out.dev_addr), p);
    }
    const cudaError_t e = cudaGetLastError();
    return (e == cudaSuccess) ? Status::Ok() : vrf_cuda(e, "qw4_solospec_tree32_attn_exact");
}

Status dispatch_solospec_tree32_gdn_conv_exact(CudaStream& s, const SoloSpecTree32GdnConvArgs& a) {
    if (a.rows == 0u || a.rows > kSoloSpecMaxTreeNodes || a.channels == 0u) {
        return vrf_bad("solospec_tree32_gdn_conv: invalid dimensions");
    }
    if (!a.plan.valid() || a.plan.size < sizeof(TreePlan32) || !a.mixed.valid() || !a.state_in.valid() ||
        !a.w.valid() || !a.y.valid()) {
        return vrf_bad("solospec_tree32_gdn_conv: invalid buffer view");
    }
    Qw4GdnConvParams p{};
    p.rows           = a.rows;
    p.channels       = a.channels;
    p.x_stride       = a.channels;
    p.y_stride       = a.channels;
    p.write_tape     = a.write_tape ? 1u : 0u;
    p.tape_row_bytes = a.tape_row_bytes;
    p.tape_mixed_off = a.tape_mixed_off;
    const dim3 g(detail::qw4_ceil_div(a.channels, 256u), a.rows, 1u);
    detail::qw4_solospec_tree32_gdn_conv_exact<<<g, 256u, 0, vrf_raw(s)>>>(
        reinterpret_cast<const TreePlan32*>(a.plan.dev_addr), reinterpret_cast<const uint16_t*>(a.mixed.dev_addr),
        reinterpret_cast<const uint16_t*>(a.state_in.dev_addr), reinterpret_cast<const uint16_t*>(a.w.dev_addr),
        reinterpret_cast<uint16_t*>(a.y.dev_addr),
        a.write_tape ? reinterpret_cast<uint8_t*>(a.tape.dev_addr) : nullptr, p);
    const cudaError_t e = cudaGetLastError();
    return (e == cudaSuccess) ? Status::Ok() : vrf_cuda(e, "qw4_solospec_tree32_gdn_conv_exact");
}

Status dispatch_solospec_tree32_gdn_conv_commit_exact(CudaStream& s, const SoloSpecTree32GdnConvCommitArgs& a) {
    if (a.rows == 0u || a.rows > kSoloSpecMaxTreeNodes || a.channels == 0u) {
        return vrf_bad("solospec_tree32_gdn_conv_commit: invalid dimensions");
    }
    if (!a.plan.valid() || !a.verdict.valid() || !a.old_state.valid() || !a.src_rows.valid() || !a.new_state.valid()) {
        return vrf_bad("solospec_tree32_gdn_conv_commit: invalid buffer view");
    }
    const detail::Qw4sConvCommitParams p{a.channels, a.rows, a.src_row_bytes, a.src_off_bytes};
    const dim3                         g(detail::qw4_ceil_div(a.channels, 256u), QW4_GDN_CONV_K - 1u, 1u);
    detail::qw4_solospec_tree32_gdn_conv_commit_exact<<<g, 256u, 0, vrf_raw(s)>>>(
        reinterpret_cast<const TreePlan32*>(a.plan.dev_addr),
        reinterpret_cast<const TreeVerdict32*>(a.verdict.dev_addr),
        reinterpret_cast<const uint16_t*>(a.old_state.dev_addr), reinterpret_cast<const uint8_t*>(a.src_rows.dev_addr),
        reinterpret_cast<uint16_t*>(a.new_state.dev_addr), p);
    const cudaError_t e = cudaGetLastError();
    return (e == cudaSuccess) ? Status::Ok() : vrf_cuda(e, "qw4_solospec_tree32_gdn_conv_commit_exact");
}

Status dispatch_solospec_tree32_gdn_recurrent_exact(CudaStream& s, const SoloSpecTree32GdnArgs& a) {
    if (a.rows == 0u || a.rows > kSoloSpecMaxTreeNodes || a.hv == 0u || a.hk == 0u) {
        return vrf_bad("solospec_tree32_gdn_recurrent: invalid dimensions");
    }
    if (!a.plan.valid() || a.plan.size < sizeof(TreePlan32) || !a.qkv.valid() || !a.beta.valid() || !a.g.valid() ||
        !a.state_base.valid() || (a.write_out && !a.out.valid())) {
        return vrf_bad("solospec_tree32_gdn_recurrent: invalid buffer view");
    }
    Qw4GdnParams p{};
    p.rows           = a.rows;
    p.hv             = a.hv;
    p.hk             = a.hk;
    p.qkv_stride     = (2u * a.hk + a.hv) * QW4_GDN_DK;
    p.write_out      = a.write_out ? 1u : 0u;
    p.write_tape     = a.write_tape ? 1u : 0u;
    p.tape_row_bytes = a.tape_row_bytes;

    float* scr[kSoloSpecGdnScratchSlots];
    for (uint32_t i = 0u; i < kSoloSpecGdnScratchSlots; ++i) {
        scr[i] = a.scratch[i].valid() ? reinterpret_cast<float*>(a.scratch[i].dev_addr) : nullptr;
    }
    float*    out_st = a.state_out.valid() ? reinterpret_cast<float*>(a.state_out.dev_addr) : nullptr;
    uint16_t* out_y  = a.write_out ? reinterpret_cast<uint16_t*>(a.out.dev_addr) : nullptr;
    uint8_t*  tp     = a.write_tape ? reinterpret_cast<uint8_t*>(a.tape.dev_addr) : nullptr;

    const dim3 g(2u, a.hv, 1u);
    if (gdn_fast_warps8()) {
        detail::qw4_solospec_tree32_gdn_recurrent_exact<8u><<<g, 256u, 0, vrf_raw(s)>>>(
            reinterpret_cast<const TreePlan32*>(a.plan.dev_addr), reinterpret_cast<const uint16_t*>(a.qkv.dev_addr),
            reinterpret_cast<const float*>(a.beta.dev_addr), reinterpret_cast<const float*>(a.g.dev_addr),
            reinterpret_cast<const float*>(a.state_base.dev_addr), out_st, scr[0], scr[1], scr[2], scr[3], out_y, tp,
            p);
    } else {
        detail::qw4_solospec_tree32_gdn_recurrent_exact<4u><<<g, 256u, 0, vrf_raw(s)>>>(
            reinterpret_cast<const TreePlan32*>(a.plan.dev_addr), reinterpret_cast<const uint16_t*>(a.qkv.dev_addr),
            reinterpret_cast<const float*>(a.beta.dev_addr), reinterpret_cast<const float*>(a.g.dev_addr),
            reinterpret_cast<const float*>(a.state_base.dev_addr), out_st, scr[0], scr[1], scr[2], scr[3], out_y, tp,
            p);
    }
    const cudaError_t e = cudaGetLastError();
    return (e == cudaSuccess) ? Status::Ok() : vrf_cuda(e, "qw4_solospec_tree32_gdn_recurrent_exact");
}

Status dispatch_solospec_tree32_gdn_commit_exact(CudaStream& s, const SoloSpecTree32GdnCommitArgs& a) {
    if (a.rows == 0u || a.rows > kSoloSpecMaxTreeNodes || a.hv == 0u || a.hk == 0u) {
        return vrf_bad("solospec_tree32_gdn_commit: invalid dimensions");
    }
    if (!a.plan.valid() || !a.verdict.valid() || !a.tape.valid() || !a.state_base.valid() || !a.state_out.valid()) {
        return vrf_bad("solospec_tree32_gdn_commit: invalid buffer view");
    }
    Qw4GdnParams p{};
    p.rows           = a.rows;
    p.hv             = a.hv;
    p.hk             = a.hk;
    p.tape_row_bytes = a.tape_row_bytes;

    const dim3 g(2u, a.hv, 1u);
    if (gdn_fast_warps8()) {
        detail::qw4_solospec_tree32_gdn_commit_exact<8u><<<g, 256u, 0, vrf_raw(s)>>>(
            reinterpret_cast<const TreePlan32*>(a.plan.dev_addr),
            reinterpret_cast<const TreeVerdict32*>(a.verdict.dev_addr),
            reinterpret_cast<const uint8_t*>(a.tape.dev_addr), reinterpret_cast<const float*>(a.state_base.dev_addr),
            reinterpret_cast<float*>(a.state_out.dev_addr), p);
    } else {
        detail::qw4_solospec_tree32_gdn_commit_exact<4u><<<g, 256u, 0, vrf_raw(s)>>>(
            reinterpret_cast<const TreePlan32*>(a.plan.dev_addr),
            reinterpret_cast<const TreeVerdict32*>(a.verdict.dev_addr),
            reinterpret_cast<const uint8_t*>(a.tape.dev_addr), reinterpret_cast<const float*>(a.state_base.dev_addr),
            reinterpret_cast<float*>(a.state_out.dev_addr), p);
    }
    const cudaError_t e = cudaGetLastError();
    return (e == cudaSuccess) ? Status::Ok() : vrf_cuda(e, "qw4_solospec_tree32_gdn_commit_exact");
}

Status dispatch_solospec_tree32_kv_compact_exact(CudaStream& s, const SoloSpecTree32KvCompactArgs& a) {
    if (a.rows == 0u || a.rows > kSoloSpecMaxTreeNodes || a.hk == 0u || a.head_dim == 0u || a.page_tokens == 0u) {
        return vrf_bad("solospec_tree32_kv_compact: invalid dimensions");
    }
    if (!a.verdict.valid() || !a.k_pool.valid() || !a.v_pool.valid() || !a.page_table.valid()) {
        return vrf_bad("solospec_tree32_kv_compact: invalid buffer view");
    }
    const detail::Qw4sKvCompactParams p{a.rows, a.kv_len, a.hk, a.head_dim, a.page_tokens};
    detail::qw4_solospec_tree32_kv_compact_exact<<<a.hk, 256u, 0, vrf_raw(s)>>>(
        reinterpret_cast<const TreeVerdict32*>(a.verdict.dev_addr), reinterpret_cast<uint16_t*>(a.k_pool.dev_addr),
        reinterpret_cast<uint16_t*>(a.v_pool.dev_addr), reinterpret_cast<const int32_t*>(a.page_table.dev_addr), p);
    const cudaError_t e = cudaGetLastError();
    return (e == cudaSuccess) ? Status::Ok() : vrf_cuda(e, "qw4_solospec_tree32_kv_compact_exact");
}

Status dispatch_solospec_tree32_verdict_exact(CudaStream& s, const SoloSpecTree32VerdictArgs& a) {
    if (a.rows == 0u || a.rows > kSoloSpecMaxTreeNodes || a.vocab == 0u) {
        return vrf_bad("solospec_tree32_verdict: invalid dimensions");
    }
    const bool greedy     = a.temperature <= 0.0f;
    const bool has_argmax = greedy && a.target_argmax.valid();
    if (!a.plan.valid() || a.plan.size < sizeof(TreePlan32) || !a.verdict.valid() ||
        a.verdict.size < sizeof(TreeVerdict32) || (!has_argmax && (!a.logits.valid() || a.logit_stride < a.vocab))) {
        return vrf_bad("solospec_tree32_verdict: invalid buffer view");
    }
    const detail::Qw4sVerdictParams p{
        a.rows,
        a.vocab,
        a.logit_stride,
        greedy ? 1.0f : (1.0f / a.temperature),
        static_cast<uint32_t>(a.seed & 0xFFFFFFFFull),
        static_cast<uint32_t>(a.seed >> 32u),
        a.pos0,
        greedy ? 1u : 0u,
        has_argmax ? 1u : 0u,
    };
    detail::qw4_solospec_tree32_verdict_exact<<<1u, detail::kQw4sVerdictThrds, 0, vrf_raw(s)>>>(
        reinterpret_cast<const TreePlan32*>(a.plan.dev_addr),
        a.logits.valid() ? reinterpret_cast<const float*>(a.logits.dev_addr) : nullptr,
        has_argmax ? reinterpret_cast<const int32_t*>(a.target_argmax.dev_addr) : nullptr,
        reinterpret_cast<TreeVerdict32*>(a.verdict.dev_addr), p);
    const cudaError_t e = cudaGetLastError();
    return (e == cudaSuccess) ? Status::Ok() : vrf_cuda(e, "qw4_solospec_tree32_verdict_exact");
}

Status dispatch_solospec_qsa_key_copy_exact(CudaStream& s, const BufferView& dst, const BufferView& src,
                                            uint32_t count_u16) {
    if (count_u16 == 0u) return Status::Ok();
    const uint64_t bytes = uint64_t(count_u16) * 2ull;
    if (!dst.valid() || !src.valid() || dst.size < bytes || src.size < bytes) {
        return vrf_bad("solospec_qsa_key_copy: invalid buffer view");
    }
    const uint32_t blocks = detail::qw4_ceil_div(count_u16, 128u);
    detail::qw4_solospec_qsa_key_copy_exact<<<blocks, 128u, 0, vrf_raw(s)>>>(
        reinterpret_cast<uint16_t*>(dst.dev_addr), reinterpret_cast<const uint16_t*>(src.dev_addr), count_u16);
    const cudaError_t e = cudaGetLastError();
    return (e == cudaSuccess) ? Status::Ok() : vrf_cuda(e, "qw4_solospec_qsa_key_copy_exact");
}

} // namespace stator::qwen4
