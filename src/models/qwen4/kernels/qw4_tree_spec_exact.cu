// src/models/qwen4/kernels/qw4_tree_spec_exact.cu — v23 Confidence-Adaptive Tree Speculation kernels (Qwen4),
// IEEE-strict (sm_121a; `--ftz=false --prec-div=true --prec-sqrt=true`, never fast math). Rollback:
// STATOR_NO_V23_TREE_SPEC=1 (host side, qwen4_tree_spec.cpp: the builder then only emits linear chains, which these
// kernels verify exactly like the row-order R-row verify path).
//
// Bit-exactness strategy: every per-row computation is a VERBATIM copy of the R = 1 decode kernel it must match
// (qw4_attn_decode / qw4_attn_decode_ctrl{,_vec256,_v2}, qw4_gdn_recurrent<kWarps>, qw4_gdn_replay, qw4_gdn_conv), with
// only the ADDRESSING changed: a tree row r at logical position kv_len + depth[r] maps logical sequence index
// kv_len + d to its depth-d ancestor (= the d-th set bit of anc_mask[r], because parent < child). Every lane therefore
// sees the same operands in the same order as sequential R = 1 decode along the root-to-r chain (same stream / lane
// striding over logical indices 0 .. kv_len + depth[r], same fixed combine trees), so outputs are 0-bit identical.
// The device helpers below carry a `qw4t_` prefix: this TU links into the same static library as qw4_gdn_exact.cu /
// qw4_qsa_attn_exact.cu (no -rdc), so no helper name is shared with them.
//
// Kernels (all `qw4_*`, launched only by the host dispatchers at the bottom of this file):
//   qw4_qsa_tree_attn_exact<8|16>   tree FullAttn verify (8 streams == qw4_attn_decode, 16 == vec256 / v2)
//   qw4_gdn_tree_conv_exact         path-aware causal conv (K = 4)
//   qw4_gdn_tree_conv_commit_exact  conv state commit of the winning chain
//   qw4_gdn_tree_recurrent_exact<8|4> DFS tree recurrence (registers + 2 transient scratch slots, ping read-only)
//   qw4_gdn_tree_commit_exact<8|4>  winning-chain replay from ping into pong (no-op when win == keep_node)
//   qw4_tree_kv_compact_exact       winning-chain K/V rows -> contiguous positions
//   qw4_tree_verdict_exact          greedy / Mode B multi-branch tree verdict (Philox4x32-10)

#include "qw4_common.cuh"

#include "models/qwen4/qwen4_tree_spec.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string>

namespace stator::qwen4::detail {

inline constexpr float    kQw4tLog2e      = 1.4426950408889634f;
inline constexpr float    kQw4tL2Eps      = 1e-6f;
inline constexpr float    kQw4tQScale     = 0.08838834764831845f; // 128^-0.5
inline constexpr uint32_t kQw4tTagAccept  = 0x54414343u;          // 'TACC'
inline constexpr uint32_t kQw4tTagResid   = 0x54524553u;          // 'TRES'
inline constexpr uint32_t kQw4tTagBonus   = 0x54424F4Eu;          // 'TBON'
inline constexpr uint32_t kQw4tPlanWords  = uint32_t(sizeof(TreePlan) / 4u);
inline constexpr uint32_t kQw4tSlotBase   = kTreeSlotBase;
inline constexpr uint32_t kQw4tSlotScr0   = kTreeSlotScratch0;
inline constexpr uint32_t kQw4tSlotScr1   = kTreeSlotScratch1;
inline constexpr uint32_t kQw4tVerdictThreads = 1024u;
static_assert(sizeof(TreePlan) % 4u == 0u && kQw4tPlanWords <= 128u, "TreePlan is copied as <= 128 words");

// Struct-of-params for the kernels whose argument set no existing Qw4*Params covers.
struct Qw4tConvCommitParams {
    uint32_t channels;
    uint32_t rows;          // bound of plan.num_nodes
    uint32_t src_row_bytes;
    uint32_t src_off_bytes;
};

struct Qw4tVerdictParams {
    uint32_t rows;          // bound of plan.num_nodes
    uint32_t vocab;
    uint32_t logit_stride;
    uint32_t plan_seq_stride;
    uint64_t logit_seq_stride;
    float    inv_temp;
    float    softcap;
    uint32_t seed_lo;
    uint32_t seed_hi;
    uint32_t offset;
    uint32_t greedy;        // 1: T = 0
    uint32_t has_argmax;    // 1: target_argmax provided (greedy only)
    uint32_t _pad0;
};

// ---------------------------------------------------------------------------------------------------------------
// Plan helpers
// ---------------------------------------------------------------------------------------------------------------
// Copy the device TreePlan into shared memory (blockDim >= kQw4tPlanWords). Caller issues the barrier.
__device__ __forceinline__ void qw4t_load_plan(const TreePlan* src, TreePlan* dst, uint32_t tid) {
    if (tid < kQw4tPlanWords) {
        reinterpret_cast<uint32_t*>(dst)[tid] = reinterpret_cast<const uint32_t*>(src)[tid];
    }
}

// Live rows: clamp(num_nodes, 1, 8) and <= the launch bound `cap` (>= 1): never indexes past validated views.
__device__ __forceinline__ uint32_t qw4t_rows(const TreePlan& p, uint32_t cap) {
    const int32_t  n = p.num_nodes;
    const uint32_t r = n < 1 ? 1u : (n > int32_t(kTreeMaxNodes) ? kTreeMaxNodes : uint32_t(n));
    return r < cap ? r : cap;
}

// Index of the n-th (0-based) set bit of an 8-bit mask (0 when absent). With mask = anc_mask[r] this is the depth-n
// ancestor of r.
__device__ __forceinline__ uint32_t qw4t_nth_bit(uint32_t mask, uint32_t n) {
    uint32_t seen = 0u;
    uint32_t res  = 0u;
#pragma unroll
    for (uint32_t i = 0u; i < kTreeMaxNodes; ++i) {
        if (((mask >> i) & 1u) != 0u) {
            if (seen == n) {
                res = i;
            }
            ++seen;
        }
    }
    return res;
}

// ===============================================================================================================
// FullAttn tree verify
// ===============================================================================================================
struct Qw4tVisible {
    uint32_t       nvis;
    uint32_t       nsel4;
    uint32_t       tail0;
    const int32_t* selrow;
};

// == qw4_visible / qw4c_visible (row r's sel row, logical position t).
__device__ __forceinline__ Qw4tVisible qw4t_visible(const Qw4AttnParams& p, const int32_t* sel,
                                                    const uint32_t* sel_count, uint32_t r, uint32_t t) {
    Qw4tVisible v;
    if (p.sparse != 0u) {
        const uint32_t cg   = (t + 1u) / QW4_QSA_RATIO;
        const uint32_t nsel = sel_count[r];
        v.selrow = sel + uint64_t(r) * p.sel_stride;
        v.nsel4  = nsel * QW4_QSA_RATIO;
        v.tail0  = cg * QW4_QSA_RATIO;
        v.nvis   = v.nsel4 + (t + 1u - v.tail0);
    } else {
        v.selrow = nullptr;
        v.nsel4  = 0u;
        v.tail0  = 0u;
        v.nvis   = t + 1u;
    }
    return v;
}

__device__ __forceinline__ uint32_t qw4t_visible_pos(const Qw4tVisible& v, uint32_t i) {
    if (i < v.nsel4) {
        return uint32_t(v.selrow[i / QW4_QSA_RATIO]) * QW4_QSA_RATIO + (i % QW4_QSA_RATIO);
    }
    return v.tail0 + (i - v.nsel4);
}

__device__ __forceinline__ uint64_t qw4t_kv_addr(const int32_t* page_table, uint32_t pos, uint32_t page_tokens,
                                                 uint32_t hk, uint32_t kvh, uint32_t head_dim) {
    const uint64_t page = uint64_t(uint32_t(page_table[pos / page_tokens]));
    const uint64_t slot = uint64_t(pos % page_tokens);
    return ((page * uint64_t(page_tokens) + slot) * uint64_t(hk) + uint64_t(kvh)) * uint64_t(head_dim);
}

// Logical sequence position -> pool position: committed prefix, or the tree row of the ancestor at that depth (the
// verify pass appended tree row n at pool position kv_len + n).
__device__ __forceinline__ uint32_t qw4t_phys(uint32_t pos, uint32_t kv_len, const uint32_t* path) {
    return pos < kv_len ? pos : kv_len + path[pos - kv_len];
}

// Grid (H, rows) x (kStreams * 32). p.pos0 = kv_len.
template <uint32_t kStreams>
__launch_bounds__(kStreams * 32u, kStreams == 8u ? 2 : 1)
__global__ void qw4_qsa_tree_attn_exact(const TreePlan* plan, const uint16_t* q, const uint16_t* gate, const uint16_t* k_pool, const uint16_t* v_pool, const int32_t* page_table, const int32_t* sel, const uint32_t* sel_count, uint16_t* out, Qw4AttnParams p) {
    static_assert(kStreams == 8u || kStreams == 16u, "8 (qw4_attn_decode) or 16 (vec256 / v2) streams");
    __shared__ TreePlan tg_plan;
    __shared__ uint32_t tg_path[kTreeMaxNodes];
    __shared__ float    tg_m[kStreams];
    __shared__ float    tg_l[kStreams];
    __shared__ float    tg_o[kStreams][QW4_ATTN_MAX_HEAD_DIM];

    const uint32_t tid  = threadIdx.x;
    const uint32_t sg   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t h    = blockIdx.x;
    const uint32_t r    = blockIdx.y;
    qw4t_load_plan(plan, &tg_plan, tid);
    __syncthreads();
    if (r >= qw4t_rows(tg_plan, p.rows)) {
        return; // block-uniform
    }
    if (tid < kTreeMaxNodes) {
        tg_path[tid] = qw4t_nth_bit(tg_plan.anc_mask[r], tid);
    }
    __syncthreads();

    const uint32_t     kv_len = p.pos0;
    const uint32_t     t      = kv_len + uint32_t(tg_plan.depth[r]);
    const uint32_t     kvh    = h / qw4_maxu(p.heads / p.hk, 1u);
    const uint16_t*    qr     = q + uint64_t(r) * p.q_row_stride + uint64_t(h) * p.q_head_stride;
    const float        sl2    = __fmul_rn(p.scale, kQw4tLog2e);
    const Qw4tVisible  vis    = qw4t_visible(p, sel, sel_count, r, t);

    float qf[8];
    float o[8];
    float m = -qw4_inf();
    float l = 0.0f;
    if constexpr (kStreams == 8u) {
        // ---- == qw4_attn_decode (8 warps x interleaved positions, dims lane + 32 e) ----
        const uint32_t per = p.head_dim / 32u;
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            qf[i] = (i < per) ? qw4_bf2f(qr[lane + 32u * i]) : 0.0f;
            o[i]  = 0.0f;
        }
        for (uint32_t i = sg; i < vis.nvis; i += 8u) { // warp-uniform
            const uint32_t pos = qw4t_phys(qw4t_visible_pos(vis, i), kv_len, tg_path);
            const uint64_t a   = qw4t_kv_addr(page_table, pos, p.page_tokens, p.hk, kvh, p.head_dim);
            float acc = 0.0f;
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
            l = fmaf(l, corr, pe);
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
            if (e < per) {
                tg_o[sg][lane + 32u * e] = o[e];
            }
        }
        __syncthreads();

        for (uint32_t d = tid; d < p.head_dim; d += 256u) {
            float M = tg_m[0];
#pragma unroll
            for (uint32_t s = 1u; s < 8u; ++s) {
                M = fmaxf(M, tg_m[s]);
            }
            float L = 0.0f;
            float O = 0.0f;
#pragma unroll
            for (uint32_t s = 0u; s < 8u; ++s) {
                const float f = (tg_m[s] == -qw4_inf()) ? 0.0f : exp2f(__fsub_rn(tg_m[s], M));
                L = fmaf(tg_l[s], f, L);
                O = fmaf(tg_o[s][d], f, O);
            }
            const float ov = qw4_rA(O / L);
            const float gv =
                qw4_rA(qw4_sigmoid(qw4_bf2f(gate[uint64_t(r) * p.g_row_stride + uint64_t(h) * p.g_head_stride + d])));
            out[uint64_t(r) * p.o_row_stride + uint64_t(h) * p.o_head_stride + d] = qw4_f2bf(__fmul_rn(ov, gv));
        }
    } else {
        // ---- == qw4_attn_decode_ctrl_vec256 / _v2 (16 warps / streams, head_dim 256, dims lane * 8 + e) ----
        qw4_unpack8(__ldg(reinterpret_cast<const uint4*>(qr + lane * 8u)), qf);
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            o[e] = 0.0f;
        }
        for (uint32_t i = sg; i < vis.nvis; i += 16u) { // warp-uniform
            const uint32_t pos = qw4t_phys(qw4t_visible_pos(vis, i), kv_len, tg_path);
            const uint64_t a   = qw4t_kv_addr(page_table, pos, p.page_tokens, p.hk, kvh, 256u);
            const uint4    kv  = __ldg(reinterpret_cast<const uint4*>(k_pool + a + lane * 8u));
            const uint4    vv  = __ldg(reinterpret_cast<const uint4*>(v_pool + a + lane * 8u));
            float kf[8];
            float vf[8];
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
            l = fmaf(l, corr, pe);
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
            float M = tg_m[0];
#pragma unroll
            for (uint32_t s = 1u; s < 16u; ++s) {
                M = fmaxf(M, tg_m[s]);
            }
            float L = 0.0f;
            float O = 0.0f;
#pragma unroll
            for (uint32_t s = 0u; s < 16u; ++s) {
                const float f = (tg_m[s] == -qw4_inf()) ? 0.0f : exp2f(__fsub_rn(tg_m[s], M));
                L = fmaf(tg_l[s], f, L);
                O = fmaf(tg_o[s][d], f, O);
            }
            const float ov = qw4_rA(O / L);
            const float gv =
                qw4_rA(qw4_sigmoid(qw4_bf2f(gate[uint64_t(r) * p.g_row_stride + uint64_t(h) * p.g_head_stride + d])));
            out[uint64_t(r) * p.o_row_stride + uint64_t(h) * p.o_head_stride + d] = qw4_f2bf(__fmul_rn(ov, gv));
        }
    }
}

// qw4_tree_kv_compact_exact: pool rows kv_len + node_ids[d] -> kv_len + d, d = 1..m. Each thread owns one
// (kv head, dim) element across positions and walks d ascending: node_ids[d] >= d (parent < child) and every earlier
// write went to a position < d, so a source is never overwritten before it is read. Grid ceil(Hk * hd / 256) x 256.
// p.pos0 = kv_len, p.rows = tree rows bound.
__launch_bounds__(256)
__global__ void qw4_tree_kv_compact_exact(const TreeVerdict* verdict, uint16_t* k_pool, uint16_t* v_pool, const int32_t* page_table, Qw4KvAppendParams p) {
    const uint32_t e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= p.hk * p.head_dim) {
        return;
    }
    const uint32_t kvh = e / p.head_dim;
    const uint32_t dd  = e % p.head_dim;
    const int32_t  m   = verdict->accepted_drafts;
    for (int32_t d = 1; d <= m && d < int32_t(p.rows); ++d) {
        const int32_t src = verdict->node_ids[d];
        if (src <= d || src >= int32_t(p.rows)) {
            continue; // == d: already in place (< d cannot happen for a valid verdict)
        }
        const uint64_t as = qw4t_kv_addr(page_table, p.pos0 + uint32_t(src), p.page_tokens, p.hk, kvh, p.head_dim) + dd;
        const uint64_t ad = qw4t_kv_addr(page_table, p.pos0 + uint32_t(d), p.page_tokens, p.hk, kvh, p.head_dim) + dd;
        k_pool[ad] = k_pool[as];
        v_pool[ad] = v_pool[as];
    }
}

// ===============================================================================================================
// GDN conv (K = 4) over the root-to-node chain
// ===============================================================================================================
// == qw4_gdn_conv at R = 1 along the chain: tap j of row r at depth d reads logical offset o = d - 3 + j, i.e. the
// mixed row of the depth-o ancestor (o >= 0) or the committed conv state lag 3 + o (o < 0). Grid (ceil(C / 256), rows).
__launch_bounds__(256)
__global__ void qw4_gdn_tree_conv_exact(const TreePlan* plan, const uint16_t* mixed, const uint16_t* state_in, const uint16_t* w, uint16_t* y, uint8_t* tape, Qw4GdnConvParams p) {
    __shared__ TreePlan tg_plan;
    __shared__ uint32_t tg_path[kTreeMaxNodes];
    const uint32_t tid = threadIdx.x;
    const uint32_t r   = blockIdx.y;
    qw4t_load_plan(plan, &tg_plan, tid);
    __syncthreads();
    if (r >= qw4t_rows(tg_plan, p.rows)) {
        return; // block-uniform
    }
    if (tid < kTreeMaxNodes) {
        tg_path[tid] = qw4t_nth_bit(tg_plan.anc_mask[r], tid);
    }
    __syncthreads();
    const uint32_t ch = blockIdx.x * blockDim.x + tid;
    const uint32_t C  = p.channels;
    if (ch >= C) {
        return;
    }
    const int32_t d   = int32_t(tg_plan.depth[r]);
    float         acc = 0.0f;
#pragma unroll
    for (uint32_t j = 0u; j < QW4_GDN_CONV_K; ++j) {
        const int32_t src = d - 3 + int32_t(j);
        const float   v   = (src >= 0) ? qw4_bf2f(mixed[uint64_t(tg_path[src]) * p.x_stride + ch])
                                       : qw4_bf2f(state_in[uint64_t(3 + src) * C + ch]);
        acc = fmaf(qw4_bf2f(w[uint64_t(ch) * 4u + j]), v, acc);
    }
    y[uint64_t(r) * p.y_stride + ch] = qw4_f2bf(qw4_silu(qw4_rA(acc)));
    if (p.write_tape != 0u) {
        uint16_t* t = reinterpret_cast<uint16_t*>(tape + uint64_t(r) * p.tape_row_bytes + p.tape_mixed_off);
        t[ch] = mixed[uint64_t(r) * p.x_stride + ch];
    }
}

// new[i] = (old[0..3) ++ chain rows 0..m)[m + 1 + i]  (== qw4_ring_commit with accepted = m + 1 on the chain rows).
// Grid (ceil(C / 256), 3) x 256.
__launch_bounds__(256)
__global__ void qw4_gdn_tree_conv_commit_exact(const TreePlan* plan, const TreeVerdict* verdict, const uint16_t* old_state, const uint8_t* rows, uint16_t* new_state, Qw4tConvCommitParams p) {
    __shared__ TreePlan tg_plan;
    __shared__ uint32_t tg_path[kTreeMaxNodes];
    const uint32_t tid = threadIdx.x;
    qw4t_load_plan(plan, &tg_plan, tid);
    __syncthreads();
    const uint32_t R   = qw4t_rows(tg_plan, p.rows);
    const int32_t  win = verdict->win_end_node;
    if (win < 0 || uint32_t(win) >= R) {
        return; // invalid verdict: leave the new state untouched (block-uniform)
    }
    if (tid < kTreeMaxNodes) {
        tg_path[tid] = qw4t_nth_bit(tg_plan.anc_mask[win], tid);
    }
    __syncthreads();
    const uint32_t ch = blockIdx.x * blockDim.x + tid;
    const uint32_t i  = blockIdx.y;
    if (ch >= p.channels || i >= QW4_GDN_CONV_K - 1u) {
        return;
    }
    const uint32_t a   = uint32_t(tg_plan.depth[win]) + 1u;
    const uint32_t idx = a + i;
    uint16_t       v;
    if (idx < QW4_GDN_CONV_K - 1u) {
        v = old_state[uint64_t(idx) * p.channels + ch];
    } else {
        const uint32_t  node = tg_path[idx - (QW4_GDN_CONV_K - 1u)];
        const uint16_t* src  = reinterpret_cast<const uint16_t*>(rows + uint64_t(node) * p.src_row_bytes + p.src_off_bytes);
        v = src[ch];
    }
    new_state[uint64_t(i) * p.channels + ch] = v;
}

// ===============================================================================================================
// GDN recurrence (verbatim copies of the qw4_gdn_exact.cu helpers, `qw4t_` names)
// ===============================================================================================================
__device__ __forceinline__ uint32_t qw4t_tape_v_off(uint32_t hk) { return hk * QW4_GDN_DK * 2u; }
__device__ __forceinline__ uint32_t qw4t_tape_g_off(uint32_t hk, uint32_t hv) {
    return qw4t_tape_v_off(hk) + hv * QW4_GDN_DV * 2u;
}
__device__ __forceinline__ uint32_t qw4t_tape_b_off(uint32_t hk, uint32_t hv) { return qw4t_tape_g_off(hk, hv) + hv * 4u; }

template <uint32_t kWarps>
__device__ __forceinline__ void qw4t_gdn_update2(float* S0, float* S1, const float* khat, uint32_t kb,
                                                 float v0_val, float v1_val, float beta, float decay,
                                                 float (*part)[64], uint32_t sgi, uint32_t lane) {
    constexpr uint32_t kK   = QW4_GDN_DK / kWarps;
    float              acc0 = 0.0f;
    float              acc1 = 0.0f;
#pragma unroll
    for (uint32_t i = 0u; i < kK; ++i) {
        const float kh = khat[kb + i];
        S0[i] = __fmul_rn(S0[i], decay);
        S1[i] = __fmul_rn(S1[i], decay);
        acc0  = fmaf(S0[i], kh, acc0);
        acc1  = fmaf(S1[i], kh, acc1);
    }
    part[sgi][lane]       = acc0;
    part[sgi][32u + lane] = acc1;
    __syncthreads();
    float kv0;
    float kv1;
    if constexpr (kWarps == 4u) {
        kv0 = __fadd_rn(__fadd_rn(__fadd_rn(part[0][lane], part[1][lane]), part[2][lane]), part[3][lane]);
        kv1 = __fadd_rn(__fadd_rn(__fadd_rn(part[0][32u + lane], part[1][32u + lane]), part[2][32u + lane]),
                        part[3][32u + lane]);
    } else {
        const float p01_0 = __fadd_rn(part[0][lane], part[1][lane]);
        const float p23_0 = __fadd_rn(part[2][lane], part[3][lane]);
        const float p45_0 = __fadd_rn(part[4][lane], part[5][lane]);
        const float p67_0 = __fadd_rn(part[6][lane], part[7][lane]);
        kv0               = __fadd_rn(__fadd_rn(p01_0, p23_0), __fadd_rn(p45_0, p67_0));
        const float p01_1 = __fadd_rn(part[0][32u + lane], part[1][32u + lane]);
        const float p23_1 = __fadd_rn(part[2][32u + lane], part[3][32u + lane]);
        const float p45_1 = __fadd_rn(part[4][32u + lane], part[5][32u + lane]);
        const float p67_1 = __fadd_rn(part[6][32u + lane], part[7][32u + lane]);
        kv1               = __fadd_rn(__fadd_rn(p01_1, p23_1), __fadd_rn(p45_1, p67_1));
    }
    __syncthreads();
    const float delta0 = __fmul_rn(__fsub_rn(v0_val, kv0), beta);
    const float delta1 = __fmul_rn(__fsub_rn(v1_val, kv1), beta);
#pragma unroll
    for (uint32_t i = 0u; i < kK; ++i) {
        const float kh = khat[kb + i];
        S0[i] = fmaf(kh, delta0, S0[i]);
        S1[i] = fmaf(kh, delta1, S1[i]);
    }
}

// State IO: each thread reads / writes only its own 2 x kK entries (same mapping for every slot), so a slot written
// by node u is visible to a later node of the SAME block / thread without any barrier.
template <uint32_t kWarps>
__device__ __forceinline__ void qw4t_gdn_load_state2(const float* state_in, uint64_t sbase, uint32_t kb, uint32_t v0,
                                                     float* S0, float* S1) {
    constexpr uint32_t kK = QW4_GDN_DK / kWarps;
    if ((reinterpret_cast<uintptr_t>(state_in) & 7u) == 0u) {
#pragma unroll
        for (uint32_t i = 0u; i < kK; ++i) {
            const float2 sv =
                __ldcs(reinterpret_cast<const float2*>(state_in + sbase + uint64_t(kb + i) * QW4_GDN_DV + v0));
            S0[i] = sv.x;
            S1[i] = sv.y;
        }
    } else {
#pragma unroll
        for (uint32_t i = 0u; i < kK; ++i) {
            const uint64_t off = sbase + uint64_t(kb + i) * QW4_GDN_DV + v0;
            S0[i] = __ldcs(&state_in[off]);
            S1[i] = __ldcs(&state_in[off + 1u]);
        }
    }
}

template <uint32_t kWarps>
__device__ __forceinline__ void qw4t_gdn_store_state2(float* state_out, uint64_t sbase, uint32_t kb, uint32_t v0,
                                                      const float* S0, const float* S1) {
    constexpr uint32_t kK = QW4_GDN_DK / kWarps;
    if ((reinterpret_cast<uintptr_t>(state_out) & 7u) == 0u) {
#pragma unroll
        for (uint32_t i = 0u; i < kK; ++i) {
            __stcs(reinterpret_cast<float2*>(state_out + sbase + uint64_t(kb + i) * QW4_GDN_DV + v0),
                   make_float2(S0[i], S1[i]));
        }
    } else {
#pragma unroll
        for (uint32_t i = 0u; i < kK; ++i) {
            const uint64_t off = sbase + uint64_t(kb + i) * QW4_GDN_DV + v0;
            __stcs(&state_out[off], S0[i]);
            __stcs(&state_out[off + 1u], S1[i]);
        }
    }
}

__device__ __forceinline__ void qw4t_load_bf16_pair(const uint16_t* ptr, uint16_t& b0, uint16_t& b1) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 3u) == 0u) {
        const uint32_t vp = *reinterpret_cast<const uint32_t*>(ptr);
        b0 = uint16_t(vp & 0xFFFFu);
        b1 = uint16_t(vp >> 16);
    } else {
        b0 = ptr[0];
        b1 = ptr[1];
    }
}

__device__ __forceinline__ void qw4t_store_bf16_pair(uint16_t* ptr, uint16_t b0, uint16_t b1) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 3u) == 0u) {
        *reinterpret_cast<uint32_t*>(ptr) = uint32_t(b0) | (uint32_t(b1) << 16);
    } else {
        ptr[0] = b0;
        ptr[1] = b1;
    }
}

template <uint32_t kWarps>
__device__ __forceinline__ float qw4t_gdn_sum128(float sq, float* red, uint32_t sgi, uint32_t lane) {
    if constexpr (kWarps == 4u) {
        return qw4_block_sum128(sq, red, sgi, lane);
    } else {
        const float v = qw4_warp_sum(sq);
        if (lane == 0u && sgi < 4u) {
            red[sgi] = v;
        }
        __syncthreads();
        const float s = __fadd_rn(__fadd_rn(__fadd_rn(red[0], red[1]), red[2]), red[3]);
        __syncthreads();
        return s;
    }
}

template <uint32_t kWarps>
__device__ __forceinline__ void qw4t_gdn_load_k(float kraw, float* khat, float* red, uint32_t tid, uint32_t sgi,
                                                uint32_t lane) {
    const float sq = (kWarps == 4u || tid < QW4_GDN_DK) ? __fmul_rn(kraw, kraw) : 0.0f;
    const float ss = qw4t_gdn_sum128<kWarps>(sq, red, sgi, lane);
    if (kWarps == 4u || tid < QW4_GDN_DK) {
        khat[tid] = __fmul_rn(kraw, rsqrtf(__fadd_rn(ss, kQw4tL2Eps)));
    }
}

template <uint32_t kWarps>
__device__ __forceinline__ void qw4t_gdn_load_q(float qraw, float* qhat, float* red, uint32_t tid, uint32_t sgi,
                                                uint32_t lane) {
    const float sq = (kWarps == 4u || tid < QW4_GDN_DK) ? __fmul_rn(qraw, qraw) : 0.0f;
    const float ss = qw4t_gdn_sum128<kWarps>(sq, red, sgi, lane);
    if (kWarps == 4u || tid < QW4_GDN_DK) {
        qhat[tid] = __fmul_rn(__fmul_rn(qraw, rsqrtf(__fadd_rn(ss, kQw4tL2Eps))), kQw4tQScale);
    }
}

// == qw4_gdn_load_kq_fused8 (kWarps == 8): identical add order to load_k + load_q.
__device__ __forceinline__ void qw4t_gdn_load_kq_fused8(float kraw, float qraw, float* khat, float* qhat, float* red,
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
        khat[tid]       = __fmul_rn(kraw, rsqrtf(__fadd_rn(ssk, kQw4tL2Eps)));
        qhat[tid]       = __fmul_rn(__fmul_rn(qraw, rsqrtf(__fadd_rn(ssq, kQw4tL2Eps))), kQw4tQScale);
    }
}

// ---- kWarps == 4 numerics, one V column per thread ("rg4" layout) ---------------------------------------------
// qw4_gdn_recurrent<4> / qw4_gdn_replay<4> give each of 128 threads 2 adjacent V columns x 32 K rows (64 F32 state
// registers). The two columns are INDEPENDENT fmaf chains (acc0 / acc1, part[w][lane] / part[w][32 + lane], delta0 /
// delta1), so here 256 threads own ONE column each: tid -> row group rg = tid >> 6 (K rows rg * 32 .. + 31, == warp sgi
// of the <4> kernel) and column c = tid & 63 of the 64-column slice. Per column the operation sequence is unchanged:
// S <- S * decay and acc = fmaf(S, khat, acc) over the 32 rows in order, kv = ((p0 + p1) + p2) + p3, delta =
// (v - kv) * beta, S <- fmaf(khat, delta, S); output o = ((q0 + q1) + q2) + q3 of the per-group fmaf(S, qhat) chains.
// khat / qhat: the first 128 threads hold elements 0..127 and warps 0..3 form the same qw4_warp_sum partials combined
// as ((r0 + r1) + r2) + r3 == qw4_block_sum128 of the 128-thread kernel. => 0-bit identical, 32 state registers.
__device__ __forceinline__ void qw4t_gdn_update_rg4(float* S, const float* khat, uint32_t kb, float v_val, float beta,
                                                    float decay, float (*part)[64], uint32_t tid) {
    float acc = 0.0f;
#pragma unroll
    for (uint32_t i = 0u; i < 32u; ++i) {
        const float kh = khat[kb + i];
        S[i] = __fmul_rn(S[i], decay);
        acc  = fmaf(S[i], kh, acc);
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

// State IO of the thread's slice. kWarps == 8: S[0..15] = column v (rows kb..kb+15), S[16..31] = column v + 1;
// kWarps == 4 (rg4): S[0..31] = column v, rows kb..kb+31. Same per-thread ownership for every slot.
template <uint32_t kWarps>
__device__ __forceinline__ void qw4t_gdn_load_state(const float* st, uint64_t sbase, uint32_t kb, uint32_t v, float* S) {
    if constexpr (kWarps == 8u) {
        qw4t_gdn_load_state2<8u>(st, sbase, kb, v, S, S + 16);
    } else {
#pragma unroll
        for (uint32_t i = 0u; i < 32u; ++i) {
            S[i] = __ldcs(&st[sbase + uint64_t(kb + i) * QW4_GDN_DV + v]);
        }
    }
}

template <uint32_t kWarps>
__device__ __forceinline__ void qw4t_gdn_store_state(float* st, uint64_t sbase, uint32_t kb, uint32_t v, const float* S) {
    if constexpr (kWarps == 8u) {
        qw4t_gdn_store_state2<8u>(st, sbase, kb, v, S, S + 16);
    } else {
#pragma unroll
        for (uint32_t i = 0u; i < 32u; ++i) {
            __stcs(&st[sbase + uint64_t(kb + i) * QW4_GDN_DV + v], S[i]);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_gdn_tree_recurrent_exact. Grid (2, Hv) x 256 for both numerics (32 state registers per thread):
//   kWarps == 8: per-node body == qw4_gdn_recurrent<8, true> row body with r := node (eager launcher default);
//   kWarps == 4: per-node body == qw4_gdn_recurrent<4> numerics in the rg4 layout (STATOR_NO_V11_GDN_FAST rollback).
// The node walk follows plan.gdn_order; the running state lives in registers; gdn_load / gdn_save route it through
// state_base (ping, read only), scratch0 / scratch1 (transient), and the keep node's post-state goes to state_out.
// The slot pointers live in a shared table (block-uniform, re-read after barriers) so no per-slot address stays pinned
// in registers across the node loop. Tape (write_tape): row `node` <- (k, v, g, beta) for EVERY node.
// ---------------------------------------------------------------------------------------------------------------
inline constexpr uint32_t kQw4tSlotOut = 5u; // shared slot-table index of state_out (pong)

template <uint32_t kWarps>
__launch_bounds__(256, 2)
__global__ void qw4_gdn_tree_recurrent_exact(const TreePlan* plan, const uint16_t* qkv, const float* beta, const float* g, const float* state_base, float* state_out, float* scratch0, float* scratch1, uint16_t* out, uint8_t* tape, Qw4GdnParams p) {
    static_assert(QW4_GDN_DK == 128u && QW4_GDN_DV == 128u, "qw4_gdn_tree_recurrent_exact assumes DK == DV == 128");
    static_assert(kWarps == 4u || kWarps == 8u, "kWarps must be 4 or 8");
    __shared__ TreePlan tg_plan;
    __shared__ float*   tg_slot[kQw4tSlotOut + 1u]; // [Base] ping, [Scratch0], [Scratch1], [kQw4tSlotOut] pong
    __shared__ float    tg_k[QW4_GDN_DK];
    __shared__ float    tg_q[QW4_GDN_DK];
    __shared__ float    tg_red[8];
    __shared__ float    tg_part[kWarps][64];

    const uint32_t tid   = threadIdx.x;
    const uint32_t sgi   = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t slice = blockIdx.x;
    const uint32_t j     = blockIdx.y;
    const uint32_t grp   = qw4_maxu(p.hv / p.hk, 1u);
    const uint32_t hk    = j / grp;
    // kWarps == 8: columns vcol, vcol + 1 and K rows sgi * 16 ..; kWarps == 4: column vcol, K rows (tid >> 6) * 32 ..
    const uint32_t vcol  = slice * 64u + (kWarps == 8u ? lane * 2u : (tid & 63u));
    const uint32_t kb    = kWarps == 8u ? sgi * 16u : (tid >> 6) * 32u;
    const uint64_t sbase = uint64_t(j) * QW4_GDN_DK * QW4_GDN_DV;

    qw4t_load_plan(plan, &tg_plan, tid);
    if (tid == 0u) {
        tg_slot[0]                 = nullptr;
        tg_slot[kTreeSlotRegs]     = nullptr;
        tg_slot[kTreeSlotBase]     = const_cast<float*>(state_base); // only ever read through this entry
        tg_slot[kTreeSlotScratch0] = scratch0;
        tg_slot[kTreeSlotScratch1] = scratch1;
        tg_slot[kQw4tSlotOut]      = state_out;
    }
    __syncthreads();
    const uint32_t R = qw4t_rows(tg_plan, p.rows);

    float S[32];
#pragma unroll
    for (uint32_t i = 0u; i < 32u; ++i) {
        S[i] = 0.0f;
    }

    for (uint32_t s = 0u; s < R; ++s) {
        const uint32_t node = qw4_minu(uint32_t(tg_plan.gdn_order[s]), R - 1u);
        const uint32_t ld   = tg_plan.gdn_load[node];
        if (ld >= kQw4tSlotBase && ld <= kQw4tSlotScr1) {
            const float* src = tg_slot[ld];
            if (src != nullptr) {
                qw4t_gdn_load_state<kWarps>(src, sbase, kb, vcol, S);
            }
        } // kTreeSlotRegs: the parent's post-state is still in S

        const uint16_t* row   = qkv + uint64_t(node) * p.qkv_stride;
        const uint16_t* vrow  = row + 2u * p.hk * QW4_GDN_DK + j * QW4_GDN_DV;
        const uint16_t  kbits = tid < QW4_GDN_DK ? row[p.hk * QW4_GDN_DK + hk * QW4_GDN_DK + tid] : uint16_t(0u);
        const uint16_t  qbits = tid < QW4_GDN_DK ? row[hk * QW4_GDN_DK + tid] : uint16_t(0u);
        // khat / qhat (both numerics: first 128 threads, ((r0 + r1) + r2) + r3 of warps 0..3 == block_sum128).
        qw4t_gdn_load_kq_fused8(qw4_bf2f(kbits), qw4_bf2f(qbits), tg_k, tg_q, tg_red, tid, sgi, lane);
        __syncthreads();

        const float bt   = beta[uint64_t(node) * p.hv + j];
        const float gt   = g[uint64_t(node) * p.hv + j];
        uint8_t*    trow = p.write_tape != 0u ? tape + uint64_t(node) * p.tape_row_bytes : nullptr;
        if constexpr (kWarps == 8u) {
            uint16_t vbits0;
            uint16_t vbits1;
            qw4t_load_bf16_pair(vrow + vcol, vbits0, vbits1);
            qw4t_gdn_update2<8u>(S, S + 16, tg_k, kb, qw4_bf2f(vbits0), qw4_bf2f(vbits1), bt, expf(gt), tg_part, sgi,
                                 lane);
            if (p.write_out != 0u) { // block-uniform
                float acc0 = 0.0f;
                float acc1 = 0.0f;
#pragma unroll
                for (uint32_t i = 0u; i < 16u; ++i) {
                    const float qh = tg_q[kb + i];
                    acc0 = fmaf(S[i], qh, acc0);
                    acc1 = fmaf(S[16u + i], qh, acc1);
                }
                tg_part[sgi][lane]       = acc0;
                tg_part[sgi][32u + lane] = acc1;
                __syncthreads();
                if (sgi == 0u) {
                    const float p01_0 = __fadd_rn(tg_part[0][lane], tg_part[1][lane]);
                    const float p23_0 = __fadd_rn(tg_part[2][lane], tg_part[3][lane]);
                    const float p45_0 = __fadd_rn(tg_part[4][lane], tg_part[5][lane]);
                    const float p67_0 = __fadd_rn(tg_part[6][lane], tg_part[7][lane]);
                    const float o0    = __fadd_rn(__fadd_rn(p01_0, p23_0), __fadd_rn(p45_0, p67_0));
                    const float p01_1 = __fadd_rn(tg_part[0][32u + lane], tg_part[1][32u + lane]);
                    const float p23_1 = __fadd_rn(tg_part[2][32u + lane], tg_part[3][32u + lane]);
                    const float p45_1 = __fadd_rn(tg_part[4][32u + lane], tg_part[5][32u + lane]);
                    const float p67_1 = __fadd_rn(tg_part[6][32u + lane], tg_part[7][32u + lane]);
                    const float o1    = __fadd_rn(__fadd_rn(p01_1, p23_1), __fadd_rn(p45_1, p67_1));
                    qw4t_store_bf16_pair(out + (uint64_t(node) * p.hv + j) * QW4_GDN_DV + vcol, qw4_f2bf(o0),
                                         qw4_f2bf(o1));
                }
            }
            if (p.write_tape != 0u && sgi == 0u) {
                uint16_t* tv = reinterpret_cast<uint16_t*>(trow + qw4t_tape_v_off(p.hk)) + j * QW4_GDN_DV + vcol;
                qw4t_store_bf16_pair(tv, vbits0, vbits1);
                if ((j % grp) == 0u) {
                    uint16_t k0;
                    uint16_t k1;
                    qw4t_load_bf16_pair(row + p.hk * QW4_GDN_DK + hk * QW4_GDN_DK + vcol, k0, k1);
                    qw4t_store_bf16_pair(reinterpret_cast<uint16_t*>(trow) + hk * QW4_GDN_DK + vcol, k0, k1);
                }
            }
        } else {
            const uint16_t vbits = vrow[vcol];
            qw4t_gdn_update_rg4(S, tg_k, kb, qw4_bf2f(vbits), bt, expf(gt), tg_part, tid);
            if (p.write_out != 0u) { // block-uniform
                float acc = 0.0f;
#pragma unroll
                for (uint32_t i = 0u; i < 32u; ++i) {
                    acc = fmaf(S[i], tg_q[kb + i], acc);
                }
                tg_part[tid >> 6][tid & 63u] = acc;
                __syncthreads();
                if (tid < 64u) {
                    const float o = __fadd_rn(__fadd_rn(__fadd_rn(tg_part[0][tid], tg_part[1][tid]), tg_part[2][tid]),
                                              tg_part[3][tid]);
                    out[(uint64_t(node) * p.hv + j) * QW4_GDN_DV + vcol] = qw4_f2bf(o);
                }
            }
            if (p.write_tape != 0u && tid < 64u) {
                reinterpret_cast<uint16_t*>(trow + qw4t_tape_v_off(p.hk))[j * QW4_GDN_DV + vcol] = vbits;
                if ((j % grp) == 0u) {
                    reinterpret_cast<uint16_t*>(trow)[hk * QW4_GDN_DK + vcol] = row[p.hk * QW4_GDN_DK + hk * QW4_GDN_DK + vcol];
                }
            }
        }
        if (p.write_tape != 0u && slice == 0u && tid == 0u) {
            reinterpret_cast<float*>(trow + qw4t_tape_g_off(p.hk, p.hv))[j] = gt;
            reinterpret_cast<float*>(trow + qw4t_tape_b_off(p.hk, p.hv))[j] = bt;
        }

        const uint32_t sv = tg_plan.gdn_save[node];
        if (sv == kQw4tSlotScr0 || sv == kQw4tSlotScr1) {
            float* dst = tg_slot[sv];
            if (dst != nullptr) {
                qw4t_gdn_store_state<kWarps>(dst, sbase, kb, vcol, S);
            }
        }
        if (int32_t(node) == tg_plan.keep_node) {
            qw4t_gdn_store_state<kWarps>(tg_slot[kQw4tSlotOut], sbase, kb, vcol, S);
        }
        if (s + 1u < R) {
            __syncthreads();
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_gdn_tree_commit_exact. Grid (2, Hv) x 256. Per-row body == qw4_gdn_replay<kWarps> (kWarps == 4 in the rg4
// layout, see qw4t_gdn_update_rg4) over the tape rows of the root-to-win chain, from ping into pong. Early exit (pong
// untouched) when win == keep_node or invalid. khat: first 128 threads, same order as qw4_gdn_load_k<4> / <8>.
// ---------------------------------------------------------------------------------------------------------------
template <uint32_t kWarps>
__launch_bounds__(256, 2)
__global__ void qw4_gdn_tree_commit_exact(const TreePlan* plan, const TreeVerdict* verdict, const uint8_t* tape, const float* state_base, float* state_out, Qw4GdnParams p) {
    static_assert(QW4_GDN_DK == 128u && QW4_GDN_DV == 128u, "qw4_gdn_tree_commit_exact assumes DK == DV == 128");
    static_assert(kWarps == 4u || kWarps == 8u, "kWarps must be 4 or 8");
    __shared__ TreePlan tg_plan;
    __shared__ uint32_t tg_path[kTreeMaxNodes];
    __shared__ float    tg_k[QW4_GDN_DK];
    __shared__ float    tg_red[4];
    __shared__ float    tg_part[kWarps][64];

    const uint32_t tid   = threadIdx.x;
    const uint32_t sgi   = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t slice = blockIdx.x;
    const uint32_t j     = blockIdx.y;
    const uint32_t hk    = j / qw4_maxu(p.hv / p.hk, 1u);
    const uint32_t vcol  = slice * 64u + (kWarps == 8u ? lane * 2u : (tid & 63u));
    const uint32_t kb    = kWarps == 8u ? sgi * 16u : (tid >> 6) * 32u;
    const uint64_t sbase = uint64_t(j) * QW4_GDN_DK * QW4_GDN_DV;

    qw4t_load_plan(plan, &tg_plan, tid);
    __syncthreads();
    const uint32_t R   = qw4t_rows(tg_plan, p.rows);
    const int32_t  win = verdict->win_end_node;
    if (win < 0 || uint32_t(win) >= R || win == tg_plan.keep_node) {
        return; // block-uniform: pong already holds win's post-state (or the verdict is invalid)
    }
    if (tid < kTreeMaxNodes) {
        tg_path[tid] = qw4t_nth_bit(tg_plan.anc_mask[win], tid);
    }
    __syncthreads();
    const uint32_t n = uint32_t(tg_plan.depth[win]) + 1u;

    float S[32];
    qw4t_gdn_load_state<kWarps>(state_base, sbase, kb, vcol, S);
    for (uint32_t r = 0u; r < n; ++r) {
        const uint8_t*  trow  = tape + uint64_t(tg_path[r]) * p.tape_row_bytes;
        const uint16_t* tvrow = reinterpret_cast<const uint16_t*>(trow + qw4t_tape_v_off(p.hk)) + j * QW4_GDN_DV;
        const uint16_t  kbits = tid < QW4_GDN_DK ? reinterpret_cast<const uint16_t*>(trow)[hk * QW4_GDN_DK + tid] : uint16_t(0u);
        const float     gt    = reinterpret_cast<const float*>(trow + qw4t_tape_g_off(p.hk, p.hv))[j];
        const float     bt    = reinterpret_cast<const float*>(trow + qw4t_tape_b_off(p.hk, p.hv))[j];
        qw4t_gdn_load_k<8u>(qw4_bf2f(kbits), tg_k, tg_red, tid, sgi, lane); // == qw4_gdn_load_k<4> bits as well
        __syncthreads();
        if constexpr (kWarps == 8u) {
            uint16_t vbits0;
            uint16_t vbits1;
            qw4t_load_bf16_pair(tvrow + vcol, vbits0, vbits1);
            qw4t_gdn_update2<8u>(S, S + 16, tg_k, kb, qw4_bf2f(vbits0), qw4_bf2f(vbits1), bt, expf(gt), tg_part, sgi,
                                 lane);
        } else {
            qw4t_gdn_update_rg4(S, tg_k, kb, qw4_bf2f(tvrow[vcol]), bt, expf(gt), tg_part, tid);
        }
        if (r + 1u < n) {
            __syncthreads();
        }
    }
    qw4t_gdn_store_state<kWarps>(state_out, sbase, kb, vcol, S);
}

// ===============================================================================================================
// Verdict
// ===============================================================================================================
__device__ __forceinline__ float qw4t_softcap(float x, float cap) {
    return (cap > 0.0f) ? __fmul_rn(cap, tanhf(x / cap)) : x;
}

__device__ __forceinline__ float qw4t_scaled_logit(float l, const Qw4tVerdictParams& p) {
    return __fmul_rn(qw4t_softcap(l, p.softcap), p.inv_temp);
}

// Comparator (== qw4_better / st_better): NaN loses; both NaN -> lower id; larger wins; ties -> lower id.
__device__ __forceinline__ bool qw4t_better(float va, uint32_t ia, float vb, uint32_t ib) {
    const bool na = qw4_isnan(va);
    const bool nb = qw4_isnan(vb);
    if (na != nb) {
        return !na;
    }
    if (na) {
        return ia < ib;
    }
    if (va != vb) {
        return va > vb;
    }
    return ia < ib;
}

// 1024-thread block argmax (fixed order). tv / ti hold 33 entries. 3 barriers.
__device__ __forceinline__ void qw4t_block_argmax(float& bv, uint32_t& bi, float* tv, uint32_t* ti, uint32_t tid,
                                                  uint32_t sg) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float    ov = __shfl_xor_sync(kQw4FullMask, bv, off);
        const uint32_t oi = __shfl_xor_sync(kQw4FullMask, bi, off);
        if (qw4t_better(ov, oi, bv, bi)) {
            bv = ov;
            bi = oi;
        }
    }
    if ((tid & 31u) == 0u) {
        tv[sg] = bv;
        ti[sg] = bi;
    }
    __syncthreads();
    if (tid == 0u) {
        float    wv = tv[0];
        uint32_t wi = ti[0];
        for (uint32_t i = 1u; i < 32u; ++i) {
            if (qw4t_better(tv[i], ti[i], wv, wi)) {
                wv = tv[i];
                wi = ti[i];
            }
        }
        tv[32] = wv;
        ti[32] = wi;
    }
    __syncthreads();
    bv = tv[32];
    bi = ti[32];
    __syncthreads();
}

// Greedy id of a row: comparator argmax over softcap(l), ids < vocab (all-NaN row -> id 0).
__device__ __forceinline__ uint32_t qw4t_row_argmax(const float* row, const Qw4tVerdictParams& p, float* tv,
                                                    uint32_t* ti, uint32_t tid, uint32_t sg) {
    float    bv = qw4_qnan();
    uint32_t bi = 0xFFFFFFFFu;
    for (uint32_t i = tid; i < p.vocab; i += kQw4tVerdictThreads) {
        const float v = qw4t_softcap(row[i], p.softcap);
        if (qw4t_better(v, i, bv, bi)) {
            bv = v;
            bi = i;
        }
    }
    qw4t_block_argmax(bv, bi, tv, ti, tid, sg);
    return bi == 0xFFFFFFFFu ? 0u : bi;
}

// Row softmax statistics (max, fixed-order sum of exp(z - max)) of z = softcap(l) * inv_temp. 4 barriers.
__device__ __forceinline__ float2 qw4t_row_stats(const float* row, const Qw4tVerdictParams& p, float* red, uint32_t tid,
                                                 uint32_t sg, uint32_t lane) {
    float m = -qw4_inf();
    for (uint32_t i = tid; i < p.vocab; i += kQw4tVerdictThreads) {
        const float l = row[i];
        if (!qw4_isnan(l)) {
            m = fmaxf(m, qw4t_scaled_logit(l, p));
        }
    }
    m = qw4_warp_max(m);
    if (lane == 0u) {
        red[sg] = m;
    }
    __syncthreads();
    float gm = red[0];
    for (uint32_t i = 1u; i < 32u; ++i) {
        gm = fmaxf(gm, red[i]);
    }
    __syncthreads();
    float s = 0.0f;
    if (gm > -qw4_inf() && gm < qw4_inf()) { // block-uniform
        for (uint32_t i = tid; i < p.vocab; i += kQw4tVerdictThreads) {
            const float l = row[i];
            if (!qw4_isnan(l)) {
                s = __fadd_rn(s, expf(__fsub_rn(qw4t_scaled_logit(l, p), gm)));
            }
        }
    }
    s = qw4_warp_sum(s);
    if (lane == 0u) {
        red[sg] = s;
    }
    __syncthreads();
    float gs = 0.0f;
    for (uint32_t i = 0u; i < 32u; ++i) {
        gs = __fadd_rn(gs, red[i]);
    }
    __syncthreads();
    return make_float2(gm, gs);
}

// qw4_tree_verdict_exact. Grid n_seq x 1024. Every control decision is block-uniform (shared plan, broadcast
// reductions, identical per-thread expressions on identical global operands, counter-based Philox).
__launch_bounds__(1024)
__global__ void qw4_tree_verdict_exact(const TreePlan* plans, const float* logits, const int32_t* target_argmax, TreeVerdict* verdicts, Qw4tVerdictParams p) {
    __shared__ TreePlan tg_plan;
    __shared__ float    tg_red[32];
    __shared__ float    tg_tv[33];
    __shared__ uint32_t tg_ti[33];
    __shared__ int32_t  tg_ctok[kTreeMaxNodes]; // tokens of cur's children (-1 elsewhere): the residual exclusion set

    const uint32_t b    = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t sg   = tid >> 5;
    const uint32_t lane = tid & 31u;
    qw4t_load_plan(plans + uint64_t(b) * p.plan_seq_stride, &tg_plan, tid);
    __syncthreads();
    const uint32_t R       = qw4t_rows(tg_plan, p.rows);
    const float*   lseq    = logits + uint64_t(b) * p.logit_seq_stride;
    const uint2    key     = make_uint2(p.seed_lo, p.seed_hi);
    const uint32_t ctr_seq = b << 4;

    uint32_t cur   = 0u;
    int32_t  bonus = kTreeVerdictPad;
    for (uint32_t it = 0u; it < kTreeMaxNodes; ++it) { // each pass advances one depth or terminates
        const float* row  = lseq + uint64_t(cur) * p.logit_stride;
        int32_t      next = -1;
        bool         done = false;
        float2       st   = make_float2(0.0f, 0.0f);
        bool         point_mass = true; // T = 0, or a degenerate T > 0 row (point mass at the greedy id)
        if (p.greedy == 0u) {
            st         = qw4t_row_stats(row, p, tg_red, tid, sg, lane);
            point_mass = !(st.x > -qw4_inf() && st.x < qw4_inf() && st.y > 0.0f);
        }
        if (point_mass) {
            const int32_t gtok = (p.greedy != 0u && p.has_argmax != 0u)
                                     ? target_argmax[uint64_t(b) * kTreeMaxNodes + cur]
                                     : int32_t(qw4t_row_argmax(row, p, tg_tv, tg_ti, tid, sg));
            for (uint32_t c = cur + 1u; c < R; ++c) {
                if (uint32_t(int32_t(tg_plan.parent[c])) == cur && tg_plan.token_ids[c] == gtok) {
                    next = int32_t(c); // lowest-index match
                    break;
                }
            }
            if (next < 0) {
                bonus = gtok;
                done  = true;
            }
        } else {
            // Sequential point-mass rejection over cur's children (ascending index).
            float excl      = 0.0f; // sum of e over the already-rejected (excluded) sibling tokens
            bool  had_child = false;
            for (uint32_t c = cur + 1u; c < R; ++c) {
                if (uint32_t(int32_t(tg_plan.parent[c])) != cur) {
                    continue;
                }
                had_child       = true;
                const int32_t x = tg_plan.token_ids[c];
                if (x < 0 || uint32_t(x) >= p.vocab) {
                    continue; // p(x) = 0: rejected, nothing to exclude
                }
                bool dup = false;
                for (uint32_t c2 = cur + 1u; c2 < c; ++c2) {
                    dup = dup || (uint32_t(int32_t(tg_plan.parent[c2])) == cur && tg_plan.token_ids[c2] == x);
                }
                if (dup) {
                    continue; // already excluded: residual probability 0
                }
                const float lx  = row[x];
                const float ex  = qw4_isnan(lx) ? 0.0f : expf(__fsub_rn(qw4t_scaled_logit(lx, p), st.x));
                const float den = __fsub_rn(st.y, excl);
                bool        acc = false;
                if (ex > 0.0f && den > 0.0f) {
                    const float pr = ex / den;
                    const float u  = qw4_u01(qw4_philox4x32_10(make_uint4(0u, p.offset, ctr_seq | c, kQw4tTagAccept), key).x);
                    acc            = (pr >= 1.0f) || (u < pr);
                }
                if (acc) {
                    next = int32_t(c);
                    break;
                }
                excl = __fadd_rn(excl, ex);
            }
            if (next < 0) {
                // Residual (or leaf bonus): Gumbel-max of z over the non-excluded tokens == renormalised residual.
                if (tid < kTreeMaxNodes) {
                    tg_ctok[tid] = (tid > cur && tid < R && uint32_t(int32_t(tg_plan.parent[tid])) == cur)
                                       ? tg_plan.token_ids[tid]
                                       : kTreeVerdictPad;
                }
                __syncthreads();
                const uint32_t tag = had_child ? kQw4tTagResid : kQw4tTagBonus;
                float          bv  = -qw4_inf();
                uint32_t       bi  = 0xFFFFFFFFu;
                for (uint32_t i = tid; i < p.vocab; i += kQw4tVerdictThreads) {
                    const float l = row[i];
                    if (qw4_isnan(l)) {
                        continue;
                    }
                    bool excluded = false;
#pragma unroll
                    for (uint32_t k = 0u; k < kTreeMaxNodes; ++k) {
                        excluded = excluded || (tg_ctok[k] == int32_t(i));
                    }
                    const float z = qw4t_scaled_logit(l, p);
                    if (excluded || z == -qw4_inf()) {
                        continue;
                    }
                    const uint32_t xr = qw4_philox4x32_10(make_uint4(i, p.offset, ctr_seq | cur, tag), key).x;
                    const float    v  = __fadd_rn(z, qw4_gumbel(xr));
                    if (qw4t_better(v, i, bv, bi)) {
                        bv = v;
                        bi = i;
                    }
                }
                qw4t_block_argmax(bv, bi, tg_tv, tg_ti, tid, sg);
                if (bi == 0xFFFFFFFFu) { // block-uniform: empty residual (float edge) -> sample p itself, same noise
                    for (uint32_t i = tid; i < p.vocab; i += kQw4tVerdictThreads) {
                        const float l = row[i];
                        if (qw4_isnan(l)) {
                            continue;
                        }
                        const float z = qw4t_scaled_logit(l, p);
                        if (z == -qw4_inf()) {
                            continue;
                        }
                        const uint32_t xr = qw4_philox4x32_10(make_uint4(i, p.offset, ctr_seq | cur, tag), key).x;
                        const float    v  = __fadd_rn(z, qw4_gumbel(xr));
                        if (qw4t_better(v, i, bv, bi)) {
                            bv = v;
                            bi = i;
                        }
                    }
                    qw4t_block_argmax(bv, bi, tg_tv, tg_ti, tid, sg);
                }
                bonus = bi == 0xFFFFFFFFu ? int32_t(qw4t_row_argmax(row, p, tg_tv, tg_ti, tid, sg)) : int32_t(bi);
                done  = true;
            }
        }
        if (done) {
            break;
        }
        cur = uint32_t(next);
    }

    if (tid == 0u) {
        TreeVerdict*   v    = verdicts + b;
        const uint32_t m    = tg_plan.depth[cur];
        const uint32_t mask = tg_plan.anc_mask[cur];
        v->win_end_node    = int32_t(cur);
        v->accepted_drafts = int32_t(m);
        v->emitted_count   = int32_t(m + 1u);
        v->bonus_tok       = bonus;
#pragma unroll
        for (uint32_t d = 0u; d < kTreeMaxNodes; ++d) {
            v->node_ids[d] = d <= m ? int32_t(qw4t_nth_bit(mask, d)) : kTreeVerdictPad;
            int32_t tok    = kTreeVerdictPad;
            if (d < m) {
                tok = tg_plan.token_ids[qw4t_nth_bit(mask, d + 1u)];
            } else if (d == m) {
                tok = bonus;
            }
            v->tokens[d] = tok;
        }
    }
}

} // namespace stator::qwen4::detail

// ===================================================================================================================
// Host dispatchers
// ===================================================================================================================
namespace stator::qwen4 {

namespace {

Status tree_bad(const char* msg) {
    return Status::Err(ErrorCode::InvalidArgument, std::string("tree_spec: ") + msg);
}

Status tree_cuda(cudaError_t e, const char* what) {
    return Status::Err(ErrorCode::BackendError, std::string(what) + ": " + cudaGetErrorString(e));
}

bool tree_has(const BufferView& v, uint64_t bytes, uint64_t align) noexcept {
    return v.valid() && v.size >= bytes && (v.dev_addr % align) == 0u;
}

bool tree_overlap(const BufferView& a, const BufferView& b) noexcept {
    return a.valid() && b.valid() && a.dev_addr < b.dev_addr + b.size && b.dev_addr < a.dev_addr + a.size;
}

cudaStream_t tree_raw(CudaStream& s) noexcept {
    return static_cast<cudaStream_t>(s.raw_stream());
}

uint32_t tree_or(uint32_t v, uint32_t d) noexcept {
    return v != 0u ? v : d;
}

// Bytes spanned by [rows, heads, width] elements with the given strides (elements).
uint64_t tree_span(uint32_t rows, uint32_t row_stride, uint32_t heads, uint32_t head_stride, uint32_t width,
                   uint32_t elem) noexcept {
    if (rows == 0u || heads == 0u) {
        return 0u;
    }
    return (uint64_t(rows - 1u) * row_stride + uint64_t(heads - 1u) * head_stride + width) * elem;
}

// Same live semantics as the GDN launcher's STATOR_NO_V11_GDN_FAST check (set, non-empty, != "0").
bool tree_gdn_fast_disabled() noexcept {
    const char* v = std::getenv("STATOR_NO_V11_GDN_FAST");
    return v != nullptr && v[0] != '\0' && !(v[0] == '0' && v[1] == '\0');
}

Status tree_launch_result(const char* what) {
    const cudaError_t e = cudaGetLastError();
    return e == cudaSuccess ? Status::Ok() : tree_cuda(e, what);
}

bool tree_plan_view_ok(const BufferView& plan, uint64_t count) noexcept {
    return tree_has(plan, count * sizeof(TreePlan), 4u);
}

template <typename K>
void tree_probe(K* kernel, const char* name, TreeKernelAttr* out, uint32_t capacity, uint32_t* n, cudaError_t* err) {
    cudaFuncAttributes fa{};
    const cudaError_t  e = cudaFuncGetAttributes(&fa, kernel);
    if (e != cudaSuccess) {
        (void)cudaGetLastError();
        if (*err == cudaSuccess) {
            *err = e;
        }
        return;
    }
    if (*n < capacity) {
        TreeKernelAttr& a = out[*n];
        a.name            = name;
        a.num_regs        = fa.numRegs;
        a.local_bytes     = static_cast<uint64_t>(fa.localSizeBytes);
        a.shared_bytes    = static_cast<uint64_t>(fa.sharedSizeBytes);
        a.max_threads     = fa.maxThreadsPerBlock;
    }
    ++*n;
}

} // namespace

Status dispatch_qsa_tree_attn(CudaStream& stream, const TreeAttnArgs& a) {
    if (a.rows == 0u || a.rows > kTreeMaxNodes) return tree_bad("attn: rows must be 1..8");
    if (a.heads == 0u || a.hk == 0u || (a.heads % a.hk) != 0u) return tree_bad("attn: bad head geometry");
    if (a.head_dim < 32u || a.head_dim > QW4_ATTN_MAX_HEAD_DIM || (a.head_dim % 32u) != 0u) {
        return tree_bad("attn: head_dim must be a multiple of 32 in [32, 256]");
    }
    if (a.page_tokens == 0u) return tree_bad("attn: page_tokens must be > 0");
    if (!tree_plan_view_ok(a.plan, 1u)) return tree_bad("attn: plan view");
    const uint32_t qhs = tree_or(a.q_head_stride, a.head_dim);
    const uint32_t ghs = tree_or(a.g_head_stride, a.head_dim);
    const uint32_t ohs = tree_or(a.o_head_stride, a.head_dim);
    const uint32_t qrs = tree_or(a.q_row_stride, a.heads * qhs);
    const uint32_t grs = tree_or(a.g_row_stride, a.heads * ghs);
    const uint32_t ors = tree_or(a.o_row_stride, a.heads * ohs);
    if (!tree_has(a.q, tree_span(a.rows, qrs, a.heads, qhs, a.head_dim, 2u), 2u) ||
        !tree_has(a.gate, tree_span(a.rows, grs, a.heads, ghs, a.head_dim, 2u), 2u) ||
        !tree_has(a.out, tree_span(a.rows, ors, a.heads, ohs, a.head_dim, 2u), 2u) || !a.k_pool.valid() ||
        !a.v_pool.valid()) {
        return tree_bad("attn: q / gate / out view too small or pools missing");
    }
    const uint64_t last_pos = uint64_t(a.kv_len) + a.rows - 1u;
    if (last_pos > 0xFFFFFFF0ull || !tree_has(a.page_table, (last_pos / a.page_tokens + 1u) * 4u, 4u)) {
        return tree_bad("attn: page_table must cover kv_len + rows - 1");
    }
    if (a.sparse && (a.sel_stride == 0u || !tree_has(a.sel, uint64_t(a.rows) * a.sel_stride * 4u, 4u) ||
                     !tree_has(a.sel_count, uint64_t(a.rows) * 4u, 4u))) {
        return tree_bad("attn: sparse needs per-row sel / sel_count");
    }
    const bool vec16 = a.head_dim == 256u && (a.q.dev_addr & 15u) == 0u && (qrs & 7u) == 0u && (qhs & 7u) == 0u &&
                       (a.k_pool.dev_addr & 15u) == 0u && (a.v_pool.dev_addr & 15u) == 0u;
    bool use16 = false;
    switch (a.variant) {
    case TreeAttnVariant::Auto: use16 = vec16; break;
    case TreeAttnVariant::Streams8: use16 = false; break;
    case TreeAttnVariant::Streams16:
        if (!vec16) return tree_bad("attn: Streams16 needs head_dim 256 and 16 B aligned q / pools / strides");
        use16 = true;
        break;
    default: return tree_bad("attn: unknown variant");
    }
    Qw4AttnParams p{};
    p.rows          = a.rows;
    p.pos0          = a.kv_len;
    p.heads         = a.heads;
    p.hk            = a.hk;
    p.head_dim      = a.head_dim;
    p.page_tokens   = a.page_tokens;
    p.q_row_stride  = qrs;
    p.q_head_stride = qhs;
    p.g_row_stride  = grs;
    p.g_head_stride = ghs;
    p.o_row_stride  = ors;
    p.o_head_stride = ohs;
    p.sparse        = a.sparse ? 1u : 0u;
    p.sel_stride    = a.sel_stride;
    p.scale         = a.scale > 0.0f ? a.scale : 1.0f / std::sqrt(static_cast<float>(a.head_dim));
    const auto* plan = a.plan.dev_ptr<const TreePlan>();
    const auto* sel  = a.sparse ? a.sel.dev_ptr<const int32_t>() : nullptr;
    const auto* selc = a.sparse ? a.sel_count.dev_ptr<const uint32_t>() : nullptr;
    if (use16) {
        detail::qw4_qsa_tree_attn_exact<16u><<<dim3(a.heads, a.rows), dim3(512), 0, tree_raw(stream)>>>(
            plan, a.q.dev_ptr<const uint16_t>(), a.gate.dev_ptr<const uint16_t>(), a.k_pool.dev_ptr<const uint16_t>(),
            a.v_pool.dev_ptr<const uint16_t>(), a.page_table.dev_ptr<const int32_t>(), sel, selc,
            a.out.dev_ptr<uint16_t>(), p);
    } else {
        detail::qw4_qsa_tree_attn_exact<8u><<<dim3(a.heads, a.rows), dim3(256), 0, tree_raw(stream)>>>(
            plan, a.q.dev_ptr<const uint16_t>(), a.gate.dev_ptr<const uint16_t>(), a.k_pool.dev_ptr<const uint16_t>(),
            a.v_pool.dev_ptr<const uint16_t>(), a.page_table.dev_ptr<const int32_t>(), sel, selc,
            a.out.dev_ptr<uint16_t>(), p);
    }
    return tree_launch_result("qw4_qsa_tree_attn_exact");
}

Status dispatch_gdn_tree_conv(CudaStream& stream, const TreeGdnConvArgs& a) {
    if (a.rows == 0u || a.rows > kTreeMaxNodes || a.channels == 0u) return tree_bad("conv: rows 1..8, channels > 0");
    if (!tree_plan_view_ok(a.plan, 1u)) return tree_bad("conv: plan view");
    const uint32_t xs = tree_or(a.x_stride, a.channels);
    const uint32_t ys = tree_or(a.y_stride, a.channels);
    if (xs < a.channels || ys < a.channels) return tree_bad("conv: strides must be >= channels");
    if (!tree_has(a.mixed, (uint64_t(a.rows - 1u) * xs + a.channels) * 2u, 2u) ||
        !tree_has(a.state_in, uint64_t(QW4_GDN_CONV_K - 1u) * a.channels * 2u, 2u) ||
        !tree_has(a.w, uint64_t(a.channels) * QW4_GDN_CONV_K * 2u, 2u) ||
        !tree_has(a.y, (uint64_t(a.rows - 1u) * ys + a.channels) * 2u, 2u)) {
        return tree_bad("conv: view too small");
    }
    if (a.write_tape && (a.tape_row_bytes == 0u || (a.tape_mixed_off & 1u) != 0u ||
                         uint64_t(a.tape_mixed_off) + uint64_t(a.channels) * 2u > a.tape_row_bytes ||
                         !tree_has(a.tape, uint64_t(a.rows) * a.tape_row_bytes, 2u))) {
        return tree_bad("conv: tape view / layout");
    }
    Qw4GdnConvParams p{};
    p.rows           = a.rows;
    p.channels       = a.channels;
    p.x_stride       = xs;
    p.y_stride       = ys;
    p.write_tape     = a.write_tape ? 1u : 0u;
    p.tape_row_bytes = a.tape_row_bytes;
    p.tape_mixed_off = a.tape_mixed_off;
    detail::qw4_gdn_tree_conv_exact<<<dim3(detail::qw4_ceil_div(a.channels, 256u), a.rows), dim3(256), 0,
                                      tree_raw(stream)>>>(
        a.plan.dev_ptr<const TreePlan>(), a.mixed.dev_ptr<const uint16_t>(), a.state_in.dev_ptr<const uint16_t>(),
        a.w.dev_ptr<const uint16_t>(), a.y.dev_ptr<uint16_t>(), a.write_tape ? a.tape.dev_ptr<uint8_t>() : nullptr, p);
    return tree_launch_result("qw4_gdn_tree_conv_exact");
}

Status dispatch_gdn_tree_conv_commit(CudaStream& stream, const TreeGdnConvCommitArgs& a) {
    if (a.rows == 0u || a.rows > kTreeMaxNodes || a.channels == 0u) return tree_bad("conv_commit: rows 1..8");
    if (!tree_plan_view_ok(a.plan, 1u) || !tree_has(a.verdict, sizeof(TreeVerdict), 4u)) {
        return tree_bad("conv_commit: plan / verdict view");
    }
    const uint64_t sbytes = uint64_t(QW4_GDN_CONV_K - 1u) * a.channels * 2u;
    if (!tree_has(a.old_state, sbytes, 2u) || !tree_has(a.new_state, sbytes, 2u) ||
        tree_overlap(a.old_state.slice(0, sbytes), a.new_state.slice(0, sbytes))) {
        return tree_bad("conv_commit: old / new state views (must not alias)");
    }
    if ((a.src_off_bytes & 1u) != 0u || (a.src_row_bytes & 1u) != 0u ||
        !tree_has(a.src_rows, uint64_t(a.rows - 1u) * a.src_row_bytes + a.src_off_bytes + uint64_t(a.channels) * 2u,
                  2u)) {
        return tree_bad("conv_commit: src rows view / layout");
    }
    detail::Qw4tConvCommitParams p{a.channels, a.rows, a.src_row_bytes, a.src_off_bytes};
    detail::qw4_gdn_tree_conv_commit_exact<<<dim3(detail::qw4_ceil_div(a.channels, 256u), QW4_GDN_CONV_K - 1u),
                                             dim3(256), 0, tree_raw(stream)>>>(
        a.plan.dev_ptr<const TreePlan>(), a.verdict.dev_ptr<const TreeVerdict>(), a.old_state.dev_ptr<const uint16_t>(),
        a.src_rows.dev_ptr<const uint8_t>(), a.new_state.dev_ptr<uint16_t>(), p);
    return tree_launch_result("qw4_gdn_tree_conv_commit_exact");
}

Status dispatch_gdn_tree_recurrent(CudaStream& stream, const TreeGdnArgs& a) {
    if (a.rows == 0u || a.rows > kTreeMaxNodes) return tree_bad("gdn: rows must be 1..8");
    if (a.hv == 0u || a.hk == 0u || (a.hv % a.hk) != 0u) return tree_bad("gdn: hv must be a multiple of hk");
    if (!tree_plan_view_ok(a.plan, 1u)) return tree_bad("gdn: plan view");
    const uint32_t qs = tree_or(a.qkv_stride, 2u * a.hk * QW4_GDN_DK + a.hv * QW4_GDN_DV);
    if (qs < 2u * a.hk * QW4_GDN_DK + a.hv * QW4_GDN_DV) return tree_bad("gdn: qkv_stride too small");
    const uint64_t sbytes = uint64_t(a.hv) * QW4_GDN_DK * QW4_GDN_DV * 4u;
    if (!tree_has(a.qkv, (uint64_t(a.rows - 1u) * qs + 2u * a.hk * QW4_GDN_DK + a.hv * QW4_GDN_DV) * 2u, 2u) ||
        !tree_has(a.beta, uint64_t(a.rows) * a.hv * 4u, 4u) || !tree_has(a.g, uint64_t(a.rows) * a.hv * 4u, 4u) ||
        !tree_has(a.state_base, sbytes, 4u) || !tree_has(a.state_out, sbytes, 4u)) {
        return tree_bad("gdn: qkv / beta / g / state views");
    }
    // Live scratch slots needed by any R-node tree: 0 (R <= 2), 1 (R <= 6), 2 (R <= 8).
    const bool need0 = a.rows >= 3u;
    const bool need1 = a.rows >= 7u;
    if ((need0 && !tree_has(a.scratch0, sbytes, 4u)) || (need1 && !tree_has(a.scratch1, sbytes, 4u))) {
        return tree_bad("gdn: scratch0 needed for rows >= 3, scratch1 for rows >= 7");
    }
    const BufferView base = a.state_base.slice(0, sbytes);
    const BufferView outv = a.state_out.slice(0, sbytes);
    const BufferView s0   = a.scratch0.valid() ? a.scratch0.slice(0, sbytes) : BufferView{};
    const BufferView s1   = a.scratch1.valid() ? a.scratch1.slice(0, sbytes) : BufferView{};
    if (tree_overlap(base, outv) || tree_overlap(base, s0) || tree_overlap(base, s1) || tree_overlap(outv, s0) ||
        tree_overlap(outv, s1) || tree_overlap(s0, s1)) {
        return tree_bad("gdn: ping / pong / scratch slots must be disjoint (ping is never written)");
    }
    if (a.write_out && !tree_has(a.out, uint64_t(a.rows) * a.hv * QW4_GDN_DV * 2u, 2u)) {
        return tree_bad("gdn: out view");
    }
    const uint32_t trb = tree_or(a.tape_row_bytes, gdn_tape_row_bytes(a.hk, a.hv));
    if (a.write_tape && ((trb & 3u) != 0u || trb < (a.hk * QW4_GDN_DK + a.hv * QW4_GDN_DV) * 2u + a.hv * 8u ||
                         !tree_has(a.tape, uint64_t(a.rows) * trb, 4u))) {
        return tree_bad("gdn: tape view / row bytes");
    }
    Qw4GdnParams p{};
    p.rows           = a.rows;
    p.hv             = a.hv;
    p.hk             = a.hk;
    p.qkv_stride     = qs;
    p.write_out      = a.write_out ? 1u : 0u;
    p.write_tape     = a.write_tape ? 1u : 0u;
    p.tape_row_bytes = trb;
    const auto* plan = a.plan.dev_ptr<const TreePlan>();
    float*      sc0  = a.scratch0.valid() ? a.scratch0.dev_ptr<float>() : nullptr;
    float*      sc1  = a.scratch1.valid() ? a.scratch1.dev_ptr<float>() : nullptr;
    uint16_t*   outp = a.write_out ? a.out.dev_ptr<uint16_t>() : nullptr;
    uint8_t*    tape = a.write_tape ? a.tape.dev_ptr<uint8_t>() : nullptr;
    if (tree_gdn_fast_disabled()) {
        detail::qw4_gdn_tree_recurrent_exact<4u><<<dim3(2, a.hv), dim3(256), 0, tree_raw(stream)>>>(
            plan, a.qkv.dev_ptr<const uint16_t>(), a.beta.dev_ptr<const float>(), a.g.dev_ptr<const float>(),
            a.state_base.dev_ptr<const float>(), a.state_out.dev_ptr<float>(), sc0, sc1, outp, tape, p);
    } else {
        detail::qw4_gdn_tree_recurrent_exact<8u><<<dim3(2, a.hv), dim3(256), 0, tree_raw(stream)>>>(
            plan, a.qkv.dev_ptr<const uint16_t>(), a.beta.dev_ptr<const float>(), a.g.dev_ptr<const float>(),
            a.state_base.dev_ptr<const float>(), a.state_out.dev_ptr<float>(), sc0, sc1, outp, tape, p);
    }
    return tree_launch_result("qw4_gdn_tree_recurrent_exact");
}

Status dispatch_gdn_tree_commit(CudaStream& stream, const TreeGdnCommitArgs& a) {
    if (a.rows == 0u || a.rows > kTreeMaxNodes) return tree_bad("gdn_commit: rows must be 1..8");
    if (a.hv == 0u || a.hk == 0u || (a.hv % a.hk) != 0u) return tree_bad("gdn_commit: hv must be a multiple of hk");
    if (!tree_plan_view_ok(a.plan, 1u) || !tree_has(a.verdict, sizeof(TreeVerdict), 4u)) {
        return tree_bad("gdn_commit: plan / verdict view");
    }
    const uint64_t sbytes = uint64_t(a.hv) * QW4_GDN_DK * QW4_GDN_DV * 4u;
    const uint32_t trb    = tree_or(a.tape_row_bytes, gdn_tape_row_bytes(a.hk, a.hv));
    if (!tree_has(a.state_base, sbytes, 4u) || !tree_has(a.state_out, sbytes, 4u) ||
        tree_overlap(a.state_base.slice(0, sbytes), a.state_out.slice(0, sbytes))) {
        return tree_bad("gdn_commit: ping / pong views (must not alias)");
    }
    if ((trb & 3u) != 0u || trb < (a.hk * QW4_GDN_DK + a.hv * QW4_GDN_DV) * 2u + a.hv * 8u ||
        !tree_has(a.tape, uint64_t(a.rows) * trb, 4u)) {
        return tree_bad("gdn_commit: tape view / row bytes");
    }
    Qw4GdnParams p{};
    p.rows           = a.rows;
    p.hv             = a.hv;
    p.hk             = a.hk;
    p.tape_row_bytes = trb;
    const auto* plan = a.plan.dev_ptr<const TreePlan>();
    const auto* verd = a.verdict.dev_ptr<const TreeVerdict>();
    if (tree_gdn_fast_disabled()) {
        detail::qw4_gdn_tree_commit_exact<4u><<<dim3(2, a.hv), dim3(256), 0, tree_raw(stream)>>>(
            plan, verd, a.tape.dev_ptr<const uint8_t>(), a.state_base.dev_ptr<const float>(),
            a.state_out.dev_ptr<float>(), p);
    } else {
        detail::qw4_gdn_tree_commit_exact<8u><<<dim3(2, a.hv), dim3(256), 0, tree_raw(stream)>>>(
            plan, verd, a.tape.dev_ptr<const uint8_t>(), a.state_base.dev_ptr<const float>(),
            a.state_out.dev_ptr<float>(), p);
    }
    return tree_launch_result("qw4_gdn_tree_commit_exact");
}

Status dispatch_tree_kv_compact(CudaStream& stream, const TreeKvCompactArgs& a) {
    if (a.rows == 0u || a.rows > kTreeMaxNodes || a.hk == 0u || a.head_dim == 0u || a.page_tokens == 0u) {
        return tree_bad("kv_compact: bad geometry");
    }
    if (!tree_has(a.verdict, sizeof(TreeVerdict), 4u) || !a.k_pool.valid() || !a.v_pool.valid()) {
        return tree_bad("kv_compact: verdict / pool views");
    }
    const uint64_t last_pos = uint64_t(a.kv_len) + a.rows - 1u;
    if (last_pos > 0xFFFFFFF0ull || !tree_has(a.page_table, (last_pos / a.page_tokens + 1u) * 4u, 4u)) {
        return tree_bad("kv_compact: page_table must cover kv_len + rows - 1");
    }
    Qw4KvAppendParams p{};
    p.rows        = a.rows;
    p.pos0        = a.kv_len;
    p.hk          = a.hk;
    p.head_dim    = a.head_dim;
    p.page_tokens = a.page_tokens;
    const uint32_t w = a.hk * a.head_dim;
    detail::qw4_tree_kv_compact_exact<<<dim3(detail::qw4_ceil_div(w, 256u)), dim3(256), 0, tree_raw(stream)>>>(
        a.verdict.dev_ptr<const TreeVerdict>(), a.k_pool.dev_ptr<uint16_t>(), a.v_pool.dev_ptr<uint16_t>(),
        a.page_table.dev_ptr<const int32_t>(), p);
    return tree_launch_result("qw4_tree_kv_compact_exact");
}

Status dispatch_tree_verdict(CudaStream& stream, const TreeVerdictArgs& a) {
    if (a.rows == 0u || a.rows > kTreeMaxNodes || a.vocab == 0u) return tree_bad("verdict: rows 1..8, vocab > 0");
    if (a.n_seq == 0u || a.n_seq > (1u << 27)) return tree_bad("verdict: n_seq must be 1..2^27");
    const bool greedy = !(a.temperature > 0.0f);
    if (!greedy && !std::isfinite(a.temperature)) return tree_bad("verdict: temperature must be finite");
    const uint32_t ls         = tree_or(a.logit_stride, a.vocab);
    const bool     has_argmax = greedy && a.target_argmax.valid();
    if (ls < a.vocab) return tree_bad("verdict: logit_stride < vocab");
    if (!tree_plan_view_ok(a.plan, uint64_t(a.n_seq - 1u) * a.plan_seq_stride + 1u) ||
        !tree_has(a.verdict, uint64_t(a.n_seq) * sizeof(TreeVerdict), 4u)) {
        return tree_bad("verdict: plan / verdict views");
    }
    if (has_argmax) {
        if (!tree_has(a.target_argmax, (uint64_t(a.n_seq - 1u) * kTreeMaxNodes + a.rows) * 4u, 4u)) {
            return tree_bad("verdict: target_argmax view");
        }
    } else if (!tree_has(a.logits, (uint64_t(a.n_seq - 1u) * a.logit_seq_stride + uint64_t(a.rows - 1u) * ls + a.vocab) * 4u,
                         4u)) {
        return tree_bad("verdict: logits view");
    }
    detail::Qw4tVerdictParams p{};
    p.rows             = a.rows;
    p.vocab            = a.vocab;
    p.logit_stride     = ls;
    p.plan_seq_stride  = a.plan_seq_stride;
    p.logit_seq_stride = a.logit_seq_stride;
    p.inv_temp         = greedy ? 1.0f : 1.0f / a.temperature;
    p.softcap          = a.softcap;
    p.seed_lo          = static_cast<uint32_t>(a.seed & 0xFFFFFFFFull);
    p.seed_hi          = static_cast<uint32_t>(a.seed >> 32);
    p.offset           = a.offset;
    p.greedy           = greedy ? 1u : 0u;
    p.has_argmax       = has_argmax ? 1u : 0u;
    detail::qw4_tree_verdict_exact<<<dim3(a.n_seq), dim3(detail::kQw4tVerdictThreads), 0, tree_raw(stream)>>>(
        a.plan.dev_ptr<const TreePlan>(), a.logits.valid() ? a.logits.dev_ptr<const float>() : nullptr,
        has_argmax ? a.target_argmax.dev_ptr<const int32_t>() : nullptr, a.verdict.dev_ptr<TreeVerdict>(), p);
    return tree_launch_result("qw4_tree_verdict_exact");
}

Status tree_spec_kernel_attrs(TreeKernelAttr* out, uint32_t capacity, uint32_t* count) {
    if (out == nullptr || count == nullptr) return tree_bad("attrs: null output");
    uint32_t    n   = 0u;
    cudaError_t err = cudaSuccess;
    tree_probe(detail::qw4_qsa_tree_attn_exact<8u>, "qw4_qsa_tree_attn_exact<8>", out, capacity, &n, &err);
    tree_probe(detail::qw4_qsa_tree_attn_exact<16u>, "qw4_qsa_tree_attn_exact<16>", out, capacity, &n, &err);
    tree_probe(detail::qw4_gdn_tree_conv_exact, "qw4_gdn_tree_conv_exact", out, capacity, &n, &err);
    tree_probe(detail::qw4_gdn_tree_conv_commit_exact, "qw4_gdn_tree_conv_commit_exact", out, capacity, &n, &err);
    tree_probe(detail::qw4_gdn_tree_recurrent_exact<8u>, "qw4_gdn_tree_recurrent_exact<8>", out, capacity, &n, &err);
    tree_probe(detail::qw4_gdn_tree_recurrent_exact<4u>, "qw4_gdn_tree_recurrent_exact<4>", out, capacity, &n, &err);
    tree_probe(detail::qw4_gdn_tree_commit_exact<8u>, "qw4_gdn_tree_commit_exact<8>", out, capacity, &n, &err);
    tree_probe(detail::qw4_gdn_tree_commit_exact<4u>, "qw4_gdn_tree_commit_exact<4>", out, capacity, &n, &err);
    tree_probe(detail::qw4_tree_kv_compact_exact, "qw4_tree_kv_compact_exact", out, capacity, &n, &err);
    tree_probe(detail::qw4_tree_verdict_exact, "qw4_tree_verdict_exact", out, capacity, &n, &err);
    *count = n;
    if (err != cudaSuccess) return tree_cuda(err, "cudaFuncGetAttributes");
    return n <= capacity ? Status::Ok() : tree_bad("attrs: capacity too small");
}

} // namespace stator::qwen4
