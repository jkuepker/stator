// src/models/qwen4/kernels/qw4_qsa_attn_exact.cu — Qwen4 gated full attention + Sparse QSA indexer (10 layers),
// IEEE-strict (sm_121a). 1:1 port of Metal `shaders/qwen4/qw4_qsa_attn.metal`.
//
// Contract §6.4 indexer keys (MEAN-BEFORE-NORM, GROUP-START RoPE):
//     kbar_g = rA( mean_fp32(k_{4g}, .., k_{4g+3}) )              raw k, ((k0 + k1) + k2) + k3, * 0.25 (exact)
//     khat_g = rope64( k_layernorm(kbar_g) [(1 + w), 128], p = 4g )
//   A group completes at position 4g + 3. Raw k of the current incomplete group lives in a 4-row tail ring
//   (slot = pos % 4). Verify steps never write the tail: compress reads tail rows (pos < pos0) and the step's own
//   rows (pos >= pos0); qw4_qsa_tail_commit writes only accepted rows (rollback = truncation).
// Contract §6.4 score / §6.5 selection:
//     score[t, g] = (sum_{h<4} ReLU(q_{t,h} . khat_g)) / sqrt(128)  for g < cg(t) = (t + 1) / 4, else -inf
//     G_sel = top-min(512, cg) by (score desc, g asc) (exact radix select on FP32 order keys + ordered scan)
//     V(t) = { 4g + o : g in G_sel, o < 4 }  U  { 4 cg + o : 4 cg + o <= t }       (no forced sink / window)
//   Dense regime cg(t) <= 512 <=> t <= 2050: V(t) = {0..t}.
// Contract §6.3 attention: s_j = (q . k_j) * scale over V(t) (paged BF16 KV, 64-bit addressing), FP32 softmax,
//   o = rA(sum p_j v_j), a = rA(o * rA(sigmoid(gate))). GQA: head h reads KV head h / (H / Hk).
//   qw4_attn_decode: online softmax (log2 domain), 8 warps x interleaved positions, fixed combine order
//   => row r of an R-row verify == 1-row decode at pos0 + r (0 ULP). qw4_attn_ref: exact two-pass softmax
//   reference (prefill / parity), any number of rows.

#include "qw4_common.cuh"
#include "qw4_prefill_dispatch.hpp" // prefill::qsa_tail_fast_enabled() (host-only env rollback flag)

namespace stator::qwen4::detail {

inline constexpr float kQw4Log2e      = 1.4426950408889634f;
inline constexpr float kQw4SqrtQsaDim = 11.313708498984761f; // sqrt(128)

// ---------------------------------------------------------------------------------------------------------------
// qw4_qsa_compress. Grid (groups completing in this step) x 128.
// ---------------------------------------------------------------------------------------------------------------
__global__ void qw4_qsa_compress(const uint16_t* k_rows, const uint16_t* tail, const uint16_t* w, const float* inv_freq, uint16_t* pool, Qw4QsaCompressParams p) {
    __shared__ float tg_red[4];
    __shared__ float tg_kn[QW4_QSA_DIM];
    const uint32_t tid  = threadIdx.x;
    const uint32_t sg   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = p.g_lo + blockIdx.x;
    const uint32_t d    = tid;

    float sum = 0.0f;
#pragma unroll
    for (uint32_t i = 0u; i < QW4_QSA_RATIO; ++i) {
        const uint32_t pos = g * QW4_QSA_RATIO + i;
        const uint16_t b   = (pos < p.pos0) ? tail[(pos % QW4_QSA_RATIO) * QW4_QSA_DIM + d]
                                            : k_rows[uint64_t(pos - p.pos0) * p.k_stride + d];
        sum = __fadd_rn(sum, qw4_bf2f(b));
    }
    const float kbar = qw4_rA(__fmul_rn(sum, 0.25f));
    const float ss   = qw4_block_sum128(__fmul_rn(kbar, kbar), tg_red, sg, lane);
    const float rs   = rsqrtf(__fadd_rn(ss / float(QW4_QSA_DIM), p.eps));
    tg_kn[d] = qw4_rA(__fmul_rn(__fmul_rn(kbar, rs), __fadd_rn(1.0f, qw4_bf2f(w[d]))));
    __syncthreads();

    uint16_t* dst = pool + uint64_t(g) * QW4_QSA_DIM;
    if (d < QW4_ROT_PAIRS) {
        const float theta = __fmul_rn(float(g * QW4_QSA_RATIO), inv_freq[d]);
        uint16_t    y1;
        uint16_t    y2;
        qw4_rope_pair(tg_kn[d], tg_kn[d + QW4_ROT_PAIRS], theta, y1, y2);
        dst[d]                 = y1;
        dst[d + QW4_ROT_PAIRS] = y2;
    } else if (d >= QW4_ROT_DIM) {
        dst[d] = qw4_f2bf(tg_kn[d]);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_qsa_tail_commit. Grid 1 x 128.
// v0.17 (p._pad0 != 0, set by launch_qsa_tail_commit unless STATOR_NO_V17_QSA_TAIL_FAST=1): row i lands in ring slot
// (pos0 + i) % 4 and a later row overwrites an earlier one, so only the last min(accepted, 4) rows survive -- they
// cover 4 distinct slots. Starting at accepted - 4 is therefore BITWISE identical (pure 16-bit copies, no float math)
// and turns a 4096-row prompt chunk's 4096 serial dependent stores into 4.
// ---------------------------------------------------------------------------------------------------------------
__global__ void qw4_qsa_tail_commit(const uint16_t* k_rows, uint16_t* tail, Qw4QsaTailParams p) {
    const uint32_t tid = threadIdx.x;
    const uint32_t i0  = (p._pad0 != 0u && p.accepted > QW4_QSA_RATIO) ? (p.accepted - QW4_QSA_RATIO) : 0u;
    for (uint32_t i = i0; i < p.accepted; ++i) {
        const uint32_t pos = p.pos0 + i;
        tail[(pos % QW4_QSA_RATIO) * QW4_QSA_DIM + tid] = k_rows[uint64_t(i) * p.k_stride + tid];
    }
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_qsa_score. Grid (ceil(n_groups / 256), R) x 256.
// ---------------------------------------------------------------------------------------------------------------
__global__ void qw4_qsa_score(const uint16_t* q, const uint16_t* pool, float* scores, Qw4QsaScoreParams p) {
    const uint32_t g = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r = blockIdx.y;
    if (g >= p.n_groups || r >= p.rows) {
        return;
    }
    const uint32_t t     = p.pos0 + r;
    const uint32_t cg    = (t + 1u) / QW4_QSA_RATIO;
    float          score = -qw4_inf();
    if (g < cg) {
        const uint16_t* kg  = pool + uint64_t(g) * QW4_QSA_DIM;
        float           tot = 0.0f;
        for (uint32_t h = 0u; h < p.n_heads; ++h) {
            const uint16_t* qh  = q + uint64_t(r) * p.q_row_stride + uint64_t(h) * p.q_head_stride;
            float           dot = 0.0f;
            for (uint32_t d = 0u; d < QW4_QSA_DIM; ++d) {
                dot = fmaf(qw4_bf2f(qh[d]), qw4_bf2f(kg[d]), dot);
            }
            tot = __fadd_rn(tot, fmaxf(dot, 0.0f));
        }
        score = tot / kQw4SqrtQsaDim;
    }
    scores[uint64_t(r) * p.score_stride + g] = score;
}

// Exclusive block scan over 1024 threads (32 warps). `tot` gets the block total. 3 barriers (block-uniform call).
__device__ __forceinline__ uint32_t qw4_block_excl_scan(uint32_t v, uint32_t* sgt, uint32_t tid, uint32_t sg,
                                                        uint32_t lane, uint32_t& tot) {
    const uint32_t ex = qw4_warp_excl_scan(v, lane);
    if (lane == 31u) {
        sgt[sg] = ex + v;
    }
    __syncthreads();
    if (tid == 0u) {
        uint32_t s = 0u;
        for (uint32_t i = 0u; i < 32u; ++i) {
            const uint32_t t = sgt[i];
            sgt[i] = s;
            s += t;
        }
        sgt[32] = s;
    }
    __syncthreads();
    const uint32_t res = sgt[sg] + ex;
    tot = sgt[32];
    __syncthreads();
    return res;
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_qsa_topk. Exact top-min(budget, cg) by (score desc, g asc); output ascending group ids. Grid R x 1024.
// ---------------------------------------------------------------------------------------------------------------
__launch_bounds__(1024)
__global__ void qw4_qsa_topk(const float* scores, int32_t* sel, uint32_t* sel_count, Qw4QsaTopkParams p) {
    __shared__ uint32_t hist[256];
    __shared__ uint32_t tg_state[2]; // prefix, remaining
    __shared__ uint32_t sgt[33];

    const uint32_t r    = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t sg   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t t    = p.pos0 + r;
    const uint32_t cg   = (t + 1u) / QW4_QSA_RATIO;
    const uint32_t K    = p.budget_groups;
    int32_t*       outp = sel + uint64_t(r) * p.sel_stride;

    if (cg <= K) { // block-uniform
        for (uint32_t g = tid; g < cg; g += 1024u) {
            outp[g] = int32_t(g);
        }
        if (tid == 0u) {
            sel_count[r] = cg;
        }
        return;
    }
    const float* row = scores + uint64_t(r) * p.score_stride;

    if (tid == 0u) {
        tg_state[0] = 0u;
        tg_state[1] = K;
    }
    uint32_t mask = 0u;
    for (uint32_t pass = 0u; pass < 4u; ++pass) {
        const uint32_t shift = 24u - 8u * pass;
        if (tid < 256u) {
            hist[tid] = 0u;
        }
        __syncthreads();
        const uint32_t prefix = tg_state[0];
        for (uint32_t g = tid; g < cg; g += 1024u) {
            const uint32_t key = qw4_order_key(row[g]);
            if ((key & mask) == prefix) {
                atomicAdd(&hist[(key >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();
        if (tid == 0u) {
            const uint32_t rem = tg_state[1];
            uint32_t       cum = 0u;
            for (int32_t b = 255; b >= 0; --b) {
                const uint32_t hb = hist[b];
                if (cum + hb >= rem) {
                    tg_state[0] = prefix | (uint32_t(b) << shift);
                    tg_state[1] = rem - cum;
                    break;
                }
                cum += hb;
            }
        }
        __syncthreads();
        mask |= 0xFFu << shift;
    }
    const uint32_t T       = tg_state[0];
    const uint32_t need_eq = tg_state[1];

    uint32_t run_eq  = 0u;
    uint32_t run_out = 0u;
    for (uint32_t base = 0u; base < cg; base += 1024u) { // block-uniform trip count
        const uint32_t g       = base + tid;
        const uint32_t key     = (g < cg) ? qw4_order_key(row[g]) : 0u;
        const uint32_t is_gt   = (g < cg && key > T) ? 1u : 0u;
        const uint32_t is_eq   = (g < cg && key == T) ? 1u : 0u;
        uint32_t       tot_eq  = 0u;
        const uint32_t eq_rank = run_eq + qw4_block_excl_scan(is_eq, sgt, tid, sg, lane, tot_eq);
        const uint32_t take    = (is_gt != 0u || (is_eq != 0u && eq_rank < need_eq)) ? 1u : 0u;
        uint32_t       tot_take = 0u;
        const uint32_t opos    = run_out + qw4_block_excl_scan(take, sgt, tid, sg, lane, tot_take);
        if (take != 0u) {
            outp[opos] = int32_t(g);
        }
        run_eq += tot_eq;
        run_out += tot_take;
    }
    if (tid == 0u) {
        sel_count[r] = K;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_kv_append. Pool element (page, slot, kvh, d) = ((page * page_tokens + slot) * Hk + kvh) * head_dim + d,
// all in uint64_t. Grid (ceil(Hk * head_dim / 256), R) x 256.
// ---------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ uint64_t qw4_kv_addr(const int32_t* page_table, uint32_t pos, uint32_t page_tokens,
                                                uint32_t hk, uint32_t kvh, uint32_t head_dim) {
    const uint64_t page = uint64_t(uint32_t(page_table[pos / page_tokens]));
    const uint64_t slot = uint64_t(pos % page_tokens);
    return ((page * uint64_t(page_tokens) + slot) * uint64_t(hk) + uint64_t(kvh)) * uint64_t(head_dim);
}

__global__ void qw4_kv_append(const uint16_t* k, const uint16_t* v, const int32_t* page_table, uint16_t* k_pool, uint16_t* v_pool, Qw4KvAppendParams p) {
    const uint32_t e = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r = blockIdx.y;
    if (e >= p.hk * p.head_dim || r >= p.rows) {
        return;
    }
    const uint32_t kvh = e / p.head_dim;
    const uint32_t d   = e % p.head_dim;
    const uint64_t a   = qw4_kv_addr(page_table, p.pos0 + r, p.page_tokens, p.hk, kvh, p.head_dim) + d;
    k_pool[a] = k[uint64_t(r) * p.k_row_stride + e];
    v_pool[a] = v[uint64_t(r) * p.v_row_stride + e];
}

__global__ void qw4_kv_append_vec(const uint16_t* k, const uint16_t* v, const int32_t* page_table, uint16_t* k_pool, uint16_t* v_pool, Qw4KvAppendParams p) {
    const uint32_t w8 = (p.hk * p.head_dim) >> 3;
    const uint32_t e8 = blockIdx.y * blockDim.x + threadIdx.x;
    const uint32_t r  = blockIdx.x * blockDim.y + threadIdx.y;
    if (e8 >= w8 || r >= p.rows) {
        return;
    }
    const uint32_t pos  = p.pos0 + r;
    const uint64_t page = uint64_t(uint32_t(page_table[pos / p.page_tokens]));
    const uint64_t slot = uint64_t(pos % p.page_tokens);
    const uint64_t dst8 = (page * uint64_t(p.page_tokens) + slot) * uint64_t(w8) + uint64_t(e8);
    const uint64_t k8   = uint64_t(r) * uint64_t(p.k_row_stride >> 3) + uint64_t(e8);
    const uint64_t v8   = uint64_t(r) * uint64_t(p.v_row_stride >> 3) + uint64_t(e8);
    reinterpret_cast<uint4*>(k_pool)[dst8] = __ldg(reinterpret_cast<const uint4*>(k) + k8);
    reinterpret_cast<uint4*>(v_pool)[dst8] = __ldg(reinterpret_cast<const uint4*>(v) + v8);
}

// Visible-set enumeration (dense causal or QSA-selected groups + incomplete-group tail).
struct Qw4Visible {
    uint32_t       nvis;
    uint32_t       nsel4;
    uint32_t       tail0;
    const int32_t* selrow;
};

__device__ __forceinline__ Qw4Visible qw4_visible(const Qw4AttnParams& p, const int32_t* sel,
                                                  const uint32_t* sel_count, uint32_t r, uint32_t t) {
    Qw4Visible v;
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

__device__ __forceinline__ uint32_t qw4_visible_pos(const Qw4Visible& v, uint32_t i) {
    if (i < v.nsel4) {
        return uint32_t(v.selrow[i / QW4_QSA_RATIO]) * QW4_QSA_RATIO + (i % QW4_QSA_RATIO);
    }
    return v.tail0 + (i - v.nsel4);
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_attn_decode: online softmax (log2 domain). Grid (H, R) x 256.
// ---------------------------------------------------------------------------------------------------------------
__global__ void qw4_attn_decode(const uint16_t* q, const uint16_t* gate, const uint16_t* k_pool, const uint16_t* v_pool, const int32_t* page_table, const int32_t* sel, const uint32_t* sel_count, uint16_t* out, Qw4AttnParams p) {
    __shared__ float tg_m[8];
    __shared__ float tg_l[8];
    __shared__ float tg_o[8][QW4_ATTN_MAX_HEAD_DIM];

    const uint32_t tid  = threadIdx.x;
    const uint32_t sg   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t h    = blockIdx.x;
    const uint32_t r    = blockIdx.y;
    const uint32_t t    = p.pos0 + r;
    const uint32_t kvh  = h / qw4_maxu(p.heads / p.hk, 1u);
    const uint32_t per  = p.head_dim / 32u;
    const uint16_t* qr  = q + uint64_t(r) * p.q_row_stride + uint64_t(h) * p.q_head_stride;

    float qf[8];
    float o[8];
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        qf[i] = (i < per) ? qw4_bf2f(qr[lane + 32u * i]) : 0.0f;
        o[i]  = 0.0f;
    }
    const float      sl2 = __fmul_rn(p.scale, kQw4Log2e);
    const Qw4Visible vis = qw4_visible(p, sel, sel_count, r, t);

    float m = -qw4_inf();
    float l = 0.0f;
    for (uint32_t i = sg; i < vis.nvis; i += 8u) { // warp-uniform
        const uint32_t pos = qw4_visible_pos(vis, i);
        const uint64_t a   = qw4_kv_addr(page_table, pos, p.page_tokens, p.hk, kvh, p.head_dim);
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
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_attn_ref: exact two-pass softmax reference (same buffers / visible set / addressing as decode).
// Grid (H, rows) x 256.
// ---------------------------------------------------------------------------------------------------------------
__global__ void qw4_attn_ref(const uint16_t* q, const uint16_t* gate, const uint16_t* k_pool, const uint16_t* v_pool, const int32_t* page_table, const int32_t* sel, const uint32_t* sel_count, uint16_t* out, Qw4AttnParams p) {
    __shared__ float tg_m[8];
    __shared__ float tg_l[8];
    __shared__ float tg_o[8][QW4_ATTN_MAX_HEAD_DIM];

    const uint32_t tid  = threadIdx.x;
    const uint32_t sg   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t h    = blockIdx.x;
    const uint32_t r    = blockIdx.y;
    const uint32_t t    = p.pos0 + r;
    const uint32_t kvh  = h / qw4_maxu(p.heads / p.hk, 1u);
    const uint32_t per  = p.head_dim / 32u;
    const uint16_t* qr  = q + uint64_t(r) * p.q_row_stride + uint64_t(h) * p.q_head_stride;
    float qf[8];
    float o[8];
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        qf[i] = (i < per) ? qw4_bf2f(qr[lane + 32u * i]) : 0.0f;
        o[i]  = 0.0f;
    }
    const Qw4Visible vis = qw4_visible(p, sel, sel_count, r, t);

    // Pass 1: exact max of the scaled scores.
    float m = -qw4_inf();
    for (uint32_t i = sg; i < vis.nvis; i += 8u) { // warp-uniform
        const uint64_t a = qw4_kv_addr(page_table, qw4_visible_pos(vis, i), p.page_tokens, p.hk, kvh, p.head_dim);
        float acc = 0.0f;
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            if (e < per) {
                acc = fmaf(qf[e], qw4_bf2f(k_pool[a + lane + 32u * e]), acc);
            }
        }
        m = fmaxf(m, __fmul_rn(qw4_warp_sum(acc), p.scale));
    }
    if (lane == 0u) {
        tg_m[sg] = m;
    }
    __syncthreads();
    float M = tg_m[0];
#pragma unroll
    for (uint32_t s = 1u; s < 8u; ++s) {
        M = fmaxf(M, tg_m[s]);
    }

    // Pass 2: sum of exp and weighted values.
    float l = 0.0f;
    for (uint32_t i = sg; i < vis.nvis; i += 8u) { // warp-uniform
        const uint64_t a = qw4_kv_addr(page_table, qw4_visible_pos(vis, i), p.page_tokens, p.hk, kvh, p.head_dim);
        float acc = 0.0f;
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            if (e < per) {
                acc = fmaf(qf[e], qw4_bf2f(k_pool[a + lane + 32u * e]), acc);
            }
        }
        const float pe = expf(__fsub_rn(__fmul_rn(qw4_warp_sum(acc), p.scale), M));
        l = __fadd_rn(l, pe);
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            if (e < per) {
                o[e] = fmaf(pe, qw4_bf2f(v_pool[a + lane + 32u * e]), o[e]);
            }
        }
    }
    if (lane == 0u) {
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
        float L = 0.0f;
        float O = 0.0f;
#pragma unroll
        for (uint32_t s = 0u; s < 8u; ++s) {
            L = __fadd_rn(L, tg_l[s]);
            O = __fadd_rn(O, tg_o[s][d]);
        }
        const float ov = qw4_rA(O / L);
        const float gv =
            qw4_rA(qw4_sigmoid(qw4_bf2f(gate[uint64_t(r) * p.g_row_stride + uint64_t(h) * p.g_head_stride + d])));
        out[uint64_t(r) * p.o_row_stride + uint64_t(h) * p.o_head_stride + d] = qw4_f2bf(__fmul_rn(ov, gv));
    }
}

// ===============================================================================================================
// Host launchers
// ===============================================================================================================
cudaError_t launch_qsa_compress(cudaStream_t s, const Qw4QsaCompressParams& p, uint32_t n_groups,
                                const uint16_t* k_rows, const uint16_t* tail, const uint16_t* w,
                                const float* inv_freq, uint16_t* pool) {
    qw4_qsa_compress<<<dim3(n_groups), dim3(QW4_QSA_DIM), 0, s>>>(k_rows, tail, w, inv_freq, pool, p);
    return cudaGetLastError();
}

cudaError_t launch_qsa_tail_commit(cudaStream_t s, const Qw4QsaTailParams& p, const uint16_t* k_rows,
                                   uint16_t* tail) {
    // v0.17 fast path flag (live env re-read per launch; STATOR_NO_V17_QSA_TAIL_FAST=1 restores the full loop).
    Qw4QsaTailParams pk = p;
    pk._pad0            = ::stator::qwen4::prefill::qsa_tail_fast_enabled() ? 1u : 0u;
    qw4_qsa_tail_commit<<<dim3(1), dim3(QW4_QSA_DIM), 0, s>>>(k_rows, tail, pk);
    return cudaGetLastError();
}

cudaError_t launch_qsa_score(cudaStream_t s, const Qw4QsaScoreParams& p, const uint16_t* q, const uint16_t* pool,
                             float* scores) {
    qw4_qsa_score<<<dim3(qw4_ceil_div(p.n_groups, 256u), p.rows), dim3(256), 0, s>>>(q, pool, scores, p);
    return cudaGetLastError();
}

cudaError_t launch_qsa_topk(cudaStream_t s, const Qw4QsaTopkParams& p, const float* scores, int32_t* sel,
                            uint32_t* sel_count) {
    qw4_qsa_topk<<<dim3(p.rows), dim3(1024), 0, s>>>(scores, sel, sel_count, p);
    return cudaGetLastError();
}

cudaError_t launch_kv_append(cudaStream_t s, const Qw4KvAppendParams& p, const uint16_t* k, const uint16_t* v,
                             const int32_t* page_table, uint16_t* k_pool, uint16_t* v_pool) {
    const uint32_t w     = p.hk * p.head_dim;
    const bool     vec16 = ((p.head_dim & 7u) == 0u) && ((p.k_row_stride & 7u) == 0u) &&
                       ((p.v_row_stride & 7u) == 0u) && ((reinterpret_cast<uintptr_t>(k) & 15u) == 0u) &&
                       ((reinterpret_cast<uintptr_t>(v) & 15u) == 0u) &&
                       ((reinterpret_cast<uintptr_t>(k_pool) & 15u) == 0u) &&
                       ((reinterpret_cast<uintptr_t>(v_pool) & 15u) == 0u);
    if (vec16) {
        const uint32_t w8 = w >> 3;
        const uint32_t bx = (w8 <= 256u) ? w8 : 256u;
        const uint32_t by = (w8 <= 128u) ? qw4_minu(256u / w8, p.rows) : 1u;
        const uint32_t gx = qw4_ceil_div(p.rows, by);
        const uint32_t gy = qw4_ceil_div(w8, bx);
        qw4_kv_append_vec<<<dim3(gx, gy), dim3(bx, by), 0, s>>>(k, v, page_table, k_pool, v_pool, p);
    } else {
        qw4_kv_append<<<dim3(qw4_ceil_div(w, 256u), p.rows), dim3(256), 0, s>>>(k, v, page_table, k_pool, v_pool, p);
    }
    return cudaGetLastError();
}

cudaError_t launch_attn(cudaStream_t s, const Qw4AttnParams& p, bool reference, const uint16_t* q,
                        const uint16_t* gate, const uint16_t* k_pool, const uint16_t* v_pool,
                        const int32_t* page_table, const int32_t* sel, const uint32_t* sel_count, uint16_t* out) {
    if (reference) {
        qw4_attn_ref<<<dim3(p.heads, p.rows), dim3(256), 0, s>>>(q, gate, k_pool, v_pool, page_table, sel, sel_count,
                                                                 out, p);
    } else {
        qw4_attn_decode<<<dim3(p.heads, p.rows), dim3(256), 0, s>>>(q, gate, k_pool, v_pool, page_table, sel,
                                                                    sel_count, out, p);
    }
    return cudaGetLastError();
}

} // namespace stator::qwen4::detail
