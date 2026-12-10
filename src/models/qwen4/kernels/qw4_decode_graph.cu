// src/models/qwen4/kernels/qw4_decode_graph.cu — Qwen4 CUDA-Graph decode / verify `_ctrl` kernels, IEEE-strict (sm_121a).
//
// Every kernel here is the body of its eager twin (qw4_norm_hc_exact.cu / qw4_qsa_attn_exact.cu / qw4_ple_exact.cu)
// with the per-step parameters (pos0, rows, sparse, page table, PLE context, accepted rows) loaded from the
// device-resident `Qw4StepCtrl` instead of kernel arguments. Same instruction sequences, same reduction trees =>
// 0-bit difference against the eager launches, while the launch dimensions depend only on capture-time constants:
//   * rope64 / kv_append / attn / topk: grid from (heads, rows, head_dim, ...) — rows is fixed per graph (GraphKey);
//   * compress: ceil(rows / 4) blocks (a step completes at most ceil(rows / 4) groups), blocks >= groups-completing
//     exit before the first barrier;
//   * score: ceil(score_stride / 256) x rows (score_stride = capture-time column capacity), threads >= cg exit;
//   * all ctrl-dependent no-ops (sparse == 0, 0 completing groups, 0 accepted rows) are device-side early exits.
//   * v0.18: score multi-row tiles (min(ceil(score_stride / 32), 512) x (32, rows), grid-stride over tiles < n_groups)
//     and attention v2 (8-CTA clusters, (8 * H / 4, rows) x 256) -- capture-time dims as well; both bitwise equal to
//     their rollback kernels (STATOR_NO_V18_QSA_SCORE_MULTI=1 / STATOR_NO_V18_QSA_ATTN_V2=1, read per launch).
//
// This TU also hosts the STRICT exact stages of the FP8 HeadScreen (exact dot of the threshold row, candidate
// verification and the full-vocab exact fallback): the screening TU (`*_screen.cu`) is compiled with
// --use_fast_math (=> -ftz=true), which would flush subnormals inside even the `_rn` intrinsics, so everything that
// must equal the eager BF16 GEMV bit for bit lives here, with the gemv's exact reduction order.
//
// CUDA_SEPARABLE_COMPILATION is OFF: no cross-TU device calls; only host launchers are shared.

#include "qw4_common.cuh"
#include "qw4_graph_ctrl.cuh"

#include "models/qwen4/qwen4_batch_decode.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <string>

namespace stator::qwen4::detail {

inline constexpr float kQw4cLog2e      = 1.4426950408889634f;
inline constexpr float kQw4cSqrtQsaDim = 11.313708498984761f; // sqrt(128)

// ---------------------------------------------------------------------------------------------------------------
// qw4_rope64_ctrl. Grid (heads, rows) x 64. Text-only positions: T == H == W == pos0 + r.
// ---------------------------------------------------------------------------------------------------------------
__global__ void qw4_rope64_ctrl(const uint16_t* x, const float* inv_freq, uint16_t* y, const Qw4StepCtrl* ctrl, Qw4RopeParams p) {
    const uint32_t h   = blockIdx.x;
    const uint32_t r   = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    if (r >= ctrl->rows) {
        return; // block-uniform
    }
    const uint16_t* xr = x + uint64_t(r) * p.x_row_stride + uint64_t(h) * p.x_head_stride;
    uint16_t*       yr = y + uint64_t(r) * p.y_row_stride + uint64_t(h) * p.y_head_stride;
    if (tid < QW4_ROT_PAIRS) {
        const uint32_t i     = tid;
        const float    theta = __fmul_rn(float(int32_t(ctrl->pos0 + r)), inv_freq[i]);
        const float    x1    = qw4_bf2f(xr[i]);
        const float    x2    = qw4_bf2f(xr[i + QW4_ROT_PAIRS]);
        uint16_t       y1;
        uint16_t       y2;
        qw4_rope_pair(x1, x2, theta, y1, y2);
        yr[i]                 = y1;
        yr[i + QW4_ROT_PAIRS] = y2;
    }
    for (uint32_t d = QW4_ROT_DIM + tid; d < p.head_dim; d += 64u) {
        yr[d] = xr[d];
    }
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_kv_append_ctrl. Grid (ceil(Hk * head_dim / 256), rows) x 256.
// ---------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ uint64_t qw4c_kv_addr(const int32_t* page_table, uint32_t pos, uint32_t page_tokens,
                                                 uint32_t hk, uint32_t kvh, uint32_t head_dim) {
    const uint64_t page = uint64_t(uint32_t(page_table[pos / page_tokens]));
    const uint64_t slot = uint64_t(pos % page_tokens);
    return ((page * uint64_t(page_tokens) + slot) * uint64_t(hk) + uint64_t(kvh)) * uint64_t(head_dim);
}

__global__ void qw4_kv_append_ctrl(const uint16_t* k, const uint16_t* v, const int32_t* page_table_arg, uint16_t* k_pool, uint16_t* v_pool, const Qw4StepCtrl* ctrl, Qw4KvAppendParams p) {
    const uint32_t e = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r = blockIdx.y;
    if (e >= p.hk * p.head_dim || r >= ctrl->rows) {
        return;
    }
    const int32_t* page_table = (ctrl->page_table != nullptr) ? ctrl->page_table : page_table_arg;
    const uint32_t kvh = e / p.head_dim;
    const uint32_t d   = e % p.head_dim;
    const uint64_t a   = qw4c_kv_addr(page_table, ctrl->pos0 + r, p.page_tokens, p.hk, kvh, p.head_dim) + d;
    k_pool[a] = k[uint64_t(r) * p.k_row_stride + e];
    v_pool[a] = v[uint64_t(r) * p.v_row_stride + e];
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_qsa_compress_ctrl. Grid ceil(rows / 4) x 128; blocks past the groups completing in this step are no-ops.
// ---------------------------------------------------------------------------------------------------------------
__global__ void qw4_qsa_compress_ctrl(const uint16_t* k_rows, const uint16_t* tail, const uint16_t* w, const float* inv_freq, uint16_t* pool, const Qw4StepCtrl* ctrl, Qw4QsaCompressParams p) {
    __shared__ float tg_red[4];
    __shared__ float tg_kn[QW4_QSA_DIM];
    const uint32_t pos0 = ctrl->pos0;
    const uint32_t g_lo = pos0 / QW4_QSA_RATIO;
    const uint32_t g_hi = (pos0 + ctrl->rows) / QW4_QSA_RATIO;
    const uint32_t g    = g_lo + blockIdx.x;
    if (g >= g_hi) {
        return; // block-uniform, before any barrier
    }
    const uint32_t tid  = threadIdx.x;
    const uint32_t sg   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t d    = tid;

    float sum = 0.0f;
#pragma unroll
    for (uint32_t i = 0u; i < QW4_QSA_RATIO; ++i) {
        const uint32_t pos = g * QW4_QSA_RATIO + i;
        const uint16_t b   = (pos < pos0) ? tail[(pos % QW4_QSA_RATIO) * QW4_QSA_DIM + d]
                                          : k_rows[uint64_t(pos - pos0) * p.k_stride + d];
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
// qw4_qsa_tail_commit_ctrl. Grid 1 x 128.
// ---------------------------------------------------------------------------------------------------------------
__global__ void qw4_qsa_tail_commit_ctrl(const uint16_t* k_rows, uint16_t* tail, const Qw4StepCtrl* ctrl, Qw4QsaTailParams p) {
    const uint32_t tid      = threadIdx.x;
    const uint32_t accepted = ctrl->accepted;
    for (uint32_t i = 0u; i < accepted; ++i) {
        const uint32_t pos = ctrl->pos0 + i;
        tail[(pos % QW4_QSA_RATIO) * QW4_QSA_DIM + tid] = k_rows[uint64_t(i) * p.k_stride + tid];
    }
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_qsa_score_ctrl. Grid (ceil(score_stride / 256), rows) x 256; no-op when !sparse.
// ---------------------------------------------------------------------------------------------------------------
__global__ void qw4_qsa_score_ctrl(const uint16_t* q, const uint16_t* pool, float* scores, const Qw4StepCtrl* ctrl, Qw4QsaScoreParams p) {
    const uint32_t g = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r = blockIdx.y;
    if (ctrl->sparse == 0u || r >= ctrl->rows) {
        return;
    }
    const uint32_t n_groups = (ctrl->pos0 + ctrl->rows) / QW4_QSA_RATIO;
    if (g >= n_groups) {
        return;
    }
    const uint32_t t     = ctrl->pos0 + r;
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
        score = tot / kQw4cSqrtQsaDim;
    }
    scores[uint64_t(r) * p.score_stride + g] = score;
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_qsa_score_multi_ctrl (v0.18, rollback STATOR_NO_V18_QSA_SCORE_MULTI=1 => qw4_qsa_score_ctrl above).
// Grid min(ceil(score_stride / 32), 512) x 1, block (32, rows) (threadIdx.y = row r); grid-stride over 32-group tiles.
// Every row r of the step shares the compressed key pool [0, n_groups): each 32-group tile (32 x 256 B) is loaded ONCE
// per CTA with coalesced uint4 loads into padded SMEM (272 B rows: conflict-free 16 B lane reads) and consumed by all
// rows, instead of once per row via 4 x 128 strided scalar loads per thread. The q rows are staged once as FP32.
// Exactness: per (r, g) each head's dot is the SAME sequential fmaf chain over d = 0..127 (8-wide chunks c, e
// ascending), heads are interleaved only as independent chains, ReLU-sums are added in ascending h with __fadd_rn and
// the result is divided by sqrt(128) exactly as in qw4_qsa_score_ctrl => 0-bit identical scores, identical write set
// (r < min(ctrl->rows, rows), g < n_groups (<= score_stride), -inf for g >= cg(t)), hence G0 rows-exact. Requires
// n_heads <= 4 and a 16 B aligned pool (launcher gate). No-op when !sparse (block-uniform, before any barrier).
// ---------------------------------------------------------------------------------------------------------------
inline constexpr uint32_t kQw4cScoreTile     = 32u;               // groups per tile == blockDim.x
inline constexpr uint32_t kQw4cScoreMaxHeads = 4u;                // indexer heads held as register chains
inline constexpr uint32_t kQw4cScoreKPad     = QW4_QSA_DIM + 8u;  // 136 BF16 = 272 B SMEM row
inline constexpr uint32_t kQw4cScoreMaxGrid  = 512u;              // grid-stride cap (capacity-sized score_stride)

__launch_bounds__(256)
__global__ void qw4_qsa_score_multi_ctrl(const uint16_t* q, const uint16_t* pool, float* scores, const Qw4StepCtrl* ctrl, Qw4QsaScoreParams p) {
    __shared__ __align__(16) float    sq[QW4_MAX_ROWS][kQw4cScoreMaxHeads][QW4_QSA_DIM]; // 16 KB
    __shared__ __align__(16) uint16_t sk[kQw4cScoreTile][kQw4cScoreKPad];               // 8.5 KB

    if (ctrl->sparse == 0u) {
        return; // block-uniform, before any barrier
    }
    const uint32_t x        = threadIdx.x;
    const uint32_t r        = threadIdx.y;
    const uint32_t tid      = r * kQw4cScoreTile + x;
    const uint32_t nthr     = kQw4cScoreTile * blockDim.y;
    const uint32_t pos0     = ctrl->pos0;
    const uint32_t nact     = qw4_minu(ctrl->rows, qw4_minu(p.rows, QW4_MAX_ROWS)); // == rows the eager twin writes
    const uint32_t n_groups = (pos0 + ctrl->rows) / QW4_QSA_RATIO;
    const uint32_t g_lim    = qw4_minu(n_groups, p.score_stride);
    const uint32_t nh       = p.n_heads; // 1..4 (launcher gate)
    const uint32_t qrow     = nh * QW4_QSA_DIM;

    for (uint32_t idx = tid; idx < nact * qrow; idx += nthr) {
        const uint32_t rr  = idx / qrow;
        const uint32_t rem = idx - rr * qrow;
        const uint32_t hh  = rem / QW4_QSA_DIM;
        const uint32_t d   = rem - hh * QW4_QSA_DIM;
        sq[rr][hh][d] = qw4_bf2f(q[uint64_t(rr) * p.q_row_stride + uint64_t(hh) * p.q_head_stride + d]);
    }

    const bool     row_on = r < nact;
    const uint32_t cg     = (pos0 + r + 1u) / QW4_QSA_RATIO;
    const uint4*   pool4  = reinterpret_cast<const uint4*>(pool);
    for (uint32_t g0 = blockIdx.x * kQw4cScoreTile; g0 < g_lim; g0 += gridDim.x * kQw4cScoreTile) { // block-uniform
        __syncthreads(); // q staged (first tile) / previous tile fully consumed
        for (uint32_t idx = tid; idx < kQw4cScoreTile * (QW4_QSA_DIM / 8u); idx += nthr) {
            const uint32_t gi = idx / (QW4_QSA_DIM / 8u);
            const uint32_t c  = idx % (QW4_QSA_DIM / 8u);
            const uint32_t g  = g0 + gi;
            if (g < g_lim) {
                *reinterpret_cast<uint4*>(&sk[gi][c * 8u]) = __ldg(pool4 + uint64_t(g) * (QW4_QSA_DIM / 8u) + c);
            }
        }
        __syncthreads();
        const uint32_t g = g0 + x;
        if (row_on && g < g_lim) {
            float score = -qw4_inf();
            if (g < cg) {
                float dot[kQw4cScoreMaxHeads];
#pragma unroll
                for (uint32_t hh = 0u; hh < kQw4cScoreMaxHeads; ++hh) {
                    dot[hh] = 0.0f;
                }
#pragma unroll 2
                for (uint32_t c = 0u; c < QW4_QSA_DIM / 8u; ++c) {
                    float kf[8];
                    qw4_unpack8(*reinterpret_cast<const uint4*>(&sk[x][c * 8u]), kf);
#pragma unroll
                    for (uint32_t hh = 0u; hh < kQw4cScoreMaxHeads; ++hh) {
                        if (hh < nh) {
                            const float4 qa = *reinterpret_cast<const float4*>(&sq[r][hh][c * 8u]);
                            const float4 qb = *reinterpret_cast<const float4*>(&sq[r][hh][c * 8u + 4u]);
                            dot[hh] = fmaf(qa.x, kf[0], dot[hh]);
                            dot[hh] = fmaf(qa.y, kf[1], dot[hh]);
                            dot[hh] = fmaf(qa.z, kf[2], dot[hh]);
                            dot[hh] = fmaf(qa.w, kf[3], dot[hh]);
                            dot[hh] = fmaf(qb.x, kf[4], dot[hh]);
                            dot[hh] = fmaf(qb.y, kf[5], dot[hh]);
                            dot[hh] = fmaf(qb.z, kf[6], dot[hh]);
                            dot[hh] = fmaf(qb.w, kf[7], dot[hh]);
                        }
                    }
                }
                float tot = 0.0f;
#pragma unroll
                for (uint32_t hh = 0u; hh < kQw4cScoreMaxHeads; ++hh) {
                    if (hh < nh) {
                        tot = __fadd_rn(tot, fmaxf(dot[hh], 0.0f));
                    }
                }
                score = tot / kQw4cSqrtQsaDim;
            }
            scores[uint64_t(r) * p.score_stride + g] = score;
        }
    }
}

// Exclusive block scan over 1024 threads (32 warps). `tot` gets the block total. 3 barriers (block-uniform call).
__device__ __forceinline__ uint32_t qw4c_block_excl_scan(uint32_t v, uint32_t* sgt, uint32_t tid, uint32_t sg,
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
// qw4_qsa_topk_ctrl. Grid rows x 1024; no-op when !sparse.
// ---------------------------------------------------------------------------------------------------------------
__launch_bounds__(1024)
__global__ void qw4_qsa_topk_ctrl(const float* scores, int32_t* sel, uint32_t* sel_count, const Qw4StepCtrl* ctrl, Qw4QsaTopkParams p) {
    __shared__ uint32_t hist[256];
    __shared__ uint32_t tg_state[2]; // prefix, remaining
    __shared__ uint32_t sgt[33];

    const uint32_t r = blockIdx.x;
    if (ctrl->sparse == 0u || r >= ctrl->rows) {
        return; // block-uniform
    }
    const uint32_t tid  = threadIdx.x;
    const uint32_t sg   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t t    = ctrl->pos0 + r;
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
        const uint32_t eq_rank = run_eq + qw4c_block_excl_scan(is_eq, sgt, tid, sg, lane, tot_eq);
        const uint32_t take    = (is_gt != 0u || (is_eq != 0u && eq_rank < need_eq)) ? 1u : 0u;
        uint32_t       tot_take = 0u;
        const uint32_t opos    = run_out + qw4c_block_excl_scan(take, sgt, tid, sg, lane, tot_take);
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
// qw4_attn_decode_ctrl. Grid (H, rows) x 256. pos0 / sparse / page table from ctrl; accumulation order identical to
// the eager qw4_attn_decode (online softmax in the log2 domain, 8 warps x interleaved positions).
// ---------------------------------------------------------------------------------------------------------------
struct Qw4cVisible {
    uint32_t       nvis;
    uint32_t       nsel4;
    uint32_t       tail0;
    const int32_t* selrow;
};

__device__ __forceinline__ Qw4cVisible qw4c_visible(const Qw4AttnParams& p, const int32_t* sel,
                                                    const uint32_t* sel_count, uint32_t r, uint32_t t) {
    Qw4cVisible v;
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

__device__ __forceinline__ uint32_t qw4c_visible_pos(const Qw4cVisible& v, uint32_t i) {
    if (i < v.nsel4) {
        return uint32_t(v.selrow[i / QW4_QSA_RATIO]) * QW4_QSA_RATIO + (i % QW4_QSA_RATIO);
    }
    return v.tail0 + (i - v.nsel4);
}

__global__ void qw4_attn_decode_ctrl(const uint16_t* q, const uint16_t* gate, const uint16_t* k_pool, const uint16_t* v_pool, const int32_t* page_table_arg, const int32_t* sel, const uint32_t* sel_count, uint16_t* out, const Qw4StepCtrl* ctrl, Qw4AttnParams p) {
    __shared__ float tg_m[8];
    __shared__ float tg_l[8];
    __shared__ float tg_o[8][QW4_ATTN_MAX_HEAD_DIM];

    const uint32_t r = blockIdx.y;
    if (r >= ctrl->rows) {
        return; // block-uniform, before any barrier
    }
    p.rows   = ctrl->rows;
    p.pos0   = ctrl->pos0;
    p.sparse = ctrl->sparse;
    const int32_t* page_table = (ctrl->page_table != nullptr) ? ctrl->page_table : page_table_arg;

    const uint32_t tid  = threadIdx.x;
    const uint32_t sg   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t h    = blockIdx.x;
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
    const float        sl2 = __fmul_rn(p.scale, kQw4cLog2e);
    const Qw4cVisible  vis = qw4c_visible(p, sel, sel_count, r, t);

    float m = -qw4_inf();
    float l = 0.0f;
    for (uint32_t i = sg; i < vis.nvis; i += 8u) { // warp-uniform
        const uint32_t pos = qw4c_visible_pos(vis, i);
        const uint64_t a   = qw4c_kv_addr(page_table, pos, p.page_tokens, p.hk, kvh, p.head_dim);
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
// qw4_attn_decode_ctrl_vec256. Grid (H, rows) x 512 (16 warps/block).
// Used when head_dim == 256 and q / k_pool / v_pool are 16B aligned: each lane owns 8 contiguous dims [lane*8..+7]
// and loads q, k_pool, v_pool via uint4 (512 B coalesced per warp). G0 R=1..8 rows-exact preserved.
// ---------------------------------------------------------------------------------------------------------------
__global__ void qw4_attn_decode_ctrl_vec256(const uint16_t* q, const uint16_t* gate, const uint16_t* k_pool, const uint16_t* v_pool, const int32_t* page_table_arg, const int32_t* sel, const uint32_t* sel_count, uint16_t* out, const Qw4StepCtrl* ctrl, Qw4AttnParams p) {
    __shared__ float tg_m[16];
    __shared__ float tg_l[16];
    __shared__ float tg_o[16][QW4_ATTN_MAX_HEAD_DIM];

    const uint32_t r = blockIdx.y;
    if (r >= ctrl->rows) {
        return; // block-uniform, before any barrier
    }
    p.rows   = ctrl->rows;
    p.pos0   = ctrl->pos0;
    p.sparse = ctrl->sparse;
    const int32_t* page_table = (ctrl->page_table != nullptr) ? ctrl->page_table : page_table_arg;

    const uint32_t  tid  = threadIdx.x;
    const uint32_t  sg   = tid >> 5;
    const uint32_t  lane = tid & 31u;
    const uint32_t  h    = blockIdx.x;
    const uint32_t  t    = p.pos0 + r;
    const uint32_t  kvh  = h / qw4_maxu(p.heads / p.hk, 1u);
    const uint16_t* qr   = q + uint64_t(r) * p.q_row_stride + uint64_t(h) * p.q_head_stride;

    float qf[8];
    float o[8];
    qw4_unpack8(__ldg(reinterpret_cast<const uint4*>(qr + lane * 8u)), qf);
#pragma unroll
    for (uint32_t e = 0u; e < 8u; ++e) {
        o[e] = 0.0f;
    }
    const float       sl2 = __fmul_rn(p.scale, kQw4cLog2e);
    const Qw4cVisible vis = qw4c_visible(p, sel, sel_count, r, t);

    float m = -qw4_inf();
    float l = 0.0f;
    for (uint32_t i = sg; i < vis.nvis; i += 16u) { // warp-uniform
        const uint32_t pos = qw4c_visible_pos(vis, i);
        const uint64_t a   = qw4c_kv_addr(page_table, pos, p.page_tokens, p.hk, kvh, 256u);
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

// ---------------------------------------------------------------------------------------------------------------
// qw4_attn_decode_ctrl_v2 (v0.18, rollback STATOR_NO_V18_QSA_ATTN_V2=1 => qw4_attn_decode_ctrl_vec256 above).
//
// Why vec256 is slow (~89 us x 13 at 4K, c = 1 MTP): each of its 16 warps walks one "stream" (visible index
// i == sg mod 16) with a serial chain sel -> page table -> K/V uint4 -> dot -> shuffle -> exp2 per position (no
// memory-level parallelism, ~1 us / position), and the 8 query heads sharing a KV head re-gather the same K/V rows
// and re-derive the same indices in 8 different CTAs (8x L2 traffic, H x R CTAs only).
//
// v2 keeps the vec256 math BIT FOR BIT and only changes where data comes from:
//   * CTA = (head group of 4 query heads sharing one KV head, 2 of the 16 streams, row r); 8 CTAs form a thread block
//     cluster (8, 1, 1) covering all 16 streams of (head group, r). Grid (8 * H / 4, rows) x 256, warp w: local stream
//     ls = w >> 2 (global stream sg = 2 * cluster_rank + ls), head hh = w & 3.
//   * 2-stage cp.async ring: per round each stream prefetches its next 8 positions' K and V rows (16 KB per stage) into
//     SMEM; each position's sel / page-table lookup is done ONCE per CTA (one loader warp), the K/V row is fetched ONCE
//     for the 4 heads (4x less L2 traffic, 4x fewer index walks), and round k + 1 is in flight while round k computes.
//   * per warp, round k: the 8 dots (independent of the softmax state) first, then the online-softmax recurrence in
//     ascending position order -- the exact per-position op sequence of vec256 warp sg (same lane -> dims ownership,
//     same fmaf chain, same qw4_warp_sum tree, same exp2f / fmaf / __fmul_rn updates).
//   * the fixed-order 16-stream combine (s = 0..15, identical expressions) reads the (m, l, o) partials of the 8 CTAs
//     through distributed shared memory; CTA rank c combines head c >> 1, dims [(c & 1) * 128, +128).
// => 0-bit identical to vec256 for every (r, h), and row r depends only on (pos0 + r, sel row r, q row r): G0
// rows-exact for R = 1..8. Requires head_dim == 256, (H / Hk) % 4 == 0, 16 B aligned q / k_pool / v_pool and cluster
// launch support (launcher gate; otherwise vec256). Early exit only on r >= ctrl->rows (cluster-uniform: the cluster
// spans blockIdx.x only), before any barrier.
// ---------------------------------------------------------------------------------------------------------------
inline constexpr uint32_t kQw4cV2Streams = 16u;  // == vec256 warps (stream sg owns visible indices i == sg mod 16)
inline constexpr uint32_t kQw4cV2Cluster = 8u;   // CTAs per cluster (2 streams each)
inline constexpr uint32_t kQw4cV2SPerCta = kQw4cV2Streams / kQw4cV2Cluster; // 2
inline constexpr uint32_t kQw4cV2Heads   = 4u;   // query heads per CTA (all share one KV head)
inline constexpr uint32_t kQw4cV2P       = 8u;   // positions per stream per pipeline round
inline constexpr uint32_t kQw4cV2Threads = 32u * kQw4cV2SPerCta * kQw4cV2Heads; // 256
inline constexpr uint32_t kQw4cV2Hd      = 256u;
// One SMEM ring stage: [stream ls][position j][K | V][256 BF16].
inline constexpr uint32_t kQw4cV2Stage   = kQw4cV2SPerCta * kQw4cV2P * 2u * kQw4cV2Hd; // BF16 elements (16 KB)
static_assert(kQw4cV2P % kQw4cV2Heads == 0u, "each loader warp prefetches a whole number of positions per round");
static_assert(kQw4cV2Cluster * (kQw4cV2Hd / 2u) == kQw4cV2Heads * kQw4cV2Hd, "combine: 8 CTAs x 128 dims = 4 heads");
static_assert(kQw4cV2Threads == 256u, "qw4_attn_decode_ctrl_v2 launch bounds");

__device__ __forceinline__ uint32_t qw4c_smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void qw4c_cp_async16(void* smem_ptr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint64_t gaddr = static_cast<uint64_t>(__cvta_generic_to_global(gmem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(qw4c_smem_u32(smem_ptr)), "l"(gaddr) : "memory");
#else
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
#endif
}

__device__ __forceinline__ void qw4c_cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void qw4c_cp_async_wait1() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 1;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void qw4c_cp_async_wait0() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}

// Cluster primitives (sm_90+; the launcher never selects v2 on devices without cluster launch support).
__device__ __forceinline__ uint32_t qw4c_cluster_rank() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint32_t r = 0u;
    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r));
    return r;
#else
    return 0u;
#endif
}

__device__ __forceinline__ void qw4c_cluster_sync() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
#else
    __syncthreads();
#endif
}

// Load an FP32 from CTA `rank`'s copy of the local SMEM address `saddr` (distributed shared memory).
__device__ __forceinline__ float qw4c_dsmem_ld(uint32_t saddr, uint32_t rank) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint32_t ra = 0u;
    float    v  = 0.0f;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(ra) : "r"(saddr), "r"(rank));
    asm volatile("ld.shared::cluster.f32 %0, [%1];\n" : "=f"(v) : "r"(ra) : "memory");
    return v;
#else
    (void)saddr;
    (void)rank;
    return 0.0f; // unreachable: v2 is only launched on cluster-capable (sm_90+) devices
#endif
}

// Prefetch round k of local stream ls into ring stage `st`: warp hh loads positions j = hh, hh + 4 (K and V rows,
// one 16 B chunk per lane each). Positions past the stream's end are skipped (their SMEM slots are never read).
__device__ __forceinline__ void qw4c_v2_issue(uint16_t* ring, uint32_t st, uint32_t ls, uint32_t hh, uint32_t lane,
                                              uint32_t k, uint32_t sg, const Qw4cVisible& vis,
                                              const int32_t* page_table, const Qw4AttnParams& p, uint32_t kvh,
                                              const uint16_t* k_pool, const uint16_t* v_pool) {
#pragma unroll
    for (uint32_t jj = 0u; jj < kQw4cV2P / kQw4cV2Heads; ++jj) {
        const uint32_t j = hh + kQw4cV2Heads * jj;
        const uint32_t i = (k * kQw4cV2P + j) * kQw4cV2Streams + sg;
        if (i < vis.nvis) { // warp-uniform
            const uint32_t pos = qw4c_visible_pos(vis, i);
            const uint64_t a   = qw4c_kv_addr(page_table, pos, p.page_tokens, p.hk, kvh, kQw4cV2Hd) + lane * 8u;
            uint16_t*      dst = ring + uint64_t(st) * kQw4cV2Stage + ((ls * kQw4cV2P + j) * 2u) * kQw4cV2Hd + lane * 8u;
            qw4c_cp_async16(dst, k_pool + a);
            qw4c_cp_async16(dst + kQw4cV2Hd, v_pool + a);
        }
    }
}

__launch_bounds__(kQw4cV2Threads)
__global__ void qw4_attn_decode_ctrl_v2(const uint16_t* q, const uint16_t* gate, const uint16_t* k_pool, const uint16_t* v_pool, const int32_t* page_table_arg, const int32_t* sel, const uint32_t* sel_count, uint16_t* out, const Qw4StepCtrl* ctrl, Qw4AttnParams p) {
    __shared__ __align__(16) uint16_t ring[2u * kQw4cV2Stage];                       // 32 KB (2 stages)
    __shared__ __align__(16) float    part_o[kQw4cV2SPerCta][kQw4cV2Heads][kQw4cV2Hd]; // 8 KB
    __shared__ float                  part_m[kQw4cV2SPerCta][kQw4cV2Heads];
    __shared__ float                  part_l[kQw4cV2SPerCta][kQw4cV2Heads];

    const uint32_t r = blockIdx.y;
    if (r >= ctrl->rows) {
        return; // cluster-uniform (the cluster spans blockIdx.x only), before any barrier
    }
    p.rows   = ctrl->rows;
    p.pos0   = ctrl->pos0;
    p.sparse = ctrl->sparse;
    const int32_t* page_table = (ctrl->page_table != nullptr) ? ctrl->page_table : page_table_arg;

    const uint32_t  tid   = threadIdx.x;
    const uint32_t  w     = tid >> 5;
    const uint32_t  lane  = tid & 31u;
    const uint32_t  ls    = w / kQw4cV2Heads;
    const uint32_t  hh    = w % kQw4cV2Heads;
    const uint32_t  crank = qw4c_cluster_rank();
    const uint32_t  hgrp  = blockIdx.x / kQw4cV2Cluster;
    const uint32_t  sg    = crank * kQw4cV2SPerCta + ls; // == vec256 warp index
    const uint32_t  h     = hgrp * kQw4cV2Heads + hh;
    const uint32_t  t     = p.pos0 + r;
    const uint32_t  kvh   = h / qw4_maxu(p.heads / p.hk, 1u); // same for the CTA's 4 heads ((H / Hk) % 4 == 0)
    const uint16_t* qr    = q + uint64_t(r) * p.q_row_stride + uint64_t(h) * p.q_head_stride;

    float qf[8];
    float o[8];
    qw4_unpack8(__ldg(reinterpret_cast<const uint4*>(qr + lane * 8u)), qf);
#pragma unroll
    for (uint32_t e = 0u; e < 8u; ++e) {
        o[e] = 0.0f;
    }
    const float       sl2 = __fmul_rn(p.scale, kQw4cLog2e);
    const Qw4cVisible vis = qw4c_visible(p, sel, sel_count, r, t);

    // Rounds: block-uniform, sized by the CTA's first (longest) stream.
    const uint32_t sg0     = crank * kQw4cV2SPerCta;
    const uint32_t cnt0    = (vis.nvis > sg0) ? ((vis.nvis - 1u - sg0) / kQw4cV2Streams + 1u) : 0u;
    const uint32_t nrounds = (cnt0 + kQw4cV2P - 1u) / kQw4cV2P;

    if (nrounds > 0u) {
        qw4c_v2_issue(ring, 0u, ls, hh, lane, 0u, sg, vis, page_table, p, kvh, k_pool, v_pool);
    }
    qw4c_cp_async_commit();

    float m = -qw4_inf();
    float l = 0.0f;
    for (uint32_t k = 0u; k < nrounds; ++k) { // block-uniform
        if (k + 1u < nrounds) {
            qw4c_v2_issue(ring, (k + 1u) & 1u, ls, hh, lane, k + 1u, sg, vis, page_table, p, kvh, k_pool, v_pool);
        }
        qw4c_cp_async_commit(); // possibly empty group: keeps wait_group 1 == "round k landed"
        qw4c_cp_async_wait1();
        __syncthreads();

        const uint16_t* sb = ring + uint64_t(k & 1u) * kQw4cV2Stage + (ls * kQw4cV2P) * 2u * kQw4cV2Hd + lane * 8u;
        const uint32_t  i0 = k * kQw4cV2P * kQw4cV2Streams + sg;
        float           s2[kQw4cV2P];
#pragma unroll
        for (uint32_t j = 0u; j < kQw4cV2P; ++j) {
            s2[j] = 0.0f;
            if (i0 + j * kQw4cV2Streams < vis.nvis) { // warp-uniform
                float kf[8];
                qw4_unpack8(*reinterpret_cast<const uint4*>(sb + j * 2u * kQw4cV2Hd), kf);
                float acc = 0.0f;
#pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) {
                    acc = fmaf(qf[e], kf[e], acc);
                }
                s2[j] = __fmul_rn(qw4_warp_sum(acc), sl2);
            }
        }
#pragma unroll
        for (uint32_t j = 0u; j < kQw4cV2P; ++j) {
            if (i0 + j * kQw4cV2Streams < vis.nvis) { // warp-uniform; ascending positions == vec256 order
                float vf[8];
                qw4_unpack8(*reinterpret_cast<const uint4*>(sb + j * 2u * kQw4cV2Hd + kQw4cV2Hd), vf);
                const float mn   = fmaxf(m, s2[j]);
                const float corr = exp2f(__fsub_rn(m, mn));
                const float pe   = exp2f(__fsub_rn(s2[j], mn));
                l = fmaf(l, corr, pe);
#pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) {
                    o[e] = fmaf(pe, vf[e], __fmul_rn(o[e], corr));
                }
                m = mn;
            }
        }
        __syncthreads(); // stage (k & 1) fully consumed before round k + 2 overwrites it
    }
    qw4c_cp_async_wait0();

    if (lane == 0u) {
        part_m[ls][hh] = m;
        part_l[ls][hh] = l;
    }
#pragma unroll
    for (uint32_t e = 0u; e < 8u; ++e) {
        part_o[ls][hh][lane * 8u + e] = o[e];
    }
    qw4c_cluster_sync(); // all 16 streams' partials visible cluster-wide

    if (tid < kQw4cV2Hd / 2u) {
        const uint32_t hc  = crank >> 1;
        const uint32_t d   = (crank & 1u) * (kQw4cV2Hd / 2u) + tid;
        const uint32_t a_m = qw4c_smem_u32(&part_m[0][hc]);
        const uint32_t a_l = qw4c_smem_u32(&part_l[0][hc]);
        const uint32_t a_o = qw4c_smem_u32(&part_o[0][hc][d]);
        float          tm[kQw4cV2Streams];
        float          tl[kQw4cV2Streams];
        float          to[kQw4cV2Streams];
#pragma unroll
        for (uint32_t s = 0u; s < kQw4cV2Streams; ++s) {
            const uint32_t rk  = s / kQw4cV2SPerCta;
            const uint32_t lsr = s % kQw4cV2SPerCta;
            tm[s] = qw4c_dsmem_ld(a_m + lsr * kQw4cV2Heads * 4u, rk);
            tl[s] = qw4c_dsmem_ld(a_l + lsr * kQw4cV2Heads * 4u, rk);
            to[s] = qw4c_dsmem_ld(a_o + lsr * kQw4cV2Heads * kQw4cV2Hd * 4u, rk);
        }
        float M = tm[0];
#pragma unroll
        for (uint32_t s = 1u; s < kQw4cV2Streams; ++s) {
            M = fmaxf(M, tm[s]);
        }
        float L = 0.0f;
        float O = 0.0f;
#pragma unroll
        for (uint32_t s = 0u; s < kQw4cV2Streams; ++s) {
            const float f = (tm[s] == -qw4_inf()) ? 0.0f : exp2f(__fsub_rn(tm[s], M));
            L = fmaf(tl[s], f, L);
            O = fmaf(to[s], f, O);
        }
        const uint32_t ho = hgrp * kQw4cV2Heads + hc;
        const float    ov = qw4_rA(O / L);
        const float    gv =
            qw4_rA(qw4_sigmoid(qw4_bf2f(gate[uint64_t(r) * p.g_row_stride + uint64_t(ho) * p.g_head_stride + d])));
        out[uint64_t(r) * p.o_row_stride + uint64_t(ho) * p.o_head_stride + d] = qw4_f2bf(__fmul_rn(ov, gv));
    }
    qw4c_cluster_sync(); // no CTA exits while its partials may still be read remotely
}

// ---------------------------------------------------------------------------------------------------------------
// qw4_ple_ids_ctrl. Grid ceil(rows / 64) x 64. History context from ctrl (host-written ctx0 / ctx1, or derived from
// token_history[pos0 - 2 .. pos0 - 1] with EOS before the sequence start when kQw4CtrlFlagPleFromHistory is set).
// ---------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ int32_t qw4c_ple_hist(const int32_t* ids, int32_t ctx0, int32_t ctx1, int32_t t) {
    return (t == 0) ? ctx0 : (t == 1) ? ctx1 : ids[t - 2];
}

__global__ void qw4_ple_ids_ctrl(const int32_t* ids_arg, const Qw4PleHashConsts* hc, uint32_t* rowids, const Qw4StepCtrl* ctrl, Qw4PleIdsParams p) {
    const uint32_t r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= ctrl->rows) {
        return;
    }
    const int32_t* ids  = (ctrl->token_ids != nullptr) ? ctrl->token_ids : ids_arg;
    int32_t        ctx0 = ctrl->ple_ctx0;
    int32_t        ctx1 = ctrl->ple_ctx1;
    if ((ctrl->flags & kQw4CtrlFlagPleFromHistory) != 0u && ctrl->token_history != nullptr) {
        const uint32_t pos0 = ctrl->pos0;
        ctx0 = (pos0 >= 2u) ? ctrl->token_history[pos0 - 2u] : p.eos;
        ctx1 = (pos0 >= 1u) ? ctrl->token_history[pos0 - 1u] : p.eos;
    }
    const int32_t  t  = int32_t(r) + 2;
    const int32_t  s0 = qw4c_ple_hist(ids, ctx0, ctx1, t);
    const int32_t  s1 = qw4c_ple_hist(ids, ctx0, ctx1, t - 1);
    const int32_t  s2 = (s1 == p.eos) ? p.eos : qw4c_ple_hist(ids, ctx0, ctx1, t - 2);
    const uint64_t m2 = (uint64_t(uint32_t(s0)) * hc->mult[0]) ^ (uint64_t(uint32_t(s1)) * hc->mult[1]);
    const uint64_t m3 = m2 ^ (uint64_t(uint32_t(s2)) * hc->mult[2]);
    for (uint32_t h = 0u; h < QW4_PLE_HEADS; ++h) {
        const uint64_t mixed = (h < 8u) ? m2 : m3;
        rowids[uint64_t(r) * QW4_PLE_HEADS + h] = uint32_t(mixed % uint64_t(hc->prime[h])) + hc->off[h];
    }
}

// ---------------------------------------------------------------------------------------------------------------
// HeadScreen strict exact stages (IEEE-strict; same reduction order as qw4_bf16_gemv with out_f32 = 1).
// ---------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ float qw4c_exact_dot(const uint16_t* wrow, const uint16_t* x, uint32_t dim, uint32_t lane) {
    const uint32_t kv = dim >> 3;
    const uint4*   w4 = reinterpret_cast<const uint4*>(wrow);
    const uint4*   x4 = reinterpret_cast<const uint4*>(x);
    float          a  = 0.0f;
    for (uint32_t c = lane; c < kv; c += 32u) {
        float wf[8];
        float xf[8];
        qw4_unpack8(w4[c], wf);
        qw4_unpack8(x4[c], xf);
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            a = fmaf(wf[j], xf[j], a);
        }
    }
    return qw4_warp_sum(a);
}

// One warp: T = exact logit of the approximate argmax row. Grid 1 x 32.
__global__ void qw4_head_exact_best(const uint16_t* w, const uint16_t* x, Qw4HeadScreenWork* work, uint32_t dim,
                                    uint32_t tier2_only) {
    if (work->force_fallback != 0u || (tier2_only != 0u && work->used_tier2 == 0u)) {
        return;
    }
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = qw4_hs_unpack_row(work->approx_best_key);
    const float    t    = qw4c_exact_dot(w + uint64_t(row) * uint64_t(dim), x, dim, lane);
    if (lane == 0u) {
        work->threshold  = t;
        work->approx_row = row;
        if ((__float_as_uint(t) & 0x7F800000u) == 0x7F800000u) { // inf / NaN threshold: screening is unsound
            work->force_fallback = 1u;
        }
    }
}

// Grid min(ceil(V / 8), 1024) x 256 (8 warps per block, grid-stride; identical structure to
// qw4_head_exact_verify_batch). Screening mode: warp slots stride over the <= kMaxHeadScreenCandidates candidates;
// fallback mode (num_cand > kMaxHeadScreenCandidates, forced, or non-finite T): over every row of the full vocabulary.
// Each row uses the eager qw4c_exact_dot reduction order (0-bit exact vs qw4_bf16_gemv out_f32); each warp keeps a
// local packed (logit key, ~row) maximum and issues ONE atomicMax (order-independent: max over a total order).
__global__ void qw4_head_exact_verify(const uint16_t* w, const uint16_t* x, Qw4HeadScreenWork* work, uint32_t vocab, uint32_t dim) {
    const uint32_t warp  = threadIdx.x >> 5;
    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t n     = work->num_cand;
    const bool     full  = (work->force_fallback != 0u) || (n > kMaxHeadScreenCandidates);
    const uint32_t limit = full ? vocab : n;

    unsigned long long best = 0ull;
    for (uint32_t slot = blockIdx.x * 8u + warp; slot < limit; slot += gridDim.x * 8u) {
        const uint32_t row = full ? slot : work->cand_ids[slot];
        const float    v   = qw4c_exact_dot(w + uint64_t(row) * uint64_t(dim), x, dim, lane);
        if (lane == 0u) {
            const unsigned long long k = qw4_hs_pack(v, row);
            if (k > best) {
                best = k;
            }
        }
    }
    if (lane == 0u && best != 0ull) {
        atomicMax(&work->best_key, best);
    }
}

// Batched HeadScreen strict exact threshold dot. Grid (1, batch_bucket) x 32: one warp per live sequence.
__global__ void qw4_head_exact_best_batch(const Qw4BatchCtrl* ctrl, const uint16_t* w, const uint16_t* x,
                                          Qw4HeadScreenWork* work_arr, uint32_t batch_bucket, uint32_t dim,
                                          uint32_t tier2_only) {
    const uint32_t b = blockIdx.y;
    if (b >= qw4_minu(ctrl->active_count, batch_bucket)) {
        return; // block-uniform
    }
    Qw4HeadScreenWork* work = &work_arr[b];
    if (work->force_fallback != 0u || (tier2_only != 0u && work->used_tier2 == 0u)) {
        return;
    }
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = qw4_hs_unpack_row(work->approx_best_key);
    const float    t    = qw4c_exact_dot(w + uint64_t(row) * uint64_t(dim), x + uint64_t(b) * uint64_t(dim), dim, lane);
    if (lane == 0u) {
        work->threshold  = t;
        work->approx_row = row;
        if ((__float_as_uint(t) & 0x7F800000u) == 0x7F800000u) { // inf / NaN threshold: screening is unsound
            work->force_fallback = 1u;
        }
    }
}

// Batched HeadScreen strict exact candidate verification / full-vocab fallback.
// Grid (min(ceil(V / 8), 1024), batch_bucket) x 256 (8 warps per block, grid-stride over candidates or full V).
__global__ void qw4_head_exact_verify_batch(const Qw4BatchCtrl* ctrl, const uint16_t* w, const uint16_t* x,
                                            Qw4HeadScreenWork* work_arr, uint32_t batch_bucket, uint32_t vocab,
                                            uint32_t dim) {
    const uint32_t b = blockIdx.y;
    if (b >= qw4_minu(ctrl->active_count, batch_bucket)) {
        return; // block-uniform
    }
    Qw4HeadScreenWork* work  = &work_arr[b];
    const uint32_t     warp  = threadIdx.x >> 5;
    const uint32_t     lane  = threadIdx.x & 31u;
    const uint32_t     n     = work->num_cand;
    const bool         full  = (work->force_fallback != 0u) || (n > kMaxHeadScreenCandidates);
    const uint32_t     limit = full ? vocab : n;
    const uint16_t*    xb    = x + uint64_t(b) * uint64_t(dim);

    unsigned long long best = 0ull;
    for (uint32_t slot = blockIdx.x * 8u + warp; slot < limit; slot += gridDim.x * 8u) {
        const uint32_t row = full ? slot : work->cand_ids[slot];
        const float    v   = qw4c_exact_dot(w + uint64_t(row) * uint64_t(dim), xb, dim, lane);
        if (lane == 0u) {
            const unsigned long long k = qw4_hs_pack(v, row);
            if (k > best) {
                best = k;
            }
        }
    }
    if (lane == 0u && best != 0ull) {
        atomicMax(&work->best_key, best);
    }
}

} // namespace stator::qwen4::detail

// ===================================================================================================================
// Host launchers
// ===================================================================================================================
namespace stator::qwen4 {
namespace {

inline bool v_has(const BufferView& v, uint64_t bytes) noexcept { return v.valid() && v.size >= bytes; }

inline uint32_t or_def(uint32_t v, uint32_t d) noexcept { return v != 0u ? v : d; }

inline Status bad(const char* msg) { return Status::Err(ErrorCode::InvalidArgument, msg); }

inline Status cuda_fail(cudaError_t e, const char* what) {
    return Status::Err(ErrorCode::CudaError, std::string(what) + ": " + cudaGetErrorString(e));
}

inline cudaStream_t raw_of(CudaStream& s) noexcept { return static_cast<cudaStream_t>(s.raw_stream()); }

// bytes of a strided [rows, stride] x [heads, head_stride] x width BF16 tensor
inline uint64_t span2(uint32_t rows, uint32_t row_stride, uint32_t heads, uint32_t head_stride, uint32_t width,
                      uint32_t elem) noexcept {
    return (uint64_t(rows - 1u) * row_stride + uint64_t(heads - 1u) * head_stride + width) * elem;
}

// v0.18 rollback flags: re-read via std::getenv on EVERY launcher call (never cached; tests setenv / unsetenv at
// runtime). Under CUDA Graph capture the path is baked into the captured node; both paths are 0-bit identical (same
// write set, same bits), so a graph captured under either setting replays exactly the bits of the other and the
// GraphKey needs no toggle bit. qw4_env_flag_set (qw4_graph_ctrl.cuh) calls std::getenv on every invocation.
inline bool score_multi_enabled() noexcept { return !qw4_env_flag_set("STATOR_NO_V18_QSA_SCORE_MULTI"); }
inline bool attn_v2_enabled() noexcept { return !qw4_env_flag_set("STATOR_NO_V18_QSA_ATTN_V2"); }

// Host-side launch counters of the v0.18 paths (test observability only: proves the new kernels actually ran and
// that the live rollback toggles switch them off; relaxed, never read on the hot path).
std::atomic<uint64_t> g_v18_score_multi_launches{0u};
std::atomic<uint64_t> g_v18_attn_v2_launches{0u};

// Thread block cluster launch support of the current device (hardware property: cached once per process; only
// cudaGetDevice / cudaDeviceGetAttribute, both safe while a stream is being captured).
bool cluster_launch_supported() noexcept {
    static const bool ok = []() noexcept {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        int v = 0;
        if (cudaDeviceGetAttribute(&v, cudaDevAttrClusterLaunch, dev) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        return v != 0;
    }();
    return ok;
}

} // namespace

Status qw4_rope64_ctrl(CudaStream& s, const Qw4StepCtrl* ctrl, const RopeArgs& a) {
    if (ctrl == nullptr) return bad("rope64_ctrl: null ctrl");
    if (a.rows == 0 || a.rows > QW4_MAX_ROWS || a.heads == 0 || a.head_dim < QW4_ROT_DIM) return bad("rope64_ctrl: bad shape");
    const uint32_t xhs = or_def(a.x_head_stride, a.head_dim);
    const uint32_t yhs = or_def(a.y_head_stride, a.head_dim);
    const uint32_t xrs = or_def(a.x_row_stride, a.heads * xhs);
    const uint32_t yrs = or_def(a.y_row_stride, a.heads * yhs);
    if (!v_has(a.x, span2(a.rows, xrs, a.heads, xhs, a.head_dim, 2)) ||
        !v_has(a.y, span2(a.rows, yrs, a.heads, yhs, a.head_dim, 2)) || !v_has(a.inv_freq, QW4_ROT_PAIRS * 4u)) {
        return bad("rope64_ctrl: view too small");
    }
    Qw4RopeParams p{};
    p.rows          = a.rows;
    p.heads         = a.heads;
    p.head_dim      = a.head_dim;
    p.x_row_stride  = xrs;
    p.x_head_stride = xhs;
    p.y_row_stride  = yrs;
    p.y_head_stride = yhs;
    detail::qw4_rope64_ctrl<<<dim3(a.heads, a.rows), dim3(64), 0, raw_of(s)>>>(
        a.x.dev_ptr<const uint16_t>(), a.inv_freq.dev_ptr<const float>(), a.y.dev_ptr<uint16_t>(), ctrl, p);
    const cudaError_t e = cudaGetLastError();
    return e == cudaSuccess ? Status::Ok() : cuda_fail(e, "qw4_rope64_ctrl");
}

Status qw4_kv_append_ctrl(CudaStream& s, const Qw4StepCtrl* ctrl, const KvAppendArgs& a) {
    if (ctrl == nullptr) return bad("kv_append_ctrl: null ctrl");
    if (a.rows == 0 || a.rows > QW4_MAX_ROWS || a.hk == 0 || a.head_dim == 0 || a.page_tokens == 0) return bad("kv_append_ctrl: bad shape");
    const uint32_t w  = a.hk * a.head_dim;
    const uint32_t ks = or_def(a.k_row_stride, w);
    const uint32_t vs = or_def(a.v_row_stride, w);
    if (!v_has(a.k, (uint64_t(a.rows - 1u) * ks + w) * 2u) || !v_has(a.v, (uint64_t(a.rows - 1u) * vs + w) * 2u) ||
        !a.k_pool.valid() || !a.v_pool.valid()) {
        return bad("kv_append_ctrl: view too small / pools required");
    }
    // The ctrl page table takes precedence; the launcher argument is only a fallback.
    Qw4KvAppendParams p{};
    p.rows         = a.rows;
    p.hk           = a.hk;
    p.head_dim     = a.head_dim;
    p.page_tokens  = a.page_tokens;
    p.k_row_stride = ks;
    p.v_row_stride = vs;
    detail::qw4_kv_append_ctrl<<<dim3((w + 255u) / 256u, a.rows), dim3(256), 0, raw_of(s)>>>(
        a.k.dev_ptr<const uint16_t>(), a.v.dev_ptr<const uint16_t>(),
        a.page_table.valid() ? a.page_table.dev_ptr<const int32_t>() : nullptr, a.k_pool.dev_ptr<uint16_t>(),
        a.v_pool.dev_ptr<uint16_t>(), ctrl, p);
    const cudaError_t e = cudaGetLastError();
    return e == cudaSuccess ? Status::Ok() : cuda_fail(e, "qw4_kv_append_ctrl");
}

Status qw4_qsa_compress_ctrl(CudaStream& s, const Qw4StepCtrl* ctrl, const QsaCompressArgs& a) {
    if (ctrl == nullptr) return bad("qsa_compress_ctrl: null ctrl");
    if (a.rows == 0 || a.rows > QW4_MAX_ROWS) return bad("qsa_compress_ctrl: bad rows");
    const uint32_t ks = or_def(a.k_stride, QW4_QSA_DIM);
    if (!v_has(a.k_rows, (uint64_t(a.rows - 1u) * ks + QW4_QSA_DIM) * 2u) ||
        !v_has(a.tail, QW4_QSA_RATIO * QW4_QSA_DIM * 2u) || !v_has(a.w_norm, QW4_QSA_DIM * 2u) ||
        !v_has(a.inv_freq, QW4_ROT_PAIRS * 4u) || !a.pool.valid()) {
        return bad("qsa_compress_ctrl: view too small");
    }
    Qw4QsaCompressParams p{};
    p.rows     = a.rows;
    p.k_stride = ks;
    p.eps      = a.eps;
    detail::qw4_qsa_compress_ctrl<<<dim3((a.rows + QW4_QSA_RATIO - 1u) / QW4_QSA_RATIO), dim3(QW4_QSA_DIM), 0,
                                    raw_of(s)>>>(a.k_rows.dev_ptr<const uint16_t>(), a.tail.dev_ptr<const uint16_t>(),
                                                 a.w_norm.dev_ptr<const uint16_t>(), a.inv_freq.dev_ptr<const float>(),
                                                 a.pool.dev_ptr<uint16_t>(), ctrl, p);
    const cudaError_t e = cudaGetLastError();
    return e == cudaSuccess ? Status::Ok() : cuda_fail(e, "qw4_qsa_compress_ctrl");
}

Status qw4_qsa_tail_commit_ctrl(CudaStream& s, const Qw4StepCtrl* ctrl, const QsaTailCommitArgs& a) {
    if (ctrl == nullptr) return bad("qsa_tail_commit_ctrl: null ctrl");
    const uint32_t ks = or_def(a.k_stride, QW4_QSA_DIM);
    // a.accepted is the capture-time upper bound (rows); the device reads ctrl->accepted.
    const uint32_t cap = a.accepted == 0 ? 1u : a.accepted;
    if (!v_has(a.k_rows, (uint64_t(cap - 1u) * ks + QW4_QSA_DIM) * 2u) ||
        !v_has(a.tail, QW4_QSA_RATIO * QW4_QSA_DIM * 2u)) {
        return bad("qsa_tail_commit_ctrl: view too small");
    }
    Qw4QsaTailParams p{};
    p.k_stride = ks;
    detail::qw4_qsa_tail_commit_ctrl<<<dim3(1), dim3(QW4_QSA_DIM), 0, raw_of(s)>>>(
        a.k_rows.dev_ptr<const uint16_t>(), a.tail.dev_ptr<uint16_t>(), ctrl, p);
    const cudaError_t e = cudaGetLastError();
    return e == cudaSuccess ? Status::Ok() : cuda_fail(e, "qw4_qsa_tail_commit_ctrl");
}

Status qw4_qsa_score_ctrl(CudaStream& s, const Qw4StepCtrl* ctrl, const QsaScoreArgs& a) {
    if (ctrl == nullptr) return bad("qsa_score_ctrl: null ctrl");
    if (a.rows == 0 || a.rows > QW4_MAX_ROWS || a.n_heads == 0 || a.score_stride == 0) return bad("qsa_score_ctrl: bad shape (score_stride required)");
    const uint32_t qrs = or_def(a.q_row_stride, a.n_heads * a.q_head_stride);
    if (!v_has(a.q, span2(a.rows, qrs, a.n_heads, a.q_head_stride, QW4_QSA_DIM, 2)) ||
        !v_has(a.pool, uint64_t(a.score_stride) * QW4_QSA_DIM * 2u) ||
        !v_has(a.scores, uint64_t(a.rows) * a.score_stride * 4u)) {
        return bad("qsa_score_ctrl: view too small");
    }
    Qw4QsaScoreParams p{};
    p.rows          = a.rows;
    p.n_heads       = a.n_heads;
    p.q_row_stride  = qrs;
    p.q_head_stride = a.q_head_stride;
    p.score_stride  = a.score_stride;
    p.n_groups      = a.score_stride;
    // v0.18 multi-row tile kernel (one pool pass for all rows); STATOR_NO_V18_QSA_SCORE_MULTI=1 => v0.2 kernel.
    const bool multi = score_multi_enabled() && a.n_heads <= detail::kQw4cScoreMaxHeads &&
                       (a.pool.dev_addr & 15u) == 0u;
    if (multi) {
        const uint32_t tiles = (a.score_stride + detail::kQw4cScoreTile - 1u) / detail::kQw4cScoreTile;
        detail::qw4_qsa_score_multi_ctrl<<<dim3(std::min(tiles, detail::kQw4cScoreMaxGrid)),
                                           dim3(detail::kQw4cScoreTile, a.rows), 0, raw_of(s)>>>(
            a.q.dev_ptr<const uint16_t>(), a.pool.dev_ptr<const uint16_t>(), a.scores.dev_ptr<float>(), ctrl, p);
        g_v18_score_multi_launches.fetch_add(1u, std::memory_order_relaxed);
    } else {
        detail::qw4_qsa_score_ctrl<<<dim3((a.score_stride + 255u) / 256u, a.rows), dim3(256), 0, raw_of(s)>>>(
            a.q.dev_ptr<const uint16_t>(), a.pool.dev_ptr<const uint16_t>(), a.scores.dev_ptr<float>(), ctrl, p);
    }
    const cudaError_t e = cudaGetLastError();
    return e == cudaSuccess ? Status::Ok() : cuda_fail(e, "qw4_qsa_score_ctrl");
}

Status qw4_qsa_topk_ctrl(CudaStream& s, const Qw4StepCtrl* ctrl, const QsaTopkArgs& a) {
    if (ctrl == nullptr) return bad("qsa_topk_ctrl: null ctrl");
    if (a.rows == 0 || a.rows > QW4_MAX_ROWS || a.budget_groups == 0 || a.score_stride == 0) return bad("qsa_topk_ctrl: bad shape (score_stride required)");
    const uint32_t sls = or_def(a.sel_stride, a.budget_groups);
    if (!v_has(a.scores, uint64_t(a.rows) * a.score_stride * 4u) || !v_has(a.sel, uint64_t(a.rows) * sls * 4u) ||
        !v_has(a.sel_count, uint64_t(a.rows) * 4u)) {
        return bad("qsa_topk_ctrl: view too small");
    }
    Qw4QsaTopkParams p{};
    p.rows          = a.rows;
    p.budget_groups = a.budget_groups;
    p.score_stride  = a.score_stride;
    p.sel_stride    = sls;
    detail::qw4_qsa_topk_ctrl<<<dim3(a.rows), dim3(1024), 0, raw_of(s)>>>(
        a.scores.dev_ptr<const float>(), a.sel.dev_ptr<int32_t>(), a.sel_count.dev_ptr<uint32_t>(), ctrl, p);
    const cudaError_t e = cudaGetLastError();
    return e == cudaSuccess ? Status::Ok() : cuda_fail(e, "qw4_qsa_topk_ctrl");
}

Status qw4_attn_decode_ctrl(CudaStream& s, const Qw4StepCtrl* ctrl, const AttnArgs& a) {
    if (ctrl == nullptr) return bad("attn_decode_ctrl: null ctrl");
    if (a.rows == 0 || a.rows > QW4_MAX_ROWS || a.heads == 0 || a.hk == 0 || (a.heads % a.hk) != 0) return bad("attn_decode_ctrl: bad head geometry");
    if (a.head_dim < 32 || a.head_dim > QW4_ATTN_MAX_HEAD_DIM || (a.head_dim % 32u) != 0) return bad("attn_decode_ctrl: head_dim must be multiple 32 in [32, 256]");
    if (a.page_tokens == 0) return bad("attn_decode_ctrl: page_tokens must be > 0");
    const uint32_t qhs = or_def(a.q_head_stride, a.head_dim);
    const uint32_t ghs = or_def(a.g_head_stride, a.head_dim);
    const uint32_t ohs = or_def(a.o_head_stride, a.head_dim);
    const uint32_t qrs = or_def(a.q_row_stride, a.heads * qhs);
    const uint32_t grs = or_def(a.g_row_stride, a.heads * ghs);
    const uint32_t ors = or_def(a.o_row_stride, a.heads * ohs);
    if (!v_has(a.q, span2(a.rows, qrs, a.heads, qhs, a.head_dim, 2)) ||
        !v_has(a.gate, span2(a.rows, grs, a.heads, ghs, a.head_dim, 2)) ||
        !v_has(a.out, span2(a.rows, ors, a.heads, ohs, a.head_dim, 2)) || !a.k_pool.valid() || !a.v_pool.valid()) {
        return bad("attn_decode_ctrl: view too small / pools required");
    }
    if (!v_has(a.sel, uint64_t(a.rows) * a.sel_stride * 4u) || !v_has(a.sel_count, uint64_t(a.rows) * 4u)) {
        return bad("attn_decode_ctrl: sel / sel_count views are required (read when ctrl->sparse != 0)");
    }
    Qw4AttnParams p{};
    p.rows          = a.rows;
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
    p.sel_stride    = a.sel_stride;
    p.scale         = a.scale > 0.0f ? a.scale : 1.0f / std::sqrt(static_cast<float>(a.head_dim));
    const bool vec256 = (a.head_dim == 256u) && ((a.q.dev_addr & 15u) == 0u) && ((qrs & 7u) == 0u) &&
                        ((qhs & 7u) == 0u) && ((a.k_pool.dev_addr & 15u) == 0u) && ((a.v_pool.dev_addr & 15u) == 0u);
    // v0.18 clustered cp.async v2 (bitwise == vec256); STATOR_NO_V18_QSA_ATTN_V2=1 => vec256.
    const bool v2 = vec256 && ((a.heads / a.hk) % detail::kQw4cV2Heads) == 0u && attn_v2_enabled() &&
                    cluster_launch_supported();
    if (v2) {
        cudaLaunchAttribute attr[1];
        attr[0].id               = cudaLaunchAttributeClusterDimension;
        attr[0].val.clusterDim.x = detail::kQw4cV2Cluster;
        attr[0].val.clusterDim.y = 1u;
        attr[0].val.clusterDim.z = 1u;
        cudaLaunchConfig_t cfg{};
        cfg.gridDim          = dim3(detail::kQw4cV2Cluster * (a.heads / detail::kQw4cV2Heads), a.rows);
        cfg.blockDim         = dim3(detail::kQw4cV2Threads);
        cfg.dynamicSmemBytes = 0;
        cfg.stream           = raw_of(s);
        cfg.attrs            = attr;
        cfg.numAttrs         = 1;
        const cudaError_t le = cudaLaunchKernelEx(
            &cfg, detail::qw4_attn_decode_ctrl_v2, a.q.dev_ptr<const uint16_t>(), a.gate.dev_ptr<const uint16_t>(),
            a.k_pool.dev_ptr<const uint16_t>(), a.v_pool.dev_ptr<const uint16_t>(),
            a.page_table.valid() ? a.page_table.dev_ptr<const int32_t>() : nullptr, a.sel.dev_ptr<const int32_t>(),
            a.sel_count.dev_ptr<const uint32_t>(), a.out.dev_ptr<uint16_t>(), ctrl, p);
        if (le != cudaSuccess) {
            (void)cudaGetLastError();
            return cuda_fail(le, "qw4_attn_decode_ctrl_v2");
        }
        g_v18_attn_v2_launches.fetch_add(1u, std::memory_order_relaxed);
    } else if (vec256) {
        detail::qw4_attn_decode_ctrl_vec256<<<dim3(a.heads, a.rows), dim3(512), 0, raw_of(s)>>>(
            a.q.dev_ptr<const uint16_t>(), a.gate.dev_ptr<const uint16_t>(), a.k_pool.dev_ptr<const uint16_t>(),
            a.v_pool.dev_ptr<const uint16_t>(), a.page_table.valid() ? a.page_table.dev_ptr<const int32_t>() : nullptr,
            a.sel.dev_ptr<const int32_t>(), a.sel_count.dev_ptr<const uint32_t>(), a.out.dev_ptr<uint16_t>(), ctrl, p);
    } else {
        detail::qw4_attn_decode_ctrl<<<dim3(a.heads, a.rows), dim3(256), 0, raw_of(s)>>>(
            a.q.dev_ptr<const uint16_t>(), a.gate.dev_ptr<const uint16_t>(), a.k_pool.dev_ptr<const uint16_t>(),
            a.v_pool.dev_ptr<const uint16_t>(), a.page_table.valid() ? a.page_table.dev_ptr<const int32_t>() : nullptr,
            a.sel.dev_ptr<const int32_t>(), a.sel_count.dev_ptr<const uint32_t>(), a.out.dev_ptr<uint16_t>(), ctrl, p);
    }
    const cudaError_t e = cudaGetLastError();
    return e == cudaSuccess ? Status::Ok() : cuda_fail(e, "qw4_attn_decode_ctrl");
}

Status qw4_ple_ids_ctrl(CudaStream& s, const Qw4StepCtrl* ctrl, const PleIdsArgs& a) {
    if (ctrl == nullptr) return bad("ple_ids_ctrl: null ctrl");
    if (a.rows == 0 || a.rows > QW4_MAX_ROWS) return bad("ple_ids_ctrl: bad rows");
    if (!v_has(a.consts, sizeof(Qw4PleHashConsts)) || !v_has(a.row_ids, uint64_t(a.rows) * QW4_PLE_HEADS * 4u) ||
        (a.consts.dev_addr % 8u) != 0u) {
        return bad("ple_ids_ctrl: view too small / consts must be 8-byte aligned");
    }
    Qw4PleIdsParams p{};
    p.rows = a.rows;
    p.eos  = a.eos;
    p.ctx0 = a.ctx0;
    p.ctx1 = a.ctx1;
    detail::qw4_ple_ids_ctrl<<<dim3((a.rows + 63u) / 64u), dim3(64), 0, raw_of(s)>>>(
        a.ids.valid() ? a.ids.dev_ptr<const int32_t>() : nullptr, a.consts.dev_ptr<const Qw4PleHashConsts>(),
        a.row_ids.dev_ptr<uint32_t>(), ctrl, p);
    const cudaError_t e = cudaGetLastError();
    return e == cudaSuccess ? Status::Ok() : cuda_fail(e, "qw4_ple_ids_ctrl");
}

namespace detail {

Status head_exact_best_launch(void* raw_stream, const uint16_t* lm_head, const uint16_t* x, Qw4HeadScreenWork* work,
                              uint32_t dim, uint32_t tier2_only) {
    qw4_head_exact_best<<<dim3(1), dim3(32), 0, static_cast<cudaStream_t>(raw_stream)>>>(
        lm_head, x, work, dim, tier2_only);
    const cudaError_t e = cudaGetLastError();
    return e == cudaSuccess ? Status::Ok() : cuda_fail(e, "qw4_head_exact_best");
}

Status head_exact_verify_launch(void* raw_stream, const uint16_t* lm_head, const uint16_t* x,
                                Qw4HeadScreenWork* work, uint32_t vocab, uint32_t dim) {
    // Capped grid-stride launch: verifying <= kMaxHeadScreenCandidates rows never launches ~31K mostly-empty blocks.
    const uint32_t g_ver = std::min<uint32_t>((vocab + 7u) / 8u, 1024u);
    qw4_head_exact_verify<<<dim3(g_ver), dim3(256), 0, static_cast<cudaStream_t>(raw_stream)>>>(
        lm_head, x, work, vocab, dim);
    const cudaError_t e = cudaGetLastError();
    return e == cudaSuccess ? Status::Ok() : cuda_fail(e, "qw4_head_exact_verify");
}

Status head_exact_best_batch_launch(void* raw_stream, const Qw4BatchCtrl* d_ctrl, const uint16_t* lm_head,
                                    const uint16_t* x, Qw4HeadScreenWork* work, uint32_t batch_bucket, uint32_t dim,
                                    uint32_t tier2_only) {
    qw4_head_exact_best_batch<<<dim3(1u, batch_bucket), dim3(32), 0, static_cast<cudaStream_t>(raw_stream)>>>(
        d_ctrl, lm_head, x, work, batch_bucket, dim, tier2_only);
    const cudaError_t e = cudaGetLastError();
    return e == cudaSuccess ? Status::Ok() : cuda_fail(e, "qw4_head_exact_best_batch");
}

Status head_exact_verify_batch_launch(void* raw_stream, const Qw4BatchCtrl* d_ctrl, const uint16_t* lm_head,
                                      const uint16_t* x, Qw4HeadScreenWork* work, uint32_t batch_bucket,
                                      uint32_t vocab, uint32_t dim) {
    const uint32_t g_ver = std::min<uint32_t>((vocab + 7u) / 8u, 1024u);
    qw4_head_exact_verify_batch<<<dim3(g_ver, batch_bucket), dim3(256), 0, static_cast<cudaStream_t>(raw_stream)>>>(
        d_ctrl, lm_head, x, work, batch_bucket, vocab, dim);
    const cudaError_t e = cudaGetLastError();
    return e == cudaSuccess ? Status::Ok() : cuda_fail(e, "qw4_head_exact_verify_batch");
}

// Test-only hook (declared by tests/property/prop_qwen4_kernels.cu): cudaFuncGetAttributes of the v0.18 kernels,
// in order {qw4_qsa_score_multi_ctrl, qw4_attn_decode_ctrl_v2}. Fills up to `cap` entries; *n = kernels probed.
cudaError_t qw4_v18_func_attrs_for_test(uint32_t* local_bytes, uint32_t* num_regs, uint32_t cap, uint32_t* n) {
    cudaFuncAttributes fa[2]{};
    cudaError_t        e = cudaFuncGetAttributes(&fa[0], qw4_qsa_score_multi_ctrl);
    if (e == cudaSuccess) {
        e = cudaFuncGetAttributes(&fa[1], qw4_attn_decode_ctrl_v2);
    }
    if (e != cudaSuccess) {
        return e;
    }
    for (uint32_t k = 0u; k < 2u && k < cap; ++k) {
        local_bytes[k] = static_cast<uint32_t>(fa[k].localSizeBytes);
        num_regs[k]    = static_cast<uint32_t>(fa[k].numRegs);
    }
    *n = 2u;
    return cudaSuccess;
}

// Test-only hook: cumulative host-side launch counts of {qw4_qsa_score_multi_ctrl, qw4_attn_decode_ctrl_v2}.
void qw4_v18_launch_counts_for_test(uint64_t* score_multi, uint64_t* attn_v2) {
    *score_multi = g_v18_score_multi_launches.load(std::memory_order_relaxed);
    *attn_v2     = g_v18_attn_v2_launches.load(std::memory_order_relaxed);
}

} // namespace detail

} // namespace stator::qwen4
