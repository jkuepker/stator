// src/models/qwen4/kernels/qw4_solospec_draft_screen.cu — Qwen4 SoloSpec draft-pass kernels (sm_121a).
//
// Compiled with `--use_fast_math` (*_screen.cu filename rule; draft pass only — verification stays IEEE-strict).
// Kernels (all `qw4_*`):
//   qw4_solospec_soft_embed_screen       soft-token carry embedding + 4-stream HC init
//   qw4_solospec_block_moe_route_screen  block-shared MoE routing (Paper App. A.3, Eq. 9)
//   qw4_solospec_bidir_attn_screen       bidirectional intra-block attention (+ optional sparse prefix)
//   qw4_solospec_logits_topk_screen      per-row top-K (K <= 20) over [rows, vocab] F32 logits

#include "qw4_common.cuh"
#include "qw4_solospec_kernels.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <string>

namespace stator::qwen4::detail {

inline constexpr float kQw4sLog2e = 1.4426950408889634f;

// ===============================================================================================================
// 1. Soft-token Prediction Carry Embedding + 4-stream HC Init
// ===============================================================================================================
struct Qw4sSoftEmbedParams {
    uint32_t rows;
    uint32_t d_model;
    uint32_t hc_count;
    uint32_t vocab;
};

// Grid: (ceil_div(d_model, 256), rows), Block: 256.
__launch_bounds__(256, 2)
__global__ void qw4_solospec_soft_embed_screen(const SoloSpecCarryBlock* __restrict__ carry,
                                               const uint16_t* __restrict__ embed, uint16_t* __restrict__ x,
                                               Qw4sSoftEmbedParams p) {
    const uint32_t d = blockIdx.x * 256u + threadIdx.x;
    const uint32_t r = blockIdx.y;
    if (r >= p.rows || d >= p.d_model) return;

    const SoloSpecCarryRow& cr = carry->rows[r];
    float                   val = 0.0f;
    if (cr.k_valid == 0u) {
        const int32_t tid = cr.fallback_id;
        if (tid >= 0 && uint32_t(tid) < p.vocab) {
            val = qw4_bf2f(embed[uint64_t(tid) * p.d_model + d]);
        }
    } else {
        const uint32_t k = qw4_minu(cr.k_valid, kSoloSpecMaxCarryK);
        for (uint32_t i = 0u; i < k; ++i) {
            const int32_t tid = cr.ids[i];
            if (tid >= 0 && uint32_t(tid) < p.vocab) {
                val = fmaf(cr.probs[i], qw4_bf2f(embed[uint64_t(tid) * p.d_model + d]), val);
            }
        }
    }
    const uint16_t bits = qw4_f2bf(val);
    uint16_t*      dst  = x + uint64_t(r) * p.hc_count * p.d_model;
    for (uint32_t s = 0u; s < p.hc_count; ++s) {
        dst[uint64_t(s) * p.d_model + d] = bits;
    }
}

// ===============================================================================================================
// 2. Block-Shared MoE Routing (Paper App. A.3, Eq. 9)
// ===============================================================================================================
struct Qw4sBlockMoeParams {
    uint32_t rows;
    uint32_t n_experts;
    uint32_t k_e;
    float    eta;
};

// Single block (256 threads) covers all rows <= 32 and n_experts <= 512 in shared memory (zero global round-trips).
__launch_bounds__(256, 1)
__global__ void qw4_solospec_block_moe_route_screen(const uint16_t* __restrict__ logits, int32_t* __restrict__ ids,
                                                    uint16_t* __restrict__ weights, float* __restrict__ probs,
                                                    int32_t* __restrict__ union_ids, int32_t* __restrict__ union_count,
                                                    Qw4sBlockMoeParams p) {
    constexpr uint32_t kMaxE = 512u;
    __shared__ float   tg_scores[kMaxE];
    __shared__ uint8_t tg_chosen[kMaxE];
    __shared__ int32_t tg_shared[kSoloSpecMaxDraftExp];
    __shared__ float   tg_nu[kSoloSpecMaxBlock];
    __shared__ float   tg_red[8];

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t E    = p.n_experts;
    const uint32_t R    = p.rows;
    const uint32_t Ke   = p.k_e;

    // Step 1: Softmax each row of router logits into `probs[r, e]`.
    for (uint32_t r = 0u; r < R; ++r) {
        const uint16_t* lr = logits + uint64_t(r) * E;
        float*          pr = probs + uint64_t(r) * E;

        float lmax = -qw4_inf();
        for (uint32_t e = tid; e < E; e += 256u) {
            lmax = fmaxf(lmax, qw4_bf2f(lr[e]));
        }
        lmax = qw4_warp_max(lmax);
        if (lane == 0u) tg_red[warp] = lmax;
        __syncthreads();
        float rmax = tg_red[0];
#pragma unroll
        for (uint32_t w = 1u; w < 8u; ++w) rmax = fmaxf(rmax, tg_red[w]);
        __syncthreads();

        float lsum = 0.0f;
        for (uint32_t e = tid; e < E; e += 256u) {
            const float v = expf(qw4_bf2f(lr[e]) - rmax);
            pr[e]         = v;
            lsum         += v;
        }
        const float rsum = qw4_block_sum256(lsum, tg_red, warp, lane);
        const float inv  = (rsum > 0.0f) ? (1.0f / rsum) : 0.0f;
        for (uint32_t e = tid; e < E; e += 256u) {
            pr[e] *= inv;
        }
        __syncthreads();
    }

    // Step 2: Depth weights nu_r (matches solospec_detail::compute_block_shared_moe_cpu).
    if (tid == 0u) {
        float nu_sum = 0.0f;
        if (R == 1u) {
            tg_nu[0] = 1.0f;
            nu_sum   = 1.0f;
        } else {
            tg_nu[0] = 0.0f;
            for (uint32_t r = 1u; r < R; ++r) {
                const float w = (R <= 8u)
                                    ? ((r == 1u) ? 10.0f : float(10u - r))
                                    : fmaxf(1.0f, 10.0f - 9.0f * float(r - 1u) / float(R - 2u));
                tg_nu[r] = w;
                nu_sum  += w;
            }
        }
        const float inv_nu = (nu_sum > 0.0f) ? (1.0f / nu_sum) : 0.0f;
        for (uint32_t r = 0u; r < R; ++r) tg_nu[r] *= inv_nu;
    }
    __syncthreads();

    // Step 3: Pooled score s_e = sum_r (nu_r / sum nu) * probs[r, e].
    for (uint32_t e = tid; e < E; e += 256u) {
        float acc = 0.0f;
        for (uint32_t r = 0u; r < R; ++r) {
            acc = fmaf(tg_nu[r], probs[uint64_t(r) * E + e], acc);
        }
        tg_scores[e] = acc;
        tg_chosen[e] = 0u;
    }
    __syncthreads();

    // Step 4: Thread 0 selects reserves (top-2 draft1, top-2 pending0, top-1 draft2, top-1 draft3) + pooled fill, then sorts.
    if (tid == 0u) {
        uint32_t n_sel = 0u;
        auto add_top_of_row = [&](uint32_t r, uint32_t take) {
            if (r >= R || n_sel >= Ke) return;
            const float* pr = probs + uint64_t(r) * E;
            for (uint32_t t = 0u; t < take && n_sel < Ke; ++t) {
                int32_t best_e = -1;
                float   best_v = -qw4_inf();
                for (uint32_t e = 0u; e < E; ++e) {
                    if (tg_chosen[e] != 0u) continue;
                    if (pr[e] > best_v) {
                        best_v = pr[e];
                        best_e = int32_t(e);
                    }
                }
                if (best_e >= 0) {
                    tg_chosen[best_e]  = 1u;
                    tg_shared[n_sel++] = best_e;
                }
            }
        };
        if (R >= 2u) add_top_of_row(1u, 2u);
        add_top_of_row(0u, 2u);
        if (R >= 3u) add_top_of_row(2u, 1u);
        if (R >= 4u) add_top_of_row(3u, 1u);
        while (n_sel < Ke) {
            int32_t best_e = -1;
            float   best_s = -qw4_inf();
            for (uint32_t e = 0u; e < E; ++e) {
                if (tg_chosen[e] != 0u) continue;
                if (tg_scores[e] > best_s) {
                    best_s = tg_scores[e];
                    best_e = int32_t(e);
                }
            }
            if (best_e < 0) break;
            tg_chosen[best_e]  = 1u;
            tg_shared[n_sel++] = best_e;
        }
        // Insertion sort ascending for deterministic memory access.
        for (uint32_t i = 1u; i < n_sel; ++i) {
            const int32_t key = tg_shared[i];
            int32_t       j   = int32_t(i) - 1;
            while (j >= 0 && tg_shared[j] > key) {
                tg_shared[j + 1] = tg_shared[j];
                --j;
            }
            tg_shared[j + 1] = key;
        }
        for (uint32_t i = 0u; i < n_sel; ++i) union_ids[i] = tg_shared[i];
        *union_count = int32_t(n_sel);
    }
    __syncthreads();

    // Step 5: Per-row renormalized gates rho_tilde_{r,e} = rho_{r,e}^eta / sum rho^eta (one thread per row).
    if (tid < R) {
        const uint32_t r    = tid;
        const float*   pr   = probs + uint64_t(r) * E;
        int32_t*       rids = ids + uint64_t(r) * Ke;
        uint16_t*      rw   = weights + uint64_t(r) * Ke;
        float          sum  = 0.0f;
        const float    eta  = (p.eta > 0.0f) ? p.eta : 1.0f;
        // rho^eta is recomputed in the normalisation pass (<= kSoloSpecMaxDraftExp powf) instead of being kept in a
        // runtime-indexed local array, which would live in a 128-byte stack frame. Same inputs => same bits.
        const auto gate_pow = [pr, eta](int32_t e) -> float {
            const float pv = fmaxf(0.0f, pr[e]);
            return (pv > 0.0f) ? powf(pv, eta) : 0.0f;
        };
        for (uint32_t j = 0u; j < Ke; ++j) {
            const int32_t e = tg_shared[j];
            rids[j]         = e;
            sum            += gate_pow(e);
        }
        if (sum > 1e-12f) {
            const float inv = 1.0f / sum;
            for (uint32_t j = 0u; j < Ke; ++j) rw[j] = qw4_f2bf(gate_pow(tg_shared[j]) * inv);
        } else {
            const uint16_t eq = qw4_f2bf(1.0f / float(Ke));
            for (uint32_t j = 0u; j < Ke; ++j) rw[j] = eq;
        }
    }
}

// ===============================================================================================================
// 3. Bidirectional Intra-Block Attention (Draft Pass)
// ===============================================================================================================
__device__ __forceinline__ uint64_t qw4s_kv_addr(const int32_t* page_table, uint32_t pos, uint32_t page_tokens,
                                                 uint32_t hk, uint32_t kvh, uint32_t head_dim) {
    const uint64_t page = uint64_t(uint32_t(page_table[pos / page_tokens]));
    const uint64_t slot = uint64_t(pos % page_tokens);
    return ((page * uint64_t(page_tokens) + slot) * uint64_t(hk) + uint64_t(kvh)) * uint64_t(head_dim);
}

// Grid: (heads, rows), Block: 256 (8 warps).
// Every draft row r attends ALL prefix positions (dense [0, kv_len) or QSA-selected sparse prefix) PLUS
// ALL block positions [kv_len, kv_len + rows) bidirectionally!
__launch_bounds__(256, 2)
__global__ void qw4_solospec_bidir_attn_screen(const uint16_t* __restrict__ q, const uint16_t* __restrict__ gate,
                                               const uint16_t* __restrict__ k_pool, const uint16_t* __restrict__ v_pool,
                                               const int32_t* __restrict__ page_table, const int32_t* __restrict__ sel,
                                               const uint32_t* __restrict__ sel_count, uint16_t* __restrict__ out,
                                               Qw4AttnParams p) {
    __shared__ float tg_m[8];
    __shared__ float tg_l[8];
    __shared__ float tg_o[8][QW4_ATTN_MAX_HEAD_DIM];

    const uint32_t tid  = threadIdx.x;
    const uint32_t sg   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t h    = blockIdx.x;
    const uint32_t r    = blockIdx.y;
    if (r >= p.rows) return;

    const uint32_t  kv_len = p.pos0;
    const uint32_t  kvh    = h / qw4_maxu(p.heads / p.hk, 1u);
    const uint16_t* qr     = q + uint64_t(r) * p.q_row_stride + uint64_t(h) * p.q_head_stride;
    const float     sl2    = p.scale * kQw4sLog2e;
    const uint32_t  per    = p.head_dim / 32u;

    // Visible set:
    //   Dense : [0, kv_len + p.rows)
    //   Sparse: sel[r, 0..nsel-1] (compressed 4-tok groups) U [tail0, kv_len) U [kv_len, kv_len + p.rows)
    uint32_t       nsel4  = 0u;
    uint32_t       tail0  = 0u;
    uint32_t       nvis   = kv_len + p.rows;
    const int32_t* selrow = nullptr;
    if (p.sparse != 0u) {
        const uint32_t cg   = kv_len / QW4_QSA_RATIO;
        const uint32_t nsel = sel_count[r];
        selrow              = sel + uint64_t(r) * p.sel_stride;
        nsel4               = nsel * QW4_QSA_RATIO;
        tail0               = cg * QW4_QSA_RATIO;
        nvis                = nsel4 + (kv_len + p.rows - tail0);
    }

    float qf[8];
    float o[8];
    float m = -qw4_inf();
    float l = 0.0f;
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        qf[i] = (i < per) ? qw4_bf2f(qr[lane + 32u * i]) : 0.0f;
        o[i]  = 0.0f;
    }

    for (uint32_t i = sg; i < nvis; i += 8u) {
        const uint32_t pos = (p.sparse == 0u)
                                 ? i
                                 : ((i < nsel4) ? (uint32_t(selrow[i / QW4_QSA_RATIO]) * QW4_QSA_RATIO +
                                                   (i % QW4_QSA_RATIO))
                                                : (tail0 + (i - nsel4)));
        const uint64_t a   = qw4s_kv_addr(page_table, pos, p.page_tokens, p.hk, kvh, p.head_dim);
        float          acc = 0.0f;
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            if (e < per) {
                acc = fmaf(qf[e], qw4_bf2f(k_pool[a + lane + 32u * e]), acc);
            }
        }
        const float s2   = qw4_warp_sum(acc) * sl2;
        const float mn   = fmaxf(m, s2);
        const float corr = exp2f(m - mn);
        const float pe   = exp2f(s2 - mn);
        l                = fmaf(l, corr, pe);
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            if (e < per) {
                o[e] = fmaf(pe, qw4_bf2f(v_pool[a + lane + 32u * e]), o[e] * corr);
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
            const float f = (tg_m[s] == -qw4_inf()) ? 0.0f : exp2f(tg_m[s] - M);
            L             = fmaf(tg_l[s], f, L);
            O             = fmaf(tg_o[s][d], f, O);
        }
        const float attn_v = (L > 0.0f) ? (O / L) : 0.0f;
        const float gv     = qw4_sigmoid(qw4_bf2f(gr[d]));
        oo[d]              = qw4_f2bf(attn_v * gv);
    }
}

// ===============================================================================================================
// 4. Per-row Top-K Extraction over [rows, vocab] F32 Logits (K <= 20)
// ===============================================================================================================
struct Qw4sTopKParams {
    uint32_t rows;
    uint32_t vocab;
    uint32_t logit_stride;
    uint32_t k;
    float    inv_temp;
    uint32_t write_logp;
    uint32_t write_probs;
};

// Grid: (rows), Block: 256 (8 warps).
// Computes row max + log-sum-exp, then extracts exact top-K via K warp/block argmax passes (K <= 20: tiny & exact).
__launch_bounds__(256, 2)
__global__ void qw4_solospec_logits_topk_screen(const float* __restrict__ logits, int32_t* __restrict__ out_ids,
                                                float* __restrict__ out_logp, float* __restrict__ out_probs,
                                                Qw4sTopKParams p) {
    __shared__ float   tg_wval[8];
    __shared__ int32_t tg_wid[8];
    __shared__ int32_t tg_top_ids[kSoloSpecMaxTopK];
    __shared__ float   tg_top_vals[kSoloSpecMaxTopK];
    __shared__ float   tg_red[8];

    const uint32_t r    = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    if (r >= p.rows) return;

    const float*   row = logits + uint64_t(r) * p.logit_stride;
    const uint32_t V   = p.vocab;
    const uint32_t K   = qw4_minu(p.k, qw4_minu(kSoloSpecMaxTopK, V));

    // Pass 1: Row max + sum(exp((x - max) * inv_temp)) for exact log-softmax.
    float lmax = -qw4_inf();
    for (uint32_t v = tid; v < V; v += 256u) {
        const float x = row[v] * p.inv_temp;
        if (!qw4_isnan(x)) lmax = fmaxf(lmax, x);
    }
    lmax = qw4_warp_max(lmax);
    if (lane == 0u) tg_red[warp] = lmax;
    __syncthreads();
    float rmax = tg_red[0];
#pragma unroll
    for (uint32_t w = 1u; w < 8u; ++w) rmax = fmaxf(rmax, tg_red[w]);
    __syncthreads();

    float lsum = 0.0f;
    for (uint32_t v = tid; v < V; v += 256u) {
        const float x = row[v] * p.inv_temp;
        if (!qw4_isnan(x)) lsum += expf(x - rmax);
    }
    const float rsum = qw4_block_sum256(lsum, tg_red, warp, lane);
    const float lse  = rmax + logf(fmaxf(rsum, 1e-30f));

    // Pass 2: Extract top-K (lowest-id tie break) via iterative exclusion.
    for (uint32_t ki = 0u; ki < K; ++ki) {
        float   bval = -qw4_inf();
        int32_t bid  = -1;
        for (uint32_t v = tid; v < V; v += 256u) {
            bool skip = false;
            for (uint32_t prev = 0u; prev < ki; ++prev) {
                if (tg_top_ids[prev] == int32_t(v)) {
                    skip = true;
                    break;
                }
            }
            if (skip) continue;
            const float x = row[v] * p.inv_temp;
            if (!qw4_isnan(x) && (x > bval || (x == bval && (bid < 0 || int32_t(v) < bid)))) {
                bval = x;
                bid  = int32_t(v);
            }
        }
        // Warp reduction
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float   ov = __shfl_xor_sync(kQw4FullMask, bval, off);
            const int32_t oi = __shfl_xor_sync(kQw4FullMask, bid, off);
            if (ov > bval || (ov == bval && oi >= 0 && (bid < 0 || oi < bid))) {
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
            float   best_v = -qw4_inf();
            int32_t best_i = -1;
            for (uint32_t w = 0u; w < 8u; ++w) {
                if (tg_wval[w] > best_v ||
                    (tg_wval[w] == best_v && tg_wid[w] >= 0 && (best_i < 0 || tg_wid[w] < best_i))) {
                    best_v = tg_wval[w];
                    best_i = tg_wid[w];
                }
            }
            tg_top_ids[ki]  = best_i;
            tg_top_vals[ki] = best_v;
        }
        __syncthreads();
    }

    if (tid < p.k) {
        const uint64_t idx = uint64_t(r) * p.k + tid;
        if (tid < K && tg_top_ids[tid] >= 0) {
            out_ids[idx]      = tg_top_ids[tid];
            const float lp    = tg_top_vals[tid] - lse;
            if (p.write_logp != 0u) out_logp[idx] = lp;
            if (p.write_probs != 0u) out_probs[idx] = expf(lp);
        } else {
            out_ids[idx] = -1;
            if (p.write_logp != 0u) out_logp[idx] = -qw4_inf();
            if (p.write_probs != 0u) out_probs[idx] = 0.0f;
        }
    }
}

} // namespace stator::qwen4::detail

namespace stator::qwen4 {

namespace {
Status scr_bad(const char* msg) { return Status::Err(ErrorCode::InvalidArgument, msg); }
Status scr_cuda(cudaError_t e, const char* what) {
    return Status::Err(ErrorCode::BackendError, std::string(what) + ": " + cudaGetErrorString(e));
}
cudaStream_t scr_raw(CudaStream& s) noexcept { return static_cast<cudaStream_t>(s.raw_stream()); }
} // namespace

Status dispatch_solospec_soft_embed_hc_init(CudaStream& s, const SoloSpecSoftEmbedArgs& a) {
    if (a.rows == 0u || a.rows > kSoloSpecMaxBlock || a.d_model == 0u || a.hc_count == 0u || a.vocab == 0u) {
        return scr_bad("solospec_soft_embed: invalid dimensions");
    }
    if (!a.carry.valid() || !a.embed.valid() || !a.x.valid() || a.carry.size < sizeof(SoloSpecCarryBlock)) {
        return scr_bad("solospec_soft_embed: invalid buffer view");
    }
    const detail::Qw4sSoftEmbedParams p{a.rows, a.d_model, a.hc_count, a.vocab};
    const dim3                        g(detail::qw4_ceil_div(a.d_model, 256u), a.rows, 1u);
    detail::qw4_solospec_soft_embed_screen<<<g, 256u, 0, scr_raw(s)>>>(
        reinterpret_cast<const SoloSpecCarryBlock*>(a.carry.dev_addr),
        reinterpret_cast<const uint16_t*>(a.embed.dev_addr), reinterpret_cast<uint16_t*>(a.x.dev_addr), p);
    const cudaError_t e = cudaGetLastError();
    return (e == cudaSuccess) ? Status::Ok() : scr_cuda(e, "qw4_solospec_soft_embed_screen");
}

Status dispatch_solospec_block_moe_route(CudaStream& s, const SoloSpecBlockMoeRouteArgs& a) {
    if (a.rows == 0u || a.rows > kSoloSpecMaxBlock || a.n_experts == 0u || a.n_experts > 512u || a.k_e == 0u ||
        a.k_e > a.n_experts || a.k_e > kSoloSpecMaxDraftExp) {
        return scr_bad("solospec_block_moe_route: invalid dimensions");
    }
    if (!a.logits.valid() || !a.ids.valid() || !a.weights.valid() || !a.probs.valid() || !a.union_ids.valid() ||
        !a.union_count.valid()) {
        return scr_bad("solospec_block_moe_route: invalid buffer view");
    }
    const detail::Qw4sBlockMoeParams p{a.rows, a.n_experts, a.k_e, a.eta};
    detail::qw4_solospec_block_moe_route_screen<<<1u, 256u, 0, scr_raw(s)>>>(
        reinterpret_cast<const uint16_t*>(a.logits.dev_addr), reinterpret_cast<int32_t*>(a.ids.dev_addr),
        reinterpret_cast<uint16_t*>(a.weights.dev_addr), reinterpret_cast<float*>(a.probs.dev_addr),
        reinterpret_cast<int32_t*>(a.union_ids.dev_addr), reinterpret_cast<int32_t*>(a.union_count.dev_addr), p);
    const cudaError_t e = cudaGetLastError();
    return (e == cudaSuccess) ? Status::Ok() : scr_cuda(e, "qw4_solospec_block_moe_route_screen");
}

Status dispatch_solospec_bidir_attn(CudaStream& s, const SoloSpecBidirAttnArgs& a) {
    if (a.rows == 0u || a.rows > kSoloSpecMaxBlock || a.heads == 0u || a.hk == 0u || a.head_dim == 0u ||
        a.head_dim > QW4_ATTN_MAX_HEAD_DIM || (a.head_dim % 32u) != 0u || a.page_tokens == 0u) {
        return scr_bad("solospec_bidir_attn: invalid dimensions");
    }
    if (!a.q.valid() || !a.gate.valid() || !a.k_pool.valid() || !a.v_pool.valid() || !a.page_table.valid() ||
        !a.out.valid()) {
        return scr_bad("solospec_bidir_attn: invalid buffer view");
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
    const dim3 g(a.heads, a.rows, 1u);
    detail::qw4_solospec_bidir_attn_screen<<<g, 256u, 0, scr_raw(s)>>>(
        reinterpret_cast<const uint16_t*>(a.q.dev_addr), reinterpret_cast<const uint16_t*>(a.gate.dev_addr),
        reinterpret_cast<const uint16_t*>(a.k_pool.dev_addr), reinterpret_cast<const uint16_t*>(a.v_pool.dev_addr),
        reinterpret_cast<const int32_t*>(a.page_table.dev_addr),
        a.sel.valid() ? reinterpret_cast<const int32_t*>(a.sel.dev_addr) : nullptr,
        a.sel_count.valid() ? reinterpret_cast<const uint32_t*>(a.sel_count.dev_addr) : nullptr,
        reinterpret_cast<uint16_t*>(a.out.dev_addr), p);
    const cudaError_t e = cudaGetLastError();
    return (e == cudaSuccess) ? Status::Ok() : scr_cuda(e, "qw4_solospec_bidir_attn_screen");
}

Status dispatch_solospec_logits_topk(CudaStream& s, const SoloSpecTopKArgs& a) {
    if (a.rows == 0u || a.vocab == 0u || a.k == 0u || a.k > kSoloSpecMaxTopK || a.logit_stride < a.vocab) {
        return scr_bad("solospec_logits_topk: invalid dimensions");
    }
    if (!a.logits.valid() || !a.out_ids.valid()) {
        return scr_bad("solospec_logits_topk: invalid buffer view");
    }
    const float inv_t = (a.temperature > 0.0f) ? (1.0f / a.temperature) : 1.0f;
    const detail::Qw4sTopKParams p{a.rows, a.vocab, a.logit_stride, a.k, inv_t, a.out_logp.valid() ? 1u : 0u,
                                   a.out_probs.valid() ? 1u : 0u};
    detail::qw4_solospec_logits_topk_screen<<<a.rows, 256u, 0, scr_raw(s)>>>(
        reinterpret_cast<const float*>(a.logits.dev_addr), reinterpret_cast<int32_t*>(a.out_ids.dev_addr),
        a.out_logp.valid() ? reinterpret_cast<float*>(a.out_logp.dev_addr) : nullptr,
        a.out_probs.valid() ? reinterpret_cast<float*>(a.out_probs.dev_addr) : nullptr, p);
    const cudaError_t e = cudaGetLastError();
    return (e == cudaSuccess) ? Status::Ok() : scr_cuda(e, "qw4_solospec_logits_topk_screen");
}

} // namespace stator::qwen4
