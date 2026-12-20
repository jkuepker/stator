// src/models/muse_glimmer/kernels/mg_dflash_tree_exact.cu — Muse-Glimmer-1.5 DFlash-2 best-first expected-token tree
// selector (Wave D2), IEEE-strict (sm_121a).
//
// Compiled WITHOUT fast math (CMake `_exact` filename rule: --ftz=false --prec-div=true --prec-sqrt=true). Every rounding
// is an explicit round-to-nearest intrinsic (__fmul_rn / __fadd_rn / __fsub_rn / __fdiv_rn / __fmaf_rn); libdevice
// expf / tanhf only. No tcgen05 / TMEM. All per-node / frontier state lives in __shared__ memory and every per-thread
// value is a scalar => STACK:0 LOCAL:0 (mg_df_tree_kernel_attrs_for_test). Contract: mg_dflash_tree_exact.hpp.
//
// The candidate scoring below is a verbatim copy of mg_df_selector_kernel's (mg_dflash_exact.cu) helpers and lane order,
// so the best child of a node is bitwise the greedy selector's pick / probability for the same predecessor.
//
// Wave E-A: STRICTLY CHAIN-PRESERVING. Phase 1 appends the greedy main chain (nodes 1 .. c, bitwise
// mg_df_selector_kernel) while every runner-up of every chain row enters the frontier; Phase 2 spends the remaining
// budget best-first on off-chain branches. (The D2 pure best-first order let uncalibrated p_parent * p_j cut the main
// chain 15 -> 6..8 in favour of +1-token depth-1 alternates: -21% acceptance on TP = 2.)

#include "mg_dflash_tree_exact.hpp"

#include "../mg_tree_spec.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <string>

namespace stator::muse_glimmer::kernels {

static_assert(kMgDfTreeMaxNodes <= kMgTreeMaxNodes, "tree selector nodes fit the tree verify rows (32 <= 64)");
static_assert(kMgDfTreeMaxDepth == kMgTreeMaxDraft, "tree selector depth == DFlash-2 max draft");
static_assert(kMgDfTreeMaxDepth < kMgDfMaxBlock, "hp / candidate rows exist for every expanded depth");
static_assert(kMgDfTreeFrontierCap >= (kMgDfTreeMaxNodes - 1u) + kMgDfTopK, "frontier holds survivors + one row");

namespace {

// =====================================================================================================================
// Host helpers (== mg_dflash_exact.cu)
// =====================================================================================================================
Status bad(const char* fn, const char* what) {
    return Status::Err(ErrorCode::InvalidArgument, std::string(fn) + ": " + what);
}
Status launch_status(const char* fn) {
    const cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) return Status::Ok();
    return Status::Err(ErrorCode::BackendError, std::string(fn) + ": " + cudaGetErrorString(e));
}

// =====================================================================================================================
// Device helpers (verbatim copies of mg_dflash_exact.cu's, bitwise contract shared with mg_df_selector_kernel)
// =====================================================================================================================
constexpr uint32_t kFull = 0xFFFFFFFFu;

__device__ __forceinline__ float bf2f(uint32_t b) { return __uint_as_float((b & 0xFFFFu) << 16); }

__device__ __forceinline__ float neg_inf() { return __uint_as_float(0xFF800000u); }
__device__ __forceinline__ float sanitize(float v) { return v != v ? neg_inf() : v; }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = __fadd_rn(v, __shfl_xor_sync(kFull, v, off));
    return v;
}

// (value, id) candidate order with "absent" (id < 0) below everything.
__device__ __forceinline__ bool cand_better(float va, int32_t ia, float vb, int32_t ib) {
    if (ia < 0) return false;
    if (ib < 0) return true;
    return mg_df_better(va, ia, vb, ib);
}

__device__ __forceinline__ float sel_softcap(float v, float mult, float cap) {
    const float x = __fmul_rn(v, mult);
    return cap > 0.0f ? __fmul_rn(cap, tanhf(__fdiv_rn(x, cap))) : x;
}

// =====================================================================================================================
// Best-first tree selector (one block of 256 threads)
// =====================================================================================================================
constexpr uint32_t kTreeThreads = 256;
static_assert(kTreeThreads >= kMgDfMaxSelRank, "one thread per selector rank element");
static_assert(kTreeThreads >= kMgDfTreeFrontierCap, "one thread per merge candidate");
static_assert(kTreeThreads / 32u * 2u == kMgDfTopK, "8 warps x 2 candidates == 16");

__global__ void mg_df_tree_selector_kernel(const float* __restrict__ hp, const uint16_t* __restrict__ pcb,
                                           const uint16_t* __restrict__ scb, const int32_t* __restrict__ cid,
                                           const float* __restrict__ cval, int32_t anchor_h, uint32_t K,
                                           uint32_t max_nodes, uint32_t V, uint32_t rank, float mult, float cap,
                                           float min_p, MgDfTreePackDev* __restrict__ out,
                                           const MgDfStepParamsDev* dp) {
    // ---- tree nodes
    __shared__ int32_t nd_id[kMgDfTreeMaxNodes];
    __shared__ int32_t nd_par[kMgDfTreeMaxNodes];
    __shared__ int32_t nd_dep[kMgDfTreeMaxNodes];
    __shared__ float   nd_p[kMgDfTreeMaxNodes];
    // ---- double-buffered frontier (sorted best-first; live entries [head, head + n) of buffer `buf`)
    __shared__ float   fr_p[2][kMgDfTreeFrontierCap];
    __shared__ int32_t fr_par[2][kMgDfTreeFrontierCap];
    __shared__ int32_t fr_j[2][kMgDfTreeFrontierCap];
    __shared__ int32_t fr_id[2][kMgDfTreeFrontierCap];
    // ---- per-expansion staging
    __shared__ float   ph[kMgDfMaxSelRank];
    __shared__ float   lj[kMgDfTopK];
    __shared__ int32_t lid[kMgDfTopK];
    __shared__ float   le[kMgDfTopK];
    __shared__ float   cp[kMgDfTopK];
    __shared__ int32_t cok[kMgDfTopK];
    // ---- block-uniform scalars (written by thread 0, read after a barrier)
    __shared__ int32_t n_s, fr_n_s, fr_head_s, fr_buf_s, exp_s;
    __shared__ int32_t chain_s, bi_s;  // Phase 1 active (expanding main-chain node e == its depth); greedy winner id
    __shared__ float   bv_s, sum_s;

    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    if (tid == 0u) {
        const int32_t root = dp != nullptr ? dp->ids[0] : anchor_h;
        nd_id[0]           = root;
        nd_par[0]          = -1;
        nd_dep[0]          = 0;
        nd_p[0]            = 1.0f;
        n_s                = 1;
        fr_n_s             = 0;
        fr_head_s          = 0;
        fr_buf_s           = 0;
        exp_s              = (root >= 0 && uint32_t(root) < V && K > 0u && max_nodes > 1u) ? 0 : -1;
        chain_s            = 1;
        bi_s               = -1;
    }
    __syncthreads();

    while (true) {
        const int32_t e = exp_s;  // node to expand (block-uniform: read after a barrier)
        if (e < 0) break;
        const int32_t  id_u = nd_id[e];
        const uint32_t dep  = uint32_t(nd_dep[e]);  // < K

        // ---- ph = pred_cb[id_u] (.) hp[dep]
        if (tid < rank) ph[tid] = __fmul_rn(bf2f(pcb[uint64_t(id_u) * rank + tid]), hp[uint64_t(dep) * rank + tid]);
        __syncthreads();

        // ---- candidate logits of row `dep` (== mg_df_selector_kernel step `dep` with prev = id_u)
#pragma unroll
        for (uint32_t q = 0; q < 2u; ++q) {
            const uint32_t j  = warp + 8u * q;
            const int32_t  id = cid[uint64_t(dep) * kMgDfTopK + j];
            const bool     ok = id >= 0 && uint32_t(id) < V;  // warp-uniform
            float          l  = neg_inf();
            if (ok) {
                float d = 0.0f;
                for (uint32_t i = lane; i < rank; i += 32u) d = __fmaf_rn(bf2f(scb[uint64_t(id) * rank + i]), ph[i], d);
                d = warp_sum(d);
                l = __fadd_rn(sel_softcap(sanitize(cval[uint64_t(dep) * kMgDfTopK + j]), mult, cap), d);
            }
            if (lane == 0u) {
                lj[j]  = sanitize(l);
                lid[j] = ok ? id : -1;
            }
        }
        __syncthreads();

        // ---- max logit (serial, == selector)
        if (tid == 0u) {
            float   bv = neg_inf();
            int32_t bi = -1;
            for (uint32_t j = 0; j < kMgDfTopK; ++j) {
                if (cand_better(lj[j], lid[j], bv, bi)) {
                    bv = lj[j];
                    bi = lid[j];
                }
            }
            bv_s = bv;
            bi_s = bi;  // == mg_df_selector_kernel's pick for this row / predecessor (-1: no valid candidate)
        }
        __syncthreads();
        if (tid < kMgDfTopK) {
            const float l = lj[tid];
            const float bv = bv_s;
            le[tid] = lid[tid] < 0 ? 0.0f : (l == bv ? 1.0f : expf(__fsub_rn(l, bv)));
        }
        __syncthreads();
        if (tid == 0u) {  // serial j-order sum (== selector)
            float sum = 0.0f;
            for (uint32_t j = 0; j < kMgDfTopK; ++j) {
                if (lid[j] < 0) continue;
                sum = __fadd_rn(sum, le[j]);
            }
            sum_s = sum;
        }
        __syncthreads();

        // ---- children: cumulative probability, invalid / zero / duplicate-id filter. Phase 1: every slot carrying the
        // greedy winner's id is excluded (the winner becomes the next main-chain node directly, below).
        if (tid < kMgDfTopK) {
            const int32_t c  = lid[tid];
            bool          ok = c >= 0 && !(chain_s != 0 && c == bi_s);
            float         p  = 0.0f;
            if (ok) {  // sum >= e_tid >= 0 and sum >= 1 (the max's own term) whenever a valid slot exists
                p  = __fmul_rn(nd_p[e], __fdiv_rn(le[tid], sum_s));
                ok = p > 0.0f;
                for (uint32_t k2 = 0; k2 < kMgDfTopK && ok; ++k2) {
                    if (k2 == tid || lid[k2] != c) continue;
                    if (lj[k2] > lj[tid] || (lj[k2] == lj[tid] && k2 < tid)) ok = false;  // a better duplicate
                }
            }
            cp[tid]  = p;
            cok[tid] = ok ? 1 : 0;
        }
        __syncthreads();

        // ---- merge (rank sort) old frontier + new children into the other buffer, keep the best `room`
        const uint32_t nf    = uint32_t(fr_n_s);
        const uint32_t head  = uint32_t(fr_head_s);
        const uint32_t b     = uint32_t(fr_buf_s);
        const uint32_t o     = 1u - b;
        const uint32_t total = nf + kMgDfTopK;                  // <= 31 + 16 <= kTreeThreads
        // >= 1 (expansion only while n < max_nodes) and >= the number of entries that can still be popped (Phase 1's
        // pending chain node only consumes budget) => trimming to `room` is exact.
        const uint32_t room  = max_nodes - uint32_t(n_s);
        bool           mine  = false;
        float          my_p  = 0.0f;
        int32_t        my_par = 0, my_j = 0, my_id = -1;
        if (tid < total) {
            if (tid < nf) {
                const uint32_t s = head + tid;
                mine             = true;
                my_p             = fr_p[b][s];
                my_par           = fr_par[b][s];
                my_j             = fr_j[b][s];
                my_id            = fr_id[b][s];
            } else {
                const uint32_t j = tid - nf;
                mine             = cok[j] != 0;
                my_p             = cp[j];
                my_par           = e;
                my_j             = int32_t(j);
                my_id            = lid[j];
            }
        }
        uint32_t pos = 0;
        if (mine) {
            for (uint32_t u = 0; u < total; ++u) {
                bool    vu = false;
                float   pu = 0.0f;
                int32_t paru = 0, ju = 0;
                if (u < nf) {
                    const uint32_t s = head + u;
                    vu               = true;
                    pu               = fr_p[b][s];
                    paru             = fr_par[b][s];
                    ju               = fr_j[b][s];
                } else {
                    const uint32_t j = u - nf;
                    vu               = cok[j] != 0;
                    pu               = cp[j];
                    paru             = e;
                    ju               = int32_t(j);
                }
                if (vu && mg_df_tree_better(pu, paru, ju, my_p, my_par, my_j)) ++pos;
            }
        }
        const uint32_t nv = uint32_t(__syncthreads_count(mine ? 1 : 0));  // barrier: all reads of buffer b done
        if (mine && pos < room) {  // unique keys (parent, slot) => unique positions
            fr_p[o][pos]   = my_p;
            fr_par[o][pos] = my_par;
            fr_j[o][pos]   = my_j;
            fr_id[o][pos]  = my_id;
        }
        __syncthreads();

        // ---- Phase 1: append the greedy winner as main-chain node n (== dep + 1) and continue the chain from it.
        // ---- Phase 2: pop best-first until an expandable node is appended (or the tree is complete).
        if (tid == 0u) {
            uint32_t n     = uint32_t(n_s);
            uint32_t nfr   = nv < room ? nv : room;
            uint32_t hd    = 0;
            int32_t  nxt   = -1;
            int32_t  chain = chain_s;
            if (chain != 0) {
                const int32_t bi = bi_s;
                chain            = 0;
                if (bi >= 0) {  // p == p_parent * (1 / sum): the winner's e is exactly 1 => bitwise the selector's prob
                    nd_id[n]  = bi;
                    nd_par[n] = e;
                    nd_dep[n] = int32_t(dep + 1u);
                    nd_p[n]   = __fmul_rn(nd_p[e], __fdiv_rn(1.0f, sum_s));
                    ++n;
                    if (dep + 1u < K && n < max_nodes) {
                        chain = 1;
                        nxt   = int32_t(n - 1u);
                    }
                }
            }
            while (chain == 0 && nfr > 0u && n < max_nodes) {
                const float pp = fr_p[o][hd];
                if (pp < min_p) {  // off-chain branch threshold: every remaining / future entry is <= pp => done
                    nfr = 0;
                    break;
                }
                const int32_t par = fr_par[o][hd];
                const int32_t tok = fr_id[o][hd];
                ++hd;
                --nfr;
                bool dup = false;  // defensive (rows are de-duplicated, the chain winner excluded): unique siblings
                for (uint32_t i = 1; i < n; ++i) dup = dup || (nd_par[i] == par && nd_id[i] == tok);
                if (dup) continue;
                nd_id[n]  = tok;
                nd_par[n] = par;
                nd_dep[n] = nd_dep[par] + 1;
                nd_p[n]   = pp;
                ++n;
                if (uint32_t(nd_dep[n - 1u]) < K && n < max_nodes) {
                    nxt = int32_t(n - 1u);
                    break;
                }
            }
            n_s       = int32_t(n);
            fr_n_s    = int32_t(nfr);
            fr_head_s = int32_t(hd);
            fr_buf_s  = int32_t(o);
            exp_s     = nxt;
            chain_s   = chain;
        }
        __syncthreads();
    }

    // ---- pack
    const uint32_t n = uint32_t(n_s);
    if (tid < kMgDfTreeMaxNodes) {
        const bool live   = tid < n;
        out->ids[tid]     = live ? nd_id[tid] : -1;
        out->parents[tid] = live ? nd_par[tid] : -1;
        out->probs[tid]   = live ? nd_p[tid] : 0.0f;
    }
    if (tid == 0u) {
        int32_t md = 0;
        for (uint32_t i = 0; i < n; ++i) md = nd_dep[i] > md ? nd_dep[i] : md;
        out->n_nodes   = int32_t(n);
        out->max_depth = md;
    }
}

}  // namespace

// =====================================================================================================================
// Launchers
// =====================================================================================================================
Status mg_df_tree_selector_exact(cudaStream_t stream, const float* hp_f32, const uint16_t* pred_cb_bf16,
                                 const uint16_t* succ_cb_bf16, const int32_t* cand_ids_i32, const float* cand_vals_f32,
                                 int32_t anchor_tok, uint32_t k_draft, uint32_t max_nodes, uint32_t vocab,
                                 uint32_t sel_rank, float mult, float cap, float min_branch_prob,
                                 MgDfTreePackDev* out_pack, const MgDfStepParamsDev* d_params) {
    constexpr const char* fn = "mg_df_tree_selector_exact";
    if (out_pack == nullptr) return bad(fn, "null out");
    if (k_draft > kMgDfTreeMaxDepth) return bad(fn, "k_draft > 15");
    if (max_nodes == 0u || max_nodes > kMgDfTreeMaxNodes) return bad(fn, "max_nodes must be 1..32");
    if (sel_rank == 0u || sel_rank > kMgDfMaxSelRank) return bad(fn, "sel_rank must be 1..256");
    if (vocab == 0u || vocab > uint32_t(INT32_MAX)) return bad(fn, "vocab out of range");
    if (!std::isfinite(mult) || !std::isfinite(cap) || cap < 0.0f) return bad(fn, "mult / cap must be finite, cap >= 0");
    if (!std::isfinite(min_branch_prob) || min_branch_prob < 0.0f)
        return bad(fn, "min_branch_prob must be finite and >= 0");
    if (k_draft > 0u && max_nodes > 1u &&
        (hp_f32 == nullptr || pred_cb_bf16 == nullptr || succ_cb_bf16 == nullptr || cand_ids_i32 == nullptr ||
         cand_vals_f32 == nullptr))
        return bad(fn, "null pointer");
    mg_df_tree_selector_kernel<<<1, kTreeThreads, 0, stream>>>(hp_f32, pred_cb_bf16, succ_cb_bf16, cand_ids_i32,
                                                               cand_vals_f32, anchor_tok, k_draft, max_nodes, vocab,
                                                               sel_rank, mult, cap, min_branch_prob, out_pack,
                                                               d_params);
    return launch_status(fn);
}

Status mg_df_tree_kernel_attrs_for_test(uint32_t* max_local_bytes, uint32_t* max_regs, uint32_t* num_kernels) {
    if (max_local_bytes == nullptr || max_regs == nullptr || num_kernels == nullptr)
        return bad("mg_df_tree_kernel_attrs_for_test", "null out");
    const void* fns[1] = {reinterpret_cast<const void*>(&mg_df_tree_selector_kernel)};
    uint32_t    mx_lb = 0u, mx_regs = 0u;
    for (uint32_t i = 0; i < 1u; ++i) {
        cudaFuncAttributes fa{};
        const cudaError_t  e = cudaFuncGetAttributes(&fa, fns[i]);
        if (e != cudaSuccess) {
            (void)cudaGetLastError();
            return Status::Err(ErrorCode::BackendError,
                               std::string("mg_df_tree_kernel_attrs_for_test: ") + cudaGetErrorString(e));
        }
        const uint32_t lb = fa.localSizeBytes > 0xFFFFFFFFull ? 0xFFFFFFFFu : static_cast<uint32_t>(fa.localSizeBytes);
        mx_lb             = std::max(mx_lb, lb);
        mx_regs           = std::max(mx_regs, fa.numRegs > 0 ? static_cast<uint32_t>(fa.numRegs) : 0u);
    }
    *max_local_bytes = mx_lb;
    *max_regs        = mx_regs;
    *num_kernels     = 1u;
    return Status::Ok();
}

}  // namespace stator::muse_glimmer::kernels
