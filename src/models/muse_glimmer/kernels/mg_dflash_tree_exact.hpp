#pragma once

// src/models/muse_glimmer/kernels/mg_dflash_tree_exact.hpp — Muse-Glimmer-1.5 DFlash-2 best-first expected-token tree
// selector (Wave D2 "smart tree", sm_121a). Grows a general R <= 32 draft tree (mg_tree_build_general contract,
// mg_tree_spec.hpp) from the drafter's per-depth top-16 candidate lists. Wave E-A: STRICTLY CHAIN-PRESERVING — the full
// greedy main chain (bitwise mg_df_candidate_selector_exact) is always laid down first, then the remaining budget goes
// best-first (highest cumulative draft probability) to off-chain branches. (The D2 pure best-first order truncated the
// chain 15 -> 6..8 for low-reward depth-1 alternates: 4.92 -> 3.88 accepted tok/step on TP = 2.)
//
// Compiled IEEE-strict (mg_dflash_tree_exact.cu, `_exact` filename rule: --ftz=false --prec-div=true --prec-sqrt=true),
// explicit __f*_rn intrinsics, libdevice expf / tanhf, NO tcgen05, all state in __shared__ (STACK:0 LOCAL:0, audited by
// mg_df_tree_kernel_attrs_for_test). Every kernel carries the `mg_` prefix (scripts/check_kernel_prefixes.sh).
//
// PURE C++20 header (no CUDA headers): `cudaStream_t` comes from mg_kernels.hpp's identical forward declaration.
//
// -------------------------------------------------------------------------------------------------------------------
// Selector contract (one CTA of 256 threads)
// -------------------------------------------------------------------------------------------------------------------
// Root node 0: id = d_params ? d_params->ids[0] : anchor_tok, parent -1, depth 0, p = 1.0f.
// Single-node tree when the root id lies outside [0, vocab), k_draft == 0 or max_nodes == 1.
// Expanding node u (token id_u, depth d < k_draft, cumulative probability p_u) scores the 16 candidates of row d EXACTLY
// like mg_df_candidate_selector_exact scores its step d with prev = id_u:
//   ph[i]  = bf(pred_cb[id_u, i]) * hp[d, i]                                                    (__fmul_rn)
//   l_j    = sanitize(softcap(sanitize(cand_vals[d, j])) + warp_sum_lane_order(fma(bf(succ_cb[c_j, i]), ph[i])))
//   (c_j = cand_ids[d, j]; c_j outside [0, vocab) => absent)
//   bv     = max valid l_j by mg_df_better; e_j = (l_j == bv) ? 1 : expf(l_j - bv); sum = serial j-order sum of valid e_j
//   prob_j = e_j / sum (__fdiv_rn);  child_p_j = p_u * prob_j (__fmul_rn)
// A candidate becomes a frontier entry (parent u, candidate slot j, token c_j, child_p_j) iff c_j is valid, child_p_j > 0,
// no other valid slot j' of the same row carries the same token with a better (l, slot) (higher l, ties lower slot) —
// duplicate ids collapse to their best occurrence (all valid slots still contribute to `sum`) — and (Phase 1 only)
// c_j != the row's greedy winner.
// Frontier order (strict total order, shared bitwise by the CPU reference in tests/muse_glimmer/test_mg_dflash_tree.cu):
//   higher child_p first; ties => lower parent node index; ties => lower candidate slot j.
// Phase 1 (guaranteed main chain): for s = 0, 1, ..: expand chain node s (node index == depth == s) at row s; when the
//   row has a valid candidate, its winner bi (max l by mg_df_better: value, then lower id — the selector's tie-break)
//   becomes node s + 1 (parent s, depth s + 1, p = p_s * (1 / sum) == p_s * the selector's prob_s, all __f*_rn); every
//   other qualifying candidate enters the frontier. Phase 1 ends when the row has no valid candidate, s + 1 == k_draft or
//   n_nodes == max_nodes. => nodes 1 .. c (c = min(nk, max_nodes - 1), nk = mg_df_candidate_selector_exact's chain
//   length for the same inputs) are BITWISE its ids, and probs[s + 1] == probs[s] * its prob_s.
// Phase 2 (best-first off-chain branches): pop the best frontier entry; stop when the frontier is empty,
//   n_nodes == max_nodes, or child_p < min_branch_prob (applies to off-chain branches only). An entry whose token
//   already is a child of its parent is skipped (defensive, unreachable: rows are de-duplicated). The popped entry
//   becomes node n_nodes (parent < index => strict topological order) and is expanded at once when depth < k_draft and
//   n_nodes < max_nodes. Node probabilities are non-increasing in node order WITHIN Phase 2 (not across the phases).
// Since child_p <= p_parent (sum >= e_j under round-to-nearest), the order is fixed and Phase 1 only consumes budget, at
// most max_nodes - n_nodes further entries can ever be popped: the device frontier keeps the best max_nodes - n_nodes
// entries (<= 31) after every expansion, which is EXACT (identical result to an unbounded frontier).
// Output (MgDfTreePackDev): n_nodes, max_depth, ids / parents / probs of nodes 0 .. n_nodes - 1 (probs[i] = cumulative
// child_p, root 1.0f); unused slots ids / parents -1, probs 0.0f. The tree always satisfies mg_tree_build_general
// (topological, unique siblings, depth <= k_draft <= 15, n_nodes <= max_nodes).

#include "mg_dflash_kernels.hpp"

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace stator::muse_glimmer::kernels {

// Selector node budget (pack pinned at 392 B). Wave E-C raised the verify side to kMgTreeMaxNodes = 64 rows; the
// selector stays at 32 nodes and callers clamp max_nodes to kMgDfTreeMaxNodes (mg_dflash.cpp).
inline constexpr uint32_t kMgDfTreeMaxNodes     = 32;  // <= kMgTreeMaxNodes (mg_tree_spec.hpp)
inline constexpr uint32_t kMgDfTreeMaxDepth     = 15;  // == kMgTreeMaxDraft
inline constexpr uint32_t kMgDfTreeFrontierCap  = 64;  // per frontier buffer (live entries never exceed 31 + 16)

struct MgDfTreePackDev {
    int32_t n_nodes;                     // 1 .. 32
    int32_t max_depth;                   // deepest node's depth (0 .. k_draft)
    int32_t ids[kMgDfTreeMaxNodes];      // token id of node i; unused => -1
    int32_t parents[kMgDfTreeMaxNodes];  // parent node index (< i; root -1); unused => -1
    float   probs[kMgDfTreeMaxNodes];    // cumulative draft probability (root 1.0f); unused => 0.0f
};
static_assert(sizeof(MgDfTreePackDev) == 392u, "MgDfTreePackDev is 392 bytes");
static_assert(alignof(MgDfTreePackDev) == 4u, "MgDfTreePackDev is 4-byte aligned");
static_assert(offsetof(MgDfTreePackDev, n_nodes) == 0u && offsetof(MgDfTreePackDev, max_depth) == 4u &&
                  offsetof(MgDfTreePackDev, ids) == 8u && offsetof(MgDfTreePackDev, parents) == 136u &&
                  offsetof(MgDfTreePackDev, probs) == 264u,
              "MgDfTreePackDev layout is pinned");
static_assert(std::is_trivially_copyable_v<MgDfTreePackDev> && std::is_standard_layout_v<MgDfTreePackDev>,
              "MgDfTreePackDev must be a POD");

// Strict frontier order (see contract): entry a before entry b.
constexpr bool mg_df_tree_better(float pa, int32_t para, int32_t ja, float pb, int32_t parb, int32_t jb) noexcept {
    return pa > pb || (pa == pb && (para < parb || (para == parb && ja < jb)));
}

// Chain-preserving best-first tree selector (contract above). hp: F32 [k_draft, sel_rank]; pred_cb / succ_cb: BF16 [vocab, sel_rank];
// cand_ids / cand_vals: [k_draft, 16]; out_pack: DEVICE MgDfTreePackDev. d_params: optional DEVICE step params
// (ids[0] overrides anchor_tok; bitwise identical results for identical values).
// InvalidArgument (nothing enqueued) on: out_pack == nullptr, k_draft > 15, max_nodes outside [1, 32], sel_rank outside
// [1, 256], vocab == 0 or > INT32_MAX, non-finite mult / cap, cap < 0, non-finite or negative min_branch_prob, and null
// hp / pred_cb / succ_cb / cand_ids / cand_vals while k_draft > 0 && max_nodes > 1.
Status mg_df_tree_selector_exact(cudaStream_t stream, const float* hp_f32, const uint16_t* pred_cb_bf16,
                                 const uint16_t* succ_cb_bf16, const int32_t* cand_ids_i32, const float* cand_vals_f32,
                                 int32_t anchor_tok, uint32_t k_draft, uint32_t max_nodes, uint32_t vocab,
                                 uint32_t sel_rank, float mult, float cap, float min_branch_prob,
                                 MgDfTreePackDev* out_pack, const MgDfStepParamsDev* d_params = nullptr);

// Test-only resource audit of this TU's kernels (cudaFuncGetAttributes): max localSizeBytes (must be 0), max numRegs,
// number of kernels inspected (1). NOT part of mg_df_kernel_attrs_for_test (whose kernel count is pinned).
Status mg_df_tree_kernel_attrs_for_test(uint32_t* max_local_bytes, uint32_t* max_regs, uint32_t* num_kernels);

}  // namespace stator::muse_glimmer::kernels
