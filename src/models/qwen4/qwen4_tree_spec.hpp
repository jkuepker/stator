#pragma once

// src/models/qwen4/qwen4_tree_spec.hpp — v23 Confidence-Adaptive Tree Speculation for Qwen4 (rollback:
// STATOR_NO_V23_TREE_SPEC=1, re-read live on every call, never cached).
//
// Pure C++20 (no <cuda_runtime.h>): callable from host-only TUs and tests. The device side lives in
// kernels/qw4_tree_spec_exact.cu (IEEE-strict, `qw4_*` kernels); the dispatchers declared below are its only entry points.
//
// ---- Tree layout (TreePlan, one POD uploaded per verify step; R = num_nodes <= kMaxTokensPerStep = 8) ---------------
//   * Node 0 is the ANCHOR (the committed token entering the verify step): parent[0] = -1, depth[0] = 0, anc_mask[0] = 1.
//   * Nodes 1..R-1 are draft candidates in TOPOLOGICAL order: 0 <= parent[r] < r, depth[r] = depth[parent[r]] + 1 <= 7,
//     anc_mask[r] = anc_mask[parent[r]] | (1 << r) (self + ancestors). Because parent[r] < r, the ancestors of r taken in
//     ascending NODE index are exactly the root-to-r chain in ascending DEPTH order: the d-th set bit of anc_mask[r] is
//     the depth-d ancestor of r (used by the attention / conv kernels to map logical positions to tree rows).
//   * Verify row r == node r: row r sits at logical sequence position kv_len + depth[r] (RoPE, QSA, PLE position).
//   * token_ids[r]: the input token of row r (anchor at 0). draft_probs[r]: the draft's edge probability of token_ids[r]
//     given the prefix ending at parent[r] (1.0 for the anchor). draft_probs only SHAPE the tree; verification treats
//     every candidate as a point-mass draft (see "Mode B" below), so it never needs the draft model's distribution.
//
// ---- Confidence-adaptive builder (build_tree_plan, zero heap) -----------------------------------------------------
//   Input: TreeDraftInput = anchor + up to kTreeMaxDraftSteps draft steps; step s holds the draft's top-1 / top-2
//   (tok1, p1, tok2, p2) conditioned on the prefix that ends at candidate `from` (-1 = the anchor, 2 * s' + c = choice
//   c (0 = top-1, 1 = top-2) of an EARLIER step s' < s). A linear K-round MTP draft is from = 2 * (s - 1) (each round
//   extends the previous round's top-1); general 2-branch draft trees just point `from` at a top-2 choice.
//   Policy, processed step by step (top-1 before top-2 => lower node index), stopping at R == max_nodes:
//     * linear mode (allow_branching == false, or STATOR_NO_V23_TREE_SPEC set): top-1 only, never pruned, steps whose
//       `from` is not a top-1 choice of the chain are skipped => a plain chain R <= min(K + 1, 8) (== the v0.22 MTP chain).
//     * branching mode: top-1 is added iff (R == 1 || p1 >= kTreeEdgeMinProb); the top-2 sibling is added iff
//       p1 < kTreeConfHighProb && p2 >= kTreeEdgeMinProb && tok2 >= 0 && tok2 != tok1 && R < max_nodes.
//       p1 >= kTreeConfHighProb (0.80) therefore always stays linear at that node.
//   Steps whose `from` candidate was not added (pruned / over budget / malformed) are skipped. Invalid tokens (< 0)
//   never become nodes. The result always satisfies validate_tree_plan().
//
// ---- GDN state routing (2 transient scratch slots, ping never written) ----------------------------------------------
//   The verify kernel keeps the running state in REGISTERS (exactly like qw4_gdn_recurrent) and walks the nodes in a
//   DFS schedule (gdn_order). The first child of a node continues from registers; a node with >= 2 children saves its
//   post-state into a scratch slot that its later children reload (the LAST child to reload frees the slot). Children
//   are visited smallest-subtree first (ties: lower index) except that the child on the root-to-keep_node path is
//   always visited last, so with f(n) = max saved slots for an n-node subtree:
//       f(n) <= max(f(n - 1), 1 + f(floor((n - 1) / 2)))  =>  f(1..2) = 0, f(3..6) = 1, f(7..8) = 2,
//   and along the keep path a side subtree has <= R - 2 = 6 nodes, so <= 1 + f(6) = 2 slots: EVERY tree with R <= 8 and
//   EVERY keep_node needs at most kTreeGdnScratchSlots = 2 live slots (pinned exhaustively over all 7! = 5040 R = 8 trees
//   x every keep node by prop_tree_spec). Slots: state_base (ping, READ-ONLY), scratch0, scratch1 (transient: nothing in
//   them is read after the kernel returns), state_out (pong: receives the post-state of keep_node, written exactly once).
//   Commit: if the verdict's win_end_node == keep_node the committed state is already in pong (zero copy); otherwise
//   qw4_gdn_tree_commit_exact replays the root-to-win chain (<= 8 rows) from the untouched ping into pong using the
//   per-node tape the verify kernel wrote. Both are 0-bit identical to sequential R = 1 decode along the winning path.
//   Memory: Qwen4-35B GDN state = Hv * Dk * Dv * 4 B = 32 * 128 * 128 * 4 = 2 MiB per layer (F32). Because the scratch
//   slots are transient, ONE pair is shared by all 30 GDN layers (layers run in stream order): 2 * 2 MiB = 4 MiB total,
//   far below the 60 MiB budget (which a single extra per-layer state would already exhaust: 30 * 2 MiB = 60 MiB).
//
// ---- Verdict (qw4_tree_verdict_exact) ------------------------------------------------------------------------------
//   Walk from cur = 0. Children of cur are scanned in ascending node index.
//   T = 0 : target g = argmax(row cur) (or the caller's precomputed target_argmax[cur]); advance to the LOWEST-index
//           child whose token == g; stop when none matches; bonus = g. The accepted path is unique and equals greedy
//           R = 1 decode exactly.
//   T > 0 (Mode B): p = softmax(softcap(l) / T) of row cur. Candidates are point-mass drafts (q_j = delta(x_j)), so the
//           contract's residual norm(max(0, p - q_j)) is "drop x_j and renormalise": child j is accepted with probability
//           p(x_j) / (1 - sum of p over the already-rejected siblings' tokens); on rejection x_j joins the exclusion set.
//           If every child is rejected (or cur is a leaf) the bonus token is a Gumbel-max sample of z over the
//           NON-excluded tokens, i.e. exactly the renormalised residual. Marginal of the emitted token at every node
//           == p (zero bias), pinned empirically by prop_tree_spec.
//           Philox4x32-10 (qw4_philox4x32_10), key = (seed_lo, seed_hi), counter = (token id or 0, offset,
//           (seq << 4) | node, tag), tags TACC 0x54414343 (accept, node = child), TRES 0x54524553 (residual after
//           rejections, node = cur), TBON 0x54424F4E (leaf bonus, node = cur).
//   Output TreeVerdict (MtpVerdict naming): accepted_drafts m = depth[win_end_node] in [0, R - 1],
//   committed_rows = emitted_count = m + 1, node_ids[0..m] = the root-to-win chain, tokens[0..m] = token_ids of
//   node_ids[1..m] then bonus_tok; padding = -1.
//
// ---- Caller obligations outside this module ------------------------------------------------------------------------
//   * Rows are positioned at kv_len + depth[r] (RoPE / M-RoPE positions), not kv_len + r.
//   * The verify pass appends the R tree rows' K/V at pool positions kv_len + r (the normal R-row kv_append). After the
//     verdict, dispatch_tree_kv_compact moves the winning rows to kv_len + d (d = 1..m).
//   * GDN conv: run dispatch_gdn_tree_conv instead of the row-order conv; commit with dispatch_gdn_tree_conv_commit.
//   * QSA indexer compress / tail and PLE n-gram contexts must follow each row's root-to-node chain (sparse attention
//     takes caller-provided per-row sel / sel_count). Dense attention (every kv_len < 2048) needs nothing extra.

#include "qwen4_constants.hpp"

#include "stator/cuda_ctx.hpp"
#include "stator/types.hpp"

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace stator::qwen4 {

// ---------------------------------------------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------------------------------------------
inline constexpr uint32_t kTreeMaxNodes       = kMaxTokensPerStep;   // R <= 8
inline constexpr uint32_t kTreeMaxDraftSteps  = kTreeMaxNodes - 1u;  // K <= 7
inline constexpr uint32_t kTreeMaxDepth       = kTreeMaxNodes - 1u;  // depth <= 7
inline constexpr float    kTreeConfHighProb   = 0.80f;               // p1 >= this => stay linear at that node
inline constexpr float    kTreeEdgeMinProb    = 0.15f;               // edges below this are pruned (branching mode)
inline constexpr uint32_t kTreeGdnScratchSlots = 2u;                 // live branch states per GDN layer (proved above)
inline constexpr int32_t  kTreeVerdictPad     = -1;
// keep-node arguments of the host API (TreePlan::keep_node itself stores the resolved node, or -1 for none).
inline constexpr int32_t  kTreeKeepAuto       = -1;                  // end of the top-1 chain (tree_plan_main_leaf)
inline constexpr int32_t  kTreeKeepNone       = -2;                  // state_out is not written by the verify kernel

static_assert(kTreeMaxNodes == 8u, "anc_mask is a uint8_t bitmask: R <= 8");
static_assert(kTreeMaxNodes == kRowsPerStepMax, "tree rows are verify rows");

// GDN memory budget (contract §1.1: Hv = 32 value heads, d_k = d_v = 128, F32 state; 30 GDN of 40 layers).
inline constexpr uint64_t kTreeGdnStateBytes35b = uint64_t(k35bLinVHeads) * kGdnHeadDim * kGdnHeadDim * sizeof(float);
inline constexpr uint32_t kTreeGdnLayers35b     = k35bLayers - k35bFullLayers;
inline constexpr uint64_t kTreeGdnBudgetBytes   = 60ull * 1024ull * 1024ull;
static_assert(kTreeGdnStateBytes35b == 2ull * 1024ull * 1024ull, "Qwen4-35B GDN state is 2 MiB per layer (F32)");
static_assert(kTreeGdnLayers35b == 30u, "Qwen4-35B has 30 GDN layers");
// Transient scratch shared by all GDN layers (nothing in scratch survives a layer's verify kernel).
static_assert(uint64_t(kTreeGdnScratchSlots) * kTreeGdnStateBytes35b <= kTreeGdnBudgetBytes,
              "tree GDN scratch (2 shared slots) must fit the 60 MiB budget");
// Even a per-layer persistent copy of ONE extra state would exactly saturate the budget; the design never needs it.
static_assert(uint64_t(kTreeGdnLayers35b) * kTreeGdnStateBytes35b == kTreeGdnBudgetBytes,
              "30 layers x 2 MiB = 60 MiB (why scratch is transient, not per layer)");

// GDN slot ids (TreePlan::gdn_load / gdn_save).
enum TreeGdnSlot : uint8_t {
    kTreeSlotNone     = 0, // gdn_save: do not save
    kTreeSlotRegs     = 1, // gdn_load: the parent's post-state is still in registers
    kTreeSlotBase     = 2, // gdn_load: the pre-step state (ping, read-only); root only
    kTreeSlotScratch0 = 3,
    kTreeSlotScratch1 = 4,
};

// TreePlan flags.
inline constexpr uint32_t kTreeFlagBranched     = 1u << 0; // some node has >= 2 children
inline constexpr uint32_t kTreeFlagForcedLinear = 1u << 1; // built in linear mode (rollback / allow_branching = false)

// ---------------------------------------------------------------------------------------------------------------
// TreePlan: device-uploadable POD (144 B). Built on the host, copied once per step (tiny H2D, graph friendly).
// ---------------------------------------------------------------------------------------------------------------
struct alignas(16) TreePlan {
    int32_t  num_nodes;                      // R in [1, 8]
    int32_t  keep_node;                      // node whose GDN post-state is written to state_out (-1: none)
    int32_t  max_depth;                      // max depth[r]
    uint32_t flags;                          // kTreeFlag*
    int32_t  token_ids[kTreeMaxNodes];       // row input tokens (anchor at 0); unused entries -1
    float    draft_probs[kTreeMaxNodes];     // edge draft probability (1 for the anchor); unused entries 0
    int8_t   parent[kTreeMaxNodes];          // parent[0] = -1, 0 <= parent[r] < r; unused entries -1
    uint8_t  depth[kTreeMaxNodes];
    uint8_t  anc_mask[kTreeMaxNodes];        // self + ancestors
    uint8_t  num_children[kTreeMaxNodes];
    uint8_t  gdn_order[kTreeMaxNodes];       // schedule step s -> node (DFS; gdn_order[0] = 0)
    uint8_t  gdn_load[kTreeMaxNodes];        // per node: kTreeSlotRegs / Base / Scratch0 / Scratch1
    uint8_t  gdn_save[kTreeMaxNodes];        // per node: kTreeSlotNone / Scratch0 / Scratch1
    uint8_t  gdn_slots_used;                 // max live scratch slots of the schedule (<= kTreeGdnScratchSlots)
    uint8_t  reserved[7];

    bool is_branched() const noexcept { return (flags & kTreeFlagBranched) != 0u; }
};
static_assert(std::is_trivially_copyable_v<TreePlan> && std::is_standard_layout_v<TreePlan>, "TreePlan is a POD");
static_assert(sizeof(TreePlan) == 144u, "TreePlan layout (device mirror)");
static_assert(offsetof(TreePlan, token_ids) == 16u && offsetof(TreePlan, draft_probs) == 48u &&
                  offsetof(TreePlan, parent) == 80u && offsetof(TreePlan, gdn_order) == 112u &&
                  offsetof(TreePlan, gdn_slots_used) == 136u,
              "TreePlan field offsets");

// ---------------------------------------------------------------------------------------------------------------
// TreeVerdict: device output of qw4_tree_verdict_exact (80 B, int32 only).
// ---------------------------------------------------------------------------------------------------------------
struct TreeVerdict {
    int32_t win_end_node;              // last accepted node (0 = nothing accepted)
    int32_t accepted_drafts;           // m = depth[win_end_node] in [0, R - 1]
    int32_t emitted_count;             // m + 1 == committed_rows (path rows 0..m are committed)
    int32_t bonus_tok;                 // correction / bonus token sampled at win_end_node
    int32_t node_ids[kTreeMaxNodes];   // root-to-win chain node_ids[0..m] (node_ids[0] = 0), then -1
    int32_t tokens[kTreeMaxNodes];     // emitted tokens: token_ids[node_ids[1..m]], bonus_tok, then -1
};
static_assert(std::is_trivially_copyable_v<TreeVerdict> && sizeof(TreeVerdict) == 80u, "TreeVerdict layout");

// ---------------------------------------------------------------------------------------------------------------
// Draft input (zero heap)
// ---------------------------------------------------------------------------------------------------------------
struct TreeDraftStep {
    int32_t from = -1;    // -1: conditioned on the anchor; 2 * s + c: on choice c (0 top-1, 1 top-2) of step s < this
    int32_t tok1 = -1;    // draft top-1 token (< 0 => step unusable)
    float   p1   = 0.0f;  // its draft probability
    int32_t tok2 = -1;    // draft top-2 token (< 0 => none)
    float   p2   = 0.0f;
};

struct TreeDraftInput {
    int32_t       anchor  = 0;
    uint32_t      n_steps = 0;                       // <= kTreeMaxDraftSteps (extra steps are ignored)
    TreeDraftStep steps[kTreeMaxDraftSteps] = {};
};

struct TreeBuildOptions {
    bool     allow_branching = true;           // false => linear chain (also forced by STATOR_NO_V23_TREE_SPEC)
    uint32_t max_nodes       = kTreeMaxNodes;  // node budget, clamped to [1, kTreeMaxNodes]
    float    conf_high       = kTreeConfHighProb;
    float    edge_min        = kTreeEdgeMinProb;
    int32_t  keep_node       = kTreeKeepAuto;  // GDN keep node: kTreeKeepAuto / kTreeKeepNone / 0..R-1 (else Auto)
};

// ---------------------------------------------------------------------------------------------------------------
// Rollback flag (std::getenv on EVERY call, never cached; set, non-empty and != "0" => rollback)
// ---------------------------------------------------------------------------------------------------------------
bool parse_no_v23_tree_spec_env(const char* value) noexcept;
bool tree_spec_v23_enabled() noexcept; // !STATOR_NO_V23_TREE_SPEC

// ---------------------------------------------------------------------------------------------------------------
// Host plan construction / validation (pure, deterministic, zero heap; all return false on invalid input and then
// leave *out as the anchor-only plan).
// ---------------------------------------------------------------------------------------------------------------
// Linear K-round helper: step j = (from = j == 0 ? -1 : 2 * (j - 1), tok1[j], p1[j], tok2[j], p2[j]).
// tok2 / p2 may be nullptr (no top-2). k is clamped to kTreeMaxDraftSteps.
void tree_draft_from_rounds(int32_t anchor, uint32_t k, const int32_t* tok1, const float* p1, const int32_t* tok2,
                            const float* p2, TreeDraftInput* out) noexcept;

// Env-free confidence-adaptive builder (opts.allow_branching is taken as is).
bool build_tree_plan_core(const TreeDraftInput& in, const TreeBuildOptions& opts, TreePlan* out) noexcept;
// Live builder: build_tree_plan_core with allow_branching &= tree_spec_v23_enabled().
bool build_tree_plan(const TreeDraftInput& in, const TreeBuildOptions& opts, TreePlan* out) noexcept;

// Arbitrary topology (tests, external drafters): parent[0..R-1] with parent[0] = -1 and 0 <= parent[r] < r.
// tokens / probs may be nullptr (tokens default to r, probs to 1). keep_node: kTreeKeepAuto / kTreeKeepNone / node.
bool tree_plan_from_parents(const int8_t* parent, uint32_t r, const int32_t* tokens, const float* probs,
                            int32_t keep_node, TreePlan* out) noexcept;

// End of the top-1 chain: from the root follow the LOWEST-index child until a leaf.
int32_t tree_plan_main_leaf(const TreePlan& plan) noexcept;

// (Re)compute the GDN DFS schedule for keep_node (kTreeKeepAuto / kTreeKeepNone / 0..R-1). Single-pass verify+commit with a known
// winner = schedule with keep_node = win. Returns false (plan untouched) if keep_node is out of range or the schedule
// would need more than kTreeGdnScratchSlots live slots (impossible for R <= 8; kept as a defensive check).
bool tree_plan_schedule_gdn(TreePlan* plan, int32_t keep_node) noexcept;

// Full structural check: R range, topology, depth / anc_mask / num_children / flags consistency, and a slot-level
// simulation of the GDN schedule (every node loads exactly its parent's post-state, no slot is overwritten while a
// pending child still needs it, <= kTreeGdnScratchSlots live slots, keep_node visited).
bool validate_tree_plan(const TreePlan& plan) noexcept;

// Host oracle of the T = 0 verdict (identical rule to the device kernel). target_argmax[r] = greedy target of row r.
TreeVerdict tree_verdict_greedy_host(const TreePlan& plan, const int32_t* target_argmax) noexcept;

// ---------------------------------------------------------------------------------------------------------------
// Device dispatchers (kernels/qw4_tree_spec_exact.cu). Stream-ordered, allocation-free, CUDA-graph capturable; the
// tree topology is read ON DEVICE from `plan` (a device TreePlan), so a captured graph never depends on its contents.
// Launch geometry depends only on `rows` (>= plan.num_nodes; rows beyond num_nodes exit early, block-uniform).
// ---------------------------------------------------------------------------------------------------------------
enum class TreeAttnVariant : uint32_t {
    Auto      = 0, // the c = 1 graph decode rule: Streams16 iff head_dim == 256 and 16 B aligned q / pools, else Streams8
    Streams8  = 1, // bit-identical to qw4_attn_decode / qw4_attn_decode_ctrl (8 warps, dims lane + 32 e)
    Streams16 = 2, // bit-identical to qw4_attn_decode_ctrl_vec256 / _v2 (16 warps, dims lane * 8 + e; head_dim 256)
};

// qw4_qsa_tree_attn_exact: row r (query at kv_len + depth[r]) attends to committed positions 0..kv_len-1 and to its
// ancestors; logical position kv_len + d reads pool position kv_len + (depth-d ancestor of r). Grid (H, rows).
struct TreeAttnArgs {
    BufferView plan;              // device TreePlan
    BufferView q;                 // BF16 [rows, heads, head_dim] (strided)
    BufferView gate;              // BF16 output gate
    BufferView k_pool, v_pool;    // BF16 paged
    BufferView page_table;        // I32 (must cover kv_len + rows - 1)
    BufferView sel;               // I32 [rows, sel_stride]  (sparse only: per tree row, caller-computed)
    BufferView sel_count;         // U32 [rows]              (sparse only)
    BufferView out;               // BF16
    uint32_t   rows          = 1;
    uint32_t   kv_len        = 0; // committed positions (node 0 sits at kv_len)
    uint32_t   heads         = 16;
    uint32_t   hk            = 2;
    uint32_t   head_dim      = 256;
    uint32_t   page_tokens   = 256;
    uint32_t   q_row_stride  = 0; // 0 => dense
    uint32_t   q_head_stride = 0;
    uint32_t   g_row_stride  = 0;
    uint32_t   g_head_stride = 0;
    uint32_t   o_row_stride  = 0;
    uint32_t   o_head_stride = 0;
    bool       sparse        = false;
    uint32_t   sel_stride    = 512;
    float      scale         = 0.0f; // 0 => 1 / sqrt(head_dim)
    TreeAttnVariant variant  = TreeAttnVariant::Auto;
};
Status dispatch_qsa_tree_attn(CudaStream& stream, const TreeAttnArgs& a);

// qw4_gdn_tree_conv_exact: causal conv (K = 4) of row r over its root-to-r chain (lags beyond depth come from the
// committed conv state). Bit-identical to the row-order qw4_gdn_conv run with R = 1 along the chain. No state write.
// Tape (optional): mixed row r -> tape row r (+ tape_mixed_off), for every node r.
struct TreeGdnConvArgs {
    BufferView plan;
    BufferView mixed;     // BF16 [rows, x_stride] pre-conv
    BufferView state_in;  // BF16 [3, channels] committed conv state
    BufferView w;         // BF16 [channels, 4]
    BufferView y;         // BF16 [rows, y_stride]
    BufferView tape;      // optional
    uint32_t   rows           = 1;
    uint32_t   channels       = 0;
    uint32_t   x_stride       = 0; // 0 => channels
    uint32_t   y_stride       = 0; // 0 => channels
    bool       write_tape     = false;
    uint32_t   tape_row_bytes = 0;
    uint32_t   tape_mixed_off = 0;
};
Status dispatch_gdn_tree_conv(CudaStream& stream, const TreeGdnConvArgs& a);

// qw4_gdn_tree_conv_commit_exact: new[i] = (old ++ chain rows 0..m)[m + 1 + i] with the chain of verdict.win_end_node;
// row of node r = src_rows + r * src_row_bytes + src_off_bytes (the mixed buffer or the tape's mixed section).
// new_state must not alias old_state.
struct TreeGdnConvCommitArgs {
    BufferView plan;
    BufferView verdict;   // device TreeVerdict (win_end_node)
    BufferView old_state; // BF16 [3, channels]
    BufferView src_rows;
    BufferView new_state; // BF16 [3, channels]
    uint32_t   rows          = 1;
    uint32_t   channels      = 0;
    uint32_t   src_row_bytes = 0;
    uint32_t   src_off_bytes = 0;
};
Status dispatch_gdn_tree_conv_commit(CudaStream& stream, const TreeGdnConvCommitArgs& a);

// qw4_gdn_tree_recurrent_exact: per-node GDN outputs out[r] (bit-identical to R = 1 decode along the root-to-r chain),
// pong <- post-state of plan.keep_node, ping never written, optional per-node tape (k, v, g, beta at the standard tape
// offsets; tape row r = node r, rows 0..R-1). Grid (2, hv) x 256. Numerics follow the eager launcher: kWarps = 8 (fused
// khat / qhat) by default, kWarps = 4 under STATOR_NO_V11_GDN_FAST (run with one V column per thread: the <4> per-column
// operation order is unchanged, the per-thread state halves to 32 registers).
struct TreeGdnArgs {
    BufferView plan;
    BufferView qkv;        // BF16 [rows, qkv_stride] post-conv [q | k | v]
    BufferView beta;       // F32 [rows, hv]
    BufferView g;          // F32 [rows, hv]
    BufferView state_base; // F32 [hv, 128, 128] ping (read-only)
    BufferView state_out;  // F32 [hv, 128, 128] pong (written iff plan.keep_node >= 0)
    BufferView scratch0;   // F32 [hv, 128, 128] transient (required iff the schedule uses it)
    BufferView scratch1;   // F32 [hv, 128, 128] transient
    BufferView out;        // BF16 [rows, hv, 128] (write_out)
    BufferView tape;       // write_tape
    uint32_t   rows           = 1;
    uint32_t   hv             = 32;
    uint32_t   hk             = 16;
    uint32_t   qkv_stride     = 0; // 0 => 2 * hk * 128 + hv * 128
    bool       write_out      = true;
    bool       write_tape     = false;
    uint32_t   tape_row_bytes = 0; // 0 => gdn_tape_row_bytes(hk, hv)
};
Status dispatch_gdn_tree_recurrent(CudaStream& stream, const TreeGdnArgs& a);

// qw4_gdn_tree_commit_exact: pong <- post-state of verdict.win_end_node. No-op (block-uniform early exit, pong
// untouched) when win_end_node == plan.keep_node; otherwise replays the chain's tape rows from ping. Grid (2, hv).
struct TreeGdnCommitArgs {
    BufferView plan;
    BufferView verdict;    // device TreeVerdict
    BufferView tape;       // written by dispatch_gdn_tree_recurrent (write_tape)
    BufferView state_base; // ping (read-only)
    BufferView state_out;  // pong
    uint32_t   rows           = 1; // upper bound of plan.num_nodes (tape rows)
    uint32_t   hv             = 32;
    uint32_t   hk             = 16;
    uint32_t   tape_row_bytes = 0;
};
Status dispatch_gdn_tree_commit(CudaStream& stream, const TreeGdnCommitArgs& a);

// qw4_tree_kv_compact_exact: pool rows kv_len + node_ids[d] -> kv_len + d for d = 1..m (K and V). Pure copies.
struct TreeKvCompactArgs {
    BufferView verdict;
    BufferView k_pool, v_pool;
    BufferView page_table;
    uint32_t   rows        = 1; // tree rows of the step (node ids >= rows are never read)
    uint32_t   kv_len      = 0;
    uint32_t   hk          = 2;
    uint32_t   head_dim    = 256;
    uint32_t   page_tokens = 256;
};
Status dispatch_tree_kv_compact(CudaStream& stream, const TreeKvCompactArgs& a);

// qw4_tree_verdict_exact: one 1024-thread block per sequence b < n_seq (plan b = plan + b * plan_seq_stride,
// logits b = logits + b * logit_seq_stride; strides 0 => shared), verdict[b] out.
struct TreeVerdictArgs {
    BufferView plan;
    BufferView logits;        // F32 [R, logit_stride] per sequence
    BufferView target_argmax; // optional I32 [R] per sequence (T = 0 only; stride kTreeMaxNodes when n_seq > 1)
    BufferView verdict;       // TreeVerdict [n_seq]
    uint32_t   rows             = kTreeMaxNodes; // upper bound of plan.num_nodes (views are validated for it)
    uint32_t   vocab            = 0;
    uint32_t   logit_stride     = 0; // 0 => vocab
    uint32_t   n_seq            = 1;
    uint32_t   plan_seq_stride  = 0; // in TreePlans
    uint64_t   logit_seq_stride = 0; // in floats
    float      temperature      = 0.0f;
    float      softcap          = 0.0f; // Qwen4: 0
    uint64_t   seed             = 0;
    uint32_t   offset           = 0;
};
Status dispatch_tree_verdict(CudaStream& stream, const TreeVerdictArgs& a);

// Test-only resource audit (cudaFuncGetAttributes of every kernel instantiation in the TU).
struct TreeKernelAttr {
    const char* name          = nullptr;
    int32_t     num_regs      = 0;
    uint64_t    local_bytes   = 0;
    uint64_t    shared_bytes  = 0;
    int32_t     max_threads   = 0;
};
inline constexpr uint32_t kTreeKernelCount = 10u;
Status tree_spec_kernel_attrs(TreeKernelAttr* out, uint32_t capacity, uint32_t* count);

} // namespace stator::qwen4
