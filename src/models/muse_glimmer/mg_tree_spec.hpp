#pragma once

// src/models/muse_glimmer/mg_tree_spec.hpp — Muse-Glimmer-1.5 multi-branch DFlash-2 tree speculation (R <= 64):
// host tree builders, device tree metadata (MgTreeMetaDev), exact T = 0 greedy tree acceptance and the pure key-range /
// ancestor helpers shared BITWISE by the tree attention kernels (kernels/mg_tree_attn_exact.{hpp,cu}) and the tests.
//
// PURE C++20 header (ZERO <cuda_runtime.h>): host-compilable from property tests. The MG_TREE_HD helpers below are
// `__host__ __device__ __forceinline__` under nvcc (register-only, STACK:0 LOCAL:0 in the kernels) and plain `inline`
// constexpr functions elsewhere.
//
// -------------------------------------------------------------------------------------------------------------------
// Tree shape (anchor + main draft chain + one secondary candidate per chain depth)
// -------------------------------------------------------------------------------------------------------------------
//   Node 0        : anchor (the last committed-to-be token, NOT yet in the KV caches), parent -1, depth 0, pos P.
//   Nodes 1 .. k  : main chain draft[i] (i = 0 .. k-1) at node i + 1, parent i, depth i + 1, pos P + i + 1.
//   Nodes k+1 ..  : alternates. A valid alt_ids[i] (in [0, vocab), != draft[i], probability filter passed) becomes a
//                   node with parent i (the sibling of draft[i]), depth i + 1, pos P + i + 1. Alternates are leaves.
//                   They are numbered in increasing chain index i. 1 + 15 + 15 = 31 <= kMgTreeMaxNodes (64).
//   ancestor_mask[n] = ancestor_mask[parent(n)] | (1ull << n)  (u64; bit n itself included; anchor: 1ull).
//   P = hist_pos = the number of positions already committed to every KV cache (== MgTreeMetaDev::hist_len).
//
// General trees (mg_tree_build_general, Wave D2 "smart tree"): ANY rooted tree of 1 .. 64 nodes given in strict
// topological order (0 <= parent[i] < i), depth <= 15, no two siblings with the same token id. Same node / position /
// mask recurrences as above; k == max_depth (the deepest node's depth), n_alt == n_nodes - 1 - max_depth, alt_of == -1,
// prob == 1.0f. Strict topological order guarantees path_nodes[j] >= j for every accepted path (the in-place tap
// compaction relies on it). Shapes come from the GPU best-first selector (kernels/mg_dflash_tree_exact.hpp).
//
// Flat comb trees (mg_tree_build_comb64, Wave E-C): anchor + main chain + #2 hedge at every depth + depth-2
// parallel-block continuations below the #2 hedges + #3 / #4 hedges at every depth (contract at the builder below).
// 1 + 15 + 15 + 14 + 15 = 60, + 4 #4 hedges = 64 = kMgTreeMaxNodes. Opt-in v2 slot layout for R in [17, 63]
// (Wave G3b, STATOR_MG_COMB31_V2=1, kill switch STATOR_NO_MG_COMB31_V2=1 wins): same chain, shallow #2 hedges +
// #2 -> #1 continuations + shallow #3 / #4 hedges BEFORE the deep #2 hedges (contract at the builder below).
//
// Depth-63 chains (mg_tree_build_chain64): anchor + a linear suffix-bypass chain of k <= 63 tokens (1 + k <= 64 nodes,
// depth 0 .. 63, node i + 1 = chain[i], parent i). Depth 63 is the deepest an R <= 64 / u64-mask tree can go.
//
// Value-ranked hybrid64 trees (mg_tree_build_hybrid64): anchor + #1 chain (k <= 63) + the off-chain hedges / depth-2
// continuations that maximise EXPECTED accepted tokens under the budget (candidates scored by prefix-survival x
// alternative probability, DFlash hedges only at chain depths < 15) + suffix-match graft continuations attached to
// existing nodes (shared prefixes extend existing nodes) in the remaining slots. Opt-in STATOR_MG_HYBRID_TREE=1;
// kill switch STATOR_NO_MG_HYBRID_TREE=1 wins (contract at the builder below).
//
// hybrid_v2 trees (mg_tree_build_hybrid_v2, Wave G5b): the comb31_v2 layout with up to 6 suffix-graft nodes spliced in
// after its high-yield core (anchor + chain + #2 depths 1 .. 6 + #2 -> #1 continuations 1 .. 3), the comb31_v2 tail in
// the remaining slots; no graft node => comb31_v2 bit for bit. Depth <= 15. Opt-in STATOR_MG_HYBRID_TREE_V2=1; kill
// switch STATOR_NO_MG_HYBRID_TREE_V2=1 wins (contract at the builder below).
//
// Probability-adaptive trees (mg_tree_build_adaptive32, Wave G6b): anchor + a 4-token #1 spine, then ONE expected-gain
// priority queue over the deep #1 chain AND every hedge / continuation tier (#2, #2 -> #1, #2 -> #1 -> #1, #2 -> #2, #3,
// #3 -> #1, #4), so confident steps spend the budget on a depth-15 chain while uncertain steps trade the low-survival
// deep chain for shallow branches (tree.k may be < k). <= 6 suffix-graft nodes. Opt-in STATOR_MG_ADAPTIVE_TREE32=1;
// kill switch STATOR_NO_MG_ADAPTIVE_TREE32=1 wins (contract at the builder below). Wave G7b init-time knobs
// (MgAdaptiveTreeParams: spine length, graft cap, exact chain gain, sharp continuations; defaults == G6b).
//
// Verify pass (ONE target forward over the n_nodes tree rows):
//   * every tree row r is a query at absolute position node_pos[r]; its keys are the committed history (SWA ring /
//     paged pool, positions < hist_len) plus its own root-to-r path (rows of the step K / V buffer selected by
//     ancestor_mask[r]). The step rows are NEVER written to any cache before attention (also not to the paged pool).
//   * tgt[r] = argmax of row r's logits = the verified next token after tree.ids[r] (T = 0).
//   * mg_tree_accept_greedy walks the tree from the anchor (below) => (n_emit, path_nodes, out_ids).
//   * mg_tree_meta_set_commit(path) + one H2D => mg_tree_kv_commit_{swa,paged}_exact write ONLY the n_emit accepted
//     path rows to positions hist_len + j. Next step: hist_len += n_emit, anchor = out_ids[n_emit - 1].
//
// T = 0 parity (G1): the emitted sequence equals plain autoregressive greedy decode token for token (incl. stop tokens
// and max_tokens truncation), because (a) the attention of tree row r is BITWISE identical to a sequential 1-row decode
// along r's path (kernels/mg_tree_attn_exact.hpp) and (b) the walk only ever emits tgt[] values of nodes whose whole
// path was accepted (each path id == the previous verified target token).
//
// Rollback: STATOR_NO_MG_TREE_VERIFY=1 (any value but "" / "0") => the engine keeps the linear-chain R <= 16 verify.
// Opt-in:   STATOR_MG_SMART_TREE=1 (any value but "" / "0") => best-first general tree (default OFF since Wave E-C: the
//           live TP=2 A/B had the flat #1 + #2 comb +4.95 tok/s ahead of smart32). Kill switch
//           STATOR_NO_MG_SMART_TREE=1 (any value but "" / "0") forces it off even when opted in.

#include "mg_constants.hpp"

#include "stator/types.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#if defined(__CUDACC__)
#define MG_TREE_HD __host__ __device__ __forceinline__
#else
#define MG_TREE_HD inline
#endif

namespace stator::muse_glimmer {

struct MgDFlashProposal;  // mg_dflash.hpp

// ---------------------------------------------------------------------------------------------------------------------
// Limits / flags
// ---------------------------------------------------------------------------------------------------------------------
inline constexpr uint32_t    kMgTreeMaxNodes    = 64;  // R <= 64 tree rows (one ancestor bit per node in a u64 mask)
inline constexpr uint32_t    kMgTreeMaxDraft    = 15;  // main chain length k (DFlash-2 block_size 16 => max_draft_k 15)
inline constexpr uint32_t    kMgTreeMaxChain    = kMgTreeMaxNodes - 1u;  // deepest chain / depth: 63 (suffix-bypass chains, grafts)
inline constexpr uint32_t    kMgTreeMaxEmit     = kMgTreeMaxChain + 1u;  // accepted chain tokens + the bonus token (64)
inline constexpr uint32_t    kMgMaxSuffixGrafts = 4;                     // hybrid64: suffix graft continuations per tree
inline constexpr const char* kMgNoTreeVerifyEnv = "STATOR_NO_MG_TREE_VERIFY";
inline constexpr const char* kMgSmartTreeEnv    = "STATOR_MG_SMART_TREE";     // smart-tree opt-in (default off)
inline constexpr const char* kMgNoSmartTreeEnv  = "STATOR_NO_MG_SMART_TREE";  // smart-tree kill switch
inline constexpr const char* kMgHybridTreeEnv   = "STATOR_MG_HYBRID_TREE";     // hybrid64 opt-in (default off)
inline constexpr const char* kMgNoHybridTreeEnv = "STATOR_NO_MG_HYBRID_TREE";  // hybrid64 kill switch
inline constexpr const char* kMgTreeNodesEnv    = "STATOR_MG_TREE_NODES";  // smart-tree node budget (1 .. 64)
inline constexpr const char* kMgComb31V2Env     = "STATOR_MG_COMB31_V2";     // comb64 v2 slot layout opt-in (default off)
inline constexpr const char* kMgNoComb31V2Env   = "STATOR_NO_MG_COMB31_V2";  // comb64 v2 slot layout kill switch
inline constexpr const char* kMgHybridTreeV2Env   = "STATOR_MG_HYBRID_TREE_V2";     // hybrid_v2 opt-in (default off)
inline constexpr const char* kMgNoHybridTreeV2Env = "STATOR_NO_MG_HYBRID_TREE_V2";  // hybrid_v2 kill switch
inline constexpr const char* kMgAdaptiveTree32Env   = "STATOR_MG_ADAPTIVE_TREE32";     // adaptive32 (Wave G10 default ON; =0 disables)
inline constexpr const char* kMgNoAdaptiveTree32Env = "STATOR_NO_MG_ADAPTIVE_TREE32";  // adaptive32 kill switch

// comb64 v2 slot layout (Wave G3b, mg_tree_build_comb64): applies iff enabled AND max_nodes in [17, 63]; tier sizes.
inline constexpr uint32_t kMgComb31V2MinNodes = 17;  // 1 + 15 + 1: below, k = 15 leaves no hedge slot to re-allocate
inline constexpr uint32_t kMgComb31V2MaxNodes = 63;  // 64 = the full v1 comb (already holds every high-value slot)
inline constexpr uint32_t kMgComb31V2ShallowH2 = 8;  // P1: #2 hedges at depths 1 .. 8
inline constexpr uint32_t kMgComb31V2Cont      = 4;  // P2: #2 -> #1 continuations below the depth 1 .. 4 #2 hedges
inline constexpr uint32_t kMgComb31V2H3        = 3;  // P3: #3 hedges at depths 1 .. 3
inline constexpr uint32_t kMgComb31V2H4        = 1;  // P4: #4 hedge at depth 1

// hybrid_v2 (Wave G5b, mg_tree_build_hybrid_v2): comb31_v2 core + suffix grafts + the comb31_v2 tail; same R range.
inline constexpr uint32_t kMgHybridV2CoreH2     = 6;                // core: #2 hedges at depths 1 .. 6
inline constexpr uint32_t kMgHybridV2CoreCont   = 3;                // core: #2 -> #1 continuations below #2 depths 1 .. 3
inline constexpr uint32_t kMgHybridV2GraftSlots = 6;                // new graft nodes per tree (R = 31: 31 - 25 = 6)
inline constexpr uint32_t kMgHybridV2MaxDepth   = kMgTreeMaxDraft;  // graft depth cap: tree.k <= 15 (verify kd <= 15)
static_assert(1u + kMgTreeMaxDraft + kMgHybridV2CoreH2 + kMgHybridV2CoreCont + kMgHybridV2GraftSlots == 31u &&
                  kMgHybridV2CoreH2 <= kMgComb31V2ShallowH2 &&
                  kMgHybridV2CoreCont <= kMgComb31V2Cont && kMgHybridV2CoreCont <= kMgHybridV2CoreH2,
              "hybrid_v2 at R = 31, k = 15: 1 + 15 + 6 + 3 core nodes + 6 graft slots; core inside comb31_v2 P1 / P2");

// adaptive32 (Wave G6b, mg_tree_build_adaptive32): fixed #1 spine + one expected-gain priority queue + suffix grafts.
inline constexpr uint32_t kMgAdaptiveMinSpine     = 4;                // #1 spine draft[0 .. 3] (depths 1 .. 4), always placed
inline constexpr uint32_t kMgAdaptiveGraftCap     = 6;                // new graft nodes per tree
inline constexpr uint32_t kMgAdaptiveGraftMinNodes = 16;              // grafts only when max_nodes >= 16
inline constexpr uint32_t kMgAdaptiveMaxDepth     = kMgTreeMaxDraft;  // graft depth cap: tree.k <= 15 (verify kd <= 15)
static_assert(1u + kMgAdaptiveMinSpine + kMgAdaptiveMinSpine + kMgAdaptiveGraftCap <= kMgAdaptiveGraftMinNodes &&
                  kMgAdaptiveMinSpine <= kMgTreeMaxDraft,
              "adaptive32: anchor + spine + core #2 hedges + every graft slot fit the smallest graft budget");

// adaptive32 tuning knobs (Wave G7b; MgTreeBuildOptions::adaptive, read by mg_tree_build_adaptive32 only). The engine
// latches them ONCE in create() (mg_adaptive_tree_params_from_env) and cross-checks them between the TP ranks; the
// builder never reads the environment. Defaults == the Wave G6b tree bit for bit.
inline constexpr uint32_t    kMgAdaptiveMaxGraftCap = 16;  // graft_cap range [0, 16]
inline constexpr uint32_t    kMgAdaptiveFastBudget  = 16;  // Wave G13 fast verify budget (BM=16 warp-ring)
inline constexpr const char* kMgAdapMinSpineEnv     = "STATOR_MG_ADAP_MIN_SPINE";    // min_spine, [1, 15] (default 4)
inline constexpr const char* kMgAdapGraftCapEnv     = "STATOR_MG_ADAP_GRAFT_CAP";    // graft_cap, [0, 16] (default 6)
inline constexpr const char* kMgAdapExactChainEnv   = "STATOR_MG_ADAP_EXACT_CHAIN";  // exact_chain_gain (default off)
inline constexpr const char* kMgAdapSharpContEnv    = "STATOR_MG_ADAP_SHARP_CONT";   // sharp_cont (default off)
inline constexpr const char* kMgAdaptiveR16Env      = "STATOR_MG_G13_ADAPTIVE_R16";     // opt-in (default OFF: -4.4 tok/s on live TP=2)
inline constexpr const char* kMgNoAdaptiveR16Env    = "STATOR_NO_MG_G13_ADAPTIVE_R16";  // kill switch (wins over opt-in)
inline constexpr const char* kMgAdaptiveR16MsEnv    = "STATOR_MG_G13_R16_MS";        // optional step-time override
inline constexpr const char* kMgAdaptiveR32MsEnv    = "STATOR_MG_G13_R32_MS";        // optional step-time override
static_assert(kMgAdaptiveGraftCap <= kMgAdaptiveMaxGraftCap && kMgAdaptiveMinSpine >= 1u, "adaptive32 knob defaults");

// Calibrated GB10 step times (ms) for Wave G13 entropy-adaptive R=16 vs R=32 verify budget selection (measured TP=2).
struct MgAdaptiveBudgetCfg {
    float t16_ms = 50.6f;  // R=16 step time (measured TP=2 BetterBench p50 ~50.6 ms)
    float t32_ms = 52.0f;  // R=32 step time (measured TP=2 BetterBench p50 ~52.0 ms)
};

struct MgAdaptiveTreeParams {
    uint32_t min_spine        = kMgAdaptiveMinSpine;  // #1 spine length (always placed), [1, 15]
    uint32_t graft_cap        = kMgAdaptiveGraftCap;  // new graft nodes per tree, [0, 16] (0 => grafts off)
    bool     exact_chain_gain = false;  // deep chain draft[i] scored surv(i) * p(i) (its OWN acceptance probability)
                                        // instead of surv(i) (the probability of reaching it)
    bool     sharp_cont       = false;  // continuation factors #2->#1 / #2->#1->#1 (vs S21) / #2->#2 / #3->#1:
                                        // 0.90 / 0.90 / 0.80 / 0.85 instead of 0.75 / 0.80 / 0.65 / 0.70
};

static_assert(1u + 2u * kMgTreeMaxDraft <= kMgTreeMaxNodes, "anchor + full main chain + one alt per depth fits R");
static_assert(1u + kMgTreeMaxDraft + kMgTreeMaxDraft + (kMgTreeMaxDraft - 1u) + kMgTreeMaxDraft <= kMgTreeMaxNodes,
              "comb64: anchor + chain + #2 hedges + depth-2 continuations + #3 hedges fits R");
static_assert(kMgTreeMaxEmit == kMgTreeMaxNodes && kMgTreeMaxChain + 1u == kMgTreeMaxNodes, "chain64: 64 nodes, depth 0..63");
static_assert(kMgTreeMaxNodes <= 64u, "ancestor_mask is one u64 per node");

// True unless STATOR_NO_MG_TREE_VERIFY is set to a value other than "" / "0". Read ONCE at engine init (getenv).
bool mg_tree_verify_enabled() noexcept;

// Best-first general tree selector (Wave E-C: default OFF). True ONLY when STATOR_MG_SMART_TREE is set to a value other
// than "" / "0" AND STATOR_NO_MG_SMART_TREE is NOT set to a value other than "" / "0" (the kill switch wins).
bool mg_smart_tree_enabled() noexcept;

// hybrid64 builder opt-in (coordinator A/B comb64 vs hybrid64; default OFF). True ONLY when STATOR_MG_HYBRID_TREE is set to
// a value other than "" / "0" AND STATOR_NO_MG_HYBRID_TREE is NOT set to a value other than "" / "0" (kill switch wins).
bool mg_hybrid_tree_enabled() noexcept;

// comb64 v2 slot layout opt-in (Wave G3b; default OFF). True ONLY when STATOR_MG_COMB31_V2 is set to a value other than
// "" / "0" AND STATOR_NO_MG_COMB31_V2 is NOT set to a value other than "" / "0" (kill switch wins). Reads the environment
// on every call (tests); the builder uses mg_comb31_v2_latched().
bool mg_comb31_v2_enabled() noexcept;

// mg_comb31_v2_enabled() latched ONCE per process (thread-safe function-local static, first call) — what
// mg_tree_build_comb64 consults for MgTreeBuildOptions::comb31_v2 < 0, so the decode hot path calls getenv only once
// (on the first comb64 build of the process), never per step.
// The engine (mg_graph.cpp, Wave G5b) latches it ONCE in create(), passes it explicitly as MgTreeBuildOptions::comb31_v2
// and cross-checks it between the TP = 2 ranks in tp_check_peer (word 9 bit 23) — mismatched launches are refused.
bool mg_comb31_v2_latched() noexcept;

// hybrid_v2 builder opt-in (Wave G5b; default OFF). True ONLY when STATOR_MG_HYBRID_TREE_V2 is set to a value other than
// "" / "0" AND STATOR_NO_MG_HYBRID_TREE_V2 is NOT set to a value other than "" / "0" (kill switch wins). Reads the
// environment on every call: the engine latches it ONCE in create() (tp_check_peer word 9 bit 24); the builder itself
// never reads the environment.
bool mg_hybrid_tree_v2_enabled() noexcept;

// adaptive32 builder (Wave G10 default ON). False when STATOR_MG_ADAPTIVE_TREE32=0 or STATOR_NO_MG_ADAPTIVE_TREE32
// is set to a value other than "" / "0" (kill switch wins). Reads the environment on every call: the engine latches it
// ONCE in create() (tp_check_peer word 9 bit 25); the builder itself never reads the environment.
bool mg_adaptive_tree32_enabled() noexcept;

// adaptive32 knob parser (pure, no environment): s as a plain decimal integer (optional sign, whole string consumed),
// clamped to [lo, hi] (negative / underflow => lo, overflow => hi); s == nullptr / "" / non-numeric / trailing garbage
// => dflt. Requires lo <= dflt <= hi.
uint32_t mg_adaptive_parse_knob(const char* s, uint32_t lo, uint32_t hi, uint32_t dflt) noexcept;

// adaptive32 knobs from the environment (Wave G7b; reads it on every call — the engine latches the result ONCE in
// create() when adaptive_tree32 is on, tp_check_peer word 10):
//   min_spine        = mg_adaptive_parse_knob(STATOR_MG_ADAP_MIN_SPINE, 1, 15, 4)
//   graft_cap        = mg_adaptive_parse_knob(STATOR_MG_ADAP_GRAFT_CAP, 0, 16, 6)
//   exact_chain_gain = STATOR_MG_ADAP_EXACT_CHAIN set to a value other than "" / "0"
//   sharp_cont       = STATOR_MG_ADAP_SHARP_CONT set to a value other than "" / "0"
MgAdaptiveTreeParams mg_adaptive_tree_params_from_env() noexcept;

// Wave G13 entropy-adaptive R=16/R=32 budget opt-in (default OFF: live TP=2 BetterBench p10 regressed 84.0 -> 79.6
// tok/s because R=16 saves only ~1.4 ms vs R=32 while losing acceptance). Enabled only when STATOR_MG_G13_ADAPTIVE_R16
// is set to a value other than "" / "0" AND STATOR_NO_MG_G13_ADAPTIVE_R16 is unset / "0" (kill switch wins).
bool mg_adaptive_r16_enabled() noexcept;

// Wave G13 calibrated step-time overrides from STATOR_MG_G13_R16_MS / STATOR_MG_G13_R32_MS (finite positive floats;
// unset / empty / invalid values keep the measured GB10 defaults 50.6f / 52.0f).
MgAdaptiveBudgetCfg mg_adaptive_budget_cfg_from_env() noexcept;

// Wave G13 deterministic entropy-adaptive verify tree budget selector.
// Computes expected accepted tokens E_16 and E_max using the EXACT same per-depth probability model and priority queue
// scoring as mg_tree_build_adaptive32 (no duplication), and selects kMgAdaptiveFastBudget (16) iff
//   E_16 / t16_ms >= E_max / t32_ms
// (otherwise max_budget). Always returns max_budget when max_budget <= 16.
// Pure deterministic host function: identical inputs yield identical budget on both TP=2 ranks.
// Guarantees E_max >= E_16 monotonically whenever max_budget >= 16.
uint32_t mg_select_adaptive_tree_budget(uint32_t k, const float* probs, const float* alt1_probs, uint32_t max_budget,
                                        const MgAdaptiveTreeParams& params = {}, const MgAdaptiveBudgetCfg& cfg = {},
                                        float* out_e16 = nullptr, float* out_e32 = nullptr) noexcept;

// Smart-tree / comb tree node budget: STATOR_MG_TREE_NODES as a plain decimal integer (optional sign, whole string
// consumed), clamped to [1, kMgTreeMaxNodes]; unset / empty / non-numeric => kMgTreeDefaultNodes (32: Wave G10 winner
// with adaptive_tree32=1 on 2x DGX Spark GB10); out-of-range magnitudes clamp
// (negative => 1, overflow => 64). Read ONCE at init (drafter create / engine create), cross-checked by tp_check_peer.
inline constexpr uint32_t kMgTreeDefaultNodes = 32;
uint32_t mg_tree_nodes_from_env() noexcept;

// ---------------------------------------------------------------------------------------------------------------------
// Device tree metadata (fixed device address; ONE async H2D before the verify graph, one more for the commit)
// ---------------------------------------------------------------------------------------------------------------------
// 8-byte aligned (u64 masks): device images must sit at 8-byte aligned addresses. Zero internal padding.
struct MgTreeMetaDev {
    int32_t  hist_len;                        // committed positions before this step (== P); < 0 => no-op rows
    int32_t  n_nodes;                         // tree rows (1 .. 64), clamped on device to [0, rows]
    int32_t  n_commit;                        // accepted path rows to commit (clamped on device to [0, rows])
    int32_t  reserved;                        // 0 (keeps ancestor_mask 8-byte aligned)
    uint64_t ancestor_mask[kMgTreeMaxNodes];  // bit a set <=> node a is on the root-to-r path (incl. r itself)
    int32_t  node_pos[kMgTreeMaxNodes];       // absolute position of node r (hist_len + depth); unused => -1
    int32_t  commit_nodes[kMgTreeMaxNodes];   // accepted path: commit_nodes[j] (depth j) -> position hist_len + j
    int32_t  ids[kMgTreeMaxNodes];            // token id of node r (anchor, drafts, alternates); unused => -1
};
static_assert(sizeof(MgTreeMetaDev) == 1296u, "MgTreeMetaDev is 1296 bytes");
static_assert(alignof(MgTreeMetaDev) == 8u, "MgTreeMetaDev is 8-byte aligned");
static_assert(offsetof(MgTreeMetaDev, hist_len) == 0u && offsetof(MgTreeMetaDev, n_nodes) == 4u &&
                  offsetof(MgTreeMetaDev, n_commit) == 8u && offsetof(MgTreeMetaDev, reserved) == 12u &&
                  offsetof(MgTreeMetaDev, ancestor_mask) == 16u && offsetof(MgTreeMetaDev, node_pos) == 528u &&
                  offsetof(MgTreeMetaDev, commit_nodes) == 784u && offsetof(MgTreeMetaDev, ids) == 1040u,
              "MgTreeMetaDev layout is pinned");
static_assert(16u + 8u * kMgTreeMaxNodes + 3u * 4u * kMgTreeMaxNodes == sizeof(MgTreeMetaDev),
              "MgTreeMetaDev has zero internal / tail padding");
static_assert(std::is_trivially_copyable_v<MgTreeMetaDev> && std::is_standard_layout_v<MgTreeMetaDev>,
              "MgTreeMetaDev must be a POD");

// ---------------------------------------------------------------------------------------------------------------------
// Host tree
// ---------------------------------------------------------------------------------------------------------------------
struct MgTreeBuildOptions {
    uint32_t max_nodes    = kMgTreeMaxNodes;  // R budget, in [1 + k, 64]; alternates beyond it are dropped
    uint32_t vocab        = vocab_size;       // ids must lie in [0, vocab)
    float    min_alt_prob = 0.0f;             // with alt_probs: alt i kept iff alt_probs[i] >= min_alt_prob (NaN drops)
    int8_t   comb31_v2    = -1;  // mg_tree_build_comb64 only (hybrid_v2 forces v2): < 0 => mg_comb31_v2_latched(),
                                 // 0 => v1 layout, > 0 => v2
    MgAdaptiveTreeParams adaptive{};  // mg_tree_build_adaptive32 only (Wave G7b knobs; defaults == Wave G6b)
};

struct MgSpecTree {
    uint32_t      n_nodes  = 0;  // 1 + k + n_alt
    uint32_t      k        = 0;  // main chain length (nodes 1 .. k); general trees: == max_depth
    uint32_t      n_alt    = 0;  // off-chain nodes (k + 1 .. n_nodes - 1); general trees: n_nodes - 1 - max_depth
    int32_t       hist_pos = 0;  // P
    int32_t       ids[kMgTreeMaxNodes]           = {};
    int32_t       parent[kMgTreeMaxNodes]        = {};
    int32_t       depth[kMgTreeMaxNodes]         = {};
    int32_t       pos[kMgTreeMaxNodes]           = {};
    uint64_t      ancestor_mask[kMgTreeMaxNodes] = {};
    int32_t       alt_of[kMgTreeMaxNodes]        = {};  // alternate / hedge of draft[i] => i; anchor / chain => -1
    float         prob[kMgTreeMaxNodes]          = {};  // alt_probs[i] of alternates (1.0f without probabilities)
    MgTreeMetaDev meta                           = {};  // device image (n_commit = 0, commit_nodes = -1)
    uint32_t      max_depth                      = 0;   // deepest node's depth (== k; chain64 / hybrid64: <= 63)
};

// Builds the tree (contract above) into *out. draft[0 .. k-1] (k in 0 .. 15; k == 0 => anchor-only tree), alt_ids:
// nullptr or [k] (entries < 0 / out of vocab / == draft[i] are skipped), alt_probs: nullptr or [k].
// When more alternates are valid than opt.max_nodes - 1 - k allows, the highest-probability ones are kept (ties and
// no-probability input => lowest chain index first); kept alternates are numbered by increasing chain index.
// InvalidArgument (out untouched) on: out == nullptr, k > 15, draft == nullptr with k > 0, anchor / draft id outside
// [0, vocab), hist_pos < 0, hist_pos + k overflowing int32, max_nodes outside [1 + k, 64], vocab == 0.
Status mg_tree_build(int32_t anchor, const int32_t* draft, uint32_t k, const int32_t* alt_ids, const float* alt_probs,
                     int32_t hist_pos, MgSpecTree* out, const MgTreeBuildOptions& opt = {});

// Same from a DFlash-2 proposal (p.ids[0 .. p.k-1] main chain).
Status mg_tree_build_from_proposal(int32_t anchor, const MgDFlashProposal& p, const int32_t* alt_ids,
                                   const float* alt_probs, int32_t hist_pos, MgSpecTree* out,
                                   const MgTreeBuildOptions& opt = {});

// General tree (contract above, Wave D2): node i has token ids[i] and parent parents[i] (i < n_nodes).
// opt.max_nodes is an upper bound on n_nodes; opt.min_alt_prob is ignored.
// InvalidArgument (out untouched) on: out == nullptr, vocab == 0, ids / parents == nullptr, n_nodes outside [1, 64],
// opt.max_nodes > 64, n_nodes > opt.max_nodes, ids[0] != anchor, parents[0] != -1, any id outside [0, vocab),
// hist_pos < 0, parents[i] outside [0, i) (cycles / forward references / self loops), depth > 15, two siblings with the
// same id (same parent), hist_pos + max_depth overflowing int32.
Status mg_tree_build_general(int32_t anchor, uint32_t n_nodes, const int32_t* ids, const int32_t* parents,
                             int32_t hist_pos, MgSpecTree* out, const MgTreeBuildOptions& opt = {});

// Flat comb tree (Wave E-C): draft[0 .. k-1] = DFlash-2 #1 (greedy) chain, alt1 / alt2 / alt3 = per-depth #2 / #3 / #4
// candidates ([k] each, nullptr => tier skipped). Nodes are appended in this order until opt.max_nodes is reached:
//   1. node 0: anchor (parent -1, depth 0);
//   2. nodes 1 .. k: draft[i] (parent i, depth i + 1, alt_of -1);
//   3. #2 hedges, i = 0 .. k-1: alt1[i] in [0, vocab) and != draft[i] => parent i, depth i + 1, alt_of i
//      (a1_idx[i] = its node index);
//   4. depth-2 parallel-block continuations, i = 0 .. k-2: a1_idx[i] exists => draft[i + 1] under parent a1_idx[i],
//      depth i + 2, alt_of -1 (DFlash-2 predicts positions in parallel: after a #2 hit at depth i, draft[i + 1] often
//      still hits, turning the dead-end hedge leaf into a 2-token branch);
//   5. #3 hedges, i = 0 .. k-1: alt2[i] in [0, vocab) and no existing child of node i has that id => parent i,
//      depth i + 1, alt_of i;
//   6. #4 hedges, i = 0 .. k-1: alt3[i], same rule as #3 (in practice they fill the slots left over).
// Invalid / duplicate candidates are skipped silently. Every node's parent precedes it (strict topological order) and
// no two siblings share an id. k == max_depth == k (continuations stop at depth k), n_alt = n_nodes - 1 - k, prob 1.0f.
// Full size for k = 15: 1 + 15 + 15 + 14 + 15 = 60, + 4 #4 hedges = 64.
// InvalidArgument (out untouched) on: out == nullptr, k > 15, draft == nullptr with k > 0, vocab == 0, anchor / draft
// id outside [0, vocab), hist_pos < 0, hist_pos + k overflowing int32, max_nodes outside [1 + k, 64].
// opt.min_alt_prob is ignored.
//
// v2 slot layout (Wave G3b, opt-in STATOR_MG_COMB31_V2=1 / opt.comb31_v2; ONLY when opt.max_nodes is in [17, 63] —
// outside that range, or with the flag off, the v1 layout above is produced bit for bit). The anchor + full #1 chain
// (nodes 0 .. k) are kept; the max_nodes - 1 - k remaining slots are filled in this fixed priority order (all hedge
// tiers dedup'd against every existing child of their parent, invalid / duplicate candidates skipped WITHOUT burning a
// slot, a continuation only exists below a #2 hedge that was actually placed):
//   P1  #2 hedges              i = 0 .. min(k, 8) - 1          (depths 1 .. 8: nearly every reachable rejection)
//   P2  #2 -> #1 continuations i = 0 .. min(k - 1, 4) - 1      (draft[i + 1] below the #2 hedge i, depth i + 2)
//   P3  #3 hedges              i = 0 .. min(k, 3) - 1
//   P4  #4 hedges              i = 0 .. min(k, 1) - 1
//   P5  #2 hedges              i = 8 .. k - 1                  (v1's low-survival deep hedges, demoted)
//   P6  #2 -> #1 continuations i = 4 .. k - 2
//   P7  #3 hedges              i = 3 .. k - 1
//   P8  #4 hedges              i = 1 .. k - 1
// Nodes are numbered in that order (strictly topological: a continuation follows its hedge). R = 31, k = 15, every
// candidate valid: nodes 16 .. 23 = #2 (i 0 .. 7), 24 .. 27 = continuations (parents 16 .. 19), 28 .. 30 = #3 (i 0 .. 2).
// Same k / max_depth / n_alt / alt_of / prob conventions as v1.
Status mg_tree_build_comb64(int32_t anchor, const int32_t* draft, uint32_t k, const int32_t* alt1, const int32_t* alt2,
                            const int32_t* alt3, int32_t hist_pos, MgSpecTree* out,
                            const MgTreeBuildOptions& opt = {});

// Depth-63 linear chain (suffix-bypass proposal): node 0 = anchor, node i + 1 = chain[i] (parent i, depth i + 1, pos
// hist_pos + i + 1), ancestor_mask[i + 1] = ancestor_mask[i] | bit (i + 1) (bit 63 for k = 63; no 1ull << 64). k in 0 .. 63,
// k == max_depth, n_alt == 0, alt_of -1, prob 1.0f.
// InvalidArgument (out untouched) on: out == nullptr, k > 63, chain == nullptr with k > 0, vocab == 0, anchor / chain id
// outside [0, vocab), hist_pos < 0, hist_pos + k overflowing int32, max_nodes outside [1 + k, 64]. opt.min_alt_prob ignored.
Status mg_tree_build_chain64(int32_t anchor, const int32_t* chain, uint32_t k, int32_t hist_pos, MgSpecTree* out,
                             const MgTreeBuildOptions& opt = {});

// Suffix-match graft continuation: after the main-chain node `match_depth` (node index == depth, 0 .. k) the history
// suggests the tokens ids[0 .. len-1]. Grafted below node match_depth, REUSING existing children with the same token
// (shared prefixes extend existing nodes, never duplicate siblings). Entries with ids == nullptr, len == 0 or
// match_depth > k are skipped; a graft stops at its first out-of-vocab id, at depth 63 or when the node budget is full.
struct MgSuffixGraft {
    int32_t        match_depth = 0;
    const int32_t* ids         = nullptr;
    uint32_t       len         = 0;
};

// Value-ranked hybrid tree. draft[0 .. k-1] = #1 chain (k in 0 .. 63: DFlash block + suffix tail); every per-depth array
// has min(k, 15) entries (hedges exist only at chain depths < 15), each optional (nullptr => prior):
//   probs[i]      confidence p_main(i) of draft[i] (prior 0.78; NaN / out of [0, 1] => prior / clamped),
//   alt1 / alt1_probs  #2 candidate + its probability (prior: 0.5 * (1 - p_main(i))),
//   alt2 / alt3   #3 / #4 candidates (prior shares 0.25 / 0.125 of the miss mass, relative to the #2 estimate).
// Candidates (valid id in [0, vocab), not a duplicate sibling) with expected marginal accepted tokens score > 0:
//   #2 hedge(i)               surv(i) * a2(i)                          parent i,           depth i + 1
//   #2 -> #1_{i+1}            score(#2 hedge i) * p_main(i + 1)        parent = #2 hedge,  depth i + 2
//   #2 -> #2_{i+1}            score(#2 hedge i) * a2(i + 1)            parent = #2 hedge,  depth i + 2
//   #3 hedge(i) / #4 hedge(i) surv(i) * a3(i) / surv(i) * a4(i)        parent i
//   #3 -> #1_{i+1}            score(#3 hedge i) * p_main(i + 1)        parent = #3 hedge
// with surv(i) = prod_{j < i} p_main(j) (=> 0.78^i without probs: deterministic depth-biased comb order). Nodes 0 .. k
// are placed first (anchor + #1 chain, always fits), then candidates in descending score (ties: shallower depth, hedge
// tier, lower i), so a parent is always placed before its continuation, until opt.max_nodes is full; a continuation
// whose hedge was dropped / deduplicated is skipped. Then every valid graft (at most kMgMaxSuffixGrafts, in order) is
// attached in the remaining slots. Output: strictly topological, unique siblings, k == max_depth (deepest node's depth,
// >= chain length: a graft may extend past the chain), n_alt == n_nodes - 1 - k, alt_of = i for hedges (-1 else),
// prob = the candidate score (1.0f for the chain / grafts).
// InvalidArgument (out untouched) on the mg_tree_build_comb64 conditions (k <= 63 here) plus n_grafts > 4, grafts == nullptr
// with n_grafts > 0, and hist_pos + 63 overflowing int32 when n_grafts > 0.
Status mg_tree_build_hybrid64(int32_t anchor, const int32_t* draft, uint32_t k, const float* probs, const int32_t* alt1,
                              const float* alt1_probs, const int32_t* alt2, const int32_t* alt3,
                              const MgSuffixGraft* grafts, uint32_t n_grafts, int32_t hist_pos, MgSpecTree* out,
                              const MgTreeBuildOptions& opt = {});

// hybrid_v2 tree (Wave G5b): comb31_v2 skeleton + suffix grafts. draft / alt1 / alt2 / alt3 exactly as
// mg_tree_build_comb64 (k <= 15); grafts as MgSuffixGraft (<= kMgMaxSuffixGrafts, in priority order). The v2 slot layout
// is always used (opt.comb31_v2 is ignored).
//   * n_grafts == 0, or opt.max_nodes outside [17, 63] (grafts ignored): == mg_tree_build_comb64 with comb31_v2 = 1
//     (the comb31_v2 layout in [17, 63], the v1 comb outside), bit for bit.
//   * otherwise nodes are appended in this order until opt.max_nodes is reached:
//       1. anchor + #1 chain (nodes 0 .. k);
//       2. core: #2 hedges i = 0 .. kMgHybridV2CoreH2 - 1, then #2 -> #1 continuations i = 0 .. kMgHybridV2CoreCont - 1
//          (the comb31_v2 P1 / P2 prefix; R = 31, k = 15, all valid: 1 + 15 + 6 + 3 = 25 nodes);
//       3. grafts g = 0 .. n_grafts - 1 below chain node match_depth (skipped: ids == nullptr, len == 0, match_depth
//          outside [0, k]): each id either follows the existing child with that token (no slot used) or becomes a new
//          node (parent = the current node, alt_of -1, prob 1.0f) while fewer than min(max_nodes - n_core,
//          kMgHybridV2GraftSlots) new nodes were added and the current node's depth < kMgHybridV2MaxDepth (15); a graft
//          stops at its first out-of-vocab id or when no new node may be added;
//       4. tail: the remaining comb31_v2 candidates in comb31_v2 priority order (#2 i = 6 .. 7, continuation i = 3, #3
//          i = 0 .. 2, #4 i = 0, then P5 .. P8), dedup'd against every existing child (incl. graft nodes).
//     If step 3 added no node the result is the comb31_v2 build (same node set; comb31_v2 numbering), bit for bit.
// Output: strictly topological, unique siblings, depth <= 15, k == max_depth == the deepest node's depth (>= chain length:
// a graft may extend past a short chain), n_alt == n_nodes - 1 - k, alt_of = i for hedges (-1 else), prob 1.0f.
// InvalidArgument (out untouched) on the mg_tree_build_comb64 conditions plus n_grafts > 4, grafts == nullptr with
// n_grafts > 0, and hist_pos + 15 overflowing int32 when n_grafts > 0.
Status mg_tree_build_hybrid_v2(int32_t anchor, const int32_t* draft, uint32_t k, const int32_t* alt1,
                               const int32_t* alt2, const int32_t* alt3, const MgSuffixGraft* grafts,
                               uint32_t n_grafts, int32_t hist_pos, MgSpecTree* out,
                               const MgTreeBuildOptions& opt = {});

// Probability-adaptive tree (Wave G6b). draft / alt1 / alt2 / alt3 as mg_tree_build_comb64 (k <= 15), probs / alt1_probs
// as mg_tree_build_hybrid64 ([k] each, nullptr / NaN => prior, clamped to [0, 1]), grafts as mg_tree_build_hybrid_v2.
// Per-depth model (== hybrid64), i = 0 .. k - 1: p(i) = probs[i] (prior 0.78), surv(0) = 1, surv(i) = surv(i-1) * p(i-1),
// miss = 1 - p(i), a2(i) = alt1_probs[i] (prior 0.5 * miss), rem = max(miss - a2(i), 0.25 * miss), a3(i) = 0.5 * rem,
// a4(i) = 0.25 * rem. Knobs (Wave G7b) P = opt.adaptive (defaults == Wave G6b): s = min(k, P.min_spine); chain(i) =
// the node of draft[i - 1] (chain(0) = the anchor); continuation factors (c21, c211, c22, c31) = (0.75, 0.80, 0.65, 0.70),
// P.sharp_cont => (0.90, 0.90, 0.80, 0.85) (all <= 1; #2 -> #1 -> #1 = 0.60 / 0.81 of S2); gain(i) = surv(i), with
// P.exact_chain_gain => surv(i) * p(i) (== surv(i + 1): the probability that draft[i] itself is accepted).
//   1. node 0 = anchor, nodes 1 .. s = the #1 spine draft[0 .. s-1] (parent i, depth i + 1) — always placed.
//   2. candidates (id in [0, vocab), hedges != draft[i], score > 0):
//        #1 deep chain   draft[i]       i = s .. k-1   parent chain(i)        score gain(i)
//        #2 hedge        alt1[i]        i < k          parent chain(i)        S2 = surv(i) * a2(i)
//        #2 -> #1        draft[i + 1]   i + 1 < k      parent #2 hedge i      S21 = S2 * p(i+1) * c21
//        #2 -> #1 -> #1  draft[i + 2]   i + 2 < k      parent #2 -> #1 of i   S21 * p(i+2) * c211
//        #2 -> #2        alt1[i + 1]    i + 1 < k      parent #2 hedge i      S2 * a2(i+1) * c22 (alt1[i+1] != draft[i+1])
//        #3 hedge        alt2[i]        i < k          parent chain(i)        S3 = surv(i) * a3(i)
//        #3 -> #1        draft[i + 1]   i + 1 < k      parent #3 hedge i      S3 * p(i+1) * c31
//        #4 hedge        alt3[i]        i < k          parent chain(i)        surv(i) * a4(i)
//      ranked by score (descending; ties: shallower depth, then the tier order above, then lower i). Every child's score
//      is its parent's score times a factor in [0, 1] and it sits one level deeper => every parent ranks first (also
//      with exact_chain_gain: chain(i)'s own score is either 1 (anchor / spine) or gain(i - 1), and gain(i - 1) ==
//      surv(i) bitwise, so a hedge surv(i) * a(i) <= it, and the chain child gain(i) = surv(i) * p(i) <= it).
//   3. grafts (n_grafts > 0 AND P.graft_cap > 0 AND opt.max_nodes >= kMgAdaptiveGraftMinNodes only): first the core =
//      the #2 hedge candidates i < s in rank order; then grafts g = 0 .. n_grafts - 1 below chain(match_depth) (skipped:
//      ids == nullptr, len == 0, match_depth outside [0, k] or deeper than the spine): each id either follows the existing
//      child with that token (no slot used) or becomes a new node (alt_of -1, prob 1.0f) while fewer than
//      min(P.graft_cap, max_nodes - n_core) new nodes were added and the current node's depth < 15; a graft stops at its
//      first out-of-vocab id or when no new node may be added. No graft node added => the n_grafts == 0 tree, bit for
//      bit.
//   4. the ranked candidates fill nodes up to opt.max_nodes. A candidate whose parent was never placed is skipped; one
//      whose token already hangs below its parent (an earlier tier / a graft node) ADOPTS that node (no slot used, its
//      continuations hang below it).
// Output: strictly topological, unique siblings, depth <= 15, k == max_depth == the deepest node's depth (may be < k
// when the queue prefers shallow branches, > k when a graft extends a short chain), n_alt == n_nodes - 1 - k, alt_of = i
// for #2 / #3 / #4 hedges (-1 else), prob = the candidate score (1.0f for the anchor, spine and graft nodes).
// out_graft_nodes (optional): the number of NEW graft nodes in the returned tree (0 when none landed); untouched on error.
// out_expected_gain (optional): sum of expected accepted tokens for the returned tree (anchor 1.0 + spine + placed
// candidates); untouched on error.
// InvalidArgument (out / out_graft_nodes / out_expected_gain untouched) on the mg_tree_build_hybrid_v2 conditions plus
// P.min_spine outside [1, 15] and P.graft_cap > 16.
Status mg_tree_build_adaptive32(int32_t anchor, const int32_t* draft, uint32_t k, const float* probs, const int32_t* alt1,
                                const float* alt1_probs, const int32_t* alt2, const int32_t* alt3,
                                const MgSuffixGraft* grafts, uint32_t n_grafts, int32_t hist_pos, MgSpecTree* out,
                                const MgTreeBuildOptions& opt = {}, uint32_t* out_graft_nodes = nullptr,
                                float* out_expected_gain = nullptr);

// ---------------------------------------------------------------------------------------------------------------------
// Exact T = 0 greedy acceptance
// ---------------------------------------------------------------------------------------------------------------------
struct MgTreeAccept {
    uint32_t n_emit  = 0;      // 0 only when remaining == 0
    bool     stopped = false;  // out_ids[n_emit - 1] is a stop id
    int32_t  path_nodes[kMgTreeMaxEmit] = {};  // path_nodes[0] = 0 (anchor), path_nodes[i] at depth i
    int32_t  out_ids[kMgTreeMaxEmit]    = {};  // out_ids[i] = tgt[path_nodes[i]] (verified token after node i)
};

// tgt[0 .. tree.n_nodes-1]: target argmax of every tree row. max_emit = min(D + 1, remaining) with
// D = min(max(tree.k, tree.max_depth), 63). All builders set k == max_depth; the max() keeps hand-made trees that only
// set k (max_depth left 0) working — do NOT cap by max_depth alone.
//   cur = 0; emit tgt[0]; while n_emit < max_emit and the last emitted token is not a stop id: the child c of cur
//   with ids[c] == tgt[cur] (lowest node index => the main-chain child first) — none => stop; else cur = c, append c to
//   path_nodes and tgt[c] to out_ids.
// Invariants: out_ids[i] == ids[path_nodes[i + 1]] for i < n_emit - 1, depth(path_nodes[i]) == i, n_emit in
// [1, D + 1] (remaining > 0; <= 64). Equivalent to plain greedy AR decode (see the header comment).
// stop_ids: nullptr / n_stop == 0 => no stop tokens.
uint32_t mg_tree_accept_greedy(const MgSpecTree& tree, const int32_t* tgt, uint32_t remaining, MgTreeAccept* out,
                               const int32_t* stop_ids = kStopTokenIds.data(),
                               uint32_t n_stop = static_cast<uint32_t>(kStopTokenIds.size())) noexcept;

// Writes the accepted path into the device image: n_commit = acc.n_emit, commit_nodes[j] = path_nodes[j] (j < n_emit),
// -1 elsewhere.
void mg_tree_meta_set_commit(MgTreeMetaDev* meta, const MgTreeAccept& acc) noexcept;

// ---------------------------------------------------------------------------------------------------------------------
// Pure tree-attention helpers (shared bitwise by mg_tree_attn_exact.cu and the tests)
// ---------------------------------------------------------------------------------------------------------------------
struct MgTreeKeyRange {
    int64_t lo = 0;  // keys [lo, hi); empty (lo == hi == 0) for an invalid / padding row => output +0.0
    int64_t hi = 0;
};

// Number of tree rows the kernels treat as live: clamp(n_nodes, 0, min(rows, 64)).
MG_TREE_HD constexpr uint32_t mg_tree_live_rows(const MgTreeMetaDev& m, uint32_t rows) noexcept {
    const uint32_t cap = rows < kMgTreeMaxNodes ? rows : kMgTreeMaxNodes;
    const int32_t  n   = m.n_nodes;
    return n <= 0 ? 0u : (uint32_t(n) < cap ? uint32_t(n) : cap);
}

// Key range of tree row r. Valid row: r < live rows, hist_len >= 0, 0 <= node_pos[r] - hist_len < 64.
//   SWA (paged == false): hi = node_pos[r] + 1; lo = max(0, window != 0 && hi > window ? hi - window : 0,
//     node_pos[r] - ring_cap) — EXACTLY the range of a 1-row mg_swa_attn_exact at pos0 = hist = node_pos[r] after the
//     ancestors were committed one by one (with ring_cap >= window the ring clamp never binds).
//   Full (paged == true): lo = 0, hi = min(node_pos[r] + 1, pool_cap) with pool_cap = max_blocks * page_tokens.
MG_TREE_HD constexpr MgTreeKeyRange mg_tree_key_range(const MgTreeMetaDev& m, uint32_t r, uint32_t rows, bool paged,
                                                     uint32_t ring_cap, uint32_t window, uint64_t pool_cap) noexcept {
    MgTreeKeyRange out{};
    if (r >= mg_tree_live_rows(m, rows)) return out;
    const int64_t hist = m.hist_len;
    const int64_t pos  = m.node_pos[r];
    if (hist < 0 || pos < hist || pos - hist >= int64_t(kMgTreeMaxNodes)) return out;
    int64_t hi = pos + 1;
    int64_t lo = 0;
    if (paged) {
        if (uint64_t(hi) > pool_cap) hi = int64_t(pool_cap);
    } else {
        if (window != 0u && hi > int64_t(window)) lo = hi - int64_t(window);
        if (pos - int64_t(ring_cap) > lo) lo = pos - int64_t(ring_cap);
    }
    if (hi <= lo) return out;
    out.lo = lo;
    out.hi = hi;
    return out;
}

// The ancestor of tree row r (incl. r itself) sitting at absolute position p: the LOWEST node index a < live rows with
// bit a of ancestor_mask[r] and node_pos[a] == p; -1 when none (=> that key is masked, never an out-of-bounds row).
MG_TREE_HD constexpr int32_t mg_tree_ancestor_at(const MgTreeMetaDev& m, uint32_t r, int64_t p, uint32_t rows) noexcept {
    const uint32_t n = mg_tree_live_rows(m, rows);
    if (r >= n) return -1;
    const uint64_t mask = m.ancestor_mask[r];
    for (uint32_t a = 0; a < n; ++a) {
        if (((mask >> a) & 1ull) != 0ull && int64_t(m.node_pos[a]) == p) return int32_t(a);
    }
    return -1;
}

} // namespace stator::muse_glimmer
