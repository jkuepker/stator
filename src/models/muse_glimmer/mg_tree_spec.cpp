// src/models/muse_glimmer/mg_tree_spec.cpp — Muse-Glimmer-1.5 multi-branch DFlash-2 tree builder + exact T = 0 greedy
// tree acceptance (contract: mg_tree_spec.hpp). Pure host C++20, no allocation, no CUDA.

#include "mg_tree_spec.hpp"

#include "mg_dflash.hpp"

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <string>

namespace stator::muse_glimmer {

namespace {

Status bad(const char* what) { return Status::Err(ErrorCode::InvalidArgument, std::string("mg_tree_build: ") + what); }

bool in_vocab(int32_t id, uint32_t vocab) noexcept { return id >= 0 && uint32_t(id) < vocab; }

bool is_stop(int32_t id, const int32_t* stop_ids, uint32_t n_stop) noexcept {
    if (stop_ids == nullptr) return false;
    for (uint32_t i = 0; i < n_stop; ++i)
        if (stop_ids[i] == id) return true;
    return false;
}

// Appends node `n` with the given parent / token to the tree (positions & masks derived from the parent).
void add_node(MgSpecTree* t, uint32_t n, int32_t parent, int32_t id, int32_t alt_of, float prob) noexcept {
    const uint64_t pmask = parent < 0 ? 0ull : t->ancestor_mask[parent];
    const int32_t  dep   = parent < 0 ? 0 : t->depth[parent] + 1;
    t->ids[n]            = id;
    t->parent[n]         = parent;
    t->depth[n]          = dep;
    t->pos[n]            = t->hist_pos + dep;
    t->ancestor_mask[n]  = pmask | (1ull << n);
    t->alt_of[n]         = alt_of;
    t->prob[n]           = prob;
}

// Pads the unused rows n .. 63 (ids / parent / depth / pos / alt_of -1, mask 0, prob 0) and writes the device image
// (n_commit 0, commit_nodes -1, unused node_pos / ids -1, unused masks 0).
void finish_tree(MgSpecTree* t, uint32_t n) noexcept {
    t->n_nodes = n;
    for (uint32_t r = n; r < kMgTreeMaxNodes; ++r) {
        t->ids[r]           = -1;
        t->parent[r]        = -1;
        t->depth[r]         = -1;
        t->pos[r]           = -1;
        t->ancestor_mask[r] = 0ull;
        t->alt_of[r]        = -1;
        t->prob[r]          = 0.0f;
    }
    MgTreeMetaDev& m = t->meta;
    m.hist_len       = t->hist_pos;
    m.n_nodes        = int32_t(n);
    m.n_commit       = 0;
    m.reserved       = 0;
    for (uint32_t r = 0; r < kMgTreeMaxNodes; ++r) {
        m.node_pos[r]      = t->pos[r];
        m.ancestor_mask[r] = r < n ? t->ancestor_mask[r] : 0ull;
        m.commit_nodes[r]  = -1;
        m.ids[r]           = t->ids[r];
    }
}

bool env_flag_unset(const char* name) noexcept {
    const char* e = std::getenv(name);
    return e == nullptr || e[0] == '\0' || std::strcmp(e, "0") == 0;
}

// True iff a node of the tree (nodes [1, n)) hangs below `parent` with token `id` (sibling dedup).
bool has_child(const MgSpecTree& t, uint32_t n, int32_t parent, int32_t id) noexcept {
    for (uint32_t c = 1; c < n; ++c)
        if (t.parent[c] == parent && t.ids[c] == id) return true;
    return false;
}

// ---- comb64 v2 slot layout (Wave G3b, contract: mg_tree_spec.hpp): fixed priority tiers over chain indices [lo, hi)
// (clamped to the chain). The 8 tiers partition every (kind, i) candidate, so each is tried exactly once.
enum CombV2Kind : uint8_t { kCombH2 = 0, kCombC21 = 1, kCombH3 = 2, kCombH4 = 3 };

struct CombV2Tier {
    CombV2Kind kind;
    uint32_t   lo;
    uint32_t   hi;
};

constexpr CombV2Tier kCombV2Tiers[] = {
    {kCombH2, 0u, kMgComb31V2ShallowH2},              // P1 shallow #2 hedges
    {kCombC21, 0u, kMgComb31V2Cont},                  // P2 #2 -> #1 continuations
    {kCombH3, 0u, kMgComb31V2H3},                     // P3 shallow #3 hedges
    {kCombH4, 0u, kMgComb31V2H4},                     // P4 shallow #4 hedges
    {kCombH2, kMgComb31V2ShallowH2, kMgTreeMaxDraft},  // P5 deep #2 hedges
    {kCombC21, kMgComb31V2Cont, kMgTreeMaxDraft},      // P6 remaining continuations
    {kCombH3, kMgComb31V2H3, kMgTreeMaxDraft},         // P7 remaining #3 hedges
    {kCombH4, kMgComb31V2H4, kMgTreeMaxDraft},         // P8 remaining #4 hedges
};
static_assert(kMgComb31V2ShallowH2 <= kMgTreeMaxDraft && kMgComb31V2Cont <= kMgTreeMaxDraft &&
                  kMgComb31V2H3 <= kMgTreeMaxDraft && kMgComb31V2H4 <= kMgTreeMaxDraft,
              "comb64 v2 tier bounds lie inside the DFlash-2 chain");
static_assert(kMgComb31V2MinNodes == 2u + kMgTreeMaxDraft && kMgComb31V2MaxNodes + 1u == kMgTreeMaxNodes,
              "comb64 v2 range: at least one hedge slot at k = 15, below the full 64-row comb");

// hybrid_v2 (Wave G5b): the same 8 tiers split around the graft phase. Core = P1 / P2 cut at the hybrid_v2 core sizes;
// tail = the rest of P1 / P2 followed by P3 .. P8 (the comb31_v2 order, minus the core). Core + tail partition exactly
// the (kind, i) candidates of kCombV2Tiers, so with zero graft nodes the node SET equals comb31_v2's.
constexpr CombV2Tier kHybridV2Core[] = {
    {kCombH2, 0u, kMgHybridV2CoreH2},    // #2 hedges at depths 1 .. 6
    {kCombC21, 0u, kMgHybridV2CoreCont},  // #2 -> #1 continuations below the depth 1 .. 3 #2 hedges
};
constexpr CombV2Tier kHybridV2Tail[] = {
    {kCombH2, kMgHybridV2CoreH2, kMgComb31V2ShallowH2},  // rest of P1 (#2 depths 7 .. 8)
    {kCombC21, kMgHybridV2CoreCont, kMgComb31V2Cont},    // rest of P2 (continuation below the depth 4 #2 hedge)
    kCombV2Tiers[2], kCombV2Tiers[3], kCombV2Tiers[4], kCombV2Tiers[5], kCombV2Tiers[6], kCombV2Tiers[7],
};
static_assert(kMgHybridV2CoreH2 <= kMgComb31V2ShallowH2 && kMgHybridV2CoreCont <= kMgComb31V2Cont,
              "hybrid_v2 core is a prefix of the comb31_v2 P1 / P2 tiers");
static_assert(kCombV2Tiers[0].kind == kCombH2 && kCombV2Tiers[0].lo == 0u && kCombV2Tiers[0].hi == kMgComb31V2ShallowH2 &&
                  kCombV2Tiers[1].kind == kCombC21 && kCombV2Tiers[1].lo == 0u &&
                  kCombV2Tiers[1].hi == kMgComb31V2Cont,
              "hybrid_v2 core + tail cover exactly the comb31_v2 tiers (P1 / P2 split, P3 .. P8 verbatim)");

bool comb_v2_applies(int8_t sel, uint32_t cap) noexcept {
    const bool on = sel < 0 ? mg_comb31_v2_latched() : sel > 0;
    return on && cap >= kMgComb31V2MinNodes && cap <= kMgComb31V2MaxNodes;
}

// Fills nodes [n, cap) with the candidates of tiers[0 .. n_tiers) (a tree holding at least the anchor + k chain nodes);
// returns the new node count. h2_idx[i] (caller-owned, -1 = none) = node index of the #2 hedge below chain node i: set by
// the #2 tiers, read by the continuation tiers, so the state carries across consecutive calls (hybrid_v2 core / tail).
uint32_t comb_v2_fill(MgSpecTree* t, uint32_t n, uint32_t cap, const CombV2Tier* tiers, uint32_t n_tiers,
                      int32_t (&h2_idx)[kMgTreeMaxDraft], const int32_t* draft, uint32_t k, const int32_t* alt1,
                      const int32_t* alt2, const int32_t* alt3, uint32_t vocab) noexcept {
    const int32_t* const src[4] = {alt1, nullptr, alt2, alt3};  // indexed by CombV2Kind (continuations use draft)
    for (uint32_t ti = 0; ti < n_tiers; ++ti) {
        const CombV2Tier& tier = tiers[ti];
        const uint32_t hi = tier.hi < k ? tier.hi : k;
        for (uint32_t i = tier.lo; i < hi && n < cap; ++i) {
            int32_t parent = int32_t(i);
            int32_t id     = -1;
            int32_t alt_of = int32_t(i);
            if (tier.kind == kCombC21) {
                if (i + 1u >= k || h2_idx[i] < 0) continue;  // depth <= k; only below a placed #2 hedge
                parent = h2_idx[i];
                id     = draft[i + 1u];
                alt_of = -1;
            } else {
                const int32_t* a = src[tier.kind];
                if (a == nullptr) break;
                id = a[i];
                if (!in_vocab(id, vocab)) continue;
            }
            if (has_child(*t, n, parent, id)) continue;  // duplicate sibling: skipped, no slot burned
            add_node(t, n, parent, id, alt_of, 1.0f);
            if (tier.kind == kCombH2) h2_idx[i] = int32_t(n);
            ++n;
        }
    }
    return n;
}

} // namespace

bool mg_tree_verify_enabled() noexcept { return env_flag_unset(kMgNoTreeVerifyEnv); }

// Wave E-C: default OFF (live TP=2 A/B: flat #1 + #2 comb beat smart32 by +4.95 tok/s). Opt-in STATOR_MG_SMART_TREE;
// the kill switch STATOR_NO_MG_SMART_TREE wins.
bool mg_smart_tree_enabled() noexcept { return !env_flag_unset(kMgSmartTreeEnv) && env_flag_unset(kMgNoSmartTreeEnv); }

bool mg_hybrid_tree_enabled() noexcept { return !env_flag_unset(kMgHybridTreeEnv) && env_flag_unset(kMgNoHybridTreeEnv); }

bool mg_hybrid_tree_v2_enabled() noexcept {
    return !env_flag_unset(kMgHybridTreeV2Env) && env_flag_unset(kMgNoHybridTreeV2Env);
}

bool mg_adaptive_tree32_enabled() noexcept {
    // Wave G10 default ON (verified 89.80 tok/s BetterBench with bt2/ht2 + pure W4A4 + R=32);
    // explicit STATOR_MG_ADAPTIVE_TREE32=0 or kill switch STATOR_NO_MG_ADAPTIVE_TREE32=1 disables it.
    const char* e            = std::getenv(kMgAdaptiveTree32Env);
    const bool  explicit_off = (e != nullptr && e[0] == '0' && e[1] == '\0');
    return !explicit_off && env_flag_unset(kMgNoAdaptiveTree32Env);
}

uint32_t mg_adaptive_parse_knob(const char* s, uint32_t lo, uint32_t hi, uint32_t dflt) noexcept {
    if (s == nullptr || s[0] == '\0') return dflt;
    errno = 0;
    char*           end = nullptr;
    const long long v   = std::strtoll(s, &end, 10);
    if (end == s || end == nullptr || *end != '\0') return dflt;  // empty digits / trailing garbage
    if (errno == ERANGE) return v < 0 ? lo : hi;                  // saturated magnitude: clamp
    if (v < static_cast<long long>(lo)) return lo;
    if (v > static_cast<long long>(hi)) return hi;
    return static_cast<uint32_t>(v);
}

MgAdaptiveTreeParams mg_adaptive_tree_params_from_env() noexcept {
    MgAdaptiveTreeParams p{};
    p.min_spine        = mg_adaptive_parse_knob(std::getenv(kMgAdapMinSpineEnv), 1u, kMgTreeMaxDraft, kMgAdaptiveMinSpine);
    p.graft_cap        = mg_adaptive_parse_knob(std::getenv(kMgAdapGraftCapEnv), 0u, kMgAdaptiveMaxGraftCap,
                                                kMgAdaptiveGraftCap);
    p.exact_chain_gain = !env_flag_unset(kMgAdapExactChainEnv);
    p.sharp_cont       = !env_flag_unset(kMgAdapSharpContEnv);
    return p;
}

bool mg_adaptive_r16_enabled() noexcept {
    return !env_flag_unset(kMgAdaptiveR16Env) && env_flag_unset(kMgNoAdaptiveR16Env);
}

static float parse_positive_float_env(const char* name, float dflt) noexcept {
    const char* s = std::getenv(name);
    if (s == nullptr || s[0] == '\0') return dflt;
    errno     = 0;
    char* end = nullptr;
    const float v = std::strtof(s, &end);
    if (end == s || end == nullptr || *end != '\0' || errno == ERANGE || !std::isfinite(v) || !(v > 0.0f)) return dflt;
    return v;
}

MgAdaptiveBudgetCfg mg_adaptive_budget_cfg_from_env() noexcept {
    MgAdaptiveBudgetCfg cfg{};
    cfg.t16_ms = parse_positive_float_env(kMgAdaptiveR16MsEnv, cfg.t16_ms);
    cfg.t32_ms = parse_positive_float_env(kMgAdaptiveR32MsEnv, cfg.t32_ms);
    return cfg;
}

bool mg_comb31_v2_enabled() noexcept { return !env_flag_unset(kMgComb31V2Env) && env_flag_unset(kMgNoComb31V2Env); }

bool mg_comb31_v2_latched() noexcept {
    static const bool v = mg_comb31_v2_enabled();
    return v;
}

uint32_t mg_tree_nodes_from_env() noexcept {
    const char* e = std::getenv(kMgTreeNodesEnv);
    if (e == nullptr || e[0] == '\0') return kMgTreeDefaultNodes;
    errno = 0;
    char*           end = nullptr;
    const long long v   = std::strtoll(e, &end, 10);
    if (end == e || end == nullptr || *end != '\0') return kMgTreeDefaultNodes;  // empty digits / trailing garbage
    if (errno == ERANGE) return v < 0 ? 1u : kMgTreeMaxNodes;                    // saturated magnitude: clamp
    if (v < 1) return 1u;
    if (v > static_cast<long long>(kMgTreeMaxNodes)) return kMgTreeMaxNodes;
    return static_cast<uint32_t>(v);
}

Status mg_tree_build(int32_t anchor, const int32_t* draft, uint32_t k, const int32_t* alt_ids, const float* alt_probs,
                     int32_t hist_pos, MgSpecTree* out, const MgTreeBuildOptions& opt) {
    if (out == nullptr) return bad("out == nullptr");
    if (k > kMgTreeMaxDraft) return bad("k > 15");
    if (k > 0u && draft == nullptr) return bad("draft == nullptr with k > 0");
    if (opt.vocab == 0u) return bad("vocab == 0");
    if (!in_vocab(anchor, opt.vocab)) return bad("anchor id outside [0, vocab)");
    for (uint32_t i = 0; i < k; ++i)
        if (!in_vocab(draft[i], opt.vocab)) return bad("draft id outside [0, vocab)");
    if (hist_pos < 0) return bad("hist_pos < 0");
    if (int64_t(hist_pos) + int64_t(k) > int64_t(INT32_MAX)) return bad("hist_pos + k overflows int32");
    if (opt.max_nodes < 1u + k || opt.max_nodes > kMgTreeMaxNodes) return bad("max_nodes outside [1 + k, 64]");

    // ---- candidate alternates (chain index order), then the budget cut by probability
    bool     keep[kMgTreeMaxDraft] = {};
    uint32_t n_valid               = 0;
    if (alt_ids != nullptr) {
        for (uint32_t i = 0; i < k; ++i) {
            const int32_t a = alt_ids[i];
            if (!in_vocab(a, opt.vocab) || a == draft[i]) continue;
            if (alt_probs != nullptr && !(alt_probs[i] >= opt.min_alt_prob)) continue;  // NaN => dropped
            keep[i] = true;
            ++n_valid;
        }
    }
    const uint32_t budget = opt.max_nodes - 1u - k;
    while (n_valid > budget) {  // drop the lowest-probability kept alt (ties / no probs => the highest chain index)
        int32_t worst = -1;
        for (uint32_t i = 0; i < k; ++i) {
            if (!keep[i]) continue;
            if (worst < 0) {
                worst = int32_t(i);
                continue;
            }
            const float pi = alt_probs != nullptr ? alt_probs[i] : 1.0f;
            const float pw = alt_probs != nullptr ? alt_probs[worst] : 1.0f;
            if (pi <= pw) worst = int32_t(i);  // later index wins ties => lower indices are kept
        }
        keep[worst] = false;
        --n_valid;
    }

    // ---- assemble
    MgSpecTree t{};
    t.k        = k;
    t.hist_pos = hist_pos;
    add_node(&t, 0u, -1, anchor, -1, 1.0f);
    for (uint32_t i = 0; i < k; ++i) add_node(&t, i + 1u, int32_t(i), draft[i], -1, 1.0f);
    uint32_t n = 1u + k;
    for (uint32_t i = 0; i < k; ++i) {
        if (!keep[i]) continue;
        add_node(&t, n, int32_t(i), alt_ids[i], int32_t(i), alt_probs != nullptr ? alt_probs[i] : 1.0f);
        ++n;
    }
    t.n_alt     = n - 1u - k;
    t.max_depth = k;
    finish_tree(&t, n);
    *out = t;
    return Status::Ok();
}

Status mg_tree_build_general(int32_t anchor, uint32_t n_nodes, const int32_t* ids, const int32_t* parents,
                             int32_t hist_pos, MgSpecTree* out, const MgTreeBuildOptions& opt) {
    if (out == nullptr) return bad("out == nullptr");
    if (opt.vocab == 0u) return bad("vocab == 0");
    if (ids == nullptr || parents == nullptr) return bad("ids / parents == nullptr");
    if (n_nodes == 0u || n_nodes > kMgTreeMaxNodes) return bad("n_nodes outside [1, 64]");
    if (opt.max_nodes > kMgTreeMaxNodes) return bad("max_nodes > 64");
    if (n_nodes > opt.max_nodes) return bad("n_nodes > max_nodes");
    if (!in_vocab(anchor, opt.vocab)) return bad("anchor id outside [0, vocab)");
    if (ids[0] != anchor) return bad("ids[0] != anchor");
    if (parents[0] != -1) return bad("parents[0] != -1");
    if (hist_pos < 0) return bad("hist_pos < 0");

    // ---- validate shape (strict topological order => no cycles, path_nodes[j] >= j)
    int32_t  depth[kMgTreeMaxNodes] = {};
    uint32_t max_depth              = 0;
    for (uint32_t i = 1; i < n_nodes; ++i) {
        const int32_t p = parents[i];
        if (p < 0 || p >= int32_t(i)) return bad("parents[i] outside [0, i) (not strictly topological)");
        if (!in_vocab(ids[i], opt.vocab)) return bad("node id outside [0, vocab)");
        depth[i] = depth[p] + 1;
        if (depth[i] > int32_t(kMgTreeMaxDraft)) return bad("depth > 15");
        for (uint32_t s = 1; s < i; ++s)
            if (parents[s] == p && ids[s] == ids[i]) return bad("duplicate sibling (same parent, same id)");
        if (uint32_t(depth[i]) > max_depth) max_depth = uint32_t(depth[i]);
    }
    if (int64_t(hist_pos) + int64_t(max_depth) > int64_t(INT32_MAX)) return bad("hist_pos + max_depth overflows int32");

    // ---- assemble (max_depth <= n_nodes - 1: each depth level needs its own node => n_alt never underflows)
    MgSpecTree t{};
    t.hist_pos = hist_pos;
    for (uint32_t i = 0; i < n_nodes; ++i) add_node(&t, i, i == 0u ? -1 : parents[i], ids[i], -1, 1.0f);
    t.k         = max_depth;
    t.max_depth = max_depth;
    t.n_alt     = n_nodes - 1u - max_depth;
    finish_tree(&t, n_nodes);
    *out = t;
    return Status::Ok();
}

Status mg_tree_build_comb64(int32_t anchor, const int32_t* draft, uint32_t k, const int32_t* alt1, const int32_t* alt2,
                            const int32_t* alt3, int32_t hist_pos, MgSpecTree* out, const MgTreeBuildOptions& opt) {
    if (out == nullptr) return bad("out == nullptr");
    if (k > kMgTreeMaxDraft) return bad("k > 15");
    if (k > 0u && draft == nullptr) return bad("draft == nullptr with k > 0");
    if (opt.vocab == 0u) return bad("vocab == 0");
    if (!in_vocab(anchor, opt.vocab)) return bad("anchor id outside [0, vocab)");
    for (uint32_t i = 0; i < k; ++i)
        if (!in_vocab(draft[i], opt.vocab)) return bad("draft id outside [0, vocab)");
    if (hist_pos < 0) return bad("hist_pos < 0");
    if (int64_t(hist_pos) + int64_t(k) > int64_t(INT32_MAX)) return bad("hist_pos + k overflows int32");
    if (opt.max_nodes < 1u + k || opt.max_nodes > kMgTreeMaxNodes) return bad("max_nodes outside [1 + k, 64]");

    // ---- anchor + #1 main chain (always fits: max_nodes >= 1 + k)
    MgSpecTree t{};
    t.k        = k;
    t.hist_pos = hist_pos;
    add_node(&t, 0u, -1, anchor, -1, 1.0f);
    for (uint32_t i = 0; i < k; ++i) add_node(&t, i + 1u, int32_t(i), draft[i], -1, 1.0f);
    uint32_t       n   = 1u + k;
    const uint32_t cap = opt.max_nodes;

    // ---- Wave G3b v2 slot layout (opt-in, R in [17, 63]); otherwise the v1 tiers below, unchanged
    if (comb_v2_applies(opt.comb31_v2, cap)) {
        int32_t h2_idx[kMgTreeMaxDraft];
        for (int32_t& x : h2_idx) x = -1;
        n = comb_v2_fill(&t, n, cap, kCombV2Tiers, uint32_t(std::size(kCombV2Tiers)), h2_idx, draft, k, alt1, alt2,
                         alt3, opt.vocab);
        t.n_alt     = n - 1u - k;
        t.max_depth = k;  // continuations sit at depth i + 2 <= k
        finish_tree(&t, n);
        *out = t;
        return Status::Ok();
    }

    // ---- #2 hedges (sibling of draft[i] below node i); a1_idx[i] = node index of the depth i + 1 hedge, -1 = none
    int32_t a1_idx[kMgTreeMaxDraft];
    for (uint32_t i = 0; i < kMgTreeMaxDraft; ++i) a1_idx[i] = -1;
    if (alt1 != nullptr) {
        for (uint32_t i = 0; i < k && n < cap; ++i) {
            const int32_t a = alt1[i];
            if (!in_vocab(a, opt.vocab) || a == draft[i]) continue;
            add_node(&t, n, int32_t(i), a, int32_t(i), 1.0f);
            a1_idx[i] = int32_t(n);
            ++n;
        }
    }
    // ---- depth-2 parallel-block continuations: draft[i + 1] below the #2 hedge of depth i + 1. a1_idx[i] < n keeps
    // strict topological order; the hedge is a fresh leaf, so the continuation is never a duplicate sibling.
    for (uint32_t i = 0; i + 1u < k && n < cap; ++i) {
        if (a1_idx[i] < 0) continue;
        add_node(&t, n, a1_idx[i], draft[i + 1u], -1, 1.0f);
        ++n;
    }
    // ---- #3 then #4 hedges, deduplicated against every existing child of node i
    const int32_t* const tiers[2] = {alt2, alt3};
    for (const int32_t* alt : tiers) {
        if (alt == nullptr) continue;
        for (uint32_t i = 0; i < k && n < cap; ++i) {
            const int32_t a = alt[i];
            if (!in_vocab(a, opt.vocab) || has_child(t, n, int32_t(i), a)) continue;
            add_node(&t, n, int32_t(i), a, int32_t(i), 1.0f);
            ++n;
        }
    }
    t.n_alt     = n - 1u - k;
    t.max_depth = k;  // continuations sit at depth i + 2 <= k
    finish_tree(&t, n);
    *out = t;
    return Status::Ok();
}

Status mg_tree_build_chain64(int32_t anchor, const int32_t* chain, uint32_t k, int32_t hist_pos, MgSpecTree* out,
                             const MgTreeBuildOptions& opt) {
    if (out == nullptr) return bad("out == nullptr");
    if (k > kMgTreeMaxChain) return bad("k > 63");
    if (k > 0u && chain == nullptr) return bad("chain == nullptr with k > 0");
    if (opt.vocab == 0u) return bad("vocab == 0");
    if (!in_vocab(anchor, opt.vocab)) return bad("anchor id outside [0, vocab)");
    for (uint32_t i = 0; i < k; ++i)
        if (!in_vocab(chain[i], opt.vocab)) return bad("chain id outside [0, vocab)");
    if (hist_pos < 0) return bad("hist_pos < 0");
    if (int64_t(hist_pos) + int64_t(k) > int64_t(INT32_MAX)) return bad("hist_pos + k overflows int32");
    if (opt.max_nodes < 1u + k || opt.max_nodes > kMgTreeMaxNodes) return bad("max_nodes outside [1 + k, 64]");

    MgSpecTree t{};
    t.hist_pos = hist_pos;
    add_node(&t, 0u, -1, anchor, -1, 1.0f);  // mask built incrementally from the parent: bit n <= 63, never 1ull << 64
    for (uint32_t i = 0; i < k; ++i) add_node(&t, i + 1u, int32_t(i), chain[i], -1, 1.0f);
    t.k         = k;
    t.max_depth = k;
    t.n_alt     = 0;
    finish_tree(&t, 1u + k);
    *out = t;
    return Status::Ok();
}

namespace {

constexpr double   kHybridPriorMain = 0.78;  // prior p_main(i) without probabilities
constexpr uint32_t kHybridMaxHedge  = kMgTreeMaxDraft;

double clamp01(double v) noexcept { return v < 0.0 ? 0.0 : (v > 1.0 ? 1.0 : v); }

enum HybridKind : uint8_t { kH2 = 0, kH3 = 1, kH4 = 2, kC21 = 3, kC22 = 4, kC31 = 5 };

struct HybridCand {
    double   score;
    uint32_t depth;  // depth of the candidate node
    uint8_t  kind;
    uint8_t  i;      // chain index of the hedge's parent (hedges) / of the hedge (continuations)
    int32_t  id;
};

bool hybrid_before(const HybridCand& a, const HybridCand& b) noexcept {
    if (a.score != b.score) return a.score > b.score;
    if (a.depth != b.depth) return a.depth < b.depth;
    if (a.kind != b.kind) return a.kind < b.kind;
    return a.i < b.i;
}

// Child of `parent` with token `id` among nodes [1, n), -1 if none.
int32_t find_child(const MgSpecTree& t, uint32_t n, int32_t parent, int32_t id) noexcept {
    for (uint32_t c = 1; c < n; ++c)
        if (t.parent[c] == parent && t.ids[c] == id) return int32_t(c);
    return -1;
}

}  // namespace

Status mg_tree_build_hybrid64(int32_t anchor, const int32_t* draft, uint32_t k, const float* probs, const int32_t* alt1,
                              const float* alt1_probs, const int32_t* alt2, const int32_t* alt3,
                              const MgSuffixGraft* grafts, uint32_t n_grafts, int32_t hist_pos, MgSpecTree* out,
                              const MgTreeBuildOptions& opt) {
    if (out == nullptr) return bad("out == nullptr");
    if (k > kMgTreeMaxChain) return bad("k > 63");
    if (k > 0u && draft == nullptr) return bad("draft == nullptr with k > 0");
    if (opt.vocab == 0u) return bad("vocab == 0");
    if (!in_vocab(anchor, opt.vocab)) return bad("anchor id outside [0, vocab)");
    for (uint32_t i = 0; i < k; ++i)
        if (!in_vocab(draft[i], opt.vocab)) return bad("draft id outside [0, vocab)");
    if (n_grafts > kMgMaxSuffixGrafts) return bad("n_grafts > 4");
    if (n_grafts > 0u && grafts == nullptr) return bad("grafts == nullptr with n_grafts > 0");
    if (hist_pos < 0) return bad("hist_pos < 0");
    if (int64_t(hist_pos) + int64_t(n_grafts > 0u ? kMgTreeMaxChain : k) > int64_t(INT32_MAX))
        return bad("hist_pos + depth overflows int32");
    if (opt.max_nodes < 1u + k || opt.max_nodes > kMgTreeMaxNodes) return bad("max_nodes outside [1 + k, 64]");

    MgSpecTree t{};
    t.hist_pos = hist_pos;
    add_node(&t, 0u, -1, anchor, -1, 1.0f);
    for (uint32_t i = 0; i < k; ++i) add_node(&t, i + 1u, int32_t(i), draft[i], -1, 1.0f);
    uint32_t       n   = 1u + k;
    const uint32_t cap = opt.max_nodes;
    const uint32_t kh  = k < kHybridMaxHedge ? k : kHybridMaxHedge;  // hedge depths 0 .. kh - 1

    // ---- per-depth probability model
    double p_main[kHybridMaxHedge] = {};
    double surv[kHybridMaxHedge]   = {};
    double a2[kHybridMaxHedge]     = {};
    double a3[kHybridMaxHedge]     = {};
    double a4[kHybridMaxHedge]     = {};
    double run                     = 1.0;
    for (uint32_t i = 0; i < kh; ++i) {
        double p = kHybridPriorMain;
        if (probs != nullptr && !std::isnan(probs[i])) p = clamp01(double(probs[i]));
        p_main[i] = p;
        surv[i]   = run;
        run *= p;
        const double miss = 1.0 - p;
        double       q2   = 0.5 * miss;
        if (alt1_probs != nullptr && !std::isnan(alt1_probs[i])) q2 = clamp01(double(alt1_probs[i]));
        const double rem = std::max(miss - q2, 0.25 * miss);
        a2[i]            = q2;
        a3[i]            = 0.5 * rem;
        a4[i]            = 0.25 * rem;
    }

    // ---- candidates
    HybridCand cand[3u * kHybridMaxHedge + 3u * kHybridMaxHedge];
    uint32_t   nc = 0;
    auto       push = [&](double score, uint32_t depth, HybridKind kind, uint32_t i, int32_t id) {
        if (!(score > 0.0)) return;
        cand[nc++] = HybridCand{score, depth, uint8_t(kind), uint8_t(i), id};
    };
    for (uint32_t i = 0; i < kh; ++i) {
        const double s2 = surv[i] * a2[i];
        const double s3 = surv[i] * a3[i];
        if (alt1 != nullptr && in_vocab(alt1[i], opt.vocab) && alt1[i] != draft[i]) {
            push(s2, i + 1u, kH2, i, alt1[i]);
            if (i + 1u < kh) {
                push(s2 * p_main[i + 1u], i + 2u, kC21, i, draft[i + 1u]);
                if (in_vocab(alt1[i + 1u], opt.vocab) && alt1[i + 1u] != draft[i + 1u])
                    push(s2 * a2[i + 1u], i + 2u, kC22, i, alt1[i + 1u]);
            }
        }
        if (alt2 != nullptr && in_vocab(alt2[i], opt.vocab) && alt2[i] != draft[i]) {
            push(s3, i + 1u, kH3, i, alt2[i]);
            if (i + 1u < kh) push(s3 * p_main[i + 1u], i + 2u, kC31, i, draft[i + 1u]);
        }
        if (alt3 != nullptr && in_vocab(alt3[i], opt.vocab) && alt3[i] != draft[i])
            push(surv[i] * a4[i], i + 1u, kH4, i, alt3[i]);
    }
    std::sort(cand, cand + nc, hybrid_before);

    int32_t h2_idx[kHybridMaxHedge];
    int32_t h3_idx[kHybridMaxHedge];
    for (uint32_t i = 0; i < kHybridMaxHedge; ++i) h2_idx[i] = h3_idx[i] = -1;
    for (uint32_t c = 0; c < nc && n < cap; ++c) {
        const HybridCand& x      = cand[c];
        int32_t           parent = int32_t(x.i);
        if (x.kind == kC21 || x.kind == kC22) parent = h2_idx[x.i];
        if (x.kind == kC31) parent = h3_idx[x.i];
        if (parent < 0) continue;  // its hedge was dropped / deduplicated
        if (has_child(t, n, parent, x.id)) continue;
        add_node(&t, n, parent, x.id, x.kind <= kH4 ? int32_t(x.i) : -1, float(x.score));
        if (x.kind == kH2) h2_idx[x.i] = int32_t(n);
        if (x.kind == kH3) h3_idx[x.i] = int32_t(n);
        ++n;
    }

    // ---- suffix grafts into the remaining slots (shared prefixes extend existing nodes)
    for (uint32_t g = 0; g < n_grafts; ++g) {
        const MgSuffixGraft& sg = grafts[g];
        if (sg.ids == nullptr || sg.len == 0u || sg.match_depth < 0 || uint32_t(sg.match_depth) > k) continue;
        int32_t cur = sg.match_depth;  // chain node index == depth
        for (uint32_t j = 0; j < sg.len; ++j) {
            const int32_t id = sg.ids[j];
            if (!in_vocab(id, opt.vocab)) break;
            const int32_t existing = find_child(t, n, cur, id);
            if (existing >= 0) {
                cur = existing;
                continue;
            }
            if (n >= cap || t.depth[cur] >= int32_t(kMgTreeMaxChain)) break;
            add_node(&t, n, cur, id, -1, 1.0f);
            cur = int32_t(n);
            ++n;
        }
    }

    uint32_t md = 0;
    for (uint32_t c = 0; c < n; ++c) md = std::max<uint32_t>(md, uint32_t(t.depth[c]));
    t.k         = md;
    t.max_depth = md;
    t.n_alt     = n - 1u - md;
    finish_tree(&t, n);
    *out = t;
    return Status::Ok();
}

Status mg_tree_build_hybrid_v2(int32_t anchor, const int32_t* draft, uint32_t k, const int32_t* alt1,
                               const int32_t* alt2, const int32_t* alt3, const MgSuffixGraft* grafts,
                               uint32_t n_grafts, int32_t hist_pos, MgSpecTree* out, const MgTreeBuildOptions& opt) {
    if (out == nullptr) return bad("out == nullptr");
    if (k > kMgTreeMaxDraft) return bad("k > 15");
    if (k > 0u && draft == nullptr) return bad("draft == nullptr with k > 0");
    if (opt.vocab == 0u) return bad("vocab == 0");
    if (!in_vocab(anchor, opt.vocab)) return bad("anchor id outside [0, vocab)");
    for (uint32_t i = 0; i < k; ++i)
        if (!in_vocab(draft[i], opt.vocab)) return bad("draft id outside [0, vocab)");
    if (n_grafts > kMgMaxSuffixGrafts) return bad("n_grafts > 4");
    if (n_grafts > 0u && grafts == nullptr) return bad("grafts == nullptr with n_grafts > 0");
    if (hist_pos < 0) return bad("hist_pos < 0");
    if (int64_t(hist_pos) + int64_t(n_grafts > 0u ? kMgHybridV2MaxDepth : k) > int64_t(INT32_MAX))
        return bad("hist_pos + depth overflows int32");
    if (opt.max_nodes < 1u + k || opt.max_nodes > kMgTreeMaxNodes) return bad("max_nodes outside [1 + k, 64]");

    // comb31_v2 forced on (v1 bit for bit outside [17, 63]): the result whenever no graft node is placed.
    MgTreeBuildOptions co = opt;
    co.comb31_v2          = 1;
    const uint32_t cap    = opt.max_nodes;
    if (n_grafts == 0u || cap < kMgComb31V2MinNodes || cap > kMgComb31V2MaxNodes)
        return mg_tree_build_comb64(anchor, draft, k, alt1, alt2, alt3, hist_pos, out, co);

    // ---- anchor + #1 chain, then the comb31_v2 high-yield core (#2 depths 1 .. 6, continuations below #2 1 .. 3)
    MgSpecTree t{};
    t.hist_pos = hist_pos;
    add_node(&t, 0u, -1, anchor, -1, 1.0f);
    for (uint32_t i = 0; i < k; ++i) add_node(&t, i + 1u, int32_t(i), draft[i], -1, 1.0f);
    int32_t h2_idx[kMgTreeMaxDraft];  // shared by core and tail: tail continuations hang below core #2 hedges
    for (int32_t& x : h2_idx) x = -1;
    uint32_t n = comb_v2_fill(&t, 1u + k, cap, kHybridV2Core, uint32_t(std::size(kHybridV2Core)), h2_idx, draft, k,
                              alt1, alt2, alt3, opt.vocab);

    // ---- suffix grafts: <= kMgHybridV2GraftSlots NEW nodes (shared prefixes reuse existing nodes for free), depth <= 15
    const uint32_t n_core = n;
    const uint32_t room   = cap - n;
    const uint32_t gcap   = n + (room < kMgHybridV2GraftSlots ? room : kMgHybridV2GraftSlots);
    for (uint32_t g = 0; g < n_grafts && n < gcap; ++g) {
        const MgSuffixGraft& sg = grafts[g];
        if (sg.ids == nullptr || sg.len == 0u || sg.match_depth < 0 || uint32_t(sg.match_depth) > k) continue;
        int32_t cur = sg.match_depth;  // chain node index == depth
        for (uint32_t j = 0; j < sg.len; ++j) {
            const int32_t id = sg.ids[j];
            if (!in_vocab(id, opt.vocab)) break;
            const int32_t existing = find_child(t, n, cur, id);
            if (existing >= 0) {
                cur = existing;
                continue;
            }
            if (n >= gcap || t.depth[cur] >= int32_t(kMgHybridV2MaxDepth)) break;
            add_node(&t, n, cur, id, -1, 1.0f);
            cur = int32_t(n);
            ++n;
        }
    }
    // Every graft echoed existing nodes (or was skipped): the exact comb31_v2 layout (same node set, comb31_v2 order).
    if (n == n_core) return mg_tree_build_comb64(anchor, draft, k, alt1, alt2, alt3, hist_pos, out, co);

    // ---- the rest of comb31_v2 into the unused tail slots (dedup'd against graft nodes)
    n = comb_v2_fill(&t, n, cap, kHybridV2Tail, uint32_t(std::size(kHybridV2Tail)), h2_idx, draft, k, alt1, alt2, alt3,
                     opt.vocab);

    uint32_t md = 0;
    for (uint32_t c = 0; c < n; ++c) md = std::max<uint32_t>(md, uint32_t(t.depth[c]));
    t.k         = md;
    t.max_depth = md;
    t.n_alt     = n - 1u - md;
    finish_tree(&t, n);
    *out = t;
    return Status::Ok();
}

namespace {

// adaptive32 candidate tiers (Wave G6b); the enum order is the tie-break after score and depth. Separate from HybridKind
// on purpose: hybrid64's tie-break order must not change.
enum AdaptiveKind : uint8_t { kAMain = 0, kAH2 = 1, kAC21 = 2, kAC211 = 3, kAC22 = 4, kAH3 = 5, kAC31 = 6, kAH4 = 7 };
constexpr uint32_t kAdaptiveKinds    = 8;
constexpr double   kAdaptiveC21      = 0.75;  // #2 -> #1:        S2 * p(i+1) * 0.75
constexpr double   kAdaptiveC211     = 0.80;  // #2 -> #1 -> #1:  S21 * p(i+2) * 0.80 (== S2 * p(i+1) * p(i+2) * 0.60)
constexpr double   kAdaptiveC22      = 0.65;  // #2 -> #2:        S2 * a2(i+1) * 0.65
constexpr double   kAdaptiveC31      = 0.70;  // #3 -> #1:        S3 * p(i+1) * 0.70
static_assert(kAdaptiveC21 > 0.0 && kAdaptiveC21 <= 1.0 && kAdaptiveC211 > 0.0 && kAdaptiveC211 <= 1.0 &&
                  kAdaptiveC22 > 0.0 && kAdaptiveC22 <= 1.0 && kAdaptiveC31 > 0.0 && kAdaptiveC31 <= 1.0,
              "adaptive32 continuation factors in (0, 1] => child score <= parent score");
// Wave G7b sharp_cont: the same tiers, continuations trusted more (DFlash-2 parallel block: after a #2 hit the next #1
// token often still hits). #2 -> #1 -> #1 = 0.90 * 0.90 = 0.81 of S2.
constexpr double kAdaptiveSharpC21  = 0.90;
constexpr double kAdaptiveSharpC211 = 0.90;
constexpr double kAdaptiveSharpC22  = 0.80;
constexpr double kAdaptiveSharpC31  = 0.85;
static_assert(kAdaptiveSharpC21 > 0.0 && kAdaptiveSharpC21 <= 1.0 && kAdaptiveSharpC211 > 0.0 &&
                  kAdaptiveSharpC211 <= 1.0 && kAdaptiveSharpC22 > 0.0 && kAdaptiveSharpC22 <= 1.0 &&
                  kAdaptiveSharpC31 > 0.0 && kAdaptiveSharpC31 <= 1.0,
              "adaptive32 sharp continuation factors in (0, 1] => child score <= parent score");

// Shared Wave G6b/G13 expected-gain model: fills per-depth surv/a2/a3/a4 arrays and returns the base spine gain
// (anchor 1.0 + sum_{i < s} surv[i] * p_main[i]).
struct AdaptiveProbModel {
    double p_main[kMgTreeMaxDraft] = {};
    double surv[kMgTreeMaxDraft]   = {};
    double a2[kMgTreeMaxDraft]     = {};
    double a3[kMgTreeMaxDraft]     = {};
    double a4[kMgTreeMaxDraft]     = {};
};

AdaptiveProbModel build_adaptive_prob_model(uint32_t k, const float* probs, const float* alt1_probs) noexcept {
    AdaptiveProbModel m{};
    double            run = 1.0;
    for (uint32_t i = 0; i < k; ++i) {
        double p = kHybridPriorMain;
        if (probs != nullptr && !std::isnan(probs[i])) p = clamp01(double(probs[i]));
        m.p_main[i] = p;
        m.surv[i]   = run;
        run *= p;
        const double miss = 1.0 - p;
        double       q2   = 0.5 * miss;
        if (alt1_probs != nullptr && !std::isnan(alt1_probs[i])) q2 = clamp01(double(alt1_probs[i]));
        const double rem = std::max(miss - q2, 0.25 * miss);
        m.a2[i]          = q2;
        m.a3[i]          = 0.5 * rem;
        m.a4[i]          = 0.25 * rem;
    }
    return m;
}

}  // namespace

uint32_t mg_select_adaptive_tree_budget(uint32_t k, const float* probs, const float* alt1_probs, uint32_t max_budget,
                                        const MgAdaptiveTreeParams& params, const MgAdaptiveBudgetCfg& cfg,
                                        float* out_e16, float* out_e32) noexcept {
    const uint32_t cap_hi = max_budget <= kMgTreeMaxNodes ? max_budget : kMgTreeMaxNodes;
    if (cap_hi <= kMgAdaptiveFastBudget) {
        if (out_e16 != nullptr) *out_e16 = 1.0f;
        if (out_e32 != nullptr) *out_e32 = 1.0f;
        return cap_hi;
    }
    const uint32_t kc = k <= kMgTreeMaxDraft ? k : kMgTreeMaxDraft;
    if (kc == 0u) {
        if (out_e16 != nullptr) *out_e16 = 1.0f;
        if (out_e32 != nullptr) *out_e32 = 1.0f;
        return kMgAdaptiveFastBudget;
    }
    const uint32_t min_sp = params.min_spine < 1u
                                ? 1u
                                : (params.min_spine > kMgTreeMaxDraft ? kMgTreeMaxDraft : params.min_spine);
    const uint32_t s      = kc < min_sp ? kc : min_sp;
    const double   m21    = params.sharp_cont ? kAdaptiveSharpC21 : kAdaptiveC21;
    const double   m211   = params.sharp_cont ? kAdaptiveSharpC211 : kAdaptiveC211;
    const double   m22    = params.sharp_cont ? kAdaptiveSharpC22 : kAdaptiveC22;
    const double   m31    = params.sharp_cont ? kAdaptiveSharpC31 : kAdaptiveC31;

    const AdaptiveProbModel m = build_adaptive_prob_model(kc, probs, alt1_probs);
    double                  e_spine = 1.0;  // bonus token always emitted at depth 0
    for (uint32_t i = 0; i < s; ++i) e_spine += m.surv[i] * m.p_main[i];

    // Generate the exact same ranked candidate scores as mg_tree_build_adaptive32 (all valid token slots assumed).
    HybridCand cand[kAdaptiveKinds * kMgTreeMaxDraft];
    uint32_t   nc   = 0;
    auto       push = [&](double score, uint32_t depth, AdaptiveKind kind, uint32_t i) {
        if (!(score > 0.0)) return;
        cand[nc++] = HybridCand{score, depth, uint8_t(kind), uint8_t(i), int32_t(i)};
    };
    for (uint32_t i = 0; i < kc; ++i) {
        if (i >= s) push(params.exact_chain_gain ? m.surv[i] * m.p_main[i] : m.surv[i], i + 1u, kAMain, i);
        const double s2 = m.surv[i] * m.a2[i];
        push(s2, i + 1u, kAH2, i);
        if (i + 1u < kc) {
            const double s21 = s2 * (m.p_main[i + 1u] * m21);
            push(s21, i + 2u, kAC21, i);
            if (i + 2u < kc) push(s21 * (m.p_main[i + 2u] * m211), i + 3u, kAC211, i);
            push(s2 * (m.a2[i + 1u] * m22), i + 2u, kAC22, i);
        }
        const double s3 = m.surv[i] * m.a3[i];
        push(s3, i + 1u, kAH3, i);
        if (i + 1u < kc) push(s3 * (m.p_main[i + 1u] * m31), i + 2u, kAC31, i);
        push(m.surv[i] * m.a4[i], i + 1u, kAH4, i);
    }
    std::sort(cand, cand + nc, hybrid_before);

    // Monotonic prefix sums: E_cap_hi >= E_16 is guaranteed because cap_hi > 16 and every score > 0.
    const uint32_t fixed = 1u + s;
    const uint32_t n16   = kMgAdaptiveFastBudget > fixed ? (kMgAdaptiveFastBudget - fixed) : 0u;
    const uint32_t nhi   = cap_hi > fixed ? (cap_hi - fixed) : 0u;
    double         e16   = e_spine;
    double         ehi   = e_spine;
    for (uint32_t c = 0; c < nc; ++c) {
        if (c < n16) e16 += cand[c].score;
        if (c < nhi) ehi += cand[c].score;
        else break;
    }
    if (out_e16 != nullptr) *out_e16 = float(e16);
    if (out_e32 != nullptr) *out_e32 = float(ehi);

    const float t16 = (std::isfinite(cfg.t16_ms) && cfg.t16_ms > 0.0f) ? cfg.t16_ms : 49.0f;
    const float t32 = (std::isfinite(cfg.t32_ms) && cfg.t32_ms > 0.0f) ? cfg.t32_ms : 54.0f;
    return (e16 / double(t16)) >= (ehi / double(t32)) ? kMgAdaptiveFastBudget : cap_hi;
}

Status mg_tree_build_adaptive32(int32_t anchor, const int32_t* draft, uint32_t k, const float* probs, const int32_t* alt1,
                                const float* alt1_probs, const int32_t* alt2, const int32_t* alt3,
                                const MgSuffixGraft* grafts, uint32_t n_grafts, int32_t hist_pos, MgSpecTree* out,
                                const MgTreeBuildOptions& opt, uint32_t* out_graft_nodes,
                                float* out_expected_gain) {
    const MgAdaptiveTreeParams& P = opt.adaptive;
    if (out == nullptr) return bad("out == nullptr");
    if (P.min_spine < 1u || P.min_spine > kMgTreeMaxDraft) return bad("adaptive.min_spine outside [1, 15]");
    if (P.graft_cap > kMgAdaptiveMaxGraftCap) return bad("adaptive.graft_cap > 16");
    if (k > kMgTreeMaxDraft) return bad("k > 15");
    if (k > 0u && draft == nullptr) return bad("draft == nullptr with k > 0");
    if (opt.vocab == 0u) return bad("vocab == 0");
    if (!in_vocab(anchor, opt.vocab)) return bad("anchor id outside [0, vocab)");
    for (uint32_t i = 0; i < k; ++i)
        if (!in_vocab(draft[i], opt.vocab)) return bad("draft id outside [0, vocab)");
    if (n_grafts > kMgMaxSuffixGrafts) return bad("n_grafts > 4");
    if (n_grafts > 0u && grafts == nullptr) return bad("grafts == nullptr with n_grafts > 0");
    if (hist_pos < 0) return bad("hist_pos < 0");
    if (int64_t(hist_pos) + int64_t(n_grafts > 0u ? kMgAdaptiveMaxDepth : k) > int64_t(INT32_MAX))
        return bad("hist_pos + depth overflows int32");
    if (opt.max_nodes < 1u + k || opt.max_nodes > kMgTreeMaxNodes) return bad("max_nodes outside [1 + k, 64]");

    const uint32_t cap  = opt.max_nodes;
    const uint32_t s    = k < P.min_spine ? k : P.min_spine;
    const double   m21  = P.sharp_cont ? kAdaptiveSharpC21 : kAdaptiveC21;  // continuation factors (sharp_cont knob)
    const double   m211 = P.sharp_cont ? kAdaptiveSharpC211 : kAdaptiveC211;
    const double   m22  = P.sharp_cont ? kAdaptiveSharpC22 : kAdaptiveC22;
    const double   m31  = P.sharp_cont ? kAdaptiveSharpC31 : kAdaptiveC31;

    // ---- per-depth probability model (shared with mg_select_adaptive_tree_budget)
    const AdaptiveProbModel pm = build_adaptive_prob_model(k, probs, alt1_probs);
    const auto& p_main         = pm.p_main;
    const auto& surv           = pm.surv;
    const auto& a2             = pm.a2;
    const auto& a3             = pm.a3;
    const auto& a4             = pm.a4;

    // ---- ranked candidates. A child's score is its parent's (computed) score times a factor in [0, 1] — float
    // rounding is monotone, so child <= parent exactly — and it is one level deeper => the order places every parent
    // first (the placement loop still skips a child whose parent never landed).
    HybridCand cand[kAdaptiveKinds * kMgTreeMaxDraft];
    uint32_t   nc   = 0;
    auto       push = [&](double score, uint32_t depth, AdaptiveKind kind, uint32_t i, int32_t id) {
        if (!(score > 0.0)) return;
        cand[nc++] = HybridCand{score, depth, uint8_t(kind), uint8_t(i), id};
    };
    const auto hedge_ok = [&](const int32_t* a, uint32_t i) {
        return a != nullptr && in_vocab(a[i], opt.vocab) && a[i] != draft[i];
    };
    for (uint32_t i = 0; i < k; ++i) {
        // exact_chain_gain: surv[i] * p_main[i] is computed exactly like the `run` that became surv[i + 1] (bitwise
        // equal; NOT read from surv[i + 1], which does not exist for i = 14), so every hedge below this node
        // (surv[i + 1] * a) still scores <= it. Without the knob: surv[i] (G6b).
        if (i >= s) push(P.exact_chain_gain ? surv[i] * p_main[i] : surv[i], i + 1u, kAMain, i, draft[i]);
        if (hedge_ok(alt1, i)) {
            const double s2 = surv[i] * a2[i];
            push(s2, i + 1u, kAH2, i, alt1[i]);
            if (i + 1u < k) {
                const double s21 = s2 * (p_main[i + 1u] * m21);
                push(s21, i + 2u, kAC21, i, draft[i + 1u]);
                if (i + 2u < k) push(s21 * (p_main[i + 2u] * m211), i + 3u, kAC211, i, draft[i + 2u]);
                if (hedge_ok(alt1, i + 1u)) push(s2 * (a2[i + 1u] * m22), i + 2u, kAC22, i, alt1[i + 1u]);
            }
        }
        if (hedge_ok(alt2, i)) {
            const double s3 = surv[i] * a3[i];
            push(s3, i + 1u, kAH3, i, alt2[i]);
            if (i + 1u < k) push(s3 * (p_main[i + 1u] * m31), i + 2u, kAC31, i, draft[i + 1u]);
        }
        if (hedge_ok(alt3, i)) push(surv[i] * a4[i], i + 1u, kAH4, i, alt3[i]);
    }
    std::sort(cand, cand + nc, hybrid_before);

    // ---- assembly. graft_phase: core #2 hedges (i < s) + grafts before the queue; returns the graft node count.
    MgSpecTree t{};
    // Node index tables (-1 = none; reset by assemble): chain[d] = the #1 token node at depth d (chain[0] = anchor),
    // h2[i] / c21[i] / h3[i] = the #2 hedge / #2 -> #1 / #3 hedge node of chain index i.
    int32_t    chain[kMgTreeMaxDraft + 1u] = {};
    int32_t    h2[kMgTreeMaxDraft]         = {};
    int32_t    c21[kMgTreeMaxDraft]        = {};
    int32_t    h3[kMgTreeMaxDraft]         = {};
    uint32_t   n = 0;
    // Places candidate x (parent from the index tables); an existing same-token child of the parent is adopted.
    auto place = [&](const HybridCand& x, uint32_t limit) {
        int32_t parent = -1;
        switch (x.kind) {
            case kAC21:
            case kAC22: parent = h2[x.i]; break;
            case kAC211: parent = c21[x.i]; break;
            case kAC31: parent = h3[x.i]; break;
            default: parent = chain[x.i]; break;  // deep chain / #2 / #3 / #4 hedges hang below chain(i)
        }
        if (parent < 0) return;  // its parent was dropped (budget) / never placed
        int32_t node = find_child(t, n, parent, x.id);
        if (node < 0) {
            if (n >= limit) return;
            const bool hedge = x.kind == kAH2 || x.kind == kAH3 || x.kind == kAH4;
            add_node(&t, n, parent, x.id, hedge ? int32_t(x.i) : -1, float(x.score));
            node = int32_t(n++);
        }
        if (x.kind == kAMain) chain[x.i + 1u] = node;
        if (x.kind == kAH2) h2[x.i] = node;
        if (x.kind == kAC21) c21[x.i] = node;
        if (x.kind == kAH3) h3[x.i] = node;
    };
    auto assemble = [&](bool graft_phase) -> uint32_t {
        t          = MgSpecTree{};
        t.hist_pos = hist_pos;
        for (int32_t& x : chain) x = -1;
        for (uint32_t i = 0; i < kMgTreeMaxDraft; ++i) h2[i] = c21[i] = h3[i] = -1;
        add_node(&t, 0u, -1, anchor, -1, 1.0f);
        chain[0] = 0;
        for (uint32_t i = 0; i < s; ++i) {
            add_node(&t, i + 1u, int32_t(i), draft[i], -1, 1.0f);
            chain[i + 1u] = int32_t(i + 1u);
        }
        n                 = 1u + s;
        uint32_t n_graft = 0;
        if (graft_phase) {
            for (uint32_t c = 0; c < nc; ++c)
                if (cand[c].kind == kAH2 && uint32_t(cand[c].i) < s) place(cand[c], cap);
            const uint32_t room = cap - n;
            const uint32_t gcap = n + (room < P.graft_cap ? room : P.graft_cap);
            for (uint32_t g = 0; g < n_grafts && n < gcap; ++g) {
                const MgSuffixGraft& sg = grafts[g];
                if (sg.ids == nullptr || sg.len == 0u || sg.match_depth < 0 || uint32_t(sg.match_depth) > k) continue;
                int32_t cur = chain[sg.match_depth];
                if (cur < 0) continue;  // deeper than the spine: not placed yet
                for (uint32_t j = 0; j < sg.len; ++j) {
                    const int32_t id = sg.ids[j];
                    if (!in_vocab(id, opt.vocab)) break;
                    const int32_t existing = find_child(t, n, cur, id);
                    if (existing >= 0) {
                        cur = existing;
                        continue;
                    }
                    if (n >= gcap || t.depth[cur] >= int32_t(kMgAdaptiveMaxDepth)) break;
                    add_node(&t, n, cur, id, -1, 1.0f);
                    cur = int32_t(n++);
                    ++n_graft;
                }
            }
        }
        for (uint32_t c = 0; c < nc && n < cap; ++c) place(cand[c], cap);
        return n_graft;
    };
    // graft_cap == 0 would land no graft node anyway (=> the no-graft tree): skip the graft pass outright.
    const bool want_grafts = n_grafts > 0u && P.graft_cap > 0u && cap >= kMgAdaptiveGraftMinNodes;
    const uint32_t n_graft = assemble(want_grafts);  // assemble(false) == 0
    if (want_grafts && n_graft == 0u) assemble(false);  // no graft node landed => the no-graft tree

    uint32_t md = 0;
    for (uint32_t c = 0; c < n; ++c) md = std::max<uint32_t>(md, uint32_t(t.depth[c]));
    t.k         = md;
    t.max_depth = md;
    t.n_alt     = n - 1u - md;
    finish_tree(&t, n);
    *out = t;
    if (out_graft_nodes != nullptr) *out_graft_nodes = n_graft;
    if (out_expected_gain != nullptr) {
        double eg = 1.0;
        for (uint32_t i = 0; i < s; ++i) eg += surv[i] * p_main[i];
        for (uint32_t c = 1u + s; c < n; ++c) eg += double(t.prob[c]);
        *out_expected_gain = float(eg);
    }
    return Status::Ok();
}

Status mg_tree_build_from_proposal(int32_t anchor, const MgDFlashProposal& p, const int32_t* alt_ids,
                                   const float* alt_probs, int32_t hist_pos, MgSpecTree* out,
                                   const MgTreeBuildOptions& opt) {
    if (p.k > kMgTreeMaxDraft) return bad("proposal k > 15");
    return mg_tree_build(anchor, p.ids, p.k, alt_ids, alt_probs, hist_pos, out, opt);
}

uint32_t mg_tree_accept_greedy(const MgSpecTree& tree, const int32_t* tgt, uint32_t remaining, MgTreeAccept* out,
                               const int32_t* stop_ids, uint32_t n_stop) noexcept {
    if (out == nullptr) return 0u;
    *out = MgTreeAccept{};
    if (tgt == nullptr || remaining == 0u || tree.n_nodes == 0u || tree.n_nodes > kMgTreeMaxNodes) return 0u;
    // Depth cap: max(k, max_depth) — all builders keep k == max_depth; hand-made trees may set only k (do NOT drop k).
    // Capped at kMgTreeMaxChain = 63 (chain64 / hybrid64 depths reach 63 => n_emit up to 64 = kMgTreeMaxEmit).
    const uint32_t kd       = tree.k > tree.max_depth ? tree.k : tree.max_depth;
    const uint32_t k        = kd < kMgTreeMaxChain ? kd : kMgTreeMaxChain;
    const uint32_t max_emit = remaining < k + 1u ? remaining : k + 1u;
    uint32_t       cur      = 0u;
    uint32_t       n        = 1u;
    out->path_nodes[0]      = 0;
    out->out_ids[0]         = tgt[0];
    while (n < max_emit && !is_stop(out->out_ids[n - 1u], stop_ids, n_stop)) {
        int32_t next = -1;
        for (uint32_t c = 1u; c < tree.n_nodes; ++c) {  // lowest index first => main-chain child before its alternate
            if (tree.parent[c] == int32_t(cur) && tree.ids[c] == tgt[cur]) {
                next = int32_t(c);
                break;
            }
        }
        if (next < 0) break;
        cur                = uint32_t(next);
        out->path_nodes[n] = next;
        out->out_ids[n]    = tgt[cur];
        ++n;
    }
    out->n_emit  = n;
    out->stopped = is_stop(out->out_ids[n - 1u], stop_ids, n_stop);
    return n;
}

void mg_tree_meta_set_commit(MgTreeMetaDev* meta, const MgTreeAccept& acc) noexcept {
    if (meta == nullptr) return;
    const uint32_t n = acc.n_emit < kMgTreeMaxEmit ? acc.n_emit : kMgTreeMaxEmit;
    meta->n_commit   = int32_t(n);
    for (uint32_t j = 0; j < kMgTreeMaxNodes; ++j) meta->commit_nodes[j] = j < n ? acc.path_nodes[j] : -1;
}

} // namespace stator::muse_glimmer
