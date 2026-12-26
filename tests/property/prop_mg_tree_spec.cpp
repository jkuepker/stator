// tests/property/prop_mg_tree_spec.cpp — deterministic-seed randomized properties of the Muse-Glimmer-1.5 multi-branch
// DFlash-2 tree speculation (src/models/muse_glimmer/mg_tree_spec.hpp, kernels/mg_tree_attn_exact.hpp). Pure host C++20
// (no CUDA headers): the GPU properties drive the public launchers through CudaDevice / CudaStream managed buffers.
//
// CPU properties (always run, `--trials` / STATOR_PROP_TRIALS, default 300):
//   T1 builder invariants: node count == 1 + k + kept alternates (kept set == an independent top-probability model),
//      parent < node, depth / pos / ancestor_mask recurrences, popcount(mask) == depth + 1, main chain ids, alternates
//      distinct from the draft at the same depth, meta image mirrors the tree (unused -1 / 0, n_commit 0), every
//      root-to-r path recovered by mg_tree_ancestor_at; invalid arguments rejected with *out untouched
//   T2 key-range model: mg_tree_key_range == the 1-row mg_swa_attn_exact / mg_full_attn_exact range at
//      pos0 = node_pos[r] (independent formula), empty for padding / malformed rows, ancestors == parent walk
//   T3 T = 0 greedy equivalence: a tree-speculative decode loop (random k 0..15, partially-correct main chains, correct /
//      wrong / duplicate / missing / out-of-vocab alternates, stop tokens arriving through draft and alternate nodes,
//      max_tokens truncation) emits EXACTLY the plain autoregressive greedy sequence of a prefix-hash oracle
//   T4 acceptance invariants on random general trees: n_emit in [1, min(k + 1, remaining)], path depth / parent chain,
//      out_ids[i] == tgt[path[i]] == ids[path[i + 1]], maximality (no matching child unless stopped / truncated)
//   T5 rollback flag STATOR_NO_MG_TREE_VERIFY ("" / "0" keep, anything else disables)
//   T6 mg_tree_build_general (Wave D2): random valid branching trees (depth <= 15, unique siblings) => node / depth /
//      pos / mask recurrences, k == max_depth == true max depth, n_alt == n - 1 - max_depth, meta image, ancestor walk,
//      pure chains == mg_tree_build image; invalid inputs (non-topological / self / forward parents, duplicate
//      siblings, out-of-vocab ids, depth 16, hist_pos + depth overflow, max_nodes / n_nodes bounds, null pointers,
//      ids[0] != anchor, parents[0] != -1) rejected with *out untouched
//   T7 T = 0 greedy equivalence on general depth-2 / 3 / 4 / 15 branching trees built by mg_tree_build_general (branches
//      partially following the prefix-hash oracle): emits EXACTLY the plain AR greedy sequence; every accepted path
//      satisfies path_nodes[j] >= j (in-place compact_tree_taps) and n_emit <= max_depth + 1
//   T8 smart-tree flags (Wave E-C, default OFF): enabled iff STATOR_MG_SMART_TREE is set (not "" / "0") AND the kill
//      switch STATOR_NO_MG_SMART_TREE is not set (not "" / "0")
//   T9 smart-tree node budget STATOR_MG_TREE_NODES (mg_tree_nodes_from_env): unset / "" / non-numeric / trailing
//      garbage => 32 (kMgTreeDefaultNodes), numeric values clamped to [1, 64] (0 / negative / underflow => 1, 65+ / overflow => 64)
//   T10 mg_tree_build_comb64 (Wave E-C): random #1 chains + #2 / #3 / #4 tiers (valid / == draft / duplicate of an
//      earlier tier / negative / out of vocab / null tier) at budgets R = 64 / 60 / 45 / 31 / 16 / random => node
//      count == an independent tier model, exact tier order and parents, 0 <= parent[i] < i, unique siblings,
//      depth / pos / mask recurrences, k == max_depth, n_alt == n - 1 - k, meta image, ancestor walk; full k = 15
//      comb == 64 nodes; invalid inputs rejected with *out untouched
//   T11 T = 0 greedy equivalence on comb64 trees whose #2 hedges / depth-2 continuations / #3 / #4 hedges partially
//      follow the prefix-hash oracle: emits EXACTLY the plain AR greedy sequence, path_nodes[j] >= j
//   T12 .. T15 chain64 / hybrid64 builders, greedy equivalence, hybrid flags
//   T16 comb64 v2 slot layout (Wave G3b, opt.comb31_v2 forced on): exact R = 31 layout (#2 i0..7, continuations i0..3,
//      #3 i0..2), budgets 17 .. 63, random k 0..15 / R 17..64 / invalid / duplicate / null tiers == an independent
//      priority model (P1 .. P8), every comb invariant, v1 bit for bit when forced off or R outside [17, 63], the tree at
//      R is a prefix of the tree at 63, T = 0 greedy equivalence on v2 trees (T16b)
//   T17 comb64 v2 flags: default OFF, opt-in STATOR_MG_COMB31_V2, kill switch STATOR_NO_MG_COMB31_V2 wins, latched once
//   T18 hybrid_v2 (Wave G5b, mg_tree_build_hybrid_v2): deterministic R 16 .. 64 sweep (== an independent model, echo-only
//      / no grafts == comb31_v2 bit for bit, min(R - 25, 6) graft nodes, exact R = 31 / 34 layouts); random R 1 .. 65,
//      k 0 .. 15, duplicate / out-of-vocab / null tiers, 0 .. 5 grafts (null records / ids, out-of-range match depths,
//      out-of-vocab ids, chain / hedge echoes), hist_pos at the int32 edge => InvalidArgument with *out untouched exactly
//      on the contract's conditions, else == the model, topological / unique siblings / masks / meta / depth <= 15,
//      <= 6 non-comb nodes, comb64 v2 bit for bit without grafts or outside [17, 63], the core intact (and the first
//      graft node right after it) whenever a graft landed, deterministic; T18b T = 0 greedy equivalence with
//      oracle-following grafts
//   T19 hybrid_v2 flags: default OFF, opt-in STATOR_MG_HYBRID_TREE_V2, kill switch STATOR_NO_MG_HYBRID_TREE_V2 wins,
//      independent of STATOR_MG_HYBRID_TREE
//   T20 adaptive32 (Wave G6b, mg_tree_build_adaptive32): random R 1 .. 65, k 0 .. 15, chain / #2 probabilities (0, 1,
//      NaN, out of [0, 1], nullptr; uncertain / confident / mixed regimes), duplicate / out-of-vocab / null tiers,
//      0 .. 5 grafts, hist_pos at the int32 edge => InvalidArgument with *out untouched exactly on the contract's
//      conditions, else == an independent best-first model (parent / id / alt_of / prob: the sorted queue never meets a
//      child before its parent), topological / unique siblings / masks / meta / padding, depth <= 15, spine at nodes
//      1 .. min(k, 4), <= 6 non-candidate (graft) nodes, no graft node => the no-graft tree bit for bit with
//      non-increasing prob, the R tree a node-for-node prefix of the R + 1 tree, deterministic; T20b T = 0 greedy
//      equivalence (tree.k may be < k). Wave G7b: half of the T20 / T20b trials draw random knobs (min_spine 1 .. 15,
//      graft_cap 0 .. 16, exact_chain_gain, sharp_cont; T20 also out-of-range => InvalidArgument), parent.score >=
//      child.score on every no-graft edge, out_graft_nodes == the model's graft count, graft_cap 0 => no-graft tree
//   T21 adaptive32 flags: default OFF, opt-in STATOR_MG_ADAPTIVE_TREE32, kill switch STATOR_NO_MG_ADAPTIVE_TREE32 wins,
//      independent of STATOR_MG_HYBRID_TREE_V2
//   T22 adaptive32 knob grid (Wave G7b): exact x sharp x min_spine 1 .. 15 x graft_cap 0 .. 16 on 12 fixed T20 seeds,
//      every T20 check per combo; out-of-range knobs rejected with *out untouched
//   T23 adaptive32 knob parsing: mg_adaptive_parse_knob (random integers clamped, garbage => default) and
//      mg_adaptive_tree_params_from_env (STATOR_MG_ADAP_MIN_SPINE / GRAFT_CAP / EXACT_CHAIN / SHARP_CONT)
// GPU properties (skipped with exit 77 when no CUDA device and every CPU property passed; min(trials, 24) each):
//   G1 mg_swa_attn_tree_exact (random builder / comb64 / general trees up to 64 rows, padding rows, ring wrap at
//      hist ~2048 / ~4096, window 2048 / small windows with ring_cap > window / window 0, split on / off, G 1..16) == BITWISE the
//      sequential 1-row mg_swa_attn_exact + 1-row mg_swa_kv_write_exact along every root-to-leaf path; ring untouched
//      by attention; padding rows +0.0; mg_tree_kv_commit_swa_exact == host ring model of the accepted path
//   G2 mg_full_attn_tree_exact (shuffled block table, page_tokens 1 / 3 / 16 / 64 / 256 so paths cross page boundaries,
//      unmapped pages, extra -1 table entries) == BITWISE sequential 1-row mg_paged_kv_write_exact + mg_full_attn_exact
//      along every path; pool untouched by attention; mg_tree_kv_commit_paged_exact == host pool model
//
// Seed: --seed N / --seed=N / STATOR_PROP_SEED; trials: --trials N / STATOR_PROP_TRIALS (prop_runner.hpp).
// Exit code: 0 = pass, 1 = failure, 77 = no usable CUDA device (CPU properties passed).

#include "models/muse_glimmer/kernels/mg_kernels.hpp"
#include "models/muse_glimmer/kernels/mg_tree_attn_exact.hpp"
#include "models/muse_glimmer/mg_tree_spec.hpp"

#include "stator/cuda_ctx.hpp"
#include "stator/types.hpp"

#include "prop_runner.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace stator;
namespace mg   = stator::muse_glimmer;
namespace mgk  = stator::muse_glimmer::kernels;
namespace prop = stator::prop;

using mg::kMgTreeMaxDraft;
using mg::kMgTreeMaxEmit;
using mg::kMgTreeMaxNodes;
using mg::MgSpecTree;
using mg::MgTreeAccept;
using mg::MgTreeMetaDev;

int g_failures = 0;

void tally(bool ok) {
    if (!ok) ++g_failures;
}

std::string fmt_u(const char* name, uint64_t v) { return std::string(name) + "=" + std::to_string(v) + " "; }

uint32_t popcount64(uint64_t v) {
    uint32_t c = 0;
    for (; v != 0ull; v &= v - 1ull) ++c;
    return c;
}

// ---------------------------------------------------------------------------------------------------------------------
// Tree generators
// ---------------------------------------------------------------------------------------------------------------------
// Fills the device image of an arbitrary host tree (parent / ids / n_nodes / hist_pos set, n_nodes <= 64).
void finish_general_tree(MgSpecTree* t) {
    uint32_t max_depth = 0;
    for (uint32_t c = 0; c < t->n_nodes; ++c) {
        const int32_t p     = t->parent[c];
        t->depth[c]         = p < 0 ? 0 : t->depth[p] + 1;
        t->pos[c]           = t->hist_pos + t->depth[c];
        t->ancestor_mask[c] = (p < 0 ? 0ull : t->ancestor_mask[p]) | (1ull << c);
        t->alt_of[c]        = -1;
        max_depth           = std::max<uint32_t>(max_depth, uint32_t(t->depth[c]));
    }
    t->k         = std::min<uint32_t>(max_depth, kMgTreeMaxDraft);
    t->max_depth = t->k;
    t->n_alt     = 0;
    for (uint32_t c = t->n_nodes; c < kMgTreeMaxNodes; ++c) {
        t->ids[c]           = -1;
        t->parent[c]        = -1;
        t->depth[c]         = -1;
        t->pos[c]           = -1;
        t->ancestor_mask[c] = 0ull;
    }
    MgTreeMetaDev& m = t->meta;
    m                = MgTreeMetaDev{};
    m.hist_len       = t->hist_pos;
    m.n_nodes        = int32_t(t->n_nodes);
    m.n_commit       = 0;
    for (uint32_t c = 0; c < kMgTreeMaxNodes; ++c) {
        m.node_pos[c]      = t->pos[c];
        m.ancestor_mask[c] = t->ancestor_mask[c];
        m.commit_nodes[c]  = -1;
        m.ids[c]           = t->ids[c];
    }
}

// Random rooted tree: node c > 0 hangs below a random earlier node, depth <= max_depth (<= 63: one u64 mask bit per
// node). t.k = min(max depth, 15) bounds the greedy walk.
MgSpecTree general_tree(prop::Rng& r, int32_t hist, uint32_t n_max, int32_t vocab,
                        int32_t max_depth = int32_t(kMgTreeMaxDraft)) {
    MgSpecTree t{};
    t.hist_pos  = hist;
    t.n_nodes   = uint32_t(r.range(1, n_max));
    t.parent[0] = -1;
    t.depth[0]  = 0;
    t.ids[0]    = int32_t(r.below(uint64_t(vocab)));
    for (uint32_t c = 1; c < t.n_nodes; ++c) {
        int32_t p = int32_t(r.below(c));
        if (r.chance(1, 2)) p = int32_t(c - 1u);  // favour deep chains
        while (t.depth[p] >= max_depth) p = t.parent[p];
        t.parent[c] = p;
        t.depth[c]  = t.depth[p] + 1;
        t.ids[c]    = int32_t(r.below(uint64_t(vocab)));
    }
    finish_general_tree(&t);
    return t;
}

// Builder tree with random k / alternates (vocab 1000, every alternate shape incl. invalid ones).
MgSpecTree builder_tree(prop::Rng& r, int32_t hist, uint32_t max_nodes) {
    const uint32_t k_cap = std::min<uint32_t>(kMgTreeMaxDraft, max_nodes - 1u);
    const uint32_t k     = uint32_t(r.range(0, k_cap));
    int32_t        draft[kMgTreeMaxDraft] = {};
    int32_t        alt[kMgTreeMaxDraft]   = {};
    float          pr[kMgTreeMaxDraft]    = {};
    for (uint32_t i = 0; i < k; ++i) {
        draft[i] = int32_t(r.below(1000));
        switch (r.below(5)) {
            case 0: alt[i] = -1; break;
            case 1: alt[i] = draft[i]; break;
            default: alt[i] = int32_t(r.below(1000)); break;
        }
        pr[i] = float(r.below(1000)) / 1000.0f;
    }
    mg::MgTreeBuildOptions opt;
    opt.vocab     = 1000;
    opt.max_nodes = max_nodes;
    MgSpecTree t{};
    const Status s = mg::mg_tree_build(int32_t(r.below(1000)), draft, k, alt, r.chance(1, 2) ? pr : nullptr, hist, &t,
                                       opt);
    if (!s.ok()) std::fprintf(stderr, "builder_tree: unexpected %s\n", s.message.c_str());
    return t;
}

// Root-to-node path (path[d] = ancestor at depth d), returns depth + 1.
uint32_t path_of(const MgSpecTree& t, uint32_t node, int32_t* path) {
    const uint32_t len = uint32_t(t.depth[node]) + 1u;
    int32_t        c   = int32_t(node);
    for (uint32_t d = len; d-- > 0;) {
        path[d] = c;
        c       = t.parent[c];
    }
    return len;
}

bool is_leaf(const MgSpecTree& t, uint32_t node) {
    for (uint32_t c = 0; c < t.n_nodes; ++c)
        if (t.parent[c] == int32_t(node)) return false;
    return true;
}

// =====================================================================================================================
// CPU properties
// =====================================================================================================================
struct BIn {
    uint64_t seed = 0;
};
std::string show_b(const BIn& in) { return fmt_u("seed", in.seed); }

// T1: builder invariants.
bool t1_builder(const BIn& in, std::string* why) {
    prop::Rng      r(in.seed);
    const uint32_t vocab = uint32_t(r.range(2, 5000));
    const uint32_t k     = uint32_t(r.range(0, kMgTreeMaxDraft));
    const int32_t  hist  = r.chance(1, 8) ? 0 : int32_t(r.below(1u << 20));
    int32_t        draft[kMgTreeMaxDraft] = {};
    int32_t        alt[kMgTreeMaxDraft]   = {};
    float          pr[kMgTreeMaxDraft]    = {};
    for (uint32_t i = 0; i < k; ++i) {
        draft[i] = int32_t(r.below(vocab));
        switch (r.below(7)) {
            case 0: alt[i] = -1; break;
            case 1: alt[i] = draft[i]; break;
            case 2: alt[i] = int32_t(vocab) + int32_t(r.below(5)); break;  // out of vocab
            case 3: alt[i] = -int32_t(r.range(2, 9)); break;
            default: alt[i] = int32_t(r.below(vocab)); break;
        }
        pr[i] = r.chance(1, 10) ? NAN : float(r.below(8)) / 8.0f;  // many exact ties
    }
    const bool  use_alt   = r.chance(7, 8);
    const bool  use_probs = r.chance(1, 2);
    mg::MgTreeBuildOptions opt;
    opt.vocab        = vocab;
    opt.max_nodes    = r.chance(1, 2) ? kMgTreeMaxNodes : uint32_t(r.range(1u + k, kMgTreeMaxNodes));
    opt.min_alt_prob = r.chance(1, 2) ? 0.0f : float(r.below(8)) / 8.0f;
    const int32_t anchor = int32_t(r.below(vocab));

    MgSpecTree t{};
    const Status s = mg::mg_tree_build(anchor, draft, k, use_alt ? alt : nullptr, use_probs ? pr : nullptr, hist, &t,
                                       opt);
    if (!s.ok()) return *why = "build failed: " + s.message, false;

    // Independent model of the kept alternates: valid candidates, then the top (budget) by probability, ties lowest i.
    std::vector<uint32_t> cand;
    for (uint32_t i = 0; i < k && use_alt; ++i) {
        if (alt[i] < 0 || uint32_t(alt[i]) >= vocab || alt[i] == draft[i]) continue;
        if (use_probs && !(pr[i] >= opt.min_alt_prob)) continue;
        cand.push_back(i);
    }
    const uint32_t budget = opt.max_nodes - 1u - k;
    if (cand.size() > budget) {
        std::stable_sort(cand.begin(), cand.end(), [&](uint32_t a, uint32_t b) {
            const float pa = use_probs ? pr[a] : 1.0f;
            const float pb = use_probs ? pr[b] : 1.0f;
            return pa > pb;
        });
        cand.resize(budget);
        std::sort(cand.begin(), cand.end());
    }
    if (t.n_nodes != 1u + k + uint32_t(cand.size()) || t.k != k || t.n_alt != uint32_t(cand.size()))
        return *why = "node count " + std::to_string(t.n_nodes) + " != 1 + k + kept " + std::to_string(cand.size()),
               false;
    if (t.n_nodes > kMgTreeMaxNodes || t.n_nodes > opt.max_nodes) return *why = "R budget exceeded", false;
    for (uint32_t c = 0; c < t.n_nodes; ++c) {
        const int32_t p = t.parent[c];
        if (c == 0u) {
            if (p != -1 || t.depth[0] != 0 || t.pos[0] != hist || t.ancestor_mask[0] != 1u || t.ids[0] != anchor)
                return *why = "anchor node", false;
            continue;
        }
        if (p < 0 || uint32_t(p) >= c) return *why = "parent must precede node " + std::to_string(c), false;
        if (t.depth[c] != t.depth[p] + 1 || t.pos[c] != hist + t.depth[c])
            return *why = "depth / pos recurrence at node " + std::to_string(c), false;
        if (t.ancestor_mask[c] != (t.ancestor_mask[p] | (1ull << c)))
            return *why = "ancestor_mask recurrence at node " + std::to_string(c), false;
        if (popcount64(t.ancestor_mask[c]) != uint32_t(t.depth[c]) + 1u) return *why = "popcount(mask) != depth + 1", false;
        if (c <= k) {
            if (p != int32_t(c - 1u) || t.ids[c] != draft[c - 1u] || t.alt_of[c] != -1) return *why = "main chain", false;
        } else {
            const uint32_t i = cand[c - 1u - k];
            if (p != int32_t(i) || t.ids[c] != alt[i] || t.alt_of[c] != int32_t(i) || t.ids[c] == draft[i])
                return *why = "alternate node " + std::to_string(c), false;
        }
    }
    const MgTreeMetaDev& m = t.meta;
    if (m.hist_len != hist || m.n_nodes != int32_t(t.n_nodes) || m.n_commit != 0) return *why = "meta header", false;
    for (uint32_t c = 0; c < kMgTreeMaxNodes; ++c) {
        const bool live = c < t.n_nodes;
        if (m.commit_nodes[c] != -1) return *why = "meta commit_nodes must be -1", false;
        if (live && (m.node_pos[c] != t.pos[c] || m.ancestor_mask[c] != t.ancestor_mask[c] || m.ids[c] != t.ids[c]))
            return *why = "meta mirrors tree", false;
        if (!live && (m.node_pos[c] != -1 || m.ancestor_mask[c] != 0u || m.ids[c] != -1))
            return *why = "meta unused entries", false;
    }
    // Every path recovered by the kernel's ancestor helper.
    for (uint32_t c = 0; c < t.n_nodes; ++c) {
        int32_t        path[kMgTreeMaxNodes] = {};
        const uint32_t len                   = path_of(t, c, path);
        for (uint32_t d = 0; d < len; ++d)
            if (mg::mg_tree_ancestor_at(m, c, int64_t(hist) + d, kMgTreeMaxNodes) != path[d])
                return *why = "mg_tree_ancestor_at != parent walk", false;
        if (mg::mg_tree_ancestor_at(m, c, int64_t(hist) + len, kMgTreeMaxNodes) != -1)
            return *why = "ancestor beyond the node", false;
    }
    // Invalid arguments: rejected, *out untouched.
    MgSpecTree   sentinel{};
    sentinel.n_nodes = 77u;
    mg::MgTreeBuildOptions o2 = opt;
    Status       e;
    switch (r.below(6)) {
        case 0: e = mg::mg_tree_build(anchor, draft, kMgTreeMaxDraft + 1u, alt, pr, hist, &sentinel, opt); break;
        case 1: e = mg::mg_tree_build(int32_t(vocab), draft, k, alt, pr, hist, &sentinel, opt); break;
        case 2: e = mg::mg_tree_build(anchor, draft, k, alt, pr, -1, &sentinel, opt); break;
        case 3:
            o2.max_nodes = k;  // < 1 + k
            e            = mg::mg_tree_build(anchor, draft, k, alt, pr, hist, &sentinel, o2);
            break;
        case 4:
            o2.max_nodes = kMgTreeMaxNodes + 1u;
            e            = mg::mg_tree_build(anchor, draft, k, alt, pr, hist, &sentinel, o2);
            break;
        default: e = mg::mg_tree_build(anchor, nullptr, kMgTreeMaxDraft, alt, pr, hist, &sentinel, opt); break;
    }
    if (e.ok() || e.code != ErrorCode::InvalidArgument || sentinel.n_nodes != 77u)
        return *why = "invalid argument accepted / out written", false;
    return true;
}

// T2: key range / ancestor model (independent 1-row formulas).
bool t2_key_range(const BIn& in, std::string* why) {
    prop::Rng     r(in.seed);
    const int32_t hist = r.chance(1, 6) ? int32_t(r.below(40)) : int32_t(r.below(1u << 21));
    MgSpecTree    t    = r.chance(1, 2) ? builder_tree(r, hist, kMgTreeMaxNodes)
                                         : general_tree(r, hist, kMgTreeMaxNodes, 50, int32_t(kMgTreeMaxNodes) - 1);
    MgTreeMetaDev m    = t.meta;
    const uint32_t rows = uint32_t(r.range(1, kMgTreeMaxNodes));
    uint32_t       window = 0, cap = 1;
    switch (r.below(3)) {
        case 0: window = mgk::kMgSlidingWindow; cap = mgk::kMgSwaRingCap; break;
        case 1: window = uint32_t(r.range(1, 64)); cap = window + uint32_t(r.below(9)); break;
        default: window = 0; cap = uint32_t(r.range(1, 4096)); break;
    }
    const uint64_t pool_cap = r.below(4) == 0u ? uint64_t(r.below(uint64_t(hist) + 40u)) : uint64_t(hist) + 64u;
    // Optional corruption: a malformed row must be empty (never out of range).
    int32_t bad_row = -1;
    if (r.chance(1, 4) && t.n_nodes > 0u) {
        bad_row = int32_t(r.below(t.n_nodes));
        if (r.chance(1, 2)) m.node_pos[bad_row] = hist - 1 - int32_t(r.below(3));
        else m.node_pos[bad_row] = hist + int32_t(kMgTreeMaxNodes) + int32_t(r.below(3));
    }
    const uint32_t live = std::min(rows, t.n_nodes);
    for (uint32_t row = 0; row < kMgTreeMaxNodes + 2u; ++row) {
        for (int paged = 0; paged < 2; ++paged) {
            const mg::MgTreeKeyRange kr = mg::mg_tree_key_range(m, row, rows, paged != 0, cap, window, pool_cap);
            int64_t                  lo = 0, hi = 0;
            const bool valid = row < live && int32_t(row) != bad_row && hist >= 0;
            if (valid) {
                const int64_t pos = m.node_pos[row];
                hi                = pos + 1;
                if (paged != 0) {
                    hi = std::min<int64_t>(hi, int64_t(pool_cap));
                } else {
                    // == mg_exact.cu attn_range of a 1-row call (d_meta == nullptr, pos0 = hist' = pos, rows 1).
                    const int64_t kv_len = pos + 1, hs = pos;
                    int64_t       h      = std::min<int64_t>(kv_len, hs + 1);
                    int64_t       l      = 0;
                    if (window != 0u && h > int64_t(window)) l = h - int64_t(window);
                    if (hs - int64_t(cap) > l) l = hs - int64_t(cap);
                    lo = l;
                    hi = h;
                }
                if (hi <= lo) lo = hi = 0;
            }
            if (kr.lo != lo || kr.hi != hi)
                return *why = "row " + std::to_string(row) + (paged != 0 ? " paged" : " swa") + " range [" +
                              std::to_string(kr.lo) + ", " + std::to_string(kr.hi) + ") != model [" +
                              std::to_string(lo) + ", " + std::to_string(hi) + ")",
                       false;
            if (valid && kr.hi > kr.lo) {  // every key >= hist resolves to the path ancestor at that depth
                int32_t        path[kMgTreeMaxNodes] = {};
                const uint32_t len                   = path_of(t, row, path);
                for (int64_t p = std::max<int64_t>(kr.lo, hist); p < kr.hi; ++p) {
                    const uint32_t d = uint32_t(p - hist);
                    // A corrupted ancestor no longer sits at its depth => that key is masked (-1).
                    const int32_t want = (d < len && path[d] < int32_t(live) && path[d] != bad_row) ? path[d] : -1;
                    if (mg::mg_tree_ancestor_at(m, row, p, rows) != want)
                        return *why = "ancestor at depth " + std::to_string(d) + " of row " + std::to_string(row),
                               false;
                }
            }
        }
    }
    return true;
}

// ---- T3: greedy equivalence against a prefix-hash oracle
struct Oracle {
    uint64_t salt     = 0;
    int32_t  vocab    = 16;
    uint32_t stop_den = 0;  // 0 => never a stop token, else ~1 / stop_den per position
    int32_t  stops[2] = {0, 1};

    uint64_t step(uint64_t h, int32_t tok) const {
        prop::SplitMix64 sm(h ^ (uint64_t(uint32_t(tok)) * 0x9E3779B97F4A7C15ULL) ^ salt);
        return sm.next();
    }
    int32_t next(uint64_t h) const {
        if (stop_den != 0u && (h >> 40) % stop_den == 0u) return stops[(h >> 8) & 1u];
        int32_t t = int32_t(h % uint64_t(vocab));
        if (t == stops[0] || t == stops[1]) t = (t + 2) % vocab;  // stop ids only through the stop rule
        return t;
    }
};

struct GreedyIn {
    uint64_t seed = 0;
};

bool t3_greedy(const GreedyIn& in, std::string* why) {
    prop::Rng r(in.seed);
    Oracle    o;
    o.salt     = r.next_u64();
    o.vocab    = int32_t(r.range(4, 64));
    o.stop_den = r.chance(1, 3) ? 0u : uint32_t(r.range(3, 60));
    o.stops[0] = int32_t(r.below(uint64_t(o.vocab)));
    o.stops[1] = r.chance(1, 2) ? o.stops[0] : int32_t(r.below(uint64_t(o.vocab)));
    const uint32_t max_tokens = uint32_t(r.range(1, 200));
    const uint32_t prompt_len = uint32_t(r.range(1, 20));

    uint64_t h0 = 0x1234u;
    for (uint32_t i = 0; i < prompt_len; ++i) h0 = o.step(h0, int32_t(r.below(uint64_t(o.vocab))));
    auto stop = [&](int32_t t) { return o.stop_den != 0u && (t == o.stops[0] || t == o.stops[1]); };
    const int32_t* stop_ids = o.stop_den != 0u ? o.stops : nullptr;
    const uint32_t n_stop   = o.stop_den != 0u ? 2u : 0u;

    // Plain autoregressive greedy decode.
    std::vector<int32_t> ar;
    {
        uint64_t h = h0;
        while (ar.size() < max_tokens) {
            const int32_t t = o.next(h);
            ar.push_back(t);
            h = o.step(h, t);
            if (stop(t)) break;
        }
    }

    // Tree-speculative decode: the first token comes from prefill (the anchor), then verify steps.
    std::vector<int32_t> sp;
    uint64_t             h = h0;
    {
        const int32_t t = o.next(h);
        sp.push_back(t);
        h = o.step(h, t);  // state after the anchor
    }
    int32_t  hist  = int32_t(prompt_len);  // anchor position
    uint32_t steps = 0;
    while (sp.size() < max_tokens && !stop(sp.back())) {
        if (++steps > 4u * max_tokens + 8u) return *why = "no progress", false;
        const int32_t anchor = sp.back();
        // Draft: follow the oracle for a random prefix, then diverge; tokens may be stop ids too.
        const uint32_t k       = uint32_t(r.range(0, kMgTreeMaxDraft));
        const uint32_t correct = uint32_t(r.range(0, k));
        int32_t        draft[kMgTreeMaxDraft] = {};
        int32_t        alt[kMgTreeMaxDraft]   = {};
        float          pr[kMgTreeMaxDraft]    = {};
        uint64_t       hd                     = h;  // state after anchor + draft[0 .. i-1]
        for (uint32_t i = 0; i < k; ++i) {
            const int32_t truth = o.next(hd);
            if (i < correct) {
                draft[i] = truth;
            } else {
                draft[i] = int32_t(r.below(uint64_t(o.vocab)));
                if (draft[i] == truth && r.chance(3, 4)) draft[i] = (truth + 1) % o.vocab;
            }
            switch (r.below(6)) {
                case 0: alt[i] = -1; break;
                case 1: alt[i] = draft[i]; break;  // duplicate => dropped
                case 2: alt[i] = o.vocab + 3; break;  // out of vocab => dropped
                case 3: alt[i] = int32_t(r.below(uint64_t(o.vocab))); break;
                default: alt[i] = truth; break;  // the oracle's token (rescues a rejected draft)
            }
            pr[i] = float(r.below(4)) / 4.0f;
            hd    = o.step(hd, draft[i]);
        }
        mg::MgTreeBuildOptions opt;
        opt.vocab     = uint32_t(o.vocab);
        opt.max_nodes = r.chance(1, 4) ? uint32_t(r.range(1u + k, kMgTreeMaxNodes)) : kMgTreeMaxNodes;
        MgSpecTree   t{};
        const Status s = mg::mg_tree_build(anchor, draft, k, alt, r.chance(1, 2) ? pr : nullptr, hist, &t, opt);
        if (!s.ok()) return *why = "build: " + s.message, false;
        // Target pass: tgt[c] = oracle(prefix + path ids), state[c] = state after node c.
        uint64_t st[kMgTreeMaxNodes] = {};
        int32_t  tgt[kMgTreeMaxNodes] = {};
        for (uint32_t c = 0; c < t.n_nodes; ++c) {
            st[c]  = c == 0u ? h : o.step(st[t.parent[c]], t.ids[c]);
            tgt[c] = o.next(st[c]);
        }
        const uint32_t remaining = max_tokens - uint32_t(sp.size());
        MgTreeAccept   acc;
        const uint32_t n = mg::mg_tree_accept_greedy(t, tgt, remaining, &acc, stop_ids, n_stop);
        if (n == 0u || n != acc.n_emit || n > std::min(k + 1u, remaining)) return *why = "n_emit bounds", false;
        for (uint32_t i = 0; i < n; ++i) {
            sp.push_back(acc.out_ids[i]);
            if (i + 1u < n && stop(acc.out_ids[i])) return *why = "emitted past a stop token", false;
        }
        h = st[acc.path_nodes[n - 1u]];
        h = o.step(h, acc.out_ids[n - 1u]);
        hist += int32_t(n);
    }
    if (sp != ar) {
        size_t i = 0;
        while (i < sp.size() && i < ar.size() && sp[i] == ar[i]) ++i;
        return *why = "tree decode diverges from AR greedy at token " + std::to_string(i) + " (spec len " +
                      std::to_string(sp.size()) + ", AR len " + std::to_string(ar.size()) + ")",
               false;
    }
    return true;
}

// T4: acceptance invariants on random general trees and random targets.
bool t4_accept(const BIn& in, std::string* why) {
    prop::Rng      r(in.seed);
    const int32_t  vocab = int32_t(r.range(2, 12));
    MgSpecTree     t     = general_tree(r, int32_t(r.below(5000)), kMgTreeMaxNodes, vocab);
    int32_t        tgt[kMgTreeMaxNodes] = {};
    for (uint32_t c = 0; c < t.n_nodes; ++c) {
        tgt[c] = int32_t(r.below(uint64_t(vocab)));
        if (r.chance(2, 3)) {  // point at a random child
            std::vector<int32_t> ch;
            for (uint32_t d = 0; d < t.n_nodes; ++d)
                if (t.parent[d] == int32_t(c)) ch.push_back(int32_t(d));
            if (!ch.empty()) tgt[c] = t.ids[r.pick(ch)];
        }
    }
    const int32_t  stops[1]  = {int32_t(r.below(uint64_t(vocab)))};
    const bool     use_stop  = r.chance(1, 2);
    const uint32_t remaining = r.chance(1, 8) ? 0u : uint32_t(r.range(1, 20));
    MgTreeAccept   acc;
    const uint32_t n = mg::mg_tree_accept_greedy(t, tgt, remaining, &acc, use_stop ? stops : nullptr, use_stop ? 1u : 0u);
    const uint32_t max_emit = std::min(t.k + 1u, remaining);
    if (remaining == 0u) return n == 0u ? true : (*why = "remaining 0 must emit nothing", false);
    if (n < 1u || n > max_emit || acc.n_emit != n) return *why = "n_emit outside [1, min(k + 1, remaining)]", false;
    if (acc.path_nodes[0] != 0) return *why = "path must start at the anchor", false;
    for (uint32_t i = 0; i < n; ++i) {
        const int32_t c = acc.path_nodes[i];
        if (t.depth[c] != int32_t(i)) return *why = "path depth", false;
        if (acc.out_ids[i] != tgt[c]) return *why = "out_ids[i] != tgt[path[i]]", false;
        if (i > 0u && (t.parent[c] != acc.path_nodes[i - 1u] || t.ids[c] != acc.out_ids[i - 1u]))
            return *why = "path link", false;
        if (i > 0u) {  // lowest matching index chosen
            for (uint32_t d = 0; d < uint32_t(c); ++d)
                if (t.parent[d] == acc.path_nodes[i - 1u] && t.ids[d] == acc.out_ids[i - 1u])
                    return *why = "not the lowest matching child", false;
        }
        if (use_stop && i + 1u < n && acc.out_ids[i] == stops[0]) return *why = "walked past a stop", false;
    }
    const bool last_stop = use_stop && acc.out_ids[n - 1u] == stops[0];
    if (acc.stopped != last_stop) return *why = "stopped flag", false;
    if (n < max_emit && !last_stop) {  // maximal: no child of the last node matches
        for (uint32_t d = 0; d < t.n_nodes; ++d)
            if (t.parent[d] == acc.path_nodes[n - 1u] && t.ids[d] == acc.out_ids[n - 1u])
                return *why = "stopped early although a child matches", false;
    }
    MgTreeMetaDev m = t.meta;
    mg::mg_tree_meta_set_commit(&m, acc);
    if (m.n_commit != int32_t(n)) return *why = "set_commit n_commit", false;
    for (uint32_t j = 0; j < kMgTreeMaxNodes; ++j)
        if (m.commit_nodes[j] != (j < n ? acc.path_nodes[j] : -1)) return *why = "set_commit nodes", false;
    return true;
}

bool t5_env() {
    const char* old = std::getenv(mg::kMgNoTreeVerifyEnv);
    std::string saved = old != nullptr ? old : "";
    bool        ok    = true;
    ::unsetenv(mg::kMgNoTreeVerifyEnv);
    ok = ok && mg::mg_tree_verify_enabled();
    ::setenv(mg::kMgNoTreeVerifyEnv, "", 1);
    ok = ok && mg::mg_tree_verify_enabled();
    ::setenv(mg::kMgNoTreeVerifyEnv, "0", 1);
    ok = ok && mg::mg_tree_verify_enabled();
    ::setenv(mg::kMgNoTreeVerifyEnv, "1", 1);
    ok = ok && !mg::mg_tree_verify_enabled();
    ::setenv(mg::kMgNoTreeVerifyEnv, "yes", 1);
    ok = ok && !mg::mg_tree_verify_enabled();
    if (old != nullptr) ::setenv(mg::kMgNoTreeVerifyEnv, saved.c_str(), 1);
    else ::unsetenv(mg::kMgNoTreeVerifyEnv);
    std::printf("[prop] %s T5 rollback flag %s\n", ok ? "PASS" : "FAIL", mg::kMgNoTreeVerifyEnv);
    return ok;
}

// ---- T6: general tree builder
// Random valid general tree: n nodes, depth <= max_d, unique (parent, id) siblings (vocab >= 80 > 63 siblings).
// Returns the true max depth.
uint32_t random_general_input(prop::Rng& r, uint32_t n, uint32_t max_d, uint32_t vocab, bool chain, int32_t* ids,
                              int32_t* parents) {
    int32_t  depth[kMgTreeMaxNodes] = {};
    uint32_t md                     = 0;
    parents[0]                      = -1;
    ids[0]                          = int32_t(r.below(vocab));
    for (uint32_t c = 1; c < n; ++c) {
        int32_t p = chain ? int32_t(c - 1u) : int32_t(r.below(c));
        if (!chain && r.chance(1, 2)) p = int32_t(c - 1u);  // favour deep paths
        while (depth[p] >= int32_t(max_d)) p = parents[p];
        parents[c] = p;
        depth[c]   = depth[p] + 1;
        md         = std::max<uint32_t>(md, uint32_t(depth[c]));
        bool dup   = true;
        while (dup) {
            ids[c] = int32_t(r.below(vocab));
            dup    = false;
            for (uint32_t s = 1; s < c; ++s) dup = dup || (parents[s] == p && ids[s] == ids[c]);
        }
    }
    return md;
}

bool t6_build_general(const BIn& in, std::string* why) {
    prop::Rng      r(in.seed);
    const uint32_t vocab = uint32_t(r.range(80, 5000));
    const bool     chain = r.chance(1, 6);
    const uint32_t max_d = chain ? kMgTreeMaxDraft : uint32_t(r.range(1, kMgTreeMaxDraft));
    const uint32_t n     = chain ? uint32_t(r.range(1, kMgTreeMaxDraft + 1u)) : uint32_t(r.range(1, kMgTreeMaxNodes));
    int32_t        ids[kMgTreeMaxNodes + 2u]     = {};
    int32_t        parents[kMgTreeMaxNodes + 2u] = {};
    const uint32_t md     = random_general_input(r, n, max_d, vocab, chain, ids, parents);
    const int32_t  anchor = ids[0];
    int32_t        hist   = r.chance(1, 8) ? 0 : int32_t(r.below(1u << 20));
    if (r.chance(1, 10)) hist = int32_t(INT32_MAX) - int32_t(md);  // largest legal hist_pos
    mg::MgTreeBuildOptions opt;
    opt.vocab     = vocab;
    opt.max_nodes = r.chance(1, 2) ? kMgTreeMaxNodes : uint32_t(r.range(n, kMgTreeMaxNodes));

    MgSpecTree   t{};
    const Status s = mg::mg_tree_build_general(anchor, n, ids, parents, hist, &t, opt);
    if (!s.ok()) return *why = "build_general failed: " + s.message, false;
    if (t.n_nodes != n || t.max_depth != md || t.k != md || t.n_alt != n - 1u - md || t.hist_pos != hist)
        return *why = "header: n " + std::to_string(t.n_nodes) + " max_depth " + std::to_string(t.max_depth) + " k " +
                      std::to_string(t.k) + " n_alt " + std::to_string(t.n_alt) + " (want max_depth " +
                      std::to_string(md) + ")",
               false;
    for (uint32_t c = 0; c < n; ++c) {
        const int32_t p   = parents[c];
        const int32_t dep = c == 0u ? 0 : t.depth[p] + 1;
        if (t.ids[c] != ids[c] || t.parent[c] != p || t.depth[c] != dep || t.pos[c] != hist + dep)
            return *why = "node " + std::to_string(c) + " ids / parent / depth / pos", false;
        const uint64_t want_mask = (c == 0u ? 0ull : t.ancestor_mask[p]) | (1ull << c);
        if (t.ancestor_mask[c] != want_mask || popcount64(want_mask) != uint32_t(dep) + 1u)
            return *why = "node " + std::to_string(c) + " ancestor_mask", false;
        if (t.alt_of[c] != -1 || t.prob[c] != 1.0f) return *why = "alt_of / prob of a general node", false;
    }
    for (uint32_t c = n; c < kMgTreeMaxNodes; ++c)
        if (t.ids[c] != -1 || t.parent[c] != -1 || t.depth[c] != -1 || t.pos[c] != -1 || t.ancestor_mask[c] != 0u)
            return *why = "unused row " + std::to_string(c) + " not padded", false;
    const MgTreeMetaDev& m = t.meta;
    if (m.hist_len != hist || m.n_nodes != int32_t(n) || m.n_commit != 0) return *why = "meta header", false;
    for (uint32_t c = 0; c < kMgTreeMaxNodes; ++c) {
        const bool live = c < n;
        if (m.commit_nodes[c] != -1) return *why = "meta commit_nodes must be -1", false;
        if (live && (m.node_pos[c] != t.pos[c] || m.ancestor_mask[c] != t.ancestor_mask[c] || m.ids[c] != t.ids[c]))
            return *why = "meta mirrors tree", false;
        if (!live && (m.node_pos[c] != -1 || m.ancestor_mask[c] != 0u || m.ids[c] != -1))
            return *why = "meta unused entries", false;
    }
    for (uint32_t c = 0; c < n; ++c) {
        int32_t        path[kMgTreeMaxNodes] = {};
        const uint32_t len                   = path_of(t, c, path);
        for (uint32_t d = 0; d < len; ++d)
            if (mg::mg_tree_ancestor_at(m, c, int64_t(hist) + d, kMgTreeMaxNodes) != path[d])
                return *why = "mg_tree_ancestor_at != parent walk", false;
    }
    if (chain) {  // a pure chain == the chain builder's tree (no alternates)
        MgSpecTree   c2{};
        const Status s2 = mg::mg_tree_build(anchor, ids + 1, n - 1u, nullptr, nullptr, hist, &c2, opt);
        if (!s2.ok()) return *why = "chain builder: " + s2.message, false;
        if (std::memcmp(&c2.meta, &t.meta, sizeof(MgTreeMetaDev)) != 0 || c2.k != t.k || c2.max_depth != t.max_depth ||
            c2.n_alt != 0u || t.n_alt != 0u)
            return *why = "general chain != mg_tree_build chain", false;
    }

    // ---- invalid inputs: InvalidArgument, *out untouched
    MgSpecTree sentinel{};
    sentinel.n_nodes            = 77u;
    int32_t                ids2[kMgTreeMaxNodes + 2u] = {};
    int32_t                par2[kMgTreeMaxNodes + 2u] = {};
    std::memcpy(ids2, ids, sizeof(ids));
    std::memcpy(par2, parents, sizeof(parents));
    mg::MgTreeBuildOptions o2     = opt;
    uint32_t               n2     = n;
    int32_t                anc2   = anchor;
    int32_t                hist2  = hist;
    const int32_t*         ids_p  = ids2;
    const int32_t*         par_p  = par2;
    MgSpecTree*            out_p  = &sentinel;
    const uint32_t         c_any  = n >= 2u ? uint32_t(r.range(1, n - 1u)) : 0u;
    uint32_t               which  = uint32_t(r.below(16));
    if (n < 2u && which >= 6u && which <= 9u) which = 0u;  // cases that need a non-root node
    switch (which) {
        case 0: n2 = 0u; break;
        case 1: n2 = kMgTreeMaxNodes + 1u; o2.max_nodes = kMgTreeMaxNodes; break;
        case 2: ids_p = nullptr; break;
        case 3: par_p = nullptr; break;
        case 4: anc2 = (anchor + 1) % int32_t(vocab); break;  // ids[0] != anchor
        case 5: par2[0] = r.chance(1, 2) ? 0 : -2; break;
        case 6:  // non-topological parent: self, forward reference, or negative
            switch (r.below(3)) {
                case 0: par2[c_any] = int32_t(c_any); break;
                case 1: par2[c_any] = int32_t(c_any) + int32_t(r.below(n - c_any)); break;
                default: par2[c_any] = -1 - int32_t(r.below(3)); break;
            }
            break;
        case 7: ids2[c_any] = r.chance(1, 2) ? int32_t(vocab) + int32_t(r.below(3)) : -1 - int32_t(r.below(3)); break;
        case 8: {  // duplicate sibling: copy an earlier sibling's id, else make node 2 a root-level twin of node 1
            int32_t s = -1;
            for (uint32_t c = 1; c < c_any && s < 0; ++c)
                if (par2[c] == par2[c_any]) s = int32_t(c);
            if (s >= 0) {
                ids2[c_any] = ids2[s];
            } else {
                if (n2 < 3u) {  // n == 2: append node 2
                    n2           = 3u;
                    o2.max_nodes = kMgTreeMaxNodes;
                }
                par2[2] = 0;  // node 1 always hangs below the root; re-hanging node 2 only lowers depths
                ids2[2] = ids2[1];
            }
            break;
        }
        case 9: {  // depth 16: a 17-node chain
            n2 = kMgTreeMaxDraft + 2u;
            for (uint32_t c = 0; c < n2; ++c) {
                par2[c] = int32_t(c) - 1;
                ids2[c] = c == 0u ? anchor : int32_t(r.below(vocab));
            }
            o2.max_nodes = kMgTreeMaxNodes;
            break;
        }
        case 10:  // hist_pos + max_depth overflows (a 2-node chain at least)
            if (n < 2u) {
                n2      = 2u;
                par2[1] = 0;
                ids2[1] = 1;
                o2.max_nodes = kMgTreeMaxNodes;
                hist2   = int32_t(INT32_MAX);
            } else {
                hist2 = int32_t(INT32_MAX) - int32_t(md) + 1;
            }
            break;
        case 11: o2.max_nodes = n >= 2u ? n - 1u : 0u; break;
        case 12: o2.max_nodes = kMgTreeMaxNodes + 1u; break;
        case 13: o2.vocab = 0u; break;
        case 14: hist2 = -1 - int32_t(r.below(5)); break;
        default: out_p = nullptr; break;
    }
    const Status e = mg::mg_tree_build_general(anc2, n2, ids_p, par_p, hist2, out_p, o2);
    if (e.ok() || e.code != ErrorCode::InvalidArgument || sentinel.n_nodes != 77u)
        return *why = "invalid case " + std::to_string(which) + " accepted / out written", false;
    return true;
}

// ---- T7: T = 0 greedy equivalence on general branching trees
bool t7_general_greedy(const GreedyIn& in, std::string* why) {
    prop::Rng r(in.seed);
    Oracle    o;
    o.salt     = r.next_u64();
    o.vocab    = int32_t(r.range(4, 64));
    o.stop_den = r.chance(1, 3) ? 0u : uint32_t(r.range(3, 60));
    o.stops[0] = int32_t(r.below(uint64_t(o.vocab)));
    o.stops[1] = r.chance(1, 2) ? o.stops[0] : int32_t(r.below(uint64_t(o.vocab)));
    static const uint32_t kDepths[] = {2, 3, 4, 15};
    const uint32_t max_d      = kDepths[r.below(4)];
    const uint32_t max_tokens = uint32_t(r.range(1, 200));
    const uint32_t prompt_len = uint32_t(r.range(1, 20));

    uint64_t h0 = 0x5678u;
    for (uint32_t i = 0; i < prompt_len; ++i) h0 = o.step(h0, int32_t(r.below(uint64_t(o.vocab))));
    auto stop = [&](int32_t t) { return o.stop_den != 0u && (t == o.stops[0] || t == o.stops[1]); };
    const int32_t* stop_ids = o.stop_den != 0u ? o.stops : nullptr;
    const uint32_t n_stop   = o.stop_den != 0u ? 2u : 0u;

    std::vector<int32_t> ar;
    {
        uint64_t h = h0;
        while (ar.size() < max_tokens) {
            const int32_t t = o.next(h);
            ar.push_back(t);
            h = o.step(h, t);
            if (stop(t)) break;
        }
    }

    std::vector<int32_t> sp;
    uint64_t             h = h0;
    {
        const int32_t t = o.next(h);
        sp.push_back(t);
        h = o.step(h, t);
    }
    int32_t  hist  = int32_t(prompt_len);
    uint32_t steps = 0;
    while (sp.size() < max_tokens && !stop(sp.back())) {
        if (++steps > 4u * max_tokens + 8u) return *why = "no progress", false;
        // Grow a random branching tree: each new node hangs below a random node of depth < max_d (deep-biased) and
        // carries the oracle's token there with probability 2/3 (else random), siblings kept unique.
        const uint32_t budget = uint32_t(r.range(1, kMgTreeMaxNodes));
        int32_t        ids[kMgTreeMaxNodes]     = {};
        int32_t        parents[kMgTreeMaxNodes] = {};
        int32_t        depth[kMgTreeMaxNodes]   = {};
        uint64_t       st[kMgTreeMaxNodes]      = {};
        ids[0]                                  = sp.back();
        parents[0]                              = -1;
        st[0]                                   = h;
        uint32_t n                              = 1;
        for (uint32_t tries = 0; n < budget && tries < 4u * kMgTreeMaxNodes; ++tries) {
            int32_t p = int32_t(r.below(n));
            if (r.chance(1, 2)) p = int32_t(n - 1u);
            while (depth[p] >= int32_t(max_d)) p = parents[p];
            const int32_t tok = r.chance(2, 3) ? o.next(st[p]) : int32_t(r.below(uint64_t(o.vocab)));
            bool          dup = false;
            for (uint32_t s = 1; s < n; ++s) dup = dup || (parents[s] == p && ids[s] == tok);
            if (dup) continue;
            ids[n]     = tok;
            parents[n] = p;
            depth[n]   = depth[p] + 1;
            st[n]      = o.step(st[p], tok);
            ++n;
        }
        mg::MgTreeBuildOptions opt;
        opt.vocab = uint32_t(o.vocab);
        MgSpecTree   t{};
        const Status s = mg::mg_tree_build_general(ids[0], n, ids, parents, hist, &t, opt);
        if (!s.ok()) return *why = "build_general: " + s.message, false;
        if (t.max_depth > max_d) return *why = "max_depth above the requested cap", false;
        int32_t tgt[kMgTreeMaxNodes] = {};
        for (uint32_t c = 0; c < n; ++c) tgt[c] = o.next(st[c]);
        const uint32_t remaining = max_tokens - uint32_t(sp.size());
        MgTreeAccept   acc;
        const uint32_t ne = mg::mg_tree_accept_greedy(t, tgt, remaining, &acc, stop_ids, n_stop);
        if (ne == 0u || ne != acc.n_emit || ne > std::min(t.max_depth + 1u, remaining)) return *why = "n_emit bounds", false;
        for (uint32_t j = 0; j < ne; ++j) {
            if (acc.path_nodes[j] < int32_t(j)) return *why = "path_nodes[j] < j (compact_tree_taps invariant)", false;
            if (j > 0u && acc.path_nodes[j] <= acc.path_nodes[j - 1u]) return *why = "path not increasing", false;
            if (t.depth[acc.path_nodes[j]] != int32_t(j)) return *why = "path depth", false;
        }
        for (uint32_t i = 0; i < ne; ++i) {
            sp.push_back(acc.out_ids[i]);
            if (i + 1u < ne && stop(acc.out_ids[i])) return *why = "emitted past a stop token", false;
        }
        h = st[acc.path_nodes[ne - 1u]];
        h = o.step(h, acc.out_ids[ne - 1u]);
        hist += int32_t(ne);
    }
    if (sp != ar) {
        size_t i = 0;
        while (i < sp.size() && i < ar.size() && sp[i] == ar[i]) ++i;
        return *why = "general-tree decode diverges from AR greedy at token " + std::to_string(i) + " (max_d " +
                      std::to_string(max_d) + ")",
               false;
    }
    return true;
}

void set_env(const char* name, const char* v) {
    if (v == nullptr) ::unsetenv(name);
    else ::setenv(name, v, 1);
}

// Wave E-C: smart tree default OFF; opt-in STATOR_MG_SMART_TREE, kill switch STATOR_NO_MG_SMART_TREE wins.
bool t8_smart_env() {
    const char*       old_on    = std::getenv(mg::kMgSmartTreeEnv);
    const bool        had_on    = old_on != nullptr;
    const std::string saved_on  = had_on ? old_on : "";
    const char*       old_off   = std::getenv(mg::kMgNoSmartTreeEnv);
    const bool        had_off   = old_off != nullptr;
    const std::string saved_off = had_off ? old_off : "";
    struct Case {
        const char* on;   // STATOR_MG_SMART_TREE (nullptr => unset)
        const char* off;  // STATOR_NO_MG_SMART_TREE (nullptr => unset)
        bool        want;
    };
    static const Case kCases[] = {
        {nullptr, nullptr, false}, {"", nullptr, false},  {"0", nullptr, false}, {"1", nullptr, true},
        {"yes", nullptr, true},    {"1", "", true},       {"1", "0", true},      {"1", "1", false},
        {"yes", "yes", false},     {nullptr, "1", false}, {"0", "0", false},     {nullptr, "0", false},
        {"", "", false},
    };
    bool ok = true;
    for (const Case& c : kCases) {
        set_env(mg::kMgSmartTreeEnv, c.on);
        set_env(mg::kMgNoSmartTreeEnv, c.off);
        const bool got = mg::mg_smart_tree_enabled();
        if (got != c.want) {
            ok = false;
            std::printf("  %s='%s' %s='%s' -> %d (want %d)\n", mg::kMgSmartTreeEnv, c.on != nullptr ? c.on : "<unset>",
                        mg::kMgNoSmartTreeEnv, c.off != nullptr ? c.off : "<unset>", got ? 1 : 0, c.want ? 1 : 0);
        }
    }
    set_env(mg::kMgSmartTreeEnv, had_on ? saved_on.c_str() : nullptr);
    set_env(mg::kMgNoSmartTreeEnv, had_off ? saved_off.c_str() : nullptr);
    std::printf("[prop] %s T8 smart-tree default OFF, opt-in %s, kill switch %s\n", ok ? "PASS" : "FAIL",
                mg::kMgSmartTreeEnv, mg::kMgNoSmartTreeEnv);
    return ok;
}

bool t9_tree_nodes_env() {
    const char* old   = std::getenv(mg::kMgTreeNodesEnv);
    std::string saved = old != nullptr ? old : "";
    struct Case {
        const char* v;  // nullptr => unset
        uint32_t    want;
    };
    static const Case kCases[] = {{nullptr, 32u}, {"", 32u},   {"abc", 32u}, {"12x", 32u}, {"16 ", 32u},
                                  {"16", 16u},    {"24", 24u}, {"32", 32u},  {"33", 33u},  {"48", 48u},
                                  {"64", 64u},    {"1", 1u},   {"+8", 8u},   {"0", 1u},    {"-3", 1u},
                                  {"65", 64u},    {"99999999999999999999", 64u},           {"-99999999999999999999", 1u}};
    bool ok = kMgTreeMaxNodes == 64u;
    for (const Case& c : kCases) {
        if (c.v == nullptr) ::unsetenv(mg::kMgTreeNodesEnv);
        else ::setenv(mg::kMgTreeNodesEnv, c.v, 1);
        const uint32_t got = mg::mg_tree_nodes_from_env();
        if (got != c.want) {
            ok = false;
            std::printf("  %s='%s' -> %u (want %u)\n", mg::kMgTreeNodesEnv, c.v != nullptr ? c.v : "<unset>", got,
                        c.want);
        }
    }
    if (old != nullptr) ::setenv(mg::kMgTreeNodesEnv, saved.c_str(), 1);
    else ::unsetenv(mg::kMgTreeNodesEnv);
    std::printf("[prop] %s T9 tree node budget %s (default 64, clamp [1, 64])\n", ok ? "PASS" : "FAIL",
                mg::kMgTreeNodesEnv);
    return ok;
}

// ---- T10: comb64 builder
// Independent tier model of mg_tree_build_comb64 (expected node list in build order).
struct CombNode {
    int32_t parent;
    int32_t id;
    int32_t alt_of;
};

std::vector<CombNode> comb_model(int32_t anchor, const int32_t* draft, uint32_t k, const int32_t* a1, const int32_t* a2,
                                 const int32_t* a3, uint32_t vocab, uint32_t cap) {
    std::vector<CombNode> v;
    v.push_back({-1, anchor, -1});
    for (uint32_t i = 0; i < k; ++i) v.push_back({int32_t(i), draft[i], -1});
    auto valid = [&](int32_t id) { return id >= 0 && uint32_t(id) < vocab; };
    auto dup   = [&](int32_t p, int32_t id) {
        for (size_t c = 1; c < v.size(); ++c)
            if (v[c].parent == p && v[c].id == id) return true;
        return false;
    };
    std::vector<int32_t> hedge2(kMgTreeMaxDraft, -1);
    if (a1 != nullptr) {
        for (uint32_t i = 0; i < k; ++i) {
            if (v.size() >= cap || !valid(a1[i]) || a1[i] == draft[i]) continue;
            hedge2[i] = int32_t(v.size());
            v.push_back({int32_t(i), a1[i], int32_t(i)});
        }
    }
    for (uint32_t i = 0; i + 1u < k; ++i)
        if (v.size() < cap && hedge2[i] >= 0) v.push_back({hedge2[i], draft[i + 1u], -1});
    const int32_t* const tiers[2] = {a2, a3};
    for (const int32_t* a : tiers) {
        if (a == nullptr) continue;
        for (uint32_t i = 0; i < k; ++i) {
            if (v.size() >= cap || !valid(a[i]) || dup(int32_t(i), a[i])) continue;
            v.push_back({int32_t(i), a[i], int32_t(i)});
        }
    }
    return v;
}

// Shared structural check of any comb64 tree against the model (node list, recurrences, siblings, meta, ancestors).
bool check_comb(const MgSpecTree& t, const std::vector<CombNode>& want, uint32_t k, int32_t hist, std::string* why) {
    const uint32_t n = uint32_t(want.size());
    if (t.n_nodes != n || t.k != k || t.max_depth != k || t.n_alt != n - 1u - k || t.hist_pos != hist)
        return *why = "header: n " + std::to_string(t.n_nodes) + " (model " + std::to_string(n) + ") k " +
                      std::to_string(t.k) + " max_depth " + std::to_string(t.max_depth) + " n_alt " +
                      std::to_string(t.n_alt),
               false;
    for (uint32_t c = 0; c < n; ++c) {
        const int32_t p = t.parent[c];
        if (p != want[c].parent || t.ids[c] != want[c].id || t.alt_of[c] != want[c].alt_of || t.prob[c] != 1.0f)
            return *why = "node " + std::to_string(c) + " != tier model", false;
        if (c == 0u) {
            if (t.depth[0] != 0 || t.pos[0] != hist || t.ancestor_mask[0] != 1ull) return *why = "anchor node", false;
            continue;
        }
        if (p < 0 || uint32_t(p) >= c) return *why = "parent[i] outside [0, i) at node " + std::to_string(c), false;
        if (t.depth[c] != t.depth[p] + 1 || t.pos[c] != hist + t.depth[c] || t.depth[c] > int32_t(k))
            return *why = "depth / pos at node " + std::to_string(c), false;
        if (t.ancestor_mask[c] != (t.ancestor_mask[p] | (1ull << c)) ||
            popcount64(t.ancestor_mask[c]) != uint32_t(t.depth[c]) + 1u)
            return *why = "ancestor_mask at node " + std::to_string(c), false;
        for (uint32_t s = 1; s < c; ++s)
            if (t.parent[s] == p && t.ids[s] == t.ids[c]) return *why = "duplicate sibling " + std::to_string(c), false;
    }
    for (uint32_t c = n; c < kMgTreeMaxNodes; ++c)
        if (t.ids[c] != -1 || t.parent[c] != -1 || t.depth[c] != -1 || t.pos[c] != -1 || t.ancestor_mask[c] != 0ull)
            return *why = "unused row " + std::to_string(c) + " not padded", false;
    const MgTreeMetaDev& m = t.meta;
    if (m.hist_len != hist || m.n_nodes != int32_t(n) || m.n_commit != 0 || m.reserved != 0)
        return *why = "meta header", false;
    for (uint32_t c = 0; c < kMgTreeMaxNodes; ++c) {
        const bool live = c < n;
        if (m.commit_nodes[c] != -1) return *why = "meta commit_nodes must be -1", false;
        if (live && (m.node_pos[c] != t.pos[c] || m.ancestor_mask[c] != t.ancestor_mask[c] || m.ids[c] != t.ids[c]))
            return *why = "meta mirrors tree", false;
        if (!live && (m.node_pos[c] != -1 || m.ancestor_mask[c] != 0ull || m.ids[c] != -1))
            return *why = "meta unused entries", false;
    }
    for (uint32_t c = 0; c < n; ++c) {
        int32_t        path[kMgTreeMaxNodes] = {};
        const uint32_t len                   = path_of(t, c, path);
        for (uint32_t d = 0; d < len; ++d)
            if (mg::mg_tree_ancestor_at(m, c, int64_t(hist) + d, kMgTreeMaxNodes) != path[d])
                return *why = "mg_tree_ancestor_at != parent walk", false;
    }
    return true;
}

// Deterministic full-comb shapes: R = 64 / 60 / 45 / 31 / 16, null tiers, duplicate ids, continuation acceptance.
bool t10_comb_shapes() {
    int32_t draft[kMgTreeMaxDraft] = {};
    int32_t a1[kMgTreeMaxDraft]    = {};
    int32_t a2[kMgTreeMaxDraft]    = {};
    int32_t a3[kMgTreeMaxDraft]    = {};
    for (uint32_t i = 0; i < kMgTreeMaxDraft; ++i) {
        draft[i] = int32_t(1000 + i);
        a1[i]    = int32_t(2000 + i);
        a2[i]    = int32_t(3000 + i);
        a3[i]    = int32_t(4000 + i);
    }
    constexpr uint32_t k   = kMgTreeMaxDraft;
    constexpr int32_t  hst = 777;
    bool               ok  = true;
    std::string        why;
    auto shape = [&](const char* name, const int32_t* p1, const int32_t* p2, const int32_t* p3, uint32_t cap,
                     uint32_t want_n) {
        mg::MgTreeBuildOptions opt;
        opt.vocab     = 5000;
        opt.max_nodes = cap;
        opt.comb31_v2 = 0;  // v1 layout regardless of STATOR_MG_COMB31_V2 (T16 covers v2)
        MgSpecTree   t{};
        const Status s    = mg::mg_tree_build_comb64(7, draft, k, p1, p2, p3, hst, &t, opt);
        const auto   want = comb_model(7, draft, k, p1, p2, p3, opt.vocab, cap);
        const bool   good = s.ok() && t.n_nodes == want_n && check_comb(t, want, k, hst, &why);
        if (!good) std::printf("  comb64 %s: n %u (want %u) %s\n", name, t.n_nodes, want_n, why.c_str());
        ok = ok && good;
        return t;
    };
    const MgSpecTree full = shape("R=64", a1, a2, a3, 64u, 64u);
    // Exact layout of the full comb: hedges 16 + i, continuations 31 + i, #3 45 + i, #4 60 + i (depths 0..3).
    for (uint32_t i = 0; ok && i < k; ++i) {
        ok = full.parent[16u + i] == int32_t(i) && full.ids[16u + i] == a1[i] && full.parent[45u + i] == int32_t(i) &&
             full.ids[45u + i] == a2[i];
        if (i + 1u < k)
            ok = ok && full.parent[31u + i] == int32_t(16u + i) && full.ids[31u + i] == draft[i + 1u] &&
                 full.depth[31u + i] == int32_t(i + 2u);
        if (i < 4u) ok = ok && full.parent[60u + i] == int32_t(i) && full.ids[60u + i] == a3[i];
    }
    ok = ok && (full.ancestor_mask[63] >> 63) == 1ull && popcount64(full.ancestor_mask[63]) == 5u;
    shape("R=60", a1, a2, a3, 60u, 60u);
    shape("R=45", a1, a2, a3, 45u, 45u);
    shape("R=31", a1, a2, a3, 31u, 31u);
    shape("R=16", a1, a2, a3, 16u, 16u);
    shape("null #2 (no continuations)", nullptr, a2, a3, 64u, 46u);
    shape("null #3", a1, nullptr, a3, 64u, 60u);
    shape("all tiers null", nullptr, nullptr, nullptr, 64u, 16u);
    // Duplicates: #2 == draft at depth 0 (no hedge, no continuation), #3 == #2 at depth 1, #4 == draft / #3 at depth 2.
    int32_t d1[kMgTreeMaxDraft] = {};
    int32_t d2[kMgTreeMaxDraft] = {};
    int32_t d3[kMgTreeMaxDraft] = {};
    std::memcpy(d1, a1, sizeof(d1));
    std::memcpy(d2, a2, sizeof(d2));
    std::memcpy(d3, a3, sizeof(d3));
    d1[0] = draft[0];
    d2[1] = a1[1];
    d2[3] = -5;      // negative => skipped
    d2[4] = 999999;  // out of vocab => skipped
    d3[2] = draft[2];
    d3[0] = a2[0];
    // 1 + 15 + 14 (#2) + 13 (continuations) + 12 (#3) + 13 (#4, depth 0 dup, 2 dup) = 68 > 64 => capped at 64.
    shape("duplicates / invalid ids", d1, d2, d3, 64u, 64u);
    // Acceptance through a depth-2 continuation: anchor -> #2 (node 16) -> draft[1] below it (node 31) -> bonus.
    int32_t tgt[kMgTreeMaxNodes] = {};
    for (uint32_t c = 0; c < kMgTreeMaxNodes; ++c) tgt[c] = -9;
    tgt[0]  = a1[0];
    tgt[16] = draft[1];
    tgt[31] = 77;
    MgTreeAccept   acc;
    const uint32_t ne = mg::mg_tree_accept_greedy(full, tgt, 100, &acc, nullptr, 0);
    ok = ok && ne == 3u && acc.path_nodes[1] == 16 && acc.path_nodes[2] == 31 && acc.out_ids[0] == a1[0] &&
         acc.out_ids[1] == draft[1] && acc.out_ids[2] == 77;
    std::printf("[prop] %s T10 comb64 shapes (R = 64 / 60 / 45 / 31 / 16, null tiers, duplicates, continuation path)\n",
                ok ? "PASS" : "FAIL");
    return ok;
}

bool t10_comb64(const BIn& in, std::string* why) {
    prop::Rng      r(in.seed);
    const uint32_t vocab = r.chance(1, 4) ? uint32_t(r.range(2, 8)) : uint32_t(r.range(8, 5000));  // tiny => dups
    const uint32_t k     = r.chance(1, 3) ? kMgTreeMaxDraft : uint32_t(r.range(0, kMgTreeMaxDraft));
    int32_t        hist  = r.chance(1, 8) ? 0 : int32_t(r.below(1u << 20));
    if (r.chance(1, 10)) hist = int32_t(INT32_MAX) - int32_t(k);  // largest legal hist_pos
    int32_t draft[kMgTreeMaxDraft] = {};
    int32_t a1[kMgTreeMaxDraft]    = {};
    int32_t a2[kMgTreeMaxDraft]    = {};
    int32_t a3[kMgTreeMaxDraft]    = {};
    auto    pick_alt = [&](int32_t d, int32_t prev1, int32_t prev2) -> int32_t {
        switch (r.below(9)) {
            case 0: return -1 - int32_t(r.below(3));
            case 1: return int32_t(vocab) + int32_t(r.below(3));
            case 2: return d;
            case 3: return prev1;
            case 4: return prev2;
            default: return int32_t(r.below(vocab));
        }
    };
    for (uint32_t i = 0; i < k; ++i) {
        draft[i] = int32_t(r.below(vocab));
        a1[i]    = pick_alt(draft[i], draft[i], draft[i]);
        a2[i]    = pick_alt(draft[i], a1[i], draft[i]);
        a3[i]    = pick_alt(draft[i], a1[i], a2[i]);
    }
    const int32_t* p1 = r.chance(1, 6) ? nullptr : a1;
    const int32_t* p2 = r.chance(1, 6) ? nullptr : a2;
    const int32_t* p3 = r.chance(1, 6) ? nullptr : a3;
    static const uint32_t kR[] = {64u, 60u, 45u, 31u, 16u};
    uint32_t              cap  = r.chance(1, 4) ? uint32_t(r.range(1u + k, kMgTreeMaxNodes)) : kR[r.below(5)];
    if (cap < 1u + k) cap = 1u + k;
    mg::MgTreeBuildOptions opt;
    opt.vocab     = vocab;
    opt.max_nodes = cap;
    opt.comb31_v2 = 0;  // v1 layout regardless of STATOR_MG_COMB31_V2 (T16 covers v2)
    const int32_t anchor = int32_t(r.below(vocab));

    MgSpecTree   t{};
    const Status s = mg::mg_tree_build_comb64(anchor, draft, k, p1, p2, p3, hist, &t, opt);
    if (!s.ok()) return *why = "build_comb64 failed: " + s.message, false;
    if (t.n_nodes > cap) return *why = "R budget exceeded", false;
    if (!check_comb(t, comb_model(anchor, draft, k, p1, p2, p3, vocab, cap), k, hist, why)) return false;

    // ---- invalid inputs: InvalidArgument, *out untouched
    MgSpecTree sentinel{};
    sentinel.n_nodes          = 77u;
    mg::MgTreeBuildOptions o2 = opt;
    int32_t                d2[kMgTreeMaxDraft + 1u] = {};
    std::memcpy(d2, draft, sizeof(draft));
    uint32_t       k2      = k;
    int32_t        anc2    = anchor;
    int32_t        hist2   = hist;
    const int32_t* dp      = d2;
    MgSpecTree*    out_p   = &sentinel;
    uint32_t       which   = uint32_t(r.below(10));
    if (k == 0u && (which == 2u || which == 8u || which == 9u)) which = 1u;  // need a non-empty chain
    switch (which) {
        case 0: out_p = nullptr; break;
        case 1: k2 = kMgTreeMaxDraft + 1u; break;
        case 2: dp = nullptr; break;
        case 3: o2.vocab = 0u; break;
        case 4: anc2 = r.chance(1, 2) ? int32_t(vocab) : -1; break;
        case 5: hist2 = -1 - int32_t(r.below(5)); break;
        case 6: o2.max_nodes = k; break;  // < 1 + k
        case 7: o2.max_nodes = kMgTreeMaxNodes + 1u; break;
        case 8: hist2 = int32_t(INT32_MAX) - int32_t(k) + 1; break;
        default: d2[r.below(k)] = r.chance(1, 2) ? int32_t(vocab) : -1; break;
    }
    const Status e = mg::mg_tree_build_comb64(anc2, dp, k2, p1, p2, p3, hist2, out_p, o2);
    if (e.ok() || e.code != ErrorCode::InvalidArgument || sentinel.n_nodes != 77u)
        return *why = "invalid case " + std::to_string(which) + " accepted / out written", false;
    return true;
}

// ---- T11: T = 0 greedy equivalence on comb64 trees (prefix-hash oracle of T3); V2 => the Wave G3b slot layout at
// R in [17, 63] (T16b), V1 otherwise; HybridV2 => mg_tree_build_hybrid_v2 with <= 4 oracle-following suffix grafts (with
// an occasional wrong token) below random chain nodes (T18b); Adaptive32 => mg_tree_build_adaptive32 with the same grafts,
// random chain / #2 probabilities (0, 1, NaN, out of [0, 1], nullptr) and R in [1 + k, 64] (T20b).
enum class CombMode : uint8_t { V1, V2, HybridV2, Adaptive32 };

bool check_tree_common(const MgSpecTree& t, int32_t hist, uint32_t max_nodes, std::string* why);  // T12 section

// Random probability for the adaptive32 / hybrid64 model inputs: 0, 1, NaN, out of [0, 1] (clamped) or uniform.
float rand_prob(prop::Rng& r) {
    switch (r.below(8)) {
        case 0: return 0.0f;
        case 1: return 1.0f;
        case 2: return std::nanf("");
        case 3: return -0.5f;
        case 4: return 1.5f;
        default: return float(r.below(1001)) / 1000.0f;
    }
}

bool comb_greedy(const GreedyIn& in, std::string* why, CombMode mode) {
    const bool v2 = mode != CombMode::V1;
    prop::Rng r(in.seed);
    Oracle    o;
    o.salt                  = r.next_u64();
    o.vocab                 = int32_t(r.range(4, 64));
    o.stop_den              = r.chance(1, 3) ? 0u : uint32_t(r.range(3, 60));
    o.stops[0]              = int32_t(r.below(uint64_t(o.vocab)));
    o.stops[1]              = r.chance(1, 2) ? o.stops[0] : int32_t(r.below(uint64_t(o.vocab)));
    const uint32_t max_tokens = uint32_t(r.range(1, 200));
    const uint32_t prompt_len = uint32_t(r.range(1, 20));

    uint64_t h0 = 0x9ABCu;
    for (uint32_t i = 0; i < prompt_len; ++i) h0 = o.step(h0, int32_t(r.below(uint64_t(o.vocab))));
    auto           stop     = [&](int32_t t) { return o.stop_den != 0u && (t == o.stops[0] || t == o.stops[1]); };
    const int32_t* stop_ids = o.stop_den != 0u ? o.stops : nullptr;
    const uint32_t n_stop   = o.stop_den != 0u ? 2u : 0u;

    std::vector<int32_t> ar;
    {
        uint64_t h = h0;
        while (ar.size() < max_tokens) {
            const int32_t t = o.next(h);
            ar.push_back(t);
            h = o.step(h, t);
            if (stop(t)) break;
        }
    }

    std::vector<int32_t> sp;
    uint64_t             h = h0;
    {
        const int32_t t = o.next(h);
        sp.push_back(t);
        h = o.step(h, t);
    }
    int32_t  hist  = int32_t(prompt_len);
    uint32_t steps = 0;
    auto     wrong = [&](int32_t truth) {
        int32_t x = int32_t(r.below(uint64_t(o.vocab)));
        if (x == truth && r.chance(3, 4)) x = (truth + 1) % o.vocab;
        return x;
    };
    while (sp.size() < max_tokens && !stop(sp.back())) {
        if (++steps > 4u * max_tokens + 8u) return *why = "no progress", false;
        const uint32_t k       = uint32_t(r.range(0, kMgTreeMaxDraft));
        const uint32_t correct = uint32_t(r.range(0, k));
        int32_t        draft[kMgTreeMaxDraft] = {};
        int32_t        a1[kMgTreeMaxDraft]    = {};
        int32_t        a2[kMgTreeMaxDraft]    = {};
        int32_t        a3[kMgTreeMaxDraft]    = {};
        bool           pre[kMgTreeMaxDraft]   = {};  // draft[i] already set as a parallel-block continuation
        uint64_t       hd                     = h;   // state after anchor + draft[0 .. i-1]
        uint64_t       sh[kMgTreeMaxDraft + 1u] = {};  // sh[i] = state at chain node i (graft roots)
        for (uint32_t i = 0; i < k; ++i) {
            sh[i]               = hd;
            const int32_t truth = o.next(hd);
            if (!pre[i]) draft[i] = i < correct ? truth : wrong(truth);
            auto alt = [&](int32_t dupl) -> int32_t {
                switch (r.below(7)) {
                    case 0: return -1;
                    case 1: return dupl;            // duplicate => dropped
                    case 2: return o.vocab + 3;     // out of vocab => dropped
                    case 3: return int32_t(r.below(uint64_t(o.vocab)));
                    default: return truth;          // oracle's token (rescues a rejected draft)
                }
            };
            a1[i] = alt(draft[i]);
            a2[i] = alt(a1[i]);
            a3[i] = alt(a2[i]);
            // DFlash-2 parallel block: the #1 token of depth i + 1 is right for the #2 branch of depth i.
            if (i + 1u < k && a1[i] != draft[i] && a1[i] >= 0 && a1[i] < o.vocab && r.chance(1, 2)) {
                draft[i + 1u] = o.next(o.step(hd, a1[i]));
                pre[i + 1u]   = true;
            }
            hd = o.step(hd, draft[i]);
        }
        sh[k] = hd;
        static const uint32_t kR[]   = {64u, 60u, 45u, 31u, 16u};
        static const uint32_t kRv2[] = {17u, 20u, 24u, 31u, 31u, 40u, 63u, 64u};
        mg::MgTreeBuildOptions opt;
        opt.vocab     = uint32_t(o.vocab);
        opt.max_nodes = std::max<uint32_t>(1u + k, v2 ? kRv2[r.below(8)] : kR[r.below(5)]);
        opt.comb31_v2 = v2 ? int8_t(1) : int8_t(0);
        if (mode == CombMode::Adaptive32 && r.chance(1, 2))
            opt.max_nodes = std::max<uint32_t>(1u + k, uint32_t(r.range(1, kMgTreeMaxNodes)));
        const int32_t* p1 = r.chance(1, 8) ? nullptr : a1;
        const int32_t* p2 = r.chance(1, 8) ? nullptr : a2;
        const int32_t* p3 = r.chance(1, 8) ? nullptr : a3;
        MgSpecTree     t{};
        Status         s = Status::Ok();
        if (mode == CombMode::V1 || mode == CombMode::V2) {
            s = mg::mg_tree_build_comb64(sp.back(), draft, k, p1, p2, p3, hist, &t, opt);
        } else {
            std::vector<std::vector<int32_t>> gs;  // filled first: the graft records point into it
            std::vector<mg::MgSuffixGraft>    gr;
            const uint32_t                    ng = uint32_t(r.range(0, mg::kMgMaxSuffixGrafts));
            for (uint32_t g = 0; g < ng; ++g) {
                const uint32_t       m      = uint32_t(r.range(0, k));
                const uint32_t       len    = uint32_t(r.range(1, 20));
                const uint32_t       bad_at = uint32_t(r.below(30));
                uint64_t             cur    = sh[m];
                std::vector<int32_t> ids;
                for (uint32_t j = 0; j < len; ++j) {
                    const int32_t truth = o.next(cur);
                    const int32_t tok   = j == bad_at ? wrong(truth) : truth;
                    ids.push_back(tok);
                    cur = o.step(cur, tok);
                }
                gs.push_back(ids);
                gr.push_back(mg::MgSuffixGraft{int32_t(m), nullptr, 0u});
            }
            for (uint32_t g = 0; g < ng; ++g) {
                gr[g].ids = gs[g].data();
                gr[g].len = uint32_t(gs[g].size());
            }
            const mg::MgSuffixGraft* gp   = gr.empty() ? nullptr : gr.data();
            const char*              name = mode == CombMode::HybridV2 ? "hybrid_v2" : "adaptive32";
            if (mode == CombMode::HybridV2) {
                s = mg::mg_tree_build_hybrid_v2(sp.back(), draft, k, p1, p2, p3, gp, ng, hist, &t, opt);
            } else {
                float pr[kMgTreeMaxDraft] = {};
                float ap[kMgTreeMaxDraft] = {};
                for (uint32_t i = 0; i < kMgTreeMaxDraft; ++i) {
                    pr[i] = rand_prob(r);
                    ap[i] = rand_prob(r);
                }
                if (r.chance(1, 2)) {  // Wave G7b knobs (valid range): T = 0 parity must hold for every setting
                    opt.adaptive.min_spine        = uint32_t(r.range(1, kMgTreeMaxDraft));
                    opt.adaptive.graft_cap        = uint32_t(r.range(0, mg::kMgAdaptiveMaxGraftCap));
                    opt.adaptive.exact_chain_gain = r.chance(1, 2);
                    opt.adaptive.sharp_cont       = r.chance(1, 2);
                }
                s = mg::mg_tree_build_adaptive32(sp.back(), draft, k, r.chance(1, 8) ? nullptr : pr, p1,
                                                 r.chance(1, 8) ? nullptr : ap, p2, p3, gp, ng, hist, &t, opt);
            }
            if (s.ok() && t.max_depth > kMgTreeMaxDraft) return *why = std::string(name) + " deeper than 15", false;
            if (s.ok() && !check_tree_common(t, hist, opt.max_nodes, why))
                return *why = std::string(name) + ": " + *why, false;
        }
        if (!s.ok()) return *why = "build: " + s.message, false;
        // hybrid_v2 grafts may extend past k; adaptive32 may also stop short of k
        const uint32_t kd = (mode == CombMode::HybridV2 || mode == CombMode::Adaptive32) ? t.max_depth : k;
        uint64_t st[kMgTreeMaxNodes]  = {};
        int32_t  tgt[kMgTreeMaxNodes] = {};
        for (uint32_t c = 0; c < t.n_nodes; ++c) {
            st[c]  = c == 0u ? h : o.step(st[t.parent[c]], t.ids[c]);
            tgt[c] = o.next(st[c]);
        }
        const uint32_t remaining = max_tokens - uint32_t(sp.size());
        MgTreeAccept   acc;
        const uint32_t ne = mg::mg_tree_accept_greedy(t, tgt, remaining, &acc, stop_ids, n_stop);
        if (ne == 0u || ne != acc.n_emit || ne > std::min(kd + 1u, remaining)) return *why = "n_emit bounds", false;
        for (uint32_t j = 0; j < ne; ++j) {
            if (acc.path_nodes[j] < int32_t(j)) return *why = "path_nodes[j] < j", false;
            if (j > 0u && acc.path_nodes[j] <= acc.path_nodes[j - 1u]) return *why = "path not increasing", false;
            if (t.depth[acc.path_nodes[j]] != int32_t(j)) return *why = "path depth", false;
        }
        for (uint32_t i = 0; i < ne; ++i) {
            sp.push_back(acc.out_ids[i]);
            if (i + 1u < ne && stop(acc.out_ids[i])) return *why = "emitted past a stop token", false;
        }
        h = st[acc.path_nodes[ne - 1u]];
        h = o.step(h, acc.out_ids[ne - 1u]);
        hist += int32_t(ne);
    }
    if (sp != ar) {
        size_t i = 0;
        while (i < sp.size() && i < ar.size() && sp[i] == ar[i]) ++i;
        return *why = std::string(mode == CombMode::HybridV2     ? "hybrid_v2"
                                  : mode == CombMode::Adaptive32 ? "adaptive32"
                                                                 : "comb64") +
                      " decode diverges from AR greedy at token " + std::to_string(i),
               false;
    }
    return true;
}

bool t11_comb_greedy(const GreedyIn& in, std::string* why) { return comb_greedy(in, why, CombMode::V1); }

// ---------------------------------------------------------------------------------------------------------------------
// T16 comb64 v2 slot layout (Wave G3b, STATOR_MG_COMB31_V2) / T17 its flags
// ---------------------------------------------------------------------------------------------------------------------
// Independent priority model: the v2 candidate sequence written out tier by tier (P1 .. P8), each candidate tried once
// in order, skipped when invalid / a duplicate sibling / (continuation) its #2 hedge was not placed, until cap.
std::vector<CombNode> comb_v2_model(int32_t anchor, const int32_t* draft, uint32_t k, const int32_t* a1,
                                    const int32_t* a2, const int32_t* a3, uint32_t vocab, uint32_t cap) {
    if (cap < 17u || cap > 63u) return comb_model(anchor, draft, k, a1, a2, a3, vocab, cap);  // v1 outside [17, 63]
    std::vector<CombNode> v;
    v.push_back({-1, anchor, -1});
    for (uint32_t i = 0; i < k; ++i) v.push_back({int32_t(i), draft[i], -1});
    auto valid = [&](int32_t id) { return id >= 0 && uint32_t(id) < vocab; };
    auto dup   = [&](int32_t p, int32_t id) {
        for (size_t c = 1; c < v.size(); ++c)
            if (v[c].parent == p && v[c].id == id) return true;
        return false;
    };
    std::vector<int32_t> hedge2(kMgTreeMaxDraft, -1);
    auto hedge = [&](const int32_t* a, uint32_t lo, uint32_t hi, bool is2) {
        if (a == nullptr) return;
        for (uint32_t i = lo; i < hi && i < k; ++i) {
            if (v.size() >= cap || !valid(a[i]) || dup(int32_t(i), a[i])) continue;
            if (is2) hedge2[i] = int32_t(v.size());
            v.push_back({int32_t(i), a[i], int32_t(i)});
        }
    };
    auto cont = [&](uint32_t lo, uint32_t hi) {
        for (uint32_t i = lo; i < hi && i + 1u < k; ++i)
            if (v.size() < cap && hedge2[i] >= 0) v.push_back({hedge2[i], draft[i + 1u], -1});
    };
    hedge(a1, 0u, 8u, true);    // P1
    cont(0u, 4u);               // P2
    hedge(a2, 0u, 3u, false);   // P3
    hedge(a3, 0u, 1u, false);   // P4
    hedge(a1, 8u, 15u, true);   // P5
    cont(4u, 15u);              // P6
    hedge(a2, 3u, 15u, false);  // P7
    hedge(a3, 1u, 15u, false);  // P8
    return v;
}

// Field-wise tree equality (no memcmp of the whole struct: padding bytes are unspecified).
bool same_tree(const MgSpecTree& a, const MgSpecTree& b) {
    return a.n_nodes == b.n_nodes && a.k == b.k && a.n_alt == b.n_alt && a.hist_pos == b.hist_pos &&
           a.max_depth == b.max_depth && std::memcmp(a.ids, b.ids, sizeof(a.ids)) == 0 &&
           std::memcmp(a.parent, b.parent, sizeof(a.parent)) == 0 && std::memcmp(a.depth, b.depth, sizeof(a.depth)) == 0 &&
           std::memcmp(a.pos, b.pos, sizeof(a.pos)) == 0 &&
           std::memcmp(a.ancestor_mask, b.ancestor_mask, sizeof(a.ancestor_mask)) == 0 &&
           std::memcmp(a.alt_of, b.alt_of, sizeof(a.alt_of)) == 0 && std::memcmp(a.prob, b.prob, sizeof(a.prob)) == 0 &&
           std::memcmp(&a.meta, &b.meta, sizeof(MgTreeMetaDev)) == 0;
}

// Deterministic v2 shapes: the exact R = 31 layout, R = 17 / 20 / 24 / 32 / 63, v1 fall-through at 16 / 64 and with the
// flag forced off, duplicate / invalid candidates re-allocating their slot, acceptance through a continuation / #3.
bool t16_comb_v2_shapes() {
    int32_t draft[kMgTreeMaxDraft] = {};
    int32_t a1[kMgTreeMaxDraft]    = {};
    int32_t a2[kMgTreeMaxDraft]    = {};
    int32_t a3[kMgTreeMaxDraft]    = {};
    for (uint32_t i = 0; i < kMgTreeMaxDraft; ++i) {
        draft[i] = int32_t(1000 + i);
        a1[i]    = int32_t(2000 + i);
        a2[i]    = int32_t(3000 + i);
        a3[i]    = int32_t(4000 + i);
    }
    constexpr uint32_t k   = kMgTreeMaxDraft;
    constexpr int32_t  hst = 555;
    bool               ok  = true;
    std::string        why;
    auto build = [&](const int32_t* d, uint32_t kk, const int32_t* p1, const int32_t* p2, const int32_t* p3, uint32_t cap,
                     int8_t v2) {
        mg::MgTreeBuildOptions opt;
        opt.vocab     = 5000;
        opt.max_nodes = cap;
        opt.comb31_v2 = v2;
        MgSpecTree t{};
        if (!mg::mg_tree_build_comb64(9, d, kk, p1, p2, p3, hst, &t, opt).ok()) t.n_nodes = 0u;
        return t;
    };
    auto shape = [&](const char* name, const int32_t* p1, const int32_t* p2, const int32_t* p3, uint32_t cap,
                     uint32_t want_n) {
        const MgSpecTree t    = build(draft, k, p1, p2, p3, cap, 1);
        const auto       want = comb_v2_model(9, draft, k, p1, p2, p3, 5000u, cap);
        const bool       good = t.n_nodes == want_n && check_comb(t, want, k, hst, &why);
        if (!good) std::printf("  comb v2 %s: n %u (want %u) %s\n", name, t.n_nodes, want_n, why.c_str());
        ok = ok && good;
        return t;
    };

    // ---- R = 31: 16 .. 23 #2 (i 0..7), 24 .. 27 continuations (parents 16..19), 28 .. 30 #3 (i 0..2)
    const MgSpecTree t31 = shape("R=31", a1, a2, a3, 31u, 31u);
    for (uint32_t i = 0; ok && i < 8u; ++i)
        ok = t31.parent[16u + i] == int32_t(i) && t31.ids[16u + i] == a1[i] && t31.alt_of[16u + i] == int32_t(i) &&
             t31.depth[16u + i] == int32_t(i + 1u);
    for (uint32_t i = 0; ok && i < 4u; ++i)
        ok = t31.parent[24u + i] == int32_t(16u + i) && t31.ids[24u + i] == draft[i + 1u] &&
             t31.alt_of[24u + i] == -1 && t31.depth[24u + i] == int32_t(i + 2u);
    for (uint32_t i = 0; ok && i < 3u; ++i)
        ok = t31.parent[28u + i] == int32_t(i) && t31.ids[28u + i] == a2[i] && t31.alt_of[28u + i] == int32_t(i);
    for (uint32_t c = 16u; ok && c < 31u; ++c) ok = t31.depth[c] <= 8;  // no deep #2 hedge (depth 9 .. 15) at R = 31
    if (!ok) std::printf("  comb v2 R=31 exact layout\n");

    // ---- smaller / larger budgets (k = 15): 17 => #2 i0; 20 => #2 i0..3; 24 => #2 i0..7; 28 => + continuations i0..3;
    // 31 => + #3 i0..2; 32 => + #4 i0; 33 => + deep #2 i8; 63 => (below; #4 i3 .. 14 do not fit)
    const MgSpecTree t17 = shape("R=17", a1, a2, a3, 17u, 17u);
    ok = ok && t17.parent[16] == 0 && t17.ids[16] == a1[0];
    const MgSpecTree t20 = shape("R=20", a1, a2, a3, 20u, 20u);
    ok = ok && t20.ids[19] == a1[3] && t20.parent[19] == 3;
    const MgSpecTree t24 = shape("R=24", a1, a2, a3, 24u, 24u);
    ok = ok && t24.ids[23] == a1[7] && t24.parent[23] == 7;
    const MgSpecTree t28 = shape("R=28", a1, a2, a3, 28u, 28u);
    ok = ok && t28.ids[27] == draft[4] && t28.parent[27] == 19;
    const MgSpecTree t32 = shape("R=32", a1, a2, a3, 32u, 32u);
    ok = ok && t32.ids[31] == a3[0] && t32.parent[31] == 0 && t32.alt_of[31] == 0;
    const MgSpecTree t33 = shape("R=33", a1, a2, a3, 33u, 33u);
    ok = ok && t33.ids[32] == a1[8] && t33.parent[32] == 8;
    const MgSpecTree t63 = shape("R=63", a1, a2, a3, 63u, 63u);
    // R = 63: 16 .. 31 = P1 .. P4, 32 .. 38 = #2 i8..14, 39 .. 48 = continuations i4..13, 49 .. 60 = #3 i3..14,
    // 61 / 62 = #4 i1 / i2
    ok = ok && t63.ids[31] == a3[0] && t63.ids[32] == a1[8] && t63.parent[32] == 8 && t63.ids[38] == a1[14] &&
         t63.parent[39] == 20 && t63.ids[39] == draft[5] && t63.parent[48] == 37 && t63.ids[48] == draft[14] &&
         t63.ids[49] == a2[3] && t63.ids[60] == a2[14] && t63.ids[61] == a3[1] && t63.ids[62] == a3[2] &&
         t63.parent[62] == 2;
    if (!ok) std::printf("  comb v2 budgets 17 .. 63\n");

    // ---- v1 fall-through: R = 16 / 64 with v2 on, and every R with v2 forced off == the v1 build (and its model)
    static const uint32_t kCaps[] = {16u, 17u, 24u, 31u, 45u, 63u, 64u};
    for (uint32_t cap : kCaps) {
        const MgSpecTree off = build(draft, k, a1, a2, a3, cap, 0);
        const bool       v1  = off.n_nodes == cap &&
                        check_comb(off, comb_model(9, draft, k, a1, a2, a3, 5000u, cap), k, hst, &why);
        const bool edge = (cap != 16u && cap != 64u) || same_tree(off, build(draft, k, a1, a2, a3, cap, 1));
        if (!v1 || !edge) std::printf("  comb v2 off / out-of-range R=%u != v1 %s\n", cap, why.c_str());
        ok = ok && v1 && edge;
    }

    // ---- null tiers / small k
    shape("null #2 (no continuations)", nullptr, a2, a3, 31u, 31u);  // #3 i0..2, #4 i0, #3 i3..13 => 16 + 15 = 31
    shape("null #3", a1, nullptr, a3, 31u, 31u);
    shape("all tiers null", nullptr, nullptr, nullptr, 31u, 16u);
    {
        const MgSpecTree s3 = build(draft, 3u, a1, a2, a3, 31u, 1);  // k = 3: 3 + 2 + 3 + 3 = 11 off-chain nodes
        const bool       g  = s3.n_nodes == 15u &&
                       check_comb(s3, comb_v2_model(9, draft, 3u, a1, a2, a3, 5000u, 31u), 3u, hst, &why) &&
                       s3.ids[7] == draft[1] && s3.parent[7] == 4 && s3.ids[9] == a2[0] && s3.ids[12] == a3[0] &&
                       s3.ids[13] == a3[1] && s3.ids[14] == a3[2];
        if (!g) std::printf("  comb v2 k = 3 %s\n", why.c_str());
        ok = ok && g;
        const MgSpecTree s0 = build(draft, 0u, a1, a2, a3, 17u, 1);  // k = 0: anchor only
        ok                  = ok && s0.n_nodes == 1u && s0.k == 0u && s0.n_alt == 0u;
    }

    // ---- duplicates / invalid: #2 == draft at i0 (no hedge, no continuation), #3 == #2 at i1, #3 out of vocab at i2,
    // #4 == draft at i0 => the freed slots go to the next tiers (#4 i0 skipped, deep #2 i8 .. i11 fill R = 31)
    int32_t d1[kMgTreeMaxDraft] = {};
    int32_t d2[kMgTreeMaxDraft] = {};
    int32_t d3[kMgTreeMaxDraft] = {};
    std::memcpy(d1, a1, sizeof(d1));
    std::memcpy(d2, a2, sizeof(d2));
    std::memcpy(d3, a3, sizeof(d3));
    d1[0]                = draft[0];
    d2[1]                = a1[1];
    d2[2]                = 999999;
    d3[0]                = draft[0];
    const MgSpecTree dup = shape("duplicates / invalid ids", d1, d2, d3, 31u, 31u);
    // P1: #2 i1..7 (16..22); P2: continuations i1..3 (23..25); P3: #3 i0 (26); P4: #4 i0 dup; P5: #2 i8..11 (27..30)
    ok = ok && dup.ids[16] == a1[1] && dup.parent[23] == 16 && dup.ids[23] == draft[2] && dup.ids[26] == a2[0] &&
         dup.parent[26] == 0 && dup.ids[27] == a1[8] && dup.ids[30] == a1[11];
    for (uint32_t c = 1u; ok && c < dup.n_nodes; ++c) ok = !(dup.parent[c] == 0 && dup.ids[c] == draft[0] && c != 1u);
    if (!ok) std::printf("  comb v2 duplicates layout\n");

    // ---- acceptance through #2 i0 -> continuation (node 16 -> 24) and through #3 i0 (node 28), R = 31
    int32_t tgt[kMgTreeMaxNodes] = {};
    for (uint32_t c = 0; c < kMgTreeMaxNodes; ++c) tgt[c] = -9;
    tgt[0]  = a1[0];
    tgt[16] = draft[1];
    tgt[24] = 77;
    MgTreeAccept   acc;
    const uint32_t ne = mg::mg_tree_accept_greedy(t31, tgt, 100, &acc, nullptr, 0);
    ok = ok && ne == 3u && acc.path_nodes[1] == 16 && acc.path_nodes[2] == 24 && acc.out_ids[1] == draft[1] &&
         acc.out_ids[2] == 77;
    tgt[0]            = a2[0];
    tgt[28]           = 88;
    const uint32_t n3 = mg::mg_tree_accept_greedy(t31, tgt, 100, &acc, nullptr, 0);
    ok = ok && n3 == 2u && acc.path_nodes[1] == 28 && acc.out_ids[1] == 88;
    std::printf("[prop] %s T16 comb64 v2 shapes (R = 31 exact layout, R 17..63, v1 at 16 / 64 / off, dups, paths)\n",
                ok ? "PASS" : "FAIL");
    return ok;
}

// Random v2 builds: cap 17 .. 64 (and 1 + k .. 16), k 0 .. 15, invalid / duplicate / null tiers => == the priority model
// (v1 model outside [17, 63]), invariants via check_comb, v2 forced off == v1 model, the v2 off-chain node set is a
// prefix of the full-budget v2 order (priority monotone in the budget), and R = 31 holds no deep #2 hedge (depth > 8)
// unless a shallower candidate was skipped.
bool t16_comb_v2(const BIn& in, std::string* why) {
    prop::Rng      r(in.seed);
    const uint32_t vocab = r.chance(1, 4) ? uint32_t(r.range(2, 8)) : uint32_t(r.range(8, 5000));
    const uint32_t k     = r.chance(1, 3) ? kMgTreeMaxDraft : uint32_t(r.range(0, kMgTreeMaxDraft));
    int32_t        hist  = r.chance(1, 8) ? 0 : int32_t(r.below(1u << 20));
    if (r.chance(1, 10)) hist = int32_t(INT32_MAX) - int32_t(k);
    int32_t draft[kMgTreeMaxDraft] = {};
    int32_t a1[kMgTreeMaxDraft]    = {};
    int32_t a2[kMgTreeMaxDraft]    = {};
    int32_t a3[kMgTreeMaxDraft]    = {};
    auto    pick_alt = [&](int32_t d, int32_t prev1, int32_t prev2) -> int32_t {
        switch (r.below(9)) {
            case 0: return -1 - int32_t(r.below(3));
            case 1: return int32_t(vocab) + int32_t(r.below(3));
            case 2: return d;
            case 3: return prev1;
            case 4: return prev2;
            default: return int32_t(r.below(vocab));
        }
    };
    const bool clean = r.chance(1, 4);  // all-valid distinct candidates (exact budget fill)
    for (uint32_t i = 0; i < k; ++i) {
        if (clean && vocab >= 8u) {
            draft[i] = int32_t(r.below(vocab / 4u) * 4u);
            a1[i]    = draft[i] + 1;
            a2[i]    = draft[i] + 2;
            a3[i]    = draft[i] + 3;
            continue;
        }
        draft[i] = int32_t(r.below(vocab));
        a1[i]    = pick_alt(draft[i], draft[i], draft[i]);
        a2[i]    = pick_alt(draft[i], a1[i], draft[i]);
        a3[i]    = pick_alt(draft[i], a1[i], a2[i]);
    }
    const int32_t* p1 = r.chance(1, 6) ? nullptr : a1;
    const int32_t* p2 = r.chance(1, 6) ? nullptr : a2;
    const int32_t* p3 = r.chance(1, 6) ? nullptr : a3;
    uint32_t       cap = r.chance(1, 4) ? 31u : uint32_t(r.range(17, kMgTreeMaxNodes));
    if (r.chance(1, 10)) cap = uint32_t(r.range(1u + k, 16u > 1u + k ? 16u : 1u + k));
    if (cap < 1u + k) cap = 1u + k;
    mg::MgTreeBuildOptions opt;
    opt.vocab     = vocab;
    opt.max_nodes = cap;
    opt.comb31_v2 = 1;
    const int32_t anchor = int32_t(r.below(vocab));

    MgSpecTree   t{};
    const Status s = mg::mg_tree_build_comb64(anchor, draft, k, p1, p2, p3, hist, &t, opt);
    if (!s.ok()) return *why = "v2 build failed: " + s.message, false;
    if (t.n_nodes > cap) return *why = "R budget exceeded", false;
    const auto want = comb_v2_model(anchor, draft, k, p1, p2, p3, vocab, cap);
    if (!check_comb(t, want, k, hist, why)) return *why = "v2: " + *why, false;
    if (!check_tree_common(t, hist, cap, why)) return *why = "v2 common: " + *why, false;

    // ---- forced off == v1 (bit for bit vs the v1 model); in-range v2 differs from v1 only in layout, never in size
    // when every tier is exhausted below cap
    mg::MgTreeBuildOptions o0 = opt;
    o0.comb31_v2              = 0;
    MgSpecTree   t0{};
    const Status s0 = mg::mg_tree_build_comb64(anchor, draft, k, p1, p2, p3, hist, &t0, o0);
    if (!s0.ok() || !check_comb(t0, comb_model(anchor, draft, k, p1, p2, p3, vocab, cap), k, hist, why))
        return *why = "v2 off != v1: " + *why, false;
    if (cap < 17u || cap > 63u) {
        if (!same_tree(t, t0)) return *why = "out-of-range cap: v2 != v1", false;
    } else if (t.n_nodes < cap && t.n_nodes != t0.n_nodes) {
        return *why = "unsaturated v2 / v1 node counts differ (same candidate set)", false;
    }

    // ---- budget monotonicity: the v2 tree at cap is the prefix of the v2 tree at 63 (same candidates, same order)
    if (cap >= 17u && cap <= 63u) {
        mg::MgTreeBuildOptions o63 = opt;
        o63.max_nodes              = 63u;
        MgSpecTree big{};
        if (!mg::mg_tree_build_comb64(anchor, draft, k, p1, p2, p3, hist, &big, o63).ok())
            return *why = "v2 R = 63 build failed", false;
        for (uint32_t c = 0; c < t.n_nodes; ++c)
            if (big.parent[c] != t.parent[c] || big.ids[c] != t.ids[c] || big.alt_of[c] != t.alt_of[c])
                return *why = "v2 at cap is not a prefix of v2 at 63 (node " + std::to_string(c) + ")", false;
    }

    // ---- R = 31 (k = 15) with clean candidates: exactly the 15 slots P1 + P2 + P3, nothing deeper than depth 8
    if (clean && vocab >= 8u && k == kMgTreeMaxDraft && cap == 31u && p1 != nullptr && p2 != nullptr) {
        if (t.n_nodes != 31u) return *why = "clean R = 31 not full", false;
        for (uint32_t c = 16u; c < 31u; ++c)
            if (t.depth[c] > 8) return *why = "clean R = 31 holds a node deeper than 8", false;
    }
    return true;
}

bool t16_comb_v2_greedy(const GreedyIn& in, std::string* why) { return comb_greedy(in, why, CombMode::V2); }

// Wave G3b: comb64 v2 default OFF; opt-in STATOR_MG_COMB31_V2, kill switch STATOR_NO_MG_COMB31_V2 wins; the latched value
// never re-reads the environment.
bool t17_comb_v2_env() {
    const char*       old_on    = std::getenv(mg::kMgComb31V2Env);
    const bool        had_on    = old_on != nullptr;
    const std::string saved_on  = had_on ? old_on : "";
    const char*       old_off   = std::getenv(mg::kMgNoComb31V2Env);
    const bool        had_off   = old_off != nullptr;
    const std::string saved_off = had_off ? old_off : "";
    struct Case {
        const char* on;   // STATOR_MG_COMB31_V2 (nullptr => unset)
        const char* off;  // STATOR_NO_MG_COMB31_V2 (nullptr => unset)
        bool        want;
    };
    static const Case kCases[] = {
        {nullptr, nullptr, false}, {"", nullptr, false},  {"0", nullptr, false}, {"1", nullptr, true},
        {"yes", nullptr, true},    {"1", "", true},       {"1", "0", true},      {"1", "1", false},
        {"yes", "yes", false},     {nullptr, "1", false}, {"0", "0", false},     {nullptr, "0", false},
        {"", "", false},
    };
    bool       ok      = std::strcmp(mg::kMgComb31V2Env, "STATOR_MG_COMB31_V2") == 0 &&
                std::strcmp(mg::kMgNoComb31V2Env, "STATOR_NO_MG_COMB31_V2") == 0;
    const bool latched = mg::mg_comb31_v2_latched();
    for (const Case& c : kCases) {
        set_env(mg::kMgComb31V2Env, c.on);
        set_env(mg::kMgNoComb31V2Env, c.off);
        const bool got = mg::mg_comb31_v2_enabled();
        if (got != c.want) {
            ok = false;
            std::printf("  %s='%s' %s='%s' -> %d (want %d)\n", mg::kMgComb31V2Env, c.on != nullptr ? c.on : "<unset>",
                        mg::kMgNoComb31V2Env, c.off != nullptr ? c.off : "<unset>", got ? 1 : 0, c.want ? 1 : 0);
        }
        if (mg::mg_comb31_v2_latched() != latched) {
            ok = false;
            std::printf("  mg_comb31_v2_latched() re-read the environment\n");
        }
    }
    // The auto selector (comb31_v2 < 0) follows the latch: the default-options build equals the explicit-latch build.
    {
        int32_t draft[kMgTreeMaxDraft] = {};
        int32_t a1[kMgTreeMaxDraft]    = {};
        int32_t a2[kMgTreeMaxDraft]    = {};
        for (uint32_t i = 0; i < kMgTreeMaxDraft; ++i) {
            draft[i] = int32_t(10 + 3 * i);
            a1[i]    = draft[i] + 1;
            a2[i]    = draft[i] + 2;
        }
        set_env(mg::kMgComb31V2Env, latched ? nullptr : "1");  // the opposite of the latch: must be ignored
        mg::MgTreeBuildOptions oa;
        oa.vocab                  = 100;
        oa.max_nodes              = 31;
        mg::MgTreeBuildOptions ox = oa;
        ox.comb31_v2              = latched ? int8_t(1) : int8_t(0);
        MgSpecTree ta{}, tx{};
        ok = ok && oa.comb31_v2 < 0 &&
             mg::mg_tree_build_comb64(1, draft, kMgTreeMaxDraft, a1, a2, nullptr, 0, &ta, oa).ok() &&
             mg::mg_tree_build_comb64(1, draft, kMgTreeMaxDraft, a1, a2, nullptr, 0, &tx, ox).ok() && same_tree(ta, tx);
    }
    set_env(mg::kMgComb31V2Env, had_on ? saved_on.c_str() : nullptr);
    set_env(mg::kMgNoComb31V2Env, had_off ? saved_off.c_str() : nullptr);
    std::printf("[prop] %s T17 comb64 v2 default OFF, opt-in %s, kill switch %s, latched once (%d)\n",
                ok ? "PASS" : "FAIL", mg::kMgComb31V2Env, mg::kMgNoComb31V2Env, latched ? 1 : 0);
    return ok;
}

// ---------------------------------------------------------------------------------------------------------------------
// T12 chain64 / T13 hybrid64 / T14 hybrid64 T = 0 greedy (deeper chains up to depth 63, value-ranked hybrid trees)
// ---------------------------------------------------------------------------------------------------------------------
using mg::MgSuffixGraft;
using mg::kMgTreeMaxChain;

// Structural invariants shared by every tree: strictly topological, unique siblings, depth / pos / mask recurrences,
// popcount(mask) == depth + 1, meta image mirrors the tree, padding rows, every path recovered by mg_tree_ancestor_at.
bool check_tree_common(const MgSpecTree& t, int32_t hist, uint32_t max_nodes, std::string* why) {
    if (t.n_nodes < 1u || t.n_nodes > kMgTreeMaxNodes || t.n_nodes > max_nodes) return *why = "n_nodes bound", false;
    if (t.ids[0] < 0 || t.parent[0] != -1 || t.depth[0] != 0 || t.ancestor_mask[0] != 1ull) return *why = "anchor", false;
    uint32_t md = 0;
    for (uint32_t c = 0; c < t.n_nodes; ++c) {
        if (c > 0u) {
            const int32_t p = t.parent[c];
            if (p < 0 || p >= int32_t(c)) return *why = "parent[i] >= i at node " + std::to_string(c), false;
            if (t.depth[c] != t.depth[p] + 1) return *why = "depth recurrence", false;
            if (t.ancestor_mask[c] != (t.ancestor_mask[p] | (1ull << c))) return *why = "mask recurrence", false;
            for (uint32_t s = 1; s < c; ++s)
                if (t.parent[s] == p && t.ids[s] == t.ids[c]) return *why = "duplicate sibling", false;
        }
        if (t.depth[c] > int32_t(kMgTreeMaxChain)) return *why = "depth > 63", false;
        if (t.pos[c] != hist + t.depth[c]) return *why = "pos", false;
        if (popcount64(t.ancestor_mask[c]) != uint32_t(t.depth[c]) + 1u) return *why = "popcount(mask) != depth + 1", false;
        if (((t.ancestor_mask[c] >> c) & 1ull) == 0ull || (c < 63u && (t.ancestor_mask[c] >> (c + 1u)) != 0ull))
            return *why = "mask has bits beyond the node itself", false;
        md = std::max<uint32_t>(md, uint32_t(t.depth[c]));
    }
    if (t.max_depth != md || t.k != md || t.n_alt != t.n_nodes - 1u - md) return *why = "k / max_depth / n_alt", false;
    const MgTreeMetaDev& m = t.meta;
    if (m.hist_len != hist || m.n_nodes != int32_t(t.n_nodes) || m.n_commit != 0 || m.reserved != 0)
        return *why = "meta header", false;
    for (uint32_t c = 0; c < kMgTreeMaxNodes; ++c) {
        const bool live = c < t.n_nodes;
        if (m.node_pos[c] != (live ? t.pos[c] : -1) || m.ids[c] != (live ? t.ids[c] : -1) ||
            m.ancestor_mask[c] != (live ? t.ancestor_mask[c] : 0ull) || m.commit_nodes[c] != -1)
            return *why = "meta image row " + std::to_string(c), false;
    }
    for (uint32_t c = 0; c < t.n_nodes; ++c) {
        int32_t        path[kMgTreeMaxNodes] = {};
        const uint32_t len                   = uint32_t(t.depth[c]) + 1u;
        int32_t        n                     = int32_t(c);
        for (uint32_t d = len; d-- > 0u;) {
            path[d] = n;
            n       = t.parent[n];
        }
        for (uint32_t d = 0; d < len; ++d)
            if (mg::mg_tree_ancestor_at(m, c, int64_t(hist) + d, kMgTreeMaxNodes) != path[d])
                return *why = "ancestor_at != parent walk", false;
    }
    return true;
}

// Chain tgt[] following `match` accepted chain tokens, then a mismatch; returns the expected n_emit.
bool t12_chain_deterministic() {
    bool ok = true;
    auto fail = [&](const char* w) {
        std::printf("[prop] FAIL T12 chain64 k = 63 exact: %s\n", w);
        ok = false;
    };
    int32_t chain[63];
    for (uint32_t i = 0; i < 63; ++i) chain[i] = int32_t(100 + i);
    MgSpecTree   t{};
    const Status s = mg::mg_tree_build_chain64(7, chain, 63, 1000, &t);
    if (!s.ok() || t.n_nodes != 64u || t.k != 63u || t.max_depth != 63u || t.n_alt != 0u) {
        fail("build k = 63 shape");
        return ok;
    }
    std::string why;
    if (!check_tree_common(t, 1000, 64u, &why)) fail(why.c_str());
    for (uint32_t c = 0; c < 64u; ++c) {
        const uint64_t want = c == 63u ? ~0ull : ((1ull << (c + 1u)) - 1ull);
        if (t.ancestor_mask[c] != want || t.meta.ancestor_mask[c] != want) fail("ancestor_mask prefix-ones");
        if (t.parent[c] != int32_t(c) - 1 || t.depth[c] != int32_t(c) || t.pos[c] != 1000 + int32_t(c)) fail("chain recurrences");
    }
    if (t.ancestor_mask[63] >> 63 != 1ull) fail("bit 63");
    // Full acceptance: tgt[c] = chain[c] (the token after node c is node c + 1's id), tgt[63] = bonus.
    int32_t tgt[64];
    for (uint32_t c = 0; c < 63u; ++c) tgt[c] = chain[c];
    tgt[63] = 555;
    MgTreeAccept acc;
    uint32_t     ne = mg::mg_tree_accept_greedy(t, tgt, 1000u, &acc, nullptr, 0u);
    if (ne != 64u || acc.n_emit != 64u || acc.stopped) fail("full accept n_emit != 64");
    for (uint32_t j = 0; j < 64u; ++j)
        if (acc.path_nodes[j] != int32_t(j) || acc.out_ids[j] != tgt[j]) fail("full accept path / ids");
    mg::mg_tree_meta_set_commit(&t.meta, acc);
    if (t.meta.n_commit != 64) fail("n_commit != 64");
    for (uint32_t j = 0; j < 64u; ++j)
        if (t.meta.commit_nodes[j] != int32_t(j)) fail("commit_nodes");
    // remaining caps
    ne = mg::mg_tree_accept_greedy(t, tgt, 40u, &acc, nullptr, 0u);
    if (ne != 40u) fail("remaining cap");
    // stop at emitted index 50
    const int32_t stop = tgt[50];
    ne = mg::mg_tree_accept_greedy(t, tgt, 1000u, &acc, &stop, 1u);
    if (ne != 51u || !acc.stopped) fail("stop at 50");
    // mismatch after 62 accepted chain tokens => emit 63
    tgt[62] = 999;
    ne = mg::mg_tree_accept_greedy(t, tgt, 1000u, &acc, nullptr, 0u);
    if (ne != 63u || acc.out_ids[62] != 999) fail("partial accept");
    // k = 64 / max_nodes bounds / null
    MgSpecTree sentinel{};
    sentinel.n_nodes = 0xABCDu;
    int32_t big[64] = {};
    mg::MgTreeBuildOptions o2;
    o2.max_nodes = 63u;
    if (mg::mg_tree_build_chain64(7, big, 64, 0, &sentinel).ok() || sentinel.n_nodes != 0xABCDu) fail("k = 64 accepted");
    if (mg::mg_tree_build_chain64(7, chain, 63, 0, &sentinel, o2).ok()) fail("max_nodes < 1 + k accepted");
    if (mg::mg_tree_build_chain64(7, nullptr, 3, 0, &sentinel).ok() || mg::mg_tree_build_chain64(7, chain, 1, -1, &sentinel).ok() ||
        mg::mg_tree_build_chain64(7, chain, 63, INT32_MAX - 62, &sentinel).ok() ||
        mg::mg_tree_build_chain64(-1, chain, 1, 0, &sentinel).ok() || mg::mg_tree_build_chain64(7, chain, 1, 0, nullptr).ok())
        fail("invalid arguments accepted");
    if (!mg::mg_tree_build_chain64(7, chain, 63, INT32_MAX - 63, &sentinel).ok()) fail("exact int32 fit rejected");
    if (!mg::mg_tree_build_chain64(7, nullptr, 0, 0, &sentinel).ok() || sentinel.n_nodes != 1u) fail("k = 0");
    std::printf("[prop] %s T12 chain64 k = 63: 64 nodes, mask bit 63, accept n_emit 64, commit_nodes, rejections\n",
                ok ? "PASS" : "FAIL");
    return ok;
}

bool t12_chain_random(const BIn& in, std::string* why) {
    prop::Rng      r(in.seed);
    const uint32_t k = r.chance(1, 4) ? uint32_t(r.range(60, 63)) : uint32_t(r.range(0, 63));
    int32_t        chain[kMgTreeMaxChain] = {};
    for (uint32_t i = 0; i < k; ++i) chain[i] = int32_t(r.below(1000));
    const int32_t hist = int32_t(r.below(100000));
    mg::MgTreeBuildOptions opt;
    opt.vocab     = 1000;
    opt.max_nodes = r.chance(1, 2) ? kMgTreeMaxNodes : uint32_t(r.range(1u + k, kMgTreeMaxNodes));
    MgSpecTree   t{};
    const Status s = mg::mg_tree_build_chain64(int32_t(r.below(1000)), chain, k, hist, &t, opt);
    if (!s.ok()) return *why = s.message, false;
    if (t.n_nodes != 1u + k || t.k != k) return *why = "shape", false;
    if (!check_tree_common(t, hist, opt.max_nodes, why)) return false;
    for (uint32_t i = 0; i < k; ++i)
        if (t.ids[i + 1u] != chain[i] || t.parent[i + 1u] != int32_t(i)) return *why = "chain ids / parents", false;
    // random accepted prefix
    const uint32_t m = uint32_t(r.range(0, k));
    int32_t        tgt[kMgTreeMaxNodes] = {};
    for (uint32_t c = 0; c <= k; ++c) tgt[c] = c < m ? chain[c] : (c == k ? 3 : (chain[c] + 1) % 1000);
    const uint32_t remaining = uint32_t(r.range(1, 70));
    MgTreeAccept   acc;
    const uint32_t ne = mg::mg_tree_accept_greedy(t, tgt, remaining, &acc, nullptr, 0u);
    if (ne != std::min(m + 1u, remaining)) return *why = "n_emit " + std::to_string(ne) + " != min(m + 1, remaining)", false;
    for (uint32_t j = 0; j < ne; ++j)
        if (acc.path_nodes[j] != int32_t(j) || acc.out_ids[j] != tgt[j]) return *why = "path / out_ids", false;
    mg::mg_tree_meta_set_commit(&t.meta, acc);
    for (uint32_t j = 0; j < kMgTreeMaxNodes; ++j)
        if (t.meta.commit_nodes[j] != (j < ne ? int32_t(j) : -1)) return *why = "commit_nodes", false;
    return true;
}

// Sanity helper: a hybrid input pack.
struct HybridArgs {
    int32_t              anchor = 1;
    std::vector<int32_t> draft;
    std::vector<float>   probs, a1p;
    std::vector<int32_t> a1, a2, a3;
    bool                 use_probs = true, use_a1p = true, use_a1 = true, use_a2 = true, use_a3 = true;
    std::vector<MgSuffixGraft> grafts;
    int32_t              hist = 50;
    mg::MgTreeBuildOptions opt;
    Status build(MgSpecTree* t) const {
        const uint32_t k = uint32_t(draft.size());
        return mg::mg_tree_build_hybrid64(anchor, draft.data(), k, use_probs ? probs.data() : nullptr,
                                          use_a1 ? a1.data() : nullptr, use_a1p ? a1p.data() : nullptr,
                                          use_a2 ? a2.data() : nullptr, use_a3 ? a3.data() : nullptr,
                                          grafts.empty() ? nullptr : grafts.data(), uint32_t(grafts.size()), hist, t, opt);
    }
};

HybridArgs hybrid_alts(uint32_t k, int32_t base) {  // distinct ids everywhere: draft base + i, alts 10000 + 100 * tier + i
    HybridArgs a;
    a.opt.vocab = 100000;
    for (uint32_t i = 0; i < k; ++i) a.draft.push_back(base + int32_t(i));
    const uint32_t kh = std::min<uint32_t>(k, kMgTreeMaxDraft);
    for (uint32_t i = 0; i < kh; ++i) {
        a.probs.push_back(0.8f);
        a.a1p.push_back(0.1f);
        a.a1.push_back(10000 + int32_t(i));
        a.a2.push_back(20000 + int32_t(i));
        a.a3.push_back(30000 + int32_t(i));
    }
    return a;
}

bool t13_hybrid_deterministic() {
    bool ok = true;
    auto fail = [&](const char* w) {
        std::printf("[prop] FAIL T13 hybrid64 deterministic: %s\n", w);
        ok = false;
    };
    std::string why;
    MgSpecTree  t{};
    // (a) low-confidence early prefix concentrates a tight budget on depths 0 .. 2.
    {
        HybridArgs a = hybrid_alts(15, 500);
        for (uint32_t i = 0; i < 15u; ++i) a.probs[i] = i < 3u ? 0.3f : 0.99f;
        a.opt.max_nodes = 1u + 15u + 6u;
        if (!a.build(&t).ok() || t.n_nodes != 22u) fail("(a) build / size");
        else {
            if (!check_tree_common(t, 50, 22u, &why)) fail(why.c_str());
            for (uint32_t c = 16u; c < t.n_nodes; ++c) {
                const int32_t hedge_depth = t.alt_of[c] >= 0 ? t.alt_of[c] : t.alt_of[t.parent[c]];
                if (hedge_depth < 0 || hedge_depth > 2) fail("(a) off-chain node deeper than the low-confidence prefix");
            }
        }
        // The same budget on a uniformly confident chain and prior-less => the highest-weight node is the #2 hedge at depth 0.
        a.use_probs = false;
        a.use_a1p   = false;
        if (!a.build(&t).ok() || t.parent[16] != 0 || t.ids[16] != 10000 || t.alt_of[16] != 0) fail("(a2) first hedge != #2 @ depth 0");
        // prior-only budget order covers #2 -> #1 continuation before the deep #2 hedges
        bool seen_cont = false;
        for (uint32_t c = 16u; c < t.n_nodes; ++c)
            if (t.alt_of[c] < 0 && t.parent[c] >= 16) seen_cont = true;
        if (!seen_cont) fail("(a2) no #2 -> #1 continuation in a 6-slot prior comb");
    }
    // (b) descending score order (no grafts) for a full budget.
    {
        HybridArgs a = hybrid_alts(15, 500);
        for (uint32_t i = 0; i < 15u; ++i) a.probs[i] = 0.4f + 0.04f * float(i);
        if (!a.build(&t).ok() || t.n_nodes != 64u) fail("(b) full budget != 64 nodes");
        else {
            if (!check_tree_common(t, 50, 64u, &why)) fail(why.c_str());
            for (uint32_t c = 17u; c < t.n_nodes; ++c)
                if (t.prob[c] > t.prob[c - 1u]) fail("(b) score order not descending");
        }
    }
    // (c) suffix grafts: shared prefix extends existing nodes (no duplicates), new tail appended.
    {
        HybridArgs a = hybrid_alts(5, 500);  // chain 500..504 at nodes 1..5; no hedges
        a.use_a1 = a.use_a2 = a.use_a3 = false;
        const int32_t g1[] = {502, 503, 900, 901};  // after node 2: 502 (= node 3), 503 (= node 4) exist, 900, 901 new
        const int32_t g2[] = {502, 503, 900, 902};  // shares 502, 503, 900 with g1; only 902 is new
        a.grafts           = {MgSuffixGraft{2, g1, 4}, MgSuffixGraft{2, g2, 4}};
        if (!a.build(&t).ok() || t.n_nodes != 6u + 3u) fail("(c) node count");
        else {
            if (!check_tree_common(t, 50, 64u, &why)) fail(why.c_str());
            if (t.ids[6] != 900 || t.parent[6] != 4 || t.ids[7] != 901 || t.parent[7] != 6 || t.ids[8] != 902 ||
                t.parent[8] != 6)
                fail("(c) graft nodes");
            if (t.max_depth != 6u || t.k != 6u || t.n_alt != 2u) fail("(c) max_depth / n_alt");
        }
        // budget: only one spare slot
        a.opt.max_nodes = 7u;
        if (!a.build(&t).ok() || t.n_nodes != 7u || t.ids[6] != 900) fail("(c2) budget-limited graft");
        // graft whose first token equals a hedge id reuses the hedge node
        HybridArgs b = hybrid_alts(4, 500);
        const int32_t g3[] = {10001, 777};  // alt1 at depth 1 is node (1 + 4 + ...) under parent 1
        b.grafts           = {MgSuffixGraft{1, g3, 2}};
        if (!b.build(&t).ok()) fail("(c3) build");
        else {
            if (!check_tree_common(t, 50, 64u, &why)) fail(why.c_str());
            uint32_t n1 = 0;
            for (uint32_t c = 1; c < t.n_nodes; ++c) n1 += (t.parent[c] == 1 && t.ids[c] == 10001);
            if (n1 != 1u) fail("(c3) hedge duplicated by graft");
        }
    }
    // (d) graft depth limit 63 and invalid grafts / arguments.
    {
        HybridArgs a = hybrid_alts(55, 500);  // chain nodes 1 .. 55 (56 nodes)
        a.use_a1 = a.use_a2 = a.use_a3 = false;
        int32_t ids[10];
        for (int i = 0; i < 10; ++i) ids[i] = 7000 + i;
        a.grafts = {MgSuffixGraft{55, ids, 10}};  // depths 56 .. 63 => 8 of the 10 ids fit
        if (!a.build(&t).ok() || t.max_depth != 63u || t.n_nodes != 64u || t.depth[t.n_nodes - 1u] != 63)
            fail("(d) graft not clamped at depth 63");
        else if (!check_tree_common(t, 50, 64u, &why)) fail(why.c_str());
        a.grafts = {MgSuffixGraft{56, ids, 3}, MgSuffixGraft{-1, ids, 3}, MgSuffixGraft{0, nullptr, 3}, MgSuffixGraft{0, ids, 0}};
        if (!a.build(&t).ok() || t.n_nodes != 56u) fail("(d) invalid grafts not skipped");
        int32_t bad_ids[3] = {7000, 999999, 7002};  // out of vocab (vocab 100000) stops the graft
        a.grafts           = {MgSuffixGraft{0, bad_ids, 3}};
        if (!a.build(&t).ok() || t.n_nodes != 57u) fail("(d) out-of-vocab graft id not truncated");
        MgSpecTree sentinel{};
        sentinel.n_nodes = 0xABCDu;
        a.grafts.assign(5, MgSuffixGraft{0, ids, 1});
        if (a.build(&sentinel).ok() || sentinel.n_nodes != 0xABCDu) fail("(d) 5 grafts accepted");
        a.grafts.clear();
        HybridArgs z = hybrid_alts(3, 500);
        z.hist = -1;
        if (z.build(&sentinel).ok()) fail("(d) hist < 0 accepted");
        z.hist = 0;
        z.opt.max_nodes = 3u;
        if (z.build(&sentinel).ok()) fail("(d) max_nodes < 1 + k accepted");
        z.opt.max_nodes = 64u;
        z.draft[1]      = -4;
        if (z.build(&sentinel).ok() || sentinel.n_nodes != 0xABCDu) fail("(d) bad draft id accepted");
    }
    // (e) k = 63 full-chain + hedges + grafts fill exactly the budget.
    {
        HybridArgs a = hybrid_alts(63, 500);
        if (!a.build(&t).ok() || t.n_nodes != 64u || t.k != 63u) fail("(e) k = 63 build");
        else if (!check_tree_common(t, 50, 64u, &why)) fail(why.c_str());
        a.opt.max_nodes = 64u;
        a.draft.resize(0);
        HybridArgs b;
        b.opt.vocab = 100000;
        if (!b.build(&t).ok() || t.n_nodes != 1u) fail("(e) k = 0");
    }
    std::printf("[prop] %s T13 hybrid64 deterministic: probability-ranked early-depth concentration, grafts, limits\n",
                ok ? "PASS" : "FAIL");
    return ok;
}

bool t13_hybrid_random(const BIn& in, std::string* why) {
    prop::Rng      r(in.seed);
    const uint32_t k = r.chance(1, 3) ? uint32_t(r.range(0, 15)) : uint32_t(r.range(0, 63));
    HybridArgs     a;
    a.opt.vocab = 400;
    a.anchor    = int32_t(r.below(400));
    a.hist      = int32_t(r.below(50000));
    for (uint32_t i = 0; i < k; ++i) a.draft.push_back(int32_t(r.below(400)));
    const uint32_t kh = std::min<uint32_t>(k, kMgTreeMaxDraft);
    auto           altid = [&](int32_t d) -> int32_t {
        switch (r.below(8)) {
            case 0: return -1;
            case 1: return d;       // duplicate of the draft => dropped
            case 2: return 400 + 5;  // out of vocab
            default: return int32_t(r.below(8) == 0 ? d : r.below(400));
        }
    };
    for (uint32_t i = 0; i < kh; ++i) {
        a.probs.push_back(r.chance(1, 12) ? std::nanf("") : float(r.below(1001)) / 1000.0f);
        a.a1p.push_back(r.chance(1, 12) ? std::nanf("") : float(r.below(1001)) / 1000.0f);
        a.a1.push_back(altid(a.draft[i]));
        a.a2.push_back(altid(a.draft[i]));
        a.a3.push_back(altid(a.draft[i]));
    }
    a.use_probs = r.chance(3, 4);
    a.use_a1p   = r.chance(3, 4);
    a.use_a1    = r.chance(7, 8);
    a.use_a2    = r.chance(7, 8);
    a.use_a3    = r.chance(7, 8);
    std::vector<std::vector<int32_t>> gstore;
    const uint32_t ng = uint32_t(r.range(0, 4));
    for (uint32_t g = 0; g < ng; ++g) {
        std::vector<int32_t> ids;
        const uint32_t       len = uint32_t(r.range(0, 12));
        for (uint32_t j = 0; j < len; ++j) ids.push_back(r.chance(1, 40) ? 400 : int32_t(r.below(400)));
        if (r.chance(1, 2) && k > 0u && len > 0u) ids[0] = a.draft[std::min<uint32_t>(k - 1u, uint32_t(r.below(k)))];
        gstore.push_back(ids);
    }
    for (uint32_t g = 0; g < ng; ++g)
        a.grafts.push_back(MgSuffixGraft{int32_t(r.range(0, k + (r.chance(1, 10) ? 1u : 0u))), gstore[g].data(),
                                         uint32_t(gstore[g].size())});
    a.opt.max_nodes = r.chance(1, 3) ? kMgTreeMaxNodes : uint32_t(r.range(1u + k, kMgTreeMaxNodes));
    MgSpecTree   t{};
    const Status s = a.build(&t);
    if (!s.ok()) return *why = s.message, false;
    if (!check_tree_common(t, a.hist, a.opt.max_nodes, why)) return false;
    if (t.n_nodes < 1u + k) return *why = "chain dropped", false;
    for (uint32_t i = 0; i < k; ++i)
        if (t.ids[i + 1u] != a.draft[i] || t.parent[i + 1u] != int32_t(i)) return *why = "main chain != draft", false;
    if (t.ids[0] != a.anchor) return *why = "anchor", false;
    // hedges (alt_of >= 0): parent == alt_of < min(k, 15), depth == alt_of + 1; non-graft extras exist only below
    // the hedge region unless grafted: with no grafts every extra node sits within depth <= 16.
    for (uint32_t c = 1u + k; c < t.n_nodes; ++c) {
        if (t.alt_of[c] >= 0 && (t.parent[c] != t.alt_of[c] || uint32_t(t.alt_of[c]) >= kh || t.ids[c] == a.draft[t.alt_of[c]]))
            return *why = "hedge parent / draft duplicate", false;
        if (ng == 0u && t.depth[c] > int32_t(kh) + 1) return *why = "extra node beyond the hedge region", false;
        if (ng == 0u && c > 1u + k && t.prob[c] > t.prob[c - 1u] && c - 1u >= 1u + k) return *why = "score order", false;
    }
    // acceptance on random targets stays in bounds and follows a root path
    int32_t tgt[kMgTreeMaxNodes] = {};
    for (uint32_t c = 0; c < t.n_nodes; ++c) {
        const uint32_t child = uint32_t(r.below(t.n_nodes));
        tgt[c] = r.chance(2, 3) && child > 0u ? t.ids[child] : int32_t(r.below(400));
    }
    const uint32_t remaining = uint32_t(r.range(1, 70));
    MgTreeAccept   acc;
    const uint32_t ne = mg::mg_tree_accept_greedy(t, tgt, remaining, &acc, nullptr, 0u);
    if (ne < 1u || ne > std::min(t.max_depth + 1u, remaining)) return *why = "n_emit bounds", false;
    for (uint32_t j = 0; j < ne; ++j) {
        if (acc.path_nodes[j] < int32_t(j) || t.depth[acc.path_nodes[j]] != int32_t(j) || acc.out_ids[j] != tgt[acc.path_nodes[j]])
            return *why = "accept path", false;
        if (j + 1u < ne && (acc.path_nodes[j + 1u] <= acc.path_nodes[j] || t.parent[acc.path_nodes[j + 1u]] != acc.path_nodes[j] || t.ids[acc.path_nodes[j + 1u]] != acc.out_ids[j]))
            return *why = "accept path linkage", false;
    }
    mg::mg_tree_meta_set_commit(&t.meta, acc);
    if (t.meta.n_commit != int32_t(ne)) return *why = "commit", false;
    // determinism + rejection leaves *out untouched
    MgSpecTree t2{};
    if (!a.build(&t2).ok() || std::memcmp(&t2.meta.ids, &t.meta.ids, sizeof(t.meta.ids)) != 0 || t2.n_nodes != t.n_nodes)
        return *why = "non-deterministic", false;
    return true;
}

bool t14_hybrid_greedy(const GreedyIn& in, std::string* why) {
    prop::Rng r(in.seed);
    Oracle    o;
    o.salt                    = r.next_u64();
    o.vocab                   = int32_t(r.range(4, 64));
    o.stop_den                = r.chance(1, 3) ? 0u : uint32_t(r.range(3, 80));
    o.stops[0]                = int32_t(r.below(uint64_t(o.vocab)));
    o.stops[1]                = r.chance(1, 2) ? o.stops[0] : int32_t(r.below(uint64_t(o.vocab)));
    const uint32_t max_tokens = uint32_t(r.range(1, 260));
    const uint32_t prompt_len = uint32_t(r.range(1, 20));
    uint64_t       h0         = 0x9ABCu;
    for (uint32_t i = 0; i < prompt_len; ++i) h0 = o.step(h0, int32_t(r.below(uint64_t(o.vocab))));
    auto           stop     = [&](int32_t t) { return o.stop_den != 0u && (t == o.stops[0] || t == o.stops[1]); };
    const int32_t* stop_ids = o.stop_den != 0u ? o.stops : nullptr;
    const uint32_t n_stop   = o.stop_den != 0u ? 2u : 0u;
    std::vector<int32_t> ar;
    {
        uint64_t h = h0;
        while (ar.size() < max_tokens) {
            const int32_t t = o.next(h);
            ar.push_back(t);
            h = o.step(h, t);
            if (stop(t)) break;
        }
    }
    std::vector<int32_t> sp;
    uint64_t             h = h0;
    {
        const int32_t t = o.next(h);
        sp.push_back(t);
        h = o.step(h, t);
    }
    int32_t  hist  = int32_t(prompt_len);
    uint32_t steps = 0;
    auto     wrong = [&](int32_t truth) {
        int32_t x = int32_t(r.below(uint64_t(o.vocab)));
        if (x == truth && r.chance(3, 4)) x = (truth + 1) % o.vocab;
        return x;
    };
    while (sp.size() < max_tokens && !stop(sp.back())) {
        if (++steps > 4u * max_tokens + 8u) return *why = "no progress", false;
        HybridArgs a;
        a.opt.vocab = uint32_t(o.vocab);
        a.anchor    = sp.back();
        a.hist      = hist;
        const uint32_t k       = uint32_t(r.range(0, 63));
        const uint32_t correct = r.chance(1, 5) ? k : uint32_t(r.range(0, k));
        uint64_t       sh[kMgTreeMaxNodes] = {};  // state at chain node i
        sh[0]                              = h;
        for (uint32_t i = 0; i < k; ++i) {
            const int32_t truth = o.next(sh[i]);
            const int32_t d     = i < correct ? truth : wrong(truth);
            a.draft.push_back(d);
            sh[i + 1u] = o.step(sh[i], d);
        }
        const uint32_t kh = std::min<uint32_t>(k, kMgTreeMaxDraft);
        for (uint32_t i = 0; i < kh; ++i) {
            const int32_t truth = o.next(sh[i]);
            auto          alt   = [&]() -> int32_t {
                switch (r.below(5)) {
                    case 0: return -1;
                    case 1: return truth;  // a hit hedge (may equal the draft => dropped)
                    case 2: return truth;
                    case 3: return o.vocab + 2;
                    default: return int32_t(r.below(uint64_t(o.vocab)));
                }
            };
            a.a1.push_back(alt());
            a.a2.push_back(alt());
            a.a3.push_back(alt());
            a.probs.push_back(float(r.below(1001)) / 1000.0f);
            a.a1p.push_back(float(r.below(1001)) / 1000.0f);
        }
        a.use_probs = r.chance(3, 4);
        a.use_a1p   = r.chance(1, 2);
        a.use_a1    = r.chance(7, 8);
        a.use_a2    = r.chance(7, 8);
        a.use_a3    = r.chance(7, 8);
        std::vector<std::vector<int32_t>> gs;
        const uint32_t ng = uint32_t(r.range(0, 4));
        for (uint32_t g = 0; g < ng; ++g) {
            const uint32_t m   = uint32_t(r.range(0, k));
            const uint32_t len = uint32_t(r.range(1, 20));
            std::vector<int32_t> ids;
            uint64_t             cur = sh[m];
            const uint32_t       bad_at = uint32_t(r.below(30));
            for (uint32_t j = 0; j < len; ++j) {
                const int32_t truth = o.next(cur);
                const int32_t tok   = j == bad_at ? wrong(truth) : truth;
                ids.push_back(tok);
                cur = o.step(cur, tok);
            }
            gs.push_back(ids);
            a.grafts.push_back(MgSuffixGraft{int32_t(m), nullptr, 0u});
        }
        for (uint32_t g = 0; g < ng; ++g) {
            a.grafts[g].ids = gs[g].data();
            a.grafts[g].len = uint32_t(gs[g].size());
        }
        static const uint32_t kR[] = {64u, 64u, 48u, 31u, 16u};
        a.opt.max_nodes            = std::max<uint32_t>(1u + k, kR[r.below(5)]);
        MgSpecTree   t{};
        const Status s = a.build(&t);
        if (!s.ok()) return *why = "build_hybrid64: " + s.message, false;
        if (!check_tree_common(t, hist, a.opt.max_nodes, why)) return false;
        uint64_t st[kMgTreeMaxNodes]  = {};
        int32_t  tgt[kMgTreeMaxNodes] = {};
        for (uint32_t c = 0; c < t.n_nodes; ++c) {
            st[c]  = c == 0u ? h : o.step(st[t.parent[c]], t.ids[c]);
            tgt[c] = o.next(st[c]);
        }
        const uint32_t remaining = max_tokens - uint32_t(sp.size());
        MgTreeAccept   acc;
        const uint32_t ne = mg::mg_tree_accept_greedy(t, tgt, remaining, &acc, stop_ids, n_stop);
        if (ne == 0u || ne != acc.n_emit || ne > std::min(t.max_depth + 1u, remaining)) return *why = "n_emit bounds", false;
        for (uint32_t j = 0; j < ne; ++j) {
            if (acc.path_nodes[j] < int32_t(j)) return *why = "path_nodes[j] < j", false;
            if (j > 0u && acc.path_nodes[j] <= acc.path_nodes[j - 1u]) return *why = "path not increasing", false;
            if (t.depth[acc.path_nodes[j]] != int32_t(j)) return *why = "path depth", false;
        }
        for (uint32_t i = 0; i < ne; ++i) {
            sp.push_back(acc.out_ids[i]);
            if (i + 1u < ne && stop(acc.out_ids[i])) return *why = "emitted past a stop token", false;
        }
        h = st[acc.path_nodes[ne - 1u]];
        h = o.step(h, acc.out_ids[ne - 1u]);
        hist += int32_t(ne);
    }
    if (sp != ar) {
        size_t i = 0;
        while (i < sp.size() && i < ar.size() && sp[i] == ar[i]) ++i;
        return *why = "hybrid64 decode diverges from AR greedy at token " + std::to_string(i), false;
    }
    return true;
}

bool t15_hybrid_env() {
    bool ok = true;
    auto chk = [&](const char* on, const char* kill, bool want, const char* what) {
        auto set = [](const char* n, const char* v) {
            if (v == nullptr) unsetenv(n);
            else setenv(n, v, 1);
        };
        set(mg::kMgHybridTreeEnv, on);
        set(mg::kMgNoHybridTreeEnv, kill);
        if (mg::mg_hybrid_tree_enabled() != want) {
            std::printf("[prop] FAIL T15 hybrid env: %s\n", what);
            ok = false;
        }
    };
    chk(nullptr, nullptr, false, "default off");
    chk("", nullptr, false, "empty off");
    chk("0", nullptr, false, "0 off");
    chk("1", nullptr, true, "1 on");
    chk("1", "1", false, "kill switch wins");
    chk("1", "0", true, "kill 0 ignored");
    chk("yes", "", true, "any value on");
    unsetenv(mg::kMgHybridTreeEnv);
    unsetenv(mg::kMgNoHybridTreeEnv);
    if (mg::kMgTreeDefaultNodes != 32u) {
        std::printf("[prop] FAIL T15 default nodes changed\n");
        ok = false;
    }
    std::printf("[prop] %s T15 hybrid64 flags STATOR_MG_HYBRID_TREE / STATOR_NO_MG_HYBRID_TREE\n", ok ? "PASS" : "FAIL");
    return ok;
}

// ---------------------------------------------------------------------------------------------------------------------
// T18 hybrid_v2 (Wave G5b: comb31_v2 core + <= 6 graft nodes + comb31_v2 tail) / T18b T = 0 greedy / T19 its flags
// ---------------------------------------------------------------------------------------------------------------------
// Independent model of mg_tree_build_hybrid_v2: the node list in build order. comb_v2_model (== comb31_v2; v1 outside
// [17, 63]) when there are no grafts, R is outside [17, 63] or no graft node lands.
std::vector<CombNode> hybrid_v2_model(int32_t anchor, const int32_t* draft, uint32_t k, const int32_t* a1,
                                      const int32_t* a2, const int32_t* a3, const MgSuffixGraft* grafts,
                                      uint32_t n_grafts, uint32_t vocab, uint32_t cap) {
    if (n_grafts == 0u || cap < 17u || cap > 63u) return comb_v2_model(anchor, draft, k, a1, a2, a3, vocab, cap);
    std::vector<CombNode> v;
    std::vector<int32_t>  dep;
    auto push = [&](int32_t p, int32_t id, int32_t alt_of) {
        v.push_back({p, id, alt_of});
        dep.push_back(p < 0 ? 0 : dep[size_t(p)] + 1);
    };
    push(-1, anchor, -1);
    for (uint32_t i = 0; i < k; ++i) push(int32_t(i), draft[i], -1);
    auto valid = [&](int32_t id) { return id >= 0 && uint32_t(id) < vocab; };
    auto child = [&](int32_t p, int32_t id) -> int32_t {
        for (size_t c = 1; c < v.size(); ++c)
            if (v[c].parent == p && v[c].id == id) return int32_t(c);
        return -1;
    };
    std::vector<int32_t> hedge2(kMgTreeMaxDraft, -1);
    auto hedge = [&](const int32_t* a, uint32_t lo, uint32_t hi, bool is2) {
        if (a == nullptr) return;
        for (uint32_t i = lo; i < hi && i < k; ++i) {
            if (v.size() >= cap || !valid(a[i]) || child(int32_t(i), a[i]) >= 0) continue;
            if (is2) hedge2[i] = int32_t(v.size());
            push(int32_t(i), a[i], int32_t(i));
        }
    };
    auto cont = [&](uint32_t lo, uint32_t hi) {
        for (uint32_t i = lo; i < hi && i + 1u < k; ++i)
            if (v.size() < cap && hedge2[i] >= 0 && child(hedge2[i], draft[i + 1u]) < 0)
                push(hedge2[i], draft[i + 1u], -1);
    };
    hedge(a1, 0u, 6u, true);  // core: #2 hedges i 0..5, continuations i 0..2
    cont(0u, 3u);
    const uint32_t budget = std::min<uint32_t>(cap - uint32_t(v.size()), 6u);
    uint32_t       added  = 0;
    for (uint32_t g = 0; g < n_grafts; ++g) {
        const MgSuffixGraft& sg = grafts[g];
        if (sg.ids == nullptr || sg.len == 0u || sg.match_depth < 0 || uint32_t(sg.match_depth) > k) continue;
        int32_t cur = sg.match_depth;
        for (uint32_t j = 0; j < sg.len; ++j) {
            if (!valid(sg.ids[j])) break;
            const int32_t c = child(cur, sg.ids[j]);
            if (c >= 0) {
                cur = c;
                continue;
            }
            if (added >= budget || dep[size_t(cur)] >= 15) break;
            push(cur, sg.ids[j], -1);
            cur = int32_t(v.size()) - 1;
            ++added;
        }
    }
    if (added == 0u) return comb_v2_model(anchor, draft, k, a1, a2, a3, vocab, cap);
    hedge(a1, 6u, 8u, true);  // tail: rest of P1 / P2, then P3 .. P8 of comb31_v2
    cont(3u, 4u);
    hedge(a2, 0u, 3u, false);
    hedge(a3, 0u, 1u, false);
    hedge(a1, 8u, 15u, true);
    cont(4u, 15u);
    hedge(a2, 3u, 15u, false);
    hedge(a3, 1u, 15u, false);
    return v;
}

// Node list == model (parent / id / alt_of, prob 1.0f), every common invariant, depth <= 15, unused rows padded.
bool check_hybrid_v2(const MgSpecTree& t, const std::vector<CombNode>& want, int32_t hist, uint32_t cap,
                     std::string* why) {
    if (t.n_nodes != uint32_t(want.size()))
        return *why = "n " + std::to_string(t.n_nodes) + " != model " + std::to_string(want.size()), false;
    for (uint32_t c = 0; c < t.n_nodes; ++c)
        if (t.parent[c] != want[c].parent || t.ids[c] != want[c].id || t.alt_of[c] != want[c].alt_of ||
            t.prob[c] != 1.0f)
            return *why = "node " + std::to_string(c) + " != model", false;
    if (!check_tree_common(t, hist, cap, why)) return false;
    if (t.max_depth > kMgTreeMaxDraft) return *why = "depth > 15", false;
    for (uint32_t c = t.n_nodes; c < kMgTreeMaxNodes; ++c)
        if (t.ids[c] != -1 || t.parent[c] != -1 || t.depth[c] != -1 || t.pos[c] != -1 || t.ancestor_mask[c] != 0ull ||
            t.alt_of[c] != -1 || t.prob[c] != 0.0f)
            return *why = "unused row " + std::to_string(c) + " not padded", false;
    return true;
}

// Deterministic: R = 31 / k = 15 exact core + graft + tail layouts, echo-only grafts == comb31_v2, R sweep 17 .. 63.
bool t18_hybrid_v2_shapes() {
    int32_t draft[kMgTreeMaxDraft] = {};
    int32_t a1[kMgTreeMaxDraft]    = {};
    int32_t a2[kMgTreeMaxDraft]    = {};
    int32_t a3[kMgTreeMaxDraft]    = {};
    for (uint32_t i = 0; i < kMgTreeMaxDraft; ++i) {
        draft[i] = int32_t(1000 + i);
        a1[i]    = int32_t(2000 + i);
        a2[i]    = int32_t(3000 + i);
        a3[i]    = int32_t(4000 + i);
    }
    constexpr uint32_t k   = kMgTreeMaxDraft;
    constexpr int32_t  hst = 777;
    bool               ok  = true;
    std::string        why;
    auto build = [&](const MgSuffixGraft* g, uint32_t ng, uint32_t cap) {
        mg::MgTreeBuildOptions opt;
        opt.vocab     = 9000;
        opt.max_nodes = cap;
        MgSpecTree t{};
        if (!mg::mg_tree_build_hybrid_v2(9, draft, k, a1, a2, a3, g, ng, hst, &t, opt).ok()) t.n_nodes = 0u;
        return t;
    };
    auto comb = [&](uint32_t cap) {
        mg::MgTreeBuildOptions opt;
        opt.vocab     = 9000;
        opt.max_nodes = cap;
        opt.comb31_v2 = 1;
        MgSpecTree t{};
        if (!mg::mg_tree_build_comb64(9, draft, k, a1, a2, a3, hst, &t, opt).ok()) t.n_nodes = 0u;
        return t;
    };
    const int32_t g8[8]    = {draft[0], 5000, 5001, 5002, 5003, 5004, 5005, 5006};  // new from depth 2 on
    const int32_t echo[3]  = {a1[0], draft[1], 9001};                             // 9001: out of vocab => stop
    const MgSuffixGraft gn[1] = {{0, g8, 8}};
    const MgSuffixGraft ge[2] = {{0, draft, 15}, {0, echo, 3}};
    for (uint32_t cap = 16u; cap <= 64u; ++cap) {
        const MgSpecTree t = build(gn, 1u, cap);
        const MgSpecTree e = build(ge, 2u, cap);
        const MgSpecTree z = build(nullptr, 0u, cap);
        const MgSpecTree c = comb(cap);
        const bool good = c.n_nodes == cap && check_hybrid_v2(t, hybrid_v2_model(9, draft, k, a1, a2, a3, gn, 1u, 9000u, cap),
                                                              hst, cap, &why) &&
                          same_tree(e, c) && same_tree(z, c);
        if (!good) std::printf("  hybrid_v2 R=%u: %s\n", cap, why.c_str());
        ok = ok && good;
        // graft nodes land iff R in [17, 63] leaves room after the 9-node core: min(R - 25, 6) of 5000 .. 5005
        uint32_t ng = 0;
        for (uint32_t i = 0; i < t.n_nodes; ++i) ng += (t.ids[i] >= 5000 && t.ids[i] <= 5006) ? 1u : 0u;
        const uint32_t want_g = (cap < 26u || cap > 63u) ? 0u : std::min<uint32_t>(cap - 25u, 6u);
        if (ng != want_g) {
            std::printf("  hybrid_v2 R=%u: %u graft nodes (want %u)\n", cap, ng, want_g);
            ok = false;
        }
        if (want_g == 0u && !same_tree(t, c)) {
            std::printf("  hybrid_v2 R=%u without graft room != comb31_v2\n", cap);
            ok = false;
        }
    }
    // R = 31 exact: 16 .. 21 #2 i0..5, 22 .. 24 continuations (parents 16 .. 18), 25 .. 30 graft 5000 .. 5005 below node 1
    const MgSpecTree t31 = build(gn, 1u, 31u);
    bool             e31 = t31.n_nodes == 31u && t31.k == 15u && t31.n_alt == 15u;
    for (uint32_t i = 0; e31 && i < 6u; ++i) e31 = t31.parent[16u + i] == int32_t(i) && t31.ids[16u + i] == a1[i];
    for (uint32_t i = 0; e31 && i < 3u; ++i)
        e31 = t31.parent[22u + i] == int32_t(16u + i) && t31.ids[22u + i] == draft[i + 1u];
    for (uint32_t j = 0; e31 && j < 6u; ++j)
        e31 = t31.ids[25u + j] == 5000 + int32_t(j) && t31.parent[25u + j] == (j == 0u ? 1 : int32_t(24u + j)) &&
              t31.depth[25u + j] == int32_t(2u + j);
    // R = 34: + tail #2 i6 / i7 + continuation below #2 i3 (node 19)
    const MgSpecTree t34 = build(gn, 1u, 34u);
    e31 = e31 && t34.n_nodes == 34u && t34.ids[31] == a1[6] && t34.ids[32] == a1[7] && t34.ids[33] == draft[4] &&
          t34.parent[33] == 19;
    if (!e31) std::printf("  hybrid_v2 R = 31 / 34 exact layout\n");
    ok = ok && e31;
    std::printf("[prop] %s T18 hybrid_v2 shapes (R 16..64 == model, echo / no grafts == comb31_v2, R = 31 exact)\n",
                ok ? "PASS" : "FAIL");
    return ok;
}

// True iff node c of t is the anchor, a chain node, a hedge candidate of its chain parent or a #2 -> #1 continuation.
bool is_comb_candidate(const MgSpecTree& t, uint32_t c, const int32_t* draft, uint32_t k, const int32_t* a1,
                       const int32_t* a2, const int32_t* a3) {
    if (c <= k) return true;
    const int32_t p  = t.parent[c];
    const int32_t id = t.ids[c];
    if (p >= 0 && uint32_t(p) < k)
        return (a1 != nullptr && a1[p] == id) || (a2 != nullptr && a2[p] == id) || (a3 != nullptr && a3[p] == id);
    if (p > int32_t(k)) {
        const int32_t i = t.parent[p];
        return i >= 0 && uint32_t(i) + 1u < k && a1 != nullptr && t.ids[p] == a1[i] && id == draft[i + 1];
    }
    return false;
}

// Random hybrid_v2 builds: R 1 .. 64, k 0 .. 15, duplicate / out-of-vocab / null tiers, 0 .. 5 grafts (null records,
// out-of-range match depths, out-of-vocab ids, chain / hedge echoes) => InvalidArgument with *out untouched exactly on
// the contract's conditions, else == the independent model, every invariant, <= 6 non-comb nodes, comb64 bit for bit
// without grafts / outside [17, 63], the core intact whenever a graft landed, deterministic.
bool t18_hybrid_v2(const BIn& in, std::string* why) {
    prop::Rng      r(in.seed);
    const uint32_t vocab = r.chance(1, 4) ? uint32_t(r.range(2, 8)) : uint32_t(r.range(8, 5000));
    const uint32_t k     = r.chance(1, 3) ? kMgTreeMaxDraft : uint32_t(r.range(0, kMgTreeMaxDraft));
    int32_t        hist  = r.chance(1, 8) ? 0 : int32_t(r.below(1u << 20));
    if (r.chance(1, 10)) hist = int32_t(INT32_MAX) - int32_t(r.range(10, 16));  // around the hist + 15 boundary
    int32_t draft[kMgTreeMaxDraft] = {};
    int32_t a1[kMgTreeMaxDraft]    = {};
    int32_t a2[kMgTreeMaxDraft]    = {};
    int32_t a3[kMgTreeMaxDraft]    = {};
    auto    pick_alt = [&](int32_t d, int32_t prev1, int32_t prev2) -> int32_t {
        switch (r.below(9)) {
            case 0: return -1 - int32_t(r.below(3));
            case 1: return int32_t(vocab) + int32_t(r.below(3));
            case 2: return d;
            case 3: return prev1;
            case 4: return prev2;
            default: return int32_t(r.below(vocab));
        }
    };
    const bool clean = r.chance(1, 4) && vocab >= 8u;  // all-valid distinct candidates
    for (uint32_t i = 0; i < k; ++i) {
        if (clean) {
            draft[i] = int32_t(r.below(vocab / 4u) * 4u);
            a1[i]    = draft[i] + 1;
            a2[i]    = draft[i] + 2;
            a3[i]    = draft[i] + 3;
            continue;
        }
        draft[i] = int32_t(r.below(vocab));
        a1[i]    = pick_alt(draft[i], draft[i], draft[i]);
        a2[i]    = pick_alt(draft[i], a1[i], draft[i]);
        a3[i]    = pick_alt(draft[i], a1[i], a2[i]);
    }
    int32_t anchor = int32_t(r.below(vocab));
    bool    bad    = false;
    if (r.chance(1, 30)) {
        anchor = int32_t(vocab);
        bad    = true;
    }
    if (k > 0u && r.chance(1, 30)) {
        draft[r.below(k)] = -1;
        bad               = true;
    }
    const int32_t* p1 = r.chance(1, 6) ? nullptr : a1;
    const int32_t* p2 = r.chance(1, 6) ? nullptr : a2;
    const int32_t* p3 = r.chance(1, 6) ? nullptr : a3;

    // grafts (storage filled first; records point into it)
    uint32_t ng = uint32_t(r.range(0, mg::kMgMaxSuffixGrafts));
    if (r.chance(1, 25)) ng = mg::kMgMaxSuffixGrafts + 1u;
    std::vector<std::vector<int32_t>> gstore(ng);
    std::vector<MgSuffixGraft>        gr(ng);
    for (uint32_t g = 0; g < ng; ++g) {
        int32_t md = int32_t(r.range(0, k));
        if (r.chance(1, 15)) md = r.chance(1, 2) ? -1 : int32_t(k) + 1;
        const uint32_t len    = uint32_t(r.range(0, 20));
        const uint32_t follow = uint32_t(r.range(0, len));  // echo the chain first (find_child reuse)
        for (uint32_t j = 0; j < len; ++j) {
            const int64_t d = int64_t(md) + int64_t(j);
            if (j < follow && d >= 0 && d < int64_t(k)) {
                gstore[g].push_back(draft[d]);
                continue;
            }
            switch (r.below(7)) {
                case 0: gstore[g].push_back(int32_t(vocab) + int32_t(r.below(2))); break;  // out of vocab: stop
                case 1: gstore[g].push_back(k > 0u ? a1[r.below(k)] : 0); break;            // hedge echo
                case 2: gstore[g].push_back(k > 0u ? draft[r.below(k)] : 0); break;
                default: gstore[g].push_back(int32_t(r.below(vocab))); break;
            }
        }
        gr[g].match_depth = md;
        gr[g].len         = len;
    }
    for (uint32_t g = 0; g < ng; ++g) gr[g].ids = r.chance(1, 20) ? nullptr : gstore[g].data();
    const MgSuffixGraft* gp = (ng > 0u && r.chance(1, 25)) ? nullptr : (ng > 0u ? gr.data() : nullptr);
    if (ng > 0u && gp == nullptr) bad = true;
    if (ng > mg::kMgMaxSuffixGrafts) bad = true;

    uint32_t cap = r.chance(1, 4) ? 31u : uint32_t(r.range(1, kMgTreeMaxNodes));
    if (r.chance(1, 40)) cap = kMgTreeMaxNodes + 1u;
    if (cap < 1u + k || cap > kMgTreeMaxNodes) bad = true;
    if (int64_t(hist) + int64_t(ng > 0u ? kMgTreeMaxDraft : k) > int64_t(INT32_MAX)) bad = true;

    mg::MgTreeBuildOptions opt;
    opt.vocab     = vocab;
    opt.max_nodes = cap;
    opt.comb31_v2 = int8_t(int(r.below(3)) - 1);  // ignored: hybrid_v2 always uses the v2 layout
    MgSpecTree t{};
    t.n_nodes      = 0xABCDu;
    const Status s = mg::mg_tree_build_hybrid_v2(anchor, draft, k, p1, p2, p3, gp, ng, hist, &t, opt);
    if (bad) {
        if (s.code != ErrorCode::InvalidArgument || t.n_nodes != 0xABCDu)
            return *why = "invalid input accepted / out touched", false;
        return true;
    }
    if (!s.ok()) return *why = "build failed: " + s.message, false;
    const auto want = hybrid_v2_model(anchor, draft, k, p1, p2, p3, gp, ng, vocab, cap);
    if (!check_hybrid_v2(t, want, hist, cap, why)) return false;
    for (uint32_t i = 0; i < k; ++i)
        if (t.ids[i + 1u] != draft[i] || t.parent[i + 1u] != int32_t(i)) return *why = "chain != draft", false;

    // comb64 (v2 forced) bit for bit without grafts / outside [17, 63]; otherwise <= 6 non-comb (graft) nodes
    mg::MgTreeBuildOptions oc = opt;
    oc.comb31_v2              = 1;
    MgSpecTree c{};
    if (!mg::mg_tree_build_comb64(anchor, draft, k, p1, p2, p3, hist, &c, oc).ok()) return *why = "comb64 failed", false;
    if ((ng == 0u || cap < 17u || cap > 63u) && !same_tree(t, c)) return *why = "!= comb31_v2 without grafts", false;
    uint32_t extra = 0;
    for (uint32_t i = 0; i < t.n_nodes; ++i) extra += is_comb_candidate(t, i, draft, k, p1, p2, p3) ? 0u : 1u;
    if (extra > mg::kMgHybridV2GraftSlots) return *why = "more than 6 graft nodes", false;

    // A graft landed (tree != comb31_v2) => the full core (#2 i < 6 valid, continuations i < 3) sits at 1 + k .. in order.
    if (!same_tree(t, c)) {
        uint32_t n     = 1u + k;
        int32_t  h2[6] = {-1, -1, -1, -1, -1, -1};
        for (uint32_t i = 0; p1 != nullptr && i < std::min<uint32_t>(k, 6u); ++i) {
            if (p1[i] < 0 || uint32_t(p1[i]) >= vocab || p1[i] == draft[i]) continue;
            if (t.parent[n] != int32_t(i) || t.ids[n] != p1[i]) return *why = "core #2 hedge missing", false;
            h2[i] = int32_t(n++);
        }
        for (uint32_t i = 0; i < 3u && i + 1u < k; ++i) {
            if (h2[i] < 0) continue;
            if (t.parent[n] != h2[i] || t.ids[n] != draft[i + 1u]) return *why = "core continuation missing", false;
            ++n;
        }
        // the first graft node directly follows the core (grafts are placed before any tail candidate)
        if (n >= t.n_nodes || t.alt_of[n] != -1 || t.depth[n] < 1)
            return *why = "first graft node does not follow the core", false;
    }

    MgSpecTree t2{};
    if (!mg::mg_tree_build_hybrid_v2(anchor, draft, k, p1, p2, p3, gp, ng, hist, &t2, opt).ok() || !same_tree(t, t2))
        return *why = "non-deterministic", false;
    return true;
}

bool t18_hybrid_v2_greedy(const GreedyIn& in, std::string* why) { return comb_greedy(in, why, CombMode::HybridV2); }

// Wave G5b: hybrid_v2 default OFF; opt-in STATOR_MG_HYBRID_TREE_V2, kill switch STATOR_NO_MG_HYBRID_TREE_V2 wins;
// independent of STATOR_MG_HYBRID_TREE in both directions.
bool t19_hybrid_v2_env() {
    const char* const names[3] = {mg::kMgHybridTreeV2Env, mg::kMgNoHybridTreeV2Env, mg::kMgHybridTreeEnv};
    bool              had[3]   = {};
    std::string       saved[3];
    for (uint32_t i = 0; i < 3u; ++i) {
        const char* v = std::getenv(names[i]);
        had[i]        = v != nullptr;
        saved[i]      = had[i] ? v : "";
    }
    struct Case {
        const char* on;   // STATOR_MG_HYBRID_TREE_V2 (nullptr => unset)
        const char* off;  // STATOR_NO_MG_HYBRID_TREE_V2 (nullptr => unset)
        const char* h1;   // STATOR_MG_HYBRID_TREE (nullptr => unset)
        bool        want;
    };
    static const Case kCases[] = {
        {nullptr, nullptr, nullptr, false}, {"", nullptr, nullptr, false},   {"0", nullptr, nullptr, false},
        {"1", nullptr, nullptr, true},      {"yes", nullptr, nullptr, true}, {"1", "", nullptr, true},
        {"1", "0", nullptr, true},          {"1", "1", nullptr, false},      {"yes", "yes", nullptr, false},
        {nullptr, "1", nullptr, false},     {nullptr, nullptr, "1", false},  {"1", nullptr, "1", true},
        {"1", "1", "1", false},             {"0", nullptr, "1", false},
    };
    bool ok = std::strcmp(mg::kMgHybridTreeV2Env, "STATOR_MG_HYBRID_TREE_V2") == 0 &&
              std::strcmp(mg::kMgNoHybridTreeV2Env, "STATOR_NO_MG_HYBRID_TREE_V2") == 0;
    for (const Case& c : kCases) {
        set_env(mg::kMgHybridTreeV2Env, c.on);
        set_env(mg::kMgNoHybridTreeV2Env, c.off);
        set_env(mg::kMgHybridTreeEnv, c.h1);
        const bool got = mg::mg_hybrid_tree_v2_enabled();
        if (got != c.want || mg::mg_hybrid_tree_enabled() != (c.h1 != nullptr)) {
            ok = false;
            std::printf("  v2='%s' kill='%s' hybrid64='%s' -> %d (want %d)\n", c.on != nullptr ? c.on : "<unset>",
                        c.off != nullptr ? c.off : "<unset>", c.h1 != nullptr ? c.h1 : "<unset>", got ? 1 : 0,
                        c.want ? 1 : 0);
        }
    }
    for (uint32_t i = 0; i < 3u; ++i) set_env(names[i], had[i] ? saved[i].c_str() : nullptr);
    std::printf("[prop] %s T19 hybrid_v2 default OFF, opt-in %s, kill switch %s, independent of %s\n",
                ok ? "PASS" : "FAIL", mg::kMgHybridTreeV2Env, mg::kMgNoHybridTreeV2Env, mg::kMgHybridTreeEnv);
    return ok;
}

// ---------------------------------------------------------------------------------------------------------------------
// T20 adaptive32 (Wave G6b: spine + expected-gain queue + <= 6 graft nodes) / T20b T = 0 greedy / T21 its flags
// ---------------------------------------------------------------------------------------------------------------------
struct AdNode {
    int32_t parent;
    int32_t id;
    int32_t alt_of;
    float   prob;
};

// Independent BEST-FIRST model of mg_tree_build_adaptive32: at every step the best (score desc, depth asc, tier asc,
// i asc) not-yet-taken candidate whose parent is resolved is taken (adopting an existing same-token sibling, else a new
// node) until the budget is full. The builder instead walks ONE sorted list and skips children of unresolved parents;
// both agree iff every parent ranks before its children — the property under test. Same scoring formulas (bitwise).
// Wave G7b knobs P: spine min(k, P.min_spine), deep chain score sv[i] (exact_chain_gain: sv[i] * p[i]), continuation
// factors 0.75 / 0.80 / 0.65 / 0.70 (sharp_cont: 0.90 / 0.90 / 0.80 / 0.85), graft budget min(cap - core, P.graft_cap).
std::vector<AdNode> adaptive32_model(int32_t anchor, const int32_t* draft, uint32_t k, const float* probs,
                                     const int32_t* a1, const float* a1p, const int32_t* a2, const int32_t* a3,
                                     const MgSuffixGraft* grafts, uint32_t n_grafts, uint32_t vocab, uint32_t cap,
                                     const mg::MgAdaptiveTreeParams& P, uint32_t* graft_nodes) {
    // tiers: 0 deep #1, 1 #2, 2 #2->#1, 3 #2->#1->#1, 4 #2->#2, 5 #3, 6 #3->#1, 7 #4
    // parent ref: 0 chain(i) | 1 #2 node of i | 2 #2->#1 node of i | 3 #3 node of i
    struct Cand {
        double   score;
        uint32_t depth, tier, i;
        int32_t  id;
        uint32_t pref;
    };
    double p[16] = {}, sv[16] = {}, q2[16] = {}, q3[16] = {}, q4[16] = {}, run = 1.0;
    for (uint32_t i = 0; i < k; ++i) {
        double pi = 0.78;
        if (probs != nullptr && !std::isnan(probs[i])) pi = std::min(1.0, std::max(0.0, double(probs[i])));
        p[i]  = pi;
        sv[i] = run;
        run *= pi;
        const double miss = 1.0 - pi;
        double       x2   = 0.5 * miss;
        if (a1p != nullptr && !std::isnan(a1p[i])) x2 = std::min(1.0, std::max(0.0, double(a1p[i])));
        const double rem = std::max(miss - x2, 0.25 * miss);
        q2[i]            = x2;
        q3[i]            = 0.5 * rem;
        q4[i]            = 0.25 * rem;
    }
    const uint32_t    s     = std::min<uint32_t>(k, P.min_spine);
    const double      m21   = P.sharp_cont ? 0.90 : 0.75;
    const double      m211  = P.sharp_cont ? 0.90 : 0.80;
    const double      m22   = P.sharp_cont ? 0.80 : 0.65;
    const double      m31   = P.sharp_cont ? 0.85 : 0.70;
    auto              valid = [&](int32_t id) { return id >= 0 && uint32_t(id) < vocab; };
    auto              hok   = [&](const int32_t* a, uint32_t i) { return a != nullptr && valid(a[i]) && a[i] != draft[i]; };
    std::vector<Cand> cs;
    auto add = [&](double sc, uint32_t d, uint32_t tier, uint32_t i, int32_t id, uint32_t pref) {
        if (sc > 0.0) cs.push_back({sc, d, tier, i, id, pref});
    };
    for (uint32_t i = 0; i < k; ++i) {
        if (i >= s) add(P.exact_chain_gain ? sv[i] * p[i] : sv[i], i + 1u, 0u, i, draft[i], 0u);
        if (hok(a1, i)) {
            const double s2 = sv[i] * q2[i];
            add(s2, i + 1u, 1u, i, a1[i], 0u);
            if (i + 1u < k) {
                const double s21 = s2 * (p[i + 1u] * m21);
                add(s21, i + 2u, 2u, i, draft[i + 1u], 1u);
                if (i + 2u < k) add(s21 * (p[i + 2u] * m211), i + 3u, 3u, i, draft[i + 2u], 2u);
                if (hok(a1, i + 1u)) add(s2 * (q2[i + 1u] * m22), i + 2u, 4u, i, a1[i + 1u], 1u);
            }
        }
        if (hok(a2, i)) {
            const double s3 = sv[i] * q3[i];
            add(s3, i + 1u, 5u, i, a2[i], 0u);
            if (i + 1u < k) add(s3 * (p[i + 1u] * m31), i + 2u, 6u, i, draft[i + 1u], 3u);
        }
        if (hok(a3, i)) add(sv[i] * q4[i], i + 1u, 7u, i, a3[i], 0u);
    }
    auto better = [](const Cand& x, const Cand& y) {
        if (x.score != y.score) return x.score > y.score;
        if (x.depth != y.depth) return x.depth < y.depth;
        if (x.tier != y.tier) return x.tier < y.tier;
        return x.i < y.i;
    };

    auto run_model = [&](bool graft_phase, uint32_t* added) {
        std::vector<AdNode>  v;
        std::vector<int32_t> dep;
        std::vector<int32_t> chain(16, -1), h2(16, -1), c21(16, -1), h3(16, -1);
        std::vector<bool>    taken(cs.size(), false);
        auto push = [&](int32_t par, int32_t id, int32_t alt_of, float prob) {
            v.push_back({par, id, alt_of, prob});
            dep.push_back(par < 0 ? 0 : dep[size_t(par)] + 1);
            return int32_t(v.size()) - 1;
        };
        auto child = [&](int32_t par, int32_t id) -> int32_t {
            for (size_t c = 1; c < v.size(); ++c)
                if (v[c].parent == par && v[c].id == id) return int32_t(c);
            return -1;
        };
        auto parent_of = [&](const Cand& c) {
            switch (c.pref) {
                case 1: return h2[c.i];
                case 2: return c21[c.i];
                case 3: return h3[c.i];
                default: return chain[c.i];
            }
        };
        // takes candidate j; false => budget full (stop)
        auto take = [&](size_t j) {
            const Cand&   c   = cs[j];
            const int32_t par = parent_of(c);
            taken[j]          = true;
            int32_t node      = child(par, c.id);
            if (node < 0) {
                if (v.size() >= cap) return false;
                const bool hedge = c.tier == 1u || c.tier == 5u || c.tier == 7u;
                node             = push(par, c.id, hedge ? int32_t(c.i) : -1, float(c.score));
            }
            if (c.tier == 0u) chain[c.i + 1u] = node;
            if (c.tier == 1u) h2[c.i] = node;
            if (c.tier == 2u) c21[c.i] = node;
            if (c.tier == 5u) h3[c.i] = node;
            return true;
        };
        // best eligible candidate (filter: tier restriction for the core), -1 if none
        auto best = [&](bool core_only) -> int64_t {
            int64_t b = -1;
            for (size_t j = 0; j < cs.size(); ++j) {
                if (taken[j] || parent_of(cs[j]) < 0) continue;
                if (core_only && !(cs[j].tier == 1u && cs[j].i < s)) continue;
                if (b < 0 || better(cs[j], cs[size_t(b)])) b = int64_t(j);
            }
            return b;
        };
        chain[0] = push(-1, anchor, -1, 1.0f);
        for (uint32_t i = 0; i < s; ++i) chain[i + 1u] = push(int32_t(i), draft[i], -1, 1.0f);
        *added = 0;
        if (graft_phase) {
            for (int64_t j = best(true); j >= 0; j = best(true)) take(size_t(j));
            const uint32_t budget = std::min<uint32_t>(cap - uint32_t(v.size()), P.graft_cap);
            for (uint32_t g = 0; g < n_grafts; ++g) {
                const MgSuffixGraft& sg = grafts[g];
                if (sg.ids == nullptr || sg.len == 0u || sg.match_depth < 0 || uint32_t(sg.match_depth) > k) continue;
                int32_t cur = chain[size_t(sg.match_depth)];
                if (cur < 0) continue;
                for (uint32_t j = 0; j < sg.len; ++j) {
                    if (!valid(sg.ids[j])) break;
                    const int32_t c = child(cur, sg.ids[j]);
                    if (c >= 0) {
                        cur = c;
                        continue;
                    }
                    if (*added >= budget || dep[size_t(cur)] >= 15) break;
                    cur = push(cur, sg.ids[j], -1, 1.0f);
                    ++*added;
                }
            }
        }
        for (int64_t j = best(false); j >= 0 && v.size() < cap; j = best(false))
            if (!take(size_t(j))) break;
        return v;
    };
    uint32_t   added = 0;
    const bool want  = n_grafts > 0u && cap >= 16u;
    auto       v     = run_model(want, &added);
    if (want && added == 0u) v = run_model(false, &added);
    *graft_nodes = added;
    return v;
}

// True iff node c's root path is one of the adaptive32 candidate shapes (chain prefix + at most one branch pattern).
bool is_adaptive_candidate(const MgSpecTree& t, uint32_t c, const int32_t* draft, uint32_t k, const int32_t* a1,
                           const int32_t* a2, const int32_t* a3) {
    int32_t        path[kMgTreeMaxNodes] = {};
    const uint32_t D                     = path_of(t, c, path);  // path[0] = anchor, D - 1 = depth
    std::vector<int32_t> P;
    for (uint32_t d = 1; d < D; ++d) P.push_back(t.ids[path[d]]);
    const uint32_t L   = uint32_t(P.size());
    auto           pre = [&](uint32_t n) {
        if (n > k) return false;
        for (uint32_t j = 0; j < n; ++j)
            if (P[j] != draft[j]) return false;
        return true;
    };
    auto at = [](const int32_t* a, uint32_t i) { return a != nullptr ? a[i] : INT32_MIN; };
    if (pre(L)) return true;  // anchor / #1 chain
    if (L >= 1u && L - 1u < k && pre(L - 1u)) {
        const uint32_t i = L - 1u;
        if (P[i] == at(a1, i) || P[i] == at(a2, i) || P[i] == at(a3, i)) return true;
    }
    if (L >= 2u && L - 1u < k && pre(L - 2u)) {
        const uint32_t i = L - 2u;
        if (P[i] == at(a1, i) && (P[i + 1u] == draft[i + 1u] || P[i + 1u] == at(a1, i + 1u))) return true;
        if (P[i] == at(a2, i) && P[i + 1u] == draft[i + 1u]) return true;
    }
    if (L >= 3u && L - 1u < k && pre(L - 3u)) {
        const uint32_t i = L - 3u;
        if (P[i] == at(a1, i) && P[i + 1u] == draft[i + 1u] && P[i + 2u] == draft[i + 2u]) return true;
    }
    return false;
}

// Random adaptive32 builds: R 1 .. 65, k 0 .. 15, random probabilities (0 / 1 / NaN / out of [0, 1] / nullptr),
// duplicate / out-of-vocab / null tiers, 0 .. 5 grafts => InvalidArgument with *out untouched exactly on the contract's
// conditions, else == the best-first model (parent / id / alt_of / prob), every common invariant, depth <= 15, spine at
// nodes 1 .. min(k, min_spine), <= graft_cap non-candidate nodes, no graft node => the no-graft tree bit for bit + queue
// order (prob non-increasing) + the R tree a node-for-node prefix of the R + 1 tree, deterministic. Wave G7b: half the
// trials draw random knobs (min_spine 1 .. 15, graft_cap 0 .. 16, exact_chain_gain, sharp_cont; 1/40 out of range =>
// InvalidArgument), `force` != nullptr pins them (T22 grid); parent.score >= child.score on every edge of the no-graft
// tree; out_graft_nodes == the model's graft node count (untouched on error); graft_cap 0 => the no-graft tree.
bool t20_adaptive32_impl(const BIn& in, const mg::MgAdaptiveTreeParams* force, std::string* why) {
    prop::Rng      r(in.seed);
    const uint32_t vocab = r.chance(1, 4) ? uint32_t(r.range(2, 8)) : uint32_t(r.range(8, 5000));
    const uint32_t k     = r.chance(1, 3) ? kMgTreeMaxDraft : uint32_t(r.range(0, kMgTreeMaxDraft));
    int32_t        hist  = r.chance(1, 8) ? 0 : int32_t(r.below(1u << 20));
    if (r.chance(1, 10)) hist = int32_t(INT32_MAX) - int32_t(r.range(10, 16));  // around the hist + 15 boundary
    int32_t draft[kMgTreeMaxDraft] = {};
    int32_t a1[kMgTreeMaxDraft]    = {};
    int32_t a2[kMgTreeMaxDraft]    = {};
    int32_t a3[kMgTreeMaxDraft]    = {};
    float   pr[kMgTreeMaxDraft]    = {};
    float   ap[kMgTreeMaxDraft]    = {};
    auto    pick_alt = [&](int32_t d, int32_t prev1, int32_t prev2) -> int32_t {
        switch (r.below(9)) {
            case 0: return -1 - int32_t(r.below(3));
            case 1: return int32_t(vocab) + int32_t(r.below(3));
            case 2: return d;
            case 3: return prev1;
            case 4: return prev2;
            default: return int32_t(r.below(vocab));
        }
    };
    const bool clean   = r.chance(1, 4) && vocab >= 8u;  // all-valid distinct candidates
    const int  pmode   = int(r.below(4));                // 0 random, 1 uncertain, 2 confident, 3 mixed + specials
    for (uint32_t i = 0; i < k; ++i) {
        switch (pmode) {
            case 1: pr[i] = 0.15f + float(r.below(200)) / 1000.0f; break;
            case 2: pr[i] = 0.90f + float(r.below(100)) / 1000.0f; break;
            case 3: pr[i] = rand_prob(r); break;
            default: pr[i] = float(r.below(1001)) / 1000.0f; break;
        }
        ap[i] = r.chance(1, 3) ? rand_prob(r) : (1.0f - std::min(1.0f, std::max(0.0f, pr[i]))) * 0.6f;
        if (clean) {
            draft[i] = int32_t(r.below(vocab / 4u) * 4u);
            a1[i]    = draft[i] + 1;
            a2[i]    = draft[i] + 2;
            a3[i]    = draft[i] + 3;
            continue;
        }
        draft[i] = int32_t(r.below(vocab));
        a1[i]    = pick_alt(draft[i], draft[i], draft[i]);
        a2[i]    = pick_alt(draft[i], a1[i], draft[i]);
        a3[i]    = pick_alt(draft[i], a1[i], a2[i]);
    }
    int32_t anchor = int32_t(r.below(vocab));
    bool    bad    = false;
    if (r.chance(1, 30)) {
        anchor = int32_t(vocab);
        bad    = true;
    }
    if (k > 0u && r.chance(1, 30)) {
        draft[r.below(k)] = -1;
        bad               = true;
    }
    const int32_t* p1  = r.chance(1, 6) ? nullptr : a1;
    const int32_t* p2  = r.chance(1, 6) ? nullptr : a2;
    const int32_t* p3  = r.chance(1, 6) ? nullptr : a3;
    const float*   pp  = r.chance(1, 8) ? nullptr : pr;
    const float*   app = r.chance(1, 8) ? nullptr : ap;

    // grafts (storage filled first; records point into it)
    uint32_t ng = uint32_t(r.range(0, mg::kMgMaxSuffixGrafts));
    if (r.chance(1, 25)) ng = mg::kMgMaxSuffixGrafts + 1u;
    std::vector<std::vector<int32_t>> gstore(ng);
    std::vector<MgSuffixGraft>        gr(ng);
    for (uint32_t g = 0; g < ng; ++g) {
        int32_t md = r.chance(1, 2) ? 0 : int32_t(r.range(0, k));  // the engine always grafts below the anchor
        if (r.chance(1, 15)) md = r.chance(1, 2) ? -1 : int32_t(k) + 1;
        const uint32_t len    = uint32_t(r.range(0, 20));
        const uint32_t follow = uint32_t(r.range(0, len));  // echo the chain first (find_child reuse / adoption)
        for (uint32_t j = 0; j < len; ++j) {
            const int64_t d = int64_t(md) + int64_t(j);
            if (j < follow && d >= 0 && d < int64_t(k)) {
                gstore[g].push_back(draft[d]);
                continue;
            }
            switch (r.below(7)) {
                case 0: gstore[g].push_back(int32_t(vocab) + int32_t(r.below(2))); break;  // out of vocab: stop
                case 1: gstore[g].push_back(k > 0u ? a1[r.below(k)] : 0); break;            // hedge echo
                case 2: gstore[g].push_back(k > 0u ? draft[r.below(k)] : 0); break;
                default: gstore[g].push_back(int32_t(r.below(vocab))); break;
            }
        }
        gr[g].match_depth = md;
        gr[g].len         = len;
    }
    for (uint32_t g = 0; g < ng; ++g) gr[g].ids = r.chance(1, 20) ? nullptr : gstore[g].data();
    const MgSuffixGraft* gp = (ng > 0u && r.chance(1, 25)) ? nullptr : (ng > 0u ? gr.data() : nullptr);
    if (ng > 0u && gp == nullptr) bad = true;
    if (ng > mg::kMgMaxSuffixGrafts) bad = true;

    uint32_t cap = r.chance(1, 4) ? 31u : uint32_t(r.range(1, kMgTreeMaxNodes));
    if (r.chance(1, 40)) cap = kMgTreeMaxNodes + 1u;
    if (cap < 1u + k || cap > kMgTreeMaxNodes) bad = true;
    if (int64_t(hist) + int64_t(ng > 0u ? kMgTreeMaxDraft : k) > int64_t(INT32_MAX)) bad = true;

    mg::MgTreeBuildOptions opt;
    opt.vocab     = vocab;
    opt.max_nodes = cap;
    opt.comb31_v2 = int8_t(int(r.below(3)) - 1);  // ignored by adaptive32
    // Wave G7b knobs (drawn last: the inputs above keep their pre-G7b streams per seed)
    mg::MgAdaptiveTreeParams kp{};
    if (force != nullptr) {
        kp = *force;
    } else if (r.chance(1, 2)) {
        kp.min_spine        = uint32_t(r.range(1, kMgTreeMaxDraft));
        kp.graft_cap        = uint32_t(r.range(0, mg::kMgAdaptiveMaxGraftCap));
        kp.exact_chain_gain = r.chance(1, 2);
        kp.sharp_cont       = r.chance(1, 2);
        if (r.chance(1, 40)) {
            switch (r.below(3)) {
                case 0: kp.min_spine = 0u; break;
                case 1: kp.min_spine = kMgTreeMaxDraft + 1u + uint32_t(r.below(100)); break;
                default: kp.graft_cap = mg::kMgAdaptiveMaxGraftCap + 1u + uint32_t(r.below(100)); break;
            }
        }
    }
    opt.adaptive = kp;
    if (kp.min_spine < 1u || kp.min_spine > kMgTreeMaxDraft || kp.graft_cap > mg::kMgAdaptiveMaxGraftCap) bad = true;
    MgSpecTree t{};
    t.n_nodes      = 0xABCDu;
    uint32_t gn    = 0xBEEFu;
    const Status s = mg::mg_tree_build_adaptive32(anchor, draft, k, pp, p1, app, p2, p3, gp, ng, hist, &t, opt, &gn);
    if (bad) {
        if (s.code != ErrorCode::InvalidArgument || t.n_nodes != 0xABCDu || gn != 0xBEEFu)
            return *why = "invalid input accepted / out touched", false;
        return true;
    }
    if (!s.ok()) return *why = "build failed: " + s.message, false;

    uint32_t   n_graft = 0;
    const auto want    = adaptive32_model(anchor, draft, k, pp, p1, app, p2, p3, gp, ng, vocab, cap, kp, &n_graft);
    if (gn != n_graft)
        return *why = "out_graft_nodes " + std::to_string(gn) + " != model " + std::to_string(n_graft), false;
    if (t.n_nodes != uint32_t(want.size()))
        return *why = "n " + std::to_string(t.n_nodes) + " != model " + std::to_string(want.size()), false;
    for (uint32_t c = 0; c < t.n_nodes; ++c)
        if (t.parent[c] != want[c].parent || t.ids[c] != want[c].id || t.alt_of[c] != want[c].alt_of ||
            t.prob[c] != want[c].prob)
            return *why = "node " + std::to_string(c) + " != best-first model", false;
    if (!check_tree_common(t, hist, cap, why)) return false;
    if (t.max_depth > kMgTreeMaxDraft) return *why = "depth > 15", false;
    for (uint32_t c = t.n_nodes; c < kMgTreeMaxNodes; ++c)
        if (t.ids[c] != -1 || t.parent[c] != -1 || t.depth[c] != -1 || t.pos[c] != -1 || t.ancestor_mask[c] != 0ull ||
            t.alt_of[c] != -1 || t.prob[c] != 0.0f)
            return *why = "unused row " + std::to_string(c) + " not padded", false;
    const uint32_t sp = std::min<uint32_t>(k, kp.min_spine);
    for (uint32_t i = 0; i < sp; ++i)
        if (t.ids[i + 1u] != draft[i] || t.parent[i + 1u] != int32_t(i) || t.prob[i + 1u] != 1.0f)
            return *why = "spine != draft", false;
    uint32_t extra = 0;
    for (uint32_t c = 0; c < t.n_nodes; ++c) extra += is_adaptive_candidate(t, c, draft, k, p1, p2, p3) ? 0u : 1u;
    if (extra > kp.graft_cap || extra > n_graft) return *why = "non-candidate nodes beyond the grafts", false;

    MgSpecTree   z{};  // the no-graft tree
    const Status sz = mg::mg_tree_build_adaptive32(anchor, draft, k, pp, p1, app, p2, p3, nullptr, 0, hist, &z, opt);
    if (!sz.ok()) return *why = "no-graft build failed", false;
    // expected-gain monotonicity: every child scores <= its parent (anchor / spine 1.0f) — with exact_chain_gain the
    // chain child surv(i) * p(i) and every hedge below it surv(i + 1) * a share the bitwise-equal surv(i + 1).
    for (uint32_t c = 1; c < z.n_nodes; ++c)
        if (!(z.prob[z.parent[c]] >= z.prob[c]))
            return *why = "child " + std::to_string(c) + " scores above its parent", false;
    if (n_graft == 0u) {
        if (!same_tree(t, z)) return *why = "no graft node landed but != the no-graft tree", false;
        for (uint32_t c = sp + 2u; c < t.n_nodes; ++c)
            if (!(t.prob[c] <= t.prob[c - 1u])) return *why = "queue order: prob increases at " + std::to_string(c), false;
    }
    if (cap < kMgTreeMaxNodes) {  // budget prefix: the no-graft tree at R is the first R nodes of the one at R + 1
        mg::MgTreeBuildOptions o1 = opt;
        o1.max_nodes              = cap + 1u;
        MgSpecTree z1{};
        if (!mg::mg_tree_build_adaptive32(anchor, draft, k, pp, p1, app, p2, p3, nullptr, 0, hist, &z1, o1).ok() ||
            z1.n_nodes < z.n_nodes)
            return *why = "R + 1 build", false;
        for (uint32_t c = 0; c < z.n_nodes; ++c)
            if (z1.parent[c] != z.parent[c] || z1.ids[c] != z.ids[c] || z1.alt_of[c] != z.alt_of[c] ||
                z1.prob[c] != z.prob[c])
                return *why = "R tree is not a prefix of the R + 1 tree", false;
    }
    MgSpecTree t2{};
    if (!mg::mg_tree_build_adaptive32(anchor, draft, k, pp, p1, app, p2, p3, gp, ng, hist, &t2, opt).ok() ||
        !same_tree(t, t2))
        return *why = "non-deterministic", false;
    if (kp.graft_cap == 0u && !same_tree(t, z)) return *why = "graft_cap 0 != the no-graft tree", false;
    return true;
}

bool t20_adaptive32(const BIn& in, std::string* why) { return t20_adaptive32_impl(in, nullptr, why); }

// T22 (Wave G7b): the FULL knob grid — exact_chain_gain x sharp_cont x min_spine 1 .. 15 x graft_cap 0 .. 16 (1020
// combos) — on 12 fixed seeds of the T20 generator (all T20 checks per combo, incl. the best-first model and
// parent.score >= child.score); out-of-range knobs (min_spine 0 / 16, graft_cap 17) rejected.
bool t22_adaptive32_knob_grid() {
    bool        ok     = true;
    uint64_t    combos = 0;
    std::string why;
    for (uint64_t si = 0; si < 12u && ok; ++si) {
        BIn in;
        in.seed = 0x67B0000ull + si * 0x9E3779B97F4A7C15ull;
        for (uint32_t e = 0; e < 2u && ok; ++e)
            for (uint32_t sh = 0; sh < 2u && ok; ++sh)
                for (uint32_t ms = 1; ms <= kMgTreeMaxDraft && ok; ++ms)
                    for (uint32_t gc = 0; gc <= mg::kMgAdaptiveMaxGraftCap && ok; ++gc) {
                        mg::MgAdaptiveTreeParams P{};
                        P.min_spine        = ms;
                        P.graft_cap        = gc;
                        P.exact_chain_gain = e != 0u;
                        P.sharp_cont       = sh != 0u;
                        ++combos;
                        if (!t20_adaptive32_impl(in, &P, &why)) {
                            ok = false;
                            std::printf("  seed %llu spine %u graft %u exact %u sharp %u: %s\n",
                                        static_cast<unsigned long long>(in.seed), ms, gc, e, sh, why.c_str());
                        }
                    }
    }
    {  // out of range => InvalidArgument with *out untouched (on a valid tree input)
        int32_t draft[4] = {1, 2, 3, 4};
        for (uint32_t bad = 0; bad < 3u; ++bad) {
            mg::MgTreeBuildOptions o;
            o.vocab     = 100u;
            o.max_nodes = 31u;
            if (bad == 0u) o.adaptive.min_spine = 0u;
            if (bad == 1u) o.adaptive.min_spine = kMgTreeMaxDraft + 1u;
            if (bad == 2u) o.adaptive.graft_cap = mg::kMgAdaptiveMaxGraftCap + 1u;
            MgSpecTree t{};
            t.n_nodes      = 0xABCDu;
            const Status s = mg::mg_tree_build_adaptive32(0, draft, 4, nullptr, nullptr, nullptr, nullptr, nullptr,
                                                          nullptr, 0, 0, &t, o);
            if (s.code != ErrorCode::InvalidArgument || t.n_nodes != 0xABCDu) {
                ok = false;
                std::printf("  out-of-range knob %u accepted\n", bad);
            }
        }
    }
    std::printf("[prop] %s T22 adaptive32 knob grid (exact x sharp x spine 1..15 x graft 0..16, %llu builds) == "
                "best-first model, parent.score >= child.score, out-of-range rejected\n",
                ok ? "PASS" : "FAIL", static_cast<unsigned long long>(combos));
    return ok;
}

bool t20_adaptive32_greedy(const GreedyIn& in, std::string* why) { return comb_greedy(in, why, CombMode::Adaptive32); }

// Wave G6b: adaptive32 default OFF; opt-in STATOR_MG_ADAPTIVE_TREE32, kill switch STATOR_NO_MG_ADAPTIVE_TREE32 wins;
// independent of STATOR_MG_HYBRID_TREE_V2 in both directions.
bool t21_adaptive32_env() {
    const char* const names[3] = {mg::kMgAdaptiveTree32Env, mg::kMgNoAdaptiveTree32Env, mg::kMgHybridTreeV2Env};
    bool              had[3]   = {};
    std::string       saved[3];
    for (uint32_t i = 0; i < 3u; ++i) {
        const char* v = std::getenv(names[i]);
        had[i]        = v != nullptr;
        saved[i]      = had[i] ? v : "";
    }
    struct Case {
        const char* on;   // STATOR_MG_ADAPTIVE_TREE32 (nullptr => unset)
        const char* off;  // STATOR_NO_MG_ADAPTIVE_TREE32 (nullptr => unset)
        const char* h2;   // STATOR_MG_HYBRID_TREE_V2 (nullptr => unset)
        bool        want;
    };
    static const Case kCases[] = {
        {nullptr, nullptr, nullptr, true},  {"", nullptr, nullptr, true},    {"0", nullptr, nullptr, false},
        {"1", nullptr, nullptr, true},      {"yes", nullptr, nullptr, true}, {"1", "", nullptr, true},
        {"1", "0", nullptr, true},          {"1", "1", nullptr, false},      {"yes", "yes", nullptr, false},
        {nullptr, "1", nullptr, false},     {nullptr, nullptr, "1", true},   {"1", nullptr, "1", true},
        {"1", "1", "1", false},             {"0", nullptr, "1", false},
    };
    bool ok = std::strcmp(mg::kMgAdaptiveTree32Env, "STATOR_MG_ADAPTIVE_TREE32") == 0 &&
              std::strcmp(mg::kMgNoAdaptiveTree32Env, "STATOR_NO_MG_ADAPTIVE_TREE32") == 0;
    for (const Case& c : kCases) {
        set_env(mg::kMgAdaptiveTree32Env, c.on);
        set_env(mg::kMgNoAdaptiveTree32Env, c.off);
        set_env(mg::kMgHybridTreeV2Env, c.h2);
        const bool got = mg::mg_adaptive_tree32_enabled();
        if (got != c.want || mg::mg_hybrid_tree_v2_enabled() != (c.h2 != nullptr)) {
            ok = false;
            std::printf("  adaptive32='%s' kill='%s' hybrid_v2='%s' -> %d (want %d)\n", c.on != nullptr ? c.on : "<unset>",
                        c.off != nullptr ? c.off : "<unset>", c.h2 != nullptr ? c.h2 : "<unset>", got ? 1 : 0,
                        c.want ? 1 : 0);
        }
    }
    for (uint32_t i = 0; i < 3u; ++i) set_env(names[i], had[i] ? saved[i].c_str() : nullptr);
    std::printf("[prop] %s T21 adaptive32 default ON (Wave G10), %s=0 disables, kill switch %s, independent of %s\n",
                ok ? "PASS" : "FAIL", mg::kMgAdaptiveTree32Env, mg::kMgNoAdaptiveTree32Env, mg::kMgHybridTreeV2Env);
    return ok;
}

// T23 (Wave G7b): adaptive32 knob parsing. mg_adaptive_parse_knob: random decimal integers (signs, leading zeros,
// huge magnitudes) == clamp(v, lo, hi); garbage / empty / nullptr => dflt. mg_adaptive_tree_params_from_env: unset =>
// 4 / 6 / off / off, set values parsed / clamped, flags "" / "0" off, anything else on.
bool t23_adaptive32_knob_env() {
    bool      ok = true;
    prop::Rng r(0x67B23ull);
    for (uint32_t it = 0; it < 4000u; ++it) {
        const uint32_t lo   = uint32_t(r.range(0, 20));
        const uint32_t hi   = lo + uint32_t(r.range(0, 20));
        const uint32_t dflt = uint32_t(r.range(lo, hi));
        std::string    s;
        int64_t        want = 0;
        bool           num  = true;
        switch (r.below(6)) {
            case 0: {  // huge magnitude (strtoll saturates)
                const bool neg = r.chance(1, 2);
                s              = std::string(neg ? "-" : "") + "123456789012345678901234567890";
                want           = neg ? int64_t(lo) : int64_t(hi);
                break;
            }
            case 1: {  // garbage / trailing junk / empty
                static const char* const kBad[] = {"", "x", "1x", "1 ", " ", "+", "-", "0x10", "1.5", "--1"};
                s   = kBad[r.below(10)];
                num = false;
                break;
            }
            default: {
                const int64_t v = int64_t(r.range(0, 60)) - 20;
                s               = (v >= 0 && r.chance(1, 4) ? "+" : "") + std::string(r.chance(1, 4) ? "00" : "");
                if (v < 0) s = "-" + std::string(r.chance(1, 4) ? "00" : "") + std::to_string(-v);
                else s += std::to_string(v);
                want = std::min<int64_t>(std::max<int64_t>(v, int64_t(lo)), int64_t(hi));
                break;
            }
        }
        const uint32_t got = mg::mg_adaptive_parse_knob(s.c_str(), lo, hi, dflt);
        const uint32_t exp = num ? uint32_t(want) : dflt;
        if (got != exp) {
            ok = false;
            std::printf("  parse('%s', %u, %u, %u) = %u (want %u)\n", s.c_str(), lo, hi, dflt, got, exp);
            break;
        }
    }
    ok = ok && mg::mg_adaptive_parse_knob(nullptr, 1u, 15u, 4u) == 4u;

    const char* const names[4] = {mg::kMgAdapMinSpineEnv, mg::kMgAdapGraftCapEnv, mg::kMgAdapExactChainEnv,
                                  mg::kMgAdapSharpContEnv};
    bool              had[4]   = {};
    std::string       saved[4];
    for (uint32_t i = 0; i < 4u; ++i) {
        const char* v = std::getenv(names[i]);
        had[i]        = v != nullptr;
        saved[i]      = had[i] ? v : "";
    }
    struct Case {
        const char* spine;
        const char* graft;
        const char* exact;
        const char* sharp;
        uint32_t    w_spine, w_graft;
        bool        w_exact, w_sharp;
    };
    static const Case kCases[] = {
        {nullptr, nullptr, nullptr, nullptr, 4u, 6u, false, false}, {"", "", "", "", 4u, 6u, false, false},
        {"2", "0", "1", "1", 2u, 0u, true, true},                   {"0", "-1", "0", "0", 1u, 0u, false, false},
        {"15", "16", "yes", nullptr, 15u, 16u, true, false},        {"16", "17", nullptr, "on", 15u, 16u, false, true},
        {"x", "6x", "", "0", 4u, 6u, false, false},                 {"+7", "003", "true", "false", 7u, 3u, true, true},
    };
    for (const Case& c : kCases) {
        set_env(names[0], c.spine);
        set_env(names[1], c.graft);
        set_env(names[2], c.exact);
        set_env(names[3], c.sharp);
        const mg::MgAdaptiveTreeParams p = mg::mg_adaptive_tree_params_from_env();
        if (p.min_spine != c.w_spine || p.graft_cap != c.w_graft || p.exact_chain_gain != c.w_exact ||
            p.sharp_cont != c.w_sharp) {
            ok = false;
            std::printf("  env spine='%s' graft='%s' exact='%s' sharp='%s' -> %u %u %d %d\n",
                        c.spine != nullptr ? c.spine : "<unset>", c.graft != nullptr ? c.graft : "<unset>",
                        c.exact != nullptr ? c.exact : "<unset>", c.sharp != nullptr ? c.sharp : "<unset>", p.min_spine,
                        p.graft_cap, int(p.exact_chain_gain), int(p.sharp_cont));
        }
    }
    for (uint32_t i = 0; i < 4u; ++i) set_env(names[i], had[i] ? saved[i].c_str() : nullptr);
    const mg::MgAdaptiveTreeParams d{};
    ok = ok && d.min_spine == mg::kMgAdaptiveMinSpine && d.graft_cap == mg::kMgAdaptiveGraftCap && !d.exact_chain_gain &&
         !d.sharp_cont && std::strcmp(mg::kMgAdapMinSpineEnv, "STATOR_MG_ADAP_MIN_SPINE") == 0 &&
         std::strcmp(mg::kMgAdapGraftCapEnv, "STATOR_MG_ADAP_GRAFT_CAP") == 0 &&
         std::strcmp(mg::kMgAdapExactChainEnv, "STATOR_MG_ADAP_EXACT_CHAIN") == 0 &&
         std::strcmp(mg::kMgAdapSharpContEnv, "STATOR_MG_ADAP_SHARP_CONT") == 0;
    std::printf("[prop] %s T23 adaptive32 knobs: parser clamp / garbage => default, %s / %s / %s / %s\n",
                ok ? "PASS" : "FAIL", mg::kMgAdapMinSpineEnv, mg::kMgAdapGraftCapEnv, mg::kMgAdapExactChainEnv,
                mg::kMgAdapSharpContEnv);
    return ok;
}

bool cpu_props(const prop::Config& cfg) {
    bool all = true;
    auto gen = [](prop::Rng& r) {
        BIn in;
        in.seed = r.next_u64();
        return in;
    };
    all = prop::check<BIn>("T1 tree builder invariants", cfg, gen, t1_builder, show_b) && all;
    all = prop::check<BIn>("T2 key range == 1-row decode range, ancestors == parent walk", cfg, gen, t2_key_range,
                           show_b) &&
          all;
    all = prop::check<GreedyIn>(
              "T3 T=0 tree decode == plain AR greedy (stops, max_tokens)", cfg,
              [](prop::Rng& r) {
                  GreedyIn in;
                  in.seed = r.next_u64();
                  return in;
              },
              t3_greedy, [](const GreedyIn& in) { return fmt_u("seed", in.seed); }) &&
          all;
    all = prop::check<BIn>("T4 greedy acceptance invariants (general trees)", cfg, gen, t4_accept, show_b) && all;
    all = t5_env() && all;
    all = prop::check<BIn>("T6 general tree builder invariants + rejections", cfg, gen, t6_build_general, show_b) && all;
    all = prop::check<GreedyIn>(
              "T7 T=0 general branching tree decode (depth 2/3/4/15) == plain AR greedy, path[j] >= j", cfg,
              [](prop::Rng& r) {
                  GreedyIn in;
                  in.seed = r.next_u64();
                  return in;
              },
              t7_general_greedy, [](const GreedyIn& in) { return fmt_u("seed", in.seed); }) &&
          all;
    all = t8_smart_env() && all;
    all = t9_tree_nodes_env() && all;
    all = t10_comb_shapes() && all;
    all = prop::check<BIn>("T10 comb64 builder == tier model (R 64/60/45/31/16/random, dups, null tiers) + rejections",
                           cfg, gen, t10_comb64, show_b) &&
          all;
    all = prop::check<GreedyIn>(
              "T11 T=0 comb64 decode (#2 hedges, depth-2 continuations, #3/#4) == plain AR greedy, path[j] >= j", cfg,
              [](prop::Rng& r) {
                  GreedyIn in;
                  in.seed = r.next_u64();
                  return in;
              },
              t11_comb_greedy, [](const GreedyIn& in) { return fmt_u("seed", in.seed); }) &&
          all;
    {
        prop::Config c500 = cfg;
        c500.trials       = std::max<uint32_t>(cfg.trials, 500u);  // >= 500 seeds for the deeper-tree builders
        all               = t12_chain_deterministic() && all;
        all = prop::check<BIn>("T12 chain64 random k = 0..63: shape, masks, greedy accept, commit", c500, gen,
                               t12_chain_random, show_b) &&
              all;
        all = t13_hybrid_deterministic() && all;
        all = prop::check<BIn>("T13 hybrid64 invariants (topological, unique siblings, depth <= 63, budget, grafts)", c500,
                               gen, t13_hybrid_random, show_b) &&
              all;
        all = prop::check<GreedyIn>(
                  "T14 T=0 hybrid64 decode (chains to depth 63, hedges, grafts) == plain AR greedy", c500,
                  [](prop::Rng& r) {
                      GreedyIn in;
                      in.seed = r.next_u64();
                      return in;
                  },
                  t14_hybrid_greedy, [](const GreedyIn& in) { return fmt_u("seed", in.seed); }) &&
              all;
        all = t15_hybrid_env() && all;
        all = t16_comb_v2_shapes() && all;
        all = prop::check<BIn>("T16 comb64 v2 (R 17..64, k 0..15) == priority model, invariants, v1 when off / out of "
                               "range, budget prefix",
                               c500, gen, t16_comb_v2, show_b) &&
              all;
        all = prop::check<GreedyIn>(
                  "T16b T=0 comb64 v2 decode (R 17..64: shallow #2 / continuations / #3 / #4) == plain AR greedy", c500,
                  [](prop::Rng& r) {
                      GreedyIn in;
                      in.seed = r.next_u64();
                      return in;
                  },
                  t16_comb_v2_greedy, [](const GreedyIn& in) { return fmt_u("seed", in.seed); }) &&
              all;
        all = t17_comb_v2_env() && all;
        all = t18_hybrid_v2_shapes() && all;
        all = prop::check<BIn>("T18 hybrid_v2 (R 1..65, k 0..15, 0..5 grafts) == model, invariants, comb31_v2 without "
                               "grafts, <= 6 graft nodes, core intact, rejections",
                               c500, gen, t18_hybrid_v2, show_b) &&
              all;
        all = prop::check<GreedyIn>(
                  "T18b T=0 hybrid_v2 decode (comb31_v2 core + oracle suffix grafts + tail) == plain AR greedy", c500,
                  [](prop::Rng& r) {
                      GreedyIn in;
                      in.seed = r.next_u64();
                      return in;
                  },
                  t18_hybrid_v2_greedy, [](const GreedyIn& in) { return fmt_u("seed", in.seed); }) &&
              all;
        all = t19_hybrid_v2_env() && all;
        all = prop::check<BIn>("T20 adaptive32 (R 1..65, k 0..15, random probs, 0..5 grafts) == best-first model, "
                               "invariants, spine, <= 6 graft nodes, no-graft fallback, queue order, budget prefix, "
                               "rejections",
                               c500, gen, t20_adaptive32, show_b) &&
              all;
        all = prop::check<GreedyIn>(
                  "T20b T=0 adaptive32 decode (spine + expected-gain queue + oracle suffix grafts) == plain AR greedy",
                  c500,
                  [](prop::Rng& r) {
                      GreedyIn in;
                      in.seed = r.next_u64();
                      return in;
                  },
                  t20_adaptive32_greedy, [](const GreedyIn& in) { return fmt_u("seed", in.seed); }) &&
              all;
        all = t21_adaptive32_env() && all;
        all = t22_adaptive32_knob_grid() && all;
        all = t23_adaptive32_knob_env() && all;
        // Wave G13 Lane D2: entropy-adaptive R=16/R=32 budget selector.
        all = prop::check<BIn>(
                  "T24 adaptive R=16/32 budget selector (monotonicity, peaked->16, diffuse->32, determinism, NaN)",
                  c500,
                  [](prop::Rng& r) {
                      BIn in;
                      in.seed = r.next_u64();
                      return in;
                  },
                  [](const BIn& in, std::string* why) {
                      prop::Rng r(in.seed);
                      float     p[kMgTreeMaxDraft]  = {};
                      float     a2[kMgTreeMaxDraft] = {};
                      const bool use_p  = r.chance(4, 5);
                      const bool use_a2 = r.chance(4, 5);
                      const uint32_t k  = uint32_t(r.range(0, kMgTreeMaxDraft));
                      for (uint32_t i = 0; i < k; ++i) {
                          const uint32_t kind = uint32_t(r.below(10));
                          if (kind == 0u) p[i] = NAN;
                          else if (kind == 1u) p[i] = -0.25f;
                          else if (kind == 2u) p[i] = 1.5f;
                          else p[i] = float(r.below(1001)) / 1000.0f;
                          const uint32_t ak = uint32_t(r.below(10));
                          if (ak == 0u) a2[i] = NAN;
                          else if (ak == 1u) a2[i] = -0.1f;
                          else if (ak == 2u) a2[i] = 1.2f;
                          else a2[i] = float(r.below(1001)) / 1000.0f;
                      }
                      mg::MgAdaptiveTreeParams params{};
                      params.min_spine        = uint32_t(r.range(1, kMgTreeMaxDraft));
                      params.exact_chain_gain = r.chance(1, 2);
                      params.sharp_cont       = r.chance(1, 2);
                      mg::MgAdaptiveBudgetCfg cfg{};
                      cfg.t16_ms = r.chance(1, 10) ? NAN : 49.0f;
                      cfg.t32_ms = r.chance(1, 10) ? -1.0f : 54.0f;
                      float e16 = -1.0f, e32 = -1.0f, e16b = -1.0f, e32b = -1.0f;
                      const uint32_t b1 = mg::mg_select_adaptive_tree_budget(
                          k, use_p ? p : nullptr, use_a2 ? a2 : nullptr, 32u, params, cfg, &e16, &e32);
                      const uint32_t b2 = mg::mg_select_adaptive_tree_budget(
                          k, use_p ? p : nullptr, use_a2 ? a2 : nullptr, 32u, params, cfg, &e16b, &e32b);
                      if (b1 != b2 || std::memcmp(&e16, &e16b, 4) != 0 || std::memcmp(&e32, &e32b, 4) != 0)
                          return *why = "non-deterministic budget or expected gain", false;
                      if (b1 != 16u && b1 != 32u) return *why = "budget must be 16 or 32", false;
                      if (!std::isfinite(e16) || !std::isfinite(e32))
                          return *why = "non-finite expected gain", false;
                      if (e32 + 1e-6f < e16)
                          return *why = "monotonicity violated: E_32 < E_16", false;
                      // max_budget <= 16 returns max_budget verbatim
                      if (mg::mg_select_adaptive_tree_budget(k, p, a2, 16u, params, cfg) != 16u)
                          return *why = "max_budget 16 must return 16", false;
                      // Sharply peaked distribution => must select fast budget 16
                      float pe[kMgTreeMaxDraft], ae[kMgTreeMaxDraft];
                      for (uint32_t i = 0; i < kMgTreeMaxDraft; ++i) {
                          pe[i] = 0.98f;
                          ae[i] = 0.01f;
                      }
                      float pe16 = 0.0f, pe32 = 0.0f;
                      if (mg::mg_select_adaptive_tree_budget(kMgTreeMaxDraft, pe, ae, 32u, {}, {}, &pe16, &pe32) != 16u)
                          return *why = "sharply peaked probs must select budget 16", false;
                      // Moderate-uncertainty multi-depth branching (deep chain + valuable #2 hedges) => must select 32
                      float dp[kMgTreeMaxDraft], da[kMgTreeMaxDraft];
                      for (uint32_t i = 0; i < kMgTreeMaxDraft; ++i) {
                          dp[i] = 0.75f;
                          da[i] = 0.20f;
                      }
                      float de16 = 0.0f, de32 = 0.0f;
                      if (mg::mg_select_adaptive_tree_budget(kMgTreeMaxDraft, dp, da, 32u, {}, {}, &de16, &de32) != 32u)
                          return *why = "diffuse probs must select budget 32", false;
                      if (!(de32 > de16)) return *why = "diffuse E_32 must exceed E_16", false;
                      return true;
                  },
                  show_b) &&
              all;
        {
            const char* old_on  = std::getenv(mg::kMgAdaptiveR16Env);
            const char* old_no  = std::getenv(mg::kMgNoAdaptiveR16Env);
            const char* old_r16 = std::getenv(mg::kMgAdaptiveR16MsEnv);
            const char* old_r32 = std::getenv(mg::kMgAdaptiveR32MsEnv);
            std::string s_on  = old_on ? old_on : "";
            std::string s_no  = old_no ? old_no : "";
            std::string s_r16 = old_r16 ? old_r16 : "";
            std::string s_r32 = old_r32 ? old_r32 : "";
            ::unsetenv(mg::kMgAdaptiveR16Env);
            ::unsetenv(mg::kMgNoAdaptiveR16Env);
            ::unsetenv(mg::kMgAdaptiveR16MsEnv);
            ::unsetenv(mg::kMgAdaptiveR32MsEnv);
            bool ok = !mg::mg_adaptive_r16_enabled();  // default OFF (opt-in)
            auto c0 = mg::mg_adaptive_budget_cfg_from_env();
            ok = ok && c0.t16_ms == 50.6f && c0.t32_ms == 52.0f;
            ::setenv(mg::kMgAdaptiveR16Env, "1", 1);
            ok = ok && mg::mg_adaptive_r16_enabled();
            ::setenv(mg::kMgNoAdaptiveR16Env, "1", 1);
            ok = ok && !mg::mg_adaptive_r16_enabled();  // kill switch wins over opt-in
            ::setenv(mg::kMgAdaptiveR16MsEnv, "47.5", 1);
            ::setenv(mg::kMgAdaptiveR32MsEnv, "55.25", 1);
            auto c1 = mg::mg_adaptive_budget_cfg_from_env();
            ok = ok && c1.t16_ms == 47.5f && c1.t32_ms == 55.25f;
            ::setenv(mg::kMgAdaptiveR16MsEnv, "bad", 1);
            ::setenv(mg::kMgAdaptiveR32MsEnv, "-3.0", 1);
            auto c2 = mg::mg_adaptive_budget_cfg_from_env();
            ok = ok && c2.t16_ms == 50.6f && c2.t32_ms == 52.0f;
            if (old_on) ::setenv(mg::kMgAdaptiveR16Env, s_on.c_str(), 1);
            else ::unsetenv(mg::kMgAdaptiveR16Env);
            if (old_no) ::setenv(mg::kMgNoAdaptiveR16Env, s_no.c_str(), 1);
            else ::unsetenv(mg::kMgNoAdaptiveR16Env);
            if (old_r16) ::setenv(mg::kMgAdaptiveR16MsEnv, s_r16.c_str(), 1);
            else ::unsetenv(mg::kMgAdaptiveR16MsEnv);
            if (old_r32) ::setenv(mg::kMgAdaptiveR32MsEnv, s_r32.c_str(), 1);
            else ::unsetenv(mg::kMgAdaptiveR32MsEnv);
            std::printf("[prop] %s T25 adaptive R=16/32 env flags & step-time overrides\n", ok ? "PASS" : "FAIL");
            all = ok && all;
        }
    }
    return all;
}

// =====================================================================================================================
// GPU harness (== prop_mg_kernels.cpp)
// =====================================================================================================================
struct Ctx {
    std::unique_ptr<CudaDevice> dev;
    std::unique_ptr<CudaStream> s;
};
Ctx* g_ctx = nullptr;

cudaStream_t st() { return static_cast<cudaStream_t>(g_ctx->s->raw_stream()); }

struct HBuf {
    CudaBuffer cb;
    uint64_t   bytes = 0;
    template <typename T> T* h() const { return static_cast<T*>(cb.host_ptr); }
    template <typename T> T* d() const { return reinterpret_cast<T*>(static_cast<uintptr_t>(cb.dev_addr)); }
};

bool alloc(uint64_t bytes, HBuf* out) {
    const uint64_t b = std::max<uint64_t>(bytes, 16u);
    const Status   s = g_ctx->dev->alloc_managed((b + 255u) / 256u * 256u, 256, &out->cb);
    if (!s.ok() || out->cb.host_ptr == nullptr || out->cb.dev_addr == 0u) return false;
    out->bytes = b;
    std::memset(out->cb.host_ptr, 0, size_t(out->cb.size));
    return true;
}

uint16_t f2bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t((u >> 16) | 0x40u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}
float gauss(prop::Rng& r) {
    const double u1 = (double(r.next_u64() >> 11) + 1.0) / 9007199254740993.0;
    const double u2 = double(r.next_u64() >> 11) / 9007199254740992.0;
    return float(std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2));
}
void fill_bf16(uint16_t* p, uint64_t n, prop::Rng& r, float scale) {
    for (uint64_t i = 0; i < n; ++i) p[i] = f2bf(gauss(r) * scale);
}

bool sync(std::string* why) {
    const Status s = g_ctx->s->synchronize();
    if (!s.ok()) *why = "synchronize: " + s.message;
    return s.ok();
}
bool ok_or(const Status& s, std::string* why) {
    if (!s.ok()) *why = s.message;
    return s.ok();
}

struct GIn {
    uint64_t seed = 0;
    uint32_t a = 0, b = 0, c = 0, d = 0, e = 0, f = 0;
};
std::string show_g(const GIn& in) {
    return fmt_u("seed", in.seed) + fmt_u("a", in.a) + fmt_u("b", in.b) + fmt_u("c", in.c) + fmt_u("d", in.d) +
           fmt_u("e", in.e) + fmt_u("f", in.f);
}

// Random comb64 tree (vocab 1000): k drafts, #2 / #3 / #4 tiers with some invalid / duplicate ids, budget R.
MgSpecTree comb_tree(prop::Rng& r, int32_t hist, uint32_t max_nodes) {
    const uint32_t k = r.chance(1, 2) ? std::min<uint32_t>(kMgTreeMaxDraft, max_nodes - 1u)
                                      : uint32_t(r.range(0, std::min<uint32_t>(kMgTreeMaxDraft, max_nodes - 1u)));
    int32_t draft[kMgTreeMaxDraft] = {};
    int32_t a1[kMgTreeMaxDraft]    = {};
    int32_t a2[kMgTreeMaxDraft]    = {};
    int32_t a3[kMgTreeMaxDraft]    = {};
    for (uint32_t i = 0; i < k; ++i) {
        draft[i] = int32_t(r.below(1000));
        a1[i]    = r.chance(1, 8) ? draft[i] : int32_t(r.below(1000));
        a2[i]    = r.chance(1, 8) ? a1[i] : int32_t(r.below(1000));
        a3[i]    = r.chance(1, 8) ? -1 : int32_t(r.below(1000));
    }
    mg::MgTreeBuildOptions opt;
    opt.vocab     = 1000;
    opt.max_nodes = max_nodes;
    MgSpecTree   t{};
    const Status s = mg::mg_tree_build_comb64(int32_t(r.below(1000)), draft, k, a1, a2, a3, hist, &t, opt);
    if (!s.ok()) std::fprintf(stderr, "comb_tree: unexpected %s\n", s.message.c_str());
    return t;
}

// Random tree for a GPU trial (builder, comb64 or general up to 64 rows) + padding rows.
MgSpecTree gpu_tree(prop::Rng& r, int32_t hist, bool general, uint32_t* rows) {
    static const uint32_t kR[] = {64u, 61u, 46u, 32u};
    MgSpecTree            t    = general ? general_tree(r, hist, kMgTreeMaxNodes, 1000, int32_t(kMgTreeMaxNodes) - 1)
                                 : r.chance(1, 2)
                                     ? comb_tree(r, hist, r.chance(1, 2) ? kR[r.below(4)]
                                                                         : uint32_t(r.range(1, kMgTreeMaxNodes)))
                                     : builder_tree(r, hist, uint32_t(r.range(1, kMgTreeMaxNodes)));
    *rows = std::min<uint32_t>(kMgTreeMaxNodes, t.n_nodes + uint32_t(r.below(3)));
    return t;
}

// Accepted path for the commit check: random targets that often follow a child, then optional n_commit noise.
MgTreeMetaDev commit_meta(prop::Rng& r, const MgSpecTree& t, uint32_t rows, int32_t* n_model) {
    int32_t tgt[kMgTreeMaxNodes] = {};
    for (uint32_t c = 0; c < t.n_nodes; ++c) {
        tgt[c] = int32_t(r.below(1000));
        std::vector<int32_t> ch;
        for (uint32_t d = 0; d < t.n_nodes; ++d)
            if (t.parent[d] == int32_t(c)) ch.push_back(int32_t(d));
        if (!ch.empty() && r.chance(3, 4)) tgt[c] = t.ids[r.pick(ch)];
    }
    MgTreeAccept acc;
    mg::mg_tree_accept_greedy(t, tgt, uint32_t(r.range(1, kMgTreeMaxEmit)), &acc, nullptr, 0u);
    MgTreeMetaDev m = t.meta;
    mg::mg_tree_meta_set_commit(&m, acc);
    switch (r.below(5)) {
        case 0: m.n_commit = int32_t(acc.n_emit) + int32_t(r.range(1, 3)); break;  // -1 entries => skipped
        case 1: m.n_commit = -int32_t(r.range(1, 3)); break;                       // nothing committed
        default: break;
    }
    *n_model = std::clamp<int32_t>(m.n_commit, 0, int32_t(rows));
    return m;
}

// G1: in.a kv heads, in.b G, in.c window, in.d ring_cap, in.e hist, in.f flags (split | general << 1).
bool g_swa_tree(const GIn& in, std::string* why) {
    prop::Rng      r(in.seed);
    const uint32_t kh = in.a, G = in.b, qh = kh * G, window = in.c, cap = in.d;
    const int32_t  hist  = int32_t(in.e);
    const bool     split = (in.f & 1u) != 0u;
    uint32_t       rows  = 0;
    MgSpecTree     t     = gpu_tree(r, hist, (in.f & 2u) != 0u, &rows);
    const uint32_t width = kh * mgk::kMgHeadDim;
    const uint64_t sq = uint64_t(qh) * mgk::kMgHeadDim, nq = uint64_t(rows) * sq, ns = uint64_t(rows) * width;
    const uint64_t nring = uint64_t(cap) * width;
    HBuf           q, ks, vs, kr, vr, kr2, vr2, o1, o2, part, meta;
    if (!alloc(nq * 2u, &q) || !alloc(ns * 2u, &ks) || !alloc(ns * 2u, &vs) || !alloc(nring * 2u, &kr) ||
        !alloc(nring * 2u, &vr) || !alloc(nring * 2u, &kr2) || !alloc(nring * 2u, &vr2) || !alloc(nq * 2u, &o1) ||
        !alloc(nq * 2u, &o2) || !alloc(mgk::mg_tree_attn_partial_bytes(rows, qh), &part) ||
        !alloc(sizeof(MgTreeMetaDev), &meta))
        return *why = "alloc", false;
    fill_bf16(q.h<uint16_t>(), nq, r, 2.0f);
    fill_bf16(ks.h<uint16_t>(), ns, r, 1.0f);
    fill_bf16(vs.h<uint16_t>(), ns, r, 1.0f);
    std::vector<uint16_t> ek(nring), ev(nring);
    fill_bf16(ek.data(), nring, r, 1.0f);
    fill_bf16(ev.data(), nring, r, 1.0f);
    std::memcpy(kr.h<uint8_t>(), ek.data(), size_t(nring * 2u));
    std::memcpy(vr.h<uint8_t>(), ev.data(), size_t(nring * 2u));
    std::memset(o1.h<uint8_t>(), 0xA5, size_t(o1.bytes));
    std::memcpy(meta.h<uint8_t>(), &t.meta, sizeof(MgTreeMetaDev));
    float*         pp = split ? part.d<float>() : nullptr;
    const uint64_t pb = split ? part.bytes : 0u;
    if (!ok_or(mgk::mg_swa_attn_tree_exact(st(), q.d<const uint16_t>(), ks.d<const uint16_t>(), vs.d<const uint16_t>(),
                                           kr.d<const uint16_t>(), vr.d<const uint16_t>(), o1.d<uint16_t>(), pp, pb,
                                           rows, qh, kh, mgk::kMgHeadDim, cap, window, meta.d<const MgTreeMetaDev>()),
               why) ||
        !sync(why))
        return false;
    if (std::memcmp(kr.h<uint8_t>(), ek.data(), size_t(nring * 2u)) != 0 ||
        std::memcmp(vr.h<uint8_t>(), ev.data(), size_t(nring * 2u)) != 0)
        return *why = "tree attention modified the ring", false;
    for (uint64_t i = uint64_t(t.n_nodes) * sq; i < nq; ++i)
        if (o1.h<uint16_t>()[i] != 0u) return *why = "padding row not +0.0", false;
    // Sequential 1-row reference along every root-to-leaf path (fresh ring per path).
    for (uint32_t leaf = 0; leaf < t.n_nodes; ++leaf) {
        if (!is_leaf(t, leaf)) continue;
        int32_t        path[kMgTreeMaxNodes] = {};
        const uint32_t len                   = path_of(t, leaf, path);
        std::memcpy(kr2.h<uint8_t>(), ek.data(), size_t(nring * 2u));
        std::memcpy(vr2.h<uint8_t>(), ev.data(), size_t(nring * 2u));
        for (uint32_t d = 0; d < len; ++d) {
            const uint64_t node = uint64_t(path[d]);
            const int32_t  pos  = hist + int32_t(d);
            if (!ok_or(mgk::mg_swa_attn_exact(st(), q.d<const uint16_t>() + node * sq,
                                              ks.d<const uint16_t>() + node * width,
                                              vs.d<const uint16_t>() + node * width, kr2.d<const uint16_t>(),
                                              vr2.d<const uint16_t>(), o2.d<uint16_t>() + node * sq, pp, pb, 1, qh, kh,
                                              mgk::kMgHeadDim, cap, window, nullptr, pos),
                       why) ||
                !ok_or(mgk::mg_swa_kv_write_exact(st(), ks.d<const uint16_t>() + node * width,
                                                  vs.d<const uint16_t>() + node * width, kr2.d<uint16_t>(),
                                                  vr2.d<uint16_t>(), 1, kh, mgk::kMgHeadDim, cap, nullptr, pos),
                       why))
                return false;
        }
        if (!sync(why)) return false;
    }
    for (uint32_t c = 0; c < t.n_nodes; ++c) {
        if (std::memcmp(o1.h<uint16_t>() + c * sq, o2.h<uint16_t>() + c * sq, size_t(sq) * 2u) != 0)
            return *why = "tree row " + std::to_string(c) + " (depth " + std::to_string(t.depth[c]) +
                          ") != sequential 1-row decode along its path (bitwise)",
                   false;
    }
    // Accepted-path commit vs host ring model.
    int32_t             n    = 0;
    const MgTreeMetaDev cm   = commit_meta(r, t, rows, &n);
    std::memcpy(meta.h<uint8_t>(), &cm, sizeof(MgTreeMetaDev));
    if (!ok_or(mgk::mg_tree_kv_commit_swa_exact(st(), ks.d<const uint16_t>(), vs.d<const uint16_t>(), kr.d<uint16_t>(),
                                                vr.d<uint16_t>(), rows, kh, mgk::kMgHeadDim, cap,
                                                meta.d<const MgTreeMetaDev>()),
               why) ||
        !sync(why))
        return false;
    const int32_t j0 = std::max<int32_t>(0, n - int32_t(cap));
    for (int32_t j = j0; j < n; ++j) {
        const int32_t node = cm.commit_nodes[j];
        if (node < 0 || node >= int32_t(std::min(rows, t.n_nodes))) continue;
        const uint64_t slot = (uint64_t(hist) + uint64_t(j)) % cap;
        std::memcpy(ek.data() + slot * width, ks.h<uint16_t>() + uint64_t(node) * width, size_t(width) * 2u);
        std::memcpy(ev.data() + slot * width, vs.h<uint16_t>() + uint64_t(node) * width, size_t(width) * 2u);
    }
    if (std::memcmp(kr.h<uint8_t>(), ek.data(), size_t(nring * 2u)) != 0 ||
        std::memcmp(vr.h<uint8_t>(), ev.data(), size_t(nring * 2u)) != 0)
        return *why = "tree SWA commit != host ring model (n_commit " + std::to_string(cm.n_commit) + ")", false;
    return true;
}

// G2: in.a kv heads, in.b G, in.c page_tokens, in.d extra (blocks % 3, pages / 3 % 4, hole / 12), in.e hist,
// in.f flags (split | general << 1).
bool g_full_tree(const GIn& in, std::string* why) {
    prop::Rng      r(in.seed);
    const uint32_t kh = in.a, G = in.b, qh = kh * G, pt = in.c;
    const int32_t  hist  = int32_t(in.e);
    const bool     split = (in.f & 1u) != 0u;
    uint32_t       rows  = 0;
    MgSpecTree     t     = gpu_tree(r, hist, (in.f & 2u) != 0u, &rows);
    const uint32_t width = kh * mgk::kMgHeadDim;
    const uint64_t sq = uint64_t(qh) * mgk::kMgHeadDim, nq = uint64_t(rows) * sq, ns = uint64_t(rows) * width;
    const uint64_t P = uint64_t(hist) + kMgTreeMaxNodes;
    const uint32_t nblk = uint32_t((P + pt - 1u) / pt), max_blocks = nblk + in.d % 3u, pages = nblk + (in.d / 3u) % 4u;
    const uint64_t npool = uint64_t(pages) * pt * width;
    HBuf           q, ks, vs, kp, vp, kp2, vp2, table, o1, o2, part, meta;
    if (!alloc(nq * 2u, &q) || !alloc(ns * 2u, &ks) || !alloc(ns * 2u, &vs) || !alloc(npool * 2u, &kp) ||
        !alloc(npool * 2u, &vp) || !alloc(npool * 2u, &kp2) || !alloc(npool * 2u, &vp2) ||
        !alloc(uint64_t(max_blocks) * 4u, &table) || !alloc(nq * 2u, &o1) || !alloc(nq * 2u, &o2) ||
        !alloc(mgk::mg_tree_attn_partial_bytes(rows, qh), &part) || !alloc(sizeof(MgTreeMetaDev), &meta))
        return *why = "alloc", false;
    fill_bf16(q.h<uint16_t>(), nq, r, 2.0f);
    fill_bf16(ks.h<uint16_t>(), ns, r, 1.0f);
    fill_bf16(vs.h<uint16_t>(), ns, r, 1.0f);
    std::vector<uint16_t> pk(npool), pv(npool);  // history + garbage beyond hist (must never be read by the tree)
    fill_bf16(pk.data(), npool, r, 1.0f);
    fill_bf16(pv.data(), npool, r, 1.0f);
    std::vector<int32_t> perm(pages);
    for (uint32_t i = 0; i < pages; ++i) perm[i] = int32_t(i);
    for (uint32_t i = pages; i > 1u; --i) std::swap(perm[i - 1u], perm[r.below(i)]);
    int32_t* tb = table.h<int32_t>();
    for (uint32_t i = 0; i < max_blocks; ++i) tb[i] = i < nblk ? perm[i] : -1;
    if ((in.d / 12u) % 4u == 1u) tb[r.below(nblk)] = -1;                 // an unmapped page (masked in both)
    if ((in.d / 12u) % 4u == 2u) tb[r.below(nblk)] = int32_t(pages + 3u);  // out-of-pool entry (masked)
    for (HBuf* b : {&kp, &kp2}) std::memcpy(b->h<uint8_t>(), pk.data(), size_t(npool * 2u));
    for (HBuf* b : {&vp, &vp2}) std::memcpy(b->h<uint8_t>(), pv.data(), size_t(npool * 2u));
    std::memset(o1.h<uint8_t>(), 0xA5, size_t(o1.bytes));
    std::memcpy(meta.h<uint8_t>(), &t.meta, sizeof(MgTreeMetaDev));
    const mgk::MgPagedKv kv{kp.d<void>(), vp.d<void>(), nullptr, nullptr, table.d<const int32_t>(), pt, pages,
                            max_blocks, KVDtype::BF16};
    const mgk::MgPagedKv kv2{kp2.d<void>(), vp2.d<void>(), nullptr, nullptr, table.d<const int32_t>(), pt, pages,
                             max_blocks, KVDtype::BF16};
    float*         pp = split ? part.d<float>() : nullptr;
    const uint64_t pb = split ? part.bytes : 0u;
    if (!ok_or(mgk::mg_full_attn_tree_exact(st(), q.d<const uint16_t>(), ks.d<const uint16_t>(),
                                            vs.d<const uint16_t>(), kv, o1.d<uint16_t>(), pp, pb, rows, qh, kh,
                                            mgk::kMgHeadDim, meta.d<const MgTreeMetaDev>()),
               why) ||
        !sync(why))
        return false;
    if (std::memcmp(kp.h<uint8_t>(), pk.data(), size_t(npool * 2u)) != 0 ||
        std::memcmp(vp.h<uint8_t>(), pv.data(), size_t(npool * 2u)) != 0)
        return *why = "tree attention modified the paged pool", false;
    for (uint64_t i = uint64_t(t.n_nodes) * sq; i < nq; ++i)
        if (o1.h<uint16_t>()[i] != 0u) return *why = "padding row not +0.0", false;
    // Sequential write-then-attend reference along every path (positions <= hist + d are rewritten by each path).
    for (uint32_t leaf = 0; leaf < t.n_nodes; ++leaf) {
        if (!is_leaf(t, leaf)) continue;
        int32_t        path[kMgTreeMaxNodes] = {};
        const uint32_t len                   = path_of(t, leaf, path);
        for (uint32_t d = 0; d < len; ++d) {
            const uint64_t node = uint64_t(path[d]);
            const int32_t  pos  = hist + int32_t(d);
            if (!ok_or(mgk::mg_paged_kv_write_exact(st(), ks.d<const uint16_t>() + node * width,
                                                    vs.d<const uint16_t>() + node * width, kv2, 1, kh,
                                                    mgk::kMgHeadDim, nullptr, pos),
                       why) ||
                !ok_or(mgk::mg_full_attn_exact(st(), q.d<const uint16_t>() + node * sq, kv2,
                                               o2.d<uint16_t>() + node * sq, pp, pb, 1, qh, kh, mgk::kMgHeadDim,
                                               nullptr, pos),
                       why))
                return false;
        }
    }
    if (!sync(why)) return false;
    for (uint32_t c = 0; c < t.n_nodes; ++c) {
        if (std::memcmp(o1.h<uint16_t>() + c * sq, o2.h<uint16_t>() + c * sq, size_t(sq) * 2u) != 0)
            return *why = "tree row " + std::to_string(c) + " (depth " + std::to_string(t.depth[c]) +
                          ") != sequential write + 1-row full attention along its path (bitwise)",
                   false;
    }
    // Accepted-path commit vs host pool model.
    int32_t             n  = 0;
    const MgTreeMetaDev cm = commit_meta(r, t, rows, &n);
    std::memcpy(meta.h<uint8_t>(), &cm, sizeof(MgTreeMetaDev));
    if (!ok_or(mgk::mg_tree_kv_commit_paged_exact(st(), ks.d<const uint16_t>(), vs.d<const uint16_t>(), kv, rows, kh,
                                                  mgk::kMgHeadDim, meta.d<const MgTreeMetaDev>()),
               why) ||
        !sync(why))
        return false;
    for (int32_t j = 0; j < n; ++j) {
        const int32_t node = cm.commit_nodes[j];
        if (node < 0 || node >= int32_t(std::min(rows, t.n_nodes))) continue;
        const int64_t p    = int64_t(hist) + j;
        const int64_t page = p / int64_t(pt);
        if (page >= int64_t(max_blocks) || tb[page] < 0 || uint32_t(tb[page]) >= pages) continue;
        const uint64_t off = (uint64_t(tb[page]) * pt + uint64_t(p % int64_t(pt))) * width;
        std::memcpy(pk.data() + off, ks.h<uint16_t>() + uint64_t(node) * width, size_t(width) * 2u);
        std::memcpy(pv.data() + off, vs.h<uint16_t>() + uint64_t(node) * width, size_t(width) * 2u);
    }
    if (std::memcmp(kp.h<uint8_t>(), pk.data(), size_t(npool * 2u)) != 0 ||
        std::memcmp(vp.h<uint8_t>(), pv.data(), size_t(npool * 2u)) != 0)
        return *why = "tree paged commit != host pool model (n_commit " + std::to_string(cm.n_commit) + ")", false;
    return true;
}

template <size_t N>
uint32_t pick(prop::Rng& r, const uint32_t (&a)[N]) {
    return a[r.below(N)];
}

bool gpu_props(const prop::Config& base) {
    prop::Config cfg = base;
    cfg.trials       = std::max<uint32_t>(20u, std::min<uint32_t>(base.trials, 24u));
    bool all         = true;
    auto heads       = [](prop::Rng& r, GIn* in) {
        static const uint32_t kG[] = {1, 2, 4, 8, 16};
        in->a                      = uint32_t(r.range(1, 2));
        in->b                      = r.chance(3, 4) ? pick(r, kG) : uint32_t(r.range(1, 16));
    };
    all = prop::check<GIn>(
              "G1 swa_attn_tree == sequential 1-row swa_attn + ring commit along every path (bitwise) + commit", cfg,
              [&](prop::Rng& r) {
                  GIn in;
                  in.seed = r.next_u64();
                  heads(r, &in);
                  switch (r.below(10)) {
                      case 0: in.c = 0u; in.d = uint32_t(r.range(1, 3000)); break;  // unbounded window
                      case 1:
                      case 2:
                      case 3: in.c = uint32_t(r.range(1, 40)); in.d = in.c + uint32_t(r.below(9)); break;
                      default: in.c = mgk::kMgSlidingWindow; in.d = mgk::kMgSwaRingCap; break;
                  }
                  switch (r.below(4)) {
                      case 0: in.e = uint32_t(r.below(40)); break;
                      case 1: in.e = uint32_t(r.range(1990, 2100)); break;
                      case 2: in.e = uint32_t(r.range(4060, 4116)); break;
                      default: in.e = uint32_t(r.below(6000)); break;
                  }
                  in.f = uint32_t(r.below(4));
                  return in;
              },
              g_swa_tree, show_g) &&
          all;
    all = prop::check<GIn>(
              "G2 full_attn_tree == sequential paged write + 1-row full_attn along every path (bitwise) + commit", cfg,
              [&](prop::Rng& r) {
                  static const uint32_t kPt[] = {1, 3, 16, 64, 256};
                  GIn                   in;
                  in.seed = r.next_u64();
                  heads(r, &in);
                  in.c = pick(r, kPt);
                  in.d = uint32_t(r.below(48));
                  in.e = r.chance(1, 3) ? uint32_t(r.below(50)) : uint32_t(r.range(200, 3000));
                  in.f = uint32_t(r.below(4));
                  return in;
              },
              g_full_tree, show_g) &&
          all;
    // Resource audit.
    uint32_t     lb = 0, regs = 0, nk = 0;
    const Status s  = mgk::mg_tree_attn_kernel_attrs_for_test(&lb, &regs, &nk);
    const bool   ok = s.ok() && lb == 0u && nk == 6u;
    std::printf("[prop] %s G3 tree kernel resource audit: %u kernels, max localSizeBytes %u, max regs %u%s%s\n",
                ok ? "PASS" : "FAIL", nk, lb, regs, s.ok() ? "" : " : ", s.ok() ? "" : s.message.c_str());
    return all && ok;
}

} // namespace

int main(int argc, char** argv) {
    const prop::Config cfg = prop::config_from_args(argc, argv, 300);
    prop::print_banner("prop_mg_tree_spec", cfg);

    tally(cpu_props(cfg));

    Ctx    ctx;
    Status s = CudaDevice::create(&ctx.dev, 0);
    if (!s.ok() || ctx.dev == nullptr || ctx.dev->caps().sm_major < 8) {
        std::printf("SKIP: no usable CUDA device (%s) -- GPU properties not run\n", s.ok() ? "sm < 8.0" : s.message.c_str());
        std::printf("%s\n", g_failures == 0 ? "CPU PROPERTIES PASS" : "FAILED");
        return g_failures != 0 ? 1 : 77;
    }
    s = CudaStream::create(*ctx.dev, &ctx.s);
    if (!s.ok()) {
        std::fprintf(stderr, "CudaStream::create failed: %s\n", s.message.c_str());
        return 1;
    }
    std::printf("Device: %s (sm_%d%d)\n", ctx.dev->caps().name.c_str(), ctx.dev->caps().sm_major,
                ctx.dev->caps().sm_minor);
    g_ctx = &ctx;
    tally(gpu_props(cfg));
    g_ctx = nullptr;
    ctx.s.reset();
    ctx.dev.reset();

    std::printf("%s\n", g_failures == 0 ? "ALL PROPERTIES PASS" : "FAILED");
    return g_failures == 0 ? 0 : 1;
}
