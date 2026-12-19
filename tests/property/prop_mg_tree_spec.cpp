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
// GPU properties (skipped with exit 77 when no CUDA device and every CPU property passed; min(trials, 24) each):
//   G1 mg_swa_attn_tree_exact (random builder / general trees up to 32 rows, padding rows, ring wrap at hist ~2048 /
//      ~4096, window 2048 / small windows with ring_cap > window / window 0, split on / off, G 1..16) == BITWISE the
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

uint32_t popcount32(uint32_t v) {
    uint32_t c = 0;
    for (; v != 0u; v &= v - 1u) ++c;
    return c;
}

// ---------------------------------------------------------------------------------------------------------------------
// Tree generators
// ---------------------------------------------------------------------------------------------------------------------
// Fills the device image of an arbitrary host tree (parent / ids / n_nodes / hist_pos set, n_nodes <= 32).
void finish_general_tree(MgSpecTree* t) {
    uint32_t max_depth = 0;
    for (uint32_t c = 0; c < t->n_nodes; ++c) {
        const int32_t p     = t->parent[c];
        t->depth[c]         = p < 0 ? 0 : t->depth[p] + 1;
        t->pos[c]           = t->hist_pos + t->depth[c];
        t->ancestor_mask[c] = (p < 0 ? 0u : t->ancestor_mask[p]) | (1u << c);
        t->alt_of[c]        = -1;
        max_depth           = std::max<uint32_t>(max_depth, uint32_t(t->depth[c]));
    }
    t->k     = std::min<uint32_t>(max_depth, kMgTreeMaxDraft);
    t->n_alt = 0;
    for (uint32_t c = t->n_nodes; c < kMgTreeMaxNodes; ++c) {
        t->ids[c]           = -1;
        t->parent[c]        = -1;
        t->depth[c]         = -1;
        t->pos[c]           = -1;
        t->ancestor_mask[c] = 0u;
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

// Random rooted tree: node c > 0 hangs below a random earlier node, depth <= max_depth (<= 31: one u32 mask bit per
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
        if (t.ancestor_mask[c] != (t.ancestor_mask[p] | (1u << c)))
            return *why = "ancestor_mask recurrence at node " + std::to_string(c), false;
        if (popcount32(t.ancestor_mask[c]) != uint32_t(t.depth[c]) + 1u) return *why = "popcount(mask) != depth + 1", false;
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
    MgSpecTree    t    = r.chance(1, 2) ? builder_tree(r, hist, kMgTreeMaxNodes) : general_tree(r, hist, 32, 50);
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

// Random tree for a GPU trial (builder or general) + padding rows.
MgSpecTree gpu_tree(prop::Rng& r, int32_t hist, bool general, uint32_t* rows) {
    MgSpecTree t = general ? general_tree(r, hist, kMgTreeMaxNodes, 1000, int32_t(kMgTreeMaxNodes) - 1)
                           : builder_tree(r, hist, uint32_t(r.range(1, kMgTreeMaxNodes)));
    *rows        = std::min<uint32_t>(kMgTreeMaxNodes, t.n_nodes + uint32_t(r.below(3)));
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
