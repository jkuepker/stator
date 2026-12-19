// tests/property/prop_mg_tree_attn_mma.cpp — deterministic-seed randomized properties of the GQA-grouped warp-MMA tree
// attention's pure split / tile plan (src/models/muse_glimmer/kernels/mg_tree_attn_mma.hpp) and of its host-side
// argument gate. Pure host C++20 (no CUDA headers, no device needed: every launcher call below is rejected on the host
// before any CUDA API is touched).
//
//   P1 split plan: n_splits in [1, 32] (1 without split-KV; split-KV: the max(256-key target, min(4, 128-key floor))
//      rule), split_len a positive multiple of 32, tile_base a multiple
//      of 32 <= hist_base, hist_base == mg_tree_key_range lo of the depth-0 row (0 when paged / hist <= 0); the splits
//      are non-empty, contiguous, disjoint, 32-aligned and cover [tile_base, hist) exactly; span(n_splits) empty.
//   P2 schedule determinism (the rows-exactness argument of the header): a host model of the kernel's loops (split
//      loop, CTA union tile range, per-warp nonzero-mask tiles, last-split path tiles) yields, for every row r, the
//      SAME (split, tile, mask) sequence for rows = R (random 1..64) as for rows = 64, and for ANY assignment of rows
//      to 4-row CTAs (random permutation) — and covers every visible key of r exactly once (history: [lo_r,
//      min(hi_r, hist)) with mapped pages, path: [max(lo_r, hist), hi_r) with an ancestor and a mapped slot); every
//      visible history key lies in its split's rows-invariant load range [max(hist_base, split lo), split hi).
//      Random trees (1..64 nodes, depth up to 63, malformed rows), SWA (windows 0 / tiny / 2048, ring_cap >= window)
//      and paged (page_tokens 1..256, masked table entries, short block tables), split on / off.
//   P3 partial workspace: == mg_tree_attn_partial_bytes, exact formula, covers the highest (row, head, split) entry,
//      monotone; row CTAs = ceil(rows / 4).
//   P4 shape gate: mg_tree_attn_mma_shape_code Ok <=> head_dim 128 && kv > 0 && q % kv == 0 && q / kv == 16; the
//      launchers return Unsupported for every rejected shape / misaligned pointer and InvalidArgument for the exact
//      launchers' argument errors (rows > 64, nulls, d_meta alignment, ring_cap < window), rows 0 => Ok.
//   P5 rollback flag: mg_tree_attn_mma_enabled() == (STATOR_NO_MG_TREE_ATTN_MMA unset / "" / "0").
//
// Seed: --seed N / --seed=N / STATOR_PROP_SEED; trials: --trials N / STATOR_PROP_TRIALS (prop_runner.hpp).
// Exit code: 0 = pass, 1 = failure.

#include "models/muse_glimmer/kernels/mg_tree_attn_exact.hpp"
#include "models/muse_glimmer/kernels/mg_tree_attn_mma.hpp"
#include "models/muse_glimmer/mg_tree_spec.hpp"

#include "stator/types.hpp"

#include "prop_runner.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace stator;
using namespace stator::muse_glimmer;
using namespace stator::muse_glimmer::kernels;
namespace prop = stator::prop;

int g_failures = 0;

void tally(bool ok) {
    if (!ok) ++g_failures;
}

std::string kv(const char* k, int64_t v) { return std::string(k) + "=" + std::to_string(v) + " "; }

// ---------------------------------------------------------------------------------------------------------------------
// Geometry
// ---------------------------------------------------------------------------------------------------------------------
struct Geo {
    bool                 paged      = false;
    uint32_t             window     = 2048;
    uint32_t             ring_cap   = 2048;
    uint32_t             pt         = 16;  // paged
    uint32_t             max_blocks = 1;
    uint32_t             num_pages  = 1;
    std::vector<int32_t> table;
    bool                 split = true;

    uint64_t pool_cap() const { return paged ? uint64_t(max_blocks) * pt : 0ull; }
    // Device guard of MgPagedKv (SWA: every in-range key is backed by the ring).
    bool mapped(int64_t p) const {
        if (!paged) return true;
        if (p < 0) return false;
        const uint64_t page = uint64_t(p) / pt;
        if (page >= max_blocks) return false;
        const int32_t e = table[page];
        return e >= 0 && uint32_t(e) < num_pages;
    }
};

Geo random_geo(prop::Rng& r, int64_t hist) {
    Geo g;
    g.paged = r.chance(1, 2);
    g.split = r.chance(3, 4);
    if (!g.paged) {
        switch (r.below(4)) {
            case 0: g.window = 2048; break;
            case 1: g.window = 0; break;
            case 2: g.window = uint32_t(1 + r.below(40)); break;
            default: g.window = uint32_t(1 + r.below(5000)); break;
        }
        g.ring_cap = std::max<uint32_t>(1u, g.window + uint32_t(r.chance(1, 2) ? 0u : r.below(300)));
        if (g.window == 0u) g.ring_cap = uint32_t(1 + r.below(4096));
    } else {
        static const uint32_t kPt[] = {1, 3, 16, 64, 256};
        g.pt                        = kPt[r.below(5)];
        const uint64_t need         = (uint64_t(std::max<int64_t>(hist, 0)) + kMgTreeMaxNodes + g.pt - 1u) / g.pt;
        g.max_blocks                = uint32_t(std::max<uint64_t>(1u, need));
        if (r.chance(1, 4)) g.max_blocks = uint32_t(1 + r.below(g.max_blocks));  // short block table
        g.num_pages = g.max_blocks + uint32_t(r.below(4));
        g.table.resize(g.max_blocks);
        for (uint32_t i = 0; i < g.max_blocks; ++i) g.table[i] = int32_t(r.below(g.num_pages));
        const uint32_t holes = r.chance(1, 3) ? uint32_t(1 + r.below(3)) : 0u;
        for (uint32_t h = 0; h < holes; ++h)
            g.table[r.below(g.max_blocks)] = r.chance(1, 2) ? -1 : int32_t(g.num_pages + r.below(5));
    }
    return g;
}

int64_t random_hist(prop::Rng& r) {
    switch (r.below(6)) {
        case 0: return int64_t(r.below(40));
        case 1: return int64_t(r.below(5000));
        case 2: return 2048 + int64_t(r.below(64)) - 32;
        case 3: return int64_t(prop::log_uniform_u64(r, 1u << 20));
        case 4: return int64_t(prop::edge_u64(r) & 0x3FFFFu);
        default: return r.chance(1, 4) ? -1 : int64_t(r.below(20000));
    }
}

// Random tree meta: n nodes (strict topological order, depth up to 63), optional malformed rows.
MgTreeMetaDev random_meta(prop::Rng& r, int64_t hist) {
    MgTreeMetaDev m{};
    const uint32_t n = uint32_t(1 + r.below(kMgTreeMaxNodes));
    m.hist_len       = int32_t(hist);
    m.n_nodes        = int32_t(n);
    int32_t depth[kMgTreeMaxNodes] = {};
    const uint32_t style = uint32_t(r.below(3));  // 0 random, 1 chain, 2 shallow comb-like
    for (uint32_t i = 0; i < kMgTreeMaxNodes; ++i) {
        m.node_pos[i]      = -1;
        m.ancestor_mask[i] = 0ull;
        m.commit_nodes[i]  = -1;
        m.ids[i]           = -1;
    }
    for (uint32_t i = 0; i < n; ++i) {
        int32_t pa = -1;
        if (i > 0u) pa = style == 1u ? int32_t(i - 1u) : (style == 2u ? int32_t(r.below(std::min(i, 16u))) : int32_t(r.below(i)));
        depth[i]           = pa < 0 ? 0 : depth[pa] + 1;
        m.node_pos[i]      = int32_t(hist + depth[i]);
        m.ancestor_mask[i] = (pa < 0 ? 0ull : m.ancestor_mask[pa]) | (1ull << i);
        m.ids[i]           = int32_t(i);
    }
    if (r.chance(1, 5)) {  // malformed rows => empty ranges / masked ancestors
        const uint32_t k = uint32_t(r.below(n));
        switch (r.below(3)) {
            case 0: m.node_pos[k] = int32_t(hist - 1); break;
            case 1: m.node_pos[k] = int32_t(hist + 64); break;
            default: m.ancestor_mask[k] &= ~(1ull << r.below(k + 1u)); break;
        }
    }
    return m;
}

// ---------------------------------------------------------------------------------------------------------------------
// Host model of mg_tree_attn_mma_kernel's loops
// ---------------------------------------------------------------------------------------------------------------------
struct TileUse {
    uint32_t split;
    int64_t  t0;
    uint32_t mask;
    bool     path;
    bool operator==(const TileUse& o) const {
        return split == o.split && t0 == o.t0 && mask == o.mask && path == o.path;
    }
};

struct SimOut {
    std::vector<std::vector<TileUse>> sched;  // per row
    bool                              ld_ok = true;  // every visible history key inside its split's load range
};

// rows: call rows; cta_rows: the rows of each CTA slot (kMgTreeMmaRowsPerCta per CTA; -1 = no row).
SimOut simulate(const MgTreeMetaDev& m, uint32_t rows, const Geo& g, const std::vector<int32_t>& cta_rows) {
    SimOut                   out;
    const int64_t            hist = m.hist_len;
    const MgTreeMmaSplitPlan plan = mg_tree_mma_split_plan(hist, g.paged, g.ring_cap, g.window, g.split);
    out.sched.assign(kMgTreeMaxNodes, {});
    const uint32_t n_cta = uint32_t(cta_rows.size()) / kMgTreeMmaRowsPerCta;
    std::vector<MgTreeKeyRange> kr(kMgTreeMaxNodes);
    for (uint32_t r = 0; r < rows; ++r)
        kr[r] = mg_tree_key_range(m, r, rows, g.paged, g.ring_cap, g.window, g.pool_cap());
    for (uint32_t s = 0; s < plan.n_splits; ++s) {
        const MgTreeMmaSpan sp    = mg_tree_mma_split_span(plan, hist, s);
        const int64_t       ld_lo = std::max(plan.hist_base, sp.lo), ld_hi = sp.hi;
        for (uint32_t c = 0; c < n_cta; ++c) {
            MgTreeMmaSpan hs[kMgTreeMmaRowsPerCta];
            int64_t       u_lo = 0, u_hi = 0;
            bool          any  = false;
            for (uint32_t w = 0; w < kMgTreeMmaRowsPerCta; ++w) {
                const int32_t r = cta_rows[c * kMgTreeMmaRowsPerCta + w];
                hs[w]           = MgTreeMmaSpan{};
                if (r < 0 || uint32_t(r) >= rows || kr[r].hi <= kr[r].lo) continue;
                hs[w] = mg_tree_mma_intersect(kr[r].lo, kr[r].hi, sp.lo, sp.hi);
                if (hs[w].hi > hs[w].lo) {
                    u_lo = any ? std::min(u_lo, hs[w].lo) : hs[w].lo;
                    u_hi = any ? std::max(u_hi, hs[w].hi) : hs[w].hi;
                    any  = true;
                }
            }
            const MgTreeMmaTiles tl = mg_tree_mma_hist_tiles(plan, u_lo, any ? u_hi : u_lo);
            for (uint32_t it = 0; it < tl.count; ++it) {
                const int64_t t0 = tl.first + int64_t(it) * kMgTreeMmaTileKeys;
                for (uint32_t w = 0; w < kMgTreeMmaRowsPerCta; ++w) {
                    if (hs[w].hi <= hs[w].lo) continue;
                    uint32_t mask = 0u;
                    for (uint32_t j = 0; j < kMgTreeMmaTileKeys; ++j) {
                        const int64_t p    = t0 + j;
                        const bool    flag = p >= ld_lo && p < ld_hi && g.mapped(p);
                        if (flag && p >= hs[w].lo && p < hs[w].hi) mask |= 1u << j;
                        if (!flag && p >= hs[w].lo && p < hs[w].hi && g.mapped(p)) out.ld_ok = false;
                    }
                    if (mask != 0u) out.sched[size_t(cta_rows[c * kMgTreeMmaRowsPerCta + w])].push_back({s, t0, mask, false});
                }
            }
        }
        if (s + 1u == plan.n_splits) {
            for (uint32_t r = 0; r < rows; ++r) {
                if (kr[r].hi <= kr[r].lo) continue;
                const MgTreeMmaSpan  ps = mg_tree_mma_intersect(kr[r].lo, kr[r].hi, hist, kr[r].hi);
                const MgTreeMmaTiles pt = mg_tree_mma_path_tiles(hist, ps.lo, ps.hi);
                for (uint32_t it = 0; it < pt.count; ++it) {
                    const int64_t t0   = pt.first + int64_t(it) * kMgTreeMmaPathTileKeys;
                    uint32_t      mask = 0u;
                    for (uint32_t j = 0; j < kMgTreeMmaPathTileKeys; ++j) {
                        const int64_t p = t0 + j;
                        if (p < ps.lo || p >= ps.hi) continue;
                        if (mg_tree_ancestor_at(m, r, p, rows) < 0) continue;
                        if (g.paged && !g.mapped(p)) continue;
                        mask |= 1u << j;
                    }
                    if (mask != 0u) out.sched[r].push_back({s, t0, mask, true});
                }
            }
        }
    }
    return out;
}

std::vector<int32_t> identity_ctas(uint32_t rows) {
    std::vector<int32_t> v(size_t(mg_tree_attn_mma_row_ctas(rows)) * kMgTreeMmaRowsPerCta, -1);
    for (uint32_t r = 0; r < rows; ++r) v[r] = int32_t(r);
    return v;
}

// ---------------------------------------------------------------------------------------------------------------------
// P1 split plan
// ---------------------------------------------------------------------------------------------------------------------
struct PlanIn {
    int64_t hist;
    Geo     g;
};

bool prop_plan(const PlanIn& in, std::string* why) {
    const Geo&               g    = in.g;
    const int64_t            hist = in.hist;
    const MgTreeMmaSplitPlan p    = mg_tree_mma_split_plan(hist, g.paged, g.ring_cap, g.window, g.split);
    constexpr int64_t        kT   = kMgTreeMmaTileKeys;
    if (p.n_splits < 1u || p.n_splits > kMgTreeMmaMaxSplits) return *why = "n_splits out of [1, 32]", false;
    if (!g.split && p.n_splits != 1u) return *why = "non-split mode must have 1 split", false;
    if (p.split_len == 0u || p.split_len % kT != 0u) return *why = "split_len not a positive multiple of 32", false;
    if (p.tile_base % kT != 0 || p.tile_base > p.hist_base || p.tile_base < 0) return *why = "bad tile_base", false;
    if (hist <= 0) {
        if (p.hist_base != 0 || p.n_splits != 1u || mg_tree_mma_split_span(p, hist, 0).hi != 0)
            return *why = "hist <= 0 must give one empty split", false;
        return true;
    }
    // hist_base == depth-0 row's lo (one-node tree at pos == hist).
    MgTreeMetaDev m{};
    m.hist_len         = int32_t(hist);
    m.n_nodes          = 1;
    m.node_pos[0]      = int32_t(hist);
    m.ancestor_mask[0] = 1ull;
    const MgTreeKeyRange kr0 = mg_tree_key_range(m, 0, 1, g.paged, g.ring_cap, g.window, g.paged ? ~0ull : 0ull);
    if (p.hist_base != kr0.lo) return *why = "hist_base != depth-0 row lo (" + std::to_string(kr0.lo) + ")", false;
    if (p.hist_base > hist) return *why = "hist_base > hist", false;
    // splits partition [tile_base, hist)
    int64_t expect = p.tile_base;
    for (uint32_t s = 0; s < p.n_splits; ++s) {
        const MgTreeMmaSpan sp = mg_tree_mma_split_span(p, hist, s);
        if (sp.hi <= sp.lo) return *why = "empty split " + std::to_string(s), false;
        if (sp.lo != expect) return *why = "split " + std::to_string(s) + " not contiguous", false;
        if (sp.lo % kT != 0) return *why = "split not 32-aligned", false;
        if (sp.hi - sp.lo > int64_t(p.split_len)) return *why = "split longer than split_len", false;
        expect = sp.hi;
    }
    if (expect != hist) return *why = "splits do not end at hist", false;
    if (mg_tree_mma_split_span(p, hist, p.n_splits).hi != 0) return *why = "span(n_splits) not empty", false;
    const int64_t n_hist = hist - p.tile_base;
    if (g.split) {
        // split count rule: clamp(max(ceil(n / 256), min(4, ceil(n / 128))), 1, 32), then trailing-empty trimming
        const int64_t tgt  = (n_hist + kMgTreeMmaSplitKeys - 1) / kMgTreeMmaSplitKeys;
        const int64_t flr  = std::min<int64_t>(kMgTreeMmaMinSplits, (n_hist + kMgTreeMmaMinSplitKeys - 1) / kMgTreeMmaMinSplitKeys);
        const int64_t want = std::clamp<int64_t>(std::max(tgt, flr), 1, kMgTreeMmaMaxSplits);
        const int64_t len  = ((n_hist + want - 1) / want + kT - 1) / kT * kT;
        if (int64_t(p.split_len) != len || int64_t(p.n_splits) != (n_hist + len - 1) / len)
            return *why = "split count / length rule violated", false;
        if (int64_t(p.n_splits) > want) return *why = "more splits than wanted", false;
        if (n_hist >= int64_t(kMgTreeMmaMinSplits) * kMgTreeMmaMinSplitKeys && p.split_len > kMgTreeMmaSplitKeys &&
            p.n_splits < kMgTreeMmaMaxSplits - 3u)
            return *why = "split longer than the 256-key target below the split cap", false;
    }
    return true;
}

// ---------------------------------------------------------------------------------------------------------------------
// P2 schedule determinism + coverage
// ---------------------------------------------------------------------------------------------------------------------
struct SchedIn {
    MgTreeMetaDev m;
    Geo           g;
    uint32_t      R;
    uint64_t      perm_seed;
};

bool prop_sched(const SchedIn& in, std::string* why) {
    const MgTreeMetaDev& m    = in.m;
    const Geo&           g    = in.g;
    const int64_t        hist = m.hist_len;
    const SimOut         full = simulate(m, kMgTreeMaxNodes, g, identity_ctas(kMgTreeMaxNodes));
    const SimOut         part = simulate(m, in.R, g, identity_ctas(in.R));
    // random CTA composition: rows 0..63 in random order, random holes
    std::vector<int32_t> order(kMgTreeMaxNodes);
    for (uint32_t i = 0; i < kMgTreeMaxNodes; ++i) order[i] = int32_t(i);
    prop::Rng pr(in.perm_seed);
    for (uint32_t i = kMgTreeMaxNodes; i > 1u; --i) std::swap(order[i - 1u], order[pr.below(i)]);
    std::vector<int32_t> ctas;
    for (int32_t r : order) {
        if (pr.chance(1, 6)) ctas.push_back(-1);
        ctas.push_back(r);
    }
    while (ctas.size() % kMgTreeMmaRowsPerCta != 0u) ctas.push_back(-1);
    const SimOut shuf = simulate(m, kMgTreeMaxNodes, g, ctas);
    if (!full.ld_ok || !part.ld_ok || !shuf.ld_ok) return *why = "visible history key outside the load range", false;
    for (uint32_t r = 0; r < kMgTreeMaxNodes; ++r) {
        if (r < in.R && !(part.sched[r] == full.sched[r]))
            return *why = "row " + std::to_string(r) + " schedule differs between R=" + std::to_string(in.R) +
                          " and R=64", false;
        if (!(shuf.sched[r] == full.sched[r]))
            return *why = "row " + std::to_string(r) + " schedule depends on its CTA neighbours", false;
    }
    // coverage (rows = 64)
    const MgTreeMmaSplitPlan plan = mg_tree_mma_split_plan(hist, g.paged, g.ring_cap, g.window, g.split);
    for (uint32_t r = 0; r < kMgTreeMaxNodes; ++r) {
        const MgTreeKeyRange kr = mg_tree_key_range(m, r, kMgTreeMaxNodes, g.paged, g.ring_cap, g.window, g.pool_cap());
        std::vector<int64_t> want_h, want_p, got_h, got_p;
        if (kr.hi > kr.lo) {
            if (kr.lo < plan.hist_base && kr.lo < hist) return *why = "row lo below hist_base", false;
            for (int64_t p = kr.lo; p < kr.hi; ++p) {
                if (p < hist) {
                    if (g.mapped(p)) want_h.push_back(p);
                } else if (mg_tree_ancestor_at(m, r, p, kMgTreeMaxNodes) >= 0 && (!g.paged || g.mapped(p))) {
                    want_p.push_back(p);
                }
            }
        }
        uint32_t prev_split = 0;
        int64_t  prev_t0    = INT64_MIN;
        bool     seen_path  = false;
        for (const TileUse& t : full.sched[r]) {
            const int64_t keys = t.path ? kMgTreeMmaPathTileKeys : kMgTreeMmaTileKeys;
            if (t.path ? ((t.t0 - hist) % kMgTreeMmaPathTileKeys != 0) : ((t.t0 - plan.tile_base) % kMgTreeMmaTileKeys != 0))
                return *why = "misaligned tile", false;
            if (t.split < prev_split || (!t.path && seen_path) || t.t0 <= prev_t0)
                return *why = "tiles not in increasing (split, position) order", false;
            if (t.path && t.split + 1u != plan.n_splits) return *why = "path tile outside the last split", false;
            prev_split = t.split;
            prev_t0    = t.t0;
            seen_path  = seen_path || t.path;
            for (int64_t j = 0; j < keys; ++j)
                if ((t.mask >> j) & 1u) (t.path ? got_p : got_h).push_back(t.t0 + j);
        }
        if (got_h != want_h) return *why = "row " + std::to_string(r) + " history coverage mismatch", false;
        if (got_p != want_p) return *why = "row " + std::to_string(r) + " path coverage mismatch", false;
        if (want_p.size() > kMgTreeMaxNodes) return *why = "more than 64 path keys", false;
    }
    return true;
}

// ---------------------------------------------------------------------------------------------------------------------
// P4 launcher host gate (host pointers are NEVER dereferenced: every call is rejected before any CUDA API)
// ---------------------------------------------------------------------------------------------------------------------
alignas(16) uint16_t g_host[4u * kMgTreeMaxNodes * 16u * kMgHeadDim];
MgTreeMetaDev        g_meta{};

struct GateIn {
    uint32_t rows, q, kvh, hd;
    bool     paged;
};

bool prop_shape_gate(const GateIn& in, std::string* why) {
    const bool ok_shape = in.hd == kMgHeadDim && in.kvh > 0u && in.q > 0u && in.q % in.kvh == 0u &&
                          in.q / in.kvh == kMgTreeMmaGroup;
    const ErrorCode c = mg_tree_attn_mma_shape_code(in.q, in.kvh, in.hd);
    if ((c == ErrorCode::Ok) != ok_shape) return *why = "shape_code disagrees with the reference predicate", false;
    if (c != ErrorCode::Ok && c != ErrorCode::Unsupported) return *why = "shape_code must be Ok or Unsupported", false;
    if (ok_shape) return true;  // a valid shape would launch: not exercised host-side
    uint16_t* b   = g_host;
    Status    st  = Status::Ok();
    if (in.paged) {
        const MgPagedKv pkv{b + 1024, b + 2048, nullptr, nullptr, reinterpret_cast<const int32_t*>(b + 3072), 16, 4, 4,
                            KVDtype::BF16};
        st = mg_full_attn_tree_mma(nullptr, b, b + 4096, b + 8192, pkv, b + 12288, nullptr, 0, in.rows, in.q, in.kvh,
                                   in.hd, &g_meta);
    } else {
        st = mg_swa_attn_tree_mma(nullptr, b, b + 4096, b + 8192, b + 1024, b + 2048, b + 12288, nullptr, 0, in.rows,
                                  in.q, in.kvh, in.hd, 2048, 2048, &g_meta);
    }
    const ErrorCode want = in.rows == 0u ? ErrorCode::Ok
                                         : (in.rows > kMgTreeMaxNodes ? ErrorCode::InvalidArgument : ErrorCode::Unsupported);
    if (st.code != want)
        return *why = "launcher returned " + std::to_string(int(st.code)) + " (want " + std::to_string(int(want)) + ")",
               false;
    return true;
}

bool fixed_gate_cases() {
    uint16_t*            b   = g_host;
    const MgTreeMetaDev* m   = &g_meta;
    const MgTreeMetaDev* mis = reinterpret_cast<const MgTreeMetaDev*>(reinterpret_cast<const char*>(&g_meta) + 4);
    struct C {
        const char* name;
        ErrorCode   got, want;
    };
    const auto swa = [&](uint32_t rows, const uint16_t* q, const uint16_t* ks, const uint16_t* out,
                         const MgTreeMetaDev* mm, uint32_t ring_cap, uint32_t window) {
        return mg_swa_attn_tree_mma(nullptr, q, ks, b + 8192, b + 1024, b + 2048, const_cast<uint16_t*>(out), nullptr,
                                    0, rows, 16, 1, 128, ring_cap, window, mm)
            .code;
    };
    MgPagedKv pkv{b + 1024, b + 2048, nullptr, nullptr, reinterpret_cast<const int32_t*>(b + 3072), 16, 4, 4,
                  KVDtype::BF16};
    const auto full = [&](const MgPagedKv& k, const uint16_t* ks, const MgTreeMetaDev* mm) {
        return mg_full_attn_tree_mma(nullptr, b, ks, b + 8192, k, b + 12288, nullptr, 0, 4, 16, 1, 128, mm).code;
    };
    MgPagedKv fp4 = pkv;
    fp4.kv_dtype  = KVDtype::FP4_E2M1_G16;
    MgPagedKv mis_pool = pkv;
    mis_pool.v_pool    = b + 2049;
    MgPagedKv zero_pt  = pkv;
    zero_pt.page_tokens = 0;
    const C cases[] = {
        {"rows 0 no-op", swa(0, b, b + 4096, b + 12288, m, 2048, 2048), ErrorCode::Ok},
        {"rows 65", swa(65, b, b + 4096, b + 12288, m, 2048, 2048), ErrorCode::InvalidArgument},
        {"null q", swa(4, nullptr, b + 4096, b + 12288, m, 2048, 2048), ErrorCode::InvalidArgument},
        {"null meta", swa(4, b, b + 4096, b + 12288, nullptr, 2048, 2048), ErrorCode::InvalidArgument},
        {"ring_cap < window", swa(4, b, b + 4096, b + 12288, m, 1024, 2048), ErrorCode::InvalidArgument},
        {"ring_cap 0", swa(4, b, b + 4096, b + 12288, m, 0, 0), ErrorCode::InvalidArgument},
        {"meta 4-byte aligned", swa(4, b, b + 4096, b + 12288, mis, 2048, 2048), ErrorCode::InvalidArgument},
        {"q 2-byte aligned", swa(4, b + 1, b + 4096, b + 12288, m, 2048, 2048), ErrorCode::Unsupported},
        {"out 2-byte aligned", swa(4, b, b + 4096, b + 12289, m, 2048, 2048), ErrorCode::Unsupported},
        {"k_step 8-byte aligned", swa(4, b, b + 4100, b + 12288, m, 2048, 2048), ErrorCode::Unsupported},
        {"full FP4 pool", full(fp4, b + 4096, m), ErrorCode::Unsupported},
        {"full v_pool 2-byte aligned", full(mis_pool, b + 4096, m), ErrorCode::Unsupported},
        {"full page_tokens 0", full(zero_pt, b + 4096, m), ErrorCode::InvalidArgument},
        {"full k_step 4-byte aligned", full(pkv, b + 4098, m), ErrorCode::Unsupported},
        {"full meta 4-byte aligned", full(pkv, b + 4096, mis), ErrorCode::InvalidArgument},
    };
    bool ok = true;
    for (const C& c : cases) {
        if (c.got != c.want) {
            std::fprintf(stderr, "[PROP FAIL] launcher gate '%s': got %d want %d\n", c.name, int(c.got), int(c.want));
            ok = false;
        }
    }
    std::printf("[prop] %s launcher fixed gate cases (%zu)\n", ok ? "PASS" : "FAIL", sizeof(cases) / sizeof(cases[0]));
    return ok;
}

// ---------------------------------------------------------------------------------------------------------------------
// P5 rollback flag
// ---------------------------------------------------------------------------------------------------------------------
bool env_flag_cases() {
    const char*       prev  = std::getenv(kMgNoTreeAttnMmaEnv);
    const std::string saved = prev != nullptr ? prev : "";
    struct C {
        const char* v;  // nullptr => unset
        bool        want;
    };
    const C cases[] = {{nullptr, true}, {"", true}, {"0", true}, {"1", false}, {"yes", false}, {"00", false}};
    bool    ok      = true;
    for (const C& c : cases) {
        if (c.v == nullptr) unsetenv(kMgNoTreeAttnMmaEnv);
        else setenv(kMgNoTreeAttnMmaEnv, c.v, 1);
        if (mg_tree_attn_mma_enabled() != c.want) {
            std::fprintf(stderr, "[PROP FAIL] mg_tree_attn_mma_enabled with %s=%s\n", kMgNoTreeAttnMmaEnv,
                         c.v == nullptr ? "<unset>" : c.v);
            ok = false;
        }
    }
    if (prev != nullptr) setenv(kMgNoTreeAttnMmaEnv, saved.c_str(), 1);
    else unsetenv(kMgNoTreeAttnMmaEnv);
    std::printf("[prop] %s rollback flag %s\n", ok ? "PASS" : "FAIL", kMgNoTreeAttnMmaEnv);
    return ok;
}

} // namespace

int main(int argc, char** argv) {
    const prop::Config cfg = prop::config_from_args(argc, argv, 300);
    prop::print_banner("prop_mg_tree_attn_mma", cfg);

    tally(prop::check<PlanIn>(
        "P1 split plan partitions [tile_base, hist) into <= 32 aligned non-empty splits", cfg,
        [](prop::Rng& r) {
            const int64_t hist = random_hist(r);
            return PlanIn{hist, random_geo(r, hist)};
        },
        prop_plan,
        [](const PlanIn& in) {
            return kv("hist", in.hist) + kv("paged", in.g.paged) + kv("window", in.g.window) +
                   kv("ring_cap", in.g.ring_cap) + kv("split", in.g.split);
        }));

    prop::Config cfg2 = cfg;
    cfg2.trials       = std::max<uint32_t>(1u, cfg.trials / 3u);
    tally(prop::check<SchedIn>(
        "P2 per-row tile schedule invariant to R and CTA neighbours; covers every visible key once", cfg2,
        [](prop::Rng& r) {
            int64_t hist = random_hist(r);
            if (hist > 20000) hist = 20000 + int64_t(r.below(64));  // keep the host model fast
            SchedIn in{random_meta(r, hist), random_geo(r, hist), uint32_t(1 + r.below(kMgTreeMaxNodes)), r.next_u64()};
            return in;
        },
        prop_sched,
        [](const SchedIn& in) {
            return kv("hist", in.m.hist_len) + kv("n_nodes", in.m.n_nodes) + kv("R", in.R) + kv("paged", in.g.paged) +
                   kv("window", in.g.window) + kv("ring_cap", in.g.ring_cap) + kv("pt", in.g.pt) +
                   kv("max_blocks", in.g.max_blocks) + kv("split", in.g.split);
        }));

    tally(prop::check<std::pair<uint32_t, uint32_t>>(
        "P3 partial workspace == exact workspace, covers the highest entry, monotone", cfg,
        [](prop::Rng& r) { return std::make_pair(uint32_t(r.below(kMgTreeMaxNodes + 1u)), uint32_t(1 + r.below(64))); },
        [](const std::pair<uint32_t, uint32_t>& in, std::string* why) {
            const uint32_t rows = in.first, q = in.second;
            const uint64_t b    = mg_tree_attn_mma_partial_bytes(rows, q);
            if (b != mg_tree_attn_partial_bytes(rows, q)) return *why = "!= mg_tree_attn_partial_bytes", false;
            if (b != 4ull * rows * q * kMgTreeMmaMaxSplits * (2ull + kMgHeadDim)) return *why = "formula", false;
            if (rows > 0u) {
                const uint64_t last = ((uint64_t(rows - 1u) * q + (q - 1u)) * kMgTreeMmaMaxSplits +
                                       (kMgTreeMmaMaxSplits - 1u)) * (2ull + kMgHeadDim) + (2ull + kMgHeadDim);
                if (4ull * last > b) return *why = "highest (row, head, split) entry out of range", false;
            }
            if (mg_tree_attn_mma_partial_bytes(rows + 1u, q) < b || mg_tree_attn_mma_partial_bytes(rows, q + 1u) < b)
                return *why = "not monotone", false;
            const uint32_t ctas = mg_tree_attn_mma_row_ctas(rows);
            if (ctas * kMgTreeMmaRowsPerCta < rows || (rows > 0u && (ctas - 1u) * kMgTreeMmaRowsPerCta >= rows))
                return *why = "row CTAs != ceil(rows / 4)", false;
            return true;
        },
        [](const std::pair<uint32_t, uint32_t>& in) { return kv("rows", in.first) + kv("q_heads", in.second); }));

    tally(prop::check<GateIn>(
        "P4 shape gate: Ok <=> head_dim 128 && q / kv == 16; launchers reject on the host", cfg,
        [](prop::Rng& r) {
            static const uint32_t kQ[]  = {0, 1, 8, 15, 16, 17, 32, 33, 48, 64, 128};
            static const uint32_t kKv[] = {0, 1, 2, 3, 4, 8, 16};
            static const uint32_t kHd[] = {64, 96, 127, 128, 129, 256};
            static const uint32_t kR[]  = {0, 1, 4, 31, 64, 65, 1000};
            return GateIn{kR[r.below(7)], kQ[r.below(11)], kKv[r.below(7)], kHd[r.below(6)], r.chance(1, 2)};
        },
        prop_shape_gate,
        [](const GateIn& in) {
            return kv("rows", in.rows) + kv("q", in.q) + kv("kv", in.kvh) + kv("hd", in.hd) + kv("paged", in.paged);
        }));

    tally(fixed_gate_cases());
    tally(env_flag_cases());

    if (g_failures == 0) {
        std::printf("=== ALL MUSE-GLIMMER MMA TREE ATTENTION PROPERTIES PASSED ===\n");
        return 0;
    }
    std::fprintf(stderr, "=== %d PROPERTY GROUP FAILURE(S) ===\n", g_failures);
    return 1;
}
