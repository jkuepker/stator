// tests/muse_glimmer/prop_mg_r1_helpers.cpp — host property tests (fixed seed) of the Round 1 & Round 2 helpers:
//   * tail absorption (R1: 64, R2: 128): passes cover the prompt exactly, never exceed chunk + absorb rows, leave no
//     short tail behind a full chunk, and equal the plain partition when absorption is off.
//   * busy_chunk scheduling (R2): zero starvation, strict_rows_exact bypass, full chunk when decoding_count == 0,
//     bounded chunk + tail absorb <= chunk_rows + tail_absorb during active decode.
//   * MgPendingTaps: the replay covers every deferred row once and in order, issues a > 16-row segment as its own call and
//     everything else in <= 16-row calls.
//   * mg_morph_bypass & mg_morph_bypass_in_batch: monotone in both expectations; weak chains never replace DFlash-2.
//   * mg_propose_multi_grafts_pack -> flat32 (adaptive32) tree packing: disjoint first tokens, unique siblings,
//     R <= budget, and 0-bit greedy equivalence with/without multi-grafts.
//   * BatchTree mixed MorphSpec + DFlash slot packing + mg_plan_batch_ingest: no duplicate slots, R_total <= 64,
//     exact in-place tap-compaction safety (dst <= src) verified by simulated tap compaction.

#include "models/muse_glimmer/mg_r1_helpers.hpp"
#include "models/muse_glimmer/mg_w12_helpers.hpp"

#include "armature/morph_spec.hpp"

#include <cstdio>
#include <limits>
#include <random>
#include <span>
#include <vector>

using namespace stator::muse_glimmer;
namespace ac = armature::cache;

namespace {

int g_checks = 0, g_fail = 0;
#define CHECK(c)                                                             \
    do {                                                                     \
        ++g_checks;                                                          \
        if (!(c)) {                                                          \
            ++g_fail;                                                        \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
        }                                                                    \
    } while (0)

using Rng = std::mt19937_64;
uint32_t below(Rng& r, uint32_t n) { return static_cast<uint32_t>(r() % n); }

void prop_tail_absorb() {
    Rng rng(0x5147A11);
    static_assert(kMgTailAbsorbRows == 128u && kMgTailAbsorbRowsR1 == 64u, "R2 raised tail absorb 64 -> 128");
    CHECK(mg_prefill_take_rows(4096u, 4160u, 64u) == 4160u && mg_prefill_take_rows(4096u, 4161u, 64u) == 4096u);
    CHECK(mg_prefill_take_rows(4096u, 4224u, 128u) == 4224u && mg_prefill_take_rows(4096u, 4225u, 128u) == 4096u);
    CHECK(mg_prefill_take_rows(4096u, UINT32_MAX, 128u) == 4096u && mg_prefill_take_rows(4096u, 0u, 128u) == 0u);
    CHECK(mg_tail_absorb_rows(4096u, 16u) == 128u && mg_tail_absorb_rows(4096u, 16u, kMgTailAbsorbRowsR1) == 64u);
    CHECK(mg_tail_absorb_rows(128u, 16u) == 64u && mg_tail_absorb_rows(32u, 16u) == 16u &&
          mg_tail_absorb_rows(16u, 16u) == 0u);
    CHECK(mg_prefill_step_absorb(512u, 4096u, 4096u, 128u, false) == 128u);
    CHECK(mg_prefill_step_absorb(128u, 4096u, 4096u, 128u, false) == 64u);
    CHECK(mg_prefill_step_absorb(4096u, 4096u, 4096u, 128u, true) == 0u);
    CHECK(mg_prefill_step_absorb(4096u, 2048u, 4096u, 128u, false) == 0u);
    CHECK(mg_prefill_step_absorb(16u, 4096u, 4096u, 128u, false) == 0u);
    for (uint32_t trial = 0; trial < 20000u; ++trial) {
        const uint32_t chunk = 17u + below(rng, 4080u), total = 1u + below(rng, 20000u);
        const uint32_t cap = (trial % 3u) == 0u ? 0u : ((trial % 3u) == 1u ? kMgTailAbsorbRowsR1 : kMgTailAbsorbRows);
        const uint32_t ab  = cap != 0u ? mg_tail_absorb_rows(chunk, 16u, cap) : 0u;
        uint32_t       left = total, passes = 0u, last = 0u;
        bool           ok = true;
        while (left > 0u && ok) {
            last = mg_prefill_take_rows(chunk, left, ab);
            ok   = last >= 1u && last <= chunk + ab && last <= left && (last == left || last == chunk) &&
                 chunk + ab <= 4224u;
            left -= last;
            ++passes;
        }
        const uint32_t plain = (total + chunk - 1u) / chunk;
        ok = ok && (passes == plain || passes + 1u == plain) && (ab != 0u || passes == plain);
        if (passes > 1u) ok = ok && last > ab;  // a tail of <= ab rows was absorbed
        CHECK(ok);
    }
}

void prop_busy_chunk() {
    Rng rng(0xB057C400ULL);
    static_assert(kMgR2DefaultBusyChunk == 1024u, "R3 raised busy_chunk default 512 -> 1024");
    // Exact contract checks: default 1024, env override, explicit smaller cfg, rollback, strict_rows_exact bypass.
    CHECK(mg_resolve_busy_chunk(4096u, 2048u, nullptr, false, false) == 1024u);
    CHECK(mg_resolve_busy_chunk(4096u, 256u, nullptr, false, false) == 256u);
    CHECK(mg_resolve_busy_chunk(4096u, 2048u, "512", false, false) == 512u);
    CHECK(mg_resolve_busy_chunk(4096u, 2048u, "2048", false, false) == 2048u);
    CHECK(mg_resolve_busy_chunk(4096u, 2048u, "8", false, false) == 16u);
    CHECK(mg_resolve_busy_chunk(4096u, 2048u, "99999", false, false) == 4096u);
    CHECK(mg_resolve_busy_chunk(4096u, 2048u, "abc", false, false) == 1024u);
    CHECK(mg_resolve_busy_chunk(4096u, 2048u, "1024", /*disabled=*/true, false) == 4096u);
    CHECK(mg_resolve_busy_chunk(4096u, 2048u, "1024", false, /*strict_exact=*/true) == 4096u);
    CHECK(mg_effective_prefill_chunk(4096u, 1024u, 0u, false) == 4096u);
    CHECK(mg_effective_prefill_chunk(4096u, 1024u, 1u, false) == 1024u);
    CHECK(mg_effective_prefill_chunk(4096u, 1024u, 4u, false) == 1024u);
    CHECK(mg_effective_prefill_chunk(4096u, 1024u, 4u, true) == 4096u);

    // Randomized multi-request scheduling simulation: zero prefill starvation, zero full-4K decode stall when active
    // decoders exist, strict_rows_exact bypass, and strict Rmax = chunk_rows + tail_absorb bound on every step.
    for (uint32_t trial = 0; trial < 5000u; ++trial) {
        const uint32_t chunk_rows = 32u + below(rng, 4065u);  // [32, 4096]
        const uint32_t busy_cfg   = 16u + below(rng, 4081u);
        const bool     disabled   = (trial % 7u) == 0u;
        const bool     strict     = (trial % 5u) == 0u;
        const uint32_t tail_ab    = mg_tail_absorb_rows(chunk_rows, 16u, kMgTailAbsorbRows);
        const uint32_t rmax       = chunk_rows + tail_ab;
        const uint32_t busy_chunk = mg_resolve_busy_chunk(chunk_rows, busy_cfg, nullptr, disabled, strict, 16u);
        CHECK(busy_chunk >= 16u && busy_chunk <= chunk_rows);
        if (strict || disabled) CHECK(busy_chunk == chunk_rows);

        struct SimReq {
            uint32_t prompt = 0;
            uint32_t done   = 0;
            uint32_t gen    = 0;
            uint32_t target = 0;
        };
        const uint32_t      nreq = 1u + below(rng, 6u);
        std::vector<SimReq> reqs(nreq);
        uint32_t            total_prompt = 0u;
        for (uint32_t i = 0; i < nreq; ++i) {
            reqs[i].prompt = 1u + below(rng, 8500u);
            reqs[i].target = 1u + below(rng, 24u);
            total_prompt += reqs[i].prompt;
        }
        uint32_t ticks = 0u, pref_sum = 0u;
        bool     ok = true;
        while (ok) {
            uint32_t decoding = 0u, unfinished = 0u;
            for (const SimReq& r : reqs) {
                if (r.gen < r.target) {
                    ++unfinished;
                    if (r.done == r.prompt) ++decoding;
                }
            }
            if (unfinished == 0u) break;
            // FCFS: one prefill chunk for the oldest prefilling request.
            for (SimReq& r : reqs) {
                if (r.done >= r.prompt) continue;
                const uint32_t eff = mg_effective_prefill_chunk(chunk_rows, busy_chunk, decoding, strict, 16u);
                if (decoding == 0u || strict) ok = ok && (eff == chunk_rows);
                else ok = ok && (eff == busy_chunk);
                const uint32_t ab = mg_prefill_step_absorb(eff, chunk_rows, chunk_rows, tail_ab, strict, 16u);
                const uint32_t n  = mg_prefill_take_rows(eff, r.prompt - r.done, ab);
                ok = ok && n >= 1u && n <= r.prompt - r.done && n <= eff + ab && n <= rmax;
                r.done += n;
                pref_sum += n;
                break;
            }
            // One decode step for every decoding request.
            for (SimReq& r : reqs) {
                if (r.done == r.prompt && r.gen < r.target) ++r.gen;
            }
            if (++ticks > total_prompt + 1000u) ok = false;  // starvation guard
        }
        CHECK(ok && pref_sum == total_prompt);
    }
}

void prop_pending_taps() {
    Rng rng(0x7A95);
    for (uint32_t trial = 0; trial < 20000u; ++trial) {
        MgPendingTaps         pt{};
        std::vector<uint32_t> segs;
        const uint32_t        pos0 = below(rng, 100000u);
        uint32_t              rows = 0u;
        for (;;) {
            const uint32_t n   = 1u + below(rng, (trial % 3u) == 0u ? 64u : 16u);
            const bool     fit = rows + n <= kMgPendingTapRows;
            CHECK(pt.can_append(pos0 + rows, n) == fit);
            if (rows > 0u) CHECK(!pt.can_append(pos0 + rows + 1u, 1u));  // hole
            if (!fit) break;
            CHECK(pt.append(pos0 + rows, n) == rows);
            segs.push_back(n);
            rows += n;
            if (below(rng, 5u) == 0u) break;
        }
        // Segment start rows, to check the boundaries of the long ones.
        uint32_t next = 0u, calls = 0u;
        bool     ok = true;
        while (!pt.empty() && ok) {
            const MgPendingTaps::Call c = pt.next();
            ok = c.n >= 1u && c.row == next && c.pos == pos0 + next && c.row + c.n <= rows;
            uint32_t lo = 0u;
            for (const uint32_t s : segs) {
                const uint32_t hi = lo + s;
                const bool     overlap = c.row < hi && c.row + c.n > lo;
                if (overlap && s > kMgPendingTapSmall) ok = ok && c.row == lo && c.n == s;
                lo = hi;
            }
            bool is_long = false;
            lo           = 0u;
            for (const uint32_t s : segs) {
                is_long = is_long || (c.row == lo && c.n == s && s > kMgPendingTapSmall);
                lo += s;
            }
            ok = ok && (is_long || c.n <= kMgPendingTapSmall);
            next += c.n;
            pt.advance(c.n);
            ++calls;
        }
        CHECK(ok && next == rows && calls <= segs.size() + rows / kMgPendingTapSmall);
        CHECK(pt.empty() && pt.nseg == 0u && pt.done == 0u);
    }
}

void prop_bypass() {
    Rng               rng(0xB1FA55);
    const MgMorphCost c{};
    CHECK(!mg_morph_bypass(0.0, 15u, 3.0, 1u, c) && !mg_morph_bypass(5.0, 0u, 0.0, 1u, c));
    CHECK(!mg_morph_bypass(1.0, 2u, 3.0, 1u, c));   // weak chain vs a typical DFlash-2 step
    CHECK(mg_morph_bypass(12.0, 15u, 3.0, 1u, c));  // confident copy
    CHECK(mg_morph_bypass(3.2, 6u, 3.0, 1u, c) && !mg_morph_bypass(3.2, 6u, 3.0, 4u, c));  // leaving a 4-slot batch costs
    for (uint32_t t = 0; t < 20000u; ++t) {
        const double   em = below(rng, 6300u) / 100.0, en = below(rng, 1500u) / 100.0, de = below(rng, 200u) / 100.0;
        const uint32_t k = 1u + below(rng, 63u), sh = 1u + below(rng, 4u);
        const bool     b = mg_morph_bypass(em, k, en, sh, c);
        CHECK(!b || mg_morph_bypass(em + de, k, en, sh, c));
        CHECK(b || !mg_morph_bypass(em, k, en + de, sh, c));
        CHECK(b || sh == 4u || !mg_morph_bypass(em, k, en, sh + 1u, c));
    }
}

void prop_harvest() {
    Rng rng(0x4A57);
    for (uint32_t trial = 0; trial < 300u; ++trial) {
        MgSpecTree t{};
        t.n_nodes   = 1u + below(rng, kMgTreeMaxNodes);
        t.ids[0]    = 5;
        t.parent[0] = -1;
        for (uint32_t i = 1u; i < t.n_nodes; ++i) {
            t.parent[i] = static_cast<int32_t>(below(rng, i));
            t.depth[i]  = t.depth[t.parent[i]] + 1;
            t.ids[i]    = static_cast<int32_t>(10u + i);  // distinct
        }
        ac::DraftTreeNode nodes[kMgTreeMaxNodes];
        const uint32_t    nn = mg_morph_tree_nodes(t, nodes);
        CHECK(nn == t.n_nodes - 1u);
        bool ok = true;
        for (uint32_t i = 0; i < nn; ++i)
            ok = ok && nodes[i].token_id == t.ids[i + 1u] && nodes[i].parent_idx == t.parent[i + 1u] - 1 &&
                 nodes[i].parent_idx < static_cast<int32_t>(i) && nodes[i].depth == static_cast<uint32_t>(t.depth[i + 1u]);
        CHECK(ok);
    }
    // End to end on a periodic stream: observe (before the commit, as the engine does), commit, draft. The drafts must end
    // up matching the stream, and every one of them must be a legal token.
    const int32_t        stop[1] = {999};
    ac::MorphSpecDrafter d(ac::MorphSpecConfig::compact_slot_preset(), stop);
    std::vector<int32_t> stream;
    for (uint32_t i = 0; i < 600u; ++i) stream.push_back(static_cast<int32_t>(20u + (i % 23u) * 3u));
    d.ingest_prompt(std::span<const int32_t>(stream).first(100));
    size_t   at = 100u;
    uint32_t steps = 0u, accepted = 0u;
    while (at + 20u < stream.size()) {
        int32_t        draft[15];
        double         ex = 0.0;
        const uint32_t k  = d.propose_chain(draft, &ex);
        CHECK(k <= 15u && ex >= 0.0 && ex <= double(k) + 1e-9);
        uint32_t acc = 0u;
        while (acc < k && draft[acc] == stream[at + acc]) ++acc;
        std::vector<int32_t> tgt(k + 1u, 1);
        for (uint32_t r = 0; r <= acc; ++r) tgt[r] = stream[at + r];
        d.observe_verify_greedy(std::span<const int32_t>(draft, k), tgt, acc);
        d.record_outcome(k, acc);
        d.ingest_committed(std::span<const int32_t>(stream).subspan(at, acc + 1u));
        at += acc + 1u;
        accepted += acc;
        ++steps;
    }
    CHECK(steps > 0u && accepted > 5u * steps);
}

void prop_multi_grafts_flat32() {
    Rng rng(0x68AF732ULL);
    // 1. Randomized raw MorphGraft packing: disjoint first tokens, vocab bounds, depth cap, spine-prefix filtering.
    for (uint32_t trial = 0; trial < 5000u; ++trial) {
        const uint32_t vocab     = 64u + below(rng, 500u);
        const uint32_t max_depth = below(rng, 18u);  // 0..17
        const uint32_t n_raw     = below(rng, 10u);
        std::vector<ac::MorphGraft> raw(n_raw);
        for (uint32_t i = 0; i < n_raw; ++i) {
            raw[i].length = below(rng, ac::MorphGraft::kMaxDepth + 2u);
            for (uint32_t j = 0; j < ac::MorphGraft::kMaxDepth; ++j) {
                const uint32_t r = below(rng, 20u);
                raw[i].tokens[j] = (r == 0u) ? -1 : ((r == 1u) ? static_cast<int32_t>(vocab + 5u)
                                                               : static_cast<int32_t>(below(rng, vocab)));
            }
        }
        const uint32_t       sp_len = below(rng, 6u);
        std::vector<int32_t> spine(sp_len);
        for (uint32_t j = 0; j < sp_len; ++j) spine[j] = static_cast<int32_t>(below(rng, vocab));
        const MgMultiGraftPack pk = mg_pack_multi_grafts_from_raw(raw, max_depth, vocab, spine);
        bool                   ok = pk.count <= kMgMaxSuffixGrafts;
        const uint32_t         dc = std::min<uint32_t>(max_depth, kMgTreeMaxDraft);
        if (dc == 0u) ok = ok && pk.count == 0u;
        for (uint32_t i = 0; i < pk.count && ok; ++i) {
            ok = ok && pk.len[i] >= 1u && pk.len[i] <= dc;
            for (uint32_t j = 0; j < pk.len[i] && ok; ++j) {
                ok = ok && pk.ids[i][j] >= 0 && static_cast<uint32_t>(pk.ids[i][j]) < vocab;
            }
            for (uint32_t j = 0; j < i && ok; ++j) ok = ok && (pk.ids[i][0] != pk.ids[j][0]);  // pairwise disjoint
            if (pk.len[i] <= spine.size()) {
                bool same = true;
                for (uint32_t j = 0; j < pk.len[i]; ++j) same = same && (pk.ids[i][j] == spine[j]);
                ok = ok && !same;  // guaranteed-spine prefix dropped
            }
        }
        CHECK(ok);
    }

    // 2. End-to-end MorphSpecDrafter::propose_multi_grafts -> mg_tree_build_adaptive32 (flat32 & budget=16):
    //    verify disjoint branches, unique siblings, topological order, and 0-bit greedy equivalence vs ungrafted tree.
    const uint32_t vocab = 1000u;
    const int32_t  stops[1] = {999};
    ac::MorphSpecDrafter d(ac::MorphSpecConfig::default_preset(), stops);
    const std::vector<int32_t> ctx = {10, 11, 12, 13, 14, 15};
    std::vector<int32_t>       prompt;
    const int32_t              branches[4][4] = {{200, 201, 202, 203},
                                                 {300, 301, 302, 303},
                                                 {400, 401, 402, 403},
                                                 {500, 501, 502, 503}};
    // Repeat each of the 4 distinct continuations after the same 6-token context so propose_multi_grafts finds them.
    for (int rep = 0; rep < 3; ++rep) {
        for (int b = 0; b < 4; ++b) {
            prompt.insert(prompt.end(), ctx.begin(), ctx.end());
            prompt.insert(prompt.end(), branches[b], branches[b] + 4);
            prompt.push_back(700 + rep * 10 + b);
        }
    }
    prompt.insert(prompt.end(), ctx.begin(), ctx.end());  // current anchor == 15
    d.ingest_prompt(prompt);

    const int32_t          dflash_chain[15] = {20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34};
    const int32_t          alt1[15]         = {40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54};
    const int32_t          alt2[15]         = {60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74};
    const int32_t          alt3[15]         = {80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94};
    const float            probs[15]        = {0.6f, 0.6f, 0.6f, 0.6f, 0.5f, 0.5f, 0.5f, 0.5f,
                                               0.4f, 0.4f, 0.4f, 0.4f, 0.3f, 0.3f, 0.3f};
    const MgMultiGraftPack pk               = mg_propose_multi_grafts_pack(d, 15u, vocab, std::span<const int32_t>(dflash_chain, 4));
    CHECK(pk.count >= 2u && pk.count <= kMgMaxSuffixGrafts);
    for (uint32_t i = 0; i < pk.count; ++i) {
        for (uint32_t j = 0; j < i; ++j) CHECK(pk.ids[i][0] != pk.ids[j][0]);
    }
    MgSuffixGraft gr[kMgMaxSuffixGrafts] = {};
    for (uint32_t i = 0; i < pk.count; ++i) {
        gr[i].match_depth = 0;
        gr[i].ids         = pk.ids[i];
        gr[i].len         = pk.len[i];
    }
    for (uint32_t budget : {32u, 20u, 16u}) {
        MgTreeBuildOptions bo{};
        bo.max_nodes = budget;
        bo.vocab     = vocab;
        MgSpecTree tr_g{}, tr_0{};
        uint32_t   gn = 0u;
        CHECK(mg_tree_build_adaptive32(15, dflash_chain, 15u, probs, alt1, nullptr, alt2, alt3, gr, pk.count, 100, &tr_g,
                                       bo, &gn)
                  .ok());
        CHECK(mg_tree_build_adaptive32(15, dflash_chain, 15u, probs, alt1, nullptr, alt2, alt3, nullptr, 0u, 100, &tr_0,
                                       bo)
                  .ok());
        CHECK(tr_g.n_nodes <= budget && tr_g.k <= 15u && gn > 0u);
        // Check topological order + unique siblings on every node.
        bool topo_ok = tr_g.parent[0] == -1 && tr_g.ids[0] == 15;
        for (uint32_t i = 1; i < tr_g.n_nodes && topo_ok; ++i) {
            topo_ok = topo_ok && tr_g.parent[i] >= 0 && static_cast<uint32_t>(tr_g.parent[i]) < i;
            for (uint32_t j = 1; j < i && topo_ok; ++j) {
                if (tr_g.parent[j] == tr_g.parent[i] && tr_g.ids[j] == tr_g.ids[i]) topo_ok = false;
            }
        }
        CHECK(topo_ok);
        // 0-bit greedy equivalence: a deterministic target function f(path) produces the exact same emitted token
        // stream whether verified through tr_g (multi-grafted) or tr_0 (ungrafted).
        for (uint32_t t = 0; t < 200u; ++t) {
            const uint64_t salt = rng();
            auto oracle_next = [&](const MgSpecTree& tr, uint32_t node) -> int32_t {
                uint64_t h = salt;
                int32_t  path[kMgTreeMaxNodes];
                uint32_t plen = 0u;
                for (int32_t cur = static_cast<int32_t>(node); cur >= 0; cur = tr.parent[cur]) path[plen++] = tr.ids[cur];
                for (uint32_t p = plen; p > 0u; --p) {
                    h ^= static_cast<uint64_t>(path[p - 1u]) + 0x9e3779b97f4a7c15ULL;
                    h *= 0xbf58476d1ce4e5b9ULL;
                }
                // Bias towards grafted branch tokens so multi-grafts actually accept!
                const uint32_t pick = static_cast<uint32_t>(h % 6u);
                if (pick < 4u && plen - 1u < 4u) return branches[pick][plen - 1u];
                return static_cast<int32_t>(h % vocab);
            };
            int32_t tgt_g[kMgTreeMaxNodes] = {}, tgt_0[kMgTreeMaxNodes] = {};
            for (uint32_t i = 0; i < tr_g.n_nodes; ++i) tgt_g[i] = oracle_next(tr_g, i);
            for (uint32_t i = 0; i < tr_0.n_nodes; ++i) tgt_0[i] = oracle_next(tr_0, i);
            MgTreeAccept acc_g{}, acc_0{};
            const uint32_t ng = mg_tree_accept_greedy(tr_g, tgt_g, 16u, &acc_g, nullptr, 0u);
            const uint32_t n0 = mg_tree_accept_greedy(tr_0, tgt_0, 16u, &acc_0, nullptr, 0u);
            const uint32_t cm = std::min(ng, n0);
            bool           eq = ng >= 1u && n0 >= 1u;
            for (uint32_t i = 0; i < cm; ++i) eq = eq && (acc_g.out_ids[i] == acc_0.out_ids[i]);
            CHECK(eq);
        }
    }
    // 3. Exact 2x3 branching prompt pattern (mirrors GPU test 8e-1): MUST NOT bypass DFlash-2 in BatchTree,
    //    and MUST emit >= 2 disjoint multi-graft branches into adaptive32 even at budget=16!
    {
        ac::MorphSpecDrafter d8e(ac::MorphSpecConfig::default_preset(), stops);
        std::vector<int32_t> p8e;
        for (int32_t i = 0; i < 16; ++i) p8e.push_back(800 + i);
        const int32_t c0 = 41, c1 = 42, c2 = 43, c3 = 44;
        for (int32_t rep = 0; rep < 2; ++rep) {
            for (int32_t b = 0; b < 3; ++b) {
                const int32_t t0 = 41 + 100 * (b + 1);
                p8e.insert(p8e.end(), {c0, c1, c2, c3, t0, t0 + 1, t0 + 2, t0 + 3, 700 + rep * 10 + b});
            }
        }
        p8e.insert(p8e.end(), {c0, c1, c2, c3});
        d8e.ingest_prompt(p8e);
        int32_t ch[kMgTreeMaxChain] = {};
        double  exp_acc             = 0.0;
        const uint32_t cn = d8e.propose_chain(std::span<int32_t>(ch, 15u), &exp_acc);
        CHECK(!mg_morph_bypass_in_batch(exp_acc, cn, kMgNeuralAcceptPrior, 4u, 16u, MgMorphCost{}));
        const MgMultiGraftPack pk8 =
            mg_propose_multi_grafts_pack(d8e, 15u, vocab, std::span<const int32_t>(dflash_chain, 4));
        CHECK(pk8.count >= 2u);
        MgSuffixGraft gr8[kMgMaxSuffixGrafts] = {};
        for (uint32_t i = 0; i < pk8.count; ++i) {
            gr8[i].match_depth = 0;
            gr8[i].ids         = pk8.ids[i];
            gr8[i].len         = pk8.len[i];
        }
        MgTreeBuildOptions bo{};
        bo.max_nodes = 16u;
        bo.vocab     = vocab;
        MgSpecTree tr8{};
        uint32_t   gn8 = 0u;
        CHECK(mg_tree_build_adaptive32(c3, dflash_chain, 15u, probs, alt1, nullptr, alt2, alt3, gr8, pk8.count, 100,
                                       &tr8, bo, &gn8)
                  .ok());
        CHECK(gn8 > 0u);
    }
}

void prop_batch_tree_mixed() {
    Rng               rng(0xBA7C4D72ULL);
    const MgMorphCost c{};
    // 1. In-batch MorphSpec bypass cost model: monotone & weak chains never bypass DFlash-2.
    CHECK(!mg_morph_bypass_in_batch(0.0, 8u, 3.0, 4u, 16u, c));
    CHECK(!mg_morph_bypass_in_batch(0.8, 2u, 3.0, 4u, 16u, c));
    CHECK(mg_morph_bypass_in_batch(10.0, 12u, 3.0, 4u, 16u, c));
    CHECK(mg_morph_bypass_in_batch(10.0, 12u, 3.0, 2u, 32u, c));
    for (uint32_t t = 0; t < 5000u; ++t) {
        const double   em = below(rng, 3200u) / 100.0, en = below(rng, 1500u) / 100.0, de = below(rng, 200u) / 100.0;
        const uint32_t sh = 2u + below(rng, 3u);  // 2..4
        const uint32_t sb = mg_batch_tree_slot_budget(sh, 32u);
        const uint32_t k  = 1u + below(rng, 32u);
        const bool     b  = mg_morph_bypass_in_batch(em, k, en, sh, sb, c);
        CHECK(!b || mg_morph_bypass_in_batch(em + de, k, en, sh, sb, c));
        CHECK(b || !mg_morph_bypass_in_batch(em, k, en + de, sh, sb, c));
    }

    // 2. Duplicate slot rejection in mg_plan_batch_ingest.
    {
        const uint32_t slots[2]   = {1u, 1u};
        const uint32_t offs[2]    = {0u, 16u};
        const uint32_t strides[2] = {16u, 16u};
        const uint32_t pos0[2]    = {10u, 20u};
        const uint32_t emit[2]    = {4u, 4u};
        const bool     surv[2]    = {true, true};
        const bool     def[2]     = {false, true};
        CHECK(!mg_plan_batch_ingest(slots, offs, strides, pos0, emit, surv, def, 2u).valid);
    }

    // 3. 5,000 randomized mixed MorphSpec (chain64) + DFlash (adaptive32) BatchTree packing & in-place tap compaction.
    for (uint32_t trial = 0; trial < 5000u; ++trial) {
        const uint32_t B      = 2u + below(rng, 3u);  // 2..4
        const uint32_t base_n = 16u + below(rng, 49u);
        const uint32_t budget = mg_batch_tree_slot_budget(B, base_n);
        uint32_t       pool[16];
        for (uint32_t i = 0; i < 16u; ++i) pool[i] = i;
        for (uint32_t i = 15u; i > 0u; --i) std::swap(pool[i], pool[below(rng, i + 1u)]);

        uint32_t   r_slots[4] = {}, r_aidx[4] = {}, r_nodes[4] = {};
        bool       r_morph[4] = {};
        MgSpecTree r_trees[4];
        for (uint32_t i = 0; i < B; ++i) {
            r_slots[i] = pool[i];
            r_aidx[i]  = i;
            r_morph[i] = (below(rng, 2u) != 0u);
            const uint32_t k = 1u + below(rng, std::min<uint32_t>(budget - 1u, r_morph[i] ? kMgTreeMaxChain : kMgTreeMaxDraft));
            int32_t        ch[kMgTreeMaxChain];
            for (uint32_t j = 0; j < k; ++j) ch[j] = static_cast<int32_t>(100u + i * 100u + j);
            MgTreeBuildOptions bo{};
            bo.max_nodes = budget;
            bo.vocab     = 10000u;
            if (r_morph[i]) {
                CHECK(mg_tree_build_chain64(10, ch, k, 50, &r_trees[i], bo).ok());
            } else {
                int32_t a1[kMgTreeMaxDraft];
                for (uint32_t j = 0; j < k; ++j) a1[j] = static_cast<int32_t>(5000u + i * 100u + j);
                CHECK(mg_tree_build_adaptive32(10, ch, k, nullptr, a1, nullptr, nullptr, nullptr, nullptr, 0u, 50,
                                               &r_trees[i], bo)
                          .ok());
            }
            r_nodes[i] = r_trees[i].n_nodes;
        }
        MgBatchTreeLayout lay{};
        CHECK(mg_pack_batch_tree_layout(r_slots, r_aidx, r_nodes, B, budget, &lay));
        CHECK(lay.n_slots == B && lay.total_rows <= kMgBatchTreeMaxRows);

        uint32_t slots_o[4] = {}, offs_o[4] = {}, strides_o[4] = {}, pos0_o[4] = {}, emit_o[4] = {};
        bool     surv_o[4] = {}, def_o[4] = {};
        int32_t  paths[4][kMgTreeMaxEmit] = {};
        for (uint32_t bi = 0; bi < B; ++bi) {
            const uint32_t orig = lay.slices[bi].active_idx;
            slots_o[bi]         = lay.slices[bi].slot;
            offs_o[bi]          = lay.slices[bi].row_off;
            strides_o[bi]       = lay.slices[bi].row_stride;
            pos0_o[bi]          = 50u + bi * 10u;
            surv_o[bi]          = below(rng, 5u) != 0u;
            def_o[bi]           = r_morph[orig];
            // Pick a valid topological path inside r_trees[orig] (depth 0 .. random accepted leaf).
            const MgSpecTree& tr = r_trees[orig];
            uint32_t          leaf = below(rng, tr.n_nodes);
            int32_t           rev[kMgTreeMaxEmit];
            uint32_t          len = 0u;
            for (int32_t cur = static_cast<int32_t>(leaf); cur >= 0; cur = tr.parent[cur]) rev[len++] = cur;
            emit_o[bi] = len;
            for (uint32_t j = 0; j < len; ++j) paths[bi][j] = rev[len - 1u - j];
        }

        const MgBatchIngestPlan ip =
            mg_plan_batch_ingest(slots_o, offs_o, strides_o, pos0_o, emit_o, surv_o, def_o, B);
        CHECK(ip.valid && ip.total_rows <= kMgTreeMaxNodes);

        // Simulate in-place tap compaction (deferred first to >= 64, then non-deferred in-place to [0..total_rows))
        // and verify bit-exact identity of every surviving slot's compacted tap rows!
        std::vector<uint32_t> taps(64u + 4u * 64u, 0u);
        for (uint32_t r = 0; r < lay.total_rows; ++r) taps[r] = 0xA0000000u + r;
        const std::vector<uint32_t> orig_taps = taps;
        bool                        sim_ok    = true;
        uint32_t                    seen_surv = 0u;
        for (uint32_t di = 0; di < ip.n_defer; ++di) {
            const uint32_t bi = ip.defer_bi[di];
            ++seen_surv;
            const uint32_t dst0 = 64u + bi * 64u;
            for (uint32_t j = 0; j < emit_o[bi]; ++j) {
                const uint32_t src = offs_o[bi] + static_cast<uint32_t>(paths[bi][j]);
                taps[dst0 + j]     = taps[src];
                sim_ok             = sim_ok && (taps[dst0 + j] == orig_taps[src]);
            }
        }
        for (uint32_t ii = 0; ii < ip.n_ingest; ++ii) {
            const MgBatchIngestSlice& s = ip.items[ii];
            ++seen_surv;
            for (uint32_t j = 0; j < s.n; ++j) {
                const uint32_t dst = s.dst_row0 + j;
                const uint32_t src = offs_o[s.batch_idx] + static_cast<uint32_t>(paths[s.batch_idx][j]);
                sim_ok             = sim_ok && (dst <= src);  // strict no-alias invariant
                taps[dst]          = taps[src];
                sim_ok             = sim_ok && (taps[dst] == orig_taps[src]);
            }
        }
        uint32_t exp_surv = 0u;
        for (uint32_t bi = 0; bi < B; ++bi) exp_surv += surv_o[bi] ? 1u : 0u;
        CHECK(sim_ok && seen_surv == exp_surv);
    }
}

void prop_r3_morph_curve() {
    Rng rng(0x523C02FEULL);
    ac::VerifyLatencyCurve vc = mg_default_verify_curve();
    ac::DraftLatencyEma    de = mg_default_draft_ema(5.5);

    // Online EMA updates converge monotonically and ignore bad observations.
    for (int i = 0; i < 20; ++i) {
        vc.observe(1u, 1u, 58.0);
        vc.observe(1u, 32u, 62.0);
        vc.observe(4u, 64u, 68.0);
        de.observe(15u, 6.2);
    }
    vc.observe(0u, 10u, 50.0);
    vc.observe(1u, 10u, -1.0);
    de.observe(0u, 5.0);
    de.observe(15u, -2.0);
    CHECK(vc.predict_ms(1u, 1u) > 50.0 && vc.predict_ms(1u, 32u) >= vc.predict_ms(1u, 1u));
    CHECK(de.predict_ms(15u) > 5.0 && de.predict_ms(0u) == 0.0);

    // High-confidence chain beats DFlash-2; weak / NaN / zero chains never bypass.
    const float strong[8] = {0.95f, 0.95f, 0.95f, 0.95f, 0.95f, 0.95f, 0.95f, 0.95f};
    const float weak[8]   = {0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f};
    const float nan_p[4]  = {std::numeric_limits<float>::quiet_NaN(), 0.99f, 0.99f, 0.99f};
    CHECK(mg_morph_bypass_depth_curve(strong, 8u, 3.0, 1u, 32u, false, vc, de) == 8u);
    CHECK(mg_morph_bypass_depth_curve(strong, 8u, 3.0, 4u, 16u, true, vc, de) == 8u);
    CHECK(mg_morph_bypass_depth_curve(weak, 8u, 3.0, 1u, 32u, false, vc, de) == 0u);
    CHECK(mg_morph_bypass_depth_curve(weak, 8u, 3.0, 4u, 16u, true, vc, de) == 0u);
    CHECK(mg_morph_bypass_depth_curve(nan_p, 4u, 3.0, 1u, 32u, false, vc, de) == 0u);

    // Decaying-tail chain: must trim useless zero-prob tail instead of paying verify slope for dead rows.
    ac::VerifyLatencyCurve steep = mg_default_verify_curve();
    steep.default_anchor_ms      = 20.0;
    steep.default_slope_ms       = 2.0;
    const float tail_drop[10]    = {0.98f, 0.98f, 0.98f, 0.98f, 0.98f, 0.01f, 0.01f, 0.01f, 0.01f, 0.01f};
    const uint32_t d_opt         = mg_morph_bypass_depth_curve(tail_drop, 10u, 2.0, 1u, 16u, false, steep, de);
    CHECK(d_opt >= 4u && d_opt <= 5u);

    // End-to-end MorphSpecDrafter::propose_chain_with_probs on the 2x3 branching prompt (must NOT bypass!).
    {
        const int32_t        stops[1] = {999};
        ac::MorphSpecDrafter d8e(ac::MorphSpecConfig::default_preset(), stops);
        std::vector<int32_t> p8e;
        for (int32_t i = 0; i < 16; ++i) p8e.push_back(800 + i);
        const int32_t c0 = 41, c1 = 42, c2 = 43, c3 = 44;
        for (int32_t rep = 0; rep < 2; ++rep) {
            for (int32_t b = 0; b < 3; ++b) {
                const int32_t t0 = 41 + 100 * (b + 1);
                p8e.insert(p8e.end(), {c0, c1, c2, c3, t0, t0 + 1, t0 + 2, t0 + 3, 700 + rep * 10 + b});
            }
        }
        p8e.insert(p8e.end(), {c0, c1, c2, c3});
        d8e.ingest_prompt(p8e);
        int32_t        toks[15]  = {};
        float          probs[15] = {};
        double         exp_acc   = 0.0;
        const uint32_t cn        = d8e.propose_chain_with_probs(toks, probs, &exp_acc);
        CHECK(mg_morph_bypass_depth_curve(std::span<const float>(probs, cn), cn, kMgNeuralAcceptPrior, 4u, 16u, true,
                                          vc, de) == 0u);
    }

    // Randomized monotonicity: raising neural_expected never turns a decline into a bypass.
    for (uint32_t t = 0u; t < 4000u; ++t) {
        const uint32_t k = 1u + below(rng, 15u);
        float          p[15]{};
        for (uint32_t i = 0u; i < k; ++i) p[i] = float(below(rng, 101u)) / 100.0f;
        const double   en       = double(below(rng, 1200u)) / 100.0;
        const double   de_en    = double(1u + below(rng, 200u)) / 100.0;
        const uint32_t sh       = 1u + below(rng, 4u);
        const uint32_t sb       = mg_batch_tree_slot_budget(sh, 32u);
        const bool     in_batch = (sh > 1u) && ((t & 1u) != 0u);
        const uint32_t d1       = mg_morph_bypass_depth_curve(std::span<const float>(p, k), k, en, sh, sb, in_batch, vc, de);
        const uint32_t d2       = mg_morph_bypass_depth_curve(std::span<const float>(p, k), k, en + de_en, sh, sb, in_batch, vc, de);
        CHECK(d1 <= k && d2 <= k);
        if (in_batch && sb >= 2u) CHECK(d1 < sb && d2 < sb);
        CHECK(d1 != 0u || d2 == 0u);
    }
}

} // namespace

int main() {
    prop_tail_absorb();
    prop_busy_chunk();
    prop_pending_taps();
    prop_bypass();
    prop_harvest();
    prop_multi_grafts_flat32();
    prop_batch_tree_mixed();
    prop_r3_morph_curve();
    std::printf("prop_mg_r1_helpers: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail != 0 ? 1 : 0;
}
