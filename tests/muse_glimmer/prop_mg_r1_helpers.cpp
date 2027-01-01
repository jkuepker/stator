// tests/muse_glimmer/prop_mg_r1_helpers.cpp — host property tests (fixed seed) of the Round 1 helpers:
//   * tail absorption: passes cover the prompt exactly, never exceed chunk + absorb rows, leave no short tail behind a
//     full chunk, and equal the plain partition when absorption is off.
//   * MgPendingTaps: the replay covers every deferred row once and in order, issues a > 16-row segment as its own call and
//     everything else in <= 16-row calls.
//   * mg_morph_bypass: monotone in both expectations; a weak chain never replaces DFlash-2.
//   * mg_morph_tree_nodes + MorphSpecDrafter: harvest of random verify trees, then drafting of a repetitive stream.

#include "models/muse_glimmer/mg_r1_helpers.hpp"

#include "armature/morph_spec.hpp"

#include <cstdio>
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
    CHECK(mg_prefill_take_rows(4096u, 4160u, 64u) == 4160u && mg_prefill_take_rows(4096u, 4161u, 64u) == 4096u);
    CHECK(mg_prefill_take_rows(4096u, UINT32_MAX, 64u) == 4096u && mg_prefill_take_rows(4096u, 0u, 64u) == 0u);
    CHECK(mg_tail_absorb_rows(4096u, 16u) == 64u && mg_tail_absorb_rows(32u, 16u) == 16u && mg_tail_absorb_rows(16u, 16u) == 0u);
    for (uint32_t trial = 0; trial < 20000u; ++trial) {
        const uint32_t chunk = 17u + below(rng, 4080u), total = 1u + below(rng, 20000u);
        const uint32_t ab = (trial & 1u) != 0u ? mg_tail_absorb_rows(chunk, 16u) : 0u;
        uint32_t       left = total, passes = 0u, last = 0u;
        bool           ok = true;
        while (left > 0u && ok) {
            last = mg_prefill_take_rows(chunk, left, ab);
            ok   = last >= 1u && last <= chunk + ab && last <= left && (last == left || last == chunk);
            left -= last;
            ++passes;
        }
        const uint32_t plain = (total + chunk - 1u) / chunk;
        ok = ok && (passes == plain || passes + 1u == plain) && (ab != 0u || passes == plain);
        if (passes > 1u) ok = ok && last > ab;  // a tail of <= ab rows was absorbed
        CHECK(ok);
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

} // namespace

int main() {
    prop_tail_absorb();
    prop_pending_taps();
    prop_bypass();
    prop_harvest();
    std::printf("prop_mg_r1_helpers: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail != 0 ? 1 : 0;
}
