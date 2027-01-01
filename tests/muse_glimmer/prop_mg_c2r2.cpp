// tests/muse_glimmer/prop_mg_c2r2.cpp — host property tests (fixed seed) of the Campaign 2 Round 2 helpers:
//   * burst drain: scheduler simulation built from the engine's own predicates (termination, a burst is fully prefilled
//     at the full chunk before its first decode step, an established stream decodes on every tick, rollback).
//   * busy_chunk: cfg value honored with the drain on, Round 3 1024-row default under the rollback.
//   * multi-slot tree launches: slot validation against a brute-force row-ownership map, including huge offsets.
//   * tree split plan: a single split only for <= 128 visible history keys (so combine is never redundant at 1K / 4K).

#include "models/muse_glimmer/kernels/mg_tree_attn_mma.hpp"
#include "models/muse_glimmer/mg_c2r2_helpers.hpp"
#include "models/muse_glimmer/mg_r1_helpers.hpp"

#include <algorithm>
#include <cstdio>
#include <random>
#include <vector>

using namespace stator::muse_glimmer;

namespace {

int g_checks = 0, g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        ++g_checks;                                                           \
        if (!(c)) {                                                           \
            ++g_fail;                                                         \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
        }                                                                     \
    } while (0)

using Rng = std::mt19937_64;
uint32_t below(Rng& r, uint32_t n) { return static_cast<uint32_t>(r() % n); }

struct Req {
    uint32_t arrival = 0, prompt = 0, max_new = 0;  // arrival: tick
    uint32_t done_rows = 0, gen = 0;
    bool     admitted = false, decoding = false, done = false;
};

struct SimResult {
    bool     finished         = false;
    uint32_t stalled          = 0;  // ticks on which a decoder with gen >= 2 got no decode step
    uint32_t drain_prefills   = 0;
    uint32_t late_full        = 0;  // prefill chunks above busy_chunk while an established stream decodes
    uint32_t prefilled_at_dec = 0;  // requests prefilled when the first decode step runs
    bool     any_dec          = false;
};

// Mirrors MuseGlimmerEngine worker_loop: admit -> one prefill chunk -> (drain: next tick | decode every decoder).
SimResult simulate(std::vector<Req>& rs, uint32_t slots, uint32_t chunk, uint32_t busy, bool on, Rng& rng) {
    SimResult out;
    for (uint32_t tick = 0; tick < 200000u; ++tick) {
        uint32_t used = 0u;
        for (const Req& r : rs) used += r.admitted && !r.done ? 1u : 0u;
        for (Req& r : rs) {
            if (!r.admitted && r.arrival <= tick && used < slots) {
                r.admitted = true;
                ++used;
            }
        }
        uint32_t   dec = 0u, pre = 0u, max_gen = 0u;
        const auto count = [&] {
            dec = pre = max_gen = 0u;
            for (const Req& r : rs) {
                if (!r.admitted || r.done) continue;
                if (r.decoding) {
                    ++dec;
                    max_gen = std::max(max_gen, r.gen);
                } else {
                    ++pre;
                }
            }
        };
        count();
        const bool draining = mg_c2r2_burst_drain(on, pre, dec, max_gen);
        for (Req& r : rs) {
            if (!r.admitted || r.done || r.decoding) continue;
            const uint32_t eff = mg_effective_prefill_chunk(chunk, busy, draining ? 0u : dec, false);
            const uint32_t n   = std::min(eff, r.prompt - r.done_rows);
            CHECK(n > 0u);
            if (draining) {
                ++out.drain_prefills;
                CHECK(eff == chunk);
            }
            if (dec > 0u && max_gen >= 2u && n > busy) ++out.late_full;
            r.done_rows += n;
            if (r.done_rows == r.prompt) {
                r.decoding = true;
                r.gen      = 1u;
                r.done     = r.gen >= r.max_new;
            }
            break;
        }
        count();
        uint64_t queued = 0u;
        used            = 0u;
        for (const Req& r : rs) {
            queued += !r.admitted && r.arrival <= tick + 1u ? 1u : 0u;
            used += r.admitted && !r.done ? 1u : 0u;
        }
        if (mg_c2r2_burst_drain(on, mg_c2r2_waiting_prefills(pre, queued, slots - used), dec, max_gen)) {
            if (max_gen >= 2u) ++out.stalled;
            continue;
        }
        if (dec > 0u && !out.any_dec) {
            out.any_dec = true;
            for (const Req& r : rs) out.prefilled_at_dec += r.done_rows == r.prompt ? 1u : 0u;
        }
        bool all_done = true;
        for (Req& r : rs) {
            if (r.admitted && !r.done && r.decoding) {
                r.gen += 1u + below(rng, 15u);
                r.done = r.gen >= r.max_new;
            }
            all_done = all_done && r.done;
        }
        if (all_done) {
            out.finished = true;
            break;
        }
    }
    return out;
}

void prop_burst_drain() {
    CHECK(mg_c2r2_burst_drain(true, 1, 1, 0) && mg_c2r2_burst_drain(true, 3, 1, 1));
    CHECK(!mg_c2r2_burst_drain(true, 1, 1, 2) && !mg_c2r2_burst_drain(true, 0, 1, 1));
    CHECK(!mg_c2r2_burst_drain(true, 1, 0, 0) && !mg_c2r2_burst_drain(false, 1, 1, 0));
    CHECK(mg_c2r2_waiting_prefills(1, 0, 3) == 1 && mg_c2r2_waiting_prefills(1, 5, 2) == 3);
    CHECK(mg_c2r2_waiting_prefills(0, UINT64_MAX, 4) == 4 && mg_c2r2_waiting_prefills(2, 1ull << 32, 0) == 2);

    Rng      rng(0xC2B2D);
    uint32_t drained = 0u;
    for (uint32_t trial = 0; trial < 4000u; ++trial) {
        const uint32_t chunk = 4096u, busy = 2048u, slots = 1u + below(rng, 8u), n = 1u + below(rng, 12u);
        const bool     burst = (trial & 1u) != 0u;  // one tick-0 burst of at most `slots` requests
        std::vector<Req> rs(burst ? std::min(n, slots) : n);
        for (Req& r : rs) {
            r.arrival = burst ? 0u : below(rng, 40u);
            r.prompt  = 1u + below(rng, 12000u);
            r.max_new = 2u + below(rng, 200u);
        }
        std::vector<Req> off = rs;
        const SimResult  a   = simulate(rs, slots, chunk, busy, true, rng);
        CHECK(a.finished && a.stalled == 0u && a.late_full == 0u);
        if (burst) CHECK(a.any_dec && a.prefilled_at_dec == rs.size());
        drained += a.drain_prefills;
        const SimResult b = simulate(off, slots, chunk, busy, false, rng);
        CHECK(b.finished && b.drain_prefills == 0u && b.stalled == 0u);
    }
    CHECK(drained > 0u);
}

void prop_busy_chunk() {
    const auto on = [](uint32_t c, uint32_t cfg) {
        return mg_resolve_busy_chunk(c, cfg, nullptr, false, false, 64, true);
    };
    const auto off = [](uint32_t c, uint32_t cfg) { return mg_resolve_busy_chunk(c, cfg, nullptr, false, false, 64); };
    CHECK(on(4096, 0) == 2048 && on(4096, 2048) == 2048 && on(4096, 3000) == 3000 && on(4096, 512) == 512);
    CHECK(on(1536, 2048) == 1536 && on(4096, 1) == 64 && on(64, 2048) == 64);
    CHECK(off(4096, 0) == 1024 && off(4096, 2048) == 1024 && off(4096, 512) == 512);
    CHECK(mg_resolve_busy_chunk(4096, 2048, "768", false, false, 64, true) == 768);  // the env still wins
    Rng rng(0xC2B5C);
    for (uint32_t i = 0; i < 20000u; ++i) {
        const uint32_t c = 1u + below(rng, 8192u), cfg = (i % 7u) == 0u ? UINT32_MAX : below(rng, 9000u);
        const uint32_t v = on(c, cfg);
        CHECK(v <= c && v >= std::min(c, 64u) && v >= off(c, cfg));
        CHECK(mg_resolve_busy_chunk(c, cfg, nullptr, true, false, 64, true) == c);
        CHECK(mg_resolve_busy_chunk(c, cfg, nullptr, false, true, 64, true) == c);
    }
}

void prop_batch_slots() {
    Rng                 rng(0xC2B27);
    MgBatchTreeSlotDesc d[kMgBatchTreeZ + 1u];
    CHECK(!mg_batch_tree_slots_ok(nullptr, 1, 1) && !mg_batch_tree_slots_ok(d, 0, 1));
    CHECK(!mg_batch_tree_slots_ok(d, 5, 1) && !mg_batch_tree_slots_ok(d, 1, 0));
    CHECK(!mg_batch_tree_slots_ok(d, 1, 65) && mg_batch_tree_slots_ok(d, 1, 64));
    uint32_t good = 0u;
    for (uint32_t i = 0; i < 50000u; ++i) {
        const uint32_t n = 1u + below(rng, 4u), rows = 1u + below(rng, i % 2u == 0u ? 64u : 16u);
        bool           want      = true;
        uint32_t       owner[64] = {};
        for (uint32_t b = 0; b < n; ++b) {
            d[b].row_off = i % 3u == 0u ? uint64_t(b) * rows : below(rng, 70u);
            if (below(rng, 50u) == 0u) d[b].row_off = UINT64_MAX - below(rng, 64u);  // row_off + rows would wrap
            for (uint32_t t = 0; t < rows; ++t) {
                const uint64_t row = d[b].row_off + t;
                if (d[b].row_off >= 64u || row >= 64u || owner[row]++ != 0u) want = false;
            }
        }
        CHECK(mg_batch_tree_slots_ok(d, n, rows) == want);
        good += want ? 1u : 0u;
    }
    CHECK(good > 1000u);
}

void prop_split_plan() {
    for (int64_t hist = 1; hist <= 40000; ++hist) {
        for (const bool paged : {false, true}) {
            const auto p = kernels::mg_tree_mma_split_plan(hist, paged, 2112u, 2048u, true);
            CHECK((p.n_splits == 1u) == (hist - p.tile_base <= 128));
            if (hist >= 1024) CHECK(p.n_splits >= 4u);
        }
    }
}

}  // namespace

int main() {
    prop_burst_drain();
    prop_busy_chunk();
    prop_batch_slots();
    prop_split_plan();
    std::printf("prop_mg_c2r2: %d checks, %d failures\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
