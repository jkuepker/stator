// tests/property/prop_qwen4_w12.cpp — Wave 12 Qwen4 properties (pure CPU, no GPU, no bundle):
//   1. guarded PLE pre-fault: admission + per-chunk abort, against a simulated MemAvailable that moves under the pass;
//   2. batched / prefetched / threaded PLE gather == the scalar loop, bit for bit;
//   3. MTP demotion (c >= 2) -> recovery (c == 1): no draft ever runs on a stale MTP plane.

#include "prop_runner.hpp"

#include "format/bundle_mmap.hpp"
#include "models/qwen4/qwen4_mtp_opt.hpp"
#include "models/qwen4/qwen4_ple_gather.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace stator;
using namespace stator::qwen4;
using prop::Rng;

constexpr uint64_t kGiB = 1ULL << 30;

// =================================================================================================================
// 1. Guarded pre-fault
// =================================================================================================================
struct PrefaultCase {
    uint64_t              slab = 0;
    bool                  explicit_request = false;
    bool                  opt_out = false;
    std::vector<uint64_t> avail; // successive MemAvailable readings (the last one repeats); 0 = unknown
};

PrefaultCase gen_prefault(Rng& r) {
    PrefaultCase c;
    c.slab             = r.chance(1, 20) ? 0u : r.range(1, 40 * kGiB);
    c.explicit_request = r.chance(1, 3);
    c.opt_out          = r.chance(1, 8);
    // Start within +/- 2 GiB of the admission boundary half of the time, and exactly on / next to it sometimes.
    const uint64_t edge = c.slab + 20 * kGiB;
    uint64_t a = r.chance(1, 2) ? edge - 2 * kGiB + r.below(4 * kGiB) : r.below(121 * kGiB);
    if (r.chance(1, 5)) a = edge - 1u + r.below(3);
    c.avail.push_back(a);
    const uint64_t n = r.below(45);
    for (uint64_t i = 0; i < n; ++i) {
        if (r.chance(1, 60)) {
            c.avail.push_back(0);
            continue;
        }
        const uint64_t step = r.below(r.chance(1, 10) ? 12 * kGiB : kGiB / 4);
        a = r.chance(2, 3) ? (a > step ? a - step : 1u) : a + step;
        c.avail.push_back(a);
    }
    return c;
}

bool check_prefault(const PrefaultCase& c, std::string* why) {
    size_t   reads = 0;
    uint64_t last = 0, touched = 0;
    bool     last_known = false, unsafe = false, gap = false;
    auto read = [&](uint64_t* out) {
        last       = c.avail[std::min(reads, c.avail.size() - 1u)];
        last_known = last != 0u;
        ++reads;
        if (last_known) *out = last;
        return last_known;
    };
    size_t touch_calls = 0;
    auto touch = [&](uint64_t off, uint64_t len) {
        ++touch_calls;
        if (off != touched || len == 0u || len > kPrefaultChunkBytes) gap = true;
        const uint64_t floor = 16 * kGiB + (c.explicit_request ? 0u : touched);
        if (last_known ? last < floor : !c.explicit_request) unsafe = true;
        touched += len;
    };
    const PrefaultReport r = run_guarded_prefault(c.slab, c.explicit_request, c.opt_out, read, touch);

    const bool first_known = c.avail[0] != 0u;
    const bool admitted    = c.slab > 0u && (c.explicit_request || (!c.opt_out && first_known &&
                                                                 c.avail[0] > c.slab + 20 * kGiB));
    if (gap) *why = "chunks are not contiguous / bounded";
    else if (unsafe) *why = "touched a chunk below the 16 GiB floor (or blind)";
    else if (!admitted && touched != 0u) *why = "touched pages without admission";
    else if (r.touched_bytes != touched) *why = "report disagrees with the pages touched";
    else if (touched > c.slab) *why = "touched past the slab";
    else if ((r.outcome == PrefaultOutcome::Completed) != (c.slab > 0u && touched == c.slab)) *why = "wrong Completed";
    else if (admitted && touched < c.slab && r.outcome != PrefaultOutcome::AbortedLowMemory) *why = "short pass not reported";
    else if (r.outcome == PrefaultOutcome::AbortedLowMemory &&
             (last_known && last >= 16 * kGiB + (c.explicit_request ? 0u : touched))) *why = "aborted with headroom left";
    else if (touch_calls > 0u && reads < touch_calls) *why = "MemAvailable not re-read before every chunk";
    return why->empty();
}

bool prop_prefault(const prop::Config& cfg) {
    bool ok = true;
    // Fixed boundary: strict inequality, no overflow.
    ok = ok && !should_auto_prefault_unwired(0u, UINT64_MAX) && !should_auto_prefault_unwired(19 * kGiB, 39 * kGiB) &&
         should_auto_prefault_unwired(19 * kGiB, 39 * kGiB + 1u) && !should_auto_prefault_unwired(UINT64_MAX, UINT64_MAX) &&
         !should_auto_prefault_unwired(1u, 20 * kGiB);
    if (!ok) std::fprintf(stderr, "[PROP FAIL] should_auto_prefault_unwired boundary values\n");
    return prop::check<PrefaultCase>(
               "guarded prefault: admission + 16 GiB abort floor", cfg, gen_prefault, check_prefault,
               [](const PrefaultCase& c) {
                   std::string s = "slab=" + std::to_string(c.slab) + " explicit=" + std::to_string(c.explicit_request) +
                                   " opt_out=" + std::to_string(c.opt_out) + " avail=";
                   for (uint64_t a : c.avail) s += std::to_string(a) + ",";
                   return s;
               }) && ok;
}

// =================================================================================================================
// 2. PLE gather
// =================================================================================================================
struct GatherCase {
    uint64_t seed = 0;
    uint32_t rows = 0;
    uint32_t head_dim = 128;
    bool     truncated_table = false; // some row ids fall past table_rows
};

struct GatherFixture {
    std::vector<uint8_t> table;
    std::vector<int32_t> ids;
    int32_t              ctx[2] = {0, 0};
    int32_t              eos = 0;
    PleWeights           p;

    explicit GatherFixture(const GatherCase& c) {
        Rng r(c.seed);
        uint32_t off = 0;
        p.consts = kPle35b; // real multipliers, small synthetic shards
        for (uint32_t h = 0; h < kPleHeads; ++h) {
            p.consts.prime[h] = static_cast<uint32_t>(r.range(1, 400));
            p.consts.off[h]   = off;
            off += p.consts.prime[h];
        }
        table = r.bytes(size_t(off) * c.head_dim); // every byte value, NaN codes included
        p.present    = true;
        p.table      = table.data();
        p.table_rows = c.truncated_table ? off / 2u : off;
        p.head_dim   = c.head_dim;
        p.num_heads  = kPleHeads;
        p.embed_dim  = kPleHeads * c.head_dim;
        p.scale      = r.chance(1, 2) ? kPleScalarScaleContract : static_cast<float>(r.range(1, 1000)) * 0.37f;
        eos = kPleEosContract;
        auto token = [&] { return r.chance(1, 6) ? eos : static_cast<int32_t>(r.below(250000)); };
        ctx[0] = token();
        ctx[1] = token();
        ids.resize(c.rows);
        for (int32_t& t : ids) t = token();
    }
};

GatherCase gen_gather(Rng& r) {
    static const std::vector<uint32_t> kRows = {0, 1, 2, 3, 16, 31, 32, 33, 63, 64, 65, 95, 96, 97, 128, 1024};
    GatherCase c;
    c.seed            = r.next_u64();
    c.rows            = r.chance(1, 2) ? r.pick(kRows) : static_cast<uint32_t>(r.below(400));
    c.head_dim        = r.chance(3, 4) ? 128u : static_cast<uint32_t>(r.range(1, 130));
    c.truncated_table = r.chance(1, 10);
    return c;
}

bool check_gather(const GatherCase& c, std::string* why) {
    constexpr size_t   kGuard  = 64;
    constexpr uint16_t kCanary = 0xA5C3u;
    const GatherFixture f(c);
    const size_t n = size_t(c.rows) * f.p.embed_dim;
    std::vector<uint32_t> ids_a(size_t(c.rows) * kPleHeads + 1u), ids_b(ids_a.size());
    std::vector<uint16_t> want(n + kGuard, kCanary), got(n + kGuard, kCanary);
    const Status sa =
        ple_gather_rows_scalar_cpu(f.p, f.ids.data(), c.rows, f.ctx, f.eos, ids_a.data(), want.data());
    const Status sb = ple_gather_rows_cpu(f.p, f.ids.data(), c.rows, f.ctx, f.eos, ids_b.data(), got.data());
    if (sa.code != sb.code || sa.message != sb.message) {
        *why = "status differs: '" + sa.message + "' vs '" + sb.message + "'";
        return false;
    }
    for (size_t i = n; i < n + kGuard; ++i) {
        if (got[i] != kCanary) {
            *why = "wrote past the last row";
            return false;
        }
    }
    if (!sa.ok()) return true; // output unspecified on error
    if (ids_a != ids_b) {
        *why = "row ids differ";
        return false;
    }
    if (want != got) {
        const size_t i = static_cast<size_t>(std::mismatch(want.begin(), want.end(), got.begin()).first - want.begin());
        *why = "first differing element " + std::to_string(i);
        return false;
    }
    return true;
}

std::string show_gather(const GatherCase& c) {
    return "seed=" + prop::hex64(c.seed) + " rows=" + std::to_string(c.rows) + " head_dim=" +
           std::to_string(c.head_dim) + " truncated=" + std::to_string(c.truncated_table);
}

bool prop_gather(const prop::Config& cfg) {
    bool ok = prop::check<GatherCase>("PLE gather == scalar loop (bitwise)", cfg, gen_gather, check_gather, show_gather);

    std::string why;
    for (uint32_t rows : {0u, 1u, 16u, 64u, 1024u, 8192u}) { // the contract sizes, full-size last
        const GatherCase c{prop::trial_seed(cfg.seed, rows), rows, 128u, false};
        if (!check_gather(c, &why)) {
            std::fprintf(stderr, "[PROP FAIL] PLE gather %s: %s\n", show_gather(c).c_str(), why.c_str());
            return false;
        }
    }
    // Concurrent large passes share one helper pool: the loser of the pool must still be exact.
    std::string       errs[3];
    std::vector<std::thread> ts;
    for (uint32_t t = 0; t < 3u; ++t) {
        ts.emplace_back([&, t] {
            for (uint32_t i = 0; i < 20u && errs[t].empty(); ++i) {
                (void)check_gather(GatherCase{prop::trial_seed(cfg.seed + t, i), 64u + 97u * i, 128u, false}, &errs[t]);
            }
        });
    }
    for (std::thread& t : ts) t.join();
    for (const std::string& e : errs) {
        if (!e.empty()) {
            std::fprintf(stderr, "[PROP FAIL] concurrent PLE gather: %s\n", e.c_str());
            ok = false;
        }
    }
    if (ok) std::printf("[prop] PASS PLE gather contract sizes + 3 concurrent callers\n");
    return ok;
}

// =================================================================================================================
// 3. MTP demotion / recovery
// =================================================================================================================
// Model of one slot as qwen4_graph.cpp drives it. X_39 of trunk row p is represented by the value p itself, so a ring
// row or spec_xprev is right iff it names the right position. mtp_rows[p] says mtp.layers.0 ran for position p with the
// right (token, xprev) pair.
struct SimRequest {
    MtpLookupSyncTracker sync;
    std::vector<int32_t> toks;      // prompt + emitted; toks[seq_len] is the anchor
    std::vector<int64_t> ring;      // xprev ring
    std::vector<uint8_t> mtp_rows;
    int64_t              spec_xprev = -1;
    uint32_t             seq_len = 0, target = 0, arrival = 0;
    bool                 eligible = true;
    bool                 greedy = true;
};

struct SimCase {
    uint64_t seed = 0;
    uint32_t ring_cap = 8, n_requests = 2;
    bool     recover = true;
};

SimCase gen_sim(Rng& r) {
    SimCase c;
    c.seed       = r.next_u64();
    c.ring_cap   = static_cast<uint32_t>(r.chance(1, 4) ? r.range(1, 3) : r.range(4, 40));
    c.n_requests = static_cast<uint32_t>(r.range(1, 6));
    c.recover    = r.chance(4, 5);
    return c;
}

bool check_sim(const SimCase& c, std::string* why) {
    Rng r(c.seed);
    std::vector<SimRequest> reqs(c.n_requests);
    for (SimRequest& q : reqs) {
        q.sync.init(c.ring_cap);
        q.ring.assign(c.ring_cap, -1);
        q.seq_len = static_cast<uint32_t>(r.range(1, 30));
        q.target  = q.seq_len + static_cast<uint32_t>(r.range(1, 120));
        q.arrival = static_cast<uint32_t>(r.below(80));
        q.greedy  = r.chance(5, 6);
        for (uint32_t i = 0; i <= q.seq_len; ++i) q.toks.push_back(static_cast<int32_t>(r.below(1000)));
        q.mtp_rows.assign(size_t(q.target) + 16u, 0u);
        std::fill_n(q.mtp_rows.begin(), q.seq_len, uint8_t{1}); // prefill covers every committed prompt row
        q.spec_xprev = int64_t(q.seq_len) - 1;
        q.sync.reset(q.seq_len);
    }
    auto flush = [&](SimRequest& q) {
        while (q.sync.needs_catchup()) {
            MtpCatchupSpan s{};
            const uint32_t n = q.sync.consume_all_mtp_catchup(&s);
            for (uint32_t i = 0; i < n; ++i) {
                const uint32_t p = s.start_pos + i;
                if (s.tokens[i] != q.toks[p]) *why = "catch-up token is not tok[p]";
                if (q.ring[s.xprev_slots[i]] != int64_t(p) - 1) *why = "catch-up xprev is not X[p - 1]";
                q.mtp_rows[p] = 1u;
            }
        }
    };
    // One non-speculative row (batched, or plain decode of a demoted request).
    auto plain_step = [&](SimRequest& q) {
        const uint32_t pos = q.seq_len;
        if (c.recover && q.sync.can_use_mtp()) {
            if (q.sync.remaining_capacity() == 0u) flush(q);
            uint32_t slot = 0;
            if (!q.sync.record_committed_token(pos, q.toks[pos], &slot)) {
                *why = "a healthy tracker refused the next row";
                return;
            }
            q.ring[slot] = q.spec_xprev;
            q.spec_xprev = pos;
        }
        q.toks.push_back(static_cast<int32_t>(r.below(1000)));
        ++q.seq_len;
    };
    auto spec_step = [&](SimRequest& q) {
        flush(q);
        for (uint32_t p = 0; p < q.seq_len; ++p) {
            if (q.mtp_rows[p] == 0u) *why = "drafted with a hole in the MTP plane at " + std::to_string(p);
        }
        if (q.spec_xprev != int64_t(q.seq_len) - 1) *why = "drafted from a stale spec_xprev";
        const uint32_t n = 1u + static_cast<uint32_t>(r.below(std::min<uint32_t>(8u, q.target - q.seq_len)));
        if (!q.sync.record_mtp_synced_step(q.seq_len, n)) *why = "MTP step rejected by the tracker";
        for (uint32_t i = 0; i < n; ++i) {
            q.mtp_rows[q.seq_len++] = 1u;
            q.toks.push_back(static_cast<int32_t>(r.below(1000)));
        }
        q.spec_xprev = int64_t(q.seq_len) - 1;
    };

    for (uint32_t step = 0; why->empty(); ++step) {
        std::vector<SimRequest*> live;
        bool pending = false;
        uint32_t batchable = 0;
        for (SimRequest& q : reqs) {
            if (q.seq_len >= q.target) continue;
            if (q.arrival > step) {
                pending = true;
                continue;
            }
            live.push_back(&q);
            batchable += q.greedy ? 1u : 0u;
        }
        if (live.empty() && !pending) break;
        for (SimRequest* q : live) {
            const bool was = q->eligible;
            if (c.recover && !was && mtp_recover_ready(q->sync, static_cast<uint32_t>(live.size()), q->seq_len)) {
                q->eligible = true;
            }
            if (!was && q->eligible && live.size() != 1u) *why = "recovered while other requests decode";
            if (!c.recover && !was && q->eligible) *why = "rollback must stay sticky";
            if (batchable >= 2u && q->greedy) q->eligible = false;
            if (c.recover && live.size() == 1u && !q->eligible) *why = "solo request did not recover";
            if (q->eligible) spec_step(*q);
            else plain_step(*q);
            if (!why->empty()) break;
        }
    }
    return why->empty();
}

bool prop_mtp_recovery(const prop::Config& cfg) {
    bool ok = true;
    { // Stale or foreign tracker state never recovers.
        MtpLookupSyncTracker t(4u);
        t.reset(10u);
        ok = ok && mtp_recover_ready(t, 1u, 10u) && !mtp_recover_ready(t, 2u, 10u) && !mtp_recover_ready(t, 0u, 10u) &&
             !mtp_recover_ready(t, 1u, 11u);
        for (uint32_t i = 0; i < 5u; ++i) (void)t.record_committed_token(10u + i, 1); // 5th row overflows => latched
        ok = ok && !t.can_use_mtp() && !mtp_recover_ready(t, 1u, 15u);
        if (!ok) std::fprintf(stderr, "[PROP FAIL] mtp_recover_ready gate values\n");
    }
    return prop::check<SimCase>("MTP demotion -> recovery never drafts on stale state", cfg, gen_sim, check_sim,
                                [](const SimCase& c) {
                                    return "seed=" + prop::hex64(c.seed) + " ring=" + std::to_string(c.ring_cap) +
                                           " requests=" + std::to_string(c.n_requests) +
                                           " recover=" + std::to_string(c.recover);
                                }) && ok;
}

} // namespace

int main(int argc, char** argv) {
    ::unsetenv(kPleBatchDisableEnv); // the properties compare the batched path with the scalar one
    const prop::Config c1000 = prop::config_from_args(argc, argv, 1000u);
    const prop::Config c500  = prop::config_from_args(argc, argv, 500u);
    prop::print_banner("prop_qwen4_w12", c1000);
    bool ok = prop_prefault(c1000);
    ok = prop_gather(c500) && ok;
    ok = prop_mtp_recovery(c1000) && ok;
    std::printf("[prop] prop_qwen4_w12: %s\n", ok ? "ALL PASS" : "FAILED");
    return ok ? 0 : 1;
}
