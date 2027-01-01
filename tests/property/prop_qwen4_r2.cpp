// tests/property/prop_qwen4_r2.cpp — Round 2 Qwen4 properties (pure CPU, no GPU, no bundle):
//   1. Snapshot offload: flush policy, SnapOffloadWorker lifecycle (drain, restart, wait) and error isolation, and the
//      slot ledger that keeps a finished request's KV slot alive while the background job reads it (never leaked, never
//      released twice, never released early);
//   2. Cursor-free batched MTP graph key: <= 32 keys (and zero evictions) across random ping-pong cursor flips;
//   3. Payoff-gate re-probe: batched MTP is never locked out for more than kBatchMtpProbeInterval steps;
//   4. Per-slot depth planning bounds + palette cardinality, and p_ema semantics (no double conversion);
//   5. Batched draft rows: the B-row draft forward visits exactly the serial chains (c = 2..4 token parity);
//   6. MorphSpec query cooldown and bypass depth.
// GPU bit parity of the same paths lives in tests/qwen4/test_qwen4_forward.cpp.

#include "prop_runner.hpp"

#include "models/qwen4/qwen4_batch_decode.hpp"
#include "models/qwen4/qwen4_constants.hpp"
#include "models/qwen4/qwen4_mtp_opt.hpp"
#include "models/qwen4/qwen4_snap_offload.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace stator;
using namespace stator::qwen4;
using prop::Rng;

bool fail(const char* prop_name, uint64_t seed, const std::string& why) {
    std::fprintf(stderr, "[PROP FAIL] %s seed=%s: %s\n", prop_name, prop::hex64(seed).c_str(), why.c_str());
    return false;
}

template <class Fn>
bool run_trials(const char* name, const prop::Config& cfg, uint32_t trials, Fn&& fn) {
    for (uint32_t t = 0u; t < trials; ++t) {
        const uint64_t seed = prop::SplitMix64(cfg.seed + t).next();
        Rng            r(seed);
        std::string    why;
        if (!fn(r, &why)) return fail(name, seed, "trial " + std::to_string(t) + ": " + why);
    }
    std::printf("[prop] PASS %s (%u trials)\n", name, trials);
    return true;
}

// Lets a test hold a background job open.
class Gate {
public:
    void open() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            open_ = true;
        }
        cv_.notify_all();
    }
    void wait() {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [this] { return open_; });
    }

private:
    std::mutex              mu_;
    std::condition_variable cv_;
    bool                    open_ = false;
};

// =====================================================================================================================
// 1. Snapshot offload
// =====================================================================================================================
bool prop_flush_policy() {
    bool ok = true;
    for (const bool busy : {false, true}) {
        for (const bool dec : {false, true}) {
            ok = ok && qwen4_snap_flush_action(false, busy, dec) == SnapFlushAction::None;
            const SnapFlushAction a = qwen4_snap_flush_action(true, busy, dec);
            if (!busy) ok = ok && a == SnapFlushAction::Submit;
            // The engine may block on the background job only when no request is decoding.
            if (busy) ok = ok && a == (dec ? SnapFlushAction::Drop : SnapFlushAction::WaitThenSubmit);
        }
    }
    const int32_t a[] = {1, 2, 3, 4}, b[] = {1, 2, 9, 4};
    ok = ok && qwen4_common_prefix(a, 4, b, 4, 64) == 2u && qwen4_common_prefix(a, 4, a, 4, 64) == 4u &&
         qwen4_common_prefix(a, 4, a, 4, 3) == 3u && qwen4_common_prefix(a, 0, b, 4, 64) == 0u;
    std::printf("[prop] %s snapshot flush policy\n", ok ? "PASS" : "FAIL");
    return ok;
}

// Random submit / wait / stop sequences with ok, failing and throwing jobs.
bool check_worker_lifecycle(Rng& r, std::string* why) {
    std::atomic<uint32_t> ran{0}, done_cb{0}, cb_busy{0};
    uint32_t              submitted = 0u, want_err = 0u;
    {
        SnapOffloadWorker w;
        w.set_on_done([&] {
            // Nothing submits while a callback is pending below, so the worker must already look idle here.
            if (w.busy()) cb_busy.fetch_add(1u);
            done_cb.fetch_add(1u);
        });
        const uint32_t n_ops = static_cast<uint32_t>(r.range(1u, 12u));
        for (uint32_t i = 0u; i < n_ops; ++i) {
            const uint32_t kind = static_cast<uint32_t>(r.below(3u)); // ok / error Status / exception
            Gate           gate;
            const bool queued = w.try_submit([&ran, &gate, kind]() -> Status {
                gate.wait();
                ran.fetch_add(1u);
                if (kind == 1u) return Status::Err(ErrorCode::BackendError, "synthetic");
                if (kind == 2u) throw std::runtime_error("synthetic throw");
                return Status::Ok();
            });
            if (!queued) {
                *why = "an idle worker refused a job";
                return false;
            }
            ++submitted;
            want_err += kind != 0u ? 1u : 0u;
            // One job in flight: a second submit is refused without running or blocking.
            bool second_ran = false;
            if (!w.busy() || w.try_submit([&second_ran]() -> Status { second_ran = true; return Status::Ok(); })) {
                *why = "a busy worker accepted a second job";
                gate.open();
                return false;
            }
            gate.open();
            if (r.chance(1, 3)) w.stop(); // drains the in-flight job; the next submit restarts the thread
            else w.wait_idle();
            if (w.busy() || second_ran || ran.load() != submitted) {
                *why = "job lost or still running after stop() / wait_idle()";
                return false;
            }
            while (done_cb.load() != submitted) std::this_thread::yield();
        }
        if (w.errors() != want_err || w.completed() != submitted - want_err) {
            *why = "error accounting: errors=" + std::to_string(w.errors()) + " want=" + std::to_string(want_err);
            return false;
        }
        w.stop();
        w.stop(); // idempotent
        if (r.chance(1, 2)) { // the destructor drains as well
            if (!w.try_submit([&ran]() -> Status { ran.fetch_add(1u); return Status::Ok(); })) {
                *why = "restart after stop() failed";
                return false;
            }
            ++submitted;
        }
    }
    if (ran.load() != submitted || done_cb.load() != submitted || cb_busy.load() != 0u) {
        *why = "destructor dropped a job or its completion callback";
        return false;
    }
    return true;
}

// Model of release(): requests finish in random order against background jobs that end at random times. Regression for
// the leak where a slot parked behind a finished (but not yet reaped) job was overwritten by the next parked slot.
struct FakeKv {
    bool live = false;
};

bool check_slot_ledger(Rng& r, std::string* why) {
    constexpr uint32_t     kSlots = 4u;
    FakeKv                 kv[kSlots];
    SnapSlotLedger<FakeKv> led;
    FakeKv*                reading = nullptr; // what the background job reads right now
    std::set<uint32_t>     finished;          // finished, not yet released
    bool                   ok = true;

    const auto release = [&](const SnapSlotLedger<FakeKv>::ParkedSlot& p) {
        if (p.state_idx >= kSlots || p.kv != &kv[p.state_idx] || p.seq_id != 100u + p.state_idx) *why = "wrong slot";
        else if (!p.kv->live || finished.erase(p.state_idx) != 1u) *why = "slot released twice";
        else if (reading == p.kv) *why = "slot released while the job still reads it";
        else {
            p.kv->live = false;
            return;
        }
        ok = false;
    };
    const auto submit = [&](uint32_t s) { // precondition of the engine: the worker is idle
        if (const auto p = led.begin(&kv[s])) release(*p);
        reading = &kv[s];
    };
    for (uint32_t step = 0u; step < 200u && ok; ++step) {
        const uint32_t s = static_cast<uint32_t>(r.below(kSlots));
        switch (r.below(5u)) {
            case 0u: // admission
                if (!kv[s].live) kv[s].live = true;
                break;
            case 1u: // the job ends; the engine has not noticed yet
                reading = nullptr;
                break;
            case 2u: // engine loop reap
                if (reading == nullptr) {
                    if (const auto p = led.reap()) release(*p);
                }
                break;
            case 3u: // another prompt needs the checkpoint of a still-running request
                if (reading == nullptr && kv[s].live && finished.count(s) == 0u) submit(s);
                break;
            default: // finish, with or without owning the armed snapshot
                if (!kv[s].live || finished.count(s) != 0u) break;
                if (reading == nullptr && r.chance(1, 2)) submit(s);
                finished.insert(s);
                if (!led.park(100u + s, &kv[s], s)) release({100u + s, &kv[s], s});
                break;
        }
        if (finished.size() > 1u) {
            *why = "more than one finished slot is waiting: one leaked";
            return false;
        }
        if (finished.empty() == led.has_parked()) {
            *why = "ledger disagrees with the model about the parked slot";
            return false;
        }
    }
    if (!ok) return false;
    reading = nullptr; // shutdown drain
    if (const auto p = led.reap()) release(*p);
    if (ok && !finished.empty()) {
        *why = "slot leaked at shutdown";
        return false;
    }
    return ok;
}

// =====================================================================================================================
// 2. Cursor-free graph key. The random caps cover requests at the end of their token budget: a slot without room for a
//    draft used to mix the two depth palettes and overflow the cap-32 cache.
// =====================================================================================================================
bool check_cursor_free_desc(Rng& r, std::string* why) {
    const uint32_t B     = static_cast<uint32_t>(r.range(2u, 4u));
    const uint8_t  flags = static_cast<uint8_t>(r.below(8u));
    uint32_t       slot[4]{}, next = static_cast<uint32_t>(r.below(4u));
    for (uint32_t i = 0u; i < B; ++i) {
        slot[i] = next;
        next += static_cast<uint32_t>(r.range(1u, 4u));
    }
    std::set<std::vector<uint32_t>> row_patterns, v1_keys;
    BatchMtpGraphCache              cache;
    for (uint32_t step = 0u; step < 400u; ++step) {
        BatchMtpSlotInput in[4]{};
        for (uint32_t i = 0u; i < B; ++i) {
            in[i].cap      = r.chance(1, 8) ? static_cast<uint32_t>(r.below(4u)) : 5u;
            in[i].neural_p = static_cast<double>(r.below(1001u)) / 1000.0;
        }
        BatchMtpDepthPlan dp = qwen4_plan_batch_mtp_depths(in, B, B);
        if (!dp.use) dp = qwen4_probe_batch_mtp_depths(in, B);
        if (!dp.use) continue;
        BatchMtpSlotSpec specs[4]{};
        for (uint32_t i = 0u; i < B; ++i) {
            specs[i].slot_idx = slot[i];
            specs[i].pos0     = step * 3u + i;
            specs[i].k_draft  = dp.k[i];
            specs[i].gdn_cur  = static_cast<uint32_t>(r.below(2u));
            specs[i].conv_cur = static_cast<uint32_t>(r.below(2u));
            specs[i].ple_cur  = static_cast<uint32_t>(r.below(2u));
        }
        const BatchMtpLayout lay = plan_batch_mtp_layout(specs, B);
        if (!lay.valid) {
            *why = "planned depths produced an invalid layout";
            return false;
        }
        const BatchMtpGraphDesc d  = make_batch_mtp_graph_desc_v2(lay, flags);
        const BatchMtpGraphDesc d1 = make_batch_mtp_graph_desc(lay, flags);
        if (d == d1) {
            *why = "v2 key must never alias a cursor-bound (rollback) graph";
            return false;
        }
        for (BatchMtpSlotSpec& s : specs) { // every cursor combination maps to the same key
            s.gdn_cur ^= 1u;
            s.conv_cur ^= static_cast<uint32_t>(r.below(2u));
            s.ple_cur ^= static_cast<uint32_t>(r.below(2u));
        }
        if (!(make_batch_mtp_graph_desc_v2(plan_batch_mtp_layout(specs, B), flags) == d)) {
            *why = "a cursor flip changed the graph key";
            return false;
        }
        std::vector<uint32_t> rows(lay.row_count, lay.row_count + B), v1 = rows;
        row_patterns.insert(rows);
        for (uint32_t i = 0u; i < B; ++i) v1.push_back(d1.cur_bits[i]);
        v1_keys.insert(v1);
        uint32_t   gs = 0u;
        void*      ev = nullptr;
        const auto lk = cache.lookup_or_reserve(d, &gs, &ev);
        if (lk != BatchMtpGraphCache::Lookup::Hit) {
            cache.set_slot_exec(gs, reinterpret_cast<void*>(static_cast<uintptr_t>(0x1000u + step)));
        }
    }
    if (row_patterns.size() > kBatchMtpGraphCap || cache.evictions() != 0u ||
        cache.captures() != row_patterns.size()) {
        *why = "keys=" + std::to_string(row_patterns.size()) + " captures=" + std::to_string(cache.captures()) +
               " evictions=" + std::to_string(cache.evictions());
        return false;
    }
    if (v1_keys.size() <= row_patterns.size()) {
        *why = "generator never flipped a cursor (vacuous property)";
        return false;
    }
    return true;
}

// =====================================================================================================================
// 3. Payoff-gate re-probe
// =====================================================================================================================
bool check_probe_gate(Rng& r, std::string* why) {
    BatchMtpProbeGate g;
    uint32_t          since_run = 0u; // consecutive steps without a batched MTP pass
    for (uint32_t step = 0u; step < 600u; ++step) {
        const bool accept = r.chance(1, 40);
        const bool probe  = g.decide(accept);
        if (accept && probe) {
            *why = "probe requested although the planner accepted";
            return false;
        }
        since_run = accept || probe ? 0u : since_run + 1u;
        if (since_run >= kBatchMtpProbeInterval) {
            *why = "locked out for " + std::to_string(since_run) + " steps";
            return false;
        }
        if (probe) {
            const uint32_t prop = static_cast<uint32_t>(r.below(5u));
            g.observe_probe(static_cast<uint32_t>(r.below(prop + 1u)), prop);
        }
    }
    // Exact cadence under a permanent decline: failing probes every 16th step, a good probe shortens the next wait to 4.
    g.reset();
    uint32_t n_probe = 0u;
    for (uint32_t step = 1u; step <= 5u * kBatchMtpProbeInterval; ++step) {
        const bool probe = g.decide(false);
        if (probe != (step % kBatchMtpProbeInterval == 0u)) {
            *why = "probe cadence is not every 16th declined step";
            return false;
        }
        if (probe) {
            ++n_probe;
            g.observe_probe(0u, 4u);
        }
    }
    g.observe_probe(2u, 4u);
    for (uint32_t step = 1u; step <= kBatchMtpProbeFollowUp; ++step) {
        if (g.decide(false) != (step == kBatchMtpProbeFollowUp)) {
            *why = "follow-up probe cadence wrong";
            return false;
        }
    }
    return n_probe == 5u;
}

// End to end: a slot pair whose EMA collapsed recovers once its text becomes predictable again, only through probes.
bool prop_gate_recovers() {
    BatchMtpProbeGate g;
    AdaptiveK3Tracker t[2];
    for (AdaptiveK3Tracker& x : t) {
        x.configure(3u);
        for (uint32_t i = 0u; i < 200u; ++i) x.observe(0u, 1u);
    }
    const auto inputs = [&](BatchMtpSlotInput* in) {
        for (uint32_t i = 0u; i < 2u; ++i) {
            in[i]          = BatchMtpSlotInput{};
            in[i].cap      = 5u;
            in[i].neural_p = static_cast<double>(t[i].p_ema_q16()) / static_cast<double>(AdaptiveK3Tracker::kOne);
        }
    };
    BatchMtpSlotInput in[2]{};
    inputs(in);
    if (qwen4_plan_batch_mtp_depths(in, 2u, 2u).use) {
        std::fprintf(stderr, "[PROP FAIL] gate recovery: a collapsed EMA should start out declined\n");
        return false;
    }
    uint32_t step = 0u;
    for (; step < 2000u; ++step) {
        inputs(in);
        const bool use   = qwen4_plan_batch_mtp_depths(in, 2u, 2u).use;
        const bool probe = g.decide(use);
        if (use) break;
        if (!probe) continue;
        for (AdaptiveK3Tracker& x : t) x.observe(1u, 1u);
        g.observe_probe(2u, 2u);
    }
    const bool ok = step < 2000u;
    std::printf("[prop] %s payoff gate recovers from a collapsed EMA (after %u steps)\n", ok ? "PASS" : "FAIL", step);
    return ok;
}

// =====================================================================================================================
// 4. Depth planning
// =====================================================================================================================
double gen_prob(Rng& r) {
    switch (r.below(8u)) {
        case 0u: return 0.0;
        case 1u: return 1.0;
        case 2u: return std::numeric_limits<double>::quiet_NaN();
        case 3u: return -0.5;
        case 4u: return 1.5;
        default: return static_cast<double>(r.below(1001u)) / 1000.0;
    }
}

bool check_depth_plan(Rng& r, std::string* why) {
    const uint32_t    n = static_cast<uint32_t>(r.below(7u)); // includes out-of-range counts
    BatchMtpSlotInput in[8]{};
    for (uint32_t i = 0u; i < n; ++i) {
        in[i].cap      = static_cast<uint32_t>(r.below(9u));
        in[i].neural_p = gen_prob(r);
        if (r.chance(1, 3)) {
            in[i].morph_k            = static_cast<uint32_t>(r.range(1u, 7u));
            in[i].morph_expected_acc = gen_prob(r) * in[i].morph_k;
        }
    }
    const uint32_t          bucket = n <= 2u ? 2u : 4u;
    const BatchMtpDepthPlan p      = qwen4_plan_batch_mtp_depths(in, n, bucket);
    const BatchMtpDepthPlan pr     = qwen4_probe_batch_mtp_depths(in, n);
    if (n < 2u || n > kBatchMtpV2MaxSlots) {
        if (p.use || pr.use) *why = "accepted an unsupported slot count";
        return !p.use && !pr.use;
    }
    uint32_t rows = 0u, drafts = 0u;
    for (uint32_t i = 0u; i < n; ++i) {
        rows += 1u + p.k[i];
        drafts += p.k[i];
        const uint32_t lim = p.from_morph[i] ? std::min(in[i].cap, in[i].morph_k) : std::min(in[i].cap, kBatchMtpV2MaxK);
        if (p.k[i] > lim) {
            *why = "slot " + std::to_string(i) + " depth " + std::to_string(p.k[i]) + " > " + std::to_string(lim);
            return false;
        }
        if (pr.k[i] > std::min(in[i].cap, 2u) || pr.from_morph[i]) {
            *why = "probe must be a shallow neural draft";
            return false;
        }
    }
    if (rows > kBatchMtpMaxTotalRows || (p.use && drafts == 0u)) {
        *why = "row budget exceeded, or accepted a plan without drafts";
        return false;
    }
    return true;
}

bool prop_ema_semantics() {
    // p_ema_q16() is the CONDITIONAL per-position probability: feed it chains drawn from a Bernoulli(p) truth and it must
    // settle near p. The planner takes it as is; the rate -> probability conversion would inflate it.
    bool ok = true;
    for (const double p : {0.3, 0.6, 0.85}) {
        AdaptiveK3Tracker t;
        t.configure(3u);
        Rng    r(static_cast<uint64_t>(p * 1000.0));
        double sum = 0.0;
        for (uint32_t i = 0u; i < 20000u; ++i) {
            uint32_t acc = 0u;
            while (acc < 3u && static_cast<double>(r.below(1000000u)) < p * 1e6) ++acc;
            t.observe(acc, 3u);
            if (i >= 4000u) sum += static_cast<double>(t.p_ema_q16()) / static_cast<double>(AdaptiveK3Tracker::kOne);
        }
        const double ema  = sum / 16000.0;
        const double rate = qwen4_mtp_expected_accepted(p, 3u) / 3.0; // what an accepted / proposed ratio would report
        ok = ok && std::fabs(ema - p) < 0.05;
        std::printf("[prop] %s p_ema semantics: truth=%.2f ema=%.3f (acceptance rate would be %.3f)\n",
                    std::fabs(ema - p) < 0.05 ? "PASS" : "FAIL", p, ema, rate);
    }
    // Strong drafters go deep, hopeless ones decline.
    BatchMtpSlotInput hi[4]{}, lo[4]{};
    for (uint32_t i = 0u; i < 4u; ++i) {
        hi[i].cap = lo[i].cap = 5u;
        hi[i].neural_p = 0.95;
        lo[i].neural_p = 0.01;
    }
    for (uint32_t n = 2u; n <= 4u; ++n) {
        const BatchMtpDepthPlan h = qwen4_plan_batch_mtp_depths(hi, n, n == 2u ? 2u : 4u);
        ok = ok && h.use && h.k[0] >= 2u && !qwen4_plan_batch_mtp_depths(lo, n, n == 2u ? 2u : 4u).use;
    }
    std::printf("[prop] %s depth planning extremes\n", ok ? "PASS" : "FAIL");
    return ok;
}

// =====================================================================================================================
// 5. Batched draft forward == serial chains
// =====================================================================================================================
// Stand-in for the MTP layer: the next (token, hidden) depends on everything the real forward may depend on for a row.
struct ToyState {
    int32_t  tok = 0;
    uint64_t h   = 0;
    bool     operator==(const ToyState& o) const { return tok == o.tok && h == o.h; }
};
ToyState toy_step(uint32_t slot_state, uint32_t pos, const ToyState& in) {
    const uint64_t z = prop::SplitMix64(in.h ^ (uint64_t(slot_state) << 40) ^ (uint64_t(pos) << 8) ^
                                        static_cast<uint32_t>(in.tok))
                           .next();
    return ToyState{static_cast<int32_t>(z % 151u), z};
}

bool check_batched_drafts(Rng& r, std::string* why) {
    const uint32_t B = static_cast<uint32_t>(r.range(2u, 4u));
    uint32_t       k[4]{}, pos[4]{};
    bool           morph[4]{};
    ToyState       start[4]{};
    for (uint32_t s = 0u; s < B; ++s) {
        k[s]     = static_cast<uint32_t>(r.below(8u));
        morph[s] = r.chance(1, 4);
        pos[s]   = static_cast<uint32_t>(r.below(4096u));
        start[s] = ToyState{static_cast<int32_t>(r.below(151u)), r.next_u64()};
    }
    std::vector<std::vector<ToyState>> serial(B), batched(B);
    uint32_t                           n_neural = 0u, k_max = 0u;
    for (uint32_t s = 0u; s < B; ++s) {
        if (morph[s] || k[s] == 0u) continue;
        ++n_neural;
        k_max = std::max(k_max, k[s]);
        ToyState x = start[s];
        for (uint32_t j = 0u; j < k[s]; ++j) {
            x = toy_step(s, pos[s] + j, x);
            serial[s].push_back(x);
        }
    }
    const BatchMtpDraftRows d = plan_batch_mtp_draft_rows(B, k, morph);
    if (d.n != n_neural || d.k_max != k_max) {
        *why = "row count / deepest chain mismatch";
        return false;
    }
    std::array<ToyState, 4> carry{}, next{}; // ping-pong Xprev exactly like bmtp.dr_y
    for (uint32_t i = 0u; i < d.n; ++i) carry[i] = start[d.slot[i]];
    uint32_t launches = 0u;
    for (uint32_t j = 0u; j < d.k_max; ++j) {
        const uint32_t m = d.rows_at[j];
        if (m == 0u || m > d.n || (j > 0u && m > d.rows_at[j - 1u])) {
            *why = "active rows must be a non-empty, shrinking prefix";
            return false;
        }
        for (uint32_t i = 0u; i < m; ++i) {
            next[i] = toy_step(d.slot[i], pos[d.slot[i]] + j, carry[i]);
            batched[d.slot[i]].push_back(next[i]);
        }
        std::swap(carry, next);
        ++launches;
    }
    if (launches != k_max) {
        *why = "expected one forward per draft depth";
        return false;
    }
    for (uint32_t s = 0u; s < B; ++s) {
        if (batched[s] != serial[s]) {
            *why = "slot " + std::to_string(s) + " drafts differ from its serial chain";
            return false;
        }
    }
    return true;
}

// =====================================================================================================================
// 6. MorphSpec gate
// =====================================================================================================================
bool check_morph_gate(Rng& r, std::string* why) {
    MorphQueryCooldown cd;
    uint32_t           declines = 0u, skips_due = 0u;
    for (uint32_t i = 0u; i < 300u; ++i) {
        const bool q = cd.should_query();
        if (q != (skips_due == 0u)) {
            *why = "cooldown length differs from kSkipSteps";
            return false;
        }
        if (!q) {
            --skips_due;
            continue;
        }
        const bool used = r.chance(1, 3);
        cd.observe(used);
        declines = used ? 0u : declines + 1u;
        if (declines == MorphQueryCooldown::kDeclines) {
            declines  = 0u;
            skips_due = MorphQueryCooldown::kSkipSteps;
        }
    }
    const uint32_t k_m = static_cast<uint32_t>(r.below(8u));
    const double   acc = gen_prob(r) * k_m;
    const double   p   = gen_prob(r);
    const uint32_t d   = qwen4_morph_bypass_depth(k_m, acc, static_cast<uint32_t>(r.range(1u, 7u)), p);
    if (d > k_m || (d > 0u && !(acc > 0.0))) {
        *why = "bypass depth exceeds the proposed chain, or bypassed on no evidence";
        return false;
    }
    if (qwen4_morph_bypass_depth(7u, 6.9, 3u, 0.1) == 0u || qwen4_morph_bypass_depth(2u, 0.05, 3u, 0.95) != 0u) {
        *why = "a near-certain chain must bypass, a hopeless one must not";
        return false;
    }
    return true;
}

} // namespace

int main(int argc, char** argv) {
    const prop::Config cfg = prop::config_from_args(argc, argv, /*default_trials=*/250);
    prop::print_banner("prop_qwen4_r2", cfg);
    bool ok = true;
    ok = prop_flush_policy() && ok;
    std::printf("[prop] (expected: one \"prefix snapshot skipped\" line per trial with a synthetic failure)\n");
    ok = run_trials("SnapOffloadWorker lifecycle + error isolation", cfg, std::min(cfg.trials, 24u), check_worker_lifecycle) && ok;
    ok = run_trials("finished slot outlives its background snapshot", cfg, cfg.trials * 4u, check_slot_ledger) && ok;
    ok = run_trials("cursor-free graph keys <= 32, no evictions", cfg, cfg.trials, check_cursor_free_desc) && ok;
    ok = run_trials("payoff gate re-probes within 16 steps", cfg, cfg.trials, check_probe_gate) && ok;
    ok = prop_gate_recovers() && ok;
    ok = run_trials("batched depth plan bounds", cfg, cfg.trials * 20u, check_depth_plan) && ok;
    ok = prop_ema_semantics() && ok;
    ok = run_trials("batched drafts == serial chains (c = 2..4)", cfg, cfg.trials * 20u, check_batched_drafts) && ok;
    ok = run_trials("MorphSpec cooldown + bypass depth", cfg, cfg.trials, check_morph_gate) && ok;
    std::printf("[prop] prop_qwen4_r2: %s\n", ok ? "ALL PASS" : "FAILED");
    return ok ? 0 : 1;
}
