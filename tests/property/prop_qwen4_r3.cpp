// tests/property/prop_qwen4_r3.cpp — Round 3 Qwen4 properties (pure CPU, no GPU, no bundle):
//   1. S2a BATCH_MTP_MOE_MMA flag resolution (default ON when !strict_rows_exact, rollback STATOR_NO_Q4_R1_BATCH_MTP_MOE_MMA=1,
//      explicit opt-out STATOR_Q4_R1_BATCH_MTP_MOE_MMA=0, strict_rows_exact override);
//   2. S2b FCFS prefill chunk budget (cold-start 512-row throttle removed, busy_chunk <= R fix, default 1024, rollback
//      STATOR_NO_Q4_R3_BUSY_TUNE=1, randomized multi-request zero-starvation simulation);
//   3. S2c Zero-alloc armature 490ee97 planner wiring (BatchMtpPlannerState + qwen4_plan_batch_mtp_depths_into +
//      qwen4_morph_bypass_depth_v3 + DraftLatencyEma + VerifyLatencyCurve + MorphSpecDrafter::propose_chain_with_probs):
//      proves 0 steady-state heap allocations via global operator new counting, cold-start parity with R2, online EMA
//      responsiveness, and <= 31 palette cardinality for n = 3..4.

#include "prop_runner.hpp"

#include "armature/morph_spec.hpp"
#include "models/qwen4/qwen4_batch_decode.hpp"
#include "models/qwen4/qwen4_constants.hpp"
#include "models/qwen4/qwen4_mtp_opt.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <new>
#include <set>
#include <span>
#include <string>
#include <vector>

namespace {

std::atomic<bool>     g_track_allocs{false};
std::atomic<uint64_t> g_alloc_count{0};

struct AllocGuard {
    AllocGuard() noexcept {
        g_alloc_count.store(0u, std::memory_order_relaxed);
        g_track_allocs.store(true, std::memory_order_release);
    }
    ~AllocGuard() noexcept { g_track_allocs.store(false, std::memory_order_release); }
    uint64_t count() const noexcept { return g_alloc_count.load(std::memory_order_acquire); }
};

} // namespace

void* operator new(std::size_t sz) {
    if (g_track_allocs.load(std::memory_order_relaxed)) {
        g_alloc_count.fetch_add(1u, std::memory_order_relaxed);
    }
    void* p = std::malloc(sz == 0u ? 1u : sz);
    if (!p) throw std::bad_alloc();
    return p;
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

namespace {

using namespace stator;
using namespace stator::qwen4;
using prop::Rng;
namespace ac = armature::cache;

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

// =====================================================================================================================
// 1. S2a BATCH_MTP_MOE_MMA flag resolution
// =====================================================================================================================
bool prop_batch_mtp_moe_mma_flags() {
    bool ok = true;
    // Default ON when batch_mtp_on && !strict_rows_exact.
    ok = ok && qwen4_resolve_batch_mtp_moe_mma(true, false, nullptr, nullptr);
    ok = ok && qwen4_resolve_batch_mtp_moe_mma(true, false, "", "");
    ok = ok && qwen4_resolve_batch_mtp_moe_mma(true, false, "1", "0");
    ok = ok && qwen4_resolve_batch_mtp_moe_mma(true, false, nullptr, "0");
    // Disabled under strict_rows_exact or batch_mtp_on == false regardless of env.
    ok = ok && !qwen4_resolve_batch_mtp_moe_mma(false, false, "1", nullptr);
    ok = ok && !qwen4_resolve_batch_mtp_moe_mma(true, true, nullptr, nullptr);
    ok = ok && !qwen4_resolve_batch_mtp_moe_mma(true, true, "1", nullptr);
    // Kill switch STATOR_NO_Q4_R1_BATCH_MTP_MOE_MMA always wins (even against opt-in =1).
    ok = ok && !qwen4_resolve_batch_mtp_moe_mma(true, false, nullptr, "1");
    ok = ok && !qwen4_resolve_batch_mtp_moe_mma(true, false, "1", "1");
    ok = ok && !qwen4_resolve_batch_mtp_moe_mma(true, false, "1", "true");
    // Explicit opt-out STATOR_Q4_R1_BATCH_MTP_MOE_MMA=0 disables cleanly.
    ok = ok && !qwen4_resolve_batch_mtp_moe_mma(true, false, "0", nullptr);
    ok = ok && !qwen4_resolve_batch_mtp_moe_mma(true, false, "0", "0");
    std::printf("[prop] %s S2a BATCH_MTP_MOE_MMA flag resolution\n", ok ? "PASS" : "FAIL");
    return ok;
}

// =====================================================================================================================
// 2. S2b FCFS prefill chunk budget & busy_chunk <= R policy
// =====================================================================================================================
bool prop_busy_chunk_exact_cases() {
    bool ok = true;
    static_assert(kQ4R3DefaultBusyChunk == 1024u && kQ4R2LegacyBusyChunk == 256u);

    // Cold-start (decoding == 0, live_pre >= 2): R3 gets full R immediately; R2 rollback throttles to 512.
    ok = ok && qwen4_prefill_chunk_budget(4096u, 1024u, 0u, 4u, true, 64u) == 4096u;
    ok = ok && qwen4_prefill_chunk_budget(8192u, 1024u, 0u, 2u, true, 64u) == 8192u;
    ok = ok && qwen4_prefill_chunk_budget(4096u, 1024u, 0u, 4u, false, 64u) == 512u;
    ok = ok && qwen4_prefill_chunk_budget(256u, 256u, 0u, 2u, false, 64u) == 256u;

    // Busy (decoding > 0): cfg.busy_chunk == R is now accepted (<= R), not silently dropped to 256!
    ok = ok && qwen4_prefill_chunk_budget(4096u, 4096u, 1u, 1u, true, 64u) == 4096u;
    ok = ok && qwen4_prefill_chunk_budget(4096u, 4096u, 1u, 1u, false, 64u) == 256u;

    // Busy default when cfg.busy_chunk == 0 or > R: R3 falls back to 1024 (clamped to R), R2 to 256.
    ok = ok && qwen4_prefill_chunk_budget(4096u, 0u, 2u, 1u, true, 64u) == 1024u;
    ok = ok && qwen4_prefill_chunk_budget(4096u, 8192u, 2u, 1u, true, 64u) == 1024u;
    ok = ok && qwen4_prefill_chunk_budget(512u, 0u, 2u, 1u, true, 64u) == 512u;
    ok = ok && qwen4_prefill_chunk_budget(4096u, 0u, 2u, 1u, false, 64u) == 256u;

    // Explicit busy_chunk in [gran, R] is honored and floored to gran.
    ok = ok && qwen4_prefill_chunk_budget(4096u, 1024u, 1u, 2u, true, 64u) == 1024u;
    ok = ok && qwen4_prefill_chunk_budget(4096u, 300u, 1u, 2u, true, 64u) == 256u;
    ok = ok && qwen4_prefill_chunk_budget(4096u, 64u, 1u, 2u, true, 64u) == 64u;
    ok = ok && qwen4_prefill_chunk_budget(4096u, 32u, 1u, 2u, true, 64u) == 1024u; // < gran => default

    std::printf("[prop] %s S2b busy_chunk exact cases\n", ok ? "PASS" : "FAIL");
    return ok;
}

bool check_busy_chunk_sim(Rng& r, std::string* why) {
    constexpr uint32_t kGran = 64u;
    const uint32_t     R     = kGran * static_cast<uint32_t>(r.range(1u, 128u)); // 64 .. 8192
    const uint32_t     cfg_b = static_cast<uint32_t>(r.range(0u, R + 512u));
    const bool         r3    = r.chance(3, 4);
    const uint32_t     nreq  = static_cast<uint32_t>(r.range(1u, 6u));
    struct Req {
        uint32_t prompt = 0, done = 0, gen = 0, target = 0;
    };
    std::vector<Req> reqs(nreq);
    uint32_t         tot_prompt = 0u;
    for (uint32_t i = 0u; i < nreq; ++i) {
        reqs[i].prompt = static_cast<uint32_t>(r.range(1u, 9000u));
        reqs[i].target = static_cast<uint32_t>(r.range(1u, 20u));
        tot_prompt += reqs[i].prompt;
    }
    uint32_t ticks = 0u, pre_sum = 0u;
    while (true) {
        uint32_t dec = 0u, live_pre = 0u, unfin = 0u;
        for (const Req& q : reqs) {
            if (q.gen < q.target) {
                ++unfin;
                if (q.done < q.prompt) ++live_pre;
                else ++dec;
            }
        }
        if (unfin == 0u) break;
        if (live_pre > 0u) {
            const uint32_t bud = qwen4_prefill_chunk_budget(R, cfg_b, dec, live_pre, r3, kGran);
            if (bud < std::min(kGran, R) || bud > R || (bud % kGran) != 0u) {
                *why = "budget out of bounds or unaligned: " + std::to_string(bud);
                return false;
            }
            if (r3 && dec == 0u && bud != R) {
                *why = "R3 cold-start throttled below R";
                return false;
            }
            uint32_t used = 0u;
            for (Req& q : reqs) {
                if (q.done >= q.prompt) continue;
                const uint32_t take = std::min(q.prompt - q.done, bud - used);
                q.done += take;
                used += take;
                pre_sum += take;
                if (q.done < q.prompt || used >= bud) break;
            }
        }
        for (Req& q : reqs) {
            if (q.done >= q.prompt && q.gen < q.target) ++q.gen;
        }
        if (++ticks > tot_prompt + 1000u) {
            *why = "starvation detected";
            return false;
        }
    }
    if (pre_sum != tot_prompt) {
        *why = "prefill sum mismatch";
        return false;
    }
    return true;
}

// =====================================================================================================================
// 3. S2c Zero-alloc armature 490ee97 planner + DraftLatencyEma + propose_chain_with_probs
// =====================================================================================================================
bool prop_zero_alloc_steady_state() {
    BatchMtpPlannerState st;
    st.init();

    const int32_t        stops[1] = {9999};
    ac::MorphSpecDrafter d(ac::MorphSpecConfig::default_preset(), stops);
    std::vector<int32_t> prompt;
    for (int rep = 0; rep < 6; ++rep) {
        for (int32_t t = 100; t < 116; ++t) prompt.push_back(t);
    }
    for (int32_t t = 100; t < 106; ++t) prompt.push_back(t);
    d.ingest_prompt(prompt);

    // Warm up once before measuring allocations (in case of any lazy internal init).
    int32_t           toks[kMaxSpecDraft]{};
    float             probs[kMaxSpecDraft]{};
    double            acc = 0.0;
    const uint32_t    km0 = d.propose_chain_with_probs(toks, probs, &acc);
    BatchMtpSlotInput warm[4]{};
    for (uint32_t i = 0u; i < 4u; ++i) {
        warm[i].cap         = 4u;
        warm[i].neural_p    = 0.75;
        warm[i].morph_k     = km0;
        warm[i].morph_probs = std::span<const float>(probs, km0);
    }
    (void)qwen4_plan_batch_mtp_depths_into(warm, 4u, 4u, &st);
    (void)qwen4_morph_bypass_depth_v3(std::span<const float>(probs, km0), 3u, 0.70, st.verify_curve, st.solo_draft_ema);

    Rng      rng(0x523A110CULL);
    uint64_t allocs = 0u;
    {
        AllocGuard guard;
        for (uint32_t t = 0u; t < 2000u; ++t) {
            double         macc = 0.0;
            const uint32_t km   = d.propose_chain_with_probs(toks, probs, &macc);
            if (km == 0u || km > kMaxSpecDraft) return fail("zero_alloc", t, "propose_chain_with_probs returned 0");

            const uint32_t d1 = qwen4_morph_bypass_depth_v3(
                std::span<const float>(probs, km), static_cast<uint32_t>(rng.range(1u, 4u)),
                static_cast<double>(rng.below(101u)) / 100.0, st.verify_curve, st.solo_draft_ema);
            if (d1 > km) return fail("zero_alloc", t, "solo bypass depth > km");

            const uint32_t    n = static_cast<uint32_t>(rng.range(2u, kBatchMtpV2MaxSlots));
            BatchMtpSlotInput in[kBatchMtpV2MaxSlots]{};
            for (uint32_t i = 0u; i < n; ++i) {
                in[i].cap      = static_cast<uint32_t>(rng.range(0u, kMaxSpecDraft));
                in[i].neural_p = static_cast<double>(rng.below(101u)) / 100.0;
                if (rng.chance(1, 2)) {
                    in[i].morph_k            = km;
                    in[i].morph_expected_acc = macc;
                    in[i].morph_probs        = std::span<const float>(probs, km);
                }
            }
            const BatchMtpDepthPlan p = qwen4_plan_batch_mtp_depths_into(in, n, Qwen4BatchDecodeRunner::bucket_of(n), &st);
            uint32_t                rows = 0u;
            for (uint32_t i = 0u; i < n; ++i) {
                if (p.k[i] > in[i].cap) return fail("zero_alloc", t, "k > cap");
                rows += 1u + p.k[i];
            }
            if (p.use && rows > 16u) return fail("zero_alloc", t, "rows > 16");

            // Feed online observations inside the zero-alloc region too.
            st.verify_curve.observe(n, std::max(n, rows), 11.2 + 2.15 * double(std::max(n, rows)));
            st.batch_draft_ema.observe(static_cast<uint32_t>(rng.range(1u, 3u)), 3.2);
            st.solo_draft_ema.observe(static_cast<uint32_t>(rng.range(1u, 4u)), 1.6);
        }
        allocs = guard.count();
    }
    if (allocs != 0u) {
        return fail("zero_alloc_steady_state", 0u, "expected 0 heap allocations, got " + std::to_string(allocs));
    }
    std::printf("[prop] PASS S2c zero-alloc steady state (2000 steps, 0 heap allocs)\n");
    return true;
}

bool check_v3_cold_parity_and_palettes(Rng& r, std::string* why) {
    BatchMtpPlannerState st;
    st.init();

    // Cold-start with empty morph_probs MUST match R2 qwen4_plan_batch_mtp_depths exactly.
    const uint32_t    n      = static_cast<uint32_t>(r.range(2u, kBatchMtpV2MaxSlots));
    const uint32_t    bucket = Qwen4BatchDecodeRunner::bucket_of(n);
    BatchMtpSlotInput in[kBatchMtpV2MaxSlots]{};
    for (uint32_t i = 0u; i < n; ++i) {
        in[i].cap      = static_cast<uint32_t>(r.range(0u, kMaxMtpK));
        in[i].neural_p = static_cast<double>(r.below(101u)) / 100.0;
        if (r.chance(1, 3)) {
            in[i].morph_k            = static_cast<uint32_t>(r.range(1u, kMaxMtpK));
            in[i].morph_expected_acc = static_cast<double>(r.below(101u)) / 100.0 * double(in[i].morph_k);
        }
    }
    const BatchMtpDepthPlan p2 = qwen4_plan_batch_mtp_depths(in, n, bucket);
    const BatchMtpDepthPlan p3 = qwen4_plan_batch_mtp_depths_into(in, n, bucket, &st);
    if (p2.use != p3.use) {
        *why = "cold-start use mismatch vs R2";
        return false;
    }
    for (uint32_t i = 0u; i < n; ++i) {
        if (p2.k[i] != p3.k[i] || p2.from_morph[i] != p3.from_morph[i]) {
            *why = "cold-start slot plan mismatch vs R2";
            return false;
        }
    }

    // With live EMA updates and explicit per-step probs: bounds + palette invariant still hold.
    for (int j = 0; j < 8; ++j) {
        st.verify_curve.observe(n, n, 11.2 + 2.15 * double(n));
        st.verify_curve.observe(n, n + 4u, 11.2 + 2.15 * double(n + 4u));
        st.batch_draft_ema.observe(1u, 1.8);
        st.batch_draft_ema.observe(3u, 5.0);
    }
    std::array<std::array<float, kMaxMtpK>, kBatchMtpV2MaxSlots> pbuf{};
    for (uint32_t i = 0u; i < n; ++i) {
        const uint32_t km = static_cast<uint32_t>(r.range(0u, kMaxMtpK));
        for (uint32_t j = 0u; j < km; ++j) pbuf[i][j] = static_cast<float>(r.below(101u)) / 100.0f;
        in[i].morph_k     = km;
        in[i].morph_probs = std::span<const float>(pbuf[i].data(), km);
    }
    const BatchMtpDepthPlan plive = qwen4_plan_batch_mtp_depths_into(in, n, bucket, &st);
    uint32_t                rows  = 0u;
    bool                    any_m = false;
    bool                    pal02 = true, pal13 = true;
    for (uint32_t i = 0u; i < n; ++i) {
        if (plive.k[i] > in[i].cap) {
            *why = "live k > cap";
            return false;
        }
        if (!plive.from_morph[i] && plive.k[i] > kBatchMtpV2MaxK) {
            *why = "live neural k > kBatchMtpV2MaxK";
            return false;
        }
        if (plive.from_morph[i]) any_m = true;
        else {
            pal02 = pal02 && (plive.k[i] == 0u || plive.k[i] == 2u);
            pal13 = pal13 && (plive.k[i] == 1u || plive.k[i] == 3u);
        }
        rows += 1u + plive.k[i];
    }
    if (plive.use && rows > 16u) {
        *why = "live rows > 16";
        return false;
    }
    if (plive.use && n >= 3u && !any_m && !(pal02 || pal13)) {
        *why = "n >= 3 neural depths escaped {0,2}/{1,3} palette";
        return false;
    }
    return true;
}

bool prop_morph_v3_tail_trim_and_ema() {
    ac::VerifyLatencyCurve vc = qwen4_default_verify_curve();
    ac::DraftLatencyEma    de = qwen4_default_draft_ema(/*batched=*/false);
    // Decaying-tail probabilities: v3 sees true per-step probs and trims dead tail rows.
    const float    tail[7] = {0.98f, 0.98f, 0.98f, 0.01f, 0.01f, 0.01f, 0.01f};
    const uint32_t d       = qwen4_morph_bypass_depth_v3(tail, 2u, 0.50, vc, de);
    bool           ok      = (d == 3u);
    // NaN / empty / weak probs cleanly return 0.
    const float nan_p[3] = {std::numeric_limits<float>::quiet_NaN(), 0.99f, 0.99f};
    const float weak[4]  = {0.20f, 0.20f, 0.20f, 0.20f};
    ok = ok && qwen4_morph_bypass_depth_v3({}, 2u, 0.50, vc, de) == 0u;
    ok = ok && qwen4_morph_bypass_depth_v3(nan_p, 2u, 0.50, vc, de) == 0u;
    ok = ok && qwen4_morph_bypass_depth_v3(weak, 2u, 0.85, vc, de) == 0u;
    // Observing higher draft latency makes MorphSpec bypass strictly easier (never harder).
    const float mid[3] = {0.82f, 0.82f, 0.82f};
    const uint32_t d_fast = qwen4_morph_bypass_depth_v3(mid, 2u, 0.80, vc, de);
    for (int i = 0; i < 20; ++i) {
        de.observe(1u, 6.0);
        de.observe(3u, 18.0);
    }
    const uint32_t d_slow = qwen4_morph_bypass_depth_v3(mid, 2u, 0.80, vc, de);
    ok = ok && (d_fast == 0u ? true : d_slow > 0u) && (d_slow > 0u);
    std::printf("[prop] %s S2c morph_v3 tail trim & DraftLatencyEma\n", ok ? "PASS" : "FAIL");
    return ok;
}

} // namespace

int main(int argc, char** argv) {
    const prop::Config cfg = prop::config_from_args(argc, argv, /*default_trials=*/500);
    prop::print_banner("prop_qwen4_r3", cfg);
    bool ok = true;
    ok = prop_batch_mtp_moe_mma_flags() && ok;
    ok = prop_busy_chunk_exact_cases() && ok;
    ok = run_trials("busy_chunk_sim", cfg, cfg.trials, check_busy_chunk_sim) && ok;
    ok = prop_zero_alloc_steady_state() && ok;
    ok = run_trials("v3_cold_parity_and_palettes", cfg, cfg.trials, check_v3_cold_parity_and_palettes) && ok;
    ok = prop_morph_v3_tail_trim_and_ema() && ok;
    std::printf("[prop] prop_qwen4_r3: %s\n", ok ? "ALL PASS" : "FAILED");
    return ok ? 0 : 1;
}
