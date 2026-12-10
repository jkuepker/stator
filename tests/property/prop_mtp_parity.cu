// tests/property/prop_mtp_parity.cu — randomized property suite for the Qwen4 MTP speculative-step optimizer
// (src/models/qwen4/qwen4_mtp_opt.{hpp,cpp}, kernels/qw4_mtp_exact.cu) and the commit-by-replay parity it relies on.
//
// Properties (SplitMix64-seeded; every GPU check is a bitwise memcmp / exact integer oracle):
//   3. (pure CPU, runs first) AcceptanceTracker / Qwen4MtpOptimizer: 1 <= K <= max_k (0 when disabled), monotonicity
//      (pointwise-higher acceptance never yields a smaller K / EWMA from identical state), sustained 0% throttles to 1,
//      sustained 100% recovers to max_k, reset() restores the exact initial state, env parsing (STATOR_QWEN4_MTP_K,
//      STATOR_NO_V02_MTP rollback) incl. one setenv round trip, verdict decode validation.
//   1. qw4_mtp_write_pos / qw4_mtp_chain_prep / qw4_mtp_verdict_greedy for K = 0..7, P_c up to INT32_MAX - 7 and
//      EVERY match length m = 0..K (all (K, m) pairs are enumerated first): exact int32 outputs vs a CPU oracle, zero
//      out-of-bounds writes (canary guard words on both sides of every output buffer, interior pre-filled with the
//      canary so a missed write is caught), greedy targets incl. equal-max ties (lowest id wins), negative / subnormal
//      / huge logits and +huge padding columns that must never be read. Both the sampler-composed path
//      (Qwen4MtpOptimizer::run_greedy_verdict) and the precomputed-trunk path are covered.
//   2. Commit parity for R = K + 1 verify rows, EVERY n_commit a = 1..K+1 (the `.accepted` of GdnReplayArgs /
//      RingCommitArgs / QsaTailCommitArgs): batched gdn_conv + gdn_recurrent(write_tape) + (a < R ? gdn_replay +
//      ring_commit : the verify pass's own state) == a sequential R = 1 chain, bit for bit (GDN state, conv ring, per-row
//      y / out rows); qsa_compress(R) + qsa_tail_commit(a) == a sequential qsa_compress(1) + qsa_tail_commit(1) chain
//      (tail + committed pool groups), with default and non-default k_stride.
//   4. (v0.7 C) Deferring the trailing j = K MTP KV-completion row to the full-accept branch: committed MTP tail, committed
//      MTP pool groups, mtp_krows[0..a-1] and spec_xprev are bit-identical to the eager K + 1 row chain for every a.
//   5. (v0.8, engine level) `--spec mtp` concurrency >= 2 auto-batch: greedy requests are routed through the batched R = 1
//      decode instead of serial spec_step. T = 0 token streams must equal `--spec off` exactly at c = 1 and c = 4
//      (submitted together AND staggered, so request 0 is demoted from spec_step to batched decode mid-flight; the demotion is sticky), with the auto-batch
//      default AND with STATOR_NO_V08_MTP_AUTO_BATCH=1 (rollback: every request keeps proposing drafts; with auto-batch the
//      total proposed drafts is strictly smaller). Needs a Qwen4 bundle with mtp.layers.0: $STATOR_QWEN4_FIXTURE_DIR/tiny.stator
//      (written by tests/qwen4/test_qwen4_forward), else ./qwen4_forward_fixture/tiny.stator, else (with --gpu only)
//      $STATOR_QWEN4_BUNDLE; SKIPs (exit 0) when none exists (e.g. before test_qwen4_forward has produced the fixture).
//   (3c also pins the v0.9 default adaptive ceiling kDefaultMtpK = 2 with STATOR_QWEN4_MTP_K / rollback overrides.)
//
// Seed: `--seed <u64>` / `--seed=<u64>` / STATOR_PROP_SEED (0x.. ok); default fixed. Exit: 0 pass, 1 fail, 77 no CUDA
// device (property 3 still runs first), 2 usage.

#include "models/qwen4/kernels/qwen4_kernels.hpp"
#include "models/qwen4/qwen4_batch_decode.hpp"
#include "models/qwen4/qwen4_cuda_graph.hpp"
#include "models/qwen4/qwen4_graph.hpp"
#include "models/qwen4/qwen4_mtp_opt.hpp"

#include "format/bundle_mmap.hpp" // peek_bundle_info

#include "stator/cuda_ctx.hpp"
#include "stator/engine.hpp"
#include "stator/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <condition_variable>
#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using stator::BufferView;
using stator::CudaBuffer;
using stator::CudaDevice;
using stator::CudaStream;
using stator::ErrorCode;
using stator::MemKind;
using stator::SamplerDispatchParams;
using stator::Status;
using namespace stator::qwen4;

namespace {

constexpr uint64_t kDefaultSeed = 0x4D5450A21117A5EDULL;
constexpr uint8_t  kSentinel    = 0xA5u;
constexpr uint32_t kGuard       = 4;                                  // guard words on each side of an int32 buffer
constexpr int32_t  kCanary      = static_cast<int32_t>(0xC0DEC0DEu);

// =================================================================================================================
// Reporting
// =================================================================================================================
uint64_t g_seed     = kDefaultSeed;
int      g_checks   = 0;
int      g_failures = 0;

__attribute__((format(printf, 2, 3))) bool chk(bool ok, const char* f, ...) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
    }
    std::printf("  [%s] ", ok ? "PASS" : "FAIL");
    va_list ap;
    va_start(ap, f);
    std::vprintf(f, ap);
    va_end(ap);
    std::printf("\n");
    return ok;
}

void section(const char* title) {
    std::printf("\n== %s ==\n", title);
}

void print_summary() {
    std::printf("\n=== prop_mtp_parity: %d checks, %d failures (seed 0x%016" PRIx64 ") ===\n", g_checks, g_failures,
                g_seed);
}

// First few failure details only (keeps logs readable).
struct Tally {
    size_t bad  = 0;
    size_t seen = 0;
    __attribute__((format(printf, 2, 3))) void fail(const char* f, ...) {
        ++bad;
        if (bad > 6) {
            return;
        }
        std::printf("    ! ");
        va_list ap;
        va_start(ap, f);
        std::vprintf(f, ap);
        va_end(ap);
        std::printf("\n");
    }
};

// =================================================================================================================
// SplitMix64 (all randomness from raw bits: reproducible across standard libraries)
// =================================================================================================================
struct SplitMix64 {
    uint64_t s = 0;
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    uint32_t u32() { return static_cast<uint32_t>(next() >> 32); }
    uint32_t below(uint32_t n) { return static_cast<uint32_t>((uint64_t(u32()) * n) >> 32); } // n > 0
    double   unit() { return double(next() >> 11) * (1.0 / 9007199254740992.0); }             // [0, 1)
};

SplitMix64 g_rng;

float uni(float lo, float hi) {
    return lo + (hi - lo) * static_cast<float>(g_rng.unit());
}

uint32_t fbits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return u;
}

float bitsf(uint32_t u) {
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

// IEEE RNE FP32 -> BF16 (NaN quietened).
uint16_t f2bf(float f) {
    uint32_t u = fbits(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

std::vector<uint16_t> rbf16(size_t n, float lo, float hi) {
    std::vector<uint16_t> v(n);
    for (uint16_t& x : v) {
        x = f2bf(uni(lo, hi));
    }
    return v;
}

std::vector<float> rf32(size_t n, float lo, float hi) {
    std::vector<float> v(n);
    for (float& x : v) {
        x = uni(lo, hi);
    }
    return v;
}

// =================================================================================================================
// Property 3 (pure CPU): AcceptanceTracker / Qwen4MtpOptimizer / env parsing / verdict decode
// =================================================================================================================
Qwen4MtpOptimizer make_opt(uint32_t engine_k, bool v02, MtpEnvK::Kind kind, uint32_t k) {
    MtpOptimizerConfig c;
    c.engine_k = engine_k;
    c.v02      = v02;
    c.env.kind = kind;
    c.env.k    = k;
    return Qwen4MtpOptimizer(c);
}

void prop_tracker_bounds() {
    section("Property 3a: AcceptanceTracker bounds (1 <= K <= max_k when enabled, 0 when disabled)");
    Tally t;
    for (uint32_t trial = 0; trial < 400; ++trial) {
        const uint32_t max_k = g_rng.below(11); // 0 (disabled) .. 10 (>7 clamps)
        const uint32_t eff   = max_k == 0u ? 0u : std::min(max_k, kMaxMtpK);
        AcceptanceTracker tr(max_k);
        if (tr.max_k() != eff || tr.current_k() != eff || tr.enabled() != (eff != 0u)) {
            t.fail("trial %u: init max_k=%u k=%u (want %u)", trial, tr.max_k(), tr.current_k(), eff);
        }
        for (uint32_t s = 0; s < 200; ++s) {
            const uint32_t ran = g_rng.below(10);          // 0..9 (0 is ignored)
            const uint32_t acc = g_rng.below(ran + 3u);    // may exceed `ran` (clamped)
            tr.observe(acc, ran);
            const uint32_t k = tr.current_k();
            const bool     ok = eff == 0u ? (k == 0u) : (k >= 1u && k <= eff);
            if (!ok || tr.ewma_q16() < 0 || tr.ewma_q16() > AcceptanceTracker::kOne) {
                t.fail("trial %u step %u: k=%u ewma=%d eff=%u", trial, s, k, tr.ewma_q16(), eff);
                break;
            }
        }
    }
    chk(t.bad == 0, "tracker K stays in [1, max_k] (0 when disabled), EWMA in [0, 1] (%zu bad)", t.bad);
}

void prop_tracker_monotone() {
    section("Property 3b: monotonicity, throttle-down, recovery, reset");
    Tally mono;
    Tally sustained;
    Tally reset_t;
    for (uint32_t trial = 0; trial < 300; ++trial) {
        const uint32_t max_k = 1u + g_rng.below(kMaxMtpK);
        AcceptanceTracker base(max_k);
        const uint32_t warm = g_rng.below(40);
        for (uint32_t i = 0; i < warm; ++i) {
            const uint32_t p = 1u + g_rng.below(kMaxMtpK);
            base.observe(g_rng.below(p + 1u), p);
        }
        // Pointwise-higher acceptance, identical proposals.
        AcceptanceTracker hi = base;
        AcceptanceTracker lo = base;
        for (uint32_t i = 0; i < 80; ++i) {
            const uint32_t p     = 1u + g_rng.below(kMaxMtpK);
            const uint32_t acc_b = g_rng.below(p + 1u);
            const uint32_t acc_a = acc_b + g_rng.below(p - acc_b + 1u);
            hi.observe(acc_a, p);
            lo.observe(acc_b, p);
            if (hi.current_k() < lo.current_k() || hi.ewma_q16() < lo.ewma_q16()) {
                mono.fail("trial %u step %u: hi k=%u/%d < lo k=%u/%d", trial, i, hi.current_k(), hi.ewma_q16(),
                          lo.current_k(), lo.ewma_q16());
                break;
            }
        }
        // Sustained 100% vs 0% from the identical initial state.
        AcceptanceTracker all(max_k), none(max_k);
        uint32_t          prev_all = all.current_k(), prev_none = none.current_k();
        for (uint32_t i = 0; i < 100; ++i) {
            const uint32_t p = 1u + g_rng.below(kMaxMtpK);
            all.observe(p, p);
            none.observe(0u, p);
            if (all.current_k() < none.current_k() || all.current_k() < prev_all || none.current_k() > prev_none) {
                sustained.fail("trial %u step %u: all=%u none=%u", trial, i, all.current_k(), none.current_k());
                break;
            }
            prev_all  = all.current_k();
            prev_none = none.current_k();
        }
        if (all.current_k() != max_k || none.current_k() != 1u) {
            sustained.fail("trial %u: end all=%u (want %u) none=%u (want 1)", trial, all.current_k(), max_k,
                           none.current_k());
        }
        // Recovery after a collapse.
        for (uint32_t i = 0; i < 100; ++i) {
            none.observe(4u, 4u);
        }
        if (none.current_k() != max_k) {
            sustained.fail("trial %u: no recovery to max_k (%u != %u)", trial, none.current_k(), max_k);
        }
        // reset() restores the exact initial state.
        none.reset();
        if (!(none == AcceptanceTracker(max_k)) || none.steps() != 0u || none.current_k() != max_k) {
            reset_t.fail("trial %u: reset state differs", trial);
        }
    }
    chk(mono.bad == 0, "pointwise-higher acceptance never yields smaller K / EWMA (%zu bad)", mono.bad);
    chk(sustained.bad == 0, "sustained 100%% >= sustained 0%%, 0%% throttles to K=1, 100%% recovers to max_k (%zu bad)",
        sustained.bad);
    chk(reset_t.bad == 0, "reset() restores the exact initial tracker state (%zu bad)", reset_t.bad);
}

void prop_env_and_optimizer() {
    section("Property 3c: env parsing, STATOR_NO_V02_MTP rollback, Qwen4MtpOptimizer K selection");
    {
        struct Case {
            const char*      v;
            MtpEnvK::Kind    kind;
            uint32_t         k;
        };
        const Case cases[] = {
            {nullptr, MtpEnvK::Kind::Unset, 0},    {"", MtpEnvK::Kind::Unset, 0},
            {"0", MtpEnvK::Kind::Disabled, 0},     {"00", MtpEnvK::Kind::Disabled, 0},
            {"1", MtpEnvK::Kind::Fixed, 1},        {"4", MtpEnvK::Kind::Fixed, 4},
            {"7", MtpEnvK::Kind::Fixed, 7},        {"07", MtpEnvK::Kind::Fixed, 7},
            {"8", MtpEnvK::Kind::Invalid, 0},      {"-1", MtpEnvK::Kind::Invalid, 0},
            {"abc", MtpEnvK::Kind::Invalid, 0},    {"4x", MtpEnvK::Kind::Invalid, 0},
            {" 4", MtpEnvK::Kind::Invalid, 0},     {"99999", MtpEnvK::Kind::Invalid, 0},
            {"+3", MtpEnvK::Kind::Invalid, 0},     {"3.0", MtpEnvK::Kind::Invalid, 0},
        };
        Tally t;
        for (const Case& c : cases) {
            const MtpEnvK e = parse_mtp_k_env(c.v);
            if (e.kind != c.kind || (c.kind == MtpEnvK::Kind::Fixed && e.k != c.k)) {
                t.fail("parse_mtp_k_env('%s') -> kind %d k %u", c.v != nullptr ? c.v : "(null)",
                       static_cast<int>(e.kind), e.k);
            }
        }
        const char* yes[] = {"1"};
        const char* no[]  = {nullptr, "", "0", "11", "true", " 1", "2"};
        for (const char* v : yes) {
            if (!parse_no_v02_mtp_env(v)) {
                t.fail("parse_no_v02_mtp_env('%s') should be true", v);
            }
        }
        for (const char* v : no) {
            if (parse_no_v02_mtp_env(v)) {
                t.fail("parse_no_v02_mtp_env('%s') should be false", v != nullptr ? v : "(null)");
            }
        }
        chk(t.bad == 0, "STATOR_QWEN4_MTP_K / STATOR_NO_V02_MTP pure parsers (%zu bad)", t.bad);
    }
    {
        Tally t;
        // engine without MTP
        {
            Qwen4MtpOptimizer o = make_opt(0, true, MtpEnvK::Kind::Unset, 0);
            if (o.enabled() || o.select_k() != 0u || o.use_device_verdict()) t.fail("engine_k=0 must disable");
        }
        // adaptive default: ceiling min(kDefaultMtpK = 2 (v0.9), engine_k)
        static_assert(kDefaultMtpK == 2u, "v0.9 kDefaultMtpK must be 2");
        {
            Qwen4MtpOptimizer o4 = make_opt(4, true, MtpEnvK::Kind::Unset, 0);
            if (o4.max_k() != 2u || o4.select_k() != 2u) t.fail("v0.9: engine_k=4 adaptive ceiling must be 2");
            Qwen4MtpOptimizer f4 = make_opt(7, true, MtpEnvK::Kind::Fixed, 4);
            if (f4.select_k() != 4u) t.fail("v0.7: STATOR_QWEN4_MTP_K=4 must still pin K=4 above the default ceiling");
            Qwen4MtpOptimizer r4 = make_opt(4, false, MtpEnvK::Kind::Unset, 0);
            if (r4.select_k() != 4u) t.fail("v0.7: STATOR_NO_V02_MTP rollback must keep the engine depth 4");
        }
        for (uint32_t engine_k = 1; engine_k <= kMaxMtpK; ++engine_k) {
            const uint32_t want = std::min(kDefaultMtpK, engine_k);
            Qwen4MtpOptimizer o = make_opt(engine_k, true, MtpEnvK::Kind::Unset, 0);
            if (!o.enabled() || !o.adaptive() || o.max_k() != want || o.select_k() != want ||
                !o.use_device_verdict() || !o.is_v02_enabled()) {
                t.fail("adaptive engine_k=%u: max_k=%u select=%u (want %u)", engine_k, o.max_k(), o.select_k(), want);
            }
            if (o.select_k(0) != 0u || o.select_k(1) != 1u || o.select_k(kMaxMtpK) != want) {
                t.fail("adaptive engine_k=%u: cap handling", engine_k);
            }
            for (uint32_t i = 0; i < 60; ++i) o.observe(0, o.select_k());
            if (o.select_k() != 1u) t.fail("adaptive engine_k=%u: no throttle to 1 (%u)", engine_k, o.select_k());
            for (uint32_t i = 0; i < 60; ++i) o.observe(o.select_k(), o.select_k());
            if (o.select_k() != want) t.fail("adaptive engine_k=%u: no recovery (%u != %u)", engine_k, o.select_k(), want);
            o.observe(0, 0); // ran_k == 0 is ignored
            for (uint32_t i = 0; i < 60; ++i) o.observe(0, o.select_k());
            o.reset();
            if (o.select_k() != want) t.fail("adaptive engine_k=%u: reset", engine_k);
        }
        // invalid env falls back to adaptive
        {
            Qwen4MtpOptimizer o = make_opt(7, true, MtpEnvK::Kind::Invalid, 0);
            if (!o.adaptive() || o.max_k() != kDefaultMtpK) t.fail("invalid env must be ignored");
        }
        // env disabled
        {
            Qwen4MtpOptimizer o = make_opt(7, true, MtpEnvK::Kind::Disabled, 0);
            if (o.enabled() || o.select_k() != 0u || o.use_device_verdict()) t.fail("env K=0 must disable");
        }
        // env fixed: K independent of engine_k and of acceptance history
        for (uint32_t fk = 1; fk <= kMaxMtpK; ++fk) {
            Qwen4MtpOptimizer o = make_opt(1 + g_rng.below(kMaxMtpK), true, MtpEnvK::Kind::Fixed, fk);
            for (uint32_t i = 0; i < 40; ++i) o.observe(0, o.select_k());
            if (o.adaptive() || o.select_k() != fk || o.select_k(fk + 1u) != fk || (fk > 1u && o.select_k(fk - 1u) != fk - 1u)) {
                t.fail("fixed K=%u: select=%u", fk, o.select_k());
            }
        }
        // rollback: v0.1.0 behaviour (fixed engine_k, env ignored, no device verdict)
        for (uint32_t engine_k = 1; engine_k <= kMaxMtpK; ++engine_k) {
            Qwen4MtpOptimizer o = make_opt(engine_k, false, MtpEnvK::Kind::Fixed, 1 + g_rng.below(kMaxMtpK));
            for (uint32_t i = 0; i < 40; ++i) o.observe(0, o.select_k());
            if (o.is_v02_enabled() || o.adaptive() || o.use_device_verdict() || o.select_k() != engine_k) {
                t.fail("rollback engine_k=%u: select=%u", engine_k, o.select_k());
            }
            Qwen4MtpOptimizer d = make_opt(engine_k, false, MtpEnvK::Kind::Disabled, 0);
            if (d.select_k() != engine_k) t.fail("rollback must ignore env K=0");
        }
        // engine_k above kMaxMtpK clamps
        {
            Qwen4MtpOptimizer o = make_opt(99, false, MtpEnvK::Kind::Unset, 0);
            if (o.select_k() != kMaxMtpK) t.fail("engine_k clamp");
        }
        // accepted_drafts <-> committed_rows
        for (uint32_t m = 0; m <= kMaxMtpK; ++m) {
            const uint32_t c = Qwen4MtpOptimizer::committed_rows_of(m);
            if (c != m + 1u || Qwen4MtpOptimizer::accepted_drafts_of(c) != m) t.fail("rows/accepted mapping m=%u", m);
        }
        chk(t.bad == 0, "Qwen4MtpOptimizer: adaptive / env-fixed / env-disabled / rollback / caps / reset (%zu bad)", t.bad);
    }
    {
        // One real setenv / unsetenv round trip through config_from_environment.
        Tally       t;
        const char* old_a = std::getenv("STATOR_NO_V02_MTP");
        const char* old_b = std::getenv("STATOR_QWEN4_MTP_K");
        const std::string sa = old_a != nullptr ? old_a : "";
        const std::string sb = old_b != nullptr ? old_b : "";
        const bool        ha = old_a != nullptr, hb = old_b != nullptr;
        ::unsetenv("STATOR_NO_V02_MTP");
        ::unsetenv("STATOR_QWEN4_MTP_K");
        {
            Qwen4MtpOptimizer o(Qwen4MtpOptimizer::config_from_environment(7));
            if (!o.is_v02_enabled() || !o.adaptive() || o.select_k() != kDefaultMtpK) t.fail("default env");
        }
        ::setenv("STATOR_QWEN4_MTP_K", "3", 1);
        {
            Qwen4MtpOptimizer o(Qwen4MtpOptimizer::config_from_environment(7));
            if (o.env_k_override().kind != MtpEnvK::Kind::Fixed || o.select_k() != 3u) t.fail("env K=3");
        }
        ::setenv("STATOR_QWEN4_MTP_K", "0", 1);
        {
            Qwen4MtpOptimizer o(Qwen4MtpOptimizer::config_from_environment(7));
            if (o.enabled()) t.fail("env K=0");
        }
        ::setenv("STATOR_QWEN4_MTP_K", "banana", 1);
        {
            Qwen4MtpOptimizer o(Qwen4MtpOptimizer::config_from_environment(7));
            if (o.env_k_override().kind != MtpEnvK::Kind::Invalid || !o.adaptive()) t.fail("env invalid");
        }
        ::setenv("STATOR_QWEN4_MTP_K", "3", 1);
        ::setenv("STATOR_NO_V02_MTP", "1", 1);
        {
            Qwen4MtpOptimizer o(Qwen4MtpOptimizer::config_from_environment(5));
            if (o.is_v02_enabled() || o.use_device_verdict() || o.select_k() != 5u) t.fail("STATOR_NO_V02_MTP=1");
        }
        if (ha) ::setenv("STATOR_NO_V02_MTP", sa.c_str(), 1); else ::unsetenv("STATOR_NO_V02_MTP");
        if (hb) ::setenv("STATOR_QWEN4_MTP_K", sb.c_str(), 1); else ::unsetenv("STATOR_QWEN4_MTP_K");
        chk(t.bad == 0, "config_from_environment setenv / unsetenv round trip (%zu bad)", t.bad);
    }
    {
        // decode_verdict: valid vectors round trip, corrupt ones are rejected.
        Tally t;
        for (uint32_t trial = 0; trial < 300; ++trial) {
            const uint32_t k = g_rng.below(kMaxMtpK + 1u);
            const uint32_t m = g_rng.below(k + 1u);
            std::vector<int32_t> v(k + 2u, kMtpVerdictPad);
            v[0] = static_cast<int32_t>(m);
            for (uint32_t i = 0; i <= m; ++i) v[1u + i] = static_cast<int32_t>(g_rng.below(248320u));
            MtpVerdict out;
            Status     st = Qwen4MtpOptimizer::decode_verdict(v.data(), k, &out);
            bool       ok = st.ok() && out.accepted_drafts == m && out.committed_rows == m + 1u && out.emitted_count == m + 1u;
            for (uint32_t i = 0; ok && i <= m; ++i) ok = out.tokens[i] == v[1u + i];
            if (!ok) t.fail("trial %u: decode k=%u m=%u", trial, k, m);
            if (m < k) {
                std::vector<int32_t> w = v;
                w[m + 2u + g_rng.below(k - m)] = 5; // corrupt one padding word
                if (Qwen4MtpOptimizer::decode_verdict(w.data(), k, &out).ok()) t.fail("trial %u: corrupt padding accepted", trial);
            }
            std::vector<int32_t> bad_m = v;
            bad_m[0] = static_cast<int32_t>(k + 1u);
            if (Qwen4MtpOptimizer::decode_verdict(bad_m.data(), k, &out).ok()) t.fail("trial %u: m > K accepted", trial);
            bad_m[0] = -1;
            if (Qwen4MtpOptimizer::decode_verdict(bad_m.data(), k, &out).ok()) t.fail("trial %u: m < 0 accepted", trial);
        }
        chk(t.bad == 0, "decode_verdict validates range of m and the -1 padding of verdict[m+2 .. K+1] (%zu bad)", t.bad);
    }
}

void prop_draft_shortlist_guard() {
    section("Property 3d (v0.9): DraftShortlistGuard sliding-window mid-vocab miss tracking and reset");
    Tally t;
    {
        DraftShortlistGuard g;
        if (!g.active || g.shortlist_n != 32768u || g.vocab != 248320u || g.tail_rows != 512u ||
            g.misses != 0u || g.window_mask != 0u || g.effective_shortlist_n() != 32768u) {
            t.fail("default DraftShortlistGuard state unexpected");
        }
    }
    for (uint32_t trial = 0; trial < 200; ++trial) {
        const uint32_t vocab = 64u + g_rng.below(248320u);
        const uint32_t tail  = 16u + g_rng.below(std::min<uint32_t>(512u, vocab / 3u));
        const uint32_t n     = 8u + g_rng.below(vocab - tail - 10u);
        DraftShortlistGuard g;
        g.reset(n, vocab, tail);
        if (!g.active || g.misses != 0u || g.window_mask != 0u || g.effective_shortlist_n() != n) {
            t.fail("trial %u: reset did not restore active state", trial);
            continue;
        }
        // Tokens in [0, n), [vocab - tail, vocab), and negative ids must never disable or increment misses.
        for (uint32_t i = 0; i < 60; ++i) {
            int32_t tok = 0;
            const uint32_t sel = g_rng.below(4);
            if (sel == 0u) tok = static_cast<int32_t>(g_rng.below(n));
            else if (sel == 1u) tok = static_cast<int32_t>(vocab - tail + g_rng.below(tail));
            else if (sel == 2u) tok = (i & 1u) ? static_cast<int32_t>(n - 1u) : static_cast<int32_t>(vocab - tail);
            else tok = -1 - static_cast<int32_t>(g_rng.below(100));
            g.observe_miss(tok);
            if (!g.active || g.misses != 0u || g.window_mask != 0u || g.effective_shortlist_n() != n) {
                t.fail("trial %u: non-mid token %d altered guard (n=%u V=%u tail=%u)", trial, tok, n, vocab, tail);
                break;
            }
        }
        // Sparse mid-vocab misses (5 misses, then flushed out by 16 in-shortlist rejections) keep guard active.
        const uint32_t mid_span = vocab - tail - n;
        for (uint32_t m = 0; m < DraftShortlistGuard::kDisableWindowMisses - 1u; ++m) {
            const int32_t miss = static_cast<int32_t>(n + (m == 0u && trial == 0u ? 0u : g_rng.below(mid_span)));
            g.observe_miss(miss);
            g.observe_miss(0);
            if (!g.active || g.effective_shortlist_n() != n) {
                t.fail("trial %u: sparse miss #%u disabled guard prematurely", trial, m + 1u);
                break;
            }
        }
        // Flush the 16-entry sliding window with in-shortlist rejections, then send 5 more sparse misses.
        for (uint32_t i = 0; i < 16u; ++i) {
            g.observe_miss(static_cast<int32_t>(vocab - 1u));
        }
        if (!g.active || g.window_mask != 0u || g.effective_shortlist_n() != n) {
            t.fail("trial %u: sliding window did not decay in-shortlist rejections", trial);
        }
        // >= kDisableWindowMisses (6) mid-vocab misses inside 16 rejections flips active = false.
        for (uint32_t m = 0; m < DraftShortlistGuard::kDisableWindowMisses; ++m) {
            const int32_t miss = static_cast<int32_t>(
                n + (m + 1u == DraftShortlistGuard::kDisableWindowMisses && trial == 0u ? mid_span - 1u : g_rng.below(mid_span)));
            g.observe_miss(miss);
            if ((trial & 1u) != 0u && m + 1u < DraftShortlistGuard::kDisableWindowMisses) {
                g.observe_miss(0); // interleaved in-shortlist misses within the 16-slot window
            }
        }
        if (g.active || g.effective_shortlist_n() != 0u) {
            t.fail("trial %u: %u mid misses in 16-slot window did not disable guard", trial,
                   DraftShortlistGuard::kDisableWindowMisses);
        }
        // Stays disabled on further observations until reset().
        g.observe_miss(0);
        if (g.active || g.effective_shortlist_n() != 0u) {
            t.fail("trial %u: guard re-enabled without reset", trial);
        }
        g.reset(n, vocab, tail);
        if (!g.active || g.misses != 0u || g.window_mask != 0u || g.effective_shortlist_n() != n) {
            t.fail("trial %u: second reset failed", trial);
        }
    }
    // Degenerate shapes (n == 0 or n + tail >= vocab) never disable and report effective_shortlist_n() == 0.
    {
        DraftShortlistGuard g;
        g.reset(0u, 1000u, 512u);
        for (uint32_t i = 0; i < 8u; ++i) g.observe_miss(100 + int32_t(i));
        if (!g.active || g.effective_shortlist_n() != 0u) t.fail("n=0 guard mutated");
        g.reset(600u, 1000u, 512u);
        for (uint32_t i = 0; i < 8u; ++i) g.observe_miss(700 + int32_t(i));
        if (!g.active || g.effective_shortlist_n() != 0u) t.fail("n+tail>=vocab guard mutated");
    }
    chk(t.bad == 0,
        "DraftShortlistGuard: [0, n) & [V-tail, V) never disable, sparse misses decay, >=6/16 mid misses disable, reset restores (%zu bad)",
        t.bad);
}

// =================================================================================================================
// Property 3e (v0.17, pure CPU): live env toggle for STATOR_NO_V17_HC_UP_V2
// =================================================================================================================
void prop_hc_up_v2_env() {
    section("Property 3e (v0.17): STATOR_NO_V17_HC_UP_V2 live env toggle");
    Tally             t;
    const char*       name = "STATOR_NO_V17_HC_UP_V2";
    const char*       old  = std::getenv(name);
    const bool        had  = old != nullptr;
    const std::string sv   = had ? old : "";
    ::unsetenv(name);
    if (!hc_up_mix_v2_enabled()) t.fail("%s unset => must be enabled", name);
    ::setenv(name, "0", 1);
    if (!hc_up_mix_v2_enabled()) t.fail("%s=0 => must be enabled", name);
    ::setenv(name, "1", 1);
    if (hc_up_mix_v2_enabled()) t.fail("%s=1 => must be disabled", name);
    if (had) ::setenv(name, sv.c_str(), 1); else ::unsetenv(name);
    chk(t.bad == 0, "STATOR_NO_V17_HC_UP_V2 re-read live via std::getenv (%zu bad)", t.bad);
}

// =================================================================================================================
// GPU harness
// =================================================================================================================
struct Gpu {
    std::unique_ptr<CudaDevice> dev;
    std::unique_ptr<CudaStream> stream;
    Qwen4Kernels                k;
};

Gpu* g_gpu = nullptr;

[[noreturn]] void fatal(const char* what, const char* msg) {
    ++g_failures;
    std::fprintf(stderr, "FATAL: %s: %s (seed 0x%016" PRIx64 ") -- aborting (CUDA context errors are sticky)\n", what,
                 msg, g_seed);
    std::printf("  [FAIL] FATAL: %s: %s\n", what, msg);
    print_summary();
    std::fflush(stdout);
    std::exit(1);
}

struct Buf {
    CudaBuffer cb;
    uint8_t*   h() const { return static_cast<uint8_t*>(cb.host_ptr); }
    template <typename T>
    T* as() const {
        return static_cast<T*>(cb.host_ptr);
    }
    BufferView view() const { return cb.view(); }
    BufferView at(uint64_t off, uint64_t len) const { return cb.view(off, len); }
    uint64_t   bytes() const { return cb.size; }
};

Buf make_buf(uint64_t bytes, bool pinned = false) {
    Buf          b;
    const uint64_t n  = std::max<uint64_t>(bytes, 16);
    const Status st = pinned ? g_gpu->dev->alloc_pinned_mapped(n, &b.cb) : g_gpu->dev->alloc_managed(n, 256, &b.cb);
    if (!st.ok() || b.cb.host_ptr == nullptr) {
        fatal(pinned ? "alloc_pinned_mapped" : "alloc_managed", st.message.c_str());
    }
    std::memset(b.cb.host_ptr, 0, size_t(b.cb.size));
    return b;
}

template <typename T>
Buf buf_from(const std::vector<T>& v) {
    Buf b = make_buf(uint64_t(v.size()) * sizeof(T));
    std::memcpy(b.h(), v.data(), v.size() * sizeof(T));
    return b;
}

std::vector<uint8_t> image(const Buf& b) {
    return std::vector<uint8_t>(b.h(), b.h() + b.bytes());
}

bool same_bytes(const Buf& a, const Buf& b, uint64_t bytes) {
    return std::memcmp(a.h(), b.h(), size_t(bytes)) == 0;
}

// int32 buffer with kGuard canary words on each side. The interior is also canary-filled so that a missed write shows.
struct Guarded {
    Buf      b;
    uint32_t n = 0;
    int32_t* data() const { return b.as<int32_t>() + kGuard; }
    BufferView view() const { return b.at(uint64_t(kGuard) * 4u, uint64_t(n) * 4u); }
    void fill_canary() const {
        int32_t* p = b.as<int32_t>();
        for (uint32_t i = 0; i < n + 2u * kGuard; ++i) p[i] = kCanary;
    }
    bool guards_ok() const {
        const int32_t* p = b.as<int32_t>();
        for (uint32_t i = 0; i < kGuard; ++i) {
            if (p[i] != kCanary || p[kGuard + n + i] != kCanary) return false;
        }
        return true;
    }
};

Guarded make_guarded(uint32_t n, bool pinned) {
    Guarded g;
    g.n = n;
    g.b = make_buf(uint64_t(n + 2u * kGuard) * 4u, pinned);
    g.fill_canary();
    return g;
}

template <typename F>
Status frame(F&& enc) {
    CudaStream&       s   = *g_gpu->stream;
    const Status      est = enc(s);
    const Status      sst = s.synchronize();
    const cudaError_t ce  = cudaGetLastError();
    if (ce != cudaSuccess) {
        fatal(cudaGetErrorName(ce), cudaGetErrorString(ce));
    }
    if (!sst.ok()) {
        fatal("CudaStream::synchronize", sst.message.c_str());
    }
    return est;
}

const Qwen4Kernels& K() {
    return g_gpu->k;
}

#define PROP_TRY(expr)                       \
    do {                                     \
        const ::stator::Status _ps = (expr); \
        if (!_ps.ok()) {                     \
            return _ps;                      \
        }                                    \
    } while (0)

template <typename F>
bool run_ok(const char* what, F&& enc) {
    const Status st = frame(std::forward<F>(enc));
    if (!st.ok()) {
        chk(false, "%s: dispatch failed: %s", what, st.message.c_str());
        return false;
    }
    return true;
}

// =================================================================================================================
// Property 1: position prep + greedy verdict
// =================================================================================================================
uint32_t cpu_argmax(const float* row, uint32_t vocab) {
    uint32_t best = 0;
    for (uint32_t i = 1; i < vocab; ++i) {
        if (row[i] > row[best]) best = i; // strict: lowest id wins ties (+0 == -0)
    }
    return best;
}

void fill_logit_row(float* row, uint32_t vocab, uint32_t stride) {
    const uint32_t regime = g_rng.below(6);
    for (uint32_t i = 0; i < vocab; ++i) {
        switch (regime) {
            case 0: row[i] = uni(-10.0f, 10.0f); break;
            case 1: row[i] = -uni(1.0e30f, 3.0e38f); break;                          // large negative
            case 2: {                                                                 // subnormals, both signs
                const uint32_t mant = static_cast<uint32_t>(g_rng.next() & 0x007FFFFFu);
                row[i] = bitsf(mant | (g_rng.below(2) != 0u ? 0x80000000u : 0u));
                break;
            }
            case 3: row[i] = uni(1.0e30f, 3.0e38f); break;                            // large positive
            case 4: row[i] = (g_rng.below(2) != 0u) ? 0.0f : -0.0f; break;           // all ties (+-0)
            default: row[i] = uni(-3.0f, 3.0f); break;
        }
    }
    if (regime == 5 || regime == 0) { // duplicate the maximum at 1..3 other positions: lowest id must win
        const uint32_t m   = cpu_argmax(row, vocab);
        const uint32_t dup = g_rng.below(4);
        for (uint32_t d = 0; d < dup; ++d) row[g_rng.below(vocab)] = row[m];
    }
    for (uint32_t i = vocab; i < stride; ++i) row[i] = 3.0e38f; // padding: must never be a candidate
}

struct VerdictCase {
    uint32_t k;
    uint32_t m_target;
};

void prop_pos_and_verdict() {
    section("Property 1: qw4_mtp_write_pos / chain_prep / verdict_greedy (K = 0..7, every match length m = 0..K)");
    static const uint32_t kPcEdges[] = {0u,      1u,      2u,       3u,       4u,       5u,       255u,
                                        256u,    4095u,   4096u,    65535u,   65536u,   131071u,  262143u,
                                        262144u, 262145u, 1u << 20, 1u << 22, 0x7FFFFFF0u, uint32_t(INT32_MAX) - kMaxMtpK};
    constexpr uint32_t kNumEdges = sizeof(kPcEdges) / sizeof(kPcEdges[0]);

    std::vector<VerdictCase> cases;
    for (uint32_t k = 0; k <= kMaxMtpK; ++k) {
        for (uint32_t m = 0; m <= k; ++m) cases.push_back({k, m});
    }
    const size_t enumerated = cases.size();
    for (uint32_t i = 0; i < 400; ++i) {
        const uint32_t k = g_rng.below(16) == 0u ? 0u : 1u + g_rng.below(kMaxMtpK);
        cases.push_back({k, g_rng.below(k + 1u)});
    }

    Tally pos_t, chain_t, verdict_t, trunk_t, oob_t;
    size_t coverage[kMaxMtpK + 1][kMaxMtpK + 1] = {};
    const Qwen4MtpOptimizer opt = make_opt(kMaxMtpK, true, MtpEnvK::Kind::Unset, 0);

    for (size_t ci = 0; ci < cases.size(); ++ci) {
        const uint32_t k   = cases[ci].k;
        const uint32_t mt  = cases[ci].m_target;
        const uint32_t p_c = (g_rng.below(2) != 0u) ? kPcEdges[g_rng.below(kNumEdges)] : g_rng.below(1u << 22);
        const int32_t  anchor = static_cast<int32_t>(g_rng.below(248320u));
        CudaStream&    cs     = *g_gpu->stream;

        // ---- mtp_pos: by value, then via device scalar ----
        for (int variant = 0; variant < 2; ++variant) {
            const Guarded pos = make_guarded(mtp_pos_ints(k), true);
            Buf           pc  = make_buf(16, true);
            pc.as<int32_t>()[0] = static_cast<int32_t>(p_c);
            Status st;
            if (variant == 0) {
                st = frame([&](CudaStream& s) { return dispatch_mtp_write_pos(s, pos.view(), k, p_c); });
            } else {
                st = frame([&](CudaStream& s) { return dispatch_mtp_write_pos(s, pos.view(), k, 0u, pc.at(0, 4)); });
            }
            if (!st.ok()) {
                pos_t.fail("case %zu: write_pos failed: %s", ci, st.message.c_str());
                continue;
            }
            for (uint32_t i = 0; i < mtp_pos_ints(k); ++i) {
                const int32_t want = static_cast<int32_t>(p_c + i / 3u);
                if (pos.data()[i] != want) {
                    pos_t.fail("case %zu (K=%u P_c=%u var=%d): pos[%u]=%d want %d", ci, k, p_c, variant, i,
                               pos.data()[i], want);
                    break;
                }
            }
            if (!pos.guards_ok()) oob_t.fail("case %zu: write_pos wrote outside mtp_pos (K=%u)", ci, k);
        }

        // ---- chain_prep: positions + draft_tok[0] = anchor, draft_tok[1..K] untouched ----
        for (int variant = 0; variant < 2; ++variant) {
            const Guarded pos   = make_guarded(mtp_pos_ints(k), true);
            const Guarded draft = make_guarded(k + 1u, true);
            std::vector<int32_t> before(k + 1u);
            for (uint32_t i = 1; i <= k; ++i) {
                before[i]        = static_cast<int32_t>(g_rng.below(248320u));
                draft.data()[i]  = before[i];
            }
            Buf pc = make_buf(16, true);
            Buf an = make_buf(16, true);
            pc.as<int32_t>()[0] = static_cast<int32_t>(p_c);
            an.as<int32_t>()[0] = anchor;
            Status st;
            if (variant == 0) {
                st = frame([&](CudaStream& s) {
                    return dispatch_mtp_chain_prep(s, pos.view(), draft.view(), k, p_c, anchor);
                });
            } else {
                st = frame([&](CudaStream& s) {
                    return dispatch_mtp_chain_prep(s, pos.view(), draft.view(), k, 0u, 0, pc.at(0, 4), an.at(0, 4));
                });
            }
            if (!st.ok()) {
                chain_t.fail("case %zu: chain_prep failed: %s", ci, st.message.c_str());
                continue;
            }
            bool ok = draft.data()[0] == anchor;
            for (uint32_t i = 1; i <= k; ++i) ok = ok && draft.data()[i] == before[i];
            for (uint32_t i = 0; i < mtp_pos_ints(k); ++i) ok = ok && pos.data()[i] == static_cast<int32_t>(p_c + i / 3u);
            if (!ok) chain_t.fail("case %zu (K=%u P_c=%u var=%d): chain_prep result mismatch", ci, k, p_c, variant);
            if (!pos.guards_ok() || !draft.guards_ok()) oob_t.fail("case %zu: chain_prep out-of-bounds write", ci);
        }

        // ---- verdict ----
        const uint32_t R      = k + 1u;
        const uint32_t vocab  = 16u + g_rng.below(1500);
        const uint32_t stride = vocab + g_rng.below(3) * g_rng.below(9);
        Buf            logits = make_buf(uint64_t(R) * stride * 4u);
        std::vector<uint32_t> trunk_ref(R);
        for (uint32_t r = 0; r < R; ++r) {
            float* row = logits.as<float>() + size_t(r) * stride;
            fill_logit_row(row, vocab, stride);
            trunk_ref[r] = cpu_argmax(row, vocab);
        }
        const Guarded draft = make_guarded(R, true);
        draft.data()[0]     = anchor;
        for (uint32_t t = 0; t < k; ++t) {
            if (t < mt) {
                draft.data()[t + 1u] = static_cast<int32_t>(trunk_ref[t]);
            } else if (t == mt) {
                draft.data()[t + 1u] = static_cast<int32_t>((trunk_ref[t] + 1u + g_rng.below(vocab - 1u)) % vocab);
            } else {
                draft.data()[t + 1u] = static_cast<int32_t>(g_rng.below(vocab));
            }
        }
        uint32_t m = 0;
        while (m < k && draft.data()[m + 1u] == static_cast<int32_t>(trunk_ref[m])) ++m;
        if (m > mt || (mt < k && m != mt)) {
            verdict_t.fail("case %zu: harness bug m=%u mt=%u", ci, m, mt);
        }
        ++coverage[k][m];
        std::vector<int32_t> want(k + 2u, kMtpVerdictPad);
        want[0] = static_cast<int32_t>(m);
        for (uint32_t t = 0; t <= m; ++t) want[1u + t] = static_cast<int32_t>(trunk_ref[t]);
        const std::vector<int32_t> draft_snapshot(draft.data(), draft.data() + R);

        // Path A: sampler (st_dispatch_sample_greedy) composed with the device verdict, one sync.
        {
            const Guarded verdict = make_guarded(mtp_verdict_ints(k), true);
            const Guarded trunk   = make_guarded(R, false);
            MtpVerdict    out;
            const Status  st = opt.run_greedy_verdict(cs, logits.view(), vocab, stride, trunk.view(), draft.view(),
                                                      verdict.view(), k, &out);
            const cudaError_t ce = cudaGetLastError();
            if (ce != cudaSuccess) fatal(cudaGetErrorName(ce), cudaGetErrorString(ce));
            if (!st.ok()) {
                verdict_t.fail("case %zu: run_greedy_verdict failed: %s", ci, st.message.c_str());
            } else {
                bool ok = true;
                for (uint32_t i = 0; i < k + 2u; ++i) ok = ok && verdict.data()[i] == want[i];
                if (!ok) {
                    verdict_t.fail("case %zu (K=%u m=%u vocab=%u): verdict array mismatch (got[0]=%d want[0]=%d)", ci,
                                   k, m, vocab, verdict.data()[0], want[0]);
                }
                bool dec = out.accepted_drafts == m && out.committed_rows == m + 1u && out.emitted_count == m + 1u;
                for (uint32_t t = 0; dec && t <= m; ++t) dec = out.tokens[t] == static_cast<int32_t>(trunk_ref[t]);
                if (!dec) verdict_t.fail("case %zu: decoded verdict mismatch", ci);
                bool tk = true;
                for (uint32_t r = 0; r < R; ++r) tk = tk && trunk.data()[r] == static_cast<int32_t>(trunk_ref[r]);
                if (!tk) trunk_t.fail("case %zu (K=%u vocab=%u stride=%u): st_dispatch_sample_greedy != CPU argmax", ci, k, vocab, stride);
            }
            if (!verdict.guards_ok() || !trunk.guards_ok() || !draft.guards_ok()) {
                oob_t.fail("case %zu: path A wrote outside verdict / trunk / draft", ci);
            }
        }
        // Path B: precomputed trunk_greedy (host oracle values) straight into the verdict kernel.
        {
            const Guarded verdict = make_guarded(mtp_verdict_ints(k), true);
            const Guarded trunk   = make_guarded(R, false);
            for (uint32_t r = 0; r < R; ++r) trunk.data()[r] = static_cast<int32_t>(trunk_ref[r]);
            const Status st = frame([&](CudaStream& s) {
                return dispatch_mtp_verdict_greedy(s, trunk.view(), draft.view(), verdict.view(), k);
            });
            if (!st.ok()) {
                verdict_t.fail("case %zu: verdict_greedy failed: %s", ci, st.message.c_str());
            } else {
                bool ok = true;
                for (uint32_t i = 0; i < k + 2u; ++i) ok = ok && verdict.data()[i] == want[i];
                if (!ok) verdict_t.fail("case %zu (K=%u m=%u): direct verdict mismatch", ci, k, m);
            }
            if (!verdict.guards_ok() || !trunk.guards_ok() || !draft.guards_ok()) {
                oob_t.fail("case %zu: path B wrote outside verdict / trunk / draft", ci);
            }
        }
        // The verdict kernels must never modify their inputs.
        for (uint32_t i = 0; i < R; ++i) {
            if (draft.data()[i] != draft_snapshot[i]) {
                oob_t.fail("case %zu: draft_tok[%u] modified", ci, i);
                break;
            }
        }
    }

    size_t uncovered = 0;
    for (uint32_t k = 0; k <= kMaxMtpK; ++k) {
        for (uint32_t m = 0; m <= k; ++m) uncovered += coverage[k][m] == 0u ? 1u : 0u;
    }
    chk(pos_t.bad == 0, "qw4_mtp_write_pos == P_c + j (j = 0..K, 3 axes), by value and via device scalar (%zu bad)", pos_t.bad);
    chk(chain_t.bad == 0, "qw4_mtp_chain_prep: positions exact, draft_tok[0] = anchor, draft_tok[1..K] untouched (%zu bad)", chain_t.bad);
    chk(trunk_t.bad == 0, "st_dispatch_sample_greedy == CPU argmax (ties -> lowest id; neg / subnormal / huge; padding unread) (%zu bad)", trunk_t.bad);
    chk(verdict_t.bad == 0, "qw4_mtp_verdict_greedy == CPU [m, trunk[0..m], -1 x (K - m)] over %zu cases, both paths (%zu bad)", cases.size(), verdict_t.bad);
    chk(oob_t.bad == 0, "zero out-of-bounds writes: canary guards intact around mtp_pos / draft_tok / verdict / trunk (%zu bad)", oob_t.bad);
    chk(uncovered == 0 && enumerated == 36u, "every (K, m) pair with 0 <= m <= K was exercised (%zu uncovered)", uncovered);

    // Host-side validation (no launches).
    {
        Tally       t;
        const Guarded pos   = make_guarded(mtp_pos_ints(kMaxMtpK), true);
        const Guarded small = make_guarded(2, true);
        CudaStream&   cs    = *g_gpu->stream;
        if (dispatch_mtp_write_pos(cs, pos.view(), kMaxMtpK + 1u, 0u).ok()) t.fail("K=8 accepted");
        if (dispatch_mtp_write_pos(cs, pos.view(), 4u, static_cast<uint32_t>(INT32_MAX) - 3u).ok()) t.fail("P_c overflow accepted");
        if (dispatch_mtp_write_pos(cs, small.view(), 4u, 0u).ok()) t.fail("undersized mtp_pos accepted");
        if (dispatch_mtp_verdict_greedy(cs, small.view(), small.view(), small.view(), 4u).ok()) t.fail("undersized verdict accepted");
        if (!pos.guards_ok() || !small.guards_ok()) t.fail("validation path wrote memory");
        chk(t.bad == 0, "dispatchers reject K > 7, P_c + K overflow and undersized views without launching (%zu bad)", t.bad);
    }
}

// =================================================================================================================
// Property 2: commit-by-replay parity (R = K + 1 verify + commit a rows == a sequential R = 1 chain)
// =================================================================================================================
void prop_gdn_commit_parity(uint32_t k_draft, uint32_t hk, uint32_t hv, Tally& t_y, Tally& t_state, Tally& t_conv) {
    const uint32_t R     = k_draft + 1u;
    const uint32_t width = 2u * hk * QW4_GDN_DK + hv * QW4_GDN_DV;
    const uint32_t trb   = gdn_tape_row_bytes(hk, hv);
    const uint32_t moff  = gdn_tape_mixed_off(hk, hv);
    const uint64_t sb    = uint64_t(hv) * QW4_GDN_DK * QW4_GDN_DV * 4u;
    const uint64_t cb    = uint64_t(3) * width * 2u;
    const uint64_t ob    = uint64_t(hv) * QW4_GDN_DV * 2u;
    const uint64_t yb    = uint64_t(width) * 2u;

    const Buf mixed = buf_from(rbf16(size_t(R) * width, -1.0f, 1.0f));
    const Buf conv0 = buf_from(rbf16(size_t(3) * width, -1.0f, 1.0f));
    const Buf cw    = buf_from(rbf16(size_t(width) * 4u, -0.5f, 0.5f));
    const Buf beta  = buf_from(rf32(size_t(R) * hv, 0.05f, 0.95f));
    const Buf gg    = buf_from(rf32(size_t(R) * hv, -2.0f, -0.01f));
    const Buf s0    = buf_from(rf32(size_t(sb / 4u), -0.2f, 0.2f));

    // ---- batched verify pass (R rows, tape written) ----
    const Buf y_b    = make_buf(uint64_t(R) * yb);
    const Buf conv_f = make_buf(cb);
    const Buf s_f    = make_buf(sb);
    const Buf out_b  = make_buf(uint64_t(R) * ob);
    const Buf tape   = make_buf(uint64_t(R - 1u) * trb);
    if (!run_ok("batched gdn_conv + gdn_recurrent", [&](CudaStream& cs) {
            GdnConvArgs ca{};
            ca.mixed = mixed.view(); ca.state_in = conv0.view(); ca.w = cw.view(); ca.y = y_b.view();
            ca.state_out = conv_f.view(); ca.tape = tape.view(); ca.rows = R; ca.channels = width;
            ca.write_tape = true; ca.tape_row_bytes = trb; ca.tape_mixed_off = moff;
            PROP_TRY(K().gdn_conv(cs, ca));
            GdnRecurrentArgs ra{};
            ra.qkv = y_b.view(); ra.beta = beta.view(); ra.g = gg.view(); ra.state_in = s0.view();
            ra.state_out = s_f.view(); ra.out = out_b.view(); ra.tape = tape.view(); ra.rows = R; ra.hv = hv;
            ra.hk = hk; ra.write_out = true; ra.write_tape = true;
            return K().gdn_recurrent(cs, ra);
        })) {
        return;
    }

    // ---- sequential R = 1 chain with ping-pong state buffers; snapshot after every step ----
    const Buf y_s   = make_buf(uint64_t(R) * yb);
    const Buf out_s = make_buf(uint64_t(R) * ob);
    Buf       cbuf[2];
    Buf       sbuf[2];
    cbuf[0] = make_buf(cb);
    cbuf[1] = make_buf(cb);
    sbuf[0] = make_buf(sb);
    sbuf[1] = make_buf(sb);
    std::memcpy(cbuf[0].h(), conv0.h(), size_t(cb));
    std::memcpy(sbuf[0].h(), s0.h(), size_t(sb));
    std::vector<std::vector<uint8_t>> conv_snap, s_snap;
    for (uint32_t i = 0; i < R; ++i) {
        const Buf& c_in  = cbuf[i & 1u];
        const Buf& c_out = cbuf[(i & 1u) ^ 1u];
        const Buf& s_in  = sbuf[i & 1u];
        const Buf& s_out = sbuf[(i & 1u) ^ 1u];
        if (!run_ok("sequential gdn_conv + gdn_recurrent", [&](CudaStream& cs) {
                GdnConvArgs ca{};
                ca.mixed = mixed.at(uint64_t(i) * yb, yb); ca.state_in = c_in.view(); ca.w = cw.view();
                ca.y = y_s.at(uint64_t(i) * yb, yb); ca.state_out = c_out.view(); ca.rows = 1; ca.channels = width;
                PROP_TRY(K().gdn_conv(cs, ca));
                GdnRecurrentArgs ra{};
                ra.qkv = y_s.at(uint64_t(i) * yb, yb); ra.beta = beta.at(uint64_t(i) * hv * 4u, uint64_t(hv) * 4u);
                ra.g = gg.at(uint64_t(i) * hv * 4u, uint64_t(hv) * 4u); ra.state_in = s_in.view();
                ra.state_out = s_out.view(); ra.out = out_s.at(uint64_t(i) * ob, ob); ra.rows = 1; ra.hv = hv;
                ra.hk = hk; ra.write_out = true;
                return K().gdn_recurrent(cs, ra);
            })) {
            return;
        }
        conv_snap.push_back(image(c_out));
        s_snap.push_back(image(s_out));
    }

    // ---- every n_commit a = 1..R ----
    for (uint32_t a = 1; a <= R; ++a) {
        // per-row conv outputs and recurrent outputs of rows 0..a-1
        if (!same_bytes(y_b, y_s, uint64_t(a) * yb)) t_y.fail("K=%u hk=%u hv=%u a=%u: conv y rows differ", k_draft, hk, hv, a);
        if (!same_bytes(out_b, out_s, uint64_t(a) * ob)) t_y.fail("K=%u hk=%u hv=%u a=%u: gdn out rows differ", k_draft, hk, hv, a);
        const std::vector<uint8_t>& want_s = s_snap[a - 1u];
        const std::vector<uint8_t>& want_c = conv_snap[a - 1u];
        if (a == R) { // full accept: the verify pass's own state is the committed state (no replay)
            if (std::memcmp(s_f.h(), want_s.data(), size_t(sb)) != 0) t_state.fail("K=%u a=%u (full accept): GDN state differs", k_draft, a);
            if (std::memcmp(conv_f.h(), want_c.data(), size_t(cb)) != 0) t_conv.fail("K=%u a=%u (full accept): conv ring differs", k_draft, a);
            ++t_state.seen;
            continue;
        }
        const Buf s_rep = make_buf(sb);
        const Buf c_rep = make_buf(cb);
        std::memset(s_rep.h(), kSentinel, size_t(sb));
        std::memset(c_rep.h(), kSentinel, size_t(cb));
        if (!run_ok("gdn_replay + ring_commit", [&](CudaStream& cs) {
                GdnReplayArgs ra{};
                ra.tape = tape.at(0, uint64_t(a) * trb); ra.state_in = s0.view(); ra.state_out = s_rep.view();
                ra.accepted = a; ra.hv = hv; ra.hk = hk; ra.tape_row_bytes = trb;
                PROP_TRY(K().gdn_replay(cs, ra));
                RingCommitArgs rc{};
                rc.old_state = conv0.view(); rc.rows = tape.view(); rc.new_state = c_rep.view(); rc.lags = 3;
                rc.channels = width; rc.accepted = a; rc.src_row_bytes = trb; rc.src_off_bytes = moff;
                return K().ring_commit(cs, rc);
            })) {
            return;
        }
        if (std::memcmp(s_rep.h(), want_s.data(), size_t(sb)) != 0) t_state.fail("K=%u hk=%u hv=%u a=%u: gdn_replay state != %u sequential steps", k_draft, hk, hv, a, a);
        if (std::memcmp(c_rep.h(), want_c.data(), size_t(cb)) != 0) t_conv.fail("K=%u hk=%u hv=%u a=%u: ring_commit state != %u sequential steps", k_draft, hk, hv, a, a);
        ++t_state.seen;
    }
}

void prop_qsa_commit_parity(uint32_t k_draft, Tally& t_tail, Tally& t_pool) {
    const uint32_t R      = k_draft + 1u;
    static const uint32_t kStrides[] = {QW4_QSA_DIM, 256u, 640u};
    const uint32_t stride = kStrides[g_rng.below(3)];
    const uint32_t ks_arg = (stride == QW4_QSA_DIM && g_rng.below(2) != 0u) ? 0u : stride; // 0 => default stride
    const uint32_t pos0   = g_rng.below(3) == 0u ? 4u * g_rng.below(40) + 3u : g_rng.below(200);
    const uint32_t groups = (pos0 + R) / QW4_QSA_RATIO + 1u;
    const uint64_t row_b  = uint64_t(QW4_QSA_DIM) * 2u;

    const Buf kr    = buf_from(rbf16(size_t(R) * stride, -2.0f, 2.0f));
    const Buf tail0 = buf_from(rbf16(size_t(QW4_QSA_RATIO) * QW4_QSA_DIM, -2.0f, 2.0f));
    const Buf wn    = buf_from(rbf16(QW4_QSA_DIM, -0.5f, 0.5f));
    std::vector<float> invf(QW4_ROT_PAIRS);
    rope_inv_freq_fp32(kRopeTheta, invf.data());
    const Buf inv    = buf_from(invf);
    const Buf pool_b = make_buf(uint64_t(groups) * row_b);

    if (!run_ok("qsa_compress (R rows)", [&](CudaStream& cs) {
            QsaCompressArgs ca{};
            ca.k_rows = kr.view(); ca.tail = tail0.view(); ca.w_norm = wn.view(); ca.inv_freq = inv.view();
            ca.pool = pool_b.view(); ca.pos0 = pos0; ca.rows = R; ca.k_stride = ks_arg;
            return K().qsa_compress(cs, ca);
        })) {
        return;
    }
    for (uint32_t a = 1; a <= R; ++a) {
        const Buf tail_b = buf_from(std::vector<uint8_t>(tail0.h(), tail0.h() + tail0.bytes()));
        const Buf tail_s = buf_from(std::vector<uint8_t>(tail0.h(), tail0.h() + tail0.bytes()));
        const Buf pool_s = make_buf(uint64_t(groups) * row_b);
        if (!run_ok("qsa_tail_commit (a rows) / sequential chain", [&](CudaStream& cs) {
                QsaTailCommitArgs tc{};
                tc.k_rows = kr.view(); tc.tail = tail_b.view(); tc.pos0 = pos0; tc.accepted = a; tc.k_stride = ks_arg;
                PROP_TRY(K().qsa_tail_commit(cs, tc));
                for (uint32_t i = 0; i < a; ++i) {
                    QsaCompressArgs ca{};
                    ca.k_rows = kr.at(uint64_t(i) * stride * 2u, row_b); ca.tail = tail_s.view(); ca.w_norm = wn.view();
                    ca.inv_freq = inv.view(); ca.pool = pool_s.view(); ca.pos0 = pos0 + i; ca.rows = 1;
                    ca.k_stride = ks_arg;
                    PROP_TRY(K().qsa_compress(cs, ca));
                    QsaTailCommitArgs ts{};
                    ts.k_rows = kr.at(uint64_t(i) * stride * 2u, row_b); ts.tail = tail_s.view(); ts.pos0 = pos0 + i;
                    ts.accepted = 1; ts.k_stride = ks_arg;
                    PROP_TRY(K().qsa_tail_commit(cs, ts));
                }
                return Status::Ok();
            })) {
            return;
        }
        if (!same_bytes(tail_b, tail_s, tail0.bytes())) t_tail.fail("K=%u pos0=%u stride=%u a=%u: tail != sequential", k_draft, pos0, stride, a);
        const uint64_t committed_groups = (pos0 + a) / QW4_QSA_RATIO;
        if (!same_bytes(pool_b, pool_s, committed_groups * row_b)) t_pool.fail("K=%u pos0=%u stride=%u a=%u: pool groups < %" PRIu64 " != sequential", k_draft, pos0, stride, a, committed_groups);
        ++t_tail.seen;
    }
}

void prop_commit_parity() {
    section("Property 2: commit-by-replay parity, R = K + 1 verify + commit a (1..K+1) == a sequential R = 1 steps");
    static const uint32_t kShapes[3][2] = {{1u, 1u}, {1u, 2u}, {2u, 4u}};
    Tally                 t_y, t_state, t_conv, t_tail, t_pool;
    for (uint32_t round = 0; round < 3; ++round) {
        for (uint32_t k = 1; k <= kMaxMtpK; ++k) {
            const uint32_t si = g_rng.below(3);
            prop_gdn_commit_parity(k, kShapes[si][0], kShapes[si][1], t_y, t_state, t_conv);
            prop_qsa_commit_parity(k, t_tail, t_pool);
        }
    }
    chk(t_y.bad == 0, "per-row gdn_conv y / gdn_recurrent out rows 0..a-1 of the R-row pass == sequential (%zu bad)", t_y.bad);
    chk(t_state.bad == 0 && t_state.seen > 0, "GDN state: replay(a < R) / verify state_out (a == R) == a sequential steps, 0-bit diff, %zu commits (%zu bad)", t_state.seen, t_state.bad);
    chk(t_conv.bad == 0, "conv ring: ring_commit(a < R) / verify state_out (a == R) == sequential, 0-bit diff (%zu bad)", t_conv.bad);
    chk(t_tail.bad == 0 && t_tail.seen > 0, "QSA tail: qsa_tail_commit(a) == sequential qsa_tail_commit(1) chain, %zu commits (%zu bad)", t_tail.seen, t_tail.bad);
    chk(t_pool.bad == 0, "QSA pool: committed groups of qsa_compress(R) == sequential qsa_compress(1) chain (%zu bad)", t_pool.bad);
}

// =================================================================================================================
// Property 4 (v0.7 C): deferring the trailing j = K MTP KV-completion row to the full-accept branch is exact.
//
// Mirrors spec_step at the level of the buffers the deferral reorders. The MTP draft row j (QSA side of encode_attn in
// Mode::MtpDraft) runs qsa_compress(1 row at P_c + j, tail = mtp_tail_work, MTP pool), keeps its raw indexer-k row in
// mtp_krows[j], then qsa_tail_commit(1) into mtp_tail_work, and overwrites the pre-mixer stream sc.X. The trunk verify pass
// writes ONLY trunk planes plus sc.X. commit_verify then does qsa_tail_commit(mtp_krows, committed MTP tail,
// accepted = a) and copies sc.X row a - 1 into st->spec_xprev.
//   eager    (v0.2 .. v0.6): rows 0..K, verify, commit(a)                         for every a = 1..K + 1
//   deferred (v0.7)        : rows 0..K - 1, verify, [a == K + 1: Xprev copy, row K], commit(a, xprev_saved)
// Required: committed MTP tail (the ONLY MTP QSA state the next step reads, via its tail_work copy), the committed
// MTP pool groups (< (P_c + a) / 4), mtp_krows[0 .. a - 1] and spec_xprev are bit-identical. The Xprev check also pins the
// hazard: without the early copy the deferred row's sc.X writes would corrupt spec_xprev.
// =================================================================================================================
void prop_deferred_tail_once(uint32_t k_draft, Tally& t_tail, Tally& t_pool, Tally& t_krow, Tally& t_xprev) {
    const uint32_t R      = k_draft + 1u;
    const uint32_t pos0   = g_rng.below(3) == 0u ? 4u * g_rng.below(40) + g_rng.below(4) : g_rng.below(300);
    const uint32_t groups = (pos0 + R) / QW4_QSA_RATIO + 1u;
    const uint64_t row_b  = uint64_t(QW4_QSA_DIM) * 2u;
    constexpr uint32_t kXw = 64; // stand-in pre-mixer stream width (BF16 elements per row)
    const uint64_t x_row_b = uint64_t(kXw) * 2u;

    const Buf kr     = buf_from(rbf16(size_t(R) * QW4_QSA_DIM, -2.0f, 2.0f));            // MTP raw k row of chain step j
    const Buf tail_c = buf_from(rbf16(size_t(QW4_QSA_RATIO) * QW4_QSA_DIM, -2.0f, 2.0f)); // committed MTP tail
    const Buf wn     = buf_from(rbf16(QW4_QSA_DIM, -0.5f, 0.5f));
    std::vector<float> invf(QW4_ROT_PAIRS);
    rope_inv_freq_fp32(kRopeTheta, invf.data());
    const Buf inv  = buf_from(invf);
    const Buf tr_k = buf_from(rbf16(size_t(R) * QW4_QSA_DIM, -2.0f, 2.0f)); // trunk verify stand-in inputs
    const Buf xv   = buf_from(rbf16(size_t(R) * kXw, -4.0f, 4.0f));         // verify's pre-mixer rows

    struct Side {
        Buf tail_work, pool, krows, tail, X, xprev, tr_tail, tr_pool;
    };
    auto make_side = [&]() {
        Side s;
        s.tail_work = buf_from(image(tail_c));
        s.pool      = make_buf(uint64_t(groups) * row_b);
        s.krows     = make_buf(uint64_t(R) * row_b);
        s.tail      = buf_from(image(tail_c));
        s.X         = make_buf(uint64_t(R) * x_row_b);
        s.xprev     = make_buf(x_row_b);
        s.tr_tail   = buf_from(image(tail_c));
        s.tr_pool   = make_buf(uint64_t(groups) * row_b);
        return s;
    };
    // MTP draft row j (QSA side) + its sc.X clobber.
    auto mtp_row = [&](CudaStream& cs, const Side& s, uint32_t j) -> Status {
        const BufferView kj = kr.at(uint64_t(j) * row_b, row_b);
        QsaCompressArgs  ca{};
        ca.k_rows = kj; ca.tail = s.tail_work.view(); ca.w_norm = wn.view(); ca.inv_freq = inv.view();
        ca.pool = s.pool.view(); ca.pos0 = pos0 + j; ca.rows = 1; ca.k_stride = 0;
        PROP_TRY(K().qsa_compress(cs, ca));
        PROP_TRY(cs.copy_d2d_async(s.krows.at(uint64_t(j) * row_b, row_b), kj, row_b));
        QsaTailCommitArgs tc{};
        tc.k_rows = kj; tc.tail = s.tail_work.view(); tc.pos0 = pos0 + j; tc.accepted = 1; tc.k_stride = 0;
        PROP_TRY(K().qsa_tail_commit(cs, tc));
        return cs.memset_async(s.X.view(), static_cast<int>(0x5A + j), s.X.bytes());
    };
    // Trunk verify stand-in: trunk QSA planes only + writes sc.X rows 0..R-1.
    auto verify = [&](CudaStream& cs, const Side& s) -> Status {
        QsaCompressArgs ca{};
        ca.k_rows = tr_k.view(); ca.tail = s.tr_tail.view(); ca.w_norm = wn.view(); ca.inv_freq = inv.view();
        ca.pool = s.tr_pool.view(); ca.pos0 = pos0; ca.rows = R; ca.k_stride = 0;
        PROP_TRY(K().qsa_compress(cs, ca));
        return cs.copy_d2d_async(s.X.view(), xv.view(), uint64_t(R) * x_row_b);
    };
    auto commit = [&](CudaStream& cs, const Side& s, uint32_t a, bool xprev_saved) -> Status {
        QsaTailCommitArgs tc{};
        tc.k_rows = s.krows.view(); tc.tail = s.tail.view(); tc.pos0 = pos0; tc.accepted = a; tc.k_stride = QW4_QSA_DIM;
        PROP_TRY(K().qsa_tail_commit(cs, tc));
        if (!xprev_saved) {
            PROP_TRY(cs.copy_d2d_async(s.xprev.view(), s.X.at(uint64_t(a - 1u) * x_row_b, x_row_b), x_row_b));
        }
        return Status::Ok();
    };

    for (uint32_t a = 1; a <= R; ++a) {
        const Side e = make_side();
        const Side d = make_side();
        if (!run_ok("deferred tail: eager chain (rows 0..K) + verify + commit", [&](CudaStream& cs) {
                for (uint32_t j = 0; j <= k_draft; ++j) PROP_TRY(mtp_row(cs, e, j));
                PROP_TRY(verify(cs, e));
                return commit(cs, e, a, false);
            })) {
            return;
        }
        // Deferred: the chain and the verify are separate frames (separate syncs), exactly like spec_step.
        if (!run_ok("deferred tail: chain rows 0..K-1", [&](CudaStream& cs) {
                for (uint32_t j = 0; j < k_draft; ++j) PROP_TRY(mtp_row(cs, d, j));
                return Status::Ok();
            })) {
            return;
        }
        if (!run_ok("deferred tail: verify", [&](CudaStream& cs) { return verify(cs, d); })) {
            return;
        }
        const bool full = a == R;
        if (!run_ok("deferred tail: [Xprev + row K] + commit", [&](CudaStream& cs) {
                if (full) {
                    PROP_TRY(cs.copy_d2d_async(d.xprev.view(), d.X.at(uint64_t(k_draft) * x_row_b, x_row_b), x_row_b));
                    PROP_TRY(mtp_row(cs, d, k_draft));
                }
                return commit(cs, d, a, full);
            })) {
            return;
        }
        if (!same_bytes(e.tail, d.tail, e.tail.bytes())) {
            t_tail.fail("K=%u pos0=%u a=%u: committed MTP tail differs (deferred row K)", k_draft, pos0, a);
        }
        const uint64_t committed_groups = (pos0 + a) / QW4_QSA_RATIO;
        if (!same_bytes(e.pool, d.pool, committed_groups * row_b)) {
            t_pool.fail("K=%u pos0=%u a=%u: committed MTP pool groups < %" PRIu64 " differ", k_draft, pos0, a, committed_groups);
        }
        if (!same_bytes(e.krows, d.krows, uint64_t(a) * row_b)) {
            t_krow.fail("K=%u pos0=%u a=%u: mtp_krows[0..a-1] differ", k_draft, pos0, a);
        }
        if (!same_bytes(e.xprev, d.xprev, x_row_b) || std::memcmp(d.xprev.h(), xv.h() + uint64_t(a - 1u) * x_row_b, x_row_b) != 0) {
            t_xprev.fail("K=%u pos0=%u a=%u: spec_xprev != verify row a-1", k_draft, pos0, a);
        }
        ++t_tail.seen;
    }
}

void prop_deferred_tail() {
    section("Property 4 (v0.7 C): trailing j = K MTP row deferred to full accept == eager K + 1 row chain");
    Tally t_tail, t_pool, t_krow, t_xprev;
    for (uint32_t round = 0; round < 3; ++round) {
        for (uint32_t k = 1; k <= kMaxMtpK; ++k) {
            prop_deferred_tail_once(k, t_tail, t_pool, t_krow, t_xprev);
        }
    }
    chk(t_tail.bad == 0 && t_tail.seen > 0, "committed MTP QSA tail: deferred == eager for every a = 1..K+1, %zu commits (%zu bad)", t_tail.seen, t_tail.bad);
    chk(t_pool.bad == 0, "committed MTP landmark pool groups: deferred == eager (%zu bad)", t_pool.bad);
    chk(t_krow.bad == 0, "mtp_krows[0..a-1] consumed by commit_verify: deferred == eager (%zu bad)", t_krow.bad);
    chk(t_xprev.bad == 0, "spec_xprev == verify pre-mixer row a-1 (Xprev saved before the deferred row) (%zu bad)", t_xprev.bad);
}

// =================================================================================================================
// 5. (v0.8) engine-level: `--spec mtp` concurrency >= 2 auto-batch routing keeps T = 0 token parity
// =================================================================================================================
struct Collector {
    std::mutex              m;
    std::condition_variable cv;
    std::vector<int32_t>    toks;
    stator::FinishReason    fr = stator::FinishReason::None;
    stator::RequestMetrics  metrics{};
    bool                    done = false;

    stator::TokenCallback cb() {
        return [this](const stator::TokenStreamEvent& ev) {
            std::lock_guard<std::mutex> lk(m);
            toks.insert(toks.end(), ev.token_ids.begin(), ev.token_ids.end());
            if (ev.finish_reason != stator::FinishReason::None) {
                fr      = ev.finish_reason;
                metrics = ev.metrics;
                done    = true;
            }
            cv.notify_all();
        };
    }
    bool wait_done(int seconds) {
        std::unique_lock<std::mutex> lk(m);
        return cv.wait_for(lk, std::chrono::seconds(seconds), [&] { return done; });
    }
    // True once >= n tokens were streamed (false on timeout or if the request finished first).
    bool wait_tokens(size_t n, int seconds) {
        std::unique_lock<std::mutex> lk(m);
        cv.wait_for(lk, std::chrono::seconds(seconds), [&] { return toks.size() >= n || done; });
        return toks.size() >= n;
    }
};

// RAII process-env override (nullptr value == unset). Only construct / destroy while NO request is in flight: the engine's
// worker thread getenv()s concurrently while it steps, so the brief sleep lets an idle worker settle first.
struct EnvGuard {
    EnvGuard(const char* name, const char* value) : name_(name) {
        if (const char* old = std::getenv(name)) {
            had_ = true;
            old_ = old;
        }
        apply(value);
    }
    ~EnvGuard() { apply(had_ ? old_.c_str() : nullptr); }
    EnvGuard(const EnvGuard&)            = delete;
    EnvGuard& operator=(const EnvGuard&) = delete;

private:
    void apply(const char* v) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        if (v != nullptr) {
            ::setenv(name_.c_str(), v, 1);
        } else {
            ::unsetenv(name_.c_str());
        }
    }
    std::string name_;
    bool        had_ = false;
    std::string old_;
};

struct Wave {
    std::vector<std::vector<int32_t>> toks;
    std::vector<uint32_t>             proposed;
    bool                              finished = true; // every request completed before the timeout
    bool                              length   = true; // every request finished with FinishReason::Length
    uint64_t                          proposed_total = 0;
};

uint64_t g_req_id = 1000;

// Submits `prompts[i]` (greedy, ignore_eos, max_tokens[i]); `stagger`: request 0 first, the rest only after it has streamed
// 6 tokens (so request 0 is mid-flight in serial spec_step when the concurrency rises).
Wave run_wave(stator::Engine& e, const std::vector<std::vector<int32_t>>& prompts, const std::vector<uint32_t>& max_toks,
              bool stagger) {
    Wave w;
    const size_t n = prompts.size();
    std::vector<std::unique_ptr<Collector>> cols;
    for (size_t i = 0; i < n; ++i) {
        cols.push_back(std::make_unique<Collector>());
    }
    auto submit = [&](size_t i) {
        stator::GenerationRequest req;
        req.request_id             = ++g_req_id;
        req.prompt_tokens          = prompts[i];
        req.sampling.temperature   = 0.0f;
        req.sampling.max_tokens    = max_toks[i];
        req.sampling.ignore_eos    = true;
        const Status st            = e.submit(std::move(req), cols[i]->cb());
        if (!st.ok()) {
            std::printf("    ! submit %zu failed: %s\n", i, st.message.c_str());
            w.finished = false;
        }
    };
    if (stagger && n > 1) {
        submit(0);
        (void)cols[0]->wait_tokens(6, 60);
        for (size_t i = 1; i < n; ++i) {
            submit(i);
        }
    } else {
        for (size_t i = 0; i < n; ++i) {
            submit(i);
        }
    }
    for (size_t i = 0; i < n; ++i) {
        const bool ok = cols[i]->wait_done(180);
        w.finished    = w.finished && ok;
        std::lock_guard<std::mutex> lk(cols[i]->m);
        w.length = w.length && cols[i]->fr == stator::FinishReason::Length;
        w.toks.push_back(cols[i]->toks);
        w.proposed.push_back(cols[i]->metrics.spec_proposed);
        w.proposed_total += cols[i]->metrics.spec_proposed;
    }
    return w;
}

bool prefix_equal(const std::vector<int32_t>& got, const std::vector<int32_t>& ref, uint32_t n) {
    return got.size() == n && ref.size() >= n && std::equal(got.begin(), got.end(), ref.begin());
}

bool all_match(const Wave& w, const std::vector<std::vector<int32_t>>& ref, const std::vector<uint32_t>& max_toks) {
    if (!w.finished || !w.length || w.toks.size() != max_toks.size()) {
        return false;
    }
    for (size_t i = 0; i < w.toks.size(); ++i) {
        if (!prefix_equal(w.toks[i], ref[i], max_toks[i])) {
            return false;
        }
    }
    return true;
}

bool g_gpu_flag = false; // `--gpu`: also allow the (large) $STATOR_QWEN4_BUNDLE

// Fixture search order: $STATOR_QWEN4_FIXTURE_DIR/tiny.stator, then ./qwen4_forward_fixture/tiny.stator (the default scratch
// of tests/qwen4/test_qwen4_forward, which shares this test's ctest working directory and reuses the fixture), then -- only
// with `--gpu`, so a routine ctest never loads a 35B bundle -- $STATOR_QWEN4_BUNDLE.
bool find_qwen4_bundle(std::string* out) {
    namespace fs = std::filesystem;
    std::error_code ec;
    std::vector<fs::path> cands;
    if (const char* dir = std::getenv("STATOR_QWEN4_FIXTURE_DIR")) {
        cands.push_back(fs::path(dir) / "tiny.stator");
    }
    cands.push_back(fs::current_path(ec) / "qwen4_forward_fixture" / "tiny.stator");
    if (g_gpu_flag) {
        if (const char* b = std::getenv("STATOR_QWEN4_BUNDLE")) {
            cands.push_back(fs::path(b));
        }
    }
    for (const fs::path& p : cands) {
        if (fs::exists(p, ec)) {
            *out = p.string();
            return true;
        }
    }
    return false;
}

Status open_engine(const std::string& bundle, stator::SpecMode spec, std::unique_ptr<Qwen4Engine>* out) {
    stator::EngineConfig c;
    c.model_path          = bundle;
    c.family              = stator::ModelFamily::Qwen4;
    c.max_model_len       = 1024;
    c.max_num_seqs        = 4;
    c.prefill_chunk       = 64;
    c.ram_cache_max_bytes = 256ULL << 20;
    c.enable_prefix_cache = false;
    c.spec.mode           = spec;
    c.spec.max_draft_k    = 4;
    stator::BundleInfo info;
    Status st = stator::peek_bundle_info(c.model_path, &info);
    if (!st.ok()) {
        return st;
    }
    st = Qwen4Engine::create(c, info, out);
    if (!st.ok()) {
        return st;
    }
    return (*out)->start();
}

void prop_mtp_auto_batch_engine() {
    section("5. engine: MTP auto-batch (c >= 2) -- T = 0 spec off == spec mtp (c = 1, c = 4, staggered, rollback)");
    std::string bundle;
    if (!find_qwen4_bundle(&bundle)) {
        std::printf("  SKIP: no Qwen4 bundle ($STATOR_QWEN4_FIXTURE_DIR/tiny.stator or $STATOR_QWEN4_BUNDLE)\n");
        return;
    }
    constexpr uint32_t kShort = 24;
    constexpr uint32_t kLong  = 96;
    const std::vector<uint32_t> max_toks = {kLong, kShort, kShort, kShort};
    const std::vector<uint32_t> plens    = {5u, 17u, 48u, 70u};
    std::vector<std::vector<int32_t>> prompts;
    std::vector<std::vector<int32_t>> ref(plens.size());

    // ---- spec OFF reference (one engine alive at a time: OOM rules) --------------------------------------------------
    {
        std::unique_ptr<Qwen4Engine> off;
        const Status st = open_engine(bundle, stator::SpecMode::Off, &off);
        if (!st.ok() || !off) {
            chk(false, "spec-off engine create/start: %s", st.message.c_str());
            return;
        }
        const uint32_t vocab = off->config().vocab;
        const int32_t  eos   = off->config().eos_id;
        for (uint32_t len : plens) {
            std::vector<int32_t> p(len);
            for (int32_t& t : p) {
                do {
                    t = static_cast<int32_t>(1u + g_rng.below(vocab - 2u));
                } while (t == eos);
            }
            prompts.push_back(std::move(p));
        }
        bool ref_ok = true;
        for (size_t i = 0; i < prompts.size(); ++i) {
            const Wave w = run_wave(*off, {prompts[i]}, {kLong}, false);
            ref_ok       = ref_ok && w.finished && w.length && w.toks[0].size() == kLong;
            ref[i]       = w.toks[0];
        }
        chk(ref_ok, "spec-off c=1 references: %zu prompts x %u greedy tokens, all finished Length", prompts.size(), kLong);
        const Wave w4 = run_wave(*off, prompts, max_toks, false);
        chk(all_match(w4, ref, max_toks), "spec-off c=4 (batched decode) == its own c=1 references, token for token");
        off->stop();
    }

    // ---- spec MTP ------------------------------------------------------------------------------------------------------
    std::unique_ptr<Qwen4Engine> on;
    {
        const Status st = open_engine(bundle, stator::SpecMode::Mtp, &on);
        if (!st.ok() || !on) {
            std::printf("  SKIP: spec-mtp engine unavailable on this bundle (%s)\n", st.message.c_str());
            return;
        }
    }
    uint64_t proposed_default  = 0;
    uint64_t proposed_rollback = 0;
    {
        bool     ok1       = true;
        bool     proposing = true;
        for (size_t i = 0; i < prompts.size(); ++i) {
            const Wave w = run_wave(*on, {prompts[i]}, {kShort}, false);
            ok1          = ok1 && all_match(w, {ref[i]}, {kShort});
            proposing    = proposing && w.proposed[0] > 0;
        }
        chk(ok1, "spec-mtp c=1: T=0 tokens == spec off for every prompt");
        chk(proposing, "spec-mtp c=1 still speculates (serial spec_step, spec_proposed > 0)");
    }
    {
        EnvGuard      unset("STATOR_NO_V08_MTP_AUTO_BATCH", nullptr); // default: auto-batch ON
        const Wave    tg = run_wave(*on, prompts, max_toks, false);
        const Wave    st = run_wave(*on, prompts, max_toks, true);
        chk(all_match(tg, ref, max_toks), "auto-batch default, c=4 together: T=0 tokens == spec off");
        chk(all_match(st, ref, max_toks),
            "auto-batch default, c=4 staggered (request 0: spec_step -> sticky demotion -> batched/plain decode): T=0 tokens == spec off");
        proposed_default = tg.proposed_total + st.proposed_total;
        // Demotion is per request, never engine-global: a fresh c=1 request after the c=4 waves speculates again.
        const Wave one = run_wave(*on, {prompts[0]}, {kShort}, false);
        chk(all_match(one, {ref[0]}, {kShort}) && one.proposed[0] > 0,
            "auto-batch default: c=1 after c=4 waves still speculates and matches spec off (demotion is per request)");
    }
    {
        EnvGuard      rollback("STATOR_NO_V08_MTP_AUTO_BATCH", "1"); // rollback: serial spec_step at any concurrency
        const Wave    tg = run_wave(*on, prompts, max_toks, false);
        const Wave    st = run_wave(*on, prompts, max_toks, true);
        chk(all_match(tg, ref, max_toks), "STATOR_NO_V08_MTP_AUTO_BATCH=1, c=4 together: T=0 tokens == spec off");
        chk(all_match(st, ref, max_toks), "STATOR_NO_V08_MTP_AUTO_BATCH=1, c=4 staggered: T=0 tokens == spec off");
        bool every_spec = true;
        for (uint32_t pr : tg.proposed) {
            every_spec = every_spec && pr > 0;
        }
        chk(every_spec, "rollback keeps every concurrent request on spec_step (spec_proposed > 0 for all 4)");
        proposed_rollback = tg.proposed_total + st.proposed_total;
    }
    {
        bool ok_cg_on = true;
        bool ok_cg_off = true;
        bool ok_pair_off = true;
        {
            EnvGuard unset_cg("STATOR_NO_V09_COMMIT_GRAPH", nullptr);
            EnvGuard unset_sp("STATOR_NO_V09_SMALLN_PAIR", nullptr);
            for (size_t i = 0; i < prompts.size(); ++i) {
                const Wave w = run_wave(*on, {prompts[i]}, {kShort}, false);
                ok_cg_on     = ok_cg_on && all_match(w, {ref[i]}, {kShort}) && w.proposed[0] > 0;
            }
        }
        {
            EnvGuard set_cg("STATOR_NO_V09_COMMIT_GRAPH", "1");
            for (size_t i = 0; i < prompts.size(); ++i) {
                const Wave w = run_wave(*on, {prompts[i]}, {kShort}, false);
                ok_cg_off    = ok_cg_off && all_match(w, {ref[i]}, {kShort}) && w.proposed[0] > 0;
            }
        }
        {
            EnvGuard set_sp("STATOR_NO_V09_SMALLN_PAIR", "1");
            for (size_t i = 0; i < prompts.size(); ++i) {
                const Wave w = run_wave(*on, {prompts[i]}, {kShort}, false);
                ok_pair_off  = ok_pair_off && all_match(w, {ref[i]}, {kShort}) && w.proposed[0] > 0;
            }
        }
        chk(ok_cg_on && ok_cg_off, "v0.9 c=1 commit_graph ON vs STATOR_NO_V09_COMMIT_GRAPH=1: T=0 tokens == spec off");
        chk(ok_pair_off, "v0.9 c=1 STATOR_NO_V09_SMALLN_PAIR=1: T=0 tokens == spec off");
        // Alternating c=1 MTP (slot 0, with draft rejections) <-> c=2/c=4 batch decode regression for GraphKey::step_kind
        // isolation (Blocker 1: kCommitVerifyStepKind = 4 vs kBatchDecodeStepKind = 3).
        bool ok_alt = true;
        {
            EnvGuard unset_cg("STATOR_NO_V09_COMMIT_GRAPH", nullptr);
            EnvGuard unset_ab("STATOR_NO_V08_MTP_AUTO_BATCH", nullptr);
            const Wave w1a = run_wave(*on, {prompts[0]}, {kShort}, false);
            const Wave w2  = run_wave(*on, {prompts[0], prompts[1]}, {kShort, kShort}, false);
            const Wave w1b = run_wave(*on, {prompts[0]}, {kShort}, false);
            const Wave w4  = run_wave(*on, prompts, max_toks, false);
            ok_alt = all_match(w1a, {ref[0]}, {kShort}) && w1a.proposed[0] > 0 &&
                     all_match(w2, {ref[0], ref[1]}, {kShort, kShort}) &&
                     all_match(w1b, {ref[0]}, {kShort}) && w1b.proposed[0] > 0 &&
                     all_match(w4, ref, max_toks);
        }
        chk(ok_alt, "v0.9 alternating c=1 MTP <-> c=2/c=4 batch decode: T=0 tokens == spec off (no step_kind collision)");
    }
    if (Qwen4BatchDecodeRunner::batch_decode_enabled()) {
        chk(proposed_default < proposed_rollback,
            "auto-batch routes concurrent greedy requests off spec_step (proposed drafts %" PRIu64 " < rollback %" PRIu64 ")",
            proposed_default, proposed_rollback);
    } else {
        std::printf("  note: STATOR_NO_V03_BATCH_DECODE is set -> batched routing not exercised\n");
    }
    on->stop();
}

// =================================================================================================================
// 9. (v0.18, pure CPU) per-request AdaptiveK3Tracker, K-cycle test hook, suffix cascade policy, chain ctrl derivation
// =================================================================================================================
void prop_v18_k3_tracker() {
    section("9a. v0.18 AdaptiveK3Tracker: bounds, start K, min-obs gate, determinism, reset, per-request isolation");
    Tally t;
    for (uint32_t trial = 0; trial < 300; ++trial) {
        const uint32_t ceil_in = g_rng.below(6); // 0 (disabled) .. 5 (clamps to 3)
        const uint32_t eff     = ceil_in == 0u ? 0u : std::min(ceil_in, AdaptiveK3Tracker::kMaxK3);
        AdaptiveK3Tracker a(ceil_in);
        AdaptiveK3Tracker b(ceil_in);
        const uint32_t k0 = eff == 0u ? 0u : std::min(AdaptiveK3Tracker::kBaseK, eff);
        if (a.ceiling() != eff || a.current_k() != k0 || a.p_ema_q16() != AdaptiveK3Tracker::kInitQ16) {
            t.fail("trial %u: init ceiling=%u k=%u (want %u, %u)", trial, a.ceiling(), a.current_k(), eff, k0);
        }
        const AdaptiveK3Tracker fresh = a;
        const uint32_t bias = g_rng.below(101);
        for (uint32_t s = 0; s < 120; ++s) {
            const uint32_t ran = 1u + g_rng.below(4u);
            uint32_t acc = 0;
            while (acc < ran && g_rng.below(100) < bias) ++acc;
            const uint32_t n_before = a.n_obs();
            const uint32_t k_before = a.current_k();
            a.observe(acc, ran);
            b.observe(acc, ran);
            if (eff != 0u && (a.current_k() < 1u || a.current_k() > eff)) t.fail("trial %u: K %u out of [1, %u]", trial, a.current_k(), eff);
            if (a.p_ema_q16() < 0 || a.p_ema_q16() > AdaptiveK3Tracker::kOne) t.fail("trial %u: p out of range", trial);
            if (k_before == 2u && a.current_k() == 3u && n_before + acc + 1u < AdaptiveK3Tracker::kMinObs) {
                t.fail("trial %u: promoted to K = 3 before kMinObs observations", trial);
            }
        }
        if (!(a == b)) t.fail("trial %u: identical histories diverged (non-deterministic)", trial);
        a.reset();
        a.configure(ceil_in);
        if (!(a == fresh)) t.fail("trial %u: reset()/configure() does not restore the exact initial state", trial);
    }
    // Per-request isolation (the v0.17 engine-global tracker bug): a request that starts while another request has
    // been promoted to K = 3 must start at K = 2 itself.
    AdaptiveK3Tracker hot(3u);
    for (uint32_t s = 0; s < 64; ++s) hot.observe(3u, 3u);
    AdaptiveK3Tracker newcomer(3u);
    chk(hot.current_k() == 3u, "sustained 100%% acceptance promotes a request to K = 3 (k=%u)", hot.current_k());
    chk(newcomer.current_k() == 2u && newcomer.n_obs() == 0u,
        "a newly admitted request starts at K = 2 regardless of a concurrently promoted request (k=%u)", newcomer.current_k());
    AdaptiveK3Tracker cold(3u);
    for (uint32_t s = 0; s < 200; ++s) cold.observe(0u, 2u);
    chk(cold.current_k() == 1u, "sustained 0%% acceptance demotes to K = 1 (k=%u)", cold.current_k());
    chk(t.bad == 0, "300 random trackers: bounds / gate / determinism / reset (%zu failures)", t.bad);

    // Optimizer integration: k3_ceiling + select_k_k3 honour STATOR_QWEN4_MTP_K pins and the v0.2 rollback.
    const Qwen4MtpOptimizer adapt = make_opt(4u, true, MtpEnvK::Kind::Unset, 0u);
    const Qwen4MtpOptimizer pinned = make_opt(4u, true, MtpEnvK::Kind::Fixed, 4u);
    const Qwen4MtpOptimizer legacy = make_opt(4u, false, MtpEnvK::Kind::Unset, 0u);
    AdaptiveK3Tracker k3(adapt.k3_ceiling());
    for (uint32_t s = 0; s < 64; ++s) k3.observe(3u, 3u);
    bool cap_ok = true;
    for (uint32_t cap = 0; cap <= kMaxMtpK; ++cap) {
        cap_ok = cap_ok && adapt.select_k_k3(cap, k3) == std::min(3u, cap);
        cap_ok = cap_ok && pinned.select_k_k3(cap, k3) == pinned.select_k(cap);
        cap_ok = cap_ok && legacy.select_k_k3(cap, k3) == legacy.select_k(cap);
    }
    chk(adapt.k3_ceiling() == 3u && pinned.k3_ceiling() == 0u && legacy.k3_ceiling() == 0u && cap_ok,
        "select_k_k3: adaptive -> min(K3, cap); STATOR_QWEN4_MTP_K pin / STATOR_NO_V02_MTP -> select_k (ceil %u/%u/%u)",
        adapt.k3_ceiling(), pinned.k3_ceiling(), legacy.k3_ceiling());
}

void prop_v18_policy() {
    section("9b. v0.18 K-cycle hook parser, suffix cascade policy, MTP catch-up plan, chain ctrl sparse derivation");
    {
        const MtpKCycle c = parse_mtp_k_cycle("1234");
        bool ok = c.len == 4u && c.at(0) == 1u && c.at(1) == 2u && c.at(2) == 3u && c.at(3) == 4u && c.at(4) == 1u;
        ok = ok && parse_mtp_k_cycle(nullptr).len == 0u && parse_mtp_k_cycle("").len == 0u;
        ok = ok && parse_mtp_k_cycle("120").len == 0u && parse_mtp_k_cycle("18").len == 0u &&
             parse_mtp_k_cycle("2x").len == 0u && parse_mtp_k_cycle("12345671234567123").len == 0u;
        ok = ok && parse_mtp_k_cycle("7").len == 1u && parse_mtp_k_cycle("7").at(99) == 7u;
        chk(ok, "parse_mtp_k_cycle: digits 1..7 cycle; null / empty / 0 / 8 / non-digit / > 16 digits => inactive");
    }
    {
        bool ok = true;
        for (uint32_t cap = 0; cap <= 12u; ++cap) {
            ok = ok && suffix_request_cap(cap) == std::min(cap, kMaxSpecDraft);
            for (uint32_t prop = 0; prop <= 12u; ++prop) {
                const uint32_t k = suffix_draft_k(prop, cap);
                const bool want_use = prop >= kSuffixMinDraft && prop <= std::min(cap, kMaxSpecDraft);
                ok = ok && k == (want_use ? prop : 0u) && k + 1u <= kRowsPerStepMax;
            }
        }
        chk(ok, "suffix_draft_k: uses >= %u proposed tokens only, never past min(cap, kMaxSpecDraft) (R <= %u)",
            kSuffixMinDraft, kRowsPerStepMax);
    }
    {
        bool ok = true;
        for (uint32_t rows = 1; rows <= kRowsPerStepMax; ++rows) {
            const uint32_t p_c = g_rng.below(1u << 20);
            const MtpCatchupPlan pl = mtp_catchup_plan(p_c, rows);
            ok = ok && pl.rows == rows && pl.pos0 == p_c && pl.xprev_rows == rows - 1u && pl.new_xprev == rows - 1u;
        }
        chk(ok, "mtp_catchup_plan: m + 1 MTP rows at P_c.., verify rows 0..m-1 as Xprev, row m becomes spec_xprev");
    }
    {
        bool ok = true;
        for (uint32_t trial = 0; trial < 4000; ++trial) {
            const uint32_t p_c = g_rng.below(1u << 16);
            const uint32_t bg  = g_rng.below(2048u);
            for (uint32_t j = 0; j <= kMaxMtpK; ++j) {
                ok = ok && (mtp_chain_step_sparse(p_c, j, bg) != 0u) == qw4_step_is_sparse(p_c + j, 1u, bg);
                const Qw4StepCtrl c = qw4_make_step_ctrl(p_c + j, 1u, bg);
                ok = ok && c.sparse == mtp_chain_step_sparse(p_c, j, bg) && c.rows == 1u && c.accepted == 1u;
            }
        }
        chk(ok, "chain ctrl derivation == qw4_make_step_ctrl(P_c + j, 1, budget_groups) for every j = 0..%u", kMaxMtpK);
    }
}

void prop_v18_env() {
    section("9c. v0.18 rollback toggles are live std::getenv reads");
    bool ok = true;
    {
        EnvGuard a("STATOR_NO_V18_MTP_ADAPT_K3", nullptr);
        EnvGuard b("STATOR_NO_V18_SUFFIX_CASCADE", nullptr);
        EnvGuard c("STATOR_NO_V18_MTP_CHAIN_GRAPH", nullptr);
        ok = ok && mtp_adapt_k3_v18_enabled() && suffix_cascade_v18_enabled() && mtp_chain_graph_v18_enabled();
        EnvGuard a1("STATOR_NO_V18_MTP_ADAPT_K3", "1");
        EnvGuard b1("STATOR_NO_V18_SUFFIX_CASCADE", "1");
        EnvGuard c1("STATOR_NO_V18_MTP_CHAIN_GRAPH", "1");
        ok = ok && !mtp_adapt_k3_v18_enabled() && !suffix_cascade_v18_enabled() && !mtp_chain_graph_v18_enabled();
        EnvGuard a0("STATOR_NO_V18_MTP_ADAPT_K3", "0");
        ok = ok && mtp_adapt_k3_v18_enabled();
    }
    chk(ok, "STATOR_NO_V18_{MTP_ADAPT_K3,SUFFIX_CASCADE,MTP_CHAIN_GRAPH}: unset/0 => on, 1 => rollback (re-read per call)");
}

// =================================================================================================================
// 10. (v0.18, GPU) qw4_mtp_chain_ctrl: per-step ctrls / mtp_pos / draft_tok[0] vs a host oracle, canary guarded
// =================================================================================================================
void prop_v18_chain_ctrl_gpu() {
    section("10. v0.18 qw4_mtp_chain_ctrl == host qw4_make_step_ctrl(P_c + j, 1) per step, exact mtp_pos / anchor");
    Tally t;
    const uint32_t stride = kMtpChainCtrlBytes;
    for (uint32_t trial = 0; trial < 64; ++trial) {
        const uint32_t k   = 1u + g_rng.below(kMaxMtpK);
        const uint32_t p_c = trial < 8u ? (trial * 4u + (trial & 3u)) : g_rng.below(1u << 24);
        const uint32_t bg  = g_rng.below(512u);
        const int32_t  anc = static_cast<int32_t>(g_rng.below(1u << 30));
        Buf base = make_buf(stride);
        Buf chain = make_buf(uint64_t(kMaxMtpK + 2u) * stride);
        std::memset(chain.h(), kSentinel, size_t(chain.bytes()));
        Qw4StepCtrl bc = qw4_make_step_ctrl(p_c, 1u, bg);
        bc.page_table = reinterpret_cast<const int32_t*>(uintptr_t(0x1000u) + trial * 64u);
        bc.reserved0  = static_cast<uint32_t>(anc);
        bc.step_idx   = trial;
        std::memcpy(base.h(), &bc, sizeof(bc));
        Guarded pos = make_guarded(mtp_pos_ints(kMaxMtpK), false);
        Guarded dt  = make_guarded(kMaxMtpK + 1u, false);
        if (!run_ok("mtp_chain_ctrl", [&](CudaStream& s) {
                return dispatch_mtp_chain_ctrl(s, base.view().dev_ptr<const void>(), chain.at(0, uint64_t(k + 1u) * stride),
                                               pos.view(), dt.view(), k, bg);
            })) {
            return;
        }
        for (uint32_t j = 0; j <= k; ++j) {
            Qw4StepCtrl want = bc;
            const Qw4StepCtrl h = qw4_make_step_ctrl(p_c + j, 1u, bg);
            want.pos0 = h.pos0; want.rows = h.rows; want.sparse = h.sparse; want.accepted = h.accepted;
            // Field bytes only: the alignas(64) tail padding is not guaranteed to be copied by a struct assignment.
            constexpr size_t kFieldBytes = offsetof(Qw4StepCtrl, reserved2) + sizeof(uint64_t);
            if (std::memcmp(chain.h() + uint64_t(j) * stride, &want, kFieldBytes) != 0) {
                t.fail("K=%u P_c=%u bg=%u: chain ctrl[%u] != host ctrl", k, p_c, bg, j);
            }
        }
        for (uint32_t b = (k + 1u) * stride; b < chain.bytes(); ++b) {
            if (chain.h()[b] != kSentinel) {
                t.fail("K=%u: write past chain ctrl[%u]", k, k);
                break;
            }
        }
        for (uint32_t i = 0; i < mtp_pos_ints(kMaxMtpK); ++i) {
            const int32_t want = i < mtp_pos_ints(k) ? static_cast<int32_t>(p_c + i / 3u) : kCanary;
            if (pos.data()[i] != want) {
                t.fail("K=%u: mtp_pos[%u]=%d want %d", k, i, pos.data()[i], want);
                break;
            }
        }
        if (dt.data()[0] != anc || dt.data()[1] != kCanary || !dt.guards_ok() || !pos.guards_ok()) {
            t.fail("K=%u: draft_tok[0]=%d (want %d) / draft_tok[1] or guards clobbered", k, dt.data()[0], anc);
        }
    }
    chk(t.bad == 0, "64 random (K, P_c, budget_groups, anchor): chain ctrls / mtp_pos / anchor exact (%zu failures)", t.bad);
    chk(!dispatch_mtp_chain_ctrl(*g_gpu->stream, nullptr, BufferView{}, BufferView{}, BufferView{}, 1u, 0u).ok() &&
            !dispatch_mtp_chain_ctrl(*g_gpu->stream, nullptr, BufferView{}, BufferView{}, BufferView{}, kMaxMtpK + 1u, 0u).ok(),
        "dispatch_mtp_chain_ctrl rejects null base / K > kMaxMtpK without launching");
}

// =================================================================================================================
// 11. (v0.18, engine level) T = 0: dynamic K = 1/2/3/4 (incl. switching mid-request), the per-request K3 controller,
//     the suffix cascade (+ MTP catch-up) and the single-graph draft chain all reproduce `--spec off` token for token;
//     G0 R = 4 verify rows-exact at every P_c % kQsaRatio phase. Same bundle discovery / SKIP rules as property 5.
// =================================================================================================================
std::vector<int32_t> v18_prompt(uint32_t len, uint32_t vocab, int32_t eos, bool repetitive) {
    std::vector<int32_t> p(len);
    const uint32_t period = 11u;
    for (uint32_t i = 0; i < len; ++i) {
        if (repetitive && i >= period) {
            p[i] = p[i - period];
            continue;
        }
        do {
            p[i] = static_cast<int32_t>(1u + g_rng.below(vocab - 2u));
        } while (p[i] == eos);
    }
    return p;
}

void prop_v18_engine() {
    section("11. v0.18 engine: dynamic K / K3 / suffix cascade / chain graph -- T = 0 spec mtp == spec off");
    std::string bundle;
    if (!find_qwen4_bundle(&bundle)) {
        std::printf("  SKIP: no Qwen4 bundle ($STATOR_QWEN4_FIXTURE_DIR/tiny.stator or $STATOR_QWEN4_BUNDLE)\n");
        return;
    }
    constexpr uint32_t kToks = 48;
    std::vector<std::vector<int32_t>> prompts;
    std::vector<std::vector<int32_t>> ref;
    {
        std::unique_ptr<Qwen4Engine> off;
        const Status st = open_engine(bundle, stator::SpecMode::Off, &off);
        if (!st.ok() || !off) {
            chk(false, "spec-off engine create/start: %s", st.message.c_str());
            return;
        }
        const uint32_t vocab = off->config().vocab;
        const int32_t  eos   = off->config().eos_id;
        for (uint32_t len : {9u, 23u, 64u}) prompts.push_back(v18_prompt(len, vocab, eos, false));
        for (uint32_t len : {44u, 77u}) prompts.push_back(v18_prompt(len, vocab, eos, true));
        for (const auto& p : prompts) {
            const Wave w = run_wave(*off, {p}, {kToks}, false);
            ref.push_back(w.toks[0]);
        }
        off->stop();
    }
    std::unique_ptr<Qwen4Engine> on;
    {
        const Status st = open_engine(bundle, stator::SpecMode::Mtp, &on);
        if (!st.ok() || !on) {
            std::printf("  SKIP: spec-mtp engine unavailable on this bundle (%s)\n", st.message.c_str());
            return;
        }
    }
    {
        // G0: R = 4 (== kQsaRatio) verify rows vs R = 1 decode logits, bitwise, at every P_c % 4 phase (+ R = 2,3,5,8):
        // K-invariance of T = 0 output requires exactly this for every R = K + 1 the controller / suffix cascade picks.
        bool g0 = true;
        for (uint32_t phase = 0; phase < 4u; ++phase) {
            for (uint32_t r : {4u, 2u, 3u, 5u, 8u}) {
                if (r != 4u && phase != 0u) continue;
                DebugForwardOptions o;
                o.greedy_tokens = 4u + phase;
                o.verify_rows   = r;
                DebugForwardResult res;
                const Status ds = on->debug_forward(prompts[2], o, &res);
                const bool same = ds.ok() && !res.verify_logits.empty() &&
                                  res.verify_logits.size() == res.decode_logits.size() &&
                                  std::memcmp(res.verify_logits.data(), res.decode_logits.data(),
                                              res.verify_logits.size() * sizeof(float)) == 0;
                if (!same) {
                    std::printf("    ! G0 R=%u phase %u: %s\n", r, phase, ds.ok() ? "verify != decode" : ds.message.c_str());
                }
                g0 = g0 && same;
            }
        }
        chk(g0, "G0: R-row verify logits == R = 1 decode logits bitwise (R = 4 at P_c %% 4 = 0..3; R = 2,3,5,8)");
    }
    auto all_eq = [&](const char* tag) {
        bool ok = true;
        for (size_t i = 0; i < prompts.size(); ++i) {
            const Wave w = run_wave(*on, {prompts[i]}, {kToks}, false);
            const bool m = all_match(w, {ref[i]}, {kToks});
            if (!m) std::printf("    ! %s: prompt %zu diverged from spec off\n", tag, i);
            ok = ok && m;
        }
        return ok;
    };
    {
        EnvGuard no_suffix("STATOR_NO_V18_SUFFIX_CASCADE", "1");
        for (const char* cyc : {"1", "2", "3", "4", "1234", "3142", "43"}) {
            for (const char* chain : {static_cast<const char*>(nullptr), "1"}) {
                EnvGuard kc("STATOR_TEST_V18_MTP_K_CYCLE", cyc);
                EnvGuard cg("STATOR_NO_V18_MTP_CHAIN_GRAPH", chain);
                char tag[96];
                std::snprintf(tag, sizeof(tag), "K-cycle %s, chain graph %s", cyc, chain ? "off" : "on");
                chk(all_eq(tag), "%s: T=0 tokens == spec off for every prompt", tag);
            }
        }
        EnvGuard kc("STATOR_TEST_V18_MTP_K_CYCLE", nullptr);
        EnvGuard k3a("STATOR_NO_V18_MTP_ADAPT_K3", nullptr);
        chk(all_eq("per-request K3"), "per-request K3 controller (default): T=0 tokens == spec off");
        // Concurrency: a staggered c = 4 wave on serial spec_step (no auto-batch) -- K3 state is per request.
        EnvGuard ab("STATOR_NO_V08_MTP_AUTO_BATCH", "1");
        const Wave w4 = run_wave(*on, {prompts[0], prompts[1], prompts[2], prompts[3]}, {kToks, kToks, kToks, kToks}, true);
        chk(all_match(w4, {ref[0], ref[1], ref[2], ref[3]}, {kToks, kToks, kToks, kToks}),
            "K3 + c=4 staggered serial spec_step: T=0 tokens == spec off (no cross-request K inheritance)");
        EnvGuard k3r("STATOR_NO_V18_MTP_ADAPT_K3", "1");
        chk(all_eq("K3 rollback"), "STATOR_NO_V18_MTP_ADAPT_K3=1 (v0.9 tracker): T=0 tokens == spec off");
    }
    {
        EnvGuard suffix_on("STATOR_NO_V18_SUFFIX_CASCADE", nullptr);
        const uint64_t d0 = on->metrics_snapshot().suffix_draft_tokens_tot;
        bool ok = true;
        for (const char* cyc : {static_cast<const char*>(nullptr), "3", "14"}) {
            EnvGuard kc("STATOR_TEST_V18_MTP_K_CYCLE", cyc);
            ok = ok && all_eq(cyc ? cyc : "suffix cascade + K3");
        }
        const uint64_t d1 = on->metrics_snapshot().suffix_draft_tokens_tot;
        chk(ok, "suffix cascade (+ MTP catch-up, interleaved with MTP K = 1..4 steps): T=0 tokens == spec off");
        if (d1 > d0) {
            chk(true, "suffix cascade exercised: %" PRIu64 " suffix draft tokens verified", d1 - d0);
        } else {
            std::printf("  note: the automaton proposed no confident run on this fixture -> suffix path not exercised\n");
        }
    }
    on->stop();
}

// =================================================================================================================
// 6. (v0.9) bf16_gemv_pair 0-bit parity vs 2 separate bf16_gemv calls (R = 1..8, canary guards)
// =================================================================================================================
void prop_bf16_gemv_pair() {
    section("Property 6 (v0.9): bf16_gemv_pair 0-bit parity vs 2 separate bf16_gemv calls");
    static const uint32_t kNs[5] = {1u, 32u, 256u, 511u, 512u};
    static const uint32_t kKs[4] = {1024u, 2048u, 2056u, 4096u};
    constexpr uint32_t    kGuardBf16 = 16u;
    constexpr uint16_t    kCanaryBf16 = 0xBEEFu;

    Tally t_parity, t_oob, t_val;
    for (uint32_t k : kKs) {
        for (uint32_t n0 : kNs) {
            for (uint32_t n1 : kNs) {
                const Buf w0 = buf_from(rbf16(size_t(n0) * k, -1.5f, 1.5f));
                const Buf w1 = buf_from(rbf16(size_t(n1) * k, -1.5f, 1.5f));
                for (uint32_t rows = 1u; rows <= QW4_MAX_ROWS; ++rows) {
                    const uint32_t xs  = (rows > 1u && g_rng.below(2) != 0u) ? (k + 8u) : k;
                    const uint32_t y0s = (g_rng.below(2) != 0u) ? (n0 + 7u) : n0;
                    const uint32_t y1s = (g_rng.below(2) != 0u) ? (n1 + 5u) : n1;
                    const Buf x = buf_from(rbf16(size_t(rows) * xs, -2.0f, 2.0f));

                    const uint64_t y0_span_elems = uint64_t(rows - 1u) * y0s + n0;
                    const uint64_t y1_span_elems = uint64_t(rows - 1u) * y1s + n1;
                    const Buf y0_pair = make_buf((y0_span_elems + 2u * kGuardBf16) * 2u);
                    const Buf y1_pair = make_buf((y1_span_elems + 2u * kGuardBf16) * 2u);
                    const Buf y0_ref  = make_buf(y0_span_elems * 2u);
                    const Buf y1_ref  = make_buf(y1_span_elems * 2u);

                    for (uint64_t i = 0; i < y0_span_elems + 2u * kGuardBf16; ++i) y0_pair.as<uint16_t>()[i] = kCanaryBf16;
                    for (uint64_t i = 0; i < y1_span_elems + 2u * kGuardBf16; ++i) y1_pair.as<uint16_t>()[i] = kCanaryBf16;
                    for (uint64_t i = 0; i < y0_span_elems; ++i) y0_ref.as<uint16_t>()[i] = kCanaryBf16;
                    for (uint64_t i = 0; i < y1_span_elems; ++i) y1_ref.as<uint16_t>()[i] = kCanaryBf16;

                    const BufferView y0_pv = y0_pair.at(uint64_t(kGuardBf16) * 2u, y0_span_elems * 2u);
                    const BufferView y1_pv = y1_pair.at(uint64_t(kGuardBf16) * 2u, y1_span_elems * 2u);

                    if (!run_ok("bf16_gemv_pair vs 2x bf16_gemv", [&](CudaStream& cs) {
                            Bf16GemvPairArgs pa{};
                            pa.x = x.view(); pa.w0 = w0.view(); pa.w1 = w1.view();
                            pa.y0 = y0_pv; pa.y1 = y1_pv;
                            pa.rows = rows; pa.n0 = n0; pa.n1 = n1; pa.k = k;
                            pa.x_stride = (xs == k && g_rng.below(2) != 0u) ? 0u : xs;
                            pa.y0_stride = (y0s == n0 && g_rng.below(2) != 0u) ? 0u : y0s;
                            pa.y1_stride = (y1s == n1 && g_rng.below(2) != 0u) ? 0u : y1s;
                            PROP_TRY(K().bf16_gemv_pair(cs, pa));

                            Bf16GemvArgs ga{};
                            ga.x = x.view(); ga.w = w0.view(); ga.y = y0_ref.view();
                            ga.rows = rows; ga.n = n0; ga.k = k; ga.x_stride = xs; ga.y_stride = y0s;
                            PROP_TRY(K().bf16_gemv(cs, ga));

                            Bf16GemvArgs gb{};
                            gb.x = x.view(); gb.w = w1.view(); gb.y = y1_ref.view();
                            gb.rows = rows; gb.n = n1; gb.k = k; gb.x_stride = xs; gb.y_stride = y1s;
                            return K().bf16_gemv(cs, gb);
                        })) {
                        return;
                    }

                    const uint16_t* p0 = y0_pair.as<uint16_t>() + kGuardBf16;
                    const uint16_t* p1 = y1_pair.as<uint16_t>() + kGuardBf16;
                    const uint16_t* r0 = y0_ref.as<uint16_t>();
                    const uint16_t* r1 = y1_ref.as<uint16_t>();
                    if (std::memcmp(p0, r0, size_t(y0_span_elems * 2u)) != 0 ||
                        std::memcmp(p1, r1, size_t(y1_span_elems * 2u)) != 0) {
                        t_parity.fail("R=%u n0=%u n1=%u k=%u: bf16_gemv_pair != 2x bf16_gemv", rows, n0, n1, k);
                    }
                    bool guards_ok = true;
                    for (uint32_t g = 0; g < kGuardBf16; ++g) {
                        if (y0_pair.as<uint16_t>()[g] != kCanaryBf16 ||
                            y0_pair.as<uint16_t>()[kGuardBf16 + y0_span_elems + g] != kCanaryBf16 ||
                            y1_pair.as<uint16_t>()[g] != kCanaryBf16 ||
                            y1_pair.as<uint16_t>()[kGuardBf16 + y1_span_elems + g] != kCanaryBf16) {
                            guards_ok = false;
                        }
                    }
                    if (!guards_ok) {
                        t_oob.fail("R=%u n0=%u n1=%u k=%u: out-of-bounds canary overwritten", rows, n0, n1, k);
                    }
                    ++t_parity.seen;
                }
            }
        }
    }
    // Host validation checks (must reject invalid shapes/alignments without launching).
    {
        const Buf x  = make_buf(2048u * 2u);
        const Buf w  = make_buf(32u * 2048u * 2u);
        const Buf y  = make_buf(32u * 2u);
        CudaStream& cs = *g_gpu->stream;
        auto base = [&]() {
            Bf16GemvPairArgs a{};
            a.x = x.view(); a.w0 = w.view(); a.w1 = w.view(); a.y0 = y.view(); a.y1 = y.view();
            a.rows = 1u; a.n0 = 32u; a.n1 = 32u; a.k = 1024u;
            return a;
        };
        { auto a = base(); a.rows = 0u; if (K().bf16_gemv_pair(cs, a).ok()) t_val.fail("rows=0 accepted"); }
        { auto a = base(); a.rows = QW4_MAX_ROWS + 1u; if (K().bf16_gemv_pair(cs, a).ok()) t_val.fail("rows>8 accepted"); }
        { auto a = base(); a.n0 = 0u; if (K().bf16_gemv_pair(cs, a).ok()) t_val.fail("n0=0 accepted"); }
        { auto a = base(); a.n1 = 513u; if (K().bf16_gemv_pair(cs, a).ok()) t_val.fail("n1=513 accepted"); }
        { auto a = base(); a.k = 512u; if (K().bf16_gemv_pair(cs, a).ok()) t_val.fail("k=512 accepted"); }
        { auto a = base(); a.k = 1028u; if (K().bf16_gemv_pair(cs, a).ok()) t_val.fail("k mod 8 != 0 accepted"); }
        {
            auto a = base();
            a.w0 = w.at(2u, w.bytes() - 2u);
            if (K().bf16_gemv_pair(cs, a).ok()) t_val.fail("unaligned w0 accepted");
        }
    }
    chk(t_parity.bad == 0 && t_parity.seen > 0, "bf16_gemv_pair == 2x bf16_gemv 0-bit identical across %zu cases (%zu bad)",
        t_parity.seen, t_parity.bad);
    chk(t_oob.bad == 0, "bf16_gemv_pair canary guards & stride padding intact (%zu bad)", t_oob.bad);
    chk(t_val.bad == 0, "bf16_gemv_pair rejects invalid rows/n/k/alignment without launching (%zu bad)", t_val.bad);
}

// =================================================================================================================
// 7. (v0.9) Direct CUDA-Graph commit_verify parity across changing pos0 and n_commit = 1..4
// =================================================================================================================
void prop_commit_verify_graph_unit() {
    section("Property 7 (v0.9): CUDA-Graph commit_verify (qw4_qsa_tail_commit_ctrl + gdn_replay + ring_commit) vs eager");
    Qwen4CudaGraphRunner gr;
    const Status ist = gr.init(*g_gpu->dev);
    if (!ist.ok()) {
        chk(false, "Qwen4CudaGraphRunner::init failed: %s", ist.message.c_str());
        return;
    }

    constexpr uint32_t kR      = 4u; // K = 3 => R = 4
    constexpr uint32_t kHk     = 2u;
    constexpr uint32_t kHv     = 4u;
    constexpr uint32_t kGdnL   = 2u;
    constexpr uint32_t kFullL  = 2u;
    constexpr uint32_t kWidth  = 2u * kHk * QW4_GDN_DK + kHv * QW4_GDN_DV;
    constexpr uint32_t kXw     = 256u;
    const uint32_t     trb     = gdn_tape_row_bytes(kHk, kHv);
    const uint32_t     moff    = gdn_tape_mixed_off(kHk, kHv);
    const uint64_t     ss      = uint64_t(kHv) * QW4_GDN_DK * QW4_GDN_DV * 4u;
    const uint64_t     cs      = uint64_t(3) * kWidth * 2u;
    const uint64_t     tail_b  = uint64_t(QW4_QSA_RATIO) * QW4_QSA_DIM * 2u;
    const uint32_t     kStride = 512u; // non-default k_stride for trunk full layers
    static const uint32_t kPosSeq[5] = {0u, 3u, 7u, 14u, 127u};

    Tally t_gdn, t_conv, t_tail, t_xprev;
    for (uint32_t n_commit = 1u; n_commit <= kR; ++n_commit) {
        const bool partial = n_commit < kR;
        const Buf  tape    = buf_from(rbf16(size_t(kGdnL) * kR * trb / 2u, -1.0f, 1.0f));
        const Buf  qk_keep = buf_from(rbf16(size_t(kFullL) * kR * kStride, -2.0f, 2.0f));
        const Buf  mtp_kr  = buf_from(rbf16(size_t(kR) * QW4_QSA_DIM, -2.0f, 2.0f));
        const Buf  sc_X    = buf_from(rbf16(size_t(kR) * kXw, -3.0f, 3.0f));

        const Buf gdn0 = buf_from(rf32(size_t(kGdnL) * (ss / 4u), -0.5f, 0.5f));
        const Buf gdn1 = buf_from(rf32(size_t(kGdnL) * (ss / 4u), -0.5f, 0.5f));
        const Buf cnv0 = buf_from(rbf16(size_t(kGdnL) * (cs / 2u), -1.0f, 1.0f));
        const Buf cnv1 = buf_from(rbf16(size_t(kGdnL) * (cs / 2u), -1.0f, 1.0f));
        const Buf t0   = buf_from(rbf16(size_t(kFullL + 1u) * QW4_QSA_RATIO * QW4_QSA_DIM, -2.0f, 2.0f));

        struct Side {
            Buf gdn[2], conv[2], tail, xprev;
        };
        auto make_side = [&]() {
            Side s;
            s.gdn[0]  = buf_from(image(gdn0));
            s.gdn[1]  = buf_from(image(gdn1));
            s.conv[0] = buf_from(image(cnv0));
            s.conv[1] = buf_from(image(cnv1));
            s.tail    = buf_from(image(t0));
            s.xprev   = make_buf(uint64_t(kXw) * 2u);
            return s;
        };

        const Side gs = make_side();
        const Side es = make_side();

        uint32_t g_gdn = 0u, g_conv = 0u;
        uint32_t e_gdn = 0u, e_conv = 0u;

        // Replay the same captured graph keys across changing pos0 (and both ping-pong halves).
        const Status fst = frame([&](CudaStream& stream) {
            for (uint32_t step = 0; step < 5u; ++step) {
                const uint32_t pos0        = kPosSeq[step];
                const bool     xprev_saved = (n_commit == kR) && ((step & 1u) != 0u);
                const uint32_t gdn_cap     = g_gdn & 1u;
                const uint32_t conv_cap    = g_conv & 1u;

                auto record_side = [&](const Side& s, uint32_t gc, uint32_t cc, const Qw4StepCtrl* d_ctrl) -> Status {
                    if (partial) {
                        for (uint32_t g = 0; g < kGdnL; ++g) {
                            const BufferView tp = tape.at(uint64_t(g) * kR * trb, uint64_t(n_commit) * trb);
                            GdnReplayArgs ra{};
                            ra.tape = tp;
                            ra.state_in = s.gdn[gc].at(uint64_t(g) * ss, ss);
                            ra.state_out = s.gdn[gc ^ 1u].at(uint64_t(g) * ss, ss);
                            ra.accepted = n_commit; ra.hv = kHv; ra.hk = kHk; ra.tape_row_bytes = trb;
                            PROP_TRY(K().gdn_replay(stream, ra));
                            RingCommitArgs rc{};
                            rc.old_state = s.conv[cc].at(uint64_t(g) * cs, cs);
                            rc.rows = tp;
                            rc.new_state = s.conv[cc ^ 1u].at(uint64_t(g) * cs, cs);
                            rc.lags = 3u; rc.channels = kWidth; rc.accepted = n_commit;
                            rc.src_row_bytes = trb; rc.src_off_bytes = moff;
                            PROP_TRY(K().ring_commit(stream, rc));
                        }
                    }
                    for (uint32_t f = 0; f < kFullL; ++f) {
                        QsaTailCommitArgs tc{};
                        tc.k_rows   = qk_keep.at(uint64_t(f) * kR * kStride * 2u, uint64_t(n_commit) * kStride * 2u);
                        tc.tail     = s.tail.at(uint64_t(f) * tail_b, tail_b);
                        tc.pos0     = pos0;
                        tc.accepted = n_commit;
                        tc.k_stride = kStride;
                        PROP_TRY(d_ctrl ? qw4_qsa_tail_commit_ctrl(stream, d_ctrl, tc) : K().qsa_tail_commit(stream, tc));
                    }
                    {
                        QsaTailCommitArgs tc{};
                        tc.k_rows   = mtp_kr.view();
                        tc.tail     = s.tail.at(uint64_t(kFullL) * tail_b, tail_b);
                        tc.pos0     = pos0;
                        tc.accepted = n_commit;
                        tc.k_stride = QW4_QSA_DIM;
                        PROP_TRY(d_ctrl ? qw4_qsa_tail_commit_ctrl(stream, d_ctrl, tc) : K().qsa_tail_commit(stream, tc));
                    }
                    if (!xprev_saved) {
                        PROP_TRY(stream.copy_d2d_async(s.xprev.view(), sc_X.at(uint64_t(n_commit - 1u) * kXw * 2u, uint64_t(kXw) * 2u),
                                                       uint64_t(kXw) * 2u));
                    }
                    return Status::Ok();
                };

                Qw4StepCtrl ctrl = qw4_make_step_ctrl(pos0, kR);
                ctrl.accepted    = n_commit;
                stator::GraphKey key{};
                key.step_kind    = 4u;
                key.rows         = static_cast<uint16_t>(n_commit);
                key.batch_bucket = static_cast<uint16_t>(kR);
                key.spec_mode    = 0u;
                const uint8_t cur_flags = partial ? static_cast<uint8_t>(gdn_cap | (conv_cap << 1)) : 0u;
                key.flags        = static_cast<uint8_t>(cur_flags | (xprev_saved ? 8u : 0u));
                const Qw4StepCtrl* d_ctrl = gr.device_ctrl();
                PROP_TRY(gr.run_step(stream, key, ctrl, [&]() { return record_side(gs, gdn_cap, conv_cap, d_ctrl); }));
                g_gdn ^= 1u;
                g_conv ^= 1u;

                PROP_TRY(record_side(es, e_gdn & 1u, e_conv & 1u, nullptr));
                e_gdn ^= 1u;
                e_conv ^= 1u;
            }
            return Status::Ok();
        });
        if (!fst.ok()) {
            chk(false, "commit_verify graph unit n_commit=%u failed: %s", n_commit, fst.message.c_str());
            gr.invalidate(*g_gpu->stream);
            return;
        }
        if (!same_bytes(gs.gdn[0], es.gdn[0], gs.gdn[0].bytes()) || !same_bytes(gs.gdn[1], es.gdn[1], gs.gdn[1].bytes())) {
            t_gdn.fail("n_commit=%u: GDN state differs between graph and eager", n_commit);
        }
        if (!same_bytes(gs.conv[0], es.conv[0], gs.conv[0].bytes()) || !same_bytes(gs.conv[1], es.conv[1], gs.conv[1].bytes())) {
            t_conv.fail("n_commit=%u: conv ring differs between graph and eager", n_commit);
        }
        if (!same_bytes(gs.tail, es.tail, gs.tail.bytes())) {
            t_tail.fail("n_commit=%u: QSA tail differs between graph and eager", n_commit);
        }
        if (!same_bytes(gs.xprev, es.xprev, gs.xprev.bytes())) {
            t_xprev.fail("n_commit=%u: xprev differs between graph and eager", n_commit);
        }
        ++t_tail.seen;
    }

    gr.invalidate(*g_gpu->stream);
    if (Qwen4CudaGraphRunner::graphs_enabled()) {
        chk(gr.graph_captures() > 0 && gr.graph_replays() > 0,
            "commit_verify graph unit captured (%" PRIu64 ") and replayed (%" PRIu64 ") across changing pos0",
            gr.graph_captures(), gr.graph_replays());
    }
    chk(t_gdn.bad == 0 && t_conv.bad == 0 && t_tail.bad == 0 && t_xprev.bad == 0 && t_tail.seen == kR,
        "CUDA-Graph commit_verify (n_commit=1..4, changing pos0): GDN/conv/QSA-tail/xprev 0-bit identical to eager (%zu bad)",
        t_gdn.bad + t_conv.bad + t_tail.bad + t_xprev.bad);
}

bool parse_u64(const char* s, uint64_t* out) {
    if (s == nullptr || s[0] == '\0') {
        return false;
    }
    char*              end = nullptr;
    const unsigned long long v = std::strtoull(s, &end, 0);
    if (end == nullptr || *end != '\0') {
        return false;
    }
    *out = static_cast<uint64_t>(v);
    return true;
}

// =================================================================================================================
// Property P17_c1 (v0.17 GPU): hc_up_mix_v2 bitwise parity vs the unfused baseline, LOCAL: 0
// =================================================================================================================
uint16_t edge_bf16() {
    switch (g_rng.below(8)) {
    case 0: return 0x0000u;                                             // +0
    case 1: return 0x8000u;                                             // -0
    case 2: return static_cast<uint16_t>(1u + g_rng.below(0x7Fu));      // +subnormal
    case 3: return static_cast<uint16_t>(0x8001u + g_rng.below(0x7Fu)); // -subnormal
    case 4: return 0x0080u;                                             // smallest normal
    case 5: return f2bf(uni(-64.0f, 64.0f));
    default: return f2bf(uni(-4.0f, 4.0f));
    }
}

std::vector<uint16_t> edge_bf16_vec(size_t n, uint32_t edge_pct) {
    std::vector<uint16_t> v(n);
    for (uint16_t& x : v) x = (g_rng.below(100) < edge_pct) ? edge_bf16() : f2bf(uni(-3.0f, 3.0f));
    return v;
}

// Packed E2M1 (regime != 0 boosts the -0 nibble 0x8 and +0); E4M3 scales: finite only, regime 2 adds +-0 / subnormals.
void fill_nvfp4(std::vector<uint8_t>& w, std::vector<uint8_t>& sb, uint32_t regime) {
    for (uint8_t& b : w) {
        uint32_t lo = g_rng.below(16), hi = g_rng.below(16);
        if (regime != 0u) {
            if (g_rng.below(4) == 0) lo = 0x8u;
            if (g_rng.below(4) == 0) hi = 0x8u;
            if (g_rng.below(8) == 0) lo = 0x0u;
        }
        b = static_cast<uint8_t>(lo | (hi << 4));
    }
    for (uint8_t& b : sb) {
        uint32_t v = g_rng.below(256);
        if (regime == 2u && g_rng.below(3) == 0) v = (g_rng.below(2) ? 0x80u : 0u) | g_rng.below(8);
        if ((v & 0x7Fu) == 0x7Fu) v &= 0xFEu;                                         // never NaN
        if (regime != 2u && (v & 0x78u) > 0x50u) v = (v & 0x80u) | 0x30u | (v & 7u); // keep magnitudes sane
        b = static_cast<uint8_t>(v);
    }
}

void prop_hc_up_mix_v2_once(uint32_t rows, uint32_t hc, uint32_t rank, uint32_t D, bool use_st, bool has_inj,
                            uint32_t regime, Tally& t_x, Tally& t_inj, Tally& t_a) {
    const uint32_t W    = hc * D;
    const uint32_t epct = regime == 2u ? 40u : 5u;
    const Buf      d    = buf_from(edge_bf16_vec(size_t(rows) * rank, epct));
    const Buf      raw  = buf_from(edge_bf16_vec(size_t(rows) * hc, epct));
    const Buf      nrm  = buf_from(edge_bf16_vec(size_t(rows) * W, epct));
    std::vector<uint8_t> wv(size_t(W) * (rank / 2u)), sv(size_t(W) * (rank / 16u));
    fill_nvfp4(wv, sv, regime);
    const Buf w  = buf_from(wv);
    const Buf sb = buf_from(sv);
    float     ts_val = uni(0.05f, 2.0f);
    if (regime == 2u) ts_val = g_rng.below(2) ? 1.0e-40f : -0.0f; // denormal / -0 tensor scale
    const Buf st = buf_from(std::vector<float>{ts_val});

    const uint64_t a_bytes = uint64_t(rows) * rank * 2u, inj_bytes = uint64_t(rows) * hc * 2u, x_bytes = uint64_t(rows) * D * 2u;
    // baseline (STATOR_NO_V17_HC_UP_V2=1 path): qw4_hc_lowrank_act + qw4_hc_up_mix_nvfp4
    const Buf a_b = make_buf(a_bytes), inj_b = make_buf(inj_bytes), u_b = make_buf(uint64_t(rows) * W * 2u), x_b = make_buf(x_bytes);
    // v2 with the BF16 `a` mirror, and without it
    const Buf a_v = make_buf(a_bytes), inj_v = make_buf(inj_bytes), x_v = make_buf(x_bytes);
    const Buf x_n = make_buf(x_bytes), inj_n = make_buf(inj_bytes);
    for (const Buf* b : {&a_b, &inj_b, &x_b, &a_v, &inj_v, &x_v, &x_n, &inj_n}) {
        std::memset(b->h(), kSentinel, size_t(b->bytes()));
    }

    auto mk_act = [&](const Buf& a, const Buf& inj, const Buf& x, bool with_a) {
        HcReadArgs h{};
        h.d = d.view(); h.inj_raw = raw.view(); h.inj = inj.view(); h.u = u_b.view(); h.x_in = x.view();
        if (with_a) h.a = a.view();
        h.rows = rows; h.d_model = D; h.hc_count = hc; h.rank = rank; h.has_inj = has_inj;
        return h;
    };
    auto mk_up = [&](const Buf& a, const Buf& x) {
        HcUpMixNvfp4Args u{};
        u.a = a.view(); u.w_up = w.view(); u.s_block = sb.view();
        if (use_st) u.s_tensor = st.view();
        u.normed = nrm.view(); u.x_in = x.view(); u.rows = rows; u.d_model = D; u.hc_count = hc; u.rank = rank;
        u.tensor_scale = use_st ? 123.0f : ts_val; // s_tensor must win when valid
        return u;
    };
    if (!run_ok("hc_lowrank_act + hc_up_mix_nvfp4 (baseline)", [&](CudaStream& cs) {
            PROP_TRY(K().hc_lowrank_act(cs, mk_act(a_b, inj_b, x_b, true)));
            return K().hc_up_mix_nvfp4(cs, mk_up(a_b, x_b));
        })) {
        return;
    }
    if (!run_ok("hc_up_mix_v2 (a mirror)", [&](CudaStream& cs) {
            return hc_up_mix_v2(cs, mk_act(a_v, inj_v, x_v, true), mk_up(a_v, x_v));
        })) {
        return;
    }
    if (!run_ok("hc_up_mix_v2 (no mirror)", [&](CudaStream& cs) {
            return hc_up_mix_v2(cs, mk_act(a_v, inj_n, x_n, false), mk_up(a_v, x_n));
        })) {
        return;
    }
    const char* tag = use_st ? "s_tensor" : "scalar";
    if (std::memcmp(x_b.h(), x_v.h(), size_t(x_bytes)) != 0) {
        t_x.fail("rows=%u hc=%u rank=%u D=%u %s regime=%u: x_in differs (mirror)", rows, hc, rank, D, tag, regime);
    }
    if (std::memcmp(x_b.h(), x_n.h(), size_t(x_bytes)) != 0) {
        t_x.fail("rows=%u hc=%u rank=%u D=%u %s regime=%u: x_in differs (no mirror)", rows, hc, rank, D, tag, regime);
    }
    if (has_inj) {
        if (std::memcmp(inj_b.h(), inj_v.h(), size_t(inj_bytes)) != 0 || std::memcmp(inj_b.h(), inj_n.h(), size_t(inj_bytes)) != 0) {
            t_inj.fail("rows=%u hc=%u rank=%u D=%u regime=%u: inj differs", rows, hc, rank, D, regime);
        }
    } else {
        for (size_t i = 0; i < size_t(inj_bytes); ++i) {
            if (inj_v.h()[i] != kSentinel || inj_n.h()[i] != kSentinel) {
                t_inj.fail("has_inj=0 but inj touched (rows=%u hc=%u)", rows, hc);
                break;
            }
        }
    }
    if (std::memcmp(a_b.h(), a_v.h(), size_t(a_bytes)) != 0) {
        t_a.fail("rows=%u hc=%u rank=%u regime=%u: `a` mirror differs", rows, hc, rank, regime);
    }
    ++t_x.seen;
}

void prop_p17_c1_gpu() {
    section("Property P17_c1.1 (v0.17 GPU): hc_up_mix_v2 == qw4_hc_lowrank_act + qw4_hc_up_mix_nvfp4 (x_in, inj, a) bitwise");
    {
        Tally          t_x, t_inj, t_a;
        const uint32_t rows_l[5] = {1, 3, 4, 5, 9}, hc_l[2] = {4, 8}, rank_l[4] = {64, 128, 256, 512};
        const uint32_t D_l[4]    = {64, 37, 130, 2049}; // aligned, odd tail, tail vs columns-per-block, large
        for (uint32_t rows : rows_l) {
            for (uint32_t hc : hc_l) {
                for (uint32_t rank : rank_l) {
                    for (uint32_t ri = 0; ri < 4u; ++ri) {
                        const uint32_t D = D_l[(ri + rank / 64u + hc + rows) % 4u];
                        // ri: 0 scalar scale, 1 s_tensor, 2 scalar + E2M1 -0 boost, 3 edge regime (denormal scale, subnormal E4M3, no inj)
                        prop_hc_up_mix_v2_once(rows, hc, rank, D, (ri & 1u) != 0u, ri != 3u, ri == 3u ? 2u : (ri & 1u), t_x,
                                               t_inj, t_a);
                    }
                }
            }
        }
        chk(t_x.bad == 0, "hc_up_mix_v2 x_in bitwise == baseline over %zu shapes (s_tensor / scalar / edge regimes) (%zu bad)", t_x.seen, t_x.bad);
        chk(t_inj.bad == 0, "hc_up_mix_v2 inj bitwise == baseline; has_inj=0 never touches inj (%zu bad)", t_inj.bad);
        chk(t_a.bad == 0, "hc_up_mix_v2 BF16 `a` mirror bitwise == qw4_hc_lowrank_act (%zu bad)", t_a.bad);
    }
    section("Property P17_c1.4 (v0.17 GPU): localSizeBytes == 0");
    {
        uint32_t     hl = 99u;
        const Status s1 = hc_up_mix_v2_max_local_bytes(&hl);
        chk(s1.ok() && hl == 0u, "hc_up_mix_v2 localSizeBytes == 0 (got %u, %s)", hl, s1.message.c_str());
    }
}

} // namespace

int main(int argc, char** argv) {
    uint64_t seed = kDefaultSeed;
    if (const char* env = std::getenv("STATOR_PROP_SEED")) {
        if (!parse_u64(env, &seed)) {
            std::fprintf(stderr, "STATOR_PROP_SEED: not an unsigned integer: '%s'\n", env);
            return 2;
        }
    }
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--seed" && i + 1 < argc) {
            if (!parse_u64(argv[++i], &seed)) {
                std::fprintf(stderr, "--seed: not an unsigned integer: '%s'\n", argv[i]);
                return 2;
            }
        } else if (a.rfind("--seed=", 0) == 0) {
            if (!parse_u64(a.c_str() + 7, &seed)) {
                std::fprintf(stderr, "--seed: not an unsigned integer: '%s'\n", a.c_str() + 7);
                return 2;
            }
        } else if (a == "--gpu") {
            g_gpu_flag = true;
        } else {
            std::fprintf(stderr, "usage: %s [--seed <u64>]   (or STATOR_PROP_SEED=<u64>)\n", argv[0]);
            return 2;
        }
    }
    g_seed  = seed;
    g_rng.s = seed;
    std::printf("=== stator Qwen4 MTP parity property suite (tests/property/prop_mtp_parity) ===\n");
    std::printf("seed = 0x%016" PRIx64 "  (reproduce: --seed 0x%016" PRIx64 " or STATOR_PROP_SEED)\n", seed, seed);

    // Property 3 (pure CPU) first.
    prop_tracker_bounds();
    prop_tracker_monotone();
    prop_env_and_optimizer();
    prop_draft_shortlist_guard();
    prop_hc_up_v2_env();
    prop_v18_k3_tracker();
    prop_v18_policy();
    prop_v18_env();

    int              n_dev = 0;
    const cudaError_t pe    = cudaGetDeviceCount(&n_dev);
    if (pe != cudaSuccess || n_dev == 0) {
        std::printf("\nSKIP: no CUDA device (%s, %d devices) -- GPU properties not run\n",
                    pe != cudaSuccess ? cudaGetErrorString(pe) : "ok", n_dev);
        (void)cudaGetLastError();
        print_summary();
        return g_failures != 0 ? 1 : 77;
    }
    Gpu gpu;
    g_gpu     = &gpu;
    Status st = CudaDevice::create(&gpu.dev, 0);
    if (!st.ok() || gpu.dev == nullptr) {
        std::printf("\nSKIP: CudaDevice::create failed (%s) -- GPU properties not run\n", st.message.c_str());
        (void)cudaGetLastError();
        g_gpu = nullptr;
        print_summary();
        return g_failures != 0 ? 1 : 77;
    }
    st = CudaStream::create(*gpu.dev, &gpu.stream);
    if (st.ok()) {
        st = gpu.k.init(*gpu.dev);
    }
    if (!st.ok()) {
        chk(false, "GPU setup (CudaStream::create / Qwen4Kernels::init): %s", st.message.c_str());
        gpu.stream.reset();
        g_gpu = nullptr;
        print_summary();
        return 1;
    }
    std::printf("Device: %s (sm_%d%d)\n", gpu.dev->caps().name.c_str(), gpu.dev->caps().sm_major,
                gpu.dev->caps().sm_minor);

    prop_pos_and_verdict();
    prop_commit_parity();
    prop_p17_c1_gpu();
    prop_deferred_tail();
    prop_bf16_gemv_pair();
    prop_commit_verify_graph_unit();
    prop_mtp_auto_batch_engine();
    prop_v18_chain_ctrl_gpu();
    prop_v18_engine();

    print_summary();
    std::printf("%s\n", g_failures == 0 ? "PASSED" : "FAILED");
    gpu.stream.reset();
    gpu.dev.reset();
    g_gpu = nullptr;
    return g_failures == 0 ? 0 : 1;
}
