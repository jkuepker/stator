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
//   22. (pure CPU, v0.22) PromptLookupDrafter / MtpLookupSyncTracker: live STATOR_NO_V22_PROMPT_LOOKUP /
//      STATOR_V22_LOOKUP_MIN_GRAM toggles, 0 heap allocations after init over 100K appends / proposes, < 2 MiB per slot,
//      multi-wraparound ring safety vs a brute-force bucket-chain oracle, exact-match / priority / max_k / <= 8 probe
//      edge cases, seed_prompt skip-ahead equivalence, uint32 rebase, and catch-up range invariants.
//
// Seed: `--seed <u64>` / `--seed=<u64>` / STATOR_PROP_SEED (0x.. ok); default fixed. Exit: 0 pass, 1 fail, 77 no CUDA
// device (property 3 still runs first), 2 usage.

#include "models/qwen4/kernels/qw4_nvfp4_dispatch.hpp" // v0.20 R78_V18_EXACT GEMV / routed-expert entrypoints + flag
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
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

// v0.22: heap-usage probe for the zero-allocation property (glibc >= 2.33; elsewhere buffer-identity checks only).
#if defined(__GLIBC__) && (__GLIBC__ > 2 || (__GLIBC__ == 2 && __GLIBC_MINOR__ >= 33))
#include <malloc.h>
#define STATOR_V22_HAVE_MALLINFO2 1
#else
#define STATOR_V22_HAVE_MALLINFO2 0
#endif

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

Status open_engine(const std::string& bundle, stator::SpecMode spec, std::unique_ptr<Qwen4Engine>* out,
                   uint32_t max_draft_k = 4) {
    stator::EngineConfig c;
    c.model_path          = bundle;
    c.family              = stator::ModelFamily::Qwen4;
    c.max_model_len       = 1024;
    c.max_num_seqs        = 4;
    c.prefill_chunk       = 64;
    c.ram_cache_max_bytes = 256ULL << 20;
    c.enable_prefix_cache = false;
    c.spec.mode           = spec;
    c.spec.max_draft_k    = max_draft_k;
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
    section("9b. v0.18 K-cycle hook parser, chain ctrl sparse derivation");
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
        EnvGuard c("STATOR_NO_V18_MTP_CHAIN_GRAPH", nullptr);
        ok = ok && mtp_adapt_k3_v18_enabled() && mtp_chain_graph_v18_enabled();
        EnvGuard a1("STATOR_NO_V18_MTP_ADAPT_K3", "1");
        EnvGuard c1("STATOR_NO_V18_MTP_CHAIN_GRAPH", "1");
        ok = ok && !mtp_adapt_k3_v18_enabled() && !mtp_chain_graph_v18_enabled();
        EnvGuard a0("STATOR_NO_V18_MTP_ADAPT_K3", "0");
        ok = ok && mtp_adapt_k3_v18_enabled();
    }
    chk(ok, "STATOR_NO_V18_{MTP_ADAPT_K3,MTP_CHAIN_GRAPH}: unset/0 => on, 1 => rollback (re-read per call)");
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
    section("11. v0.18 engine: dynamic K / K3 / chain graph -- T = 0 spec mtp == spec off");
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
    on->stop();
}

// =================================================================================================================
// 12. (v0.19, pure CPU) margin sanitizer, AdaptiveConfKTracker, optimizer integration, env toggles, graph-key bits
// =================================================================================================================
void prop_v19_margin_sanitizer() {
    section("12a. v0.19 mtp_margin_milli / mtp_step_margin_milli: sanitized, saturated, monotone");
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    bool        ok  = true;
    ok = ok && mtp_margin_milli(nan) == 0u && mtp_margin_milli(-nan) == 0u && mtp_margin_milli(-inf) == 0u &&
         mtp_margin_milli(-1.0f) == 0u && mtp_margin_milli(0.0f) == 0u && mtp_margin_milli(-0.0f) == 0u &&
         mtp_margin_milli(1e-30f) == 0u && mtp_margin_milli(std::numeric_limits<float>::denorm_min()) == 0u;
    ok = ok && mtp_margin_milli(inf) == kMarginCapMilli && mtp_margin_milli(1e30f) == kMarginCapMilli &&
         mtp_margin_milli(16.0f) == kMarginCapMilli && mtp_margin_milli(std::numeric_limits<float>::max()) == kMarginCapMilli;
    ok = ok && mtp_margin_milli(0.5f) == 500u && mtp_margin_milli(1.0f) == 1000u && mtp_margin_milli(2.0f) == 2000u &&
         mtp_margin_milli(0.0015f) == 1u && mtp_margin_milli(15.99f) < kMarginCapMilli;
    chk(ok, "specials: NaN / -inf / <= 0 / tiny -> 0, +inf / >= 16 / FLT_MAX -> cap %u, exact values truncate", kMarginCapMilli);
    bool mono = true;
    for (uint32_t i = 0; i < 20000; ++i) {
        const float a = uni(-4.0f, 24.0f), b = uni(-4.0f, 24.0f);
        const uint32_t ma = mtp_margin_milli(a), mb = mtp_margin_milli(b);
        mono = mono && ma <= kMarginCapMilli && mb <= kMarginCapMilli && (a <= b ? ma <= mb : mb <= ma);
    }
    chk(mono, "20000 random pairs: monotone non-decreasing and <= cap");
    const float m3[3]   = {3.0f, 2.5f, 7.0f};
    const float mnan[3] = {3.0f, nan, 7.0f};
    const float minf[2] = {inf, inf};
    chk(mtp_step_margin_milli(nullptr, 3u) == 0u && mtp_step_margin_milli(m3, 0u) == 0u &&
            mtp_step_margin_milli(m3, 3u) == 2500u && mtp_step_margin_milli(m3, 1u) == 3000u &&
            mtp_step_margin_milli(mnan, 3u) == 0u && mtp_step_margin_milli(minf, 2u) == kMarginCapMilli,
        "step margin = min over j < K (null / K = 0 -> 0; a NaN draft margin -> 0; all +inf -> cap)");
}

void prop_v19_conf_tracker() {
    section("12b. v0.19 AdaptiveConfKTracker: bounds, rapid 2->3->4->5, confidence-gated depth, prompt demotion, hysteresis");
    using CT = AdaptiveConfKTracker;
    EnvGuard ev_rb("STATOR_NO_V21_MTP_EV_DEPTH", "1");
    Tally t;
    for (uint32_t trial = 0; trial < 400; ++trial) {
        const uint32_t ceil_in = g_rng.below(9); // 0 (disabled) .. 8 (v0.20: clamps to 7)
        const uint32_t eff     = ceil_in == 0u ? 0u : std::min(ceil_in, kMaxAdaptiveKV20);
        CT             a(ceil_in), b(ceil_in);
        const uint32_t k0 = eff == 0u ? 0u : std::min(CT::kBaseK, eff);
        if (a.ceiling() != eff || a.current_k() != k0 || a.p_ema_q16() != CT::kInitQ16 || a.margin_ema_milli() != 0u ||
            a.streak() != 0u || a.hold() != 0u || a.n_obs() != 0u) {
            t.fail("trial %u: init ceiling=%u k=%u (want %u, %u)", trial, a.ceiling(), a.current_k(), eff, k0);
        }
        const CT       fresh       = a;
        const uint32_t bias        = 50u + g_rng.below(51);
        const uint32_t mode        = g_rng.below(3); // 0: margins never valid, 1: always valid, 2: random validity
        int64_t        last_demote = -1000000;
        for (uint32_t s = 0; s < 160; ++s) {
            // v0.20: drafted up to 7, and 1 in 4 steps carry a deep (>= 8.0 logit) margin so K = 6, 7 are reachable.
            const uint32_t ran = (s & 1u) == 0u ? std::max(1u, a.current_k()) : 1u + g_rng.below(kMaxAdaptiveKV20);
            uint32_t       acc = 0;
            while (acc < ran && g_rng.below(100) < bias) ++acc;
            const bool     valid = mode == 1u || (mode == 2u && g_rng.below(2) == 0u);
            const uint32_t r4    = g_rng.below(4);
            const uint32_t mm    = r4 == 0u   ? g_rng.below(kMarginCapMilli + 4000u)
                                   : r4 == 1u ? 8000u + g_rng.below(8000u)
                                              : 1500u + g_rng.below(3000u);
            const CT       pre   = a;
            a.observe(acc, ran, mm, valid);
            b.observe(acc, ran, mm, valid);
            const uint32_t kb = pre.current_k(), ka = a.current_k();
            if (eff == 0u) {
                if (ka != 0u || !(a == pre)) t.fail("trial %u: disabled tracker changed state", trial);
                continue;
            }
            if (ka < 1u || ka > eff) t.fail("trial %u: K %u out of [1, %u]", trial, ka, eff);
            if (ka > kb + 1u || kb > ka + 1u) t.fail("trial %u: K jumped %u -> %u (one level per step)", trial, kb, ka);
            if (a.p_ema_q16() < 0 || a.p_ema_q16() > CT::kOne) t.fail("trial %u: p out of range", trial);
            if (a.margin_ema_milli() > kMarginCapMilli) t.fail("trial %u: m out of range", trial);
            if (a.margin_obs() == 0u && ka > 3u) t.fail("trial %u: K = %u > 3 without any valid margin", trial, ka);
            if (ka > kb && ka >= 4u && !(valid && acc == ran && ran == kb && mm >= CT::kStrongMilli)) {
                t.fail("trial %u: promoted %u -> %u without a full-accept strongly confident step", trial, kb, ka);
            }
            if (ka > kb && ka >= CT::kDeepMinK &&
                !(valid && acc == ran && ran == kb && mm >= CT::kDeepMilli && pre.deep_streak() + 1u >= CT::kDeepPromoteStreak)) {
                t.fail("trial %u: v0.20 promoted %u -> %u without %u consecutive deep (>= %u milli) full accepts", trial, kb,
                       ka, CT::kDeepPromoteStreak, CT::kDeepMilli);
            }
            if (kb >= CT::kDeepMinK && ka >= kb && (acc < ran || !valid || mm < CT::kDeepWeakMilli)) {
                t.fail("trial %u: v0.20 K = %u not demoted after a rejection / missing / low margin", trial, kb);
            }
            if (ka < kb) {
                last_demote = s;
                if (a.hold() != CT::kHoldSteps) t.fail("trial %u: demotion did not arm the hold (%u)", trial, a.hold());
            }
            if (ka > kb && kb >= 2u && int64_t(s) - last_demote < int64_t(CT::kHoldSteps)) {
                t.fail("trial %u: re-promotion %u -> %u only %lld steps after a demotion (thrash)", trial, kb, ka,
                       static_cast<long long>(int64_t(s) - last_demote));
            }
            // One-step monotonicity from the identical pre-state: fewer accepted drafts / a smaller margin never
            // yields a LARGER K.
            CT lo_acc = pre;
            lo_acc.observe(g_rng.below(acc + 1u), ran, mm, valid);
            CT lo_m = pre;
            lo_m.observe(acc, ran, g_rng.below(mm + 1u), valid);
            if (lo_acc.current_k() > ka || lo_m.current_k() > ka) {
                t.fail("trial %u: not monotone (K %u vs lower-acc %u / lower-margin %u)", trial, ka, lo_acc.current_k(),
                       lo_m.current_k());
            }
        }
        if (!(a == b)) t.fail("trial %u: identical histories diverged (non-deterministic)", trial);
        a.reset();
        a.configure(ceil_in);
        if (!(a == fresh)) t.fail("trial %u: reset()/configure() does not restore the exact initial state", trial);
    }
    chk(t.bad == 0, "400 random trackers x 160 steps: bounds / single-level moves / margin gate / hold / monotone / "
                    "determinism / reset (%zu failures)", t.bad);

    // Rapid promotion under full acceptance + strong margins: 2 -> 3 -> 4 -> 5 in a handful of steps.
    CT       fast(kMaxAdaptiveK);
    uint32_t steps_to_5 = 0;
    bool     path_ok    = true;
    for (uint32_t s = 0; s < 64 && fast.current_k() < kMaxAdaptiveK; ++s) {
        const uint32_t kb = fast.current_k();
        fast.observe(kb, kb, 3000u, true);
        path_ok = path_ok && (fast.current_k() == kb || fast.current_k() == kb + 1u);
        ++steps_to_5;
    }
    chk(fast.current_k() == kMaxAdaptiveK && path_ok && steps_to_5 <= 12u,
        "full accept + 3.0-logit margins: K climbs 2 -> 3 -> 4 -> 5 one level at a time in %u steps (<= 12)", steps_to_5);
    // Ceiling respected.
    CT cap4(4u);
    for (uint32_t s = 0; s < 64; ++s) cap4.observe(cap4.current_k(), cap4.current_k(), 5000u, true);
    chk(cap4.current_k() == 4u, "ceiling 4 (engine depth 4): sustained perfect steps stop at K = 4 (k=%u)", cap4.current_k());
    // No margin evidence => never above 3 (the v0.18 regime).
    CT blind(kMaxAdaptiveK);
    uint32_t blind_max = 0;
    for (uint32_t s = 0; s < 200; ++s) {
        blind.observe(blind.current_k(), blind.current_k(), 9000u, false);
        blind_max = std::max(blind_max, blind.current_k());
    }
    chk(blind.current_k() == 3u && blind_max == 3u, "100%% acceptance without valid margins: K stays at 3 (max %u)", blind_max);
    // Weak-but-not-low margins (between kWeakMilli and kStrongMilli): no promotion beyond 3.
    CT mid(kMaxAdaptiveK);
    for (uint32_t s = 0; s < 200; ++s) mid.observe(mid.current_k(), mid.current_k(), 1500u, true);
    chk(mid.current_k() == 3u, "100%% acceptance with 1.5-logit margins: K stays at 3 (k=%u)", mid.current_k());
    // Prompt demotion at K = 5: early rejection (accepted + 2 <= drafted) steps down at once; a late rejection does not.
    CT late = fast;
    late.observe(4u, 5u, 3000u, true);
    CT early = fast;
    early.observe(2u, 5u, 3000u, true);
    chk(late.current_k() == 5u && early.current_k() == 4u && early.hold() == CT::kHoldSteps,
        "K = 5: late rejection (4 of 5) keeps K = 5 (k=%u); early rejection (2 of 5) -> K = 4 with hold %u (k=%u)",
        late.current_k(), early.hold(), early.current_k());
    // Confidence collapse at K = 5 with full acceptance: the margin EWMA falls below kWeakMilli -> step down.
    CT weak = fast;
    uint32_t weak_steps = 0;
    while (weak.current_k() == kMaxAdaptiveK && weak_steps < 32u) {
        weak.observe(5u, 5u, 0u, true);
        ++weak_steps;
    }
    chk(weak.current_k() == 4u && weak_steps <= 4u, "K = 5, margins collapse to 0: demoted to 4 after %u steps (<= 4)",
        weak_steps);
    // Hysteresis: right after a demotion 5 -> 4, perfect steps cannot re-promote before the hold expires.
    CT       hy    = early;
    uint32_t stay  = 0;
    while (hy.current_k() == 4u && stay < 64u) {
        hy.observe(4u, 4u, 3000u, true);
        ++stay;
    }
    chk(hy.current_k() == 5u && stay >= CT::kHoldSteps, "after 5 -> 4, re-promotion only after %u >= %u perfect steps",
        stay, CT::kHoldSteps);
    // Acceptance collapse walks all the way down 5 -> 4 -> 3 -> 2 -> 1.
    CT down = fast;
    uint32_t prev = down.current_k(), down_steps = 0;
    bool     single = true;
    while (down.current_k() > 1u && down_steps < 400u) {
        down.observe(0u, down.current_k(), 3000u, true);
        single = single && (prev - down.current_k()) <= 1u;
        prev   = down.current_k();
        ++down_steps;
    }
    chk(down.current_k() == 1u && single, "0%% acceptance: 5 -> 4 -> 3 -> 2 -> 1 one level per step (%u steps)", down_steps);
    // Per-request isolation.
    CT newcomer(kMaxAdaptiveK);
    chk(newcomer.current_k() == 2u && newcomer.n_obs() == 0u && newcomer.margin_obs() == 0u,
        "a newly admitted request starts at K = 2 regardless of other promoted requests (k=%u)", newcomer.current_k());

    // Optimizer integration: conf_ceiling / select_k_conf honour STATOR_QWEN4_MTP_K pins / 0 and the v0.2 rollback.
    // (v0.19 semantics: ceiling 5 == the v0.20 STATOR_NO_V20_MTP_K7 rollback; the v0.20 ceiling 7 is pinned in 15b.)
    EnvGuard                k7_rb("STATOR_NO_V20_MTP_K7", "1");
    const Qwen4MtpOptimizer adapt7 = make_opt(7u, true, MtpEnvK::Kind::Unset, 0u);
    const Qwen4MtpOptimizer adapt4 = make_opt(4u, true, MtpEnvK::Kind::Invalid, 0u);
    const Qwen4MtpOptimizer pinned = make_opt(7u, true, MtpEnvK::Kind::Fixed, 6u);
    const Qwen4MtpOptimizer off    = make_opt(7u, true, MtpEnvK::Kind::Disabled, 0u);
    const Qwen4MtpOptimizer legacy = make_opt(7u, false, MtpEnvK::Kind::Unset, 0u);
    bool sel = adapt7.conf_ceiling() == 5u && adapt4.conf_ceiling() == 4u && pinned.conf_ceiling() == 0u &&
               off.conf_ceiling() == 0u && legacy.conf_ceiling() == 0u;
    CT t7(adapt7.conf_ceiling());
    for (uint32_t s = 0; s < 64; ++s) t7.observe(t7.current_k(), t7.current_k(), 4000u, true);
    for (uint32_t cap = 0; cap <= kMaxMtpK; ++cap) {
        sel = sel && adapt7.select_k_conf(cap, t7) == std::min(5u, cap);
        sel = sel && pinned.select_k_conf(cap, t7) == pinned.select_k(cap) && pinned.select_k(cap) == std::min(6u, cap);
        sel = sel && off.select_k_conf(cap, t7) == 0u && legacy.select_k_conf(cap, t7) == legacy.select_k(cap);
        sel = sel && adapt7.select_k_conf(cap, CT(0u)) == adapt7.select_k(cap);
    }
    chk(sel && t7.current_k() == 5u,
        "select_k_conf: adaptive -> min(K, 5, cap); MTP_K=6 pin / MTP_K=0 / STATOR_NO_V02_MTP / disabled tracker -> "
        "select_k (ceil %u/%u/%u/%u/%u)",
        adapt7.conf_ceiling(), adapt4.conf_ceiling(), pinned.conf_ceiling(), off.conf_ceiling(), legacy.conf_ceiling());
}

void prop_v19_env() {
    section("12c. v0.19 rollback toggles are live std::getenv reads; draft graph-key bits are disjoint");
    bool ok = true;
    {
        EnvGuard c("STATOR_NO_V19_MTP_CONF_DEPTH", nullptr);
        EnvGuard f("STATOR_NO_V19_MTP_DRAFT_FAST", nullptr);
        ok = ok && mtp_conf_depth_v19_enabled() && mtp_draft_fast_v19_enabled();
        EnvGuard c1("STATOR_NO_V19_MTP_CONF_DEPTH", "1");
        ok = ok && !mtp_conf_depth_v19_enabled() && mtp_draft_fast_v19_enabled();
        EnvGuard f1("STATOR_NO_V19_MTP_DRAFT_FAST", "yes");
        ok = ok && !mtp_conf_depth_v19_enabled() && !mtp_draft_fast_v19_enabled();
        EnvGuard c0("STATOR_NO_V19_MTP_CONF_DEPTH", "0");
        EnvGuard f0("STATOR_NO_V19_MTP_DRAFT_FAST", "");
        ok = ok && mtp_conf_depth_v19_enabled() && mtp_draft_fast_v19_enabled();
    }
    chk(ok, "STATOR_NO_V19_{MTP_CONF_DEPTH,MTP_DRAFT_FAST}: unset / 0 / empty => on, 1 / yes => rollback (per call)");
    const uint32_t bits[3] = {kMtpDraftFlagMargin, kMtpDraftFlagFitGrid, kMtpDraftFlagFoldTail};
    bool disjoint = true;
    for (uint32_t i = 0; i < 3; ++i) {
        disjoint = disjoint && (bits[i] & 0x0Fu) == 0u && bits[i] != 0u && (bits[i] & (bits[i] - 1u)) == 0u;
        for (uint32_t j = i + 1u; j < 3; ++j) disjoint = disjoint && (bits[i] & bits[j]) == 0u;
    }
    chk(disjoint, "v0.19 draft GraphKey bits (margin / fit grid / fold tail) are single bits disjoint from the v0.9 "
                  "screen / nvfp4 / shortlist bits 0..3 and from each other");
    chk(kMaxAdaptiveK + 1u <= stator::kMaxTokensPerStep && kMaxAdaptiveK == 5u, "kMaxAdaptiveK = %u => verify R <= 6 <= %u",
        kMaxAdaptiveK, stator::kMaxTokensPerStep);
}

// =================================================================================================================
// 13. (v0.19, GPU) NVFP4 draft head top-2: token BITWISE unchanged by out_margin / fit grid; margin == the planted gap
// =================================================================================================================
// x = +-1; planted rows w = alpha * sign(x) (constant magnitude per row => NVFP4-exact up to the FP32 row scale, approx
// logit = alpha * D * (1 + O(1e-7))); background rows U(-0.25, 0.25) (|logit| << the peaks).
struct DraftHead {
    HeadScreenState st;
    Buf             x;
    uint32_t        V = 0, D = 0;
};

bool build_draft_head(uint32_t V, uint32_t D, const std::vector<std::pair<uint32_t, float>>& peaks, DraftHead* h) {
    std::vector<uint16_t> w(size_t(V) * D), x(D);
    std::vector<uint8_t>  neg(D);
    for (uint32_t d = 0; d < D; ++d) {
        neg[d] = static_cast<uint8_t>(g_rng.below(2));
        x[d]   = neg[d] != 0u ? uint16_t(0xBF80u) : uint16_t(0x3F80u);
    }
    for (auto& e : w) e = f2bf(uni(-0.25f, 0.25f));
    for (const auto& pk : peaks) {
        for (uint32_t d = 0; d < D; ++d) w[size_t(pk.first) * D + d] = f2bf(neg[d] != 0u ? -pk.second : pk.second);
    }
    Buf bw = buf_from(w);
    h->x   = buf_from(x);
    h->V   = V;
    h->D   = D;
    const Status r = frame([&](CudaStream& s) { return head_screen_build_draft_nvfp4(*g_gpu->dev, s, bw.view(), V, D, &h->st); });
    if (!r.ok()) {
        chk(false, "head_screen_build_draft_nvfp4 V=%u D=%u: %s", V, D, r.message.c_str());
        return false;
    }
    return true;
}

// One draft-head call; returns the token and (when want_margin) the margin. v0.20: `fused` = MTP_DRAFT_V2 single launch.
bool run_draft_head(const DraftHead& h, uint32_t shortlist_n, bool want_margin, bool fit, int32_t* tok, float* margin,
                    bool fused = false) {
    Buf ot = make_buf(16), om = make_buf(16);
    *ot.as<int32_t>() = -7;
    *om.as<float>()   = -12345.0f;
    const Status r    = frame([&](CudaStream& s) {
        return qw4_head_screen_draft_nvfp4(s, h.st, h.x.view(), ot.at(0, 4), shortlist_n,
                                           want_margin ? om.at(0, 4) : BufferView{}, fit, fused);
    });
    if (!r.ok()) {
        chk(false, "qw4_head_screen_draft_nvfp4 V=%u D=%u: %s", h.V, h.D, r.message.c_str());
        return false;
    }
    *tok    = *ot.as<int32_t>();
    *margin = *om.as<float>();
    return want_margin || *margin == -12345.0f; // without out_margin nothing may be written there
}

void prop_v19_draft_margin_gpu() {
    section("13. v0.19 NVFP4 draft head top-2 margin (+ MTP_DRAFT_FAST fit grid): exact top-1, distinct-row runner-up");
    Tally t;
    static const uint32_t kD[] = {64u, 128u, 256u, 2048u};
    static const uint32_t kV[] = {5u, 8u, 9u, 300u, 4100u, 9000u};
    for (uint32_t trial = 0; trial < 36; ++trial) {
        const uint32_t D  = kD[trial % 4u];
        const uint32_t V  = kV[(trial / 4u) % 6u];
        const uint32_t r1 = g_rng.below(V);
        uint32_t       r2 = g_rng.below(V);
        if (r2 == r1) r2 = (r1 + 1u) % V;
        // Same-warp / same-block runner-ups (exercise the in-warp push-down and the block merge) on some trials.
        if ((trial & 3u) == 1u && V > 16u) r2 = (r1 + 1u) % V;
        const float a1 = 3.0f + 0.5f * float(g_rng.below(4)), a2 = a1 - 0.5f - 0.5f * float(g_rng.below(3));
        DraftHead   h;
        if (!build_draft_head(V, D, {{r1, a1}, {r2, a2}}, &h)) return;
        // Plant the runner-up in r1's warp lane for the legacy grid too (row r1 + 8 * grid).
        int32_t tok0 = 0, tok1 = 0, tok2 = 0;
        float   m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, dummy = 0.0f;
        bool    ok = run_draft_head(h, 0u, false, false, &tok0, &dummy) && run_draft_head(h, 0u, true, false, &tok1, &m1) &&
                  run_draft_head(h, 0u, true, true, &tok2, &m2) && run_draft_head(h, 0u, false, true, &tok0, &m0);
        const float want = (a1 - a2) * float(D);
        if (!ok || tok0 != int32_t(r1) || tok1 != int32_t(r1) || tok2 != int32_t(r1)) {
            t.fail("V=%u D=%u: token %d / %d / %d (want %u)", V, D, tok0, tok1, tok2, r1);
        }
        if (!(std::fabs(m1 - want) <= 1e-4f * a1 * float(D))) {
            t.fail("V=%u D=%u r1=%u r2=%u: margin %.6f want %.6f", V, D, r1, r2, double(m1), double(want));
        }
        if (fbits(m1) != fbits(m2)) t.fail("V=%u D=%u: margin legacy grid %.9g != fit grid %.9g", V, D, double(m1), double(m2));
    }
    chk(t.bad == 0, "36 planted (V, D) cases: token BITWISE == top-1-only call (legacy and fit grid), margin == "
                    "(a1 - a2) D within 1e-4 relative, margin BITWISE identical across grids (%zu failures)", t.bad);

    // Exact tie (identical rows) => margin == 0 exactly, lowest id; third distinct peak never the runner-up.
    {
        DraftHead h;
        const uint32_t V = 3000u, D = 256u;
        if (!build_draft_head(V, D, {{2500u, 4.0f}, {700u, 4.0f}, {10u, 3.0f}}, &h)) return;
        int32_t tok = 0;
        float   m   = 1.0f;
        const bool ok = run_draft_head(h, 0u, true, true, &tok, &m);
        chk(ok && tok == 700 && m == 0.0f, "exact tie rows 700 / 2500: token 700 (lowest id), margin 0 exactly (got %d, %g)",
            tok, double(m));
    }
    // Single row (V = 1) => no runner-up => +inf; then the host sanitizer saturates it.
    {
        DraftHead h;
        if (!build_draft_head(1u, 64u, {{0u, 2.0f}}, &h)) return;
        int32_t tok = -1;
        float   m   = 0.0f;
        const bool ok = run_draft_head(h, 0u, true, false, &tok, &m);
        chk(ok && tok == 0 && std::isinf(m) && m > 0.0f && mtp_margin_milli(m) == kMarginCapMilli,
            "V = 1: token 0, margin +inf (no runner-up) -> sanitized to the cap (got %d, %g)", tok, double(m));
    }
    // Shortlist [0, N) U [V - 512, V): the margin is over the scanned rows only (a bigger out-of-shortlist peak is ignored).
    {
        DraftHead h;
        const uint32_t V = 4000u, D = 128u, N = 1000u;
        if (!build_draft_head(V, D, {{2000u, 6.0f}, {V - 3u, 4.0f}, {17u, 3.0f}}, &h)) return;
        int32_t ts = 0, tf = 0;
        float   ms = 0.0f, mf = 0.0f;
        const bool ok = run_draft_head(h, N, true, true, &ts, &ms) && run_draft_head(h, 0u, true, true, &tf, &mf);
        chk(ok && ts == int32_t(V - 3u) && std::fabs(ms - 1.0f * float(D)) <= 1e-4f * 4.0f * float(D) && tf == 2000 &&
                std::fabs(mf - 2.0f * float(D)) <= 1e-4f * 6.0f * float(D),
            "shortlist N=%u: token %d margin %.4f (want %u, %u); full vocab: token %d margin %.4f (want 2000, %u)", N, ts,
            double(ms), V - 3u, D, tf, double(mf), 2u * D);
    }
    // Fit grid: never larger than the legacy grid, never 0; invalid margin views are rejected without launching.
    {
        DraftHead h;
        if (!build_draft_head(40000u, 128u, {{5u, 3.0f}}, &h)) return;
        uint32_t gl = 0, gf = 0, gf2 = 0;
        const bool ok = qw4_head_screen_draft_grid_for_test(h.st, *g_gpu->stream, 0u, false, false, &gl).ok() &&
                        qw4_head_screen_draft_grid_for_test(h.st, *g_gpu->stream, 0u, false, true, &gf).ok() &&
                        qw4_head_screen_draft_grid_for_test(h.st, *g_gpu->stream, 0u, true, true, &gf2).ok();
        chk(ok && gl == kDraftNvfp4MaxBlocks && gf >= 1u && gf <= gl && gf2 >= 1u && gf2 <= gl,
            "V=40000: legacy grid %u (== %u), fit grid top-1 %u / top-2 %u (1 .. legacy, co-resident budget)", gl,
            kDraftNvfp4MaxBlocks, gf, gf2);
        Buf  ot = make_buf(16), om = make_buf(16);
        const Status bad = qw4_head_screen_draft_nvfp4(*g_gpu->stream, h.st, h.x.view(), ot.at(0, 4), 0u, om.at(0, 2), false);
        const Status mis = qw4_head_screen_draft_nvfp4(*g_gpu->stream, h.st, h.x.view(), ot.at(0, 4), 0u, om.at(2, 4), false);
        chk(!bad.ok() && !mis.ok(), "out_margin views of 2 bytes / 2-byte aligned are rejected");
    }
}

// =================================================================================================================
// 14. (v0.19, engine level) T = 0: K = 4, 5 (R = 5, 6 verify on the v0.19 V2 kernels), the confidence controller, the
//     fit-grid draft head / folded tail copy and every v0.19 rollback reproduce `--spec off`; G0 R = 5, 6 at every
//     P_c % kQsaRatio phase.
// =================================================================================================================
void prop_v19_engine() {
    section("14. v0.19 engine: K = 4/5, confidence controller, draft fast path -- T = 0 spec mtp == spec off");
    std::string bundle;
    if (!find_qwen4_bundle(&bundle)) {
        std::printf("  SKIP: no Qwen4 bundle ($STATOR_QWEN4_FIXTURE_DIR/tiny.stator or $STATOR_QWEN4_BUNDLE)\n");
        return;
    }
    constexpr uint32_t                kToks = 48;
    std::vector<std::vector<int32_t>> prompts, ref;
    {
        std::unique_ptr<Qwen4Engine> off;
        const Status                 st = open_engine(bundle, stator::SpecMode::Off, &off);
        if (!st.ok() || !off) {
            chk(false, "spec-off engine create/start: %s", st.message.c_str());
            return;
        }
        const uint32_t vocab = off->config().vocab;
        const int32_t  eos   = off->config().eos_id;
        for (uint32_t len : {9u, 30u, 61u}) prompts.push_back(v18_prompt(len, vocab, eos, false));
        for (uint32_t len : {44u, 90u}) prompts.push_back(v18_prompt(len, vocab, eos, true));
        for (const auto& p : prompts) ref.push_back(run_wave(*off, {p}, {kToks}, false).toks[0]);
        off->stop();
    }
    std::unique_ptr<Qwen4Engine> on;
    {
        const Status st = open_engine(bundle, stator::SpecMode::Mtp, &on, /*max_draft_k=*/7u);
        if (!st.ok() || !on) {
            std::printf("  SKIP: spec-mtp engine unavailable on this bundle (%s)\n", st.message.c_str());
            return;
        }
    }
    for (const char* r56 : {static_cast<const char*>(nullptr), "1"}) {
        EnvGuard rb("STATOR_NO_V19_R56_V18_EXACT", r56);
        bool     g0 = true;
        for (uint32_t phase = 0; phase < 4u; ++phase) {
            for (uint32_t r : {5u, 6u}) {
                DebugForwardOptions o;
                o.greedy_tokens = 4u + phase;
                o.verify_rows   = r;
                DebugForwardResult res;
                const Status       ds   = on->debug_forward(prompts[2], o, &res);
                const bool         same = ds.ok() && !res.verify_logits.empty() &&
                                  res.verify_logits.size() == res.decode_logits.size() &&
                                  std::memcmp(res.verify_logits.data(), res.decode_logits.data(),
                                              res.verify_logits.size() * sizeof(float)) == 0;
                if (!same) std::printf("    ! G0 R=%u phase %u: %s\n", r, phase, ds.ok() ? "verify != decode" : ds.message.c_str());
                g0 = g0 && same;
            }
        }
        chk(g0, "G0 (STATOR_NO_V19_R56_V18_EXACT %s): R = 5, 6 verify logits == R = 1 decode logits bitwise at P_c %% 4 = 0..3",
            r56 ? "=1" : "unset");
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
    for (const char* cyc : {"5", "4", "45", "54321", "15"}) {
        for (const char* fast : {static_cast<const char*>(nullptr), "1"}) {
            EnvGuard kc("STATOR_TEST_V18_MTP_K_CYCLE", cyc);
            EnvGuard df("STATOR_NO_V19_MTP_DRAFT_FAST", fast);
            char     tag[96];
            std::snprintf(tag, sizeof(tag), "K-cycle %s, draft fast %s", cyc, fast ? "off" : "on");
            chk(all_eq(tag), "%s: T=0 tokens == spec off for every prompt", tag);
        }
    }
    {
        EnvGuard kc("STATOR_TEST_V18_MTP_K_CYCLE", "5");
        EnvGuard rb("STATOR_NO_V19_R56_V18_EXACT", "1");
        chk(all_eq("K=5 R56 rollback"), "K-cycle 5 + STATOR_NO_V19_R56_V18_EXACT=1 (v16<8> verify): T=0 tokens == spec off");
    }
    {
        EnvGuard kc("STATOR_TEST_V18_MTP_K_CYCLE", "5");
        EnvGuard cg("STATOR_NO_V18_MTP_CHAIN_GRAPH", "1");
        chk(all_eq("K=5 per-step drafts"), "K-cycle 5 + per-step draft graphs (margins per step): T=0 tokens == spec off");
    }
    EnvGuard kc("STATOR_TEST_V18_MTP_K_CYCLE", nullptr);
    EnvGuard k7("STATOR_NO_V20_MTP_K7", "1"); // the v0.19 ceiling 5 (v0.20's ceiling 7 is covered by property 18)
    chk(all_eq("confidence controller"), "v0.19 per-request confidence controller (default, ceiling 5): T=0 == spec off");
    {
        EnvGuard ab("STATOR_NO_V08_MTP_AUTO_BATCH", "1");
        const Wave w4 = run_wave(*on, {prompts[0], prompts[1], prompts[2], prompts[3]}, {kToks, kToks, kToks, kToks}, true);
        chk(all_match(w4, {ref[0], ref[1], ref[2], ref[3]}, {kToks, kToks, kToks, kToks}),
            "confidence controller + c=4 staggered serial spec_step: T=0 tokens == spec off");
    }
    {
        EnvGuard cd("STATOR_NO_V19_MTP_CONF_DEPTH", "1");
        chk(all_eq("conf rollback"), "STATOR_NO_V19_MTP_CONF_DEPTH=1 (v0.18 K3 controller): T=0 tokens == spec off");
        EnvGuard df("STATOR_NO_V19_MTP_DRAFT_FAST", "1");
        EnvGuard rb("STATOR_NO_V19_R56_V18_EXACT", "1");
        chk(all_eq("all v0.19 rollbacks"), "all three v0.19 rollbacks: T=0 tokens == spec off");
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

// =================================================================================================================
// v0.20 (R78_V18_EXACT / MTP_CONF_K7 / MTP_DRAFT_V2)
// =================================================================================================================
namespace nv20 = ::stator::qwen4::nvfp4;

// 15. (pure CPU) the three v0.20 rollback toggles are live, independent std::getenv reads; fused-head GraphKey bit;
//     per-R V2 eligibility (each flag owns its rows); rows 7..8 SMEM budget; depth bound R = K + 1 <= 8.
void prop_v20_env() {
    section("15. v0.20 rollback toggles (MTP_K7 / MTP_DRAFT_V2 / R78_V18_EXACT) are live; fused-head key bit; V2 rows");
    bool ok = true;
    {
        EnvGuard k("STATOR_NO_V20_MTP_K7", nullptr);
        EnvGuard d("STATOR_NO_V20_MTP_DRAFT_V2", nullptr);
        EnvGuard r(nv20::kR78V18ExactDisableEnv, nullptr);
        ok = ok && mtp_k7_v20_enabled() && mtp_draft_v2_v20_enabled() && nv20::r78_v18_exact_enabled();
        EnvGuard k1("STATOR_NO_V20_MTP_K7", "1");
        ok = ok && !mtp_k7_v20_enabled() && mtp_draft_v2_v20_enabled() && nv20::r78_v18_exact_enabled();
        EnvGuard d1("STATOR_NO_V20_MTP_DRAFT_V2", "yes");
        ok = ok && !mtp_k7_v20_enabled() && !mtp_draft_v2_v20_enabled() && nv20::r78_v18_exact_enabled();
        EnvGuard r1(nv20::kR78V18ExactDisableEnv, "1");
        ok = ok && !mtp_k7_v20_enabled() && !mtp_draft_v2_v20_enabled() && !nv20::r78_v18_exact_enabled();
        EnvGuard k0("STATOR_NO_V20_MTP_K7", "0");
        EnvGuard d0("STATOR_NO_V20_MTP_DRAFT_V2", "0");
        EnvGuard r0(nv20::kR78V18ExactDisableEnv, "0");
        ok = ok && mtp_k7_v20_enabled() && mtp_draft_v2_v20_enabled() && nv20::r78_v18_exact_enabled();
    }
    chk(ok, "STATOR_NO_V20_{MTP_K7,MTP_DRAFT_V2,R78_V18_EXACT}: unset / 0 => on, 1 / yes => rollback, independent, per call");
    const uint32_t fh     = kMtpDraftFlagFusedHead;
    const uint32_t old[4] = {kMtpDraftFlagMargin, kMtpDraftFlagFitGrid, kMtpDraftFlagFoldTail, 0x0Fu};
    bool           disj   = fh != 0u && (fh & (fh - 1u)) == 0u;
    for (uint32_t i = 0; i < 4u; ++i) {
        disj = disj && (old[i] & fh) == 0u;
    }
    chk(disj, "v0.20 fused-head GraphKey bit 0x%02X: one bit, disjoint from the v0.9 bits 0..3 and the v0.19 margin / fit / "
              "fold-tail bits", fh);
    bool rows_ok = true;
    for (uint32_t R = 0; R <= 9u; ++R) {
        for (uint32_t m = 0; m < 4u; ++m) {
            const bool r56  = (m & 1u) != 0u;
            const bool r78  = (m & 2u) != 0u;
            const bool want = R >= 1u && (R <= 4u || (R <= 6u && r56) || (R >= 7u && R <= 8u && r78));
            rows_ok         = rows_ok && nv20::detail::nvfp4_v2_rows_ok(R, r56, r78) == want;
        }
        const uint32_t c64 = nv20::detail::nvfp4_v2_smem_cap(R, 65536u);
        rows_ok = rows_ok && (R <= 6u ? c64 == 65536u : c64 + 2048u <= 49152u) &&
                  nv20::detail::nvfp4_v2_smem_cap(R, 30000u) == 30000u;
    }
    chk(rows_ok && kMaxAdaptiveKV20 == 7u && kMaxAdaptiveKV20 + 1u <= stator::kMaxTokensPerStep &&
            kMaxAdaptiveKV20 <= kMaxMtpK,
        "V2 rows 1..4 always, 5..6 iff R56, 7..8 iff R78 (each flag owns its rows, never R = 0 / 9); rows 7..8 staging + "
        "static SMEM <= 49152 B (rows 1..6 cap untouched); adaptive K <= %u => verify R <= %u",
        kMaxAdaptiveKV20, stator::kMaxTokensPerStep);
}

// The v0.19 confidence controller (pre-v0.20 AdaptiveConfKTracker::observe, rule for rule) as the reference for the
// STATOR_NO_V20_MTP_K7 / normal-entropy BITWISE checks. Ceiling clamped to kMaxAdaptiveK = 5 like v0.19's configure().
struct V19ConfRef {
    using CT = AdaptiveConfKTracker;
    uint32_t ceiling = 0, k = 0, n = 0, m = 0, m_obs = 0, streak = 0, hold = 0;
    int32_t  p       = CT::kInitQ16;

    explicit V19ConfRef(uint32_t c) {
        ceiling = c == 0u ? 0u : std::min(c, kMaxAdaptiveK);
        k       = std::min(CT::kBaseK, ceiling);
    }
    void observe(uint32_t accepted, uint32_t drafted, uint32_t margin_milli, bool valid) {
        if (ceiling == 0u || drafted == 0u) {
            return;
        }
        const uint32_t acc = std::min(accepted, drafted);
        for (uint32_t i = 0; i < acc; ++i) {
            p += (CT::kOne - p) / (int32_t{1} << CT::kAlphaShift);
        }
        if (acc < drafted) {
            p += (0 - p) / (int32_t{1} << CT::kAlphaShift);
        }
        n                 = n == 0xFFFFFFFFu ? n : n + 1u;
        const uint32_t mm = std::min(margin_milli, kMarginCapMilli);
        if (valid) {
            const int32_t cur = static_cast<int32_t>(m);
            m     = static_cast<uint32_t>(cur + (static_cast<int32_t>(mm) - cur) / (int32_t{1} << CT::kMarginShift));
            m_obs = m_obs == 0xFFFFFFFFu ? m_obs : m_obs + 1u;
        }
        const bool strong_full = valid && acc == drafted && drafted == k && mm >= CT::kStrongMilli;
        streak                 = strong_full ? (streak == 0xFFFFFFFFu ? streak : streak + 1u) : 0u;
        if (hold > 0u) {
            --hold;
        }
        uint32_t nk = k;
        if (k >= 4u && (p <= CT::kDemoteQ16[k] || acc + 2u <= drafted || (m_obs > 0u && m < CT::kWeakMilli))) {
            nk = k - 1u;
        } else if (k == 3u && p <= CT::kDemoteQ16[3]) {
            nk = 2u;
        } else if (k == 2u && n >= CT::kMinObs && p <= CT::kLowDemoteQ16) {
            nk = 1u;
        } else if (k == 1u && ceiling >= 2u && p >= CT::kLowPromoteQ16) {
            nk = 2u;
        } else if (k == 2u && ceiling >= 3u && hold == 0u && p >= CT::kPromoteQ16[2] &&
                   (n >= CT::kMinObs || streak >= CT::kPromoteStreak)) {
            nk = 3u;
        } else if (k >= 3u && k < ceiling && hold == 0u && streak >= CT::kPromoteStreak && p >= CT::kPromoteQ16[k] &&
                   m >= CT::kStrongMilli) {
            nk = k + 1u;
        }
        if (nk != k) {
            if (nk < k) {
                hold = CT::kHoldSteps;
            }
            k      = nk;
            streak = 0;
        }
    }
};

bool v20_eq_ref(const AdaptiveConfKTracker& a, const V19ConfRef& r) {
    return a.current_k() == r.k && a.p_ema_q16() == r.p && a.margin_ema_milli() == r.m && a.n_obs() == r.n &&
           a.margin_obs() == r.m_obs && a.streak() == r.streak && a.hold() == r.hold;
}

// One random step (same generator shape as property 12b); `deep_ok` = false keeps every margin < kDeepMilli.
void v20_rand_step(uint32_t cur_k, uint32_t s, uint32_t bias, uint32_t mode, bool deep_ok, uint32_t* acc, uint32_t* ran,
                   uint32_t* mm, bool* valid) {
    *ran = (s & 1u) == 0u ? std::max(1u, cur_k) : 1u + g_rng.below(kMaxAdaptiveKV20);
    *acc = 0;
    while (*acc < *ran && g_rng.below(100) < bias) {
        ++*acc;
    }
    *valid = mode == 1u || (mode == 2u && g_rng.below(2) == 0u);
    if (deep_ok) {
        const uint32_t r4 = g_rng.below(4);
        *mm = r4 == 0u ? g_rng.below(kMarginCapMilli + 4000u) : (r4 == 1u ? 8000u + g_rng.below(8000u) : 1500u + g_rng.below(3000u));
    } else {
        *mm = g_rng.below(AdaptiveConfKTracker::kDeepMilli); // < 8.0 logits: never a deep step
    }
}

// 15b. (pure CPU) v0.20 MTP_CONF_K7 controller: ceiling 7; K = 6, 7 only after kDeepPromoteStreak consecutive deep
//      (>= kDeepMilli) full accepts; instant demotion from K >= 6 on a rejection / missing / weak margin; normal-entropy
//      histories and the STATOR_NO_V20_MTP_K7 rollback are BITWISE the v0.19 controller.
void prop_v20_conf_tracker() {
    section("15b. v0.20 MTP_CONF_K7: ceiling 7, deep-margin streak gates K = 6, 7, instant deep demotion, K7 rollback");
    using CT = AdaptiveConfKTracker;
    EnvGuard                ev_rb("STATOR_NO_V21_MTP_EV_DEPTH", "1");
    EnvGuard                k7("STATOR_NO_V20_MTP_K7", nullptr);
    const Qwen4MtpOptimizer adapt7 = make_opt(7u, true, MtpEnvK::Kind::Unset, 0u);
    const Qwen4MtpOptimizer adapt6 = make_opt(6u, true, MtpEnvK::Kind::Unset, 0u);
    const Qwen4MtpOptimizer adapt4 = make_opt(4u, true, MtpEnvK::Kind::Invalid, 0u);
    const Qwen4MtpOptimizer pinned = make_opt(7u, true, MtpEnvK::Kind::Fixed, 6u);
    chk(adapt7.conf_ceiling() == 7u && adapt6.conf_ceiling() == 6u && adapt4.conf_ceiling() == 4u &&
            pinned.conf_ceiling() == 0u && CT(adapt7.conf_ceiling()).ceiling() == 7u && CT(8u).ceiling() == 7u &&
            CT(7u).current_k() == CT::kBaseK,
        "default ceiling = min(7, engine depth) (%u / %u / %u), MTP_K pin -> 0; tracker clamps to 7 and starts at K = 2",
        adapt7.conf_ceiling(), adapt6.conf_ceiling(), adapt4.conf_ceiling());

    // (a) Normal entropy (no step margin >= 8.0 logits), ceiling 1..8: K <= 5 and the whole state is the v0.19 one.
    {
        Tally t;
        for (uint32_t trial = 0; trial < 300; ++trial) {
            const uint32_t ceil_in = 1u + g_rng.below(8);
            const uint32_t bias    = 50u + g_rng.below(51);
            const uint32_t mode    = g_rng.below(3);
            CT             a(ceil_in);
            V19ConfRef     ref(ceil_in);
            for (uint32_t s = 0; s < 160; ++s) {
                uint32_t acc = 0, ran = 0, mm = 0;
                bool     valid = false;
                v20_rand_step(a.current_k(), s, bias, mode, false, &acc, &ran, &mm, &valid);
                a.observe(acc, ran, mm, valid);
                ref.observe(acc, ran, mm, valid);
                if (a.current_k() > kMaxAdaptiveK || a.deep_streak() != 0u || !v20_eq_ref(a, ref)) {
                    t.fail("trial %u step %u (ceiling %u): K %u deep %u vs v0.19 K %u (state %s)", trial, s, ceil_in,
                           a.current_k(), a.deep_streak(), ref.k, v20_eq_ref(a, ref) ? "equal" : "DIFFERS");
                    break;
                }
            }
        }
        chk(t.bad == 0, "300 random histories (ceiling 1..8) with every margin < 8.0 logits: K <= 5, deep streak 0, and "
                        "K / p / m / n / m_obs / streak / hold BITWISE == the v0.19 controller (%zu failures)", t.bad);
    }
    CT       norm(adapt7.conf_ceiling());
    uint32_t norm_max = 0;
    for (uint32_t s = 0; s < 300; ++s) {
        norm.observe(norm.current_k(), norm.current_k(), CT::kStrongMilli + g_rng.below(CT::kDeepMilli - CT::kStrongMilli),
                     true);
        norm_max = std::max(norm_max, norm.current_k());
    }
    chk(norm_max == kMaxAdaptiveK && norm.current_k() == kMaxAdaptiveK,
        "300 full-accept steps at strong-but-not-deep margins [2.0, 8.0) logits: K reaches 5 and never exceeds 5 (max %u)",
        norm_max);
    // Deep margins with one rejection per step, and deep streaks interrupted every third step: never above 5.
    CT       rej(7u), intr(7u);
    uint32_t rej_max = 0, intr_max = 0;
    for (uint32_t s = 0; s < 300; ++s) {
        const uint32_t kr = rej.current_k();
        rej.observe(kr - 1u, kr, 12000u, true);
        rej_max        = std::max(rej_max, rej.current_k());
        const uint32_t ki = intr.current_k();
        intr.observe(ki, ki, (s % 3u) == 2u ? 3000u : 12000u, true);
        intr_max = std::max(intr_max, intr.current_k());
    }
    chk(rej_max <= kMaxAdaptiveK && intr_max == kMaxAdaptiveK,
        "12.0-logit margins with one rejected draft per step: K <= 5 (max %u); deep streaks of 2 broken by a 3.0-logit "
        "step: K stops at 5 (max %u)", rej_max, intr_max);

    // (b) Sustained deep confidence: 2 -> ... -> 5 -> 6 -> 7, one level per step, >= kDeepPromoteStreak steps at 5 and 6.
    CT       deep(adapt7.conf_ceiling());
    uint32_t steps = 0, at5 = 0, at6 = 0;
    bool     path = true;
    for (; steps < 128u && deep.current_k() < kMaxAdaptiveKV20; ++steps) {
        const uint32_t kb = deep.current_k();
        if (kb == 5u) {
            ++at5;
        }
        if (kb == 6u) {
            ++at6;
        }
        const CT pre = deep;
        deep.observe(kb, kb, 12000u, true);
        const uint32_t ka = deep.current_k();
        path              = path && (ka == kb || ka == kb + 1u);
        if (ka > kb && ka >= CT::kDeepMinK && pre.deep_streak() + 1u < CT::kDeepPromoteStreak) {
            path = false;
        }
    }
    chk(deep.current_k() == 7u && path && at5 >= CT::kDeepPromoteStreak && at6 >= CT::kDeepPromoteStreak && steps <= 40u,
        "full accept + 12.0-logit margins: K climbs to 7 one level at a time in %u steps (<= 40), %u steps at K = 5 and %u "
        "at K = 6 (>= %u consecutive deep steps each)", steps, at5, at6, CT::kDeepPromoteStreak);
    CT top = deep;
    for (uint32_t s = 0; s < 64; ++s) {
        top.observe(7u, 7u, kMarginCapMilli, true);
    }
    CT stay = deep;
    stay.observe(7u, 7u, CT::kDeepWeakMilli, true);
    chk(top.current_k() == 7u && stay.current_k() == 7u,
        "K = 7 is the ceiling (64 perfect steps stay at 7); a full accept at exactly kDeepWeakMilli keeps K = 7");

    // (c) Instant demotion from K >= 6 (one level, arms the hold, clears the deep streak).
    CT d_rej = deep, d_low = deep, d_inv = deep;
    d_rej.observe(6u, 7u, 12000u, true);
    d_low.observe(7u, 7u, CT::kDeepWeakMilli - 1u, true);
    d_inv.observe(7u, 7u, 12000u, false);
    bool dem = true;
    for (const CT* c : {&d_rej, &d_low, &d_inv}) {
        dem = dem && c->current_k() == 6u && c->hold() == CT::kHoldSteps && c->deep_streak() == 0u && c->streak() == 0u;
    }
    CT d6_rej = d_rej, d6_low = d_rej, d6_inv = d_rej;
    d6_rej.observe(5u, 6u, 12000u, true);
    d6_low.observe(6u, 6u, CT::kDeepWeakMilli - 1u, true);
    d6_inv.observe(6u, 6u, 12000u, false);
    dem = dem && d6_rej.current_k() == 5u && d6_low.current_k() == 5u && d6_inv.current_k() == 5u;
    chk(dem, "K = 7 -> 6 and K = 6 -> 5 at once on one rejected draft / a < 4.0-logit margin / no valid margin (hold %u, "
             "deep streak cleared)", CT::kHoldSteps);
    // Hysteresis: after 7 -> 6, perfect deep steps cannot re-promote before the hold expires.
    CT       hy = d_rej;
    uint32_t hy_steps = 0;
    while (hy.current_k() == 6u && hy_steps < 64u) {
        hy.observe(6u, 6u, 12000u, true);
        ++hy_steps;
    }
    chk(hy.current_k() == 7u && hy_steps >= CT::kHoldSteps,
        "after 7 -> 6, re-promotion to 7 only after %u >= %u perfect deep steps", hy_steps, CT::kHoldSteps);

    // (d) Rollback STATOR_NO_V20_MTP_K7=1 (live): ceiling back to 5, a running K = 7 request is capped at once, and every
    //     history (deep margins included) is BITWISE the v0.19 controller.
    {
        EnvGuard                rb("STATOR_NO_V20_MTP_K7", "1");
        const Qwen4MtpOptimizer r7   = make_opt(7u, true, MtpEnvK::Kind::Unset, 0u);
        bool                    live = adapt7.conf_ceiling() == 5u && r7.conf_ceiling() == 5u &&
                    adapt6.conf_ceiling() == 5u && adapt4.conf_ceiling() == 4u;
        for (uint32_t cap = 0; cap <= kMaxMtpK; ++cap) {
            live = live && adapt7.select_k_conf(cap, deep) == std::min(5u, cap);
        }
        CT       capped(r7.conf_ceiling());
        uint32_t cap_max = 0;
        for (uint32_t s = 0; s < 200; ++s) {
            capped.observe(capped.current_k(), capped.current_k(), 12000u, true);
            cap_max = std::max(cap_max, capped.current_k());
        }
        chk(live && capped.ceiling() == 5u && cap_max == 5u,
            "STATOR_NO_V20_MTP_K7=1: conf_ceiling() 5 / 5 / 4 (live), a request already at K = 7 gets select_k_conf <= "
            "min(5, cap) for every cap, sustained 12.0-logit perfect steps stop at K = 5 (max %u)", cap_max);
        Tally t;
        for (uint32_t trial = 0; trial < 300; ++trial) {
            const uint32_t ceil_in = std::min(1u + g_rng.below(8), r7.conf_ceiling());
            const uint32_t bias    = 50u + g_rng.below(51);
            const uint32_t mode    = g_rng.below(3);
            CT             a(ceil_in);
            V19ConfRef     ref(ceil_in);
            for (uint32_t s = 0; s < 160; ++s) {
                uint32_t acc = 0, ran = 0, mm = 0;
                bool     valid = false;
                v20_rand_step(a.current_k(), s, bias, mode, true, &acc, &ran, &mm, &valid);
                a.observe(acc, ran, mm, valid);
                ref.observe(acc, ran, mm, valid);
                if (!v20_eq_ref(a, ref)) {
                    t.fail("rollback trial %u step %u (ceiling %u): K %u vs v0.19 K %u", trial, s, ceil_in, a.current_k(),
                           ref.k);
                    break;
                }
            }
        }
        chk(t.bad == 0, "rollback ceilings (<= 5) x 300 random histories incl. deep margins: BITWISE == the v0.19 "
                        "controller step for step (%zu failures)", t.bad);
    }
    bool back = adapt7.conf_ceiling() == 7u;
    for (uint32_t cap = 0; cap <= kMaxMtpK; ++cap) {
        back = back && adapt7.select_k_conf(cap, deep) == std::min(7u, cap);
    }
    chk(back, "flag cleared again: conf_ceiling() == 7 and the K = 7 request gets select_k_conf == min(7, cap)");
}

// ---- 17. (GPU) G0 R = 7, 8 on the v0.20 V2 / zero-predicate exact kernels ----------------------------------------
// Live per-launch rollback toggle (the launchers re-read it on every call: no EnvGuard settle delay needed).
void v20_flag(const char* name, bool on) {
    if (on) {
        ::setenv(name, "1", 1);
    } else {
        ::unsetenv(name);
    }
}

// BF16 activation: mostly U(-2, 2), 1 / 16 edge values (+-0, subnormals, min normal, +-65536, +-1).
uint16_t v20_bf16() {
    static const uint16_t kEdge[10] = {0x0000u, 0x8000u, 0x0001u, 0x8001u, 0x0080u,
                                       0x8080u, 0x4780u, 0xC780u, 0x3F80u, 0xBF80u};
    return g_rng.below(16) == 0u ? kEdge[g_rng.below(10)] : f2bf(uni(-2.0f, 2.0f));
}

// E4M3 block scale: 2^-3 .. ~2^3 (1 / 8 negative), 1 / 32 edges (+-0, subnormals, 448, -448); never NaN 0x7F / 0xFF.
uint8_t v20_e4m3() {
    static const uint8_t kEdge[7] = {0x00u, 0x80u, 0x01u, 0x07u, 0x08u, 0x7Eu, 0xFEu};
    if (g_rng.below(32) == 0u) {
        return kEdge[g_rng.below(7)];
    }
    const uint8_t b = static_cast<uint8_t>(0x20u + g_rng.below(0x30u));
    return g_rng.below(8) == 0u ? static_cast<uint8_t>(b | 0x80u) : b;
}

std::vector<uint8_t> v20_bytes(uint64_t n, bool scales) {
    std::vector<uint8_t> v(static_cast<size_t>(n));
    for (uint8_t& b : v) {
        b = scales ? v20_e4m3() : static_cast<uint8_t>(g_rng.u32()); // any E2M1 nibble (incl. code 8 = -0)
    }
    return v;
}

std::vector<uint16_t> v20_acts(uint64_t n) {
    std::vector<uint16_t> v(static_cast<size_t>(n));
    for (uint16_t& e : v) {
        e = v20_bf16();
    }
    return v;
}

struct V20Gemv {
    uint32_t n, k, xs, ys;
    bool     f32, st_ptr;
};

// Dense G0: rows r of an R = 7 / 8 nvfp4_gemv_exact call == the R = 1 call on x row r, BITWISE, with
// STATOR_NO_V20_R78_V18_EXACT unset (V2 / <R, true>) and = 1 (<8, false>), and the two R-row outputs identical.
// Returns whether the shape is V2-eligible (L <= 32; s_block 4-byte aligned by construction).
bool v20_gemv_case(const V20Gemv& c, Tally& t) {
    const uint32_t L    = nv20::detail::nvfp4_v16_lanes(c.n, c.k);
    const bool     elig = nv20::detail::nvfp4_v18_lanes_ok(L);
    const Buf      w    = buf_from(v20_bytes(uint64_t(c.n) * (c.k / 2u), false));
    const Buf      sb   = buf_from(v20_bytes(uint64_t(c.n) * (c.k / 16u), true));
    const Buf      x    = buf_from(v20_acts(uint64_t(QW4_MAX_ROWS) * c.xs));
    const float    ts   = uni(0.03f, 2.0f);
    const Buf      stn  = buf_from(std::vector<float>{ts});
    const uint64_t esz  = c.f32 ? 4u : 2u;
    const uint64_t rowb = uint64_t(c.n) * esz;
    auto run = [&](uint32_t r0, uint32_t R, const Buf& y) {
        nv20::Nvfp4GemvArgs a;
        a.x            = x.at(uint64_t(r0) * c.xs * 2u, (uint64_t(R - 1u) * c.xs + c.k) * 2u);
        a.w            = w.at(0, uint64_t(c.n) * (c.k / 2u));
        a.s_block      = sb.at(0, uint64_t(c.n) * (c.k / 16u));
        a.s_tensor     = c.st_ptr ? stn.at(0, 4u) : BufferView{};
        a.tensor_scale = ts;
        a.y            = y.at(0, (uint64_t(R - 1u) * c.ys + c.n) * esz);
        a.rows         = R;
        a.n            = c.n;
        a.k            = c.k;
        a.x_stride     = c.xs;
        a.y_stride     = c.ys;
        a.out_f32      = c.f32;
        return frame([&](CudaStream& s) { return nv20::nvfp4_gemv_exact(s, a); });
    };
    v20_flag(nv20::kR78V18ExactDisableEnv, false);
    std::vector<std::vector<uint8_t>> y1;
    for (uint32_t r = 0; r < QW4_MAX_ROWS; ++r) {
        const Buf    y  = make_buf(rowb);
        const Status st = run(r, 1u, y);
        if (!st.ok()) {
            t.fail("n=%u k=%u: R = 1 row %u: %s", c.n, c.k, r, st.message.c_str());
            return elig;
        }
        y1.emplace_back(y.h(), y.h() + rowb);
    }
    for (uint32_t R : {7u, 8u}) {
        const uint64_t       bytes = (uint64_t(R - 1u) * c.ys + c.n) * esz;
        std::vector<uint8_t> on_img;
        for (uint32_t off = 0; off < 2u; ++off) {
            const Buf y = make_buf(bytes);
            v20_flag(nv20::kR78V18ExactDisableEnv, off == 1u);
            const Status st = run(0u, R, y);
            v20_flag(nv20::kR78V18ExactDisableEnv, false);
            if (!st.ok()) {
                t.fail("n=%u k=%u R=%u (R78 %s): %s", c.n, c.k, R, off ? "off" : "on", st.message.c_str());
                continue;
            }
            for (uint32_t r = 0; r < R; ++r) {
                if (std::memcmp(y.h() + uint64_t(r) * c.ys * esz, y1[r].data(), size_t(rowb)) != 0) {
                    t.fail("n=%u k=%u L=%u xs=%u ys=%u %s R=%u (R78 %s): row %u != R = 1 (G0)", c.n, c.k, L, c.xs, c.ys,
                           c.f32 ? "F32" : "BF16", R, off ? "off" : "on", r);
                    break;
                }
            }
            if (off == 0u) {
                on_img = image(y);
            } else if (on_img.size() != size_t(y.bytes()) || std::memcmp(on_img.data(), y.h(), on_img.size()) != 0) {
                t.fail("n=%u k=%u R=%u: R78 on != STATOR_NO_V20_R78_V18_EXACT=1 (whole y)", c.n, c.k, R);
            }
        }
    }
    ++t.seen;
    return elig;
}

// Routed-expert G0: gate_up h[r] and down y[r] of R = 7 / 8 calls == the R = 1 calls on row r (own ids / weights /
// union), BITWISE, R78 on and off, on == off. `hot` routes every row into topk + 1 experts (heavy cross-row sharing).
bool v20_moe_case(uint32_t E, uint32_t topk, uint32_t D, uint32_t I, uint32_t xs, bool hot, Tally& t) {
    const uint32_t Lg   = nv20::detail::nvfp4_v16_moe_gate_up_lanes(I, D, true);
    const uint32_t Ld   = nv20::detail::nvfp4_v16_moe_down_lanes(D, I, true);
    const bool     elig = nv20::detail::nvfp4_v18_lanes_ok(Lg) || nv20::detail::nvfp4_v18_lanes_ok(Ld);
    const uint64_t gq = uint64_t(E) * I * (D / 2u), gs = uint64_t(E) * I * (D / 16u);
    const uint64_t dq = uint64_t(E) * D * (I / 2u), ds = uint64_t(E) * D * (I / 16u);
    const Buf      wg = buf_from(v20_bytes(gq, false)), sg = buf_from(v20_bytes(gs, true));
    const Buf      wu = buf_from(v20_bytes(gq, false)), su = buf_from(v20_bytes(gs, true));
    const Buf      wd = buf_from(v20_bytes(dq, false)), sd = buf_from(v20_bytes(ds, true));
    const Buf      tg = buf_from(rf32(E, 0.03f, 2.0f)), tu = buf_from(rf32(E, 0.03f, 2.0f));
    const Buf      td = buf_from(rf32(E, 0.03f, 2.0f));
    nv20::Nvfp4ExpertWeights ew;
    ew.w_gate        = wg.at(0, gq);
    ew.s_gate_block  = sg.at(0, gs);
    ew.s_gate_tensor = tg.at(0, uint64_t(E) * 4u);
    ew.w_up          = wu.at(0, gq);
    ew.s_up_block    = su.at(0, gs);
    ew.s_up_tensor   = tu.at(0, uint64_t(E) * 4u);
    ew.w_down        = wd.at(0, dq);
    ew.s_down_block  = sd.at(0, ds);
    ew.s_down_tensor = td.at(0, uint64_t(E) * 4u);
    ew.n_experts     = E;
    ew.d_model       = D;
    ew.d_ff          = I;
    // Router output: topk distinct experts per row (from topk + 1 experts when hot), BF16 weights in (0, 1).
    std::vector<int32_t>  ids(size_t(QW4_MAX_ROWS) * topk);
    std::vector<uint16_t> wts(size_t(QW4_MAX_ROWS) * topk);
    for (uint32_t r = 0; r < QW4_MAX_ROWS; ++r) {
        const uint32_t pool = hot ? std::min(E, topk + 1u) : E;
        for (uint32_t s = 0; s < topk; ++s) {
            const auto b = ids.begin() + std::ptrdiff_t(size_t(r) * topk);
            int32_t    e = 0;
            do {
                e = static_cast<int32_t>(g_rng.below(pool));
            } while (std::find(b, b + std::ptrdiff_t(s), e) != b + std::ptrdiff_t(s));
            ids[size_t(r) * topk + s] = e;
            wts[size_t(r) * topk + s] = f2bf(uni(0.01f, 1.0f));
        }
    }
    const Buf      x    = buf_from(v20_acts(uint64_t(QW4_MAX_ROWS) * xs));
    const Buf      hsrc = buf_from(v20_acts(uint64_t(QW4_MAX_ROWS) * topk * I));
    const uint64_t hrow = uint64_t(topk) * I * 2u, yrow = uint64_t(topk) * D * 2u;
    // Rows [r0, r0 + R): fresh ids / weights / union buffers (host union, first-appearance order, -1 padded).
    auto call = [&](bool gate_up, uint32_t r0, uint32_t R, const Buf& out) {
        const size_t         b0 = size_t(r0) * topk, b1 = size_t(r0 + R) * topk;
        std::vector<int32_t> uni_ids;
        for (size_t i = b0; i < b1; ++i) {
            if (std::find(uni_ids.begin(), uni_ids.end(), ids[i]) == uni_ids.end()) {
                uni_ids.push_back(ids[i]);
            }
        }
        const std::vector<uint32_t> cnt = {static_cast<uint32_t>(uni_ids.size())};
        uni_ids.resize(b1 - b0, -1);
        const Buf idb = buf_from(std::vector<int32_t>(ids.begin() + std::ptrdiff_t(b0), ids.begin() + std::ptrdiff_t(b1)));
        const Buf wb  = buf_from(std::vector<uint16_t>(wts.begin() + std::ptrdiff_t(b0), wts.begin() + std::ptrdiff_t(b1)));
        const Buf ub  = buf_from(uni_ids), cb = buf_from(cnt);
        const uint64_t P = uint64_t(R) * topk;
        return frame([&](CudaStream& s) {
            if (gate_up) {
                nv20::Nvfp4MoeGateUpArgs a;
                a.x           = x.at(uint64_t(r0) * xs * 2u, (uint64_t(R - 1u) * xs + D) * 2u);
                a.ids         = idb.at(0, P * 4u);
                a.union_ids   = ub.at(0, P * 4u);
                a.union_count = cb.at(0, 4u);
                a.h           = out.at(0, P * I * 2u);
                a.ew          = ew;
                a.rows        = R;
                a.top_k       = topk;
                a.x_stride    = xs;
                return nv20::nvfp4_moe_gate_up_exact(s, a);
            }
            nv20::Nvfp4MoeDownArgs a;
            a.h           = hsrc.at(uint64_t(r0) * hrow, P * I * 2u);
            a.ids         = idb.at(0, P * 4u);
            a.weights     = wb.at(0, P * 2u);
            a.union_ids   = ub.at(0, P * 4u);
            a.union_count = cb.at(0, 4u);
            a.y           = out.at(0, P * D * 2u);
            a.ew          = ew;
            a.rows        = R;
            a.top_k       = topk;
            return nv20::nvfp4_moe_down_exact(s, a);
        });
    };
    v20_flag(nv20::kR78V18ExactDisableEnv, false);
    for (uint32_t op = 0; op < 2u; ++op) {
        const bool     gu  = op == 0u;
        const uint64_t row = gu ? hrow : yrow;
        const char*    nm  = gu ? "gate_up" : "down";
        std::vector<std::vector<uint8_t>> ref;
        for (uint32_t r = 0; r < QW4_MAX_ROWS; ++r) {
            const Buf    o  = make_buf(row);
            const Status st = call(gu, r, 1u, o);
            if (!st.ok()) {
                t.fail("E=%u k=%u D=%u I=%u %s R = 1 row %u: %s", E, topk, D, I, nm, r, st.message.c_str());
                return elig;
            }
            ref.emplace_back(o.h(), o.h() + row);
        }
        for (uint32_t R : {7u, 8u}) {
            std::vector<uint8_t> on_img;
            for (uint32_t off = 0; off < 2u; ++off) {
                const Buf o = make_buf(uint64_t(R) * row);
                v20_flag(nv20::kR78V18ExactDisableEnv, off == 1u);
                const Status st = call(gu, 0u, R, o);
                v20_flag(nv20::kR78V18ExactDisableEnv, false);
                if (!st.ok()) {
                    t.fail("E=%u k=%u D=%u I=%u %s R=%u (R78 %s): %s", E, topk, D, I, nm, R, off ? "off" : "on",
                           st.message.c_str());
                    continue;
                }
                for (uint32_t r = 0; r < R; ++r) {
                    if (std::memcmp(o.h() + uint64_t(r) * row, ref[r].data(), size_t(row)) != 0) {
                        t.fail("E=%u k=%u D=%u I=%u xs=%u%s %s (L %u / %u) R=%u (R78 %s): row %u != R = 1 (G0)", E, topk, D,
                               I, xs, hot ? " hot" : "", nm, Lg, Ld, R, off ? "off" : "on", r);
                        break;
                    }
                }
                if (off == 0u) {
                    on_img = image(o);
                } else if (on_img.size() != size_t(o.bytes()) || std::memcmp(on_img.data(), o.h(), on_img.size()) != 0) {
                    t.fail("E=%u k=%u D=%u I=%u %s R=%u: R78 on != STATOR_NO_V20_R78_V18_EXACT=1", E, topk, D, I, nm, R);
                }
            }
        }
    }
    ++t.seen;
    return elig;
}

void prop_v20_r78_g0() {
    section("17. v0.20 R78_V18_EXACT: G0 R = 7, 8 == R = 1 BITWISE (dense GEMV + routed gate_up / down), flag on == off");
    {
        uint32_t     ml = 99u, mr = 999u, nk = 0u;
        const Status ls = nv20::detail::nvfp4_exact_v20_local_bytes_for_test(&ml, &mr, &nk);
        chk(ls.ok() && ml == 0u && mr <= 128u && nk == 8u,
            "qw4_nvfp4_{gemv,moe_gate_up,moe_down}_v18<7|8> + {gemv,swiglu}_v16<7, true>: LOCAL %u B (== 0), V2 REG %u "
            "(<= 128), %u kernels (== 8) %s", ml, mr, nk, ls.message.c_str());
    }
    // Dense: Qwen4 shapes, L = 2..256, odd n / tails, strided x / y, F32 out, s_tensor ptr vs scalar, and k = 3072 / 4096
    // / 16384 (rows 7..8 staging above kNvfp4V20DynSmemMax => global activations vs the R = 1 F32 / BF16 staging).
    static const V20Gemv kFixed[] = {
        {4096u, 2048u, 2048u, 4096u, false, true}, {2048u, 512u, 514u, 2051u, false, false},
        {8192u, 256u, 264u, 8192u, false, true},   {640u, 2048u, 2050u, 643u, true, false},
        {17u, 64u, 66u, 17u, false, true},         {255u, 128u, 128u, 258u, false, false},
        {33u, 1024u, 1030u, 33u, true, true},      {1u, 512u, 514u, 1u, false, false},
        {512u, 2048u, 2048u, 512u, false, true},   {4096u, 4096u, 4096u, 4099u, false, false},
        {2048u, 3072u, 3080u, 2050u, true, true},  {520u, 16384u, 16386u, 520u, false, true},
        {77u, 1600u, 1602u, 77u, true, false},     {600u, 4096u, 4104u, 600u, false, true},
    };
    Tally    td;
    uint32_t n_elig = 0, n_cases = 0;
    for (const V20Gemv& c : kFixed) {
        n_elig += v20_gemv_case(c, td) ? 1u : 0u;
        ++n_cases;
    }
    for (uint32_t trial = 0; trial < 24u; ++trial) {
        V20Gemv c{};
        c.n      = 1u + g_rng.below(700);
        c.k      = 64u * (1u + g_rng.below(64));
        c.xs     = c.k + 2u * g_rng.below(5);
        c.ys     = c.n + g_rng.below(4);
        c.f32    = g_rng.below(2) == 0u;
        c.st_ptr = g_rng.below(2) == 0u;
        n_elig += v20_gemv_case(c, td) ? 1u : 0u;
        ++n_cases;
    }
    chk(td.bad == 0 && td.seen == size_t(n_cases) && n_elig >= 8u,
        "dense nvfp4_gemv_exact: %u shapes (%u V2-eligible, >= 8), R = 7, 8 rows == R = 1 BITWISE with R78 on and "
        "STATOR_NO_V20_R78_V18_EXACT=1, on == off (%zu failures)", n_cases, n_elig, td.bad);
    // Routed experts: Qwen4 (E 16 / k 8 / D 2048 / I 512), small / partial-block / L = 2 shapes, I = 1024, hot routing
    // (all rows share topk + 1 experts), strided x, and L = 32 gate_up at D = 3072 / 4096 + L = 32 down at I = 4096
    // (rows 7..8 staging at / above kNvfp4V20DynSmemMax => BF16 staging / global activations vs R = 1 F32 staging).
    struct MoeShape {
        uint32_t E, topk, D, I, xpad;
        bool     hot;
    };
    static const MoeShape kMoe[] = {
        {16u, 8u, 2048u, 512u, 0u, false}, {16u, 8u, 2048u, 512u, 2u, true}, {8u, 4u, 256u, 256u, 0u, false},
        {4u, 4u, 128u, 192u, 4u, true},    {6u, 3u, 64u, 320u, 0u, false},   {8u, 4u, 2048u, 1024u, 8u, false},
        {8u, 2u, 3072u, 576u, 2u, false},  {8u, 4u, 4096u, 640u, 0u, true},  {4u, 2u, 1024u, 4096u, 2u, false},
    };
    Tally    tm;
    uint32_t m_elig = 0, m_cases = 0;
    for (const MoeShape& s : kMoe) {
        m_elig += v20_moe_case(s.E, s.topk, s.D, s.I, s.D + s.xpad, s.hot, tm) ? 1u : 0u;
        ++m_cases;
    }
    chk(tm.bad == 0 && tm.seen == size_t(m_cases) && m_elig >= 4u,
        "routed experts: %u shapes (%u V2-eligible, >= 4), gate_up h + down y rows of R = 7, 8 == R = 1 BITWISE with R78 "
        "on and off, on == off (%zu failures)", m_cases, m_elig, tm.bad);
    v20_flag(nv20::kR78V18ExactDisableEnv, false);
}

// ---- 16. (GPU) MTP_DRAFT_V2 fused single-launch draft head == pass + final ----------------------------------------
bool v20_done_slot_zero(const DraftHead& h) {
    uint32_t                  done = 0xFFFFFFFFu;
    const unsigned long long* p    = h.st.draft_partial.view().dev_ptr<const unsigned long long>();
    const cudaError_t         e    = cudaMemcpy(&done, p + kDraftNvfp4DoneSlot, sizeof(done), cudaMemcpyDeviceToHost);
    return e == cudaSuccess && done == 0u;
}

void prop_v20_draft_v2_gpu() {
    section("16. v0.20 MTP_DRAFT_V2: fused single-launch NVFP4 draft head token / top-2 margin BITWISE == pass + final");
    Tally                 t;
    static const uint32_t kD[] = {64u, 128u, 256u, 2048u};
    static const uint32_t kV[] = {1u, 5u, 9u, 300u, 4100u, 40000u};
    for (uint32_t trial = 0; trial < 36u; ++trial) {
        const uint32_t V = kV[(trial / 4u) % 6u];
        const uint32_t D = V >= 40000u ? 128u : kD[trial % 4u];
        // 0..3 planted peaks (exact ties on some trials); peak-free heads exercise near-tie random top-1 / top-2.
        std::vector<std::pair<uint32_t, float>> peaks;
        const uint32_t                          np = g_rng.below(4);
        for (uint32_t i = 0; i < np; ++i) {
            const float a = (i == 1u && (trial & 1u) != 0u && !peaks.empty()) ? peaks[0].second
                                                                               : 2.0f + 0.5f * float(g_rng.below(6));
            peaks.emplace_back(g_rng.below(V), a);
        }
        DraftHead h;
        if (!build_draft_head(V, D, peaks, &h)) {
            return;
        }
        const uint32_t sl = (V >= 4100u && (trial & 2u) != 0u) ? V / 4u : 0u;
        for (uint32_t m = 0; m < 4u; ++m) {
            const bool want_margin = (m & 1u) != 0u, fit = (m & 2u) != 0u;
            int32_t    t0 = -1, t1 = -2;
            float      m0 = 0.0f, m1 = 1.0f;
            const bool ok = run_draft_head(h, sl, want_margin, fit, &t0, &m0, false) &&
                            run_draft_head(h, sl, want_margin, fit, &t1, &m1, true);
            if (!ok || t0 != t1 || (want_margin && fbits(m0) != fbits(m1))) {
                t.fail("V=%u D=%u shortlist=%u margin=%d fit=%d: fused token %d margin %.9g vs pass+final %d %.9g", V, D, sl,
                       int(want_margin), int(fit), t1, double(m1), t0, double(m0));
            }
        }
        // Back-to-back fused launches (the self-resetting done ticket): same token / margin every time, ticket 0 after.
        int32_t tr[3] = {-1, -1, -1};
        float   mr[3] = {0.0f, 0.0f, 0.0f};
        bool    rep   = true;
        for (uint32_t i = 0; i < 3u; ++i) {
            rep = rep && run_draft_head(h, sl, true, (i & 1u) != 0u, &tr[i], &mr[i], true);
        }
        if (!rep || tr[0] != tr[1] || tr[1] != tr[2] || tr[0] < 0 || fbits(mr[0]) != fbits(mr[1]) ||
            fbits(mr[1]) != fbits(mr[2]) || !v20_done_slot_zero(h)) {
            t.fail("V=%u D=%u: repeated fused launches %d / %d / %d (done ticket not reset?)", V, D, tr[0], tr[1], tr[2]);
        }
        ++t.seen;
    }
    chk(t.bad == 0, "36 heads (V 1..40000, D 64..2048, 0..3 planted peaks incl. exact ties, shortlist on / off) x "
                    "{top-1, top-2} x {legacy, fit grid}: fused == pass + final BITWISE; 3 back-to-back fused launches "
                    "agree and leave the done ticket at 0 (%zu failures)", t.bad);
    {
        DraftHead h;
        if (!build_draft_head(40000u, 128u, {{5u, 3.0f}}, &h)) {
            return;
        }
        uint32_t   gl = 0, glf = 0, gf1 = 0, gf2 = 0;
        CudaStream& s = *g_gpu->stream;
        const bool ok = qw4_head_screen_draft_grid_for_test(h.st, s, 0u, true, false, &gl, false).ok() &&
                        qw4_head_screen_draft_grid_for_test(h.st, s, 0u, true, false, &glf, true).ok() &&
                        qw4_head_screen_draft_grid_for_test(h.st, s, 0u, false, true, &gf1, true).ok() &&
                        qw4_head_screen_draft_grid_for_test(h.st, s, 0u, true, true, &gf2, true).ok();
        chk(ok && gl == kDraftNvfp4MaxBlocks && glf == gl && gf1 >= 1u && gf1 <= gl && gf2 >= 1u && gf2 <= gl &&
                h.st.draft_partial.size >= kDraftNvfp4PartialBytes,
            "fused grid: legacy %u (== unfused %u == %u), fit top-1 %u / top-2 %u in [1, legacy]; draft_partial holds the "
            "done-ticket slot (%u keys + 1)", glf, gl, kDraftNvfp4MaxBlocks, gf1, gf2, kDraftNvfp4PartialSlots);
    }
}

// ---- 18. (engine) T = 0: K = 6, 7 (R = 7, 8 verify), the K <= 7 confidence controller, MTP_DRAFT_V2, every v0.20
//          rollback reproduce `--spec off`; G0 R = 7, 8 at every P_c % kQsaRatio phase. -------------------------------
void prop_v20_engine() {
    section("18. v0.20 engine: K = 6/7, MTP_CONF_K7 controller, MTP_DRAFT_V2 -- T = 0 spec mtp == spec off");
    std::string bundle;
    if (!find_qwen4_bundle(&bundle)) {
        std::printf("  SKIP: no Qwen4 bundle ($STATOR_QWEN4_FIXTURE_DIR/tiny.stator or $STATOR_QWEN4_BUNDLE)\n");
        return;
    }
    constexpr uint32_t                kToks = 48;
    std::vector<std::vector<int32_t>> prompts, ref;
    {
        std::unique_ptr<Qwen4Engine> off;
        const Status                 st = open_engine(bundle, stator::SpecMode::Off, &off);
        if (!st.ok() || !off) {
            chk(false, "spec-off engine create/start: %s", st.message.c_str());
            return;
        }
        const uint32_t vocab = off->config().vocab;
        const int32_t  eos   = off->config().eos_id;
        for (uint32_t len : {9u, 30u, 61u}) prompts.push_back(v18_prompt(len, vocab, eos, false));
        for (uint32_t len : {44u, 90u}) prompts.push_back(v18_prompt(len, vocab, eos, true));
        for (const auto& p : prompts) ref.push_back(run_wave(*off, {p}, {kToks}, false).toks[0]);
        off->stop();
    }
    std::unique_ptr<Qwen4Engine> on;
    {
        const Status st = open_engine(bundle, stator::SpecMode::Mtp, &on, /*max_draft_k=*/7u);
        if (!st.ok() || !on) {
            std::printf("  SKIP: spec-mtp engine unavailable on this bundle (%s)\n", st.message.c_str());
            return;
        }
    }
    for (const char* r78 : {static_cast<const char*>(nullptr), "1"}) {
        EnvGuard rb(nv20::kR78V18ExactDisableEnv, r78);
        bool     g0 = true;
        for (uint32_t phase = 0; phase < 4u; ++phase) {
            for (uint32_t r : {7u, 8u}) {
                DebugForwardOptions o;
                o.greedy_tokens = 4u + phase;
                o.verify_rows   = r;
                DebugForwardResult res;
                const Status       ds   = on->debug_forward(prompts[2], o, &res);
                const bool         same = ds.ok() && !res.verify_logits.empty() &&
                                  res.verify_logits.size() == res.decode_logits.size() &&
                                  std::memcmp(res.verify_logits.data(), res.decode_logits.data(),
                                              res.verify_logits.size() * sizeof(float)) == 0;
                if (!same) std::printf("    ! G0 R=%u phase %u: %s\n", r, phase, ds.ok() ? "verify != decode" : ds.message.c_str());
                g0 = g0 && same;
            }
        }
        chk(g0, "G0 (STATOR_NO_V20_R78_V18_EXACT %s): R = 7, 8 verify logits == R = 1 decode logits bitwise at P_c %% 4 = 0..3",
            r78 ? "=1" : "unset");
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
    for (const char* cyc : {"7", "6", "67", "7654321", "17"}) {
        for (const char* dv2 : {static_cast<const char*>(nullptr), "1"}) {
            EnvGuard kc("STATOR_TEST_V18_MTP_K_CYCLE", cyc);
            EnvGuard dv("STATOR_NO_V20_MTP_DRAFT_V2", dv2);
            char     tag[96];
            std::snprintf(tag, sizeof(tag), "K-cycle %s, draft V2 %s", cyc, dv2 ? "off" : "on");
            chk(all_eq(tag), "%s: T=0 tokens == spec off for every prompt", tag);
        }
    }
    {
        EnvGuard kc("STATOR_TEST_V18_MTP_K_CYCLE", "7");
        EnvGuard rb(nv20::kR78V18ExactDisableEnv, "1");
        chk(all_eq("K=7 R78 rollback"), "K-cycle 7 + STATOR_NO_V20_R78_V18_EXACT=1 (v16<8> verify): T=0 tokens == spec off");
    }
    for (const char* dv2 : {static_cast<const char*>(nullptr), "1"}) {
        EnvGuard kc("STATOR_TEST_V18_MTP_K_CYCLE", "7");
        EnvGuard cg("STATOR_NO_V18_MTP_CHAIN_GRAPH", "1");
        EnvGuard dv("STATOR_NO_V20_MTP_DRAFT_V2", dv2);
        chk(all_eq("K=7 per-step drafts"), "K-cycle 7 + per-step draft graphs, draft V2 %s: T=0 tokens == spec off",
            dv2 ? "off" : "on");
    }
    {
        EnvGuard kc("STATOR_TEST_V18_MTP_K_CYCLE", "67");
        EnvGuard df("STATOR_NO_V19_MTP_DRAFT_FAST", "1");
        chk(all_eq("K=6/7 fused legacy grid"), "K-cycle 67 + fused draft head on the legacy grid: T=0 tokens == spec off");
    }
    EnvGuard kc0("STATOR_TEST_V18_MTP_K_CYCLE", nullptr);
    EnvGuard k70("STATOR_NO_V20_MTP_K7", nullptr);
    chk(all_eq("K7 confidence controller"), "v0.20 per-request confidence controller (default, ceiling 7): T=0 == spec off");
    {
        EnvGuard   ab("STATOR_NO_V08_MTP_AUTO_BATCH", "1");
        const Wave w4 = run_wave(*on, {prompts[0], prompts[1], prompts[2], prompts[3]}, {kToks, kToks, kToks, kToks}, true);
        chk(all_match(w4, {ref[0], ref[1], ref[2], ref[3]}, {kToks, kToks, kToks, kToks}),
            "ceiling-7 controller + c=4 staggered serial spec_step: T=0 tokens == spec off");
    }
    {
        EnvGuard dv("STATOR_NO_V20_MTP_DRAFT_V2", "1");
        chk(all_eq("draft V2 rollback"), "STATOR_NO_V20_MTP_DRAFT_V2=1 (pass + final draft head): T=0 tokens == spec off");
    }
    {
        EnvGuard k7("STATOR_NO_V20_MTP_K7", "1");
        chk(all_eq("K7 rollback"), "STATOR_NO_V20_MTP_K7=1 (v0.19 ceiling 5): T=0 tokens == spec off");
        EnvGuard dv("STATOR_NO_V20_MTP_DRAFT_V2", "1");
        EnvGuard rb(nv20::kR78V18ExactDisableEnv, "1");
        chk(all_eq("all v0.20 rollbacks"), "all three v0.20 rollbacks: T=0 tokens == spec off");
    }
    on->stop();
}

} // namespace

// v0.21 Wave 2 HEAD_VERIFY_V2 test-only hooks (defined in src/models/qwen4/kernels/qw4_head_screen.cu).
namespace stator::qwen4 {
Status head_screen_v20_verify_attrs_for_test(uint32_t* max_local, uint32_t* max_regs, uint32_t* max_static_smem,
                                             uint32_t* n_kernels);
Status head_screen_pass1_batch_for_test(CudaStream& s, const HeadScreenState& st, const Qw4BatchCtrl* d_ctrl,
                                        const BufferView& x, uint32_t batch_bucket, uint32_t* kernel);
Status head_screen_v20_plan_for_test(CudaStream& s, const HeadScreenState& st, uint32_t batch_bucket,
                                     uint32_t* eligible, uint32_t* grid);
} // namespace stator::qwen4

namespace {

constexpr const char* kW2HeadEnv = "STATOR_NO_V20_HEAD_VERIFY_V2";

// =================================================================================================================
// 19. (GPU) v0.21 Wave 2 HEAD_VERIFY_V2: qw4_head_screen_pass1_nvfp4_batch_v20<R> approx [B, V] + approx_best_key
//     BITWISE == STATOR_NO_V20_HEAD_VERIFY_V2=1 (batch_v12) for R = 1..8, G0, full verify-head tokens equal.
// =================================================================================================================
struct W2Head {
    HeadScreenState st;
    Buf             lm;
    uint32_t        V = 0, D = 0;
};

// lm_head rows: mostly U(-0.5, 0.5); every 17th row an edge row (all zero => zero block / row scales, BF16
// subnormals, large +-3e4, all negative, sparse +-1 with zero blocks).
bool w2_build_head(uint32_t V, uint32_t D, W2Head* h) {
    std::vector<uint16_t> w(size_t(V) * D);
    for (uint32_t v = 0; v < V; ++v) {
        const uint32_t kind = (v % 17u == 3u) ? g_rng.below(5) : 5u;
        for (uint32_t d = 0; d < D; ++d) {
            uint16_t e = 0;
            switch (kind) {
                case 0: e = 0x0000u; break;
                case 1: e = static_cast<uint16_t>((g_rng.below(2) ? 0x8000u : 0u) | (1u + g_rng.below(0x7Fu))); break;
                case 2: e = f2bf(uni(-3.0e4f, 3.0e4f)); break;
                case 3: e = f2bf(-uni(0.01f, 1.0f)); break;
                case 4: e = (d % 37u == 0u) ? (g_rng.below(2) ? uint16_t(0x3F80u) : uint16_t(0xBF80u)) : uint16_t(0u); break;
                default: e = f2bf(uni(-0.5f, 0.5f)); break;
            }
            w[size_t(v) * D + d] = e;
        }
    }
    h->lm = buf_from(w);
    h->V  = V;
    h->D  = D;
    const Status r = frame([&](CudaStream& s) {
        PROP_TRY(head_screen_build(*g_gpu->dev, s, h->lm.view(), V, D, &h->st));
        return head_screen_build_draft_nvfp4(*g_gpu->dev, s, h->lm.view(), V, D, &h->st);
    });
    if (!r.ok()) {
        chk(false, "head_screen_build(+draft) V=%u D=%u: %s", V, D, r.message.c_str());
        return false;
    }
    return true;
}

// One Tier-1 batched pass (exactly qw4_head_screen_batch's dispatch, live flags). approx rows are canary-filled first.
bool w2_pass1(const W2Head& h, const Buf& ctrl, const Buf& x, uint64_t xoff, uint32_t bucket, uint32_t* kernel,
              std::vector<uint8_t>* approx, std::vector<unsigned long long>* keys) {
    const uint64_t ab = uint64_t(bucket) * h.V * 4u;
    const Status st = frame([&](CudaStream& s) {
        // Canary on the SAME stream (ordered before the pass whatever the stream's blocking flags).
        if (cudaMemsetAsync(h.st.batch_approx.view().dev_ptr<void>(), 0xA5, size_t(ab),
                            static_cast<cudaStream_t>(s.raw_stream())) != cudaSuccess) {
            return Status::Err(ErrorCode::BackendError, "cudaMemsetAsync(batch_approx canary)");
        }
        return head_screen_pass1_batch_for_test(s, h.st, ctrl.view().dev_ptr<const Qw4BatchCtrl>(),
                                                x.at(xoff, uint64_t(bucket) * h.D * 2u), bucket, kernel);
    });
    if (!st.ok()) {
        std::printf("    ! head_screen_pass1_batch_for_test V=%u D=%u bucket %u: %s\n", h.V, h.D, bucket,
                    st.message.c_str());
        return false;
    }
    approx->resize(size_t(ab));
    std::vector<Qw4HeadScreenWork> wk(bucket);
    const bool ok = cudaMemcpy(approx->data(), h.st.batch_approx.view().dev_ptr<const void>(), size_t(ab),
                               cudaMemcpyDeviceToHost) == cudaSuccess &&
                    cudaMemcpy(wk.data(), h.st.batch_work.view().dev_ptr<const void>(),
                               size_t(bucket) * sizeof(Qw4HeadScreenWork), cudaMemcpyDeviceToHost) == cudaSuccess;
    keys->clear();
    for (const Qw4HeadScreenWork& w : wk) keys->push_back(w.approx_best_key);
    return ok;
}

void w2_head_case(uint32_t V, uint32_t D, Tally& t, uint32_t* n_v20) {
    W2Head h;
    if (!w2_build_head(V, D, &h)) {
        t.fail("V=%u D=%u: head build failed", V, D);
        return;
    }
    const bool  elig = D <= 2048u;
    const Buf   x    = buf_from(v20_acts(uint64_t(QW4_MAX_ROWS) * D));
    const Buf   ctrl = make_buf(sizeof(Qw4BatchCtrl));
    Qw4BatchCtrl* c  = ctrl.as<Qw4BatchCtrl>();
    // G0 references: bucket 1 on x row b (flag unset).
    std::vector<std::vector<uint8_t>>      ra(QW4_MAX_ROWS);
    std::vector<unsigned long long>        rk(QW4_MAX_ROWS);
    v20_flag(kW2HeadEnv, false);
    for (uint32_t b = 0; b < QW4_MAX_ROWS; ++b) {
        c->active_count = 1u;
        uint32_t                        kern = 0u;
        std::vector<unsigned long long> keys;
        if (!w2_pass1(h, ctrl, x, uint64_t(b) * D * 2u, 1u, &kern, &ra[b], &keys) || kern != (elig ? 20u : 12u)) {
            t.fail("V=%u D=%u: bucket 1 row %u failed / kernel %u", V, D, b, kern);
            return;
        }
        rk[b] = keys[0];
    }
    for (uint32_t R = 1u; R <= QW4_MAX_ROWS; ++R) {
        for (uint32_t live : {R, R > 2u ? R - 1u : R}) { // active_count == bucket, and one dead tail slot
            c->active_count = live;
            std::vector<uint8_t>            a_on, a_off;
            std::vector<unsigned long long> k_on, k_off;
            uint32_t                        kon = 0u, koff = 0u;
            v20_flag(kW2HeadEnv, false);
            const bool ok_on = w2_pass1(h, ctrl, x, 0u, R, &kon, &a_on, &k_on);
            v20_flag(kW2HeadEnv, true);
            const bool ok_off = w2_pass1(h, ctrl, x, 0u, R, &koff, &a_off, &k_off);
            v20_flag(kW2HeadEnv, false);
            if (!ok_on || !ok_off || kon != (elig ? 20u : 12u) || koff != 12u) {
                t.fail("V=%u D=%u R=%u live %u: pass failed / kernels %u (on) %u (off)", V, D, R, live, kon, koff);
                continue;
            }
            *n_v20 += kon == 20u ? 1u : 0u;
            if (a_on != a_off) {
                t.fail("V=%u D=%u R=%u live %u: approx batch_v20 != batch_v12", V, D, R, live);
            }
            for (uint32_t b = 0; b < live; ++b) {
                if (k_on[b] != k_off[b]) {
                    t.fail("V=%u D=%u R=%u live %u: approx_best_key[%u] %llx != %llx", V, D, R, live, b, k_on[b],
                           k_off[b]);
                }
                if (std::memcmp(a_on.data() + uint64_t(b) * V * 4u, ra[b].data(), size_t(V) * 4u) != 0 ||
                    k_on[b] != rk[b]) {
                    t.fail("V=%u D=%u R=%u live %u: slot %u approx / key != bucket 1 on row %u (G0)", V, D, R, live, b,
                           b);
                }
            }
        }
    }
    // Full lossless verify head (Tier 1 + exact + candidates + Tier 2 + finalize): tokens / Tier-1 candidate counts on
    // == off, and slot b of bucket R == bucket 1 on row b.
    auto full = [&](bool off, uint32_t R, uint64_t xoff, std::vector<int32_t>* tok, std::vector<uint32_t>* cand) {
        c->active_count = R;
        const Buf ot    = make_buf(uint64_t(R) * 4u);
        v20_flag(kW2HeadEnv, off);
        const Status st = frame([&](CudaStream& s) {
            return qw4_head_screen_batch(s, h.st, ctrl.view().dev_ptr<const Qw4BatchCtrl>(), h.lm.view(),
                                         x.at(xoff, uint64_t(R) * D * 2u), R, ot.at(0, uint64_t(R) * 4u));
        });
        v20_flag(kW2HeadEnv, false);
        std::vector<Qw4HeadScreenWork> wk(R);
        const bool ok = st.ok() && cudaMemcpy(wk.data(), h.st.batch_work.view().dev_ptr<const void>(),
                                              size_t(R) * sizeof(Qw4HeadScreenWork), cudaMemcpyDeviceToHost) == cudaSuccess;
        tok->assign(ot.as<int32_t>(), ot.as<int32_t>() + R);
        cand->clear();
        for (const Qw4HeadScreenWork& w : wk) cand->push_back(w.tier1_cand_count);
        return ok;
    };
    std::vector<int32_t> t1(QW4_MAX_ROWS);
    for (uint32_t b = 0; b < QW4_MAX_ROWS; ++b) {
        std::vector<int32_t>  tk;
        std::vector<uint32_t> cd;
        if (!full(false, 1u, uint64_t(b) * D * 2u, &tk, &cd)) {
            t.fail("V=%u D=%u: full verify head bucket 1 row %u failed", V, D, b);
            return;
        }
        t1[b] = tk[0];
    }
    for (uint32_t R : {2u, 3u, 4u, 6u, 8u}) {
        std::vector<int32_t>  tk_on, tk_off;
        std::vector<uint32_t> cd_on, cd_off;
        if (!full(false, R, 0u, &tk_on, &cd_on) || !full(true, R, 0u, &tk_off, &cd_off)) {
            t.fail("V=%u D=%u R=%u: full verify head failed", V, D, R);
            continue;
        }
        if (tk_on != tk_off || cd_on != cd_off) {
            t.fail("V=%u D=%u R=%u: verify-head tokens / Tier-1 candidate counts differ (HEAD_VERIFY_V2 on vs off)", V,
                   D, R);
        }
        for (uint32_t b = 0; b < R; ++b) {
            if (tk_on[b] != t1[b] || tk_on[b] < 0 || uint32_t(tk_on[b]) >= V) {
                t.fail("V=%u D=%u R=%u: token[%u] %d != bucket 1 on row %u (%d)", V, D, R, b, tk_on[b], b, t1[b]);
            }
        }
    }
    // Eligibility / grid of the plan (flag-independent) for buckets 1..8, never for bucket 9.
    uint32_t e9 = 7u, g9 = 7u;
    bool     plan_ok = head_screen_v20_plan_for_test(*g_gpu->stream, h.st, 9u, &e9, &g9).ok() && e9 == 0u;
    for (uint32_t R = 1u; R <= QW4_MAX_ROWS; ++R) {
        uint32_t e = 7u, g = 0u;
        plan_ok  = plan_ok && head_screen_v20_plan_for_test(*g_gpu->stream, h.st, R, &e, &g).ok() &&
                   e == (elig ? 1u : 0u) && (!elig || (g >= 1u && g <= (V + 7u) / 8u));
    }
    if (!plan_ok) {
        t.fail("V=%u D=%u: batch_v20 plan eligibility / grid unexpected", V, D);
    }
    ++t.seen;
}

void prop_w2_head_verify_v2() {
    section("19. v0.21 Wave 2 HEAD_VERIFY_V2: batch_v20<R> Tier-1 approx / best key == batch_v12 BITWISE, G0, tokens");
    {
        uint32_t     ml = 99u, mr = 999u, ms = 99999u, nk = 0u;
        const Status ls = head_screen_v20_verify_attrs_for_test(&ml, &mr, &ms, &nk);
        chk(ls.ok() && ml == 0u && mr <= 128u && nk == 8u && ms + 8u * 2048u * 2u <= 49152u,
            "qw4_head_screen_pass1_nvfp4_batch_v20<1..8>: LOCAL %u B (== 0), REG %u (<= 128), static SMEM %u B + "
            "R * D * 2 <= 32 KiB (<= 49152), %u kernels (== 8) %s", ml, mr, ms, nk, ls.message.c_str());
    }
    {
        // Live toggle (no static caching): =1 -> unset -> "0" -> =1 => batch_v12 / v20 / v20 / batch_v12 at R = 4.
        W2Head h;
        if (w2_build_head(300u, 256u, &h)) {
            const Buf ctrl = make_buf(sizeof(Qw4BatchCtrl));
            ctrl.as<Qw4BatchCtrl>()->active_count = 4u;
            const Buf                       x = buf_from(v20_acts(uint64_t(4u) * 256u));
            uint32_t                        k[4] = {0u, 0u, 0u, 0u};
            std::vector<uint8_t>            a[4];
            std::vector<unsigned long long> ks[4];
            const char*                     vals[4] = {"1", nullptr, "0", "1"};
            bool                            ok      = true;
            for (uint32_t i = 0; i < 4u; ++i) {
                if (vals[i] != nullptr) {
                    ::setenv(kW2HeadEnv, vals[i], 1);
                } else {
                    ::unsetenv(kW2HeadEnv);
                }
                ok = w2_pass1(h, ctrl, x, 0u, 4u, &k[i], &a[i], &ks[i]) && ok;
            }
            ::unsetenv(kW2HeadEnv);
            chk(ok && k[0] == 12u && k[1] == 20u && k[2] == 20u && k[3] == 12u && a[0] == a[1] && a[1] == a[2] &&
                    a[2] == a[3] && ks[0] == ks[1] && ks[1] == ks[3],
                "live env toggle: =1 -> kernel %u, unset -> %u, \"0\" -> %u, =1 -> %u (12 / 20 / 20 / 12), approx and "
                "best keys identical across all four", k[0], k[1], k[2], k[3]);
        }
    }
    // D = 2048 (Qwen4, odd V tail), 1024, 256 (grid-stride over 40k rows), 96 / 64 (3 / 2 chunks: lanes without a second
    // or any chunk), and D = 4096 (> kHsV20MaxDim => batch_v12 both ways).
    struct Shape {
        uint32_t V, D;
    };
    static const Shape kShapes[] = {{3001u, 2048u}, {1000u, 1024u}, {40000u, 256u},
                                    {257u, 96u},    {77u, 64u},     {500u, 4096u}};
    Tally    t;
    uint32_t n_v20 = 0u;
    for (const Shape& s : kShapes) w2_head_case(s.V, s.D, t, &n_v20);
    chk(t.bad == 0 && t.seen == sizeof(kShapes) / sizeof(kShapes[0]) && n_v20 >= 70u,
        "%zu heads x R = 1..8 (+ a dead tail slot): approx [B, V] + approx_best_key BITWISE == STATOR_NO_V20_HEAD_VERIFY_V2=1 "
        "(%u batch_v20 launches), slot b == bucket 1 on row b (G0), full verify-head tokens / Tier-1 counts on == off "
        "(%zu failures)", sizeof(kShapes) / sizeof(kShapes[0]), n_v20, t.bad);
    ::unsetenv(kW2HeadEnv);
}

// =================================================================================================================
// 20. v0.21 MTP_CONF_TRUNC & MTP_EV_DEPTH: live toggles, truncation monotonicity/bounds, fast EV tracker, GPU parity
// =================================================================================================================
void prop_v21_mtp_opt() {
    section("20a. v0.21 MTP_CONF_TRUNC & MTP_EV_DEPTH (CPU): live toggles, verify truncation, EV tracker invariants");
    // (a) Live rollback toggles (never cached).
    {
        EnvGuard ct("STATOR_NO_V21_MTP_CONF_TRUNC", nullptr);
        EnvGuard ev("STATOR_NO_V21_MTP_EV_DEPTH", nullptr);
        bool ok = mtp_conf_trunc_v21_enabled() && mtp_ev_depth_v21_enabled();
        {
            EnvGuard ct1("STATOR_NO_V21_MTP_CONF_TRUNC", "1");
            ok = ok && !mtp_conf_trunc_v21_enabled() && mtp_ev_depth_v21_enabled();
            EnvGuard ev1("STATOR_NO_V21_MTP_EV_DEPTH", "yes");
            ok = ok && !mtp_conf_trunc_v21_enabled() && !mtp_ev_depth_v21_enabled();
        }
        EnvGuard ct0("STATOR_NO_V21_MTP_CONF_TRUNC", "0");
        EnvGuard ev0("STATOR_NO_V21_MTP_EV_DEPTH", "0");
        ok = ok && mtp_conf_trunc_v21_enabled() && mtp_ev_depth_v21_enabled();
        chk(ok, "STATOR_NO_V21_{MTP_CONF_TRUNC,MTP_EV_DEPTH}: unset / 0 => on, 1 / yes => off, independent, live per call");
    }

    // (b) Confidence-gated verify truncation edge cases + 500 randomized monotonicity trials.
    {
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        const float pinf = std::numeric_limits<float>::infinity();
        const float ninf = -std::numeric_limits<float>::infinity();
        const float m_lo[kMaxSpecDraft] = {0.0f, 0.01f, 5.0f, 5.0f, 5.0f, 5.0f, 5.0f};
        const float m_hi[kMaxSpecDraft] = {5.0f, 5.0f, 5.0f, 5.0f, 5.0f, 5.0f, 5.0f};
        const float m_nan[kMaxSpecDraft] = {5.0f, 5.0f, qnan, 5.0f, 5.0f, 5.0f, 5.0f};
        const float m_inf[kMaxSpecDraft] = {0.0f, pinf, pinf, ninf, pinf, pinf, pinf};
        bool edge = select_verify_k_conf_trunc(0u, m_lo) == 0u &&
                    select_verify_k_conf_trunc(1u, m_lo) == 1u &&
                    select_verify_k_conf_trunc(7u, nullptr) == 7u &&
                    select_verify_k_conf_trunc(7u, m_lo) == 1u &&
                    select_verify_k_conf_trunc(7u, m_hi) == 7u &&
                    select_verify_k_conf_trunc(7u, m_nan) == 2u &&
                    select_verify_k_conf_trunc(7u, m_inf) == 3u;
        // Exact boundary check at every kTruncMilli[j] (j = 1..kMaxSpecDraft-1):
        for (uint32_t j = 1u; j < kMaxSpecDraft; ++j) {
            float below[kMaxSpecDraft], exact[kMaxSpecDraft];
            for (uint32_t i = 0; i < kMaxSpecDraft; ++i) {
                below[i] = 5.0f;
                exact[i] = 5.0f;
            }
            // Note: mtp_margin_milli truncates float * 1000; add +0.5e-3f so exact >= kTruncMilli[j].
            below[j] = (float(kTruncMilli[j]) - 0.5f) / 1000.0f;
            exact[j] = (float(kTruncMilli[j]) + 0.5f) / 1000.0f;
            edge = edge && select_verify_k_conf_trunc(kMaxSpecDraft, below) == j &&
                   select_verify_k_conf_trunc(kMaxSpecDraft, exact) == kMaxSpecDraft;
        }
        chk(edge, "select_verify_k_conf_trunc: k=0/1, nullptr, NaN, +/-Inf, and kTruncMilli[1..6] boundary cuts exact");

        Tally t;
        for (uint32_t trial = 0; trial < 500u; ++trial) {
            const uint32_t kd = 1u + g_rng.below(kMaxSpecDraft);
            float m[kMaxSpecDraft] = {};
            float m_up[kMaxSpecDraft] = {};
            for (uint32_t j = 0; j < kMaxSpecDraft; ++j) {
                const uint32_t kind = g_rng.below(5u);
                m[j] = (kind == 0u) ? 0.0f : (kind == 1u ? uni(0.0f, 0.6f) : uni(0.0f, 10.0f));
                m_up[j] = m[j] + uni(0.0f, 2.0f);
            }
            const uint32_t kv  = select_verify_k_conf_trunc(kd, m);
            const uint32_t kv2 = select_verify_k_conf_trunc(kd, m);
            const uint32_t kvu = select_verify_k_conf_trunc(kd, m_up);
            if (kv < 1u || kv > kd || kv != kv2) {
                t.fail("trial %u: kv=%u out of [1,%u] or non-deterministic (%u)", trial, kv, kd, kv2);
            }
            if (kvu < kv) {
                t.fail("trial %u: not monotone in margins (%u < %u)", trial, kvu, kv);
            }
            if (kd < kMaxSpecDraft) {
                const uint32_t kv_longer = select_verify_k_conf_trunc(kd + 1u, m);
                if (kv_longer < kv) {
                    t.fail("trial %u: not monotone in k_draft (%u < %u)", trial, kv_longer, kv);
                }
            }
        }
        chk(t.bad == 0, "500 random truncation trials: bounds [1, K_draft], determinism, margin & k_draft monotonicity "
                        "(%zu failures)", t.bad);
    }

    // (c) AdaptiveConfKTracker under v0.21 EV depth (default ON).
    {
        using CT = AdaptiveConfKTracker;
        EnvGuard ev("STATOR_NO_V21_MTP_EV_DEPTH", nullptr);
        EnvGuard k7("STATOR_NO_V20_MTP_K7", nullptr);
        Tally t;
        for (uint32_t trial = 0; trial < 400u; ++trial) {
            const uint32_t ceil_in = g_rng.below(9u);
            const uint32_t eff     = ceil_in == 0u ? 0u : std::min(ceil_in, kMaxAdaptiveKV20);
            CT             a(ceil_in), b(ceil_in);
            const CT       fresh       = a;
            const uint32_t bias        = 45u + g_rng.below(56u);
            const uint32_t mode        = g_rng.below(3u);
            int64_t        last_demote = -1000000;
            for (uint32_t s = 0; s < 160u; ++s) {
                const uint32_t ran = (s & 1u) == 0u ? std::max(1u, a.current_k()) : 1u + g_rng.below(kMaxAdaptiveKV20);
                uint32_t       acc = 0;
                while (acc < ran && g_rng.below(100u) < bias) ++acc;
                const bool     valid = mode == 1u || (mode == 2u && g_rng.below(2u) == 0u);
                const uint32_t r4    = g_rng.below(4u);
                const uint32_t mm    = r4 == 0u   ? g_rng.below(kMarginCapMilli + 4000u)
                                       : r4 == 1u ? 5000u + g_rng.below(11000u)
                                                  : 1500u + g_rng.below(3500u);
                const CT       pre   = a;
                a.observe(acc, ran, mm, valid);
                b.observe(acc, ran, mm, valid);
                const uint32_t kb = pre.current_k(), ka = a.current_k();
                if (eff == 0u) {
                    if (ka != 0u || !(a == pre)) t.fail("trial %u: disabled changed", trial);
                    continue;
                }
                if (ka < 1u || ka > eff || ka > kb + 1u || kb > ka + 1u) {
                    t.fail("trial %u: K=%u->%u invalid (eff=%u)", trial, kb, ka, eff);
                }
                if (a.p_ema_q16() < 0 || a.p_ema_q16() > CT::kOne || a.margin_ema_milli() > kMarginCapMilli) {
                    t.fail("trial %u: ema out of range", trial);
                }
                if (a.margin_obs() == 0u && ka > 3u) {
                    t.fail("trial %u: promoted >3 without margin_obs", trial);
                }
                if (ka > kb && ka >= 4u && !(valid && acc == ran && ran == kb && mm >= CT::kStrongMilli)) {
                    t.fail("trial %u: promoted %u->%u without strong full accept", trial, kb, ka);
                }
                if (ka > kb && ka >= CT::kDeepMinK &&
                    !(valid && acc == ran && ran == kb && mm >= CT::kEvDeepMilli &&
                      pre.deep_streak() + 1u >= CT::kEvDeepPromoteStreak)) {
                    t.fail("trial %u: promoted %u->%u without EV deep criteria", trial, kb, ka);
                }
                if (kb >= CT::kDeepMinK && ka >= kb && (acc < ran || !valid || mm < CT::kEvDeepWeakMilli)) {
                    t.fail("trial %u: K=%u failed instant deep demotion", trial, kb);
                }
                if (ka < kb) {
                    last_demote = s;
                    if (a.hold() != CT::kEvHoldSteps) t.fail("trial %u: demote hold=%u", trial, a.hold());
                }
                if (ka > kb && kb >= 2u && int64_t(s) - last_demote < int64_t(CT::kEvHoldSteps)) {
                    t.fail("trial %u: re-promoted inside kEvHoldSteps", trial);
                }
                CT lo_acc = pre;
                lo_acc.observe(g_rng.below(acc + 1u), ran, mm, valid);
                CT lo_m = pre;
                lo_m.observe(acc, ran, g_rng.below(mm + 1u), valid);
                if (lo_acc.current_k() > ka || lo_m.current_k() > ka) {
                    t.fail("trial %u: EV tracker not monotone (%u vs %u/%u)", trial, ka, lo_acc.current_k(),
                           lo_m.current_k());
                }
            }
            if (!(a == b)) t.fail("trial %u: non-deterministic", trial);
            a.reset();
            a.configure(ceil_in);
            if (!(a == fresh)) t.fail("trial %u: reset/configure mismatch", trial);
        }
        chk(t.bad == 0, "400 random v0.21 EV trackers x 160 steps: bounds / 1-step moves / margin gate / hold / "
                        "monotonicity / determinism (%zu failures)", t.bad);

        // Rapid convergence vs v0.20: 5.5-logit margins climb 2 -> 5 in <= 5 steps (staying <= 5 without deep >= 8.5),
        // and 9.0-logit margins reach K=7 in <= 11 steps (v0.20 took 13 steps).
        CT fast5(7u), fast8(7u);
        uint32_t s5 = 0, s8 = 0;
        for (; s5 < 16u && fast5.current_k() < 5u; ++s5) fast5.observe(fast5.current_k(), fast5.current_k(), 5500u, true);
        CT fast5_extra = fast5;
        for (uint32_t i = 0; i < 16u; ++i) fast5_extra.observe(fast5_extra.current_k(), fast5_extra.current_k(), 5500u, true);
        for (; s8 < 32u && fast8.current_k() < 7u; ++s8) fast8.observe(fast8.current_k(), fast8.current_k(), 9000u, true);
        chk(fast5.current_k() == 5u && s5 <= 5u && fast5_extra.current_k() == 5u && fast8.current_k() == 7u && s8 <= 11u,
            "v0.21 EV convergence: 5.5-logit -> K=5 in %u steps (<= 5, capped at %u); 9.0-logit -> K=7 in %u steps (<= 11)",
            s5, fast5_extra.current_k(), s8);

        // Persistent truncation (accepted = K_verify < K_draft passed as drafted = K_draft):
        // - K = 2 truncated to 1 (1/2) must NEVER false-promote 2 -> 3.
        // - K = 3 repeatedly truncated to 1 (1/3) must demote 3 -> 2 (not stay stuck at K=3).
        CT no_false(7u);
        for (uint32_t s = 0; s < 16u; ++s) {
            no_false.observe(1u, 2u, 200u, true);
        }
        CT dem_trunc(7u);
        for (uint32_t s = 0; s < 4u; ++s) {
            dem_trunc.observe(dem_trunc.current_k(), dem_trunc.current_k(), 5000u, true);
        }
        const uint32_t peak_before = dem_trunc.current_k();
        for (uint32_t s = 0; s < 16u && dem_trunc.current_k() >= peak_before; ++s) {
            dem_trunc.observe(1u, dem_trunc.current_k(), 200u, true);
        }
        chk(no_false.current_k() <= 2u && peak_before >= 3u && dem_trunc.current_k() < peak_before,
            "persistent K_verify < K_draft truncation (drafted = K_draft): 1/2 never false-promotes (%u <= 2); "
            "K=%u demotes to %u", no_false.current_k(), peak_before, dem_trunc.current_k());

        // Live rollback mid-stream: STATOR_NO_V21_MTP_EV_DEPTH=1 immediately reverts observe() to V20/V19 bitwise.
        CT rb_trk(5u);
        V19ConfRef ref(5u);
        EnvGuard k7_off("STATOR_NO_V20_MTP_K7", "1");
        EnvGuard ev_off("STATOR_NO_V21_MTP_EV_DEPTH", "1");
        bool rb_ok = true;
        for (uint32_t s = 0; s < 32u; ++s) {
            rb_trk.observe(rb_trk.current_k(), rb_trk.current_k(), 3500u, true);
            ref.observe(ref.k, ref.k, 3500u, true);
            rb_ok = rb_ok && v20_eq_ref(rb_trk, ref);
        }
        chk(rb_ok, "STATOR_NO_V21_MTP_EV_DEPTH=1 (live): AdaptiveConfKTracker BITWISE == v0.20/v0.19 controller");
    }
}

// 20b. (GPU) v0.21 engine integration: CONF_TRUNC + EV_DEPTH T = 0 spec mtp == spec off across K_verify < K_draft,
//      defer_tail on/off, per-step draft graphs, c=4 serial spec_step, T > 0 Mode B smoke, and rollbacks.
void prop_v21_engine() {
    section("20b. v0.21 engine: CONF_TRUNC + EV_DEPTH -- T = 0 spec mtp == spec off, truncation edges, Mode B, rollbacks");
    std::string bundle;
    if (!find_qwen4_bundle(&bundle)) {
        std::printf("  SKIP: no Qwen4 bundle ($STATOR_QWEN4_FIXTURE_DIR/tiny.stator or $STATOR_QWEN4_BUNDLE)\n");
        return;
    }
    constexpr uint32_t                kToks = 48;
    std::vector<std::vector<int32_t>> prompts, ref;
    {
        std::unique_ptr<Qwen4Engine> off;
        const Status                 st = open_engine(bundle, stator::SpecMode::Off, &off);
        if (!st.ok() || !off) {
            chk(false, "spec-off engine create/start: %s", st.message.c_str());
            return;
        }
        const uint32_t vocab = off->config().vocab;
        const int32_t  eos   = off->config().eos_id;
        for (uint32_t len : {9u, 30u, 61u}) prompts.push_back(v18_prompt(len, vocab, eos, false));
        for (uint32_t len : {44u, 90u}) prompts.push_back(v18_prompt(len, vocab, eos, true));
        for (const auto& p : prompts) ref.push_back(run_wave(*off, {p}, {kToks}, false).toks[0]);
        off->stop();
    }
    std::unique_ptr<Qwen4Engine> on;
    {
        const Status st = open_engine(bundle, stator::SpecMode::Mtp, &on, /*max_draft_k=*/7u);
        if (!st.ok() || !on) {
            std::printf("  SKIP: spec-mtp engine unavailable on this bundle (%s)\n", st.message.c_str());
            return;
        }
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

    EnvGuard ct0("STATOR_NO_V21_MTP_CONF_TRUNC", nullptr);
    EnvGuard ev0("STATOR_NO_V21_MTP_EV_DEPTH", nullptr);
    EnvGuard kc0("STATOR_TEST_V18_MTP_K_CYCLE", nullptr);
    EnvGuard tk0("STATOR_TEST_V21_CONF_TRUNC_K", nullptr);

    chk(all_eq("v0.21 default (CONF_TRUNC + EV_DEPTH)"),
        "v0.21 default (CONF_TRUNC + EV_DEPTH): T=0 tokens == spec off across all 5 prompts");

    // Non-vacuous truncation verification: force K_draft = 7 and K_verify = 1, 3, 5 via STATOR_TEST_V21_CONF_TRUNC_K="135"
    // so K_verify < K_draft (including K_verify == 1) is guaranteed to execute on both fixture and real bundle, and
    // verify STATOR_NO_V21_MTP_CONF_TRUNC=1 restores 0 truncations.
    {
        EnvGuard kc("STATOR_TEST_V18_MTP_K_CYCLE", "7");
        EnvGuard tk("STATOR_TEST_V21_CONF_TRUNC_K", "135");
        reset_mtp_conf_trunc_stats_for_test();
        const bool                  eq_trunc = all_eq("forced CONF_TRUNC K=1/3/5 of 7");
        const MtpConfTruncTestStats st_on    = mtp_conf_trunc_stats_for_test();
        chk(eq_trunc && st_on.trunc_steps > 0u && st_on.trunc_to_1 > 0u,
            "K_draft=7 forced CONF_TRUNC (K_verify=1,3,5): T=0 == spec off, non-vacuous (%llu trunc steps, %llu at K_verify=1, "
            "%llu full-accepts)",
            static_cast<unsigned long long>(st_on.trunc_steps), static_cast<unsigned long long>(st_on.trunc_to_1),
            static_cast<unsigned long long>(st_on.trunc_full_accept));

        EnvGuard                    ct1("STATOR_NO_V21_MTP_CONF_TRUNC", "1");
        reset_mtp_conf_trunc_stats_for_test();
        const bool                  eq_rb = all_eq("CONF_TRUNC=off rollback under K=1/3/5 hook");
        const MtpConfTruncTestStats st_rb = mtp_conf_trunc_stats_for_test();
        chk(eq_rb && st_rb.trunc_steps == 0u,
            "STATOR_NO_V21_MTP_CONF_TRUNC=1 (live): T=0 == spec off and 0 truncations executed (%llu)",
            static_cast<unsigned long long>(st_rb.trunc_steps));
    }

    for (const char* cyc : {"7", "5", "67", "7654321", "37"}) {
        EnvGuard kc("STATOR_TEST_V18_MTP_K_CYCLE", cyc);
        char     tag[80];
        std::snprintf(tag, sizeof(tag), "CONF_TRUNC + K-cycle %s", cyc);
        chk(all_eq(tag), "%s: T=0 tokens == spec off", tag);
    }
    {
        EnvGuard kc("STATOR_TEST_V18_MTP_K_CYCLE", "7");
        EnvGuard tk("STATOR_TEST_V21_CONF_TRUNC_K", "12");
        EnvGuard dt("STATOR_NO_V07_MTP_DEFER_TAIL", "1");
        chk(all_eq("CONF_TRUNC + no defer_tail"),
            "K-cycle 7 + CONF_TRUNC (1,2) + STATOR_NO_V07_MTP_DEFER_TAIL=1: T=0 tokens == spec off");
    }
    {
        EnvGuard kc("STATOR_TEST_V18_MTP_K_CYCLE", "7");
        EnvGuard tk("STATOR_TEST_V21_CONF_TRUNC_K", "12");
        EnvGuard cg("STATOR_NO_V18_MTP_CHAIN_GRAPH", "1");
        chk(all_eq("CONF_TRUNC + per-step draft graphs"),
            "K-cycle 7 + CONF_TRUNC (1,2) + per-step draft graphs: T=0 tokens == spec off");
    }
    {
        EnvGuard   ab("STATOR_NO_V08_MTP_AUTO_BATCH", "1");
        const Wave w4 = run_wave(*on, {prompts[0], prompts[1], prompts[2], prompts[3]}, {kToks, kToks, kToks, kToks}, true);
        chk(all_match(w4, {ref[0], ref[1], ref[2], ref[3]}, {kToks, kToks, kToks, kToks}),
            "v0.21 default + c=4 staggered serial spec_step: T=0 tokens == spec off");
    }
    {
        EnvGuard ct1("STATOR_NO_V21_MTP_CONF_TRUNC", "1");
        chk(all_eq("CONF_TRUNC rollback"), "STATOR_NO_V21_MTP_CONF_TRUNC=1: T=0 tokens == spec off");
    }
    {
        EnvGuard ev1("STATOR_NO_V21_MTP_EV_DEPTH", "1");
        chk(all_eq("EV_DEPTH rollback"), "STATOR_NO_V21_MTP_EV_DEPTH=1: T=0 tokens == spec off");
    }

    // Mode B (T > 0) smoke: CONF_TRUNC must not disturb T > 0 sampling (same seed => identical tokens, finite length).
    auto run_temp = [&](float temp) {
        std::vector<int32_t> out;
        Collector            col;
        stator::GenerationRequest req;
        req.request_id           = ++g_req_id;
        req.prompt_tokens        = prompts[0];
        req.sampling.temperature = temp;
        req.sampling.top_p       = 0.9f;
        req.sampling.has_seed    = true;
        req.sampling.seed        = 0x123456789ABCDEF0ULL;
        req.sampling.max_tokens  = 24u;
        req.sampling.ignore_eos  = true;
        if (on->submit(std::move(req), col.cb()).ok() && col.wait_done(120)) {
            std::lock_guard<std::mutex> lk(col.m);
            out = col.toks;
        }
        return out;
    };
    const std::vector<int32_t> mb_on  = run_temp(0.8f);
    std::vector<int32_t>       mb_off;
    {
        EnvGuard ct1("STATOR_NO_V21_MTP_CONF_TRUNC", "1");
        mb_off = run_temp(0.8f);
    }
    chk(mb_on.size() == 24u && mb_on == mb_off,
        "Mode B (T=0.8) with CONF_TRUNC on vs off: identical seeded output (%zu tokens)", mb_on.size());
    on->stop();
}

} // namespace

// v0.21 HEAD_R1_V2 test-only hooks (defined in src/models/qwen4/kernels/qw4_head_screen.cu).
namespace stator::qwen4 {
Status head_screen_v21_r1_attrs_for_test(uint32_t* local_bytes, uint32_t* num_regs, uint32_t* static_smem);
Status head_screen_pass1_c1_for_test(CudaStream& s, const HeadScreenState& st, const BufferView& x, uint32_t* kernel);
Status head_screen_v21_r1_plan_for_test(CudaStream& s, const HeadScreenState& st, uint32_t* eligible, uint32_t* grid);
} // namespace stator::qwen4

namespace {

constexpr const char* kV21HeadEnv = "STATOR_NO_V21_HEAD_R1_V2";

// lm_head as w2_build_head, plus exact ties: every 23rd row (v % 23 == 7) repeats row v - 1.
bool v21_build_head(uint32_t V, uint32_t D, W2Head* h) {
    std::vector<uint16_t> w(size_t(V) * D);
    for (uint32_t v = 0; v < V; ++v) {
        uint16_t* row = w.data() + size_t(v) * D;
        if (v % 23u == 7u) {
            std::memcpy(row, row - D, size_t(D) * 2u);
            continue;
        }
        const uint32_t kind = (v % 17u == 3u) ? g_rng.below(5) : 5u;
        for (uint32_t d = 0; d < D; ++d) {
            uint16_t e = 0;
            switch (kind) {
                case 0: e = 0x0000u; break;
                case 1: e = static_cast<uint16_t>((g_rng.below(2) ? 0x8000u : 0u) | (1u + g_rng.below(0x7Fu))); break;
                case 2: e = f2bf(uni(-3.0e4f, 3.0e4f)); break;
                case 3: e = f2bf(-uni(0.01f, 1.0f)); break;
                case 4: e = (d % 37u == 0u) ? (g_rng.below(2) ? uint16_t(0x3F80u) : uint16_t(0xBF80u)) : uint16_t(0u); break;
                default: e = f2bf(uni(-0.5f, 0.5f)); break;
            }
            row[d] = e;
        }
    }
    h->lm = buf_from(w);
    h->V  = V;
    h->D  = D;
    const Status r = frame([&](CudaStream& s) {
        PROP_TRY(head_screen_build(*g_gpu->dev, s, h->lm.view(), V, D, &h->st));
        return head_screen_build_draft_nvfp4(*g_gpu->dev, s, h->lm.view(), V, D, &h->st);
    });
    if (!r.ok()) {
        std::printf("    ! head_screen_build(+draft) V=%u D=%u: %s\n", V, D, r.message.c_str());
        return false;
    }
    return true;
}

// One c = 1 Tier-1 pass (exactly qw4_head_screen_candidates' dispatch, live flags) on a canary-filled st.approx.
bool v21_head_pass1(const W2Head& h, const Buf& x, uint32_t* kernel, std::vector<uint8_t>* approx,
                    unsigned long long* key) {
    const Status st = frame([&](CudaStream& s) {
        if (cudaMemsetAsync(h.st.approx.view().dev_ptr<void>(), 0xA5, size_t(h.V) * 4u,
                            static_cast<cudaStream_t>(s.raw_stream())) != cudaSuccess) {
            return Status::Err(ErrorCode::BackendError, "cudaMemsetAsync(approx canary)");
        }
        return head_screen_pass1_c1_for_test(s, h.st, x.at(0, uint64_t(h.D) * 2u), kernel);
    });
    if (!st.ok()) {
        std::printf("    ! head_screen_pass1_c1_for_test V=%u D=%u: %s\n", h.V, h.D, st.message.c_str());
        return false;
    }
    approx->resize(size_t(h.V) * 4u);
    Qw4HeadScreenWork wk{};
    const bool ok = cudaMemcpy(approx->data(), h.st.approx.view().dev_ptr<const void>(), approx->size(),
                               cudaMemcpyDeviceToHost) == cudaSuccess &&
                    head_screen_read_work(*g_gpu->stream, h.st, &wk).ok();
    *key = wk.approx_best_key;
    return ok;
}

// Full lossless c = 1 head (Tier 1 + exact + candidates + Tier 2): token, logit bits, Tier-1 candidate count.
bool v21_head_full(const W2Head& h, const Buf& x, int32_t* tok, uint32_t* logit_bits, uint32_t* cand) {
    const Buf    ot = make_buf(4u), ol = make_buf(4u);
    const Status st = frame([&](CudaStream& s) {
        return qw4_head_screen_candidates(s, h.st, h.lm.view(), x.at(0, uint64_t(h.D) * 2u), ot.at(0, 4u),
                                          ol.at(0, 4u));
    });
    Qw4HeadScreenWork wk{};
    const bool        ok = st.ok() && head_screen_read_work(*g_gpu->stream, h.st, &wk).ok();
    *tok                 = *ot.as<int32_t>();
    std::memcpy(logit_bits, ol.h(), 4u);
    *cand = wk.tier1_cand_count;
    return ok;
}

void v21_head_case(uint32_t V, uint32_t D, Tally& t, uint32_t* n_v21) {
    W2Head h;
    if (!v21_build_head(V, D, &h)) {
        t.fail("V=%u D=%u: head build failed", V, D);
        return;
    }
    const bool elig = (D % 64u) == 0u && D <= 2048u;
    {
        uint32_t e = 7u, g = 0u;
        if (!head_screen_v21_r1_plan_for_test(*g_gpu->stream, h.st, &e, &g).ok() || e != (elig ? 1u : 0u) ||
            (elig && (g < 1u || g > (V + 7u) / 8u))) {
            t.fail("V=%u D=%u: v21 plan eligibility %u / grid %u unexpected", V, D, e, g);
        }
    }
    for (uint32_t trial = 0; trial < 3u; ++trial) {
        // Random, edge-heavy (+-0 / subnormals / +-64), and all-zero activations.
        const std::vector<uint16_t> xv = trial == 0u ? v20_acts(D)
                                         : trial == 1u ? edge_bf16_vec(D, 50u)
                                                       : std::vector<uint16_t>(D, uint16_t(0u));
        const Buf                   x  = buf_from(xv);
        std::vector<uint8_t>        a[2];
        unsigned long long          key[2] = {0ull, 0ull};
        uint32_t                    kern[2] = {0u, 0u};
        int32_t                     tok[2] = {-1, -1};
        uint32_t                    lb[2] = {0u, 0u}, cd[2] = {0u, 0u};
        bool                        ok = true;
        for (uint32_t off = 0; off < 2u; ++off) {
            v20_flag(kV21HeadEnv, off == 1u);
            ok = v21_head_pass1(h, x, &kern[off], &a[off], &key[off]) && ok;
            ok = v21_head_full(h, x, &tok[off], &lb[off], &cd[off]) && ok;
            v20_flag(kV21HeadEnv, false);
        }
        if (!ok || kern[0] != (elig ? 21u : 12u) || kern[1] != 12u) {
            t.fail("V=%u D=%u trial %u: pass failed / kernels %u (on) %u (off)", V, D, trial, kern[0], kern[1]);
            continue;
        }
        *n_v21 += kern[0] == 21u ? 1u : 0u;
        if (a[0] != a[1] || key[0] != key[1]) {
            t.fail("V=%u D=%u trial %u: approx / approx_best_key (%llx vs %llx) v21 != v12", V, D, trial, key[0],
                   key[1]);
        }
        if (tok[0] != tok[1] || lb[0] != lb[1] || cd[0] != cd[1] || tok[0] < 0 || uint32_t(tok[0]) >= V) {
            t.fail("V=%u D=%u trial %u: token %d / %d, logit %08x / %08x, Tier-1 candidates %u / %u (on / off)", V, D,
                   trial, tok[0], tok[1], lb[0], lb[1], cd[0], cd[1]);
        }
    }
    ++t.seen;
}

// 21c. (GPU) HEAD_R1_V2: attributes, live toggle, approx / best key / token BITWISE == v12 (full Qwen4 vocab + edges).
void prop_v21_head_r1() {
    section("21c. v0.21 HEAD_R1_V2: qw4_head_screen_pass1_nvfp4_v21 approx / best key / token == v12 BITWISE");
    {
        uint32_t     lb = 99u, rg = 999u, sm = 99999u;
        const Status ls = head_screen_v21_r1_attrs_for_test(&lb, &rg, &sm);
        chk(ls.ok() && lb == 0u && rg <= 128u && sm + 2048u * 4u <= 49152u,
            "qw4_head_screen_pass1_nvfp4_v21: LOCAL %u B (== 0), REG %u (<= 128), static SMEM %u B + D * 4 <= 48 KiB %s",
            lb, rg, sm, ls.message.c_str());
    }
    {
        // Live toggle (no static caching): =1 -> unset -> "0" -> =1 => v12 / v21 / v21 / v12, identical approx / keys.
        W2Head h;
        if (v21_build_head(300u, 256u, &h)) {
            const Buf                x       = buf_from(v20_acts(256u));
            uint32_t                 k[4]    = {0u, 0u, 0u, 0u};
            std::vector<uint8_t>     a[4];
            unsigned long long       ks[4]   = {0ull, 0ull, 0ull, 0ull};
            const char*              vals[4] = {"1", nullptr, "0", "1"};
            bool                     ok      = true;
            for (uint32_t i = 0; i < 4u; ++i) {
                if (vals[i] != nullptr) {
                    ::setenv(kV21HeadEnv, vals[i], 1);
                } else {
                    ::unsetenv(kV21HeadEnv);
                }
                ok = v21_head_pass1(h, x, &k[i], &a[i], &ks[i]) && ok;
            }
            ::unsetenv(kV21HeadEnv);
            chk(ok && k[0] == 12u && k[1] == 21u && k[2] == 21u && k[3] == 12u && a[0] == a[1] && a[1] == a[2] &&
                    a[2] == a[3] && ks[0] == ks[1] && ks[1] == ks[2] && ks[2] == ks[3],
                "live env toggle: =1 -> kernel %u, unset -> %u, \"0\" -> %u, =1 -> %u (12 / 21 / 21 / 12), approx and "
                "best keys identical across all four", k[0], k[1], k[2], k[3]);
        } else {
            chk(false, "live env toggle: head build failed");
        }
    }
    // Full Qwen4 head (V = 248320, D = 2048: ~1.75 GiB incl. FP8 / NVFP4 copies, freed at the end of its case), odd V
    // tails, V = 1, D = 1024 / 256 / 64 (1 chunk per lane / lanes without chunks), and ineligible D = 96 (D % 64 != 0)
    // / 4096 (> 2048) => v12 both ways.
    struct Shape {
        uint32_t V, D;
    };
    static const Shape kShapes[] = {{248320u, 2048u}, {3001u, 2048u}, {1u, 2048u}, {1000u, 1024u},
                                    {40000u, 256u},   {77u, 64u},     {257u, 96u}, {500u, 4096u}};
    Tally    t;
    uint32_t n_v21 = 0u;
    for (const Shape& s : kShapes) v21_head_case(s.V, s.D, t, &n_v21);
    chk(t.bad == 0 && t.seen == sizeof(kShapes) / sizeof(kShapes[0]) && n_v21 == 18u,
        "%zu heads x 3 activations: approx [V] + approx_best_key BITWISE == STATOR_NO_V21_HEAD_R1_V2=1 (%u v21 launches, "
        "== 18), full c = 1 head token / logit / Tier-1 count on == off (%zu failures)",
        sizeof(kShapes) / sizeof(kShapes[0]), n_v21, t.bad);
    ::unsetenv(kV21HeadEnv);
}

// 21d. (GPU, Qwen4 bundle) T = 0 tokens: --spec off with HEAD_R1_V2 default == =1, and --spec mtp with =1 == --spec off.
void prop_v21_head_r1_engine() {
    section("21d. v0.21 HEAD_R1_V2 engine: T = 0 tokens default == STATOR_NO_V21_HEAD_R1_V2=1 (spec off / mtp)");
    std::string bundle;
    if (!find_qwen4_bundle(&bundle)) {
        std::printf("  SKIP: no Qwen4 bundle ($STATOR_QWEN4_FIXTURE_DIR/tiny.stator or $STATOR_QWEN4_BUNDLE)\n");
        return;
    }
    constexpr uint32_t                kToks = 40;
    std::vector<std::vector<int32_t>> prompts;
    std::vector<std::vector<int32_t>> ref[2];
    for (uint32_t pass = 0; pass < 2u; ++pass) {
        EnvGuard                     hg(kV21HeadEnv, pass == 1u ? "1" : nullptr);
        std::unique_ptr<Qwen4Engine> off;
        const Status                 st = open_engine(bundle, stator::SpecMode::Off, &off);
        if (!st.ok() || !off) {
            chk(false, "spec-off engine create/start (pass %u): %s", pass, st.message.c_str());
            return;
        }
        if (prompts.empty()) {
            const uint32_t vocab = off->config().vocab;
            const int32_t  eos   = off->config().eos_id;
            for (uint32_t len : {9u, 40u, 77u}) prompts.push_back(v18_prompt(len, vocab, eos, false));
        }
        for (const auto& p : prompts) ref[pass].push_back(run_wave(*off, {p}, {kToks}, false).toks[0]);
        off->stop();
    }
    chk(ref[0] == ref[1], "--spec off: T=0 tokens with v0.21 HEAD_R1_V2 == STATOR_NO_V21_HEAD_R1_V2=1 (%zu prompts)",
        prompts.size());
    EnvGuard                     hg(kV21HeadEnv, "1");
    std::unique_ptr<Qwen4Engine> mtp;
    const Status                 st = open_engine(bundle, stator::SpecMode::Mtp, &mtp);
    if (!st.ok() || !mtp) {
        std::printf("  SKIP: spec-mtp engine unavailable on this bundle (%s)\n", st.message.c_str());
        return;
    }
    bool ok = true;
    for (size_t i = 0; i < prompts.size(); ++i) {
        ok = all_match(run_wave(*mtp, {prompts[i]}, {kToks}, false), {ref[0][i]}, {kToks}) && ok;
    }
    chk(ok, "--spec mtp with STATOR_NO_V21_HEAD_R1_V2=1: T=0 tokens == --spec off default");
    mtp->stop();
}

// =================================================================================================================
// 22. v0.22 PROMPT_LOOKUP (pure CPU): PromptLookupDrafter + MtpLookupSyncTracker
// =================================================================================================================
constexpr const char* kV22NoLookupEnv = "STATOR_NO_V22_PROMPT_LOOKUP";
constexpr const char* kV22MinGramEnv  = "STATOR_V22_LOOKUP_MIN_GRAM";

bool v22_heap_in_use(size_t* out) {
#if STATOR_V22_HAVE_MALLINFO2
    const struct mallinfo2 mi = ::mallinfo2();
    *out                      = mi.uordblks + mi.hblkhd;
    return true;
#else
    *out = 0;
    return false;
#endif
}

// Independent brute-force oracle of PromptLookupDrafter::propose_with: live window [lo, L) of the full sequence, for
// g = min(4, avail - 1) .. min_gram, walk end positions e = L - 2 down to lo + g - 1 (== the most-recent-first chain of
// the g-gram table under lag-1 insertion), count those in the suffix's bucket, stop after kLookupMaxCandidates, first
// exact g-token match wins and yields min(max_k, kMaxMtpK, L - 1 - e) continuation tokens.
uint32_t v22_oracle(const std::vector<int32_t>& seq, uint32_t window, uint32_t bucket_mask, uint32_t max_k,
                    uint32_t min_gram, int32_t* out, uint32_t* out_gram) {
    *out_gram = 0u;
    if (max_k == 0u) {
        return 0u;
    }
    const uint32_t eff   = std::min(max_k, kMaxMtpK);
    const uint32_t mg    = std::clamp(min_gram, kLookupMinGramLo, kLookupMaxGram);
    const uint32_t L     = static_cast<uint32_t>(seq.size());
    const uint32_t lo    = L > window ? L - window : 0u;
    const uint32_t avail = L - lo;
    if (avail < mg + 1u) {
        return 0u;
    }
    for (uint32_t g = std::min(kLookupMaxGram, avail - 1u); g >= mg; --g) {
        const int32_t* suf    = seq.data() + (L - g);
        const uint32_t b      = PromptLookupDrafter::gram_bucket(suf, g, bucket_mask);
        uint32_t       probes = 0u;
        for (uint32_t e = L - 2u; e >= lo + g - 1u; --e) { // lo + g - 1 >= 1: never wraps
            const int32_t* gp = seq.data() + (e + 1u - g);
            if (PromptLookupDrafter::gram_bucket(gp, g, bucket_mask) != b) {
                continue;
            }
            if (++probes > kLookupMaxCandidates) {
                break;
            }
            if (std::equal(gp, gp + g, suf)) {
                const uint32_t k = std::min(eff, L - 1u - e);
                for (uint32_t i = 0; i < k; ++i) out[i] = seq[e + 1u + i];
                *out_gram = g;
                return k;
            }
        }
    }
    return 0u;
}

int32_t v22_rand_token(uint32_t alphabet) {
    static const int32_t kExtreme[] = {0, 248319, std::numeric_limits<int32_t>::max(), -1,
                                       std::numeric_limits<int32_t>::min()};
    if (g_rng.below(64u) == 0u) {
        return kExtreme[g_rng.below(5u)];
    }
    return static_cast<int32_t>(g_rng.below(alphabet));
}

// Compare drafter vs oracle for one (max_k, min_gram); returns true on exact agreement.
bool v22_agree(const PromptLookupDrafter& d, const std::vector<int32_t>& seq, uint32_t max_k, uint32_t min_gram,
               uint32_t* out_k = nullptr) {
    int32_t        a[kMaxMtpK + 1u] = {};
    int32_t        b[kMaxMtpK + 1u] = {};
    uint32_t       la = 0xFFFFFFFFu, ga = 0xFFFFFFFFu, gb = 0u;
    const uint32_t ka = d.propose_with(max_k, min_gram, a, &la, &ga);
    const uint32_t kb = v22_oracle(seq, d.window(), d.bucket_mask(), max_k, min_gram, b, &gb);
    if (out_k != nullptr) *out_k = ka;
    const uint32_t L  = static_cast<uint32_t>(seq.size());
    const uint32_t lo = L > d.window() ? L - d.window() : 0u;
    return ka == kb && la == ka && ga == gb && std::equal(a, a + ka, b) && d.total_tokens() == uint64_t(L) &&
           d.window_start() == uint64_t(lo) && ka <= std::min(max_k, kMaxMtpK);
}

// Randomized append / propose stream (copy runs => long repeated spans, incl. copies from evicted history) checked
// against the oracle every `oracle_every` steps. Occasionally reset(max_len) / seed_prompt(tail).
void v22_stress(uint32_t cap, uint32_t steps, uint32_t oracle_every, Tally& t, uint64_t* hits, uint64_t* checks) {
    PromptLookupDrafter  d(cap);
    std::vector<int32_t> seq;
    seq.reserve(size_t(steps) * 8u + 64u);
    bool   copying = false;
    size_t src     = 0;
    for (uint32_t s = 0; s < steps; ++s) {
        const uint32_t ev = g_rng.below(20000u);
        if (ev == 0u) {
            const uint32_t opts[] = {0u, 5u, 16u, 40u, cap / 2u, cap, cap * 2u};
            const uint32_t ml     = opts[g_rng.below(7u)];
            d.reset(ml);
            seq.clear();
            copying              = false;
            const uint32_t w_exp = (ml > 0u && ml < cap) ? std::max(ml, kLookupMinWindow) : cap;
            if (d.window() != w_exp || d.total_tokens() != 0u) {
                t.fail("cap %u: reset(%u) window %u (want %u)", cap, ml, d.window(), w_exp);
            }
        } else if (ev == 1u && !seq.empty()) {
            const size_t         len = g_rng.below(static_cast<uint32_t>(seq.size()) + 1u);
            std::vector<int32_t> tail(seq.end() - static_cast<std::ptrdiff_t>(len), seq.end());
            d.seed_prompt(tail.data(), static_cast<uint32_t>(len));
            seq     = tail;
            copying = false;
        }
        int32_t        buf[8] = {};
        const uint32_t n = 1u + g_rng.below(8u);
        for (uint32_t i = 0; i < n; ++i) {
            int32_t tok = 0;
            if (copying && g_rng.below(16u) != 0u) {
                tok = seq[src++];
            } else {
                copying = !seq.empty() && g_rng.below(3u) == 0u;
                if (copying) {
                    const uint32_t span = static_cast<uint32_t>(std::min<size_t>(seq.size(), size_t(cap) * 2u + 8u));
                    src                 = seq.size() - 1u - g_rng.below(span);
                    tok                 = seq[src++];
                } else {
                    tok = v22_rand_token(24u);
                }
            }
            buf[i] = tok;
            seq.push_back(tok); // reserved: src stays valid
        }
        d.append_tokens(buf, n);
        if (s % oracle_every == 0u) {
            const uint32_t mk = g_rng.below(10u);
            const uint32_t mg = 2u + g_rng.below(3u);
            uint32_t       k  = 0u;
            ++t.seen;
            ++*checks;
            if (!v22_agree(d, seq, mk, mg, &k)) {
                t.fail("cap %u step %u (L %zu, window %u): max_k %u min_gram %u drafter != oracle", cap, s, seq.size(),
                       d.window(), mk, mg);
            }
            *hits += k != 0u ? 1u : 0u;
        }
    }
}

void v22_build(PromptLookupDrafter& d, const std::vector<int32_t>& seq) {
    d.reset(0u);
    d.append_tokens(seq.data(), static_cast<uint32_t>(seq.size()));
}

bool v22_span_ok(const MtpCatchupSpan& sp, uint32_t start, uint32_t count, const std::vector<int32_t>& truth,
                 uint32_t cap) {
    bool ok = sp.start_pos == start && sp.count == count && sp.end_pos == start + count;
    if (count == 0u) {
        return ok && sp.tokens == nullptr && sp.xprev_slots == nullptr;
    }
    if (sp.tokens == nullptr || sp.xprev_slots == nullptr) {
        return false;
    }
    for (uint32_t i = 0; i < count; ++i) {
        ok = ok && sp.tokens[i] == truth[size_t(start) + i] && sp.xprev_slots[i] == (start + i) % cap;
    }
    return ok;
}

void prop_v22_prompt_lookup() {
    section("22. v0.22 PROMPT_LOOKUP (CPU): suffix n-gram drafter + MTP catch-up tracker");
    EnvGuard no_lookup_guard(kV22NoLookupEnv, nullptr);
    EnvGuard min_gram_guard(kV22MinGramEnv, nullptr);

    // ---- (a) live toggles ---------------------------------------------------------------------------------------
    {
        bool ok = prompt_lookup_v22_enabled();
        ::setenv(kV22NoLookupEnv, "0", 1);
        ok = ok && prompt_lookup_v22_enabled();
        ::setenv(kV22NoLookupEnv, "1", 1);
        ok = ok && !prompt_lookup_v22_enabled();
        ::setenv(kV22NoLookupEnv, "true", 1);
        ok = ok && !prompt_lookup_v22_enabled();
        ::setenv(kV22NoLookupEnv, "yes", 1);
        ok = ok && !prompt_lookup_v22_enabled();
        ::unsetenv(kV22NoLookupEnv);
        ok = ok && prompt_lookup_v22_enabled();
        chk(ok, "STATOR_NO_V22_PROMPT_LOOKUP: unset / \"0\" => on, \"1\" / \"true\" / \"yes\" => off, live per call");

        // Exact 4-gram match on an already-seeded drafter; the flag flips propose() live without re-seeding.
        const std::vector<int32_t> seq = {10, 11, 12, 13, 20, 21, 22, 5, 6, 10, 11, 12, 13};
        const int32_t              want[7] = {20, 21, 22, 5, 6, 10, 11};
        PromptLookupDrafter        d(64u);
        d.seed_prompt(seq.data(), static_cast<uint32_t>(seq.size()));
        int32_t  out[kMaxMtpK] = {};
        uint32_t len = 99u, gram = 99u;
        uint32_t k0  = d.propose(7u, out, &len, &gram);
        bool     on0 = k0 == 7u && len == 7u && gram == 4u && std::equal(out, out + 7, want);
        ::setenv(kV22NoLookupEnv, "1", 1);
        len           = 99u;
        gram          = 99u;
        const uint32_t k1  = d.propose(7u, out, &len, &gram);
        const bool     off = k1 == 0u && len == 0u && gram == 0u;
        ::setenv(kV22NoLookupEnv, "0", 1);
        std::fill(out, out + kMaxMtpK, 0);
        k0       = d.propose(7u, out, &len, &gram);
        bool on1 = k0 == 7u && len == 7u && gram == 4u && std::equal(out, out + 7, want);
        ::unsetenv(kV22NoLookupEnv);
        k0  = d.propose(7u, out, &len, &gram);
        on1 = on1 && k0 == 7u && std::equal(out, out + 7, want);
        chk(on0 && off && on1, "seeded 4-gram match: propose = 7 tokens; =1 => 0 (out_len 0) at once; \"0\" / unset "
                               "=> the same 7 tokens again without re-seeding");

        // Pure min-gram parser.
        const bool parse_ok =
            parse_prompt_lookup_min_gram(nullptr) == 3u && parse_prompt_lookup_min_gram("") == 3u &&
            parse_prompt_lookup_min_gram("0") == 3u && parse_prompt_lookup_min_gram("1") == 3u &&
            parse_prompt_lookup_min_gram("2") == 2u && parse_prompt_lookup_min_gram("3") == 3u &&
            parse_prompt_lookup_min_gram("4") == 4u && parse_prompt_lookup_min_gram("5") == 3u &&
            parse_prompt_lookup_min_gram("abc") == 3u && parse_prompt_lookup_min_gram("-3") == 3u &&
            parse_prompt_lookup_min_gram("22") == 3u && parse_prompt_lookup_min_gram("4 ") == 3u &&
            kDefaultLookupMinGram == 3u;
        chk(parse_ok, "parse_prompt_lookup_min_gram: \"2\"/\"3\"/\"4\" exact, nullptr/\"\"/0/1/5/abc/-3/22/\"4 \" => 3");

        // Live min-gram: histories with ONLY a 2-gram / ONLY a 3-gram / ONLY a 4-gram earlier occurrence.
        struct Case {
            std::vector<int32_t> seq;
            uint32_t             gram;   // matched n-gram length when allowed
            uint32_t             k;      // proposal length (max_k = 7)
            int32_t              first;  // first proposed token
        };
        const Case cases[] = {
            {{1, 2, 3, 7, 8, 9, 2, 3}, 2u, 5u, 7},
            {{5, 1, 2, 3, 7, 8, 9, 6, 1, 2, 3}, 3u, 7u, 7},
            {{1, 2, 3, 4, 7, 8, 1, 2, 3, 4}, 4u, 6u, 7},
        };
        struct V22Env {
            const char* v;
            uint32_t    mg;
        };
        const V22Env envs[] = {{nullptr, 3u}, {"2", 2u}, {"3", 3u}, {"4", 4u}, {"7", 3u}, {"x", 3u}};
        bool         live   = true;
        for (const Case& c : cases) {
            PromptLookupDrafter cd(64u);
            cd.seed_prompt(c.seq.data(), static_cast<uint32_t>(c.seq.size()));
            for (const V22Env& e : envs) {
                if (e.v != nullptr) {
                    ::setenv(kV22MinGramEnv, e.v, 1);
                } else {
                    ::unsetenv(kV22MinGramEnv);
                }
                int32_t        o[kMaxMtpK] = {};
                uint32_t       l = 99u, g = 99u;
                const uint32_t k        = cd.propose(7u, o, &l, &g);
                const bool     expected = c.gram >= e.mg;
                live = live && prompt_lookup_min_gram_v22() == e.mg &&
                       (expected ? (k == c.k && l == k && g == c.gram && o[0] == c.first)
                                 : (k == 0u && l == 0u && g == 0u));
            }
        }
        ::unsetenv(kV22MinGramEnv);
        chk(live, "STATOR_V22_LOOKUP_MIN_GRAM live: 2-gram-only / 3-gram-only / 4-gram-only histories match iff gram "
                  ">= min_gram (unset / invalid => 3), re-read on every propose()");
    }

    // ---- (b) memory budget, 0 heap allocations after init, wraparound safety ------------------------------------
    {
        PromptLookupDrafter big;
        PromptLookupDrafter r100(100u), r0(0u), rhuge(1u << 20), rb(64u, 1u << 20), rb2(1000u, 100u);
        const bool          mem_ok =
            big.capacity() == 65536u && big.buckets() == 32768u && big.memory_bytes() == 1441792u &&
            big.memory_bytes() < 2u * 1024u * 1024u && r100.capacity() == 128u && r100.buckets() == 64u &&
            r0.capacity() == 64u && r0.buckets() == 64u && rhuge.capacity() == 65536u && rb.buckets() == 65536u &&
            rb.memory_bytes() < 2u * 1024u * 1024u && rb2.capacity() == 1024u && rb2.buckets() == 128u &&
            big.window() == 65536u && big.total_tokens() == 0u;
        chk(mem_ok, "footprint: default 64K ring + 3 x 32K-bucket tables = %zu B (1.375 MiB < 2 MiB); capacity / "
                    "buckets rounded to powers of 2 and clamped (100 -> 128, 0 -> 64, 2^20 -> 65536)",
            big.memory_bytes());
        MtpLookupSyncTracker trk;
        chk(trk.capacity() == kDefaultMtpCatchupCap && trk.memory_bytes() == 3u * 4u * kDefaultMtpCatchupCap &&
                trk.memory_bytes() < 4096u,
            "MtpLookupSyncTracker default: %u pending rows, %zu B host metadata", trk.capacity(), trk.memory_bytes());
    }
    {
        static const uint32_t kCaps[] = {64u, 128u, 256u, kDefaultLookupCapacity};
        std::vector<int32_t>  prompt(3000u);
        for (int32_t& v : prompt) v = v22_rand_token(32u);
        bool     all_ok      = true;
        bool     heap_probe  = false;
        uint64_t total_hits  = 0u;
        double   ns_per_prop = 0.0;
        for (uint32_t cap : kCaps) {
            PromptLookupDrafter              d(cap);
            MtpLookupSyncTracker             tr(64u);
            const PromptLookupBufferSnapshot snap0 = d.buffer_snapshot();
            const void* tb0[3] = {tr.buffer_id(0u), tr.buffer_id(1u), tr.buffer_id(2u)};
            int32_t     recent[1024] = {};
            uint32_t    rpos = 0u, src = 0u;
            bool        copying = false;
            uint64_t    hits = 0u, mtp_steps = 0u;
            size_t      h0 = 0u, h1 = 0u;
            // ---- measured window: no printf / chk / std::vector growth below ----
            heap_probe     = v22_heap_in_use(&h0);
            const auto t0  = std::chrono::steady_clock::now();
            d.reset(0u);
            d.seed_prompt(prompt.data(), static_cast<uint32_t>(prompt.size()));
            tr.reset(static_cast<uint32_t>(prompt.size()));
            for (uint32_t s = 0; s < 100000u; ++s) {
                int32_t        buf[8] = {};
                const uint32_t n = 1u + g_rng.below(8u);
                for (uint32_t i = 0; i < n; ++i) {
                    int32_t tok = 0;
                    if (copying && g_rng.below(12u) != 0u) {
                        tok = recent[src++ & 1023u];
                    } else if (rpos > 8u && g_rng.below(3u) == 0u) {
                        copying = true;
                        src     = rpos - 1u - g_rng.below(std::min(rpos, 1000u));
                        tok     = recent[src++ & 1023u];
                    } else {
                        copying = false;
                        tok     = v22_rand_token(32u);
                    }
                    buf[i]                    = tok;
                    recent[rpos++ & 1023u]    = tok;
                }
                d.append_tokens(buf, n);
                int32_t        out[kMaxMtpK] = {};
                uint32_t       ol = 0u;
                const uint32_t k  = d.propose(7u, out, &ol);
                hits += k != 0u ? 1u : 0u;
                // Tracker: lookup steps record skipped rows; every few steps catch up + one MTP step.
                if (!tr.record_committed_tokens(tr.trunk_pos(), buf, n)) {
                    tr.reset(tr.trunk_pos());
                }
                if (s % 7u == 0u) {
                    MtpCatchupSpan sp{};
                    while (tr.needs_catchup()) tr.consume_mtp_catchup(5u, &sp);
                    mtp_steps += tr.record_mtp_synced_step(tr.mtp_synced_pos(), 1u + (s & 3u)) ? 1u : 0u;
                }
                if (s % 25000u == 24999u) {
                    d.reset((s & 1u) != 0u ? 100u : 0u);
                    d.seed_prompt(prompt.data(), static_cast<uint32_t>(prompt.size()));
                }
            }
            const auto t1 = std::chrono::steady_clock::now();
            v22_heap_in_use(&h1);
            // ---- end of measured window ----
            const bool same_bufs = d.buffer_snapshot() == snap0 && tr.buffer_id(0u) == tb0[0] &&
                                   tr.buffer_id(1u) == tb0[1] && tr.buffer_id(2u) == tb0[2];
            const bool ok = same_bufs && (!heap_probe || h1 == h0) && hits > 1000u && mtp_steps > 10000u;
            all_ok        = all_ok && ok;
            total_hits += hits;
            if (cap == kDefaultLookupCapacity) {
                ns_per_prop = std::chrono::duration<double, std::nano>(t1 - t0).count() / 100000.0;
            }
            if (!ok) {
                std::printf("    ! cap %u: buffers %s, heap %zu -> %zu (probe %d), hits %" PRIu64 ", mtp steps %" PRIu64
                            "\n",
                            cap, same_bufs ? "stable" : "MOVED", h0, h1, heap_probe ? 1 : 0, hits, mtp_steps);
            }
        }
        chk(all_ok, "0 heap allocations after init: reset + seed_prompt + 100K append_tokens / propose / tracker steps "
                    "per cap (64 / 128 / 256 / 65536): buffer identity stable%s; %" PRIu64 " lookup hits",
            heap_probe ? " and mallinfo2 in-use bytes unchanged" : " (mallinfo2 unavailable: identity only)",
            total_hits);
        std::printf("  info: default cap: %.0f ns per append + propose + tracker step (CPU)\n", ns_per_prop);
    }
    {
        // Multi-wraparound safety + exact oracle agreement (every step at small caps, sampled at 64K).
        struct Run {
            uint32_t cap, steps, every;
        };
        static const Run kRuns[] = {{64u, 100000u, 1u}, {128u, 100000u, 1u}, {256u, 60000u, 1u},
                                    {kDefaultLookupCapacity, 100000u, 211u}};
        for (const Run& r : kRuns) {
            Tally    t;
            uint64_t hits = 0u, checks = 0u;
            v22_stress(r.cap, r.steps, r.every, t, &hits, &checks);
            chk(t.bad == 0u && hits > checks / 20u,
                "cap %u: %u append steps (~%u ring wraps), %" PRIu64 " proposals == brute-force bucket-chain oracle "
                "(%" PRIu64 " hits, %zu mismatches)",
                r.cap, r.steps, r.steps * 4u / r.cap, checks, hits, t.bad);
        }
    }
    {
        // uint32 logical-position rebase: sequences placed just below the rebase point / at UINT32_MAX behave exactly
        // like a fresh drafter (and the oracle).
        static const uint32_t kOrigins[] = {kLookupRebaseAt - 300u, kLookupRebaseAt - 1u, 0xFFFFFFF0u, 0xFFFFFFFFu};
        Tally                 t;
        for (uint32_t origin : kOrigins) {
            for (uint32_t cap : {64u, 256u}) {
                PromptLookupDrafter  a(cap), b(cap);
                std::vector<int32_t> seq;
                a.reset_at_origin_for_test(origin, 0u);
                b.reset(0u);
                for (uint32_t s = 0; s < 3000u; ++s) {
                    const int32_t tok = (s > 16u && g_rng.below(2u) == 0u)
                                            ? seq[seq.size() - 1u - g_rng.below(std::min<uint32_t>(s, 80u))]
                                            : v22_rand_token(16u);
                    seq.push_back(tok);
                    a.append_tokens(&tok, 1u);
                    b.append_tokens(&tok, 1u);
                    const uint32_t mk = 1u + g_rng.below(7u), mg = 2u + g_rng.below(3u);
                    ++t.seen;
                    if (!v22_agree(a, seq, mk, mg) || !v22_agree(b, seq, mk, mg)) {
                        t.fail("origin 0x%08x cap %u step %u: rebased drafter != fresh drafter / oracle", origin, cap,
                               s);
                    }
                }
            }
        }
        chk(t.bad == 0u, "uint32 rebase: %zu proposals from origins near kLookupRebaseAt / UINT32_MAX == fresh drafter "
                         "== oracle (%zu mismatches)",
            t.seen, t.bad);
    }

    // ---- (c) exact-match accuracy edge cases --------------------------------------------------------------------
    {
        PromptLookupDrafter d(64u);
        int32_t             out[kMaxMtpK] = {};
        uint32_t            len = 99u, gram = 99u;
        // Empty / short histories; L == min_gram => 0; L == min_gram + 1 => exactly 1 token.
        d.reset(0u);
        bool short_ok = d.propose_with(7u, 2u, out, &len, &gram) == 0u && len == 0u && gram == 0u;
        for (uint32_t mg = 2u; mg <= 4u; ++mg) {
            for (uint32_t L = 0; L <= mg + 1u; ++L) {
                const std::vector<int32_t> seq(L, 7);
                v22_build(d, seq);
                const uint32_t k = d.propose_with(7u, mg, out, &len, &gram);
                short_ok = short_ok && (L <= mg ? (k == 0u && len == 0u) : (k == 1u && out[0] == 7 && gram == mg));
            }
        }
        chk(short_ok, "empty / short history: L <= min_gram => 0; L == min_gram + 1 (all equal) => 1 token at gram "
                      "min_gram (2, 3, 4)");

        // max_k clamp: 16 continuation tokens available.
        std::vector<int32_t> seq = {1, 2, 3, 4};
        for (int32_t v = 100; v < 112; ++v) seq.push_back(v);
        for (int32_t v : {1, 2, 3, 4}) seq.push_back(v);
        v22_build(d, seq);
        bool clamp_ok = true;
        for (uint32_t mk : {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 99u}) {
            std::fill(out, out + kMaxMtpK, -5);
            const uint32_t k    = d.propose_with(mk, 3u, out, &len, &gram);
            const uint32_t want = std::min(mk, kMaxMtpK);
            bool           ok   = k == want && len == want && (want == 0u ? gram == 0u : gram == 4u);
            for (uint32_t i = 0; i < want; ++i) ok = ok && out[i] == 100 + static_cast<int32_t>(i);
            clamp_ok = clamp_ok && ok;
        }
        clamp_ok = clamp_ok && d.propose_with(7u, 3u, out) == 7u && d.propose_with(7u, 3u, nullptr, &len) == 0u &&
                   len == 0u;
        const std::vector<int32_t> short_cont = {1, 2, 3, 4, 100, 1, 2, 3, 4};
        v22_build(d, short_cont);
        const int32_t sc_want[5] = {100, 1, 2, 3, 4};
        clamp_ok = clamp_ok && d.propose_with(7u, 3u, out, &len) == 5u && std::equal(out, out + 5, sc_want) &&
                   d.propose_with(3u, 3u, out, &len) == 3u && len == 3u;
        chk(clamp_ok, "max_k clamp: k == min(max_k, kMaxMtpK = 7, available continuation) for max_k 0..8 / 99; "
                      "out_len nullptr ok; out_tokens nullptr => 0");

        // Longest n-gram priority: an OLDER 4-gram beats a MORE RECENT 3-gram.
        const std::vector<int32_t> pri4 = {9, 1, 2, 3, 401, 402, 403, 7, 1, 2, 3, 301, 302, 9, 1, 2, 3};
        const std::vector<int32_t> pri3 = {8, 1, 2, 3, 401, 402, 403, 7, 1, 2, 3, 301, 302, 9, 1, 2, 3};
        const int32_t              w4[3] = {401, 402, 403};
        const int32_t              w3[3] = {301, 302, 9};
        v22_build(d, pri4);
        bool pri_ok = d.propose_with(3u, 3u, out, &len, &gram) == 3u && gram == 4u && std::equal(out, out + 3, w4);
        v22_build(d, pri3);
        pri_ok = pri_ok && d.propose_with(3u, 3u, out, &len, &gram) == 3u && gram == 3u && std::equal(out, out + 3, w3);
        // Most-recent priority within one n-gram length.
        const std::vector<int32_t> rec = {1, 2, 3, 4, 1001, 1, 2, 3, 4, 1002, 1, 2, 3, 4, 1003, 1, 2, 3, 4};
        v22_build(d, rec);
        pri_ok = pri_ok && d.propose_with(1u, 3u, out, &len, &gram) == 1u && out[0] == 1003 && gram == 4u;
        // Repeated proposes are side-effect free.
        int32_t out2[kMaxMtpK] = {};
        pri_ok = pri_ok && d.propose_with(7u, 2u, out, &len) == d.propose_with(7u, 2u, out2) &&
                 std::equal(out, out + len, out2);
        chk(pri_ok, "priority: older 4-gram [401..] beats newer 3-gram [301..]; 3-gram used when no 4-gram; most "
                    "recent of 3 identical 4-grams (1003) wins; propose() is const / repeatable");

        // Extreme int32 token ids.
        const int32_t imax = std::numeric_limits<int32_t>::max(), imin = std::numeric_limits<int32_t>::min();
        const std::vector<int32_t> ext = {0, 248319, imax, -1, imin, 5, 0, 248319, imax, -1};
        const int32_t              we[6] = {imin, 5, 0, 248319, imax, -1};
        v22_build(d, ext);
        chk(d.propose_with(7u, 3u, out, &len, &gram) == 6u && gram == 4u && std::equal(out, out + 6, we) &&
                v22_agree(d, ext, 7u, 2u),
            "extreme token ids (0, 248319, INT32_MAX, -1, INT32_MIN): exact 6-token continuation, no UB");
    }
    {
        // Bounded <= 8 probe scan: T = [500..503] -> 777, then c colliding (same bucket, different) 4-grams, then T.
        PromptLookupDrafter  d(64u);
        const uint32_t       mask = d.bucket_mask();
        const int32_t        T[4] = {500, 501, 502, 503};
        const uint32_t       bT   = PromptLookupDrafter::gram_bucket(T, 4u, mask);
        std::vector<int32_t> body = {500, 501, 502, 503, 777};
        auto finalize = [&](const std::vector<int32_t>& b) {
            std::vector<int32_t> f = b;
            f.insert(f.end(), T, T + 4);
            return f;
        };
        auto colliders = [&](const std::vector<int32_t>& f) {
            uint32_t c = 0u;
            for (size_t e = 4u; e + 2u <= f.size(); ++e) { // e in (e_T = 3, L - 2]
                if (PromptLookupDrafter::gram_bucket(f.data() + e - 3u, 4u, mask) == bT) ++c;
            }
            return c;
        };
        // Junction grams of the initial body may already share T's bucket (hash-dependent): start from that count.
        const uint32_t c0  = colliders(finalize(body));
        bool           ok  = c0 <= 3u;
        uint32_t       sep = 30000u;
        int32_t        out[kMaxMtpK] = {};
        uint32_t       len = 0u, gram = 0u;
        for (uint32_t c = c0; c <= 10u && ok; ++c) {
            const std::vector<int32_t> f = finalize(body);
            ok = ok && colliders(f) == c;
            d.seed_prompt(f.data(), static_cast<uint32_t>(f.size()));
            const uint32_t k4 = d.propose_with(7u, 4u, out, &len, &gram);
            ok = ok && (c < kLookupMaxCandidates ? (k4 >= 1u && gram == 4u && out[0] == 777) : k4 == 0u);
            ok = ok && v22_agree(d, f, 7u, 4u) && v22_agree(d, f, 7u, 3u) && v22_agree(d, f, 7u, 2u);
            // Next collider: random 4-gram in T's bucket (!= T) plus a separator chosen so that exactly one more
            // colliding entry exists in the finalized sequence.
            bool added = false;
            for (uint32_t tries = 0; tries < 200000u && !added; ++tries) {
                int32_t g4[4];
                for (int32_t& v : g4) v = 10000 + static_cast<int32_t>(g_rng.below(10000u));
                if (PromptLookupDrafter::gram_bucket(g4, 4u, mask) != bT) continue;
                for (uint32_t st = 0; st < 64u && !added; ++st) {
                    std::vector<int32_t> nb = body;
                    nb.insert(nb.end(), g4, g4 + 4);
                    nb.push_back(static_cast<int32_t>(sep++));
                    if (colliders(finalize(nb)) == c + 1u) {
                        body  = nb;
                        added = true;
                    }
                }
            }
            ok = ok && added;
        }
        chk(ok, "bounded scan: with c = %u..7 newer same-bucket 4-grams the match (777) at chain depth c + 1 <= 8 is "
                "found; at depth 9..11 it is skipped (min_gram 4 => 0); all == oracle", c0);
    }
    {
        // seed_prompt skip-ahead equivalence (n = 300 > cap 64, and window 40 via reset(40)).
        bool eq = true;
        for (uint32_t ml : {0u, 40u}) {
            PromptLookupDrafter  a(64u), b(64u);
            std::vector<int32_t> seq(300u);
            for (int32_t& v : seq) v = static_cast<int32_t>(g_rng.below(6u));
            a.reset(ml);
            a.seed_prompt(seq.data(), 300u);
            b.reset(ml);
            for (int32_t v : seq) b.append_tokens(&v, 1u);
            for (uint32_t step = 0; step < 200u && eq; ++step) {
                for (uint32_t mk = 1u; mk <= kMaxMtpK; ++mk) {
                    for (uint32_t mg = 2u; mg <= 4u; ++mg) {
                        int32_t        oa[kMaxMtpK] = {}, ob[kMaxMtpK] = {};
                        uint32_t       ga = 0u, gb = 0u;
                        const uint32_t ka = a.propose_with(mk, mg, oa, nullptr, &ga);
                        const uint32_t kb = b.propose_with(mk, mg, ob, nullptr, &gb);
                        eq = eq && ka == kb && ga == gb && std::equal(oa, oa + ka, ob) && v22_agree(a, seq, mk, mg);
                    }
                }
                eq = eq && a.total_tokens() == b.total_tokens() && a.window_start() == b.window_start();
                const int32_t tok = static_cast<int32_t>(g_rng.below(6u));
                seq.push_back(tok);
                a.append_tokens(&tok, 1u);
                b.append_tokens(&tok, 1u);
            }
        }
        chk(eq, "seed_prompt(300 tokens) into cap 64 (window 64 and 40) == reset + 300 one-by-one appends: identical "
                "proposals for every max_k x min_gram over 200 further appends (and == oracle)");
    }

    // ---- (d) MtpLookupSyncTracker catch-up range invariants --------------------------------------------------------
    {
        MtpLookupSyncTracker tr(16u);
        tr.reset(100u);
        bool ok = !tr.needs_catchup() && tr.mtp_synced_pos() == 100u && tr.trunk_pos() == 100u &&
                  tr.pending_count() == 0u && tr.can_use_mtp() && tr.remaining_capacity() == 16u;
        const int32_t abc[3] = {11, 12, 13};
        uint32_t      slot   = 0u;
        ok = ok && tr.record_committed_tokens(100u, abc, 3u, &slot) && slot == 100u % 16u && tr.pending_count() == 3u &&
             tr.trunk_pos() == 103u && tr.mtp_synced_pos() == 100u && tr.needs_catchup();
        ok = ok && tr.record_committed_token(103u, 14, &slot) && slot == 103u % 16u && tr.pending_count() == 4u;
        ok = ok && tr.truncate_pending_to(102u) && tr.trunk_pos() == 102u && tr.pending_count() == 2u;
        ok = ok && !tr.truncate_pending_to(103u) && !tr.truncate_pending_to(99u) && tr.trunk_pos() == 102u;
        ok = ok && tr.record_committed_token(102u, 15, &slot) && slot == 102u % 16u;
        MtpCatchupSpan pk{}, sp{};
        ok = ok && tr.peek_mtp_catchup(2u, &pk) == 2u && pk.start_pos == 100u && pk.end_pos == 102u &&
             pk.tokens[0] == 11 && pk.tokens[1] == 12 && pk.xprev_slots[1] == 101u % 16u && tr.mtp_synced_pos() == 100u;
        ok = ok && tr.consume_mtp_catchup(1u, &sp) == 1u && sp.start_pos == 100u && sp.count == 1u && sp.tokens[0] == 11 &&
             sp.xprev_slots[0] == 4u && tr.mtp_synced_pos() == 101u;
        ok = ok && tr.consume_all_mtp_catchup(&sp) == 2u && sp.start_pos == 101u && sp.end_pos == 103u &&
             sp.tokens[0] == 12 && sp.tokens[1] == 15 && !tr.needs_catchup();
        ok = ok && tr.consume_all_mtp_catchup(&sp) == 0u && sp.count == 0u && sp.tokens == nullptr &&
             sp.start_pos == 103u;
        ok = ok && tr.record_mtp_synced_step(103u, 4u) && tr.mtp_synced_pos() == 107u && tr.trunk_pos() == 107u;
        ok = ok && tr.record_committed_tokens(107u, abc, 0u) && tr.pending_count() == 0u;
        chk(ok, "tracker walk-through: reset(P) / lookup batch + single / truncate (valid + invalid) / peek / chunked + "
                "full consume / MTP step: positions, tokens, xprev slots (p %% cap) exact");

        // Violations latch overflowed(); reset() restores.
        bool v = true;
        tr.reset(50u);
        v = v && !tr.record_committed_token(52u, 1) && tr.overflowed() && !tr.can_use_mtp() && !tr.needs_catchup() &&
            tr.pending_count() == 0u && tr.trunk_pos() == 53u; // gap
        tr.reset(50u);
        v = v && tr.record_committed_token(50u, 1) && !tr.record_committed_token(50u, 1) && tr.overflowed() &&
            tr.trunk_pos() == 51u; // duplicate
        tr.reset(50u);
        v = v && tr.record_committed_token(50u, 1) && !tr.record_mtp_synced_step(50u, 1u) && tr.overflowed() &&
            !tr.can_use_mtp(); // MTP step while catch-up pending
        tr.reset(50u);
        v = v && !tr.record_committed_tokens(50u, nullptr, 2u) && tr.overflowed() && tr.trunk_pos() == 52u;
        tr.reset(50u);
        std::vector<int32_t> many(17u, 3);
        v = v && !tr.record_committed_tokens(50u, many.data(), 17u) && tr.overflowed() && tr.trunk_pos() == 67u;
        tr.reset(50u);
        v = v && tr.record_committed_tokens(50u, many.data(), 16u) && tr.remaining_capacity() == 0u &&
            !tr.record_committed_token(66u, 3) && tr.overflowed() && tr.trunk_pos() == 67u;
        MtpCatchupSpan os{};
        v = v && tr.consume_all_mtp_catchup(&os) == 0u && os.count == 0u && !tr.truncate_pending_to(60u) &&
            !tr.record_committed_tokens(67u, many.data(), 0u);
        tr.reset(200u);
        v = v && !tr.overflowed() && tr.can_use_mtp() && tr.mtp_synced_pos() == 200u && tr.trunk_pos() == 200u &&
            tr.record_committed_token(200u, 9) && tr.needs_catchup();
        chk(v, "violations (gap, duplicate, MTP step with pending catch-up, null ids, > capacity batch / single) latch "
               "overflowed: can_use_mtp / needs_catchup false, trunk_pos still advances; reset(P2) restores");
    }
    {
        static const uint32_t kTrCaps[] = {1u, 3u, 8u, 16u, 64u, 256u};
        Tally                 t;
        uint64_t              n_lookup = 0u, n_mtp = 0u, n_over = 0u, n_trunc = 0u, n_consume = 0u;
        for (uint32_t trial = 0; trial < 500u; ++trial) {
            const uint32_t       cap = kTrCaps[g_rng.below(6u)];
            MtpLookupSyncTracker tr(cap);
            const void*          ids0[3] = {tr.buffer_id(0u), tr.buffer_id(1u), tr.buffer_id(2u)};
            const uint32_t       P       = 1u + g_rng.below(5000u);
            std::vector<int32_t> truth(size_t(P) + 2048u, 0);
            tr.reset(P);
            uint32_t synced = P, trunk = P;
            bool     ok     = tr.mtp_synced_pos() == P && tr.trunk_pos() == P && !tr.needs_catchup() &&
                      tr.can_use_mtp() && tr.pending_count() == 0u;
            for (uint32_t op = 0; op < 200u && ok; ++op) {
                const uint32_t kind = g_rng.below(10u);
                if (kind < 4u) { // lookup step committing n rows without mtp.layers.0
                    const uint32_t n = 1u + g_rng.below(8u);
                    if (size_t(trunk) + n + 8u > truth.size()) truth.resize(size_t(trunk) + n + 256u, 0);
                    for (uint32_t i = 0; i < n; ++i) truth[size_t(trunk) + i] = v22_rand_token(248320u);
                    const uint32_t base = trunk - synced;
                    const bool     fits = base + n <= cap;
                    if (g_rng.below(2u) == 0u) {
                        uint32_t   fs = 0xFFFFFFFFu;
                        const bool r  = tr.record_committed_tokens(trunk, truth.data() + trunk, n, &fs);
                        ok            = ok && r == fits && (!fits || fs == trunk % cap);
                    } else {
                        for (uint32_t i = 0; i < n; ++i) {
                            uint32_t   s  = 0xFFFFFFFFu;
                            const bool r  = tr.record_committed_token(trunk + i, truth[size_t(trunk) + i], &s);
                            const bool ex = base + i < cap;
                            ok            = ok && r == ex && (!r || s == (trunk + i) % cap);
                        }
                    }
                    if (fits) {
                        trunk += n;
                        ++n_lookup;
                    } else {
                        ok = ok && tr.overflowed() && !tr.can_use_mtp() && !tr.needs_catchup() &&
                             tr.pending_count() == 0u && tr.trunk_pos() == trunk + n;
                        trunk += n;
                        tr.reset(trunk);
                        synced = trunk;
                        ++n_over;
                    }
                } else if (kind < 6u) { // partial truncation / rollback of tentative rows
                    const uint32_t ne = synced + g_rng.below(trunk - synced + 1u);
                    ok = ok && !tr.truncate_pending_to(trunk + 1u) && (synced == 0u || !tr.truncate_pending_to(synced - 1u));
                    ok = ok && tr.truncate_pending_to(ne);
                    trunk = ne;
                    ++n_trunc;
                } else if (kind < 8u) { // chunked consume (optionally peeked first)
                    const uint32_t pend = trunk - synced;
                    const uint32_t m    = g_rng.below(pend + 3u);
                    const uint32_t ex   = std::min(m, pend);
                    if (g_rng.below(2u) == 0u) {
                        MtpCatchupSpan pk{};
                        ok = ok && tr.peek_mtp_catchup(m, &pk) == ex && v22_span_ok(pk, synced, ex, truth, cap) &&
                             tr.mtp_synced_pos() == synced;
                    }
                    MtpCatchupSpan sp{};
                    ok = ok && tr.consume_mtp_catchup(m, &sp) == ex && v22_span_ok(sp, synced, ex, truth, cap);
                    synced += ex;
                    ++n_consume;
                } else if (trunk > synced && g_rng.below(8u) == 0u) { // MTP step without catch-up => violation
                    ok = ok && !tr.record_mtp_synced_step(synced, 1u) && tr.overflowed() && !tr.can_use_mtp() &&
                         !tr.needs_catchup() && tr.trunk_pos() == trunk;
                    tr.reset(trunk);
                    synced = trunk;
                    ++n_over;
                } else { // catch up fully, then a normal MTP step
                    if (trunk > synced) {
                        MtpCatchupSpan sp{};
                        ok = ok && tr.consume_all_mtp_catchup(&sp) == trunk - synced &&
                             v22_span_ok(sp, synced, trunk - synced, truth, cap);
                        synced = trunk;
                    }
                    const uint32_t n = 1u + g_rng.below(8u);
                    ok               = ok && !tr.needs_catchup() && tr.record_mtp_synced_step(synced, n);
                    synced += n;
                    trunk = synced;
                    ++n_mtp;
                }
                ok = ok && tr.mtp_synced_pos() == synced && tr.trunk_pos() == trunk && synced <= trunk &&
                     tr.pending_count() == trunk - synced && trunk - synced <= cap &&
                     tr.needs_catchup() == (trunk > synced) && tr.can_use_mtp() && !tr.overflowed() &&
                     tr.remaining_capacity() == cap - (trunk - synced);
            }
            ok = ok && tr.buffer_id(0u) == ids0[0] && tr.buffer_id(1u) == ids0[1] && tr.buffer_id(2u) == ids0[2];
            ++t.seen;
            if (!ok) {
                t.fail("trial %u (cap %u, P %u): synced %u / %u, trunk %u / %u, overflowed %d", trial, cap, P,
                       tr.mtp_synced_pos(), synced, tr.trunk_pos(), trunk, tr.overflowed() ? 1 : 0);
            }
        }
        chk(t.bad == 0u && n_lookup > 1000u && n_mtp > 1000u && n_trunc > 1000u && n_consume > 1000u && n_over > 10u,
            "500 randomized Lookup <-> MTP trials (caps 1..256, ring wraparound): %" PRIu64 " lookup / %" PRIu64
            " MTP / %" PRIu64 " truncate / %" PRIu64 " consume / %" PRIu64 " overflow+reset ops, spans == ground "
            "truth, invariants hold (%zu failures)",
            n_lookup, n_mtp, n_trunc, n_consume, n_over, t.bad);
    }
}

} // namespace

namespace stator::qwen4 {
void qw4_v22_prompt_lookup_counts_for_test(uint64_t* lookup_steps, uint64_t* catchup_rows, bool reset = false) noexcept;
void qw4_v23_tree_counts_for_test(uint64_t* tree_steps, uint64_t* off_chain_wins, uint64_t* probes,
                                  uint64_t* catchup_rows, bool reset) noexcept;
} // namespace stator::qwen4

namespace {

// 22b. (GPU, Qwen4 bundle) E2E PromptLookup + MtpLookupSyncTracker engine integration:
//   * Verifies T = 0 tokens with SpecMode::Mtp (prompt lookup ON) == STATOR_NO_V22_PROMPT_LOOKUP=1 == SpecMode::Off
//     on both standard prompts and repetitive/copy prompts (forcing lookup steps and Lookup <-> MTP catch-up).
void prop_v22_prompt_lookup_engine() {
    section("22b. v0.22 PROMPT_LOOKUP engine: T = 0 tokens default == STATOR_NO_V22_PROMPT_LOOKUP=1 == --spec off");
    std::string bundle;
    if (!find_qwen4_bundle(&bundle)) {
        std::printf("  SKIP: no Qwen4 bundle ($STATOR_QWEN4_FIXTURE_DIR/tiny.stator or $STATOR_QWEN4_BUNDLE)\n");
        return;
    }
    constexpr uint32_t kToks = 48u;
    std::vector<std::vector<int32_t>> prompts;
    std::vector<std::vector<int32_t>> ref_off;
    {
        std::unique_ptr<Qwen4Engine> off;
        const Status                 st = open_engine(bundle, stator::SpecMode::Off, &off);
        if (!st.ok() || !off) {
            chk(false, "spec-off engine create/start: %s", st.message.c_str());
            return;
        }
        const uint32_t vocab = off->config().vocab;
        const int32_t  eos   = off->config().eos_id;
        prompts.push_back(v18_prompt(36u, vocab, eos, false));
        prompts.push_back(v18_prompt(75u, vocab, eos, true));
        // Build a copy/edit prompt guaranteed to trigger 4-gram PromptLookup entry at spec_step 0 and then fall back to
        // MTP catch-up: copy_p ends with [A, B, C] == copy_p[0..2], and we iterate a fixed point planting
        // [A, B, C, tok_0, tok_1, tok_2, mismatch] at copy_p[0..6] so lookup enters cleanly (accepted >= 2), extends
        // or verifies, and falls back to GPU MTP + flush_mtp_catchup on step 1+. Also add a short periodic suffix prompt
        // to exercise cyclic LZ77 extension (Bug A: K_lu < cap -> K_lu = cap) under T=0 parity.
        std::vector<int32_t> copy_p = v18_prompt(64u, vocab, eos, false);
        const int32_t        A = copy_p[0], B = copy_p[1], C = copy_p[2];
        copy_p.push_back(A);
        copy_p.push_back(B);
        copy_p.push_back(C);
        bool planted = false;
        for (uint32_t iter = 0; iter < 16u; ++iter) {
            const std::vector<int32_t> w = run_wave(*off, {copy_p}, {4u}, false).toks[0];
            if (w.size() >= 3u && copy_p[3] == w[0] && copy_p[4] == w[1]) {
                planted = true;
                break;
            }
            if (w.size() >= 3u) {
                copy_p[3] = w[0];
                copy_p[4] = w[1];
                copy_p[5] = w[2];
                // Force a mismatch after 3 tokens so lookup transitions cleanly back to GPU MTP + catchup.
                copy_p[6] = (copy_p[6] == eos || copy_p[6] + 1 >= static_cast<int32_t>(vocab)) ? 1 : copy_p[6] + 1;
            }
        }
        chk(planted, "planted 4-gram fixed point in copy_p");
        prompts.push_back(std::move(copy_p));

        std::vector<int32_t> cyc_p = v18_prompt(48u, vocab, eos, false);
        const int32_t        D = cyc_p[46], E = cyc_p[47];
        cyc_p[40] = D; cyc_p[41] = E; cyc_p[42] = D; cyc_p[43] = E; cyc_p[44] = D; cyc_p[45] = E;
        prompts.push_back(std::move(cyc_p));

        for (const auto& p : prompts) ref_off.push_back(run_wave(*off, {p}, {kToks}, false).toks[0]);
        off->stop();
    }

    EnvGuard                     lu0("STATOR_NO_V22_PROMPT_LOOKUP", nullptr);
    EnvGuard                     mg0("STATOR_V22_LOOKUP_MIN_GRAM", nullptr);
    std::unique_ptr<Qwen4Engine> mtp;
    {
        const Status st = open_engine(bundle, stator::SpecMode::Mtp, &mtp, /*max_draft_k=*/7u);
        if (!st.ok() || !mtp) {
            std::printf("  SKIP: spec-mtp engine unavailable on this bundle (%s)\n", st.message.c_str());
            return;
        }
    }
    qw4_v22_prompt_lookup_counts_for_test(nullptr, nullptr, /*reset=*/true);
    bool eq_on = true;
    for (size_t i = 0; i < prompts.size(); ++i) {
        const Wave w = run_wave(*mtp, {prompts[i]}, {kToks}, false);
        if (!all_match(w, {ref_off[i]}, {kToks})) eq_on = false;
    }
    uint64_t lu_steps = 0u, catch_rows = 0u;
    qw4_v22_prompt_lookup_counts_for_test(&lu_steps, &catch_rows, /*reset=*/true);
    chk(eq_on && lu_steps > 0u,
        "PromptLookup ON: T=0 tokens == --spec off across %zu prompts (non-vacuous lookup_steps=%" PRIu64
        ", catchup_rows=%" PRIu64 ")", prompts.size(), lu_steps, catch_rows);

    {
        EnvGuard lu1("STATOR_NO_V22_PROMPT_LOOKUP", "1");
        uint64_t tree_catch = 0u;
        qw4_v23_tree_counts_for_test(nullptr, nullptr, nullptr, nullptr, /*reset=*/true);
        bool eq_rb = true;
        for (size_t i = 0; i < prompts.size(); ++i) {
            const Wave w = run_wave(*mtp, {prompts[i]}, {kToks}, false);
            if (!all_match(w, {ref_off[i]}, {kToks})) eq_rb = false;
        }
        uint64_t rb_steps = 0u, rb_catch = 0u;
        qw4_v22_prompt_lookup_counts_for_test(&rb_steps, &rb_catch, /*reset=*/true);
        qw4_v23_tree_counts_for_test(nullptr, nullptr, nullptr, &tree_catch, /*reset=*/true);
        // v23: off-chain tree wins hand their non-MTP rows to the same catch-up replay; with lookup off every replayed
        // row must come from a tree step (none from lookup).
        chk(eq_rb && rb_steps == 0u && rb_catch <= tree_catch,
            "STATOR_NO_V22_PROMPT_LOOKUP=1 (live): T=0 tokens %s --spec off, 0 lookup steps (%" PRIu64 "), catch-up rows "
            "%" PRIu64 " <= v23 tree catch-up rows %" PRIu64,
            eq_rb ? "==" : "!=", rb_steps, rb_catch, tree_catch);
    }
    mtp->stop();
}

} // namespace

namespace stator::qwen4 {
void     qw4_v23_tree_counts_for_test(uint64_t* tree_steps, uint64_t* off_chain_wins, uint64_t* probes,
                                      uint64_t* catchup_rows, bool reset) noexcept;
uint64_t qw4_v23_tree_scratch_bytes_for_test(const Qwen4Engine& eng) noexcept;
} // namespace stator::qwen4

namespace {

// =================================================================================================================
// 23. (GPU, Qwen4 bundle) v23 confidence-adaptive tree speculation wired into Qwen4Engine (SpecMode::Mtp):
//   * T = 0 tokens with the tree path == --spec off token for token (G1), with the natural confidence gates
//     (p1 < 0.80 && p2 >= 0.15) AND with STATOR_TEST_V23_TREE_FORCE=1 (branch at depth 1 on every MTP step: non-vacuous
//     tree_steps > 0 on any bundle) / =2 (top-1 <-> top-2 swapped: exercises off-chain wins, KV compaction, GDN commit
//     replay, QSA recompress and the MTP lookup catch-up).
//   * prefix-cache resume + slot recycling after tree steps (cached prefix pages, c = 4 serial spec_step on all slots)
//     keep T = 0 parity: no stale KV / GDN branch residue.
//   * STATOR_NO_V23_TREE_SPEC=1 (live) => 0 tree steps and the same tokens; the env is restored afterwards.
//   * Mode B (T > 0, unfiltered) tree steps: seeded output is deterministic and finite.
// =================================================================================================================
struct V23Counts {
    uint64_t steps = 0, off_chain = 0, probes = 0, catchup = 0;
};

V23Counts v23_counts(bool reset) {
    V23Counts c;
    qw4_v23_tree_counts_for_test(&c.steps, &c.off_chain, &c.probes, &c.catchup, reset);
    return c;
}

Status v23_open_engine(const std::string& bundle, stator::SpecMode spec, bool prefix_cache,
                       std::unique_ptr<Qwen4Engine>* out) {
    stator::EngineConfig c;
    c.model_path          = bundle;
    c.family              = stator::ModelFamily::Qwen4;
    c.max_model_len       = 1024;
    c.max_num_seqs        = 4;
    c.prefill_chunk       = 64;
    c.ram_cache_max_bytes = 256ULL << 20;
    c.enable_prefix_cache = prefix_cache;
    c.spec.mode           = spec;
    c.spec.max_draft_k    = 7;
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

// One request (T = 0 greedy unless `temp` > 0, ignore_eos, max_tokens) -> tokens + final metrics.
std::vector<int32_t> v23_run_one(stator::Engine& e, const std::vector<int32_t>& prompt, uint32_t max_toks, float temp,
                                 stator::RequestMetrics* metrics) {
    Collector                 col;
    stator::GenerationRequest req;
    req.request_id           = ++g_req_id;
    req.prompt_tokens        = prompt;
    req.sampling.temperature = temp;
    req.sampling.max_tokens  = max_toks;
    req.sampling.ignore_eos  = true;
    if (temp > 0.0f) {
        req.sampling.has_seed = true;
        req.sampling.seed     = 0x5EED0000F00DULL ^ prompt.size();
    }
    std::vector<int32_t> out;
    if (e.submit(std::move(req), col.cb()).ok() && col.wait_done(300)) {
        std::lock_guard<std::mutex> lk(col.m);
        out = col.toks;
        if (metrics != nullptr) *metrics = col.metrics;
    }
    return out;
}

void prop_v23_tree_spec_engine() {
    section("23. v23 TREE_SPEC engine: depth-1 top-2 tree verify -- T = 0 spec mtp == spec off, prefix cache, rollback");
    std::string bundle;
    if (!find_qwen4_bundle(&bundle)) {
        std::printf("  SKIP: no Qwen4 bundle ($STATOR_QWEN4_FIXTURE_DIR/tiny.stator or $STATOR_QWEN4_BUNDLE)\n");
        return;
    }
    std::printf("  bundle: %s\n", bundle.c_str());
    constexpr uint32_t                kToks = 48u;
    std::vector<std::vector<int32_t>> prompts, ref;
    std::vector<int32_t>              pre_a, pre_b; // share a 64-token-aligned prefix (prefix-cache snapshot at 64)
    std::vector<int32_t>              ref_a, ref_b;
    {
        std::unique_ptr<Qwen4Engine> off;
        const Status                 st = v23_open_engine(bundle, stator::SpecMode::Off, /*prefix_cache=*/false, &off);
        if (!st.ok() || !off) {
            chk(false, "spec-off engine create/start: %s", st.message.c_str());
            return;
        }
        const uint32_t vocab = off->config().vocab;
        const int32_t  eos   = off->config().eos_id;
        for (uint32_t len : {9u, 30u, 61u}) prompts.push_back(v18_prompt(len, vocab, eos, false));
        for (uint32_t len : {44u, 90u}) prompts.push_back(v18_prompt(len, vocab, eos, true));
        pre_a = v18_prompt(100u, vocab, eos, false);
        pre_b = pre_a;
        pre_b.resize(70u);
        for (int32_t t : v18_prompt(17u, vocab, eos, false)) pre_b.push_back(t);
        for (const auto& p : prompts) ref.push_back(run_wave(*off, {p}, {kToks}, false).toks[0]);
        ref_a = run_wave(*off, {pre_a}, {kToks}, false).toks[0];
        ref_b = run_wave(*off, {pre_b}, {kToks}, false).toks[0];
        off->stop();
    }

    EnvGuard                     rb0("STATOR_NO_V23_TREE_SPEC", nullptr);
    EnvGuard                     fc0("STATOR_TEST_V23_TREE_FORCE", nullptr);
    std::unique_ptr<Qwen4Engine> on;
    {
        const Status st = v23_open_engine(bundle, stator::SpecMode::Mtp, /*prefix_cache=*/true, &on);
        if (!st.ok() || !on) {
            std::printf("  SKIP: spec-mtp engine unavailable on this bundle (%s)\n", st.message.c_str());
            return;
        }
    }
    chk(qw4_v23_tree_scratch_bytes_for_test(*on) == 0u, "tree scratch is lazy: 0 bytes before the first MTP step");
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

    // Default (STATOR_V23_TREE_SPEC unset): 0 tree steps/probes/scratch, exact linear v0.22 path.
    {
        EnvGuard        def_off("STATOR_V23_TREE_SPEC", nullptr);
        (void)v23_counts(true);
        const bool      eq_def = all_eq("v23 default off");
        const V23Counts c_def  = v23_counts(true);
        chk(eq_def && c_def.steps == 0u && c_def.probes == 0u && qw4_v23_tree_scratch_bytes_for_test(*on) == 0u,
            "v23 default (STATOR_V23_TREE_SPEC unset): linear v0.22 path, T=0 == spec off, 0 tree steps/probes/scratch");
    }

    EnvGuard                     opt_in("STATOR_V23_TREE_SPEC", "1");
    EnvGuard                     kc0("STATOR_TEST_V18_MTP_K_CYCLE", nullptr);

    // (a) natural confidence gates with STATOR_V23_TREE_SPEC=1.
    (void)v23_counts(true);
    const bool      eq_nat = all_eq("v23 default gates");
    const V23Counts c_nat  = v23_counts(true);
    chk(eq_nat, "v23 default (natural p1 < 0.80 && p2 >= 0.15 gates): T=0 tokens == spec off across %zu prompts "
                "(tree_steps=%" PRIu64 ", off_chain=%" PRIu64 ", probes=%" PRIu64 ", catchup_rows=%" PRIu64 ")",
        prompts.size(), c_nat.steps, c_nat.off_chain, c_nat.probes, c_nat.catchup);
    const uint64_t scratch = qw4_v23_tree_scratch_bytes_for_test(*on);
    chk(scratch > 0u && scratch <= (8ull << 20),
        "lazy tree scratch allocated on first tree-eligible step: %" PRIu64 " bytes (2 GDN branch slots + PLE / QSA "
        "per-leaf rings, <= 8 MiB)", scratch);

    // (b) forced depth-1 branching on every MTP step: non-vacuous on any bundle.
    {
        EnvGuard        fc("STATOR_TEST_V23_TREE_FORCE", "1");
        const bool      eq = all_eq("forced tree");
        const V23Counts c  = v23_counts(true);
        chk(eq && c.steps > 0u,
            "STATOR_TEST_V23_TREE_FORCE=1: T=0 tokens == spec off, non-vacuous tree_steps=%" PRIu64 " (off_chain=%" PRIu64
            ", probes=%" PRIu64 ", catchup_rows=%" PRIu64 ")", c.steps, c.off_chain, c.probes, c.catchup);
    }
    // (c) forced + swapped (sibling carries the MTP top-1): off-chain wins, compaction, catch-up.
    {
        EnvGuard        fc("STATOR_TEST_V23_TREE_FORCE", "2");
        const bool      eq = all_eq("forced swapped tree");
        const V23Counts c  = v23_counts(true);
        chk(eq && c.steps > 0u,
            "STATOR_TEST_V23_TREE_FORCE=2 (swapped siblings): T=0 tokens == spec off, tree_steps=%" PRIu64
            ", off_chain_wins=%" PRIu64 ", catchup_rows=%" PRIu64, c.steps, c.off_chain, c.catchup);
        EnvGuard        kc("STATOR_TEST_V18_MTP_K_CYCLE", "1");
        const bool      eq1 = all_eq("forced swapped tree K=1");
        const V23Counts c1  = v23_counts(true);
        chk(eq1 && c1.steps > 0u,
            "STATOR_TEST_V23_TREE_FORCE=2 + K-cycle 1 (R = 3 trees, deferred MTP row): T=0 == spec off, tree_steps=%" PRIu64
            ", off_chain_wins=%" PRIu64, c1.steps, c1.off_chain);
    }
    // (d) prefix-cache resume + recycled slots after tree verify / KV compaction / GDN tree commit.
    {
        EnvGuard               fc("STATOR_TEST_V23_TREE_FORCE", "2");
        stator::RequestMetrics m1{}, m2{}, m3{};
        const auto             a1 = v23_run_one(*on, pre_a, kToks, 0.0f, &m1);
        const auto             a2 = v23_run_one(*on, pre_a, kToks, 0.0f, &m2); // snapshot hit at 64
        const auto             b1 = v23_run_one(*on, pre_b, kToks, 0.0f, &m3); // shares the 64-token prefix
        const V23Counts        c  = v23_counts(true);
        const bool eq = prefix_equal(a1, ref_a, kToks) && prefix_equal(a2, ref_a, kToks) && prefix_equal(b1, ref_b, kToks);
        chk(eq && m2.cached_tokens >= 64u && m3.cached_tokens >= 64u && c.steps > 0u,
            "prefix cache after tree steps: cold / warm (%u cached) / shared-prefix (%u cached) T=0 == spec off, "
            "tree_steps=%" PRIu64, m2.cached_tokens, m3.cached_tokens, c.steps);
        EnvGuard   ab("STATOR_NO_V08_MTP_AUTO_BATCH", "1"); // keep all 4 concurrent requests on serial spec_step
        const Wave w4 = run_wave(*on, {prompts[0], pre_a, prompts[3], pre_b}, {kToks, kToks, kToks, kToks}, true);
        const V23Counts c4 = v23_counts(true);
        chk(all_match(w4, {ref[0], ref_a, ref[3], ref_b}, {kToks, kToks, kToks, kToks}) && c4.steps > 0u,
            "c=4 staggered serial spec_step on recycled slots (+ prefix hits) with forced trees: T=0 == spec off "
            "(tree_steps=%" PRIu64 ")", c4.steps);
    }
    // (e) live rollback: STATOR_NO_V23_TREE_SPEC=1 (even with the force hook set) => linear path only.
    {
        EnvGuard        fc("STATOR_TEST_V23_TREE_FORCE", "1");
        EnvGuard        rb("STATOR_NO_V23_TREE_SPEC", "1");
        const bool      eq = all_eq("tree rollback");
        const V23Counts c  = v23_counts(true);
        chk(eq && c.steps == 0u && c.probes == 0u,
            "STATOR_NO_V23_TREE_SPEC=1 (live): T=0 tokens == spec off and 0 tree steps / probes (%" PRIu64 "/%" PRIu64 ")",
            c.steps, c.probes);
    }
    {
        const bool eq = all_eq("tree re-enabled");
        chk(eq && std::getenv("STATOR_NO_V23_TREE_SPEC") == nullptr && std::getenv("STATOR_TEST_V23_TREE_FORCE") == nullptr,
            "env restored after the rollback round trip: T=0 tokens == spec off");
        (void)v23_counts(true);
    }
    // (f) Mode B (T > 0, unfiltered target): forced tree steps keep seeded output deterministic and finite.
    {
        EnvGuard                   fc("STATOR_TEST_V23_TREE_FORCE", "1");
        const std::vector<int32_t> t1 = v23_run_one(*on, prompts[1], 24u, 0.9f, nullptr);
        const std::vector<int32_t> t2 = v23_run_one(*on, prompts[1], 24u, 0.9f, nullptr);
        const V23Counts            c  = v23_counts(true);
        bool in_vocab = true;
        for (int32_t t : t1) in_vocab = in_vocab && t >= 0 && static_cast<uint32_t>(t) < on->config().vocab;
        chk(t1.size() == 24u && t1 == t2 && in_vocab,
            "Mode B (T=0.9, top_p=1) forced trees: identical seeded output, %zu in-vocab tokens (tree_steps=%" PRIu64 ")",
            t1.size(), c.steps);
    }
    on->stop();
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
    prop_v19_margin_sanitizer();
    prop_v19_conf_tracker();
    prop_v19_env();
    prop_v20_env();
    prop_v20_conf_tracker();
    prop_v21_mtp_opt();
    prop_v22_prompt_lookup();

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
    prop_v19_draft_margin_gpu();
    prop_v19_engine();
    prop_v20_draft_v2_gpu();
    prop_v20_r78_g0();
    prop_w2_head_verify_v2();
    prop_v20_engine();
    prop_v21_engine();
    prop_v21_head_r1();
    prop_v21_head_r1_engine();
    prop_v22_prompt_lookup_engine();
    prop_v23_tree_spec_engine();

    print_summary();
    std::printf("%s\n", g_failures == 0 ? "PASSED" : "FAILED");
    gpu.stream.reset();
    gpu.dev.reset();
    g_gpu = nullptr;
    return g_failures == 0 ? 0 : 1;
}
