// tests/property/prop_qwen4_r1.cpp — Round 1 Qwen4 properties (pure CPU, no GPU, no bundle):
//   1. Cross-slot batched MTP layout, packing/unpadding, disjointness, canonical sorting, commit math &
//      cap-32 LRU graph cache across B = 2..4, ragged K in [0..7], mixed/duplicate/overflow edge cases;
//   2. Single-pass floor64(P) split-boundary invariants across P = 1..8192 (64n, 64n-1, 64n+1), cold/warm/partial
//      prefix resume, rollback flag, and Qwen4StateCodec host-IO MidSnapSource + prebuilt-snapshot bit-exact parity;
//   3. MorphSpec confidence-gated MTP bypass monotonicity, weak-draft rejection, strong-draft acceptance,
//      degenerate input safety, and MorphSpecDrafter + MorphSessionCorpus end-to-end gating.

#include "prop_runner.hpp"

#include "armature/morph_spec.hpp"
#include "models/qwen4/qwen4_batch_decode.hpp"
#include "models/qwen4/qwen4_config.hpp"
#include "models/qwen4/qwen4_constants.hpp"
#include "models/qwen4/qwen4_mtp_opt.hpp"
#include "models/qwen4/qwen4_state_codec.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <set>
#include <string>
#include <vector>

namespace {

using namespace stator;
using namespace stator::qwen4;
using prop::Rng;

// =================================================================================================================
// 1. Cross-slot Batched MTP Layout, Verification & Bounded Cap-32 Graph Cache
// =================================================================================================================
struct BatchMtpCase {
    uint64_t                      seed = 0;
    uint32_t                      n_slots = 2;
    uint32_t                      max_total_rows = kBatchMtpMaxTotalRows;
    bool                          inject_dup = false;
    std::vector<BatchMtpSlotSpec> specs;
};

BatchMtpCase gen_batch_mtp(Rng& r) {
    BatchMtpCase c;
    c.seed = r.next_u64();
    c.n_slots = r.chance(1, 10) ? static_cast<uint32_t>(r.pick(std::vector<uint32_t>{0u, 1u, 5u, 6u}))
                                : static_cast<uint32_t>(r.range(kBatchMtpMinSlots, kBatchMtpMaxSlots));
    c.max_total_rows = r.chance(1, 5) ? static_cast<uint32_t>(r.range(1u, 20u)) : kBatchMtpMaxTotalRows;
    c.inject_dup     = c.n_slots >= 2u && r.chance(1, 12);

    std::vector<uint32_t> pool(16u);
    std::iota(pool.begin(), pool.end(), 0u);
    // Fisher-Yates shuffle with our seeded Rng
    for (uint32_t i = 15u; i > 0u; --i) {
        const uint32_t j = static_cast<uint32_t>(r.below(i + 1u));
        std::swap(pool[i], pool[j]);
    }
    c.specs.resize(c.n_slots);
    for (uint32_t i = 0u; i < c.n_slots; ++i) {
        BatchMtpSlotSpec s{};
        s.slot_idx = pool[i % pool.size()];
        s.pos0     = r.chance(1, 40) ? (UINT32_MAX - static_cast<uint32_t>(r.below(6u)))
                                     : static_cast<uint32_t>(r.below(65536u));
        s.k_draft  = static_cast<uint32_t>(r.below(10u)); // includes > 7 to test clamping
        s.gdn_cur  = static_cast<uint32_t>(r.below(4u));
        s.conv_cur = static_cast<uint32_t>(r.below(4u));
        s.ple_cur  = static_cast<uint32_t>(r.below(4u));
        c.specs[i] = s;
    }
    if (c.inject_dup && c.n_slots >= 2u) {
        c.specs[c.n_slots - 1u].slot_idx = c.specs[0].slot_idx;
    }
    return c;
}

bool check_batch_mtp_layout(const BatchMtpCase& c, std::string* why) {
    const BatchMtpLayout lay = plan_batch_mtp_layout(c.specs.empty() ? nullptr : c.specs.data(),
                                                     c.n_slots, c.max_total_rows);
    const uint32_t row_cap = std::min(c.max_total_rows, kBatchMtpMaxTotalRows);
    bool has_dup = false;
    bool has_ovf = false;
    for (uint32_t i = 0u; i < c.n_slots; ++i) {
        const uint32_t k = std::min<uint32_t>(c.specs[i].k_draft, kMaxTokensPerStep - 1u);
        if (c.specs[i].pos0 > UINT32_MAX - k) has_ovf = true;
        for (uint32_t j = i + 1u; j < c.n_slots; ++j) {
            if (c.specs[i].slot_idx == c.specs[j].slot_idx) has_dup = true;
        }
    }
    const bool expect_valid =
        c.n_slots >= kBatchMtpMinSlots && c.n_slots <= kBatchMtpMaxSlots && row_cap >= c.n_slots && !has_dup && !has_ovf;
    if (lay.valid != expect_valid) {
        *why = "validity mismatch: got=" + std::to_string(lay.valid) + " expect=" + std::to_string(expect_valid);
        return false;
    }
    if (!lay.valid) return true;

    if (lay.n_slots != c.n_slots || lay.total_rows < c.n_slots || lay.total_rows > row_cap) {
        *why = "total_rows out of bounds";
        return false;
    }
    if (lay.cu_seqlens[0] != 0u || lay.cu_seqlens[lay.n_slots] != lay.total_rows) {
        *why = "cu_seqlens endpoints wrong";
        return false;
    }
    std::vector<bool> seen_orig(c.n_slots, false);
    for (uint32_t s = 0u; s < lay.n_slots; ++s) {
        if (s > 0u && lay.slot_idx[s] <= lay.slot_idx[s - 1u]) {
            *why = "canonical slot_idx sort violated";
            return false;
        }
        if (lay.orig_idx[s] >= c.n_slots || seen_orig[lay.orig_idx[s]]) {
            *why = "orig_idx is not a bijection";
            return false;
        }
        seen_orig[lay.orig_idx[s]] = true;
        const BatchMtpSlotSpec& sp = c.specs[lay.orig_idx[s]];
        if (lay.slot_idx[s] != sp.slot_idx || lay.pos0[s] != sp.pos0) {
            *why = "slot_idx / pos0 mismatch with orig_idx";
            return false;
        }
        if (lay.row_count[s] != 1u + lay.k_draft[s] || lay.row_count[s] < 1u || lay.row_count[s] > kMaxTokensPerStep) {
            *why = "row_count out of [1, 8]";
            return false;
        }
        if (lay.k_draft[s] > std::min<uint32_t>(sp.k_draft, kMaxTokensPerStep - 1u)) {
            *why = "k_draft exceeded requested/clamped value";
            return false;
        }
        if (lay.cu_seqlens[s + 1u] != lay.cu_seqlens[s] + lay.row_count[s]) {
            *why = "cu_seqlens slice width mismatch";
            return false;
        }
        for (uint32_t j = 0u; j < lay.row_count[s]; ++j) {
            const uint32_t r = lay.cu_seqlens[s] + j;
            if (lay.row_to_slot[r] != s || lay.row_pos[r] != lay.pos0[s] + j) {
                *why = "row_to_slot / row_pos mismatch";
                return false;
            }
        }
    }

    // Permutation invariance: reversing the input specs must produce the exact same BatchMtpGraphDesc & slices.
    std::vector<BatchMtpSlotSpec> rev(c.specs.rbegin(), c.specs.rend());
    const BatchMtpLayout lay_rev = plan_batch_mtp_layout(rev.data(), c.n_slots, c.max_total_rows);
    const BatchMtpGraphDesc d1   = make_batch_mtp_graph_desc(lay, 3u);
    const BatchMtpGraphDesc d2   = make_batch_mtp_graph_desc(lay_rev, 3u);
    if (!lay_rev.valid || !(d1 == d2) || lay_rev.total_rows != lay.total_rows) {
        *why = "layout / GraphDesc not invariant under input permutation";
        return false;
    }

    // Verify independent per-slot chain verification against solo greedy reference.
    Rng vr(c.seed ^ 0xA55A5AA5ULL);
    for (uint32_t s = 0u; s < lay.n_slots; ++s) {
        const uint32_t K = lay.k_draft[s];
        int32_t dtok[kMaxTokensPerStep]{};
        int32_t mb[kMaxTokensPerStep]{};
        int32_t emitted[kMaxTokensPerStep]{};
        dtok[0] = static_cast<int32_t>(vr.below(1000));
        const uint32_t match_len = static_cast<uint32_t>(vr.below(K + 1u));
        for (uint32_t j = 0u; j < K; ++j) {
            dtok[j + 1u] = static_cast<int32_t>(vr.below(1000));
            if (j < match_len) {
                mb[j] = dtok[j + 1u];
            } else if (j == match_len) {
                mb[j] = (dtok[j + 1u] + 1) % 1000; // guaranteed first mismatch
            } else {
                mb[j] = static_cast<int32_t>(vr.below(1000));
            }
        }
        mb[K] = static_cast<int32_t>(vr.below(1000));
        uint32_t acc = 99u;
        const uint32_t nc = batch_mtp_verify_slot_chain(dtok, mb, K, &acc, emitted);
        if (acc != match_len || nc != match_len + 1u) {
            *why = "verify_slot_chain accepted mismatch";
            return false;
        }
        for (uint32_t i = 0u; i <= match_len; ++i) {
            if (emitted[i] != mb[i]) {
                *why = "verify_slot_chain emitted token mismatch vs solo greedy";
                return false;
            }
        }
    }
    return true;
}

bool prop_batch_mtp(const prop::Config& cfg) {
    bool ok = prop::check<BatchMtpCase>(
        "BatchMtp layout: canonical sort, disjoint slices, commit parity", cfg, gen_batch_mtp, check_batch_mtp_layout,
        [](const BatchMtpCase& c) {
            return "seed=" + prop::hex64(c.seed) + " B=" + std::to_string(c.n_slots) +
                   " max_rows=" + std::to_string(c.max_total_rows) + " dup=" + std::to_string(c.inject_dup);
        });

    // True bounded cap-32 LRU graph cache check: fill 32, touch entry 0 (so entry 1 becomes LRU), insert entry 32
    // -> must evict entry 1 (NOT entry 0!), return entry 1's exec handle, keep size == 32, and handle rollback_slot.
    BatchMtpGraphCache cache;
    std::vector<BatchMtpGraphDesc> descs;
    for (uint32_t i = 0u; i < kBatchMtpGraphCap + 10u; ++i) {
        BatchMtpGraphDesc d{};
        d.n_slots      = 2u;
        d.flags        = static_cast<uint8_t>(i & 7u);
        d.slot_idx[0]  = static_cast<uint16_t>(i);
        d.slot_idx[1]  = static_cast<uint16_t>(i + 1u);
        d.row_count[0] = 4u;
        d.row_count[1] = 4u;
        descs.push_back(d);
    }
    for (uint32_t i = 0u; i < kBatchMtpGraphCap; ++i) {
        uint32_t slot = 999u;
        void* evicted = reinterpret_cast<void*>(0x1);
        if (cache.lookup_or_reserve(descs[i], &slot, &evicted) != BatchMtpGraphCache::Lookup::Capture ||
            slot != i || evicted != nullptr) {
            std::fprintf(stderr, "[PROP FAIL] BatchMtpGraphCache capture %u failed\n", i);
            ok = false;
        }
        cache.set_slot_exec(slot, reinterpret_cast<void*>(static_cast<uintptr_t>(0x1000u + i)));
    }
    // Touch entry 0 so its recency is newer than entry 1..31; entry 1 is now the LRU victim!
    {
        uint32_t slot = 999u;
        void* evicted = nullptr;
        if (cache.lookup_or_reserve(descs[0], &slot, &evicted) != BatchMtpGraphCache::Lookup::Hit ||
            slot != 0u || evicted != nullptr) {
            std::fprintf(stderr, "[PROP FAIL] BatchMtpGraphCache touch-0 hit failed\n");
            ok = false;
        }
    }
    // Insert entry 32 -> must evict entry 1 (exec == 0x1001), keeping entry 0 resident!
    {
        uint32_t slot = 999u;
        void* evicted = nullptr;
        if (cache.lookup_or_reserve(descs[kBatchMtpGraphCap], &slot, &evicted) !=
                BatchMtpGraphCache::Lookup::EvictAndCapture ||
            slot != 1u || evicted != reinterpret_cast<void*>(static_cast<uintptr_t>(0x1001u))) {
            std::fprintf(stderr, "[PROP FAIL] BatchMtpGraphCache LRU eviction picked wrong victim (slot=%u)\n", slot);
            ok = false;
        }
        cache.set_slot_exec(slot, reinterpret_cast<void*>(static_cast<uintptr_t>(0x2000u)));
    }
    // Entry 0 MUST still be a Hit, while evicted entry 1 must trigger EvictAndCapture (evicting entry 2).
    {
        uint32_t slot = 999u;
        void* evicted = nullptr;
        if (cache.lookup_or_reserve(descs[0], &slot, &evicted) != BatchMtpGraphCache::Lookup::Hit || slot != 0u) {
            std::fprintf(stderr, "[PROP FAIL] BatchMtpGraphCache entry 0 was wrongly evicted\n");
            ok = false;
        }
        if (cache.lookup_or_reserve(descs[1], &slot, &evicted) != BatchMtpGraphCache::Lookup::EvictAndCapture ||
            slot != 2u || evicted != reinterpret_cast<void*>(static_cast<uintptr_t>(0x1002u))) {
            std::fprintf(stderr, "[PROP FAIL] BatchMtpGraphCache second LRU eviction wrong\n");
            ok = false;
        }
        // Rollback slot 2 (simulating capture failure): size drops to 31, next lookup reuses free slot 2 via Capture.
        cache.rollback_slot(slot);
        if (cache.size() != kBatchMtpGraphCap - 1u || cache.slot_exec(slot) != nullptr) {
            std::fprintf(stderr, "[PROP FAIL] BatchMtpGraphCache rollback_slot failed\n");
            ok = false;
        }
        if (cache.lookup_or_reserve(descs[kBatchMtpGraphCap + 1u], &slot, &evicted) !=
                BatchMtpGraphCache::Lookup::Capture ||
            slot != 2u || evicted != nullptr) {
            std::fprintf(stderr, "[PROP FAIL] BatchMtpGraphCache failed to reuse rolled-back slot\n");
            ok = false;
        }
    }
    if (cache.size() != kBatchMtpGraphCap || cache.evictions() != 2u || cache.hits() != 2u) {
        std::fprintf(stderr, "[PROP FAIL] BatchMtpGraphCache LRU counters mismatch\n");
        ok = false;
    }
    cache.clear();
    if (cache.size() != 0u || cache.captures() != 0u || cache.evictions() != 0u) {
        std::fprintf(stderr, "[PROP FAIL] BatchMtpGraphCache clear failed\n");
        ok = false;
    }

    // Regression property for Blocking #1: plan_batch_mtp_draft_phases MUST schedule ALL Catchup ops strictly
    // before ALL MorphFill ops, and ALL Catchup + MorphFill ops strictly before ALL NeuralDraft ops.
    {
        Rng dr(cfg.seed ^ 0xD4AF7001ULL);
        for (uint32_t t = 0u; t < cfg.trials && ok; ++t) {
            const uint32_t B = static_cast<uint32_t>(dr.range(kBatchMtpMinSlots, kBatchMtpMaxSlots));
            uint32_t k_arr[kBatchMtpMaxSlots]{};
            bool     m_arr[kBatchMtpMaxSlots]{};
            bool     c_arr[kBatchMtpMaxSlots]{};
            uint32_t expect_catch = 0u, expect_morph = 0u, expect_neural = 0u;
            for (uint32_t s = 0u; s < B; ++s) {
                k_arr[s] = static_cast<uint32_t>(dr.below(6u));
                m_arr[s] = dr.chance(1, 2);
                c_arr[s] = dr.chance(1, 2);
                if (c_arr[s]) ++expect_catch;
                if (m_arr[s] || k_arr[s] == 0u) ++expect_morph;
                else ++expect_neural;
            }
            const BatchMtpDraftPlan dp = plan_batch_mtp_draft_phases(B, k_arr, m_arr, c_arr);
            if (dp.count != expect_catch + expect_morph + expect_neural) {
                std::fprintf(stderr, "[PROP FAIL] plan_batch_mtp_draft_phases op count mismatch\n");
                ok = false;
                break;
            }
            uint8_t max_phase = 0u;
            uint32_t got_catch = 0u, got_morph = 0u, got_neural = 0u;
            for (uint32_t i = 0u; i < dp.count; ++i) {
                const uint8_t ph = static_cast<uint8_t>(dp.ops[i].kind);
                if (ph < max_phase || dp.ops[i].slot >= B) {
                    std::fprintf(stderr, "[PROP FAIL] draft phase ordering violated (host/GPU race!)\n");
                    ok = false;
                    break;
                }
                max_phase = ph;
                if (dp.ops[i].kind == BatchMtpDraftOpKind::Catchup) ++got_catch;
                else if (dp.ops[i].kind == BatchMtpDraftOpKind::MorphFill) ++got_morph;
                else ++got_neural;
            }
            if (got_catch != expect_catch || got_morph != expect_morph || got_neural != expect_neural) {
                std::fprintf(stderr, "[PROP FAIL] draft phase op breakdown mismatch\n");
                ok = false;
                break;
            }
        }
    }

    // Payoff gate property (Should Fix #7): high acceptance / MorphSpec wins over decode_batch; near-zero
    // acceptance random noise declines BatchMtp; monotonic in neural_p_ema and safe on NaN/zero inputs.
    {
        Rng pr(cfg.seed ^ 0x9A70FF01ULL);
        for (uint32_t t = 0u; t < cfg.trials && ok; ++t) {
            const uint32_t B = static_cast<uint32_t>(pr.range(kBatchMtpMinSlots, kBatchMtpMaxSlots));
            const uint32_t bucket = Qwen4BatchDecodeRunner::bucket_of(B);
            BatchMtpSlotPayoff lo[kBatchMtpMaxSlots]{}, hi[kBatchMtpMaxSlots]{};
            for (uint32_t s = 0u; s < B; ++s) {
                const uint32_t k = static_cast<uint32_t>(pr.range(1u, 3u));
                const double   p = double(pr.below(90)) / 100.0;
                lo[s] = BatchMtpSlotPayoff{k, false, 0.0, p};
                hi[s] = BatchMtpSlotPayoff{k, false, 0.0, std::min(1.0, p + 0.10)};
            }
            const auto d_lo = qwen4_evaluate_batch_mtp_payoff(lo, B, bucket);
            const auto d_hi = qwen4_evaluate_batch_mtp_payoff(hi, B, bucket);
            if (d_lo.use_batch_mtp && !d_hi.use_batch_mtp) {
                std::fprintf(stderr, "[PROP FAIL] BatchMtp payoff non-monotone in neural_p_ema\n");
                ok = false;
                break;
            }
        }
        // Concrete guardrails:
        BatchMtpSlotPayoff good4[4] = {{3u, false, 0.0, 0.80}, {3u, false, 0.0, 0.80},
                                       {3u, false, 0.0, 0.80}, {3u, false, 0.0, 0.80}};
        BatchMtpSlotPayoff bad4[4]  = {{3u, false, 0.0, 0.05}, {3u, false, 0.0, 0.05},
                                       {3u, false, 0.0, 0.05}, {3u, false, 0.0, 0.05}};
        BatchMtpSlotPayoff nan2[2]  = {{2u, false, 0.0, std::numeric_limits<double>::quiet_NaN()},
                                       {2u, true, std::numeric_limits<double>::quiet_NaN(), 0.0}};
        if (!qwen4_evaluate_batch_mtp_payoff(good4, 4u, 4u).use_batch_mtp ||
            qwen4_evaluate_batch_mtp_payoff(bad4, 4u, 4u).use_batch_mtp ||
            qwen4_evaluate_batch_mtp_payoff(nan2, 2u, 2u).use_batch_mtp) {
            std::fprintf(stderr, "[PROP FAIL] BatchMtp payoff guardrail failed\n");
            ok = false;
        }
    }
    if (ok) {
        std::printf("[prop] PASS BatchMtpGraphCache true LRU (cap %u) + draft phase order + payoff gate\n",
                    kBatchMtpGraphCap);
    }
    return ok;
}

// =================================================================================================================
// 2. Single-Pass floor64(P) Split-Boundary & Codec MidSnap Parity
// =================================================================================================================
struct SinglePassCase {
    uint32_t P = 64;
    uint32_t start = 0; // 0 = cold, or 64*m < P = warm/partial hit
    uint32_t max_rows = 8192;
    uint32_t pass_cap = 8192;
    bool     capture_enabled = true;
    bool     single_pass_enabled = true;
    bool     mid_snap_ready = true;
};

SinglePassCase gen_single_pass(Rng& r) {
    static const std::vector<uint32_t> kEdges = {
        1u, 2u, 63u, 64u, 65u, 127u, 128u, 129u, 255u, 256u, 257u,
        1023u, 1024u, 1025u, 4095u, 4096u, 4097u, 4111u, 8191u, 8192u};
    static const std::vector<uint32_t> kCaps = {64u, 128u, 256u, 512u, 1024u, 2048u, 4096u, 8192u};

    SinglePassCase c;
    c.P                   = r.chance(1, 2) ? r.pick(kEdges) : static_cast<uint32_t>(r.range(1u, 8192u));
    const uint32_t max_g  = (c.P > 1u) ? ((c.P - 1u) / kResumeGranularity) : 0u;
    c.start               = (max_g > 0u && r.chance(1, 2)) ? static_cast<uint32_t>(r.range(0u, max_g)) * kResumeGranularity : 0u;
    c.pass_cap            = r.pick(kCaps);
    c.max_rows            = r.chance(3, 4) ? c.pass_cap : r.pick(kCaps);
    c.capture_enabled     = r.chance(4, 5);
    c.single_pass_enabled = r.chance(3, 4);
    c.mid_snap_ready      = r.chance(4, 5);
    return c;
}

bool check_single_pass(const SinglePassCase& c, std::string* why) {
    const uint32_t floor64 = (c.P / kResumeGranularity) * kResumeGranularity;
    const bool expect_snap = c.capture_enabled && floor64 > c.start;

    uint32_t pos = c.start;
    uint32_t passes = 0u;
    uint32_t snaps_seen = 0u;
    uint32_t snap_pos = 0u;
    while (pos < c.P) {
        if (++passes > 256u) {
            *why = "did not terminate within 256 passes";
            return false;
        }
        const PrefillPassPlan pl = plan_single_pass_prefill(
            pos, c.P, c.max_rows, c.pass_cap, c.capture_enabled, c.single_pass_enabled, c.mid_snap_ready);
        if (pl.start != pos || pl.end <= pos || pl.end > c.P || pl.rows != pl.end - pl.start || pl.rows > c.pass_cap) {
            *why = "invalid pass bounds";
            return false;
        }
        if (pl.is_last != (pl.end == c.P)) {
            *why = "is_last mismatch";
            return false;
        }
        if (pl.mid_snap_rows > 0u) {
            if (!c.single_pass_enabled || !c.mid_snap_ready) {
                *why = "mid_snap_rows used despite disabled/unready";
                return false;
            }
            if (pl.end_snap || pl.snap_at != floor64 || pl.mid_snap_rows != floor64 - pos ||
                (pl.mid_snap_rows % kResumeGranularity) != 0u || pl.mid_snap_rows < kResumeGranularity ||
                pl.mid_snap_rows >= pl.rows) {
                *why = "mid_snap_rows geometry invariant violated";
                return false;
            }
        }
        if (pl.end_snap && pl.snap_at != pl.end) {
            *why = "end_snap must have snap_at == end";
            return false;
        }
        if (pl.snap_at != 0u) {
            ++snaps_seen;
            snap_pos = pl.snap_at;
        }
        pos = pl.end;
    }
    if (pos != c.P) {
        *why = "did not reach P";
        return false;
    }
    if (expect_snap) {
        if (snaps_seen != 1u || snap_pos != floor64) {
            *why = "expected exactly 1 snapshot at floor64(P)=" + std::to_string(floor64) +
                   ", got count=" + std::to_string(snaps_seen) + " at " + std::to_string(snap_pos);
            return false;
        }
    } else if (snaps_seen != 0u) {
        *why = "unexpected snapshot when capture disabled or floor64 <= start";
        return false;
    }

    // Key R1 speedup property: when [start..P) fits in one chunk and P % 64 != 0 with floor64 > start,
    // single-pass enabled MUST finish in EXACTLY 1 pass (vs 2 passes under rollback!).
    const uint32_t eff_step = std::clamp<uint32_t>(c.max_rows, 1u, c.pass_cap);
    if (c.P - c.start <= eff_step && (c.P % kResumeGranularity) != 0u && expect_snap) {
        if (c.single_pass_enabled && c.mid_snap_ready && passes != 1u) {
            *why = "single-pass failed to eliminate 2nd pass (passes=" + std::to_string(passes) + ")";
            return false;
        }
        if ((!c.single_pass_enabled || !c.mid_snap_ready) && passes != 2u) {
            *why = "rollback split-pass did not take 2 passes (passes=" + std::to_string(passes) + ")";
            return false;
        }
    }
    return true;
}

// Host-IO bit-exact round-trip: MidSnapSource + stage_snapshot_d2h_async + set_prebuilt_snapshot == capture_io.
bool check_codec_midsnap_roundtrip(uint64_t seed) {
    Rng r(seed);
    Qwen4Config cfg{};
    cfg.vocab = 640; cfg.hidden = 128; cfg.num_layers = 4;
    cfg.is_full     = {0, 0, 0, 1};
    cfg.sub_index   = {0, 1, 2, 0};
    cfg.gdn_layers  = {0, 1, 2};
    cfg.full_layers = {3};
    cfg.num_heads = 4; cfg.num_kv_heads = 2; cfg.head_dim = 256;
    cfg.lin_k_heads = 2; cfg.lin_v_heads = 4;
    cfg.lin_k_dim = 128; cfg.lin_v_dim = 128; cfg.conv_kernel = 4;
    cfg.num_experts = 8; cfg.top_k = 2; cfg.moe_inter = 128; cfg.shared_inter = 128;
    cfg.hc_count = 4; cfg.hc_lowrank = 32;
    cfg.idx_heads = 2; cfg.idx_head_dim = 128; cfg.idx_budget = 32; cfg.idx_ratio = 4;
    cfg.eos_id = 273; cfg.im_end_id = 275;
    cfg.ple.present = true; cfg.ple.layer = 1; cfg.ple.embed_dim = 128;
    cfg.mtp_layers = 1; cfg.mtp_included = true;

    const uint32_t pt = 256u;
    const uint32_t max_len = 512u;
    const uint32_t cap_at = 192u; // partial page (192 % 256 != 0, 192 % 64 == 0)
    const uint32_t P = 207u;      // tail rows after cap_at (192..207)

    std::unique_ptr<Qwen4SlotState> st_ref, st_mid, st_dst;
    if (!Qwen4SlotState::create_host(cfg, max_len, true, &st_ref).ok() ||
        !Qwen4SlotState::create_host(cfg, max_len, true, &st_mid).ok() ||
        !Qwen4SlotState::create_host(cfg, max_len, true, &st_dst).ok()) {
        std::fprintf(stderr, "[PROP FAIL] codec midsnap create_host failed\n");
        return false;
    }

    // Fake host-backed KV pool (2 pages per layer)
    const uint32_t kvl = cfg.num_full() + 1u;
    const uint64_t kv_row_b  = uint64_t(cfg.num_kv_heads) * cfg.head_dim * 2u;
    const uint64_t kv_page_b = uint64_t(pt) * kv_row_b;
    const uint64_t idx_page_b = uint64_t(pt / kQsaRatio) * kQsaDim * 2u;
    struct FakePool {
        std::vector<std::vector<uint8_t>> k, v, idx;
    } pool;
    pool.k.resize(kvl); pool.v.resize(kvl); pool.idx.resize(kvl);
    for (uint32_t f = 0u; f < kvl; ++f) {
        pool.k[f]   = r.bytes(2u * kv_page_b);
        pool.v[f]   = r.bytes(2u * kv_page_b);
        pool.idx[f] = r.bytes(2u * idx_page_b);
    }
    auto pool_views = [](void* ctx, const SequenceKVState&, uint32_t layer) -> FullLayerKVViews {
        auto* fp = static_cast<FakePool*>(ctx);
        auto mk  = [](std::vector<uint8_t>& vec) {
            return BufferView{nullptr, 0, vec.size(), vec.data(),
                              static_cast<uint64_t>(reinterpret_cast<uintptr_t>(vec.data()))};
        };
        FullLayerKVViews out{};
        out.kv_cache_k = mk(fp->k[layer]);
        out.kv_cache_v = mk(fp->v[layer]);
        out.index_keys = mk(fp->idx[layer]);
        return out;
    };

    // Populate ref state at exact floor64(P) = 192.
    auto fill_view = [&](const BufferView& v) {
        auto b = r.bytes(static_cast<size_t>(v.size));
        std::memcpy(v.host_ptr, b.data(), b.size());
    };
    fill_view(st_ref->gdn_state[0]);
    fill_view(st_ref->gdn_conv[0]);
    fill_view(st_ref->qsa_tail);
    fill_view(st_ref->ple_ring[0]);
    for (auto& kb : st_ref->qsa_keys) fill_view(kb);
    st_ref->ple_ctx[0] = 111; st_ref->ple_ctx[1] = 222;

    // Simulate single-pass slot at P = 207: recurrent buffers moved past 192 (different bytes!),
    // while qsa_keys[0..cap_at/4) remain untouched and MidSnapSource holds the exact 192 checkpoint.
    fill_view(st_mid->gdn_state[0]);
    fill_view(st_mid->gdn_conv[0]);
    fill_view(st_mid->qsa_tail);
    fill_view(st_mid->ple_ring[0]);
    st_mid->ple_ctx[0] = 333; st_mid->ple_ctx[1] = 444;
    for (uint32_t f = 0u; f < kvl; ++f) {
        std::memcpy(st_mid->qsa_keys[f].host_ptr, st_ref->qsa_keys[f].host_ptr,
                    static_cast<size_t>(st_ref->qsa_keys[f].size));
    }

    SequenceKVState slot_ref{}, slot_mid{}, slot_dst{};
    slot_ref.seq_len = cap_at; slot_ref.full_page_ids = {0}; slot_ref.family = st_ref.get();
    slot_mid.seq_len = P;      slot_mid.full_page_ids = {0}; slot_mid.family = st_mid.get();
    slot_dst.seq_len = cap_at; slot_dst.full_page_ids = {1}; slot_dst.family = st_dst.get();

    Qwen4StateCodec codec(cfg, pt, true);
    codec.set_pool_views(pool_views, &pool);
    const StateIO hio = make_host_io();

    // Reference capture at cap_at = 192
    RecurrentStateSnapshot snap_ref;
    if (!codec.capture_io(hio, slot_ref, cap_at, &snap_ref).ok()) {
        std::fprintf(stderr, "[PROP FAIL] codec ref capture failed\n");
        return false;
    }

    // Async stage from MidSnapSource -> pinned staging -> prebuilt snapshot -> capture_io
    Qwen4StateCodec::MidSnapSource msrc{};
    msrc.slot       = &slot_mid;
    msrc.prompt_len = cap_at;
    msrc.gdn_state  = st_ref->gdn_state[0];
    msrc.gdn_conv   = st_ref->gdn_conv[0];
    msrc.qsa_tail   = st_ref->qsa_tail;
    msrc.ple_ring   = st_ref->ple_ring[0];
    msrc.ple_ctx[0] = st_ref->ple_ctx[0];
    msrc.ple_ctx[1] = st_ref->ple_ctx[1];

    const auto expected_L = Qwen4StateCodec::compute_layout(cfg, pt, true, cap_at);
    std::vector<uint8_t> pinned(static_cast<size_t>(expected_L.total), 0xCCu);
    Qwen4StateCodec::Layout staged_L{};
    if (!codec.stage_snapshot_d2h_async(hio, slot_mid, &msrc, cap_at, pinned.data(), pinned.size(), &staged_L).ok()) {
        std::fprintf(stderr, "[PROP FAIL] stage_snapshot_d2h_async failed\n");
        return false;
    }
    RecurrentStateSnapshot prebuilt, snap_async;
    if (!cache::AlignedBuffer::allocate(staged_L.total, &prebuilt.payload).ok()) return false;
    std::memcpy(prebuilt.payload.ptr, pinned.data(), static_cast<size_t>(staged_L.total));
    Qwen4StateCodec::describe_snapshot(staged_L, cap_at, &prebuilt);
    codec.set_prebuilt_snapshot(&slot_mid, cap_at, std::move(prebuilt));
    if (!codec.capture_io(hio, slot_mid, cap_at, &snap_async).ok()) {
        std::fprintf(stderr, "[PROP FAIL] prebuilt capture_io failed\n");
        return false;
    }
    if (snap_ref.payload.size != snap_async.payload.size ||
        std::memcmp(snap_ref.payload.ptr, snap_async.payload.ptr, static_cast<size_t>(snap_ref.payload.size)) != 0) {
        std::fprintf(stderr, "[PROP FAIL] MidSnap async snapshot payload differs from ref capture\n");
        return false;
    }
    // Restore into slot_dst and verify bit-exact equality with st_ref.
    if (!codec.restore_io(hio, slot_dst, snap_async, cap_at).ok()) {
        std::fprintf(stderr, "[PROP FAIL] restore_io from async snapshot failed\n");
        return false;
    }
    if (std::memcmp(st_dst->gdn_state[0].host_ptr, st_ref->gdn_state[0].host_ptr, static_cast<size_t>(st_ref->gdn_state[0].size)) != 0 ||
        std::memcmp(st_dst->gdn_conv[0].host_ptr, st_ref->gdn_conv[0].host_ptr, static_cast<size_t>(st_ref->gdn_conv[0].size)) != 0 ||
        std::memcmp(st_dst->qsa_tail.host_ptr, st_ref->qsa_tail.host_ptr, static_cast<size_t>(st_ref->qsa_tail.size)) != 0 ||
        std::memcmp(st_dst->ple_ring[0].host_ptr, st_ref->ple_ring[0].host_ptr, static_cast<size_t>(st_ref->ple_ring[0].size)) != 0 ||
        st_dst->ple_ctx[0] != st_ref->ple_ctx[0] || st_dst->ple_ctx[1] != st_ref->ple_ctx[1]) {
        std::fprintf(stderr, "[PROP FAIL] restored state differs from floor64(P) checkpoint\n");
        return false;
    }
    // Verify across multiple grid points (partial pages & page-aligned: 64, 128, 192, 256, 320) that
    // stage_snapshot_d2h_async on a 0xA5-dirtied staging buffer zeros ONLY alignment padding gaps yet matches
    // clean reference capture_io 0-bit across EVERY byte of [0..L.total).
    for (uint32_t test_cap : {64u, 128u, 192u, 256u, 320u}) {
        slot_ref.seq_len = test_cap;
        slot_ref.full_page_ids = {0, 1};
        slot_mid.seq_len = test_cap + 15u;
        slot_mid.full_page_ids = {0, 1};
        RecurrentStateSnapshot s_ref;
        if (!codec.capture_io(hio, slot_ref, test_cap, &s_ref).ok()) {
            std::fprintf(stderr, "[PROP FAIL] ref capture_io failed at cap=%u\n", test_cap);
            return false;
        }
        Qwen4StateCodec::MidSnapSource m2 = msrc;
        m2.prompt_len = test_cap;
        const auto lay2 = Qwen4StateCodec::compute_layout(cfg, pt, true, test_cap);
        std::vector<uint8_t> dirty_pin(static_cast<size_t>(lay2.total), 0xA5u);
        Qwen4StateCodec::Layout out_lay{};
        if (!codec.stage_snapshot_d2h_async(hio, slot_mid, &m2, test_cap, dirty_pin.data(), dirty_pin.size(), &out_lay)
                 .ok()) {
            std::fprintf(stderr, "[PROP FAIL] dirty-buffer stage_snapshot_d2h_async failed at cap=%u\n", test_cap);
            return false;
        }
        if (out_lay.total != s_ref.payload.size ||
            std::memcmp(dirty_pin.data(), s_ref.payload.ptr, static_cast<size_t>(s_ref.payload.size)) != 0) {
            std::fprintf(stderr, "[PROP FAIL] dirty-buffer padding-only zeroing mismatch at cap=%u\n", test_cap);
            return false;
        }
    }
    std::printf("[prop] PASS Qwen4StateCodec MidSnapSource async stage + padding-only zeroing + restore (0-bit)\n");
    return true;
}

bool prop_single_pass(const prop::Config& cfg) {
    bool ok = prop::check<SinglePassCase>(
        "Single-pass floor64(P): split-boundary + 1-pass elimination + rollback", cfg, gen_single_pass, check_single_pass,
        [](const SinglePassCase& c) {
            return "P=" + std::to_string(c.P) + " start=" + std::to_string(c.start) +
                   " cap=" + std::to_string(c.pass_cap) + " sp=" + std::to_string(c.single_pass_enabled);
        });
    // Exhaustive P = 1..260 boundary sweep (covers 64n, 64n-1, 64n+1 for n = 0..4).
    std::string why;
    for (uint32_t P = 1u; P <= 260u && ok; ++P) {
        for (bool sp : {false, true}) {
            if (!check_single_pass(SinglePassCase{P, 0u, 8192u, 8192u, true, sp, true}, &why)) {
                std::fprintf(stderr, "[PROP FAIL] exhaustive P=%u sp=%d: %s\n", P, int(sp), why.c_str());
                ok = false;
                break;
            }
        }
    }
    return ok && check_codec_midsnap_roundtrip(cfg.seed ^ 0x51A9u);
}

// =================================================================================================================
// 3. MorphSpec Confidence-Gated MTP Bypass Policy
// =================================================================================================================
struct MorphGateCase {
    uint32_t k_morph = 0;
    double   morph_acc = 0.0;
    uint32_t k_neural = 3;
    double   p_neural = 0.8;
    double   margin = kQ4MorphBypassMargin;
};

MorphGateCase gen_morph_gate(Rng& r) {
    MorphGateCase c;
    c.k_morph   = static_cast<uint32_t>(r.below(8u));
    c.morph_acc = double(r.below(800)) / 100.0;
    c.k_neural  = static_cast<uint32_t>(r.range(1u, 7u));
    c.p_neural  = double(r.below(101)) / 100.0;
    c.margin    = double(r.below(25)) / 100.0;
    return c;
}

bool check_morph_gate(const MorphGateCase& c, std::string* why) {
    const double n_acc   = qwen4_mtp_expected_accepted(c.p_neural, c.k_neural);
    const double n_draft = kQ4MtpDraftPerStepMs * double(c.k_neural);
    if (n_acc < 0.0 || n_acc > double(c.k_neural) + 1e-12) {
        *why = "neural expected accepted out of [0, k_neural]";
        return false;
    }
    const MorphBypassDecision d =
        qwen4_evaluate_morph_bypass(c.k_morph, c.morph_acc, c.k_neural, n_acc, n_draft, c.margin);
    if ((c.k_morph == 0u || c.morph_acc <= 0.0) && d.bypass) {
        *why = "zero-length or zero-acc morph bypassed";
        return false;
    }
    // Monotonicity in morph_acc: increasing morph_acc must never flip bypass true -> false.
    const MorphBypassDecision d_hi =
        qwen4_evaluate_morph_bypass(c.k_morph, c.morph_acc + 0.5, c.k_neural, n_acc, n_draft, c.margin);
    if (d.bypass && !d_hi.bypass) {
        *why = "non-monotone in morph_expected_acc";
        return false;
    }
    // Monotonicity in neural_acc: increasing neural_acc must never flip bypass false -> true.
    const MorphBypassDecision d_n_hi =
        qwen4_evaluate_morph_bypass(c.k_morph, c.morph_acc, c.k_neural, n_acc + 0.5, n_draft, c.margin);
    if (!d.bypass && d_n_hi.bypass) {
        *why = "non-monotone in neural_expected_acc";
        return false;
    }
    // Exact verify latency formula check: ms(R) = 11.2 + 2.15 * R.
    if (c.k_morph > 0u && c.morph_acc > 0.0) {
        const double clamped_m = std::min(c.morph_acc, double(c.k_morph));
        const double expect_m  = (1.0 + clamped_m) / (11.2 + 2.15 * double(1u + c.k_morph));
        if (std::abs(d.morph_tps - expect_m) > 1e-12) {
            *why = "morph_tps formula mismatch";
            return false;
        }
    }
    return true;
}

bool prop_morph_spec(const prop::Config& cfg) {
    bool ok = prop::check<MorphGateCase>(
        "MorphSpec bypass gate: monotonicity & ms(R)=11.2+2.15*R calibration", cfg, gen_morph_gate, check_morph_gate,
        [](const MorphGateCase& c) {
            return "km=" + std::to_string(c.k_morph) + " macc=" + std::to_string(c.morph_acc) +
                   " kn=" + std::to_string(c.k_neural) + " pn=" + std::to_string(c.p_neural);
        });

    // Concrete guardrails:
    //   1. Weak k=2 (p=0.38 -> acc ~0.52) MUST NOT replace strong MTP (p=0.80, k=3).
    const double strong_mtp_acc = qwen4_mtp_expected_accepted(0.80, 3u);
    const auto weak_dec = qwen4_evaluate_morph_bypass(2u, 0.5244, 3u, strong_mtp_acc, 3u * kQ4MtpDraftPerStepMs);
    if (weak_dec.bypass) {
        std::fprintf(stderr, "[PROP FAIL] weak k=2 MorphSpec bypassed strong MTP!\n");
        ok = false;
    }
    //   2. Strong copy hit (k=7, acc=6.0) MUST bypass MTP (p=0.80, k=3).
    const auto strong_dec = qwen4_evaluate_morph_bypass(7u, 6.0, 3u, strong_mtp_acc, 3u * kQ4MtpDraftPerStepMs);
    if (!strong_dec.bypass) {
        std::fprintf(stderr, "[PROP FAIL] strong k=7 MorphSpec failed to bypass MTP!\n");
        ok = false;
    }
    //   3. Degenerate NaN / negative inputs must never bypass.
    const double nan = std::numeric_limits<double>::quiet_NaN();
    if (qwen4_evaluate_morph_bypass(3u, nan, 3u, strong_mtp_acc, 1.2).bypass ||
        qwen4_evaluate_morph_bypass(0u, 5.0, 3u, strong_mtp_acc, 1.2).bypass ||
        qwen4_evaluate_morph_bypass(3u, -1.0, 3u, strong_mtp_acc, 1.2).bypass) {
        std::fprintf(stderr, "[PROP FAIL] degenerate input triggered MorphSpec bypass!\n");
        ok = false;
    }

    //   4. End-to-end MorphSpecDrafter + MorphSessionCorpus: strong repetition triggers bypass, noise does not.
    auto corpus = std::make_shared<armature::cache::MorphSessionCorpus>(
        armature::cache::MorphSpecConfig::default_preset(), nullptr);
    const int32_t stops[1] = {273};
    armature::cache::MorphSpecDrafter drafter(armature::cache::MorphSpecConfig::compact_slot_preset(),
                                              stops, nullptr, corpus);
    std::vector<int32_t> pattern;
    for (int32_t rep = 0; rep < 6; ++rep) {
        for (int32_t t = 10; t < 26; ++t) pattern.push_back(t);
    }
    drafter.ingest_prompt(pattern);
    // Feed exact prefix [10..15] so the drafter should predict [16..22] strongly.
    const int32_t trigger[6] = {10, 11, 12, 13, 14, 15};
    drafter.ingest_committed(trigger);
    int32_t out_toks[kMaxSpecDraft]{};
    double  exp_acc = 0.0;
    const uint32_t k_m = drafter.propose_chain(std::span<int32_t>(out_toks, kMaxSpecDraft), &exp_acc);
    if (k_m < 4u || exp_acc < 3.0) {
        std::fprintf(stderr, "[PROP FAIL] MorphSpecDrafter missed strong exact repetition (k=%u, acc=%.2f)\n",
                     k_m, exp_acc);
        ok = false;
    }
    const auto rep_dec = qwen4_evaluate_morph_bypass(k_m, exp_acc, 3u, strong_mtp_acc, 3u * kQ4MtpDraftPerStepMs);
    if (!rep_dec.bypass) {
        std::fprintf(stderr, "[PROP FAIL] strong repetition did not pass bypass gate\n");
        ok = false;
    }
    // Verify observe_verify_greedy + corpus publish work cleanly.
    const int32_t targets[kRowsPerStepMax] = {16, 17, 18, 19, 20, 21, 22, 23};
    drafter.observe_verify_greedy(std::span<const int32_t>(out_toks, k_m),
                                  std::span<const int32_t>(targets, k_m + 1u), k_m, (1ULL << (k_m + 1u)) - 1ULL);
    drafter.record_outcome(k_m, k_m);
    corpus->publish_sequence(pattern);
    if (corpus->published_sequences() != 1u) {
        std::fprintf(stderr, "[PROP FAIL] MorphSessionCorpus publish_sequence count wrong\n");
        ok = false;
    }

    if (ok) std::printf("[prop] PASS MorphSpec bypass guardrails + MorphSpecDrafter/Corpus smoke\n");
    return ok;
}

} // namespace

int main(int argc, char** argv) {
    const prop::Config cfg = prop::config_from_args(argc, argv, /*default_trials=*/250);
    prop::print_banner("prop_qwen4_r1", cfg);
    bool ok = true;
    ok = prop_batch_mtp(cfg) && ok;
    ok = prop_single_pass(cfg) && ok;
    ok = prop_morph_spec(cfg) && ok;
    std::printf("[prop] prop_qwen4_r1: %s\n", ok ? "ALL PASS" : "FAILED");
    return ok ? 0 : 1;
}
