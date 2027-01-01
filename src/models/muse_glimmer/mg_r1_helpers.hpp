#pragma once

// src/models/muse_glimmer/mg_r1_helpers.hpp — Pure C++20 Round 1 & Round 2 helpers for Muse-Glimmer-1.5:
//   1. Rollback / tuning flag names (latched once in MuseGlimmerEngine::create).
//   2. mg_prefill_take_rows / mg_tail_absorb_rows: tail-chunk absorption (R2: <= 128-row prompt tail; 64 under R2 rollback).
//   3. mg_resolve_busy_chunk / mg_effective_prefill_chunk: Round 2 busy_chunk throttling while active decoders run.
//   4. MgPendingTaps: bookkeeping of the lazily deferred DFlash-2 ingest (rows verified by a neural-bypass step).
//   5. mg_morph_bypass / mg_morph_bypass_in_batch: cost-aware MorphSpec-vs-DFlash-2 decision (solo & in-BatchTree).
//   6. mg_morph_tree_nodes: MgSpecTree -> armature DraftTreeNode view for observe_verify_tree_greedy.
//   7. mg_pack_multi_grafts_from_raw / mg_propose_multi_grafts_pack: Round 2 multi-branch MorphGraft -> flat32 comb packing.
//   8. MgBatchIngestPlan / mg_plan_batch_ingest: Round 2 mixed MorphSpec + DFlash BatchTree tap compaction & ingest plan.
//
// ZERO <cuda_runtime.h>: shared by mg_graph.cpp and the host property tests (tests/muse_glimmer/prop_mg_r1_helpers.cpp).

#include "mg_constants.hpp"
#include "mg_tree_spec.hpp"

#include "armature/morph_spec.hpp"
#include "armature/spec_sampling.hpp"

#include <algorithm>
#include <cstdint>
#include <span>

namespace stator::muse_glimmer {

// ---- 1. rollback flags (any value but "" / "0" disables) --------------------------------------------------------------
// STATOR_NO_MG_R1_ATTN_REUSE lives next to its kernel (kernels/mg_prefill_attn.hpp).
inline constexpr const char* kMgNoR1QkvgBm128Env    = "STATOR_NO_MG_R1_QKVG_BM128";
inline constexpr const char* kMgNoR1MorphSpecEnv    = "STATOR_NO_MG_R1_MORPH_SPEC";
inline constexpr const char* kMgNoR1TailAbsorbEnv   = "STATOR_NO_MG_R1_TAIL_ABSORB";
inline constexpr const char* kMgR1MorphDraftMsEnv   = "STATOR_MG_R1_MORPH_DRAFT_MS";  // MgMorphCost::draft_ms override
// Round 2 rollbacks & tuning (latched once at engine / drafter init).
inline constexpr const char* kMgNoR2BusyChunkEnv     = "STATOR_NO_MG_R2_BUSY_CHUNK";
inline constexpr const char* kMgR2BusyChunkEnv       = "STATOR_MG_R2_BUSY_CHUNK";
inline constexpr const char* kMgNoR2BatchDraftEnv    = "STATOR_NO_MG_R2_BATCH_DRAFT";
inline constexpr const char* kMgNoR2MultiGraftEnv    = "STATOR_NO_MG_R2_MULTI_GRAFT";
inline constexpr const char* kMgNoR2Tail128Env       = "STATOR_NO_MG_R2_TAIL128";
// Round 3 flags & constants (latched once at engine init).
// L2_STRIP is opt-in default OFF: STATOR_MG_PROFILE (#21575) proved 8x 512-row strips re-read W_gate+W_up (+55 ms)
// outweighing the -23 ms win from reg_norm_quant. Keep STATOR_MG_R3_L2_STRIP=1 for opt-in testing.
// MORPH_CURVE is opt-in default OFF per spark1 #21577 empirical A/B; keep STATOR_MG_R3_MORPH_CURVE=1 for opt-in.
inline constexpr const char* kMgNoR3RegNormQuantEnv  = "STATOR_NO_MG_R3_REG_NORM_QUANT";
inline constexpr const char* kMgR3L2StripEnv         = "STATOR_MG_R3_L2_STRIP";
inline constexpr const char* kMgNoR3L2StripEnv       = "STATOR_NO_MG_R3_L2_STRIP";
inline constexpr const char* kMgR3MorphCurveEnv      = "STATOR_MG_R3_MORPH_CURVE";
inline constexpr const char* kMgNoR3MorphCurveEnv    = "STATOR_NO_MG_R3_MORPH_CURVE";
inline constexpr const char* kMgNoPrefixCacheEnv     = "STATOR_NO_MG_PREFIX_CACHE";
inline constexpr uint32_t    kMgR3L2StripRows        = 512;  // 512 x 19968 x 2 B = 19.5 MiB < 24 MiB GB10 L2

// ---- 2. tail-chunk absorption -----------------------------------------------------------------------------------------
inline constexpr uint32_t kMgTailAbsorbRowsR1 = 64;
inline constexpr uint32_t kMgTailAbsorbRows   = 128;  // R2: absorbs chat-templated 4096..4224 prompts in 1 pass

// Absorption budget of a chunk size: at most `max_absorb` rows (128 default, 64 under STATOR_NO_MG_R2_TAIL128=1) and at
// most half a chunk (0 for exact-sized chunks).
constexpr uint32_t mg_tail_absorb_rows(uint32_t chunk_rows, uint32_t exact_rows,
                                       uint32_t max_absorb = kMgTailAbsorbRows) noexcept {
    return chunk_rows > exact_rows ? std::min(max_absorb, chunk_rows / 2u) : 0u;
}

// Rows of the next prefill pass: everything when it fits `chunk` + `absorb`, else one chunk. The result never exceeds
// chunk + absorb (=> the activation buffers hold that many rows) and is 0 only for remaining == 0.
constexpr uint32_t mg_prefill_take_rows(uint32_t chunk, uint32_t remaining, uint32_t absorb) noexcept {
    return uint64_t(remaining) <= uint64_t(chunk) + absorb ? remaining : chunk;
}

// Per-step absorption budget: only full-engine-chunk non-exact requests absorb a tail (capped to half the step's
// effective chunk so busy_chunk passes also stay bounded and never exceed chunk_rows + tail_absorb <= Rmax).
constexpr uint32_t mg_prefill_step_absorb(uint32_t step_chunk, uint32_t req_chunk, uint32_t engine_chunk,
                                          uint32_t tail_absorb, bool exact_prefill,
                                          uint32_t exact_rows = kMaxVerifyRows) noexcept {
    if (exact_prefill || req_chunk != engine_chunk || step_chunk <= exact_rows || tail_absorb == 0u) return 0u;
    const uint32_t half = step_chunk / 2u;
    return tail_absorb < half ? tail_absorb : half;
}

// ---- 2b. Round 2/3 busy_chunk scheduling during active decode ---------------------------------------------------------
// Round 3: 1024 matches kBM * kGroupM = 128 * 8 = 1024 L2 super-group so 1K prompts complete in 1 pass and 4K c=4
// avoids tiny-chunk overhead while keeping inter-decode chunk stalls <= 320 ms.
inline constexpr uint32_t kMgR2DefaultBusyChunk = 1024;
// Campaign 2 Round 2: bursts are drained at the full chunk (mg_c2r2_helpers.hpp), so busy_chunk only paces true late
// arrivals and EngineConfig::busy_chunk is honoured as configured (2048 when unset).
inline constexpr uint32_t kMgC2R2DefaultBusyChunk = 2048;

// Pure constexpr unsigned decimal parser clamped to [lo, hi]; nullptr / "" / malformed => dflt.
constexpr uint32_t mg_r2_parse_u32_clamped(const char* s, uint32_t lo, uint32_t hi, uint32_t dflt) noexcept {
    if (s == nullptr || s[0] == '\0' || lo > hi) return dflt;
    const char* p   = s;
    bool        neg = false;
    if (*p == '+' || *p == '-') {
        neg = (*p == '-');
        ++p;
    }
    if (*p < '0' || *p > '9') return dflt;
    uint64_t v = 0u;
    for (; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') return dflt;
        if (v <= uint64_t(hi)) v = v * 10u + uint64_t(*p - '0');
    }
    if (neg) return lo;
    if (v < uint64_t(lo)) return lo;
    if (v > uint64_t(hi)) return hi;
    return static_cast<uint32_t>(v);
}

// Latched busy_chunk at engine init:
//   * strict_exact || disabled || chunk_rows <= min_chunk => chunk_rows (full chunk; exact determinism)
//   * STATOR_MG_R2_BUSY_CHUNK set => parsed & clamped to [min_chunk, chunk_rows] (allows raising above 1024)
//   * else => min(kMgR2DefaultBusyChunk (1024), cfg_busy_chunk) clamped to [min_chunk, chunk_rows].
//     Note: EngineConfig::busy_chunk defaults to 2048 (indistinguishable from unset), so values > 1024 are capped
//     to the Round 3 1024-row default unless overridden explicitly via STATOR_MG_R2_BUSY_CHUNK.
//   * honor_cfg (C2R2, off under STATOR_NO_MG_C2R2_BURST_DRAIN=1) => cfg_busy_chunk (2048 when 0), same final clamp.
constexpr uint32_t mg_resolve_busy_chunk(uint32_t chunk_rows, uint32_t cfg_busy_chunk, const char* env_busy,
                                         bool disabled, bool strict_exact,
                                         uint32_t min_chunk = kMaxVerifyRows, bool honor_cfg = false) noexcept {
    if (strict_exact || disabled || chunk_rows <= min_chunk) return chunk_rows;
    const uint32_t base = honor_cfg ? kMgC2R2DefaultBusyChunk : kMgR2DefaultBusyChunk;
    const uint32_t dflt = base < chunk_rows ? base : chunk_rows;
    if (env_busy != nullptr && env_busy[0] != '\0') {
        return mg_r2_parse_u32_clamped(env_busy, min_chunk, chunk_rows, dflt);
    }
    uint32_t target = base;
    if (cfg_busy_chunk > 0u && (honor_cfg || cfg_busy_chunk < target)) target = cfg_busy_chunk;
    if (target < min_chunk) target = min_chunk;
    if (target > chunk_rows) target = chunk_rows;
    return target;
}

// Effective prefill chunk for one scheduler tick: uses busy_chunk only when !strict_exact AND decoding_count > 0.
constexpr uint32_t mg_effective_prefill_chunk(uint32_t base_chunk, uint32_t busy_chunk, uint32_t decoding_count,
                                              bool strict_exact, uint32_t min_chunk = kMaxVerifyRows) noexcept {
    if (strict_exact || decoding_count == 0u || busy_chunk == 0u || busy_chunk >= base_chunk) return base_chunk;
    if (busy_chunk < min_chunk) return min_chunk < base_chunk ? min_chunk : base_chunk;
    return busy_chunk;
}

// ---- 3. lazily deferred drafter ingest --------------------------------------------------------------------------------
// Tap rows of consecutive bypass steps, stored densely in [0, rows) of a per-slot device area; they cover target
// positions [pos0, pos0 + rows). Replay must reproduce the EAGER ingest bit for bit, and the drafter ingests segments of
// > 16 live rows on a different (batched MXF4) path than <= 16-row ones. So next() merges neighbouring <= 16-row segments
// into <= 16-row calls (that path's rows do not depend on the partition) and returns a > 16-row segment as its own call.
inline constexpr uint32_t kMgPendingTapRows = 128;
inline constexpr uint32_t kMgPendingTapSmall = 16;  // == kMgDfChunkRows (static_assert in mg_graph.cpp)

struct MgPendingTaps {
    uint32_t pos0 = 0;
    uint32_t rows = 0;
    uint32_t done = 0;  // rows already replayed (only non-zero while a flush is running)
    uint32_t nseg = 0;
    uint8_t  seg[kMgPendingTapRows] = {};  // segment lengths (1 .. 64)

    constexpr void clear() noexcept { pos0 = rows = done = nseg = 0u; }
    constexpr bool empty() const noexcept { return rows == 0u; }

    // n rows at position pos fit behind the pending ones (contiguous, capacity).
    constexpr bool can_append(uint32_t pos, uint32_t n) const noexcept {
        return n >= 1u && n <= kMgTreeMaxEmit && done == 0u && rows + n <= kMgPendingTapRows &&
               (rows == 0u || pos == pos0 + rows);
    }
    // Returns the area row the new segment starts at. Precondition: can_append(pos, n).
    constexpr uint32_t append(uint32_t pos, uint32_t n) noexcept {
        if (rows == 0u) pos0 = pos;
        const uint32_t at = rows;
        seg[nseg++]       = static_cast<uint8_t>(n);
        rows += n;
        return at;
    }

    struct Call {
        uint32_t pos = 0;
        uint32_t row = 0;  // area row
        uint32_t n   = 0;  // 0 => nothing left
    };
    // Next drafter ingest call at replay offset `done`.
    constexpr Call next() const noexcept {
        Call     c{pos0 + done, done, 0u};
        uint32_t lo = 0u;
        for (uint32_t i = 0u; i < nseg; ++i) {
            const uint32_t hi = lo + seg[i];
            if (hi > done) {
                if (seg[i] > kMgPendingTapSmall) {
                    if (c.n == 0u) c.n = seg[i];
                    return c;
                }
                c.n = std::min(hi - done, kMgPendingTapSmall);
                if (c.n == kMgPendingTapSmall) return c;
            }
            lo = hi;
        }
        return c;
    }
    constexpr void advance(uint32_t n) noexcept {
        done += n;
        if (done >= rows) clear();
    }
};

// ---- 4. MorphSpec bypass decision -------------------------------------------------------------------------------------
// Step-time model in ms. The row slope and the R = 32 step time come from the TP = 2 BetterBench p50 figures in STATE.md
// (R = 16: 50.6 ms, R = 32: 52.0 ms); draft_ms is an ESTIMATE, override it with STATOR_MG_R1_MORPH_DRAFT_MS. Constants,
// not run-time measurements, so sampled (T > 0) output stays a function of (prompt, seed) only.
struct MgMorphCost {
    double draft_ms    = 6.0;     // DFlash-2 propose + ingest of one step
    double base_ms     = 43.2;    // verify pass without its per-row part
    double row_ms      = 0.0875;  // per verify row
    double neural_rows = 32.0;    // rows of a DFlash-2 tree verify
    double margin      = 0.05;    // required tokens / ms advantage
};
inline constexpr double kMgNeuralAcceptPrior = 3.0;    // accepted drafts per DFlash-2 step before the first observation
inline constexpr double kMgNeuralAcceptAlpha = 0.125;  // EMA weight of the newest step

// True iff a k-token chain with `morph_expected` accepted tokens beats a DFlash-2 step with `neural_expected` accepted
// tokens in tokens / ms. share >= 1: slots that would share one batched tree verify (the bypass leaves that batch and pays
// a whole pass alone).
constexpr bool mg_morph_bypass(double morph_expected, uint32_t k, double neural_expected, uint32_t share,
                               const MgMorphCost& c) noexcept {
    if (k == 0u || !(morph_expected > 0.0)) return false;
    const double s       = share > 1u ? double(share) : 1.0;
    const double t_morph = c.base_ms + c.row_ms * double(k + 1u);
    const double t_nn    = c.draft_ms + c.base_ms / s + c.row_ms * c.neural_rows;
    if (!(t_morph > 0.0) || !(t_nn > 0.0)) return false;
    const double en = neural_expected > 0.0 ? neural_expected : 0.0;
    return (1.0 + morph_expected) * t_nn >= (1.0 + c.margin) * (1.0 + en) * t_morph;
}

// Round 2: MorphSpec stays INSIDE the BatchTree trunk verify pass (sharing base_ms / share with the other slots in
// the batch while skipping DFlash-2 propose and deferring ingest). Compares in-batch tokens / ms against DFlash-2 at
// `slot_budget` rows.
constexpr bool mg_morph_bypass_in_batch(double morph_expected, uint32_t k, double neural_expected, uint32_t share,
                                        uint32_t slot_budget, const MgMorphCost& c) noexcept {
    if (k == 0u || slot_budget < 2u || !(morph_expected > 0.0)) return false;
    const uint32_t k_clamped = k < slot_budget ? k : (slot_budget - 1u);
    const double   em        = morph_expected < double(k_clamped) ? morph_expected : double(k_clamped);
    const double   s         = share > 1u ? double(share) : 1.0;
    const double   t_morph   = c.base_ms / s + c.row_ms * double(k_clamped + 1u);
    const double   t_nn      = c.draft_ms + c.base_ms / s + c.row_ms * double(slot_budget);
    if (!(t_morph > 0.0) || !(t_nn > 0.0)) return false;
    const double en = neural_expected > 0.0 ? neural_expected : 0.0;
    return (1.0 + em) * t_nn >= (1.0 + c.margin) * (1.0 + en) * t_morph;
}

// ---- 4b. Round 3 online-calibrated MorphSpec vs DFlash gate (armature @ 490ee97) --------------------------------------
// Replaces hardcoded TP=2 RoCE priors with online EMA VerifyLatencyCurve + DraftLatencyEma + per-step conditional chain
// probabilities from MorphSpecDrafter::propose_chain_with_probs (zero heap allocations).
inline armature::cache::VerifyLatencyCurve mg_default_verify_curve() noexcept {
    armature::cache::VerifyLatencyCurve c{};
    c.ema_alpha         = 0.20;
    c.default_anchor_ms = 56.0;  // cold-start TP=1 GB10 30B NVFP4 verify base
    c.default_slot_ms   = 0.12;
    c.default_slope_ms  = 0.12;
    return c;
}

inline armature::cache::DraftLatencyEma mg_default_draft_ema(double default_base_ms = 5.5) noexcept {
    armature::cache::DraftLatencyEma e{};
    e.ema_alpha            = 0.20;
    e.default_base_ms      = default_base_ms > 0.0 ? default_base_ms : 0.0;
    e.default_per_depth_ms = 0.0;  // DFlash-2 is parallel block drafting
    return e;
}

// Picks the optimal MorphSpec prefix depth d in [1, min(p_chain.size(), max_k)] that beats DFlash-2 in tokens/ms by
// (1 + margin) under the live VerifyLatencyCurve + DraftLatencyEma, or returns 0 to keep DFlash-2.
// `in_batch == true`: MorphSpec stays inside a `share`-slot BatchTree verify pass with `slot_budget` rows/slot.
// `in_batch == false`: solo bypass (if share > 1, leaving the batch pays a full 1-slot verify pass alone).
inline uint32_t mg_morph_bypass_depth_curve(std::span<const float> p_chain, uint32_t max_k, double neural_expected,
                                            uint32_t share, uint32_t slot_budget, bool in_batch,
                                            const armature::cache::VerifyLatencyCurve& curve,
                                            const armature::cache::DraftLatencyEma& draft_ema,
                                            double margin = 0.05) noexcept {
    const uint32_t cap = std::min<uint32_t>(static_cast<uint32_t>(p_chain.size()),
                                            in_batch && slot_budget >= 2u ? std::min(max_k, slot_budget - 1u) : max_k);
    if (cap == 0u || slot_budget < 2u) return 0u;
    const uint32_t s_clamped = share > 1u ? std::min<uint32_t>(share, armature::cache::VerifyLatencyCurve::kMaxBatchSlots)
                                          : 1u;
    const uint32_t k_nn      = slot_budget > 1u ? slot_budget - 1u : 1u;
    const double   t_draft   = draft_ema.predict_ms(k_nn);
    const double   t_ver_nn  = curve.predict_ms(s_clamped, s_clamped * slot_budget) / double(s_clamped);
    const double   t_nn      = t_draft + t_ver_nn;
    if (!(t_nn > 0.0)) return 0u;
    const double en     = neural_expected > 0.0 ? neural_expected : 0.0;
    const double req_m  = margin > 0.0 ? margin : 0.0;
    const double nn_tps = (1.0 + en) / t_nn;
    const double thresh = (1.0 + req_m) * nn_tps;

    double   surv       = 1.0;
    double   exp_acc    = 0.0;
    double   best_tps   = 0.0;
    uint32_t best_depth = 0u;
    for (uint32_t d = 1u; d <= cap; ++d) {
        const float pf = p_chain[d - 1u];
        const double p = (pf > 0.0f) ? (pf > 1.0f ? 1.0 : double(pf)) : 0.0;  // NaN -> 0
        surv *= p;
        exp_acc += surv;
        if (!(exp_acc > 0.0)) break;
        const double t_morph = in_batch
                                   ? (curve.predict_ms(s_clamped, s_clamped * (d + 1u)) / double(s_clamped))
                                   : curve.predict_ms(1u, d + 1u);
        if (!(t_morph > 0.0)) continue;
        const double tps = (1.0 + exp_acc) / t_morph;
        if (tps >= thresh && tps > best_tps) {
            best_tps   = tps;
            best_depth = d;
        }
    }
    return best_depth;
}

// ---- 5. verify tree -> DraftTreeNode ----------------------------------------------------------------------------------
// Row r of the tree pass is tree node r; armature numbers nodes without the anchor (node i == row i + 1, parent -1 == the
// anchor). Returns the node count n_nodes - 1 (0 for an anchor-only or malformed tree).
inline uint32_t mg_morph_tree_nodes(const MgSpecTree& t, armature::cache::DraftTreeNode (&out)[kMgTreeMaxNodes]) noexcept {
    if (t.n_nodes < 2u || t.n_nodes > kMgTreeMaxNodes) return 0u;
    for (uint32_t r = 1u; r < t.n_nodes; ++r) {
        out[r - 1u].token_id   = t.ids[r];
        out[r - 1u].parent_idx = t.parent[r] - 1;
        out[r - 1u].depth      = static_cast<uint32_t>(t.depth[r]);
    }
    return t.n_nodes - 1u;
}

// ---- 6. Round 2 multi-graft packing (armature::cache::MorphSpecDrafter::propose_multi_grafts -> flat32 comb) ----------
struct MgMultiGraftPack {
    uint32_t count                                         = 0;
    uint32_t len[kMgMaxSuffixGrafts]                       = {};
    int32_t  ids[kMgMaxSuffixGrafts][kMgTreeMaxDraft + 1u] = {};
};

// Converts up to kMgMaxSuffixGrafts (4) MorphGraft branches into validated, pairwise-disjoint (distinct first token)
// comb graft branches of length [1, min(max_depth, 15)] with all token ids in [0, vocab). Drops any branch that is
// completely covered by `guaranteed_spine` (which would add zero nodes to the tree).
inline MgMultiGraftPack mg_pack_multi_grafts_from_raw(std::span<const armature::cache::MorphGraft> raw,
                                                      uint32_t max_depth, uint32_t vocab,
                                                      std::span<const int32_t> guaranteed_spine = {}) noexcept {
    MgMultiGraftPack out{};
    const uint32_t   dcap = std::min<uint32_t>(max_depth, kMgTreeMaxDraft);
    if (dcap == 0u || vocab == 0u) return out;
    for (const armature::cache::MorphGraft& g : raw) {
        if (out.count >= kMgMaxSuffixGrafts) break;
        const uint32_t lim = std::min<uint32_t>({g.length, dcap, armature::cache::MorphGraft::kMaxDepth});
        uint32_t       len = 0u;
        while (len < lim && g.tokens[len] >= 0 && static_cast<uint32_t>(g.tokens[len]) < vocab) ++len;
        if (len == 0u) continue;
        const int32_t first = g.tokens[0];
        bool          dup   = false;
        for (uint32_t i = 0u; i < out.count; ++i) {
            if (out.ids[i][0] == first) {
                dup = true;
                break;
            }
        }
        if (dup) continue;
        if (len <= guaranteed_spine.size()) {
            bool covered = true;
            for (uint32_t j = 0u; j < len; ++j) {
                if (g.tokens[j] != guaranteed_spine[j]) {
                    covered = false;
                    break;
                }
            }
            if (covered) continue;
        }
        const uint32_t idx = out.count++;
        out.len[idx]       = len;
        for (uint32_t j = 0u; j < len; ++j) out.ids[idx][j] = g.tokens[j];
    }
    return out;
}

inline MgMultiGraftPack mg_propose_multi_grafts_pack(const armature::cache::MorphSpecDrafter& drafter,
                                                     uint32_t max_depth, uint32_t vocab,
                                                     std::span<const int32_t> guaranteed_spine = {}) {
    const uint32_t dcap = std::min<uint32_t>(max_depth, kMgTreeMaxDraft);
    if (dcap == 0u || vocab == 0u) return MgMultiGraftPack{};
    armature::cache::MorphGraft raw[kMgMaxSuffixGrafts + 1u]{};
    const uint32_t              n = drafter.propose_multi_grafts(raw, dcap);
    return mg_pack_multi_grafts_from_raw(std::span<const armature::cache::MorphGraft>(raw, n), dcap, vocab,
                                         guaranteed_spine);
}

// ---- 7. Round 2 BatchTree mixed MorphSpec + DFlash tap-compaction & batched ingest planner ----------------------------
struct MgBatchIngestSlice {
    uint32_t slot      = 0;
    uint32_t batch_idx = 0;  // index into MgBatchTreeLayout::slices
    uint32_t pos0      = 0;
    uint32_t n         = 0;
    uint32_t dst_row0  = 0;  // contiguous offset in sc.taps[0 .. total_rows)
};

struct MgBatchIngestPlan {
    uint32_t           n_ingest    = 0;
    uint32_t           total_rows  = 0;
    MgBatchIngestSlice items[4]    = {};
    uint32_t           n_defer     = 0;
    uint32_t           defer_bi[4] = {};  // batch indices whose taps go to per-slot pending area (>= Rmax)
    bool               valid       = false;
};

// Plans post-verify tap compaction across surviving BatchTree slots (mixed MorphSpec-deferred + DFlash-batched).
// Enforces: no duplicate surviving slots, emitted[bi] <= row_strides[bi], dst_row0 <= row_offs[bi] (in-place ascending
// copy never overwrites an unread row), and total_rows <= kMgTreeMaxNodes (64).
inline MgBatchIngestPlan mg_plan_batch_ingest(const uint32_t* slots, const uint32_t* row_offs,
                                              const uint32_t* row_strides, const uint32_t* pos0s,
                                              const uint32_t* emitted, const bool* survived, const bool* defer_slot,
                                              uint32_t n_slots) noexcept {
    MgBatchIngestPlan p{};
    if (n_slots == 0u || n_slots > 4u || slots == nullptr || row_offs == nullptr || row_strides == nullptr ||
        pos0s == nullptr || emitted == nullptr || survived == nullptr || defer_slot == nullptr) {
        return p;
    }
    uint32_t dst = 0u;
    for (uint32_t bi = 0u; bi < n_slots; ++bi) {
        if (!survived[bi] || emitted[bi] == 0u) continue;
        if (emitted[bi] > row_strides[bi]) return MgBatchIngestPlan{};
        for (uint32_t prev = 0u; prev < bi; ++prev) {
            if (survived[prev] && emitted[prev] > 0u && slots[prev] == slots[bi]) return MgBatchIngestPlan{};
        }
        if (defer_slot[bi]) {
            p.defer_bi[p.n_defer++] = bi;
        } else {
            if (dst > row_offs[bi]) return MgBatchIngestPlan{};
            if (dst + emitted[bi] > kMgTreeMaxNodes) return MgBatchIngestPlan{};
            MgBatchIngestSlice s{};
            s.slot                = slots[bi];
            s.batch_idx           = bi;
            s.pos0                = pos0s[bi];
            s.n                   = emitted[bi];
            s.dst_row0            = dst;
            p.items[p.n_ingest++] = s;
            dst += emitted[bi];
        }
    }
    p.total_rows = dst;
    p.valid      = true;
    return p;
}

} // namespace stator::muse_glimmer
