#pragma once

// src/models/qwen4/qwen4_mtp_opt.hpp — Qwen4 MTP speculative-step optimizer (v0.2.0, rollback: STATOR_NO_V02_MTP=1).
//
// Pure C++20 (no <cuda_runtime.h>): callable from qwen4_graph.cpp, qwen4_mtp_opt.cpp and tests/property/prop_mtp_parity.cu.
// The device side lives in kernels/qw4_mtp_exact.cu (IEEE-strict, `qw4_*` kernels); the dispatchers below are the only
// symbols the rest of the engine needs.
//
// ---- Conventions, pinned to qwen4_graph.cpp::spec_step / commit_verify (K = drafts this step, 0..kMaxMtpK) ---------
//   * R = K + 1 verify rows. `draft_tok` is int32 [K + 1]: draft_tok[0] = anchor (the seed token), draft_tok[1..K] = the
//     K drafted tokens d_1..d_K (draft d_j is the input of verify row j).
//   * `trunk_greedy` is int32 [K + 1]: trunk_greedy[t] = greedy target of verify row t (st_dispatch_sample_greedy output,
//     lowest-id tie break, i.e. `sc.mb_tok`). Draft d_{t+1} is accepted iff trunk_greedy[t] == draft_tok[t + 1].
//   * accepted_drafts m in [0, K]    = length of the leading run of matches (graph: `accepted`).
//     committed_rows  m + 1 in [1, K + 1] = rows kept by commit_verify (graph: `n_commit`). This is the value placed in
//     GdnReplayArgs / RingCommitArgs / QsaTailCommitArgs `.accepted` — NOT the number of accepted drafts.
//   * Emitted tokens = trunk_greedy[0 .. m] (m accepted drafts equal their targets, plus the bonus / correction token).
//   * `mtp_pos` is int32 [K + 1][3] (row-major by chain step j, 3 M-RoPE axes): every entry of row j is P_c + j, i.e.
//     exactly 3 * (K + 1) ints (graph: `mpos[j * 3 + ax]`, draft step views it at byte offset j * 12 with stride 1).
//     NOT the prefill [3][R] layout.
//   * `verdict` is int32 [K + 2] (single pinned buffer, read after ONE stream synchronize):
//        verdict[0]           = m
//        verdict[1 + t]       = trunk_greedy[t]   for t = 0 .. m          (m + 1 emitted tokens)
//        verdict[m + 2 .. K+1] = kMtpVerdictPad (-1)                       (padding, mirrors the sampler's out[n..] = -1)
//     The kernel writes exactly verdict[0 .. K + 1] and never anything at index >= K + 2.
//
// ---- Numerics ----------------------------------------------------------------------------------------------------
//   Nothing here changes any sampling math. The greedy targets come from st_dispatch_sample_greedy (same routine as
//   spec_step), so T = 0 spec-on output stays 0-bit-diff identical to spec-off. Mode B (T > 0) is untouched. The
//   adaptive K depends only on the outcomes of PREVIOUS steps (never on the current step's tokens), so the
//   per-step accept/reject law is unchanged and Mode B stays unbiased.

#include "qwen4_constants.hpp"

#include "armature/spec_sampling.hpp"
#include "stator/cuda_ctx.hpp"
#include "stator/types.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace stator::qwen4 {

// v0.9: default adaptive ceiling lowered 3 -> 2. On GB10 c = 1 (`100.25` vs `93.44 tok/s`), fewer wasted draft
// rows and smaller verify passes beat depth 3; STATOR_QWEN4_MTP_K = 1..7 / --spec-k still pin any depth, and
// STATOR_NO_V02_MTP = 1 still restores the v0.1.0 fixed engine depth.
inline constexpr uint32_t kDefaultMtpK = 2;                  // default adaptive ceiling
inline constexpr uint32_t kMaxMtpK     = kMaxSpecDraft;      // 7 == kMaxTokensPerStep - 1
inline constexpr int32_t  kMtpVerdictPad = -1;
static_assert(kMaxMtpK == kMaxTokensPerStep - 1u, "MTP depth is bounded by the verify row count");
static_assert(kDefaultMtpK >= 1u && kDefaultMtpK <= kMaxMtpK, "default MTP K must be a valid depth");
static_assert(kDefaultMtpK == 2u, "v0.9 default adaptive MTP depth ceiling");

constexpr uint32_t mtp_pos_ints(uint32_t k) noexcept { return 3u * (k + 1u); }
constexpr uint32_t mtp_verdict_ints(uint32_t k) noexcept { return k + 2u; }

// ---------------------------------------------------------------------------------------------------------------
// Device dispatchers (kernels/qw4_mtp_exact.cu). All are stream-ordered, allocation-free and CUDA-graph capturable.
// Views must be valid device-addressable (device or pinned-mapped) memory; sizes are validated.
// ---------------------------------------------------------------------------------------------------------------

// mtp_pos[j * 3 + ax] = P_c + j for j = 0..K, ax = 0..2. Writes exactly mtp_pos_ints(K) ints.
// `p_c_dev` (optional, int32 device scalar): when non-null it overrides `p_c` (graph-capture friendly).
Status dispatch_mtp_write_pos(CudaStream& stream, const BufferView& mtp_pos, uint32_t k, uint32_t p_c,
                              const BufferView& p_c_dev = BufferView{});

// Draft-chain prep: mtp_pos as above AND draft_tok[0] = anchor (draft_tok[1..K] are left untouched: the drafter
// writes them). `anchor_dev` / `p_c_dev` (optional int32 device scalars) override the by-value arguments.
Status dispatch_mtp_chain_prep(CudaStream& stream, const BufferView& mtp_pos, const BufferView& draft_tok, uint32_t k,
                               uint32_t p_c, int32_t anchor, const BufferView& p_c_dev = BufferView{},
                               const BufferView& anchor_dev = BufferView{});

// Greedy verdict (<<<1, 32>>>): reads trunk_greedy[0..K] and draft_tok[1..K], writes verdict[0..K+1] (see above).
Status dispatch_mtp_verdict_greedy(CudaStream& stream, const BufferView& trunk_greedy, const BufferView& draft_tok,
                                   const BufferView& verdict, uint32_t k);

// Decoded, validated verdict.
struct MtpVerdict {
    uint32_t accepted_drafts = 0;               // m in [0, K]
    uint32_t committed_rows  = 1;               // m + 1 in [1, K + 1]  (== emitted_count)
    uint32_t emitted_count   = 1;               // number of valid entries of tokens[]
    int32_t  tokens[kMaxTokensPerStep] = {};    // trunk_greedy[0 .. m]
};

// ---------------------------------------------------------------------------------------------------------------
// Acceptance tracking / depth control
// ---------------------------------------------------------------------------------------------------------------
// Integer fixed-point EWMA (Q16) of the per-step acceptance fraction accepted / proposed, with a +-1 step depth
// controller and hysteresis. Fully deterministic (no floating point) and monotone: from identical state, a
// pointwise-higher acceptance history never yields a smaller K.
class AcceptanceTracker {
public:
    static constexpr int32_t kOne      = 1 << 16;       // 1.0 in Q16
    static constexpr int32_t kLowQ16   = 22938;         // ~0.35: below -> K - 1
    static constexpr int32_t kHighQ16  = 42598;         // ~0.65: above -> K + 1
    static constexpr int32_t kAlphaShift = 3;           // EWMA weight 1/8

    AcceptanceTracker() noexcept { configure(0); }
    explicit AcceptanceTracker(uint32_t max_k) noexcept { configure(max_k); }

    // max_k == 0 disables (current_k() == 0). Otherwise max_k is clamped to [1, kMaxMtpK]; state is reset.
    void configure(uint32_t max_k) noexcept;
    // Restore the exact initial state (optimistic: K = max_k, EWMA = 1.0). Call on slot reset / new request.
    void reset() noexcept;
    // Account one finished step: `accepted_drafts` of `proposed` drafts (proposed = the K that ACTUALLY ran) were
    // accepted. proposed == 0 is ignored; accepted_drafts is clamped to proposed.
    void observe(uint32_t accepted_drafts, uint32_t proposed) noexcept;

    uint32_t current_k() const noexcept { return k_; }
    uint32_t max_k() const noexcept { return max_k_; }
    bool     enabled() const noexcept { return max_k_ != 0u; }
    int32_t  ewma_q16() const noexcept { return ewma_; }
    uint64_t steps() const noexcept { return steps_; }

    bool operator==(const AcceptanceTracker& o) const noexcept {
        return max_k_ == o.max_k_ && k_ == o.k_ && ewma_ == o.ewma_ && steps_ == o.steps_;
    }

private:
    uint32_t max_k_ = 0;
    uint32_t k_     = 0;
    int32_t  ewma_  = kOne;
    uint64_t steps_ = 0;
};

// v0.17 rollback toggle (std::getenv on EVERY call, never cached; set & != "0" => rollback).
bool hc_up_mix_v2_enabled() noexcept;   // !STATOR_NO_V17_HC_UP_V2

// ---------------------------------------------------------------------------------------------------------------
// v0.18 per-request adaptive K = 2 <-> 3 controller (rollback: STATOR_NO_V18_MTP_ADAPT_K3=1, re-read every step).
//
// Lives in the engine's per-request `Active` (NOT the engine-global optimizer): v0.17's engine-global K3 tracker
// was only reset when no other request was decoding, so a request admitted while another one decoded INHERITED a
// promoted K = 3 from its first step on (that is how gsm8k-00010 ran R = 4 verify passes within 8 tokens, which a
// fresh 1/512 EWMA starting at 0.80 cannot reach). Per-request state makes every request's K sequence a pure function
// of its own acceptance history, independent of concurrency / admission order.
//
// NOTE: the controller only decides how many drafts to propose. T = 0 output is K-invariant iff every verify row
// count R = K + 1 is rows-exact against R = 1 decode; prop_mtp_parity pins that per R (incl. R = 4 == kQsaRatio at
// every P_c % 4 phase) through the G0 rows-exact hook.
//
// Estimator: PER-POSITION acceptance probability p (draft j accepted given 0..j-1 accepted): each accepted draft is
// one hit, the first rejection (accepted < drafted) one miss; positions after the first rejection are unobserved.
// Q16 integer EWMA, weight 2^-kAlphaShift (1/64), deterministic, truncating division (no floating point):
//   K = 2 -> 3 iff n_obs >= kMinObs && p >= 0.82;   K = 3 -> 2 iff p <= 0.74;
//   K = 2 -> 1 iff n_obs >= kMinObs && p <= 0.30;   K = 1 -> 2 iff p >= 0.40.
// K never exceeds ceiling = min(3, engine depth); the engine additionally clamps to the per-step `cap`.
// ---------------------------------------------------------------------------------------------------------------
class AdaptiveK3Tracker {
public:
    static constexpr int32_t  kOne           = 1 << 16;
    static constexpr int32_t  kInitQ16       = 52429; // 0.80 (between the 2 <-> 3 thresholds)
    static constexpr int32_t  kPromoteQ16    = 53740; // ceil(0.82 * 2^16)
    static constexpr int32_t  kDemoteQ16     = 48496; // floor(0.74 * 2^16)
    static constexpr int32_t  kLowDemoteQ16  = 19660; // floor(0.30 * 2^16)
    static constexpr int32_t  kLowPromoteQ16 = 26215; // ceil(0.40 * 2^16)
    static constexpr int32_t  kAlphaShift    = 6;     // EWMA weight 1/64 (~25 steps of memory at K = 2)
    static constexpr uint32_t kMinObs        = 16u;
    static constexpr uint32_t kMaxK3         = 3u;
    static constexpr uint32_t kBaseK         = 2u;

    AdaptiveK3Tracker() noexcept { configure(0); }
    explicit AdaptiveK3Tracker(uint32_t ceiling) noexcept { configure(ceiling); }

    // ceiling == 0 disables (current_k() == 0); else clamped to [1, kMaxK3]. State is reset.
    void configure(uint32_t ceiling) noexcept;
    // K = min(kBaseK, ceiling), p = kInitQ16, n_obs = 0, switches = 0.
    void reset() noexcept;
    // One finished MTP step: `accepted_drafts` of `drafted` (the K that actually ran). drafted == 0 is ignored.
    void observe(uint32_t accepted_drafts, uint32_t drafted) noexcept;

    uint32_t current_k() const noexcept { return k_; }
    uint32_t ceiling() const noexcept { return ceiling_; }
    int32_t  p_ema_q16() const noexcept { return p_; }
    uint32_t n_obs() const noexcept { return n_; }
    uint32_t switches() const noexcept { return switches_; }

    bool operator==(const AdaptiveK3Tracker& o) const noexcept {
        return ceiling_ == o.ceiling_ && k_ == o.k_ && p_ == o.p_ && n_ == o.n_ && switches_ == o.switches_;
    }

private:
    uint32_t ceiling_  = 0;
    uint32_t k_        = 0;
    int32_t  p_        = kInitQ16;
    uint32_t n_        = 0;
    uint32_t switches_ = 0;
};

// v0.18 rollback toggles (std::getenv on EVERY call, never cached; set, non-empty & != "0" => rollback).
bool mtp_adapt_k3_v18_enabled() noexcept;   // !STATOR_NO_V18_MTP_ADAPT_K3
bool mtp_chain_graph_v18_enabled() noexcept; // !STATOR_NO_V18_MTP_CHAIN_GRAPH

// ---------------------------------------------------------------------------------------------------------------
// v0.19 per-request confidence-gated adaptive depth K = 1..5 (rollback: STATOR_NO_V19_MTP_CONF_DEPTH=1, re-read every
// step => the v0.18 AdaptiveK3Tracker, K <= 3). Lives in the engine's per-request `Active` next to the K3 tracker
// (same isolation guarantees: a pure function of the request's OWN completed-step history).
//
// Inputs of one COMPLETED step (never the current step's verify targets; the K of step s + 1 depends only on steps
// 0..s, so T = 0 output stays K-invariant via rows-exact verify, and Mode B's per-step law is unchanged):
//   * accepted / drafted (drafted = the K that actually ran);
//   * margin_milli = min over that step's drafts j < K of the NVFP4 draft head's top-1 minus best distinct-row
//     runner-up logit (qw4_head_screen_draft_nvfp4 out_margin), as saturated integer milli-logits (mtp_margin_milli),
//     plus margin_valid (false whenever no margin was produced: screen / exact draft heads, T > 0, rollback flag).
//
// State (integer / Q16 only, truncating division, no floating point):
//   p   per-position acceptance EWMA (weight 2^-kAlphaShift = 1/16; same hit / first-miss estimator as K3),
//   n   observed steps (min-obs gate kMinObs, in steps),
//   m   margin EWMA in milli-logits (weight 2^-kMarginShift = 1/4; valid steps only),
//   streak  consecutive valid steps at the CURRENT K with full accept AND step margin >= kStrongMilli,
//   hold    cooldown steps after a demotion during which no promotion happens (anti-thrash).
// Controller (demotions are checked first, one level per step):
//   K >= 4 -> K - 1  iff p <= kDemoteQ16[K]  or  accepted + 2 <= drafted (early rejection)  or  (m_obs > 0 && m < kWeakMilli)
//   K = 3 -> 2       iff p <= 0.74;   K = 2 -> 1 iff n >= kMinObs && p <= 0.30
//   K = 1 -> 2       iff p >= 0.40
//   K = 2 -> 3       iff hold == 0 && p >= 0.82 && (n >= kMinObs || streak >= kPromoteStreak)
//   K = 3, 4 -> K + 1 iff hold == 0 && streak >= kPromoteStreak && p >= kPromoteQ16[K] && m >= kStrongMilli
// i.e. depth beyond 3 REQUIRES positive draft-confidence evidence; without valid margins the controller never leaves
// 1..3. A demotion sets hold = kHoldSteps and clears streak; a promotion clears streak. K <= ceiling (<= kMaxAdaptiveK);
// the engine additionally clamps to the per-step `cap`. One-step monotone: from identical state, more accepted drafts
// or a larger margin never yields a smaller K (pinned by prop_mtp_parity).
// Thresholds are untuned first guesses (A-B-B-A on spark2 pending); every one is a named constant below.
//
// v0.20 MTP_CONF_K7 (rollback: STATOR_NO_V20_MTP_K7=1, re-read live by Qwen4MtpOptimizer::conf_ceiling()): the ceiling
// rises from kMaxAdaptiveK = 5 to kMaxAdaptiveKV20 = 7 (verify R = K + 1 <= 8, the v0.20 V2 exact rows 7..8). Depth
// 6 and 7 need much stronger, SUSTAINED evidence than 4 / 5, so medium-confidence text never pays for R = 7, 8 verify:
//   deep    consecutive valid steps at the CURRENT K with full accept AND step margin >= kDeepMilli (8.0 logits)
//   K = 5, 6 -> K + 1  iff hold == 0 && deep >= kDeepPromoteStreak && p >= kPromoteQ16[K] (0.92 / 0.94) &&
//                      m >= kDeepMilli
//   K = 6, 7 -> K - 1  iff any rejection (accepted < drafted)  or  no valid margin  or  step margin < kDeepWeakMilli
//                      or  p <= kDemoteQ16[K] (0.88 / 0.90)  (checked before every other rule)
// The K <= 5 rules above are untouched (the v0.19 3 -> 4 / 4 -> 5 promotion is restricted to K < kMaxAdaptiveK, which
// is exactly v0.19's `K < ceiling` whenever the ceiling is <= 5), so with the rollback (ceiling <= 5) the K sequence is
// BITWISE the v0.19 one; `deep` never influences a decision at K <= 4 and only gates 5 -> 6.
// ---------------------------------------------------------------------------------------------------------------
inline constexpr uint32_t kMaxAdaptiveK = 5u; // R = K + 1 <= 6: the v0.19 V2 exact verify kernels (rows 1..6)
static_assert(kMaxAdaptiveK + 1u <= kMaxTokensPerStep && kMaxAdaptiveK <= kMaxMtpK, "adaptive depth bounded by R <= 8");
inline constexpr uint32_t kMaxAdaptiveKV20 = 7u; // v0.20: R = K + 1 <= 8 (the v0.20 V2 exact verify rows 7..8)
static_assert(kMaxAdaptiveKV20 > kMaxAdaptiveK && kMaxAdaptiveKV20 + 1u <= kMaxTokensPerStep &&
                  kMaxAdaptiveKV20 <= kMaxMtpK,
              "v0.20 adaptive depth bounded by R <= kMaxTokensPerStep");

// Saturated, sanitized integer milli-logit margin: NaN / -inf / <= 0 -> 0, >= kMarginCapMilli / 1000 (incl. +inf) ->
// kMarginCapMilli, else trunc(m * 1000). Pure and deterministic (the only floating point on the host side of v0.19).
inline constexpr uint32_t kMarginCapMilli = 16000u;
uint32_t mtp_margin_milli(float margin) noexcept;
// min over j < k of mtp_margin_milli(margins[j]) (0 when k == 0 or margins == nullptr).
uint32_t mtp_step_margin_milli(const float* margins, uint32_t k) noexcept;

class AdaptiveConfKTracker {
public:
    static constexpr int32_t  kOne           = 1 << 16;
    static constexpr int32_t  kInitQ16       = 52429; // 0.80 (== AdaptiveK3Tracker::kInitQ16)
    static constexpr int32_t  kAlphaShift    = 4;     // p EWMA weight 1/16
    static constexpr int32_t  kMarginShift   = 2;     // m EWMA weight 1/4
    static constexpr uint32_t kMinObs        = 4u;    // observed steps before the acceptance-only 2 <-> 3 / 2 -> 1 moves
    static constexpr uint32_t kBaseK         = 2u;
    static constexpr uint32_t kPromoteStreak = 2u;
    static constexpr uint32_t kHoldSteps     = 8u;
    static constexpr uint32_t kStrongMilli   = 2000u; // 2.0 logits top-1 vs runner-up (~7.4x odds)
    static constexpr uint32_t kWeakMilli     = 1000u; // 1.0 logit
    static constexpr int32_t  kLowPromoteQ16 = 26215; // ceil(0.40 * 2^16): 1 -> 2
    static constexpr int32_t  kLowDemoteQ16  = 19660; // floor(0.30 * 2^16): 2 -> 1
    // Promotion thresholds K -> K + 1 (index K = 2..6) and demotion thresholds K -> K - 1 (index K = 3..7). Every
    // entry a rule can read is an explicit, non-zero threshold (0 entries are never read: index 0 / 1 / 7 promote,
    // 0 / 1 / 2 demote). Indices <= 5 are the v0.19 values; 5 -> 6 / 6 -> 7 promotion and 6 / 7 demotion are v0.20.
    static constexpr int32_t kPromoteQ16[kMaxAdaptiveKV20 + 1u] = {0,     0,     53740, 57672,
                                                                   59638, 60294, 61604, 0}; // 0.82 .88 .91 .92 .94 (ceil)
    static constexpr int32_t kDemoteQ16[kMaxAdaptiveKV20 + 1u]  = {0,     0,     0,     48496,
                                                                   53739, 56360, 57671, 58982}; // .74 .82 .86 .88 .90 (floor)
    // v0.20 deep-depth gate (K = 6, 7; see the class comment above).
    static constexpr uint32_t kDeepMinK          = kMaxAdaptiveK + 1u; // 6: first depth behind the deep gate
    static constexpr uint32_t kDeepMilli         = 8000u;              // 8.0 logits top-1 vs runner-up (~3000x odds)
    static constexpr uint32_t kDeepWeakMilli     = 4000u;              // 4.0 logits: below => leave K >= 6 at once
    static constexpr uint32_t kDeepPromoteStreak = 3u;

    // v0.21 MTP_EV_DEPTH (active unless STATOR_NO_V21_MTP_EV_DEPTH=1): faster, GB10-EV-calibrated depth adaptation
    // for K = 2..5 on short/medium (gen=128) and mixed requests while preserving v0.20's strict K >= 6 deep gate
    // (on GB10, K=5 beats K=6,7 even at ~98% accept unless margins are >= 8.0 logits sustained).
    static constexpr uint32_t kEvHoldSteps         = 3u;
    static constexpr uint32_t kEvDeepMilli         = 8500u;              // 8.5 logits: conservative K >= 6 entry
    static constexpr uint32_t kEvDeepWeakMilli     = 4500u;              // 4.5 logits: below => leave K >= 6 at once
    static constexpr uint32_t kEvDeepPromoteStreak = kDeepPromoteStreak; // 3 consecutive deep full accepts
    static constexpr int32_t  kEvLowPromoteQ16     = 29492; // ceil(0.45 * 2^16): 1 -> 2
    static constexpr int32_t  kEvLowDemoteQ16      = 22937; // floor(0.35 * 2^16): 2 -> 1
    static constexpr int32_t  kEvPromoteQ16[kMaxAdaptiveKV20 + 1u] = {0,     0,     51119, 55706,
                                                                     58983, 60294, 61604, 0}; // .78 .85 .90 .92 .94 (ceil)
    static constexpr int32_t  kEvDemoteQ16[kMaxAdaptiveKV20 + 1u]  = {0,     0,     0,     42598,
                                                                     51118, 55050, 57671, 58982}; // .65 .78 .84 .88 .90 (floor)

    AdaptiveConfKTracker() noexcept { configure(0); }
    explicit AdaptiveConfKTracker(uint32_t ceiling) noexcept { configure(ceiling); }

    // ceiling == 0 disables (current_k() == 0); else clamped to [1, kMaxAdaptiveKV20]. State is reset.
    // (Qwen4MtpOptimizer::conf_ceiling() passes <= kMaxAdaptiveK under STATOR_NO_V20_MTP_K7 => the v0.19 controller.)
    void configure(uint32_t ceiling) noexcept;
    // K = min(kBaseK, ceiling), p = kInitQ16, m = 0, n = m_obs = streak = deep = hold = switches = 0.
    void reset() noexcept;
    // One finished MTP step (see the class comment). drafted == 0 is ignored; accepted is clamped to drafted;
    // margin_milli is clamped to kMarginCapMilli and ignored unless margin_valid.
    void observe(uint32_t accepted_drafts, uint32_t drafted, uint32_t margin_milli, bool margin_valid) noexcept;

    uint32_t current_k() const noexcept { return k_; }
    uint32_t ceiling() const noexcept { return ceiling_; }
    int32_t  p_ema_q16() const noexcept { return p_; }
    uint32_t margin_ema_milli() const noexcept { return m_; }
    uint32_t n_obs() const noexcept { return n_; }
    uint32_t margin_obs() const noexcept { return m_obs_; }
    uint32_t streak() const noexcept { return streak_; }
    uint32_t deep_streak() const noexcept { return deep_; }
    uint32_t hold() const noexcept { return hold_; }
    uint32_t switches() const noexcept { return switches_; }

    bool operator==(const AdaptiveConfKTracker& o) const noexcept {
        return ceiling_ == o.ceiling_ && k_ == o.k_ && p_ == o.p_ && m_ == o.m_ && n_ == o.n_ && m_obs_ == o.m_obs_ &&
               streak_ == o.streak_ && deep_ == o.deep_ && hold_ == o.hold_ && switches_ == o.switches_;
    }

private:
    uint32_t ceiling_  = 0;
    uint32_t k_        = 0;
    int32_t  p_        = kInitQ16;
    uint32_t m_        = 0;
    uint32_t n_        = 0;
    uint32_t m_obs_    = 0;
    uint32_t streak_   = 0;
    uint32_t deep_     = 0; // v0.20 deep streak (margin >= kDeepMilli full accepts at the current K)
    uint32_t hold_     = 0;
    uint32_t switches_ = 0;
};

// v0.19 rollback toggles (std::getenv on EVERY call, never cached; set, non-empty & != "0" => rollback).
bool mtp_conf_depth_v19_enabled() noexcept; // !STATOR_NO_V19_MTP_CONF_DEPTH
bool mtp_draft_fast_v19_enabled() noexcept; // !STATOR_NO_V19_MTP_DRAFT_FAST
// v0.20 rollback toggles (same spelling and live-read contract as the v0.19 toggles).
bool mtp_k7_v20_enabled() noexcept;       // !STATOR_NO_V20_MTP_K7: adaptive ceiling 7 (else 5, the v0.19 controller)
bool mtp_draft_v2_v20_enabled() noexcept; // !STATOR_NO_V20_MTP_DRAFT_V2: single-launch NVFP4 draft head (fused final)
// v0.21 rollback toggles (same live std::getenv contract: set, non-empty & != "0" => rollback).
bool mtp_conf_trunc_v21_enabled() noexcept; // !STATOR_NO_V21_MTP_CONF_TRUNC: truncate low-margin verify tails
bool mtp_ev_depth_v21_enabled() noexcept;   // !STATOR_NO_V21_MTP_EV_DEPTH: fast EV-calibrated AdaptiveConfKTracker

// v0.21 confidence-gated verify truncation (greedy T = 0 only, zero extra syncs): scans margins[1 .. k_draft - 1]
// and returns the smallest j >= 1 where mtp_margin_milli(margins[j]) < kTruncMilli[j] (or k_draft if none).
// Pure, deterministic, always returns in [1, k_draft] for k_draft >= 1 (0 for k_draft == 0), and monotone in both
// margins (pointwise) and k_draft.
inline constexpr uint32_t kTruncMilli[kMaxSpecDraft] = {0u, 50u, 120u, 300u, 420u, 450u, 450u};
uint32_t select_verify_k_conf_trunc(uint32_t k_draft, const float* margins) noexcept;

// Test-only telemetry for confidence-gated verify truncation (used by prop_mtp_parity Section 20b).
struct MtpConfTruncTestStats {
    uint64_t trunc_steps       = 0;
    uint64_t trunc_to_1        = 0;
    uint64_t trunc_full_accept = 0;
};
void                   reset_mtp_conf_trunc_stats_for_test() noexcept;
void                   record_mtp_conf_trunc_for_test(uint32_t k_verify, uint32_t k_draft, uint32_t accepted) noexcept;
MtpConfTruncTestStats  mtp_conf_trunc_stats_for_test() noexcept;

// v0.19 draft-graph key bits (GraphKey::flags of the per-step draft graphs and the chain graph; bits 0..3 are the
// v0.9 screen / nvfp4 / shortlist encoding). Each bit changes what a captured graph contains, so a live flag flip
// records a new graph instead of replaying a stale one.
inline constexpr uint8_t kMtpDraftFlagMargin   = 1u << 4; // NVFP4 draft head writes sc.draft_margin[j]
inline constexpr uint8_t kMtpDraftFlagFitGrid  = 1u << 5; // NVFP4 draft pass on the co-resident-fit grid
inline constexpr uint8_t kMtpDraftFlagFoldTail = 1u << 6; // chain graph only: mtp_tail_work refresh inside the graph
// v0.20 MTP_DRAFT_V2: the NVFP4 draft head runs as ONE launch (pass + last-block-done final reduction) instead of
// pass + 1-block final kernel (the last free GraphKey::flags bit; tokens / margins are BITWISE identical either way).
inline constexpr uint8_t kMtpDraftFlagFusedHead = 1u << 7;
static_assert((kMtpDraftFlagFusedHead & (kMtpDraftFlagMargin | kMtpDraftFlagFitGrid | kMtpDraftFlagFoldTail | 0x0Fu)) == 0u,
              "v0.20 draft graph-key bit must be disjoint from the v0.9 / v0.19 bits");

// v0.18 test hook (NOT a tuning knob): STATOR_TEST_V18_MTP_K_CYCLE = "1324" forces the MTP depth of spec step s to
// digit[s % len] (each digit 1..7, at most kMtpKCycleMax digits), still clamped to the per-step cap. Lets one engine
// exercise K = 1 <-> 2 <-> 3 <-> 4 switching inside a single request (STATOR_QWEN4_MTP_K is read once at create).
inline constexpr uint32_t kMtpKCycleMax = 16u;
struct MtpKCycle {
    uint32_t len = 0;                 // 0 => unset / invalid (hook inactive)
    uint8_t  k[kMtpKCycleMax] = {};
    // Depth for spec step `step` (0 when inactive).
    uint32_t at(uint64_t step) const noexcept { return len == 0u ? 0u : k[step % len]; }
};
// Pure parser: nullptr / "" / any non-digit / digit 0 or > kMaxMtpK / longer than kMtpKCycleMax => len = 0.
MtpKCycle parse_mtp_k_cycle(const char* value) noexcept;

// v0.18 single-graph MTP draft chain: the graph runner's ONE base Qw4StepCtrl (pos0 = P_c, rows = 1, page table,
// reserved0 = anchor bits) is expanded ON DEVICE, inside the captured graph, into one Qw4StepCtrl per chain step
// (pos0 = P_c + j, rows = 1, accepted = 1, sparse = qw4_step_is_sparse(P_c + j, 1, budget_groups)) == exactly the
// ctrl the per-step draft graph j uploads, plus mtp_pos[0 .. K] and draft_tok[0] = anchor (qw4_mtp_chain_prep).
inline constexpr uint32_t kMtpChainCtrlBytes  = 128u;                                // == sizeof(Qw4StepCtrl)
inline constexpr uint32_t kMtpChainBlockBytes = (kMaxMtpK + 1u) * kMtpChainCtrlBytes; // ctrl[0 .. kMaxMtpK]
// Host mirror of the device per-step derivation (pure; pinned by prop_mtp_parity).
constexpr uint32_t mtp_chain_step_sparse(uint32_t p_c, uint32_t j, uint32_t budget_groups) noexcept {
    return ((p_c + j + 1u) / kQsaRatio) > budget_groups ? 1u : 0u;
}
// Expands base_ctrl (device Qw4StepCtrl*) into chain_ctrl[0 .. k] (device, kMtpChainBlockBytes) + mtp_pos + draft_tok[0].
// <<<1, 32>>>, integer only, capturable. k in 1..kMaxMtpK.
Status dispatch_mtp_chain_ctrl(CudaStream& stream, const void* base_ctrl, const BufferView& chain_ctrl,
                               const BufferView& mtp_pos, const BufferView& draft_tok, uint32_t k,
                               uint32_t budget_groups);
// GraphKey of the chain graph: step_kind kMtpChainStepKind, rows = K, batch_bucket = 1, spec_mode = slot,
// flags = use_screen | use_nvfp4 << 1 | shortlist_bits << 2 (same encoding as the per-step draft graphs).
inline constexpr uint8_t kMtpChainStepKind = 5u; // 0 decode, 1 verify, 2 draft, 3 batch decode, 4 commit_verify

// ---------------------------------------------------------------------------------------------------------------
// v0.17 c = 1 decode fusions (declared here so qwen4_graph.cpp / tests need no new kernels-lane header symbols).
// ---------------------------------------------------------------------------------------------------------------
struct HcReadArgs;
struct HcUpMixNvfp4Args;

// kernels/qw4_norm_hc_exact.cu: qw4_hc_lowrank_act (from act.d / act.inj_raw; writes act.inj when act.has_inj and
// mirrors act.a when valid) folded into a (column, stream)-parallel qw4_hc_up_mix_nvfp4 (up.a is ignored). BITWISE
// identical to Qwen4Kernels::hc_lowrank_act(act) + Qwen4Kernels::hc_up_mix_nvfp4(up) for every row count; the graph
// uses it for rows <= kHcUpMixRowsPerBlock. act.{rows, rank, hc_count} must equal up.{rows, rank, hc_count}.
Status hc_up_mix_v2(CudaStream& s, const HcReadArgs& act, const HcUpMixNvfp4Args& up);
// Test-only LOCAL: 0 evidence: max cudaFuncAttributes::localSizeBytes over the v0.17 kernels of each TU.
Status hc_up_mix_v2_max_local_bytes(uint32_t* out);

// Result of parsing STATOR_QWEN4_MTP_K.
struct MtpEnvK {
    enum class Kind : uint8_t { Unset, Invalid, Disabled, Fixed };
    Kind     kind = Kind::Unset;
    uint32_t k    = 0; // valid for Fixed (1..kMaxMtpK)
};

// Pure parsers (no getenv): nullptr / "" -> Unset; "0" -> Disabled; "1".."7" -> Fixed; anything else -> Invalid.
MtpEnvK parse_mtp_k_env(const char* value) noexcept;
// STATOR_NO_V02_MTP: true iff the value is exactly "1".
bool parse_no_v02_mtp_env(const char* value) noexcept;

struct MtpOptimizerConfig {
    uint32_t engine_k = 0;      // v0.1.0 configured depth (spec.max_draft_k clamped); 0 => no MTP in this engine
    bool     v02      = true;   // false => STATOR_NO_V02_MTP rollback
    MtpEnvK  env{};             // STATOR_QWEN4_MTP_K
};

class Qwen4MtpOptimizer {
public:
    using Config = MtpOptimizerConfig;

    Qwen4MtpOptimizer() noexcept { apply(Config{}); }
    explicit Qwen4MtpOptimizer(const Config& cfg) noexcept { apply(cfg); }

    // Reads STATOR_NO_V02_MTP and STATOR_QWEN4_MTP_K from the process environment.
    static Config config_from_environment(uint32_t engine_k) noexcept;

    // v0.2 semantics:
    //   engine_k == 0                    -> disabled (select_k() == 0).
    //   STATOR_QWEN4_MTP_K = 0           -> disabled.   = 1..7 -> fixed depth K (adaptation off).
    //   unset / invalid                  -> adaptive, ceiling min(kDefaultMtpK, engine_k).
    // Rollback (v02 == false): fixed depth engine_k, env ignored, tracker unused, no device verdict path.
    void apply(const Config& cfg) noexcept;

    bool is_v02_enabled() const noexcept { return cfg_.v02; }
    bool enabled() const noexcept { return max_k_ != 0u; }
    bool adaptive() const noexcept { return adaptive_; }
    // True iff the engine should use the device chain-prep / device verdict path (v0.2 on and MTP enabled).
    bool use_device_verdict() const noexcept { return cfg_.v02 && enabled(); }
    const MtpEnvK& env_k_override() const noexcept { return cfg_.env; }
    // Largest depth select_k() can return.
    uint32_t max_k() const noexcept { return max_k_; }
    const AcceptanceTracker& tracker() const noexcept { return tracker_; }

    // Depth for the next step: 0 when disabled, else min(base depth, cap) clamped to >= 1 when cap >= 1.
    // `cap` is the room / token-budget limit the engine already computes (0 => no room => returns 0).
    uint32_t select_k(uint32_t cap = kMaxMtpK) const noexcept;
    // v0.18: ceiling of a per-request AdaptiveK3Tracker: min(3, engine depth) in the adaptive (env-unset / invalid,
    // v0.2-on) mode, 0 otherwise (STATOR_QWEN4_MTP_K = 1..7 / 0 and the STATOR_NO_V02_MTP rollback are honoured).
    uint32_t k3_ceiling() const noexcept {
        return adaptive_ ? (cfg_.engine_k < AdaptiveK3Tracker::kMaxK3 ? cfg_.engine_k : AdaptiveK3Tracker::kMaxK3) : 0u;
    }
    // v0.18: select_k with the per-request K3 controller replacing the v0.9 tracker in adaptive mode (identical to
    // select_k(cap) whenever k3.ceiling() == 0 or the optimizer is not adaptive).
    uint32_t select_k_k3(uint32_t cap, const AdaptiveK3Tracker& k3) const noexcept;
    // v0.19: ceiling of a per-request AdaptiveConfKTracker: min(kMaxAdaptiveK, engine depth) in the adaptive mode, 0
    // otherwise (STATOR_QWEN4_MTP_K = 1..7 / 0 and STATOR_NO_V02_MTP fall through exactly like k3_ceiling()).
    // v0.20: min(kMaxAdaptiveKV20, engine depth) unless STATOR_NO_V20_MTP_K7 (live std::getenv on every call, so
    // select_k_conf caps a running request at K <= 5 as soon as the flag is set). Pins / the K-cycle hook are not capped.
    uint32_t conf_ceiling() const noexcept {
        const uint32_t mx = mtp_k7_v20_enabled() ? kMaxAdaptiveKV20 : kMaxAdaptiveK;
        return adaptive_ ? (cfg_.engine_k < mx ? cfg_.engine_k : mx) : 0u;
    }
    // v0.19: select_k with the per-request confidence controller (identical to select_k(cap) whenever
    // t.ceiling() == 0 or the optimizer is not adaptive).
    uint32_t select_k_conf(uint32_t cap, const AdaptiveConfKTracker& t) const noexcept;
    // Feed one step's outcome: `ran_k` is the depth that actually ran (after room/budget clamping).
    void observe(uint32_t accepted_drafts, uint32_t ran_k) noexcept;
    // Slot reset / new request.
    void reset() noexcept { tracker_.reset(); }

    // accepted_drafts (0..K) <-> committed_rows (1..K+1)
    static constexpr uint32_t committed_rows_of(uint32_t accepted_drafts) noexcept { return accepted_drafts + 1u; }
    static constexpr uint32_t accepted_drafts_of(uint32_t committed_rows) noexcept { return committed_rows - 1u; }

    // ---- device helpers ------------------------------------------------------------------------------------------
    Status prepare_chain(CudaStream& stream, const BufferView& mtp_pos, const BufferView& draft_tok, uint32_t k,
                         uint32_t p_c, int32_t anchor) const {
        return dispatch_mtp_chain_prep(stream, mtp_pos, draft_tok, k, p_c, anchor);
    }
    Status write_positions(CudaStream& stream, const BufferView& mtp_pos, uint32_t k, uint32_t p_c) const {
        return dispatch_mtp_write_pos(stream, mtp_pos, k, p_c);
    }

    // Enqueue (no sync): greedy targets of the R = K + 1 verify rows via st_dispatch_sample_greedy into
    // `trunk_scratch` (int32 [K + 1]), then the device verdict into `verdict` (int32 [K + 2]).
    // logits_f32: F32 [K + 1, vocab_stride].
    Status enqueue_greedy_verdict(CudaStream& stream, const BufferView& logits_f32, uint32_t vocab_real,
                                  uint32_t vocab_stride, const BufferView& trunk_scratch, const BufferView& draft_tok,
                                  const BufferView& verdict, uint32_t k) const;
    // enqueue_greedy_verdict + ONE stream synchronize + decode from the verdict's pinned host mapping.
    Status run_greedy_verdict(CudaStream& stream, const BufferView& logits_f32, uint32_t vocab_real,
                              uint32_t vocab_stride, const BufferView& trunk_scratch, const BufferView& draft_tok,
                              const BufferView& verdict, uint32_t k, MtpVerdict* out) const;
    // Decode + validate a host verdict[K + 2] (range of m, padding == -1 for indices m + 2 .. K + 1).
    static Status decode_verdict(const int32_t* host_verdict, uint32_t k, MtpVerdict* out);

private:
    Config            cfg_{};
    AcceptanceTracker tracker_{};
    uint32_t          max_k_    = 0;
    uint32_t          fixed_k_  = 0;
    bool              adaptive_ = false;
};

// ---------------------------------------------------------------------------------------------------------------
// v0.22 PROMPT_LOOKUP (rollback: STATOR_NO_V22_PROMPT_LOOKUP=1, re-read live on every propose()).
//
// Zero-heap suffix n-gram drafter: for code edits, JSON / markdown, RAG answers, summaries and other repetitive spans,
// the continuation of the most recent earlier occurrence of the current 4- / 3- (/ 2-) gram suffix of
// prompt + generated tokens is proposed as K = 1..kMaxMtpK draft tokens, on the CPU (< 5 us, 0 GPU weight reads).
// propose() == 0 => no confident match: the caller runs the normal GPU MTP draft chain.
//
// Data structures (all allocated once in init(); reset / seed_prompt / append_tokens / propose allocate 0 bytes):
//   history_        int32 ring [capacity] (power of 2); logical token position p lives in slot p & (capacity - 1).
//   head_[g]        uint32 [buckets]: most recently indexed logical END position of a g-gram per hash bucket (g = 2, 3, 4).
//   prev_[g]        uint32 [capacity]: intrusive chain, prev_[g][p & mask] = previous end position in p's bucket (< p).
// Footprint at the default capacity 65536 / 32768 buckets: 256 KiB + 3 * (128 + 256) KiB = 1.375 MiB (< 2 MiB).
//
// Invariants (why stale entries can never be followed and chains can never cycle):
//   * Positions are MONOTONIC logical positions (never ring slots); kLookupInvalidPos == UINT32_MAX marks "none".
//   * Lag-1 insertion: the g-gram ending at p is indexed when token p + 1 is appended, so every indexed end position is
//     <= L - 2 (L = total_tokens()): each one has >= 1 continuation token and the live suffix never matches itself.
//   * live window lo = max(L - window, seq_start): slot (p & mask) of any p >= lo has not been overwritten since p was
//     written, so history_ and prev_ at that slot are exact. A chain walk stops at the first p < lo + g - 1 (all older
//     nodes are smaller still), so overwritten slots are never read. Chains strictly decrease => no cycles.
//   * Bounded scan: at most kLookupMaxCandidates chain nodes per n-gram length (most recent first); the first exact
//     g-token match wins (=> most-recent-match priority), longer grams first (4 -> 3 -> 2, down to min_gram).
//   * uint32 logical positions are rebased (by a multiple of capacity, O(capacity + buckets), once per ~3.7e9 tokens)
//     before they could reach kLookupInvalidPos, so even adversarial streams never overflow.
// ---------------------------------------------------------------------------------------------------------------
inline constexpr uint32_t kDefaultLookupCapacity = 65536u; // tokens per slot ring (power of 2)
inline constexpr uint32_t kMinLookupCapacity     = 64u;
inline constexpr uint32_t kMaxLookupCapacity     = 65536u; // keeps the per-slot footprint < 2 MiB
inline constexpr uint32_t kDefaultLookupBuckets  = 32768u; // buckets per n-gram table at the default capacity
inline constexpr uint32_t kMinLookupBuckets      = 64u;
inline constexpr uint32_t kMaxLookupBuckets      = 65536u;
inline constexpr uint32_t kLookupMaxCandidates   = 8u;     // chain nodes probed per n-gram length
inline constexpr uint32_t kLookupMinWindow       = 16u;    // smallest live window reset(max_len) can select
inline constexpr uint32_t kLookupMinGramLo       = 2u;
inline constexpr uint32_t kLookupMaxGram         = 4u;
inline constexpr uint32_t kDefaultLookupMinGram  = 3u;
inline constexpr uint32_t kLookupInvalidPos      = 0xFFFFFFFFu;
inline constexpr uint32_t kLookupRebaseAt        = 0xF0000000u; // logical position that triggers a rebase
static_assert((kDefaultLookupCapacity & (kDefaultLookupCapacity - 1u)) == 0u, "lookup capacity must be a power of 2");
static_assert(kDefaultLookupBuckets >= kMinLookupBuckets && kDefaultLookupBuckets <= kMaxLookupBuckets,
              "default lookup buckets in range");
static_assert(kLookupMinWindow >= kLookupMaxGram + 1u && kLookupMinWindow <= kMinLookupCapacity,
              "the minimum window must hold a max-gram suffix plus one continuation");
static_assert(kMaxLookupCapacity * 4u + 3u * (kMaxLookupBuckets + kMaxLookupCapacity) * 4u < 2u * 1024u * 1024u,
              "worst-case PromptLookupDrafter footprint must stay < 2 MiB");

// v0.22 rollback toggle (std::getenv on EVERY call, never cached; set, non-empty & != "0" => rollback).
bool prompt_lookup_v22_enabled() noexcept; // !STATOR_NO_V22_PROMPT_LOOKUP
// Pure parser of STATOR_V22_LOOKUP_MIN_GRAM: exactly "2" / "3" / "4" -> 2 / 3 / 4; anything else (nullptr, "",
// out of range, trailing characters) -> kDefaultLookupMinGram.
uint32_t parse_prompt_lookup_min_gram(const char* value) noexcept;
// Live: parse_prompt_lookup_min_gram(std::getenv("STATOR_V22_LOOKUP_MIN_GRAM")) on every call.
uint32_t prompt_lookup_min_gram_v22() noexcept;

// Identity of the drafter's heap buffers (data pointers + capacities): unchanged <=> no reallocation happened.
struct PromptLookupBufferSnapshot {
    static constexpr uint32_t kBuffers = 7u; // history, head[2..4], prev[2..4]
    const void* data[kBuffers] = {};
    size_t      capacity[kBuffers] = {};
    bool operator==(const PromptLookupBufferSnapshot& o) const noexcept {
        for (uint32_t i = 0; i < kBuffers; ++i) {
            if (data[i] != o.data[i] || capacity[i] != o.capacity[i]) return false;
        }
        return true;
    }
};

class PromptLookupDrafter {
public:
    // Allocates the default capacity (1.375 MiB) once; ready to use (reset state) right away.
    PromptLookupDrafter();
    explicit PromptLookupDrafter(uint32_t capacity, uint32_t buckets = 0u);

    // (Re)allocate: capacity is rounded up to a power of 2 and clamped to [kMinLookupCapacity, kMaxLookupCapacity];
    // buckets == 0 => clamp(capacity / 2, kMinLookupBuckets, kDefaultLookupBuckets), else rounded up to a power of 2
    // and clamped to [kMinLookupBuckets, kMaxLookupBuckets]. Re-uses the existing buffers when the sizes are
    // unchanged. Ends with reset(). The ONLY allocating call (besides the constructors).
    void init(uint32_t capacity = kDefaultLookupCapacity, uint32_t buckets = 0u);

    // Start an empty sequence. 0 allocations. max_len > 0 restricts the live lookup window to
    // max(max_len, kLookupMinWindow) tokens (when smaller than capacity()); 0 => window = capacity().
    void reset(uint32_t max_len = 0u) noexcept;
    // Start a NEW sequence holding exactly tokens[0 .. n - 1] (any previous tokens are dropped; the window chosen by
    // the last reset(max_len) is kept). Both `reset(m); seed_prompt(p, n)` and plain `seed_prompt(p, n)` work.
    // Prompts longer than the window only process the last window() tokens (identical proposals to appending all n
    // tokens one by one). nullptr / n == 0 => empty sequence.
    void seed_prompt(const int32_t* tokens, uint32_t n) noexcept;
    // Append n committed tokens (nullptr / n == 0 => no-op). 0 allocations.
    void append_tokens(const int32_t* tokens, uint32_t n) noexcept;

    // Live-env proposal: 0 when STATOR_NO_V22_PROMPT_LOOKUP is set, else propose_with(max_k,
    // prompt_lookup_min_gram_v22(), ...). Returns k and writes *out_len = k (when non-null): 0 => no match
    // (caller runs the GPU MTP draft), else out_tokens[0 .. k - 1] with 1 <= k <= min(max_k, kMaxMtpK).
    // out_tokens must hold min(max_k, kMaxMtpK) tokens. *out_matched_gram (when non-null) = matched n-gram length / 0.
    uint32_t propose(uint32_t max_k, int32_t* out_tokens, uint32_t* out_len = nullptr,
                     uint32_t* out_matched_gram = nullptr) const noexcept;
    // Env-free core (min_gram is clamped to [kLookupMinGramLo, kLookupMaxGram]). const: never mutates state.
    uint32_t propose_with(uint32_t max_k, uint32_t min_gram, int32_t* out_tokens, uint32_t* out_len = nullptr,
                          uint32_t* out_matched_gram = nullptr) const noexcept;

    // Bucket of the g-gram tokens[0 .. g - 1] (g in [kLookupMinGramLo, kLookupMaxGram]) for a table with
    // `bucket_mask` + 1 buckets. Deterministic across platforms (exposed for the property-test oracle).
    static uint32_t gram_bucket(const int32_t* tokens, uint32_t g, uint32_t bucket_mask) noexcept;

    uint32_t capacity() const noexcept { return capacity_; }
    uint32_t buckets() const noexcept { return buckets_; }
    uint32_t bucket_mask() const noexcept { return buckets_ - 1u; }
    uint32_t window() const noexcept { return window_; }
    // Logical length of the current sequence (number of tokens seeded + appended since the last reset).
    uint64_t total_tokens() const noexcept { return static_cast<uint64_t>(int64_t(total_) + seq_delta_); }
    // Oldest sequence position whose token is still inside the live window.
    uint64_t window_start() const noexcept { return static_cast<uint64_t>(int64_t(live_lo()) + seq_delta_); }
    // Bytes held by the heap buffers (capacity-based).
    size_t memory_bytes() const noexcept;
    PromptLookupBufferSnapshot buffer_snapshot() const noexcept;

    // Test hook: reset() and then place the (empty) sequence's first token at internal logical position `origin`
    // (exercises the uint32 rebase path without appending ~4e9 tokens). Proposals are origin-invariant.
    void reset_at_origin_for_test(uint32_t origin, uint32_t max_len = 0u) noexcept;

private:
    static constexpr uint32_t kTables = kLookupMaxGram - kLookupMinGramLo + 1u; // g = 2, 3, 4

    uint32_t live_lo() const noexcept {
        const uint32_t ws = total_ > window_ ? total_ - window_ : 0u;
        return ws > seq_start_ ? ws : seq_start_;
    }
    void push_one(int32_t tok) noexcept;
    void rebase() noexcept;

    std::vector<int32_t>  history_;
    std::vector<uint32_t> head_[kTables];
    std::vector<uint32_t> prev_[kTables];
    uint32_t capacity_   = 0;
    uint32_t cap_mask_   = 0;
    uint32_t buckets_    = 0;
    uint32_t window_     = 0;
    uint32_t total_      = 0; // internal logical position of the next token
    uint32_t seq_start_  = 0; // first internal logical position whose token is known (skip-ahead / origin)
    int64_t  seq_delta_  = 0; // sequence position - internal logical position (origin + rebase shifts)
};

// ---------------------------------------------------------------------------------------------------------------
// v0.22 MtpLookupSyncTracker: trunk <-> mtp.layers.0 synchronization when prompt-lookup steps skip the MTP chain.
//
// Semantics pinned to qwen4_graph.cpp (encode_mtp_prefill / spec_step / commit_verify):
//   * MTP row at MTP position p (p >= 1) consumes (xprev = X_39[p - 1] = trunk pre-mixer stream of trunk row p - 1,
//     token = tok[p], mtp_pos = p) and writes the MTP KV / qsa_tail / qsa_keys plane at p (prefill fills 1 .. P - 1).
//   * At the start of a spec step at P_c (= kv->seq_len, anchor = tok[P_c]): MTP is valid through P_c - 1 and
//     st->spec_xprev == X_39[P_c - 1]. commit_verify(..., n_commit, P_c, dtok) commits trunk rows P_c .. P_c+n_commit-1
//     with dtok[r] == tok[P_c + r] and then sets spec_xprev = sc.X[n_commit - 1] = X_39[P_c + n_commit - 1].
//   * A LOOKUP step skips mtp.layers.0 for MTP positions P_c .. P_c + n_commit - 1. Replaying them later needs
//       p = P_c        : token dtok[0] (anchor), xprev = st->spec_xprev   (X_39[P_c - 1], BEFORE commit_verify!)
//       p = P_c + r    : token dtok[r],          xprev = sc.X[r - 1]       (X_39[P_c + r - 1]), r = 1 .. n_commit - 1
//     so the caller must save those n_commit xprev rows (16 KiB each on Qwen4-35B) into a device ring at
//     xprev_slot(p) = p % capacity() BEFORE commit_verify overwrites spec_xprev / the next pass reuses sc.X.
//     (Catch-up uses trunk X_39 like encode_mtp_prefill; the online draft chain's j >= 1 rows use mtp_yprime.)
//   * Before the next MTP draft step: consume_mtp_catchup() spans and replay mtp.layers.0 over them (prefill-style,
//     positions [start_pos, end_pos)), then record_mtp_synced_step() for MTP steps.
//
// State: mtp_synced_pos (MTP valid through mtp_synced_pos - 1), trunk_pos (trunk committed length), pending =
// [mtp_synced_pos, trunk_pos) (<= capacity entries, token ring indexed by p % capacity). Any contract violation (gap,
// duplicate, capacity overflow, MTP step while catch-up is pending) latches overflowed(): MTP must stay off for the
// request (can_use_mtp() == false) until reset(). All operations after construction / init allocate 0 bytes.
// ---------------------------------------------------------------------------------------------------------------
inline constexpr uint32_t kDefaultMtpCatchupCap = 256u;   // pending MTP rows (x 16 KiB device xprev ring = 4 MiB)
inline constexpr uint32_t kMaxMtpCatchupCap     = 65536u;

// One contiguous chunk of MTP rows to replay. tokens / xprev_slots point into the tracker's scratch and stay valid
// until the next peek / consume call on the same tracker.
struct MtpCatchupSpan {
    uint32_t        start_pos   = 0;       // first MTP position to replay (== mtp_synced_pos before consume)
    uint32_t        count       = 0;       // rows (0 => nothing to replay)
    uint32_t        end_pos     = 0;       // start_pos + count (exclusive)
    const int32_t*  tokens      = nullptr; // tokens[i] = tok[start_pos + i]
    const uint32_t* xprev_slots = nullptr; // xprev_slots[i] = device ring slot holding X_39[start_pos + i - 1]
};

class MtpLookupSyncTracker {
public:
    MtpLookupSyncTracker();
    explicit MtpLookupSyncTracker(uint32_t capacity);
    // Allocates (capacity clamped to [1, kMaxMtpCatchupCap]; 0 => kDefaultMtpCatchupCap), then reset(0).
    void init(uint32_t capacity = kDefaultMtpCatchupCap);

    // mtp_synced_pos = trunk_pos = initial_synced_pos (e.g. prompt_len after encode_mtp_prefill), no pending rows,
    // overflowed cleared.
    void reset(uint32_t initial_synced_pos = 0u) noexcept;

    // One trunk row committed WITHOUT mtp.layers.0 at MTP position mtp_pos (must equal trunk_pos()) with input token
    // token_id. Returns true and *out_xprev_slot = xprev_slot(mtp_pos) on success; false (latching overflowed, still
    // advancing trunk_pos to mtp_pos + 1 when mtp_pos >= trunk_pos) on a gap / duplicate / full ring / overflowed.
    bool record_committed_token(uint32_t mtp_pos, int32_t token_id, uint32_t* out_xprev_slot = nullptr) noexcept;
    // Batch form for one lookup step: positions pos0 .. pos0 + n_commit - 1 with token_ids[0 .. n_commit - 1] (the
    // commit_verify dtok[] array). All-or-nothing: on failure nothing is recorded, overflowed is latched and trunk_pos
    // advances to max(trunk_pos, pos0 + n_commit). n_commit == 0 => true (no-op unless already overflowed).
    bool record_committed_tokens(uint32_t pos0, const int32_t* token_ids, uint32_t n_commit,
                                 uint32_t* out_first_slot = nullptr) noexcept;
    // A normal MTP step (mtp.layers.0 ran for pos0 .. pos0 + n_commit - 1). Requires !overflowed, no pending rows and
    // pos0 == mtp_synced_pos(); else latches overflowed and returns false.
    bool record_mtp_synced_step(uint32_t pos0, uint32_t n_commit) noexcept;
    // Drop pending rows at positions >= committed_end_pos. Valid iff !overflowed and
    // mtp_synced_pos() <= committed_end_pos <= trunk_pos(); otherwise returns false and changes nothing.
    bool truncate_pending_to(uint32_t committed_end_pos) noexcept;

    // Linearize the oldest min(max_rows, pending) rows into *out (count 0 when overflowed / nothing pending).
    // consume also advances mtp_synced_pos by out->count (the caller replays them).
    uint32_t peek_mtp_catchup(uint32_t max_rows, MtpCatchupSpan* out) const noexcept;
    uint32_t consume_mtp_catchup(uint32_t max_rows, MtpCatchupSpan* out) noexcept;
    uint32_t consume_all_mtp_catchup(MtpCatchupSpan* out) noexcept { return consume_mtp_catchup(0xFFFFFFFFu, out); }

    uint32_t xprev_slot(uint32_t mtp_pos) const noexcept { return capacity_ == 0u ? 0u : mtp_pos % capacity_; }
    bool     needs_catchup() const noexcept { return !overflowed_ && trunk_pos_ > mtp_synced_pos_; }
    bool     can_use_mtp() const noexcept { return !overflowed_; }
    uint32_t pending_count() const noexcept { return overflowed_ ? 0u : trunk_pos_ - mtp_synced_pos_; }
    uint32_t remaining_capacity() const noexcept { return overflowed_ ? 0u : capacity_ - pending_count(); }
    uint32_t mtp_synced_pos() const noexcept { return mtp_synced_pos_; }
    uint32_t trunk_pos() const noexcept { return trunk_pos_; }
    bool     overflowed() const noexcept { return overflowed_; }
    uint32_t capacity() const noexcept { return capacity_; }
    size_t   memory_bytes() const noexcept;
    // Heap-buffer identity (data pointers), for 0-allocation checks.
    const void* buffer_id(uint32_t i) const noexcept;

private:
    uint32_t fill_span(uint32_t max_rows, MtpCatchupSpan* out) const noexcept;
    void     latch(uint32_t new_trunk_end) noexcept;

    std::vector<int32_t>          ring_;          // tok[p] at p % capacity_
    mutable std::vector<int32_t>  linear_tokens_; // span scratch
    mutable std::vector<uint32_t> linear_slots_;  // span scratch
    uint32_t capacity_       = 0;
    uint32_t mtp_synced_pos_ = 0;
    uint32_t trunk_pos_      = 0;
    bool     overflowed_     = false;
};

// ---------------------------------------------------------------------------------------------------------------
// Wave 12 MTP recovery after batched decode (rollback STATOR_NO_Q4_W12_MTP_RECOVER=1, latched at engine creation).
//
// With >= 2 batchable requests the worker demotes them from MTP (Active::mtp_eligible = false) because batched R = 1
// decode beats serial speculation. Batched steps never run mtp.layers.0, so the demotion used to be permanent. Now each
// non-speculative step also records its row (token + X_39 xprev) in the slot's MtpLookupSyncTracker, replaying the ring
// through mtp.layers.0 whenever it fills, so the MTP plane is always at most one catch-up away from the trunk and the
// request may speculate again once it is alone; spec_step flushes the pending rows before it drafts. Tokens are always
// picked by the trunk, so this affects acceptance only.
// ---------------------------------------------------------------------------------------------------------------
inline constexpr const char* kMtpRecoverDisableEnv = "STATOR_NO_Q4_W12_MTP_RECOVER";

// May a demoted request return to MTP? `active_decoding` counts live decoding requests, including this one. Requires a
// tracker that is healthy and covers exactly the committed trunk (kv->seq_len): anything else would draft from stale
// state.
inline bool mtp_recover_ready(const MtpLookupSyncTracker& sync, uint32_t active_decoding,
                              uint32_t trunk_seq_len) noexcept {
    return active_decoding == 1u && sync.can_use_mtp() && sync.trunk_pos() == trunk_seq_len;
}

// ---------------------------------------------------------------------------------------------------------------
// Round 1 MorphSpec confidence-gated MTP bypass policy (rollback STATOR_NO_Q4_R1_MORPH_SPEC=1, latched at init).
//
// Calibrated GB10 Qwen4-35B-A3B-NVFP4 verify latency curve: ms(R) = 11.2 + 2.15 * R.
// Weak MorphSpec chains (low expected accepted tokens) never replace strong neural MTP drafting; MorphSpec
// bypasses MTP only when its zero-draft-cost tok/ms beats MTP's expected tok/ms by at least `1 + margin`.
// ---------------------------------------------------------------------------------------------------------------
inline constexpr const char* kMorphSpecDisableEnv = "STATOR_NO_Q4_R1_MORPH_SPEC";
inline constexpr double      kQ4VerifyBaseMs      = 11.2;
inline constexpr double      kQ4VerifyPerRowMs    = 2.15;
inline constexpr double      kQ4MtpDraftPerStepMs = 0.40;
inline constexpr double      kQ4MorphBypassMargin = 0.05;

constexpr double qwen4_verify_latency_ms(uint32_t rows) noexcept {
    return kQ4VerifyBaseMs + kQ4VerifyPerRowMs * static_cast<double>(rows);
}

// Expected accepted draft tokens of an MTP chain of length `k_neural` with per-position acceptance probability `p`:
// E[acc] = sum_{j=1..k} p^j. Clamps `p` to [0, 1] and handles NaN cleanly.
inline double qwen4_mtp_expected_accepted(double p_per_pos, uint32_t k_neural) noexcept {
    if (k_neural == 0u || !(p_per_pos > 0.0)) return 0.0;
    const double p = p_per_pos >= 1.0 ? 1.0 : p_per_pos;
    double sum = 0.0;
    double pw  = p;
    for (uint32_t j = 0u; j < k_neural; ++j) {
        sum += pw;
        pw *= p;
    }
    return sum;
}

struct MorphBypassDecision {
    bool   bypass     = false;
    double morph_tps  = 0.0;
    double neural_tps = 0.0;
};

// Pure cost-aware gate comparing zero-draft-cost MorphSpec chain (length `k_morph`, calibrated `morph_expected_acc`)
// against neural MTP (length `k_neural`, `neural_expected_acc`, `neural_draft_ms`) under `ms(R) = 11.2 + 2.15 * R`.
inline MorphBypassDecision qwen4_evaluate_morph_bypass(uint32_t k_morph, double morph_expected_acc,
                                                       uint32_t k_neural, double neural_expected_acc,
                                                       double neural_draft_ms,
                                                       double margin = kQ4MorphBypassMargin) noexcept {
    MorphBypassDecision d{};
    if (k_morph == 0u || !(morph_expected_acc > 0.0)) return d;
    const double m_acc = morph_expected_acc > static_cast<double>(k_morph) ? static_cast<double>(k_morph)
                                                                           : morph_expected_acc;
    const double m_ms  = qwen4_verify_latency_ms(1u + k_morph);
    if (!(m_ms > 0.0)) return d;
    d.morph_tps = (1.0 + m_acc) / m_ms;

    const double n_acc   = (neural_expected_acc > 0.0) ? neural_expected_acc : 0.0;
    const double n_draft = (neural_draft_ms > 0.0) ? neural_draft_ms : 0.0;
    const double n_ms    = n_draft + qwen4_verify_latency_ms(1u + k_neural);
    if (!(n_ms > 0.0)) return d;
    d.neural_tps = (1.0 + n_acc) / n_ms;

    const double req_margin = (margin > 0.0) ? margin : 0.0;
    d.bypass = d.morph_tps >= (1.0 + req_margin) * d.neural_tps;
    return d;
}

// Round 3: BatchMtp R_total >= 8 routed MoE through grouped nvfp4_moe_mma is DEFAULT ON when !strict_rows_exact.
// Rollback: STATOR_NO_Q4_R1_BATCH_MTP_MOE_MMA=1 (or explicit opt-out STATOR_Q4_R1_BATCH_MTP_MOE_MMA=0).
inline constexpr const char* kBatchMtpMoeMmaEnv        = "STATOR_Q4_R1_BATCH_MTP_MOE_MMA";
inline constexpr const char* kBatchMtpMoeMmaDisableEnv = "STATOR_NO_Q4_R1_BATCH_MTP_MOE_MMA";

constexpr bool qwen4_resolve_batch_mtp_moe_mma(bool batch_mtp_on, bool strict_rows_exact,
                                               const char* opt_env, const char* disable_env) noexcept {
    if (!batch_mtp_on || strict_rows_exact) return false;
    if (disable_env != nullptr && disable_env[0] != '\0' && !(disable_env[0] == '0' && disable_env[1] == '\0')) {
        return false;
    }
    if (opt_env != nullptr && opt_env[0] == '0' && opt_env[1] == '\0') {
        return false;
    }
    return true;
}

// Round 3 FCFS prefill chunk budget (rollback STATOR_NO_Q4_R3_BUSY_TUNE=1 restores Round 2 behavior):
//   * R3 (busy_tune_on == true):
//       - decoding_count == 0: full R (no cold-start 512-row throttle even when live_pre_count >= 2).
//       - decoding_count > 0 : busy_target = (busy_chunk >= gran && busy_chunk <= R) ? busy_chunk : 1024u,
//                              floored to a multiple of gran and clamped to [gran, R].
//   * R2 rollback (busy_tune_on == false):
//       - decoding_count > 0 : busy_target = (busy_chunk >= gran && busy_chunk < R) ? busy_chunk : 256u.
//       - decoding_count == 0 && live_pre_count >= 2: 512u clamped to [gran, R].
//       - else: full R.
inline constexpr const char* kBusyTuneDisableEnv   = "STATOR_NO_Q4_R3_BUSY_TUNE";
inline constexpr uint32_t    kQ4R3DefaultBusyChunk = 1024u;
inline constexpr uint32_t    kQ4R2LegacyBusyChunk  = 256u;

constexpr uint32_t qwen4_prefill_chunk_budget(uint32_t R, uint32_t cfg_busy_chunk, uint32_t decoding_count,
                                              uint32_t live_pre_count, bool busy_tune_on,
                                              uint32_t gran = 64u) noexcept {
    if (R == 0u || gran == 0u) return R;
    const uint32_t lo = gran < R ? gran : R;
    if (decoding_count > 0u) {
        const uint32_t dflt    = busy_tune_on ? kQ4R3DefaultBusyChunk : kQ4R2LegacyBusyChunk;
        const bool     ok      = busy_tune_on ? (cfg_busy_chunk >= gran && cfg_busy_chunk <= R)
                                              : (cfg_busy_chunk >= gran && cfg_busy_chunk < R);
        const uint32_t target  = ok ? cfg_busy_chunk : dflt;
        const uint32_t snapped = (target / gran) * gran;
        return snapped < lo ? lo : (snapped > R ? R : snapped);
    }
    if (!busy_tune_on && live_pre_count >= 2u) {
        constexpr uint32_t kLegacyCold = 512u;
        return kLegacyCold < lo ? lo : (kLegacyCold > R ? R : kLegacyCold);
    }
    return R;
}

struct BatchMtpSlotPayoff {
    uint32_t k_draft            = 0;
    bool     from_morph         = false;
    double   morph_expected_acc = 0.0;
    double   neural_p_ema       = 0.0;
};

struct BatchMtpPayoffDecision {
    bool   use_batch_mtp   = false;
    double batch_mtp_tps   = 0.0;
    double batch_decode_tps = 0.0;
    double expected_tokens = 0.0;
};

// Pure cost-aware payoff gate deciding whether a c = 2..4 BatchMtp step beats plain R = 1 decode_batch
// (`batch_bucket` rows emitting `n_slots` tokens) under the calibrated GB10 verify curve + serial MTP draft cost.
// Prevents low-acceptance / high-entropy batches from regressing below decode_batch.
inline BatchMtpPayoffDecision qwen4_evaluate_batch_mtp_payoff(const BatchMtpSlotPayoff* slots, uint32_t n_slots,
                                                              uint32_t batch_bucket) noexcept {
    BatchMtpPayoffDecision d{};
    if (slots == nullptr || n_slots < 2u || batch_bucket < n_slots) return d;
    uint32_t total_rows   = 0u;
    uint32_t total_drafts = 0u;
    double   exp_tokens   = 0.0;
    double   draft_ms     = 0.0;
    for (uint32_t s = 0u; s < n_slots; ++s) {
        const uint32_t k = slots[s].k_draft;
        total_rows += 1u + k;
        total_drafts += k;
        double acc = 0.0;
        if (k > 0u) {
            if (slots[s].from_morph) {
                const double m = slots[s].morph_expected_acc;
                acc = (m > 0.0) ? (m > static_cast<double>(k) ? static_cast<double>(k) : m) : 0.0;
            } else {
                acc = qwen4_mtp_expected_accepted(slots[s].neural_p_ema, k);
                draft_ms += kQ4MtpDraftPerStepMs * static_cast<double>(k);
            }
        }
        exp_tokens += 1.0 + acc;
    }
    const double bd_ms = qwen4_verify_latency_ms(batch_bucket);
    const double bm_ms = qwen4_verify_latency_ms(total_rows) + draft_ms;
    if (!(bd_ms > 0.0) || !(bm_ms > 0.0)) return d;
    d.expected_tokens  = exp_tokens;
    d.batch_decode_tps = static_cast<double>(n_slots) / bd_ms;
    d.batch_mtp_tps    = exp_tokens / bm_ms;
    d.use_batch_mtp    = (total_drafts > 0u) && (d.batch_mtp_tps > d.batch_decode_tps);
    return d;
}

// ---------------------------------------------------------------------------------------------------------------
// Round 2 draft planning on armature's cost model (definitions in qwen4_mtp_opt.cpp).
//
// Probabilities: AdaptiveK3Tracker / AdaptiveConfKTracker::p_ema_q16() is ALREADY the per-position conditional
// acceptance P(d_j accepted | d_1..d_{j-1} accepted) that DraftSlotInput::neural_ema wants. It must NOT go through
// neural_step_prob_from_acceptance_rate (that converts accepted / proposed rates and would inflate it). A MorphSpec
// chain only reports E[accepted], so there the conversion is the exact inverse.
// ---------------------------------------------------------------------------------------------------------------
inline constexpr const char* kMorphGateV2DisableEnv        = "STATOR_NO_Q4_R2_MORPH_GATE";
inline constexpr const char* kBatchMtpV2DisableEnv         = "STATOR_NO_Q4_R2_BATCH_MTP_V2";
inline constexpr const char* kZeroAllocPlannerDisableEnv   = "STATOR_NO_Q4_R3_ZERO_ALLOC_PLANNER";
inline constexpr uint32_t    kBatchMtpV2MaxSlots     = 4u;
inline constexpr uint32_t    kBatchMtpV2MaxK         = 3u; // neural depth per slot
inline constexpr uint32_t    kBatchMtpProbeInterval  = 16u;
inline constexpr uint32_t    kBatchMtpProbeFollowUp  = 4u; // after a probe that accepted at least half its drafts

// c = 1: depth (<= k_morph) of the MorphSpec chain to run instead of neural MTP, or 0 to keep neural.
uint32_t qwen4_morph_bypass_depth(uint32_t k_morph, double morph_expected_acc, uint32_t k_neural,
                                  double neural_p) noexcept;

// Skips the MorphSpec query for kSkipSteps steps after kDeclines consecutive declines.
class MorphQueryCooldown {
public:
    static constexpr uint32_t kDeclines  = 2u;
    static constexpr uint32_t kSkipSteps = 4u;

    void reset() noexcept { declines_ = skip_ = 0u; }
    // Call once per step; false => skip the query (consumes one cooldown step).
    bool should_query() noexcept {
        if (skip_ == 0u) return true;
        --skip_;
        return false;
    }
    void observe(bool used) noexcept {
        if (used) {
            declines_ = 0u;
        } else if (++declines_ >= kDeclines) {
            declines_ = 0u;
            skip_     = kSkipSteps;
        }
    }

private:
    uint32_t declines_ = 0u;
    uint32_t skip_     = 0u;
};

// Bounded payoff decline: a declining planner is overridden by a shallow probe at least every kBatchMtpProbeInterval
// steps, so the acceptance EMAs keep receiving observations and batched MTP can always come back.
class BatchMtpProbeGate {
public:
    void reset() noexcept { *this = BatchMtpProbeGate{}; }
    // One planner decision. Returns true when this step must run as a probe although the planner declined.
    bool decide(bool planner_accepts) noexcept {
        if (planner_accepts) {
            declines_ = 0u;
            interval_ = kBatchMtpProbeInterval;
            return false;
        }
        if (++declines_ < interval_) return false;
        declines_ = 0u;
        return true;
    }
    void observe_probe(uint32_t accepted, uint32_t proposed) noexcept {
        interval_ = (proposed > 0u && 2u * accepted >= proposed) ? kBatchMtpProbeFollowUp : kBatchMtpProbeInterval;
    }

private:
    uint32_t declines_ = 0u;
    uint32_t interval_ = kBatchMtpProbeInterval;
};

struct BatchMtpSlotInput {
    uint32_t               cap                = 0;   // most drafts this slot may run (token budget / context room)
    double                 neural_p           = 0.0; // per-position conditional acceptance
    uint32_t               morph_k            = 0;   // MorphSpec chain length, 0 = none
    double                 morph_expected_acc = 0.0;
    std::span<const float> morph_probs        = {};  // optional per-step probs from propose_chain_with_probs
};

struct BatchMtpDepthPlan {
    bool     use = false; // false => plain decode_batch is at least as fast
    uint32_t k[kBatchMtpV2MaxSlots]{};
    bool     from_morph[kBatchMtpV2MaxSlots]{};
};

// Round 3 zero-alloc persistent planner state (armature @ 490ee97): call init() once at engine create; steady-state
// calls to qwen4_plan_batch_mtp_depths_into and qwen4_morph_bypass_depth_v3 perform zero heap allocations.
armature::cache::VerifyLatencyCurve qwen4_default_verify_curve() noexcept;
armature::cache::DraftLatencyEma    qwen4_default_draft_ema(bool batched) noexcept;

struct BatchMtpPlannerState {
    armature::cache::VerifyLatencyCurve verify_curve{};
    armature::cache::DraftLatencyEma    solo_draft_ema{};
    armature::cache::DraftLatencyEma    batch_draft_ema{};
    armature::cache::DraftPlannerScratch scratch{};
    armature::cache::BatchedDraftPlan    plan{};

    void init() {
        verify_curve    = qwen4_default_verify_curve();
        solo_draft_ema  = qwen4_default_draft_ema(/*batched=*/false);
        batch_draft_ema = qwen4_default_draft_ema(/*batched=*/true);
        scratch.reserve(kBatchMtpV2MaxSlots, 16u);
        plan.slots.reserve(kBatchMtpV2MaxSlots);
    }
};

// Round 3 c = 1 MorphSpec bypass depth using exact per-step probabilities from propose_chain_with_probs and live
// VerifyLatencyCurve + DraftLatencyEma (zero heap allocations).
uint32_t qwen4_morph_bypass_depth_v3(std::span<const float> morph_probs, uint32_t k_neural, double neural_p,
                                     const armature::cache::VerifyLatencyCurve& curve,
                                     const armature::cache::DraftLatencyEma& draft_ema) noexcept;

// Round 3 zero-alloc batched depth planner using persistent DraftPlannerScratch + BatchedDraftPlan + online EMAs.
BatchMtpDepthPlan qwen4_plan_batch_mtp_depths_into(const BatchMtpSlotInput* slots, uint32_t n_slots,
                                                   uint32_t batch_bucket, BatchMtpPlannerState* state) noexcept;

// Per-slot draft source and depth for n = 2..4 slots (armature::cache::plan_batched_draft_depths on the GB10 verify
// curve). For n >= 3 the neural depths are then snapped to one of two palettes, {0, 2} or {1, 3}, whichever scores
// higher: at most 15 + 16 = 31 row patterns per slot set, so the cap-32 graph cache holds all of them.
BatchMtpDepthPlan qwen4_plan_batch_mtp_depths(const BatchMtpSlotInput* slots, uint32_t n_slots,
                                              uint32_t batch_bucket) noexcept;
// Probe plan: one neural draft per slot (n >= 3 with a slot out of budget: two for the others, see the palettes).
BatchMtpDepthPlan qwen4_probe_batch_mtp_depths(const BatchMtpSlotInput* slots, uint32_t n_slots) noexcept;

} // namespace stator::qwen4
