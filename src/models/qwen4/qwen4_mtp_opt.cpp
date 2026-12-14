// src/models/qwen4/qwen4_mtp_opt.cpp — Qwen4 MTP speculative-step optimizer (host side; see qwen4_mtp_opt.hpp).
//
// Everything here is deterministic integer arithmetic plus thin dispatch glue: no floating point, no allocation in the
// per-step paths, no virtual calls (AGENTS.md §3.1). The device kernels live in kernels/qw4_mtp_exact.cu.

#include "qwen4_mtp_opt.hpp"

#include "stator/kernels.hpp"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <string>

namespace stator::qwen4 {

// ---------------------------------------------------------------------------------------------------------------
// AcceptanceTracker
// ---------------------------------------------------------------------------------------------------------------
void AcceptanceTracker::configure(uint32_t max_k) noexcept {
    max_k_ = max_k == 0u ? 0u : std::min(max_k, kMaxMtpK);
    reset();
}

void AcceptanceTracker::reset() noexcept {
    k_     = max_k_;
    ewma_  = kOne;
    steps_ = 0;
}

void AcceptanceTracker::observe(uint32_t accepted_drafts, uint32_t proposed) noexcept {
    if (max_k_ == 0u || proposed == 0u) {
        return;
    }
    const uint32_t acc  = std::min(accepted_drafts, proposed);
    const int32_t  rate = static_cast<int32_t>((static_cast<uint64_t>(acc) * static_cast<uint64_t>(kOne)) / proposed);
    // Truncating division toward zero: monotone in (ewma, rate), stays inside [0, kOne].
    ewma_ += (rate - ewma_) / (int32_t{1} << kAlphaShift);
    if (ewma_ < kLowQ16 && k_ > 1u) {
        --k_;
    } else if (ewma_ > kHighQ16 && k_ < max_k_) {
        ++k_;
    }
    ++steps_;
}

namespace {

// Same semantics as qw4_env_flag_set: set, non-empty and not exactly "0" => rollback.
bool v17_env_flag_set(const char* name) noexcept {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && !(v[0] == '0' && v[1] == '\0');
}

} // namespace

bool hc_up_mix_v2_enabled() noexcept { return !v17_env_flag_set("STATOR_NO_V17_HC_UP_V2"); }

// ---------------------------------------------------------------------------------------------------------------
// v0.18 AdaptiveK3Tracker (per request)
// ---------------------------------------------------------------------------------------------------------------
void AdaptiveK3Tracker::configure(uint32_t ceiling) noexcept {
    ceiling_ = ceiling == 0u ? 0u : std::min(ceiling, kMaxK3);
    reset();
}

void AdaptiveK3Tracker::reset() noexcept {
    k_        = std::min(kBaseK, ceiling_);
    p_        = kInitQ16;
    n_        = 0;
    switches_ = 0;
}

void AdaptiveK3Tracker::observe(uint32_t accepted_drafts, uint32_t drafted) noexcept {
    if (ceiling_ == 0u || drafted == 0u) {
        return;
    }
    const uint32_t acc = std::min(accepted_drafts, drafted);
    // Truncating division toward zero: p stays inside [0, kOne]; a hit never lowers it, a miss never raises it.
    for (uint32_t i = 0; i < acc; ++i) {
        p_ += (kOne - p_) / (int32_t{1} << kAlphaShift);
    }
    if (acc < drafted) {
        p_ += (0 - p_) / (int32_t{1} << kAlphaShift);
    }
    const uint32_t obs = acc + (acc < drafted ? 1u : 0u);
    n_                 = (n_ > 0x7FFFFFFFu - obs) ? 0x7FFFFFFFu : n_ + obs;

    uint32_t nk = k_;
    if (k_ == 2u && ceiling_ >= 3u && n_ >= kMinObs && p_ >= kPromoteQ16) {
        nk = 3u;
    } else if (k_ == 3u && p_ <= kDemoteQ16) {
        nk = 2u;
    } else if (k_ == 2u && n_ >= kMinObs && p_ <= kLowDemoteQ16) {
        nk = 1u;
    } else if (k_ == 1u && ceiling_ >= 2u && p_ >= kLowPromoteQ16) {
        nk = 2u;
    }
    if (nk != k_) {
        k_ = nk;
        ++switches_;
    }
}

bool mtp_adapt_k3_v18_enabled() noexcept { return !v17_env_flag_set("STATOR_NO_V18_MTP_ADAPT_K3"); }
bool mtp_chain_graph_v18_enabled() noexcept { return !v17_env_flag_set("STATOR_NO_V18_MTP_CHAIN_GRAPH"); }

// ---------------------------------------------------------------------------------------------------------------
// v0.19 AdaptiveConfKTracker (per request) + margin sanitizer
// ---------------------------------------------------------------------------------------------------------------
bool mtp_conf_depth_v19_enabled() noexcept { return !v17_env_flag_set("STATOR_NO_V19_MTP_CONF_DEPTH"); }
bool mtp_draft_fast_v19_enabled() noexcept { return !v17_env_flag_set("STATOR_NO_V19_MTP_DRAFT_FAST"); }
bool mtp_k7_v20_enabled() noexcept { return !v17_env_flag_set("STATOR_NO_V20_MTP_K7"); }
bool mtp_draft_v2_v20_enabled() noexcept { return !v17_env_flag_set("STATOR_NO_V20_MTP_DRAFT_V2"); }
bool mtp_conf_trunc_v21_enabled() noexcept { return !v17_env_flag_set("STATOR_NO_V21_MTP_CONF_TRUNC"); }
bool mtp_ev_depth_v21_enabled() noexcept { return !v17_env_flag_set("STATOR_NO_V21_MTP_EV_DEPTH"); }

uint32_t select_verify_k_conf_trunc(uint32_t k_draft, const float* margins) noexcept {
    if (k_draft <= 1u || margins == nullptr) {
        return k_draft;
    }
    const uint32_t n = std::min(k_draft, kMaxSpecDraft);
    for (uint32_t j = 1u; j < n; ++j) {
        if (mtp_margin_milli(margins[j]) < kTruncMilli[j]) {
            return j;
        }
    }
    return k_draft;
}

namespace {
std::atomic<uint64_t> g_trunc_steps{0};
std::atomic<uint64_t> g_trunc_to_1{0};
std::atomic<uint64_t> g_trunc_full_accept{0};
} // namespace

void reset_mtp_conf_trunc_stats_for_test() noexcept {
    g_trunc_steps.store(0u, std::memory_order_relaxed);
    g_trunc_to_1.store(0u, std::memory_order_relaxed);
    g_trunc_full_accept.store(0u, std::memory_order_relaxed);
}

void record_mtp_conf_trunc_for_test(uint32_t k_verify, uint32_t k_draft, uint32_t accepted) noexcept {
    if (k_verify < k_draft) {
        g_trunc_steps.fetch_add(1u, std::memory_order_relaxed);
        if (k_verify == 1u) {
            g_trunc_to_1.fetch_add(1u, std::memory_order_relaxed);
        }
        if (accepted == k_verify) {
            g_trunc_full_accept.fetch_add(1u, std::memory_order_relaxed);
        }
    }
}

MtpConfTruncTestStats mtp_conf_trunc_stats_for_test() noexcept {
    MtpConfTruncTestStats s;
    s.trunc_steps       = g_trunc_steps.load(std::memory_order_relaxed);
    s.trunc_to_1        = g_trunc_to_1.load(std::memory_order_relaxed);
    s.trunc_full_accept = g_trunc_full_accept.load(std::memory_order_relaxed);
    return s;
}

uint32_t mtp_margin_milli(float margin) noexcept {
    // `!(margin > 0)` also catches NaN. The cap comparison precedes the multiply, so +inf / huge values never reach
    // the float -> integer conversion (no UB) and every converted value is in (0, kMarginCapMilli).
    if (!(margin > 0.0f)) {
        return 0u;
    }
    constexpr float kCap = static_cast<float>(kMarginCapMilli) / 1000.0f;
    if (margin >= kCap) {
        return kMarginCapMilli;
    }
    const uint32_t v = static_cast<uint32_t>(margin * 1000.0f);
    return v < kMarginCapMilli ? v : kMarginCapMilli;
}

uint32_t mtp_step_margin_milli(const float* margins, uint32_t k) noexcept {
    if (margins == nullptr || k == 0u) {
        return 0u;
    }
    uint32_t mn = kMarginCapMilli;
    for (uint32_t j = 0; j < k; ++j) {
        mn = std::min(mn, mtp_margin_milli(margins[j]));
    }
    return mn;
}

void AdaptiveConfKTracker::configure(uint32_t ceiling) noexcept {
    ceiling_ = ceiling == 0u ? 0u : std::min(ceiling, kMaxAdaptiveKV20);
    reset();
}

void AdaptiveConfKTracker::reset() noexcept {
    k_        = std::min(kBaseK, ceiling_);
    p_        = kInitQ16;
    m_        = 0;
    n_        = 0;
    m_obs_    = 0;
    streak_   = 0;
    deep_     = 0;
    hold_     = 0;
    switches_ = 0;
}

void AdaptiveConfKTracker::observe(uint32_t accepted_drafts, uint32_t drafted, uint32_t margin_milli,
                                   bool margin_valid) noexcept {
    if (ceiling_ == 0u || drafted == 0u) {
        return;
    }
    const uint32_t acc = std::min(accepted_drafts, drafted);
    // p: same per-position hit / first-miss estimator as AdaptiveK3Tracker (truncating division keeps p in
    // [0, kOne]; a hit never lowers it, a miss never raises it; x -> x - trunc(x / 16) is monotone).
    for (uint32_t i = 0; i < acc; ++i) {
        p_ += (kOne - p_) / (int32_t{1} << kAlphaShift);
    }
    if (acc < drafted) {
        p_ += (0 - p_) / (int32_t{1} << kAlphaShift);
    }
    // n counts observed STEPS (independent of `accepted`, unlike the K3 per-position count): this keeps the min-obs
    // gates out of the one-step monotonicity argument (fewer accepted drafts never yields a larger K).
    n_ = (n_ == 0xFFFFFFFFu) ? n_ : n_ + 1u;

    const bool     ev_v21 = mtp_ev_depth_v21_enabled();
    // m: integer EWMA over valid steps (both operands in [0, kMarginCapMilli] => no overflow, stays in range).
    // Under v0.21 EV depth, initialize m_ directly from the first valid margin so 1/4 EWMA does not lag near 0.
    const uint32_t mm = std::min(margin_milli, kMarginCapMilli);
    if (margin_valid) {
        if (ev_v21 && m_obs_ == 0u) {
            m_ = mm;
        } else {
            const int32_t cur = static_cast<int32_t>(m_);
            m_ = static_cast<uint32_t>(cur + (static_cast<int32_t>(mm) - cur) / (int32_t{1} << kMarginShift));
        }
        m_obs_ = (m_obs_ == 0xFFFFFFFFu) ? m_obs_ : m_obs_ + 1u;
    }
    // streak: consecutive valid, fully accepted, strongly confident steps at the current depth.
    const bool strong_full = margin_valid && acc == drafted && drafted == k_ && mm >= kStrongMilli;
    streak_                = strong_full ? (streak_ == 0xFFFFFFFFu ? streak_ : streak_ + 1u) : 0u;
    const uint32_t deep_milli  = ev_v21 ? kEvDeepMilli : kDeepMilli;
    const bool     deep_full   = strong_full && mm >= deep_milli;
    deep_                      = deep_full ? (deep_ == 0xFFFFFFFFu ? deep_ : deep_ + 1u) : 0u;
    if (hold_ > 0u) {
        --hold_;
    }

    const int32_t* prom_q16   = ev_v21 ? kEvPromoteQ16 : kPromoteQ16;
    const int32_t* dem_q16    = ev_v21 ? kEvDemoteQ16 : kDemoteQ16;
    const int32_t  low_dem    = ev_v21 ? kEvLowDemoteQ16 : kLowDemoteQ16;
    const int32_t  low_prom   = ev_v21 ? kEvLowPromoteQ16 : kLowPromoteQ16;
    const uint32_t deep_weak  = ev_v21 ? kEvDeepWeakMilli : kDeepWeakMilli;
    const uint32_t deep_req   = ev_v21 ? kEvDeepPromoteStreak : kDeepPromoteStreak;

    uint32_t nk = k_;
    // ---- demotions (one level) ----
    if (k_ >= kDeepMinK &&
        (acc < drafted || !margin_valid || mm < deep_weak || p_ <= dem_q16[k_])) {
        // K = 6, 7: leave at once on any rejection or missing / low confidence (deep verify rows are costly).
        nk = k_ - 1u;
    } else if (k_ >= 4u && (p_ <= dem_q16[k_] || acc + 2u <= drafted || (m_obs_ > 0u && m_ < kWeakMilli))) {
        nk = k_ - 1u;
    } else if (k_ == 3u && p_ <= dem_q16[3]) {
        nk = 2u;
    } else if (k_ == 2u && n_ >= kMinObs && p_ <= low_dem) {
        nk = 1u;
    // ---- promotions (one level, never above the ceiling) ----
    } else if (k_ == 1u && ceiling_ >= 2u && p_ >= low_prom) {
        nk = 2u;
    } else if (k_ == 2u && ceiling_ >= 3u && hold_ == 0u && p_ >= prom_q16[2] &&
               (ev_v21 ? (acc == drafted && (n_ >= 2u || streak_ >= 1u)) : (n_ >= kMinObs || streak_ >= kPromoteStreak))) {
        nk = 3u;
    } else if (k_ >= 3u && k_ < kMaxAdaptiveK && k_ < ceiling_ && hold_ == 0u &&
               streak_ >= ((ev_v21 && k_ == 3u) ? 1u : kPromoteStreak) && p_ >= prom_q16[k_] && m_ >= kStrongMilli) {
        // 3 -> 4 -> 5 (k_ < kMaxAdaptiveK == v0.19's k_ < ceiling_ whenever the ceiling is <= 5).
        nk = k_ + 1u;
    } else if (k_ >= kMaxAdaptiveK && k_ < ceiling_ && hold_ == 0u &&
               (deep_ >= deep_req || (ev_v21 && deep_full && mm >= kEvDeepSuperMilli)) &&
               p_ >= prom_q16[k_] && m_ >= deep_milli) {
        // 5 -> 6 -> 7: sustained, very confident full accepts only (ceiling > 5 => STATOR_NO_V20_MTP_K7 unset).
        nk = k_ + 1u;
    }
    if (nk != k_) {
        if (nk < k_) {
            hold_ = ev_v21 ? kEvHoldSteps : kHoldSteps;
        }
        k_      = nk;
        streak_ = 0;
        deep_   = 0;
        ++switches_;
    }
}

MtpKCycle parse_mtp_k_cycle(const char* value) noexcept {
    MtpKCycle c;
    if (value == nullptr || value[0] == '\0') {
        return c;
    }
    uint32_t n = 0;
    for (size_t i = 0; value[i] != '\0'; ++i) {
        const char ch = value[i];
        if (n >= kMtpKCycleMax || ch < '1' || ch > '9' || static_cast<uint32_t>(ch - '0') > kMaxMtpK) {
            return MtpKCycle{};
        }
        c.k[n++] = static_cast<uint8_t>(ch - '0');
    }
    c.len = n;
    return c;
}

// ---------------------------------------------------------------------------------------------------------------
// Environment parsing (pure) + reader
// ---------------------------------------------------------------------------------------------------------------
MtpEnvK parse_mtp_k_env(const char* value) noexcept {
    MtpEnvK r;
    if (value == nullptr || value[0] == '\0') {
        return r; // Unset
    }
    uint32_t n = 0;
    size_t   i = 0;
    for (; value[i] != '\0'; ++i) {
        if (value[i] < '0' || value[i] > '9' || i >= 4u) {
            r.kind = MtpEnvK::Kind::Invalid;
            return r;
        }
        n = n * 10u + static_cast<uint32_t>(value[i] - '0');
    }
    if (n == 0u) {
        r.kind = MtpEnvK::Kind::Disabled;
    } else if (n <= kMaxMtpK) {
        r.kind = MtpEnvK::Kind::Fixed;
        r.k    = n;
    } else {
        r.kind = MtpEnvK::Kind::Invalid;
    }
    return r;
}

bool parse_no_v02_mtp_env(const char* value) noexcept {
    return value != nullptr && value[0] == '1' && value[1] == '\0';
}

Qwen4MtpOptimizer::Config Qwen4MtpOptimizer::config_from_environment(uint32_t engine_k) noexcept {
    Config c;
    c.engine_k = std::min(engine_k, kMaxMtpK);
    c.v02      = !parse_no_v02_mtp_env(std::getenv("STATOR_NO_V02_MTP"));
    c.env      = parse_mtp_k_env(std::getenv("STATOR_QWEN4_MTP_K"));
    return c;
}

// ---------------------------------------------------------------------------------------------------------------
// Qwen4MtpOptimizer
// ---------------------------------------------------------------------------------------------------------------
void Qwen4MtpOptimizer::apply(const Config& cfg) noexcept {
    cfg_            = cfg;
    cfg_.engine_k   = std::min(cfg.engine_k, kMaxMtpK);
    adaptive_       = false;
    fixed_k_        = 0;
    max_k_          = 0;
    tracker_.configure(0);
    if (cfg_.engine_k == 0u) {
        return; // no MTP head in this engine
    }
    if (!cfg_.v02) {
        fixed_k_ = cfg_.engine_k; // v0.1.0: fixed configured depth, env ignored
        max_k_   = cfg_.engine_k;
        return;
    }
    switch (cfg_.env.kind) {
        case MtpEnvK::Kind::Disabled:
            return;
        case MtpEnvK::Kind::Fixed:
            fixed_k_ = std::min(cfg_.env.k, kMaxMtpK);
            max_k_   = fixed_k_;
            return;
        case MtpEnvK::Kind::Unset:
        case MtpEnvK::Kind::Invalid:
            break;
    }
    adaptive_ = true;
    max_k_    = std::min(kDefaultMtpK, cfg_.engine_k); // v0.9: ceiling min(2, engine_k)
    tracker_.configure(max_k_);
}

uint32_t Qwen4MtpOptimizer::select_k(uint32_t cap) const noexcept {
    if (max_k_ == 0u || cap == 0u) {
        return 0u;
    }
    const uint32_t base = adaptive_ ? tracker_.current_k() : fixed_k_;
    return std::min({base, cap, kMaxMtpK});
}

uint32_t Qwen4MtpOptimizer::select_k_k3(uint32_t cap, const AdaptiveK3Tracker& k3) const noexcept {
    if (!adaptive_ || k3.ceiling() == 0u || k3.current_k() == 0u) {
        return select_k(cap);
    }
    if (max_k_ == 0u || cap == 0u) {
        return 0u;
    }
    return std::min({k3.current_k(), k3_ceiling(), cap, kMaxMtpK});
}

uint32_t Qwen4MtpOptimizer::select_k_conf(uint32_t cap, const AdaptiveConfKTracker& t) const noexcept {
    if (!adaptive_ || t.ceiling() == 0u || t.current_k() == 0u) {
        return select_k(cap);
    }
    if (max_k_ == 0u || cap == 0u) {
        return 0u;
    }
    return std::min({t.current_k(), conf_ceiling(), cap, kMaxMtpK});
}

void Qwen4MtpOptimizer::observe(uint32_t accepted_drafts, uint32_t ran_k) noexcept {
    if (adaptive_) {
        tracker_.observe(accepted_drafts, ran_k);
    }
}

Status Qwen4MtpOptimizer::decode_verdict(const int32_t* host_verdict, uint32_t k, MtpVerdict* out) {
    if (host_verdict == nullptr || out == nullptr || k > kMaxMtpK) {
        return Status::Err(ErrorCode::InvalidArgument, "qwen4 mtp: decode_verdict bad arguments");
    }
    const int32_t m = host_verdict[0];
    if (m < 0 || static_cast<uint32_t>(m) > k) {
        return Status::Err(ErrorCode::CudaError, "qwen4 mtp: verdict accepted count out of range");
    }
    const uint32_t mu = static_cast<uint32_t>(m);
    for (uint32_t i = mu + 2u; i <= k + 1u; ++i) {
        if (host_verdict[i] != kMtpVerdictPad) {
            return Status::Err(ErrorCode::CudaError, "qwen4 mtp: verdict padding corrupt");
        }
    }
    MtpVerdict v;
    v.accepted_drafts = mu;
    v.committed_rows  = committed_rows_of(mu);
    v.emitted_count   = v.committed_rows;
    for (uint32_t t = 0; t <= mu; ++t) {
        v.tokens[t] = host_verdict[1u + t];
    }
    *out = v;
    return Status::Ok();
}

Status Qwen4MtpOptimizer::enqueue_greedy_verdict(CudaStream& stream, const BufferView& logits_f32,
                                                 uint32_t vocab_real, uint32_t vocab_stride,
                                                 const BufferView& trunk_scratch, const BufferView& draft_tok,
                                                 const BufferView& verdict, uint32_t k) const {
    if (k > kMaxMtpK) {
        return Status::Err(ErrorCode::InvalidArgument, "qwen4 mtp: K exceeds kMaxMtpK");
    }
    SamplerDispatchParams p{};
    p.logits_f32     = logits_f32;
    p.out_tokens_i32 = trunk_scratch;
    p.rows           = k + 1u;
    p.vocab_real     = vocab_real;
    p.vocab_stride   = vocab_stride;
    p.temperature    = 0.0f;
    Status st = st_dispatch_sample_greedy(stream, p);
    if (!st.ok()) {
        return st;
    }
    return dispatch_mtp_verdict_greedy(stream, trunk_scratch, draft_tok, verdict, k);
}

Status Qwen4MtpOptimizer::run_greedy_verdict(CudaStream& stream, const BufferView& logits_f32, uint32_t vocab_real,
                                             uint32_t vocab_stride, const BufferView& trunk_scratch,
                                             const BufferView& draft_tok, const BufferView& verdict, uint32_t k,
                                             MtpVerdict* out) const {
    if (verdict.host_ptr == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "qwen4 mtp: verdict must be a pinned-mapped view");
    }
    Status st = enqueue_greedy_verdict(stream, logits_f32, vocab_real, vocab_stride, trunk_scratch, draft_tok,
                                       verdict, k);
    if (!st.ok()) {
        return st;
    }
    st = stream.synchronize(); // the ONE sync of the step
    if (!st.ok()) {
        return st;
    }
    return decode_verdict(static_cast<const int32_t*>(verdict.host_ptr), k, out);
}

} // namespace stator::qwen4
