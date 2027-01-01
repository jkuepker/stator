// src/models/qwen4/qwen4_mtp_opt.cpp — Qwen4 MTP speculative-step optimizer (host side; see qwen4_mtp_opt.hpp).
//
// Everything here is deterministic integer arithmetic plus thin dispatch glue: no floating point, no allocation in the
// per-step paths, no virtual calls (AGENTS.md §3.1). The device kernels live in kernels/qw4_mtp_exact.cu.

#include "qwen4_mtp_opt.hpp"

#include "stator/kernels.hpp"

#include "armature/spec_sampling.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdlib>
#include <span>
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
    } else if (k_ >= kMaxAdaptiveK && k_ < ceiling_ && hold_ == 0u && deep_ >= deep_req &&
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
        return Status::Err(ErrorCode::BackendError, "qwen4 mtp: verdict accepted count out of range");
    }
    const uint32_t mu = static_cast<uint32_t>(m);
    for (uint32_t i = mu + 2u; i <= k + 1u; ++i) {
        if (host_verdict[i] != kMtpVerdictPad) {
            return Status::Err(ErrorCode::BackendError, "qwen4 mtp: verdict padding corrupt");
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

// ---------------------------------------------------------------------------------------------------------------
// v0.22 PROMPT_LOOKUP: env toggles
// ---------------------------------------------------------------------------------------------------------------
bool prompt_lookup_v22_enabled() noexcept { return !v17_env_flag_set("STATOR_NO_V22_PROMPT_LOOKUP"); }

uint32_t parse_prompt_lookup_min_gram(const char* value) noexcept {
    if (value != nullptr && value[0] >= '2' && value[0] <= '4' && value[1] == '\0') {
        return static_cast<uint32_t>(value[0] - '0');
    }
    return kDefaultLookupMinGram;
}

uint32_t prompt_lookup_min_gram_v22() noexcept {
    return parse_prompt_lookup_min_gram(std::getenv("STATOR_V22_LOOKUP_MIN_GRAM"));
}

// ---------------------------------------------------------------------------------------------------------------
// v0.22 PromptLookupDrafter
// ---------------------------------------------------------------------------------------------------------------
namespace {

uint32_t round_up_pow2(uint32_t v) noexcept {
    uint32_t p = 1u;
    while (p < v && p < 0x80000000u) p <<= 1;
    return p;
}

template <typename T>
void ensure_size(std::vector<T>& v, uint32_t n, T fill) {
    if (v.size() != n || v.capacity() != n) {
        std::vector<T>(n, fill).swap(v);
    }
}

} // namespace

PromptLookupDrafter::PromptLookupDrafter() { init(kDefaultLookupCapacity, 0u); }

PromptLookupDrafter::PromptLookupDrafter(uint32_t capacity, uint32_t buckets) { init(capacity, buckets); }

void PromptLookupDrafter::init(uint32_t capacity, uint32_t buckets) {
    const uint32_t cap = round_up_pow2(std::clamp(capacity, kMinLookupCapacity, kMaxLookupCapacity));
    uint32_t       nb  = 0u;
    if (buckets == 0u) {
        nb = std::clamp(cap / 2u, kMinLookupBuckets, kDefaultLookupBuckets);
    } else {
        nb = round_up_pow2(std::clamp(buckets, kMinLookupBuckets, kMaxLookupBuckets));
    }
    ensure_size<int32_t>(history_, cap, 0);
    for (uint32_t t = 0; t < kTables; ++t) {
        ensure_size<uint32_t>(head_[t], nb, kLookupInvalidPos);
        ensure_size<uint32_t>(prev_[t], cap, kLookupInvalidPos);
    }
    capacity_ = cap;
    cap_mask_ = cap - 1u;
    buckets_  = nb;
    reset(0u);
}

void PromptLookupDrafter::reset(uint32_t max_len) noexcept {
    if (max_len > 0u && max_len < capacity_) {
        window_ = std::min(std::max(max_len, kLookupMinWindow), capacity_);
    } else {
        window_ = capacity_;
    }
    for (uint32_t t = 0; t < kTables; ++t) {
        std::fill(head_[t].begin(), head_[t].end(), kLookupInvalidPos);
    }
    total_     = 0u;
    seq_start_ = 0u;
    seq_delta_ = 0;
}

void PromptLookupDrafter::reset_at_origin_for_test(uint32_t origin, uint32_t max_len) noexcept {
    reset(max_len);
    total_     = origin;
    seq_start_ = origin;
    seq_delta_ = -static_cast<int64_t>(origin);
}

uint32_t PromptLookupDrafter::gram_bucket(const int32_t* tokens, uint32_t g, uint32_t bucket_mask) noexcept {
    // Order-sensitive multiplicative mix (SplitMix64-style finalizer); int32 -> uint32 is a defined conversion.
    uint64_t h = 0x9E3779B97F4A7C15ull * (static_cast<uint64_t>(g) + 1u);
    for (uint32_t i = 0; i < g; ++i) {
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(tokens[i]));
        h *= 0xBF58476D1CE4E5B9ull;
        h ^= h >> 29;
    }
    h ^= h >> 32;
    h *= 0x94D049BB133111EBull;
    h ^= h >> 31;
    return static_cast<uint32_t>(h >> 32) & bucket_mask;
}

void PromptLookupDrafter::rebase() noexcept {
    // Shift every logical position down by a multiple of capacity (slot = p & mask is preserved). Anything older than
    // the live window becomes kLookupInvalidPos (it could never be followed anyway).
    const uint32_t lo    = live_lo();
    const uint32_t shift = lo & ~cap_mask_;
    if (shift == 0u) {
        return;
    }
    auto remap = [lo, shift](uint32_t v) noexcept {
        return (v == kLookupInvalidPos || v < lo) ? kLookupInvalidPos : v - shift;
    };
    for (uint32_t t = 0; t < kTables; ++t) {
        for (uint32_t& v : head_[t]) v = remap(v);
        for (uint32_t& v : prev_[t]) v = remap(v);
    }
    total_ -= shift;
    seq_start_ = seq_start_ >= shift ? seq_start_ - shift : 0u;
    seq_delta_ += static_cast<int64_t>(shift);
}

void PromptLookupDrafter::push_one(int32_t tok) noexcept {
    if (total_ >= kLookupRebaseAt) {
        rebase();
    }
    const uint32_t L = total_;
    if (L > seq_start_) {
        // Lag-1 insertion: the g-grams ending at e = L - 1 get their first continuation token now.
        const uint32_t e     = L - 1u;
        const uint32_t known = L - seq_start_; // known tokens ending at e
        const uint32_t n     = std::min(known, kLookupMaxGram);
        int32_t        gram[kLookupMaxGram] = {};
        for (uint32_t j = 0; j < n; ++j) {
            gram[kLookupMaxGram - 1u - j] = history_[(e - j) & cap_mask_];
        }
        const uint32_t bmask = buckets_ - 1u;
        const uint32_t slot  = e & cap_mask_;
        for (uint32_t g = kLookupMinGramLo; g <= n; ++g) {
            const uint32_t t = g - kLookupMinGramLo;
            const uint32_t b = gram_bucket(gram + (kLookupMaxGram - g), g, bmask);
            prev_[t][slot]   = head_[t][b];
            head_[t][b]      = e;
        }
    }
    history_[L & cap_mask_] = tok;
    total_                  = L + 1u;
}

void PromptLookupDrafter::seed_prompt(const int32_t* tokens, uint32_t n) noexcept {
    reset(window_ < capacity_ ? window_ : 0u);
    if (tokens == nullptr || n == 0u) {
        return;
    }
    // Tokens before n - window would be evicted anyway: start the sequence there (same live state & proposals).
    const uint32_t skip = n > window_ ? n - window_ : 0u;
    total_              = skip;
    seq_start_          = skip;
    for (uint32_t i = skip; i < n; ++i) {
        push_one(tokens[i]);
    }
}

void PromptLookupDrafter::append_tokens(const int32_t* tokens, uint32_t n) noexcept {
    if (tokens == nullptr) {
        return;
    }
    for (uint32_t i = 0; i < n; ++i) {
        push_one(tokens[i]);
    }
}

uint32_t PromptLookupDrafter::propose(uint32_t max_k, int32_t* out_tokens, uint32_t* out_len,
                                      uint32_t* out_matched_gram) const noexcept {
    if (!prompt_lookup_v22_enabled()) {
        if (out_len != nullptr) *out_len = 0u;
        if (out_matched_gram != nullptr) *out_matched_gram = 0u;
        return 0u;
    }
    return propose_with(max_k, prompt_lookup_min_gram_v22(), out_tokens, out_len, out_matched_gram);
}

uint32_t PromptLookupDrafter::propose_with(uint32_t max_k, uint32_t min_gram, int32_t* out_tokens,
                                           uint32_t* out_len, uint32_t* out_matched_gram) const noexcept {
    if (out_len != nullptr) *out_len = 0u;
    if (out_matched_gram != nullptr) *out_matched_gram = 0u;
    if (max_k == 0u || out_tokens == nullptr || capacity_ == 0u) {
        return 0u;
    }
    const uint32_t eff_k = std::min(max_k, kMaxMtpK);
    const uint32_t mg    = std::clamp(min_gram, kLookupMinGramLo, kLookupMaxGram);
    const uint32_t L     = total_;
    const uint32_t lo    = live_lo();
    const uint32_t avail = L - lo;
    if (avail < mg + 1u) {
        return 0u;
    }
    int32_t suf[kLookupMaxGram] = {};
    const uint32_t ns = std::min(avail, kLookupMaxGram);
    for (uint32_t j = 0; j < ns; ++j) {
        suf[kLookupMaxGram - 1u - j] = history_[(L - 1u - j) & cap_mask_];
    }
    const uint32_t bmask = buckets_ - 1u;
    for (uint32_t g = std::min(kLookupMaxGram, avail - 1u); g >= mg; --g) {
        const uint32_t  t       = g - kLookupMinGramLo;
        const int32_t*  sg      = suf + (kLookupMaxGram - g);
        const uint32_t  min_end = lo + g - 1u;
        const uint32_t* prev    = prev_[t].data();
        uint32_t        cand    = head_[t][gram_bucket(sg, g, bmask)];
        for (uint32_t steps = 0; steps < kLookupMaxCandidates && cand != kLookupInvalidPos && cand >= min_end;
             ++steps, cand = prev[cand & cap_mask_]) {
            bool eq = true;
            for (uint32_t j = 0; j < g; ++j) {
                if (history_[(cand - j) & cap_mask_] != sg[g - 1u - j]) {
                    eq = false;
                    break;
                }
            }
            if (!eq) {
                continue;
            }
            const uint32_t k = std::min(eff_k, (L - 1u) - cand);
            for (uint32_t i = 0; i < k; ++i) {
                out_tokens[i] = history_[(cand + 1u + i) & cap_mask_];
            }
            if (out_len != nullptr) *out_len = k;
            if (out_matched_gram != nullptr) *out_matched_gram = g;
            return k;
        }
    }
    return 0u;
}

size_t PromptLookupDrafter::memory_bytes() const noexcept {
    size_t b = history_.capacity() * sizeof(int32_t);
    for (uint32_t t = 0; t < kTables; ++t) {
        b += head_[t].capacity() * sizeof(uint32_t) + prev_[t].capacity() * sizeof(uint32_t);
    }
    return b;
}

PromptLookupBufferSnapshot PromptLookupDrafter::buffer_snapshot() const noexcept {
    PromptLookupBufferSnapshot s;
    s.data[0]     = history_.data();
    s.capacity[0] = history_.capacity();
    for (uint32_t t = 0; t < kTables; ++t) {
        s.data[1u + t]           = head_[t].data();
        s.capacity[1u + t]       = head_[t].capacity();
        s.data[1u + kTables + t] = prev_[t].data();
        s.capacity[1u + kTables + t] = prev_[t].capacity();
    }
    return s;
}

// ---------------------------------------------------------------------------------------------------------------
// v0.22 MtpLookupSyncTracker
// ---------------------------------------------------------------------------------------------------------------
MtpLookupSyncTracker::MtpLookupSyncTracker() { init(kDefaultMtpCatchupCap); }

MtpLookupSyncTracker::MtpLookupSyncTracker(uint32_t capacity) { init(capacity); }

void MtpLookupSyncTracker::init(uint32_t capacity) {
    const uint32_t cap = capacity == 0u ? kDefaultMtpCatchupCap : std::min(capacity, kMaxMtpCatchupCap);
    ensure_size<int32_t>(ring_, cap, 0);
    ensure_size<int32_t>(linear_tokens_, cap, 0);
    ensure_size<uint32_t>(linear_slots_, cap, 0u);
    capacity_ = cap;
    reset(0u);
}

void MtpLookupSyncTracker::reset(uint32_t initial_synced_pos) noexcept {
    mtp_synced_pos_ = initial_synced_pos;
    trunk_pos_      = initial_synced_pos;
    overflowed_     = false;
}

void MtpLookupSyncTracker::latch(uint32_t new_trunk_end) noexcept {
    overflowed_ = true;
    if (new_trunk_end > trunk_pos_) {
        trunk_pos_ = new_trunk_end;
    }
}

bool MtpLookupSyncTracker::record_committed_token(uint32_t mtp_pos, int32_t token_id,
                                                  uint32_t* out_xprev_slot) noexcept {
    if (overflowed_ || mtp_pos != trunk_pos_ || trunk_pos_ - mtp_synced_pos_ >= capacity_ ||
        mtp_pos == 0xFFFFFFFFu) {
        latch(mtp_pos >= trunk_pos_ && mtp_pos != 0xFFFFFFFFu ? mtp_pos + 1u : trunk_pos_);
        return false;
    }
    const uint32_t slot = mtp_pos % capacity_;
    ring_[slot]         = token_id;
    if (out_xprev_slot != nullptr) *out_xprev_slot = slot;
    trunk_pos_ = mtp_pos + 1u;
    return true;
}

bool MtpLookupSyncTracker::record_committed_tokens(uint32_t pos0, const int32_t* token_ids, uint32_t n_commit,
                                                   uint32_t* out_first_slot) noexcept {
    if (n_commit == 0u) {
        return !overflowed_;
    }
    const uint64_t end64 = uint64_t(pos0) + n_commit;
    if (overflowed_ || token_ids == nullptr || pos0 != trunk_pos_ || end64 > 0xFFFFFFFFull ||
        uint64_t(trunk_pos_ - mtp_synced_pos_) + n_commit > capacity_) {
        latch(static_cast<uint32_t>(std::min<uint64_t>(end64, 0xFFFFFFFFull)));
        return false;
    }
    for (uint32_t i = 0; i < n_commit; ++i) {
        ring_[(pos0 + i) % capacity_] = token_ids[i];
    }
    if (out_first_slot != nullptr) *out_first_slot = pos0 % capacity_;
    trunk_pos_ = static_cast<uint32_t>(end64);
    return true;
}

bool MtpLookupSyncTracker::record_mtp_synced_step(uint32_t pos0, uint32_t n_commit) noexcept {
    const uint64_t end64 = uint64_t(pos0) + n_commit;
    if (overflowed_ || trunk_pos_ != mtp_synced_pos_ || pos0 != mtp_synced_pos_ || end64 > 0xFFFFFFFFull) {
        latch(static_cast<uint32_t>(std::min<uint64_t>(end64, 0xFFFFFFFFull)));
        return false;
    }
    mtp_synced_pos_ = static_cast<uint32_t>(end64);
    trunk_pos_      = mtp_synced_pos_;
    return true;
}

bool MtpLookupSyncTracker::truncate_pending_to(uint32_t committed_end_pos) noexcept {
    if (overflowed_ || committed_end_pos < mtp_synced_pos_ || committed_end_pos > trunk_pos_) {
        return false;
    }
    trunk_pos_ = committed_end_pos;
    return true;
}

uint32_t MtpLookupSyncTracker::fill_span(uint32_t max_rows, MtpCatchupSpan* out) const noexcept {
    const uint32_t count = (overflowed_ || capacity_ == 0u) ? 0u : std::min(max_rows, trunk_pos_ - mtp_synced_pos_);
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t slot = (mtp_synced_pos_ + i) % capacity_;
        linear_tokens_[i]   = ring_[slot];
        linear_slots_[i]    = slot;
    }
    if (out != nullptr) {
        out->start_pos   = mtp_synced_pos_;
        out->count       = count;
        out->end_pos     = mtp_synced_pos_ + count;
        out->tokens      = count != 0u ? linear_tokens_.data() : nullptr;
        out->xprev_slots = count != 0u ? linear_slots_.data() : nullptr;
    }
    return count;
}

uint32_t MtpLookupSyncTracker::peek_mtp_catchup(uint32_t max_rows, MtpCatchupSpan* out) const noexcept {
    return fill_span(max_rows, out);
}

uint32_t MtpLookupSyncTracker::consume_mtp_catchup(uint32_t max_rows, MtpCatchupSpan* out) noexcept {
    const uint32_t count = fill_span(max_rows, out);
    mtp_synced_pos_ += count;
    return count;
}

size_t MtpLookupSyncTracker::memory_bytes() const noexcept {
    return ring_.capacity() * sizeof(int32_t) + linear_tokens_.capacity() * sizeof(int32_t) +
           linear_slots_.capacity() * sizeof(uint32_t);
}

const void* MtpLookupSyncTracker::buffer_id(uint32_t i) const noexcept {
    switch (i) {
    case 0u: return ring_.data();
    case 1u: return linear_tokens_.data();
    case 2u: return linear_slots_.data();
    default: return nullptr;
    }
}

// ===============================================================================================================
// Round 2 draft planning
// ===============================================================================================================
namespace {

static_assert(kBatchMtpV2MaxK <= kMaxMtpK && kMaxMtpK <= 8u, "draft depths fit the planner scratch");

// ms(R) = kQ4VerifyBaseMs + kQ4VerifyPerRowMs * R, whatever the split of R into slots.
armature::cache::VerifyLatencyCurve q4_verify_curve() noexcept {
    armature::cache::VerifyLatencyCurve c{};
    c.default_anchor_ms = qwen4_verify_latency_ms(1u);
    c.default_slot_ms   = kQ4VerifyPerRowMs;
    c.default_slope_ms  = kQ4VerifyPerRowMs;
    return c;
}

// Constant per-step probability whose geometric sum over `k` steps equals the chain's calibrated E[accepted].
std::span<const float> q4_morph_probs(uint32_t k, double expected_acc, std::array<float, kMaxMtpK>* buf) noexcept {
    if (k == 0u || !(expected_acc > 0.0)) return {};
    k = std::min(k, kMaxMtpK);
    const double rate = std::min(1.0, expected_acc / static_cast<double>(k));
    buf->fill(static_cast<float>(armature::cache::neural_step_prob_from_acceptance_rate(rate, k)));
    return std::span<const float>(buf->data(), k);
}

double q4_clamp_p(double p) noexcept { return p > 0.0 ? std::min(p, 1.0) : 0.0; } // NaN -> 0

// Upper bound of one batched draft depth: the lm_head screen still runs once per slot, so charge the serial cost until
// the batched pass has been measured on GB10 (an over-estimate only makes the planner more conservative).
double q4_batch_draft_ms_per_depth(uint32_t n_neural) noexcept {
    return kQ4MtpDraftPerStepMs * static_cast<double>(n_neural);
}

// tokens / ms of a concrete plan (k[i] == 0 => anchor row only).
double q4_batch_score(const BatchMtpSlotInput* slots, uint32_t n, const uint32_t* k, const bool* morph) noexcept {
    double   tokens = 0.0;
    uint32_t rows = 0u, deepest = 0u, n_neural = 0u;
    for (uint32_t i = 0u; i < n; ++i) {
        rows += 1u + k[i];
        tokens += 1.0;
        if (k[i] == 0u) continue;
        if (morph[i]) {
            std::array<float, kMaxMtpK> buf{};
            const auto pr = q4_morph_probs(slots[i].morph_k, slots[i].morph_expected_acc, &buf);
            tokens += pr.empty() ? 0.0 : qwen4_mtp_expected_accepted(pr[0], k[i]);
        } else {
            tokens += qwen4_mtp_expected_accepted(q4_clamp_p(slots[i].neural_p), k[i]);
            deepest = std::max(deepest, k[i]);
            ++n_neural;
        }
    }
    return tokens / (qwen4_verify_latency_ms(rows) + q4_batch_draft_ms_per_depth(n_neural) * deepest);
}

// Expected accepted tokens over a per-step conditional probability span truncated to `k`.
double q4_chain_expected_accepted(std::span<const float> probs, uint32_t k) noexcept {
    const uint32_t lim = std::min<uint32_t>(k, static_cast<uint32_t>(probs.size()));
    double         surv = 1.0, acc = 0.0;
    for (uint32_t i = 0u; i < lim; ++i) {
        const double p = q4_clamp_p(static_cast<double>(probs[i]));
        surv *= p;
        acc += surv;
    }
    return acc;
}

// tokens / ms of a concrete plan under live VerifyLatencyCurve + DraftLatencyEma (k[i] == 0 => anchor row only).
double q4_batch_score_v3(const BatchMtpSlotInput* slots, uint32_t n, const uint32_t* k, const bool* morph,
                         const armature::cache::VerifyLatencyCurve& curve,
                         const armature::cache::DraftLatencyEma& draft_ema) noexcept {
    double   tokens = 0.0;
    uint32_t rows = 0u, deepest = 0u, n_neural = 0u;
    for (uint32_t i = 0u; i < n; ++i) {
        rows += 1u + k[i];
        tokens += 1.0;
        if (k[i] == 0u) continue;
        if (morph[i]) {
            if (!slots[i].morph_probs.empty()) {
                tokens += q4_chain_expected_accepted(slots[i].morph_probs, k[i]);
            } else {
                std::array<float, kMaxMtpK> buf{};
                const auto pr = q4_morph_probs(slots[i].morph_k, slots[i].morph_expected_acc, &buf);
                tokens += pr.empty() ? 0.0 : qwen4_mtp_expected_accepted(pr[0], k[i]);
            }
        } else {
            tokens += qwen4_mtp_expected_accepted(q4_clamp_p(slots[i].neural_p), k[i]);
            deepest = std::max(deepest, k[i]);
            ++n_neural;
        }
    }
    const double v_ms = curve.predict_ms(n, rows);
    const double d_ms = (deepest == 0u || n_neural == 0u)
                            ? 0.0
                            : (draft_ema.samples > 0u ? draft_ema.predict_ms(deepest)
                                                      : q4_batch_draft_ms_per_depth(n_neural) * deepest);
    const double tot  = v_ms + d_ms;
    return tot > 0.0 ? (tokens / tot) : 0.0;
}

} // namespace

armature::cache::VerifyLatencyCurve qwen4_default_verify_curve() noexcept { return q4_verify_curve(); }

armature::cache::DraftLatencyEma qwen4_default_draft_ema(bool batched) noexcept {
    armature::cache::DraftLatencyEma e{};
    e.ema_alpha            = 0.20;
    e.default_base_ms      = 0.0;
    e.default_per_depth_ms = batched ? (2.0 * kQ4MtpDraftPerStepMs) : kQ4MtpDraftPerStepMs;
    return e;
}

uint32_t qwen4_morph_bypass_depth_v3(std::span<const float> morph_probs, uint32_t k_neural, double neural_p,
                                     const armature::cache::VerifyLatencyCurve& curve,
                                     const armature::cache::DraftLatencyEma& draft_ema) noexcept {
    if (morph_probs.empty()) return 0u;
    const uint32_t                  k_m = std::min<uint32_t>(static_cast<uint32_t>(morph_probs.size()), kMaxMtpK);
    armature::cache::DraftSlotInput in{};
    in.p_chain          = morph_probs.first(k_m);
    in.neural_ema       = static_cast<float>(q4_clamp_p(neural_p));
    in.neural_max_depth = std::min(k_neural, kMaxMtpK);
    armature::cache::DraftPlannerConfig cfg{};
    cfg.neural_draft_ms_per_depth = kQ4MtpDraftPerStepMs;
    draft_ema.apply(cfg);
    cfg.bypass_margin      = kQ4MorphBypassMargin;
    cfg.max_total_rows     = kMaxMtpK + 1u;
    cfg.max_per_slot_depth = kMaxMtpK;
    const auto d           = armature::cache::choose_draft_source_and_depth(in, curve, cfg);
    return d.source == armature::cache::DraftSource::TrainFree ? std::min(d.depth, k_m) : 0u;
}

BatchMtpDepthPlan qwen4_plan_batch_mtp_depths_into(const BatchMtpSlotInput* slots, uint32_t n_slots,
                                                   uint32_t batch_bucket, BatchMtpPlannerState* state) noexcept {
    BatchMtpDepthPlan out{};
    if (slots == nullptr || state == nullptr || n_slots < 2u || n_slots > kBatchMtpV2MaxSlots ||
        batch_bucket < n_slots) {
        return out;
    }

    std::array<std::array<float, kMaxMtpK>, kBatchMtpV2MaxSlots>     bufs{};
    std::array<armature::cache::DraftSlotInput, kBatchMtpV2MaxSlots> in{};
    uint32_t n_neural = 0u;
    for (uint32_t i = 0u; i < n_slots; ++i) {
        const BatchMtpSlotInput& s = slots[i];
        if (!s.morph_probs.empty()) {
            const uint32_t km = std::min<uint32_t>({static_cast<uint32_t>(s.morph_probs.size()), s.cap, kMaxMtpK});
            in[i].p_chain     = s.morph_probs.first(km);
        } else {
            const auto pr = q4_morph_probs(s.morph_k, s.morph_expected_acc, &bufs[i]);
            in[i].p_chain = pr.first(std::min<size_t>(pr.size(), s.cap));
        }
        in[i].neural_ema       = static_cast<float>(q4_clamp_p(s.neural_p));
        in[i].neural_max_depth = std::min(s.cap, kBatchMtpV2MaxK);
        if (in[i].neural_ema > 0.0f && in[i].neural_max_depth > 0u) ++n_neural;
    }
    armature::cache::DraftPlannerConfig cfg{};
    cfg.neural_draft_ms_per_depth = q4_batch_draft_ms_per_depth(n_neural);
    state->batch_draft_ema.apply(cfg);
    cfg.bypass_margin      = kQ4MorphBypassMargin;
    cfg.max_total_rows     = 16u; // == kBatchMtpMaxTotalRows (qwen4_batch_decode.hpp)
    cfg.max_per_slot_depth = kMaxMtpK;

    armature::cache::plan_batched_draft_depths_into(
        std::span<const armature::cache::DraftSlotInput>(in.data(), n_slots), state->verify_curve, cfg,
        &state->scratch, &state->plan);
    if (state->plan.slots.size() != n_slots) return out;
    for (uint32_t i = 0u; i < n_slots; ++i) {
        out.k[i]          = std::min(state->plan.slots[i].depth, slots[i].cap);
        out.from_morph[i] = state->plan.slots[i].source == armature::cache::DraftSource::TrainFree && out.k[i] > 0u;
    }

    if (n_slots >= 3u) {
        constexpr uint32_t kPalette[2][2] = {{0u, 2u}, {1u, 3u}};
        uint32_t           best_k[kBatchMtpV2MaxSlots]{};
        double             best = -1.0;
        for (const auto& pal : kPalette) {
            bool fits = true;
            for (uint32_t i = 0u; i < n_slots; ++i) fits = fits && (out.from_morph[i] || slots[i].cap >= pal[0]);
            if (!fits) continue;
            uint32_t k[kBatchMtpV2MaxSlots]{};
            uint32_t rows = 0u;
            for (uint32_t i = 0u; i < n_slots; ++i) {
                if (out.from_morph[i]) {
                    k[i] = out.k[i];
                } else {
                    const uint32_t cap = std::min(slots[i].cap, kBatchMtpV2MaxK);
                    k[i] = (out.k[i] >= pal[1] && cap >= pal[1]) || (out.k[i] + 1u == pal[1] && out.k[i] > pal[0] &&
                                                                    cap >= pal[1])
                               ? pal[1]
                               : pal[0];
                }
                rows += 1u + k[i];
            }
            if (rows > cfg.max_total_rows) continue;
            const double sc = q4_batch_score_v3(slots, n_slots, k, out.from_morph, state->verify_curve,
                                                state->batch_draft_ema);
            if (sc > best) {
                best = sc;
                std::copy(k, k + n_slots, best_k);
            }
        }
        if (best >= 0.0) std::copy(best_k, best_k + n_slots, out.k);
    }

    uint32_t drafts = 0u;
    for (uint32_t i = 0u; i < n_slots; ++i) drafts += out.k[i];
    const double bd_ms      = state->verify_curve.predict_ms(n_slots, batch_bucket);
    const double decode_tps = bd_ms > 0.0 ? (static_cast<double>(n_slots) / bd_ms) : 0.0;
    out.use                 = drafts > 0u &&
              q4_batch_score_v3(slots, n_slots, out.k, out.from_morph, state->verify_curve, state->batch_draft_ema) >
                  decode_tps;
    return out;
}

uint32_t qwen4_morph_bypass_depth(uint32_t k_morph, double morph_expected_acc, uint32_t k_neural,
                                  double neural_p) noexcept {
    std::array<float, kMaxMtpK>     buf{};
    armature::cache::DraftSlotInput in{};
    in.p_chain = q4_morph_probs(k_morph, morph_expected_acc, &buf);
    if (in.p_chain.empty()) return 0u;
    in.neural_ema       = static_cast<float>(q4_clamp_p(neural_p));
    in.neural_max_depth = std::min(k_neural, kMaxMtpK);
    armature::cache::DraftPlannerConfig cfg{};
    cfg.neural_draft_ms_per_depth = kQ4MtpDraftPerStepMs;
    cfg.bypass_margin             = kQ4MorphBypassMargin;
    cfg.max_total_rows            = kMaxMtpK + 1u;
    cfg.max_per_slot_depth        = kMaxMtpK;
    const auto d = armature::cache::choose_draft_source_and_depth(in, q4_verify_curve(), cfg);
    return d.source == armature::cache::DraftSource::TrainFree ? std::min(d.depth, k_morph) : 0u;
}

BatchMtpDepthPlan qwen4_plan_batch_mtp_depths(const BatchMtpSlotInput* slots, uint32_t n_slots,
                                              uint32_t batch_bucket) noexcept {
    BatchMtpDepthPlan out{};
    if (slots == nullptr || n_slots < 2u || n_slots > kBatchMtpV2MaxSlots || batch_bucket < n_slots) return out;

    std::array<std::array<float, kMaxMtpK>, kBatchMtpV2MaxSlots>     bufs{};
    std::array<armature::cache::DraftSlotInput, kBatchMtpV2MaxSlots> in{};
    uint32_t n_neural = 0u;
    for (uint32_t i = 0u; i < n_slots; ++i) {
        const BatchMtpSlotInput& s = slots[i];
        const auto pr          = q4_morph_probs(s.morph_k, s.morph_expected_acc, &bufs[i]);
        in[i].p_chain          = pr.first(std::min<size_t>(pr.size(), s.cap));
        in[i].neural_ema       = static_cast<float>(q4_clamp_p(s.neural_p));
        in[i].neural_max_depth = std::min(s.cap, kBatchMtpV2MaxK);
        if (in[i].neural_ema > 0.0f && in[i].neural_max_depth > 0u) ++n_neural;
    }
    armature::cache::DraftPlannerConfig cfg{};
    cfg.neural_draft_ms_per_depth = q4_batch_draft_ms_per_depth(n_neural);
    cfg.bypass_margin             = kQ4MorphBypassMargin;
    cfg.max_total_rows            = 16u; // == kBatchMtpMaxTotalRows (qwen4_batch_decode.hpp)
    cfg.max_per_slot_depth        = kMaxMtpK;
    const auto plan = armature::cache::plan_batched_draft_depths(
        std::span<const armature::cache::DraftSlotInput>(in.data(), n_slots), q4_verify_curve(), cfg);
    if (plan.slots.size() != n_slots) return out;
    for (uint32_t i = 0u; i < n_slots; ++i) {
        out.k[i]          = std::min(plan.slots[i].depth, slots[i].cap);
        out.from_morph[i] = plan.slots[i].source == armature::cache::DraftSource::TrainFree && out.k[i] > 0u;
    }

    if (n_slots >= 3u) {
        constexpr uint32_t kPalette[2][2] = {{0u, 2u}, {1u, 3u}};
        uint32_t best_k[kBatchMtpV2MaxSlots]{};
        double   best = -1.0;
        for (const auto& pal : kPalette) {
            // A slot without room for the low depth would mix the palettes and break the 31-pattern bound.
            bool fits = true;
            for (uint32_t i = 0u; i < n_slots; ++i) fits = fits && (out.from_morph[i] || slots[i].cap >= pal[0]);
            if (!fits) continue;
            uint32_t k[kBatchMtpV2MaxSlots]{};
            uint32_t rows = 0u;
            for (uint32_t i = 0u; i < n_slots; ++i) {
                if (out.from_morph[i]) {
                    k[i] = out.k[i];
                } else {
                    const uint32_t cap = std::min(slots[i].cap, kBatchMtpV2MaxK);
                    k[i] = (out.k[i] >= pal[1] && cap >= pal[1]) || (out.k[i] + 1u == pal[1] && out.k[i] > pal[0] &&
                                                                    cap >= pal[1])
                               ? pal[1]
                               : pal[0];
                }
                rows += 1u + k[i];
            }
            if (rows > cfg.max_total_rows) continue;
            const double sc = q4_batch_score(slots, n_slots, k, out.from_morph);
            if (sc > best) {
                best = sc;
                std::copy(k, k + n_slots, best_k);
            }
        }
        // A long MorphSpec chain can leave no row budget for either palette: keep the planner's own depths then.
        if (best >= 0.0) std::copy(best_k, best_k + n_slots, out.k);
    }

    uint32_t drafts = 0u;
    for (uint32_t i = 0u; i < n_slots; ++i) drafts += out.k[i];
    const double decode_tps = static_cast<double>(n_slots) / qwen4_verify_latency_ms(batch_bucket);
    out.use = drafts > 0u && q4_batch_score(slots, n_slots, out.k, out.from_morph) > decode_tps;
    return out;
}

BatchMtpDepthPlan qwen4_probe_batch_mtp_depths(const BatchMtpSlotInput* slots, uint32_t n_slots) noexcept {
    BatchMtpDepthPlan out{};
    if (slots == nullptr || n_slots < 2u || n_slots > kBatchMtpV2MaxSlots) return out;
    // n >= 3 stays inside the planner's depth palettes: all ones, or {0, 2} when a slot has no room for a draft.
    bool all_ones = true;
    for (uint32_t i = 0u; i < n_slots; ++i) all_ones = all_ones && slots[i].cap > 0u;
    for (uint32_t i = 0u; i < n_slots; ++i) {
        out.k[i] = (all_ones || n_slots == 2u) ? std::min(slots[i].cap, 1u) : (slots[i].cap >= 2u ? 2u : 0u);
        out.use  = out.use || out.k[i] > 0u;
    }
    return out;
}

} // namespace stator::qwen4
