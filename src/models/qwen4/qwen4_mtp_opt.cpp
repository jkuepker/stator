// src/models/qwen4/qwen4_mtp_opt.cpp — Qwen4 MTP speculative-step optimizer (host side; see qwen4_mtp_opt.hpp).
//
// Everything here is deterministic integer arithmetic plus thin dispatch glue: no floating point, no allocation in the
// per-step paths, no virtual calls (AGENTS.md §3.1). The device kernels live in kernels/qw4_mtp_exact.cu.

#include "qwen4_mtp_opt.hpp"

#include "stator/kernels.hpp"

#include <algorithm>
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
bool suffix_cascade_v18_enabled() noexcept { return !v17_env_flag_set("STATOR_NO_V18_SUFFIX_CASCADE"); }
bool mtp_chain_graph_v18_enabled() noexcept { return !v17_env_flag_set("STATOR_NO_V18_MTP_CHAIN_GRAPH"); }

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
