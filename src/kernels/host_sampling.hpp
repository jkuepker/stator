#pragma once

// src/kernels/host_sampling.hpp — Family-agnostic host sampling & stop-rule helpers (pure C++20, header-only).
//   1. filtered_probs: dense T > 0 target distribution with the filter semantics of `st_dispatch_sample_mode_b`
//      (sampler_exact.cu): logit_bias -> top_k -> top_p (against the top-k mass, ties kept) -> min_p.
//      greedy_argmax / sanitize_sampling_params: the T == 0 pick and the parameter ranges shared with that sampler.
//   2. min_tokens / deliverable-token rules shared by the engines' emit() paths and their spec accounting.

#include "armature/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace stator::host_sampling {

// Temperatures below kMinTemperature (and NaN) decode greedily; larger ones are capped at kMaxTemperature so that
// logits / T keeps FP32 resolution (same bounds in sampler_exact.cu).
inline constexpr float kMinTemperature = 1e-5f;
inline constexpr float kMaxTemperature = 1e6f;

inline float sane_temperature(float t) noexcept {
    return t >= kMinTemperature ? std::min(t, kMaxTemperature) : 0.0f;  // NaN compares false -> greedy
}
inline float sane_top_p(float p) noexcept { return std::isnan(p) ? 1.0f : std::clamp(p, 0.0f, 1.0f); }
inline float sane_min_p(float p) noexcept { return std::isnan(p) ? 0.0f : std::clamp(p, 0.0f, 1.0f); }

// Maps every request onto the ranges the GPU sampler accepts (top_p in (0, 1], min_p in [0, 1], top_k >= 0).
// top_p <= 0 keeps exactly one candidate, which is top_k == 1.
inline void sanitize_sampling_params(armature::SamplingParams* sp) noexcept {
    sp->temperature = sane_temperature(sp->temperature);
    sp->top_p       = sane_top_p(sp->top_p);
    sp->min_p       = sane_min_p(sp->min_p);
    sp->top_k       = std::max(sp->top_k, 0);
    if (sp->top_p <= 0.0f) {
        sp->top_p = 1.0f;
        sp->top_k = 1;
    }
}

// Strict total order of candidates: larger logit first, lowest id on ties, NaN after everything (also after -inf).
inline bool better_logit(float va, uint32_t a, float vb, uint32_t b) noexcept {
    const bool na = std::isnan(va), nb = std::isnan(vb);
    if (na || nb) return na == nb ? a < b : nb;
    return va > vb || (va == vb && a < b);
}

// Argmax under `better_logit`; an all-NaN row yields id 0.
inline uint32_t greedy_argmax(const float* l, uint32_t V) noexcept {
    uint32_t best = 0u;
    for (uint32_t i = 1u; i < V; ++i) {
        if (better_logit(l[i], i, l[best], best)) best = i;
    }
    return best;
}

// Copy of `logits[0, V)` with the in-range logit_bias entries added. -inf + inf becomes NaN, i.e. never a candidate.
inline std::vector<float> biased_logits(const float* logits, uint32_t V, const armature::SamplingParams& sp) {
    std::vector<float> l(logits, logits + V);
    for (const auto& [id, bias] : sp.logit_bias) {
        if (id >= 0 && static_cast<uint32_t>(id) < V) l[static_cast<size_t>(id)] += bias;
    }
    return l;
}

// Writes the filtered softmax of `logits[0, V)` into `out[0, V)`. NaN logits (and NaNs produced by a bias) have
// probability 0; +inf logits share the whole mass uniformly. A row without any candidate above -inf, and every row at
// a greedy temperature, is a point mass on `greedy_argmax`.
inline void filtered_probs(const float* logits, uint32_t V, const armature::SamplingParams& sp, float* out) {
    if (logits == nullptr || out == nullptr || V == 0u) return;
    const std::vector<float> l     = biased_logits(logits, V, sp);
    const float              temp  = sane_temperature(sp.temperature);
    const float              top_p = sane_top_p(sp.top_p);
    const float              min_p = sane_min_p(sp.min_p);
    std::fill(out, out + V, 0.0f);

    const auto better = [&l](uint32_t a, uint32_t b) noexcept { return better_logit(l[a], a, l[b], b); };
    std::vector<uint32_t> order;
    order.reserve(V);
    for (uint32_t i = 0; i < V; ++i) {
        if (l[i] > -std::numeric_limits<float>::infinity()) order.push_back(i);  // false for NaN
    }
    if (order.empty() || temp <= 0.0f || top_p <= 0.0f) {
        out[greedy_argmax(l.data(), V)] = 1.0f;
        return;
    }
    if (sp.top_k > 0 && static_cast<size_t>(sp.top_k) < order.size()) {
        const auto kth = order.begin() + static_cast<std::ptrdiff_t>(sp.top_k);
        std::partial_sort(order.begin(), kth, order.end(), better);
        order.erase(kth, order.end());
    } else {
        std::sort(order.begin(), order.end(), better);
    }

    // Weights relative to the maximum: e[0] == 1 and e is non-increasing.
    const float         top   = l[order[0]];
    const double        inv_t = 1.0 / static_cast<double>(temp);
    std::vector<double> e(order.size());
    double              z1 = 0.0;
    for (size_t i = 0; i < order.size(); ++i) {
        const float v = l[order[i]];
        e[i]          = (v == top) ? 1.0 : std::exp((static_cast<double>(v) - static_cast<double>(top)) * inv_t);
        z1 += e[i];
    }

    size_t keep = order.size();
    if (top_p < 1.0f) {
        const double target = static_cast<double>(top_p) * z1;
        double       cum    = 0.0;
        size_t       n      = 0;
        while (n < keep) {
            cum += e[n++];
            if (cum >= target) break;
        }
        while (n < keep && l[order[n]] == l[order[n - 1u]]) ++n;  // ties at the threshold stay, as on the GPU
        keep = n;
    }
    if (min_p > 0.0f) {
        const double thr = static_cast<double>(min_p);
        size_t       n   = 1;  // e[0] == 1 >= thr
        while (n < keep && e[n] >= thr) ++n;
        keep = n;
    }
    double z = 0.0;
    for (size_t i = 0; i < keep; ++i) z += e[i];
    for (size_t i = 0; i < keep; ++i) out[order[i]] = static_cast<float>(e[i] / z);
}

// True while `min_tokens` forbids finishing on a stop token. `gen_after` counts the candidate token itself, so the first
// `min_tokens` tokens never stop a request and the earliest stop token is number `min_tokens + 1`.
constexpr bool min_tokens_blocks_stop(uint32_t gen_after, uint32_t min_tokens) noexcept {
    return gen_after <= min_tokens;
}

// Number of tokens of a verified block `toks[0, n)` that emit() will deliver: the block ends at the first stop token that
// `min_tokens` permits, or once `budget` tokens (remaining max_tokens / context) went out. `gen_before` tokens were
// emitted earlier.
template <class IsStopFn>
inline uint32_t deliverable_count(const int32_t* toks, uint32_t n, uint32_t gen_before, uint32_t min_tokens,
                                  uint32_t budget, IsStopFn&& is_stop) {
    const uint32_t lim = std::min(n, budget);
    for (uint32_t i = 0; i < lim; ++i) {
        if (!min_tokens_blocks_stop(gen_before + i + 1u, min_tokens) && is_stop(toks[i])) return i + 1u;
    }
    return lim;
}

// Accepted drafts that were actually delivered (a verified block is `accepted` drafts followed by one bonus token).
constexpr uint32_t delivered_accepts(uint32_t accepted, uint32_t delivered) noexcept {
    return std::min(accepted, delivered);
}

}  // namespace stator::host_sampling
