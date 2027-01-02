#pragma once

// src/kernels/host_sampling.hpp — Family-agnostic host sampling & stop-rule helpers (pure C++20, header-only).
//   1. filtered_probs: dense T > 0 target distribution with the filter semantics of `st_dispatch_sample_mode_b`
//      (sampler_exact.cu): logit_bias -> top_k -> top_p (against the top-k mass, ties kept) -> min_p.
//   2. min_tokens / deliverable-token rules shared by the engines' emit() paths and their spec accounting.

#include "armature/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace stator::host_sampling {

inline float sane_logit(float v) noexcept { return std::isnan(v) ? -std::numeric_limits<float>::infinity() : v; }

// Writes the filtered softmax of `logits[0, V)` into `out[0, V)`. NaN logits (and NaNs produced by a bias) have
// probability 0. A row without any candidate above -inf degenerates to a point mass on the lowest-id maximum.
inline void filtered_probs(const float* logits, uint32_t V, const armature::SamplingParams& sp, float* out) {
    if (logits == nullptr || out == nullptr || V == 0u) return;
    std::vector<float> l(logits, logits + V);
    for (float& v : l) v = sane_logit(v);
    for (const auto& [id, bias] : sp.logit_bias) {
        if (id >= 0 && static_cast<uint32_t>(id) < V) {
            float& v = l[static_cast<size_t>(id)];
            v        = sane_logit(v + bias);
        }
    }
    std::fill(out, out + V, 0.0f);

    // `l` holds no NaN from here on, so `better` is a strict weak ordering (NaN would be UB in the sorts).
    const auto better = [&l](uint32_t a, uint32_t b) noexcept { return l[a] > l[b] || (l[a] == l[b] && a < b); };
    std::vector<uint32_t> order;
    order.reserve(V);
    for (uint32_t i = 0; i < V; ++i) {
        if (l[i] > -std::numeric_limits<float>::infinity()) order.push_back(i);
    }
    if (order.empty()) {
        out[0] = 1.0f;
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
    const double        inv_t = 1.0 / std::max(1e-6, static_cast<double>(sp.temperature));
    std::vector<double> e(order.size());
    double              z1 = 0.0;
    for (size_t i = 0; i < order.size(); ++i) {
        const float v = l[order[i]];
        e[i]          = (v == top) ? 1.0 : std::exp((static_cast<double>(v) - static_cast<double>(top)) * inv_t);
        z1 += e[i];
    }

    size_t keep = order.size();
    if (sp.top_p < 1.0f) {
        const double target = static_cast<double>(sp.top_p) * z1;
        double       cum    = 0.0;
        size_t       n      = 0;
        while (n < keep) {
            cum += e[n++];
            if (cum >= target) break;
        }
        while (n < keep && l[order[n]] == l[order[n - 1u]]) ++n;  // ties at the threshold stay, as on the GPU
        keep = n;
    }
    if (sp.min_p > 0.0f) {
        const double thr = std::min(static_cast<double>(sp.min_p), 1.0);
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
