#pragma once

// src/models/nemochonk/nc_policy.hpp — Pure-C++20 host policies of the NemoChonk engine (zero CUDA headers), kept
// out of nc_graph.cpp so property tests exercise the exact production code:
//   * short-chat snapshot guard (`STATOR_NC_MIN_CACHE_TOKENS`)
//   * `[THINK]` soft-landing guard for per-request `thinking_budget` + reasoning-token accounting
//   * acceptance-EMA adaptive MTP depth
//   * train-free drafter selection (context copy, or hybrid copy + token recycler)

#include "armature/morph_spec.hpp"
#include "armature/spec_sampling.hpp"
#include "armature/tokenizer.hpp"
#include "armature/types.hpp"
#include "stator/types.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace stator::nemochonk {

// Pure-C++20 prompt token & length validator shared across all NemoChonk entry points and TP broadcasts.
// Enforces non-empty prompt, length <= max_len (when allow_exact_max) or < max_len (when !allow_exact_max),
// and 0 <= tok < vocab_size for every token ID before any CUDA gather or RoCE broadcast.
inline armature::Status nc_validate_prompt_tokens(std::span<const int32_t> toks, uint32_t vocab_size,
                                                  uint32_t max_len, bool allow_exact_max,
                                                  std::string_view context = "nemochonk") {
    if (vocab_size == 0u) {
        return armature::Status::Err(armature::ErrorCode::FormatError,
                                     std::string(context) + ": invalid vocab_size 0");
    }
    if (toks.empty()) {
        return armature::Status::Err(armature::ErrorCode::InvalidArgument,
                                     std::string(context) + ": empty prompt");
    }
    if (allow_exact_max ? (toks.size() > max_len) : (toks.size() >= max_len)) {
        return armature::Status::Err(armature::ErrorCode::ContextOverflow,
                                     std::string(context) + ": prompt exceeds max_model_len");
    }
    for (size_t i = 0; i < toks.size(); ++i) {
        const int32_t t = toks[i];
        if (t < 0 || static_cast<uint32_t>(t) >= vocab_size) {
            return armature::Status::Err(armature::ErrorCode::InvalidArgument,
                                         std::string(context) + ": prompt token[" + std::to_string(i) + "]=" +
                                             std::to_string(t) + " out of vocab range [0, " +
                                             std::to_string(vocab_size) + ")");
        }
    }
    return armature::Status::Ok();
}

inline constexpr uint32_t kNcDefaultMinCacheTokens = 512u;

// Unset / empty / malformed => default; "0" disables the guard.
inline uint32_t nc_parse_min_cache_tokens(const char* v) noexcept {
    if (v == nullptr || v[0] < '0' || v[0] > '9') return kNcDefaultMinCacheTokens;
    char* end = nullptr;
    errno     = 0;
    const unsigned long long n = std::strtoull(v, &end, 10);
    if (errno != 0 || end == v || *end != '\0' || n > UINT32_MAX) return kNcDefaultMinCacheTokens;
    return static_cast<uint32_t>(n);
}

// Whether a snapshot of `snap_tokens` is worth exporting from the device (mirrors the `RecurrentPrefixCache::put`
// guard so that skipped entries cost no D2H copy). `pinned` = a new or existing pinned entry.
constexpr bool nc_should_snapshot(size_t snap_tokens, bool pinned, uint32_t min_unpinned_tokens) noexcept {
    return pinned || min_unpinned_tokens == 0u || snap_tokens >= min_unpinned_tokens;
}

// Value type: copy it to evaluate speculative verify rows without disturbing the committed state.
struct NcThinkGuard {
    int32_t  think_id     = -1;
    int32_t  think_end_id = -1;
    bool     has_budget   = false;
    bool     in_think     = false;
    uint32_t budget       = 0;
    uint32_t max_tokens   = 0;
    uint32_t reasoning    = 0;  // generated tokens inside [THINK] .. [/THINK]

    static NcThinkGuard make(int32_t think_id, int32_t think_end_id, std::span<const int32_t> prompt,
                             bool has_budget, uint32_t budget, uint32_t max_tokens) noexcept {
        NcThinkGuard g;
        g.think_id     = think_id;
        g.think_end_id = think_end_id;
        g.has_budget   = has_budget;
        g.budget       = budget;
        g.max_tokens   = max_tokens;
        if (g.valid()) {
            for (size_t i = prompt.size(); i > 0; --i) {
                if (prompt[i - 1] == think_id) {
                    g.in_think = true;
                    break;
                }
                if (prompt[i - 1] == think_end_id) break;
            }
        }
        return g;
    }

    bool valid() const noexcept { return think_id >= 0 && think_end_id >= 0; }

    void observe(int32_t tok) noexcept {
        if (!valid()) return;
        if (tok == think_id) {
            in_think = true;
        } else if (tok == think_end_id) {
            in_think = false;
        } else if (in_think) {
            ++reasoning;
        }
    }

    // Biases one [V] logit row toward [/THINK]. Rows must be fed in generation order with `observe` in between.
    void apply(std::span<float> row) const noexcept {
        if (!has_budget || !in_think || !valid() || static_cast<size_t>(think_end_id) >= row.size()) return;
        bool        force = false;
        const float bias  = armature::compute_think_guard_bias(reasoning, budget, max_tokens, &force);
        float&      end   = row[static_cast<size_t>(think_end_id)];
        if (force) {
            end = *std::max_element(row.begin(), row.end()) + bias;
        } else {
            end += bias;
        }
    }
};

// Batch-of-one `choose_batched_mtp_k`. Floored at 1: a depth of 0 would stop observations, so the EMA could never
// recover.
inline uint32_t nc_adaptive_mtp_k(const armature::cache::MtpAcceptanceEma& ema, uint32_t base_k,
                                  uint32_t max_k) noexcept {
    if (base_k == 0u || max_k == 0u) return 0u;
    const float   emas[1]  = {ema.value()};
    const uint8_t valid[1] = {1u};
    return std::max<uint32_t>(1u, armature::cache::choose_batched_mtp_k(emas, valid, base_k, max_k));
}

inline std::unique_ptr<armature::SuffixAutomaton> nc_make_drafter(bool token_recycler,
                                                                  const armature::cache::ContextCopyConfig& copy,
                                                                  std::span<const int32_t> stop_ids) {
    if (!token_recycler) return std::make_unique<armature::cache::ContextCopyDrafter>(copy, stop_ids);
    armature::cache::HybridRecyclerConfig h{};
    h.copy = copy;
    return std::make_unique<armature::cache::HybridRecyclerDrafter>(h, stop_ids);
}

// Single source of truth for NemoChonk speculative verify accounting so per-request `RequestMetrics` (emitted on
// `TokenStreamEvent` for `stator-bench` / OpenAI) and engine-wide `PrometheusSnapshot` totals stay strictly aligned.
inline void nc_record_spec_verify(armature::RequestMetrics* req_metrics, uint64_t* drafts_total,
                                  uint64_t* proposed_total, uint64_t* accepted_total, uint32_t proposed,
                                  uint32_t accepted) noexcept {
    if (proposed == 0u) return;
    const uint32_t acc = std::min<uint32_t>(accepted, proposed);
    if (req_metrics != nullptr) {
        req_metrics->spec_steps    += 1u;
        req_metrics->spec_proposed += proposed;
        req_metrics->spec_accepted += acc;
    }
    if (drafts_total != nullptr) *drafts_total += 1u;
    if (proposed_total != nullptr) *proposed_total += proposed;
    if (accepted_total != nullptr) *accepted_total += acc;
}

namespace detail {
inline std::atomic<int>& nc_w9_morph_spec_override_slot() noexcept {
    static std::atomic<int> slot{-1};
    return slot;
}
}  // namespace detail

// Wave 9 MorphSpecDrafter MTP-bypass & suffix-spec knob (default ON; STATOR_NO_NC_W9_MORPH_SPEC=1 disables;
// test override: -1 = env/default, 0 = off, 1 = on).
inline bool nc_w9_morph_spec_enabled() noexcept {
    const int ov = detail::nc_w9_morph_spec_override_slot().load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    const char* e = std::getenv("STATOR_NO_NC_W9_MORPH_SPEC");
    return !(e != nullptr && e[0] != '\0' && std::string_view(e) != "0");
}

inline void nc_set_w9_morph_spec_override_for_test(int mode) noexcept {
    detail::nc_w9_morph_spec_override_slot().store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

// Early-reject-safe bitmask of verify rows [0, min(rows, 64)) that carry a valid full-vocab greedy argmax.
// Early-rejected tail rows have `greedy_out[r] < 0` (`-1` written by `nc_argmax_f32` when `row >= *d_active_m`) and
// are masked out so `MorphSpecDrafter::observe_verify_greedy` never trains CTW on unevaluated rows.
inline uint64_t nc_valid_verify_row_mask(std::span<const int32_t> greedy_out, uint32_t rows) noexcept {
    const uint32_t cap  = static_cast<uint32_t>(std::min<size_t>({static_cast<size_t>(rows), greedy_out.size(), 64u}));
    uint64_t       mask = 0ULL;
    for (uint32_t r = 0u; r < cap; ++r) {
        if (greedy_out[r] >= 0) mask |= (1ULL << r);
    }
    return mask;
}

// Collects active stop token IDs for a request (matching `is_stop_token`: empty when `sp->ignore_eos` is true).
inline std::vector<int32_t> nc_collect_stop_ids(const armature::SamplingParams* sp, int32_t eos_id) {
    std::vector<int32_t> stops;
    if (sp == nullptr || !sp->ignore_eos) {
        if (eos_id >= 0) stops.push_back(eos_id);
        if (sp != nullptr) {
            for (int32_t s : sp->stop_token_ids) {
                if (std::find(stops.begin(), stops.end(), s) == stops.end()) stops.push_back(s);
            }
        }
    }
    return stops;
}

// Drafters a runtime A/B toggle may switch on: only the one the engine started with. MTP buffers and the MTP KV layer
// exist only under `--spec mtp`, so any other mode must never turn MTP on.
struct NcAbSpecFlags {
    bool mtp    = false;
    bool suffix = false;
};

constexpr NcAbSpecFlags nc_ab_spec_flags(bool spec_enabled, stator::SpecMode mode, bool has_mtp) noexcept {
    return {spec_enabled && mode == stator::SpecMode::Mtp && has_mtp,
            spec_enabled && mode == stator::SpecMode::SuffixOnly};
}

}  // namespace stator::nemochonk
