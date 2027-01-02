#pragma once

// include/stator/engine.hpp — Family-agnostic Engine, OpenAI/Prometheus & Suffix Automaton contracts.

#include "armature/engine.hpp"
#include "stator/types.hpp"

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace stator {

using GenerationRequest   = armature::GenerationRequest;
using TokenStreamEvent    = armature::TokenStreamEvent;
using TokenCallback       = armature::TokenCallback;
using LogprobEntry        = armature::LogprobEntry;
using PromptLogprobsResult = armature::PromptLogprobsResult;
using SlotStatus          = armature::SlotStatus;
using SuffixAutomaton     = armature::SuffixAutomaton;

struct PrometheusSnapshot {
    uint64_t requests_running         = 0;
    uint64_t requests_waiting         = 0;
    uint64_t prompt_tokens_total      = 0;
    uint64_t generation_tokens_total  = 0;
    uint64_t prefix_cache_hits_total  = 0;
    uint64_t prefix_cache_queries_tot = 0;

    bool     spec_enabled             = false;
    uint64_t spec_draft_tokens_total  = 0;
    uint64_t spec_accepted_total      = 0;
    uint64_t spec_drafts_total        = 0;

    uint64_t suffix_draft_tokens_tot  = 0;
    uint64_t suffix_accepted_tot      = 0;
    uint64_t ssd_cache_hits_total     = 0;
    uint64_t ssd_cache_read_bytes_tot = 0;
    double   ssd_cache_read_secs_tot  = 0.0;
    uint64_t kv_pages_used            = 0;
    uint64_t kv_pages_total           = 0;
    double   gpu_step_seconds_sum     = 0.0;
    uint64_t gpu_step_count           = 0;
    double   ple_gather_seconds       = -1.0;
};

struct ServerInfo {
    std::string model_id;
    std::string model_root;
    std::string system_fingerprint;
    std::string git_sha;
    std::string weight_tier;
    std::string draft_tier;
    std::string kv_dtype;
    std::string spec_mode;
    std::string model_family;
    std::string owned_by = "stator";
    uint32_t    bundle_format_version = 0;
    uint32_t    max_model_len  = 65536;
    uint32_t    max_num_seqs   = 16;
    uint32_t    prefill_chunk  = 4096;
    uint32_t    busy_chunk     = 2048;
    uint32_t    spec_max_k     = 7;
    uint32_t    tp_size        = 1;
    bool        ssd_cache_on   = false;
    bool        cuda_graphs_on = true;
    std::string auto_tune_json;  // raw JSON object for `/server_info` "auto_tune"; empty = omitted
};

struct AdaptiveSpecState {
    double   t1_ms_ema      = 10.0;
    double   row_slope_r    = 0.16;
    float    current_cut    = 0.50f;
    uint64_t samples        = 0;

    void update(uint32_t verify_rows, double verify_ms) noexcept;
    float recommended_cut(const SpecConfig& cfg) const noexcept;
};

class Engine {
public:
    virtual ~Engine() = default;

    static Status create(const EngineConfig& cfg, std::unique_ptr<Engine>* out);

    virtual ModelFamily family() const noexcept = 0;

    virtual Status start() = 0;
    virtual void   stop() = 0;
    virtual bool   is_ready() const noexcept = 0;

    virtual Status submit(GenerationRequest req, TokenCallback on_event) = 0;

    virtual Status eval_prompt_logprobs(const std::vector<int32_t>& prompt_tokens,
                                        uint32_t top_k,
                                        PromptLogprobsResult* out) = 0;

    virtual Status set_runtime_ab_flags(bool spec_enabled,
                                        bool head_screen_enabled,
                                        float cut_override) = 0;

    virtual PrometheusSnapshot      metrics_snapshot() const = 0;
    virtual std::vector<SlotStatus> slots_status() const = 0;
    virtual ServerInfo              server_info() const = 0;

    // Current values of the knobs `set_runtime_ab_flags` takes, so that an A/B check can restore them.
    virtual armature::RuntimeAbFlags runtime_ab_flags() const {
        armature::RuntimeAbFlags f;
        f.spec_enabled = metrics_snapshot().spec_enabled;
        return f;
    }

    // Optional engine-owned stores behind `/v1/corpus/*` and `/v1/cache/*`; nullptr = none.
    virtual armature::cache::MorphSessionCorpus*  morph_corpus() noexcept { return nullptr; }
    virtual armature::cache::CacheHandleRegistry* cache_handles() noexcept { return nullptr; }
};

} // namespace stator
