#pragma once

// include/stator/engine.hpp — Family-agnostic Engine, OpenAI/Prometheus & Suffix Automaton contracts.

#include "stator/types.hpp"

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace stator {

struct GenerationRequest {
    uint64_t             request_id     = 0;
    std::vector<int32_t> prompt_tokens;
    SamplingParams       sampling;
    std::string          json_schema;
    bool                 stream         = true;
    std::shared_ptr<std::atomic<bool>> cancel_flag;
};

struct TokenStreamEvent {
    std::vector<int32_t> token_ids;
    FinishReason         finish_reason = FinishReason::None;
    RequestMetrics       metrics;
    std::string          error_message;
};

using TokenCallback = std::function<void(const TokenStreamEvent&)>;

struct LogprobEntry {
    int32_t token_id = 0;
    float   logprob  = 0.0f;
    int32_t rank     = 0;
};

struct PromptLogprobsResult {
    std::vector<int32_t>                  prompt_token_ids;
    std::vector<std::vector<LogprobEntry>> rows;
    double                                 eval_ms = 0.0;
};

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

struct SlotStatus {
    uint32_t id             = 0;
    bool     is_processing  = false;
    uint32_t n_ctx          = 0;
    uint32_t prompt_tokens  = 0;
    uint32_t cached_tokens  = 0;
    uint32_t decoded_tokens = 0;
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
};

class SuffixAutomaton {
public:
    virtual ~SuffixAutomaton() = default;

    static std::unique_ptr<SuffixAutomaton> create(uint32_t min_ngram = 6,
                                                   uint32_t confident_match = 24,
                                                   uint32_t max_copy_k = 16,
                                                   uint32_t cooldown_steps = 16);

    virtual void reset() = 0;
    virtual void ingest(const int32_t* tokens, size_t count) = 0;
    virtual uint32_t propose(int32_t* out_draft_ids, uint32_t max_k) const = 0;
    virtual void record_outcome(uint32_t proposed, uint32_t accepted) = 0;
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
};

} // namespace stator
