#pragma once

// src/cache/scheduler.hpp — Continuous Batching Scheduler (`max_batch=16`, `busy_chunk=2048`),
// Request Lifecycle State Machine, Prefix Match & Async SSD Prefetch Scheduling,
// and Live Prometheus / Slot Telemetry for `stator-serve`.

#include "stator/engine.hpp"
#include "stator/kv_cache.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace stator::cache {

enum class SeqPhase : uint8_t {
    Idle       = 0,
    Waiting    = 1,
    Prefilling = 2,
    Decoding   = 3,
    Finished   = 4,
};

// Describes one prefill chunk scheduled for the current GPU step.
struct PrefillTask {
    uint32_t         slot_id        = 0;
    uint32_t         seq_id         = 0;
    uint64_t         request_id     = 0;
    SequenceKVState* kv_slot        = nullptr;
    const int32_t*   token_ids      = nullptr; // Full prompt token array
    uint32_t         prompt_len     = 0;
    uint32_t         chunk_start    = 0;       // Start token position (pos0)
    uint32_t         chunk_tokens   = 0;       // Number of tokens in this chunk (<= prefill_chunk / busy_chunk)
    bool             is_final_chunk = false;   // True when chunk_start + chunk_tokens == prompt_len
};

// Describes one active sequence scheduled for decode (or speculative verify) in the current GPU step.
struct DecodeTask {
    uint32_t         slot_id     = 0;
    uint32_t         seq_id      = 0;
    uint64_t         request_id  = 0;
    SequenceKVState* kv_slot     = nullptr;
    int32_t          last_token  = 0;
    uint32_t         pos0        = 0;
    SamplingParams   sampling{};
};

// Batch plan produced by `ContinuousBatchScheduler::schedule_next_step`.
struct SchedulerStepPlan {
    std::vector<PrefillTask> prefill_tasks;
    std::vector<DecodeTask>  decode_tasks;

    bool empty() const noexcept {
        return prefill_tasks.empty() && decode_tasks.empty();
    }
};

// Family-supplied scheduling parameters (the scheduler itself knows no family token ids or geometry).
struct SchedulerFamilyHooks {
    std::vector<int32_t> eos_token_ids;          // finish with FinishReason::Stop (unless ignore_eos / min_tokens)
    uint32_t             min_pass_rows      = 0; // never leave a non-final prefill remainder in [1, min_pass_rows)
    uint32_t             resume_granularity = 1; // non-final prefill chunks end on this absolute grid

    // Resume parameters from the family codec (nullable) plus the tokenizer's EOS ids.
    static SchedulerFamilyHooks from_codec(const RecurrentStateCodec* codec, std::vector<int32_t> eos_ids) {
        SchedulerFamilyHooks h{};
        h.eos_token_ids = std::move(eos_ids);
        if (codec != nullptr) {
            h.min_pass_rows      = codec->min_pass_rows();
            h.resume_granularity = std::max<uint32_t>(1u, codec->resume_granularity());
        }
        return h;
    }
};

class ContinuousBatchScheduler {
public:
    ContinuousBatchScheduler(const EngineConfig& cfg,
                             KVCacheManager& kv_mgr,
                             CudaStream& stream,
                             SchedulerFamilyHooks hooks = {});
    ~ContinuousBatchScheduler() = default;

    ContinuousBatchScheduler(const ContinuousBatchScheduler&) = delete;
    ContinuousBatchScheduler& operator=(const ContinuousBatchScheduler&) = delete;

    // Submit a new generation request into the waiting queue.
    Status enqueue(GenerationRequest req, TokenCallback on_event);

    // Admit waiting requests into free slots (running prefix cache lookup & SSD restore),
    // handle cancellations, and build the next continuous-batching step plan
    // (respecting `max_num_seqs=16`, `prefill_chunk=2048`, and `busy_chunk=2048` when decode slots are active).
    Status schedule_next_step(SchedulerStepPlan* out_plan);

    // Record completion of a prefill chunk (`chunk_tokens` processed).
    // When `chunk_start + chunk_tokens == prompt_len`, captures the prompt-boundary snapshot (via the KV manager's codec).
    // If `first_sampled_token >= 0`, immediately emits token 1 and transitions to Decoding (or finishes if max_tokens==1).
    Status complete_prefill_chunk(uint32_t slot_id,
                                  uint32_t chunk_tokens,
                                  int32_t first_sampled_token = -1);

    // Record newly accepted decode/verify tokens (1..16 tokens) for `slot_id`,
    // streaming SSE events and releasing the slot when EOS/stop/max_tokens is reached.
    Status commit_decode_tokens(uint32_t slot_id,
                                const int32_t* accepted_tokens,
                                uint32_t num_tokens,
                                uint32_t spec_proposed = 0,
                                uint32_t spec_accepted = 0,
                                bool from_suffix_automaton = false);

    // Record GPU step execution time for Prometheus telemetry.
    void record_gpu_step_time(double step_seconds) noexcept;

    // Live snapshots for `GET /metrics` and `GET /slots`.
    PrometheusSnapshot      metrics_snapshot() const;
    std::vector<SlotStatus> slots_status() const;

    uint32_t num_running() const noexcept;
    uint32_t num_waiting() const noexcept;
    bool     has_work() const noexcept;

private:
    struct ActiveSlot {
        uint32_t          slot_id        = 0;
        bool              occupied       = false;
        SeqPhase          phase          = SeqPhase::Idle;
        uint32_t          seq_id         = 0;
        GenerationRequest req{};
        TokenCallback     on_event{};
        SequenceKVState*  kv_slot        = nullptr;
        uint32_t          prefill_cursor = 0;
        int32_t           last_token     = 0;
        std::vector<int32_t> generated_tokens;
        RequestMetrics    metrics{};
        std::chrono::steady_clock::time_point t_admit{};
        std::chrono::steady_clock::time_point t_prefill_done{};
    };

    struct WaitingEntry {
        GenerationRequest req;
        TokenCallback     on_event;
    };

    bool is_stop_token(const SamplingParams& sp, int32_t tok, uint32_t cur_gen_len) const noexcept;
    void finish_slot_locked(ActiveSlot& s, FinishReason reason, const std::string& err_msg = "");

    EngineConfig         cfg_;
    KVCacheManager&      kv_mgr_;
    CudaStream&          stream_;
    SchedulerFamilyHooks hooks_;

    mutable std::mutex         mu_;
    std::vector<ActiveSlot>    slots_;
    std::deque<WaitingEntry>   waiting_queue_;
    uint32_t                   next_seq_id_ = 1;

    // Global Prometheus counters
    std::atomic<uint64_t> prompt_tokens_total_{0};
    std::atomic<uint64_t> generation_tokens_total_{0};
    std::atomic<uint64_t> prefix_cache_hits_total_{0};
    std::atomic<uint64_t> prefix_cache_queries_tot_{0};
    std::atomic<uint64_t> spec_draft_tokens_total_{0};
    std::atomic<uint64_t> spec_accepted_total_{0};
    std::atomic<uint64_t> spec_drafts_total_{0};
    std::atomic<uint64_t> suffix_draft_tokens_tot_{0};
    std::atomic<uint64_t> suffix_accepted_tot_{0};
    std::atomic<uint64_t> gpu_step_ns_sum_{0};
    std::atomic<uint64_t> gpu_step_count_{0};
};

} // namespace stator::cache
