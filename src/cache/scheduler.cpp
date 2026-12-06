// src/cache/scheduler.cpp — Continuous Batching Scheduler (`max_batch=16`, `busy_chunk=2048`),
// Request Lifecycle, Prefix Match & Async SSD Prefetch Scheduling, and Prometheus / Slots Telemetry.

#include "scheduler.hpp"

#include <algorithm>
#include <utility>

namespace stator::cache {

ContinuousBatchScheduler::ContinuousBatchScheduler(const EngineConfig& cfg,
                                                   KVCacheManager& kv_mgr,
                                                   CudaStream& stream,
                                                   SchedulerFamilyHooks hooks)
    : cfg_(cfg), kv_mgr_(kv_mgr), stream_(stream), hooks_(std::move(hooks)) {
    hooks_.resume_granularity = std::max<uint32_t>(1u, hooks_.resume_granularity);
    uint32_t max_seqs = std::max<uint32_t>(1u, cfg_.max_num_seqs);
    slots_.resize(max_seqs);
    for (uint32_t i = 0; i < max_seqs; ++i) {
        slots_[i].slot_id = i;
    }
}

Status ContinuousBatchScheduler::enqueue(GenerationRequest req, TokenCallback on_event) {
    if (req.prompt_tokens.empty()) {
        return Status::Err(ErrorCode::InvalidArgument, "enqueue: prompt_tokens cannot be empty");
    }
    if (req.prompt_tokens.size() > cfg_.max_model_len) {
        return Status::Err(ErrorCode::ContextOverflow, "enqueue: prompt_tokens exceeds max_model_len");
    }

    std::lock_guard<std::mutex> lock(mu_);
    waiting_queue_.push_back(WaitingEntry{std::move(req), std::move(on_event)});
    return Status::Ok();
}

Status ContinuousBatchScheduler::schedule_next_step(SchedulerStepPlan* out_plan) {
    if (out_plan == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "schedule_next_step: out_plan is null");
    }
    out_plan->prefill_tasks.clear();
    out_plan->decode_tasks.clear();

    struct PendingCallback {
        TokenCallback    cb;
        TokenStreamEvent ev;
    };
    std::vector<PendingCallback> callbacks_to_fire;

    {
        std::lock_guard<std::mutex> lock(mu_);

        // 1. Check active slots for external cancellation
        for (auto& s : slots_) {
            if (!s.occupied) continue;
            if (s.req.cancel_flag && s.req.cancel_flag->load(std::memory_order_relaxed)) {
                TokenCallback cb = std::move(s.on_event);
                RequestMetrics m = s.metrics;
                finish_slot_locked(s, FinishReason::Cancelled);
                if (cb) {
                    TokenStreamEvent ev{};
                    ev.finish_reason = FinishReason::Cancelled;
                    ev.metrics       = m;
                    callbacks_to_fire.push_back(PendingCallback{std::move(cb), std::move(ev)});
                }
            }
        }

        // 2. Admit waiting requests into free slots
        for (auto& s : slots_) {
            if (s.occupied) continue;
            while (!waiting_queue_.empty()) {
                WaitingEntry we = std::move(waiting_queue_.front());
                waiting_queue_.pop_front();

                if (we.req.cancel_flag && we.req.cancel_flag->load(std::memory_order_relaxed)) {
                    if (we.on_event) {
                        TokenStreamEvent ev{};
                        ev.finish_reason = FinishReason::Cancelled;
                        callbacks_to_fire.push_back(PendingCallback{std::move(we.on_event), std::move(ev)});
                    }
                    continue;
                }

                uint32_t seq_id = next_seq_id_++;
                SequenceKVState* kv_slot = nullptr;
                Status st = kv_mgr_.acquire_slot(seq_id, &kv_slot);
                if (!st.ok()) {
                    // Put back at front of queue if KV slots busy
                    waiting_queue_.push_front(std::move(we));
                    break;
                }

                uint32_t prompt_len = static_cast<uint32_t>(we.req.prompt_tokens.size());
                PrefixMatch match{};
                if (cfg_.enable_prefix_cache) {
                    prefix_cache_queries_tot_.fetch_add(1, std::memory_order_relaxed);
                    Status lst = kv_mgr_.lookup_and_restore(
                        *kv_slot, stream_, we.req.prompt_tokens.data(), prompt_len, &match);
                    if (lst.ok() && match.matched_tokens > 0) {
                        prefix_cache_hits_total_.fetch_add(1, std::memory_order_relaxed);
                    } else {
                        match = PrefixMatch{};
                    }
                }

                s.occupied       = true;
                s.phase          = SeqPhase::Prefilling;
                s.seq_id         = seq_id;
                s.req            = std::move(we.req);
                s.on_event       = std::move(we.on_event);
                s.kv_slot        = kv_slot;
                s.prefill_cursor = match.matched_tokens;
                s.last_token     = s.req.prompt_tokens.back();
                s.generated_tokens.clear();
                s.metrics                   = RequestMetrics{};
                s.metrics.prompt_tokens     = prompt_len;
                s.metrics.cached_tokens     = match.matched_tokens;
                s.metrics.ssd_load_ms       = match.ssd_load_ms;
                s.metrics.ssd_read_bytes    = match.ssd_read_bytes;
                s.t_admit                   = std::chrono::steady_clock::now();
                s.t_prefill_done            = s.t_admit;

                prompt_tokens_total_.fetch_add(prompt_len, std::memory_order_relaxed);
                break;
            }
        }

        // 3. Schedule active decode tasks
        for (auto& s : slots_) {
            if (!s.occupied || s.phase != SeqPhase::Decoding) continue;

            if (s.req.sampling.max_tokens == 0) {
                TokenCallback cb = std::move(s.on_event);
                RequestMetrics m = s.metrics;
                finish_slot_locked(s, FinishReason::Length);
                if (cb) {
                    TokenStreamEvent ev{};
                    ev.finish_reason = FinishReason::Length;
                    ev.metrics       = m;
                    callbacks_to_fire.push_back(PendingCallback{std::move(cb), std::move(ev)});
                }
                continue;
            }

            Status cap_st = kv_mgr_.ensure_capacity(*s.kv_slot, s.kv_slot->seq_len + 1u);
            if (!cap_st.ok()) {
                TokenCallback cb = std::move(s.on_event);
                RequestMetrics m = s.metrics;
                finish_slot_locked(s, FinishReason::Error, cap_st.message);
                if (cb) {
                    TokenStreamEvent ev{};
                    ev.finish_reason = FinishReason::Error;
                    ev.metrics       = m;
                    ev.error_message = cap_st.message;
                    callbacks_to_fire.push_back(PendingCallback{std::move(cb), std::move(ev)});
                }
                continue;
            }

            DecodeTask dt{};
            dt.slot_id    = s.slot_id;
            dt.seq_id     = s.seq_id;
            dt.request_id = s.req.request_id;
            dt.kv_slot    = s.kv_slot;
            dt.last_token = s.last_token;
            dt.pos0       = s.kv_slot->seq_len;
            dt.sampling   = s.req.sampling;
            out_plan->decode_tasks.push_back(dt);
        }

        // 4. Schedule chunked prefill tasks
        // When decode tasks are active (`!decode_tasks.empty()`), bound total prefill tokens per step
        // to `busy_chunk` (default 2048); otherwise allow up to `prefill_chunk` (default 2048) per slot.
        const bool     is_busy = !out_plan->decode_tasks.empty();
        const uint32_t max_chunk_per_slot = std::max<uint32_t>(1u, is_busy ? cfg_.busy_chunk : cfg_.prefill_chunk);
        uint32_t       remaining_busy_budget = is_busy ? max_chunk_per_slot : UINT32_MAX;

        for (auto& s : slots_) {
            if (!s.occupied || s.phase != SeqPhase::Prefilling) continue;
            if (remaining_busy_budget == 0) break;

            uint32_t prompt_len = static_cast<uint32_t>(s.req.prompt_tokens.size());
            uint32_t rem = (prompt_len > s.prefill_cursor) ? (prompt_len - s.prefill_cursor) : 0u;
            if (rem == 0) continue;

            uint32_t chunk = std::min({rem, max_chunk_per_slot, remaining_busy_budget});
            if (rem > chunk) {
                // Non-final chunks end on the family's absolute resume grid (e.g. 64-token DeltaNet chunks).
                const uint32_t g = hooks_.resume_granularity;
                if (g > 1u) {
                    const uint32_t end_g = ((s.prefill_cursor + chunk) / g) * g;
                    if (end_g > s.prefill_cursor) chunk = end_g - s.prefill_cursor;
                }
                // Never leave a remainder in [1, min_pass_rows - 1] on a non-final chunk.
                const uint32_t mp = hooks_.min_pass_rows;
                if (mp > 0 && (rem - chunk) < mp && chunk > mp) {
                    const uint32_t adjust = mp - (rem - chunk);
                    if (chunk > adjust) chunk -= adjust;
                }
            }

            Status cap_st = kv_mgr_.ensure_capacity(*s.kv_slot, s.prefill_cursor + chunk);
            if (!cap_st.ok()) {
                TokenCallback cb = std::move(s.on_event);
                RequestMetrics m = s.metrics;
                finish_slot_locked(s, FinishReason::Error, cap_st.message);
                if (cb) {
                    TokenStreamEvent ev{};
                    ev.finish_reason = FinishReason::Error;
                    ev.metrics       = m;
                    ev.error_message = cap_st.message;
                    callbacks_to_fire.push_back(PendingCallback{std::move(cb), std::move(ev)});
                }
                continue;
            }

            PrefillTask pt{};
            pt.slot_id        = s.slot_id;
            pt.seq_id         = s.seq_id;
            pt.request_id     = s.req.request_id;
            pt.kv_slot        = s.kv_slot;
            pt.token_ids      = s.req.prompt_tokens.data();
            pt.prompt_len     = prompt_len;
            pt.chunk_start    = s.prefill_cursor;
            pt.chunk_tokens   = chunk;
            pt.is_final_chunk = ((s.prefill_cursor + chunk) == prompt_len);
            out_plan->prefill_tasks.push_back(pt);

            if (is_busy) {
                remaining_busy_budget = (remaining_busy_budget >= chunk)
                                            ? (remaining_busy_budget - chunk)
                                            : 0u;
            }
        }
    }

    for (auto& pc : callbacks_to_fire) {
        pc.cb(pc.ev);
    }
    return Status::Ok();
}

Status ContinuousBatchScheduler::complete_prefill_chunk(uint32_t slot_id,
                                                        uint32_t chunk_tokens,
                                                        int32_t first_sampled_token) {
    bool finished_prefill = false;
    TokenCallback zero_max_cb;
    TokenStreamEvent zero_max_ev{};

    {
        std::lock_guard<std::mutex> lock(mu_);
        if (slot_id >= slots_.size() || !slots_[slot_id].occupied ||
            slots_[slot_id].phase != SeqPhase::Prefilling) {
            return Status::Err(ErrorCode::InvalidArgument, "complete_prefill_chunk: slot not prefilling");
        }

        ActiveSlot& s = slots_[slot_id];
        uint32_t prompt_len = static_cast<uint32_t>(s.req.prompt_tokens.size());
        s.prefill_cursor = std::min(prompt_len, s.prefill_cursor + chunk_tokens);
        s.kv_slot->seq_len = s.prefill_cursor;

        if (s.prefill_cursor >= prompt_len) {
            s.t_prefill_done = std::chrono::steady_clock::now();
            s.metrics.prompt_ms = std::chrono::duration<double, std::milli>(
                s.t_prefill_done - s.t_admit).count();

            if (cfg_.enable_prefix_cache) {
                (void)kv_mgr_.capture_prompt_snapshot(
                    *s.kv_slot, stream_, s.req.prompt_tokens.data(), prompt_len);
            }

            s.phase = SeqPhase::Decoding;
            finished_prefill = true;

            if (s.req.sampling.max_tokens == 0) {
                zero_max_cb = std::move(s.on_event);
                zero_max_ev.finish_reason = FinishReason::Length;
                zero_max_ev.metrics = s.metrics;
                finish_slot_locked(s, FinishReason::Length);
            }
        }
    }

    if (zero_max_cb) {
        zero_max_cb(zero_max_ev);
        return Status::Ok();
    }

    if (finished_prefill && first_sampled_token >= 0) {
        return commit_decode_tokens(slot_id, &first_sampled_token, 1);
    }
    return Status::Ok();
}

Status ContinuousBatchScheduler::commit_decode_tokens(uint32_t slot_id,
                                                      const int32_t* accepted_tokens,
                                                      uint32_t num_tokens,
                                                      uint32_t spec_proposed,
                                                      uint32_t spec_accepted,
                                                      bool from_suffix_automaton) {
    if (accepted_tokens == nullptr || num_tokens == 0) {
        return Status::Err(ErrorCode::InvalidArgument, "commit_decode_tokens: empty token burst");
    }

    TokenCallback cb_to_call;
    TokenStreamEvent ev{};

    {
        std::lock_guard<std::mutex> lock(mu_);
        if (slot_id >= slots_.size() || !slots_[slot_id].occupied ||
            slots_[slot_id].phase != SeqPhase::Decoding) {
            return Status::Err(ErrorCode::InvalidArgument, "commit_decode_tokens: slot not decoding");
        }

        ActiveSlot& s = slots_[slot_id];

        if (spec_proposed > 0) {
            s.metrics.spec_proposed += spec_proposed;
            s.metrics.spec_accepted += spec_accepted;
            s.metrics.spec_steps    += 1;

            spec_draft_tokens_total_.fetch_add(spec_proposed, std::memory_order_relaxed);
            spec_accepted_total_.fetch_add(spec_accepted, std::memory_order_relaxed);
            spec_drafts_total_.fetch_add(1, std::memory_order_relaxed);
            if (from_suffix_automaton) {
                suffix_draft_tokens_tot_.fetch_add(spec_proposed, std::memory_order_relaxed);
                suffix_accepted_tot_.fetch_add(spec_accepted, std::memory_order_relaxed);
            }
        }

        FinishReason finish = FinishReason::None;
        for (uint32_t i = 0; i < num_tokens; ++i) {
            int32_t tok = accepted_tokens[i];
            uint32_t next_gen_len = s.metrics.completion_tokens + 1u;

            if (is_stop_token(s.req.sampling, tok, next_gen_len)) {
                s.generated_tokens.push_back(tok);
                s.last_token = tok;
                s.metrics.completion_tokens = next_gen_len;
                ev.token_ids.push_back(tok);
                generation_tokens_total_.fetch_add(1, std::memory_order_relaxed);
                finish = FinishReason::Stop;
                break;
            }

            s.generated_tokens.push_back(tok);
            s.last_token = tok;
            s.metrics.completion_tokens = next_gen_len;
            ev.token_ids.push_back(tok);
            generation_tokens_total_.fetch_add(1, std::memory_order_relaxed);

            if (s.metrics.completion_tokens >= s.req.sampling.max_tokens) {
                finish = FinishReason::Length;
                break;
            }
            if ((s.metrics.prompt_tokens + s.metrics.completion_tokens) >= cfg_.max_model_len) {
                finish = FinishReason::Length;
                break;
            }
        }

        // Advance KV sequence length if caller hasn't already bumped via commit_open
        uint32_t expected_kv_len = s.metrics.prompt_tokens + s.metrics.completion_tokens;
        if (s.kv_slot != nullptr && s.kv_slot->seq_len < expected_kv_len) {
            s.kv_slot->seq_len = expected_kv_len;
        }

        auto now = std::chrono::steady_clock::now();
        s.metrics.decode_ms = std::chrono::duration<double, std::milli>(
            now - s.t_prefill_done).count();

        ev.finish_reason = finish;
        cb_to_call       = s.on_event;

        if (finish != FinishReason::None) {
            ev.metrics = s.metrics;
            cb_to_call = std::move(s.on_event);
            finish_slot_locked(s, finish);
        }
    }

    if (cb_to_call) {
        cb_to_call(ev);
    }
    return Status::Ok();
}

void ContinuousBatchScheduler::record_gpu_step_time(double step_seconds) noexcept {
    if (step_seconds > 0.0) {
        uint64_t ns = static_cast<uint64_t>(step_seconds * 1e9);
        gpu_step_ns_sum_.fetch_add(ns, std::memory_order_relaxed);
    }
    gpu_step_count_.fetch_add(1, std::memory_order_relaxed);
}

PrometheusSnapshot ContinuousBatchScheduler::metrics_snapshot() const {
    PrometheusSnapshot snap{};
    {
        std::lock_guard<std::mutex> lock(mu_);
        uint64_t running = 0;
        for (const auto& s : slots_) {
            if (s.occupied) ++running;
        }
        snap.requests_running = running;
        snap.requests_waiting = static_cast<uint64_t>(waiting_queue_.size());
    }

    snap.prompt_tokens_total      = prompt_tokens_total_.load(std::memory_order_relaxed);
    snap.generation_tokens_total  = generation_tokens_total_.load(std::memory_order_relaxed);
    snap.prefix_cache_hits_total  = prefix_cache_hits_total_.load(std::memory_order_relaxed);
    snap.prefix_cache_queries_tot = prefix_cache_queries_tot_.load(std::memory_order_relaxed);

    snap.spec_enabled             = (cfg_.spec.mode != SpecMode::Off);
    snap.spec_draft_tokens_total  = spec_draft_tokens_total_.load(std::memory_order_relaxed);
    snap.spec_accepted_total      = spec_accepted_total_.load(std::memory_order_relaxed);
    snap.spec_drafts_total        = spec_drafts_total_.load(std::memory_order_relaxed);

    snap.suffix_draft_tokens_tot  = suffix_draft_tokens_tot_.load(std::memory_order_relaxed);
    snap.suffix_accepted_tot      = suffix_accepted_tot_.load(std::memory_order_relaxed);

    snap.ssd_cache_hits_total     = kv_mgr_.ssd_hits_total();
    snap.ssd_cache_read_bytes_tot = kv_mgr_.ssd_read_bytes_total();
    snap.ssd_cache_read_secs_tot  = kv_mgr_.ssd_read_seconds_total();
    snap.kv_pages_used            = kv_mgr_.pages_used();
    snap.kv_pages_total           = kv_mgr_.pages_total();
    snap.gpu_step_seconds_sum     = static_cast<double>(gpu_step_ns_sum_.load(std::memory_order_relaxed)) * 1e-9;
    snap.gpu_step_count           = gpu_step_count_.load(std::memory_order_relaxed);
    return snap;
}

std::vector<SlotStatus> ContinuousBatchScheduler::slots_status() const {
    std::lock_guard<std::mutex> lock(mu_);
    std::vector<SlotStatus> out;
    out.reserve(slots_.size());
    for (const auto& s : slots_) {
        SlotStatus st{};
        st.id             = s.slot_id;
        st.is_processing  = s.occupied;
        st.n_ctx          = cfg_.max_model_len;
        st.prompt_tokens  = s.occupied ? s.metrics.prompt_tokens : 0u;
        st.cached_tokens  = s.occupied ? s.metrics.cached_tokens : 0u;
        st.decoded_tokens = s.occupied ? s.metrics.completion_tokens : 0u;
        out.push_back(st);
    }
    return out;
}

uint32_t ContinuousBatchScheduler::num_running() const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    uint32_t cnt = 0;
    for (const auto& s : slots_) {
        if (s.occupied) ++cnt;
    }
    return cnt;
}

uint32_t ContinuousBatchScheduler::num_waiting() const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    return static_cast<uint32_t>(waiting_queue_.size());
}

bool ContinuousBatchScheduler::has_work() const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    if (!waiting_queue_.empty()) return true;
    for (const auto& s : slots_) {
        if (s.occupied) return true;
    }
    return false;
}

bool ContinuousBatchScheduler::is_stop_token(const SamplingParams& sp,
                                             int32_t tok,
                                             uint32_t cur_gen_len) const noexcept {
    if (sp.ignore_eos || cur_gen_len < sp.min_tokens) {
        return false;
    }
    for (int32_t eos_id : hooks_.eos_token_ids) {
        if (tok == eos_id) return true;
    }
    for (int32_t stop_id : sp.stop_token_ids) {
        if (tok == stop_id) return true;
    }
    return false;
}

void ContinuousBatchScheduler::finish_slot_locked(ActiveSlot& s,
                                                  FinishReason reason,
                                                  const std::string& err_msg) {
    (void)reason;
    (void)err_msg;
    if (s.seq_id != 0) {
        kv_mgr_.release_slot(s.seq_id);
    }
    s.occupied       = false;
    s.phase          = SeqPhase::Idle;
    s.seq_id         = 0;
    s.kv_slot        = nullptr;
    s.prefill_cursor = 0;
    s.last_token     = 0;
    s.generated_tokens.clear();
    s.on_event       = nullptr;
}

} // namespace stator::cache
