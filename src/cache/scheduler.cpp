// src/cache/scheduler.cpp — stator adapter over `armature::cache::ContinuousBatchScheduler`.
//
// armature owns request lifecycle, chunked prefill (decode priority, busy_chunk cap, resume-grid / min_pass_rows
// chunk shaping), stop handling, callbacks-after-unlock and metrics. This file supplies:
//   * `SchedulerKVBackend` over stator's `KVCacheManager` (logical `seq_id` -> `SequenceKVState*`);
//   * stator `EngineConfig` / `SchedulerFamilyHooks` -> armature config / `SchedulerHooks::simple(...)`;
//   * stator task / metrics types (re-attaching `kv_slot` to every task).
//
// Lock order is always armature scheduler mutex -> `map_mu`; `map_mu` is never held across a call into
// `KVCacheManager` or back into the scheduler.

#include "scheduler.hpp"

#include <mutex>
#include <unordered_map>

namespace stator::cache {

namespace {

// Exhaustive on purpose (`-Wswitch` + `-Werror`): a new stator SpecMode must be mapped here.
armature::SpecMode to_armature_spec_mode(SpecMode m) noexcept {
    switch (m) {
        case SpecMode::Off:        return armature::SpecMode::Off;
        case SpecMode::SuffixOnly: return armature::SpecMode::SuffixOnly;
        case SpecMode::DSpark:     return armature::SpecMode::DSpark;
        case SpecMode::Cascade:    return armature::SpecMode::Cascade;
        case SpecMode::Mtp:        return armature::SpecMode::Mtp;
        case SpecMode::DFlash:     return armature::SpecMode::DFlash;
        case SpecMode::SoloSpec:   return armature::SpecMode::SoloSpec;
    }
    return armature::SpecMode::Off;
}

// Only the fields the scheduler reads are mapped (limits, prefix-cache switch, rows-exact, spec on/off).
armature::EngineConfig to_armature_config(const EngineConfig& c) {
    armature::EngineConfig a;
    a.max_model_len         = c.max_model_len;
    a.max_num_seqs          = c.max_num_seqs;
    a.prefill_chunk         = c.prefill_chunk;
    a.busy_chunk            = c.busy_chunk;
    a.kv_page_tokens        = c.kv_page_tokens;
    a.enable_prefix_cache   = c.enable_prefix_cache;
    a.enable_ring_snapshots = c.enable_ring_snapshots;
    a.strict_rows_exact     = c.strict_rows_exact;
    a.spec.mode             = to_armature_spec_mode(c.spec.mode);
    return a;
}

armature::cache::SchedulerHooks to_armature_hooks(SchedulerFamilyHooks h) {
    // `simple`: FCFS chunked prefill, snapshot captured at prefill end (stator's historical policy).
    return armature::cache::SchedulerHooks::simple(std::move(h.eos_token_ids), h.min_pass_rows,
                                                   h.resume_granularity);
}

} // namespace

struct ContinuousBatchScheduler::Impl final : armature::cache::SchedulerKVBackend {
    Impl(const EngineConfig& cfg, KVCacheManager& m, CudaStream& s, SchedulerFamilyHooks hooks)
        : mgr(m), stream(s), sched(to_armature_config(cfg), *this, to_armature_hooks(std::move(hooks))) {}

    SequenceKVState* find(uint32_t seq_id) const {
        std::lock_guard<std::mutex> lk(map_mu);
        const auto it = slots.find(seq_id);
        return it == slots.end() ? nullptr : it->second;
    }

    // ---- armature::cache::SchedulerKVBackend ------------------------------------------------------------
    Status acquire_slot(uint32_t seq_id) override {
        SequenceKVState* s = nullptr;
        Status st = mgr.acquire_slot(seq_id, &s);
        if (st.ok() && s != nullptr) {
            std::lock_guard<std::mutex> lk(map_mu);
            slots[seq_id] = s;
        }
        return st;
    }

    void release_slot(uint32_t seq_id) override {
        mgr.release_slot(seq_id);
        std::lock_guard<std::mutex> lk(map_mu);
        slots.erase(seq_id);
    }

    Status lookup_and_restore(uint32_t seq_id,
                              const int32_t* token_ids,
                              uint32_t num_tokens,
                              armature::cache::SchedulerPrefixMatch* out) override {
        SequenceKVState* s = find(seq_id);
        if (s == nullptr) return Status::Err(ErrorCode::InvalidArgument, "lookup_and_restore: unknown seq_id");
        PrefixMatch m{};
        Status st = mgr.lookup_and_restore(*s, stream, token_ids, num_tokens, &m);
        if (!st.ok()) return st;
        out->matched_tokens  = m.matched_tokens;
        out->has_draft_state = false; // stator's codec contract carries no speculative-draft state
        out->ssd_load_ms     = m.ssd_load_ms;
        out->ssd_read_bytes  = m.ssd_read_bytes;
        return Status::Ok();
    }

    Status ensure_capacity(uint32_t seq_id, uint32_t target_len) override {
        SequenceKVState* s = find(seq_id);
        if (s == nullptr) return Status::Err(ErrorCode::InvalidArgument, "ensure_capacity: unknown seq_id");
        return mgr.ensure_capacity(*s, target_len);
    }

    void set_seq_len(uint32_t seq_id, uint32_t len) override {
        if (SequenceKVState* s = find(seq_id)) s->seq_len = len;
    }

    Status capture_prompt_snapshot(uint32_t seq_id,
                                   const int32_t* token_ids,
                                   uint32_t prompt_len,
                                   bool /*draft_state_valid*/) override {
        SequenceKVState* s = find(seq_id);
        if (s == nullptr) return Status::Err(ErrorCode::InvalidArgument, "capture_prompt_snapshot: unknown seq_id");
        return mgr.capture_prompt_snapshot(*s, stream, token_ids, prompt_len);
    }

    uint32_t pages_used() const noexcept override { return mgr.pages_used(); }
    uint32_t pages_total() const noexcept override { return mgr.pages_total(); }
    uint32_t pages_free() const noexcept override {
        const uint32_t total = mgr.pages_total();
        const uint32_t used  = mgr.pages_used();
        return total > used ? total - used : 0u;
    }
    uint64_t ssd_hits_total() const noexcept override { return mgr.ssd_hits_total(); }
    uint64_t ssd_read_bytes_total() const noexcept override { return mgr.ssd_read_bytes_total(); }
    double   ssd_read_seconds_total() const noexcept override { return mgr.ssd_read_seconds_total(); }

    KVCacheManager& mgr;
    CudaStream&     stream;

    mutable std::mutex                              map_mu;
    std::unordered_map<uint32_t, SequenceKVState*>  slots;

    // Declared last: destroyed first, before the backend state it references.
    armature::cache::ContinuousBatchScheduler sched;
};

ContinuousBatchScheduler::ContinuousBatchScheduler(const EngineConfig& cfg,
                                                   KVCacheManager& kv_mgr,
                                                   CudaStream& stream,
                                                   SchedulerFamilyHooks hooks)
    : impl_(std::make_unique<Impl>(cfg, kv_mgr, stream, std::move(hooks))) {}

ContinuousBatchScheduler::~ContinuousBatchScheduler() = default;

Status ContinuousBatchScheduler::enqueue(GenerationRequest req, TokenCallback on_event) {
    return impl_->sched.enqueue(std::move(req), std::move(on_event));
}

Status ContinuousBatchScheduler::schedule_next_step(SchedulerStepPlan* out_plan) {
    if (out_plan == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "schedule_next_step: out_plan is null");
    }
    out_plan->prefill_tasks.clear();
    out_plan->decode_tasks.clear();

    armature::cache::SchedulerStepPlan ap;
    Status st = impl_->sched.schedule_next_step(&ap);
    if (!st.ok()) return st;

    out_plan->prefill_tasks.reserve(ap.prefill_tasks.size());
    for (const auto& t : ap.prefill_tasks) {
        PrefillTask pt{};
        pt.slot_id        = t.slot_id;
        pt.seq_id         = t.seq_id;
        pt.request_id     = t.request_id;
        pt.kv_slot        = impl_->find(t.seq_id);
        pt.token_ids      = t.token_ids;
        pt.prompt_len     = t.prompt_len;
        pt.chunk_start    = t.chunk_start;
        pt.chunk_tokens   = t.chunk_tokens;
        pt.is_final_chunk = t.is_final_chunk;
        out_plan->prefill_tasks.push_back(pt);
    }
    out_plan->decode_tasks.reserve(ap.decode_tasks.size());
    for (const auto& t : ap.decode_tasks) {
        DecodeTask dt{};
        dt.slot_id    = t.slot_id;
        dt.seq_id     = t.seq_id;
        dt.request_id = t.request_id;
        dt.kv_slot    = impl_->find(t.seq_id);
        dt.last_token = t.last_token;
        dt.pos0       = t.pos0;
        dt.sampling   = t.sampling;
        out_plan->decode_tasks.push_back(std::move(dt));
    }
    return Status::Ok();
}

Status ContinuousBatchScheduler::complete_prefill_chunk(uint32_t slot_id,
                                                        uint32_t chunk_tokens,
                                                        int32_t first_sampled_token) {
    return impl_->sched.complete_prefill_chunk(slot_id, chunk_tokens, first_sampled_token);
}

Status ContinuousBatchScheduler::commit_decode_tokens(uint32_t slot_id,
                                                      const int32_t* accepted_tokens,
                                                      uint32_t num_tokens,
                                                      uint32_t spec_proposed,
                                                      uint32_t spec_accepted,
                                                      bool from_suffix_automaton) {
    return impl_->sched.commit_decode_tokens(slot_id, accepted_tokens, num_tokens, spec_proposed, spec_accepted,
                                             from_suffix_automaton);
}

void ContinuousBatchScheduler::record_gpu_step_time(double step_seconds) noexcept {
    impl_->sched.record_gpu_step_time(step_seconds);
}

PrometheusSnapshot ContinuousBatchScheduler::metrics_snapshot() const {
    const armature::PrometheusSnapshot a = impl_->sched.metrics_snapshot();
    PrometheusSnapshot snap{};
    snap.requests_running         = a.requests_running;
    snap.requests_waiting         = a.requests_waiting;
    snap.prompt_tokens_total      = a.prompt_tokens_total;
    snap.generation_tokens_total  = a.generation_tokens_total;
    snap.prefix_cache_hits_total  = a.prefix_cache_hits_total;
    snap.prefix_cache_queries_tot = a.prefix_cache_queries_tot;
    snap.spec_enabled             = a.spec_enabled;
    snap.spec_draft_tokens_total  = a.spec_draft_tokens_total;
    snap.spec_accepted_total      = a.spec_accepted_total;
    snap.spec_drafts_total        = a.spec_drafts_total;
    snap.suffix_draft_tokens_tot  = a.suffix_draft_tokens_tot;
    snap.suffix_accepted_tot      = a.suffix_accepted_tot;
    snap.ssd_cache_hits_total     = a.ssd_cache_hits_total;
    snap.ssd_cache_read_bytes_tot = a.ssd_cache_read_bytes_tot;
    snap.ssd_cache_read_secs_tot  = a.ssd_cache_read_secs_tot;
    snap.kv_pages_used            = a.kv_pages_used;
    snap.kv_pages_total           = a.kv_pages_total;
    snap.gpu_step_seconds_sum     = a.gpu_step_seconds_sum;
    snap.gpu_step_count           = a.gpu_step_count;
    snap.ple_gather_seconds       = a.ple_gather_seconds;
    return snap;
}

std::vector<SlotStatus> ContinuousBatchScheduler::slots_status() const {
    return impl_->sched.slots_status();
}

uint32_t ContinuousBatchScheduler::num_running() const noexcept { return impl_->sched.num_running(); }
uint32_t ContinuousBatchScheduler::num_waiting() const noexcept { return impl_->sched.num_waiting(); }
bool     ContinuousBatchScheduler::has_work() const noexcept { return impl_->sched.has_work(); }

} // namespace stator::cache
