// src/models/qwen4/qwen4_batch_decode.cpp — Qwen4BatchDecodeRunner (pure C++20 host translation unit; no CUDA headers).

#include "models/qwen4/qwen4_batch_decode.hpp"
#include "models/qwen4/kernels/qw4_graph_ctrl.cuh"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <string>

#if !defined(STATOR_HAS_CUDA)
#  if defined(__has_include)
#    if __has_include(<cuda_runtime.h>)
#      define STATOR_HAS_CUDA 1
#    endif
#  endif
#endif
#if !defined(STATOR_HAS_CUDA)
#  define STATOR_HAS_CUDA 0
#endif

#if STATOR_HAS_CUDA
#  include <cuda_runtime.h>
#endif

namespace stator::qwen4 {

namespace {
// -1: not read yet, 0: STATOR_NO_V20_BATCH_DECODE_V2 set (rollback), 1: V2 kernels enabled.
std::atomic<int> g_v20_batch_v2_state{-1};
} // namespace

void qw4_batch_decode_v2_refresh_env() noexcept {
    g_v20_batch_v2_state.store(qw4_batch_env_flag_set("STATOR_NO_V20_BATCH_DECODE_V2") ? 0 : 1,
                               std::memory_order_relaxed);
}

bool qw4_batch_decode_v2_enabled() noexcept {
    int s = g_v20_batch_v2_state.load(std::memory_order_relaxed);
    if (s < 0) {
        qw4_batch_decode_v2_refresh_env();
        s = g_v20_batch_v2_state.load(std::memory_order_relaxed);
    }
    return s == 1;
}

bool Qwen4BatchDecodeRunner::batch_decode_enabled() noexcept {
    return !qw4_batch_env_flag_set("STATOR_NO_V03_BATCH_DECODE");
}

bool Qwen4BatchDecodeRunner::graphs_enabled() noexcept {
    return batch_decode_enabled() && !qw4_batch_env_flag_set("STATOR_NO_V02_GRAPHS");
}

uint16_t Qwen4BatchDecodeRunner::bucket_of(uint32_t active_count) noexcept {
    if (active_count == 0u) return 0;
    return batch_bucket_of(active_count);
}

GraphKey Qwen4BatchDecodeRunner::make_key(uint32_t active_count, uint8_t spec_mode, uint8_t flags) noexcept {
    GraphKey k;
    k.step_kind    = kBatchDecodeStepKind;
    k.rows         = 1;
    k.batch_bucket = bucket_of(active_count);
    k.spec_mode    = spec_mode;
    k.flags        = flags;
    return k;
}

Status Qwen4BatchDecodeRunner::init(CudaDevice& device) {
    Status st = device.alloc_device(sizeof(Qw4BatchCtrl), 256, &ctrl_dev_);
    if (!st.ok()) return st;
    st = device.alloc_pinned_mapped(uint64_t(kStagingSlots) * sizeof(Qw4BatchCtrl), &staging_);
    if (!st.ok()) return st;
    if (staging_.host_ptr == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "Qwen4BatchDecodeRunner: pinned staging has no host pointer");
    }
    host_ctrl_ = Qw4BatchCtrl{};
    slot_event_.fill(0);
    slot_used_       = 0;
    next_slot_       = 0;
    graph_captures_  = 0;
    graph_replays_   = 0;
    eager_steps_     = 0;
    rollback_steps_  = 0;
    inited_          = true;
    qw4_batch_decode_v2_refresh_env();
    return Status::Ok();
}

const Qw4BatchCtrl* Qwen4BatchDecodeRunner::device_ctrl() const noexcept {
    return reinterpret_cast<const Qw4BatchCtrl*>(static_cast<uintptr_t>(ctrl_dev_.dev_addr));
}

BufferView Qwen4BatchDecodeRunner::ctrl_view() const noexcept { return ctrl_dev_.view(0, sizeof(Qw4BatchCtrl)); }

Status Qwen4BatchDecodeRunner::update_ctrl_async(CudaStream& stream, const Qw4BatchCtrl& ctrl) {
    if (!inited_) return Status::Err(ErrorCode::InvalidArgument, "Qwen4BatchDecodeRunner: not initialised");
    if (ctrl.active_count < 1u || ctrl.active_count > kMaxBatchDecode) {
        return Status::Err(ErrorCode::InvalidArgument, "Qwen4BatchDecodeRunner: ctrl.active_count must be 1..16");
    }
    if (ctrl.num_full_layers > kMaxBatchFullLayers) {
        return Status::Err(ErrorCode::InvalidArgument, "Qwen4BatchDecodeRunner: ctrl.num_full_layers must be <= 16");
    }
    const uint32_t slot = next_slot_;
    next_slot_          = (next_slot_ + 1u) % kStagingSlots;
    // The slot's previous H2D must have executed before the host overwrites it.
    if ((slot_used_ & (1u << slot)) != 0u) {
        const Status w = stream.wait_event(slot_event_[slot]);
        if (!w.ok()) return w;
    }
    uint8_t* host = static_cast<uint8_t*>(staging_.host_ptr) + uint64_t(slot) * sizeof(Qw4BatchCtrl);
    std::memcpy(host, &ctrl, sizeof(Qw4BatchCtrl));
    const Status c = stream.copy_h2d_async(ctrl_dev_.view(0, sizeof(Qw4BatchCtrl)), host, sizeof(Qw4BatchCtrl));
    if (!c.ok()) return c;
    uint64_t     ev = 0;
    const Status r  = stream.record_event(&ev);
    if (!r.ok()) return r;
    slot_event_[slot] = ev;
    slot_used_ |= (1u << slot);
    return Status::Ok();
}

Status Qwen4BatchDecodeRunner::run_step(CudaStream& stream, const GraphKey& key, const Qw4BatchCtrl& ctrl,
                                        const std::function<Status()>& record_step_fn,
                                        const std::function<Status()>& rollback_eager_fn,
                                        bool allow_graphs) {
    if (!record_step_fn) return Status::Err(ErrorCode::InvalidArgument, "run_step: empty record function");
    if (key.step_kind != kBatchDecodeStepKind || key.rows != 1) {
        return Status::Err(ErrorCode::InvalidArgument, "run_step: key must be step_kind 3, rows 1");
    }
    if (key.batch_bucket < 1 || key.batch_bucket > kMaxBatchDecode || batch_bucket_of(key.batch_bucket) != key.batch_bucket) {
        return Status::Err(ErrorCode::InvalidArgument, "run_step: key.batch_bucket must be one of 1, 2, 4, 8, 16");
    }
    if (ctrl.active_count < 1u || ctrl.active_count > key.batch_bucket) {
        return Status::Err(ErrorCode::InvalidArgument, "run_step: ctrl.active_count must be in 1..key.batch_bucket");
    }

    // v0.20: one getenv per step (outside capture) refreshes the cached STATOR_NO_V20_BATCH_DECODE_V2 flag that the
    // launchers read; both settings are bitwise identical, so a graph captured under either one stays valid.
    qw4_batch_decode_v2_refresh_env();

    Status st;
    if (!batch_decode_enabled()) { // rollback: never captures or replays
        if (rollback_eager_fn) {
            st = rollback_eager_fn();
        } else {
            st = update_ctrl_async(stream, ctrl);
            if (st.ok()) st = record_step_fn();
        }
        if (st.ok()) {
            ++eager_steps_;
            ++rollback_steps_;
        }
        return st;
    }
    st = update_ctrl_async(stream, ctrl); // always OUTSIDE capture
    if (!st.ok()) return st;
    if (!allow_graphs || qw4_batch_env_flag_set("STATOR_NO_V02_GRAPHS")) {
        st = record_step_fn();
        if (st.ok()) ++eager_steps_;
        return st;
    }
    if (stream.has_graph(key)) {
        st = stream.launch_graph(key);
        if (st.ok()) ++graph_replays_;
        return st;
    }
    st = stream.capture_and_launch(key, record_step_fn);
    if (st.ok()) ++graph_captures_;
    return st;
}

void Qwen4BatchDecodeRunner::invalidate(CudaStream& stream) noexcept { stream.invalidate_graphs(); }

// ===============================================================================================================
// Round 1 Cross-Slot Batched MTP Verify (c = 2..4)
// ===============================================================================================================
BatchMtpLayout plan_batch_mtp_layout(const BatchMtpSlotSpec* specs, uint32_t n_slots,
                                     uint32_t max_total_rows) noexcept {
    BatchMtpLayout lay{};
    if (specs == nullptr || n_slots < kBatchMtpMinSlots || n_slots > kBatchMtpMaxSlots) return lay;
    const uint32_t row_cap = std::min(max_total_rows, kBatchMtpMaxTotalRows);
    if (row_cap < n_slots) return lay;

    // Canonical order: sort slots by slot_idx ascending so the same live slot set hits the same GraphKey.
    uint32_t order[kBatchMtpMaxSlots]{};
    for (uint32_t i = 0; i < n_slots; ++i) order[i] = i;
    std::sort(order, order + n_slots, [&](uint32_t a, uint32_t b) {
        return specs[a].slot_idx < specs[b].slot_idx;
    });
    for (uint32_t i = 1; i < n_slots; ++i) {
        if (specs[order[i]].slot_idx == specs[order[i - 1u]].slot_idx) return lay; // duplicate slot_idx
    }

    uint32_t total = 0u;
    for (uint32_t s = 0; s < n_slots; ++s) {
        const BatchMtpSlotSpec& sp = specs[order[s]];
        const uint32_t k = std::min<uint32_t>(sp.k_draft, kMaxTokensPerStep - 1u);
        if (sp.pos0 > UINT32_MAX - k) return lay; // overflow guard
        lay.slot_idx[s] = sp.slot_idx;
        lay.orig_idx[s] = order[s];
        lay.pos0[s]     = sp.pos0;
        lay.k_draft[s]  = k;
        lay.gdn_cur[s]  = sp.gdn_cur & 1u;
        lay.conv_cur[s] = sp.conv_cur & 1u;
        lay.ple_cur[s]  = sp.ple_cur & 1u;
        total += 1u + k;
    }

    // Round-robin trim of the largest k_drafts until total_rows fits row_cap.
    while (total > row_cap) {
        uint32_t best = 0u;
        for (uint32_t s = 1; s < n_slots; ++s) {
            if (lay.k_draft[s] >= lay.k_draft[best]) best = s;
        }
        if (lay.k_draft[best] == 0u) return lay;
        --lay.k_draft[best];
        --total;
    }

    lay.n_slots       = n_slots;
    lay.total_rows    = total;
    lay.cu_seqlens[0] = 0u;
    uint32_t r = 0u;
    for (uint32_t s = 0; s < n_slots; ++s) {
        const uint32_t rs     = 1u + lay.k_draft[s];
        lay.row_count[s]      = rs;
        lay.cu_seqlens[s + 1] = lay.cu_seqlens[s] + rs;
        for (uint32_t j = 0; j < rs; ++j) {
            lay.row_to_slot[r] = s;
            lay.row_pos[r]     = lay.pos0[s] + j;
            ++r;
        }
    }
    lay.valid = (r == total && total >= n_slots && total <= row_cap);
    return lay;
}

uint32_t batch_mtp_verify_slot_chain(const int32_t* dtok_slot, const int32_t* mb_slot, uint32_t k_draft,
                                     uint32_t* out_accepted, int32_t* out_emitted) noexcept {
    uint32_t accepted = 0u;
    if (dtok_slot != nullptr && mb_slot != nullptr) {
        while (accepted < k_draft && dtok_slot[accepted + 1u] == mb_slot[accepted]) {
            ++accepted;
        }
        if (out_emitted != nullptr) {
            for (uint32_t i = 0; i < accepted; ++i) out_emitted[i] = dtok_slot[i + 1u];
            out_emitted[accepted] = mb_slot[accepted];
        }
    }
    if (out_accepted != nullptr) *out_accepted = accepted;
    return accepted + 1u;
}

BatchMtpDraftPlan plan_batch_mtp_draft_phases(uint32_t n_slots, const uint32_t* k_draft, const bool* used_morph,
                                              const bool* needs_catchup) noexcept {
    BatchMtpDraftPlan plan{};
    if (n_slots < kBatchMtpMinSlots || n_slots > kBatchMtpMaxSlots || k_draft == nullptr || used_morph == nullptr ||
        needs_catchup == nullptr) {
        return plan;
    }
    // Phase 1a: flush EVERY slot that needs MTP catch-up BEFORE any GPU neural draft chain runs, so host writes
    // into shared pinned sc.mtp_ids / sc.mtp_pos never race with an in-flight MTP chain on another slot.
    for (uint32_t s = 0; s < n_slots; ++s) {
        if (needs_catchup[s]) {
            plan.ops[plan.count++] = BatchMtpDraftOp{BatchMtpDraftOpKind::Catchup, s};
        }
    }
    // Phase 1b: populate host-side MorphSpec / K=0 draft rows into 64B-aligned bmtp.draft_tok slices before any
    // GPU D2D writes into bmtp.draft_tok.
    for (uint32_t s = 0; s < n_slots; ++s) {
        if (used_morph[s] || k_draft[s] == 0u) {
            plan.ops[plan.count++] = BatchMtpDraftOp{BatchMtpDraftOpKind::MorphFill, s};
        }
    }
    // Phase 1c: enqueue GPU neural MTP draft chains (strictly after all catch-ups and host fills).
    for (uint32_t s = 0; s < n_slots; ++s) {
        if (!used_morph[s] && k_draft[s] > 0u) {
            plan.ops[plan.count++] = BatchMtpDraftOp{BatchMtpDraftOpKind::NeuralDraft, s};
        }
    }
    return plan;
}

BatchMtpDraftRows plan_batch_mtp_draft_rows(uint32_t n_slots, const uint32_t* k_draft,
                                            const bool* used_morph) noexcept {
    BatchMtpDraftRows d{};
    if (k_draft == nullptr || used_morph == nullptr || n_slots > kBatchMtpMaxSlots) return d;
    for (uint32_t k = kMaxTokensPerStep - 1u; k > 0u; --k) {
        for (uint32_t s = 0u; s < n_slots; ++s) {
            if (used_morph[s] || k_draft[s] != k) continue;
            d.slot[d.n] = s;
            d.k[d.n]    = k;
            ++d.n;
        }
    }
    d.k_max = d.n > 0u ? d.k[0] : 0u;
    for (uint32_t j = 0u; j < d.k_max; ++j) {
        while (d.rows_at[j] < d.n && d.k[d.rows_at[j]] > j) ++d.rows_at[j];
    }
    return d;
}

BatchMtpGraphCache::Lookup BatchMtpGraphCache::lookup_or_reserve(const BatchMtpGraphDesc& desc, uint32_t* out_slot,
                                                                 void** out_evicted_exec) noexcept {
    if (out_evicted_exec != nullptr) *out_evicted_exec = nullptr;
    ++clock_;
    uint32_t first_free = kBatchMtpGraphCap;
    for (uint32_t i = 0; i < kBatchMtpGraphCap; ++i) {
        if (entries_[i].valid) {
            if (entries_[i].desc == desc) {
                entries_[i].last_used = clock_;
                ++hits_;
                if (out_slot != nullptr) *out_slot = i;
                return Lookup::Hit;
            }
        } else if (first_free == kBatchMtpGraphCap) {
            first_free = i;
        }
    }
    if (first_free < kBatchMtpGraphCap) {
        entries_[first_free] = Entry{desc, clock_, nullptr, true};
        ++count_;
        ++captures_;
        if (out_slot != nullptr) *out_slot = first_free;
        return Lookup::Capture;
    }
    // Full: evict least-recently-used slot.
    uint32_t victim = 0u;
    for (uint32_t i = 1u; i < kBatchMtpGraphCap; ++i) {
        if (entries_[i].last_used < entries_[victim].last_used) victim = i;
    }
    if (out_evicted_exec != nullptr) *out_evicted_exec = entries_[victim].exec;
    entries_[victim] = Entry{desc, clock_, nullptr, true};
    ++evictions_;
    ++captures_;
    if (out_slot != nullptr) *out_slot = victim;
    return Lookup::EvictAndCapture;
}

void BatchMtpGraphCache::set_slot_exec(uint32_t slot, void* exec) noexcept {
    if (slot < kBatchMtpGraphCap && entries_[slot].valid) entries_[slot].exec = exec;
}

void* BatchMtpGraphCache::slot_exec(uint32_t slot) const noexcept {
    return (slot < kBatchMtpGraphCap && entries_[slot].valid) ? entries_[slot].exec : nullptr;
}

void BatchMtpGraphCache::rollback_slot(uint32_t slot) noexcept {
    if (slot < kBatchMtpGraphCap && entries_[slot].valid) {
        entries_[slot] = Entry{};
        if (count_ > 0u) --count_;
    }
}

void BatchMtpGraphCache::clear() noexcept {
    entries_.fill(Entry{});
    count_     = 0;
    clock_     = 0;
    hits_      = 0;
    captures_  = 0;
    evictions_ = 0;
}

namespace {
void destroy_graph_exec_handle(void* exec) noexcept {
#if STATOR_HAS_CUDA
    if (exec != nullptr) {
        (void)cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(exec));
    }
#else
    (void)exec;
#endif
}
} // namespace

Qwen4BatchMtpRunner::~Qwen4BatchMtpRunner() { invalidate(nullptr); }

void Qwen4BatchMtpRunner::invalidate(CudaStream* stream) noexcept {
    if (stream != nullptr) (void)stream->synchronize();
    for (uint32_t i = 0; i < kBatchMtpGraphCap; ++i) {
        void* exec = cache_.slot_exec(i);
        if (exec != nullptr) {
            destroy_graph_exec_handle(exec);
            cache_.set_slot_exec(i, nullptr);
        }
    }
    cache_.clear();
}

Status Qwen4BatchMtpRunner::init(CudaDevice& device) {
    invalidate(nullptr);
    const uint64_t ctrl_block_bytes = uint64_t(kBatchMtpMaxSlots) * sizeof(Qw4StepCtrl);
    Status st = device.alloc_device(ctrl_block_bytes, 256, &ctrls_dev_);
    if (!st.ok()) return st;
    st = device.alloc_pinned_mapped(uint64_t(kStagingSlots) * ctrl_block_bytes, &staging_);
    if (!st.ok()) return st;
    if (staging_.host_ptr == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "Qwen4BatchMtpRunner: pinned staging has no host pointer");
    }
    slot_event_.fill(0);
    slot_used_   = 0;
    next_slot_   = 0;
    eager_steps_ = 0;
    cache_.clear();
    inited_ = true;
    return Status::Ok();
}

const Qw4StepCtrl* Qwen4BatchMtpRunner::device_ctrl(uint32_t slot_in_batch) const noexcept {
    if (!inited_ || slot_in_batch >= kBatchMtpMaxSlots) return nullptr;
    return reinterpret_cast<const Qw4StepCtrl*>(
        static_cast<uintptr_t>(ctrls_dev_.dev_addr + uint64_t(slot_in_batch) * sizeof(Qw4StepCtrl)));
}

Status Qwen4BatchMtpRunner::update_ctrls_async(CudaStream& stream, const Qw4StepCtrl* ctrls, uint32_t n_slots) {
    if (!inited_) return Status::Err(ErrorCode::InvalidArgument, "Qwen4BatchMtpRunner: not initialised");
    if (ctrls == nullptr || n_slots < kBatchMtpMinSlots || n_slots > kBatchMtpMaxSlots) {
        return Status::Err(ErrorCode::InvalidArgument, "Qwen4BatchMtpRunner: n_slots must be 2..4");
    }
    const uint64_t stride = uint64_t(kBatchMtpMaxSlots) * sizeof(Qw4StepCtrl);
    const uint64_t bytes  = uint64_t(n_slots) * sizeof(Qw4StepCtrl);
    const uint32_t slot   = next_slot_;
    next_slot_            = (next_slot_ + 1u) % kStagingSlots;
    if ((slot_used_ & (1u << slot)) != 0u) {
        const Status w = stream.wait_event(slot_event_[slot]);
        if (!w.ok()) return w;
    }
    uint8_t* host = static_cast<uint8_t*>(staging_.host_ptr) + uint64_t(slot) * stride;
    std::memcpy(host, ctrls, static_cast<size_t>(bytes));
    const Status c = stream.copy_h2d_async(ctrls_dev_.view(0, bytes), host, bytes);
    if (!c.ok()) return c;
    uint64_t     ev = 0;
    const Status r  = stream.record_event(&ev);
    if (!r.ok()) return r;
    slot_event_[slot] = ev;
    slot_used_ |= (1u << slot);
    return Status::Ok();
}

Status Qwen4BatchMtpRunner::run_step(CudaStream& stream, const BatchMtpGraphDesc& desc, const Qw4StepCtrl* ctrls,
                                     uint32_t n_slots, const std::function<Status()>& record_step_fn,
                                     bool allow_graphs) {
    if (!record_step_fn) return Status::Err(ErrorCode::InvalidArgument, "Qwen4BatchMtpRunner: empty record function");
    Status st = update_ctrls_async(stream, ctrls, n_slots); // always OUTSIDE graph capture
    if (!st.ok()) return st;
#if STATOR_HAS_CUDA
    auto* cs = static_cast<cudaStream_t>(stream.raw_stream());
    if (allow_graphs && cs != nullptr && !qw4_batch_env_flag_set("STATOR_NO_V02_GRAPHS")) {
        uint32_t slot         = 0;
        void*    evicted_exec = nullptr;
        const auto res        = cache_.lookup_or_reserve(desc, &slot, &evicted_exec);
        if (evicted_exec != nullptr) {
            (void)cudaStreamSynchronize(cs);
            destroy_graph_exec_handle(evicted_exec);
        }
        if (res == BatchMtpGraphCache::Lookup::Hit) {
            void* exec = cache_.slot_exec(slot);
            if (exec != nullptr) {
                const cudaError_t le = cudaGraphLaunch(static_cast<cudaGraphExec_t>(exec), cs);
                if (le == cudaSuccess) return Status::Ok();
                return Status::Err(ErrorCode::BackendError,
                                   std::string("Qwen4BatchMtpRunner: cudaGraphLaunch: ") + cudaGetErrorString(le));
            }
        }
        // Capture and launch into the reserved LRU slot.
        cudaError_t ce = cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal);
        if (ce != cudaSuccess) {
            cache_.rollback_slot(slot);
            st = record_step_fn();
            if (st.ok()) ++eager_steps_;
            return st;
        }
        Status fn_st = record_step_fn();
        cudaGraph_t graph = nullptr;
        ce                = cudaStreamEndCapture(cs, &graph);
        if (!fn_st.ok()) {
            if (graph != nullptr) (void)cudaGraphDestroy(graph);
            cache_.rollback_slot(slot);
            return fn_st;
        }
        if (ce != cudaSuccess || graph == nullptr) {
            if (graph != nullptr) (void)cudaGraphDestroy(graph);
            cache_.rollback_slot(slot);
            st = record_step_fn();
            if (st.ok()) ++eager_steps_;
            return st;
        }
        cudaGraphExec_t exec = nullptr;
        ce                   = cudaGraphInstantiate(&exec, graph, 0ULL);
        (void)cudaGraphDestroy(graph);
        if (ce != cudaSuccess || exec == nullptr) {
            if (exec != nullptr) (void)cudaGraphExecDestroy(exec);
            cache_.rollback_slot(slot);
            st = record_step_fn();
            if (st.ok()) ++eager_steps_;
            return st;
        }
        ce = cudaGraphLaunch(exec, cs);
        if (ce != cudaSuccess) {
            (void)cudaGraphExecDestroy(exec);
            cache_.rollback_slot(slot);
            return Status::Err(ErrorCode::BackendError,
                               std::string("Qwen4BatchMtpRunner: cudaGraphLaunch(new): ") + cudaGetErrorString(ce));
        }
        cache_.set_slot_exec(slot, static_cast<void*>(exec));
        return Status::Ok();
    }
#else
    (void)desc;
    (void)allow_graphs;
#endif
    st = record_step_fn();
    if (st.ok()) ++eager_steps_;
    return st;
}

namespace {
std::atomic<uint64_t> g_r1_batch_mtp_steps{0};
std::atomic<uint64_t> g_r1_single_pass_mid_snaps{0};
std::atomic<uint64_t> g_r2_batch_drafts{0};
std::atomic<uint64_t> g_r2_batch_probes{0};
} // namespace

void qwen4_r1_reset_counters() noexcept {
    g_r1_batch_mtp_steps.store(0u, std::memory_order_relaxed);
    g_r1_single_pass_mid_snaps.store(0u, std::memory_order_relaxed);
    g_r2_batch_drafts.store(0u, std::memory_order_relaxed);
    g_r2_batch_probes.store(0u, std::memory_order_relaxed);
}
void     qwen4_r2_note_batch_draft() noexcept { g_r2_batch_drafts.fetch_add(1u, std::memory_order_relaxed); }
void     qwen4_r2_note_batch_probe() noexcept { g_r2_batch_probes.fetch_add(1u, std::memory_order_relaxed); }
uint64_t qwen4_r2_batch_drafts() noexcept { return g_r2_batch_drafts.load(std::memory_order_relaxed); }
uint64_t qwen4_r2_batch_probes() noexcept { return g_r2_batch_probes.load(std::memory_order_relaxed); }
void qwen4_r1_note_batch_mtp_step() noexcept { g_r1_batch_mtp_steps.fetch_add(1u, std::memory_order_relaxed); }
void qwen4_r1_note_single_pass_mid_snap() noexcept {
    g_r1_single_pass_mid_snaps.fetch_add(1u, std::memory_order_relaxed);
}
uint64_t qwen4_r1_batch_mtp_steps() noexcept { return g_r1_batch_mtp_steps.load(std::memory_order_relaxed); }
uint64_t qwen4_r1_single_pass_mid_snaps() noexcept {
    return g_r1_single_pass_mid_snaps.load(std::memory_order_relaxed);
}

} // namespace stator::qwen4
