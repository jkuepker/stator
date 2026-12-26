// src/models/qwen4/qwen4_batch_decode.cpp — Qwen4BatchDecodeRunner (pure C++20 host translation unit; no CUDA headers).

#include "models/qwen4/qwen4_batch_decode.hpp"

#include <atomic>
#include <cstring>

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

} // namespace stator::qwen4
