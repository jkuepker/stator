// src/models/qwen4/qwen4_cuda_graph.cpp — Qwen4CudaGraphRunner + L2 persistence (pure C++20 host translation unit).

#include "models/qwen4/qwen4_cuda_graph.hpp"

#include <algorithm>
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

// ---------------------------------------------------------------------------------------------------------------
// L2 persistence
// ---------------------------------------------------------------------------------------------------------------
#if STATOR_HAS_CUDA
namespace {

// Errors that mean "this device / driver has no persisting-L2 support": degrade to a no-op, never fail the step.
bool benign_l2_error(cudaError_t e) noexcept {
    return e == cudaErrorNotSupported || e == cudaErrorInvalidValue || e == cudaErrorUnsupportedLimit ||
           e == cudaErrorInvalidDevice || e == cudaErrorNotPermitted || e == cudaErrorOperatingSystem;
}

// `*applied` is true ONLY when the persisting window was really installed (cudaSuccess and persisting == true).
Status set_window(cudaStream_t cs, void* base, uint64_t num_bytes, float hit_ratio, bool persisting, bool* applied) {
    if (applied != nullptr) {
        *applied = false;
    }
    cudaStreamAttrValue attr{};
    attr.accessPolicyWindow.base_ptr  = base;
    attr.accessPolicyWindow.num_bytes = static_cast<size_t>(num_bytes);
    attr.accessPolicyWindow.hitRatio  = hit_ratio;
    attr.accessPolicyWindow.hitProp   = persisting ? cudaAccessPropertyPersisting : cudaAccessPropertyNormal;
    attr.accessPolicyWindow.missProp  = persisting ? cudaAccessPropertyStreaming : cudaAccessPropertyNormal;
    const cudaError_t e = cudaStreamSetAttribute(cs, cudaStreamAttributeAccessPolicyWindow, &attr);
    if (e != cudaSuccess) {
        (void)cudaGetLastError();
        if (benign_l2_error(e)) {
            return Status::Ok();
        }
        return Status::Err(ErrorCode::BackendError, std::string("cudaStreamSetAttribute(accessPolicyWindow): ") +
                                                     cudaGetErrorString(e));
    }
    if (applied != nullptr) {
        *applied = persisting;
    }
    return Status::Ok();
}

} // namespace
#endif

Status reset_l2_persistence(CudaStream& stream) {
#if STATOR_HAS_CUDA
    Status st = set_window(static_cast<cudaStream_t>(stream.raw_stream()), nullptr, 0, 0.0f, false, nullptr);
    (void)cudaCtxResetPersistingL2Cache();
    (void)cudaGetLastError();
    const cudaError_t e = cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0);
    if (e != cudaSuccess) {
        (void)cudaGetLastError();
        if (!benign_l2_error(e) && st.ok()) {
            st = Status::Err(ErrorCode::BackendError,
                             std::string("cudaDeviceSetLimit(PersistingL2CacheSize, 0): ") + cudaGetErrorString(e));
        }
    }
    return st;
#else
    (void)stream;
    return Status::Ok();
#endif
}

namespace {

// Shared implementation of both configure_l2_persistence overloads.
Status configure_l2_for_device(int dev, CudaStream& stream, const void* ptr, uint64_t bytes, uint64_t* out_applied_bytes) {
    if (out_applied_bytes != nullptr) {
        *out_applied_bytes = 0;
    }
#if STATOR_HAS_CUDA
    int cur = -1;
    if (cudaGetDevice(&cur) != cudaSuccess) {
        (void)cudaGetLastError();
        return Status::Ok();
    }
    if (cur != dev) { // cudaDeviceSetLimit acts on the current device
        if (cudaSetDevice(dev) != cudaSuccess) {
            (void)cudaGetLastError();
            return Status::Ok();
        }
    }
    int max_persist = 0;
    int max_window  = 0;
    if (cudaDeviceGetAttribute(&max_persist, cudaDevAttrMaxPersistingL2CacheSize, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&max_window, cudaDevAttrMaxAccessPolicyWindowSize, dev) != cudaSuccess) {
        (void)cudaGetLastError();
        max_persist = 0;
        max_window  = 0;
    }
    if (ptr == nullptr || bytes == 0 || max_persist <= 0 || max_window <= 0) {
        return reset_l2_persistence(stream);
    }
    const uint64_t num_bytes = std::min<uint64_t>(bytes, static_cast<uint64_t>(max_window));
    const uint64_t set_aside = std::min<uint64_t>(num_bytes, static_cast<uint64_t>(max_persist));
    cudaError_t e = cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, static_cast<size_t>(set_aside));
    if (e != cudaSuccess) {
        (void)cudaGetLastError();
        if (benign_l2_error(e)) {
            return reset_l2_persistence(stream);
        }
        return Status::Err(ErrorCode::BackendError,
                           std::string("cudaDeviceSetLimit(PersistingL2CacheSize): ") + cudaGetErrorString(e));
    }
    const float hit_ratio = std::min(1.0f, static_cast<float>(static_cast<double>(set_aside) / static_cast<double>(num_bytes)));
    bool applied = false;
    Status st = set_window(static_cast<cudaStream_t>(stream.raw_stream()), const_cast<void*>(ptr), num_bytes,
                           hit_ratio, true, &applied);
    if (st.ok() && applied && out_applied_bytes != nullptr) {
        *out_applied_bytes = num_bytes;
    }
    return st;
#else
    (void)dev;
    (void)stream;
    (void)ptr;
    (void)bytes;
    return Status::Ok();
#endif
}

} // namespace

Status configure_l2_persistence(CudaStream& stream, const void* ptr, uint64_t bytes, uint64_t* out_applied_bytes) {
    int dev = 0;
#if STATOR_HAS_CUDA
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void)cudaGetLastError();
        if (out_applied_bytes != nullptr) {
            *out_applied_bytes = 0;
        }
        return Status::Ok();
    }
#endif
    return configure_l2_for_device(dev, stream, ptr, bytes, out_applied_bytes);
}

Status configure_l2_persistence(CudaDevice& device, CudaStream& stream, const void* ptr, uint64_t bytes,
                                uint64_t* out_applied_bytes) {
    return configure_l2_for_device(device.caps().device_id, stream, ptr, bytes, out_applied_bytes);
}

// ---------------------------------------------------------------------------------------------------------------
// Qwen4CudaGraphRunner
// ---------------------------------------------------------------------------------------------------------------
bool Qwen4CudaGraphRunner::graphs_enabled() noexcept { return !qw4_env_flag_set("STATOR_NO_V02_GRAPHS"); }

bool Qwen4CudaGraphRunner::head_screen_enabled() noexcept { return !qw4_env_flag_set("STATOR_NO_V02_HEAD_SCREEN"); }

GraphKey Qwen4CudaGraphRunner::make_decode_key(uint16_t rows, uint16_t batch_bucket, uint8_t spec_mode,
                                               uint8_t flags) noexcept {
    GraphKey k;
    k.step_kind    = rows > 1 ? 1 : 0; // 0 = decode (R = 1), 1 = verify (R > 1)
    k.rows         = rows;
    k.batch_bucket = batch_bucket;
    k.spec_mode    = spec_mode;
    k.flags        = flags;
    return k;
}

Status Qwen4CudaGraphRunner::init(CudaDevice& device) {
    Status st = device.alloc_device(sizeof(Qw4StepCtrl), 256, &ctrl_dev_);
    if (!st.ok()) return st;
    st = device.alloc_pinned_mapped(uint64_t(kStagingSlots) * sizeof(Qw4StepCtrl), &staging_);
    if (!st.ok()) return st;
    if (staging_.host_ptr == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "Qwen4CudaGraphRunner: pinned staging has no host pointer");
    }
    host_ctrl_ = Qw4StepCtrl{};
    slot_event_.fill(0);
    slot_used_ = 0;
    next_slot_ = 0;
    inited_    = true;
    return Status::Ok();
}

const Qw4StepCtrl* Qwen4CudaGraphRunner::device_ctrl() const noexcept {
    return reinterpret_cast<const Qw4StepCtrl*>(static_cast<uintptr_t>(ctrl_dev_.dev_addr));
}

BufferView Qwen4CudaGraphRunner::ctrl_view() const noexcept { return ctrl_dev_.view(0, sizeof(Qw4StepCtrl)); }

Status Qwen4CudaGraphRunner::update_ctrl_async(CudaStream& stream, const Qw4StepCtrl& ctrl) {
    if (!inited_) return Status::Err(ErrorCode::InvalidArgument, "Qwen4CudaGraphRunner: not initialised");
    if (ctrl.rows > QW4_MAX_ROWS || ctrl.accepted > QW4_MAX_ROWS) {
        return Status::Err(ErrorCode::InvalidArgument, "Qwen4CudaGraphRunner: ctrl rows / accepted must be <= 8");
    }
    const uint32_t slot = next_slot_;
    next_slot_          = (next_slot_ + 1u) % kStagingSlots;
    // The slot's previous H2D must have executed before the host overwrites it.
    if ((slot_used_ & (1u << slot)) != 0u) {
        const Status w = stream.wait_event(slot_event_[slot]);
        if (!w.ok()) return w;
    }
    uint8_t* host = static_cast<uint8_t*>(staging_.host_ptr) + uint64_t(slot) * sizeof(Qw4StepCtrl);
    std::memcpy(host, &ctrl, sizeof(Qw4StepCtrl));
    const Status c = stream.copy_h2d_async(ctrl_dev_.view(0, sizeof(Qw4StepCtrl)), host, sizeof(Qw4StepCtrl));
    if (!c.ok()) return c;
    uint64_t ev = 0;
    const Status r = stream.record_event(&ev);
    if (!r.ok()) return r;
    slot_event_[slot] = ev;
    slot_used_ |= (1u << slot);
    return Status::Ok();
}

Status Qwen4CudaGraphRunner::run_step(CudaStream& stream, const GraphKey& key, const Qw4StepCtrl& ctrl,
                                      const std::function<Status()>& record_step_fn) {
    if (!record_step_fn) return Status::Err(ErrorCode::InvalidArgument, "run_step: empty record function");
    Status st = update_ctrl_async(stream, ctrl); // always OUTSIDE capture
    if (!st.ok()) return st;
    if (!graphs_enabled()) {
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

void Qwen4CudaGraphRunner::invalidate(CudaStream& stream) noexcept { stream.invalidate_graphs(); }

} // namespace stator::qwen4
