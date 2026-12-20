// src/cuda/stream.cpp — CudaStream: async copies / memset, monotonic events, CUDA Graph capture + replay.
//
// CUDA builds wrap a non-blocking cudaStream_t. Host-fallback builds execute everything synchronously: copies
// are memcpy, events complete immediately, and a "captured graph" is the std::function that is replayed.

#include "cuda/cuda_internal.hpp"

#include <chrono>
#include <cstring>
#include <deque>
#include <exception>
#include <mutex>
#include <string>
#include <utility>

namespace stator {

namespace {

Status check_view(const BufferView& v, uint64_t bytes, const char* what) {
    if (!v.valid()) return Status::Err(ErrorCode::InvalidArgument, std::string(what) + ": invalid buffer view");
    if (bytes > v.size) {
        return Status::Err(ErrorCode::InvalidArgument,
                           std::string(what) + ": " + std::to_string(bytes) + " B exceeds view of " +
                               std::to_string(v.size) + " B");
    }
    return Status::Ok();
}

class StreamImpl final : public CudaStream {
public:
    explicit StreamImpl(int device_id) : device_id_(device_id) {}

    ~StreamImpl() override {
#if STATOR_HAS_CUDA
        if (stream_ != nullptr) {
            (void)cudaSetDevice(device_id_);
            (void)cudaStreamSynchronize(stream_);
        }
        graphs_.clear();  // destroy cudaGraphExec_t before the stream goes away
        for (auto& ev : events_) (void)cudaEventDestroy(ev.second);
        if (t_start_ != nullptr) (void)cudaEventDestroy(t_start_);
        if (t_end_ != nullptr) (void)cudaEventDestroy(t_end_);
        if (stream_ != nullptr) (void)cudaStreamDestroy(stream_);
#endif
    }

    Status init() {
#if STATOR_HAS_CUDA
        Status st = bind();
        if (!st.ok()) return st;
        cudaError_t e = cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking);
        if (e != cudaSuccess) {
            stream_ = nullptr;
            return detail::cuda_err(e, "cudaStreamCreateWithFlags");
        }
        if ((e = cudaEventCreateWithFlags(&t_start_, cudaEventDefault)) != cudaSuccess) {
            t_start_ = nullptr;
            return detail::cuda_err(e, "cudaEventCreateWithFlags");
        }
        if ((e = cudaEventCreateWithFlags(&t_end_, cudaEventDefault)) != cudaSuccess) {
            t_end_ = nullptr;
            return detail::cuda_err(e, "cudaEventCreateWithFlags");
        }
#endif
        return Status::Ok();
    }

    void* raw_stream() const noexcept override {
#if STATOR_HAS_CUDA
        return static_cast<void*>(stream_);
#else
        return nullptr;
#endif
    }

    // ---- copies ----
    Status copy_h2d_async(const BufferView& dst, const void* src, uint64_t bytes) override {
        if (bytes == 0) return Status::Ok();
        if (src == nullptr) return Status::Err(ErrorCode::InvalidArgument, "copy_h2d_async: null src");
        Status st = check_view(dst, bytes, "copy_h2d_async");
        if (!st.ok()) return st;
#if STATOR_HAS_CUDA
        if (!(st = bind()).ok()) return st;
        const cudaError_t e = cudaMemcpyAsync(dst.dev_ptr(), src, static_cast<size_t>(bytes), cudaMemcpyDefault, stream_);
        return e == cudaSuccess ? Status::Ok() : detail::cuda_err(e, "cudaMemcpyAsync(H2D)");
#else
        std::memcpy(dst.dev_ptr(), src, static_cast<size_t>(bytes));
        return Status::Ok();
#endif
    }

    Status copy_d2h_async(void* dst, const BufferView& src, uint64_t bytes) override {
        if (bytes == 0) return Status::Ok();
        if (dst == nullptr) return Status::Err(ErrorCode::InvalidArgument, "copy_d2h_async: null dst");
        Status st = check_view(src, bytes, "copy_d2h_async");
        if (!st.ok()) return st;
#if STATOR_HAS_CUDA
        if (!(st = bind()).ok()) return st;
        const cudaError_t e = cudaMemcpyAsync(dst, src.dev_ptr(), static_cast<size_t>(bytes), cudaMemcpyDefault, stream_);
        return e == cudaSuccess ? Status::Ok() : detail::cuda_err(e, "cudaMemcpyAsync(D2H)");
#else
        std::memcpy(dst, src.dev_ptr(), static_cast<size_t>(bytes));
        return Status::Ok();
#endif
    }

    Status copy_d2d_async(const BufferView& dst, const BufferView& src, uint64_t bytes) override {
        if (bytes == 0) return Status::Ok();
        Status st = check_view(dst, bytes, "copy_d2d_async dst");
        if (!st.ok()) return st;
        if (!(st = check_view(src, bytes, "copy_d2d_async src")).ok()) return st;
#if STATOR_HAS_CUDA
        if (!(st = bind()).ok()) return st;
        const cudaError_t e = cudaMemcpyAsync(dst.dev_ptr(), src.dev_ptr(), static_cast<size_t>(bytes), cudaMemcpyDefault, stream_);
        return e == cudaSuccess ? Status::Ok() : detail::cuda_err(e, "cudaMemcpyAsync(D2D)");
#else
        std::memmove(dst.dev_ptr(), src.dev_ptr(), static_cast<size_t>(bytes));
        return Status::Ok();
#endif
    }

    Status memset_async(const BufferView& dst, int value, uint64_t bytes) override {
        if (bytes == 0) return Status::Ok();
        Status st = check_view(dst, bytes, "memset_async");
        if (!st.ok()) return st;
#if STATOR_HAS_CUDA
        if (!(st = bind()).ok()) return st;
        const cudaError_t e = cudaMemsetAsync(dst.dev_ptr(), value, static_cast<size_t>(bytes), stream_);
        return e == cudaSuccess ? Status::Ok() : detail::cuda_err(e, "cudaMemsetAsync");
#else
        std::memset(dst.dev_ptr(), value, static_cast<size_t>(bytes));
        return Status::Ok();
#endif
    }

    // ---- events ----
    Status record_event(uint64_t* out_event_value) override {
        if (out_event_value == nullptr) return Status::Err(ErrorCode::InvalidArgument, "record_event: null out");
        std::lock_guard<std::mutex> lk(mu_);
#if STATOR_HAS_CUDA
        Status st = bind();
        if (!st.ok()) return st;
        drain_completed_locked();
        cudaEvent_t ev = nullptr;
        cudaError_t e = cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);
        if (e != cudaSuccess) return detail::cuda_err(e, "cudaEventCreateWithFlags");
        if ((e = cudaEventRecord(ev, stream_)) != cudaSuccess) {
            (void)cudaEventDestroy(ev);
            return detail::cuda_err(e, "cudaEventRecord");
        }
        ++recorded_;
        events_.emplace_back(recorded_, ev);
#else
        ++recorded_;
        completed_ = recorded_;
#endif
        *out_event_value = recorded_;
        return Status::Ok();
    }

    Status wait_event(uint64_t event_value) override {
        std::lock_guard<std::mutex> lk(mu_);
        if (event_value == 0 || event_value <= completed_) return Status::Ok();
        if (event_value > recorded_) {
            return Status::Err(ErrorCode::InvalidArgument, "wait_event: event value was never recorded");
        }
#if STATOR_HAS_CUDA
        for (const auto& ev : events_) {
            if (ev.first >= event_value) {
                const cudaError_t e = cudaEventSynchronize(ev.second);
                if (e != cudaSuccess) return detail::cuda_err(e, "cudaEventSynchronize");
                break;
            }
        }
        drain_completed_locked();
#endif
        return Status::Ok();
    }

    uint64_t completed_event_value() const noexcept override {
        std::lock_guard<std::mutex> lk(mu_);
#if STATOR_HAS_CUDA
        drain_completed_locked();
#endif
        return completed_;
    }

    Status synchronize() override {
#if STATOR_HAS_CUDA
        Status st = bind();
        if (!st.ok()) return st;
        const cudaError_t e = cudaStreamSynchronize(stream_);
        if (e != cudaSuccess) return detail::cuda_err(e, "cudaStreamSynchronize");
        std::lock_guard<std::mutex> lk(mu_);
        drain_completed_locked();
        resolve_timing_locked();
#endif
        return Status::Ok();
    }

    // ---- graphs ----
    bool has_graph(const GraphKey& key) const noexcept override { return graphs_.contains(key); }

    Status capture_and_launch(const GraphKey& key, const std::function<Status()>& fn) override {
        if (!fn) return Status::Err(ErrorCode::InvalidArgument, "capture_and_launch: empty function");
        if (graphs_.contains(key)) return launch_graph(key);  // capture once, replay forever
#if STATOR_HAS_CUDA
        Status st = bind();
        if (!st.ok()) return st;
        cudaError_t e = cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal);
        if (e != cudaSuccess) return detail::cuda_err(e, "cudaStreamBeginCapture");

        Status fn_st;
        try {
            fn_st = fn();
        } catch (const std::exception& ex) {
            fn_st = Status::Err(ErrorCode::BackendError, std::string("graph capture function threw: ") + ex.what());
        } catch (...) {
            fn_st = Status::Err(ErrorCode::BackendError, "graph capture function threw");
        }

        cudaGraph_t graph = nullptr;
        e = cudaStreamEndCapture(stream_, &graph);  // always end the capture, even if fn failed
        if (!fn_st.ok()) {
            if (graph != nullptr) (void)cudaGraphDestroy(graph);
            return fn_st;
        }
        if (e != cudaSuccess || graph == nullptr) {
            if (graph != nullptr) (void)cudaGraphDestroy(graph);
            return detail::cuda_err(e != cudaSuccess ? e : cudaErrorStreamCaptureInvalidated, "cudaStreamEndCapture");
        }
        cudaGraphExec_t exec = nullptr;
        e = cudaGraphInstantiate(&exec, graph, 0ULL);  // CUDA >= 12: (exec, graph, flags)
        (void)cudaGraphDestroy(graph);
        if (e != cudaSuccess) return detail::cuda_err(e, "cudaGraphInstantiate");
        GraphEntry entry;
        entry.exec = static_cast<void*>(exec);
        graphs_.insert(key, std::move(entry));
        return launch_graph(key);
#else
        // Host fallback: run the work once (as capture would record it) and keep it for replay.
        const auto t0 = std::chrono::steady_clock::now();
        Status st;
        try {
            st = fn();
        } catch (const std::exception& ex) {
            st = Status::Err(ErrorCode::BackendError, std::string("graph capture function threw: ") + ex.what());
        } catch (...) {
            st = Status::Err(ErrorCode::BackendError, "graph capture function threw");
        }
        if (!st.ok()) return st;
        set_host_duration(t0);
        GraphEntry entry;
        entry.replay = fn;
        graphs_.insert(key, std::move(entry));
        return Status::Ok();
#endif
    }

    Status launch_graph(const GraphKey& key) override {
        GraphEntry entry;
        if (!graphs_.lookup(key, &entry)) {
            return Status::Err(ErrorCode::InvalidArgument, "launch_graph: no graph captured for this key");
        }
#if STATOR_HAS_CUDA
        Status st = bind();
        if (!st.ok()) return st;
        cudaError_t e = cudaEventRecord(t_start_, stream_);
        if (e != cudaSuccess) return detail::cuda_err(e, "cudaEventRecord");
        e = cudaGraphLaunch(static_cast<cudaGraphExec_t>(entry.exec), stream_);
        if (e != cudaSuccess) return detail::cuda_err(e, "cudaGraphLaunch");
        if ((e = cudaEventRecord(t_end_, stream_)) != cudaSuccess) return detail::cuda_err(e, "cudaEventRecord");
        std::lock_guard<std::mutex> lk(mu_);
        timing_pending_ = true;
        return Status::Ok();
#else
        if (!entry.replay) return Status::Err(ErrorCode::InvalidArgument, "launch_graph: empty replay");
        const auto t0 = std::chrono::steady_clock::now();
        Status st = entry.replay();
        set_host_duration(t0);
        return st;
#endif
    }

    void invalidate_graphs() noexcept override {
#if STATOR_HAS_CUDA
        if (bind().ok()) (void)cudaStreamSynchronize(stream_);
#endif
        graphs_.clear();
    }

    double last_gpu_duration_us() const noexcept override {
        std::lock_guard<std::mutex> lk(mu_);
#if STATOR_HAS_CUDA
        resolve_timing_locked();
#endif
        return last_gpu_us_;
    }

private:
#if STATOR_HAS_CUDA
    Status bind() const {
        const cudaError_t e = cudaSetDevice(device_id_);
        return e == cudaSuccess ? Status::Ok() : detail::cuda_err(e, "cudaSetDevice");
    }

    void drain_completed_locked() const {
        while (!events_.empty()) {
            if (cudaEventQuery(events_.front().second) != cudaSuccess) break;  // not ready yet
            completed_ = events_.front().first;
            (void)cudaEventDestroy(events_.front().second);
            events_.pop_front();
        }
    }

    void resolve_timing_locked() const {
        if (!timing_pending_) return;
        if (cudaEventQuery(t_end_) != cudaSuccess) return;  // still running
        float ms = 0.0f;
        if (cudaEventElapsedTime(&ms, t_start_, t_end_) == cudaSuccess) {
            last_gpu_us_ = static_cast<double>(ms) * 1000.0;
        }
        timing_pending_ = false;
    }
#else
    void set_host_duration(std::chrono::steady_clock::time_point t0) {
        const auto dt = std::chrono::steady_clock::now() - t0;
        std::lock_guard<std::mutex> lk(mu_);
        last_gpu_us_ = std::chrono::duration<double, std::micro>(dt).count();
    }
#endif

    [[maybe_unused]] int device_id_;
    mutable std::mutex mu_;
    uint64_t           recorded_  = 0;
    mutable uint64_t   completed_ = 0;
    mutable double     last_gpu_us_ = 0.0;
    CudaGraphPoolImpl  graphs_;
#if STATOR_HAS_CUDA
    cudaStream_t       stream_ = nullptr;
    cudaEvent_t        t_start_ = nullptr;
    cudaEvent_t        t_end_ = nullptr;
    mutable bool       timing_pending_ = false;
    mutable std::deque<std::pair<uint64_t, cudaEvent_t>> events_;
#endif
};

} // namespace

Status CudaStream::create(CudaDevice& device, std::unique_ptr<CudaStream>* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "CudaStream::create: null out");
    auto* impl_dev = dynamic_cast<CudaDeviceImpl*>(&device);
    if (impl_dev == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "CudaStream::create: device was not made by CudaDevice::create");
    }
    auto s = std::make_unique<StreamImpl>(impl_dev->device_id());
    const Status st = s->init();
    if (!st.ok()) return st;
    *out = std::move(s);
    return Status::Ok();
}

} // namespace stator
