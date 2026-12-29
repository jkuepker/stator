#pragma once

// src/cuda/cuda_internal.hpp — Private declarations shared by src/cuda/*.cpp (and by unit tests that
// reach under the public contract in include/stator/cuda_ctx.hpp).
//
// Build modes (selected ONCE here so every translation unit agrees):
//   STATOR_HAS_CUDA=1  real CUDA Runtime (cudaMalloc / cudaMemcpyAsync / CUDA Graphs / cuBLASLt)
//   STATOR_HAS_CUDA=0  host fallback: aligned posix_memalign memory, synchronous memcpy/memset, no-op sync,
//                      "graphs" replay the captured std::function. Lets macOS / CPU-only CI run the tests.
// The CMake tree defines neither macro: CUDA is detected through __has_include(<cuda_runtime.h>) (the CUDA
// include directory is only on the include path when the CUDA toolkit is linked). Define STATOR_HAS_CUDA=0/1
// on the command line to override.

#include "stator/cuda_ctx.hpp"

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string_view>
#include <unordered_map>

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
#  if defined(__has_include)
#    if __has_include(<cublasLt.h>)
#      include <cublasLt.h>
#      define STATOR_HAS_CUBLASLT 1
#    endif
#  endif
#endif
#if !defined(STATOR_HAS_CUBLASLT)
#  define STATOR_HAS_CUBLASLT 0
#endif

namespace stator {

inline constexpr uint64_t kCudaMinAlignment        = 256;               // cudaMalloc guarantee
inline constexpr uint64_t kUnwiredHostAlignment    = 16384;             // 16 KiB pageable buffers
inline constexpr uint64_t kOsReserveEarlyoomBytes  = 10ULL << 30;       // 10 GiB floor, earlyoom active
inline constexpr uint64_t kOsReserveNoEarlyoomBytes = 15ULL << 30;      // 15 GiB floor, earlyoom inactive
// Allocations below this size skip the /proc/meminfo guard (keeps small scratch/test allocations cheap and
// independent of the host's current MemAvailable).
inline constexpr uint64_t kOomGuardThresholdBytes  = 256ULL << 20;

namespace detail {

inline bool is_pow2(uint64_t v) noexcept { return v != 0 && (v & (v - 1)) == 0; }

// Overflow-safe align-up. Returns false when `a` is not a power of two or `v` rounds past UINT64_MAX.
inline bool align_up_checked(uint64_t v, uint64_t a, uint64_t* out) noexcept {
    if (!is_pow2(a)) return false;
    const uint64_t add = a - 1;
    if (v > UINT64_MAX - add) return false;
    *out = (v + add) & ~add;
    return true;
}

// ---- OomGuard seams (pure; no I/O) ----
// Parse the text of /proc/meminfo ("MemTotal:  123 kB\n..."). Requires MemTotal and MemAvailable.
Status parse_meminfo_text(std::string_view text, MemInfoSnapshot* out);
// requested + reserve + hot_mmap_floor <= MemAvailable, evaluated subtractively so UINT64_MAX cannot wrap.
bool budget_fits(const MemInfoSnapshot& snap, uint64_t requested_bytes, uint64_t reserve_bytes,
                 uint64_t hot_mmap_floor_bytes) noexcept;
inline bool budget_fits(const MemInfoSnapshot& snap, uint64_t requested_bytes, uint64_t reserve_bytes) noexcept {
    return budget_fits(snap, requested_bytes, reserve_bytes, 0u);
}
// OutOfMemory Status (naming `what`) when the budget does not fit; Ok otherwise.
Status check_budget_snapshot(const MemInfoSnapshot& snap, uint64_t requested_bytes, uint64_t reserve_bytes,
                             uint64_t hot_mmap_floor_bytes, const char* what);
inline Status check_budget_snapshot(const MemInfoSnapshot& snap, uint64_t requested_bytes, uint64_t reserve_bytes,
                                    const char* what) {
    return check_budget_snapshot(snap, requested_bytes, reserve_bytes, 0u, what);
}
// KV budget: 0 => everything above (reserve + hot_mmap_floor); otherwise min(requested, eff_avail - reserve).
uint64_t kv_budget_from_snapshot(const MemInfoSnapshot& snap, uint64_t requested_bytes,
                                 uint64_t reserve_bytes, uint64_t hot_mmap_floor_bytes) noexcept;
inline uint64_t kv_budget_from_snapshot(const MemInfoSnapshot& snap, uint64_t requested_bytes,
                                        uint64_t reserve_bytes) noexcept {
    return kv_budget_from_snapshot(snap, requested_bytes, reserve_bytes, 0u);
}
inline uint64_t os_reserve_for(bool earlyoom_active) noexcept {
    return earlyoom_active ? kOsReserveEarlyoomBytes : kOsReserveNoEarlyoomBytes;
}
// Allocation-time guard: enforced on Linux for allocations >= kOomGuardThresholdBytes; Ok otherwise.
Status guard_large_alloc(uint64_t bytes, const char* what);

#if STATOR_HAS_CUDA
inline Status cuda_err(cudaError_t e, const char* what) {
    const ErrorCode code = (e == cudaErrorMemoryAllocation) ? ErrorCode::OutOfMemory : ErrorCode::BackendError;
    return Status::Err(code, std::string(what) + ": " + cudaGetErrorString(e));
}
#endif

} // namespace detail

// -------------------------------------------------------------------------------------------------
// Buffers
// -------------------------------------------------------------------------------------------------
struct CudaBufferImpl {
    MemKind                                kind        = MemKind::Device;
    void*                                  alloc_base  = nullptr;  // pointer returned by the allocator
    uint64_t                               alloc_bytes = 0;        // bytes actually allocated (incl. slack)
    std::shared_ptr<std::atomic<uint64_t>> accounting;             // device-wide live-bytes counter

    CudaBufferImpl() = default;
    CudaBufferImpl(const CudaBufferImpl&) = delete;
    CudaBufferImpl& operator=(const CudaBufferImpl&) = delete;
    ~CudaBufferImpl();
};

// -------------------------------------------------------------------------------------------------
// Device
// -------------------------------------------------------------------------------------------------
class CudaDeviceImpl final : public CudaDevice {
public:
    CudaDeviceImpl() = default;
    ~CudaDeviceImpl() override;

    Status init(int device_id);

    const DeviceCapabilities& caps() const noexcept override { return caps_; }
    uint64_t current_allocated_bytes() const noexcept override {
        return accounting_->load(std::memory_order_relaxed);
    }
    uint64_t kv_budget_bytes(uint64_t requested_budget) const noexcept override;

    Status alloc_device(uint64_t bytes, uint64_t alignment, CudaBuffer* out) override;
    Status alloc_managed(uint64_t bytes, uint64_t alignment, CudaBuffer* out) override;
    Status alloc_pinned_mapped(uint64_t bytes, CudaBuffer* out) override;
    Status alloc_unwired_host(uint64_t bytes, CudaBuffer* out) override;

    void* cublaslt_handle() const noexcept override { return cublaslt_; }
    int   device_id() const noexcept { return caps_.device_id; }

private:
    Status alloc_kind(MemKind kind, uint64_t bytes, uint64_t alignment, CudaBuffer* out);

    DeviceCapabilities                     caps_;
    std::shared_ptr<std::atomic<uint64_t>> accounting_ = std::make_shared<std::atomic<uint64_t>>(0);
    void*                                  cublaslt_   = nullptr;
};

// -------------------------------------------------------------------------------------------------
// Graph pool (owned by each CudaStream; keyed by GraphKey)
// -------------------------------------------------------------------------------------------------
struct GraphKeyHash {
    size_t operator()(const GraphKey& k) const noexcept {
        uint64_t v = (static_cast<uint64_t>(k.step_kind) << 48) | (static_cast<uint64_t>(k.rows) << 32) |
                     (static_cast<uint64_t>(k.batch_bucket) << 16) | (static_cast<uint64_t>(k.spec_mode) << 8) |
                     static_cast<uint64_t>(k.flags);
        v ^= v >> 33;
        v *= 0xff51afd7ed558ccdULL;
        v ^= v >> 33;
        return static_cast<size_t>(v);
    }
};

struct GraphEntry {
    void*                   exec = nullptr;  // cudaGraphExec_t (CUDA builds)
    std::function<Status()> replay;          // host fallback: the "captured" work
};

struct CudaGraphPoolImpl {
    CudaGraphPoolImpl() = default;
    CudaGraphPoolImpl(const CudaGraphPoolImpl&) = delete;
    CudaGraphPoolImpl& operator=(const CudaGraphPoolImpl&) = delete;
    ~CudaGraphPoolImpl();

    bool   contains(const GraphKey& key) const noexcept;
    bool   lookup(const GraphKey& key, GraphEntry* out) const;
    // Inserts or replaces; a replaced entry's cudaGraphExec_t is destroyed.
    void   insert(const GraphKey& key, GraphEntry&& entry);
    // Destroys every cudaGraphExec_t. Callers must have synchronized the owning stream first.
    void   clear() noexcept;
    size_t size() const noexcept;

private:
    mutable std::mutex                                       mu_;
    std::unordered_map<GraphKey, GraphEntry, GraphKeyHash>   entries_;
};

} // namespace stator
