#pragma once

// include/stator/cuda_ctx.hpp — Pure-C++20 Interface to CUDA / Blackwell Runtime (src/cuda/*.cpp)
// Zero <cuda_runtime.h> leakage required in pure C++ host translation units.

#include "stator/types.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>

namespace stator {

struct CudaBufferImpl;
struct CudaStreamImpl;
struct CudaGraphPoolImpl;

enum class MemKind : uint8_t {
    Device       = 0,  // cudaMalloc (preferred GPU memory; coherent on GB10)
    Managed      = 1,  // cudaMallocManaged (HMM/ATS unified)
    PinnedHost   = 2,  // cudaHostAllocMapped (pinned CPU/GPU zero-copy)
    UnwiredHost  = 3,  // mmap / posix_memalign pageable buffer (reclaimable)
};

struct BufferView {
    CudaBufferImpl* buffer   = nullptr;
    uint64_t        offset   = 0;
    uint64_t        size     = 0;
    void*           host_ptr = nullptr; // Non-null for PinnedHost / UnwiredHost / Managed
    uint64_t        dev_addr = 0;       // Device virtual address (uintptr_t)

    bool valid() const noexcept { return dev_addr != 0 && size > 0; }

    template <typename T = void>
    T* dev_ptr() const noexcept {
        return reinterpret_cast<T*>(static_cast<uintptr_t>(dev_addr));
    }

    BufferView slice(uint64_t rel_offset, uint64_t len) const noexcept {
        return BufferView{
            buffer,
            offset + rel_offset,
            len,
            host_ptr ? static_cast<uint8_t*>(host_ptr) + rel_offset : nullptr,
            dev_addr ? (dev_addr + rel_offset) : 0,
        };
    }
};

struct CudaBuffer {
    std::shared_ptr<CudaBufferImpl> impl;
    uint64_t size     = 0;
    void*    host_ptr = nullptr;
    uint64_t dev_addr = 0;
    MemKind  kind     = MemKind::Device;

    bool valid() const noexcept { return impl != nullptr && size > 0; }

    BufferView view(uint64_t off = 0, uint64_t len = UINT64_MAX) const noexcept {
        uint64_t actual = (len == UINT64_MAX) ? (size - off) : len;
        return BufferView{
            impl.get(),
            off,
            actual,
            host_ptr ? static_cast<uint8_t*>(host_ptr) + off : nullptr,
            dev_addr ? (dev_addr + off) : 0,
        };
    }
};

struct DeviceCapabilities {
    std::string name;
    int         device_id                    = 0;
    int         sm_major                     = 0;
    int         sm_minor                     = 0;
    ArchTier    arch_tier                    = ArchTier::Unknown;
    uint32_t    sm_count                     = 0;
    uint64_t    l2_cache_bytes               = 0;
    uint64_t    shared_mem_per_block_optin   = 0;
    uint64_t    total_memory_bytes           = 0;
    uint64_t    available_memory_bytes       = 0;
    bool        integrated                   = false;
    bool        managed_memory               = false;
    bool        pageable_host_page_tables    = false;
    bool        supports_fp4_mma             = false;
    bool        supports_fp8_mma             = false;
    bool        supports_tcgen05             = false; // True only on SM100a; FALSE on SM121a GB10!
    bool        earlyoom_active              = false;
    uint64_t    os_reserve_bytes             = 10ULL * 1024 * 1024 * 1024;
};

struct MemInfoSnapshot {
    uint64_t mem_total_bytes     = 0;
    uint64_t mem_available_bytes = 0;
    uint64_t swap_total_bytes    = 0;
    uint64_t swap_free_bytes     = 0;
};

struct OomGuardConfig {
    uint64_t os_reserve_bytes     = 0; // 0 => OomGuard::recommended_os_reserve_bytes()
    uint64_t hot_mmap_floor_bytes = 0; // 0 => OomGuard::hot_mmap_floor_bytes() (env + registered)
};

// Pre-allocation OOM guard reading /proc/meminfo before heavy GB10 allocations.
class OomGuard {
public:
    static Status   read_meminfo(MemInfoSnapshot* out);
    static bool     is_earlyoom_active() noexcept;
    static uint64_t recommended_os_reserve_bytes() noexcept;
    static Status   check_budget(uint64_t requested_bytes, uint64_t os_reserve_bytes, const char* what);
    static Status   check_budget(uint64_t requested_bytes, const OomGuardConfig& cfg, const char* what);

    // GB10 UMA hot-set protection: Linux MemAvailable counts clean mmap'd weight/table files
    // (e.g. Qwen4 PLE 38 GiB, DSV41 Engram) as reclaimable page cache. Track resident hot-mmap
    // working sets plus optional STATOR_HOT_MMAP_FLOOR_MB (MiB) and subtract from MemAvailable
    // before admitting KV pool expansion.
    static uint64_t parse_hot_mmap_floor_mb(const char* env_val) noexcept;
    static uint64_t env_hot_mmap_floor_bytes() noexcept;
    static void     register_hot_mmap_bytes(uint64_t bytes) noexcept;
    static void     unregister_hot_mmap_bytes(uint64_t bytes) noexcept;
    static uint64_t registered_hot_mmap_bytes() noexcept;
    static uint64_t hot_mmap_floor_bytes() noexcept;
    static uint64_t effective_available_bytes(const MemInfoSnapshot& snap,
                                              uint64_t hot_mmap_floor_bytes) noexcept;
};

// CUDA execution context: device selection, unified/device allocation, OOM guard, cuBLASLt handle.
class CudaDevice {
public:
    virtual ~CudaDevice() = default;

    static Status create(std::unique_ptr<CudaDevice>* out, int device_id = 0);

    virtual const DeviceCapabilities& caps() const noexcept = 0;
    virtual uint64_t current_allocated_bytes() const noexcept = 0;
    virtual uint64_t kv_budget_bytes(uint64_t requested_budget) const noexcept = 0;

    // Allocate device memory (`cudaMalloc`, preferred for wired weights & scratch on GB10).
    virtual Status alloc_device(uint64_t bytes, uint64_t alignment, CudaBuffer* out) = 0;

    // Allocate managed memory (`cudaMallocManaged`).
    virtual Status alloc_managed(uint64_t bytes, uint64_t alignment, CudaBuffer* out) = 0;

    // Allocate pinned zero-copy mapped host memory (`cudaHostAllocMapped`).
    virtual Status alloc_pinned_mapped(uint64_t bytes, CudaBuffer* out) = 0;

    // Allocate unwired pageable 16 KiB aligned buffer (excluded from CUDA pinned pool).
    virtual Status alloc_unwired_host(uint64_t bytes, CudaBuffer* out) = 0;

    // Raw opaque cublasLtHandle_t pointer (avoids leaking <cublasLt.h> into public headers).
    virtual void* cublaslt_handle() const noexcept = 0;
};

// CUDA Graph capture key: (step_kind, R, batch_bucket, spec_mode, flags).
struct GraphKey {
    uint8_t  step_kind    = 0;  // 0=Decode, 1=Verify, 2=Draft
    uint16_t rows         = 1;  // R = 1..8 (or 12)
    uint16_t batch_bucket = 1;  // 1, 2, 4, 8, 16
    uint8_t  spec_mode    = 0;
    uint8_t  flags        = 0;

    bool operator==(const GraphKey& o) const noexcept {
        return step_kind == o.step_kind && rows == o.rows &&
               batch_bucket == o.batch_bucket && spec_mode == o.spec_mode && flags == o.flags;
    }
};

class CudaStream {
public:
    virtual ~CudaStream() = default;

    static Status create(CudaDevice& device, std::unique_ptr<CudaStream>* out);

    // Raw opaque cudaStream_t (cast to cudaStream_t inside .cu / cuda/*.cpp).
    virtual void* raw_stream() const noexcept = 0;

    virtual Status copy_h2d_async(const BufferView& dst, const void* src, uint64_t bytes) = 0;
    virtual Status copy_d2h_async(void* dst, const BufferView& src, uint64_t bytes) = 0;
    virtual Status copy_d2d_async(const BufferView& dst, const BufferView& src, uint64_t bytes) = 0;
    virtual Status memset_async(const BufferView& dst, int value, uint64_t bytes) = 0;

    // Record a monotonically increasing event and optionally wait/poll on CPU.
    virtual Status   record_event(uint64_t* out_event_value) = 0;
    virtual Status   wait_event(uint64_t event_value) = 0;
    virtual uint64_t completed_event_value() const noexcept = 0;
    virtual Status   synchronize() = 0;

    // CUDA Graph capture / launch helpers (device-indirection pattern: 0 recapture as ctx grows).
    virtual bool   has_graph(const GraphKey& key) const noexcept = 0;
    virtual Status capture_and_launch(const GraphKey& key, const std::function<Status()>& fn) = 0;
    virtual Status launch_graph(const GraphKey& key) = 0;
    virtual void   invalidate_graphs() noexcept = 0;

    virtual double last_gpu_duration_us() const noexcept = 0;
};

class MemoryArena {
public:
    virtual ~MemoryArena() = default;

    static Status create(CudaDevice& device, uint64_t capacity_bytes, std::unique_ptr<MemoryArena>* out);

    virtual Status   alloc(uint64_t bytes, uint64_t alignment, BufferView* out) = 0;
    virtual void     reset() noexcept = 0;
    virtual uint64_t used_bytes() const noexcept = 0;
    virtual uint64_t capacity_bytes() const noexcept = 0;
};

// Lock-free pinned-mapped feedback slot written by GPU sampler kernel and read by SSE thread.
struct alignas(64) TokenFeedbackSlot {
    int32_t  token_ids[kMaxTokensPerStep];
    uint32_t num_emitted;
    uint32_t seq_id;
    uint32_t step_index;
    uint32_t flags;             // bit 0 = EOS hit, bit 1 = ready
    uint64_t gpu_timestamp_ns;
};
static_assert(sizeof(TokenFeedbackSlot) == 64, "TokenFeedbackSlot fits in one 64 B cache line");

} // namespace stator
