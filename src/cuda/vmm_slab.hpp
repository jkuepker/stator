#pragma once

// src/cuda/vmm_slab.hpp — Stable-VA Growable GPU Slab Pool (`cuMemAddressReserve` + `cuMemCreate` + `cuMemMap`)
// backed by `armature::cache::ChunkedSlabPlanner`.
//
// Virtual address ranges are reserved once per region (`reserve`), while fixed-size physical granules
// (2 MiB-aligned, default 64 MiB chunks) are created/mapped/unmapped/destroyed on demand. Device pointers
// never move across `grow` or `shrink` (`0` CUDA Graph recaptures, `0` 2x copy memory spike on GB10 UMA).
//
// CUDA driver `cuMem*` entry points are resolved dynamically at runtime (`dlopen("libcuda.so.1")` / `dlsym`)
// so the module builds and degrades gracefully without extra link coupling. In host-fallback builds
// (`STATOR_HAS_CUDA == 0`), VA reservations use `mmap(PROT_NONE)` + `mprotect` to preserve identical
// stable-VA and granule-mapping semantics for unit/property tests.
//
// Pure C++20 header (zero <cuda.h> / <cuda_runtime.h> leakage).

#include "armature/page_ledger.hpp"
#include "stator/cuda_ctx.hpp"
#include "stator/types.hpp"

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>

namespace stator::cuda {

inline constexpr uint64_t kVmmDefaultAlignmentBytes = 2ULL << 20;  // 2 MiB (confirmed GB10 min/rec granularity)
inline constexpr uint64_t kVmmDefaultGranuleBytes   = 64ULL << 20; // 64 MiB default chunk

struct VmmSlabConfig {
    int      device_id         = 0;
    uint64_t granule_bytes     = kVmmDefaultGranuleBytes;
    uint64_t alignment_bytes   = kVmmDefaultAlignmentBytes;
    uint32_t max_granules      = 64u;
    bool     enforce_oom_guard = true;
};

struct VmmCapabilities {
    bool     supported             = false; // driver VMM entry points present & device attribute == 1
    bool     host_fallback         = false; // true when built with STATOR_HAS_CUDA == 0
    uint64_t min_granularity_bytes = 0;
    uint64_t rec_granularity_bytes = 0;
};

// Pure-C++20 mockable backend seam for deterministic host-side fault-injection testing of VmmSlabPool error recovery.
// When created via `create()`, VmmSlabPool uses the real CUDA driver (or host mmap fallback when STATOR_HAS_CUDA == 0).
struct VmmBackendOps {
    void*  ctx = nullptr;
    Status (*reserve_va)(void* ctx, uint64_t bytes, uint64_t align, uint64_t* out_va,
                         void** out_raw_alloc, uint64_t* out_raw_size) = nullptr;
    Status (*free_va)(void* ctx, uint64_t base_va, uint64_t bytes, void* raw_alloc, uint64_t raw_size) = nullptr;
    Status (*create_granule)(void* ctx, uint64_t bytes, uint64_t* out_handle) = nullptr;
    Status (*destroy_granule)(void* ctx, uint64_t handle) = nullptr;
    Status (*map_granule)(void* ctx, uint64_t va, uint64_t bytes, uint64_t handle) = nullptr;
    Status (*unmap_granule)(void* ctx, uint64_t va, uint64_t bytes) = nullptr;
};

// Not thread-safe; external synchronization required if shared across threads.
class VmmSlabPool final {
public:
    static VmmCapabilities probe(int device_id = 0) noexcept;
    static Status          create(const VmmSlabConfig& cfg, std::unique_ptr<VmmSlabPool>* out);
    static Status          create_with_ops(const VmmSlabConfig& cfg, const VmmBackendOps& ops,
                                           std::unique_ptr<VmmSlabPool>* out);

    ~VmmSlabPool();
    VmmSlabPool(const VmmSlabPool&)            = delete;
    VmmSlabPool& operator=(const VmmSlabPool&) = delete;

    // Reserve a contiguous virtual address range for up to `max_bytes` (rounded up to granule_bytes).
    // Maps zero physical granules initially. The returned region's base VA never moves across grow/shrink.
    Status reserve(uint64_t max_bytes, uint32_t* out_region);

    // Ensure at least `bytes` of `region` are backed by physical granules (all-or-nothing on OOM).
    Status grow(uint32_t region, uint64_t bytes);

    // Unmap tail granules beyond `bytes` (returned to free list; never shrinks below 0).
    // On partial driver failure, rolls back un-executed planner steps while preserving already-unmapped granules on
    // the free list so zero physical chunks are leaked or desynced.
    // Caller must ensure no GPU work is in flight on the unmapped range.
    Status shrink(uint32_t region, uint64_t bytes);

    // Atomically reserve + map an ephemeral scratch region sharing the same physical granule budget.
    // Release with `release(region)` when the prefill/workspace phase finishes.
    Status lease_scratch(uint64_t bytes, uint32_t* out_region);

    // Unmap all granules of `region` (returning them to the free list) and release its VA reservation.
    // On partial failure, preserves remaining mapped granules + VA reservation cleanly so retry never leaks VA/chunks.
    Status release(uint32_t region);

    // Release physical handles on the free list until at most `keep_free` remain.
    // Only pops granules whose destroy/cuMemRelease succeeded (never undercounts physical_bytes on driver error).
    Status trim(uint32_t keep_free = 0);

    // Region introspection (returns 0 / nullptr / invalid BufferView for unknown regions).
    uint64_t   region_dev_addr(uint32_t region) const noexcept;
    void*      region_host_ptr(uint32_t region) const noexcept;
    uint64_t   region_reserved_bytes(uint32_t region) const noexcept;
    uint64_t   region_mapped_bytes(uint32_t region) const noexcept;
    BufferView region_view(uint32_t region) const noexcept;

    armature::cache::SlabStats stats() const noexcept;
    uint64_t                   physical_bytes() const noexcept { return physical_bytes_; }
    const VmmSlabConfig&       config() const noexcept { return cfg_; }
    const VmmCapabilities&     capabilities() const noexcept { return caps_; }
    bool                       check_invariants(std::string* why = nullptr) const;

    // Lifetime op counters for telemetry & testing.
    uint64_t total_creates() const noexcept { return total_creates_; }
    uint64_t total_maps() const noexcept { return total_maps_; }
    uint64_t total_unmaps() const noexcept { return total_unmaps_; }
    uint64_t total_destroys() const noexcept { return total_destroys_; }

private:
    struct VaRegion {
        uint64_t base_va        = 0;
        uint64_t reserved_bytes = 0;
        void*    raw_alloc      = nullptr; // host-fallback only: original mmap base
        uint64_t raw_size       = 0;       // host-fallback only: original mmap size
        bool     scratch        = false;
    };

    struct SlotKey {
        uint32_t region = 0;
        uint64_t offset = 0;
        bool operator==(const SlotKey&) const = default;
    };
    struct SlotKeyHash {
        size_t operator()(const SlotKey& k) const noexcept {
            return static_cast<size_t>(k.offset ^ (uint64_t(k.region) * 0x9E3779B97F4A7C15ULL));
        }
    };

    VmmSlabPool(const VmmSlabConfig& cfg, const VmmCapabilities& caps,
                const armature::cache::ChunkedSlabConfig& planner_cfg, const VmmBackendOps* custom_ops);

    Status reserve_va(uint64_t reserved_bytes, VaRegion* out);
    Status free_va(const VaRegion& r) noexcept;
    Status execute_ops(const std::vector<armature::cache::SlabOp>& ops, bool rollback_on_error,
                       size_t* out_completed = nullptr);
    void   rollback_ops(const std::vector<armature::cache::SlabOp>& ops, size_t count) noexcept;
    Status check_oom_for_new_granules(uint32_t new_granules, const char* what) const;
    uint64_t granules_for(uint64_t bytes) const noexcept;

    VmmSlabConfig                          cfg_;
    VmmCapabilities                        caps_;
    VmmBackendOps                          ops_{};
    bool                                   has_custom_ops_ = false;
    uint64_t                               eff_align_ = kVmmDefaultAlignmentBytes;
    armature::cache::ChunkedSlabPlanner    planner_;
    std::map<uint32_t, VaRegion>           regions_;
    std::unordered_map<uint32_t, uint64_t> handles_; // granule id -> CUmemGenericAllocationHandle (or 1 on host)
    std::unordered_map<SlotKey, uint32_t, SlotKeyHash> mapped_slots_;
    uint64_t                               physical_bytes_ = 0;

    uint64_t total_creates_  = 0;
    uint64_t total_maps_     = 0;
    uint64_t total_unmaps_   = 0;
    uint64_t total_destroys_ = 0;
};

} // namespace stator::cuda
