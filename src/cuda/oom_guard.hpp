#pragma once

// src/cuda/oom_guard.hpp — GB10 UMA Hot-Set Protection & armature MemoryBudgetPlanner bridge.
//
// Linux `/proc/meminfo` MemAvailable counts clean `mmap`ped tables (such as Qwen4 PLE 38 GiB and
// DeepSeek-V4.1 Engram tables) as reclaimable page cache. On unified-memory GB10 hosts, letting KV pool
// expansion consume that headroom silently evicts hot tables and triggers NVMe page-fault stalls or swap
// hangs. `OomGuard` tracks registered hot-mmap working sets plus optional `STATOR_HOT_MMAP_FLOOR_MB`
// (MiB) and integrates directly with `armature::cache::plan_memory_budget`.
//
// Pure C++20 header (zero CUDA/OS headers).

#include "armature/page_ledger.hpp"
#include "stator/cuda_ctx.hpp"

#include <cstdint>
#include <utility>

namespace stator::cuda {

inline constexpr const char* kHotMmapFloorEnv = "STATOR_HOT_MMAP_FLOOR_MB";

// RAII registration of a hot file-backed mmap table with `OomGuard`.
class ScopedHotMmapRegistration {
public:
    ScopedHotMmapRegistration() = default;
    explicit ScopedHotMmapRegistration(uint64_t bytes) noexcept : bytes_(bytes) {
        if (bytes_ != 0u) OomGuard::register_hot_mmap_bytes(bytes_);
    }
    ~ScopedHotMmapRegistration() { reset(); }

    ScopedHotMmapRegistration(const ScopedHotMmapRegistration&)            = delete;
    ScopedHotMmapRegistration& operator=(const ScopedHotMmapRegistration&) = delete;

    ScopedHotMmapRegistration(ScopedHotMmapRegistration&& o) noexcept
        : bytes_(std::exchange(o.bytes_, 0u)) {}

    ScopedHotMmapRegistration& operator=(ScopedHotMmapRegistration&& o) noexcept {
        if (this != &o) {
            reset();
            bytes_ = std::exchange(o.bytes_, 0u);
        }
        return *this;
    }

    void reset() noexcept {
        if (bytes_ != 0u) {
            OomGuard::unregister_hot_mmap_bytes(bytes_);
            bytes_ = 0u;
        }
    }

    uint64_t bytes() const noexcept { return bytes_; }

private:
    uint64_t bytes_ = 0u;
};

// Combines a `/proc/meminfo` snapshot + `OomGuardConfig` (OS reserve & hot-mmap working floor) with
// `armature::cache::plan_memory_budget`.
//   * If `req.total_bytes == 0`, uses `snap.mem_available_bytes`.
//   * If `req.reserve_bytes == 0`, fills `guard_cfg.os_reserve_bytes` (or recommended OS reserve).
//   * Ensures `req.hot_mmap_floor_bytes >= resolved_floor` (from `guard_cfg` or `OomGuard::hot_mmap_floor_bytes()`).
Status plan_uma_memory_budget(const MemInfoSnapshot& snap,
                              const OomGuardConfig& guard_cfg,
                              armature::cache::MemoryBudgetRequest req,
                              armature::cache::MemoryBudgetPlan* out);

// Live host variant: reads `/proc/meminfo` via `OomGuard::read_meminfo` and calls `plan_uma_memory_budget`.
Status plan_uma_memory_budget(const OomGuardConfig& guard_cfg,
                              armature::cache::MemoryBudgetRequest req,
                              armature::cache::MemoryBudgetPlan* out);

} // namespace stator::cuda
