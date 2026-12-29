// tests/cuda/test_vmm_slab.cpp — Real GB10 GPU & host-fallback unit + property test for:
//   1. `stator::cuda::VmmSlabPool` (`cuMemAddressReserve` + `cuMemCreate` + `cuMemMap` + `cuMemSetAccess` +
//      `cuMemUnmap` + `cuMemRelease` backed by `armature::cache::ChunkedSlabPlanner`):
//        * VA stability across `grow` (base pointer never moves -> 0 CUDA Graph recaptures, 0 2x copy spike)
//        * Sentinel write/readback via `cudaMemcpy` (or `memcpy` on host-fallback) across grow & shrink
//        * Ephemeral `lease_scratch` / `release` reusing free physical granules (0 extra creates)
//        * `trim`, OOM budget exhaustion atomicity, and randomized state-machine `check_invariants()`
//   2. `OomGuard` GB10 UMA hot-mmap working-set floor (`STATOR_HOT_MMAP_FLOOR_MB`, `register_hot_mmap_bytes`,
//      `ScopedHotMmapRegistration`, `plan_uma_memory_budget`).

#include "cuda/cuda_internal.hpp"
#include "cuda/oom_guard.hpp"
#include "cuda/vmm_slab.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#if STATOR_HAS_CUDA
#  include <cuda_runtime.h>
#endif

namespace {

using namespace stator;
using namespace stator::cuda;

#define CHECK(cond)                                                                    \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond);     \
            std::abort();                                                              \
        }                                                                              \
    } while (0)

#define CHECK_OK(expr)                                                                          \
    do {                                                                                        \
        const Status st__ = (expr);                                                             \
        if (!st__.ok()) {                                                                       \
            std::fprintf(stderr, "[FAIL] %s:%d: %s -> %s\n", __FILE__, __LINE__, #expr,         \
                         st__.message.c_str());                                                 \
            std::abort();                                                                       \
        }                                                                                       \
    } while (0)

constexpr uint64_t kMiB = 1ULL << 20;
constexpr uint64_t kGiB = 1ULL << 30;

void copy_h2d(uint64_t dst_dev, const void* src_host, size_t bytes) {
#if STATOR_HAS_CUDA
    const cudaError_t e = cudaMemcpy(reinterpret_cast<void*>(static_cast<uintptr_t>(dst_dev)), src_host, bytes,
                                     cudaMemcpyHostToDevice);
    if (e != cudaSuccess) {
        std::fprintf(stderr, "[FAIL] cudaMemcpy H2D: %s\n", cudaGetErrorString(e));
        std::abort();
    }
#else
    std::memcpy(reinterpret_cast<void*>(static_cast<uintptr_t>(dst_dev)), src_host, bytes);
#endif
}

void copy_d2h(void* dst_host, uint64_t src_dev, size_t bytes) {
#if STATOR_HAS_CUDA
    const cudaError_t e = cudaMemcpy(dst_host, reinterpret_cast<const void*>(static_cast<uintptr_t>(src_dev)), bytes,
                                     cudaMemcpyDeviceToHost);
    if (e != cudaSuccess) {
        std::fprintf(stderr, "[FAIL] cudaMemcpy D2H: %s\n", cudaGetErrorString(e));
        std::abort();
    }
#else
    std::memcpy(dst_host, reinterpret_cast<const void*>(static_cast<uintptr_t>(src_dev)), bytes);
#endif
}

std::vector<uint32_t> make_sentinel(size_t count_u32, uint32_t salt) {
    std::vector<uint32_t> v(count_u32);
    for (size_t i = 0; i < count_u32; ++i) {
        v[i] = static_cast<uint32_t>((i * 2654435761ULL) ^ (uint64_t(salt) * 0x9E3779B9ULL));
    }
    return v;
}

void check_inv(const VmmSlabPool& pool) {
    std::string why;
    if (!pool.check_invariants(&why)) {
        std::fprintf(stderr, "[FAIL] VmmSlabPool invariant violated: %s\n", why.c_str());
        std::abort();
    }
}

// =====================================================================================================================
// 1. OomGuard hot-mmap working-set floor (pure host)
// =====================================================================================================================
void test_oom_guard_hot_mmap_floor() {
    std::printf("[TEST 1] OomGuard GB10 UMA hot-mmap working-set floor...\n");

    CHECK(OomGuard::parse_hot_mmap_floor_mb(nullptr) == 0u);
    CHECK(OomGuard::parse_hot_mmap_floor_mb("") == 0u);
    CHECK(OomGuard::parse_hot_mmap_floor_mb("0") == 0u);
    CHECK(OomGuard::parse_hot_mmap_floor_mb("38912") == 38912ULL * kMiB); // 38 GiB Qwen4 PLE
    CHECK(OomGuard::parse_hot_mmap_floor_mb("-10") == 0u);
    CHECK(OomGuard::parse_hot_mmap_floor_mb("100MB") == 0u);
    CHECK(OomGuard::parse_hot_mmap_floor_mb("999999999999999999999") == 0u);

    // 121 GiB GB10 with 60 GiB MemAvailable, 10 GiB OS reserve, 38 GiB Qwen4 PLE mmap'd table:
    // Effective available = 22 GiB; headroom above 10 GiB OS reserve = 12 GiB.
    MemInfoSnapshot gb10{};
    gb10.mem_total_bytes     = 121ULL * kGiB;
    gb10.mem_available_bytes = 60ULL * kGiB;
    const uint64_t ple_floor = 38ULL * kGiB;
    const uint64_t os_res    = 10ULL * kGiB;

    CHECK(OomGuard::effective_available_bytes(gb10, ple_floor) == 22ULL * kGiB);
    CHECK(OomGuard::effective_available_bytes(gb10, 80ULL * kGiB) == 0u); // clamps at 0, no underflow

    CHECK(detail::budget_fits(gb10, 12ULL * kGiB, os_res, ple_floor));
    CHECK(!detail::budget_fits(gb10, 12ULL * kGiB + 1u, os_res, ple_floor));
    CHECK(detail::kv_budget_from_snapshot(gb10, 0u, os_res, ple_floor) == 12ULL * kGiB);
    CHECK(detail::kv_budget_from_snapshot(gb10, 8ULL * kGiB, os_res, ple_floor) == 8ULL * kGiB);
    CHECK(detail::kv_budget_from_snapshot(gb10, 20ULL * kGiB, os_res, ple_floor) == 12ULL * kGiB);

    const Status oom = detail::check_budget_snapshot(gb10, 16ULL * kGiB, os_res, ple_floor, "kv_pool_expand");
    CHECK(oom.code == ErrorCode::OutOfMemory);
    CHECK(oom.message.find("hot_mmap_floor") != std::string::npos);

    // Scoped registration tracks registered bytes cleanly and restores to 0.
    const uint64_t before = OomGuard::registered_hot_mmap_bytes();
    {
        ScopedHotMmapRegistration reg_ple(ple_floor);
        CHECK(OomGuard::registered_hot_mmap_bytes() == before + ple_floor);
        ScopedHotMmapRegistration reg_engram(4ULL * kGiB);
        CHECK(OomGuard::registered_hot_mmap_bytes() == before + ple_floor + 4ULL * kGiB);
        ScopedHotMmapRegistration moved = std::move(reg_engram);
        CHECK(reg_engram.bytes() == 0u);
        CHECK(moved.bytes() == 4ULL * kGiB);
        CHECK(OomGuard::registered_hot_mmap_bytes() == before + ple_floor + 4ULL * kGiB);
    }
    CHECK(OomGuard::registered_hot_mmap_bytes() == before);

    // Integration with armature::cache::plan_memory_budget via plan_uma_memory_budget.
    OomGuardConfig gcfg{};
    gcfg.os_reserve_bytes     = os_res;
    gcfg.hot_mmap_floor_bytes = ple_floor;
    armature::cache::MemoryBudgetRequest req{};
    req.page_bytes       = 64ULL * kMiB;
    req.kv_granule_bytes = 64ULL * kMiB;
    req.min_kv_pages     = 1u;
    armature::cache::MemoryBudgetPlan plan{};
    CHECK_OK(plan_uma_memory_budget(gb10, gcfg, req, &plan));
    CHECK(plan.kv_bytes == 12ULL * kGiB);
    CHECK(plan.kv_pages == 192u);
    CHECK(os_res + ple_floor + plan.kv_bytes + plan.slack_bytes == gb10.mem_available_bytes);
    std::printf("  -> PASS (kv_pages=%u, kv_bytes=%.1f GiB)\n", plan.kv_pages,
                double(plan.kv_bytes) / double(kGiB));
}

// =====================================================================================================================
// 2. VmmSlabPool real GPU / host-fallback tests
// =====================================================================================================================
void test_vmm_stable_va_grow_shrink_scratch_trim() {
    std::printf("[TEST 2] VmmSlabPool stable-VA grow, sentinel integrity, scratch lease & trim...\n");

    const VmmCapabilities caps = VmmSlabPool::probe(0);
    std::printf("  probe(dev=0): supported=%d host_fallback=%d min_gran=%llu MiB rec_gran=%llu MiB\n",
                caps.supported ? 1 : 0, caps.host_fallback ? 1 : 0,
                static_cast<unsigned long long>(caps.min_granularity_bytes / kMiB),
                static_cast<unsigned long long>(caps.rec_granularity_bytes / kMiB));
    CHECK(caps.supported);
    CHECK(caps.min_granularity_bytes == 2ULL * kMiB);

    // Use 2 MiB granules in tests for speed (matches confirmed GB10 min/rec granularity).
    const uint64_t gran = 2ULL * kMiB;
    VmmSlabConfig cfg{};
    cfg.device_id         = 0;
    cfg.granule_bytes     = gran;
    cfg.alignment_bytes   = 2ULL * kMiB;
    cfg.max_granules      = 8u;
    cfg.enforce_oom_guard = true;

    std::unique_ptr<VmmSlabPool> pool;
    CHECK_OK(VmmSlabPool::create(cfg, &pool));
    check_inv(*pool);

    // Reserve 16 MiB virtual space (8 granules) with 0 mapped initially.
    uint32_t kv_reg = 0u;
    CHECK_OK(pool->reserve(8u * gran, &kv_reg));
    const uint64_t base_va = pool->region_dev_addr(kv_reg);
    CHECK(base_va != 0u);
    CHECK((base_va % (2ULL * kMiB)) == 0u);
    CHECK(pool->region_reserved_bytes(kv_reg) == 8u * gran);
    CHECK(pool->region_mapped_bytes(kv_reg) == 0u);
    check_inv(*pool);

    // Grow to 2 granules (4 MiB) and write sentinel pattern across all 4 MiB.
    CHECK_OK(pool->grow(kv_reg, 2u * gran));
    CHECK(pool->region_dev_addr(kv_reg) == base_va);
    CHECK(pool->region_mapped_bytes(kv_reg) == 2u * gran);
    CHECK(pool->stats().mapped_granules == 2u);
    CHECK(pool->stats().allocated_granules == 2u);
    check_inv(*pool);

    const size_t n_u32_2g = static_cast<size_t>((2u * gran) / sizeof(uint32_t));
    const auto pat_a = make_sentinel(n_u32_2g, 0xA11CEu);
    copy_h2d(base_va, pat_a.data(), 2u * gran);

    // Grow to 4 granules (8 MiB) WITHOUT moving base_va!
    CHECK_OK(pool->grow(kv_reg, 4u * gran));
    CHECK(pool->region_dev_addr(kv_reg) == base_va);
    CHECK(pool->region_mapped_bytes(kv_reg) == 4u * gran);
    CHECK(pool->stats().mapped_granules == 4u);
    CHECK(pool->stats().allocated_granules == 4u);
    check_inv(*pool);

    // Write sentinel B into the newly mapped [4 MiB, 8 MiB) tail.
    const auto pat_b = make_sentinel(n_u32_2g, 0xB0B0u);
    copy_h2d(base_va + 2u * gran, pat_b.data(), 2u * gran);

    // Read back all 8 MiB and verify previous 4 MiB survived 100% intact!
    std::vector<uint32_t> readback(2u * n_u32_2g, 0u);
    copy_d2h(readback.data(), base_va, 4u * gran);
    CHECK(std::memcmp(readback.data(), pat_a.data(), 2u * gran) == 0);
    CHECK(std::memcmp(readback.data() + n_u32_2g, pat_b.data(), 2u * gran) == 0);

    // Shrink 4 -> 2 granules: 2 granules move to free list, first 4 MiB intact, base_va unchanged.
    CHECK_OK(pool->shrink(kv_reg, 2u * gran));
    CHECK(pool->region_dev_addr(kv_reg) == base_va);
    CHECK(pool->region_mapped_bytes(kv_reg) == 2u * gran);
    CHECK(pool->stats().mapped_granules == 2u);
    CHECK(pool->stats().free_granules == 2u);
    CHECK(pool->stats().allocated_granules == 4u);
    check_inv(*pool);

    // Ephemeral scratch lease (4 MiB = 2 granules) MUST reuse the 2 free granules (zero new cuMemCreate!).
    const uint64_t creates_before_lease = pool->total_creates();
    uint32_t scratch_reg = 0u;
    CHECK_OK(pool->lease_scratch(2u * gran, &scratch_reg));
    CHECK(pool->total_creates() == creates_before_lease);
    CHECK(pool->stats().scratch_granules == 2u);
    CHECK(pool->stats().free_granules == 0u);
    CHECK(pool->region_dev_addr(scratch_reg) != 0u);
    CHECK(pool->region_dev_addr(scratch_reg) != base_va);
    check_inv(*pool);

    // Write + readback sentinel on scratch, and verify KV region was completely isolated/untouched.
    const auto pat_s = make_sentinel(n_u32_2g, 0x5C7A7C4u);
    copy_h2d(pool->region_dev_addr(scratch_reg), pat_s.data(), 2u * gran);
    std::vector<uint32_t> scratch_rb(n_u32_2g, 0u);
    copy_d2h(scratch_rb.data(), pool->region_dev_addr(scratch_reg), 2u * gran);
    CHECK(std::memcmp(scratch_rb.data(), pat_s.data(), 2u * gran) == 0);

    std::vector<uint32_t> kv_rb(n_u32_2g, 0u);
    copy_d2h(kv_rb.data(), base_va, 2u * gran);
    CHECK(std::memcmp(kv_rb.data(), pat_a.data(), 2u * gran) == 0);

    // Release scratch -> granules return to free list -> trim(0) destroys them.
    CHECK_OK(pool->release(scratch_reg));
    CHECK(pool->stats().scratch_granules == 0u);
    CHECK(pool->stats().free_granules == 2u);
    CHECK(pool->region_dev_addr(scratch_reg) == 0u);
    check_inv(*pool);

    const uint64_t destroys_before = pool->total_destroys();
    CHECK_OK(pool->trim(0u));
    CHECK(pool->stats().free_granules == 0u);
    CHECK(pool->stats().allocated_granules == 2u);
    CHECK(pool->total_destroys() == destroys_before + 2u);
    check_inv(*pool);

    // Budget exhaustion (max_granules = 8): growing beyond 8 granules must fail atomically with OutOfMemory.
    uint32_t reg2 = 0u;
    CHECK_OK(pool->reserve(8u * gran, &reg2));
    CHECK(pool->grow(reg2, 7u * gran).code == ErrorCode::OutOfMemory);
    CHECK(pool->region_mapped_bytes(reg2) == 0u);
    check_inv(*pool);

    CHECK_OK(pool->release(reg2));
    CHECK_OK(pool->release(kv_reg));
    CHECK_OK(pool->trim(0u));
    CHECK(pool->stats().allocated_granules == 0u);
    CHECK(pool->stats().regions == 0u);
    check_inv(*pool);
    std::printf("  -> PASS (creates=%llu maps=%llu unmaps=%llu destroys=%llu)\n",
                static_cast<unsigned long long>(pool->total_creates()),
                static_cast<unsigned long long>(pool->total_maps()),
                static_cast<unsigned long long>(pool->total_unmaps()),
                static_cast<unsigned long long>(pool->total_destroys()));
}

// =====================================================================================================================
// 3. Deterministic randomized property test for VmmSlabPool
// =====================================================================================================================
void test_vmm_randomized_property() {
    std::printf("[TEST 3] VmmSlabPool deterministic randomized state-machine property test...\n");
    const uint64_t gran = 2ULL * kMiB;
    VmmSlabConfig cfg{};
    cfg.device_id         = 0;
    cfg.granule_bytes     = gran;
    cfg.alignment_bytes   = 2ULL * kMiB;
    cfg.max_granules      = 10u;
    cfg.enforce_oom_guard = true;

    std::unique_ptr<VmmSlabPool> pool;
    CHECK_OK(VmmSlabPool::create(cfg, &pool));

    struct Shadow {
        uint32_t id      = 0;
        uint64_t base_va = 0;
        uint32_t max_g   = 0;
        uint32_t map_g   = 0;
        bool     scratch = false;
        std::vector<uint32_t> tag_per_granule; // first 64 u32s at granule start
    };
    std::vector<Shadow> live;
    uint64_t rng = 0x57A70A77ULL;
    auto next_u32 = [&]() -> uint32_t {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<uint32_t>(rng >> 32);
    };

    constexpr size_t kProbeU32 = 64;
    std::vector<uint32_t> probe_buf(kProbeU32);

    for (uint32_t step = 0; step < 64u; ++step) {
        const uint32_t op = next_u32() % 6u;
        if (op == 0u && live.size() < 4u) {
            const uint32_t max_g = 1u + (next_u32() % 4u);
            uint32_t id = 0u;
            CHECK_OK(pool->reserve(uint64_t(max_g) * gran, &id));
            live.push_back(Shadow{id, pool->region_dev_addr(id), max_g, 0u, false, {}});
        } else if (op == 1u && !live.empty()) {
            Shadow& s = live[next_u32() % live.size()];
            if (!s.scratch) {
                const uint32_t target = 1u + (next_u32() % s.max_g);
                const uint32_t prev   = s.map_g;
                const Status   st     = pool->grow(s.id, uint64_t(target) * gran);
                if (st.ok()) {
                    CHECK(pool->region_dev_addr(s.id) == s.base_va);
                    if (target > prev) {
                        for (uint32_t g = prev; g < target; ++g) {
                            const uint32_t tag = (step << 8) | g;
                            const auto pat = make_sentinel(kProbeU32, tag);
                            copy_h2d(s.base_va + uint64_t(g) * gran, pat.data(), kProbeU32 * sizeof(uint32_t));
                            s.tag_per_granule.push_back(tag);
                        }
                        s.map_g = target;
                    }
                    // Verify all previous granules survived intact!
                    for (uint32_t g = 0; g < s.map_g; ++g) {
                        const auto want = make_sentinel(kProbeU32, s.tag_per_granule[g]);
                        copy_d2h(probe_buf.data(), s.base_va + uint64_t(g) * gran, kProbeU32 * sizeof(uint32_t));
                        CHECK(probe_buf == want);
                    }
                } else {
                    CHECK(st.code == ErrorCode::OutOfMemory);
                    CHECK(pool->region_mapped_bytes(s.id) == uint64_t(prev) * gran);
                }
            }
        } else if (op == 2u && !live.empty()) {
            Shadow& s = live[next_u32() % live.size()];
            if (!s.scratch && s.map_g > 0u) {
                const uint32_t target = next_u32() % s.map_g;
                CHECK_OK(pool->shrink(s.id, uint64_t(target) * gran));
                s.map_g = target;
                s.tag_per_granule.resize(target);
                CHECK(pool->region_dev_addr(s.id) == s.base_va);
            }
        } else if (op == 3u && live.size() < 4u) {
            const uint32_t g = 1u + (next_u32() % 3u);
            uint32_t id = 0u;
            const Status st = pool->lease_scratch(uint64_t(g) * gran, &id);
            if (st.ok()) {
                live.push_back(Shadow{id, pool->region_dev_addr(id), g, g, true, {}});
            } else {
                CHECK(st.code == ErrorCode::OutOfMemory);
            }
        } else if (op == 4u && !live.empty()) {
            const size_t idx = next_u32() % live.size();
            CHECK_OK(pool->release(live[idx].id));
            live.erase(live.begin() + static_cast<std::ptrdiff_t>(idx));
        } else {
            CHECK_OK(pool->trim(next_u32() % 3u));
        }
        check_inv(*pool);
    }

    for (const auto& s : live) CHECK_OK(pool->release(s.id));
    CHECK_OK(pool->trim(0u));
    check_inv(*pool);
    CHECK(pool->stats().allocated_granules == 0u);
    std::printf("  -> PASS\n");
}

} // namespace

int main() {
    test_oom_guard_hot_mmap_floor();

#if STATOR_HAS_CUDA
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        std::printf("[SKIP] No CUDA GPU present; host OOM guard tests passed.\n");
        return 77;
    }
    const VmmCapabilities caps = VmmSlabPool::probe(0);
    if (!caps.supported) {
        std::printf("[SKIP] Device 0 does not support CUDA VMM; host OOM guard tests passed.\n");
        return 77;
    }
#endif

    test_vmm_stable_va_grow_shrink_scratch_trim();
    test_vmm_randomized_property();
    std::printf("All test_vmm_slab tests PASSED.\n");
    return 0;
}
