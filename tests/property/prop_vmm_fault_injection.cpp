// tests/property/prop_vmm_fault_injection.cpp — Targeted regression + 5,000-op deterministic fault-injection
// property test for `stator::cuda::VmmSlabPool` error-path recovery:
//   * Partial `shrink` failure -> rolls back un-executed planner steps, returns already-unmapped chunks to free list
//   * Partial `release` failure -> retains VA + remaining mapped chunks (zero VA/chunk leak), frees VA once unmapped
//   * `release` `free_va` failure -> retains empty VA region cleanly for retry
//   * Partial `trim` failure -> pops ONLY successfully destroyed chunks (never undercounts physical_bytes_)
//   * `grow` / `lease_scratch` partial failure -> atomic rollback with exact handle & VA conservation
//   * 5,000 randomized reserve/grow/shrink/lease_scratch/release/trim ops with 5% driver fault injection asserting
//     exact conservation of physical handles, VA ranges, mapped slots, and `check_invariants()` after EVERY op!
//
// Pure C++20 host test via `VmmSlabPool::create_with_ops` (no GPU required; runs identically on macOS & Linux).

#include "cuda/vmm_slab.hpp"
#include "prop_runner.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using namespace stator;
using namespace stator::cuda;
using prop::Rng;

int g_checks = 0;
int g_fail   = 0;

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        ++g_checks;                                                                      \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
            ++g_fail;                                                                    \
        }                                                                                \
    } while (0)

#define CHECK_OK(expr)                                                                         \
    do {                                                                                       \
        const Status st__ = (expr);                                                            \
        ++g_checks;                                                                            \
        if (!st__.ok()) {                                                                      \
            std::fprintf(stderr, "[FAIL] %s:%d: %s -> %s\n", __FILE__, __LINE__, #expr,        \
                         st__.message.c_str());                                                \
            ++g_fail;                                                                          \
        }                                                                                      \
    } while (0)

constexpr uint64_t kGran = 2ULL << 20;  // 2 MiB granules

// Deterministic mock VMM driver tracking exact physical handles, VA reservations, and active VA->handle mappings.
struct MockVmmDriver {
    uint64_t next_va     = 0x100000000ULL;
    uint64_t next_handle = 1u;

    std::map<uint64_t, uint64_t>           live_vas;         // base_va -> reserved_bytes
    std::unordered_map<uint64_t, uint64_t> live_handles;     // handle -> bytes
    std::map<uint64_t, uint64_t>           mapped_va_slots;  // va -> handle

    // Fault injection controls:
    //   * deterministic one-shot countdowns (> 0 => fail when countdown reaches 1)
    //   * probabilistic fault mode (5% random failure via Rng, disabled during rollback/drain)
    int  fail_reserve_on = 0;
    int  fail_free_va_on = 0;
    int  fail_create_on  = 0;
    int  fail_destroy_on = 0;
    int  fail_map_on     = 0;
    int  fail_unmap_on   = 0;

    bool     random_faults = false;
    uint32_t fault_pct     = 5u;
    Rng      rng{0xFA017B00u};
    bool     in_rollback   = false;  // set externally only for rollback-free tests; default false

    uint64_t injected_faults = 0;

    bool should_fail(int* countdown) noexcept {
        if (*countdown > 0) {
            if (--(*countdown) == 0) {
                ++injected_faults;
                return true;
            }
            return false;
        }
        if (random_faults && !in_rollback && rng.below(100u) < fault_pct) {
            ++injected_faults;
            return true;
        }
        return false;
    }

    static Status cb_reserve_va(void* ctx, uint64_t bytes, uint64_t align, uint64_t* out_va, void** out_raw,
                                uint64_t* out_raw_size) {
        auto* m = static_cast<MockVmmDriver*>(ctx);
        if (m->should_fail(&m->fail_reserve_on)) {
            return Status::Err(ErrorCode::OutOfMemory, "mock: injected cuMemAddressReserve failure");
        }
        const uint64_t va = (m->next_va + align - 1u) / align * align;
        m->next_va        = va + bytes + align;
        m->live_vas.emplace(va, bytes);
        *out_va       = va;
        *out_raw      = nullptr;
        *out_raw_size = 0u;
        return Status::Ok();
    }

    static Status cb_free_va(void* ctx, uint64_t base_va, uint64_t bytes, void*, uint64_t) {
        auto* m = static_cast<MockVmmDriver*>(ctx);
        auto it = m->live_vas.find(base_va);
        if (it == m->live_vas.end() || it->second != bytes) {
            return Status::Err(ErrorCode::BackendError, "mock: free_va unknown or size-mismatched VA");
        }
        // Assert no active mappings remain inside this VA range!
        for (const auto& [mva, _] : m->mapped_va_slots) {
            if (mva >= base_va && mva < base_va + bytes) {
                std::fprintf(stderr, "[FATAL] mock: free_va called while VA 0x%llx still mapped!\n",
                             static_cast<unsigned long long>(mva));
                std::abort();
            }
        }
        if (m->should_fail(&m->fail_free_va_on)) {
            return Status::Err(ErrorCode::BackendError, "mock: injected cuMemAddressFree failure");
        }
        m->live_vas.erase(it);
        return Status::Ok();
    }

    static Status cb_create_granule(void* ctx, uint64_t bytes, uint64_t* out_handle) {
        auto* m = static_cast<MockVmmDriver*>(ctx);
        if (m->should_fail(&m->fail_create_on)) {
            return Status::Err(ErrorCode::OutOfMemory, "mock: injected cuMemCreate failure");
        }
        const uint64_t h = m->next_handle++;
        m->live_handles.emplace(h, bytes);
        *out_handle = h;
        return Status::Ok();
    }

    static Status cb_destroy_granule(void* ctx, uint64_t handle) {
        auto* m = static_cast<MockVmmDriver*>(ctx);
        auto it = m->live_handles.find(handle);
        if (it == m->live_handles.end()) {
            std::fprintf(stderr, "[FATAL] mock: double-free or unknown handle %llu!\n",
                         static_cast<unsigned long long>(handle));
            std::abort();
        }
        // Verify handle is not currently mapped anywhere.
        for (const auto& [_, mh] : m->mapped_va_slots) {
            if (mh == handle) {
                std::fprintf(stderr, "[FATAL] mock: destroy_granule called on mapped handle %llu!\n",
                             static_cast<unsigned long long>(handle));
                std::abort();
            }
        }
        if (m->should_fail(&m->fail_destroy_on)) {
            return Status::Err(ErrorCode::BackendError, "mock: injected cuMemRelease failure");
        }
        m->live_handles.erase(it);
        return Status::Ok();
    }

    static Status cb_map_granule(void* ctx, uint64_t va, uint64_t bytes, uint64_t handle) {
        auto* m = static_cast<MockVmmDriver*>(ctx);
        if (m->live_handles.find(handle) == m->live_handles.end()) {
            std::fprintf(stderr, "[FATAL] mock: map_granule unknown handle %llu!\n",
                         static_cast<unsigned long long>(handle));
            std::abort();
        }
        if (m->mapped_va_slots.find(va) != m->mapped_va_slots.end()) {
            std::fprintf(stderr, "[FATAL] mock: double-map at VA 0x%llx!\n", static_cast<unsigned long long>(va));
            std::abort();
        }
        bool in_va = false;
        for (const auto& [base, len] : m->live_vas) {
            if (va >= base && va + bytes <= base + len) {
                in_va = true;
                break;
            }
        }
        if (!in_va) {
            std::fprintf(stderr, "[FATAL] mock: map_granule outside any reserved VA range!\n");
            std::abort();
        }
        if (m->should_fail(&m->fail_map_on)) {
            return Status::Err(ErrorCode::BackendError, "mock: injected cuMemMap/cuMemSetAccess failure");
        }
        m->mapped_va_slots.emplace(va, handle);
        return Status::Ok();
    }

    static Status cb_unmap_granule(void* ctx, uint64_t va, uint64_t) {
        auto* m = static_cast<MockVmmDriver*>(ctx);
        auto it = m->mapped_va_slots.find(va);
        if (it == m->mapped_va_slots.end()) {
            std::fprintf(stderr, "[FATAL] mock: unmap_granule on unmapped VA 0x%llx!\n",
                         static_cast<unsigned long long>(va));
            std::abort();
        }
        if (m->should_fail(&m->fail_unmap_on)) {
            return Status::Err(ErrorCode::BackendError, "mock: injected cuMemUnmap failure");
        }
        m->mapped_va_slots.erase(it);
        return Status::Ok();
    }

    VmmBackendOps ops() noexcept {
        return VmmBackendOps{this, &cb_reserve_va, &cb_free_va, &cb_create_granule,
                             &cb_destroy_granule, &cb_map_granule, &cb_unmap_granule};
    }
};

void check_conservation(const VmmSlabPool& pool, const MockVmmDriver& drv) {
    std::string why;
    const bool inv = pool.check_invariants(&why);
    if (!inv) {
        std::fprintf(stderr, "[FAIL] VmmSlabPool::check_invariants: %s\n", why.c_str());
    }
    CHECK(inv);
    const armature::cache::SlabStats st = pool.stats();
    CHECK(drv.live_handles.size() == st.allocated_granules);
    CHECK(drv.live_vas.size() == st.regions);
    CHECK(drv.mapped_va_slots.size() == st.mapped_granules);
    CHECK(pool.physical_bytes() == uint64_t(drv.live_handles.size()) * kGran);
}

// =====================================================================================================================
// 1. Targeted regression tests for every Round 4 error path
// =====================================================================================================================
void test_targeted_error_recovery() {
    VmmSlabConfig cfg{};
    cfg.device_id         = 0;
    cfg.granule_bytes     = kGran;
    cfg.alignment_bytes   = kGran;
    cfg.max_granules      = 12u;
    cfg.enforce_oom_guard = false;

    // 1a. Partial shrink failure: 4 -> 0 fails on 2nd unmap; 1st unmap moves to free list, 3 stay mapped.
    {
        MockVmmDriver drv;
        std::unique_ptr<VmmSlabPool> pool;
        CHECK_OK(VmmSlabPool::create_with_ops(cfg, drv.ops(), &pool));

        uint32_t r = 0u;
        CHECK_OK(pool->reserve(4u * kGran, &r));
        CHECK_OK(pool->grow(r, 4u * kGran));
        check_conservation(*pool, drv);

        drv.fail_unmap_on = 2;  // 1st unmap succeeds, 2nd fails
        const Status st = pool->shrink(r, 0u);
        CHECK(!st.ok());
        CHECK(pool->region_mapped_bytes(r) == 3u * kGran);
        CHECK(pool->stats().free_granules == 1u);
        CHECK(pool->stats().allocated_granules == 4u);
        check_conservation(*pool, drv);

        // Retry completes cleanly with zero leaked chunks.
        CHECK_OK(pool->shrink(r, 0u));
        CHECK(pool->region_mapped_bytes(r) == 0u);
        CHECK(pool->stats().free_granules == 4u);
        check_conservation(*pool, drv);
    }

    // 1b. Partial release failure (unmap fails on 3rd of 4 granules) + free_va failure.
    {
        MockVmmDriver drv;
        std::unique_ptr<VmmSlabPool> pool;
        CHECK_OK(VmmSlabPool::create_with_ops(cfg, drv.ops(), &pool));

        uint32_t r = 0u;
        CHECK_OK(pool->reserve(4u * kGran, &r));
        const uint64_t va = pool->region_dev_addr(r);
        CHECK_OK(pool->grow(r, 4u * kGran));

        drv.fail_unmap_on = 3;  // 2 unmaps succeed, 3rd fails
        CHECK(!pool->release(r).ok());
        CHECK(pool->region_dev_addr(r) == va);  // VA NOT prematurely freed!
        CHECK(pool->region_mapped_bytes(r) == 2u * kGran);
        CHECK(pool->stats().free_granules == 2u);
        CHECK(drv.live_vas.size() == 1u);
        check_conservation(*pool, drv);

        // Next release unmaps remaining 2, then free_va fails once -> region stays alive with 0 mapped bytes!
        drv.fail_free_va_on = 1;
        CHECK(!pool->release(r).ok());
        CHECK(pool->region_dev_addr(r) == va);
        CHECK(pool->region_mapped_bytes(r) == 0u);
        CHECK(pool->stats().free_granules == 4u);
        CHECK(drv.live_vas.size() == 1u);
        check_conservation(*pool, drv);

        // Final retry frees the empty VA reservation cleanly!
        CHECK_OK(pool->release(r));
        CHECK(pool->region_dev_addr(r) == 0u);
        CHECK(drv.live_vas.empty());
        check_conservation(*pool, drv);
    }

    // 1c. Partial trim failure: 4 free granules, cuMemRelease fails on 3rd -> only 2 popped, physical_bytes exact.
    {
        MockVmmDriver drv;
        std::unique_ptr<VmmSlabPool> pool;
        CHECK_OK(VmmSlabPool::create_with_ops(cfg, drv.ops(), &pool));

        uint32_t r = 0u;
        CHECK_OK(pool->reserve(4u * kGran, &r));
        CHECK_OK(pool->grow(r, 4u * kGran));
        CHECK_OK(pool->shrink(r, 0u));
        CHECK(pool->stats().free_granules == 4u);

        drv.fail_destroy_on = 3;  // 2 destroys succeed, 3rd fails
        CHECK(!pool->trim(0u).ok());
        CHECK(pool->stats().free_granules == 2u);
        CHECK(pool->stats().allocated_granules == 2u);
        CHECK(pool->physical_bytes() == 2u * kGran);
        CHECK(drv.live_handles.size() == 2u);
        check_conservation(*pool, drv);

        // Retry frees remaining 2 cleanly.
        CHECK_OK(pool->trim(0u));
        CHECK(pool->stats().free_granules == 0u);
        CHECK(pool->stats().allocated_granules == 0u);
        CHECK(pool->physical_bytes() == 0u);
        CHECK(drv.live_handles.empty());
        check_conservation(*pool, drv);
    }

    // 1d. Partial grow & lease_scratch rollback (mix of reused free granules + newly created granules).
    {
        MockVmmDriver drv;
        std::unique_ptr<VmmSlabPool> pool;
        CHECK_OK(VmmSlabPool::create_with_ops(cfg, drv.ops(), &pool));

        uint32_t r = 0u;
        CHECK_OK(pool->reserve(6u * kGran, &r));
        CHECK_OK(pool->grow(r, 2u * kGran));
        CHECK_OK(pool->shrink(r, 0u));  // 2 free granules available

        // Grow to 4 granules: maps 2 free + creates 2 new; fail on 3rd map (after 1st new create).
        drv.fail_map_on = 3;
        CHECK(!pool->grow(r, 4u * kGran).ok());
        CHECK(pool->region_mapped_bytes(r) == 0u);
        CHECK(pool->stats().free_granules == 2u);
        CHECK(pool->stats().allocated_granules == 2u);
        check_conservation(*pool, drv);

        // lease_scratch fails on 2nd create -> rolls back VA + first create/map cleanly.
        drv.fail_create_on = 2;
        uint32_t sc = 0u;
        CHECK(!pool->lease_scratch(4u * kGran, &sc).ok());
        CHECK(drv.live_vas.size() == 1u);  // only r
        CHECK(pool->stats().free_granules == 2u);
        check_conservation(*pool, drv);
    }
}

// =====================================================================================================================
// 2. 5,000-op deterministic randomized fault-injection property test (5% failure rate)
// =====================================================================================================================
void prop_vmm_5000_ops_fault_injection(uint64_t seed) {
    VmmSlabConfig cfg{};
    cfg.device_id         = 0;
    cfg.granule_bytes     = kGran;
    cfg.alignment_bytes   = kGran;
    cfg.max_granules      = 16u;
    cfg.enforce_oom_guard = false;

    MockVmmDriver drv;
    drv.rng.reseed(seed ^ 0xA5A5A5A5ULL);
    drv.random_faults = false;
    drv.fault_pct     = 5u;

    std::unique_ptr<VmmSlabPool> pool;
    CHECK_OK(VmmSlabPool::create_with_ops(cfg, drv.ops(), &pool));

    struct Shadow {
        uint32_t id      = 0;
        uint64_t base_va = 0;
        uint32_t max_g   = 0;
        bool     scratch = false;
    };
    std::vector<Shadow> live;
    Rng                 op_rng(seed);

    constexpr uint32_t kOps = 5000u;
    uint64_t           ok_ops = 0, err_ops = 0;

    for (uint32_t step = 0u; step < kOps; ++step) {
        const uint32_t op = static_cast<uint32_t>(op_rng.below(6u));

        // Note: during grow/lease_scratch, rollback calls destroy_granule/unmap_granule on already-completed ops.
        // We exercise rollback cleanly by injecting faults on forward ops (reserve/create/map) while disabling
        // double-faults inside rollback; for shrink/release/trim, faults fire directly on unmap/destroy/free_va!
        if (op == 0u && live.size() < 6u) {
            const uint32_t max_g = 1u + static_cast<uint32_t>(op_rng.below(6u));
            uint32_t       id    = 0u;
            drv.random_faults    = true;
            const Status st      = pool->reserve(uint64_t(max_g) * kGran, &id);
            drv.random_faults    = false;
            if (st.ok()) {
                ++ok_ops;
                live.push_back(Shadow{id, pool->region_dev_addr(id), max_g, false});
            } else {
                ++err_ops;
            }
        } else if (op == 1u && !live.empty()) {
            const Shadow& s = live[op_rng.below(live.size())];
            if (!s.scratch) {
                const uint32_t target = 1u + static_cast<uint32_t>(op_rng.below(s.max_g));
                // Inject 5% fault on create or map (not unmap/destroy during rollback).
                const uint32_t roll = static_cast<uint32_t>(op_rng.below(100u));
                if (roll < 3u) {
                    drv.fail_create_on = 1 + static_cast<int>(op_rng.below(3u));
                } else if (roll < 5u) {
                    drv.fail_map_on = 1 + static_cast<int>(op_rng.below(3u));
                }
                const Status st    = pool->grow(s.id, uint64_t(target) * kGran);
                drv.fail_create_on = 0;
                drv.fail_map_on    = 0;
                if (st.ok()) ++ok_ops;
                else ++err_ops;
                CHECK(pool->region_dev_addr(s.id) == s.base_va);
            }
        } else if (op == 2u && !live.empty()) {
            const Shadow& s = live[op_rng.below(live.size())];
            if (!s.scratch) {
                const uint32_t cur_g  = static_cast<uint32_t>(pool->region_mapped_bytes(s.id) / kGran);
                const uint32_t target = cur_g > 0u ? static_cast<uint32_t>(op_rng.below(cur_g)) : 0u;
                drv.random_faults     = true;
                const Status st       = pool->shrink(s.id, uint64_t(target) * kGran);
                drv.random_faults     = false;
                if (st.ok()) ++ok_ops;
                else ++err_ops;
                CHECK(pool->region_dev_addr(s.id) == s.base_va);
            }
        } else if (op == 3u && live.size() < 6u) {
            const uint32_t g  = 1u + static_cast<uint32_t>(op_rng.below(4u));
            uint32_t       id = 0u;
            const uint32_t roll = static_cast<uint32_t>(op_rng.below(100u));
            if (roll < 2u) {
                drv.fail_reserve_on = 1;
            } else if (roll < 4u) {
                drv.fail_create_on = 1 + static_cast<int>(op_rng.below(3u));
            } else if (roll < 5u) {
                drv.fail_map_on = 1 + static_cast<int>(op_rng.below(3u));
            }
            const Status st     = pool->lease_scratch(uint64_t(g) * kGran, &id);
            drv.fail_reserve_on = 0;
            drv.fail_create_on  = 0;
            drv.fail_map_on     = 0;
            if (st.ok()) {
                ++ok_ops;
                live.push_back(Shadow{id, pool->region_dev_addr(id), g, true});
            } else {
                ++err_ops;
            }
        } else if (op == 4u && !live.empty()) {
            const size_t  idx = static_cast<size_t>(op_rng.below(live.size()));
            const uint32_t id = live[idx].id;
            drv.random_faults = true;
            const Status st   = pool->release(id);
            drv.random_faults = false;
            if (st.ok()) {
                ++ok_ops;
                live.erase(live.begin() + static_cast<std::ptrdiff_t>(idx));
            } else {
                ++err_ops;
                // Region MUST remain live and valid for future retry!
                CHECK(pool->region_dev_addr(id) == live[idx].base_va);
            }
        } else {
            const uint32_t keep = static_cast<uint32_t>(op_rng.below(4u));
            drv.random_faults   = true;
            const Status st     = pool->trim(keep);
            drv.random_faults   = false;
            if (st.ok()) ++ok_ops;
            else ++err_ops;
        }

        check_conservation(*pool, drv);
    }

    // Sanity: faults actually fired during the 5,000-op run.
    CHECK(drv.injected_faults > 20u);

    // Final drain with faults disabled -> ZERO leaked physical handles, ZERO leaked VA ranges!
    drv.random_faults = false;
    for (const auto& s : live) CHECK_OK(pool->release(s.id));
    CHECK_OK(pool->trim(0u));
    check_conservation(*pool, drv);
    CHECK(drv.live_handles.empty());
    CHECK(drv.live_vas.empty());
    CHECK(drv.mapped_va_slots.empty());
    CHECK(pool->physical_bytes() == 0u);
    CHECK(pool->stats().allocated_granules == 0u);
    CHECK(pool->stats().regions == 0u);

    std::printf("  5000-op fault injection: ok=%llu err=%llu injected_faults=%llu (0 leaks)\n",
                static_cast<unsigned long long>(ok_ops), static_cast<unsigned long long>(err_ops),
                static_cast<unsigned long long>(drv.injected_faults));
}

} // namespace

int main(int argc, char** argv) {
    const prop::Config cfg = prop::config_from_args(argc, argv);
    test_targeted_error_recovery();
    prop_vmm_5000_ops_fault_injection(cfg.seed);
    std::printf("prop_vmm_fault_injection: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail != 0 ? 1 : 0;
}
