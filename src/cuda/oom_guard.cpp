// src/cuda/oom_guard.cpp — Pre-allocation OOM guard (/proc/meminfo MemAvailable) for the 121 GiB unified GB10.
//
// Floors (AGENTS.md §2.2): 10 GiB of MemAvailable must remain after an allocation while earlyoom is running,
// 15 GiB when it is not. Parsing and the budget arithmetic are pure functions (cuda_internal.hpp `detail::`)
// so tests can feed synthetic /proc/meminfo text on any host.

#include "cuda/cuda_internal.hpp"
#include "cuda/oom_guard.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#if defined(__linux__)
#  include <dirent.h>
#elif defined(__APPLE__)
#  include <sys/sysctl.h>
#  include <unistd.h>
#endif

namespace stator {

namespace detail {

namespace {

bool is_space(char c) noexcept { return c == ' ' || c == '\t' || c == '\r'; }

// Parses "<spaces><digits><spaces>[kB]" into bytes. Returns false on malformed / overflowing input.
bool parse_value_bytes(std::string_view rest, uint64_t* out, bool* malformed) {
    *malformed = false;
    size_t i = 0;
    while (i < rest.size() && is_space(rest[i])) ++i;
    if (i == rest.size() || rest[i] < '0' || rest[i] > '9') {
        *malformed = true;
        return false;
    }
    uint64_t val = 0;
    while (i < rest.size() && rest[i] >= '0' && rest[i] <= '9') {
        const uint64_t d = static_cast<uint64_t>(rest[i] - '0');
        if (val > (UINT64_MAX - d) / 10) return false;  // overflow
        val = val * 10 + d;
        ++i;
    }
    while (i < rest.size() && is_space(rest[i])) ++i;
    uint64_t mult = 1;
    const std::string_view unit = rest.substr(i);
    if (unit.starts_with("kB") || unit.starts_with("KB") || unit.starts_with("kb")) {
        mult = 1024;
    } else if (!unit.empty()) {
        *malformed = true;
        return false;
    }
    if (mult != 1 && val > UINT64_MAX / mult) return false;  // overflow
    *out = val * mult;
    return true;
}

} // namespace

Status parse_meminfo_text(std::string_view text, MemInfoSnapshot* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "parse_meminfo_text: null out");
    MemInfoSnapshot s{};
    bool have_total = false;
    bool have_avail = false;
    size_t pos = 0;
    while (pos < text.size()) {
        const size_t eol = text.find('\n', pos);
        const std::string_view line =
            (eol == std::string_view::npos) ? text.substr(pos) : text.substr(pos, eol - pos);
        pos = (eol == std::string_view::npos) ? text.size() : eol + 1;

        const size_t colon = line.find(':');
        if (colon == std::string_view::npos) continue;
        const std::string_view key = line.substr(0, colon);
        uint64_t* dst = nullptr;
        bool*     flag = nullptr;
        if (key == "MemTotal") {
            dst = &s.mem_total_bytes;
            flag = &have_total;
        } else if (key == "MemAvailable") {
            dst = &s.mem_available_bytes;
            flag = &have_avail;
        } else if (key == "SwapTotal") {
            dst = &s.swap_total_bytes;
        } else if (key == "SwapFree") {
            dst = &s.swap_free_bytes;
        } else {
            continue;
        }
        bool malformed = false;
        uint64_t v = 0;
        if (!parse_value_bytes(line.substr(colon + 1), &v, &malformed)) {
            return Status::Err(ErrorCode::FormatError,
                               std::string("meminfo: ") + (malformed ? "malformed" : "overflowing") +
                                   " value for " + std::string(key));
        }
        *dst = v;
        if (flag != nullptr) *flag = true;
    }
    if (!have_total || !have_avail) {
        return Status::Err(ErrorCode::FormatError, "meminfo: MemTotal/MemAvailable missing");
    }
    *out = s;
    return Status::Ok();
}

bool budget_fits(const MemInfoSnapshot& snap, uint64_t requested_bytes, uint64_t reserve_bytes,
                 uint64_t hot_mmap_floor_bytes) noexcept {
    const uint64_t avail = OomGuard::effective_available_bytes(snap, hot_mmap_floor_bytes);
    return requested_bytes <= avail && reserve_bytes <= avail - requested_bytes;
}

Status check_budget_snapshot(const MemInfoSnapshot& snap, uint64_t requested_bytes, uint64_t reserve_bytes,
                             uint64_t hot_mmap_floor_bytes, const char* what) {
    if (budget_fits(snap, requested_bytes, reserve_bytes, hot_mmap_floor_bytes)) return Status::Ok();
    constexpr double kGiB = static_cast<double>(1ULL << 30);
    char buf[320];
    if (hot_mmap_floor_bytes > 0u) {
        std::snprintf(buf, sizeof(buf),
                      "OOM guard: %s needs %.2f GiB but MemAvailable is %.2f GiB with a %.2f GiB OS reserve "
                      "and %.2f GiB hot_mmap_floor",
                      (what != nullptr) ? what : "allocation", static_cast<double>(requested_bytes) / kGiB,
                      static_cast<double>(snap.mem_available_bytes) / kGiB,
                      static_cast<double>(reserve_bytes) / kGiB,
                      static_cast<double>(hot_mmap_floor_bytes) / kGiB);
    } else {
        std::snprintf(buf, sizeof(buf),
                      "OOM guard: %s needs %.2f GiB but MemAvailable is %.2f GiB with a %.2f GiB OS reserve",
                      (what != nullptr) ? what : "allocation", static_cast<double>(requested_bytes) / kGiB,
                      static_cast<double>(snap.mem_available_bytes) / kGiB,
                      static_cast<double>(reserve_bytes) / kGiB);
    }
    return Status::Err(ErrorCode::OutOfMemory, buf);
}

uint64_t kv_budget_from_snapshot(const MemInfoSnapshot& snap, uint64_t requested_bytes,
                                 uint64_t reserve_bytes, uint64_t hot_mmap_floor_bytes) noexcept {
    const uint64_t avail = OomGuard::effective_available_bytes(snap, hot_mmap_floor_bytes);
    const uint64_t headroom = (avail > reserve_bytes) ? avail - reserve_bytes : 0;
    if (requested_bytes == 0) return headroom;
    return requested_bytes < headroom ? requested_bytes : headroom;
}

Status guard_large_alloc(uint64_t bytes, const char* what) {
#if defined(__linux__)
    if (bytes < kOomGuardThresholdBytes) return Status::Ok();
    return OomGuard::check_budget(bytes, OomGuard::recommended_os_reserve_bytes(), what);
#else
    (void)bytes;
    (void)what;
    return Status::Ok();  // development hosts (macOS): no GB10 unified-memory hazard to guard
#endif
}

} // namespace detail

// -------------------------------------------------------------------------------------------------
// OomGuard
// -------------------------------------------------------------------------------------------------
Status OomGuard::read_meminfo(MemInfoSnapshot* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "read_meminfo: null out");
#if defined(__linux__)
    std::FILE* f = std::fopen("/proc/meminfo", "r");
    if (f == nullptr) return Status::Err(ErrorCode::IoError, "cannot open /proc/meminfo");
    std::string text;
    char buf[4096];
    size_t n = 0;
    while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) text.append(buf, n);
    std::fclose(f);
    return detail::parse_meminfo_text(text, out);
#elif defined(__APPLE__)
    MemInfoSnapshot s{};
    uint64_t memsize = 0;
    size_t len = sizeof(memsize);
    if (::sysctlbyname("hw.memsize", &memsize, &len, nullptr, 0) != 0) {
        return Status::Err(ErrorCode::IoError, "sysctl hw.memsize failed");
    }
    auto get32 = [](const char* name) -> uint64_t {
        uint32_t v = 0;
        size_t l = sizeof(v);
        if (::sysctlbyname(name, &v, &l, nullptr, 0) != 0) return 0;
        return v;
    };
    const uint64_t page = static_cast<uint64_t>(::sysconf(_SC_PAGESIZE));
    uint64_t avail = (get32("vm.page_free_count") + get32("vm.page_speculative_count") +
                      get32("vm.page_pageable_external_count")) * page;
    if (avail > memsize) avail = memsize;
    s.mem_total_bytes = memsize;
    s.mem_available_bytes = avail;
    xsw_usage swap{};
    size_t swap_len = sizeof(swap);
    if (::sysctlbyname("vm.swapusage", &swap, &swap_len, nullptr, 0) == 0) {
        s.swap_total_bytes = swap.xsu_total;
        s.swap_free_bytes = swap.xsu_avail;
    }
    *out = s;
    return Status::Ok();
#else
    return Status::Err(ErrorCode::Unsupported, "read_meminfo: unsupported platform");
#endif
}

bool OomGuard::is_earlyoom_active() noexcept {
    if (const char* env = std::getenv("STATOR_EARLYOOM_ACTIVE"); env != nullptr && env[0] != '\0') {
        return env[0] != '0';
    }
#if defined(__linux__)
    DIR* d = ::opendir("/proc");
    if (d == nullptr) return false;
    bool found = false;
    while (const dirent* e = ::readdir(d)) {
        if (e->d_name[0] < '0' || e->d_name[0] > '9') continue;
        char path[320];
        std::snprintf(path, sizeof(path), "/proc/%s/comm", e->d_name);
        std::FILE* f = std::fopen(path, "r");
        if (f == nullptr) continue;
        char comm[64] = {};
        if (std::fgets(comm, sizeof(comm), f) != nullptr) {
            const size_t l = std::strlen(comm);
            if (l > 0 && comm[l - 1] == '\n') comm[l - 1] = '\0';
            found = (std::strcmp(comm, "earlyoom") == 0);
        }
        std::fclose(f);
        if (found) break;
    }
    ::closedir(d);
    return found;
#else
    return false;
#endif
}

uint64_t OomGuard::recommended_os_reserve_bytes() noexcept {
    return detail::os_reserve_for(is_earlyoom_active());
}

namespace {

std::atomic<uint64_t> g_registered_hot_mmap_bytes{0u};

uint64_t saturating_add_u64(uint64_t a, uint64_t b) noexcept {
    return (a > UINT64_MAX - b) ? UINT64_MAX : (a + b);
}

} // namespace

uint64_t OomGuard::parse_hot_mmap_floor_mb(const char* env_val) noexcept {
    if (env_val == nullptr || env_val[0] == '\0') return 0u;
    uint64_t mb = 0u;
    constexpr uint64_t kMaxMb = UINT64_MAX >> 20;
    for (const char* p = env_val; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') return 0u;
        const uint64_t d = static_cast<uint64_t>(*p - '0');
        if (mb > (kMaxMb - d) / 10u) return 0u;
        mb = mb * 10u + d;
    }
    return mb << 20;
}

uint64_t OomGuard::env_hot_mmap_floor_bytes() noexcept {
    return parse_hot_mmap_floor_mb(std::getenv(cuda::kHotMmapFloorEnv));
}

void OomGuard::register_hot_mmap_bytes(uint64_t bytes) noexcept {
    if (bytes == 0u) return;
    uint64_t cur = g_registered_hot_mmap_bytes.load(std::memory_order_relaxed);
    while (!g_registered_hot_mmap_bytes.compare_exchange_weak(
        cur, saturating_add_u64(cur, bytes), std::memory_order_acq_rel, std::memory_order_relaxed)) {
    }
}

void OomGuard::unregister_hot_mmap_bytes(uint64_t bytes) noexcept {
    if (bytes == 0u) return;
    uint64_t cur = g_registered_hot_mmap_bytes.load(std::memory_order_relaxed);
    while (!g_registered_hot_mmap_bytes.compare_exchange_weak(
        cur, (cur > bytes) ? (cur - bytes) : 0u, std::memory_order_acq_rel, std::memory_order_relaxed)) {
    }
}

uint64_t OomGuard::registered_hot_mmap_bytes() noexcept {
    return g_registered_hot_mmap_bytes.load(std::memory_order_acquire);
}

uint64_t OomGuard::hot_mmap_floor_bytes() noexcept {
    return saturating_add_u64(env_hot_mmap_floor_bytes(), registered_hot_mmap_bytes());
}

uint64_t OomGuard::effective_available_bytes(const MemInfoSnapshot& snap,
                                             uint64_t hot_mmap_floor_bytes) noexcept {
    return (snap.mem_available_bytes > hot_mmap_floor_bytes)
               ? (snap.mem_available_bytes - hot_mmap_floor_bytes)
               : 0u;
}

Status OomGuard::check_budget(uint64_t requested_bytes, uint64_t os_reserve_bytes, const char* what) {
    MemInfoSnapshot snap{};
    const Status st = read_meminfo(&snap);
    if (st.code == ErrorCode::Unsupported) return Status::Ok();  // cannot guard; fail open
    if (!st.ok()) return st;
    return detail::check_budget_snapshot(snap, requested_bytes, os_reserve_bytes, hot_mmap_floor_bytes(), what);
}

Status OomGuard::check_budget(uint64_t requested_bytes, const OomGuardConfig& cfg, const char* what) {
    MemInfoSnapshot snap{};
    const Status st = read_meminfo(&snap);
    if (st.code == ErrorCode::Unsupported) return Status::Ok();  // cannot guard; fail open
    if (!st.ok()) return st;
    const uint64_t reserve =
        (cfg.os_reserve_bytes != 0u) ? cfg.os_reserve_bytes : recommended_os_reserve_bytes();
    const uint64_t floor =
        (cfg.hot_mmap_floor_bytes != 0u) ? cfg.hot_mmap_floor_bytes : hot_mmap_floor_bytes();
    return detail::check_budget_snapshot(snap, requested_bytes, reserve, floor, what);
}

namespace cuda {

Status plan_uma_memory_budget(const MemInfoSnapshot& snap,
                              const OomGuardConfig& guard_cfg,
                              armature::cache::MemoryBudgetRequest req,
                              armature::cache::MemoryBudgetPlan* out) {
    if (out == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "plan_uma_memory_budget: null out");
    }
    const uint64_t reserve =
        (guard_cfg.os_reserve_bytes != 0u) ? guard_cfg.os_reserve_bytes : OomGuard::recommended_os_reserve_bytes();
    const uint64_t floor =
        (guard_cfg.hot_mmap_floor_bytes != 0u) ? guard_cfg.hot_mmap_floor_bytes : OomGuard::hot_mmap_floor_bytes();
    if (req.total_bytes == 0u) req.total_bytes = snap.mem_available_bytes;
    if (req.reserve_bytes == 0u) req.reserve_bytes = reserve;
    req.hot_mmap_floor_bytes = std::max(req.hot_mmap_floor_bytes, floor);
    return armature::cache::plan_memory_budget(req, out);
}

Status plan_uma_memory_budget(const OomGuardConfig& guard_cfg,
                              armature::cache::MemoryBudgetRequest req,
                              armature::cache::MemoryBudgetPlan* out) {
    MemInfoSnapshot snap{};
    const Status st = OomGuard::read_meminfo(&snap);
    if (!st.ok()) return st;
    return plan_uma_memory_budget(snap, guard_cfg, req, out);
}

} // namespace cuda

} // namespace stator
