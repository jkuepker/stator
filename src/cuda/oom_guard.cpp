// src/cuda/oom_guard.cpp — Pre-allocation OOM guard (/proc/meminfo MemAvailable) for the 121 GiB unified GB10.
//
// Floors (AGENTS.md §2.2): 10 GiB of MemAvailable must remain after an allocation while earlyoom is running,
// 15 GiB when it is not. Parsing and the budget arithmetic are pure functions (cuda_internal.hpp `detail::`)
// so tests can feed synthetic /proc/meminfo text on any host.

#include "cuda/cuda_internal.hpp"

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

bool budget_fits(const MemInfoSnapshot& snap, uint64_t requested_bytes, uint64_t reserve_bytes) noexcept {
    const uint64_t avail = snap.mem_available_bytes;
    return requested_bytes <= avail && reserve_bytes <= avail - requested_bytes;
}

Status check_budget_snapshot(const MemInfoSnapshot& snap, uint64_t requested_bytes, uint64_t reserve_bytes,
                             const char* what) {
    if (budget_fits(snap, requested_bytes, reserve_bytes)) return Status::Ok();
    constexpr double kGiB = static_cast<double>(1ULL << 30);
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "OOM guard: %s needs %.2f GiB but MemAvailable is %.2f GiB with a %.2f GiB OS reserve",
                  (what != nullptr) ? what : "allocation", static_cast<double>(requested_bytes) / kGiB,
                  static_cast<double>(snap.mem_available_bytes) / kGiB,
                  static_cast<double>(reserve_bytes) / kGiB);
    return Status::Err(ErrorCode::OutOfMemory, buf);
}

uint64_t kv_budget_from_snapshot(const MemInfoSnapshot& snap, uint64_t requested_bytes,
                                 uint64_t reserve_bytes) noexcept {
    const uint64_t headroom =
        (snap.mem_available_bytes > reserve_bytes) ? snap.mem_available_bytes - reserve_bytes : 0;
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

Status OomGuard::check_budget(uint64_t requested_bytes, uint64_t os_reserve_bytes, const char* what) {
    MemInfoSnapshot snap{};
    const Status st = read_meminfo(&snap);
    if (st.code == ErrorCode::Unsupported) return Status::Ok();  // cannot guard; fail open
    if (!st.ok()) return st;
    return detail::check_budget_snapshot(snap, requested_bytes, os_reserve_bytes, what);
}

} // namespace stator
