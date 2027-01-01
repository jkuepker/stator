#pragma once

// src/server/cli_parse.hpp — Pure-C++20 strict numeric & network CLI parsers for `stator-serve`.
// Rejects negative wraparound, trailing garbage, GiB << 30 overflow, and non-finite floats (NaN/Inf).

#include <charconv>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <string>
#include <string_view>

namespace stator::cli {

inline constexpr uint64_t kMaxGibCount = std::numeric_limits<uint64_t>::max() >> 30;

// Strict base-10 unsigned 32-bit integer: rejects empty, leading sign/whitespace, trailing garbage, overflow.
inline bool parse_u32(std::string_view sv, uint32_t* out) noexcept {
    if (out == nullptr || sv.empty() || sv.front() < '0' || sv.front() > '9') return false;
    uint32_t v = 0u;
    const auto [ptr, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), v, 10);
    if (ec != std::errc{} || ptr != sv.data() + sv.size()) return false;
    *out = v;
    return true;
}

// Strict base-10 unsigned 64-bit integer: rejects empty, leading sign/whitespace, trailing garbage, overflow.
inline bool parse_u64(std::string_view sv, uint64_t* out) noexcept {
    if (out == nullptr || sv.empty() || sv.front() < '0' || sv.front() > '9') return false;
    uint64_t v = 0u;
    const auto [ptr, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), v, 10);
    if (ec != std::errc{} || ptr != sv.data() + sv.size()) return false;
    *out = v;
    return true;
}

// Strict GiB -> bytes conversion with explicit overflow guard (gb <= UINT64_MAX >> 30).
inline bool parse_gib_bytes(std::string_view sv, uint64_t* out_bytes) noexcept {
    if (out_bytes == nullptr) return false;
    uint64_t gb = 0u;
    if (!parse_u64(sv, &gb) || gb > kMaxGibCount) return false;
    *out_bytes = gb << 30;
    return true;
}

// Strict finite float: rejects empty, leading/trailing whitespace or garbage, embedded NUL, ERANGE, NaN, +-Inf.
inline bool parse_f32_finite(std::string_view sv, float* out) noexcept {
    if (out == nullptr || sv.empty()) return false;
    const unsigned char c0 = static_cast<unsigned char>(sv.front());
    if (c0 == ' ' || c0 == '\t' || c0 == '\n' || c0 == '\r' || c0 == '\v' || c0 == '\f') return false;
    if (sv.find('\0') != std::string_view::npos) return false;
    std::string buf(sv);
    char*       end = nullptr;
    errno           = 0;
    const float v   = std::strtof(buf.c_str(), &end);
    if (errno == ERANGE || end != buf.c_str() + buf.size() || !std::isfinite(v)) return false;
    *out = v;
    return true;
}

// Parses `--spec-cut <adaptive|float>` with finite [0.0, 1.0] range enforcement.
inline bool parse_spec_cut(std::string_view sv, bool* out_adaptive, float* out_fixed) noexcept {
    if (out_adaptive == nullptr || out_fixed == nullptr) return false;
    if (sv == "adaptive") {
        *out_adaptive = true;
        return true;
    }
    float c = 0.0f;
    if (!parse_f32_finite(sv, &c) || c < 0.0f || c > 1.0f) return false;
    *out_adaptive = false;
    *out_fixed    = c;
    return true;
}

// Strict TCP port: 1..65535, decimal digits only.
inline bool parse_port(std::string_view sv, uint16_t* out) noexcept {
    if (out == nullptr) return false;
    uint32_t v = 0u;
    if (!parse_u32(sv, &v) || v == 0u || v > 65535u) return false;
    *out = static_cast<uint16_t>(v);
    return true;
}

// `host`, `host:port`, `[v6]` or `[v6]:port` (a bare IPv6 address with several ':' is taken as a host only).
inline bool split_host_port(std::string_view v, std::string* host, uint16_t* port, bool* has_port) {
    if (host == nullptr || port == nullptr || has_port == nullptr) return false;
    *has_port = false;
    std::string_view h = v;
    std::string_view p;
    if (!v.empty() && v.front() == '[') {
        const size_t close = v.find(']');
        if (close == std::string_view::npos) return false;
        h = v.substr(1, close - 1);
        const std::string_view rest = v.substr(close + 1);
        if (!rest.empty()) {
            if (rest.front() != ':') return false;
            p = rest.substr(1);
            if (p.empty()) return false;
        }
    } else if (const size_t c = v.find(':');
               c != std::string_view::npos && v.find(':', c + 1) == std::string_view::npos) {
        h = v.substr(0, c);
        p = v.substr(c + 1);
        if (p.empty()) return false;
    }
    if (h.empty()) return false;
    if (!p.empty()) {
        if (!parse_port(p, port)) return false;
        *has_port = true;
    }
    *host = std::string(h);
    return true;
}

} // namespace stator::cli
