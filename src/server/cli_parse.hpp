#pragma once

// src/server/cli_parse.hpp — Pure-C++20 strict numeric & network CLI parsers for `stator-serve` and `stator-bench`.
// Rejects negative wraparound, trailing garbage, GiB << 30 overflow, and non-finite floats (NaN/Inf).

#include <charconv>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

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

// Alphabet gate ahead of strtof/strtod: decimal digits, '.', exponent and signs only, without a leading '+'. Excludes
// whitespace, embedded NUL, "nan"/"inf" and hex floats ("0x1p3"), all of which strto* would otherwise accept.
inline bool is_decimal_float_text(std::string_view sv) noexcept {
    return !sv.empty() && sv.front() != '+' && sv.find_first_not_of("0123456789.eE+-") == std::string_view::npos;
}

// Strict finite decimal float: rejects empty, whitespace, garbage, embedded NUL, leading '+', hex, ERANGE, NaN, +-Inf.
inline bool parse_f32_finite(std::string_view sv, float* out) noexcept {
    if (out == nullptr || !is_decimal_float_text(sv)) return false;
    std::string buf(sv);
    char*       end = nullptr;
    errno           = 0;
    const float v   = std::strtof(buf.c_str(), &end);
    if (errno == ERANGE || end != buf.c_str() + buf.size() || !std::isfinite(v)) return false;
    *out = v;
    return true;
}

// Strict finite decimal double: same grammar as `parse_f32_finite`.
inline bool parse_f64_finite(std::string_view sv, double* out) noexcept {
    if (out == nullptr || !is_decimal_float_text(sv)) return false;
    std::string  buf(sv);
    char*        end = nullptr;
    errno            = 0;
    const double v   = std::strtod(buf.c_str(), &end);
    if (errno == ERANGE || end != buf.c_str() + buf.size() || !std::isfinite(v)) return false;
    *out = v;
    return true;
}

// Strict fractional GiB -> bytes (truncated to whole bytes): rejects negatives and results >= 2^64. A positive value
// below one byte is rejected too, so it can never collapse into 0 ("auto" / "no cap" for budget flags).
inline bool parse_gib_f64_bytes(std::string_view sv, uint64_t* out_bytes) noexcept {
    double gib = 0.0;
    if (out_bytes == nullptr || !parse_f64_finite(sv, &gib) || std::signbit(gib)) return false;
    const double bytes = gib * 1073741824.0;  // 2^30: exact scaling
    if (!(bytes < 18446744073709551616.0) || (gib > 0.0 && bytes < 1.0)) return false;
    *out_bytes = static_cast<uint64_t>(bytes);
    return true;
}

// Strict token id: decimal digits only, 0..INT32_MAX.
inline bool parse_token_id(std::string_view sv, int32_t* out) noexcept {
    uint32_t v = 0u;
    if (out == nullptr || !parse_u32(sv, &v) || v > static_cast<uint32_t>(std::numeric_limits<int32_t>::max())) {
        return false;
    }
    *out = static_cast<int32_t>(v);
    return true;
}

// Comma-separated list; every item must satisfy `parse_item`. Rejects an empty list and empty items (leading, trailing
// or doubled commas). `*out` is replaced on success and left untouched on failure.
template <class T, class ParseItem>
inline bool parse_csv_list(std::string_view csv, std::vector<T>* out, ParseItem&& parse_item) {
    if (out == nullptr) return false;
    std::vector<T> items;
    for (;;) {
        const size_t comma = csv.find(',');
        T            item{};
        if (!parse_item(csv.substr(0, comma), &item)) return false;
        items.push_back(item);
        if (comma == std::string_view::npos) break;
        csv.remove_prefix(comma + 1);
    }
    *out = std::move(items);
    return true;
}

inline bool parse_u32_list(std::string_view csv, std::vector<uint32_t>* out) {
    return parse_csv_list(csv, out, parse_u32);
}

inline bool parse_token_id_list(std::string_view csv, std::vector<int32_t>* out) {
    return parse_csv_list(csv, out, parse_token_id);
}

// Unsigned integer inside JSON text: strips only JSON insignificant whitespace, then applies `parse_u64`.
inline bool parse_json_u64(std::string_view sv, uint64_t* out) noexcept {
    constexpr std::string_view kWs   = " \t\n\r";
    const size_t               first = sv.find_first_not_of(kWs);
    if (first == std::string_view::npos) return false;
    return parse_u64(sv.substr(first, sv.find_last_not_of(kWs) - first + 1), out);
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
