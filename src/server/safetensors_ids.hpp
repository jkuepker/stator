#pragma once

// src/server/safetensors_ids.hpp — reads the I32 prompt tensors `ids_0`, `ids_1`, ... of a golden `.safetensors` file
// (`stator-bench golden-dump`). Pure C++20. The file is untrusted: every tensor's `data_offsets` is looked up inside that
// tensor's own JSON object, and nothing is allocated before its extent is known to lie inside the file.

#include "server/cli_parse.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <istream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace stator::cli {

inline constexpr uint64_t kMaxSafetensorsHeaderBytes = 64ULL << 20;
inline constexpr uint64_t kMaxPromptTensorBytes      = 64ULL << 20;  // 16 Mi token ids

// Byte range [begin, end) relative to the payload base (8 + header length).
struct TensorExtent {
    uint64_t begin = 0;
    uint64_t end   = 0;
};

namespace detail {

inline size_t json_skip_ws(std::string_view s, size_t i) noexcept {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i;
    return i;
}

// s[i] must be the opening quote. Returns the index past the closing quote, npos if unterminated.
inline size_t json_skip_string(std::string_view s, size_t i) noexcept {
    for (++i; i < s.size(); ++i) {
        if (s[i] == '\\') ++i;
        else if (s[i] == '"') return i + 1;
    }
    return std::string_view::npos;
}

// Index past the value starting at s[i], npos if it is missing, unterminated, mis-nested or nested deeper than 64.
// Delimits only: the contents of skipped containers and scalars are not validated further.
inline size_t json_skip_value(std::string_view s, size_t i) noexcept {
    constexpr size_t npos = std::string_view::npos;
    if (i >= s.size()) return npos;
    if (s[i] == '"') return json_skip_string(s, i);
    if (s[i] != '{' && s[i] != '[') {
        const size_t e = std::min(s.find_first_of(",:{}[]\" \t\n\r", i), s.size());
        return e == i ? npos : e;
    }
    uint64_t is_object = 0;  // one bit per open container, innermost lowest
    uint32_t depth     = 0;
    while (i < s.size()) {
        const char c = s[i];
        if (c == '"') {
            i = json_skip_string(s, i);
            if (i == npos) return npos;
            continue;
        }
        if (c == '{' || c == '[') {
            if (++depth > 64u) return npos;
            is_object = (is_object << 1) | (c == '{' ? 1u : 0u);
        } else if (c == '}' || c == ']') {
            if ((is_object & 1u) != (c == '}' ? 1u : 0u)) return npos;
            is_object >>= 1;
            if (--depth == 0u) return i + 1;
        }
        ++i;
    }
    return npos;
}

// Calls fn(raw key, raw value) -> bool for every direct member of the JSON object `s` (which may be surrounded by
// whitespace). False if `s` is not one well-delimited object or fn returned false.
template <class Fn>
inline bool json_for_each_member(std::string_view s, Fn&& fn) {
    constexpr size_t npos = std::string_view::npos;
    size_t           i    = json_skip_ws(s, 0);
    if (i >= s.size() || s[i] != '{') return false;
    i = json_skip_ws(s, i + 1);
    if (i < s.size() && s[i] == '}') return json_skip_ws(s, i + 1) == s.size();
    for (;;) {
        if (i >= s.size() || s[i] != '"') return false;
        const size_t key_end = json_skip_string(s, i);
        if (key_end == npos) return false;
        const std::string_view key = s.substr(i + 1, key_end - i - 2);
        i                          = json_skip_ws(s, key_end);
        if (i >= s.size() || s[i] != ':') return false;
        i                    = json_skip_ws(s, i + 1);
        const size_t val_end = json_skip_value(s, i);
        if (val_end == npos || !fn(key, s.substr(i, val_end - i))) return false;
        i = json_skip_ws(s, val_end);
        if (i >= s.size()) return false;
        if (s[i] == '}') return json_skip_ws(s, i + 1) == s.size();
        if (s[i] != ',') return false;
        i = json_skip_ws(s, i + 1);
    }
}

// The one `"data_offsets": [a, b]` that is a direct member of a tensor's JSON object.
inline bool parse_data_offsets(std::string_view tensor_obj, TensorExtent* out) {
    uint32_t   seen = 0;
    const bool ok   = json_for_each_member(tensor_obj, [&](std::string_view key, std::string_view v) {
        if (key != "data_offsets") return true;
        const size_t comma = v.find(',');
        return ++seen == 1u && v.size() >= 2u && v.front() == '[' && v.back() == ']' && comma != v.npos &&
               parse_json_u64(v.substr(1, comma - 1), &out->begin) &&
               parse_json_u64(v.substr(comma + 1, v.size() - comma - 2), &out->end);
    });
    return ok && seen == 1u;
}

}  // namespace detail

// [e.begin, e.end) is a whole number of int32, no larger than the cap, and inside a file whose payload starts at `base`.
inline bool tensor_extent_ok(const TensorExtent& e, uint64_t base, uint64_t file_size) noexcept {
    return base <= file_size && e.begin <= e.end && e.end <= file_size - base &&
           e.end - e.begin <= kMaxPromptTensorBytes && (e.end - e.begin) % sizeof(int32_t) == 0u;
}

// Extents of ids_0, ids_1, ... up to the first missing index (later ones are ignored), all validated against the file.
// `header` is the JSON header alone. On failure returns false with a reason in *err.
inline bool parse_prompt_extents(std::string_view header, uint64_t base, uint64_t file_size,
                                 std::vector<TensorExtent>* out, std::string* err) {
    const auto fail = [&](std::string why) {
        *err = std::move(why);
        return false;
    };
    std::vector<std::pair<uint32_t, std::string_view>> found;
    const bool ok = detail::json_for_each_member(header, [&](std::string_view key, std::string_view v) {
        constexpr std::string_view kPrefix = "ids_";
        uint32_t                   idx     = 0;
        if (key.starts_with(kPrefix) && parse_u32(key.substr(kPrefix.size()), &idx) &&
            key.substr(kPrefix.size()) == std::to_string(idx))
            found.emplace_back(idx, v);
        return true;
    });
    if (!ok) return fail("Malformed safetensors header");
    std::stable_sort(found.begin(), found.end(), [](const auto& x, const auto& y) { return x.first < y.first; });

    std::vector<TensorExtent> extents;
    uint64_t                  total = 0;
    for (const auto& [idx, obj] : found) {
        const std::string name = "ids_" + std::to_string(idx);
        if (idx < extents.size()) return fail("Duplicate tensor " + name);
        if (idx > extents.size()) break;
        TensorExtent e;
        if (!detail::parse_data_offsets(obj, &e)) return fail("Malformed data_offsets for " + name);
        if (!tensor_extent_ok(e, base, file_size)) return fail("Implausible tensor extent for " + name);
        // Tensors do not overlap, so together they fit the payload; otherwise a tiny file could claim one range many times.
        total += e.end - e.begin;
        if (total > file_size - base) return fail("Overlapping tensor extents at " + name);
        extents.push_back(e);
    }
    if (extents.empty()) return fail("No ids_0.. tensors found");
    *out = std::move(extents);
    return true;
}

// Reads ids_0, ids_1, ... from a seekable stream. On failure returns false with a reason in *err, *out untouched.
inline bool read_safetensors_prompt_ids(std::istream& in, std::vector<std::vector<int32_t>>* out, std::string* err) {
    const auto fail = [&](const char* why) {
        *err = why;
        return false;
    };
    in.seekg(0, std::ios::end);
    const std::streamoff size = in.tellg();
    in.seekg(0, std::ios::beg);
    if (!in || size < 0) return fail("Cannot determine safetensors file size");
    const uint64_t file_size = static_cast<uint64_t>(size);

    uint64_t hlen = 0;
    if (file_size < sizeof(hlen) || !in.read(reinterpret_cast<char*>(&hlen), sizeof(hlen)))
        return fail("Truncated safetensors header length");
    if (hlen == 0 || hlen > kMaxSafetensorsHeaderBytes) return fail("Invalid safetensors header length");
    if (hlen > file_size - sizeof(hlen)) return fail("Truncated safetensors header");
    std::string header(static_cast<size_t>(hlen), '\0');
    if (!in.read(header.data(), static_cast<std::streamsize>(hlen))) return fail("Truncated safetensors header");

    const uint64_t            base = sizeof(hlen) + hlen;
    std::vector<TensorExtent> extents;
    if (!parse_prompt_extents(header, base, file_size, &extents, err)) return false;

    std::vector<std::vector<int32_t>> prompts;
    prompts.reserve(extents.size());
    for (const TensorExtent& e : extents) {
        std::vector<int32_t> ids(static_cast<size_t>((e.end - e.begin) / sizeof(int32_t)));
        in.seekg(static_cast<std::streamoff>(base + e.begin));
        in.read(reinterpret_cast<char*>(ids.data()), static_cast<std::streamsize>(e.end - e.begin));
        if (!in) return fail("Truncated tensor payload");
        prompts.push_back(std::move(ids));
    }
    *out = std::move(prompts);
    return true;
}

}  // namespace stator::cli
