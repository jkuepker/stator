// src/tokenizer/text_util.cpp — Family-agnostic JSON / UTF-8 helpers shared by templates, parsers and the
// server (moved verbatim from v0.18.0 `chat_template.cpp` and `reasoning_parser.cpp`).

#include "tokenizer_internal.hpp"

#include <simdjson.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace stator::detail {
namespace {

std::string_view trim_ascii(std::string_view sv) noexcept {
    while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' ||
                           sv.front() == '\n' || sv.front() == '\r' ||
                           sv.front() == '\v' || sv.front() == '\f')) {
        sv.remove_prefix(1);
    }
    while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' ||
                           sv.back() == '\n' || sv.back() == '\r' ||
                           sv.back() == '\v' || sv.back() == '\f')) {
        sv.remove_suffix(1);
    }
    return sv;
}

// Decode next valid UTF-8 codepoint length (0 if invalid leading/continuation bytes).
size_t valid_utf8_len(std::string_view s, size_t pos) noexcept {
    const size_t n = s.size();
    const uint8_t b0 = static_cast<uint8_t>(s[pos]);
    if (b0 < 0x80u) return 1;
    if ((b0 & 0xE0u) == 0xC0u && pos + 1 < n) {
        const uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
        if ((b1 & 0xC0u) == 0x80u) {
            uint32_t cp = ((b0 & 0x1Fu) << 6) | (b1 & 0x3Fu);
            if (cp >= 0x80u) return 2;
        }
    } else if ((b0 & 0xF0u) == 0xE0u && pos + 2 < n) {
        const uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
        const uint8_t b2 = static_cast<uint8_t>(s[pos + 2]);
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u) {
            uint32_t cp = ((b0 & 0x0Fu) << 12) | ((b1 & 0x3Fu) << 6) | (b2 & 0x3Fu);
            if (cp >= 0x800u && !(cp >= 0xD800u && cp <= 0xDFFFu)) return 3;
        }
    } else if ((b0 & 0xF8u) == 0xF0u && pos + 3 < n) {
        const uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
        const uint8_t b2 = static_cast<uint8_t>(s[pos + 2]);
        const uint8_t b3 = static_cast<uint8_t>(s[pos + 3]);
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u) {
            uint32_t cp = ((b0 & 0x07u) << 18) | ((b1 & 0x3Fu) << 12) |
                          ((b2 & 0x3Fu) << 6) | (b3 & 0x3Fu);
            if (cp >= 0x10000u && cp <= 0x10FFFFu) return 4;
        }
    }
    return 0;
}

// Determine expected byte length of a UTF-8 leading byte (0 if invalid leading byte).
inline size_t utf8_expected_len(uint8_t b0) noexcept {
    if (b0 < 0x80u) return 1;
    if (b0 >= 0xC2u && b0 <= 0xDFu) return 2;
    if (b0 >= 0xE0u && b0 <= 0xEFu) return 3;
    if (b0 >= 0xF0u && b0 <= 0xF4u) return 4;
    return 0;
}

// Validate a 2..4 byte UTF-8 sequence starting at `p` (assuming `avail >= expected_len`).
inline bool utf8_valid_seq(const uint8_t* p, size_t len) noexcept {
    if (len == 1) return p[0] < 0x80u;
    if (len == 2) {
        return (p[0] >= 0xC2u && p[0] <= 0xDFu) && ((p[1] & 0xC0u) == 0x80u);
    }
    if (len == 3) {
        if ((p[1] & 0xC0u) != 0x80u || (p[2] & 0xC0u) != 0x80u) return false;
        if (p[0] == 0xE0u && p[1] < 0xA0u) return false; // overlong
        if (p[0] == 0xEDu && p[1] >= 0xA0u) return false; // surrogate
        return true;
    }
    if (len == 4) {
        if ((p[1] & 0xC0u) != 0x80u || (p[2] & 0xC0u) != 0x80u || (p[3] & 0xC0u) != 0x80u) return false;
        if (p[0] == 0xF0u && p[1] < 0x90u) return false; // overlong
        if (p[0] == 0xF4u && p[1] > 0x8Fu) return false; // > U+10FFFF
        return true;
    }
    return false;
}

// Check whether `avail` bytes (`1 <= avail < expected`) can still be a valid prefix of a UTF-8 sequence.
inline bool utf8_valid_prefix(const uint8_t* p, size_t avail, size_t expected) noexcept {
    if (avail == 0 || avail >= expected) return false;
    if (avail >= 2) {
        if ((p[1] & 0xC0u) != 0x80u) return false;
        if (expected == 3) {
            if (p[0] == 0xE0u && p[1] < 0xA0u) return false;
            if (p[0] == 0xEDu && p[1] >= 0xA0u) return false;
        } else if (expected == 4) {
            if (p[0] == 0xF0u && p[1] < 0x90u) return false;
            if (p[0] == 0xF4u && p[1] > 0x8Fu) return false;
        }
    }
    if (avail >= 3 && (p[2] & 0xC0u) != 0x80u) return false;
    return true;
}

void serialize_dom_element(simdjson::dom::element el,
                           bool sort_keys_recursive,
                           std::string* out) {
    switch (el.type()) {
        case simdjson::dom::element_type::NULL_VALUE:
            out->append("null");
            break;
        case simdjson::dom::element_type::BOOL:
            out->append(el.get_bool().value() ? "true" : "false");
            break;
        case simdjson::dom::element_type::INT64: {
            char buf[32];
            auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), el.get_int64().value());
            if (ec == std::errc{}) out->append(buf, static_cast<size_t>(ptr - buf));
            break;
        }
        case simdjson::dom::element_type::UINT64: {
            char buf[32];
            auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), el.get_uint64().value());
            if (ec == std::errc{}) out->append(buf, static_cast<size_t>(ptr - buf));
            break;
        }
        case simdjson::dom::element_type::DOUBLE:
            out->append(format_python_float(el.get_double().value()));
            break;
        case simdjson::dom::element_type::STRING:
            append_json_string(el.get_string().value(), out);
            break;
        case simdjson::dom::element_type::ARRAY: {
            out->push_back('[');
            bool first = true;
            simdjson::dom::array arr;
            if (el.get_array().get(arr) == simdjson::SUCCESS) {
                for (simdjson::dom::element item : arr) {
                    if (!first) out->push_back(',');
                    first = false;
                    serialize_dom_element(item, sort_keys_recursive, out);
                }
            }
            out->push_back(']');
            break;
        }
        case simdjson::dom::element_type::OBJECT: {
            out->push_back('{');
            simdjson::dom::object obj;
            if (el.get_object().get(obj) == simdjson::SUCCESS) {
                if (sort_keys_recursive) {
                    std::vector<std::pair<std::string_view, simdjson::dom::element>> entries;
                    for (auto kv : obj) {
                        entries.emplace_back(kv.key, kv.value);
                    }
                    std::sort(entries.begin(), entries.end(),
                              [](const auto& a, const auto& b) { return a.first < b.first; });
                    for (size_t i = 0; i < entries.size(); ++i) {
                        if (i > 0) out->push_back(',');
                        append_json_string(entries[i].first, out);
                        out->push_back(':');
                        serialize_dom_element(entries[i].second, true, out);
                    }
                } else {
                    bool first = true;
                    for (auto kv : obj) {
                        if (!first) out->push_back(',');
                        first = false;
                        append_json_string(kv.key, out);
                        out->push_back(':');
                        serialize_dom_element(kv.value, false, out);
                    }
                }
            }
            out->push_back('}');
            break;
        }
        default:
            out->append(simdjson::minify(el));
            break;
    }
}

} // namespace

std::string format_python_float(double val) {
    if (!std::isfinite(val)) {
        return "0.0";
    }
    if (val == 0.0) {
        return std::signbit(val) ? "-0.0" : "0.0";
    }
    char buf[64];
    const double ax = std::abs(val);
    if (ax >= 1e-4 && ax < 1e16) {
        auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), val, std::chars_format::fixed);
        if (ec == std::errc{}) {
            std::string s(buf, static_cast<size_t>(ptr - buf));
            if (s.find('.') == std::string::npos) {
                s.append(".0");
            }
            return s;
        }
    } else {
        auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), val, std::chars_format::scientific);
        if (ec == std::errc{}) {
            return std::string(buf, static_cast<size_t>(ptr - buf));
        }
    }
    // Fallback if buffer ever insufficient.
    int n = std::snprintf(buf, sizeof(buf), "%.17g", val);
    return std::string(buf, n > 0 ? static_cast<size_t>(n) : 0u);
}

std::string sanitize_utf8(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
        size_t len = valid_utf8_len(s, i);
        if (len > 0) {
            out.append(s.data() + i, len);
            i += len;
        } else {
            out.append("\xEF\xBF\xBD", 3);
            ++i;
        }
    }
    return out;
}

void append_json_string(std::string_view s, std::string* out) {
    static constexpr char kHex[] = "0123456789abcdef";
    out->push_back('"');
    size_t i = 0;
    const size_t n = s.size();
    while (i < n) {
        const uint8_t b = static_cast<uint8_t>(s[i]);
        if (b < 0x80u) {
            switch (b) {
                case '"':  out->append("\\\""); break;
                case '\\': out->append("\\\\"); break;
                case '\b': out->append("\\b");  break;
                case '\f': out->append("\\f");  break;
                case '\n': out->append("\\n");  break;
                case '\r': out->append("\\r");  break;
                case '\t': out->append("\\t");  break;
                default:
                    if (b < 0x20u) {
                        out->append("\\u00");
                        out->push_back(kHex[(b >> 4) & 0xFu]);
                        out->push_back(kHex[b & 0xFu]);
                    } else {
                        out->push_back(static_cast<char>(b));
                    }
                    break;
            }
            ++i;
        } else {
            size_t len = valid_utf8_len(s, i);
            if (len > 0) {
                out->append(s.data() + i, len);
                i += len;
            } else {
                out->append("\xEF\xBF\xBD", 3);
                ++i;
            }
        }
    }
    out->push_back('"');
}

std::string drain_utf8_buffer(std::string* buf, bool final_flush) {
    std::string out;
    if (buf->empty()) return out;
    out.reserve(buf->size());

    const uint8_t* data = reinterpret_cast<const uint8_t*>(buf->data());
    const size_t n = buf->size();
    size_t i = 0;

    while (i < n) {
        const uint8_t b0 = data[i];
        size_t exp = utf8_expected_len(b0);
        if (exp == 0) {
            out.append("\xEF\xBF\xBD", 3);
            ++i;
            continue;
        }
        if (exp == 1) {
            out.push_back(static_cast<char>(b0));
            ++i;
            continue;
        }
        const size_t avail = n - i;
        if (avail < exp) {
            if (!final_flush && utf8_valid_prefix(data + i, avail, exp)) {
                break; // Keep valid incomplete UTF-8 suffix in buffer for next token.
            }
            out.append("\xEF\xBF\xBD", 3);
            ++i;
            continue;
        }
        if (utf8_valid_seq(data + i, exp)) {
            out.append(buf->data() + i, exp);
            i += exp;
        } else {
            out.append("\xEF\xBF\xBD", 3);
            ++i;
        }
    }

    if (i == n) {
        buf->clear();
    } else if (i > 0) {
        buf->erase(0, i);
    }
    return out;
}

Status canonicalize_json(std::string_view raw_json,
                         bool sort_keys_recursive,
                         std::string* out_json) {
    if (!out_json) {
        return Status::Err(ErrorCode::InvalidArgument, "out_json is null");
    }
    thread_local simdjson::dom::parser parser;
    simdjson::padded_string padded(raw_json.data(), raw_json.size());
    simdjson::dom::element el;
    auto err = parser.parse(padded).get(el);
    if (err) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "Invalid JSON: " + std::string(simdjson::error_message(err)));
    }
    out_json->clear();
    serialize_dom_element(el, sort_keys_recursive, out_json);
    return Status::Ok();
}

Status canonicalize_tool_args_json(std::string_view raw_json,
                                   std::string* out_json) {
    if (!out_json) {
        return Status::Err(ErrorCode::InvalidArgument, "out_json is null");
    }
    std::string_view trimmed = trim_ascii(raw_json);
    if (trimmed.empty()) {
        *out_json = "{}";
        return Status::Ok();
    }
    thread_local simdjson::dom::parser parser;
    simdjson::padded_string padded(trimmed.data(), trimmed.size());
    simdjson::dom::element el;
    auto err = parser.parse(padded).get(el);
    if (err) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "Invalid tool call arguments JSON: " +
                               std::string(simdjson::error_message(err)));
    }
    simdjson::dom::object obj;
    if (el.get_object().get(obj) != simdjson::SUCCESS) {
        return Status::Err(ErrorCode::InvalidArgument, "tool call arguments must be an object");
    }

    std::vector<std::pair<std::string_view, simdjson::dom::element>> entries;
    for (auto kv : obj) {
        entries.emplace_back(kv.key, kv.value);
    }
    std::sort(entries.begin(), entries.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });

    out_json->clear();
    out_json->push_back('{');
    for (size_t i = 0; i < entries.size(); ++i) {
        if (i > 0) out_json->push_back(',');
        append_json_string(entries[i].first, out_json);
        out_json->push_back(':');
        // Matches chat_template.jinja line 117: `value | tojson(separators=(",", ":"))` (no recursive sort).
        serialize_dom_element(entries[i].second, /*sort_keys_recursive=*/false, out_json);
    }
    out_json->push_back('}');
    return Status::Ok();
}

} // namespace stator::detail
