#pragma once

// src/tokenizer/deepseek_v41_specials.hpp — DeepSeek-V4.1-ONLY tokenizer facts shared by the DeepSeek-V4.1 loader
// (`deepseek_v41_loader.cpp`), pre-tokenizer (`pretok_deepseek_v41.cpp`), chat template
// (`templates/deepseek_v41_template.cpp`) and streaming parser (`parsers/deepseek_v41_parser.cpp`).
// Shared tokenizer code (`bpe_core`, `pretok_o200k`, `json_grammar`, `text_util`, `unicode_tables`) and
// `include/stator/` must NEVER include this header (AGENTS.md §3.3).
//
// Ground truth (spark1, `DeepSeek-V4.1-Flash-1214` `tokenizer.json` + `encoding/encoding.py` + `chat_template.jinja`):
//   - `model.vocab` = 128,000 byte-level BPE ranks (ids 0..127999; ids 0..2 are the bos / eos / pad literals, which
//     are ALSO listed in `added_tokens`), `model.merges` = 127,741 entries (rank-ordered by target id), no
//     `ignore_merges`, no byte fallback, empty normalizer, ByteLevel post-processor / decoder.
//   - `added_tokens` = 1,283 entries (ids 0..2 and 128000..129279; total vocabulary 129,280). HF matches EVERY added
//     token while encoding, including the `special: false` ones (`<｜User｜>`, `<think>`, `｜DSML｜`, ...).
//   - Control ids are resolved BY LITERAL from the bound Tokenizer (`special_token_id()`), so the same code serves the
//     real vocab and synthetic test fixtures. The only numeric layout fact here is the canonical vocabulary size.
//   - V4.1 DSML uses SPACED tag names: `<｜DSML｜ calls>`, `<｜DSML｜ invoke name="…">`,
//     `<｜DSML｜ parameter name="…" string="true|false">…</｜DSML｜ parameter>` (the V4 unspaced `tool_calls` form is
//     rejected by the reference parser).

#include "stator/tokenizer.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "tokenizer_internal.hpp"

namespace stator::dsv41_tok {

// `tokenizer.json`: 128,000 BPE ranks + 1,280 added ids above them = 129,280 (= `config.json` vocab_size).
inline constexpr uint32_t kCanonicalVocabSize = 129280;

inline constexpr std::string_view kLitBos            = "<｜begin▁of▁sentence｜>";
inline constexpr std::string_view kLitEos            = "<｜end▁of▁sentence｜>";
inline constexpr std::string_view kLitPad            = "<｜▁pad▁｜>";
inline constexpr std::string_view kLitUser           = "<｜User｜>";
inline constexpr std::string_view kLitAssistant      = "<｜Assistant｜>";
inline constexpr std::string_view kLitSystem         = "<｜System｜>";
inline constexpr std::string_view kLitLatestReminder = "<｜latest_reminder｜>";
inline constexpr std::string_view kLitThinkBegin     = "<think>";
inline constexpr std::string_view kLitThinkEnd       = "</think>";
inline constexpr std::string_view kLitDsml           = "｜DSML｜";
inline constexpr std::string_view kLitImage          = "<｜deepseek_image｜>";

// Grounding markers the assistant may generate and that `encoding.py::_assistant_content` keeps as control tokens.
inline constexpr std::string_view kGroundingTokens[] = {
    "<｜/polygon｜>", "<｜polygon｜>", "<｜/point｜>", "<｜point｜>", "<｜/box｜>", "<｜box｜>", "<｜/ref｜>", "<｜ref｜>",
};

// DSML tag skeleton (`encoding.py`: `<{dsml}{tag}…>` with tag names " calls" / " invoke" / " parameter").
inline constexpr std::string_view kCallsOpenTail   = " calls>";            // after "<｜DSML｜"
inline constexpr std::string_view kInvokeOpen      = "<｜DSML｜ invoke";
inline constexpr std::string_view kInvokeClose     = "</｜DSML｜ invoke>";
inline constexpr std::string_view kParamOpen       = "<｜DSML｜ parameter";
inline constexpr std::string_view kParamClose      = "</｜DSML｜ parameter>";
inline constexpr std::string_view kCallsMarker     = "\n\n<｜DSML｜ calls";  // assistant `tool_calls_start_token`
inline constexpr std::string_view kCallsClose      = "</｜DSML｜ calls>";

struct ControlIds {
    int32_t bos            = -1;
    int32_t eos            = -1;
    int32_t pad            = -1;
    int32_t user           = -1;
    int32_t assistant      = -1;
    int32_t system         = -1;
    int32_t latest_reminder = -1;
    int32_t think_begin    = -1;
    int32_t think_end      = -1;
    int32_t dsml           = -1;
};

// Resolve every protocol literal. With `require_all`, returns InvalidArgument naming the first missing literal.
inline Status resolve_control_ids(const Tokenizer& tok, ControlIds* out, bool require_all) {
    std::string missing;
    auto get = [&](std::string_view lit) -> int32_t {
        if (std::optional<int32_t> id = tok.special_token_id(lit); id.has_value()) return *id;
        if (missing.empty()) missing = std::string(lit);
        return -1;
    };
    ControlIds ids;
    ids.bos             = get(kLitBos);
    ids.eos             = get(kLitEos);
    ids.user            = get(kLitUser);
    ids.assistant       = get(kLitAssistant);
    ids.system          = get(kLitSystem);
    ids.latest_reminder = get(kLitLatestReminder);
    ids.think_begin     = get(kLitThinkBegin);
    ids.think_end       = get(kLitThinkEnd);
    ids.dsml            = get(kLitDsml);
    if (std::optional<int32_t> pad = tok.special_token_id(kLitPad); pad.has_value()) ids.pad = *pad;
    *out = ids;
    if (require_all && !missing.empty()) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "DeepSeek-V4.1 tokenizer is missing special token literal " + missing);
    }
    return Status::Ok();
}

// ============================================================================
// Python-compatible JSON values: `json.loads` (insertion order, dict duplicate-key semantics) and
// `json.dumps(ensure_ascii=False)` with either the default ", " / ": " separators (`encoding.py::to_json`) or compact.
// ============================================================================
struct PyJson {
    enum class Kind : uint8_t { Null, Bool, Int, Float, Str, Array, Object };
    Kind                                        kind = Kind::Null;
    bool                                        b = false;
    double                                      f = 0.0;
    std::string                                 text;  // Int: canonical digits; Str: decoded UTF-8
    std::vector<PyJson>                         arr;  // Array elements / Object values
    std::vector<std::string>                    keys;  // Object: insertion-ordered keys (parallel to `arr`)
    // Object values live in `arr` (parallel to `keys`) so the type stays complete-able under libstdc++ + clang.
};

class PyJsonParser {
public:
    explicit PyJsonParser(std::string_view s) : s_(s) {}

    bool parse(PyJson* out) {
        skip_ws();
        if (!parse_value(out, 0)) return false;
        skip_ws();
        return pos_ == s_.size();
    }

private:
    static constexpr int kMaxDepth = 512;

    void skip_ws() noexcept {
        while (pos_ < s_.size() && (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\n' || s_[pos_] == '\r')) ++pos_;
    }
    bool consume(std::string_view lit) noexcept {
        if (s_.substr(pos_, lit.size()) != lit) return false;
        pos_ += lit.size();
        return true;
    }
    static bool is_digit(char c) noexcept { return c >= '0' && c <= '9'; }

    bool parse_value(PyJson* out, int depth) {
        if (pos_ >= s_.size() || depth > kMaxDepth) return false;
        const char c = s_[pos_];
        if (c == '{') return parse_object(out, depth);
        if (c == '[') return parse_array(out, depth);
        if (c == '"') {
            out->kind = PyJson::Kind::Str;
            return parse_string(&out->text);
        }
        if (consume("null")) { out->kind = PyJson::Kind::Null; return true; }
        if (consume("true")) { out->kind = PyJson::Kind::Bool; out->b = true; return true; }
        if (consume("false")) { out->kind = PyJson::Kind::Bool; out->b = false; return true; }
        if (consume("NaN")) { out->kind = PyJson::Kind::Float; out->f = std::nan(""); return true; }
        if (consume("Infinity")) { out->kind = PyJson::Kind::Float; out->f = HUGE_VAL; return true; }
        if (consume("-Infinity")) { out->kind = PyJson::Kind::Float; out->f = -HUGE_VAL; return true; }
        if (c == '-' || is_digit(c)) return parse_number(out);
        return false;
    }

    bool parse_number(PyJson* out) {
        const size_t start = pos_;
        if (s_[pos_] == '-') ++pos_;
        if (pos_ >= s_.size() || !is_digit(s_[pos_])) return false;
        if (s_[pos_] == '0') {
            ++pos_;
        } else {
            while (pos_ < s_.size() && is_digit(s_[pos_])) ++pos_;
        }
        bool is_float = false;
        if (pos_ + 1 < s_.size() && s_[pos_] == '.' && is_digit(s_[pos_ + 1])) {
            is_float = true;
            pos_ += 1;
            while (pos_ < s_.size() && is_digit(s_[pos_])) ++pos_;
        }
        if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
            size_t p = pos_ + 1;
            if (p < s_.size() && (s_[p] == '+' || s_[p] == '-')) ++p;
            if (p < s_.size() && is_digit(s_[p])) {
                is_float = true;
                while (p < s_.size() && is_digit(s_[p])) ++p;
                pos_ = p;
            }
        }
        const std::string num(s_.substr(start, pos_ - start));
        if (is_float) {
            out->kind = PyJson::Kind::Float;
            out->f = std::strtod(num.c_str(), nullptr);
        } else {
            out->kind = PyJson::Kind::Int;
            out->text = (num == "-0") ? std::string("0") : num;
        }
        return true;
    }

    static void append_utf8(uint32_t cp, std::string* out) {
        if (cp < 0x80u) {
            out->push_back(static_cast<char>(cp));
        } else if (cp < 0x800u) {
            out->push_back(static_cast<char>(0xC0u | (cp >> 6)));
            out->push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp < 0x10000u) {
            out->push_back(static_cast<char>(0xE0u | (cp >> 12)));
            out->push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out->push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else {
            out->push_back(static_cast<char>(0xF0u | (cp >> 18)));
            out->push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            out->push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out->push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    }

    bool parse_hex4(uint32_t* out) {
        if (pos_ + 4 > s_.size()) return false;
        uint32_t v = 0;
        for (size_t i = 0; i < 4; ++i) {
            const char h = s_[pos_ + i];
            v <<= 4;
            if (h >= '0' && h <= '9') v |= static_cast<uint32_t>(h - '0');
            else if (h >= 'a' && h <= 'f') v |= static_cast<uint32_t>(h - 'a' + 10);
            else if (h >= 'A' && h <= 'F') v |= static_cast<uint32_t>(h - 'A' + 10);
            else return false;
        }
        pos_ += 4;
        *out = v;
        return true;
    }

    bool parse_string(std::string* out) {
        out->clear();
        ++pos_;  // opening quote
        while (pos_ < s_.size()) {
            const uint8_t c = static_cast<uint8_t>(s_[pos_]);
            if (c == '"') {
                ++pos_;
                return true;
            }
            if (c < 0x20u) return false;  // json.loads(strict=True) rejects raw control characters
            if (c != '\\') {
                out->push_back(static_cast<char>(c));
                ++pos_;
                continue;
            }
            if (++pos_ >= s_.size()) return false;
            const char e = s_[pos_++];
            switch (e) {
                case '"': out->push_back('"'); break;
                case '\\': out->push_back('\\'); break;
                case '/': out->push_back('/'); break;
                case 'b': out->push_back('\b'); break;
                case 'f': out->push_back('\f'); break;
                case 'n': out->push_back('\n'); break;
                case 'r': out->push_back('\r'); break;
                case 't': out->push_back('\t'); break;
                case 'u': {
                    uint32_t cp = 0;
                    if (!parse_hex4(&cp)) return false;
                    if (cp >= 0xD800u && cp <= 0xDBFFu && s_.substr(pos_, 2) == "\\u") {
                        const size_t save = pos_;
                        pos_ += 2;
                        uint32_t lo = 0;
                        if (parse_hex4(&lo) && lo >= 0xDC00u && lo <= 0xDFFFu) {
                            cp = 0x10000u + ((cp - 0xD800u) << 10) + (lo - 0xDC00u);
                        } else {
                            pos_ = save;
                        }
                    }
                    if (cp >= 0xD800u && cp <= 0xDFFFu) cp = 0xFFFDu;  // lone surrogate: not representable in UTF-8
                    append_utf8(cp, out);
                    break;
                }
                default:
                    return false;
            }
        }
        return false;
    }

    bool parse_array(PyJson* out, int depth) {
        out->kind = PyJson::Kind::Array;
        ++pos_;
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == ']') {
            ++pos_;
            return true;
        }
        while (true) {
            skip_ws();
            PyJson v;
            if (!parse_value(&v, depth + 1)) return false;
            out->arr.push_back(std::move(v));
            skip_ws();
            if (pos_ >= s_.size()) return false;
            if (s_[pos_] == ',') { ++pos_; continue; }
            if (s_[pos_] == ']') { ++pos_; return true; }
            return false;
        }
    }

    bool parse_object(PyJson* out, int depth) {
        out->kind = PyJson::Kind::Object;
        ++pos_;
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == '}') {
            ++pos_;
            return true;
        }
        std::unordered_map<std::string, size_t> index;
        while (true) {
            skip_ws();
            if (pos_ >= s_.size() || s_[pos_] != '"') return false;
            std::string key;
            if (!parse_string(&key)) return false;
            skip_ws();
            if (pos_ >= s_.size() || s_[pos_] != ':') return false;
            ++pos_;
            skip_ws();
            PyJson v;
            if (!parse_value(&v, depth + 1)) return false;
            // Python dict: a duplicate key keeps its first position and takes the last value.
            if (auto it = index.find(key); it != index.end()) {
                out->arr[it->second] = std::move(v);
            } else {
                index.emplace(key, out->keys.size());
                out->keys.push_back(std::move(key));
                out->arr.push_back(std::move(v));
            }
            skip_ws();
            if (pos_ >= s_.size()) return false;
            if (s_[pos_] == ',') { ++pos_; continue; }
            if (s_[pos_] == '}') { ++pos_; return true; }
            return false;
        }
    }

    std::string_view s_;
    size_t           pos_ = 0;
};

// `json.dumps(v, ensure_ascii=False)`; `compact` selects (",", ":") instead of the Python default (", ", ": ").
inline void py_dumps(const PyJson& v, bool compact, std::string* out) {
    switch (v.kind) {
        case PyJson::Kind::Null: out->append("null"); return;
        case PyJson::Kind::Bool: out->append(v.b ? "true" : "false"); return;
        case PyJson::Kind::Int: out->append(v.text); return;
        case PyJson::Kind::Float:
            if (std::isnan(v.f)) out->append("NaN");
            else if (std::isinf(v.f)) out->append(v.f > 0 ? "Infinity" : "-Infinity");
            else out->append(detail::format_python_float(v.f));
            return;
        case PyJson::Kind::Str: detail::append_json_string(v.text, out); return;
        case PyJson::Kind::Array:
            out->push_back('[');
            for (size_t i = 0; i < v.arr.size(); ++i) {
                if (i) out->append(compact ? "," : ", ");
                py_dumps(v.arr[i], compact, out);
            }
            out->push_back(']');
            return;
        case PyJson::Kind::Object:
            out->push_back('{');
            for (size_t i = 0; i < v.keys.size(); ++i) {
                if (i) out->append(compact ? "," : ", ");
                detail::append_json_string(v.keys[i], out);
                out->append(compact ? ":" : ": ");
                py_dumps(v.arr[i], compact, out);
            }
            out->push_back('}');
            return;
    }
}

// True iff the dumped value is strict RFC 8259 JSON (no NaN / Infinity).
inline bool py_is_strict_json(const PyJson& v) noexcept {
    switch (v.kind) {
        case PyJson::Kind::Float: return std::isfinite(v.f);
        case PyJson::Kind::Array:
        case PyJson::Kind::Object:
            for (const PyJson& e : v.arr) if (!py_is_strict_json(e)) return false;
            return true;
        default: return true;
    }
}

} // namespace stator::dsv41_tok

namespace stator::bpe {

// Hand-written scanner for the DeepSeek-V4.1 pre-tokenizer (`tokenizer.json` `Sequence` of three isolated `Split`s
// + ByteLevel without regex), implemented in `pretok_deepseek_v41.cpp`:
//   S1 \p{N}{1,3}
//   S2 [一-龥぀-ゟ゠-ヿ]+                         (U+4E00-9FA5, U+3040-309F, U+30A0-30FF)
//   S3 [!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
//      | ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
// Each stage splits the pieces of the previous one (matches AND gaps are pieces), so S3 never sees digits / S2 runs.
// Returns the end byte offset of the next piece starting at `pos` (always > pos when pos < text.size()).
size_t dsv41_next_pretoken_end(std::string_view text, size_t pos) noexcept;

} // namespace stator::bpe
