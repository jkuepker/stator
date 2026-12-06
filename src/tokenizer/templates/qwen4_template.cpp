// src/tokenizer/templates/qwen4_template.cpp — Qwen4 ChatML renderer (roadmap §7.3, contract §9.3–§9.4).
//
// Reference: `encoding_qwen4.py` `Qwen4ChatEncoder.encode` (NOT the compat Jinja). The renderer builds the exact
// same ordered segment list `[(text, allow_special)]`; `render` concatenates the texts and `encode_chat` encodes
// every segment independently (control segments with `allow_special = true`, data segments with
// `encode_ordinary`), so user / tool / model text can never inject `<|im_end|>`, `<think>`, `<tool_call>`, ….
//
//   [effort]    <|im_start|>system\nReasoning effort is set to {effort}.[\n\n{tools block}]<|im_end|>\n   (index 0)
//   [system]    <|im_start|>system\n{content}<|im_end|>\n                 (`developer` == `system`; separate turn)
//   [user]      <|im_start|>user\n{content}<|im_end|>\n
//   [tool]      <|im_start|>tool\n{content}\n<|im_end|>\n                 (no <tool_response> wrapper)
//   [assistant] <|im_start|>assistant\n<think>{reasoning.strip()}</think>{content.strip()}{tool calls}<|im_end|>\n
//   [tool call] <tool_call>\n<function={name}>\n<parameter={k}>\n{v}\n</parameter>\n…</function>\n</tool_call>
//   [gen]       <|im_start|>assistant\n<think>          (effort != off: out_starts_in_reasoning = true)
//               <|im_start|>assistant\n<think></think>  (effort == off)
//
// Effort = THINKING_MAPPING[(enable_thinking, reasoning_effort_str)] with efforts {xhigh, high, low, off};
// (None, None) -> high, enable_thinking=false == off, conflicting combos / unknown strings / numeric efforts are
// rejected (InvalidArgument). The effort turn is ALWAYS inserted at index 0 (also for "off"), so tools attach to it
// and a caller-supplied system message renders as its own turn after it.
//
// Python-semantics details reproduced bit-for-bit:
//   - `str.strip()` uses Python's Unicode whitespace set (`str.isspace`), not ASCII only.
//   - Tool arguments: `json.loads(arguments.strip())` (dict, or list of dicts expanded in order); duplicate keys keep
//     their first position with the last value; values render via `_as_text` (str verbatim, else `json.dumps`).
//   - `json.dumps(..., ensure_ascii=False)`: ", " / ": " separators, insertion order, ints keep their digits, floats
//     use Python `repr`, NaN / Infinity literals, Python string escaping.
//   - Consecutive tool results are reordered to the preceding assistant's `tool_calls` order when every result in
//     the run carries a matching `tool_call_id` (`_reorder_tool_results`); otherwise input order is kept.
//   - `preserve_thinking = false` (factory option) empties assistant reasoning before the last user turn.

#include "../bpe_core.hpp"
#include "../qwen4_specials.hpp"
#include "../tokenizer_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace stator {
namespace {

// ============================================================================
// Python str.isspace / str.strip on UTF-8
// ============================================================================
constexpr bool py_isspace(uint32_t cp) noexcept {
    return (cp >= 0x09u && cp <= 0x0Du) || (cp >= 0x1Cu && cp <= 0x20u) || cp == 0x85u || cp == 0xA0u ||
           cp == 0x1680u || (cp >= 0x2000u && cp <= 0x200Au) || cp == 0x2028u || cp == 0x2029u || cp == 0x202Fu ||
           cp == 0x205Fu || cp == 0x3000u;
}

std::string_view py_strip(std::string_view s) noexcept {
    size_t begin = 0;
    size_t end = 0;
    bool seen = false;
    size_t pos = 0;
    while (pos < s.size()) {
        size_t len = 0;
        const uint32_t cp = bpe::decode_utf8(s, pos, &len);
        if (!py_isspace(cp)) {
            if (!seen) {
                begin = pos;
                seen = true;
            }
            end = pos + len;
        }
        pos += len;
    }
    return seen ? s.substr(begin, end - begin) : std::string_view{};
}

// ============================================================================
// Python-compatible JSON values: json.loads (insertion order, dict duplicate-key semantics) and
// json.dumps(ensure_ascii=False) with default separators.
// ============================================================================
struct PyJson {
    enum class Kind : uint8_t { Null, Bool, Int, Float, Str, Array, Object };
    Kind                                         kind = Kind::Null;
    bool                                         b = false;
    double                                       f = 0.0;
    std::string                                  text;  // Int: canonical digits; Str: decoded UTF-8
    std::vector<PyJson>                          arr;
    std::vector<std::pair<std::string, PyJson>>  obj;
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
        while (pos_ < s_.size() && (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\n' || s_[pos_] == '\r')) {
            ++pos_;
        }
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
                out->obj[it->second].second = std::move(v);
            } else {
                index.emplace(key, out->obj.size());
                out->obj.emplace_back(std::move(key), std::move(v));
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

void py_dumps(const PyJson& v, std::string* out) {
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
                if (i) out->append(", ");
                py_dumps(v.arr[i], out);
            }
            out->push_back(']');
            return;
        case PyJson::Kind::Object:
            out->push_back('{');
            for (size_t i = 0; i < v.obj.size(); ++i) {
                if (i) out->append(", ");
                detail::append_json_string(v.obj[i].first, out);
                out->append(": ");
                py_dumps(v.obj[i].second, out);
            }
            out->push_back('}');
            return;
    }
}

// `Qwen4ChatEncoder._as_text`.
std::string as_text(const PyJson& v) {
    if (v.kind == PyJson::Kind::Str) return v.text;
    std::string out;
    py_dumps(v, &out);
    return out;
}

// `Qwen4ChatEncoder._normalize_arguments` (strict_arguments = True) for an OpenAI JSON-string `arguments`.
Status normalize_arguments(std::string_view arguments, std::vector<std::pair<std::string, PyJson>>* pairs) {
    pairs->clear();
    const std::string_view s = py_strip(arguments);
    if (s.empty()) return Status::Ok();
    PyJson root;
    if (!PyJsonParser(s).parse(&root)) {
        return Status::Err(ErrorCode::InvalidArgument, "tool arguments not valid JSON: " + std::string(arguments));
    }
    if (root.kind == PyJson::Kind::Object) {
        *pairs = std::move(root.obj);
        return Status::Ok();
    }
    if (root.kind == PyJson::Kind::Array) {
        for (PyJson& item : root.arr) {
            if (item.kind != PyJson::Kind::Object) {
                return Status::Err(ErrorCode::InvalidArgument, "list argument element must be a JSON object");
            }
            for (auto& kv : item.obj) pairs->push_back(std::move(kv));
        }
        return Status::Ok();
    }
    return Status::Err(ErrorCode::InvalidArgument, "unsupported tool arguments type (expected object or list)");
}

// ============================================================================
// Segments & effort
// ============================================================================
struct Segment {
    std::string text;
    bool        allow_special = false;
};

void sp(std::vector<Segment>* segs, std::string text) {
    if (!text.empty()) segs->push_back({std::move(text), true});
}
void dt(std::vector<Segment>* segs, std::string text) {
    if (!text.empty()) segs->push_back({std::move(text), false});
}

// `Qwen4ChatEncoder.normalize_thinking_controls` (THINKING_MAPPING).
Status resolve_effort(const ChatRenderOptions& opts, std::string* effort) {
    if (opts.reasoning_effort_num.has_value()) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "Qwen4 reasoning_effort must be one of xhigh, high, low, off (numeric effort unsupported)");
    }
    std::optional<std::string_view> e;
    if (opts.reasoning_effort_str.has_value()) {
        const std::string& v = *opts.reasoning_effort_str;
        if (v != "xhigh" && v != "high" && v != "low" && v != "off") {
            return Status::Err(ErrorCode::InvalidArgument,
                               "unsupported reasoning_effort value '" + v + "', expected one of xhigh, high, low, off");
        }
        e = v;
    }
    const std::optional<bool> think = opts.enable_thinking;
    if (!think.has_value()) {
        *effort = e.has_value() ? std::string(*e) : std::string("high");
        return Status::Ok();
    }
    if (!*think) {
        if (!e.has_value() || *e == "off") {
            *effort = "off";
            return Status::Ok();
        }
    } else {
        if (!e.has_value()) {
            *effort = "high";
            return Status::Ok();
        }
        if (*e != "off") {
            *effort = std::string(*e);
            return Status::Ok();
        }
    }
    return Status::Err(ErrorCode::InvalidArgument,
                       std::string("conflicting thinking settings: enable_thinking=") + (*think ? "true" : "false") +
                           " reasoning_effort=" + std::string(*e));
}

// ============================================================================
// Renderer
// ============================================================================
class Qwen4ChatTemplate final : public ChatTemplateRenderer {
public:
    Qwen4ChatTemplate(const Tokenizer& tokenizer, bool preserve_thinking)
        : tokenizer_(tokenizer), preserve_thinking_(preserve_thinking) {}

    Status render(const std::vector<ChatMessage>& messages,
                  const ChatRenderOptions& opts,
                  std::string* out_rendered) const override {
        if (!out_rendered) return Status::Err(ErrorCode::InvalidArgument, "out_rendered is null");
        std::vector<Segment> segs;
        bool starts = false;
        if (Status st = build_segments(messages, opts, &segs, &starts); !st.ok()) return st;
        out_rendered->clear();
        for (const Segment& s : segs) out_rendered->append(s.text);
        return Status::Ok();
    }

    Status encode_chat(const std::vector<ChatMessage>& messages,
                       const ChatRenderOptions& opts,
                       std::vector<int32_t>* out_ids,
                       bool* out_starts_in_reasoning) const override {
        if (!out_ids) return Status::Err(ErrorCode::InvalidArgument, "out_ids is null");
        std::vector<Segment> segs;
        bool starts = false;
        if (Status st = build_segments(messages, opts, &segs, &starts); !st.ok()) return st;
        out_ids->clear();
        std::vector<int32_t> piece;
        for (const Segment& s : segs) {
            if (Status st = tokenizer_.encode(s.text, s.allow_special, &piece); !st.ok()) return st;
            out_ids->insert(out_ids->end(), piece.begin(), piece.end());
        }
        if (out_starts_in_reasoning) *out_starts_in_reasoning = starts;
        return Status::Ok();
    }

private:
    // `Qwen4ChatEncoder.normalize_messages`: roles, preserve_thinking, tool-result reordering.
    Status normalize_messages(const std::vector<ChatMessage>& in, std::vector<ChatMessage>* out) const {
        *out = in;
        for (ChatMessage& m : *out) {
            if (m.role == "developer") m.role = "system";
            if (m.role != "system" && m.role != "user" && m.role != "assistant" && m.role != "tool") {
                return Status::Err(ErrorCode::InvalidArgument,
                                   "unsupported message role '" + m.role + "', expected system, user, assistant, tool");
            }
        }
        if (!preserve_thinking_) {
            size_t last_user = SIZE_MAX;
            for (size_t i = out->size(); i-- > 0;) {
                if ((*out)[i].role == "user") {
                    last_user = i;
                    break;
                }
            }
            if (last_user != SIZE_MAX) {
                for (size_t i = 0; i < last_user; ++i) {
                    if ((*out)[i].role == "assistant") (*out)[i].reasoning_content.clear();
                }
            }
        }
        reorder_tool_results(out);
        return Status::Ok();
    }

    // `Qwen4ChatEncoder._reorder_tool_results`.
    static void reorder_tool_results(std::vector<ChatMessage>* msgs) {
        std::vector<ChatMessage> out;
        out.reserve(msgs->size());
        std::unordered_map<std::string, size_t> id_index;  // call id -> 1-based position (first occurrence)
        size_t i = 0;
        const size_t n = msgs->size();
        while (i < n) {
            ChatMessage& m = (*msgs)[i];
            if (m.role == "assistant") {
                id_index.clear();
                for (size_t p = 0; p < m.tool_calls.size(); ++p) {
                    if (!m.tool_calls[p].id.empty()) id_index.emplace(m.tool_calls[p].id, p + 1);
                }
                out.push_back(std::move(m));
                ++i;
                continue;
            }
            if (m.role != "tool") {
                out.push_back(std::move(m));
                ++i;
                continue;
            }
            struct RunItem {
                size_t pos;
                size_t off;
                size_t idx;
            };
            std::vector<RunItem> run;
            bool unresolved = false;
            size_t off = 0;
            while (i < n && (*msgs)[i].role == "tool") {
                const std::string& cid = (*msgs)[i].tool_call_id;
                const auto it = cid.empty() ? id_index.end() : id_index.find(cid);
                if (it == id_index.end()) {
                    unresolved = true;
                    run.push_back({0, off, i});
                } else {
                    run.push_back({it->second, off, i});
                }
                ++off;
                ++i;
            }
            if (!unresolved) {
                std::stable_sort(run.begin(), run.end(), [](const RunItem& a, const RunItem& b) {
                    return a.pos != b.pos ? a.pos < b.pos : a.off < b.off;
                });
            }
            for (const RunItem& r : run) out.push_back(std::move((*msgs)[r.idx]));
        }
        *msgs = std::move(out);
    }

    static Status render_tools_block(const std::vector<ToolDeclaration>& tools, std::vector<Segment>* segs) {
        sp(segs,
           "# Tools\n\n"
           "You may call one or more functions to assist with the user query.\n\n"
           "You are provided with function signatures within <tools></tools> XML tags:\n"
           "<tools>\n");
        for (const ToolDeclaration& t : tools) {
            // OpenAI shape `{"type": "function", "function": {"name", "description", "parameters"}}`
            // (`_normalize_tools` forces type "function"); `json.dumps(tool, ensure_ascii=False)`.
            PyJson fn;
            fn.kind = PyJson::Kind::Object;
            PyJson name;
            name.kind = PyJson::Kind::Str;
            name.text = t.name;
            fn.obj.emplace_back("name", std::move(name));
            if (!t.description.empty()) {
                PyJson desc;
                desc.kind = PyJson::Kind::Str;
                desc.text = t.description;
                fn.obj.emplace_back("description", std::move(desc));
            }
            if (!t.parameters_json.empty()) {
                PyJson params;
                if (!PyJsonParser(t.parameters_json).parse(&params)) {
                    return Status::Err(ErrorCode::InvalidArgument,
                                       "tool '" + t.name + "' parameters is not valid JSON");
                }
                fn.obj.emplace_back("parameters", std::move(params));
            }
            PyJson tool;
            tool.kind = PyJson::Kind::Object;
            PyJson type;
            type.kind = PyJson::Kind::Str;
            type.text = "function";
            tool.obj.emplace_back("type", std::move(type));
            tool.obj.emplace_back("function", std::move(fn));
            std::string json;
            py_dumps(tool, &json);
            dt(segs, std::move(json));
            sp(segs, "\n");
        }
        sp(segs, "</tools>\n\nIf you choose to call a function, use exactly this format:\n");
        sp(segs, std::string(qwen4_tok::kLitToolCallBeg) + "\n");
        dt(segs,
           "<function={function-name}>\n"
           "<parameter={parameter-name}>\n"
           "{parameter-value}\n"
           "</parameter>\n"
           "</function>\n");
        sp(segs, std::string(qwen4_tok::kLitToolCallEnd));
        return Status::Ok();
    }

    static Status render_assistant(const ChatMessage& m, std::vector<Segment>* segs) {
        sp(segs, std::string(qwen4_tok::kLitImStart) + "assistant\n");
        sp(segs, std::string(qwen4_tok::kLitThinkBegin));
        dt(segs, std::string(py_strip(m.reasoning_content)));
        sp(segs, std::string(qwen4_tok::kLitThinkEnd));
        dt(segs, std::string(py_strip(m.content)));
        for (const ToolCallSpec& tc : m.tool_calls) {
            std::vector<std::pair<std::string, PyJson>> pairs;
            if (Status st = normalize_arguments(tc.arguments_json, &pairs); !st.ok()) return st;
            // One data segment between the <tool_call> / </tool_call> control tokens (continuous BPE of the body).
            std::string body = "<function=" + tc.name + ">\n";
            for (const auto& [k, v] : pairs) {
                body += "<parameter=";
                body += k;
                body += ">\n";
                body += as_text(v);
                body += "\n</parameter>\n";
            }
            body += "</function>\n";
            sp(segs, std::string(qwen4_tok::kLitToolCallBeg) + "\n");
            dt(segs, std::move(body));
            sp(segs, std::string(qwen4_tok::kLitToolCallEnd));
        }
        sp(segs, std::string(qwen4_tok::kLitImEnd));
        sp(segs, "\n");
        return Status::Ok();
    }

    Status build_segments(const std::vector<ChatMessage>& messages,
                          const ChatRenderOptions& opts,
                          std::vector<Segment>* segs,
                          bool* starts_in_reasoning) const {
        std::string effort;
        if (Status st = resolve_effort(opts, &effort); !st.ok()) return st;
        std::vector<ChatMessage> msgs;
        if (Status st = normalize_messages(messages, &msgs); !st.ok()) return st;

        ChatMessage effort_msg;
        effort_msg.role = "system";
        effort_msg.content = "Reasoning effort is set to " + effort + ".";
        msgs.insert(msgs.begin(), std::move(effort_msg));
        // Tools always attach to msgs[0] (the effort turn just inserted is a system message).
        const bool has_tools = !opts.tools.empty();

        const std::string im_start(qwen4_tok::kLitImStart);
        const std::string im_end(qwen4_tok::kLitImEnd);
        segs->clear();
        for (size_t i = 0; i < msgs.size(); ++i) {
            const ChatMessage& m = msgs[i];
            if (m.role == "system") {
                sp(segs, im_start + "system\n");
                dt(segs, m.content);
                if (has_tools && i == 0) {
                    if (!m.content.empty()) sp(segs, "\n\n");
                    if (Status st = render_tools_block(opts.tools, segs); !st.ok()) return st;
                }
                sp(segs, im_end + "\n");
            } else if (m.role == "user") {
                sp(segs, im_start + "user\n");
                dt(segs, m.content);
                sp(segs, im_end + "\n");
            } else if (m.role == "assistant") {
                if (Status st = render_assistant(m, segs); !st.ok()) return st;
            } else {  // tool
                sp(segs, im_start + "tool\n");
                dt(segs, m.content);
                sp(segs, "\n" + im_end + "\n");
            }
        }
        *starts_in_reasoning = false;
        if (opts.add_generation_prompt) {
            sp(segs, im_start + "assistant\n");
            sp(segs, std::string(qwen4_tok::kLitThinkBegin));
            if (effort == "off") {
                sp(segs, std::string(qwen4_tok::kLitThinkEnd));
            } else {
                *starts_in_reasoning = true;
            }
        }
        return Status::Ok();
    }

    const Tokenizer& tokenizer_;
    bool             preserve_thinking_ = true;
};

} // namespace

Status create_qwen4_chat_template(const Tokenizer& tokenizer,
                                  std::unique_ptr<ChatTemplateRenderer>* out,
                                  bool preserve_thinking) {
    if (!out) return Status::Err(ErrorCode::InvalidArgument, "create_qwen4_chat_template out pointer is null");
    qwen4_tok::ControlIds ids;
    if (Status st = qwen4_tok::resolve_control_ids(tokenizer, &ids, /*require_all=*/true); !st.ok()) return st;
    *out = std::make_unique<Qwen4ChatTemplate>(tokenizer, preserve_thinking);
    return Status::Ok();
}

} // namespace stator
