// src/tokenizer/parsers/qwen4_parser.cpp — Streaming Qwen4 `<think>` / `<tool_call>` parser (roadmap §7.4,
// contract §9.5; reference `encoding_qwen4.py` `parse_assistant_response_ids`).
//
// Boundaries are decided BY TOKEN ID (resolved once by literal from the bound tokenizer), never by re-encoded text:
//   - Initial state = REASONING when `starts_in_reasoning` (the generation prompt prefilled `<think>`), else
//     CONTENT. A `<think>` id before any content token also opens REASONING (reference: `ids[0] == <think>`).
//   - `</think>` closes REASONING -> CONTENT.
//   - `<tool_call>` (in CONTENT) opens a tool call; its body is held back until `</tool_call>`, then must match
//       `<tool_call>\r?\n<function=(?P<name>.*?)>\r?\n(?P<body>.*?)</function>\r?\n</tool_call>`   (fullmatch)
//     with parameters `(?:^|\r?\n)<parameter=(?P<key>.*?)>\r?\n(?P<value>.*?)\r?\n</parameter>` (finditer).
//     Values stay raw strings (roadmap §7.4: schema-typed conversion is the caller's job); arguments_json is a
//     compact JSON object in emission order (Python dict semantics for duplicate keys). Multiple calls may follow;
//     text between / after tool calls is dropped (the reference only keeps the prefix before the first call).
//   - `<|im_end|>` / `<|endoftext|>` (stop ids) end the turn; everything after is ignored (reference truncates).
//   - Every other special id is swallowed. Malformed or unterminated tool-call markup is surfaced as Content
//     (sanitized raw text) instead of being lost — the reference raises in those cases.
// Incomplete multi-byte UTF-8 is buffered across tokens; empty Reasoning / Content deltas are never emitted (a
// reasoning token whose bytes are still buffered yields a DeltaChannel::None delta that only carries
// `is_reasoning_token`, as in the Inkling parser).

#include "../qwen4_specials.hpp"
#include "../tokenizer_internal.hpp"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace stator {
namespace {

// `\r?\n` at `p`: returns its length (0 = no match).
inline size_t match_crlf(std::string_view s, size_t p) noexcept {
    if (p < s.size() && s[p] == '\n') return 1;
    if (p + 1 < s.size() && s[p] == '\r' && s[p + 1] == '\n') return 2;
    return 0;
}

// Parse the text strictly between the `<tool_call>` and `</tool_call>` ids.
bool parse_tool_call_body(std::string_view body,
                          std::string* name,
                          std::vector<std::pair<std::string, std::string>>* params) {
    constexpr std::string_view kFn = "<function=";
    constexpr std::string_view kFnEnd = "</function>";
    size_t p = match_crlf(body, 0);
    if (p == 0 || body.substr(p, kFn.size()) != kFn) return false;
    p += kFn.size();
    // `(?P<body>.*?)</function>\r?\n` anchored at the end (fullmatch): the suffix is fixed by the text's tail.
    size_t suffix = 0;
    if (body.size() >= kFnEnd.size() + 2 && body.substr(body.size() - kFnEnd.size() - 2) == "</function>\r\n") {
        suffix = kFnEnd.size() + 2;
    } else if (body.size() >= kFnEnd.size() + 1 && body.substr(body.size() - kFnEnd.size() - 1) == "</function>\n") {
        suffix = kFnEnd.size() + 1;
    } else {
        return false;
    }
    const size_t body_end = body.size() - suffix;
    // `(?P<name>.*?)>\r?\n`: the shortest name whose remainder can still hold the suffix.
    size_t inner_begin = std::string_view::npos;
    for (size_t i = p; i < body.size(); ++i) {
        if (body[i] != '>') continue;
        const size_t nl = match_crlf(body, i + 1);
        if (nl == 0) continue;
        if (i + 1 + nl > body_end) break;
        *name = std::string(body.substr(p, i - p));
        inner_begin = i + 1 + nl;
        break;
    }
    if (inner_begin == std::string_view::npos) return false;
    const std::string_view inner = body.substr(inner_begin, body_end - inner_begin);

    // finditer over `(?:^|\r?\n)<parameter=(?P<key>.*?)>\r?\n(?P<value>.*?)\r?\n</parameter>`.
    constexpr std::string_view kParam = "<parameter=";
    constexpr std::string_view kParamEnd = "</parameter>";
    params->clear();
    std::unordered_map<std::string, size_t> index;
    size_t pos = 0;
    while (pos <= inner.size()) {
        size_t q = std::string_view::npos;
        if (pos == 0 && inner.substr(0, kParam.size()) == kParam) {
            q = 0;
        } else if (const size_t nl = match_crlf(inner, pos); nl > 0 && inner.substr(pos + nl, kParam.size()) == kParam) {
            q = pos + nl;
        }
        bool matched = false;
        if (q != std::string_view::npos) {
            const size_t key_begin = q + kParam.size();
            // Shortest key ending in `>\r?\n`; a longer key can only start the value later, so it cannot help.
            for (size_t i = key_begin; i < inner.size() && !matched; ++i) {
                if (inner[i] != '>') continue;
                const size_t nl = match_crlf(inner, i + 1);
                if (nl == 0) continue;
                const size_t value_begin = i + 1 + nl;
                // Earliest `\r?\n</parameter>` at or after value_begin.
                for (size_t v = value_begin; v < inner.size(); ++v) {
                    const size_t vnl = match_crlf(inner, v);
                    if (vnl == 0 || inner.substr(v + vnl, kParamEnd.size()) != kParamEnd) continue;
                    std::string key(inner.substr(key_begin, i - key_begin));
                    std::string value(inner.substr(value_begin, v - value_begin));
                    if (auto it = index.find(key); it != index.end()) {
                        (*params)[it->second].second = std::move(value);  // Python dict: last value, first position
                    } else {
                        index.emplace(key, params->size());
                        params->emplace_back(std::move(key), std::move(value));
                    }
                    pos = v + vnl + kParamEnd.size();
                    matched = true;
                    break;
                }
                break;  // no closing tag after the shortest key => no match at q
            }
        }
        if (!matched) ++pos;
    }
    return true;
}

class Qwen4ReasoningStreamParser final : public ReasoningStreamParser {
public:
    Qwen4ReasoningStreamParser(const Tokenizer& tokenizer, bool starts_in_reasoning)
        : tokenizer_(tokenizer),
          fast_view_(dynamic_cast<const detail::VocabFastView*>(&tokenizer)),
          initial_state_(starts_in_reasoning ? State::Reasoning : State::Content),
          state_(initial_state_) {
        (void)qwen4_tok::resolve_control_ids(tokenizer, &ids_, /*require_all=*/false);
        const SpecialTokenIds& sp = tokenizer.special_ids();
        stop_ids_ = sp.stop_ids;
        for (int32_t id : {ids_.im_end, ids_.endoftext, sp.eos}) {
            if (id >= 0 && std::find(stop_ids_.begin(), stop_ids_.end(), id) == stop_ids_.end()) stop_ids_.push_back(id);
        }
        // Prefer the backend's resolved ids (`special_ids()`), falling back to the literal lookup.
        if (sp.think_begin >= 0) ids_.think_begin = sp.think_begin;
        if (sp.think_end >= 0) ids_.think_end = sp.think_end;
        if (sp.tool_call_begin >= 0) ids_.tool_call_begin = sp.tool_call_begin;
        if (sp.tool_call_end >= 0) ids_.tool_call_end = sp.tool_call_end;
    }

    void reset() override {
        state_ = initial_state_;
        utf8_buf_.clear();
        tool_body_.clear();
        content_seen_ = false;
        tool_call_seq_ = 0;
    }

    void feed(int32_t token_id, std::vector<ParsedStreamDelta>* out_deltas) override {
        if (!out_deltas || state_ == State::Done) return;
        if (is_special(token_id)) {
            handle_control(token_id, out_deltas);
            return;
        }
        std::string owned;
        std::string_view piece;
        if (fast_view_) {
            piece = fast_view_->raw_token_bytes(token_id);
        } else {
            owned = tokenizer_.token_piece(token_id);
            piece = owned;
        }
        switch (state_) {
            case State::Reasoning: {
                utf8_buf_.append(piece);
                ParsedStreamDelta d;
                d.is_reasoning_token = true;
                d.text = detail::drain_utf8_buffer(&utf8_buf_, /*final_flush=*/false);
                d.channel = d.text.empty() ? DeltaChannel::None : DeltaChannel::Reasoning;
                out_deltas->push_back(std::move(d));
                return;
            }
            case State::Content:
                content_seen_ = true;
                utf8_buf_.append(piece);
                emit(DeltaChannel::Content, detail::drain_utf8_buffer(&utf8_buf_, /*final_flush=*/false), out_deltas);
                return;
            case State::ToolCall:
                tool_body_.append(piece);
                return;
            case State::AfterToolCalls:
            case State::Done:
                return;  // reference keeps only the content prefix before the first tool call
        }
    }

    void flush(std::vector<ParsedStreamDelta>* out_deltas) override {
        if (!out_deltas) return;
        close_block(out_deltas);
        state_ = State::Done;
    }

private:
    enum class State : uint8_t { Reasoning, Content, ToolCall, AfterToolCalls, Done };

    static bool is(int32_t token_id, int32_t control_id) noexcept { return control_id >= 0 && token_id == control_id; }

    bool is_special(int32_t token_id) const {
        if (token_id < 0 || static_cast<uint32_t>(token_id) >= tokenizer_.vocab_size_real()) return true;
        if (std::find(stop_ids_.begin(), stop_ids_.end(), token_id) != stop_ids_.end()) return true;
        if (fast_view_) return fast_view_->is_special_token(token_id);
        const std::string piece = tokenizer_.token_piece(token_id);
        if (piece.empty()) return false;
        const std::optional<int32_t> sid = tokenizer_.special_token_id(piece);
        return sid.has_value() && *sid == token_id;
    }

    static void emit(DeltaChannel ch, std::string text, std::vector<ParsedStreamDelta>* out_deltas) {
        if (text.empty()) return;
        ParsedStreamDelta d;
        d.channel = ch;
        d.text = std::move(text);
        out_deltas->push_back(std::move(d));
    }

    // Flush the active block (final UTF-8 flush; an unterminated tool call surfaces as Content).
    void close_block(std::vector<ParsedStreamDelta>* out_deltas) {
        if (state_ == State::Reasoning) {
            emit(DeltaChannel::Reasoning, detail::drain_utf8_buffer(&utf8_buf_, /*final_flush=*/true), out_deltas);
        } else if (state_ == State::Content) {
            emit(DeltaChannel::Content, detail::drain_utf8_buffer(&utf8_buf_, /*final_flush=*/true), out_deltas);
        } else if (state_ == State::ToolCall) {
            emit(DeltaChannel::Content,
                 detail::sanitize_utf8(std::string(qwen4_tok::kLitToolCallBeg) + tool_body_), out_deltas);
        }
        utf8_buf_.clear();
        tool_body_.clear();
    }

    void finish_tool_call(std::vector<ParsedStreamDelta>* out_deltas) {
        std::string name;
        std::vector<std::pair<std::string, std::string>> params;
        if (!parse_tool_call_body(tool_body_, &name, &params)) {
            emit(DeltaChannel::Content,
                 detail::sanitize_utf8(std::string(qwen4_tok::kLitToolCallBeg) + tool_body_ +
                                       std::string(qwen4_tok::kLitToolCallEnd)),
                 out_deltas);
            tool_body_.clear();
            return;
        }
        std::string args = "{";
        for (size_t i = 0; i < params.size(); ++i) {
            if (i) args.push_back(',');
            detail::append_json_string(params[i].first, &args);
            args.push_back(':');
            detail::append_json_string(params[i].second, &args);
        }
        args.push_back('}');
        ParsedStreamDelta d;
        d.channel = DeltaChannel::ToolCall;
        d.tool_call.id = "call_" + std::to_string(tool_call_seq_++);
        d.tool_call.name = detail::sanitize_utf8(name);
        d.tool_call.arguments_json = std::move(args);
        out_deltas->push_back(std::move(d));
        tool_body_.clear();
    }

    void handle_control(int32_t token_id, std::vector<ParsedStreamDelta>* out_deltas) {
        if (std::find(stop_ids_.begin(), stop_ids_.end(), token_id) != stop_ids_.end()) {
            close_block(out_deltas);
            state_ = State::Done;
            return;
        }
        if (is(token_id, ids_.think_begin)) {
            if (state_ == State::Content && !content_seen_) state_ = State::Reasoning;
            return;  // otherwise swallowed
        }
        if (is(token_id, ids_.think_end)) {
            if (state_ == State::Reasoning) {
                close_block(out_deltas);
                state_ = State::Content;
                content_seen_ = true;  // a later <think> id is not a block opener (reference: only ids[0])
            }
            return;
        }
        if (is(token_id, ids_.tool_call_begin)) {
            if (state_ == State::Content || state_ == State::AfterToolCalls) {
                close_block(out_deltas);
                tool_body_.clear();
                state_ = State::ToolCall;
            }
            return;
        }
        if (is(token_id, ids_.tool_call_end)) {
            if (state_ == State::ToolCall) {
                finish_tool_call(out_deltas);
                state_ = State::AfterToolCalls;
            }
            return;
        }
        // Any other special / reserved id: silently swallowed.
    }

    const Tokenizer&             tokenizer_;
    const detail::VocabFastView* fast_view_ = nullptr;
    qwen4_tok::ControlIds        ids_;
    std::vector<int32_t>         stop_ids_;
    State                        initial_state_ = State::Content;
    State                        state_ = State::Content;
    std::string                  utf8_buf_;
    std::string                  tool_body_;
    bool                         content_seen_ = false;
    uint32_t                     tool_call_seq_ = 0;
};

} // namespace

std::unique_ptr<ReasoningStreamParser> create_qwen4_reasoning_parser(const Tokenizer& tokenizer,
                                                                     bool starts_in_reasoning) {
    return std::make_unique<Qwen4ReasoningStreamParser>(tokenizer, starts_in_reasoning);
}

} // namespace stator
