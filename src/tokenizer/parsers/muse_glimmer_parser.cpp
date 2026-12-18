// src/tokenizer/parsers/muse_glimmer_parser.cpp — Streaming Muse-Glimmer-1.5 `glimmer_1_5` message / reasoning /
// tool-call parser (contract §4).
//
// The completion (decoded text of the sampled ids; control tokens contribute their literal) is a sequence of messages
//
//   [<|start|>]assistant to=ROUTE<|message|>BODY<END>        END = <|eom|> (more messages follow) | <|eot|> / <|end_of_text|> (turn over)
//
//   to=self                -> DeltaChannel::Reasoning
//   to=user | to=commentary (or no `to=`) -> DeltaChannel::Content
//   to=<tool_name>         -> BODY = [text]<atem:function_calls>(<atem:invoke name="N">(<atem:parameter name="k"
//                             string="true|false">v</atem:parameter>)*</atem:invoke>)+</atem:function_calls>
//                             every complete invoke is one DeltaChannel::ToolCall (id `call_<n>`, order preserved)
//
// The generation prompt ends at `<|start|>assistant`, so the stream normally begins with ` to=self<|message|>` (the leading
// `<|start|>` / `assistant` are accepted and swallowed too). The parser is TEXT-driven: `feed(id)` feeds the token's bytes
// (specials contribute their literal) and `feed_bytes` feeds raw bytes, so ANY chunking — down to single bytes inside a
// UTF-8 sequence or inside a control literal — yields identical output. Nothing that could still become (a prefix of) a
// control literal is emitted; header text (`assistant to=self`, `<|message|>`) is never emitted; an incomplete UTF-8 tail
// is held back until completed (U+FFFD at the end of a body / flush).
//
//   - `starts_in_reasoning = true`: the stream starts INSIDE a `to=self` body (no header expected).
//   - A stream that starts with something that cannot be a header (neither `<|start|>`, `assistant`, ` to=` nor a control
//     literal) is treated as a bare CONTENT body, so templates / models that pre-fill a route still stream cleanly.
//   - Control literals inside a body: `<|eom|>` ends the message (back to header mode), `<|eot|>` / `<|end_of_text|>` end
//     the turn, `<|start|>` ends the message and opens a new header, `<|message|>`, `<|begin_of_text|>`,
//     `<|finetune_right_pad|>` / `<|pad|>` are swallowed. At TOKEN level any other special / reserved id is dropped.
//   - Tool bodies: malformed / truncated markup is never lost or fatal — the raw text of the broken block is surfaced as
//     CONTENT. `string="true"` values become JSON strings; `string="false"` / absent values must be valid JSON
//     (re-emitted compactly), otherwise they fall back to a JSON string, so `arguments_json` is always a valid JSON object.
//     Duplicate parameter names keep the first position with the last value.
//   - `flush` drops a header that never completed (truncated stream) rather than leaking it as text.
//
// `feed(token_id)` flags tokens that were fed while in, or that opened, a reasoning body (`is_reasoning_token`; channel
// None when no text became emittable). The inner `<atem:*>` tags are PROVISIONAL (see the template file header).

#include "../muse_glimmer_specials.hpp"
#include "../tokenizer_internal.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace stator {
namespace {

namespace mg = muse_glimmer_tok;

inline bool starts_with(std::string_view s, std::string_view p) noexcept { return s.substr(0, p.size()) == p; }

// Length of the longest suffix of `s` that is a PROPER prefix of `marker`.
size_t overlap(std::string_view s, std::string_view marker) noexcept {
    size_t k = std::min(s.size(), marker.size() - 1);
    for (; k > 0; --k) {
        if (s.substr(s.size() - k) == marker.substr(0, k)) return k;
    }
    return 0;
}

enum class Act : uint8_t { Swallow, End, Stop, Start };

struct MarkerDef {
    std::string_view lit;
    Act              act;
};

constexpr MarkerDef kMarkers[] = {
    {mg::kLitEom, Act::End},          {mg::kLitEot, Act::Stop},     {mg::kLitEos, Act::Stop},
    {mg::kLitStart, Act::Start},      {mg::kLitMessage, Act::Swallow}, {mg::kLitPad, Act::Swallow},
    {mg::kLitPadAlt, Act::Swallow},   {mg::kLitBos, Act::Swallow},
};

// Earliest control literal in `s`; returns npos (and leaves *def untouched) if none.
size_t find_marker(std::string_view s, const MarkerDef** def) noexcept {
    size_t best = std::string_view::npos;
    for (const MarkerDef& m : kMarkers) {
        const size_t p = s.find(m.lit);
        if (p != std::string_view::npos && p < best) {
            best = p;
            *def = &m;
        }
    }
    return best;
}

size_t marker_overlap(std::string_view s) noexcept {
    size_t hold = 0;
    for (const MarkerDef& m : kMarkers) hold = std::max(hold, overlap(s, m.lit));
    return hold;
}

bool is_proper_prefix_of_marker(std::string_view s) noexcept {
    for (const MarkerDef& m : kMarkers) {
        if (s.size() < m.lit.size() && starts_with(m.lit, s)) return true;
    }
    return false;
}

bool attr_value(std::string_view tag, std::string_view key, std::string* out) {
    const std::string needle = " " + std::string(key) + "=\"";
    const size_t p = tag.find(needle);
    if (p == std::string_view::npos) return false;
    const size_t b = p + needle.size();
    const size_t e = tag.find('"', b);
    if (e == std::string_view::npos) return false;
    *out = std::string(tag.substr(b, e - b));
    return true;
}

// Parse one `<atem:invoke name="…">…</atem:invoke>` (inclusive) into name + arguments JSON.
bool parse_invoke(std::string_view seg, std::string* name, std::string* args_json) {
    const size_t end_body = seg.size() - mg::kInvokeClose.size();
    const size_t gt = seg.find('>', mg::kInvokeOpen.size());
    if (gt == std::string_view::npos || gt >= end_body) return false;
    name->clear();
    (void)attr_value(seg.substr(mg::kInvokeOpen.size(), gt - mg::kInvokeOpen.size()), "name", name);

    struct P {
        std::string key;
        std::string json;
    };
    std::vector<P> params;
    size_t p = gt + 1;
    while (true) {
        while (p < end_body && (seg[p] == ' ' || seg[p] == '\t' || seg[p] == '\n' || seg[p] == '\r')) ++p;
        if (p >= end_body) break;
        if (!starts_with(seg.substr(p), mg::kParamOpen)) return false;
        const size_t pgt = seg.find('>', p + mg::kParamOpen.size());
        if (pgt == std::string_view::npos || pgt >= end_body) return false;
        const std::string_view tag = seg.substr(p + mg::kParamOpen.size(), pgt - p - mg::kParamOpen.size());
        std::string key, str_attr;
        if (!attr_value(tag, "name", &key)) return false;
        const bool is_str = attr_value(tag, "string", &str_attr) && str_attr == "true";
        const size_t vstart = pgt + 1;
        const size_t vend = seg.find(mg::kParamClose, vstart);
        if (vend == std::string_view::npos || vend + mg::kParamClose.size() > end_body) return false;
        const std::string_view value = seg.substr(vstart, vend - vstart);
        p = vend + mg::kParamClose.size();

        std::string json;
        bool done = false;
        if (!is_str) {
            std::string canon;
            if (detail::canonicalize_json(value, /*sort_keys_recursive=*/false, &canon).ok()) {
                json = std::move(canon);
                done = true;
            }
        }
        if (!done) detail::append_json_string(value, &json);
        bool replaced = false;
        for (P& q : params) {
            if (q.key == key) {
                q.json = json;
                replaced = true;
                break;
            }
        }
        if (!replaced) params.push_back({std::move(key), std::move(json)});
    }
    std::string out = "{";
    for (size_t i = 0; i < params.size(); ++i) {
        if (i) out.push_back(',');
        detail::append_json_string(params[i].key, &out);
        out.push_back(':');
        out += params[i].json;
    }
    out.push_back('}');
    *args_json = std::move(out);
    return true;
}

class MuseGlimmerParser final : public ReasoningStreamParser, public detail::ByteFeedable {
public:
    MuseGlimmerParser(const Tokenizer& tokenizer, bool starts_in_reasoning)
        : tokenizer_(tokenizer),
          fast_view_(dynamic_cast<const detail::VocabFastView*>(&tokenizer)),
          initial_state_(starts_in_reasoning ? State::Reasoning : State::Header),
          state_(initial_state_) {}

    void reset() override {
        state_ = initial_state_;
        in_.clear();
        tool_.clear();
        tool_name_.clear();
        call_seq_ = 0;
    }

    void feed(int32_t token_id, std::vector<ParsedStreamDelta>* out_deltas) override {
        if (!out_deltas || state_ == State::Done) return;
        std::vector<ParsedStreamDelta> local;
        const bool was_reasoning = state_ == State::Reasoning;
        if (token_id >= 0 && static_cast<uint32_t>(token_id) < tokenizer_.vocab_size_real()) {
            std::string tmp;
            std::string_view bytes;
            if (fast_view_) {
                bytes = fast_view_->raw_token_bytes(token_id);
            } else {
                tmp = tokenizer_.token_piece(token_id);
                bytes = tmp;
            }
            if (!is_dropped_special(token_id, bytes)) feed_text(bytes, &local);
        }
        if (was_reasoning || state_ == State::Reasoning) {
            if (local.empty() || local.front().channel != DeltaChannel::Reasoning) {
                ParsedStreamDelta d;
                d.is_reasoning_token = true;
                local.insert(local.begin(), std::move(d));
            } else {
                local.front().is_reasoning_token = true;
            }
        }
        for (ParsedStreamDelta& d : local) out_deltas->push_back(std::move(d));
    }

    void feed_bytes(std::string_view bytes, std::vector<ParsedStreamDelta>* out_deltas) override {
        if (!out_deltas || state_ == State::Done) return;
        feed_text(bytes, out_deltas);
    }

    void flush(std::vector<ParsedStreamDelta>* out_deltas) override {
        if (!out_deltas) return;
        finalize(out_deltas);
    }

private:
    enum class State : uint8_t { Header, Reasoning, Content, Tool, Done };

    // A special / reserved id whose literal is not part of the grammar is dropped at token level.
    bool is_dropped_special(int32_t id, std::string_view bytes) const {
        bool special = false;
        if (fast_view_) {
            special = fast_view_->is_special_token(id);
        } else if (!bytes.empty()) {
            const std::optional<int32_t> sid = tokenizer_.special_token_id(bytes);
            special = sid.has_value() && *sid == id;
        }
        if (!special) return false;
        for (const MarkerDef& m : kMarkers) {
            if (bytes == m.lit) return false;
        }
        return true;
    }

    static void emit(DeltaChannel ch, std::string text, std::vector<ParsedStreamDelta>* out) {
        if (text.empty()) return;
        ParsedStreamDelta d;
        d.channel = ch;
        d.text = std::move(text);
        d.is_reasoning_token = ch == DeltaChannel::Reasoning;
        out->push_back(std::move(d));
    }

    // Emit buf[0, limit) minus an incomplete UTF-8 tail, which stays buffered.
    static void emit_prefix(std::string* buf, size_t limit, DeltaChannel ch, std::vector<ParsedStreamDelta>* out) {
        if (limit == 0) return;
        std::string head = buf->substr(0, limit);
        std::string text = detail::drain_utf8_buffer(&head, /*final_flush=*/false);
        buf->erase(0, limit - head.size());
        emit(ch, std::move(text), out);
    }
    // Emit buf[0, limit) completely (invalid / truncated UTF-8 becomes U+FFFD) and drop it from the buffer.
    static void emit_final(std::string* buf, size_t limit, DeltaChannel ch, std::vector<ParsedStreamDelta>* out) {
        if (limit == 0) return;
        std::string head = buf->substr(0, limit);
        buf->erase(0, limit);
        emit(ch, detail::drain_utf8_buffer(&head, /*final_flush=*/true), out);
    }

    void feed_text(std::string_view bytes, std::vector<ParsedStreamDelta>* out) {
        in_.append(bytes);
        drive(out);
    }

    void drive(std::vector<ParsedStreamDelta>* out) {
        while (state_ != State::Done) {
            const bool progress = state_ == State::Header ? step_header() : step_body(out);
            if (!progress) return;
        }
    }

    void end_turn() {
        in_.clear();
        tool_.clear();
        state_ = State::Done;
    }

    // ---- header mode -------------------------------------------------------------------------------------------
    bool step_header() {
        constexpr std::string_view kAssistant = "assistant";
        constexpr std::string_view kTo = " to=";
        while (true) {
            if (in_.empty()) return false;
            const MarkerDef* hit = nullptr;
            for (const MarkerDef& m : kMarkers) {
                if (starts_with(in_, m.lit)) {
                    hit = &m;
                    break;
                }
            }
            if (!hit) break;
            if (hit->act == Act::Stop) {
                end_turn();
                return true;
            }
            in_.erase(0, hit->lit.size());  // swallow / stray end / `<|start|>`
        }
        if (is_proper_prefix_of_marker(in_)) return false;
        if (!(starts_with(in_, kAssistant) || starts_with(in_, kTo))) {
            if ((in_.size() < kAssistant.size() && starts_with(kAssistant, in_)) ||
                (in_.size() < kTo.size() && starts_with(kTo, in_))) {
                return false;  // may still become a header
            }
            state_ = State::Content;  // not a header: bare content body
            return true;
        }
        const size_t m = in_.find(mg::kLitMessage);
        size_t t = std::string::npos;
        for (const MarkerDef& d : kMarkers) {
            if (d.act == Act::Swallow) continue;
            t = std::min(t, in_.find(d.lit));
        }
        if (t != std::string::npos && (m == std::string::npos || t < m)) {
            in_.erase(0, t);  // broken header: drop it, handle the control literal that ended it
            return true;
        }
        if (m == std::string::npos) {
            if (in_.size() > kMaxHeaderBytes) {
                state_ = State::Content;  // runaway "header": surface as content rather than buffer forever
                return true;
            }
            return false;
        }
        std::string_view rest = std::string_view(in_).substr(0, m);
        if (starts_with(rest, kAssistant)) rest.remove_prefix(kAssistant.size());
        std::string name;
        if (starts_with(rest, kTo)) {
            rest.remove_prefix(kTo.size());
            const size_t e = rest.find_first_of(" \t\r\n");
            name = std::string(rest.substr(0, e));
        }
        in_.erase(0, m + mg::kLitMessage.size());
        if (name == mg::kRouteSelf) {
            state_ = State::Reasoning;
        } else if (name.empty() || name == mg::kRouteUser || name == mg::kRouteCommentary) {
            state_ = State::Content;
        } else {
            state_ = State::Tool;
            tool_name_ = detail::sanitize_utf8(name);
            tool_.clear();
        }
        return true;
    }

    // ---- body modes --------------------------------------------------------------------------------------------
    DeltaChannel body_channel() const noexcept {
        return state_ == State::Reasoning ? DeltaChannel::Reasoning : DeltaChannel::Content;
    }

    bool step_body(std::vector<ParsedStreamDelta>* out) {
        const MarkerDef* def = nullptr;
        const size_t pos = find_marker(in_, &def);
        const bool tool = state_ == State::Tool;
        if (pos == std::string::npos) {
            const size_t limit = in_.size() - marker_overlap(in_);
            if (tool) {
                tool_.append(in_, 0, limit);
                in_.erase(0, limit);
                drive_tool(/*final=*/false, out);
            } else {
                emit_prefix(&in_, limit, body_channel(), out);
            }
            return false;
        }
        if (tool) {
            tool_.append(in_, 0, pos);
            in_.erase(0, pos);
            drive_tool(/*final=*/false, out);
            if (def->act != Act::Swallow) drive_tool(/*final=*/true, out);
        } else {
            emit_final(&in_, pos, body_channel(), out);
        }
        switch (def->act) {
            case Act::Swallow:
                in_.erase(0, def->lit.size());
                return true;
            case Act::End:
                in_.erase(0, def->lit.size());
                state_ = State::Header;
                return true;
            case Act::Stop:
                end_turn();
                return true;
            case Act::Start:
                state_ = State::Header;  // `<|start|>` stays in the buffer; the header step strips it
                return true;
        }
        return true;
    }

    // ---- tool body (`<atem:function_calls>` blocks), driven from `tool_` ------------------------------------------
    void drive_tool(bool final_flush, std::vector<ParsedStreamDelta>* out) {
        constexpr std::string_view kStructural[] = {mg::kCallsOpen, mg::kCallsClose, mg::kInvokeOpen};
        auto is_ws = [](char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; };
        auto is_structural = [&](std::string_view s) {
            for (std::string_view mk : kStructural) {
                if (starts_with(s, mk)) return true;
            }
            return false;
        };
        auto is_partial = [&](std::string_view s) {
            for (std::string_view mk : kStructural) {
                if (s.size() < mk.size() && starts_with(mk, s)) return true;
            }
            return false;
        };
        while (true) {
            if (tool_.empty()) return;
            // Whitespace is dropped only when it separates structural tags (before / between / after the block);
            // whitespace inside prose is text. Decided with lookahead so the result is chunk-invariant.
            const size_t k = tool_.find_first_not_of(" \t\r\n");
            if (k == std::string::npos) {
                if (final_flush) tool_.clear();
                return;
            }
            if (k > 0) {
                const std::string_view rest = std::string_view(tool_).substr(k);
                if (is_structural(rest)) {
                    tool_.erase(0, k);
                    continue;
                }
                if (!final_flush && is_partial(rest)) return;
            }
            if (starts_with(tool_, mg::kCallsOpen)) {
                tool_.erase(0, mg::kCallsOpen.size());
                continue;
            }
            if (starts_with(tool_, mg::kCallsClose)) {
                tool_.erase(0, mg::kCallsClose.size());
                continue;
            }
            if (starts_with(tool_, mg::kInvokeOpen)) {
                const size_t close = tool_.find(mg::kInvokeClose, mg::kInvokeOpen.size());
                if (close == std::string::npos) {
                    if (final_flush) emit_final(&tool_, tool_.size(), DeltaChannel::Content, out);
                    return;
                }
                const size_t seg_len = close + mg::kInvokeClose.size();
                std::string name, args;
                if (parse_invoke(std::string_view(tool_).substr(0, seg_len), &name, &args)) {
                    tool_.erase(0, seg_len);
                    ParsedStreamDelta d;
                    d.channel = DeltaChannel::ToolCall;
                    d.tool_call.id = "call_" + std::to_string(call_seq_++);
                    d.tool_call.name = name.empty() ? tool_name_ : detail::sanitize_utf8(name);
                    d.tool_call.arguments_json = std::move(args);
                    out->push_back(std::move(d));
                } else {
                    emit_final(&tool_, seg_len, DeltaChannel::Content, out);  // malformed: surface raw
                }
                continue;
            }
            if (!final_flush && is_partial(tool_)) return;
            // Prose: runs up to the next structural tag. Trailing whitespace before a tag is dropped; while streaming,
            // trailing whitespace (and a possible tag prefix) is held back until the next byte decides.
            size_t nxt = std::string::npos;
            for (std::string_view mk : kStructural) {
                const size_t p = tool_.find(mk, 1);
                if (p != std::string::npos) nxt = std::min(nxt, p);
            }
            if (nxt != std::string::npos) {
                size_t len = nxt;
                while (len > 0 && is_ws(tool_[len - 1])) --len;
                if (len == 0) {  // unreachable (whitespace + tag is handled above); guarantees progress
                    tool_.erase(0, nxt);
                } else {
                    emit_final(&tool_, len, DeltaChannel::Content, out);
                }
                continue;
            }
            if (final_flush) {
                emit_final(&tool_, tool_.size(), DeltaChannel::Content, out);
                return;
            }
            size_t hold = 0;
            for (std::string_view mk : kStructural) hold = std::max(hold, overlap(tool_, mk));
            size_t limit = tool_.size() - hold;
            while (limit > 0 && is_ws(tool_[limit - 1])) --limit;
            emit_prefix(&tool_, limit, DeltaChannel::Content, out);
            return;
        }
    }

    // End of stream (flush): surface whatever is still buffered inside a body; an unfinished header is dropped.
    void finalize(std::vector<ParsedStreamDelta>* out) {
        switch (state_) {
            case State::Reasoning:
                emit_final(&in_, in_.size(), DeltaChannel::Reasoning, out);
                break;
            case State::Content:
                emit_final(&in_, in_.size(), DeltaChannel::Content, out);
                break;
            case State::Tool:
                tool_.append(in_);
                in_.clear();
                drive_tool(/*final=*/true, out);
                break;
            case State::Header:
            case State::Done:
                break;
        }
        end_turn();
    }

    static constexpr size_t kMaxHeaderBytes = 256;

    const Tokenizer&             tokenizer_;
    const detail::VocabFastView* fast_view_ = nullptr;
    State                        initial_state_ = State::Header;
    State                        state_ = State::Header;
    std::string                  in_;
    std::string                  tool_;
    std::string                  tool_name_;
    uint32_t                     call_seq_ = 0;
};

} // namespace

std::unique_ptr<ReasoningStreamParser> create_muse_glimmer_reasoning_parser(const Tokenizer& tokenizer,
                                                                            bool starts_in_reasoning) {
    return std::make_unique<MuseGlimmerParser>(tokenizer, starts_in_reasoning);
}

} // namespace stator
