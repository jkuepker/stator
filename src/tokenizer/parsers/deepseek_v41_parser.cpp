// src/tokenizer/parsers/deepseek_v41_parser.cpp — Streaming DeepSeek-V4.1 `</think>` / DSML tool-call parser
// (reference `encoding/encoding.py::parse_message_from_completion_text` + `parse_tool_calls`).
//
// The completion grammar (decoded text of the sampled ids) is
//
//   [{reasoning}</think>]{content}[\n\n<｜DSML｜ calls>\n
//        {<｜DSML｜ invoke name="{name}">\n {<｜DSML｜ parameter name="{k}" string="true|false">{v}</｜DSML｜ parameter>\n}*
//         </｜DSML｜ invoke>\n}+
//        </｜DSML｜ calls>]<｜end▁of▁sentence｜>
//
// The parser is TEXT-driven: every non-control token contributes its bytes (the `<think>` / `</think>` / `｜DSML｜`
// added tokens contribute their literal text), so arbitrary chunk boundaries — down to single bytes inside UTF-8
// sequences or inside a tag — yield exactly the same reassembled (reasoning, content, tool_calls[]). Nothing is
// emitted that could still turn out to be (the start of) a tag: the longest suffix that is a proper prefix of a
// marker, and any incomplete UTF-8 tail, is held back.
//
//   - Initial state = REASONING when `starts_in_reasoning` (the generation prompt ended with `<think>`), else CONTENT.
//     A literal `<think>` at the very start of the stream is swallowed and (re)opens REASONING.
//   - `</think>` closes REASONING -> CONTENT (`<｜end▁of▁sentence｜>` ends the turn from any state).
//   - In CONTENT, `\n\n<｜DSML｜ calls>\n` opens a tool-call block; every complete `<｜DSML｜ invoke …>…</｜DSML｜ invoke>`
//     is emitted as one DeltaChannel::ToolCall delta (id `call_<n>`, parallel calls in order). `string="true"`
//     values become JSON strings; `string="false"` values must be valid JSON (re-emitted compactly), otherwise they
//     fall back to a JSON string so `arguments_json` is ALWAYS a valid JSON object. Duplicate parameter names keep
//     the first position with the last value (Python dict semantics).
//   - Malformed / truncated markup (reference: ValueError) is never lost or fatal: the raw text of the broken block is
//     surfaced as CONTENT (invalid UTF-8 sanitized) and later DSML markup is treated as plain content. A block
//     truncated after at least one complete call just ends.
//   - Text after `</｜DSML｜ calls>` is surfaced as CONTENT until the end of the turn.
// `feed(token_id)` additionally flags tokens fed while in REASONING (`is_reasoning_token`, channel None when no text
// became emittable), as the Qwen4 / Inkling parsers do.

#include "../deepseek_v41_specials.hpp"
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

using dsv41_tok::PyJson;
using dsv41_tok::PyJsonParser;

constexpr std::string_view kThinkEnd = dsv41_tok::kLitThinkEnd;
constexpr std::string_view kThinkBegin = dsv41_tok::kLitThinkBegin;
constexpr std::string_view kEos = dsv41_tok::kLitEos;
constexpr std::string_view kMarker = dsv41_tok::kCallsMarker;

inline bool starts_with(std::string_view s, std::string_view p) noexcept { return s.substr(0, p.size()) == p; }

// Length of the longest suffix of `s` that is a PROPER prefix of `marker`.
size_t overlap(std::string_view s, std::string_view marker) noexcept {
    size_t k = std::min(s.size(), marker.size() - 1);
    for (; k > 0; --k) {
        if (s.substr(s.size() - k) == marker.substr(0, k)) return k;
    }
    return 0;
}

// Parse one `<｜DSML｜ invoke name="…">…</｜DSML｜ invoke>` (inclusive) into name + arguments JSON.
bool parse_invoke(std::string_view seg, std::string* name, std::string* args_json) {
    constexpr std::string_view kNameKey = "name=\"";
    constexpr std::string_view kParamName = " name=\"";
    constexpr std::string_view kStringKey = "\" string=\"";
    const size_t end_body = seg.size() - dsv41_tok::kInvokeClose.size();
    size_t p = dsv41_tok::kInvokeOpen.size();
    while (p < end_body && (seg[p] == ' ' || seg[p] == '\t' || seg[p] == '\n' || seg[p] == '\r')) ++p;  // `^\s*name="`
    if (!starts_with(seg.substr(p), kNameKey)) return false;
    p += kNameKey.size();
    const size_t name_end = seg.find("\">\n", p);
    if (name_end == std::string_view::npos || name_end >= end_body) return false;
    *name = std::string(seg.substr(p, name_end - p));
    p = name_end + 3;

    std::vector<std::pair<std::string, std::pair<std::string, bool>>> params;  // key -> (raw value, is_string)
    std::unordered_map<std::string, size_t> index;
    while (starts_with(seg.substr(p), dsv41_tok::kParamOpen)) {
        p += dsv41_tok::kParamOpen.size();
        if (!starts_with(seg.substr(p), kParamName)) return false;
        p += kParamName.size();
        const size_t k = seg.find(kStringKey, p);
        if (k == std::string_view::npos || k >= end_body) return false;
        std::string key(seg.substr(p, k - p));
        p = k + kStringKey.size();
        bool is_str = false;
        if (starts_with(seg.substr(p), "true\">")) {
            is_str = true;
            p += 6;
        } else if (starts_with(seg.substr(p), "false\">")) {
            p += 7;
        } else {
            return false;
        }
        const size_t v = seg.find(dsv41_tok::kParamClose, p);
        if (v == std::string_view::npos || v + dsv41_tok::kParamClose.size() > end_body) return false;
        std::string value(seg.substr(p, v - p));
        p = v + dsv41_tok::kParamClose.size();
        if (p >= end_body || seg[p] != '\n') return false;  // reference: `>\n` after every parameter
        ++p;
        if (auto it = index.find(key); it != index.end()) {
            params[it->second].second = {std::move(value), is_str};
        } else {
            index.emplace(key, params.size());
            params.emplace_back(std::move(key), std::make_pair(std::move(value), is_str));
        }
    }
    if (params.empty() && p < end_body && seg[p] == '\n') ++p;  // empty invoke renders "\n\n</｜DSML｜ invoke>"
    if (p != end_body) return false;

    std::string out = "{";
    for (size_t i = 0; i < params.size(); ++i) {
        if (i) out.push_back(',');
        detail::append_json_string(params[i].first, &out);
        out.push_back(':');
        const std::string& val = params[i].second.first;
        bool done = false;
        if (!params[i].second.second) {
            PyJson j;
            if (PyJsonParser(val).parse(&j) && dsv41_tok::py_is_strict_json(j)) {
                dsv41_tok::py_dumps(j, /*compact=*/true, &out);
                done = true;
            }
        }
        if (!done) detail::append_json_string(val, &out);
    }
    out.push_back('}');
    *args_json = std::move(out);
    return true;
}

class DeepSeekV41Parser final : public ReasoningStreamParser, public detail::ByteFeedable {
public:
    DeepSeekV41Parser(const Tokenizer& tokenizer, bool starts_in_reasoning)
        : tokenizer_(tokenizer),
          fast_view_(dynamic_cast<const detail::VocabFastView*>(&tokenizer)),
          initial_state_(starts_in_reasoning ? State::Reasoning : State::Content),
          state_(initial_state_) {
        (void)dsv41_tok::resolve_control_ids(tokenizer, &ids_, /*require_all=*/false);
        const SpecialTokenIds& sp = tokenizer.special_ids();
        stop_ids_ = sp.stop_ids;
        // Grounding markers are control ids the assistant may generate; the reference keeps them in content.
        for (std::string_view lit : dsv41_tok::kGroundingTokens) {
            if (std::optional<int32_t> id = tokenizer.special_token_id(lit); id.has_value()) passthrough_ids_.push_back(*id);
        }
        for (int32_t id : {ids_.eos, sp.eos}) {
            if (id >= 0 && std::find(stop_ids_.begin(), stop_ids_.end(), id) == stop_ids_.end()) stop_ids_.push_back(id);
        }
    }

    void reset() override {
        state_ = initial_state_;
        in_.clear();
        at_start_ = true;
        detect_calls_ = true;
        calls_emitted_ = 0;
        call_seq_ = 0;
    }

    void feed(int32_t token_id, std::vector<ParsedStreamDelta>* out_deltas) override {
        if (!out_deltas || state_ == State::Done) return;
        std::vector<ParsedStreamDelta> local;
        const bool was_reasoning = state_ == State::Reasoning;
        if (std::find(stop_ids_.begin(), stop_ids_.end(), token_id) != stop_ids_.end()) {
            finalize(&local);
        } else if (token_id >= 0 && static_cast<uint32_t>(token_id) < tokenizer_.vocab_size_real() && !is_swallowed(token_id)) {
            if (fast_view_) {
                feed_text(fast_view_->raw_token_bytes(token_id), &local);
            } else {
                feed_text(tokenizer_.token_piece(token_id), &local);
            }
        }
        if (was_reasoning) {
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
    enum class State : uint8_t { Reasoning, Content, Tool, Done };

    // Control ids other than the three protocol tokens whose literal text is part of the grammar are dropped.
    bool is_swallowed(int32_t id) const {
        if (id == ids_.think_begin || id == ids_.think_end || id == ids_.dsml) return false;
        if (std::find(passthrough_ids_.begin(), passthrough_ids_.end(), id) != passthrough_ids_.end()) return false;
        if (fast_view_) return fast_view_->is_special_token(id);
        const std::string piece = tokenizer_.token_piece(id);
        if (piece.empty()) return false;
        const std::optional<int32_t> sid = tokenizer_.special_token_id(piece);
        return sid.has_value() && *sid == id;
    }

    static void emit(DeltaChannel ch, std::string text, std::vector<ParsedStreamDelta>* out) {
        if (text.empty()) return;
        ParsedStreamDelta d;
        d.channel = ch;
        d.text = std::move(text);
        out->push_back(std::move(d));
    }

    // Emit in_[0, limit) minus an incomplete UTF-8 tail, which stays buffered.
    void emit_prefix(size_t limit, DeltaChannel ch, std::vector<ParsedStreamDelta>* out) {
        if (limit == 0) return;
        std::string head = in_.substr(0, limit);
        std::string text = detail::drain_utf8_buffer(&head, /*final_flush=*/false);
        in_.erase(0, limit - head.size());
        emit(ch, std::move(text), out);
    }
    // Emit in_[0, limit) completely (invalid / truncated UTF-8 becomes U+FFFD) and drop it from the buffer.
    void emit_final(size_t limit, DeltaChannel ch, std::vector<ParsedStreamDelta>* out) {
        if (limit == 0) return;
        std::string head = in_.substr(0, limit);
        in_.erase(0, limit);
        emit(ch, detail::drain_utf8_buffer(&head, /*final_flush=*/true), out);
    }

    void feed_text(std::string_view bytes, std::vector<ParsedStreamDelta>* out) {
        in_.append(bytes);
        drive(out);
    }

    // Advance the machine as far as the buffered bytes allow.
    void drive(std::vector<ParsedStreamDelta>* out) {
        while (state_ != State::Done) {
            if (at_start_ && state_ != State::Tool) {
                if (in_.empty()) return;
                if (starts_with(in_, kThinkBegin)) {
                    in_.erase(0, kThinkBegin.size());
                    state_ = State::Reasoning;
                    at_start_ = false;
                    continue;
                }
                if (in_.size() < kThinkBegin.size() && starts_with(kThinkBegin, in_)) return;  // may become <think>
                at_start_ = false;
            }
            bool progress = false;
            switch (state_) {
                case State::Reasoning: progress = step_reasoning(out); break;
                case State::Content: progress = step_content(out); break;
                case State::Tool: progress = step_tool(out); break;
                case State::Done: return;
            }
            if (!progress) return;
        }
    }

    bool step_reasoning(std::vector<ParsedStreamDelta>* out) {
        const size_t p = in_.find(kThinkEnd);
        const size_t e = in_.find(kEos);
        if (p != std::string::npos && (e == std::string::npos || p < e)) {
            emit_final(p, DeltaChannel::Reasoning, out);
            in_.erase(0, kThinkEnd.size());
            state_ = State::Content;
            return true;
        }
        if (e != std::string::npos) {
            emit_final(e, DeltaChannel::Reasoning, out);
            end_turn();
            return true;
        }
        const size_t hold = std::max(overlap(in_, kThinkEnd), overlap(in_, kEos));
        emit_prefix(in_.size() - hold, DeltaChannel::Reasoning, out);
        return false;
    }

    bool step_content(std::vector<ParsedStreamDelta>* out) {
        const size_t m = detect_calls_ ? in_.find(kMarker) : std::string::npos;
        const size_t e = in_.find(kEos);
        if (e != std::string::npos && (m == std::string::npos || e < m)) {
            emit_final(e, DeltaChannel::Content, out);
            end_turn();
            return true;
        }
        if (m != std::string::npos) {
            emit_final(m, DeltaChannel::Content, out);  // in_ now starts with the marker
            if (in_.size() < kMarker.size() + 2) {
                // Need ">\n" to decide; a visible mismatch is a lookalike (plain content).
                if (in_.size() > kMarker.size() && in_[kMarker.size()] != '>') {
                    emit_final(kMarker.size(), DeltaChannel::Content, out);
                    return true;
                }
                return false;
            }
            if (in_[kMarker.size()] != '>' || in_[kMarker.size() + 1] != '\n') {
                emit_final(kMarker.size(), DeltaChannel::Content, out);
                return true;
            }
            in_.erase(0, kMarker.size() + 2);
            state_ = State::Tool;
            calls_emitted_ = 0;
            return true;
        }
        size_t hold = overlap(in_, kEos);
        if (detect_calls_) hold = std::max(hold, overlap(in_, kMarker));
        emit_prefix(in_.size() - hold, DeltaChannel::Content, out);
        return false;
    }

    // Raw fallback for a broken / truncated tool-call block: the block text is re-queued as plain content (an incomplete
    // UTF-8 tail stays buffered unless `final_flush`).
    void fall_back_to_content(std::vector<ParsedStreamDelta>* out, bool final_flush) {
        if (calls_emitted_ == 0) in_.insert(0, std::string(kMarker) + ">\n");
        state_ = State::Content;
        detect_calls_ = false;
        if (final_flush) emit_final(in_.size(), DeltaChannel::Content, out);
    }

    bool step_tool(std::vector<ParsedStreamDelta>* out) {
        while (!in_.empty() && in_.front() == '\n') in_.erase(0, 1);
        if (in_.empty()) return false;
        if (starts_with(in_, dsv41_tok::kCallsClose)) {
            in_.erase(0, dsv41_tok::kCallsClose.size());
            state_ = State::Content;
            detect_calls_ = false;
            at_start_ = false;
            return true;
        }
        if (starts_with(in_, kEos)) {
            in_.erase(0, kEos.size());
            finalize(out);
            return false;
        }
        if (starts_with(in_, dsv41_tok::kInvokeOpen)) {
            const size_t close = in_.find(dsv41_tok::kInvokeClose, dsv41_tok::kInvokeOpen.size());
            const size_t eos_at = in_.find(kEos);
            if (eos_at != std::string::npos && (close == std::string::npos || eos_at < close)) {
                in_.resize(eos_at);  // the turn ended inside an unfinished invoke (same as an eos id)
                finalize(out);
                return false;
            }
            if (close == std::string::npos) return false;  // wait for the end of the invoke
            const size_t seg_len = close + dsv41_tok::kInvokeClose.size();
            std::string name, args;
            if (!parse_invoke(std::string_view(in_).substr(0, seg_len), &name, &args)) {
                fall_back_to_content(out, false);
                return true;
            }
            in_.erase(0, seg_len);
            ParsedStreamDelta d;
            d.channel = DeltaChannel::ToolCall;
            d.tool_call.id = "call_" + std::to_string(call_seq_++);
            d.tool_call.name = detail::sanitize_utf8(name);
            d.tool_call.arguments_json = std::move(args);
            out->push_back(std::move(d));
            ++calls_emitted_;
            return true;
        }
        const bool maybe = (in_.size() < dsv41_tok::kCallsClose.size() && starts_with(dsv41_tok::kCallsClose, in_)) ||
                           (in_.size() < dsv41_tok::kInvokeOpen.size() && starts_with(dsv41_tok::kInvokeOpen, in_)) ||
                           (in_.size() < kEos.size() && starts_with(kEos, in_));
        if (maybe) return false;
        fall_back_to_content(out, false);
        return true;
    }

    void end_turn() {
        in_.clear();
        state_ = State::Done;
    }

    // End of stream (eos id / eos text / flush): surface whatever is still buffered.
    void finalize(std::vector<ParsedStreamDelta>* out) {
        switch (state_) {
            case State::Reasoning:
                emit_final(in_.size(), DeltaChannel::Reasoning, out);
                break;
            case State::Content:
                emit_final(in_.size(), DeltaChannel::Content, out);
                break;
            case State::Tool: {
                const std::string_view rest = in_;
                const bool droppable =
                    calls_emitted_ > 0 &&
                    (rest.find_first_not_of(" \t\r\n") == std::string_view::npos ||
                     (rest.size() < dsv41_tok::kCallsClose.size() && starts_with(dsv41_tok::kCallsClose, rest)));
                if (droppable) {
                    in_.clear();
                } else {
                    fall_back_to_content(out, true);
                }
                break;
            }
            case State::Done:
                break;
        }
        end_turn();
    }

    const Tokenizer&             tokenizer_;
    const detail::VocabFastView* fast_view_ = nullptr;
    dsv41_tok::ControlIds        ids_;
    std::vector<int32_t>         stop_ids_;
    std::vector<int32_t>         passthrough_ids_;
    State                        initial_state_ = State::Content;
    State                        state_ = State::Content;
    std::string                  in_;
    bool                         at_start_ = true;
    bool                         detect_calls_ = true;
    uint32_t                     calls_emitted_ = 0;
    uint32_t                     call_seq_ = 0;
};

} // namespace

std::unique_ptr<ReasoningStreamParser> create_deepseek_v41_reasoning_parser(const Tokenizer& tokenizer,
                                                                            bool starts_in_reasoning) {
    return std::make_unique<DeepSeekV41Parser>(tokenizer, starts_in_reasoning);
}

} // namespace stator
