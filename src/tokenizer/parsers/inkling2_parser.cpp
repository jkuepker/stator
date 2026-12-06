// src/tokenizer/parsers/inkling2_parser.cpp — Streaming Inkling-2-Mini reasoning & tool-call parser
// (v0.18.0 `reasoning_parser.cpp`, moved verbatim behind the v2 factory; DeltaChannel behaviour unchanged).
//
// Matches `tokenizer_config.json` `response_template`:
//   - Strips control tokens cleanly (`<|message_model|>`, `<|content_thinking|>`, `<|content_text|>`,
//     `<|content_tool_error|>`, `<|content_invoke_tool_text|>`, `<|content_invoke_tool_json|>`,
//     `<|end_message|>`, `<|content_model_end_sampling|>`, EOS, and every other special id).
//   - Boundaries are decided BY TOKEN ID: control ids are resolved once (by literal) from the bound tokenizer;
//     EOS / PAD come from `tokenizer.special_ids()`.
//   - Buffers incomplete multi-byte UTF-8 sequences across BPE token boundaries and emits only valid UTF-8.
//   - Routes blocks to DeltaChannel::Reasoning, DeltaChannel::Content, and DeltaChannel::ToolCall.
//   - Accurately flags `is_reasoning_token` on every generated token inside thinking blocks.

#include "../inkling2_specials.hpp"
#include "../tokenizer_internal.hpp"

#include <simdjson.h>

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace stator {
namespace {

class InklingReasoningStreamParser final : public ReasoningStreamParser {
public:
    InklingReasoningStreamParser(const Tokenizer& tokenizer, bool starts_in_reasoning)
        : tokenizer_(tokenizer),
          fast_view_(dynamic_cast<const detail::VocabFastView*>(&tokenizer)),
          eos_id_(tokenizer.special_ids().eos >= 0 ? tokenizer.special_ids().eos : tokenizer.eos_token_id()),
          pad_id_(tokenizer.special_ids().pad >= 0 ? tokenizer.special_ids().pad : tokenizer.pad_token_id()),
          initial_state_(starts_in_reasoning ? State::InThinking : State::Idle),
          state_(initial_state_) {
        (void)inkling2_tok::resolve_control_ids(tokenizer, &ids_, /*require_all=*/false);
    }

    void reset() override {
        state_ = initial_state_;
        utf8_buf_.clear();
        header_buf_.clear();
        pending_tool_name_.clear();
        tool_json_buf_.clear();
        tool_call_seq_ = 0;
    }

    void feed(int32_t token_id, std::vector<ParsedStreamDelta>* out_deltas) override {
        if (!out_deltas) return;

        // 1. Handle Inkling control/special tokens directly by ID.
        if (is_control_or_special(token_id)) {
            handle_control_token(token_id, out_deltas);
            return;
        }

        // 2. Ordinary BPE token bytes.
        std::string owned_piece;
        std::string_view piece;
        if (fast_view_) {
            piece = fast_view_->raw_token_bytes(token_id);
        } else {
            owned_piece = tokenizer_.token_piece(token_id);
            piece = owned_piece;
        }

        switch (state_) {
            case State::InHeader: {
                // Author / tool name between `<|message_model|>` and `<|content_*|>`.
                if (header_buf_.size() < 256) {
                    header_buf_.append(piece);
                }
                // Swallowed; do not emit content or reasoning delta.
                return;
            }
            case State::InThinking: {
                utf8_buf_.append(piece);
                std::string text = detail::drain_utf8_buffer(&utf8_buf_, /*final_flush=*/false);
                ParsedStreamDelta d;
                d.is_reasoning_token = true;
                if (!text.empty()) {
                    d.channel = DeltaChannel::Reasoning;
                    d.text = std::move(text);
                } else {
                    // Still record reasoning token count even when waiting for rest of multi-byte UTF-8!
                    d.channel = DeltaChannel::None;
                }
                out_deltas->push_back(std::move(d));
                return;
            }
            case State::Idle:
            case State::InContent: {
                // If model emitted ordinary text without an explicit opener, safely stream as Content.
                if (state_ == State::Idle) {
                    state_ = State::InContent;
                }
                utf8_buf_.append(piece);
                std::string text = detail::drain_utf8_buffer(&utf8_buf_, /*final_flush=*/false);
                if (!text.empty()) {
                    ParsedStreamDelta d;
                    d.channel = DeltaChannel::Content;
                    d.text = std::move(text);
                    d.is_reasoning_token = false;
                    out_deltas->push_back(std::move(d));
                }
                return;
            }
            case State::InToolJson: {
                tool_json_buf_.append(piece);
                return;
            }
        }
    }

    void flush(std::vector<ParsedStreamDelta>* out_deltas) override {
        if (!out_deltas) return;
        close_active_block(out_deltas);
        state_ = State::Idle;
        header_buf_.clear();
    }

private:
    enum class State : uint8_t {
        Idle,
        InHeader,
        InThinking,
        InContent,
        InToolJson,
    };

    bool is_control_or_special(int32_t token_id) const {
        if (token_id == eos_id_ || token_id == pad_id_) {
            return true;
        }
        // v0.18.0 treated every id >= first special (incl. out-of-vocab ids) as control.
        if (token_id >= 0 && static_cast<uint32_t>(token_id) >= tokenizer_.vocab_size_real()) {
            return true;
        }
        if (fast_view_) {
            return fast_view_->is_special_token(token_id);
        }
        // Generic fallback (non-native tokenizers): a token is special iff its piece is a special literal.
        const std::string piece = tokenizer_.token_piece(token_id);
        if (piece.empty()) return false;
        std::optional<int32_t> sid = tokenizer_.special_token_id(piece);
        return sid.has_value() && *sid == token_id;
    }

    void close_active_block(std::vector<ParsedStreamDelta>* out_deltas) {
        if (state_ == State::InThinking) {
            std::string rem = detail::drain_utf8_buffer(&utf8_buf_, /*final_flush=*/true);
            if (!rem.empty()) {
                ParsedStreamDelta d;
                d.channel = DeltaChannel::Reasoning;
                d.text = std::move(rem);
                d.is_reasoning_token = false; // token already counted on feed()
                out_deltas->push_back(std::move(d));
            }
        } else if (state_ == State::InContent) {
            std::string rem = detail::drain_utf8_buffer(&utf8_buf_, /*final_flush=*/true);
            if (!rem.empty()) {
                ParsedStreamDelta d;
                d.channel = DeltaChannel::Content;
                d.text = std::move(rem);
                d.is_reasoning_token = false;
                out_deltas->push_back(std::move(d));
            }
        } else if (state_ == State::InToolJson) {
            emit_tool_call(out_deltas);
        }
        utf8_buf_.clear();
        tool_json_buf_.clear();
        pending_tool_name_.clear();
    }

    void emit_tool_call(std::vector<ParsedStreamDelta>* out_deltas) {
        if (tool_json_buf_.empty() && pending_tool_name_.empty()) {
            return;
        }
        std::string name = pending_tool_name_;
        std::string args_json = "{}";
        bool parsed_ok = false;

        if (!tool_json_buf_.empty()) {
            thread_local simdjson::dom::parser parser;
            simdjson::padded_string padded(tool_json_buf_.data(), tool_json_buf_.size());
            simdjson::dom::element root;
            if (parser.parse(padded).get(root) == simdjson::SUCCESS) {
                simdjson::dom::object obj;
                if (root.get_object().get(obj) == simdjson::SUCCESS) {
                    std::string_view nsv;
                    if (obj["name"].get_string().get(nsv) == simdjson::SUCCESS && !nsv.empty()) {
                        name = std::string(nsv);
                    }
                    simdjson::dom::element args_el;
                    bool has_args = (obj["args"].get(args_el) == simdjson::SUCCESS);
                    if (!has_args) {
                        has_args = (obj["arguments"].get(args_el) == simdjson::SUCCESS);
                    }
                    if (has_args) {
                        std::string_view asv;
                        if (args_el.get_string().get(asv) == simdjson::SUCCESS) {
                            args_json = std::string(asv);
                        } else {
                            std::string raw_args = simdjson::minify(args_el);
                            std::string canon;
                            if (detail::canonicalize_json(raw_args, /*sort_keys_recursive=*/false, &canon).ok()) {
                                args_json = std::move(canon);
                            } else {
                                args_json = std::move(raw_args);
                            }
                        }
                    }
                    parsed_ok = !name.empty();
                }
            }
        }

        if (parsed_ok || !name.empty()) {
            ParsedStreamDelta d;
            d.channel = DeltaChannel::ToolCall;
            d.tool_call.id = "call_" + std::to_string(tool_call_seq_++);
            d.tool_call.name = std::move(name);
            d.tool_call.arguments_json = parsed_ok ? std::move(args_json)
                                                   : detail::sanitize_utf8(tool_json_buf_);
            d.is_reasoning_token = false;
            out_deltas->push_back(std::move(d));
        } else if (!tool_json_buf_.empty()) {
            // Fallback: malformed JSON with no tool name -> emit as sanitized Content so nothing is lost.
            ParsedStreamDelta d;
            d.channel = DeltaChannel::Content;
            d.text = detail::sanitize_utf8(tool_json_buf_);
            d.is_reasoning_token = false;
            out_deltas->push_back(std::move(d));
        }
    }

    // `id >= 0` guards: an unresolved literal (-1) never matches a real token id.
    static bool is(int32_t token_id, int32_t control_id) noexcept {
        return control_id >= 0 && token_id == control_id;
    }

    void handle_control_token(int32_t token_id, std::vector<ParsedStreamDelta>* out_deltas) {
        if (is(token_id, ids_.msg_model) || is(token_id, ids_.msg_user) ||
            is(token_id, ids_.msg_system) || is(token_id, ids_.msg_tool)) {
            close_active_block(out_deltas);
            header_buf_.clear();
            state_ = State::InHeader;
            return;
        }
        if (is(token_id, ids_.content_thinking)) {
            if (state_ != State::InHeader) {
                close_active_block(out_deltas);
            }
            header_buf_.clear();
            state_ = State::InThinking;
            return;
        }
        if (is(token_id, ids_.content_text) ||
            is(token_id, ids_.content_tool_error) ||
            is(token_id, ids_.invoke_tool_text)) {
            if (state_ != State::InHeader) {
                close_active_block(out_deltas);
            }
            header_buf_.clear();
            state_ = State::InContent;
            return;
        }
        if (is(token_id, ids_.invoke_tool_json)) {
            if (state_ != State::InHeader) {
                close_active_block(out_deltas);
            }
            pending_tool_name_ = detail::sanitize_utf8(header_buf_);
            header_buf_.clear();
            tool_json_buf_.clear();
            state_ = State::InToolJson;
            return;
        }
        if (is(token_id, ids_.end_message) || is(token_id, ids_.eos) || token_id == eos_id_) {
            close_active_block(out_deltas);
            header_buf_.clear();
            state_ = State::Idle;
            return;
        }
        // Any other special/unused control token: silently swallow.
    }

    const Tokenizer&             tokenizer_;
    const detail::VocabFastView* fast_view_ = nullptr;
    inkling2_tok::ControlIds     ids_;
    int32_t                      eos_id_ = -1;
    int32_t                      pad_id_ = -1;
    State                        initial_state_ = State::Idle;
    State                        state_ = State::Idle;
    std::string                  utf8_buf_;
    std::string                  header_buf_;
    std::string                  pending_tool_name_;
    std::string                  tool_json_buf_;
    uint32_t                     tool_call_seq_ = 0;
};

} // namespace

std::unique_ptr<ReasoningStreamParser> create_inkling2_reasoning_parser(const Tokenizer& tokenizer,
                                                                        bool starts_in_reasoning) {
    return std::make_unique<InklingReasoningStreamParser>(tokenizer, starts_in_reasoning);
}

} // namespace stator
