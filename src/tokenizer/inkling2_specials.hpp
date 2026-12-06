#pragma once

// src/tokenizer/inkling2_specials.hpp — Inkling2-ONLY control-token literals for the Inkling loader
// (`tiktoken_loader.cpp`), template (`templates/inkling2_template.cpp`) and parser
// (`parsers/inkling2_parser.cpp`). Shared tokenizer code (`bpe_core`, `pretok_*`, `json_grammar`,
// `text_util`, `unicode_tables`) must NEVER include this header (AGENTS.md §2.3).
//
// Ids are resolved BY LITERAL from the bound Tokenizer (`special_token_id()`), so the same code serves the
// real Inkling-2-Mini vocab and synthetic test fixtures. No numeric family id appears in src/tokenizer/.

#include "stator/tokenizer.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace stator::inkling2_tok {

inline constexpr std::string_view kLitPad              = "<|endoftext|>";
inline constexpr std::string_view kLitMsgUser          = "<|message_user|>";
inline constexpr std::string_view kLitMsgModel         = "<|message_model|>";
inline constexpr std::string_view kLitMsgSystem        = "<|message_system|>";
inline constexpr std::string_view kLitMsgTool          = "<|message_tool|>";
inline constexpr std::string_view kLitContentText      = "<|content_text|>";
inline constexpr std::string_view kLitEos              = "<|content_model_end_sampling|>"; // ONLY stop token
inline constexpr std::string_view kLitContentThinking  = "<|content_thinking|>";
inline constexpr std::string_view kLitEndMessage       = "<|end_message|>";               // block delimiter
inline constexpr std::string_view kLitContentToolError = "<|content_tool_error|>";
inline constexpr std::string_view kLitContentXml       = "<|content_xml|>";
inline constexpr std::string_view kLitInvokeToolJson   = "<|content_invoke_tool_json|>";
inline constexpr std::string_view kLitInvokeToolText   = "<|content_invoke_tool_text|>";

// No numeric ids live here (AGENTS.md §2.3): when a checkpoint lacks `tokenizer_config.json`, the loader
// treats every `<|...|>` literal in `tokenizer.model` as a special and resolves EOS / PAD by literal.
inline bool is_control_literal(std::string_view bytes) noexcept {
    return bytes.size() >= 5 && bytes.substr(0, 2) == "<|" && bytes.substr(bytes.size() - 2) == "|>";
}

// Inkling framing / control ids resolved from a bound tokenizer (-1 = literal absent).
struct ControlIds {
    int32_t msg_user           = -1;
    int32_t msg_model          = -1;
    int32_t msg_system         = -1;
    int32_t msg_tool           = -1;
    int32_t content_text       = -1;
    int32_t content_thinking   = -1;
    int32_t content_xml        = -1;
    int32_t content_tool_error = -1;
    int32_t invoke_tool_json   = -1;
    int32_t invoke_tool_text   = -1;
    int32_t end_message        = -1;
    int32_t eos                = -1;  // <|content_model_end_sampling|>
};

// Resolve every control literal. On success with `require_all`, every field is >= 0; otherwise returns
// InvalidArgument naming the first missing literal.
inline Status resolve_control_ids(const Tokenizer& tok, ControlIds* out, bool require_all) {
    std::string missing;
    auto get = [&](std::string_view lit) -> int32_t {
        if (std::optional<int32_t> id = tok.special_token_id(lit); id.has_value()) return *id;
        if (missing.empty()) missing = std::string(lit);
        return -1;
    };
    ControlIds ids;
    ids.msg_user           = get(kLitMsgUser);
    ids.msg_model          = get(kLitMsgModel);
    ids.msg_system         = get(kLitMsgSystem);
    ids.msg_tool           = get(kLitMsgTool);
    ids.content_text       = get(kLitContentText);
    ids.content_thinking   = get(kLitContentThinking);
    ids.content_xml        = get(kLitContentXml);
    ids.content_tool_error = get(kLitContentToolError);
    ids.invoke_tool_json   = get(kLitInvokeToolJson);
    ids.invoke_tool_text   = get(kLitInvokeToolText);
    ids.end_message        = get(kLitEndMessage);
    ids.eos                = get(kLitEos);
    *out = ids;
    if (require_all && !missing.empty()) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "Inkling2 tokenizer is missing special token literal " + missing);
    }
    return Status::Ok();
}

} // namespace stator::inkling2_tok
