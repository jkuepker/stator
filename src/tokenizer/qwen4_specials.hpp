#pragma once

// src/tokenizer/qwen4_specials.hpp — Qwen4-ONLY tokenizer facts for the Qwen4 loaders (`hf_bpe_loader.cpp`),
// pre-tokenizer (`pretok_qwen4.cpp`), template (`templates/qwen4_template.cpp`) and parser
// (`parsers/qwen4_parser.cpp`). Shared tokenizer code (`bpe_core`, `pretok_o200k`, `json_grammar`, `text_util`,
// `unicode_tables`) and `include/stator/` must NEVER include this header (AGENTS.md §2.3).
//
// Control ids are resolved BY LITERAL from the bound Tokenizer (`special_token_id()`), so the same code serves the
// real `Qwen4-35B-A3B-FP8` vocab (248,044 BPE ranks + 276 special/reserved = 248,320) and synthetic test fixtures.
// The only numeric layout facts here are the ones `tokenization_qwen4.py` itself hard-codes.

#include "stator/tokenizer.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace stator::qwen4_tok {

// `tokenization_qwen4.Qwen4Tokenizer.num_reserved_special_tokens`: ids [n_base, n_base + 276) are all specials
// (named from `added_tokens_decoder`, otherwise `<|reserved_token_{id}|>`).
inline constexpr uint32_t kNumReservedSpecialTokens = 276;
// `tokenization_qwen4.py` hard-asserts `n_vocab == 248320` (contract §9.1); enforced unless a synthetic fixture
// explicitly opts out (`load_qwen4_tokenizer(..., require_canonical_vocab = false)`).
inline constexpr uint32_t kCanonicalVocabSize = 248320;

inline constexpr std::string_view kLitEndOfText   = "<|endoftext|>";  // bos / eos / pad / PLE-EOS
inline constexpr std::string_view kLitImStart     = "<|im_start|>";
inline constexpr std::string_view kLitImEnd       = "<|im_end|>";     // tokenizer eos_token, turn end
inline constexpr std::string_view kLitThinkBegin  = "<think>";
inline constexpr std::string_view kLitThinkEnd    = "</think>";
inline constexpr std::string_view kLitToolCallBeg = "<tool_call>";
inline constexpr std::string_view kLitToolCallEnd = "</tool_call>";

inline std::string reserved_literal(uint32_t id) {
    return "<|reserved_token_" + std::to_string(id) + "|>";
}

// Qwen4 protocol control ids resolved from a bound tokenizer (-1 = literal absent).
struct ControlIds {
    int32_t endoftext       = -1;
    int32_t im_start        = -1;
    int32_t im_end          = -1;
    int32_t think_begin     = -1;
    int32_t think_end       = -1;
    int32_t tool_call_begin = -1;
    int32_t tool_call_end   = -1;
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
    ids.endoftext       = get(kLitEndOfText);
    ids.im_start        = get(kLitImStart);
    ids.im_end          = get(kLitImEnd);
    ids.think_begin     = get(kLitThinkBegin);
    ids.think_end       = get(kLitThinkEnd);
    ids.tool_call_begin = get(kLitToolCallBeg);
    ids.tool_call_end   = get(kLitToolCallEnd);
    *out = ids;
    if (require_all && !missing.empty()) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "Qwen4 tokenizer is missing special token literal " + missing);
    }
    return Status::Ok();
}

} // namespace stator::qwen4_tok

namespace stator::bpe {

// Hand-written scanner for the Qwen4 pre-tokenizer regex (`tokenization_qwen4.py` `pat_str` ==
// compat `pretokenize_regex`; contract §9.1), implemented in `pretok_qwen4.cpp`:
//   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
//   |\s*[\r\n]+|\s+(?!\S)|\s+
// Returns the end byte offset of the next piece starting at `pos` (always > pos when pos < text.size()).
size_t qwen4_next_pretoken_end(std::string_view text, size_t pos) noexcept;

} // namespace stator::bpe
