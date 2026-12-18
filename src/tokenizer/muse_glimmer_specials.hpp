#pragma once

// src/tokenizer/muse_glimmer_specials.hpp — Muse-Glimmer-1.5-ONLY tokenizer facts shared by the Muse-Glimmer loader
// (`muse_glimmer_loader.cpp`), chat template (`templates/muse_glimmer_template.cpp`) and streaming parser
// (`parsers/muse_glimmer_parser.cpp`). Shared tokenizer code (`bpe_core`, `pretok_o200k`, `json_grammar`, `text_util`,
// `unicode_tables`), `tokenizer_internal.hpp` and `include/stator/` must NEVER include this header (AGENTS.md §3.3).
//
// Ground truth: docs/plans/2026-12-18-muse-glimmer-15-contract.md §4 (`glimmer_1_5`):
//   - o200k-style `Split` pre-tokenizer + ByteLevel(add_prefix_space=false, use_regex=false), `ignore_merges = true`,
//     post-processor prepends `<|begin_of_text|>` (NOT replicated by `encode`; the chat template emits it).
//   - control ids: bos 200000, eos 200001, eom 200007, eot 200008, pad 200018 (`<|finetune_right_pad|>`), start 200022,
//     message 200023, DFlash-2 mask 201818 (no literal is given by the contract; it is validated by id only),
//     stop ids {200001, 200008}, vocabulary 202048.
//   - Runtime code resolves every control id BY LITERAL from the bound Tokenizer (`special_token_id()`), so the same
//     code serves the real vocabulary and synthetic fixtures. The numeric ids below are the canonical-vocab gate only.
//
// PROVISIONAL (the `glimmer_1_5` reference template is not available in this repository; only contract §4 is):
//   everything marked PROVISIONAL in the template / parser (tool declaration text, `<atem:*>` inner tags, tool-response
//   framing, `Reasoning strength:` wording) is a documented design choice, not a verified byte-for-byte reference.

#include "stator/tokenizer.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace stator::muse_glimmer_tok {

inline constexpr uint32_t kCanonicalVocabSize = 202048;

// Canonical ids (contract §4). Used only to validate a canonical (`require_canonical_vocab`) checkpoint.
inline constexpr int32_t kIdBos        = 200000;
inline constexpr int32_t kIdEos        = 200001;
inline constexpr int32_t kIdEom        = 200007;
inline constexpr int32_t kIdEot        = 200008;
inline constexpr int32_t kIdPad        = 200018;
inline constexpr int32_t kIdStart      = 200022;
inline constexpr int32_t kIdMessage    = 200023;
inline constexpr int32_t kIdDflashMask = 201818;

inline constexpr std::string_view kLitBos     = "<|begin_of_text|>";
inline constexpr std::string_view kLitEos     = "<|end_of_text|>";
inline constexpr std::string_view kLitEom     = "<|eom|>";
inline constexpr std::string_view kLitEot     = "<|eot|>";
inline constexpr std::string_view kLitPad     = "<|finetune_right_pad|>";
inline constexpr std::string_view kLitPadAlt  = "<|pad|>";  // accepted alias (synthetic / older exports)
inline constexpr std::string_view kLitStart   = "<|start|>";
inline constexpr std::string_view kLitMessage = "<|message|>";

// Message header words (plain text between control tokens).
inline constexpr std::string_view kRoleSystem    = "system";
inline constexpr std::string_view kRoleDeveloper = "developer";
inline constexpr std::string_view kRoleUser      = "user";
inline constexpr std::string_view kRoleAssistant = "assistant";
inline constexpr std::string_view kRouteSelf       = "self";        // reasoning
inline constexpr std::string_view kRouteUser       = "user";        // final answer
inline constexpr std::string_view kRouteCommentary = "commentary";  // visible preamble / commentary

// Tool-call framing inside a `to=<tool_name>` message body (contract §4; the inner tags are PROVISIONAL).
inline constexpr std::string_view kCallsOpen   = "<atem:function_calls>";
inline constexpr std::string_view kCallsClose  = "</atem:function_calls>";
inline constexpr std::string_view kInvokeOpen  = "<atem:invoke";
inline constexpr std::string_view kInvokeClose = "</atem:invoke>";
inline constexpr std::string_view kParamOpen   = "<atem:parameter";
inline constexpr std::string_view kParamClose  = "</atem:parameter>";

struct ControlIds {
    int32_t bos     = -1;
    int32_t eos     = -1;
    int32_t eom     = -1;
    int32_t eot     = -1;
    int32_t pad     = -1;
    int32_t start   = -1;
    int32_t message = -1;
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
    ids.bos     = get(kLitBos);
    ids.eos     = get(kLitEos);
    ids.eom     = get(kLitEom);
    ids.eot     = get(kLitEot);
    ids.start   = get(kLitStart);
    ids.message = get(kLitMessage);
    if (std::optional<int32_t> pad = tok.special_token_id(kLitPad); pad.has_value()) {
        ids.pad = *pad;
    } else if (std::optional<int32_t> alt = tok.special_token_id(kLitPadAlt); alt.has_value()) {
        ids.pad = *alt;
    } else if (missing.empty()) {
        missing = std::string(kLitPad);
    }
    *out = ids;
    if (require_all && !missing.empty()) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "Muse-Glimmer tokenizer is missing special token literal " + missing);
    }
    return Status::Ok();
}

// Canonical checkpoint gate: every control id must sit at its contract id.
inline Status validate_canonical_ids(const ControlIds& c) {
    struct Want {
        const char* name;
        int32_t     got;
        int32_t     want;
    };
    const Want checks[] = {
        {"bos", c.bos, kIdBos},     {"eos", c.eos, kIdEos},       {"eom", c.eom, kIdEom},
        {"eot", c.eot, kIdEot},     {"pad", c.pad, kIdPad},       {"start", c.start, kIdStart},
        {"message", c.message, kIdMessage},
    };
    for (const Want& w : checks) {
        if (w.got != w.want) {
            return Status::Err(ErrorCode::FormatError,
                               std::string("Muse-Glimmer control token '") + w.name + "' has id " +
                                   std::to_string(w.got) + " (contract expects " + std::to_string(w.want) + ")");
        }
    }
    return Status::Ok();
}

} // namespace stator::muse_glimmer_tok
