#pragma once

// src/tokenizer/tokenizer_internal.hpp — Internal declarations shared within `src/tokenizer/`, with
// `src/server/` (JSON/UTF-8 helpers) and with family backends (`src/models/<family>/*_backend.cpp`, which
// construct their tokenizer / chat template / reasoning parser through the factories below).
//
// Not part of the frozen public headers in `include/stator/`. Pure C++20 and simdjson-free so tests and
// model backends can include it without inheriting `stator_tokenizer`'s private dependencies.
//
// FAMILY ISOLATION (AGENTS.md §2.3): no family constant appears here. Family-specific ids are resolved by
// the family loader/template/parser files from the bound `Tokenizer`.

#include "stator/tokenizer.hpp"

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace stator {

// ============================================================================
// Family factories (called by ModelBackend implementations at startup / admission only)
// ============================================================================

// Inkling2 (`TokenizerKind::InklingTiktokenO200k`): loads `<dir>/tiktoken/tokenizer.model` (or
// `<dir>/tokenizer.model`) + `tokenizer_config.json`, falling back to `<dir>/tokenizer.json`. `dir` may
// also point directly at a `tokenizer.model` / `tokenizer.json` file. Specials are split out of the BPE
// ranks; no auto-BOS/EOS. Equivalent to `Tokenizer::load({InklingTiktokenO200k, dir}, out)`.
Status load_inkling2_tokenizer(const std::string& tokenizer_dir, std::unique_ptr<Tokenizer>* out);

// Inkling2 `chat_template.jinja` renderer (v0.18.0 verbatim) bound to `tokenizer` (which must outlive the
// renderer). Resolves every Inkling framing id by literal from `tokenizer.special_token_id()`; fails with
// InvalidArgument if one is missing.
Status create_inkling2_chat_template(const Tokenizer& tokenizer, std::unique_ptr<ChatTemplateRenderer>* out);

// Inkling2 streaming reasoning / tool-call parser (v0.18.0 DeltaChannel behaviour) bound to `tokenizer`
// (which must outlive the parser). `starts_in_reasoning` is always false for the Inkling template but is
// honoured (initial state = thinking block) for API symmetry. Never returns nullptr.
std::unique_ptr<ReasoningStreamParser> create_inkling2_reasoning_parser(const Tokenizer& tokenizer,
                                                                        bool starts_in_reasoning);

// Qwen4 (`src/tokenizer/hf_bpe_loader.cpp`), `kind` selects the backend:
//   - `TokenizerKind::Qwen4Tiktoken` (canonical): `path` is a directory holding `tiktoken.model` (+ sibling
//     `tokenizer_config.json`) or the `tiktoken.model` file itself.
//   - `TokenizerKind::Qwen4HfTokenizerJson` (compatibility): `path` is a directory holding `tokenizer.json` or
//     `vocab.json` + `merges.txt` (also probed under `<path>/tokenizer-compat/`), or one of those JSON files.
// `require_canonical_vocab` enforces the reference tokenizer's hard-asserted vocabulary size; synthetic fixtures
// pass false. Intended target of `Tokenizer::load` for both Qwen4 kinds.
Status load_qwen4_tokenizer(TokenizerKind kind,
                            const std::string& path,
                            std::unique_ptr<Tokenizer>* out,
                            bool require_canonical_vocab = true);

// Qwen4 ChatML renderer (`templates/qwen4_template.cpp`, reference `encoding_qwen4.py` `Qwen4ChatEncoder`) bound to
// `tokenizer` (which must outlive the renderer). `preserve_thinking` mirrors the reference keyword (default true;
// false drops assistant reasoning before the last user turn). Fails with InvalidArgument if a protocol literal is
// missing from `tokenizer`.
Status create_qwen4_chat_template(const Tokenizer& tokenizer,
                                  std::unique_ptr<ChatTemplateRenderer>* out,
                                  bool preserve_thinking = true);

// Qwen4 streaming `<think>` / `<tool_call>` parser (`parsers/qwen4_parser.cpp`) bound to `tokenizer` (which must
// outlive the parser). Boundaries by token id; `starts_in_reasoning` = the template's generation prompt left the
// model inside `<think>`. Never returns nullptr.
std::unique_ptr<ReasoningStreamParser> create_qwen4_reasoning_parser(const Tokenizer& tokenizer,
                                                                     bool starts_in_reasoning);

// DeepSeek-V4.1 (`src/tokenizer/deepseek_v41_loader.cpp`, `TokenizerKind::DeepSeekV41HfJson`): `path` is a directory
// holding `tokenizer.json` (or the `tokenizer.json` file itself). Byte-level BPE with the three-stage `Split` pre-tokenizer;
// every `added_tokens` entry (special or not) is split out of the BPE ranks and recognised by `encode(…, allow_special=true)`.
// No BOS/EOS is ever added by `encode`. `require_canonical_vocab` enforces the shipped 129,280-id vocabulary; synthetic
// fixtures pass false. Intended target of `Tokenizer::load`.
Status load_deepseek_v41_tokenizer(const std::string& path,
                                   std::unique_ptr<Tokenizer>* out,
                                   bool require_canonical_vocab = true);

// DeepSeek-V4.1 chat template (`templates/deepseek_v41_template.cpp`; `encoding/encoding.py` + `chat_template.jinja`)
// bound to `tokenizer` (which must outlive the renderer). Fails with InvalidArgument if a protocol literal is missing.
Status create_deepseek_v41_chat_template(const Tokenizer& tokenizer, std::unique_ptr<ChatTemplateRenderer>* out);

// DeepSeek-V4.1 streaming `</think>` / `<｜DSML｜ calls>` parser (`parsers/deepseek_v41_parser.cpp`) bound to `tokenizer`
// (which must outlive the parser). `starts_in_reasoning` = the generation prompt ended with `<think>`. Never nullptr.
// The returned object also implements `detail::ByteFeedable`.
std::unique_ptr<ReasoningStreamParser> create_deepseek_v41_reasoning_parser(const Tokenizer& tokenizer,
                                                                            bool starts_in_reasoning);

// Muse-Glimmer-1.5 (`src/tokenizer/muse_glimmer_loader.cpp`, `TokenizerKind::MuseGlimmerHfJson`): `path` is a directory
// holding `tokenizer.json` (also probed under `<path>/tokenizer/`) or the `.json` file itself. Byte-level BPE with the
// o200k `Split` pre-tokenizer and `ignore_merges` semantics (whole-pre-token vocab hit first, then rank-merge); every
// `added_tokens` entry is split out of the BPE ranks and recognised by `encode(…, allow_special=true)`. `encode` never
// adds BOS/EOS (the chat template emits `<|begin_of_text|>` itself). `require_canonical_vocab` enforces the shipped
// 202,048-id vocabulary and the contract's control ids; synthetic fixtures pass false. Target of `Tokenizer::load`.
Status load_muse_glimmer_tokenizer(const std::string& path,
                                   std::unique_ptr<Tokenizer>* out,
                                   bool require_canonical_vocab = true);

// Muse-Glimmer `glimmer_1_5` chat template (`templates/muse_glimmer_template.cpp`) bound to `tokenizer` (which must
// outlive the renderer). Fails with InvalidArgument if a protocol literal is missing from `tokenizer`.
Status create_muse_glimmer_chat_template(const Tokenizer& tokenizer, std::unique_ptr<ChatTemplateRenderer>* out);

// Muse-Glimmer streaming `to=self` / `to=user` / `to=commentary` / `<atem:function_calls>` parser
// (`parsers/muse_glimmer_parser.cpp`) bound to `tokenizer` (which must outlive the parser). `starts_in_reasoning` = the
// stream starts directly inside a `to=self` message body (no header); otherwise it starts at a message header. Never
// nullptr. The returned object also implements `detail::ByteFeedable`.
std::unique_ptr<ReasoningStreamParser> create_muse_glimmer_reasoning_parser(const Tokenizer& tokenizer,
                                                                            bool starts_in_reasoning);

namespace detail {

// ============================================================================
// JSON / UTF-8 helpers (src/tokenizer/text_util.cpp; family-agnostic)
// ============================================================================

// Format a double using Python/Jinja str(float) rules:
//   - For `thinking_effort`: callers handle 0.0 -> "0" explicitly.
//   - Shortest round-trip decimal; scientific notation with 2-digit exponent for |x| < 1e-4 or |x| >= 1e16.
//   - Adds ".0" if the formatted value has neither '.' nor 'e'/'E' (matching Python float repr).
std::string format_python_float(double val);

// Append valid UTF-8 RFC 8259 JSON string literal (including surrounding quotes, ensure_ascii=false).
// Invalid UTF-8 byte sequences are replaced with U+FFFD so emitted JSON is always valid UTF-8.
void append_json_string(std::string_view s, std::string* out);

// Replace any invalid UTF-8 byte sequences with U+FFFD (\xEF\xBF\xBD).
std::string sanitize_utf8(std::string_view s);

// Extract the maximal emit-ready UTF-8 prefix of `*buf`, leaving only an incomplete-but-valid UTF-8 tail in
// `*buf` (unless `final_flush`, in which case invalid / truncated trailing bytes become U+FFFD).
std::string drain_utf8_buffer(std::string* buf, bool final_flush);

// Parse raw JSON and re-serialize compactly (separators=(",",":"), ensure_ascii=false).
// If `sort_keys_recursive` is true, sorts object keys at every depth (matching Jinja `tojson(sort_keys=true)`).
Status canonicalize_json(std::string_view raw_json,
                         bool sort_keys_recursive,
                         std::string* out_json);

// Parse raw JSON (must be a JSON object) and serialize with top-level keys sorted case-sensitively
// while preserving nested object insertion order (matching chat_template.jinja lines 115-120).
Status canonicalize_tool_args_json(std::string_view raw_json,
                                   std::string* out_json);

// Optional byte-level feed implemented by text-driven parsers (`dynamic_cast` from `ReasoningStreamParser`): feeds
// raw decoded bytes (arbitrary chunk boundaries, even mid-UTF-8) instead of one token id. Used by chunk-invariance tests.
struct ByteFeedable {
    virtual ~ByteFeedable() = default;
    virtual void feed_bytes(std::string_view bytes, std::vector<ParsedStreamDelta>* out_deltas) = 0;
};

// ============================================================================
// Optional fast-path interface implemented by native BPE backends (`dynamic_cast` from `Tokenizer`).
// Used by JsonSchemaGrammar and the parsers; every consumer has a slow generic fallback.
// ============================================================================
struct VocabFastView {
    virtual ~VocabFastView() = default;
    // Number of non-special, non-empty (mergeable) ids.
    virtual uint32_t num_bpe_tokens() const noexcept = 0;
    // Raw bytes of any id (special ids return their literal); empty view if out of range / unused.
    virtual std::string_view raw_token_bytes(int32_t id) const noexcept = 0;
    // True for special / added / control ids (split out of the BPE ranks).
    virtual bool is_special_token(int32_t id) const noexcept = 0;
    // Family ids allowed once a constrained JSON value is complete (Inkling2: {<|end_message|>, EOS}).
    virtual std::span<const int32_t> grammar_terminator_ids() const noexcept = 0;
};

} // namespace detail
} // namespace stator
