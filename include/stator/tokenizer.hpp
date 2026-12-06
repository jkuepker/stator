#pragma once

// include/stator/tokenizer.hpp — Multi-backend native C++20 tokenizer, chat-template renderer,
// reasoning/tool parser, and JSON-Schema grammar contract.

#include "stator/format.hpp"
#include "stator/types.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace stator {

struct ToolCallSpec {
    std::string id;
    std::string name;
    std::string arguments_json;
};

struct ChatMessage {
    std::string               role;
    std::string               content;
    std::string               reasoning_content;
    std::string               name;
    std::string               tool_call_id;
    std::vector<ToolCallSpec> tool_calls;
};

struct ToolDeclaration {
    std::string type = "function";
    std::string name;
    std::string description;
    std::string parameters_json;
};

struct SpecialTokenIds {
    int32_t bos = -1, eos = -1, pad = -1;
    std::vector<int32_t> stop_ids;
    int32_t think_begin = -1, think_end = -1;
    int32_t tool_call_begin = -1, tool_call_end = -1;
    std::vector<int32_t> turn_boundary_ids;
};

struct TokenizerLoadSpec {
    TokenizerKind kind = TokenizerKind::Unknown;
    std::string   dir;
};

class Tokenizer {
public:
    virtual ~Tokenizer() = default;

    static Status load(const TokenizerLoadSpec& spec, std::unique_ptr<Tokenizer>* out);

    virtual TokenizerKind          kind() const noexcept = 0;
    virtual uint32_t               vocab_size_real() const noexcept = 0;
    virtual const SpecialTokenIds& special_ids() const noexcept = 0;
    virtual int32_t                eos_token_id() const noexcept = 0;
    virtual int32_t                pad_token_id() const noexcept = 0;

    virtual Status encode(std::string_view text,
                          bool allow_special,
                          std::vector<int32_t>* out_ids) const = 0;

    virtual std::string decode(const int32_t* ids, size_t count, bool skip_special = false) const = 0;
    virtual std::string token_piece(int32_t token_id) const = 0;
    virtual std::optional<int32_t> special_token_id(std::string_view literal) const = 0;
};

struct ChatRenderOptions {
    std::optional<std::string>   reasoning_effort_str;
    std::optional<double>        reasoning_effort_num;
    std::optional<bool>          enable_thinking;
    bool                         add_generation_prompt = true;
    std::vector<ToolDeclaration> tools;
};

class ChatTemplateRenderer {
public:
    virtual ~ChatTemplateRenderer() = default;

    virtual Status render(const std::vector<ChatMessage>& messages,
                          const ChatRenderOptions& opts,
                          std::string* out_rendered) const = 0;

    virtual Status encode_chat(const std::vector<ChatMessage>& messages,
                               const ChatRenderOptions& opts,
                               std::vector<int32_t>* out_ids,
                               bool* out_starts_in_reasoning) const = 0;
};

enum class DeltaChannel : uint8_t {
    None      = 0,
    Reasoning = 1,
    Content   = 2,
    ToolCall  = 3,
};

struct ParsedStreamDelta {
    DeltaChannel channel = DeltaChannel::None;
    std::string  text;
    ToolCallSpec tool_call;
    bool         is_reasoning_token = false;
};

class ReasoningStreamParser {
public:
    virtual ~ReasoningStreamParser() = default;

    static std::unique_ptr<ReasoningStreamParser> create(const Tokenizer& tokenizer,
                                                         bool starts_in_reasoning = false);

    virtual void reset() = 0;
    virtual void feed(int32_t token_id, std::vector<ParsedStreamDelta>* out_deltas) = 0;
    virtual void flush(std::vector<ParsedStreamDelta>* out_deltas) = 0;
};

class JsonSchemaGrammar {
public:
    virtual ~JsonSchemaGrammar() = default;

    static Status compile(const Tokenizer& tokenizer,
                          std::string_view json_schema,
                          std::unique_ptr<JsonSchemaGrammar>* out);

    virtual void compute_allowed_mask(uint32_t* out_bitset, size_t num_words) const = 0;
    virtual void advance(int32_t token_id) = 0;
    virtual bool is_terminated() const noexcept = 0;
};

} // namespace stator
