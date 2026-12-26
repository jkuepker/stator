#pragma once

// include/stator/tokenizer.hpp — Multi-backend native C++20 tokenizer, chat-template renderer,
// reasoning/tool parser, and JSON-Schema grammar contract (provided by `armature::tokenizer`).

#include "armature/tokenizer.hpp"
#include "stator/format.hpp"
#include "stator/types.hpp"

#include <string>
#include <string_view>

namespace stator {

using ToolCallSpec          = armature::ToolCallSpec;
using ChatMessage           = armature::ChatMessage;
using ToolDeclaration       = armature::ToolDeclaration;
using SpecialTokenIds       = armature::SpecialTokenIds;
using TokenizerLoadSpec     = armature::TokenizerLoadSpec;
using Tokenizer             = armature::Tokenizer;
using ChatRenderOptions     = armature::ChatRenderOptions;
using ChatTemplateRenderer  = armature::ChatTemplateRenderer;
using DeltaChannel          = armature::DeltaChannel;
using ParsedStreamDelta     = armature::ParsedStreamDelta;
using ReasoningStreamParser = armature::StreamDeltaParser;
using StreamDeltaParser     = armature::StreamDeltaParser;
using JsonSchemaGrammar     = armature::JsonSchemaGrammar;

inline std::string tokenizer_kind_name(TokenizerKind kind) {
    switch (kind) {
        case TokenizerKind::InklingTiktokenO200k: return std::string(armature::tokenizers::kTiktokenO200k);
        case TokenizerKind::Qwen4Tiktoken:        return std::string(armature::tokenizers::kTiktokenQwen4);
        case TokenizerKind::Qwen4HfTokenizerJson: return std::string(armature::tokenizers::kHfBpeQwen4);
        case TokenizerKind::DeepSeekV41HfJson:    return std::string(armature::tokenizers::kHfBpeDeepSeekV41);
        case TokenizerKind::MuseGlimmerHfJson:    return std::string(armature::tokenizers::kHfBpeMuseGlimmer);
        case TokenizerKind::NemoChonkTekken:      return std::string(armature::tokenizers::kHfBpeNemoChonk);
        case TokenizerKind::Unknown:              return {};
    }
    return {};
}

inline TokenizerKind tokenizer_kind_from_name(std::string_view name) noexcept {
    if (name == armature::tokenizers::kTiktokenO200k)    return TokenizerKind::InklingTiktokenO200k;
    if (name == armature::tokenizers::kTiktokenQwen4)    return TokenizerKind::Qwen4Tiktoken;
    if (name == armature::tokenizers::kHfBpeQwen4)       return TokenizerKind::Qwen4HfTokenizerJson;
    if (name == armature::tokenizers::kHfBpeDeepSeekV41) return TokenizerKind::DeepSeekV41HfJson;
    if (name == armature::tokenizers::kHfBpeMuseGlimmer) return TokenizerKind::MuseGlimmerHfJson;
    if (name == armature::tokenizers::kHfBpeNemoChonk)   return TokenizerKind::NemoChonkTekken;
    return TokenizerKind::Unknown;
}

} // namespace stator
