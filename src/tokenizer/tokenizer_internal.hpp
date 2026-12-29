#pragma once

// src/tokenizer/tokenizer_internal.hpp — Re-exports `armature`'s public tokenizer factories
// and JSON/UTF-8 helpers into `namespace stator` for model backends and contract tests.

#include "stator/tokenizer.hpp"
#include "armature/tokenizer.hpp"

#include <cstddef>
#include <memory>
#include <string>
#include <string_view>

namespace armature {
namespace bpe {
size_t o200k_next_pretoken_end(std::string_view text, size_t pos) noexcept;
size_t qwen4_next_pretoken_end(std::string_view text, size_t pos) noexcept;
size_t dsv41_next_pretoken_end(std::string_view text, size_t pos) noexcept;
bool   decode_base64(std::string_view in, std::string* out);
bool   unmap_gpt2_byte_level(std::string_view utf8_sym, std::string* out);
} // namespace bpe
namespace dsv41_tok {}
namespace muse_glimmer_tok {}
namespace nemochonk_tok {}
namespace qwen4_tok {}
namespace inkling2_tok {}
} // namespace armature

namespace stator {

namespace bpe              = armature::bpe;
namespace dsv41_tok        = armature::dsv41_tok;
namespace muse_glimmer_tok = armature::muse_glimmer_tok;
namespace nemochonk_tok    = armature::nemochonk_tok;
namespace qwen4_tok        = armature::qwen4_tok;
namespace inkling2_tok     = armature::inkling2_tok;

using armature::load_inkling2_tokenizer;
using armature::create_inkling2_chat_template;
using armature::create_inkling2_reasoning_parser;

using armature::load_qwen4_tokenizer;
inline Status load_qwen4_tokenizer(TokenizerKind kind,
                                   const std::string& path,
                                   std::unique_ptr<Tokenizer>* out,
                                   bool require_canonical_vocab = true) {
    return armature::load_qwen4_tokenizer(tokenizer_kind_name(kind), path, out, require_canonical_vocab);
}
using armature::create_qwen4_chat_template;
using armature::create_qwen4_reasoning_parser;

using armature::load_deepseek_v41_tokenizer;
using armature::create_deepseek_v41_chat_template;
using armature::create_deepseek_v41_reasoning_parser;

using armature::load_muse_glimmer_tokenizer;
using armature::create_muse_glimmer_chat_template;
using armature::create_muse_glimmer_reasoning_parser;

using armature::load_nemochonk_tokenizer;
using armature::load_nemochonk_tokenizer_from_json;
using armature::create_nemochonk_chat_template;
using armature::create_nemochonk_reasoning_parser;

namespace detail {
using armature::detail::format_python_float;
using armature::detail::append_json_string;
using armature::detail::sanitize_utf8;
using armature::detail::drain_utf8_buffer;
using armature::detail::canonicalize_json;
using armature::detail::canonicalize_tool_args_json;
using armature::detail::ByteFeedable;
using armature::detail::VocabFastView;
} // namespace detail

} // namespace stator
