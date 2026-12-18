// src/tokenizer/parsers/parser_factory.cpp — `ReasoningStreamParser::create` default factory.
//
// Selects the family parser by `tokenizer.kind()` (explicit switch, no self-registration). Unknown kinds get a
// family-agnostic pass-through parser: every non-special token streams on DeltaChannel::Content (UTF-8 buffered,
// never empty deltas); special / stop ids are swallowed.

#include "../tokenizer_internal.hpp"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace stator {
namespace {

class PassthroughContentParser final : public ReasoningStreamParser {
public:
    explicit PassthroughContentParser(const Tokenizer& tokenizer)
        : tokenizer_(tokenizer), fast_view_(dynamic_cast<const detail::VocabFastView*>(&tokenizer)) {}

    void reset() override { utf8_buf_.clear(); }

    void feed(int32_t token_id, std::vector<ParsedStreamDelta>* out_deltas) override {
        if (!out_deltas || is_special(token_id)) return;
        utf8_buf_.append(tokenizer_.token_piece(token_id));
        emit(detail::drain_utf8_buffer(&utf8_buf_, /*final_flush=*/false), out_deltas);
    }

    void flush(std::vector<ParsedStreamDelta>* out_deltas) override {
        if (!out_deltas) return;
        emit(detail::drain_utf8_buffer(&utf8_buf_, /*final_flush=*/true), out_deltas);
    }

private:
    bool is_special(int32_t token_id) const {
        const SpecialTokenIds& sp = tokenizer_.special_ids();
        if (token_id == sp.eos || token_id == sp.pad || token_id == sp.bos ||
            std::find(sp.stop_ids.begin(), sp.stop_ids.end(), token_id) != sp.stop_ids.end()) {
            return true;
        }
        if (fast_view_) return fast_view_->is_special_token(token_id);
        const std::string piece = tokenizer_.token_piece(token_id);
        if (piece.empty()) return false;
        std::optional<int32_t> sid = tokenizer_.special_token_id(piece);
        return sid.has_value() && *sid == token_id;
    }

    static void emit(std::string text, std::vector<ParsedStreamDelta>* out_deltas) {
        if (text.empty()) return;
        ParsedStreamDelta d;
        d.channel = DeltaChannel::Content;
        d.text = std::move(text);
        out_deltas->push_back(std::move(d));
    }

    const Tokenizer&             tokenizer_;
    const detail::VocabFastView* fast_view_ = nullptr;
    std::string                  utf8_buf_;
};

} // namespace

std::unique_ptr<ReasoningStreamParser> ReasoningStreamParser::create(const Tokenizer& tokenizer,
                                                                     bool starts_in_reasoning) {
    switch (tokenizer.kind()) {
        case TokenizerKind::InklingTiktokenO200k:
            return create_inkling2_reasoning_parser(tokenizer, starts_in_reasoning);
        case TokenizerKind::Qwen4Tiktoken:
        case TokenizerKind::Qwen4HfTokenizerJson:
            return create_qwen4_reasoning_parser(tokenizer, starts_in_reasoning);
        case TokenizerKind::DeepSeekV41HfJson:
            return create_deepseek_v41_reasoning_parser(tokenizer, starts_in_reasoning);
        case TokenizerKind::MuseGlimmerHfJson:
            return create_muse_glimmer_reasoning_parser(tokenizer, starts_in_reasoning);
        case TokenizerKind::Unknown:
            break;
    }
    return std::make_unique<PassthroughContentParser>(tokenizer);
}

} // namespace stator
