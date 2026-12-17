// src/tokenizer/deepseek_v41_loader.cpp — DeepSeek-V4.1 byte-level BPE backend from HF `tokenizer.json`
// (`TokenizerKind::DeepSeekV41HfJson`).
//
// `tokenizer.json` layout (verified on the shipped DeepSeek-V4.1-Flash-1214 checkpoint):
//   - `model.type == "BPE"`, `model.vocab` (GPT-2 byte-level symbols -> id; 128,000 entries, ids 0..127999),
//     `model.merges` (127,741 entries, either `"a b"` strings or `["a", "b"]` pairs; both are accepted),
//     no `ignore_merges`, `byte_fallback = false`, empty normalizer.
//   - `added_tokens`: 1,283 entries — ids 0..2 (bos / eos / pad, which ALSO occupy vocab slots under their literal
//     text) and 128000..129279. HF recognises every added token while encoding, whether or not `special` is set
//     (`<｜User｜>`, `<think>`, `｜DSML｜`, ... are `special: false`), so every added token is split out of the BPE ranks
//     (`BpeCore::set_special`) and matched by `encode(…, allow_special = true)`; `allow_special = false` encodes the
//     same text as plain BPE (== `encoding.py::tokenize_prompt`'s literal tokenizer).
//   - The merge list is validated at load to be rank-consistent (every merge's parts and target exist and merge
//     targets have strictly increasing ids), under which HF merge-priority BPE and the shared rank-merge BPE core
//     coincide (rank == id).
//
// Pre-tokenization is the hand-written scanner in `pretok_deepseek_v41.cpp`. `encode` never adds BOS/EOS
// (`add_bos_token = false`); the chat template emits `<｜begin▁of▁sentence｜>` itself.
//
// SpecialTokenIds (by literal): bos = `<｜begin▁of▁sentence｜>`, eos = `<｜end▁of▁sentence｜>`, pad = eos (the shipped
// `tokenizer_config.json` pad_token), stop ids {eos}, think delimiters `<think>` / `</think>`; DSML has no single
// delimiter token so tool_call_begin / tool_call_end stay -1 (the parser is text-driven); turn boundaries
// {`<｜User｜>`, `<｜Assistant｜>`, `<｜System｜>`, eos}; grammar terminators {eos}.

#include "bpe_core.hpp"
#include "deepseek_v41_specials.hpp"
#include "tokenizer_internal.hpp"

#include <simdjson.h>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace stator {
namespace {

namespace fs = std::filesystem;

class DeepSeekV41Tokenizer final : public Tokenizer, public detail::VocabFastView {
public:
    DeepSeekV41Tokenizer() : core_(std::make_unique<bpe::BpeCore>()) {}

    // ---- Tokenizer ----
    TokenizerKind          kind() const noexcept override { return TokenizerKind::DeepSeekV41HfJson; }
    uint32_t               vocab_size_real() const noexcept override { return core_->vocab_size(); }
    const SpecialTokenIds& special_ids() const noexcept override { return special_ids_; }
    int32_t                eos_token_id() const noexcept override { return special_ids_.eos; }
    int32_t                pad_token_id() const noexcept override { return special_ids_.pad; }

    Status encode(std::string_view text, bool allow_special, std::vector<int32_t>* out_ids) const override {
        if (!out_ids) return Status::Err(ErrorCode::InvalidArgument, "out_ids is null");
        out_ids->clear();
        if (text.empty()) return Status::Ok();
        out_ids->reserve(text.size() / 3 + 8);
        if (allow_special) {
            core_->encode_with_specials(text, &bpe::dsv41_next_pretoken_end, out_ids);
        } else {
            core_->encode_ordinary(text, &bpe::dsv41_next_pretoken_end, out_ids);
        }
        return Status::Ok();
    }

    std::string decode(const int32_t* ids, size_t count, bool skip_special) const override {
        if (!ids || count == 0) return {};
        return core_->decode(ids, count, skip_special);
    }

    std::string token_piece(int32_t token_id) const override { return std::string(core_->raw_token_bytes(token_id)); }

    std::optional<int32_t> special_token_id(std::string_view literal) const override {
        return core_->special_id(literal);
    }

    // ---- VocabFastView ----
    uint32_t         num_bpe_tokens() const noexcept override { return core_->num_bpe_tokens(); }
    std::string_view raw_token_bytes(int32_t id) const noexcept override { return core_->raw_token_bytes(id); }
    bool             is_special_token(int32_t id) const noexcept override { return core_->is_special(id); }
    std::span<const int32_t> grammar_terminator_ids() const noexcept override { return grammar_terminators_; }

    // ---- Loading ----
    Status load(const std::string& path, bool require_canonical_vocab) {
        std::error_code ec;
        fs::path json_path(path);
        if (fs::is_directory(json_path, ec)) json_path /= "tokenizer.json";
        if (!fs::is_regular_file(json_path, ec)) {
            return Status::Err(ErrorCode::IoError, "DeepSeek-V4.1 tokenizer.json not found at: " + path);
        }
        const std::string src = json_path.string();

        simdjson::dom::parser parser;
        simdjson::dom::element doc;
        if (auto err = parser.load(src).get(doc); err) {
            return Status::Err(ErrorCode::FormatError,
                               "Failed to parse " + src + ": " + std::string(simdjson::error_message(err)));
        }
        simdjson::dom::element model;
        simdjson::dom::object vocab_obj;
        simdjson::dom::array merges_arr;
        std::string_view type;
        if (doc["model"].get(model) != simdjson::SUCCESS || model["vocab"].get_object().get(vocab_obj) != simdjson::SUCCESS) {
            return Status::Err(ErrorCode::FormatError, "Missing model.vocab in " + src);
        }
        if (model["type"].get_string().get(type) == simdjson::SUCCESS && type != "BPE") {
            return Status::Err(ErrorCode::FormatError, "DeepSeek-V4.1 tokenizer.json model.type must be BPE");
        }
        if (model["merges"].get_array().get(merges_arr) != simdjson::SUCCESS) {
            return Status::Err(ErrorCode::FormatError, "Missing model.merges in " + src);
        }

        // 1. added_tokens (id -> literal); they win over any vocab entry with the same id (ids 0..2).
        std::unordered_map<int32_t, std::string> added;
        simdjson::dom::array added_arr;
        if (doc["added_tokens"].get_array().get(added_arr) == simdjson::SUCCESS) {
            for (simdjson::dom::element el : added_arr) {
                int64_t tid = -1;
                std::string_view content;
                if (el["id"].get_int64().get(tid) != simdjson::SUCCESS || tid < 0 || tid > INT32_MAX ||
                    el["content"].get_string().get(content) != simdjson::SUCCESS || content.empty()) {
                    return Status::Err(ErrorCode::FormatError, "Invalid added_tokens entry in " + src);
                }
                if (!added.emplace(static_cast<int32_t>(tid), std::string(content)).second) {
                    return Status::Err(ErrorCode::FormatError, "Duplicate added token id in " + src);
                }
            }
        }

        // 2. BPE vocabulary.
        core_->clear();
        core_->reserve_arena(2u * 1024u * 1024u);
        std::vector<std::pair<int32_t, bpe::BpeCore::Slice>> ranks;
        ranks.reserve(130u * 1024u);
        std::unordered_map<std::string, int32_t> vocab;  // raw bytes -> id (merge validation)
        vocab.reserve(130u * 1024u);
        int32_t max_id = -1;
        std::string raw;
        for (auto field : vocab_obj) {
            int64_t tid = -1;
            if (field.value.get_int64().get(tid) != simdjson::SUCCESS || tid < 0 || tid > INT32_MAX) {
                return Status::Err(ErrorCode::FormatError, "Invalid vocab id in " + src);
            }
            const int32_t id = static_cast<int32_t>(tid);
            max_id = std::max(max_id, id);
            if (added.count(id) != 0) continue;  // slot is owned by an added token
            if (!bpe::unmap_gpt2_byte_level(field.key, &raw) || raw.empty()) {
                return Status::Err(ErrorCode::FormatError, "Invalid byte-level vocab symbol in " + src);
            }
            if (!vocab.emplace(raw, id).second) {
                return Status::Err(ErrorCode::FormatError, "Duplicate vocab bytes in " + src);
            }
            ranks.emplace_back(id, core_->append_to_arena(raw));
        }
        for (const auto& [id, lit] : added) max_id = std::max(max_id, id);
        if (ranks.empty() || max_id < 0) return Status::Err(ErrorCode::FormatError, "Empty DeepSeek-V4.1 vocabulary: " + src);

        // 3. Merge list: rank-consistency (HF merge priority == rank-merge BPE with rank = id).
        int32_t prev_target = -1;
        std::string left, right;
        for (simdjson::dom::element m : merges_arr) {
            std::string_view sv;
            simdjson::dom::array pair;
            std::string_view sa, sb;
            if (m.get_string().get(sv) == simdjson::SUCCESS) {
                const size_t sp = sv.find(' ');
                if (sp == std::string_view::npos || sp == 0 || sp + 1 >= sv.size() || sv.find(' ', sp + 1) != std::string_view::npos) {
                    return Status::Err(ErrorCode::FormatError, "Malformed merge '" + std::string(sv) + "' in " + src);
                }
                sa = sv.substr(0, sp);
                sb = sv.substr(sp + 1);
            } else if (m.get_array().get(pair) == simdjson::SUCCESS && pair.size() == 2) {
                if (pair.at(0).get_string().get(sa) != simdjson::SUCCESS || pair.at(1).get_string().get(sb) != simdjson::SUCCESS ||
                    sa.empty() || sb.empty()) {
                    return Status::Err(ErrorCode::FormatError, "Invalid merge entry in " + src);
                }
            } else {
                return Status::Err(ErrorCode::FormatError, "Invalid merge entry in " + src);
            }
            if (!bpe::unmap_gpt2_byte_level(sa, &left) || !bpe::unmap_gpt2_byte_level(sb, &right)) {
                return Status::Err(ErrorCode::FormatError, "Malformed merge symbol in " + src);
            }
            const auto it_l = vocab.find(left);
            const auto it_r = vocab.find(right);
            const auto it_t = vocab.find(left + right);
            if (it_l == vocab.end() || it_r == vocab.end() || it_t == vocab.end()) {
                return Status::Err(ErrorCode::FormatError,
                                   "Merge '" + std::string(sa) + " " + std::string(sb) + "' references a token outside the vocab");
            }
            if (it_t->second <= prev_target) {
                return Status::Err(ErrorCode::Unsupported,
                                   "Merge list is not rank-ordered; not equivalent to rank-merge BPE (" + src + ")");
            }
            prev_target = it_t->second;
        }

        const uint32_t vocab_size = static_cast<uint32_t>(max_id) + 1u;
        if (require_canonical_vocab && vocab_size != dsv41_tok::kCanonicalVocabSize) {
            return Status::Err(ErrorCode::FormatError,
                               "unexpected DeepSeek-V4.1 vocabulary size " + std::to_string(vocab_size) + " (expected " +
                                   std::to_string(dsv41_tok::kCanonicalVocabSize) + "): " + src);
        }

        core_->resize_vocab(vocab_size);
        for (const auto& [id, slice] : ranks) core_->set_token(id, slice);
        std::unordered_map<std::string, int32_t> special_str_to_id;
        special_str_to_id.reserve(added.size());
        for (const auto& [id, lit] : added) {
            if (!special_str_to_id.emplace(lit, id).second) {
                return Status::Err(ErrorCode::FormatError, "Duplicate added token literal in " + src);
            }
            core_->set_token(id, core_->append_to_arena(lit));
            core_->set_special(id, true);
        }
        core_->build(special_str_to_id);
        return resolve_special_ids(src);
    }

private:
    Status resolve_special_ids(const std::string& src) {
        dsv41_tok::ControlIds c;
        if (Status st = dsv41_tok::resolve_control_ids(*this, &c, /*require_all=*/true); !st.ok()) {
            return Status::Err(ErrorCode::FormatError, st.message + " (" + src + ")");
        }
        special_ids_ = SpecialTokenIds{};
        special_ids_.bos = c.bos;
        special_ids_.eos = c.eos;
        special_ids_.pad = c.eos;  // tokenizer_config.json: pad_token == eos_token
        special_ids_.stop_ids = {c.eos};
        special_ids_.think_begin = c.think_begin;
        special_ids_.think_end = c.think_end;
        special_ids_.turn_boundary_ids = {c.user, c.assistant, c.system, c.eos};
        grammar_terminators_ = {c.eos};
        return Status::Ok();
    }

    std::unique_ptr<bpe::BpeCore> core_;  // heap: BpeCore embeds a 256 KiB pair table
    SpecialTokenIds               special_ids_;
    std::vector<int32_t>          grammar_terminators_;
};

} // namespace

Status load_deepseek_v41_tokenizer(const std::string& path,
                                   std::unique_ptr<Tokenizer>* out,
                                   bool require_canonical_vocab) {
    if (!out) return Status::Err(ErrorCode::InvalidArgument, "load_deepseek_v41_tokenizer out pointer is null");
    auto tok = std::make_unique<DeepSeekV41Tokenizer>();
    if (Status st = tok->load(path, require_canonical_vocab); !st.ok()) return st;
    *out = std::move(tok);
    return Status::Ok();
}

} // namespace stator
