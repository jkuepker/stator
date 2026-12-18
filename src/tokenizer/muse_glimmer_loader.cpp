// src/tokenizer/muse_glimmer_loader.cpp — Muse-Glimmer-1.5 byte-level BPE backend from HF `tokenizer.json`
// (`TokenizerKind::MuseGlimmerHfJson`).
//
// `tokenizer.json` layout (contract §4, `glimmer_1_5`):
//   - `model.type == "BPE"`, `model.vocab` (GPT-2 byte-level symbols -> id; o200k-style ranks below 200000),
//     `model.merges` (`"a b"` strings or `["a", "b"]` pairs; both accepted), `model.ignore_merges = true`.
//   - `added_tokens`: control / reserved tokens from id 200000 up (vocabulary size 202048). Every added token is split
//     out of the BPE ranks (`BpeCore::set_special`) and matched by `encode(…, allow_special = true)`;
//     `allow_special = false` encodes the same text as plain BPE (what the chat template relies on for user data).
//   - `ignore_merges` semantics: HF first looks the whole pre-token up in the vocab and only merges on a miss.
//     `BpeCore::encode_piece` does exactly that (whole-piece hash lookup, then rank-merge with rank == id), so no extra
//     handling is needed here. The rank-merge step is equivalent to HF merge-priority BPE iff the merge list is
//     rank-consistent, which is validated at load: every merge's parts and target exist and merge targets are
//     NON-DECREASING in id (tiktoken-converted lists emit several merges per target, so equal targets are legal).
//     `model.merges` may be absent / empty when `ignore_merges` is true (the vocab alone then defines the ranks).
//   - The pre-tokenizer is `bpe::o200k_next_pretoken_end` (the `Split` regex + ByteLevel(use_regex=false)); the
//     post-processor's automatic `<|begin_of_text|>` is NOT applied: `encode` never adds BOS/EOS, the chat template
//     emits `<|begin_of_text|>` itself.
//
// SpecialTokenIds (by literal): bos `<|begin_of_text|>`, eos `<|end_of_text|>`, pad `<|finetune_right_pad|>`
// (`<|pad|>` alias accepted), stop ids {eos, eot}, think_* / tool_call_* = -1 (the parser is text-driven); turn
// boundaries {`<|start|>`, `<|eom|>`, `<|eot|>`, eos}; grammar terminators {eot, eos}. With
// `require_canonical_vocab` the vocabulary must be exactly 202048 ids, every control id must sit at its contract id and
// the DFlash-2 mask id (201818) must be an added token.

#include "bpe_core.hpp"
#include "muse_glimmer_specials.hpp"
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
namespace mg = muse_glimmer_tok;

class MuseGlimmerTokenizer final : public Tokenizer, public detail::VocabFastView {
public:
    MuseGlimmerTokenizer() : core_(std::make_unique<bpe::BpeCore>()) {}

    // ---- Tokenizer ----
    TokenizerKind          kind() const noexcept override { return TokenizerKind::MuseGlimmerHfJson; }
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
            core_->encode_with_specials(text, &bpe::o200k_next_pretoken_end, out_ids);
        } else {
            core_->encode_ordinary(text, &bpe::o200k_next_pretoken_end, out_ids);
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
        if (fs::is_directory(json_path, ec)) {
            const fs::path direct = json_path / "tokenizer.json";
            const fs::path nested = json_path / "tokenizer" / "tokenizer.json";
            json_path = fs::is_regular_file(direct, ec) ? direct : nested;
        }
        if (!fs::is_regular_file(json_path, ec)) {
            return Status::Err(ErrorCode::IoError, "Muse-Glimmer tokenizer.json not found at: " + path);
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
        std::string_view type;
        if (doc["model"].get(model) != simdjson::SUCCESS ||
            model["vocab"].get_object().get(vocab_obj) != simdjson::SUCCESS) {
            return Status::Err(ErrorCode::FormatError, "Missing model.vocab in " + src);
        }
        if (model["type"].get_string().get(type) == simdjson::SUCCESS && type != "BPE") {
            return Status::Err(ErrorCode::FormatError, "Muse-Glimmer tokenizer.json model.type must be BPE");
        }
        bool ignore_merges = false;
        bool im_val = false;
        if (model["ignore_merges"].get_bool().get(im_val) == simdjson::SUCCESS) {
            ignore_merges = im_val;
        }
        simdjson::dom::array merges_arr;
        const bool has_merges = model["merges"].get_array().get(merges_arr) == simdjson::SUCCESS;
        if (!has_merges && !ignore_merges) {
            return Status::Err(ErrorCode::FormatError, "Missing model.merges in " + src);
        }

        // 1. added_tokens (id -> literal); they win over any vocab entry with the same id.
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
        core_->reserve_arena(4u * 1024u * 1024u);
        std::vector<std::pair<int32_t, bpe::BpeCore::Slice>> ranks;
        ranks.reserve(210u * 1024u);
        std::unordered_map<std::string, int32_t> vocab;  // raw bytes -> id (merge validation)
        vocab.reserve(210u * 1024u);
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
        if (ranks.empty() || max_id < 0) return Status::Err(ErrorCode::FormatError, "Empty Muse-Glimmer vocabulary: " + src);

        // 3. Merge list: rank-consistency (HF merge priority == rank-merge BPE with rank = id).
        int32_t prev_target = -1;
        std::string left, right;
        if (has_merges) {
            for (simdjson::dom::element m : merges_arr) {
                std::string_view sv;
                simdjson::dom::array pair;
                std::string_view sa, sb;
                if (m.get_string().get(sv) == simdjson::SUCCESS) {
                    const size_t sp = sv.find(' ');
                    if (sp == std::string_view::npos || sp == 0 || sp + 1 >= sv.size() ||
                        sv.find(' ', sp + 1) != std::string_view::npos) {
                        return Status::Err(ErrorCode::FormatError, "Malformed merge '" + std::string(sv) + "' in " + src);
                    }
                    sa = sv.substr(0, sp);
                    sb = sv.substr(sp + 1);
                } else if (m.get_array().get(pair) == simdjson::SUCCESS && pair.size() == 2) {
                    if (pair.at(0).get_string().get(sa) != simdjson::SUCCESS ||
                        pair.at(1).get_string().get(sb) != simdjson::SUCCESS || sa.empty() || sb.empty()) {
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
                    return Status::Err(ErrorCode::FormatError, "Merge '" + std::string(sa) + " " + std::string(sb) +
                                                                   "' references a token outside the vocab");
                }
                if (it_t->second < prev_target) {  // equal targets are legal (several splits of one token)
                    return Status::Err(ErrorCode::Unsupported,
                                       "Merge list is not rank-ordered; not equivalent to rank-merge BPE (" + src + ")");
                }
                prev_target = it_t->second;
            }
        }

        const uint32_t vocab_size = static_cast<uint32_t>(max_id) + 1u;
        if (require_canonical_vocab && vocab_size != mg::kCanonicalVocabSize) {
            return Status::Err(ErrorCode::FormatError,
                               "unexpected Muse-Glimmer vocabulary size " + std::to_string(vocab_size) + " (expected " +
                                   std::to_string(mg::kCanonicalVocabSize) + "): " + src);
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
        return resolve_special_ids(src, require_canonical_vocab);
    }

private:
    Status resolve_special_ids(const std::string& src, bool require_canonical_vocab) {
        mg::ControlIds c;
        if (Status st = mg::resolve_control_ids(*this, &c, /*require_all=*/true); !st.ok()) {
            return Status::Err(ErrorCode::FormatError, st.message + " (" + src + ")");
        }
        if (require_canonical_vocab) {
            if (Status st = mg::validate_canonical_ids(c); !st.ok()) {
                return Status::Err(st.code, st.message + " (" + src + ")");
            }
            if (!core_->is_special(mg::kIdDflashMask)) {
                return Status::Err(ErrorCode::FormatError,
                                   "Muse-Glimmer DFlash-2 mask id " + std::to_string(mg::kIdDflashMask) +
                                       " is not an added token (" + src + ")");
            }
        }
        special_ids_ = SpecialTokenIds{};
        special_ids_.bos = c.bos;
        special_ids_.eos = c.eos;
        special_ids_.pad = c.pad;
        special_ids_.stop_ids = {c.eos, c.eot};
        special_ids_.turn_boundary_ids = {c.start, c.eom, c.eot, c.eos};
        grammar_terminators_ = {c.eot, c.eos};
        return Status::Ok();
    }

    std::unique_ptr<bpe::BpeCore> core_;  // heap: BpeCore embeds a 256 KiB pair table
    SpecialTokenIds               special_ids_;
    std::vector<int32_t>          grammar_terminators_;
};

} // namespace

Status load_muse_glimmer_tokenizer(const std::string& path,
                                   std::unique_ptr<Tokenizer>* out,
                                   bool require_canonical_vocab) {
    if (!out) return Status::Err(ErrorCode::InvalidArgument, "load_muse_glimmer_tokenizer out pointer is null");
    auto tok = std::make_unique<MuseGlimmerTokenizer>();
    if (Status st = tok->load(path, require_canonical_vocab); !st.ok()) return st;
    *out = std::move(tok);
    return Status::Ok();
}

} // namespace stator
