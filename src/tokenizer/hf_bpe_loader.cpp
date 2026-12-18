// src/tokenizer/hf_bpe_loader.cpp — Qwen4 tokenizer backends (roadmap §7.2, contract §9.1–§9.2):
//
//   - `TokenizerKind::Qwen4Tiktoken` (canonical): `tiktoken.model` (`<base64> <rank>` lines, 248,044 BPE ranks) +
//     `tokenizer_config.json` `added_tokens_decoder`. Exactly `tokenization_qwen4.Qwen4Tokenizer`: ids
//     [n_base, n_base + 276) are ALL specials, named from `added_tokens_decoder` or `<|reserved_token_{id}|>`
//     (including the fim/repo ids HF marks `special: false` — tiktoken treats every one as a special token).
//   - `TokenizerKind::Qwen4HfTokenizerJson` (compatibility): GPT-2 byte-level BPE from `tokenizer.json`
//     (`model.vocab` + `model.merges` + `added_tokens`) or `vocab.json` + `merges.txt` (+ sibling
//     `tokenizer_config.json`). Vocab symbols are unmapped through `bytes_to_unicode` back to raw bytes. The merge
//     list is validated at load to be rank-consistent (every merge's parts and target exist; merge targets have
//     strictly increasing ids), under which HF merge-priority BPE with `ignore_merges` (whole pre-token lookup
//     first) and tiktoken rank-merge BPE (rank == id) coincide — so both loaders share `bpe_core`.
//
// Both use the hand-written Qwen4 pre-tokenizer (`pretok_qwen4.cpp`); no auto-BOS/EOS. Special-literal semantics
// follow tiktoken: `encode(…, allow_special = false)` == `encode(…, disallowed_special=())` (literals are plain
// BPE); `allow_special = true` == `allowed_special="all"` (earliest match; no two Qwen4 literals share a prefix).
//
// SpecialTokenIds (resolved by literal, never by number): bos = eos = pad = `<|endoftext|>`; stop ids
// {`<|im_end|>`, `<|endoftext|>`} (generation_config order); think / tool_call delimiters; turn boundaries
// {`<|im_start|>`, `<|im_end|>`, `<|endoftext|>`}; grammar terminators {`<|im_end|>`, `<|endoftext|>`}.

#include "bpe_core.hpp"
#include "qwen4_specials.hpp"
#include "tokenizer_internal.hpp"

#include <simdjson.h>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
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

Status parse_added_tokens_decoder(const fs::path& cfg_path, std::unordered_map<int32_t, std::string>* specials) {
    simdjson::dom::parser parser;
    simdjson::dom::element root;
    if (auto err = parser.load(cfg_path.string()).get(root); err) {
        return Status::Err(ErrorCode::FormatError, "Failed to parse " + cfg_path.string() + ": " +
                                                       std::string(simdjson::error_message(err)));
    }
    simdjson::dom::object added;
    if (root["added_tokens_decoder"].get_object().get(added) != simdjson::SUCCESS) return Status::Ok();
    for (auto field : added) {
        const std::string key(field.key);
        if (key.empty() || key.size() > 9 || key.find_first_not_of("0123456789") != std::string::npos) continue;
        const int64_t id = std::stoll(key);
        simdjson::dom::object obj;
        std::string_view content;
        if (field.value.get_object().get(obj) != simdjson::SUCCESS) continue;
        if (obj["content"].get_string().get(content) != simdjson::SUCCESS) continue;
        (*specials)[static_cast<int32_t>(id)] = std::string(content);
    }
    return Status::Ok();
}

class Qwen4Tokenizer final : public Tokenizer, public detail::VocabFastView {
public:
    explicit Qwen4Tokenizer(TokenizerKind kind) : kind_(kind), core_(std::make_unique<bpe::BpeCore>()) {}

    // ---- Tokenizer ----
    TokenizerKind          kind() const noexcept override { return kind_; }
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
            core_->encode_with_specials(text, &bpe::qwen4_next_pretoken_end, out_ids);
        } else {
            core_->encode_ordinary(text, &bpe::qwen4_next_pretoken_end, out_ids);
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
    Status load_tiktoken(const std::string& path, bool require_canonical_vocab) {
        const fs::path root(path);
        std::error_code ec;
        fs::path model_path;
        if (fs::is_regular_file(root, ec)) {
            model_path = root;
        } else if (fs::is_regular_file(root / "tiktoken.model", ec)) {
            model_path = root / "tiktoken.model";
        } else {
            return Status::Err(ErrorCode::IoError, "Qwen4 tiktoken.model not found at: " + path);
        }
        std::unordered_map<int32_t, std::string> cfg_specials;
        const fs::path cfg_path = model_path.parent_path() / "tokenizer_config.json";
        if (fs::is_regular_file(cfg_path, ec)) {
            if (Status st = parse_added_tokens_decoder(cfg_path, &cfg_specials); !st.ok()) return st;
        }

        std::ifstream ifs(model_path, std::ios::binary);
        if (!ifs) return Status::Err(ErrorCode::IoError, "Failed to open " + model_path.string());
        core_->clear();
        core_->reserve_arena(3u * 1024u * 1024u);
        std::vector<std::pair<int32_t, bpe::BpeCore::Slice>> ranks;
        ranks.reserve(256u * 1024u);
        std::string line;
        std::string decoded;
        while (std::getline(ifs, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            const size_t sp = line.find(' ');
            if (sp == std::string::npos || sp + 1 >= line.size() ||
                line.find_first_not_of("0123456789", sp + 1) != std::string::npos || line.size() - sp - 1 > 9) {
                return Status::Err(ErrorCode::FormatError, "Malformed tiktoken line in " + model_path.string());
            }
            if (!bpe::decode_base64(std::string_view(line.data(), sp), &decoded) || decoded.empty()) {
                return Status::Err(ErrorCode::FormatError, "Invalid base64 token in " + model_path.string());
            }
            const int32_t rank = static_cast<int32_t>(std::stol(line.substr(sp + 1)));
            ranks.emplace_back(rank, core_->append_to_arena(decoded));
        }
        return finish_load(std::move(ranks), cfg_specials, require_canonical_vocab, model_path.string());
    }

    Status load_hf(const std::string& path, bool require_canonical_vocab) {
        const fs::path root(path);
        std::error_code ec;
        fs::path tok_json, vocab_json;
        auto pick_dir = [&](const fs::path& d) -> bool {
            if (fs::is_regular_file(d / "tokenizer.json", ec)) {
                tok_json = d / "tokenizer.json";
                return true;
            }
            if (fs::is_regular_file(d / "vocab.json", ec) && fs::is_regular_file(d / "merges.txt", ec)) {
                vocab_json = d / "vocab.json";
                return true;
            }
            return false;
        };
        if (fs::is_regular_file(root, ec)) {
            if (root.filename() == "vocab.json") {
                vocab_json = root;
            } else {
                tok_json = root;
            }
        } else if (!pick_dir(root) && !pick_dir(root / "tokenizer-compat")) {
            return Status::Err(ErrorCode::IoError,
                               "Qwen4 tokenizer.json / vocab.json + merges.txt not found at: " + path);
        }
        const fs::path src = tok_json.empty() ? vocab_json : tok_json;
        std::unordered_map<int32_t, std::string> cfg_specials;
        const fs::path cfg_path = src.parent_path() / "tokenizer_config.json";
        if (fs::is_regular_file(cfg_path, ec)) {
            if (Status st = parse_added_tokens_decoder(cfg_path, &cfg_specials); !st.ok()) return st;
        }

        core_->clear();
        core_->reserve_arena(3u * 1024u * 1024u);
        std::vector<std::pair<int32_t, bpe::BpeCore::Slice>> ranks;
        ranks.reserve(256u * 1024u);
        std::unordered_map<std::string, int32_t> vocab;  // raw bytes -> id (merge validation)
        vocab.reserve(256u * 1024u);
        std::vector<std::string> merges;

        simdjson::dom::parser parser;
        simdjson::dom::element doc;
        if (auto err = parser.load(src.string()).get(doc); err) {
            return Status::Err(ErrorCode::FormatError, "Failed to parse " + src.string() + ": " +
                                                           std::string(simdjson::error_message(err)));
        }
        simdjson::dom::object vocab_obj;
        if (!tok_json.empty()) {
            simdjson::dom::element model;
            std::string_view type;
            if (doc["model"].get(model) != simdjson::SUCCESS || model["vocab"].get_object().get(vocab_obj) != simdjson::SUCCESS) {
                return Status::Err(ErrorCode::FormatError, "Missing model.vocab in " + src.string());
            }
            if (model["type"].get_string().get(type) == simdjson::SUCCESS && type != "BPE") {
                return Status::Err(ErrorCode::FormatError, "Qwen4 tokenizer.json model.type must be BPE");
            }
            simdjson::dom::array merges_arr;
            if (model["merges"].get_array().get(merges_arr) != simdjson::SUCCESS) {
                return Status::Err(ErrorCode::FormatError, "Missing model.merges in " + src.string());
            }
            for (simdjson::dom::element m : merges_arr) {
                std::string_view sv;
                simdjson::dom::array pair;
                if (m.get_string().get(sv) == simdjson::SUCCESS) {
                    merges.emplace_back(sv);
                } else if (m.get_array().get(pair) == simdjson::SUCCESS && pair.size() == 2) {
                    std::string_view a, b;
                    if (pair.at(0).get_string().get(a) != simdjson::SUCCESS ||
                        pair.at(1).get_string().get(b) != simdjson::SUCCESS) {
                        return Status::Err(ErrorCode::FormatError, "Invalid merge entry in " + src.string());
                    }
                    merges.push_back(std::string(a) + " " + std::string(b));
                } else {
                    return Status::Err(ErrorCode::FormatError, "Invalid merge entry in " + src.string());
                }
            }
            simdjson::dom::array added;
            if (doc["added_tokens"].get_array().get(added) == simdjson::SUCCESS) {
                for (simdjson::dom::element el : added) {
                    int64_t tid = -1;
                    std::string_view content;
                    if (el["id"].get_int64().get(tid) != simdjson::SUCCESS || tid < 0 || tid > INT32_MAX) continue;
                    if (el["content"].get_string().get(content) != simdjson::SUCCESS) continue;
                    cfg_specials.emplace(static_cast<int32_t>(tid), std::string(content));  // config wins
                }
            }
        } else {
            if (doc.get_object().get(vocab_obj) != simdjson::SUCCESS) {
                return Status::Err(ErrorCode::FormatError, "vocab.json must be a JSON object: " + src.string());
            }
            const fs::path merges_path = src.parent_path() / "merges.txt";
            std::ifstream mf(merges_path, std::ios::binary);
            if (!mf) return Status::Err(ErrorCode::IoError, "Failed to open " + merges_path.string());
            std::string line;
            bool first = true;
            while (std::getline(mf, line)) {
                if (!line.empty() && line.back() == '\r') line.pop_back();
                if (first && line.rfind("#version", 0) == 0) {
                    first = false;
                    continue;
                }
                first = false;
                if (!line.empty()) merges.push_back(line);
            }
        }

        std::string raw;
        for (auto field : vocab_obj) {
            int64_t tid = -1;
            if (field.value.get_int64().get(tid) != simdjson::SUCCESS || tid < 0 || tid > INT32_MAX) {
                return Status::Err(ErrorCode::FormatError, "Invalid vocab id in " + src.string());
            }
            if (!bpe::unmap_gpt2_byte_level(field.key, &raw) || raw.empty()) {
                return Status::Err(ErrorCode::FormatError, "Invalid byte-level vocab symbol in " + src.string());
            }
            if (!vocab.emplace(raw, static_cast<int32_t>(tid)).second) {
                return Status::Err(ErrorCode::FormatError, "Duplicate vocab bytes in " + src.string());
            }
            ranks.emplace_back(static_cast<int32_t>(tid), core_->append_to_arena(raw));
        }

        // Rank-consistency of the merge list (see file header): HF merge priority == tiktoken rank order.
        int32_t prev_target = -1;
        std::string left, right;
        for (const std::string& m : merges) {
            const size_t sp = m.find(' ');
            if (sp == std::string::npos || sp == 0 || sp + 1 >= m.size() || m.find(' ', sp + 1) != std::string::npos ||
                !bpe::unmap_gpt2_byte_level(std::string_view(m).substr(0, sp), &left) ||
                !bpe::unmap_gpt2_byte_level(std::string_view(m).substr(sp + 1), &right)) {
                return Status::Err(ErrorCode::FormatError, "Malformed merge '" + m + "' in " + src.string());
            }
            const auto it_t = vocab.find(left + right);
            if (vocab.find(left) == vocab.end() || vocab.find(right) == vocab.end() || it_t == vocab.end()) {
                return Status::Err(ErrorCode::FormatError, "Merge '" + m + "' references a token outside the vocab");
            }
            if (it_t->second <= prev_target) {
                return Status::Err(ErrorCode::Unsupported,
                                   "Merge list is not rank-ordered (merge '" + m +
                                       "'); not equivalent to tiktoken rank BPE");
            }
            prev_target = it_t->second;
        }
        return finish_load(std::move(ranks), cfg_specials, require_canonical_vocab, src.string());
    }

private:
    Status finish_load(std::vector<std::pair<int32_t, bpe::BpeCore::Slice>> ranks,
                       const std::unordered_map<int32_t, std::string>& cfg_specials,
                       bool require_canonical_vocab,
                       const std::string& src) {
        if (ranks.empty()) return Status::Err(ErrorCode::FormatError, "Empty Qwen4 vocabulary: " + src);
        // tiktoken requires dense ranks 0..n_base-1 (`Qwen4Tokenizer.init_xgrammar` asserts contiguity).
        std::sort(ranks.begin(), ranks.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        for (size_t i = 0; i < ranks.size(); ++i) {
            if (ranks[i].first != static_cast<int32_t>(i)) {
                return Status::Err(ErrorCode::FormatError,
                                   "Qwen4 BPE ranks must be dense and unique (0..n-1): " + src);
            }
        }
        const uint32_t n_base = static_cast<uint32_t>(ranks.size());
        const uint32_t vocab_size = n_base + qwen4_tok::kNumReservedSpecialTokens;
        if (require_canonical_vocab && vocab_size != qwen4_tok::kCanonicalVocabSize) {
            return Status::Err(ErrorCode::FormatError,
                               "unexpected Qwen4 vocabulary size " + std::to_string(vocab_size) + " (expected " +
                                   std::to_string(qwen4_tok::kCanonicalVocabSize) + "): " + src);
        }
        for (const auto& [sid, content] : cfg_specials) {
            if (sid >= 0 && static_cast<uint32_t>(sid) < n_base) {
                return Status::Err(ErrorCode::FormatError,
                                   "Qwen4 added token id " + std::to_string(sid) + " overlaps the BPE ranks: " + src);
            }
        }

        core_->resize_vocab(vocab_size);
        for (const auto& [id, slice] : ranks) core_->set_token(id, slice);
        std::unordered_map<std::string, int32_t> special_str_to_id;
        special_str_to_id.reserve(qwen4_tok::kNumReservedSpecialTokens);
        for (uint32_t id = n_base; id < vocab_size; ++id) {
            const auto it = cfg_specials.find(static_cast<int32_t>(id));
            std::string lit = (it != cfg_specials.end() && !it->second.empty()) ? it->second
                                                                                 : qwen4_tok::reserved_literal(id);
            if (!special_str_to_id.emplace(lit, static_cast<int32_t>(id)).second) {
                return Status::Err(ErrorCode::FormatError, "Duplicate Qwen4 special literal " + lit + ": " + src);
            }
            core_->set_token(static_cast<int32_t>(id), core_->append_to_arena(lit));
            core_->set_special(static_cast<int32_t>(id), true);
        }
        core_->build(special_str_to_id);
        return resolve_special_ids(src);
    }

    Status resolve_special_ids(const std::string& src) {
        qwen4_tok::ControlIds c;
        if (Status st = qwen4_tok::resolve_control_ids(*this, &c, /*require_all=*/true); !st.ok()) {
            return Status::Err(ErrorCode::FormatError, st.message + " (" + src + ")");
        }
        special_ids_ = SpecialTokenIds{};
        // `bos_token_id == eos_token_id == pad_token_id == <|endoftext|>` (config.json / PLE-EOS); no BOS is ever
        // prepended (`add_bos_token = false`, `bos_token = null`).
        special_ids_.bos = c.endoftext;
        special_ids_.eos = c.endoftext;
        special_ids_.pad = c.endoftext;
        special_ids_.stop_ids = {c.im_end, c.endoftext};  // generation_config.json eos_token_id order
        special_ids_.think_begin = c.think_begin;
        special_ids_.think_end = c.think_end;
        special_ids_.tool_call_begin = c.tool_call_begin;
        special_ids_.tool_call_end = c.tool_call_end;
        special_ids_.turn_boundary_ids = {c.im_start, c.im_end, c.endoftext};
        grammar_terminators_ = {c.im_end, c.endoftext};
        return Status::Ok();
    }

    TokenizerKind                  kind_;
    std::unique_ptr<bpe::BpeCore>  core_;  // heap: BpeCore embeds a 256 KiB pair table
    SpecialTokenIds                special_ids_;
    std::vector<int32_t>           grammar_terminators_;
};

} // namespace

Status load_qwen4_tokenizer(TokenizerKind kind,
                            const std::string& path,
                            std::unique_ptr<Tokenizer>* out,
                            bool require_canonical_vocab) {
    if (!out) return Status::Err(ErrorCode::InvalidArgument, "load_qwen4_tokenizer out pointer is null");
    auto tok = std::make_unique<Qwen4Tokenizer>(kind);
    Status st = Status::Ok();
    switch (kind) {
        case TokenizerKind::Qwen4Tiktoken:
            st = tok->load_tiktoken(path, require_canonical_vocab);
            break;
        case TokenizerKind::Qwen4HfTokenizerJson:
            st = tok->load_hf(path, require_canonical_vocab);
            break;
        case TokenizerKind::InklingTiktokenO200k:
        case TokenizerKind::DeepSeekV41HfJson:
        case TokenizerKind::MuseGlimmerHfJson:
        case TokenizerKind::Unknown:
            return Status::Err(ErrorCode::InvalidArgument, "load_qwen4_tokenizer requires a Qwen4 TokenizerKind");
    }
    if (!st.ok()) return st;
    *out = std::move(tok);
    return Status::Ok();
}

} // namespace stator
