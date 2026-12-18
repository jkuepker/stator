// src/tokenizer/tiktoken_loader.cpp — `Tokenizer::load` dispatch + Inkling2 `InklingTiktokenO200k` backend.
//
// Loader logic moved verbatim from v0.18.0 `src/tokenizer/tiktoken.cpp` (HF AutoTokenizer token-for-token):
//   - Loads `tiktoken/tokenizer.model` + `tokenizer_config.json` (fast path), with fallback to `tokenizer.json`.
//   - Splits the ordinary BPE ranks from the special tokens listed in `added_tokens_decoder` (Inkling-2-Mini:
//     BPE ranks followed by 60 control tokens); no auto-BOS/EOS.
//   - BPE + o200k pre-tokenizer come from the family-agnostic `bpe_core` / `pretok_o200k`.
// Inkling-specific: this is the ONLY tokenizer backend file allowed to know Inkling's vocab layout.

#include "bpe_core.hpp"
#include "inkling2_specials.hpp"
#include "tokenizer_internal.hpp"

#include <simdjson.h>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace stator {
namespace {

namespace fs = std::filesystem;

class InklingTiktokenTokenizer final : public Tokenizer, public detail::VocabFastView {
public:
    // ---- Tokenizer ----
    TokenizerKind          kind() const noexcept override { return TokenizerKind::InklingTiktokenO200k; }
    uint32_t               vocab_size_real() const noexcept override { return core_.vocab_size(); }
    const SpecialTokenIds& special_ids() const noexcept override { return special_ids_; }
    int32_t                eos_token_id() const noexcept override { return eos_id_; }
    int32_t                pad_token_id() const noexcept override { return pad_id_; }

    Status encode(std::string_view text,
                  bool allow_special,
                  std::vector<int32_t>* out_ids) const override {
        if (!out_ids) {
            return Status::Err(ErrorCode::InvalidArgument, "out_ids is null");
        }
        out_ids->clear();
        if (text.empty()) return Status::Ok();

        out_ids->reserve(text.size() / 3 + 8);
        if (!allow_special || !core_.has_specials()) {
            core_.encode_ordinary(text, &bpe::o200k_next_pretoken_end, out_ids);
        } else {
            core_.encode_with_specials(text, &bpe::o200k_next_pretoken_end, out_ids);
        }
        return Status::Ok();
    }

    std::string decode(const int32_t* ids, size_t count, bool skip_special) const override {
        return core_.decode(ids, count, skip_special);
    }

    std::string token_piece(int32_t token_id) const override {
        return std::string(core_.raw_token_bytes(token_id));
    }

    std::optional<int32_t> special_token_id(std::string_view literal) const override {
        return core_.special_id(literal);
    }

    // ---- VocabFastView ----
    uint32_t         num_bpe_tokens() const noexcept override { return core_.num_bpe_tokens(); }
    std::string_view raw_token_bytes(int32_t id) const noexcept override { return core_.raw_token_bytes(id); }
    bool             is_special_token(int32_t id) const noexcept override { return core_.is_special(id); }
    std::span<const int32_t> grammar_terminator_ids() const noexcept override { return grammar_terminators_; }

    Status load_from_dir(const std::string& tokenizer_dir) {
        fs::path root(tokenizer_dir);
        fs::path model_path;
        fs::path tok_json_path;
        fs::path cfg_path;

        if (fs::is_regular_file(root)) {
            if (root.filename() == "tokenizer.model") {
                model_path = root;
                cfg_path = root.parent_path().parent_path() / "tokenizer_config.json";
                if (!fs::exists(cfg_path)) {
                    cfg_path = root.parent_path() / "tokenizer_config.json";
                }
            } else if (root.filename() == "tokenizer.json") {
                tok_json_path = root;
                cfg_path = root.parent_path() / "tokenizer_config.json";
            } else {
                return Status::Err(ErrorCode::InvalidArgument,
                                   "Unsupported tokenizer file path: " + tokenizer_dir);
            }
        } else {
            fs::path cand_model = root / "tiktoken" / "tokenizer.model";
            if (fs::exists(cand_model)) {
                model_path = cand_model;
            } else if (fs::exists(root / "tokenizer.model")) {
                model_path = root / "tokenizer.model";
            }
            if (fs::exists(root / "tokenizer.json")) {
                tok_json_path = root / "tokenizer.json";
            }
            if (fs::exists(root / "tokenizer_config.json")) {
                cfg_path = root / "tokenizer_config.json";
            }
        }

        // First read tokenizer_config.json if present to collect exact special token map + eos/pad.
        std::unordered_map<int32_t, std::string> cfg_specials;
        std::string eos_str;
        std::string pad_str;
        if (!cfg_path.empty() && fs::exists(cfg_path)) {
            Status st = parse_tokenizer_config(cfg_path.string(), &cfg_specials, &eos_str, &pad_str);
            if (!st.ok()) return st;
        }

        std::unordered_map<std::string, int32_t> special_str_to_id;
        Status st = Status::Ok();
        if (!model_path.empty()) {
            st = load_tiktoken_model(model_path.string(), cfg_specials, &special_str_to_id);
        } else if (!tok_json_path.empty()) {
            st = load_tokenizer_json(tok_json_path.string(), cfg_specials, &special_str_to_id);
        } else {
            return Status::Err(ErrorCode::IoError,
                               "Neither tiktoken/tokenizer.model nor tokenizer.json found in: " +
                                   tokenizer_dir);
        }
        if (!st.ok()) return st;

        // Resolve EOS / PAD IDs from tokenizer_config.json strings if present, else by Inkling literal.
        eos_id_ = -1;
        pad_id_ = -1;
        if (eos_str.empty()) eos_str = std::string(inkling2_tok::kLitEos);
        if (pad_str.empty()) pad_str = std::string(inkling2_tok::kLitPad);
        if (!eos_str.empty()) {
            if (auto it = special_str_to_id.find(eos_str); it != special_str_to_id.end()) {
                eos_id_ = it->second;
            }
        }
        if (!pad_str.empty()) {
            if (auto it = special_str_to_id.find(pad_str); it != special_str_to_id.end()) {
                pad_id_ = it->second;
            }
        }

        core_.build(special_str_to_id);
        resolve_special_ids();
        return Status::Ok();
    }

private:
    // Fill the family-agnostic SpecialTokenIds view + grammar terminators from the loaded literals.
    void resolve_special_ids() {
        inkling2_tok::ControlIds c;
        (void)inkling2_tok::resolve_control_ids(*this, &c, /*require_all=*/false);

        special_ids_ = SpecialTokenIds{};
        special_ids_.bos = -1;  // Inkling never prepends BOS
        special_ids_.eos = eos_id_;
        special_ids_.pad = pad_id_;
        special_ids_.stop_ids = {eos_id_};  // EOS is the ONLY stop; <|end_message|> is a block delimiter
        // Turn boundaries (v0.18.0 `is_inkling_turn_boundary_token`): end_message, EOS, and the 4 role openers.
        for (int32_t id : {c.end_message, eos_id_, c.msg_user, c.msg_model, c.msg_system, c.msg_tool}) {
            if (id >= 0 && std::find(special_ids_.turn_boundary_ids.begin(),
                                     special_ids_.turn_boundary_ids.end(), id) ==
                               special_ids_.turn_boundary_ids.end()) {
                special_ids_.turn_boundary_ids.push_back(id);
            }
        }
        // JSON grammar terminators (v0.18.0): exactly {<|end_message|>, EOS}.
        grammar_terminators_.clear();
        for (int32_t id : {c.end_message, c.eos, eos_id_}) {
            if (id >= 0 && std::find(grammar_terminators_.begin(), grammar_terminators_.end(), id) ==
                               grammar_terminators_.end()) {
                grammar_terminators_.push_back(id);
            }
        }
    }

    Status parse_tokenizer_config(const std::string& path,
                                  std::unordered_map<int32_t, std::string>* specials,
                                  std::string* eos_str,
                                  std::string* pad_str) {
        simdjson::dom::parser parser;
        simdjson::dom::element root;
        auto err = parser.load(path).get(root);
        if (err) {
            return Status::Err(ErrorCode::FormatError,
                               "Failed to parse tokenizer_config.json: " +
                                   std::string(simdjson::error_message(err)));
        }
        std::string_view sv;
        if (root["eos_token"].get_string().get(sv) == simdjson::SUCCESS) {
            *eos_str = std::string(sv);
        }
        if (root["pad_token"].get_string().get(sv) == simdjson::SUCCESS) {
            *pad_str = std::string(sv);
        }
        simdjson::dom::object added;
        if (root["added_tokens_decoder"].get_object().get(added) == simdjson::SUCCESS) {
            for (auto field : added) {
                int32_t id = 0;
                try {
                    id = std::stoi(std::string(field.key));
                } catch (...) {
                    continue;
                }
                simdjson::dom::object obj;
                if (field.value.get_object().get(obj) != simdjson::SUCCESS) continue;
                std::string_view content;
                if (obj["content"].get_string().get(content) == simdjson::SUCCESS) {
                    (*specials)[id] = std::string(content);
                }
            }
        }
        return Status::Ok();
    }

    Status load_tiktoken_model(const std::string& path,
                               const std::unordered_map<int32_t, std::string>& cfg_specials,
                               std::unordered_map<std::string, int32_t>* special_str_to_id) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) {
            return Status::Err(ErrorCode::IoError, "Failed to open " + path);
        }

        // Reserve conservatively for Inkling-2-Mini (200,058 tokens, ~1.8 MB byte arena).
        core_.clear();
        core_.reserve_arena(2u * 1024u * 1024u);
        special_str_to_id->clear();

        struct RawTok {
            int32_t            id;
            bpe::BpeCore::Slice slice;
        };
        std::vector<RawTok> raw_tokens;
        raw_tokens.reserve(256u * 1024u);

        std::string line;
        std::string decoded;
        int32_t max_id = -1;
        while (std::getline(ifs, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            size_t sp = line.find(' ');
            if (sp == std::string::npos) {
                return Status::Err(ErrorCode::FormatError, "Malformed tiktoken line in " + path);
            }
            std::string_view b64(line.data(), sp);
            int32_t rank = 0;
            try {
                rank = std::stoi(line.substr(sp + 1));
            } catch (...) {
                return Status::Err(ErrorCode::FormatError, "Invalid rank in " + path);
            }
            if (rank < 0) {
                return Status::Err(ErrorCode::FormatError, "Negative rank in " + path);
            }
            if (!bpe::decode_base64(b64, &decoded)) {
                return Status::Err(ErrorCode::FormatError, "Invalid base64 in " + path);
            }
            raw_tokens.push_back({rank, core_.append_to_arena(decoded)});
            if (rank > max_id) max_id = rank;
        }
        if (max_id < 0) {
            return Status::Err(ErrorCode::FormatError, "Empty tiktoken model: " + path);
        }

        for (const auto& [sid, _] : cfg_specials) {
            if (sid > max_id) max_id = sid;
        }

        const uint32_t vocab_size = static_cast<uint32_t>(max_id + 1);
        core_.resize_vocab(vocab_size);
        for (const auto& rt : raw_tokens) {
            core_.set_token(rt.id, rt.slice);
        }

        // Split out special tokens!
        // If tokenizer_config.json provided added_tokens_decoder, use it verbatim;
        // otherwise split out every `<|...|>` control literal.
        if (!cfg_specials.empty()) {
            for (const auto& [sid, content] : cfg_specials) {
                if (sid < 0 || static_cast<uint32_t>(sid) >= vocab_size) continue;
                core_.set_special(sid, true);
                // Ensure slice holds the exact special string even if absent from tokenizer.model.
                if (core_.raw_token_bytes(sid).empty() && !content.empty()) {
                    core_.set_token(sid, core_.append_to_arena(content));
                }
                (*special_str_to_id)[content] = sid;
            }
        } else {
            // No tokenizer_config.json: every `<|...|>` control literal in tokenizer.model is a special
            // (Inkling-2-Mini: exactly its 60 control tokens after the BPE ranks).
            for (uint32_t id = 0; id < vocab_size; ++id) {
                std::string_view sv = core_.raw_token_bytes(static_cast<int32_t>(id));
                if (!inkling2_tok::is_control_literal(sv)) continue;
                core_.set_special(static_cast<int32_t>(id), true);
                (*special_str_to_id)[std::string(sv)] = static_cast<int32_t>(id);
            }
        }
        return Status::Ok();
    }

    Status load_tokenizer_json(const std::string& path,
                               const std::unordered_map<int32_t, std::string>& cfg_specials,
                               std::unordered_map<std::string, int32_t>* special_str_to_id) {
        simdjson::dom::parser parser;
        simdjson::dom::element root;
        auto err = parser.load(path).get(root);
        if (err) {
            return Status::Err(ErrorCode::FormatError,
                               "Failed to parse tokenizer.json: " +
                                   std::string(simdjson::error_message(err)));
        }

        core_.clear();
        core_.reserve_arena(2u * 1024u * 1024u);
        special_str_to_id->clear();

        struct RawTok {
            int32_t             id;
            bpe::BpeCore::Slice slice;
            bool                special;
        };
        std::vector<RawTok> raw_tokens;
        raw_tokens.reserve(256u * 1024u);
        int32_t max_id = -1;

        simdjson::dom::object vocab;
        if (root["model"]["vocab"].get_object().get(vocab) != simdjson::SUCCESS) {
            return Status::Err(ErrorCode::FormatError, "Missing model.vocab in " + path);
        }
        std::string raw_bytes;
        for (auto field : vocab) {
            int64_t tid = 0;
            if (field.value.get_int64().get(tid) != simdjson::SUCCESS || tid < 0) continue;
            if (!bpe::unmap_gpt2_byte_level(field.key, &raw_bytes)) {
                return Status::Err(ErrorCode::FormatError, "Invalid byte-level vocab symbol in " + path);
            }
            raw_tokens.push_back({static_cast<int32_t>(tid), core_.append_to_arena(raw_bytes), false});
            if (static_cast<int32_t>(tid) > max_id) max_id = static_cast<int32_t>(tid);
        }

        simdjson::dom::array added;
        if (root["added_tokens"].get_array().get(added) == simdjson::SUCCESS) {
            for (simdjson::dom::element el : added) {
                int64_t tid = 0;
                std::string_view content;
                if (el["id"].get_int64().get(tid) != simdjson::SUCCESS || tid < 0) continue;
                if (el["content"].get_string().get(content) != simdjson::SUCCESS) continue;
                raw_tokens.push_back({static_cast<int32_t>(tid), core_.append_to_arena(content), true});
                (*special_str_to_id)[std::string(content)] = static_cast<int32_t>(tid);
                if (static_cast<int32_t>(tid) > max_id) max_id = static_cast<int32_t>(tid);
            }
        }

        for (const auto& [sid, content] : cfg_specials) {
            if (sid > max_id) max_id = sid;
            if (special_str_to_id->find(content) == special_str_to_id->end()) {
                raw_tokens.push_back({sid, core_.append_to_arena(content), true});
                (*special_str_to_id)[content] = sid;
            }
        }

        if (max_id < 0) {
            return Status::Err(ErrorCode::FormatError, "Empty tokenizer.json: " + path);
        }

        core_.resize_vocab(static_cast<uint32_t>(max_id + 1));
        for (const auto& rt : raw_tokens) {
            core_.set_token(rt.id, rt.slice);
            if (rt.special) core_.set_special(rt.id, true);
        }
        return Status::Ok();
    }

    bpe::BpeCore             core_;
    SpecialTokenIds          special_ids_;
    std::vector<int32_t>     grammar_terminators_;
    int32_t                  eos_id_ = -1;
    int32_t                  pad_id_ = -1;
};

} // namespace

Status load_inkling2_tokenizer(const std::string& tokenizer_dir, std::unique_ptr<Tokenizer>* out) {
    if (!out) {
        return Status::Err(ErrorCode::InvalidArgument, "load_inkling2_tokenizer out pointer is null");
    }
    auto tok = std::make_unique<InklingTiktokenTokenizer>();
    Status st = tok->load_from_dir(tokenizer_dir);
    if (!st.ok()) return st;
    *out = std::move(tok);
    return Status::Ok();
}

Status Tokenizer::load(const TokenizerLoadSpec& spec, std::unique_ptr<Tokenizer>* out) {
    if (!out) {
        return Status::Err(ErrorCode::InvalidArgument, "Tokenizer::load out pointer is null");
    }
    switch (spec.kind) {
        case TokenizerKind::InklingTiktokenO200k:
            return load_inkling2_tokenizer(spec.dir, out);
        case TokenizerKind::Qwen4Tiktoken:
        case TokenizerKind::Qwen4HfTokenizerJson:
            return load_qwen4_tokenizer(spec.kind, spec.dir, out);
        case TokenizerKind::DeepSeekV41HfJson:
            return load_deepseek_v41_tokenizer(spec.dir, out);
        case TokenizerKind::MuseGlimmerHfJson:
            return Status::Err(ErrorCode::Unsupported, "MuseGlimmer tokenizer not yet wired");
        case TokenizerKind::Unknown:
            break;
    }
    return Status::Err(ErrorCode::InvalidArgument,
                       "Tokenizer::load requires a known TokenizerKind (got Unknown)");
}

} // namespace stator
