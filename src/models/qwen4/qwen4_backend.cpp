// src/models/qwen4/qwen4_backend.cpp — Qwen4 `ModelBackend` (family glue: defaults, KV geometry, engine / tokenizer /
// chat-template / reasoning-parser factories). `stator::qwen4::backend()` is linked by `src/models/registry.cpp`.
//
// Everything except the chat-template renderer goes through the frozen public API (`Tokenizer::load`,
// `ReasoningStreamParser::create`). The renderer has no public factory; it is owned by the tokenizer lane and reached
// through ONE weak symbol (see `create_qwen4_chat_template` below) so this TU links with or without that lane.

#include "qwen4_config.hpp"
#include "qwen4_constants.hpp"
#include "qwen4_graph.hpp"
#include "qwen4_mtp_opt.hpp"
#include "kernels/qw4_graph_ctrl.cuh"

#include "stator/engine.hpp"
#include "stator/format.hpp"
#include "stator/kv_cache.hpp"
#include "stator/model_registry.hpp"
#include "stator/tokenizer.hpp"

#include "tokenizer/tokenizer_internal.hpp" // load_qwen4_tokenizer / create_qwen4_chat_template / create_qwen4_reasoning_parser

#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <system_error>

namespace stator::qwen4 {

namespace {

constexpr uint32_t bit(SpecMode m) noexcept { return 1u << static_cast<uint32_t>(m); }
constexpr uint32_t bit(KVDtype d) noexcept { return 1u << static_cast<uint32_t>(d); }

Status check_family(const BundleInfo& info, const char* what) {
    if (info.family != ModelFamily::Qwen4) {
        return Status::Err(ErrorCode::InvalidArgument, std::string("qwen4::") + what + ": bundle family is not qwen4");
    }
    return Status::Ok();
}

#define Q4_CHECK_FAMILY(info, what)                              \
    do {                                                         \
        Status _fs = check_family((info), (what));               \
        if (!_fs.ok()) return _fs;                               \
    } while (0)

// Supported tensor parallelism: TP = 1, or TP = 2 with rank 0 | 1 and whole KV heads per rank (qwen4_tp.hpp).
Status check_tp(const EngineConfig& cfg, uint32_t num_kv_heads) {
    if (cfg.tp_size != 1u && cfg.tp_size != 2u) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "qwen4: tp_size must be 1 or 2 (got " + std::to_string(cfg.tp_size) + ")");
    }
    if (cfg.tp_rank >= cfg.tp_size) {
        return Status::Err(ErrorCode::InvalidArgument, "qwen4: tp_rank " + std::to_string(cfg.tp_rank) +
                                                           " must be < tp_size " + std::to_string(cfg.tp_size));
    }
    if (num_kv_heads == 0u || (num_kv_heads % cfg.tp_size) != 0u) {
        return Status::Err(ErrorCode::InvalidArgument, "qwen4: num_kv_heads " + std::to_string(num_kv_heads) +
                                                           " is not divisible by tp_size " +
                                                           std::to_string(cfg.tp_size) + " (KV heads cannot be split)");
    }
    return Status::Ok();
}

// Bundle directory (the bundle may be a file or a directory).
std::filesystem::path bundle_dir(const BundleInfo& info) {
    namespace fs = std::filesystem;
    if (info.path.empty()) return fs::path();
    std::error_code ec;
    const fs::path p(info.path);
    if (fs::is_directory(p, ec)) return p;
    return p.parent_path();
}

class Qwen4Backend final : public ModelBackend {
public:
    ModelFamily      family() const noexcept override { return ModelFamily::Qwen4; }
    std::string_view family_name() const noexcept override { return "qwen4"; }

    Status defaults(const BundleInfo& info, ModelDefaults* out) const override {
        if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "qwen4::defaults: null out pointer");
        Q4_CHECK_FAMILY(info, "defaults");
        ModelDefaults d;
        d.served_model_name = "qwen4-35b-a3b";
        const std::filesystem::path dir = bundle_dir(info);
        if (!dir.empty()) {
            d.tokenizer_dir_candidates.push_back((dir / "tokenizer").string());
            d.tokenizer_dir_candidates.push_back(dir.string());
        }
        d.default_spec = SpecMode::Off;
        d.supported_spec_mask = bit(SpecMode::Off) | bit(SpecMode::SuffixOnly) | bit(SpecMode::Mtp) | bit(SpecMode::DFlash) |
                                bit(SpecMode::SoloSpec);
        d.default_kv_dtype = KVDtype::BF16;
        d.supported_kv_mask = bit(KVDtype::BF16);
        d.default_max_model_len = 65536;
        d.max_model_len_cap = 1048576;
        d.default_prefill_chunk =
            qw4_env_flag_set("STATOR_NO_V10_CHUNK2048")
                ? 1024u
                : (qw4_env_flag_set("STATOR_NO_V16_CHUNK4096")
                       ? 2048u
                       : (qw4_env_flag_set("STATOR_NO_V19_CHUNK8192") ? 4096u : kMaxPassRows)); // multiple of 64
        d.default_busy_chunk = qw4_env_flag_set(kBusyTuneDisableEnv) ? kQ4R2LegacyBusyChunk : kQ4R3DefaultBusyChunk;
        d.per_slot_wired_state_bytes = kLegacyPerSlotWiredBudget;
        *out = std::move(d);
        return Status::Ok();
    }

    Status kv_geometry_spec(const BundleInfo& info, const EngineConfig& cfg, KVGeometrySpec* out) const override {
        if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "qwen4::kv_geometry_spec: null out pointer");
        Q4_CHECK_FAMILY(info, "kv_geometry_spec");
        KVGeometrySpec s{};
        // Config-driven when the bundle carries a parseable Qwen4 config; the 35B-A3B shape otherwise (tiny fixtures and
        // bare BundleInfo values used by registry tests).
        Qwen4Config mc;
        if (!info.json_meta.empty() && parse_qwen4_config(info, &mc).ok()) {
            s.num_full_layers = mc.num_full();
            s.num_kv_heads = mc.num_kv_heads;
            s.head_dim = mc.head_dim;
        } else {
            s.num_full_layers = static_cast<uint32_t>(k35bFullLayers);
            s.num_kv_heads = k35bKvHeads;
            s.head_dim = k35bHeadDim;
        }
        s.sink_anchor_tokens = 0;
        s.hot_tail_tokens = 0;
        s.index_key_dim = kQsaDim;
        s.index_compress_ratio = kQsaRatio;
        if (cfg.spec.mode == SpecMode::Mtp) s.num_full_layers += 1; // mtp.layers.0 owns one extra KV plane (plane index num_full())
        // Tensor parallelism (qwen4_tp.hpp): each rank keeps Hkv / tp_size whole KV heads (35B, TP = 2: one per rank).
        if (cfg.tp_size > 1u) {
            const Status ts = check_tp(cfg, s.num_kv_heads);
            if (!ts.ok()) return ts;
            s.num_kv_heads /= cfg.tp_size;
        }
        *out = s;
        return Status::Ok();
    }

    Status create_engine(const EngineConfig& cfg, const BundleInfo& info, std::unique_ptr<Engine>* out) const override {
        if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "qwen4::create_engine: null out pointer");
        out->reset();
        // Reject anything that is not a Qwen4 v2 bundle BEFORE touching CUDA.
        if (info.family != ModelFamily::Qwen4 || info.format_version != kFormatVersionV2) {
            return Status::Err(ErrorCode::Unsupported,
                               "qwen4::create_engine: requires a Qwen4 v2 bundle (STATOR01 / DYNAMO01 format_version 2)");
        }
        // Fail fast on an invalid TP request BEFORE touching CUDA / streaming the wired slab.
        if (cfg.tp_size != 1u) {
            Qwen4Config mc;
            const bool parsed = !info.json_meta.empty() && parse_qwen4_config(info, &mc).ok();
            const Status ts = check_tp(cfg, parsed ? mc.num_kv_heads : k35bKvHeads);
            if (!ts.ok()) return ts;
        }
        std::unique_ptr<Qwen4Engine> e;
        const Status st = Qwen4Engine::create(cfg, info, &e);
        if (!st.ok()) return st;
        *out = std::move(e);
        return Status::Ok();
    }

    Status create_tokenizer(const std::string& tokenizer_dir, const BundleInfo& info,
                            std::unique_ptr<Tokenizer>* out) const override {
        if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "qwen4::create_tokenizer: null out pointer");
        out->reset();
        Q4_CHECK_FAMILY(info, "create_tokenizer");
        if (info.tokenizer_kind != TokenizerKind::Qwen4Tiktoken && info.tokenizer_kind != TokenizerKind::Qwen4HfTokenizerJson) {
            return Status::Err(ErrorCode::FormatError, "qwen4::create_tokenizer: bundle tokenizer kind is not a Qwen4 tokenizer");
        }
        // The reference tokenizer hard-asserts its canonical vocabulary size; only the real 35B config is held to it
        // (synthetic tiny fixtures are not). Unparseable / missing config metadata => canonical (strict).
        Qwen4Config mc;
        const bool canonical = !(parse_qwen4_config(info, &mc).ok() && !mc.is_35b);
        Status st = load_qwen4_tokenizer(info.tokenizer_kind, tokenizer_dir, out, canonical);
        if (!st.ok() && st.code == ErrorCode::IoError) {
            const TokenizerKind alt = (info.tokenizer_kind == TokenizerKind::Qwen4Tiktoken)
                                          ? TokenizerKind::Qwen4HfTokenizerJson
                                          : TokenizerKind::Qwen4Tiktoken;
            Status st2 = load_qwen4_tokenizer(alt, tokenizer_dir, out, canonical);
            if (st2.ok() || st2.code != ErrorCode::IoError) return st2;
        }
        return st;
    }

    Status create_chat_template(const Tokenizer& tok, const BundleInfo& info,
                                std::unique_ptr<ChatTemplateRenderer>* out) const override {
        if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "qwen4::create_chat_template: null out pointer");
        out->reset();
        Q4_CHECK_FAMILY(info, "create_chat_template");
        return create_qwen4_chat_template(tok, out);
    }

    std::unique_ptr<ReasoningStreamParser> create_reasoning_parser(const Tokenizer& tok,
                                                                   bool starts_in_reasoning) const override {
        return create_qwen4_reasoning_parser(tok, starts_in_reasoning);
    }
};

} // namespace

const ModelBackend& backend() noexcept {
    static const Qwen4Backend kBackend;
    return kBackend;
}

} // namespace stator::qwen4
