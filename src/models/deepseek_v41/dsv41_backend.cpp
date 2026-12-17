// src/models/deepseek_v41/dsv41_backend.cpp — DeepSeek-V4.1-Flash-1214 `ModelBackend` (family glue: defaults, KV
// geometry, engine / tokenizer / chat-template / reasoning-parser factories). `stator::deepseek_v41::backend()` is linked
// by `src/models/registry.cpp`.
//
// The chat-template renderer and reasoning parser are owned by the tokenizer lane (`tok-dsml`), which declares
// `create_deepseek_v41_chat_template` / `create_deepseek_v41_reasoning_parser` in src/tokenizer/tokenizer_internal.hpp
// (on `main`). That header is included AND their exact declarations are repeated below (an identical redeclaration),
// so this TU compiles both on a branch whose tokenizer_internal.hpp predates `tok-dsml` and after the merge.

#include "dsv41_config.hpp"
#include "dsv41_constants.hpp"
#include "dsv41_graph.hpp"
#include "dsv41_kv_state.hpp"

#include "stator/engine.hpp"
#include "stator/format.hpp"
#include "stator/kv_cache.hpp"
#include "stator/model_registry.hpp"
#include "stator/tokenizer.hpp"
#include "tokenizer/tokenizer_internal.hpp"  // create_deepseek_v41_chat_template / create_deepseek_v41_reasoning_parser

#include <algorithm>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

namespace stator {

// Tokenizer lane (`tok-dsml`): src/tokenizer/tokenizer_internal.hpp.
Status create_deepseek_v41_chat_template(const Tokenizer& tokenizer,
                                         std::unique_ptr<ChatTemplateRenderer>* out);
std::unique_ptr<ReasoningStreamParser> create_deepseek_v41_reasoning_parser(
    const Tokenizer& tokenizer, bool starts_in_reasoning);

} // namespace stator

namespace stator::deepseek_v41 {

namespace {

constexpr uint32_t bit(SpecMode m) noexcept { return 1u << static_cast<uint32_t>(m); }
constexpr uint32_t bit(KVDtype d) noexcept { return 1u << static_cast<uint32_t>(d); }

Status check_family(const BundleInfo& info, const char* what) {
    if (info.family != ModelFamily::DeepSeekV41) {
        return Status::Err(ErrorCode::InvalidArgument,
                           std::string("deepseek_v41::") + what + ": bundle family is not deepseek_v41");
    }
    return Status::Ok();
}

#define DS41B_CHECK_FAMILY(info, what)                           \
    do {                                                         \
        Status _fs = check_family((info), (what));               \
        if (!_fs.ok()) return _fs;                               \
    } while (0)

// Config of the bundle (the 1214 geometry for bare BundleInfo values without metadata, e.g. registry tests).
Dsv41Config bundle_config(const BundleInfo& info, bool* parsed) {
    Dsv41Config c;
    *parsed = !info.json_meta.empty() && parse_dsv41_config(info, &c).ok();
    if (!*parsed) c = make_dsv41_1214_config();
    return c;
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

class DeepSeekV41Backend final : public ModelBackend {
public:
    ModelFamily      family() const noexcept override { return ModelFamily::DeepSeekV41; }
    std::string_view family_name() const noexcept override { return "deepseek_v41"; }

    Status defaults(const BundleInfo& info, ModelDefaults* out) const override {
        if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "deepseek_v41::defaults: null out pointer");
        DS41B_CHECK_FAMILY(info, "defaults");
        bool parsed = false;
        const Dsv41Config c = bundle_config(info, &parsed);
        ModelDefaults d;
        d.served_model_name = "DeepSeek-V4.1-Flash-1214";
        const std::filesystem::path dir = bundle_dir(info);
        if (!dir.empty()) {
            d.tokenizer_dir_candidates.push_back((dir / "tokenizer").string());
            d.tokenizer_dir_candidates.push_back(dir.string());
            d.tokenizer_dir_candidates.push_back(dir.parent_path().string());
        }
        d.default_spec = SpecMode::DSpark;
        d.supported_spec_mask = bit(SpecMode::Off) | bit(SpecMode::SuffixOnly) | bit(SpecMode::DSpark);
        d.default_kv_dtype = KVDtype::FP8_E4M3;
        // The 584 B KV record is fixed (FP8 E4M3 NoPE tiles + BF16 RoPE); BF16 is accepted as an alias of it.
        d.supported_kv_mask = bit(KVDtype::FP8_E4M3) | bit(KVDtype::BF16);
        d.default_max_model_len = kMaxPositionEmb;  // 1048576
        d.max_model_len_cap = std::max<uint32_t>(c.max_position_embeddings, 1u);
        d.default_prefill_chunk = 4096;
        d.default_busy_chunk = 256;
        // Full-model per-slot state at the default context (SWA rings + compressed KV / index keys + carries + DSpark
        // rings + CED stash); the server divides it by tp_size (the latent KV is replicated, so this is a lower bound).
        d.per_slot_wired_state_bytes =
            dsv41_slot_state_bytes(c, std::min<uint32_t>(d.default_max_model_len, d.max_model_len_cap),
                                   c.dspark_present()) *
            std::max<uint64_t>(1u, c.tp_size);
        *out = std::move(d);
        return Status::Ok();
    }

    Status kv_geometry_spec(const BundleInfo& info, const EngineConfig& cfg, KVGeometrySpec* out) const override {
        if (out == nullptr) {
            return Status::Err(ErrorCode::InvalidArgument, "deepseek_v41::kv_geometry_spec: null out pointer");
        }
        DS41B_CHECK_FAMILY(info, "kv_geometry_spec");
        bool parsed = false;
        const Dsv41Config c = bundle_config(info, &parsed);
        if (parsed && (cfg.tp_size != 1u || c.tp_size != 1u)) {
            const Status ts = check_dsv41_tp(c, cfg.tp_size, cfg.tp_rank);
            if (!ts.ok()) return ts;
        }
        // Compressed-KV geometry: one latent 512-dim K = V row per compressed position and kv-source layer (replicated
        // on every rank), a 128-token SWA hot tail, 128-dim lightning-indexer keys at the encoder ratio.
        KVGeometrySpec s{};
        s.num_full_layers = std::max<uint32_t>(1u, c.num_kv_sources());
        s.num_kv_heads = c.num_kv_heads;
        s.head_dim = c.head_dim;
        s.sink_anchor_tokens = 0;
        s.hot_tail_tokens = c.sliding_window;
        s.index_key_dim = c.index_head_dim;
        uint32_t ratio = 0;
        for (int32_t r : c.kv_source_ratio) ratio = std::max<uint32_t>(ratio, static_cast<uint32_t>(r));
        s.index_compress_ratio = std::max<uint32_t>(1u, ratio);
        *out = s;
        return Status::Ok();
    }

    Status create_engine(const EngineConfig& cfg, const BundleInfo& info, std::unique_ptr<Engine>* out) const override {
        if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "deepseek_v41::create_engine: null out pointer");
        out->reset();
        if (info.family != ModelFamily::DeepSeekV41 || info.format_version != kFormatVersionV2) {
            return Status::Err(ErrorCode::Unsupported,
                               "deepseek_v41::create_engine: requires a DeepSeekV41 v2 bundle (STATOR01 format_version 2)");
        }
        // Fail fast on a TP request the pre-sharded bundle cannot serve, BEFORE touching CUDA.
        Dsv41Config c;
        Status st = parse_dsv41_config(info, &c);
        if (!st.ok()) return st;
        st = check_dsv41_tp(c, cfg.tp_size, cfg.tp_rank);
        if (!st.ok()) return st;
        std::unique_ptr<DeepSeekV41Engine> e;
        st = DeepSeekV41Engine::create(cfg, info, &e);
        if (!st.ok()) return st;
        *out = std::move(e);
        return Status::Ok();
    }

    Status create_tokenizer(const std::string& tokenizer_dir, const BundleInfo& info,
                            std::unique_ptr<Tokenizer>* out) const override {
        if (out == nullptr) {
            return Status::Err(ErrorCode::InvalidArgument, "deepseek_v41::create_tokenizer: null out pointer");
        }
        out->reset();
        DS41B_CHECK_FAMILY(info, "create_tokenizer");
        if (info.tokenizer_kind != TokenizerKind::DeepSeekV41HfJson && info.tokenizer_kind != TokenizerKind::Unknown) {
            return Status::Err(ErrorCode::FormatError,
                               "deepseek_v41::create_tokenizer: bundle tokenizer kind is not a DeepSeek-V4.1 tokenizer");
        }
        // Explicit directory first, then the bundle directory (tokenizer.json next to the bundle).
        std::string dir = tokenizer_dir;
        if (dir.empty()) {
            const std::filesystem::path bd = bundle_dir(info);
            dir = bd.empty() ? std::string(".") : bd.string();
        }
        TokenizerLoadSpec spec{};
        spec.kind = TokenizerKind::DeepSeekV41HfJson;
        spec.dir = dir;
        Status st = Tokenizer::load(spec, out);
        if (!st.ok() && st.code == ErrorCode::IoError && !tokenizer_dir.empty()) {
            const std::filesystem::path bd = bundle_dir(info);
            if (!bd.empty() && bd.string() != tokenizer_dir) {
                spec.dir = bd.string();
                const Status st2 = Tokenizer::load(spec, out);
                if (st2.ok() || st2.code != ErrorCode::IoError) return st2;
            }
        }
        return st;
    }

    Status create_chat_template(const Tokenizer& tok, const BundleInfo& info,
                                std::unique_ptr<ChatTemplateRenderer>* out) const override {
        if (out == nullptr) {
            return Status::Err(ErrorCode::InvalidArgument, "deepseek_v41::create_chat_template: null out pointer");
        }
        out->reset();
        DS41B_CHECK_FAMILY(info, "create_chat_template");
        return create_deepseek_v41_chat_template(tok, out);
    }

    std::unique_ptr<ReasoningStreamParser> create_reasoning_parser(const Tokenizer& tok,
                                                                   bool starts_in_reasoning) const override {
        return create_deepseek_v41_reasoning_parser(tok, starts_in_reasoning);
    }
};

} // namespace

const ModelBackend& backend() noexcept {
    static const DeepSeekV41Backend kBackend;
    return kBackend;
}

} // namespace stator::deepseek_v41
