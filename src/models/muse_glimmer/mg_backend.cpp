// src/models/muse_glimmer/mg_backend.cpp — Muse-Glimmer-1.5-30B-NVFP4 `ModelBackend` (family glue: defaults, KV geometry,
// engine / tokenizer / chat-template / reasoning-parser factories). `stator::muse_glimmer::backend()` is linked by
// `src/models/registry.cpp`.
//
// The tokenizer, chat-template renderer and reasoning / tool parser are owned by the tokenizer lane (`mg-tokenizer`),
// which exports the three functions below from src/tokenizer/ and declares them in src/tokenizer/tokenizer_internal.hpp.
// That declaration is not on this branch yet, so the exact signatures are repeated here (an identical redeclaration
// once the lane merges; ODR-safe). NOTE: until mg-tokenizer merges, binaries that pull this TU in (registry ->
// stator-serve / stator-bench / test_registry) fail to link with undefined references to these three symbols.

#include "mg_config.hpp"
#include "mg_constants.hpp"
#include "mg_graph.hpp"
#include "mg_kv_state.hpp"
#include "mg_weights.hpp"

#include "stator/engine.hpp"
#include "stator/format.hpp"
#include "stator/kv_cache.hpp"
#include "stator/model_registry.hpp"
#include "stator/tokenizer.hpp"

#include <algorithm>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

namespace stator {

// Tokenizer lane (`mg-tokenizer`): src/tokenizer/tokenizer_internal.hpp (which carries the default
// `require_canonical_vocab = true`; it is NOT repeated here so both declarations may meet in one TU).
Status load_muse_glimmer_tokenizer(const std::string& path, std::unique_ptr<Tokenizer>* out,
                                   bool require_canonical_vocab);
Status create_muse_glimmer_chat_template(const Tokenizer& tokenizer, std::unique_ptr<ChatTemplateRenderer>* out);
std::unique_ptr<ReasoningStreamParser> create_muse_glimmer_reasoning_parser(const Tokenizer& tokenizer,
                                                                            bool starts_in_reasoning);

} // namespace stator

namespace stator::muse_glimmer {

namespace {

constexpr uint32_t bit(SpecMode m) noexcept { return 1u << static_cast<uint32_t>(m); }
constexpr uint32_t bit(KVDtype d) noexcept { return 1u << static_cast<uint32_t>(d); }

Status check_family(const BundleInfo& info, const char* what) {
    if (info.family != ModelFamily::MuseGlimmer) {
        return Status::Err(ErrorCode::InvalidArgument,
                           std::string("muse_glimmer::") + what + ": bundle family is not muse_glimmer");
    }
    return Status::Ok();
}

#define MGB_CHECK_FAMILY(info, what)               \
    do {                                           \
        Status _fs = check_family((info), (what)); \
        if (!_fs.ok()) return _fs;                 \
    } while (0)

// Config of the bundle (the Muse-Glimmer-1.5 geometry for bare BundleInfo values without metadata, e.g. registry tests).
MgConfig bundle_config(const BundleInfo& info, bool* parsed) {
    MgConfig c;
    *parsed = !info.json_meta.empty() && parse_mg_config(info, &c).ok();
    if (!*parsed) c = make_mg15_config();
    return c;
}

std::filesystem::path bundle_dir(const BundleInfo& info) {
    namespace fs = std::filesystem;
    if (info.path.empty()) return fs::path();
    std::error_code ec;
    const fs::path p(info.path);
    if (fs::is_directory(p, ec)) return p;
    return p.parent_path();
}

class MuseGlimmerBackend final : public ModelBackend {
public:
    ModelFamily      family() const noexcept override { return ModelFamily::MuseGlimmer; }
    std::string_view family_name() const noexcept override { return "muse_glimmer"; }

    Status defaults(const BundleInfo& info, ModelDefaults* out) const override {
        if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "muse_glimmer::defaults: null out pointer");
        MGB_CHECK_FAMILY(info, "defaults");
        bool parsed = false;
        const MgConfig c = bundle_config(info, &parsed);
        ModelDefaults d;
        d.served_model_name = "muse-glimmer-1.5-30b";
        const std::filesystem::path dir = bundle_dir(info);
        if (!dir.empty()) {
            d.tokenizer_dir_candidates.push_back((dir / "tokenizer").string());
            d.tokenizer_dir_candidates.push_back(dir.string());
            d.tokenizer_dir_candidates.push_back(dir.parent_path().string());
        }
        d.default_spec = SpecMode::Off;
        // DFlash-2 drafter (Muse-Glimmer-1.5-30B-NVFP4-assistant, --spec dflash --dflash-model <dir>, k 1..15).
        d.supported_spec_mask = bit(SpecMode::Off) | bit(SpecMode::DFlash);
        d.default_kv_dtype = KVDtype::BF16;
        d.supported_kv_mask = bit(KVDtype::BF16);             // FP4_E2M1_G16 is a reserved kernel hook
        d.default_max_model_len = 65536;
        d.max_model_len_cap = std::max<uint32_t>(c.max_position_embeddings, 1u);
        d.default_prefill_chunk = 2048;
        d.default_busy_chunk = 2048;
        // Full-model per-slot state at the default context: SWA rings + full-attention pages (TP = 1 geometry; the
        // server divides by tp_size).
        const uint64_t pages = (uint64_t(d.default_max_model_len) + kv_page_tokens - 1u) / kv_page_tokens;
        d.per_slot_wired_state_bytes = mg_slot_state_bytes(c) * std::max<uint64_t>(1u, c.tp_size) +
                                       uint64_t(c.num_full_layers) * 2u * pages * kv_page_tokens * c.kv_dim() * 2u;
        *out = std::move(d);
        return Status::Ok();
    }

    Status kv_geometry_spec(const BundleInfo& info, const EngineConfig& cfg, KVGeometrySpec* out) const override {
        if (out == nullptr) {
            return Status::Err(ErrorCode::InvalidArgument, "muse_glimmer::kv_geometry_spec: null out pointer");
        }
        MGB_CHECK_FAMILY(info, "kv_geometry_spec");
        bool parsed = false;
        MgConfig c = bundle_config(info, &parsed);
        if (cfg.tp_size != 1u || cfg.tp_rank != 0u) {
            const Status ts = set_mg_tp(&c, cfg.tp_size, cfg.tp_rank);
            if (!ts.ok()) return ts;
        }
        // Paged full-attention planes (13 NoPE layers, Hkv_local heads x 128, BF16); SWA rings are family-owned.
        *out = mg_kv_geometry_spec(c);
        return Status::Ok();
    }

    Status create_engine(const EngineConfig& cfg, const BundleInfo& info, std::unique_ptr<Engine>* out) const override {
        if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "muse_glimmer::create_engine: null out pointer");
        out->reset();
        if (info.family != ModelFamily::MuseGlimmer || info.format_version != kFormatVersionV2) {
            return Status::Err(ErrorCode::Unsupported,
                               "muse_glimmer::create_engine: requires a MuseGlimmer v2 bundle (STATOR01 format_version 2)");
        }
        // Fail fast on a config / TP request the bundle cannot serve, BEFORE touching CUDA.
        MgConfig c;
        Status st = parse_mg_config(info, &c);
        if (!st.ok()) return st;
        st = set_mg_tp(&c, cfg.tp_size, cfg.tp_rank);
        if (!st.ok()) return st;
        std::unique_ptr<MuseGlimmerEngine> e;
        st = MuseGlimmerEngine::create(cfg, info, &e);
        if (!st.ok()) return st;
        *out = std::move(e);
        return Status::Ok();
    }

    Status create_tokenizer(const std::string& tokenizer_dir, const BundleInfo& info,
                            std::unique_ptr<Tokenizer>* out) const override {
        if (out == nullptr) {
            return Status::Err(ErrorCode::InvalidArgument, "muse_glimmer::create_tokenizer: null out pointer");
        }
        out->reset();
        MGB_CHECK_FAMILY(info, "create_tokenizer");
        if (info.tokenizer_kind != TokenizerKind::MuseGlimmerHfJson && info.tokenizer_kind != TokenizerKind::Unknown) {
            return Status::Err(ErrorCode::FormatError,
                               "muse_glimmer::create_tokenizer: bundle tokenizer kind is not a Muse-Glimmer tokenizer");
        }
        // Explicit directory first, then the bundle directory (tokenizer.json next to the bundle).
        std::string dir = tokenizer_dir;
        if (dir.empty()) {
            const std::filesystem::path bd = bundle_dir(info);
            dir = bd.empty() ? std::string(".") : bd.string();
        }
        Status st = load_muse_glimmer_tokenizer(dir, out, true);
        if (!st.ok() && st.code == ErrorCode::IoError && !tokenizer_dir.empty()) {
            const std::filesystem::path bd = bundle_dir(info);
            if (!bd.empty() && bd.string() != tokenizer_dir) {
                const Status st2 = load_muse_glimmer_tokenizer(bd.string(), out, true);
                if (st2.ok() || st2.code != ErrorCode::IoError) return st2;
            }
        }
        return st;
    }

    Status create_chat_template(const Tokenizer& tok, const BundleInfo& info,
                                std::unique_ptr<ChatTemplateRenderer>* out) const override {
        if (out == nullptr) {
            return Status::Err(ErrorCode::InvalidArgument, "muse_glimmer::create_chat_template: null out pointer");
        }
        out->reset();
        MGB_CHECK_FAMILY(info, "create_chat_template");
        return create_muse_glimmer_chat_template(tok, out);
    }

    std::unique_ptr<ReasoningStreamParser> create_reasoning_parser(const Tokenizer& tok,
                                                                   bool starts_in_reasoning) const override {
        return create_muse_glimmer_reasoning_parser(tok, starts_in_reasoning);
    }
};

} // namespace

const ModelBackend& backend() noexcept {
    static const MuseGlimmerBackend kBackend;
    return kBackend;
}

} // namespace stator::muse_glimmer
