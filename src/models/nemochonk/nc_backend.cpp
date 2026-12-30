// src/models/nemochonk/nc_backend.cpp — NemoChonk `ModelBackend` (defaults, KV geometry, engine / Tekken v15
// tokenizer / Mistral chat template / [THINK]+[TOOL_CALLS] streaming parser).

#include "nc_config.hpp"
#include "nc_constants.hpp"
#include "nc_graph.hpp"

#include "stator/engine.hpp"
#include "stator/format.hpp"
#include "stator/kv_cache.hpp"
#include "stator/model_registry.hpp"
#include "stator/tokenizer.hpp"
#include "tokenizer/tokenizer_internal.hpp"

#include <algorithm>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

namespace stator::nemochonk {

namespace {

constexpr uint32_t bit(SpecMode m) noexcept { return 1u << static_cast<uint32_t>(m); }
constexpr uint32_t bit(KVDtype d) noexcept { return 1u << static_cast<uint32_t>(d); }

Status check_family(const BundleInfo& info, const char* what) {
    if (info.family != ModelFamily::NemoChonk) {
        return Status::Err(ErrorCode::InvalidArgument,
                           std::string("nemochonk::") + what + ": bundle family is not nemochonk");
    }
    return Status::Ok();
}

#define NCB_CHECK_FAMILY(info, what)               \
    do {                                           \
        Status _fs = check_family((info), (what)); \
        if (!_fs.ok()) return _fs;                 \
    } while (0)

NcConfig bundle_config(const BundleInfo& info, bool* parsed) {
    NcConfig c;
    *parsed = !info.json_meta.empty() && parse_nc_config(info, &c).ok();
    if (!*parsed) c = make_nc95b_config();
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

class NemoChonkBackend final : public ModelBackend {
public:
    ModelFamily      family() const noexcept override { return ModelFamily::NemoChonk; }
    std::string_view family_name() const noexcept override { return "nemochonk"; }

    Status defaults(const BundleInfo& info, ModelDefaults* out) const override {
        if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "nemochonk::defaults: null out");
        NCB_CHECK_FAMILY(info, "defaults");
        bool parsed = false;
        const NcConfig c = bundle_config(info, &parsed);
        ModelDefaults d;
        d.served_model_name = "nemochonk-nano-95b";
        const std::filesystem::path dir = bundle_dir(info);
        if (!dir.empty()) {
            d.tokenizer_dir_candidates.push_back((dir / "tokenizer").string());
            d.tokenizer_dir_candidates.push_back(dir.string());
            d.tokenizer_dir_candidates.push_back(dir.parent_path().string());
        }
        d.default_spec        = SpecMode::Off;
        d.supported_spec_mask = bit(SpecMode::Off) | bit(SpecMode::SuffixOnly) | bit(SpecMode::Mtp);
        d.default_kv_dtype    = KVDtype::BF16;
        d.supported_kv_mask   = bit(KVDtype::BF16) | bit(KVDtype::FP8_E4M3);
        d.default_max_model_len = 65536;
        d.max_model_len_cap     = std::max<uint32_t>(c.max_position_embeddings, 1u);
        d.default_prefill_chunk = 4096;
        d.default_busy_chunk    = 4096;
        const uint64_t pages = (uint64_t(d.default_max_model_len) + kNcKvPageTokens - 1u) / kNcKvPageTokens;
        const uint64_t dsa_layers = c.num_dsa_blocks + (c.has_mtp ? 1u : 0u);
        const uint64_t page_bytes =
            dsa_layers * uint64_t(kNcKvPageTokens) * (2u * c.dsa_head_dim + c.index_head_dim) * 2u;
        d.per_slot_wired_state_bytes =
            nc_slot_gdp_record_bytes(c) * (1u + (c.has_mtp ? kNcMtpMaxDepth : 0u)) + pages * page_bytes;
        *out = std::move(d);
        return Status::Ok();
    }

    Status kv_geometry_spec(const BundleInfo& info, const EngineConfig& cfg, KVGeometrySpec* out) const override {
        if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "nemochonk::kv_geometry_spec: null out");
        NCB_CHECK_FAMILY(info, "kv_geometry_spec");
        bool parsed = false;
        NcConfig c = bundle_config(info, &parsed);
        if (cfg.tp_size != c.tp_size || cfg.tp_rank != c.tp_rank) {
            Status st = set_nc_tp(&c, cfg.tp_size, cfg.tp_rank);
            if (!st.ok()) return st;
        }
        *out = nc_kv_geometry_spec(c);
        return Status::Ok();
    }

    Status create_engine(const EngineConfig& cfg, const BundleInfo& info, std::unique_ptr<Engine>* out) const override {
        if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "nemochonk::create_engine: null out");
        out->reset();
        if (info.family != ModelFamily::NemoChonk || info.format_version != kFormatVersionV2) {
            return Status::Err(ErrorCode::Unsupported,
                               "nemochonk::create_engine: requires a NemoChonk v2 bundle (STATOR01 format_version 2)");
        }
        NcConfig c;
        Status st = parse_nc_config(info, &c);
        if (!st.ok()) return st;
        st = set_nc_tp(&c, cfg.tp_size, cfg.tp_rank);
        if (!st.ok()) return st;
        std::unique_ptr<NemoChonkEngine> e;
        st = NemoChonkEngine::create(cfg, info, &e);
        if (!st.ok()) return st;
        *out = std::move(e);
        return Status::Ok();
    }

    Status create_tokenizer(const std::string& tokenizer_dir, const BundleInfo& info,
                            std::unique_ptr<Tokenizer>* out) const override {
        if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "nemochonk::create_tokenizer: null out");
        out->reset();
        NCB_CHECK_FAMILY(info, "create_tokenizer");
        if (info.tokenizer_kind != TokenizerKind::NemoChonkTekken && info.tokenizer_kind != TokenizerKind::Unknown) {
            return Status::Err(ErrorCode::FormatError,
                               "nemochonk::create_tokenizer: bundle tokenizer kind is not NemoChonkTekken");
        }
        std::string dir = tokenizer_dir;
        if (dir.empty()) {
            const std::filesystem::path bd = bundle_dir(info);
            dir = bd.empty() ? std::string(".") : bd.string();
        }
        Status st = load_nemochonk_tokenizer(dir, out);
        if (!st.ok() && st.code == ErrorCode::IoError && !tokenizer_dir.empty()) {
            const std::filesystem::path bd = bundle_dir(info);
            if (!bd.empty() && bd.string() != tokenizer_dir) {
                const Status st2 = load_nemochonk_tokenizer(bd.string(), out);
                if (st2.ok() || st2.code != ErrorCode::IoError) return st2;
            }
        }
        return st;
    }

    Status create_chat_template(const Tokenizer& tok, const BundleInfo& info,
                                std::unique_ptr<ChatTemplateRenderer>* out) const override {
        if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "nemochonk::create_chat_template: null out");
        out->reset();
        NCB_CHECK_FAMILY(info, "create_chat_template");
        return create_nemochonk_chat_template(tok, out);
    }

    std::unique_ptr<ReasoningStreamParser> create_reasoning_parser(const Tokenizer& tok,
                                                                   bool starts_in_reasoning) const override {
        return create_nemochonk_reasoning_parser(tok, starts_in_reasoning);
    }
};

} // namespace

const ModelBackend& backend() noexcept {
    static const NemoChonkBackend kBackend;
    return kBackend;
}

} // namespace stator::nemochonk
