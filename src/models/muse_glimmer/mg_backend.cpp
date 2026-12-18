// src/models/muse_glimmer/mg_backend.cpp — Stub ModelBackend until mg-engine lands.

#include "stator/engine.hpp"
#include "stator/kv_cache.hpp"
#include "stator/model_registry.hpp"
#include "stator/tokenizer.hpp"

#include <memory>
#include <string>
#include <string_view>

namespace stator::muse_glimmer {

namespace {

class StubMuseGlimmerBackend final : public ModelBackend {
public:
    ModelFamily family() const noexcept override { return ModelFamily::MuseGlimmer; }
    std::string_view family_name() const noexcept override { return "muse_glimmer"; }

    Status defaults(const BundleInfo& /*info*/, ModelDefaults* out) const override {
        if (!out) return Status::Err(ErrorCode::InvalidArgument, "muse_glimmer::defaults: null out");
        ModelDefaults d;
        d.served_model_name = "muse-glimmer-1.5-30b";
        d.default_spec = SpecMode::Off;
        d.supported_spec_mask = (1u << static_cast<uint32_t>(SpecMode::Off)) |
                                (1u << static_cast<uint32_t>(SpecMode::DFlash));
        d.default_kv_dtype = KVDtype::BF16;
        d.supported_kv_mask = (1u << static_cast<uint32_t>(KVDtype::BF16)) |
                              (1u << static_cast<uint32_t>(KVDtype::FP4_E2M1_G16));
        d.default_max_model_len = 65536;
        d.max_model_len_cap = 1048576;
        d.default_prefill_chunk = 2048;
        d.default_busy_chunk = 2048;
        *out = d;
        return Status::Ok();
    }

    Status kv_geometry_spec(const BundleInfo& /*info*/, const EngineConfig& /*cfg*/,
                            KVGeometrySpec* /*out*/) const override {
        return Status::Err(ErrorCode::Unsupported, "muse_glimmer backend not yet implemented");
    }

    Status create_engine(const EngineConfig& /*cfg*/, const BundleInfo& /*info*/,
                         std::unique_ptr<Engine>* /*out*/) const override {
        return Status::Err(ErrorCode::Unsupported, "muse_glimmer engine not yet implemented");
    }

    Status create_tokenizer(const std::string& /*tokenizer_dir*/, const BundleInfo& /*info*/,
                            std::unique_ptr<Tokenizer>* /*out*/) const override {
        return Status::Err(ErrorCode::Unsupported, "muse_glimmer tokenizer not yet implemented");
    }

    Status create_chat_template(const Tokenizer& /*tok*/, const BundleInfo& /*info*/,
                                std::unique_ptr<ChatTemplateRenderer>* /*out*/) const override {
        return Status::Err(ErrorCode::Unsupported, "muse_glimmer chat template not yet implemented");
    }

    std::unique_ptr<ReasoningStreamParser>
    create_reasoning_parser(const Tokenizer& /*tok*/, bool /*starts_in_reasoning*/) const override {
        return nullptr;
    }
};

} // namespace

const ModelBackend& backend() noexcept {
    static const StubMuseGlimmerBackend kBackend;
    return kBackend;
}

} // namespace stator::muse_glimmer
