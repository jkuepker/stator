// src/models/deepseek_v41/dsv41_backend.cpp — DeepSeek-V4.1-Flash-1214 `ModelBackend` bootstrap stub.
// Replaced by the full DeepSeek-V4.1 engine lane once merged.

#include "stator/engine.hpp"
#include "stator/kv_cache.hpp"
#include "stator/model_registry.hpp"
#include "stator/tokenizer.hpp"

#include <memory>
#include <string>
#include <string_view>

namespace stator::deepseek_v41 {

namespace {

Status unsupported(const char* what) {
    return Status::Err(ErrorCode::Unsupported,
                       std::string("deepseek_v41: ") + what + " is not yet wired in this build");
}

class DeepSeekV41StubBackend final : public ModelBackend {
public:
    ModelFamily      family() const noexcept override { return ModelFamily::DeepSeekV41; }
    std::string_view family_name() const noexcept override { return "deepseek_v41"; }

    Status defaults(const BundleInfo&, ModelDefaults* out) const override {
        if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "deepseek_v41::defaults: null out");
        return unsupported("defaults");
    }

    Status kv_geometry_spec(const BundleInfo&, const EngineConfig&, KVGeometrySpec* out) const override {
        if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "deepseek_v41::kv_geometry_spec: null out");
        return unsupported("kv_geometry_spec");
    }

    Status create_engine(const EngineConfig&, const BundleInfo&, std::unique_ptr<Engine>* out) const override {
        if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "deepseek_v41::create_engine: null out");
        out->reset();
        return unsupported("create_engine");
    }

    Status create_tokenizer(const std::string&, const BundleInfo&, std::unique_ptr<Tokenizer>* out) const override {
        if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "deepseek_v41::create_tokenizer: null out");
        out->reset();
        return unsupported("create_tokenizer");
    }

    Status create_chat_template(const Tokenizer&, const BundleInfo&,
                                std::unique_ptr<ChatTemplateRenderer>* out) const override {
        if (out == nullptr) {
            return Status::Err(ErrorCode::InvalidArgument, "deepseek_v41::create_chat_template: null out");
        }
        out->reset();
        return unsupported("create_chat_template");
    }

    std::unique_ptr<ReasoningStreamParser> create_reasoning_parser(const Tokenizer& tok,
                                                                   bool starts_in_reasoning) const override {
        return ReasoningStreamParser::create(tok, starts_in_reasoning);
    }
};

} // namespace

const ModelBackend& backend() noexcept {
    static const DeepSeekV41StubBackend kBackend;
    return kBackend;
}

} // namespace stator::deepseek_v41
