// src/models/inkling2/inkling2_backend.cpp — Inkling2 `ModelBackend` STUB.
//
// The full Inkling2 lane (48-visit looped MoE, DFlash2 / DSpark, NVFP4 / P12 / EXL3) lands in a separate worktree.
// Until then this backend exists so that (a) the exhaustive `switch (ModelFamily)` in `src/models/registry.cpp`
// links, and (b) `stator_model_inkling2` / `stator_models` build with zero warnings. Every operation that would
// need the real family returns `ErrorCode::Unsupported` with an actionable message.

#include "stator/engine.hpp"
#include "stator/kv_cache.hpp"
#include "stator/model_registry.hpp"
#include "stator/tokenizer.hpp"

#include <memory>
#include <string>
#include <string_view>

namespace stator::inkling2 {

namespace {

Status unsupported(const char* what) {
    return Status::Err(ErrorCode::Unsupported,
                       std::string("inkling2: ") + what +
                           " is not implemented in this build (Inkling2 backend is a stub; Qwen4 is the active family)");
}

class Inkling2StubBackend final : public ModelBackend {
public:
    ModelFamily      family() const noexcept override { return ModelFamily::Inkling2; }
    std::string_view family_name() const noexcept override { return "inkling2"; }

    Status defaults(const BundleInfo&, ModelDefaults* out) const override {
        if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "inkling2::defaults: null out pointer");
        return unsupported("defaults");
    }

    Status kv_geometry_spec(const BundleInfo&, const EngineConfig&, KVGeometrySpec* out) const override {
        if (out == nullptr) {
            return Status::Err(ErrorCode::InvalidArgument, "inkling2::kv_geometry_spec: null out pointer");
        }
        return unsupported("kv_geometry_spec");
    }

    Status create_engine(const EngineConfig&, const BundleInfo&, std::unique_ptr<Engine>* out) const override {
        if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "inkling2::create_engine: null out pointer");
        out->reset();
        return unsupported("create_engine");
    }

    Status create_tokenizer(const std::string&, const BundleInfo&, std::unique_ptr<Tokenizer>* out) const override {
        if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "inkling2::create_tokenizer: null out pointer");
        out->reset();
        return unsupported("create_tokenizer");
    }

    Status create_chat_template(const Tokenizer&, const BundleInfo&,
                                std::unique_ptr<ChatTemplateRenderer>* out) const override {
        if (out == nullptr) {
            return Status::Err(ErrorCode::InvalidArgument, "inkling2::create_chat_template: null out pointer");
        }
        out->reset();
        return unsupported("create_chat_template");
    }

    std::unique_ptr<ReasoningStreamParser> create_reasoning_parser(const Tokenizer&, bool) const override {
        return nullptr;
    }
};

} // namespace

const ModelBackend& backend() noexcept {
    static const Inkling2StubBackend kBackend;
    return kBackend;
}

} // namespace stator::inkling2
