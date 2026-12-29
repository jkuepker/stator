// src/format/json_meta.cpp — Thin adapter over `armature::format::BundleJsonMeta` & `validate_bundle_json_meta`.

#include "format/json_meta.hpp"

#include "armature/bundle_json_meta.hpp"

#include <string>
#include <utility>

namespace stator::format {

bool json_meta_backend_available() noexcept {
#if defined(STATOR_HAS_SIMDJSON)
    return true;
#else
    return false;
#endif
}

std::string_view model_family_name(ModelFamily family) noexcept {
    switch (family) {
        case ModelFamily::Inkling2:    return armature::families::kInkling2;
        case ModelFamily::Qwen4:       return armature::families::kQwen4;
        case ModelFamily::DeepSeekV41: return armature::families::kDeepSeekV41;
        case ModelFamily::MuseGlimmer: return armature::families::kMuseGlimmer;
        case ModelFamily::NemoChonk:   return armature::families::kNemoChonk;
        case ModelFamily::Unknown:     return "";
    }
    return "";
}

ModelFamily model_family_from_name(std::string_view name) noexcept {
    const std::string_view canon = armature::format::canonical_family_name(name);
    if (canon == armature::families::kInkling2)    return ModelFamily::Inkling2;
    if (canon == armature::families::kQwen4)       return ModelFamily::Qwen4;
    if (canon == armature::families::kDeepSeekV41) return ModelFamily::DeepSeekV41;
    if (canon == armature::families::kMuseGlimmer) return ModelFamily::MuseGlimmer;
    if (canon == armature::families::kNemoChonk)   return ModelFamily::NemoChonk;
    return ModelFamily::Unknown;
}

#if defined(STATOR_HAS_SIMDJSON)
struct JsonMeta::Impl {
    armature::format::BundleJsonMeta meta;
};
#else
struct JsonMeta::Impl {};
#endif

JsonMeta::JsonMeta() = default;
JsonMeta::~JsonMeta() = default;
JsonMeta::JsonMeta(JsonMeta&&) noexcept = default;
JsonMeta& JsonMeta::operator=(JsonMeta&&) noexcept = default;

bool JsonMeta::valid() const noexcept {
#if defined(STATOR_HAS_SIMDJSON)
    return impl_ != nullptr && impl_->meta.valid();
#else
    return impl_ != nullptr;
#endif
}

Status JsonMeta::parse(std::string_view json, JsonMeta* out) {
    if (out == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "JsonMeta::parse: null out");
    }
#if defined(STATOR_HAS_SIMDJSON)
    auto impl = std::make_unique<Impl>();
    Status st = armature::format::BundleJsonMeta::parse_document(json, &impl->meta);
    if (!st.ok()) return st;
    out->impl_ = std::move(impl);
    return Status::Ok();
#else
    (void)json;
    return Status::Err(ErrorCode::Unsupported, "bundle JSON metadata: built without simdjson");
#endif
}

bool JsonMeta::has(std::string_view pointer) const noexcept {
#if defined(STATOR_HAS_SIMDJSON)
    return impl_ != nullptr && impl_->meta.has(pointer);
#else
    (void)pointer;
    return false;
#endif
}

bool JsonMeta::is_object(std::string_view pointer) const noexcept {
#if defined(STATOR_HAS_SIMDJSON)
    return impl_ != nullptr && impl_->meta.is_object(pointer);
#else
    (void)pointer;
    return false;
#endif
}

Status JsonMeta::get_string(std::string_view pointer, std::string* out) const {
#if defined(STATOR_HAS_SIMDJSON)
    if (!impl_ || out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "JsonMeta: not parsed");
    return impl_->meta.get_string(pointer, out);
#else
    (void)pointer; (void)out;
    return Status::Err(ErrorCode::Unsupported, "bundle JSON metadata: built without simdjson");
#endif
}

Status JsonMeta::get_u64(std::string_view pointer, uint64_t* out) const {
#if defined(STATOR_HAS_SIMDJSON)
    if (!impl_ || out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "JsonMeta: not parsed");
    return impl_->meta.get_u64(pointer, out);
#else
    (void)pointer; (void)out;
    return Status::Err(ErrorCode::Unsupported, "bundle JSON metadata: built without simdjson");
#endif
}

Status JsonMeta::get_i64(std::string_view pointer, int64_t* out) const {
#if defined(STATOR_HAS_SIMDJSON)
    if (!impl_ || out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "JsonMeta: not parsed");
    return impl_->meta.get_i64(pointer, out);
#else
    (void)pointer; (void)out;
    return Status::Err(ErrorCode::Unsupported, "bundle JSON metadata: built without simdjson");
#endif
}

Status JsonMeta::get_double(std::string_view pointer, double* out) const {
#if defined(STATOR_HAS_SIMDJSON)
    if (!impl_ || out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "JsonMeta: not parsed");
    return impl_->meta.get_double(pointer, out);
#else
    (void)pointer; (void)out;
    return Status::Err(ErrorCode::Unsupported, "bundle JSON metadata: built without simdjson");
#endif
}

Status JsonMeta::get_bool(std::string_view pointer, bool* out) const {
#if defined(STATOR_HAS_SIMDJSON)
    if (!impl_ || out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "JsonMeta: not parsed");
    return impl_->meta.get_bool(pointer, out);
#else
    (void)pointer; (void)out;
    return Status::Err(ErrorCode::Unsupported, "bundle JSON metadata: built without simdjson");
#endif
}

Status JsonMeta::get_object_json(std::string_view pointer, std::string* out) const {
#if defined(STATOR_HAS_SIMDJSON)
    if (!impl_ || out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "JsonMeta: not parsed");
    return impl_->meta.get_object_json(pointer, out);
#else
    (void)pointer; (void)out;
    return Status::Err(ErrorCode::Unsupported, "bundle JSON metadata: built without simdjson");
#endif
}

Status validate_bundle_json_meta(std::string_view json, const BundleInfo& info) {
    if (info.format_version == kFormatVersionV1) {
        return Status::Ok();  // v1: optional, unchanged, never parsed
    }
    if (info.format_version != kFormatVersionV2) {
        return Status::Err(ErrorCode::Unsupported, "bundle JSON metadata: unsupported format_version");
    }
#if defined(STATOR_HAS_SIMDJSON)
    armature::format::BundleInfo ai{};
    ai.flavor         = armature::format::BundleFlavor::Stator;  // Stator accepts both stator.bundle/v2 & dynamo.bundle/v2
    ai.format_version = info.format_version;
    ai.family_wire    = static_cast<uint16_t>(info.family);
    ai.family         = std::string(model_family_name(info.family));
    Status st = armature::format::validate_bundle_json_meta(json, ai);
    if (!st.ok()) return st;
    if (ai.family.empty()) {
        return Status::Err(ErrorCode::FormatError,
                           "bundle JSON metadata: unknown header model_family " +
                               std::to_string(static_cast<uint32_t>(info.family)));
    }
    return Status::Ok();
#else
    (void)json;
    return Status::Err(ErrorCode::Unsupported, "bundle JSON metadata: built without simdjson");
#endif
}

} // namespace stator::format
