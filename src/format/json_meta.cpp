// src/format/json_meta.cpp — simdjson-backed bundle JSON metadata lookup & v2 validation.

#include "format/json_meta.hpp"

#if defined(STATOR_HAS_SIMDJSON)
#include <simdjson.h>
#endif

#include <string>
#include <utility>

namespace stator::format {

namespace {

[[maybe_unused]] Status missing_key(std::string_view pointer, std::string_view what) {
    return Status::Err(ErrorCode::FormatError,
                       "bundle JSON metadata: required key '" + std::string(pointer) + "' " + std::string(what));
}

} // namespace

bool json_meta_backend_available() noexcept {
#if defined(STATOR_HAS_SIMDJSON)
    return true;
#else
    return false;
#endif
}

std::string_view model_family_name(ModelFamily family) noexcept {
    switch (family) {
        case ModelFamily::Inkling2:    return "inkling2";
        case ModelFamily::Qwen4:       return "qwen4";
        case ModelFamily::DeepSeekV41: return "deepseek_v41";
        case ModelFamily::MuseGlimmer: return "muse_glimmer";
        case ModelFamily::NemoChonk:   return "nemochonk";
        case ModelFamily::Unknown:     return "";
    }
    return "";
}

ModelFamily model_family_from_name(std::string_view name) noexcept {
    if (name == "inkling2") return ModelFamily::Inkling2;
    if (name == "qwen4")    return ModelFamily::Qwen4;
    if (name == "deepseek_v41" || name == "dsv41") return ModelFamily::DeepSeekV41;
    if (name == "muse_glimmer" || name == "muse-glimmer") return ModelFamily::MuseGlimmer;
    if (name == "nemochonk" || name == "nemo_chonk" || name == "chonk") return ModelFamily::NemoChonk;
    return ModelFamily::Unknown;
}

// ---------------------------------------------------------------------------------------------
// JsonMeta
// ---------------------------------------------------------------------------------------------
#if defined(STATOR_HAS_SIMDJSON)

struct JsonMeta::Impl {
    simdjson::padded_string json;
    simdjson::dom::parser   parser;
    simdjson::dom::element  root;
};

namespace {

// Resolve `pointer` ("" = document root) or return a FormatError naming it.
Status lookup(const simdjson::dom::element& root, std::string_view pointer, simdjson::dom::element* out) {
    if (pointer.empty()) {
        *out = root;
        return Status::Ok();
    }
    simdjson::dom::element e;
    if (root.at_pointer(pointer).get(e) != simdjson::SUCCESS) {
        return missing_key(pointer, "is missing");
    }
    *out = e;
    return Status::Ok();
}

} // namespace

#else

struct JsonMeta::Impl {};

#endif

JsonMeta::JsonMeta() = default;
JsonMeta::~JsonMeta() = default;
JsonMeta::JsonMeta(JsonMeta&&) noexcept = default;
JsonMeta& JsonMeta::operator=(JsonMeta&&) noexcept = default;

bool JsonMeta::valid() const noexcept {
    return impl_ != nullptr;
}

Status JsonMeta::parse(std::string_view json, JsonMeta* out) {
    if (out == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "JsonMeta::parse: null out");
    }
#if defined(STATOR_HAS_SIMDJSON)
    auto impl  = std::make_unique<Impl>();
    impl->json = simdjson::padded_string(json.data(), json.size());
    simdjson::dom::element root;
    const simdjson::error_code err = impl->parser.parse(impl->json).get(root);
    if (err != simdjson::SUCCESS) {
        return Status::Err(ErrorCode::FormatError,
                           std::string("bundle JSON metadata: parse error: ") + simdjson::error_message(err));
    }
    impl->root  = root;
    out->impl_  = std::move(impl);
    return Status::Ok();
#else
    (void)json;
    return Status::Err(ErrorCode::Unsupported, "bundle JSON metadata: built without simdjson");
#endif
}

bool JsonMeta::has(std::string_view pointer) const noexcept {
#if defined(STATOR_HAS_SIMDJSON)
    if (!impl_) return false;
    if (pointer.empty()) return true;
    simdjson::dom::element e;
    return impl_->root.at_pointer(pointer).get(e) == simdjson::SUCCESS;
#else
    (void)pointer;
    return false;
#endif
}

bool JsonMeta::is_object(std::string_view pointer) const noexcept {
#if defined(STATOR_HAS_SIMDJSON)
    if (!impl_) return false;
    simdjson::dom::element e;
    if (!lookup(impl_->root, pointer, &e).ok()) return false;
    return e.is_object();
#else
    (void)pointer;
    return false;
#endif
}

Status JsonMeta::get_string(std::string_view pointer, std::string* out) const {
#if defined(STATOR_HAS_SIMDJSON)
    if (!impl_ || out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "JsonMeta: not parsed");
    simdjson::dom::element e;
    Status st = lookup(impl_->root, pointer, &e);
    if (!st.ok()) return st;
    std::string_view sv;
    if (e.get_string().get(sv) != simdjson::SUCCESS) return missing_key(pointer, "must be a string");
    out->assign(sv.data(), sv.size());
    return Status::Ok();
#else
    (void)pointer; (void)out;
    return Status::Err(ErrorCode::Unsupported, "bundle JSON metadata: built without simdjson");
#endif
}

Status JsonMeta::get_u64(std::string_view pointer, uint64_t* out) const {
#if defined(STATOR_HAS_SIMDJSON)
    if (!impl_ || out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "JsonMeta: not parsed");
    simdjson::dom::element e;
    Status st = lookup(impl_->root, pointer, &e);
    if (!st.ok()) return st;
    uint64_t v = 0;
    if (e.get_uint64().get(v) != simdjson::SUCCESS) return missing_key(pointer, "must be an unsigned integer");
    *out = v;
    return Status::Ok();
#else
    (void)pointer; (void)out;
    return Status::Err(ErrorCode::Unsupported, "bundle JSON metadata: built without simdjson");
#endif
}

Status JsonMeta::get_i64(std::string_view pointer, int64_t* out) const {
#if defined(STATOR_HAS_SIMDJSON)
    if (!impl_ || out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "JsonMeta: not parsed");
    simdjson::dom::element e;
    Status st = lookup(impl_->root, pointer, &e);
    if (!st.ok()) return st;
    int64_t v = 0;
    if (e.get_int64().get(v) != simdjson::SUCCESS) return missing_key(pointer, "must be a signed integer");
    *out = v;
    return Status::Ok();
#else
    (void)pointer; (void)out;
    return Status::Err(ErrorCode::Unsupported, "bundle JSON metadata: built without simdjson");
#endif
}

Status JsonMeta::get_double(std::string_view pointer, double* out) const {
#if defined(STATOR_HAS_SIMDJSON)
    if (!impl_ || out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "JsonMeta: not parsed");
    simdjson::dom::element e;
    Status st = lookup(impl_->root, pointer, &e);
    if (!st.ok()) return st;
    double v = 0.0;
    if (e.get_double().get(v) == simdjson::SUCCESS) {
        *out = v;
        return Status::Ok();
    }
    int64_t i = 0;
    uint64_t u = 0;
    if (e.get_int64().get(i) == simdjson::SUCCESS) {
        *out = static_cast<double>(i);
        return Status::Ok();
    }
    if (e.get_uint64().get(u) == simdjson::SUCCESS) {
        *out = static_cast<double>(u);
        return Status::Ok();
    }
    return missing_key(pointer, "must be a number");
#else
    (void)pointer; (void)out;
    return Status::Err(ErrorCode::Unsupported, "bundle JSON metadata: built without simdjson");
#endif
}

Status JsonMeta::get_bool(std::string_view pointer, bool* out) const {
#if defined(STATOR_HAS_SIMDJSON)
    if (!impl_ || out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "JsonMeta: not parsed");
    simdjson::dom::element e;
    Status st = lookup(impl_->root, pointer, &e);
    if (!st.ok()) return st;
    bool v = false;
    if (e.get_bool().get(v) != simdjson::SUCCESS) return missing_key(pointer, "must be a boolean");
    *out = v;
    return Status::Ok();
#else
    (void)pointer; (void)out;
    return Status::Err(ErrorCode::Unsupported, "bundle JSON metadata: built without simdjson");
#endif
}

Status JsonMeta::get_object_json(std::string_view pointer, std::string* out) const {
#if defined(STATOR_HAS_SIMDJSON)
    if (!impl_ || out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "JsonMeta: not parsed");
    simdjson::dom::element e;
    Status st = lookup(impl_->root, pointer, &e);
    if (!st.ok()) return st;
    if (!e.is_object()) return missing_key(pointer, "must be an object");
    *out = simdjson::minify(e);
    return Status::Ok();
#else
    (void)pointer; (void)out;
    return Status::Err(ErrorCode::Unsupported, "bundle JSON metadata: built without simdjson");
#endif
}

// ---------------------------------------------------------------------------------------------
// v2 validation
// ---------------------------------------------------------------------------------------------
Status validate_bundle_json_meta(std::string_view json, const BundleInfo& info) {
    if (info.format_version == kFormatVersionV1) {
        return Status::Ok();  // v1: optional, unchanged, never parsed
    }
    if (info.format_version != kFormatVersionV2) {
        return Status::Err(ErrorCode::Unsupported, "bundle JSON metadata: unsupported format_version");
    }
    if (json.empty()) {
        return missing_key("schema", "is missing (v2 bundles require JSON metadata)");
    }

    JsonMeta meta;
    Status st = JsonMeta::parse(json, &meta);
    if (!st.ok()) return st;
    if (!meta.is_object("")) {
        return Status::Err(ErrorCode::FormatError, "bundle JSON metadata: root must be an object");
    }

    std::string schema;
    if (!(st = meta.get_string("/schema", &schema)).ok()) return st;
    if (schema != kBundleJsonSchemaStatorV2 && schema != kBundleJsonSchemaDynamoV2) {
        return Status::Err(ErrorCode::FormatError,
                           "bundle JSON metadata: 'schema' must be \"stator.bundle/v2\" or \"dynamo.bundle/v2\", got \"" +
                               schema + "\"");
    }

    std::string family;
    if (!(st = meta.get_string("/family", &family)).ok()) return st;
    const ModelFamily named = model_family_from_name(family);
    if (named == ModelFamily::Unknown || named != info.family) {
        return Status::Err(ErrorCode::FormatError,
                           "bundle JSON metadata: 'family' \"" + family + "\" does not match header model_family " +
                               std::to_string(static_cast<uint32_t>(info.family)));
    }

    uint64_t family_config_version = 0;
    if (!(st = meta.get_u64("/family_config_version", &family_config_version)).ok()) return st;

    if (!meta.has("/tokenizer")) return missing_key("tokenizer", "is missing");
    if (!meta.is_object("/tokenizer")) return missing_key("tokenizer", "must be an object");
    std::string tok_kind;
    if (!(st = meta.get_string("/tokenizer/kind", &tok_kind)).ok()) return st;
    if (tok_kind.empty()) return missing_key("tokenizer.kind", "must be a non-empty string");

    return Status::Ok();
}

} // namespace stator::format
