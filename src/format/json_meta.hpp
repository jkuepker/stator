#pragma once

// src/format/json_meta.hpp — `.stator` / `.dynamo` JSON metadata access & v2 validation.
//
// simdjson (DOM) parses the metadata ONCE at load; it is never touched in the hot path. Unknown keys are
// ignored; missing required keys fail with a message naming the key. v1 metadata is optional and is passed
// through unvalidated. Family-specific blocks (e.g. "dims", "quant") are looked up by the owning backend via
// `JsonMeta` and validated there.
//
// The simdjson types never appear in this header (pimpl), so translation units that do not link simdjson
// (tests, stator-bench) can include it; use json_meta_backend_available() to branch at run time.

#include "stator/format.hpp"
#include "stator/types.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>

namespace stator::format {

// v2 JSON "schema" values accepted by validate_bundle_json_meta.
inline constexpr std::string_view kBundleJsonSchemaStatorV2 = "stator.bundle/v2";
inline constexpr std::string_view kBundleJsonSchemaDynamoV2 = "dynamo.bundle/v2";

// True when stator_format was built with simdjson (STATOR_HAS_SIMDJSON). Without it, JsonMeta::parse and v2
// metadata validation return ErrorCode::Unsupported.
bool json_meta_backend_available() noexcept;

// Canonical lowercase family names used in the v2 JSON "family" key (ModelBackend::family_name()).
std::string_view model_family_name(ModelFamily family) noexcept;    // "" for Unknown / unrecognized
ModelFamily      model_family_from_name(std::string_view name) noexcept;

// Parsed, immutable JSON document addressed by RFC 6901 JSON pointers (e.g. "/tokenizer/kind").
class JsonMeta {
public:
    JsonMeta();
    ~JsonMeta();
    JsonMeta(JsonMeta&&) noexcept;
    JsonMeta& operator=(JsonMeta&&) noexcept;
    JsonMeta(const JsonMeta&) = delete;
    JsonMeta& operator=(const JsonMeta&) = delete;

    static Status parse(std::string_view json, JsonMeta* out);

    bool   valid() const noexcept;
    bool   has(std::string_view pointer) const noexcept;
    bool   is_object(std::string_view pointer) const noexcept;  // "" = document root
    // Each getter fails with FormatError naming `pointer` if it is missing or has the wrong type.
    Status get_string(std::string_view pointer, std::string* out) const;
    Status get_u64(std::string_view pointer, uint64_t* out) const;
    Status get_i64(std::string_view pointer, int64_t* out) const;
    Status get_double(std::string_view pointer, double* out) const;  // integers are widened
    Status get_bool(std::string_view pointer, bool* out) const;
    Status get_object_json(std::string_view pointer, std::string* out) const;  // minified object subtree

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Validate bundle JSON metadata against the decoded header identity:
//   - v1: always Ok (metadata optional / unchanged; never parsed).
//   - v2: required keys "schema" ("stator.bundle/v2" or "dynamo.bundle/v2"), "family" (must name info.family),
//         "family_config_version" (unsigned integer), "tokenizer" (object) with "tokenizer.kind" (string).
Status validate_bundle_json_meta(std::string_view json, const BundleInfo& info);

} // namespace stator::format
