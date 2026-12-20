#pragma once

// include/stator/model_registry.hpp — ModelBackend & explicit-switch ModelRegistry contract.

#include "armature/cache.hpp"
#include "stator/format.hpp"
#include "stator/tokenizer.hpp"
#include "stator/types.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace stator {

using armature::KVGeometrySpec;
using armature::KVPoolGeometry;

struct ModelDefaults {
    std::string              served_model_name;
    std::vector<std::string> tokenizer_dir_candidates;
    SpecMode                 default_spec        = SpecMode::Off;
    uint32_t                 supported_spec_mask = 0;
    KVDtype                  default_kv_dtype    = KVDtype::BF16;
    uint32_t                 supported_kv_mask   = 0;
    uint32_t                 default_max_model_len = 65536;
    uint32_t                 max_model_len_cap     = 1048576;
    uint32_t                 default_prefill_chunk = 4096;
    uint32_t                 default_busy_chunk    = 2048;
    uint64_t                 per_slot_wired_state_bytes = 0;
};

class Engine;

class ModelBackend {
public:
    virtual ~ModelBackend() = default;
    virtual ModelFamily      family() const noexcept = 0;
    virtual std::string_view family_name() const noexcept = 0;
    virtual Status defaults(const BundleInfo& info, ModelDefaults* out) const = 0;
    virtual Status kv_geometry_spec(const BundleInfo& info, const EngineConfig& cfg,
                                    KVGeometrySpec* out) const = 0;
    virtual Status create_engine(const EngineConfig& cfg, const BundleInfo& info,
                                 std::unique_ptr<Engine>* out) const = 0;
    virtual Status create_tokenizer(const std::string& tokenizer_dir, const BundleInfo& info,
                                    std::unique_ptr<Tokenizer>* out) const = 0;
    virtual Status create_chat_template(const Tokenizer& tok, const BundleInfo& info,
                                        std::unique_ptr<ChatTemplateRenderer>* out) const = 0;
    virtual std::unique_ptr<ReasoningStreamParser>
                   create_reasoning_parser(const Tokenizer& tok, bool starts_in_reasoning) const = 0;
};

using ModelFactory = const ModelBackend& (*)() noexcept;

class ModelRegistry {
public:
    static Status peek_bundle(const std::string& path, BundleInfo* out);
    static const ModelBackend* find(ModelFamily family) noexcept;
    static Status resolve(const std::string& path, ModelFamily forced,
                          const ModelBackend** out_backend, BundleInfo* out_info);
};

} // namespace stator
