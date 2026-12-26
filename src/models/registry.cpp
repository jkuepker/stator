// src/models/registry.cpp — `ModelRegistry` (explicit exhaustive switch, no static self-registration) and the
// `Engine::create` convenience shim (AGENTS.md §3.2).
//
// `peek_bundle` is startup-only: one pread() of the 4096 B header (+ the JSON meta), decoded by the frozen
// `decode_bundle_header` (STATOR01 and DYNAMO01 v1/v2). No mmap, no CUDA. A directory resolves through
// `config.json` `model_type` (Inkling-only, as in Dynamo v0.18.0).
//
// The registry deliberately does not include any family header: it forward-declares the one symbol each family
// exports (`<family>::backend()`), so family headers never leak into `src/models/*.cpp`.

#include "stator/engine.hpp"
#include "stator/format.hpp"
#include "stator/model_registry.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdint>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <utility>

namespace stator {

namespace qwen4 {
const ModelBackend& backend() noexcept; // src/models/qwen4/qwen4_backend.cpp
} // namespace qwen4

namespace inkling2 {
const ModelBackend& backend() noexcept; // src/models/inkling2/inkling2_backend.cpp (stub until the Inkling2 lane lands)
} // namespace inkling2

namespace deepseek_v41 {
const ModelBackend& backend() noexcept; // src/models/deepseek_v41/dsv41_backend.cpp
} // namespace deepseek_v41

namespace muse_glimmer {
const ModelBackend& backend() noexcept; // src/models/muse_glimmer/mg_backend.cpp
} // namespace muse_glimmer

namespace nemochonk {
const ModelBackend& backend() noexcept; // src/models/nemochonk/nc_backend.cpp
} // namespace nemochonk

namespace {

constexpr uint64_t kMaxJsonMetaBytes = 64ULL * 1024 * 1024;

// Overflow-safe `[offset, offset + bytes) ⊆ [0, limit)`.
constexpr bool range_within(uint64_t offset, uint64_t bytes, uint64_t limit) noexcept {
    return offset <= limit && bytes <= (limit - offset);
}

const char* family_label(ModelFamily f) noexcept {
    switch (f) {
        case ModelFamily::Unknown:     return "unknown";
        case ModelFamily::Inkling2:    return "inkling2";
        case ModelFamily::Qwen4:       return "qwen4";
        case ModelFamily::DeepSeekV41: return "deepseek_v41";
        case ModelFamily::MuseGlimmer: return "muse_glimmer";
        case ModelFamily::NemoChonk:   return "nemochonk";
    }
    return "unknown";
}

bool pread_full(int fd, void* dst, uint64_t bytes, uint64_t offset) noexcept {
    auto* p = static_cast<uint8_t*>(dst);
    uint64_t done = 0;
    while (done < bytes) {
        const ssize_t n = ::pread(fd, p + done, static_cast<size_t>(bytes - done), static_cast<off_t>(offset + done));
        if (n <= 0) return false;
        done += static_cast<uint64_t>(n);
    }
    return true;
}

// Minimal extraction of the top-level `"model_type": "<str>"` value (startup-only; no JSON dependency).
bool extract_model_type(const std::string& json, std::string* out) {
    const std::string key = "\"model_type\"";
    size_t pos = json.find(key);
    if (pos == std::string::npos) return false;
    pos = json.find(':', pos + key.size());
    if (pos == std::string::npos) return false;
    pos = json.find_first_not_of(" \t\r\n", pos + 1);
    if (pos == std::string::npos || json[pos] != '"') return false;
    const size_t end = json.find('"', pos + 1);
    if (end == std::string::npos) return false;
    *out = json.substr(pos + 1, end - pos - 1);
    return true;
}

Status peek_directory(const std::string& dir, BundleInfo* out) {
    const std::string cfg_path = dir + "/config.json";
    std::ifstream in(cfg_path, std::ios::binary);
    if (!in) {
        return Status::Err(ErrorCode::IoError, "peek_bundle: directory has no config.json: " + dir);
    }
    const std::string json((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    std::string model_type;
    if (!extract_model_type(json, &model_type)) {
        return Status::Err(ErrorCode::FormatError, "peek_bundle: config.json has no model_type: " + cfg_path);
    }
    // Directory models are Inkling-only (v0.18.0): `inkling2_loop` (and any `inkling*` alias).
    if (model_type.rfind("inkling", 0) != 0) {
        return Status::Err(ErrorCode::Unsupported,
                           "peek_bundle: unsupported config.json model_type '" + model_type +
                               "' (directories are Inkling2-only; pack a .stator bundle)");
    }
    BundleInfo info;
    info.path           = dir;
    info.family         = ModelFamily::Inkling2;
    info.format_version = 0; // not a .stator / .dynamo bundle
    info.tokenizer_kind = TokenizerKind::InklingTiktokenO200k;
    *out = std::move(info);
    return Status::Ok();
}

} // namespace

Status ModelRegistry::peek_bundle(const std::string& path, BundleInfo* out) {
    if (out == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "peek_bundle: null out pointer");
    }
    struct stat sb{};
    if (::stat(path.c_str(), &sb) != 0) {
        return Status::Err(ErrorCode::IoError, "peek_bundle: cannot stat " + path);
    }
    if (S_ISDIR(sb.st_mode)) {
        return peek_directory(path, out);
    }

    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        return Status::Err(ErrorCode::IoError, "peek_bundle: cannot open " + path);
    }
    StatorHeader hdr{};
    if (!pread_full(fd, &hdr, sizeof(hdr), 0)) {
        ::close(fd);
        return Status::Err(ErrorCode::FormatError, "peek_bundle: short read of the 4096 B header: " + path);
    }
    BundleInfo info;
    Status st = decode_bundle_header(hdr, &info);
    if (!st.ok()) {
        ::close(fd);
        return st;
    }
    if (hdr.json_meta_bytes > 0) {
        const uint64_t file_bytes = static_cast<uint64_t>(sb.st_size);
        if (hdr.json_meta_bytes > kMaxJsonMetaBytes ||
            hdr.json_meta_offset < kHeaderBytes ||
            !range_within(hdr.json_meta_offset, hdr.json_meta_bytes, hdr.data_offset) ||
            !range_within(hdr.json_meta_offset, hdr.json_meta_bytes, file_bytes)) {
            ::close(fd);
            return Status::Err(ErrorCode::FormatError, "peek_bundle: JSON metadata out of bounds: " + path);
        }
        info.json_meta.resize(static_cast<size_t>(hdr.json_meta_bytes));
        if (!pread_full(fd, info.json_meta.data(), hdr.json_meta_bytes, hdr.json_meta_offset)) {
            ::close(fd);
            return Status::Err(ErrorCode::IoError, "peek_bundle: short read of JSON metadata: " + path);
        }
    }
    ::close(fd);
    info.path = path;
    *out = std::move(info);
    return Status::Ok();
}

const ModelBackend* ModelRegistry::find(ModelFamily family) noexcept {
    // Exhaustive: `-Wswitch -Werror` fails the build when a ModelFamily value is added without a case here.
    switch (family) {
        case ModelFamily::Inkling2:    return &inkling2::backend();
        case ModelFamily::Qwen4:       return &qwen4::backend();
        case ModelFamily::DeepSeekV41: return &deepseek_v41::backend();
        case ModelFamily::MuseGlimmer: return &muse_glimmer::backend();
        case ModelFamily::NemoChonk:   return &nemochonk::backend();
        case ModelFamily::Unknown:     return nullptr;
    }
    return nullptr; // out-of-range integer cast (e.g. static_cast<ModelFamily>(99))
}

Status ModelRegistry::resolve(const std::string& path, ModelFamily forced,
                              const ModelBackend** out_backend, BundleInfo* out_info) {
    if (out_backend == nullptr || out_info == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "ModelRegistry::resolve: null out pointer");
    }
    *out_backend = nullptr;
    BundleInfo info;
    Status st = peek_bundle(path, &info);
    if (!st.ok()) return st;
    if (forced != ModelFamily::Unknown && forced != info.family) {
        return Status::Err(ErrorCode::InvalidArgument,
                           std::string("ModelRegistry::resolve: --family ") + family_label(forced) +
                               " does not match bundle family " + family_label(info.family) + " (" + path + ")");
    }
    const ModelBackend* be = find(info.family);
    if (be == nullptr) {
        return Status::Err(ErrorCode::Unsupported,
                           std::string("ModelRegistry::resolve: no backend for family ") + family_label(info.family));
    }
    *out_backend = be;
    *out_info    = std::move(info);
    return Status::Ok();
}

// Convenience shim: resolve the bundle family, then delegate to the family backend.
Status Engine::create(const EngineConfig& cfg, std::unique_ptr<Engine>* out) {
    if (out == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "Engine::create: null out pointer");
    }
    const ModelBackend* backend = nullptr;
    BundleInfo info;
    Status st = ModelRegistry::resolve(cfg.model_path, cfg.family, &backend, &info);
    if (!st.ok()) return st;
    return backend->create_engine(cfg, info, out);
}

} // namespace stator
