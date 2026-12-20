// src/format/bundle_header.cpp — `.stator` / `.dynamo` v1/v2 header validation & family-identity decode.
//
// Validation is delegated to `armature::format::decode_bundle_header` (third_party/armature), which is the single
// shared implementation of the STATOR01 / DYNAMO01 version rules:
//   v1 runs EXACTLY the dynamo v0.18.0 header checks — never stricter — so every existing Inkling bundle keeps
//   loading without repacking. Bytes 18..19 (model_family) and 344..4095 (padding) are IGNORED for v1.
//   v2 claims those bytes and adds identity / slab-geometry validation.
// This file only maps armature's string-ID `BundleInfo` onto stator's `ModelFamily` / `TokenizerKind` enums.

#include "stator/format.hpp"

#include "format/bundle_mmap.hpp"

#include <utility>

namespace stator {

Status decode_bundle_header(const StatorHeader& h, BundleInfo* out) {
    if (out == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "decode_bundle_header: null out");
    }

    armature::format::BundleInfo ai;
    Status st = armature::format::decode_bundle_header(h, &ai);
    if (!st.ok()) return st;  // `*out` untouched on error

    BundleInfo info{};
    info.path                = out->path;       // caller-owned fields are preserved
    info.json_meta           = out->json_meta;
    info.is_stator_magic     = ai.flavor == armature::format::BundleFlavor::Stator;
    info.format_version      = ai.format_version;
    info.weight_tier         = ai.weight_tier;
    info.draft_tier          = ai.draft_tier;
    info.flags               = ai.flags;
    info.wired_data_offset   = ai.wired_data_offset;
    info.wired_data_bytes    = ai.wired_data_bytes;
    info.unwired_data_offset = ai.unwired_data_offset;
    info.unwired_data_bytes  = ai.unwired_data_bytes;
    info.total_file_bytes    = ai.total_file_bytes;
    info.model_fp            = ai.model_fp;
    // armature synthesizes v1 as family_wire = 1 (Inkling2) / tokenizer_kind_raw = 1 (tiktoken o200k), matching the
    // stator enums; v2 carries the raw wire values (the registry rejects unknown families).
    info.family              = static_cast<ModelFamily>(ai.family_wire);
    info.tokenizer_kind      = static_cast<TokenizerKind>(ai.tokenizer_kind_raw);

    *out = std::move(info);
    return Status::Ok();
}

} // namespace stator
