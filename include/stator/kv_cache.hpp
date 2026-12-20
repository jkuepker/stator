#pragma once

// include/stator/kv_cache.hpp — Family-agnostic paged KV pool, opaque recurrent/ring state
// snapshots, and Linux O_DIRECT SSD radix prefix cache contract.

#include "armature/cache.hpp"
#include "stator/cuda_ctx.hpp"
#include "stator/format.hpp"
#include "stator/types.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace stator {

using armature::kDefaultGlobalPageTokens;
using armature::kRingMargin;
using armature::kSsdFileAlign;
using armature::kSsdFormatVersionV2;
using armature::kMaxSnapshotSections;
using armature::kSsdGlobalPageMagic;
using armature::kSsdLeafTailMagic;
using armature::snapshot_tag;
using armature::KVGeometrySpec;
using armature::KVPoolGeometry;
using armature::SnapshotSectionDesc;
using armature::SsdGlobalPageHeader;
using armature::SsdLeafTailHeaderV2;

namespace cache {
using AlignedBuffer = armature::cache::AlignedBuffer;
} // namespace cache

struct FamilySlotState {
    virtual ~FamilySlotState() = default;
};

struct SequenceKVState {
    uint32_t seq_id       = 0;
    uint32_t seq_len      = 0;
    uint32_t snapshot_len = 0;
    KVDtype  kv_dtype     = KVDtype::BF16;
    std::vector<int32_t> full_page_ids;
    BufferView           full_page_table_gpu;
    BufferView           full_hot_bf16;
    FamilySlotState*     family = nullptr;
};

struct RecurrentStateSnapshot {
    Hash256       entry_hash{}, build_fp{};
    uint32_t      prompt_len     = 0;
    ModelFamily   family         = ModelFamily::Unknown;
    uint16_t      layout_version = 0;
    uint32_t      num_sections   = 0;
    std::array<SnapshotSectionDesc, kMaxSnapshotSections> sections{};
    cache::AlignedBuffer payload;
    uint64_t payload_bytes() const noexcept;
};

class RecurrentStateCodec {
public:
    virtual ~RecurrentStateCodec() = default;
    virtual ModelFamily family() const noexcept = 0;
    virtual uint16_t layout_version() const noexcept = 0;
    virtual uint32_t resume_granularity() const noexcept = 0;
    virtual uint32_t max_resume_backoff() const noexcept = 0;
    virtual uint32_t min_pass_rows() const noexcept = 0;
    virtual bool     is_snapshot_boundary(int32_t token_id) const noexcept = 0;
    virtual uint64_t snapshot_bytes(const SequenceKVState& slot, uint32_t prompt_len) const noexcept = 0;
    virtual Status   capture(const SequenceKVState& slot, CudaStream& stream, uint32_t prompt_len,
                             RecurrentStateSnapshot* out) = 0;
    virtual Status   restore(SequenceKVState& slot, CudaStream& stream, const RecurrentStateSnapshot& snap,
                             uint32_t resume_len) = 0;
};

struct PrefixMatch {
    uint32_t matched_tokens    = 0;
    uint32_t raw_matched       = 0;
    uint32_t snapshot_len      = 0;
    bool     from_ram          = false;
    bool     from_ssd          = false;
    bool     has_leaf_snapshot = false;
    double   ssd_load_ms       = 0.0;
    uint64_t ssd_read_bytes    = 0;
    std::vector<int32_t> matched_full_page_ids;
};

constexpr uint32_t align_resume_len_bitwise(uint32_t prompt_len,
                                            uint32_t candidate_resume,
                                            uint32_t snapshot_len,
                                            uint32_t max_backoff,
                                            uint32_t min_pass_rows) noexcept {
    if (candidate_resume == 0 || prompt_len == 0 || prompt_len <= min_pass_rows) return 0;
    uint32_t resume = candidate_resume;
    if (resume >= prompt_len) {
        resume = prompt_len - 1;
    }
    const uint32_t rem = prompt_len - resume;
    if (rem < min_pass_rows) {
        const uint32_t needed_backoff = min_pass_rows - rem;
        if (resume <= needed_backoff) return 0;
        resume -= needed_backoff;
    }
    if (snapshot_len > 0) {
        if (resume > snapshot_len || (snapshot_len - resume) > max_backoff) {
            return 0;
        }
    }
    return resume;
}

class KVCacheManager {
public:
    virtual ~KVCacheManager() = default;

    static Status create(CudaDevice& device,
                         const EngineConfig& cfg,
                         const KVPoolGeometry& geom,
                         RecurrentStateCodec* codec,
                         const Hash256& build_fp,
                         std::unique_ptr<KVCacheManager>* out);

    virtual Status acquire_slot(uint32_t seq_id, SequenceKVState** out_slot) = 0;
    virtual void   release_slot(uint32_t seq_id) = 0;

    virtual Status lookup_and_restore(SequenceKVState& slot,
                                      CudaStream& stream,
                                      const int32_t* token_ids,
                                      uint32_t num_tokens,
                                      PrefixMatch* out_match) = 0;

    virtual Status ensure_capacity(SequenceKVState& slot, uint32_t target_len) = 0;

    virtual Status capture_prompt_snapshot(SequenceKVState& slot,
                                           CudaStream& stream,
                                           const int32_t* token_ids,
                                           uint32_t prompt_len) = 0;

    virtual Status open_verify(SequenceKVState& slot, uint32_t candidate_rows) = 0;
    virtual void   commit_open(SequenceKVState& slot, uint32_t accepted_plus_bonus) noexcept = 0;
    virtual void   truncate(SequenceKVState& slot, uint32_t new_len) noexcept = 0;

    virtual uint32_t pages_used() const noexcept = 0;
    virtual uint32_t pages_total() const noexcept = 0;
    virtual uint64_t ssd_hits_total() const noexcept = 0;
    virtual uint64_t ssd_read_bytes_total() const noexcept = 0;
    virtual double   ssd_read_seconds_total() const noexcept = 0;
};

} // namespace stator
