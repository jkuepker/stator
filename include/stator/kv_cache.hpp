#pragma once

// include/stator/kv_cache.hpp — Family-agnostic paged KV pool, opaque recurrent/ring state
// snapshots, and Linux O_DIRECT SSD radix prefix cache contract.

#include "stator/cuda_ctx.hpp"
#include "stator/format.hpp"
#include "stator/types.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace stator {

inline constexpr uint32_t kDefaultGlobalPageTokens = 256;
inline constexpr uint32_t kRingMargin              = 16;
inline constexpr uint64_t kSsdFileAlign            = 16384; // 16 KiB super-alignment (4 KiB O_DIRECT safe)
inline constexpr uint32_t kSsdFormatVersionV2      = 2;
inline constexpr uint32_t kMaxSnapshotSections     = 16;

inline constexpr char kSsdGlobalPageMagic[4] = {'I', 'D', 'K', 'P'};
inline constexpr char kSsdLeafTailMagic[4]   = {'I', 'D', 'K', 'T'};

constexpr uint32_t snapshot_tag(char a, char b, char c, char d) noexcept {
    return static_cast<uint32_t>(static_cast<uint8_t>(a))
         | (static_cast<uint32_t>(static_cast<uint8_t>(b)) << 8)
         | (static_cast<uint32_t>(static_cast<uint8_t>(c)) << 16)
         | (static_cast<uint32_t>(static_cast<uint8_t>(d)) << 24);
}

struct KVGeometrySpec {
    uint32_t num_full_layers      = 0;
    uint32_t num_kv_heads         = 0;
    uint32_t head_dim             = 0;
    uint32_t sink_anchor_tokens   = 0;
    uint32_t hot_tail_tokens      = 0;
    uint32_t index_key_dim        = 0;
    uint32_t index_compress_ratio = 0;
};

struct KVPoolGeometry {
    KVGeometrySpec spec{};
    KVDtype  kv_dtype          = KVDtype::BF16;
    uint32_t page_tokens       = kDefaultGlobalPageTokens;
    uint64_t layer_token_bytes = 0;
    uint64_t token_bytes       = 0;
    uint64_t page_bytes        = 0;
    uint64_t page_disk_bytes   = 0;

    static Status compute(const KVGeometrySpec& spec, KVDtype kv_dtype, uint32_t page_tokens, KVPoolGeometry* out);

    uint64_t ram_bytes_for(uint32_t max_model_len) const noexcept {
        return ((uint64_t(max_model_len) + page_tokens - 1) / page_tokens) * page_bytes;
    }
};

namespace cache {

struct AlignedBuffer {
    uint8_t* ptr      = nullptr;
    uint64_t size     = 0;
    uint64_t capacity = 0;

    static constexpr uint64_t kPoolMinBytes   = 1ULL * 1024 * 1024;
    static constexpr uint64_t kPoolMaxTotal   = 3072ULL * 1024 * 1024;
    static constexpr size_t   kPoolMaxEntries = 128;

    AlignedBuffer() noexcept = default;
    ~AlignedBuffer() noexcept { reset(); }

    AlignedBuffer(const AlignedBuffer&) = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;

    AlignedBuffer(AlignedBuffer&& other) noexcept
        : ptr(other.ptr), size(other.size), capacity(other.capacity) {
        other.ptr      = nullptr;
        other.size     = 0;
        other.capacity = 0;
    }

    AlignedBuffer& operator=(AlignedBuffer&& other) noexcept {
        if (this != &other) {
            reset();
            ptr            = other.ptr;
            size           = other.size;
            capacity       = other.capacity;
            other.ptr      = nullptr;
            other.size     = 0;
            other.capacity = 0;
        }
        return *this;
    }

    static Status   allocate(uint64_t bytes, AlignedBuffer* out) noexcept;
    static uint64_t bucket_capacity(uint64_t bytes) noexcept;
    static void     prewarm(uint64_t bytes, uint32_t count) noexcept;
    static size_t   pooled_entry_count() noexcept;

    void reset() noexcept;
    bool valid() const noexcept { return ptr != nullptr && size > 0; }
};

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

struct SnapshotSectionDesc {
    uint32_t tag;
    uint32_t flags;
    uint64_t offset;
    uint64_t bytes;
};
static_assert(sizeof(SnapshotSectionDesc) == 24, "SnapshotSectionDesc frozen at 24 B");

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

#pragma pack(push, 1)

struct SsdGlobalPageHeader {
    char     magic[4];
    uint32_t format_version;
    uint32_t page_tokens;
    uint8_t  kv_dtype;
    uint8_t  num_full_layers;
    uint16_t model_family;
    uint32_t kv_heads;
    uint32_t head_dim;
    uint64_t payload_bytes;
    uint8_t  build_fp[32];
    uint8_t  prefix_hash[32];
    uint8_t  padding[16384 - 96];
};
static_assert(sizeof(SsdGlobalPageHeader) == 16384, "SsdGlobalPageHeader frozen at 16 KiB");

struct SsdLeafTailHeaderV2 {
    char     magic[4];
    uint32_t format_version;
    uint32_t prompt_len;
    uint16_t model_family;
    uint16_t layout_version;
    uint32_t num_sections;
    uint32_t reserved_u32;
    uint64_t payload_bytes;
    uint8_t  build_fp[32];
    uint8_t  entry_hash[32];
    SnapshotSectionDesc sections[kMaxSnapshotSections];
    uint8_t  padding[16384 - 480];
};
static_assert(sizeof(SsdLeafTailHeaderV2) == 16384, "SsdLeafTailHeaderV2 frozen at 16 KiB");

#pragma pack(pop)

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
