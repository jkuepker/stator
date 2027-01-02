#pragma once

// src/cache/cache_internal.hpp — Internal family-agnostic structures connecting kv_pool.cpp,
// snapshot_store.cpp, radix_tree.cpp, and ssd_store.cpp.
//
// FAMILY ISOLATION: this tree never sees a model family's constants, token ids, or ring layouts.
// Geometry arrives through `KVPoolGeometry` (backend `KVGeometrySpec`), recurrent / ring state through the
// family's `RecurrentStateCodec` as an opaque, sectioned `RecurrentStateSnapshot`.

#include "blake3.hpp"
#include "stator/kv_cache.hpp"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace stator::cache {

// Round `n` up to a multiple of `align` (power of 2).
constexpr uint64_t align_up(uint64_t n, uint64_t align) noexcept {
    return (n + align - 1ULL) & ~(align - 1ULL);
}

// Hash functor for Hash256 in std::unordered_map.
struct Hash256Hasher {
    size_t operator()(const Hash256& h) const noexcept {
        size_t out = 0;
        std::memcpy(&out, h.data(), sizeof(out));
        return out;
    }
};

// Rollback flag for snapshot pre-faulted slab pool & parallel copy optimization.
inline bool snap_opt_enabled() noexcept {
    static const bool kDisabled = []() -> bool {
        const char* e = std::getenv("STATOR_NO_SNAP_OPT");
        return e != nullptr && e[0] != '\0' && std::strcmp(e, "0") != 0;
    }();
    return !kDisabled;
}

// ============================================================================
// KV row / plane byte layout (derived from KVPoolGeometry)
// ============================================================================
constexpr bool is_wht_kv_dtype(KVDtype dt) noexcept {
    return dt == KVDtype::WHT_KQ8B16_VQ8B32 || dt == KVDtype::WHT_KQ8B16_VQ4B32;
}

// Per-token bytes of one full-attention layer's K / V row of `E = num_kv_heads * head_dim` elements.
struct KVRowBytes {
    uint64_t k_data  = 0;
    uint64_t v_data  = 0;
    uint64_t k_scale = 0;
    uint64_t v_scale = 0;
    uint64_t total() const noexcept { return k_data + v_data + k_scale + v_scale; }
};

// Returns false for an unknown dtype. Scale blocks are FP16:
//   BF16: K,V 2E | Q8_B32: K,V E + E/32*2 | WHT-Q8: K E + E/16*2, V E + E/32*2 | WHT-Q4: K E + E/16*2, V E/2 + E/32*2
constexpr bool kv_row_bytes(KVDtype dt, uint64_t elems, KVRowBytes* out) noexcept {
    KVRowBytes r{};
    switch (dt) {
        case KVDtype::BF16:
            r.k_data = elems * 2ULL;
            r.v_data = elems * 2ULL;
            break;
        case KVDtype::Q8_B32:
            r.k_data  = elems;
            r.v_data  = elems;
            r.k_scale = (elems / 32ULL) * 2ULL;
            r.v_scale = (elems / 32ULL) * 2ULL;
            break;
        case KVDtype::WHT_KQ8B16_VQ8B32:
            r.k_data  = elems;
            r.v_data  = elems;
            r.k_scale = (elems / 16ULL) * 2ULL;
            r.v_scale = (elems / 32ULL) * 2ULL;
            break;
        case KVDtype::WHT_KQ8B16_VQ4B32:
            r.k_data  = elems;
            r.v_data  = elems / 2ULL;
            r.k_scale = (elems / 16ULL) * 2ULL;
            r.v_scale = (elems / 32ULL) * 2ULL;
            break;
        case KVDtype::FP8_E4M3:
            r.k_data  = elems;
            r.v_data  = 0;
            r.k_scale = (elems / 32ULL) * 2ULL;
            r.v_scale = 0;
            break;
        case KVDtype::FP4_E2M1_G16:
            r.k_data  = elems / 2ULL;
            r.v_data  = 0;
            r.k_scale = (elems / 16ULL);
            r.v_scale = 0;
            break;
        default:
            return false;
    }
    if (out != nullptr) *out = r;
    return true;
}

// Paged pool plane order inside one full layer: [K | V | K scales | V scales | QSA compressed index keys].
enum KVPlane : uint32_t {
    kPlaneK      = 0,
    kPlaneV      = 1,
    kPlaneKScale = 2,
    kPlaneVScale = 3,
    kPlaneIndex  = 4,
    kNumKVPlanes = 5,
};

// Pool slab layout (layer-major, plane-major, page-major):
//   slab[layer][plane][page] -> `plane_page_bytes[plane]` contiguous bytes
// Per-page planes of every layer, concatenated in (layer, plane) order, form the contiguous `.ips` payload.
struct KVPlaneLayout {
    std::array<uint64_t, kNumKVPlanes> plane_page_bytes{};  // bytes of one page of one plane (0 = absent)
    uint64_t layer_page_bytes = 0;                           // sum of plane_page_bytes (one page, one layer)
    uint32_t num_layers       = 0;

    static KVPlaneLayout from(const KVPoolGeometry& g) noexcept {
        KVPlaneLayout L{};
        KVRowBytes rb{};
        const uint64_t elems = static_cast<uint64_t>(g.spec.num_kv_heads) * g.spec.head_dim;
        (void)kv_row_bytes(g.kv_dtype, elems, &rb);
        const uint64_t pt = g.page_tokens;
        L.plane_page_bytes[kPlaneK]      = pt * rb.k_data;
        L.plane_page_bytes[kPlaneV]      = pt * rb.v_data;
        L.plane_page_bytes[kPlaneKScale] = pt * rb.k_scale;
        L.plane_page_bytes[kPlaneVScale] = pt * rb.v_scale;
        if (g.spec.index_key_dim > 0 && g.spec.index_compress_ratio > 0) {
            L.plane_page_bytes[kPlaneIndex] = (pt / g.spec.index_compress_ratio) *
                                              static_cast<uint64_t>(g.spec.index_key_dim) * 2ULL;
        }
        for (uint64_t b : L.plane_page_bytes) L.layer_page_bytes += b;
        L.num_layers = g.spec.num_full_layers;
        return L;
    }

    // Byte offset of plane `p` of page `pid` of layer `layer` within a slab of `num_pages` pages.
    uint64_t offset(uint32_t layer, uint32_t p, uint64_t pid, uint64_t num_pages) const noexcept {
        uint64_t off = static_cast<uint64_t>(layer) * num_pages * layer_page_bytes;
        for (uint32_t q = 0; q < p; ++q) off += num_pages * plane_page_bytes[q];
        return off + pid * plane_page_bytes[p];
    }
};

// ============================================================================
// Asymmetric WHT-128 & Block-Quantized KV Codec (CPU / Unified-Memory Reference)
// ============================================================================
namespace quant {

// Fast in-place normalized 128-point Walsh-Hadamard Transform: y = (1/sqrt(128)) * H_128 * x.
// Self-inverse orthogonal transform: wht128_inplace(wht128_inplace(x)) == x, dot(Hq, Hk) == dot(q, k).
void wht128_inplace(float x[128]) noexcept;

// BF16 <-> FP32 conversion helpers (round-to-nearest-even).
uint16_t fp32_to_bf16(float f) noexcept;
float    bf16_to_fp32(uint16_t b) noexcept;

// FP16 <-> FP32 conversion helpers for block scales (portable IEEE-754 binary16).
uint16_t fp32_to_fp16(float f) noexcept;
float    fp16_to_fp32(uint16_t h) noexcept;

// Packed bytes of one K (`is_key`) or V row of `elems` elements: codes followed by FP16 block scales.
uint64_t kv_row_packed_bytes(uint32_t elems, KVDtype dtype, bool is_key) noexcept;

// Quantize / dequantize one K or V row of `elems` elements (`elems % 32 == 0`; WHT dtypes need
// `elems % 128 == 0`). `is_key == true` applies WHT-128 per 128-element head before Q8_b16 for WHT dtypes.
void quantize_kv_row(const float* in_f32, uint32_t elems, KVDtype dtype, bool is_key,
                     uint8_t* out_packed) noexcept;
void dequantize_kv_row(const uint8_t* in_packed, uint32_t elems, KVDtype dtype, bool is_key,
                       float* out_f32) noexcept;

} // namespace quant

// ============================================================================
// Opaque sectioned snapshot helpers (src/cache/snapshot_store.cpp)
// ============================================================================
// Lay out `count` sections (`tag`, `flags`, `bytes` taken from `descs`; offsets ignored) at 16 KiB-aligned
// offsets, allocate a pooled pre-faulted payload, and fill `out->num_sections` / `out->sections`.
// Identity fields (hashes, prompt_len, family, layout_version) are left to the caller.
Status layout_snapshot_sections(const SnapshotSectionDesc* descs, uint32_t count, RecurrentStateSnapshot* out);

// Returns the section with `tag` (nullptr if absent).
const SnapshotSectionDesc* find_snapshot_section(const RecurrentStateSnapshot& snap, uint32_t tag) noexcept;

// Validates section bounds against the allocated payload (count <= kMaxSnapshotSections, 16 KiB-aligned
// offsets, in-bounds byte ranges).
bool snapshot_sections_valid(const RecurrentStateSnapshot& snap) noexcept;

// ============================================================================
// Codec-parameterized resume policy
// ============================================================================
struct ResumePolicy {
    uint32_t granularity   = 1;  // codec resume_granularity() (absolute resume grid; 1 = any position)
    uint32_t max_backoff   = 0;  // codec max_resume_backoff()
    uint32_t min_pass_rows = 0;  // codec min_pass_rows()
    const RecurrentStateCodec* codec = nullptr; // snapshot boundary oracle (nullable)

    static ResumePolicy from(const RecurrentStateCodec* c) noexcept {
        ResumePolicy p{};
        if (c != nullptr) {
            p.granularity   = c->resume_granularity() > 0 ? c->resume_granularity() : 1u;
            p.max_backoff   = c->max_resume_backoff();
            p.min_pass_rows = c->min_pass_rows();
            p.codec         = c;
        }
        return p;
    }

    uint32_t floor_to_grid(uint32_t n) const noexcept {
        return (granularity <= 1u) ? n : (n / granularity) * granularity;
    }

    bool is_boundary(int32_t tok) const noexcept {
        return codec != nullptr && codec->is_snapshot_boundary(tok);
    }
};

// Grid-floored candidate snapshot lengths just past every codec boundary token in `token_ids[0..n)`.
std::vector<uint32_t> find_snapshot_boundaries(const int32_t* token_ids, uint32_t num_tokens,
                                               const ResumePolicy& policy);

// ============================================================================
// Persistent NVMe SSD O_DIRECT Store v2 (src/cache/ssd_store.cpp)
//
// Thin adapter over `armature::cache::SsdStore`. The adapter keeps stator's per-call page contract
// (`page_tokens` / `KVDtype` validation, unaligned payload bounce + zero padding) and the enum-keyed identity;
// all file I/O (O_DIRECT, fstat-before-allocate hardening, BLAKE3 checksums, LRU quota, worker pools) is
// owned by armature.
// ============================================================================
// Identity salted into every `.ips` / `.idt` header; mismatching files are cache MISSES.
struct SsdStoreIdentity {
    ModelFamily    family         = ModelFamily::Unknown;
    uint16_t       layout_version = 0;   // RecurrentStateCodec::layout_version()
    KVGeometrySpec spec{};               // num_full_layers / num_kv_heads / head_dim written to `.ips`
    // Page geometry bound at init() (armature writes it into every `.ips` header). Per-call
    // `page_tokens` / `KVDtype` arguments must equal these or the call is an error / cache miss.
    uint32_t       page_tokens    = kDefaultGlobalPageTokens;
    KVDtype        kv_dtype       = KVDtype::BF16;
};

class SsdStore {
public:
    SsdStore() = default;
    SsdStore(const SsdStore&) = delete;
    SsdStore& operator=(const SsdStore&) = delete;
    ~SsdStore() { shutdown(); }

    Status init(const std::string& cache_dir,
                const Hash256& build_fp,
                uint64_t max_bytes,
                uint32_t io_threads,
                const SsdStoreIdentity& identity);

    void shutdown();

    bool is_enabled() const noexcept { return store_.is_open(); }
    const SsdStoreIdentity& identity() const noexcept { return identity_; }

    // Underlying armature store (for `armature::cache::RadixPrefixTree::lookup` tail-length probing).
    const armature::cache::SsdStore& raw() const noexcept { return store_; }

    // 16 KiB-aligned O_DIRECT `.ips` global pages (SsdGlobalPageHeader v2).
    bool has_global_page(const Hash256& page_hash) const { return store_.has_page(page_hash); }
    Status write_global_page(const Hash256& page_hash,
                             uint32_t page_tokens,
                             KVDtype kv_dtype,
                             const void* payload,
                             uint64_t payload_bytes);
    Status read_global_page(const Hash256& page_hash,
                            uint32_t expected_page_tokens,
                            KVDtype expected_dtype,
                            void* dst,
                            uint64_t expected_payload_bytes,
                            uint64_t* out_bytes_read = nullptr,
                            double* out_elapsed_ms = nullptr);

    // Parallel multi-threaded batch load of multiple Global Pages (armature worker pool when every
    // destination / size is 16 KiB-aligned, bounce-buffered sequential loop otherwise).
    Status read_global_pages_batch(const std::vector<Hash256>& page_hashes,
                                   uint32_t expected_page_tokens,
                                   KVDtype expected_dtype,
                                   const std::vector<void*>& dst_ptrs,
                                   uint64_t expected_page_bytes,
                                   uint64_t* out_total_bytes_read,
                                   double* out_elapsed_ms);

    // 16 KiB-aligned O_DIRECT `.idt` sectioned snapshots (SsdLeafTailHeaderV2).
    bool has_leaf_tail(const Hash256& entry_hash) const { return store_.has_leaf_snapshot(entry_hash); }
    std::vector<uint32_t> tail_prompt_lengths() const { return store_.tail_prompt_lengths(); }
    bool try_claim_async_write(const Hash256& key) { return store_.try_claim_async_write(key); }
    void release_async_write_claim(const Hash256& key) { store_.release_async_write_claim(key); }
    Status write_leaf_tail(const RecurrentStateSnapshot& snap);
    // Rejects format_version != 2 and model_family / layout_version mismatches (FormatError == cache miss).
    Status read_leaf_tail(const Hash256& entry_hash,
                          RecurrentStateSnapshot* out_snap,
                          uint64_t* out_bytes_read = nullptr,
                          double* out_elapsed_ms = nullptr);

    // Enqueue asynchronous background writeback job on the bounded writer pool (2 GiB memory cap).
    static constexpr uint64_t kDefaultMaxPendingWriteBytes = armature::cache::SsdStore::kDefaultMaxPendingWriteBytes;
    bool try_enqueue_async_write(uint64_t payload_bytes, std::function<void()> job) {
        return store_.try_enqueue_async_write(payload_bytes, std::move(job));
    }
    void enqueue_async_write(std::function<void()> job) {
        (void)try_enqueue_async_write(0ULL, std::move(job));
    }
    void set_max_pending_write_bytes(uint64_t max_bytes) noexcept { store_.set_max_pending_write_bytes(max_bytes); }
    uint64_t max_pending_write_bytes() const noexcept { return store_.max_pending_write_bytes(); }
    uint64_t pending_write_bytes() const noexcept { return store_.pending_write_bytes(); }
    uint64_t dropped_writes_total() const noexcept { return store_.dropped_writes_total(); }

    // Enqueue high-priority read helper job at the front of the read I/O worker queue.
    void enqueue_priority_read(std::function<void()> job) { store_.enqueue_priority_read(std::move(job)); }
    // Drain and wait for all pending background writes to complete (called on shutdown and barriers).
    // MUST NOT be called from inside a job running on the SSD worker pools (armature contract).
    void flush_pending() { store_.flush_pending(); }
    void flush_async_writes() { flush_pending(); }

    // Quota & Telemetry
    uint64_t current_disk_bytes() const noexcept { return store_.stats().disk_bytes; }
    uint64_t max_disk_bytes() const noexcept { return max_bytes_; }
    uint64_t hits_total() const noexcept { return store_.stats().hits; }
    uint64_t read_bytes_total() const noexcept { return store_.stats().read_bytes; }
    double   read_seconds_total() const noexcept { return store_.stats().read_secs; }
    uint64_t writes_total() const noexcept { return store_.stats().writes_total; }
    uint64_t evictions_total() const noexcept { return store_.stats().evictions_total; }

    std::string page_path(const Hash256& page_hash) const;
    std::string tail_path(const Hash256& entry_hash) const;

private:
    armature::cache::SsdStore store_;
    SsdStoreIdentity          identity_{};
    std::string               dir_;        // armature store directory (`<cache_dir>/armature-v1`)
    uint64_t                  max_bytes_ = 0;
};

// ============================================================================
// Content-Addressed BLAKE3 Radix Prefix Tree (src/cache/radix_tree.cpp)
//
// Thin adapter over `armature::cache::RadixPrefixTree`: stator keeps typed `RecurrentStateSnapshot` leaves
// (armature stores them as opaque `shared_ptr<void>` + an explicit RAM byte charge) and its codec-driven
// `ResumePolicy`.
// ============================================================================
using RadixLookupResult = armature::cache::RadixLookupResult;

class RadixPrefixTree {
public:
    RadixPrefixTree(const Hash256& build_fp, uint32_t page_tokens, uint64_t max_ram_snapshot_bytes)
        : tree_(build_fp, page_tokens, max_ram_snapshot_bytes) {}
    RadixPrefixTree(const RadixPrefixTree&) = delete;
    RadixPrefixTree& operator=(const RadixPrefixTree&) = delete;

    // Insert or update a sequence of full pages for `token_ids[0 .. num_pages * page_tokens)`.
    void insert_pages(const int32_t* token_ids,
                      uint32_t num_pages,
                      const int32_t* physical_page_ids,
                      bool on_ssd,
                      std::vector<Hash256>* out_page_hashes = nullptr) {
        tree_.insert_pages(token_ids, num_pages, physical_page_ids, on_ssd, out_page_hashes);
    }

    // Register a prompt-boundary RecurrentStateSnapshot at `prompt_len` in L1 RAM (and optionally L2 SSD).
    // RAM charge = pooled slab capacity (see radix_tree.cpp `snapshot_ram_charge`).
    void insert_leaf_snapshot(const int32_t* token_ids,
                              uint32_t prompt_len,
                              std::shared_ptr<RecurrentStateSnapshot> ram_snap,
                              bool on_ssd);

    // Pre-evict LRU RAM snapshots to make room for an incoming snapshot BEFORE allocating its buffer.
    void evict_ram_snapshots_for_incoming(uint64_t incoming_bytes) {
        tree_.evict_ram_snapshots_for_incoming(incoming_bytes);
    }

    // Retrieve an L1 RAM leaf snapshot by its entry_hash (nullptr if evicted or SSD-only).
    std::shared_ptr<RecurrentStateSnapshot> get_ram_leaf_snapshot(const Hash256& entry_hash) {
        return tree_.get_ram_leaf_snapshot_as<RecurrentStateSnapshot>(entry_hash);
    }

    void mark_page_evicted_from_ram(const Hash256& page_hash) { tree_.mark_page_evicted_from_ram(page_hash); }
    void mark_page_in_ram(const Hash256& page_hash, int32_t physical_page_id) {
        tree_.mark_page_in_ram(page_hash, physical_page_id);
    }
    void mark_page_on_ssd(const Hash256& page_hash) { tree_.mark_page_on_ssd(page_hash); }
    void mark_leaf_on_ssd(const Hash256& entry_hash) { tree_.mark_leaf_on_ssd(entry_hash); }

    // Increment / decrement pin ref_count on cached full pages.
    void add_page_ref(const Hash256& page_hash) { tree_.add_page_ref(page_hash); }
    void release_page_ref(const Hash256& page_hash) { tree_.release_page_ref(page_hash); }

    // Pick lowest-LRU unreferenced (ref_count == 0) RAM page to evict when pool is full.
    bool select_evictable_ram_page(Hash256* out_page_hash, int32_t* out_physical_page_id) const {
        return tree_.select_evictable_ram_page(out_page_hash, out_physical_page_id);
    }

    // Lookup longest usable prefix across L1 RAM and L2 SSD. Snapshot candidates (registered leaves, SSD
    // tails, the full prompt, codec boundaries) are floored to `policy.granularity`; the resume cursor is
    // `align_resume_len_bitwise(num_tokens, slen, slen, policy.max_backoff, policy.min_pass_rows)`.
    RadixLookupResult lookup(const int32_t* token_ids,
                             uint32_t num_tokens,
                             const SsdStore* ssd,
                             bool require_snapshot,
                             const ResumePolicy& policy) const;

    uint64_t ram_snapshot_bytes_used() const noexcept { return tree_.ram_snapshot_bytes_used(); }
    uint32_t cached_ram_pages_count() const noexcept { return tree_.cached_ram_pages_count(); }
    uint64_t hits_total() const noexcept { return tree_.hits_total(); }
    uint64_t queries_total() const noexcept { return tree_.queries_total(); }

private:
    armature::cache::RadixPrefixTree tree_;
};

// Flush any pending async background SSD writeback jobs queued by KVCacheManager.
void flush_kv_cache_async_writes(KVCacheManager& mgr);

// SSD tier of a manager (test introspection).
SsdStore& kv_cache_ssd_store(KVCacheManager& mgr);

// Page accounting snapshot for tests / diagnostics (O(total_pages), takes the pool lock).
// Invariants: pages_used + free_pages == total_pages; live_pages == pages_used;
// radix_pages == radix_tree_ram_pages. With no slot held and no SSD write pending: pages_used == radix_pages.
struct KVPoolPageStats {
    uint32_t total_pages          = 0;
    uint32_t free_pages           = 0;
    uint32_t pages_used           = 0;
    uint32_t radix_pages          = 0;  // pool pages flagged as resident prefix-cache pages
    uint32_t referenced_pages     = 0;  // pool pages with ref_count > 0
    uint32_t live_pages           = 0;  // referenced or radix-resident
    uint32_t radix_tree_ram_pages = 0;  // RAM-resident nodes according to the radix tree
};
KVPoolPageStats kv_pool_page_stats(const KVCacheManager& mgr);

// Pages an allocation burst can get: free ones plus unreferenced prefix-cache pages (evictable). When at least `enough`
// pages are free, that count is returned without scanning the pool.
uint32_t kv_pool_obtainable_pages(const KVCacheManager& mgr, uint32_t enough);

} // namespace stator::cache
