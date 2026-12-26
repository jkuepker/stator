// src/cache/ssd_store.cpp — stator adapter over `armature::cache::SsdStore`.
//
// armature owns the NVMe prefix cache: 16 KiB-aligned O_DIRECT (`F_NOCACHE` on macOS) I/O, fstat-before-allocate
// hardening of every read path, overflow-checked sizes, BLAKE3 payload checksums, atomic temp+rename writes,
// LRU quota eviction, validated tail-length index, parallel batch reads and the bounded async writer pool.
//
// This file only preserves stator's per-call contract on top of it:
//   * `page_tokens` / `KVDtype` are bound at init() (armature writes them into every `.ips` header); a per-call
//     mismatch is an error on write and a FormatError cache MISS on read.
//   * payloads that are not 16 KiB multiples (or not 16 KiB-aligned pointers) are bounced through an aligned
//     `AlignedBuffer` with a strictly zeroed tail, so callers may pass `page_bytes`-sized buffers.
//   * `RecurrentStateSnapshot` carries the `ModelFamily` enum; armature uses string family ids whose wire ids
//     (inkling2=1, qwen4=2, deepseek_v41=3, muse_glimmer=4) equal the enum values.

#include "cache_internal.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <limits>
#include <string_view>
#include <utility>

namespace stator::cache {

namespace {

// Exhaustive on purpose (`-Wswitch` + `-Werror`): a new ModelFamily must be mapped here.
std::string_view armature_family_id(ModelFamily f) noexcept {
    switch (f) {
        case ModelFamily::Inkling2:    return armature::families::kInkling2;
        case ModelFamily::Qwen4:       return armature::families::kQwen4;
        case ModelFamily::DeepSeekV41: return armature::families::kDeepSeekV41;
        case ModelFamily::MuseGlimmer: return armature::families::kMuseGlimmer;
        case ModelFamily::NemoChonk:   return armature::families::kNemoChonk;
        case ModelFamily::Unknown:     return armature::families::kUnknown;
    }
    return armature::families::kUnknown;
}

bool checked_align_up(uint64_t v, uint64_t* out) noexcept {
    if (v > std::numeric_limits<uint64_t>::max() - (kSsdFileAlign - 1ULL)) return false;
    *out = align_up(v, kSsdFileAlign);
    return true;
}

bool ptr_aligned(const void* p) noexcept {
    return (reinterpret_cast<std::uintptr_t>(p) % kSsdFileAlign) == 0;
}

bool page_args_match(const SsdStoreIdentity& id, uint32_t page_tokens, KVDtype dtype) noexcept {
    return page_tokens == id.page_tokens && dtype == id.kv_dtype;
}

// Releases a *borrowed* payload view without freeing / pooling the caller's memory. Declare AFTER the
// armature snapshot that holds the view so it is destroyed (and nulls the view) first.
struct BorrowedPayloadGuard {
    armature::cache::AlignedBuffer* view = nullptr;
    ~BorrowedPayloadGuard() {
        if (view != nullptr) {
            view->ptr      = nullptr;
            view->size     = 0;
            view->capacity = 0;
        }
    }
};

} // namespace

Status SsdStore::init(const std::string& cache_dir,
                      const Hash256& build_fp,
                      uint64_t max_bytes,
                      uint32_t io_threads,
                      const SsdStoreIdentity& identity) {
    if (cache_dir.empty()) {
        return Status::Err(ErrorCode::InvalidArgument, "SsdStore::init: empty cache_dir");
    }
    KVPoolGeometry geom{};
    geom.spec        = identity.spec;
    geom.kv_dtype    = identity.kv_dtype;
    geom.page_tokens = identity.page_tokens;

    armature::cache::SsdStoreIdentity aid{};
    aid.model_family   = std::string(armature_family_id(identity.family));
    aid.layout_version = identity.layout_version;

    // Dedicated subdirectory: armature scans a flat directory, so legacy stator layouts under `cache_dir`
    // (per-fingerprint `pages/` + `tails/`) are never mixed into (or silently counted against) its quota.
    std::string dir = cache_dir + "/armature-v1";
    Status st = store_.open(dir, max_bytes, build_fp, geom, aid, io_threads);
    if (!st.ok()) return st;
    identity_  = identity;
    dir_       = std::move(dir);
    max_bytes_ = max_bytes;
    return Status::Ok();
}

void SsdStore::shutdown() {
    store_.close();
}

std::string SsdStore::page_path(const Hash256& page_hash) const {
    return dir_ + "/" + hash_to_hex(page_hash) + ".ips";
}

std::string SsdStore::tail_path(const Hash256& entry_hash) const {
    return dir_ + "/" + hash_to_hex(entry_hash) + ".idt";
}

Status SsdStore::write_global_page(const Hash256& page_hash,
                                   uint32_t page_tokens,
                                   KVDtype kv_dtype,
                                   const void* payload,
                                   uint64_t payload_bytes) {
    if (!is_enabled()) {
        return Status::Err(ErrorCode::InvalidArgument, "write_global_page: SsdStore is not enabled");
    }
    if (payload == nullptr || payload_bytes == 0) {
        return Status::Err(ErrorCode::InvalidArgument, "write_global_page: empty payload");
    }
    if (!page_args_match(identity_, page_tokens, kv_dtype)) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "write_global_page: page_tokens / kv_dtype differ from the SsdStore identity");
    }
    uint64_t aligned = 0;
    if (!checked_align_up(payload_bytes, &aligned)) {
        return Status::Err(ErrorCode::InvalidArgument, "write_global_page: payload size overflow");
    }
    if (aligned == payload_bytes && ptr_aligned(payload)) {
        return store_.write_page(page_hash, payload, payload_bytes);
    }
    // Bounce: aligned buffer, payload copied, tail strictly zeroed (pooled slabs may be dirty).
    AlignedBuffer bounce;
    if (Status st = AlignedBuffer::allocate(aligned, &bounce); !st.ok()) return st;
    std::memcpy(bounce.ptr, payload, static_cast<size_t>(payload_bytes));
    std::memset(bounce.ptr + payload_bytes, 0, static_cast<size_t>(aligned - payload_bytes));
    return store_.write_page(page_hash, bounce.ptr, aligned);
}

Status SsdStore::read_global_page(const Hash256& page_hash,
                                  uint32_t expected_page_tokens,
                                  KVDtype expected_dtype,
                                  void* dst,
                                  uint64_t expected_payload_bytes,
                                  uint64_t* out_bytes_read,
                                  double* out_elapsed_ms) {
    if (out_bytes_read != nullptr) *out_bytes_read = 0;
    if (out_elapsed_ms != nullptr) *out_elapsed_ms = 0.0;
    if (!is_enabled()) {
        return Status::Err(ErrorCode::InvalidArgument, "read_global_page: SsdStore is not enabled");
    }
    if (dst == nullptr || expected_payload_bytes == 0) {
        return Status::Err(ErrorCode::InvalidArgument, "read_global_page: empty destination");
    }
    if (!page_args_match(identity_, expected_page_tokens, expected_dtype)) {
        return Status::Err(ErrorCode::FormatError, "read_global_page: page_tokens / kv_dtype mismatch (cache miss)");
    }
    uint64_t aligned = 0;
    if (!checked_align_up(expected_payload_bytes, &aligned)) {
        return Status::Err(ErrorCode::InvalidArgument, "read_global_page: payload size overflow");
    }

    const auto t0 = std::chrono::steady_clock::now();
    Status st;
    if (aligned == expected_payload_bytes && ptr_aligned(dst)) {
        st = store_.read_page(page_hash, dst, expected_payload_bytes);
    } else {
        // Never read `aligned` bytes into a caller buffer sized for `expected_payload_bytes` (overrun).
        AlignedBuffer bounce;
        st = AlignedBuffer::allocate(aligned, &bounce);
        if (st.ok()) st = store_.read_page(page_hash, bounce.ptr, aligned);
        if (st.ok()) std::memcpy(dst, bounce.ptr, static_cast<size_t>(expected_payload_bytes));
    }
    if (!st.ok()) return st;

    if (out_bytes_read != nullptr) *out_bytes_read = kSsdFileAlign + aligned;
    if (out_elapsed_ms != nullptr) {
        *out_elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    return Status::Ok();
}

Status SsdStore::read_global_pages_batch(const std::vector<Hash256>& page_hashes,
                                         uint32_t expected_page_tokens,
                                         KVDtype expected_dtype,
                                         const std::vector<void*>& dst_ptrs,
                                         uint64_t expected_page_bytes,
                                         uint64_t* out_total_bytes_read,
                                         double* out_elapsed_ms) {
    if (out_total_bytes_read != nullptr) *out_total_bytes_read = 0;
    if (out_elapsed_ms != nullptr) *out_elapsed_ms = 0.0;
    if (page_hashes.size() != dst_ptrs.size()) {
        return Status::Err(ErrorCode::InvalidArgument, "read_global_pages_batch: hashes/dsts size mismatch");
    }
    if (page_hashes.empty()) return Status::Ok();
    if (!is_enabled()) {
        return Status::Err(ErrorCode::InvalidArgument, "read_global_pages_batch: SsdStore is not enabled");
    }
    if (!page_args_match(identity_, expected_page_tokens, expected_dtype)) {
        return Status::Err(ErrorCode::FormatError, "read_global_pages_batch: page_tokens / kv_dtype mismatch");
    }
    uint64_t aligned = 0;
    if (!checked_align_up(expected_page_bytes, &aligned) || expected_page_bytes == 0) {
        return Status::Err(ErrorCode::InvalidArgument, "read_global_pages_batch: bad page size");
    }

    bool fast = (aligned == expected_page_bytes);
    for (size_t i = 0; fast && i < dst_ptrs.size(); ++i) {
        fast = (dst_ptrs[i] != nullptr) && ptr_aligned(dst_ptrs[i]);
    }
    if (fast) {
        return store_.read_pages_batch(page_hashes, dst_ptrs, expected_page_bytes, out_total_bytes_read,
                                       out_elapsed_ms);
    }

    // Unaligned geometry / destinations: sequential bounce-buffered loop (first error wins, others filled).
    const auto t0 = std::chrono::steady_clock::now();
    uint64_t total = 0;
    Status first_err = Status::Ok();
    for (size_t i = 0; i < page_hashes.size(); ++i) {
        uint64_t got = 0;
        Status st = read_global_page(page_hashes[i], expected_page_tokens, expected_dtype, dst_ptrs[i],
                                     expected_page_bytes, &got, nullptr);
        if (st.ok()) {
            total += got;
        } else if (first_err.ok()) {
            first_err = std::move(st);
        }
    }
    if (out_total_bytes_read != nullptr) *out_total_bytes_read = total;
    if (out_elapsed_ms != nullptr) {
        *out_elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    return first_err;
}

Status SsdStore::write_leaf_tail(const RecurrentStateSnapshot& snap) {
    if (!is_enabled()) {
        return Status::Err(ErrorCode::InvalidArgument, "write_leaf_tail: SsdStore is not enabled");
    }
    if (snap.num_sections > kMaxSnapshotSections) {
        return Status::Err(ErrorCode::InvalidArgument, "write_leaf_tail: too many sections");
    }
    // The `.idt` header stores align_up(payload_bytes(), 16 KiB): the logical section extent, not payload.size.
    const uint64_t logical = snap.payload_bytes();
    uint64_t aligned = 0;
    if (logical == 0 || snap.payload.ptr == nullptr || snap.payload.size < logical ||
        !checked_align_up(logical, &aligned)) {
        return Status::Err(ErrorCode::InvalidArgument, "write_leaf_tail: invalid snapshot payload");
    }

    armature::cache::RecurrentStateSnapshot a;
    a.entry_hash     = snap.entry_hash;
    a.build_fp       = snap.build_fp;
    a.prompt_len     = snap.prompt_len;
    a.model_family   = std::string(armature_family_id(snap.family));
    a.layout_version = snap.layout_version;
    a.num_sections   = snap.num_sections;
    for (uint32_t i = 0; i < snap.num_sections; ++i) a.sections[i] = snap.sections[i];

    BorrowedPayloadGuard guard; // declared after `a`: nulls the borrowed view before `a` is destroyed
    if (snap.payload.size >= aligned) {
        // Zero-copy: lend the caller's 16 KiB-aligned buffer, trimmed to the aligned logical extent.
        a.payload.ptr      = snap.payload.ptr;
        a.payload.size     = aligned;
        a.payload.capacity = snap.payload.capacity;
        guard.view         = &a.payload;
    } else {
        if (Status st = AlignedBuffer::allocate(aligned, &a.payload); !st.ok()) return st;
        std::memcpy(a.payload.ptr, snap.payload.ptr, static_cast<size_t>(snap.payload.size));
        std::memset(a.payload.ptr + snap.payload.size, 0, static_cast<size_t>(aligned - snap.payload.size));
    }
    return store_.write_leaf_snapshot(a);
}

Status SsdStore::read_leaf_tail(const Hash256& entry_hash,
                                RecurrentStateSnapshot* out_snap,
                                uint64_t* out_bytes_read,
                                double* out_elapsed_ms) {
    if (out_bytes_read != nullptr) *out_bytes_read = 0;
    if (out_elapsed_ms != nullptr) *out_elapsed_ms = 0.0;
    if (out_snap == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "read_leaf_tail: out_snap is null");
    }
    if (!is_enabled()) {
        return Status::Err(ErrorCode::InvalidArgument, "read_leaf_tail: SsdStore is not enabled");
    }

    const auto t0 = std::chrono::steady_clock::now();
    armature::cache::RecurrentStateSnapshot a;
    if (Status st = store_.read_leaf_snapshot(entry_hash, &a); !st.ok()) return st;

    // armature validated header family / layout_version / build_fp against this store's identity.
    out_snap->entry_hash     = a.entry_hash;
    out_snap->build_fp       = a.build_fp;
    out_snap->prompt_len     = a.prompt_len;
    out_snap->family         = identity_.family;
    out_snap->layout_version = a.layout_version;
    out_snap->num_sections   = std::min<uint32_t>(a.num_sections, kMaxSnapshotSections);
    out_snap->sections       = {};
    for (uint32_t i = 0; i < out_snap->num_sections; ++i) out_snap->sections[i] = a.sections[i];
    out_snap->payload = std::move(a.payload);

    if (out_bytes_read != nullptr) *out_bytes_read = kSsdFileAlign + out_snap->payload.size;
    if (out_elapsed_ms != nullptr) {
        *out_elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    return Status::Ok();
}

} // namespace stator::cache
