// src/cache/snapshot_store.cpp — Generic snapshot storage primitives:
//   - `cache::AlignedBuffer` out-of-line members: 16 KiB-aligned UNWIRED host buffers with a pre-faulted
//     slab pool (rollback `STATOR_NO_SNAP_OPT=1`), required for O_DIRECT SSD I/O.
//   - `RecurrentStateSnapshot::payload_bytes()` and 16 KiB-aligned section layout helpers used by every
//     family `RecurrentStateCodec`. The cache never interprets section contents.

#include "cache_internal.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <utility>
#include <vector>

namespace stator::cache {

namespace {

constexpr uint64_t kMiB = 1024ULL * 1024ULL;

struct SlabPool {
    std::mutex mu;
    std::vector<std::pair<uint8_t*, uint64_t>> free_bufs;
    uint64_t total_bytes = 0;

    ~SlabPool() {
        for (auto& kv : free_bufs) {
            std::free(kv.first);
        }
        free_bufs.clear();
        total_bytes = 0;
    }
};

SlabPool& slab_pool() noexcept {
    static SlabPool s_pool;
    return s_pool;
}

} // namespace

// Canonical slab capacity bucket for a logical byte size so pooled buffers reuse cleanly across short
// snapshots (<= 64 MiB), mid-size snapshots (<= 192 MiB), and very large snapshots (64 MiB steps).
uint64_t AlignedBuffer::bucket_capacity(uint64_t bytes) noexcept {
    if (bytes == 0) return 0;
    const uint64_t aligned = align_up(bytes, kSsdFileAlign);
    if (!snap_opt_enabled()) {
        if (aligned > (16ULL * kMiB)) {
            return std::max<uint64_t>(align_up(aligned, 64ULL * kMiB), 256ULL * kMiB);
        }
        return aligned;
    }
    // Keep <= 8 MiB exact (SSD global pages of every family stay unpadded).
    if (aligned <= (8ULL * kMiB)) return aligned;
    if (aligned <= (64ULL * kMiB)) return 64ULL * kMiB;
    if (aligned <= (192ULL * kMiB)) return 192ULL * kMiB;
    return align_up(aligned, 64ULL * kMiB);
}

Status AlignedBuffer::allocate(uint64_t bytes, AlignedBuffer* out) noexcept {
    if (out == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "AlignedBuffer::allocate null out");
    }
    out->reset();
    if (bytes == 0) return Status::Ok();
    const uint64_t aligned   = align_up(bytes, kSsdFileAlign);
    const uint64_t alloc_cap = bucket_capacity(bytes);
    const bool     snap_opt  = snap_opt_enabled();

    if (aligned >= kPoolMinBytes) {
        SlabPool& p = slab_pool();
        std::lock_guard<std::mutex> lk(p.mu);
        size_t   best_idx = SIZE_MAX;
        uint64_t best_sz  = UINT64_MAX;
        // Scan LIFO (MRU first) so recycled slabs stay hottest in CPU TLB & L2/L3.
        for (size_t ri = p.free_bufs.size(); ri > 0; --ri) {
            const size_t   i  = ri - 1u;
            const uint64_t sz = p.free_bufs[i].second;
            if (sz >= aligned && sz <= alloc_cap + (64ULL * kMiB) && sz < best_sz) {
                best_sz  = sz;
                best_idx = i;
                if (sz == alloc_cap || sz == aligned) break;
            }
        }
        // Fallback for snapshots (> 8 MiB): reuse any larger idle pre-faulted slab rather than calling
        // posix_memalign and incurring a multi-millisecond kernel page-fault storm.
        if (best_idx == SIZE_MAX && snap_opt && aligned > (8ULL * kMiB)) {
            for (size_t ri = p.free_bufs.size(); ri > 0; --ri) {
                const size_t   i  = ri - 1u;
                const uint64_t sz = p.free_bufs[i].second;
                if (sz >= aligned && sz < best_sz) {
                    best_sz  = sz;
                    best_idx = i;
                }
            }
        }
        if (best_idx != SIZE_MAX) {
            uint8_t* reused = p.free_bufs[best_idx].first;
            p.total_bytes -= best_sz;
            p.free_bufs[best_idx] = p.free_bufs.back();
            p.free_bufs.pop_back();
            if (aligned > bytes) {
                std::memset(reused + bytes, 0, static_cast<size_t>(aligned - bytes));
            }
            out->ptr      = reused;
            out->size     = aligned;
            out->capacity = best_sz;
            return Status::Ok();
        }
    }

    void* raw = nullptr;
    const int rc = ::posix_memalign(&raw, static_cast<size_t>(kSsdFileAlign), static_cast<size_t>(alloc_cap));
    if (rc != 0 || raw == nullptr) {
        return Status::Err(ErrorCode::OutOfMemory, "posix_memalign(16384) failed");
    }
    if (aligned > bytes) {
        std::memset(static_cast<uint8_t*>(raw) + bytes, 0, static_cast<size_t>(aligned - bytes));
    }
    out->ptr      = static_cast<uint8_t*>(raw);
    out->size     = aligned;
    out->capacity = alloc_cap;
    return Status::Ok();
}

void AlignedBuffer::prewarm(uint64_t bytes, uint32_t count) noexcept {
    if (bytes == 0 || count == 0) return;
    const bool snap_opt = snap_opt_enabled();
    std::vector<AlignedBuffer> tmp(count);
    for (uint32_t i = 0; i < count; ++i) {
        if (allocate(bytes, &tmp[i]).ok() && tmp[i].ptr != nullptr) {
            const uint64_t touch_bytes = snap_opt ? tmp[i].capacity : tmp[i].size;
            auto* vp = reinterpret_cast<volatile uint8_t*>(tmp[i].ptr);
            const uint8_t mark = snap_opt ? static_cast<uint8_t>(1u) : static_cast<uint8_t>(0u);
            for (uint64_t off = 0; off < touch_bytes; off += kSsdFileAlign) {
                vp[off] = mark;
            }
        }
    }
    // `tmp` destructs here, returning every pre-faulted slab to the pool.
}

size_t AlignedBuffer::pooled_entry_count() noexcept {
    SlabPool& p = slab_pool();
    std::lock_guard<std::mutex> lk(p.mu);
    return p.free_bufs.size();
}

void AlignedBuffer::reset() noexcept {
    if (ptr == nullptr) return;
    const uint64_t cap = (capacity >= size) ? capacity : size;
    if (cap >= kPoolMinBytes) {
        SlabPool& p = slab_pool();
        std::lock_guard<std::mutex> lk(p.mu);
        if (p.free_bufs.size() < kPoolMaxEntries && (p.total_bytes + cap) <= kPoolMaxTotal) {
            p.free_bufs.emplace_back(ptr, cap);
            p.total_bytes += cap;
            ptr      = nullptr;
            size     = 0;
            capacity = 0;
            return;
        }
    }
    std::free(ptr);
    ptr      = nullptr;
    size     = 0;
    capacity = 0;
}

// ============================================================================
// Sectioned snapshot helpers
// ============================================================================
Status layout_snapshot_sections(const SnapshotSectionDesc* descs, uint32_t count, RecurrentStateSnapshot* out) {
    if (out == nullptr || (count > 0 && descs == nullptr)) {
        return Status::Err(ErrorCode::InvalidArgument, "layout_snapshot_sections: null argument");
    }
    if (count > kMaxSnapshotSections) {
        return Status::Err(ErrorCode::InvalidArgument, "layout_snapshot_sections: too many sections");
    }
    out->num_sections = 0;
    out->sections     = {};
    uint64_t cursor = 0;
    for (uint32_t i = 0; i < count; ++i) {
        SnapshotSectionDesc d{};
        d.tag    = descs[i].tag;
        d.flags  = descs[i].flags;
        d.offset = cursor;
        d.bytes  = descs[i].bytes;
        out->sections[i] = d;
        cursor = align_up(cursor + d.bytes, kSsdFileAlign);
    }
    Status st = AlignedBuffer::allocate(cursor, &out->payload);
    if (!st.ok()) return st;
    out->num_sections = count;
    return Status::Ok();
}

const SnapshotSectionDesc* find_snapshot_section(const RecurrentStateSnapshot& snap, uint32_t tag) noexcept {
    const uint32_t n = std::min<uint32_t>(snap.num_sections, kMaxSnapshotSections);
    for (uint32_t i = 0; i < n; ++i) {
        if (snap.sections[i].tag == tag) return &snap.sections[i];
    }
    return nullptr;
}

bool snapshot_sections_valid(const RecurrentStateSnapshot& snap) noexcept {
    if (snap.num_sections > kMaxSnapshotSections) return false;
    const uint64_t cap = snap.payload.ptr != nullptr ? snap.payload.size : 0ULL;
    for (uint32_t i = 0; i < snap.num_sections; ++i) {
        const SnapshotSectionDesc& d = snap.sections[i];
        if ((d.offset % kSsdFileAlign) != 0) return false;
        if (d.offset > cap || d.bytes > cap - d.offset) return false;
    }
    return true;
}

} // namespace stator::cache

namespace stator {

// Logical (unpadded) payload extent: end of the furthest section. The `.idt` header stores
// align_up(payload_bytes(), 16 KiB).
uint64_t RecurrentStateSnapshot::payload_bytes() const noexcept {
    uint64_t end = 0;
    const uint32_t n = num_sections < kMaxSnapshotSections ? num_sections : kMaxSnapshotSections;
    for (uint32_t i = 0; i < n; ++i) {
        const uint64_t e = sections[i].offset + sections[i].bytes;
        if (e > end) end = e;
    }
    return end;
}

} // namespace stator
