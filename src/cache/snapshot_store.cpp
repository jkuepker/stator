// src/cache/snapshot_store.cpp — Generic snapshot storage primitives:
//   - `cache::AlignedBuffer` out-of-line members: 16 KiB-aligned UNWIRED host buffers with a pre-faulted
//     slab pool (rollback `STATOR_NO_SNAP_OPT=1`), required for O_DIRECT SSD I/O.
//   - `RecurrentStateSnapshot::payload_bytes()` and 16 KiB-aligned section layout helpers used by every
//     family `RecurrentStateCodec`. The cache never interprets section contents.

#include "cache_internal.hpp"

#include <cstring>

namespace stator::cache {

// `cache::AlignedBuffer` implementation is provided by `armature_cache`.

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
