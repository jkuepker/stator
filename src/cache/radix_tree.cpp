// src/cache/radix_tree.cpp — stator adapter over `armature::cache::RadixPrefixTree`.
//
// armature owns the content-addressed BLAKE3 page chain, leaf-snapshot LRU budget, pin refcounts and the
// two-tier (RAM / SSD) prefix lookup with bitwise-safe resume alignment. This file only bridges stator's typed
// surface onto it:
//   * leaf snapshots are typed `RecurrentStateSnapshot`s here, opaque `shared_ptr<void>` + RAM charge there;
//   * the family `RecurrentStateCodec` boundary oracle becomes an `armature::cache::ResumePolicy` callback.

#include "cache_internal.hpp"

#include <algorithm>

namespace stator::cache {

namespace {

armature::cache::ResumePolicy to_armature_policy(const ResumePolicy& p) {
    armature::cache::ResumePolicy ap;
    ap.granularity   = p.granularity;
    ap.max_backoff   = p.max_backoff;
    ap.min_pass_rows = p.min_pass_rows;
    if (p.codec != nullptr) {
        const RecurrentStateCodec* codec = p.codec;
        // Single-pointer capture: stays inside std::function's small-buffer storage (no heap allocation).
        ap.is_boundary = [codec](int32_t tok) { return codec->is_snapshot_boundary(tok); };
    }
    return ap;
}

// RAM byte charge of a leaf snapshot: the pre-faulted pooled slab capacity when the slab pool is active
// (so budget accounting matches the memory actually held), else the logical payload size.
inline uint64_t snapshot_ram_charge(const std::shared_ptr<RecurrentStateSnapshot>& snap) noexcept {
    if (snap == nullptr || !snap->payload.valid()) return 0ULL;
    if (snap_opt_enabled() && snap->payload.capacity >= AlignedBuffer::kPoolMinBytes) {
        return std::max(snap->payload.size, snap->payload.capacity);
    }
    return snap->payload.size;
}

} // namespace

void RadixPrefixTree::insert_leaf_snapshot(const int32_t* token_ids,
                                           uint32_t prompt_len,
                                           std::shared_ptr<RecurrentStateSnapshot> ram_snap,
                                           bool on_ssd) {
    const uint64_t ram_bytes = snapshot_ram_charge(ram_snap);
    tree_.insert_leaf_snapshot(token_ids, prompt_len, std::shared_ptr<void>(std::move(ram_snap)), ram_bytes,
                               on_ssd);
}

std::vector<uint32_t> find_snapshot_boundaries(const int32_t* token_ids, uint32_t num_tokens,
                                               const ResumePolicy& policy) {
    return armature::cache::find_snapshot_boundaries(token_ids, num_tokens, to_armature_policy(policy));
}

RadixLookupResult RadixPrefixTree::lookup(const int32_t* token_ids,
                                          uint32_t num_tokens,
                                          const SsdStore* ssd,
                                          bool require_snapshot,
                                          const ResumePolicy& policy) const {
    const armature::cache::SsdStore* raw_ssd = (ssd != nullptr) ? &ssd->raw() : nullptr;
    return tree_.lookup(token_ids, num_tokens, raw_ssd, require_snapshot, to_armature_policy(policy));
}

} // namespace stator::cache
