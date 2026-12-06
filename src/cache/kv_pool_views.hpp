#pragma once

// src/cache/kv_pool_views.hpp — Family-agnostic BufferView slicers over the paged full-attention KV pool.
//
// Pool slab layout (layer-major): for each full layer `l` in [0, spec.num_full_layers):
//   K          [num_pages, Hk, page_tokens, Dh]   (BF16 or 8-bit codes)
//   V          [num_pages, Hk, page_tokens, Dh]   (BF16, 8-bit codes, or packed 4-bit codes)
//   K scales   [num_pages, page_tokens, E/blk_k]  FP16 (quantized dtypes only)
//   V scales   [num_pages, page_tokens, E/32]     FP16 (quantized dtypes only)
//   index keys [num_pages, page_tokens/ratio, index_key_dim] BF16 (QSA compressed keys; index_key_dim > 0 only)
// Family-owned per-slot state (sliding-window / conv / recurrent / drafter rings) is NOT sliced here; each family
// engine owns its `FamilySlotState` and views.

#include "stator/kv_cache.hpp"

namespace stator {

struct FullLayerKVViews {
    BufferView kv_cache_k, kv_cache_v;     // whole-pool planes of this layer
    BufferView kv_scales_k, kv_scales_v;   // FP16 block scales when kv_dtype != BF16 (else invalid)
    BufferView index_keys;                 // QSA compressed keys (invalid when spec.index_key_dim == 0)
    BufferView kv_hot_bf16;                // [sink + hot, 2, Hk, Dh] BF16 slice of this layer (if allocated)
    BufferView page_table;                 // I32[max_pages] of the slot
};

// Geometry the manager was created with.
const KVPoolGeometry& kv_pool_geometry(const KVCacheManager& mgr) noexcept;

// Views of full layer `layer` (0-based paged plane index). Out-of-range layers return empty views.
FullLayerKVViews get_full_layer_kv_views(const KVCacheManager& mgr, const SequenceKVState& slot, uint32_t layer);

} // namespace stator
