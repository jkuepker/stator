#pragma once

// src/models/muse_glimmer/mg_kv_state.hpp — Muse-Glimmer per-slot attention state, its verify transaction, the paged
// full-attention KV geometry, and the prefix-cache `RecurrentStateCodec` (SWA ring snapshots).
//
// ---- SWA rings (39 SWA layers in prod; `MgConfig::num_swa_layers` in general) ------------------------------------------
// One device allocation for all slots, BF16, layout
//     [slot, swa_idx, 2 (K | V), ring_cap, Hkv_local, Dh]           ring_cap == sliding_window (2048)
// Position p of SWA layer `swa_idx` (MgConfig::swa_index[l]) lives at ring row p % ring_cap. The ring holds ONLY
// committed positions (mg-kernels SWA ring protocol): attention reads p < hist from the ring and p >= hist from the
// step buffer, mg_swa_kv_write_exact commits the accepted rows afterwards => rejected drafts never touch the ring.
//
// ---- Paged full-attention KV (13 full layers in prod) ------------------------------------------------------------------
// KVCacheManager pool planes (src/cache/kv_pool_views.hpp), BF16, per full layer f = MgConfig::full_index[l]:
//     K / V page  [page_tokens, Hkv_local, Dh]    (token-major inside a page: a partial page prefix is contiguous)
// `mg_kv_geometry_spec` describes it (num_full_layers, Hkv_local, Dh = 128, BF16, page 256).
//
// ---- Ring-cursor invariant (pure host, MgSeqCursor) --------------------------------------------------------------------
// The positions ever committed into the rings of the current sequence form ONE contiguous range [ring_lo, hi_written)
// (commits always start at seq_len <= hi_written). Ring row of x still holds x iff ring_lo <= x and
// x + cap >= hi_written. After truncating to n the next query (position n) needs keys [mg_window_lo(n, W), n): intact
// iff ring_lo <= mg_window_lo(n, W) and hi_written <= mg_window_lo(n, W) + cap (see mg_ring_intact). Verify passes
// never need a truncate (only accepted rows are committed).
//
// ---- Snapshot codec (layout v1, sections 16 KiB aligned) ---------------------------------------------------------------
//   MGSW  for each SWA layer: K rows | V rows of positions [N - w, N), w = min(N, W), linearized oldest -> newest
//         (independent of ring_cap), each row Hkv_local * Dh BF16.
//   MGPK  for each full layer: K rows | V rows of the partial page [floor(N / page) * page, N) (the radix pool only keeps
//         whole pages), token-major [rows, Hkv_local, Dh] BF16.
// Restore requires resume_len == prompt_len (max_resume_backoff 0, resume_granularity 1).

#include "mg_config.hpp"
#include "mg_constants.hpp"

#include "cache/kv_pool_views.hpp"  // FullLayerKVViews / get_full_layer_kv_views (src/cache, cache lane)

#include "stator/cuda_ctx.hpp"
#include "stator/kv_cache.hpp"
#include "stator/types.hpp"

#include <cstdint>
#include <memory>
#include <vector>

namespace stator::muse_glimmer {

inline constexpr uint16_t kMgCodecLayoutVersion = 1;
inline constexpr uint32_t kMgSnapshotAlign      = 16384;  // kSsdFileAlign
inline constexpr uint32_t kMgNumSnapshotSections = 2;
inline constexpr uint32_t kMgTagSwaWindow  = snapshot_tag('M', 'G', 'S', 'W');
inline constexpr uint32_t kMgTagPartialKv  = snapshot_tag('M', 'G', 'P', 'K');

// ---------------------------------------------------------------------------------------------------------------------
// Pure ring / cursor math
// ---------------------------------------------------------------------------------------------------------------------
// Is the window needed by the next query at position `n` still resident? (see header comment)
constexpr bool mg_ring_intact(uint32_t n, uint32_t ring_lo, uint32_t hi_written, uint32_t window,
                              uint32_t ring_cap) noexcept {
    const uint32_t lo = mg_window_lo(n, window);
    if (lo >= n) return true;  // nothing before n is needed (window 1 / n == 0)
    return ring_lo <= lo && uint64_t(hi_written) <= uint64_t(lo) + ring_cap;
}

// Pure-host per-sequence cursor.
struct MgSeqCursor {
    uint32_t seq_len    = 0;  // committed positions [0, seq_len)
    uint32_t ring_lo    = 0;  // lowest position written into the rings for this sequence
    uint32_t hi_written = 0;  // one past the highest position written into the rings (>= seq_len)
    bool     open       = false;
    uint32_t open_pos0  = 0;
    uint32_t open_rows  = 0;

    void reset() noexcept;

    // Begin a verify pass of `rows` (1..kMaxVerifyRows) at pos0 == seq_len (the rings are not written).
    Status open_verify(uint32_t rows) noexcept;
    // Commit the first `n_commit` (1..open_rows) rows of the open pass (they are written into the rings).
    Status commit_open(uint32_t n_commit) noexcept;
    // Linear (non-transactional) advance by `n` rows committed (prefill chunk / R = 1 decode).
    void advance(uint32_t n) noexcept;
    // Roll back to `new_len` (<= seq_len; larger values are ignored). Returns true iff the SWA window of the next query
    // is still intact; on false the caller MUST rebuild the rings (re-prefill [mg_window_lo(new_len, W), new_len)).
    bool truncate(uint32_t new_len, uint32_t window, uint32_t ring_cap) noexcept;
    // State right after a snapshot restore at `n` with `w` rows of window history.
    void restored(uint32_t n, uint32_t w) noexcept;
};

// ---------------------------------------------------------------------------------------------------------------------
// Geometry
// ---------------------------------------------------------------------------------------------------------------------
struct MgSwaGeometry {
    uint32_t num_swa    = 0;
    uint32_t ring_cap   = 0;
    uint32_t window     = 0;
    uint32_t kv_heads   = 0;  // local (per rank)
    uint32_t head_dim   = 0;

    uint64_t row_bytes() const noexcept { return uint64_t(kv_heads) * head_dim * 2u; }      // one position, BF16
    uint64_t plane_bytes() const noexcept { return uint64_t(ring_cap) * row_bytes(); }      // K or V of one layer
    uint64_t layer_bytes() const noexcept { return 2u * plane_bytes(); }
    uint64_t slot_bytes() const noexcept { return uint64_t(num_swa) * layer_bytes(); }
};
MgSwaGeometry mg_swa_geometry(const MgConfig& c) noexcept;

// Paged full-attention pool spec (num_full_layers >= 1 so tiny all-SWA configs still create a pool).
KVGeometrySpec mg_kv_geometry_spec(const MgConfig& c) noexcept;

// Per-slot device bytes (SWA rings) and the dsv41-style slot planner.
uint64_t mg_slot_state_bytes(const MgConfig& c) noexcept;
uint32_t mg_slots_for_budget(bool meminfo_ok, uint64_t requested_budget, uint64_t effective_budget, uint64_t slot_bytes,
                             uint32_t requested_slots) noexcept;
Status   mg_plan_slots(CudaDevice& dev, uint64_t kv_budget_bytes, uint64_t slot_bytes, uint32_t requested,
                       uint32_t* out_slots);

// ---------------------------------------------------------------------------------------------------------------------
// Data movement table (production: async copies on a CudaStream; tests: host memcpy through BufferView::host_ptr)
// ---------------------------------------------------------------------------------------------------------------------
struct MgStateIO {
    void* ctx = nullptr;
    Status (*d2h)(void* ctx, void* dst, const BufferView& src, uint64_t bytes) = nullptr;
    Status (*h2d)(void* ctx, const BufferView& dst, const void* src, uint64_t bytes) = nullptr;
    Status (*zero)(void* ctx, const BufferView& dst, uint64_t bytes) = nullptr;
    Status (*sync)(void* ctx) = nullptr;
};
MgStateIO mg_make_stream_io(CudaStream& stream) noexcept;
MgStateIO mg_make_host_io() noexcept;

// ---------------------------------------------------------------------------------------------------------------------
// SWA ring pool (all slots) + per-slot family state
// ---------------------------------------------------------------------------------------------------------------------
class MgSwaRingPool {
public:
    // Device pool: one allocation of num_slots * slot_bytes, zero-initialised on `stream`.
    static Status create(CudaDevice& dev, CudaStream& stream, const MgConfig& c, uint32_t num_slots,
                         std::unique_ptr<MgSwaRingPool>* out);
    // Host-backed pool (tests): dev_addr == host address.
    static Status create_host(const MgConfig& c, uint32_t num_slots, std::unique_ptr<MgSwaRingPool>* out);

    const MgSwaGeometry& geometry() const noexcept { return geo_; }
    uint32_t   num_slots() const noexcept { return num_slots_; }
    BufferView all() const noexcept { return all_; }                    // [slot, swa, 2, cap, Hkv_l, Dh]
    BufferView slot(uint32_t s) const noexcept;                         // [swa, 2, cap, Hkv_l, Dh]
    uint64_t   bytes() const noexcept { return all_.size; }

private:
    MgSwaRingPool() = default;
    MgSwaGeometry        geo_{};
    uint32_t             num_slots_ = 0;
    CudaBuffer           buf_;
    std::vector<uint8_t> host_;
    BufferView           all_;
};

struct MgSlotState final : FamilySlotState {
    MgSwaGeometry geo{};
    BufferView    rings;   // this slot's [swa, 2, cap, Hkv_l, Dh] slice of the pool
    MgSeqCursor   cursor;
    uint32_t      slot_index = 0;

    // K (kv = 0) or V (kv = 1) ring plane of SWA layer `swa_idx`: [cap, Hkv_l, Dh].
    BufferView plane(uint32_t swa_idx, uint32_t kv) const noexcept;
    // Bind to slot `s` of `pool`.
    static Status bind(const MgSwaRingPool& pool, uint32_t s, MgSlotState* out);
    // New sequence: cursor reset (ring contents are position-gated; no clear needed).
    void reset() noexcept { cursor.reset(); }
};

// ---------------------------------------------------------------------------------------------------------------------
// Snapshot codec
// ---------------------------------------------------------------------------------------------------------------------
class MgStateCodec final : public RecurrentStateCodec {
public:
    MgStateCodec(const MgConfig& cfg, uint32_t page_tokens);

    void set_manager(const KVCacheManager* mgr) noexcept { mgr_ = mgr; }
    using PoolViewsFn = FullLayerKVViews (*)(void* ctx, const SequenceKVState& slot, uint32_t layer);
    void set_pool_views(PoolViewsFn fn, void* ctx) noexcept {
        pool_fn_  = fn;
        pool_ctx_ = ctx;
    }

    ModelFamily family() const noexcept override { return ModelFamily::MuseGlimmer; }
    uint16_t layout_version() const noexcept override { return kMgCodecLayoutVersion; }
    uint32_t resume_granularity() const noexcept override { return 1; }
    uint32_t max_resume_backoff() const noexcept override { return 0; }
    uint32_t min_pass_rows() const noexcept override { return 0; }
    bool     is_snapshot_boundary(int32_t token_id) const noexcept override;
    uint64_t snapshot_bytes(const SequenceKVState& slot, uint32_t prompt_len) const noexcept override;
    Status   capture(const SequenceKVState& slot, CudaStream& stream, uint32_t prompt_len,
                     RecurrentStateSnapshot* out) override;
    Status   restore(SequenceKVState& slot, CudaStream& stream, const RecurrentStateSnapshot& snap,
                     uint32_t resume_len) override;

    // Async D2H staging into a caller-owned host/pinned buffer without calling stream.synchronize().
    // Zeroes only alignment padding gaps (< 32 KiB) so cold prefill pays zero multi-100-MiB page faults.
    Status stage_d2h_async(CudaStream& stream, const SequenceKVState& slot, uint32_t prompt_len,
                           void* dst, uint64_t dst_bytes) const;

    Status capture_io(const MgStateIO& io, const SequenceKVState& slot, uint32_t prompt_len,
                      RecurrentStateSnapshot* out);
    Status restore_io(const MgStateIO& io, SequenceKVState& slot, const RecurrentStateSnapshot& snap,
                      uint32_t resume_len);

    // ---- pure layout / validation --------------------------------------------------------------------------------
    struct Layout {
        uint32_t window_rows  = 0;  // min(N, W)
        uint32_t partial_rows = 0;  // N % page_tokens
        uint32_t base         = 0;  // floor(N / page_tokens) * page_tokens
        uint64_t swa          = 0;  // MGSW bytes
        uint64_t pkv          = 0;  // MGPK bytes
        uint64_t off[kMgNumSnapshotSections] = {};
        uint64_t total        = 0;
        uint64_t size_of(uint32_t i) const noexcept { return i == 0 ? swa : pkv; }
    };
    static Layout compute_layout(const MgConfig& c, uint32_t page_tokens, uint32_t prompt_len) noexcept;
    static Status validate_snapshot(const Layout& expected, const RecurrentStateSnapshot& snap, uint32_t resume_len);
    static void   describe_snapshot(const Layout& L, uint32_t prompt_len, RecurrentStateSnapshot* snap);

private:
    bool             pool_bound() const noexcept { return mgr_ != nullptr || pool_fn_ != nullptr; }
    FullLayerKVViews pool_views(const SequenceKVState& slot, uint32_t layer) const;

    MgConfig              cfg_;
    MgSwaGeometry         geo_{};
    uint32_t              page_tokens_ = kv_page_tokens;
    const KVCacheManager* mgr_         = nullptr;
    PoolViewsFn           pool_fn_     = nullptr;
    void*                 pool_ctx_    = nullptr;
};

} // namespace stator::muse_glimmer
