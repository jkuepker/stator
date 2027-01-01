// src/models/muse_glimmer/mg_c2r1_helpers.hpp — pure helpers of the Campaign 2 Round 1 prefill paths (SWA kBM = 192
// KV reuse, DFlash tap clip). No CUDA dependency: the kernel and the host tests compile the SAME functions.
#pragma once

#include <cstdint>

#if defined(__CUDACC__)
#define MG_C2R1_HD __host__ __device__ __forceinline__
#else
#define MG_C2R1_HD inline
#endif

namespace stator::muse_glimmer {

inline constexpr const char* kMgC2R1SwaBm192Env   = "STATOR_MG_C2R1_SWA_BM192";
inline constexpr const char* kMgNoC2R1SwaBm192Env = "STATOR_NO_MG_C2R1_SWA_BM192";
inline constexpr const char* kMgNoC2R1TapClipEnv  = "STATOR_NO_MG_C2R1_TAP_CLIP";

// Rollback rule: unset / "" / "0" => feature on, anything else => off.
constexpr bool mg_c2r1_killed(const char* v) noexcept {
    return v != nullptr && v[0] != '\0' && !(v[0] == '0' && v[1] == '\0');
}

// First key position visible to the query at position qp in an SWA layer: the sliding window (0 => unlimited) and the
// ring capacity behind the committed history `hist`.
MG_C2R1_HD constexpr int64_t mg_c2r1_swa_key_lo64(int64_t qp, int32_t hist, uint32_t ring_cap,
                                                  uint32_t window) noexcept {
    int64_t lo = 0;
    if (window != 0u && qp + 1 > int64_t(window)) lo = qp + 1 - int64_t(window);
    const int64_t rlo = int64_t(hist) - int64_t(ring_cap);
    if (rlo > lo) lo = rlo;
    return lo;
}
MG_C2R1_HD constexpr int32_t mg_c2r1_swa_key_lo(int32_t qp, int32_t hist, uint32_t ring_cap, uint32_t window) noexcept {
    return int32_t(mg_c2r1_swa_key_lo64(qp, hist, ring_cap, window));
}

// First key of a CTA's tile grid: lo (align_mask == 0, per-CTA grid) or lo rounded down to the absolute
// (align_mask + 1)-key grid, which makes every row's tile partition independent of the CTA grouping.
MG_C2R1_HD constexpr int32_t mg_c2r1_tile_anchor(int32_t lo, uint32_t align_mask) noexcept {
    return int32_t(uint32_t(lo) & ~align_mask);
}

// ---- KV-reuse kernel geometry. Flat row f (T * G of them, G per position) has position base + f / g; a CTA owns rows
// [f0, f_end) and streams keys [t_base, blk_hi) in tiles of bk keys. All of it is 64-bit: base may be near INT32_MAX.
MG_C2R1_HD constexpr int64_t mg_reuse_row_pos(int32_t base, uint32_t f, uint32_t g) noexcept {
    return int64_t(base) + int64_t(f / g);
}

// First key of the tile grid: key_min rounded down to the absolute bk-key grid (bk a power of two).
MG_C2R1_HD constexpr int64_t mg_reuse_tile_base(int64_t key_min, uint32_t bk) noexcept {
    return key_min & ~(int64_t(bk) - 1);
}

// Tiles of bk keys covering [t_base, blk_hi).
MG_C2R1_HD constexpr uint32_t mg_reuse_num_tiles(int64_t t_base, int64_t blk_hi, uint32_t bk) noexcept {
    return uint32_t((blk_hi - t_base + int64_t(bk) - 1) / int64_t(bk));
}

// Every row of the CTA sees every key of tile [t0, t0 + bk): qp_first = position of its first row (the earliest last
// visible key), lo_last = first visible key of its last row (the latest one).
MG_C2R1_HD constexpr bool mg_reuse_full_tile(int64_t t0, uint32_t bk, int64_t qp_first, int64_t lo_last) noexcept {
    return t0 >= lo_last && t0 + int64_t(bk) - 1 <= qp_first;
}

// Tile-relative visible keys lo <= j <= hi of one row, clamped to 0 <= lo <= bk and -1 <= hi < bk so that the
// per-key compares stay 32-bit. Nothing is visible to a padding row (valid == false).
struct MgKeySpan {
    int32_t lo;
    int32_t hi;
};
MG_C2R1_HD constexpr MgKeySpan mg_reuse_key_span(bool valid, int64_t qp, int64_t key_lo, int64_t t0,
                                                 uint32_t bk) noexcept {
    if (!valid) return MgKeySpan{0, -1};
    const int64_t n  = int64_t(bk);
    const int64_t lo = key_lo - t0, hi = qp - t0;
    return MgKeySpan{int32_t(lo < 0 ? 0 : (lo > n ? n : lo)), int32_t(hi < -1 ? -1 : (hi >= n ? n - 1 : hi))};
}

// Chunk-relative first row whose drafter taps are ever read: the prefill ingest skips positions < df_lo.
// df_lo == UINT32_MAX (no drafter ingest requested) => no clipping.
constexpr uint32_t mg_c2r1_tap_first_row(uint32_t pos0, uint32_t df_lo) noexcept {
    return (df_lo == UINT32_MAX || df_lo <= pos0) ? 0u : df_lo - pos0;
}

// Rows [r0, r0 + rows) of the chunk clipped to rows >= first ({0, 0} when nothing is left).
struct MgTapSpan {
    uint32_t r0;
    uint32_t rows;
};
constexpr MgTapSpan mg_c2r1_tap_span(uint32_t r0, uint32_t rows, uint32_t first) noexcept {
    const uint64_t end = uint64_t(r0) + uint64_t(rows);
    const uint32_t lo  = first > r0 ? first : r0;
    return lo >= end ? MgTapSpan{0u, 0u} : MgTapSpan{lo, uint32_t(end - lo)};  // end - lo <= rows
}

// Sets the tap clip for the lifetime of the scope; every exit path restores 0 (no clipping).
class MgTapClipScope {
public:
    MgTapClipScope(uint32_t& clip, uint32_t first) noexcept : clip_(clip) { clip_ = first; }
    ~MgTapClipScope() { clip_ = 0u; }
    MgTapClipScope(const MgTapClipScope&)            = delete;
    MgTapClipScope& operator=(const MgTapClipScope&) = delete;

private:
    uint32_t& clip_;
};

}  // namespace stator::muse_glimmer
