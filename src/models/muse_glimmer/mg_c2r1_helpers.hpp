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
MG_C2R1_HD constexpr int32_t mg_c2r1_swa_key_lo(int32_t qp, int32_t hist, uint32_t ring_cap, uint32_t window) noexcept {
    int64_t lo = 0;
    if (window != 0u && int64_t(qp) + 1 > int64_t(window)) lo = int64_t(qp) + 1 - int64_t(window);
    const int64_t rlo = int64_t(hist) - int64_t(ring_cap);
    if (rlo > lo) lo = rlo;
    return int32_t(lo);
}

// First key of a CTA's tile grid: lo (align_mask == 0, per-CTA grid) or lo rounded down to the absolute
// (align_mask + 1)-key grid, which makes every row's tile partition independent of the CTA grouping.
MG_C2R1_HD constexpr int32_t mg_c2r1_tile_anchor(int32_t lo, uint32_t align_mask) noexcept {
    return int32_t(uint32_t(lo) & ~align_mask);
}

// Chunk-relative first row whose drafter taps are ever read: the prefill ingest skips positions < df_lo.
// df_lo == UINT32_MAX (no drafter ingest requested) => no clipping.
constexpr uint32_t mg_c2r1_tap_first_row(uint32_t pos0, uint32_t df_lo) noexcept {
    return (df_lo == UINT32_MAX || df_lo <= pos0) ? 0u : df_lo - pos0;
}

// Rows [r0, r0 + rows) of the chunk clipped to rows >= first.
struct MgTapSpan {
    uint32_t r0;
    uint32_t rows;
};
constexpr MgTapSpan mg_c2r1_tap_span(uint32_t r0, uint32_t rows, uint32_t first) noexcept {
    const uint32_t end = r0 + rows;
    const uint32_t lo  = first > r0 ? first : r0;
    return lo >= end ? MgTapSpan{end, 0u} : MgTapSpan{lo, end - lo};
}

}  // namespace stator::muse_glimmer
