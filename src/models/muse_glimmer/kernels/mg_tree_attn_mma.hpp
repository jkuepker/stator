#pragma once

// src/models/muse_glimmer/kernels/mg_tree_attn_mma.hpp — Muse-Glimmer-1.5 GQA-grouped warp-MMA tree-masked verify
// attention (SWA ring + paged full, R = 1..64, fused output gate) for multi-branch DFlash-2 tree speculation (sm_121a).
//
// Implemented by mg_tree_attn_mma.cu: `*_mma.cu` => fast-math TU (--use_fast_math). Every numerically relevant FP32
// operation outside the tensor cores is explicit non-ftz PTX (mul.rn / add.rn / sub.rn / div.rn / fma.rn); exp calls
// libdevice __nv_expf directly (fast-math headers would rewrite `expf` to __expf). Warp MMA only
// (mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32, ldmatrix, cp.async) — NO tcgen05 / TMEM. STACK:0 LOCAL:0 for
// every kernel (mg_tree_attn_mma_kernel_attrs_for_test). Every __global__ kernel carries the `mg_` prefix.
//
// PURE C++20 header (ZERO <cuda_runtime.h>): the split / tile plan helpers below are constexpr (`MG_TREE_HD`, i.e.
// __host__ __device__ under nvcc) and shared BITWISE by the kernels and the host property tests.
//
// -------------------------------------------------------------------------------------------------------------------
// Math contract (tolerance, NOT bitwise vs mg_*_attn_tree_exact)
// -------------------------------------------------------------------------------------------------------------------
//   Same arguments, key ranges (mg_tree_key_range), key-row resolution (ring slot p % ring_cap / paged pool for
//   p < hist_len, k_step / v_step row mg_tree_ancestor_at(meta, r, p) for p >= hist_len; a missing ancestor or an
//   unmapped pool slot masks the key), padding / malformed rows (+0.0 before the gate), split-mode selection
//   (partial_f32 != nullptr <=> split-KV) and fused gate as mg_swa_attn_tree_exact / mg_full_attn_tree_exact.
//   Differences: S = Q K^T on the tensor cores (FP32 accumulate), P fed to P @ V as a BF16 hi + lo pair
//   (P = bf16(p) + bf16(p - bf16(p)), ~2^-17 relative), different split / tile boundaries (below) and combine order.
//   => |mma - exact| is a few FP32 ulps before the BF16 rounding (rare 1-ulp BF16 flips after it).
//   Fused gate (gate_bf16 != nullptr): out = bf16(float(bf16(o)) * (1 / (1 + expf(-gate)))) with non-ftz
//   mul.rn / add.rn / div.rn and libdevice expf => for an identical attention BF16 value the gated bits equal
//   mg_attn_gate_exact's.
//
// -------------------------------------------------------------------------------------------------------------------
// Kernel design (GQA G = q_heads / kv_heads = 16: TP=2 rank 16 Q / 1 KV head, TP=1 32 / 2)
// -------------------------------------------------------------------------------------------------------------------
//   * The 16 Q heads of ONE tree row r share node_pos[r], ancestor_mask[r] and the key range [lo_r, hi_r) => they are
//     the 16 M rows of one m16 tile; one warp == one tree row x one kv head. A CTA = 4 warps = 4 consecutive tree rows
//     (kMgTreeMmaRowsPerCta) of one kv head and one history split: the history K / V tile [32 keys x 128] is loaded
//     into SMEM ONCE (cp.async, double-buffered, 272 B padded rows => conflict-free ldmatrix) for all 4 rows.
//   * History keys p < hist_len are cut into splits and 32-key tiles at FIXED positions that depend only on
//     (hist_len, window, ring_cap, split mode) — mg_tree_mma_split_plan: tile_base = floor32(hist_base) where
//     hist_base is the lowest key any valid row can see (the depth-0 row's lo); split s = [tile_base + s * split_len,
//     min(hist_len, tile_base + (s + 1) * split_len)), split_len a multiple of 32. A CTA loads the tiles covering the
//     union of its rows' visible history keys inside the split; the SMEM CONTENT of a tile is the key data of
//     [max(hist_base, split lo), split hi) (unmapped pages and keys outside it zero-filled) — independent of which
//     rows share the CTA. Warp r updates its online softmax ONLY with the tiles holding >= 1 of its visible keys
//     (per-key mask from its own [lo_r, hi_r) and the paged validity), in increasing order.
//   * Path keys p >= hist_len (<= 64) are processed by the LAST split's CTA after its history tiles, per warp, in
//     16-key tiles at hist_len + 16 k (each warp stages its own ancestor rows in a private SMEM slice aliasing the
//     history buffers): no wasted loads of other rows' paths.
//   * Split mode: every CTA writes (m, l, o[128]) FP32 per (row, head, split) into partial_f32 ([rows][q_heads]
//     [kMgTreeMmaMaxSplits][2 + 128], same size as mg_tree_attn_partial_bytes); mg_tree_attn_mma_combine merges the
//     splits in index order. Non-split mode (partial_f32 == nullptr): 1 split, direct epilogue.
//   * Rows-exact (G0 for trees, device vs device): every quantity a warp uses — its key range, the split / tile
//     boundaries, the SMEM tile content, its m16 tile (16 heads of the same row), its update order and the combine
//     order — is a function of (hist_len, node_pos[r], ancestor_mask[r] / ancestors, window, ring_cap, pool, split
//     mode) only => row r of an R-row call is BITWISE identical for every R (1 .. 64) that contains it and every
//     neighbour composition of its CTA.
//
// Rollback: STATOR_NO_MG_TREE_ATTN_MMA=1 (any value but "" / "0") => the engine keeps mg_*_attn_tree_exact. Read ONCE at
// engine init (mg_tree_attn_mma_enabled()); never getenv per step.
//
// Requirements (else ErrorCode::Unsupported, nothing enqueued — fall back to mg_*_attn_tree_exact): head_dim == 128,
// q_heads % kv_heads == 0 with q_heads / kv_heads == 16 (kv_heads >= 1), q_bf16 / out_bf16 4-byte aligned, every
// K / V base pointer (k_step, v_step, k_ring, v_ring / kv.k_pool, kv.v_pool) 16-byte aligned, Full: BF16 pool.
// Same InvalidArgument checks as the exact launchers (rows > 64, null pointers, ring_cap < window or 0, d_meta not
// 8-byte aligned, gate aliasing q, partial_bytes too small / partial not 4-byte aligned, bad pool geometry).
// `rows == 0` => Ok no-op. CUDA-graph capture safe (no allocation / sync / host read of device memory).

#include "../mg_c2r2_helpers.hpp"
#include "../mg_tree_spec.hpp"
#include "mg_kernels.hpp"

#include <cstdint>

namespace stator::muse_glimmer::kernels {

// Rollback environment flag (any value but "" / "0" disables the MMA tree attention).
inline constexpr const char* kMgNoTreeAttnMmaEnv = "STATOR_NO_MG_TREE_ATTN_MMA";

inline constexpr uint32_t kMgTreeMmaGroup        = 16;   // required q_heads / kv_heads (one m16 tile per tree row)
inline constexpr uint32_t kMgTreeMmaRowsPerCta   = 4;    // tree rows (warps) per CTA sharing the history tiles
inline constexpr uint32_t kMgTreeMmaTileKeys     = 32;   // history keys per SMEM tile
inline constexpr uint32_t kMgTreeMmaPathTileKeys = 16;   // path keys per per-warp tile
inline constexpr uint32_t kMgTreeMmaMaxSplits    = 32;   // split-KV limit (== kMgAttnMaxSplits => same workspace)
inline constexpr uint32_t kMgTreeMmaSplitKeys    = 256;  // target history keys per split
inline constexpr uint32_t kMgTreeMmaMinSplitKeys = 128;  // history keys per split floor (short histories)
inline constexpr uint32_t kMgTreeMmaMinSplits    = 4;    // splits wanted before the 256-key target applies
inline constexpr uint32_t kMgTreeMmaSmemRowBytes = 272;  // 128 BF16 + 16 B pad
inline constexpr uint32_t kMgTreeMmaNumKernels   = 8;    // {attention, combine} x {SWA, paged} x {solo, batch}

static_assert(kMgTreeMmaMaxSplits == kMgAttnMaxSplits, "the MMA partial workspace equals the exact one");
static_assert(kMgTreeMmaMinSplitKeys % kMgTreeMmaTileKeys == 0u && kMgTreeMmaSplitKeys % kMgTreeMmaTileKeys == 0u,
              "split targets are whole numbers of tiles");
static_assert(kMgTreeMaxNodes % kMgTreeMmaPathTileKeys == 0u, "path tiles cover a 64-deep path exactly");

// True unless STATOR_NO_MG_TREE_ATTN_MMA is set to a value other than "" / "0". Call ONCE at engine init.
bool mg_tree_attn_mma_enabled() noexcept;

// Partial workspace ([rows][q_heads][kMgTreeMmaMaxSplits] x (m, l, o[128]) FP32) == mg_tree_attn_partial_bytes.
constexpr uint64_t mg_tree_attn_mma_partial_bytes(uint32_t rows, uint32_t q_heads) noexcept {
    return 4ull * rows * q_heads * kMgTreeMmaMaxSplits * (2ull + kMgHeadDim);
}

// Shape gate of the MMA kernels: Ok, or Unsupported (head_dim != 128, kv_heads == 0, q_heads % kv_heads != 0,
// q_heads / kv_heads != 16).
constexpr ErrorCode mg_tree_attn_mma_shape_code(uint32_t q_heads, uint32_t kv_heads, uint32_t head_dim) noexcept {
    if (head_dim != kMgHeadDim) return ErrorCode::Unsupported;
    if (kv_heads == 0u || q_heads == 0u || q_heads % kv_heads != 0u) return ErrorCode::Unsupported;
    if (q_heads / kv_heads != kMgTreeMmaGroup) return ErrorCode::Unsupported;
    return ErrorCode::Ok;
}

// CTAs along the row dimension (4 tree rows each).
constexpr uint32_t mg_tree_attn_mma_row_ctas(uint32_t rows) noexcept {
    return (rows + kMgTreeMmaRowsPerCta - 1u) / kMgTreeMmaRowsPerCta;
}

// ---------------------------------------------------------------------------------------------------------------------
// Split / tile plan (pure; device + host)
// ---------------------------------------------------------------------------------------------------------------------
struct MgTreeMmaSpan {
    int64_t lo = 0;  // [lo, hi); empty <=> hi <= lo (canonical empty: 0, 0)
    int64_t hi = 0;
};

struct MgTreeMmaTiles {
    int64_t  first = 0;  // position of the first tile's key 0
    uint32_t count = 0;  // number of tiles
};

struct MgTreeMmaSplitPlan {
    int64_t  hist_base = 0;                   // lowest history key any valid tree row can see (depth-0 row's lo)
    int64_t  tile_base = 0;                   // hist_base rounded down to a multiple of kMgTreeMmaTileKeys
    uint32_t n_splits  = 1;                   // history splits (>= 1); split n_splits - 1 also owns the path keys
    uint32_t split_len = kMgTreeMmaTileKeys;  // keys per split (multiple of kMgTreeMmaTileKeys)
};

// Lowest key position visible to the depth-0 row (pos == hist) == mg_tree_key_range's lo for that row; lo is
// non-decreasing in pos, so every valid row r (node_pos[r] >= hist) has lo_r >= this. Paged / hist <= 0 => 0.
MG_TREE_HD constexpr int64_t mg_tree_mma_hist_base(int64_t hist, bool paged, uint32_t ring_cap,
                                                   uint32_t window) noexcept {
    if (hist <= 0 || paged) return 0;
    int64_t lo = 0;
    if (window != 0u && hist + 1 > int64_t(window)) lo = hist + 1 - int64_t(window);
    if (hist - int64_t(ring_cap) > lo) lo = hist - int64_t(ring_cap);
    return lo;
}

// Split plan of a tree verify step: a pure function of (hist_len, paged, ring_cap, window, split) — never of rows,
// n_nodes or any per-row datum. split == false => one split covering all history keys. split == true =>
// n = clamp(max(ceil(n_hist / 256), min(4, ceil(n_hist / 128))), 1, 32) (GB10 sweep: 256-key splits win for long
// histories / many rows, >= 4 splits of >= 128 keys for short ones), split_len = round_up(ceil(n_hist / n), 32),
// n_splits = ceil(n_hist / split_len) (every split non-empty) with n_hist = hist - tile_base. hist <= 0 => 1 empty
// split.
MG_TREE_HD constexpr MgTreeMmaSplitPlan mg_tree_mma_split_plan(int64_t hist, bool paged, uint32_t ring_cap,
                                                               uint32_t window, bool split) noexcept {
    MgTreeMmaSplitPlan p{};
    if (hist <= 0) return p;
    constexpr int64_t kT = kMgTreeMmaTileKeys;
    p.hist_base          = mg_tree_mma_hist_base(hist, paged, ring_cap, window);
    p.tile_base          = (p.hist_base / kT) * kT;
    const int64_t n_hist = hist - p.tile_base;  // > 0
    int64_t       want   = 1;
    if (split) {
        const int64_t by_target = (n_hist + int64_t(kMgTreeMmaSplitKeys) - 1) / int64_t(kMgTreeMmaSplitKeys);
        int64_t       by_floor  = (n_hist + int64_t(kMgTreeMmaMinSplitKeys) - 1) / int64_t(kMgTreeMmaMinSplitKeys);
        if (by_floor > int64_t(kMgTreeMmaMinSplits)) by_floor = int64_t(kMgTreeMmaMinSplits);
        want = by_target > by_floor ? by_target : by_floor;
        if (want > int64_t(kMgTreeMmaMaxSplits)) want = int64_t(kMgTreeMmaMaxSplits);
        if (want < 1) want = 1;
    }
    const int64_t raw = (n_hist + want - 1) / want;
    const int64_t len = ((raw + kT - 1) / kT) * kT;
    p.split_len       = uint32_t(len);
    p.n_splits        = uint32_t((n_hist + len - 1) / len);
    return p;
}

// History keys of split s: [tile_base + s * split_len, min(hist, tile_base + (s + 1) * split_len)); empty for
// s >= n_splits or hist <= 0.
MG_TREE_HD constexpr MgTreeMmaSpan mg_tree_mma_split_span(const MgTreeMmaSplitPlan& p, int64_t hist,
                                                          uint32_t s) noexcept {
    MgTreeMmaSpan out{};
    if (hist <= 0 || s >= p.n_splits) return out;
    const int64_t lo = p.tile_base + int64_t(s) * int64_t(p.split_len);
    int64_t       hi = lo + int64_t(p.split_len);
    if (hi > hist) hi = hist;
    if (hi <= lo) return out;
    out.lo = lo;
    out.hi = hi;
    return out;
}

// Intersection of two spans (canonical empty when disjoint).
MG_TREE_HD constexpr MgTreeMmaSpan mg_tree_mma_intersect(int64_t alo, int64_t ahi, int64_t blo, int64_t bhi) noexcept {
    MgTreeMmaSpan out{};
    const int64_t lo = alo > blo ? alo : blo;
    const int64_t hi = ahi < bhi ? ahi : bhi;
    if (hi <= lo) return out;
    out.lo = lo;
    out.hi = hi;
    return out;
}

// History 32-key tiles (aligned to the plan's tile_base) covering keys [lo, hi) (lo >= tile_base); empty span => 0.
MG_TREE_HD constexpr MgTreeMmaTiles mg_tree_mma_hist_tiles(const MgTreeMmaSplitPlan& p, int64_t lo,
                                                           int64_t hi) noexcept {
    MgTreeMmaTiles out{};
    if (hi <= lo) return out;
    constexpr int64_t kT = kMgTreeMmaTileKeys;
    out.first            = p.tile_base + ((lo - p.tile_base) / kT) * kT;
    out.count            = uint32_t((hi - out.first + kT - 1) / kT);
    return out;
}

// Path 16-key tiles at hist + 16 k covering keys [lo, hi) (lo >= hist); empty span => 0.
MG_TREE_HD constexpr MgTreeMmaTiles mg_tree_mma_path_tiles(int64_t hist, int64_t lo, int64_t hi) noexcept {
    MgTreeMmaTiles out{};
    if (hi <= lo) return out;
    constexpr int64_t kP = kMgTreeMmaPathTileKeys;
    out.first            = hist + ((lo - hist) / kP) * kP;
    out.count            = uint32_t((hi - out.first + kP - 1) / kP);
    return out;
}

// ---------------------------------------------------------------------------------------------------------------------
// Launchers
// ---------------------------------------------------------------------------------------------------------------------
// Tree-masked sliding-window GQA attention, MMA path. Arguments / semantics == mg_swa_attn_tree_exact (tolerance, see
// above); additional Unsupported requirements listed above.
Status mg_swa_attn_tree_mma(cudaStream_t stream, const uint16_t* q_bf16, const uint16_t* k_step_bf16,
                            const uint16_t* v_step_bf16, const uint16_t* k_ring_bf16, const uint16_t* v_ring_bf16,
                            uint16_t* out_bf16, float* partial_f32, uint64_t partial_bytes, uint32_t rows,
                            uint32_t q_heads, uint32_t kv_heads, uint32_t head_dim, uint32_t ring_cap, uint32_t window,
                            const MgTreeMetaDev* d_meta, float softmax_scale = kMgSoftmaxScale,
                            const uint16_t* gate_bf16 = nullptr);

// Tree-masked full causal GQA attention over the BF16 paged pool, MMA path. Arguments / semantics ==
// mg_full_attn_tree_exact (tolerance).
Status mg_full_attn_tree_mma(cudaStream_t stream, const uint16_t* q_bf16, const uint16_t* k_step_bf16,
                             const uint16_t* v_step_bf16, const MgPagedKv& kv, uint16_t* out_bf16, float* partial_f32,
                             uint64_t partial_bytes, uint32_t rows, uint32_t q_heads, uint32_t kv_heads,
                             uint32_t head_dim, const MgTreeMetaDev* d_meta, float softmax_scale = kMgSoftmaxScale,
                             const uint16_t* gate_bf16 = nullptr);

// Multi-slot variants (n_slots <= 4, one launch instead of n_slots; rollback STATOR_NO_MG_C2R2_BATCH_Z=1). All buffers
// are the batch-wide bases, slot b owns rows [slots[b].row_off, + rows) of them and of partial_f32. Row slices must be
// disjoint and end at row <= 64. BITWISE equal to one solo call per slot on its slice: both run the same CTA code with
// the same per-slot arguments. kv.block_table is ignored (each slot brings its own). Same error contract as the solo
// calls; on error nothing is enqueued.
Status mg_swa_attn_tree_mma_batch(cudaStream_t stream, const uint16_t* q_bf16, const uint16_t* k_step_bf16,
                                  const uint16_t* v_step_bf16, const MgBatchTreeSlotDesc* slots, uint32_t n_slots,
                                  uint16_t* out_bf16, float* partial_f32, uint64_t partial_bytes, uint32_t rows,
                                  uint32_t q_heads, uint32_t kv_heads, uint32_t head_dim, uint32_t ring_cap,
                                  uint32_t window, float softmax_scale = kMgSoftmaxScale,
                                  const uint16_t* gate_bf16 = nullptr);
Status mg_full_attn_tree_mma_batch(cudaStream_t stream, const uint16_t* q_bf16, const uint16_t* k_step_bf16,
                                   const uint16_t* v_step_bf16, const MgPagedKv& kv, const MgBatchTreeSlotDesc* slots,
                                   uint32_t n_slots, uint16_t* out_bf16, float* partial_f32, uint64_t partial_bytes,
                                   uint32_t rows, uint32_t q_heads, uint32_t kv_heads, uint32_t head_dim,
                                   float softmax_scale = kMgSoftmaxScale, const uint16_t* gate_bf16 = nullptr);

// Test-only resource audit over every mg_* kernel in mg_tree_attn_mma.cu (cudaFuncGetAttributes): max localSizeBytes
// (must be 0), max numRegs, number of kernels inspected (kMgTreeMmaNumKernels).
Status mg_tree_attn_mma_kernel_attrs_for_test(uint32_t* max_local_bytes, uint32_t* max_regs, uint32_t* num_kernels);

} // namespace stator::muse_glimmer::kernels
