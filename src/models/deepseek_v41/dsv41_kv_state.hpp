#pragma once

// src/models/deepseek_v41/dsv41_kv_state.hpp — Per-sequence DeepSeek-V4.1 attention / compressor / Engram / DSpark state
// and its speculative-verify transaction (contract §3.3, §3.6, §3.7, §5.2, §6.1, §6.4).
//
// Device state of one slot (all `cudaMalloc`; a fixed allocation + a growable pool allocation):
//   swa_ring   U8   [num_layers, 256, 584]       per-layer SWA rings (slot = pos % 256)
//   carry      F32  [ratio-2 sources, 1024]      `[kv_c | sc_c]` of the open ratio-2 group (+ a verify backup copy)
//   ds_ring    U8   [dspark layers, 256, 584]    DSpark context rings (committed positions, plain RoPE)
//   stash_*                                       CED rows entering the first decoder layer (<= 127 rows), incl. the
//                                                 ENCODER-layer DSpark taps of those rows (stash_enc_tap, [3, 127, D])
//   comp       U8   [kv sources][rows_k, 584]    compressed KV (rows_k = ceil(cap / ratio_k) + 1)   } growable pool:
//   ikeys      BF16 [kv sources][rows_k, 128]    lightning-indexer keys                              } cap starts at
// min(max_model_len, 65536) and doubles on demand (ensure_capacity) up to max_model_len, preserving existing rows.
// Layer-20 candidate blocks and top-512 selections are per-pass scratch (never part of the slot state).
//
// Transaction semantics (G1: rejected drafts leave ZERO state mutation):
//   * SWA ring rows / compressed rows / index keys written by rejected rows are invisible: every read is position-gated
//     (`n_vis(q) = floor((q + 1) / r)`, SWA window [max(lo, q - 127), q]) and every position is rewritten before it is
//     first read again. Only host cursors roll back.
//   * The ratio-2 carry: csa2_compress_and_store leaves carry = [kv_c | sc_c] of the pass's last row (rows - 1);
//     `commit_verify` rebuilds it from the pass's per-layer kv_c / sc_c tape row n_commit - 1 (the last committed
//     position, any parity), exactly the R = 1 reference state. `begin_verify` also keeps a backup copy.
//   * The Engram lookback and DSpark context bounds are host cursors advanced only by committed tokens.
//
// `Dsv41SeqCursor` is the pure-host part (unit-testable without CUDA); `Dsv41KvState` owns the device buffers.

#include "dsv41_config.hpp"
#include "dsv41_engram_store.hpp"

#include "stator/cuda_ctx.hpp"
#include "stator/types.hpp"

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <vector>

namespace stator::deepseek_v41 {

inline constexpr uint32_t kDsv41CarryFloats = 2u * kHeadDim;  // [kv_c | sc_c] = 1024 F32
inline constexpr uint32_t kDsv41NumTaps     = 3;               // DSpark target tap slots (main_proj K = 3 * hidden)
inline constexpr uint32_t kDsv41InitialKvCap = 65536;          // initial compressed-pool capacity (positions)
// kDsv41MaxRatio2 (carry tape capacity, enforced by finalize_dsv41_config) lives in dsv41_config.hpp.

// Where the ratio-2 carry of one kv source must come from after a commit.
enum class CarrySource : uint8_t {
    Keep   = 0,  // the pass left the right row in the carry already (or no ratio-2 work happened)
    Tape   = 1,  // copy row `tape_row` of this pass's kv_c / sc_c tape
    Backup = 2,  // restore the pre-verify backup
};

struct CarryPlan {
    CarrySource source   = CarrySource::Keep;
    uint32_t    tape_row = 0;
};

// Pure-host per-sequence cursor.
struct Dsv41SeqCursor {
    uint32_t seq_len    = 0;          // committed positions [0, seq_len)
    uint32_t r0         = 0;          // CED decoder SWA lower bound of this sequence (0 without CED)
    uint32_t ds_ctx_lo  = 0;          // DSpark rings hold committed positions [ds_ctx_lo, ds_ctx_hi)
    uint32_t ds_ctx_hi  = 0;
    EngramLookback lookback;          // last <= 3 committed compressed ids
    // ---- open verify transaction ----
    bool     open       = false;
    uint32_t open_pos0  = 0;
    uint32_t open_rows  = 0;

    void reset() noexcept;

    // Begin a verify pass of `rows` (1..kMaxTokensPerStep) at pos0 == seq_len.
    Status open_verify(uint32_t rows) noexcept;

    // Commit the first `n_commit` (1..open_rows) rows of the open pass: seq_len += n_commit, lookback advanced by the
    // committed compressed ids `committed_c[0..n_commit)`. The device carry fix-up is dsv41_carry_plan(open_pos0,
    // n_commit) (identical for every ratio-2 source).
    Status commit_open(uint32_t n_commit, const int64_t* committed_c) noexcept;

    // Linear (non-transactional) advance by `n` committed rows (prefill chunks / R = 1 decode).
    void advance(uint32_t n, const int64_t* committed_c) noexcept;

    // Roll back to `new_len` <= seq_len. `history_c` = compressed ids of positions [0, new_len) (only the last 3 read).
    void truncate(uint32_t new_len, const int64_t* history_c) noexcept;

    // DSpark: may an anchor at position `p` draft (complete context [max(p - 128, 0), p))?
    bool dspark_ready(uint32_t p) const noexcept;
};

// Ratio-2 carry rule: after committing rows [0, n_commit) of a pass that started at pos0, the carry must hold the row
// of the last committed position q = pos0 + n_commit - 1 (csa2_compress_and_store's "last row" semantics):
// always Tape(n_commit - 1).
CarryPlan dsv41_carry_plan(uint32_t pos0, uint32_t n_commit) noexcept;

// Device bytes of one slot AT CREATION: fixed state + compressed pools at dsv41_initial_kv_cap(max_model_len). The pools
// grow on demand (Dsv41KvState::ensure_capacity, OomGuard-checked), so a 1M-context slot starts at ~150 MiB @ 1214.
uint64_t dsv41_slot_state_bytes(const Dsv41Config& c, uint32_t max_model_len, bool dspark) noexcept;

// Initial compressed-pool capacity in positions: min(max_model_len, 65536).
uint32_t dsv41_initial_kv_cap(uint32_t max_model_len) noexcept;

// Bytes of the compressed KV + index-key pools of one slot at capacity `cap_len` positions.
uint64_t dsv41_pool_bytes(const Dsv41Config& c, uint32_t cap_len) noexcept;

// Next pool capacity: cur_cap when needed_len fits; else cur_cap doubled until >= needed_len, clamped to max_len;
// 0 when needed_len > max_len.
uint32_t dsv41_grow_cap(uint32_t cur_cap, uint32_t needed_len, uint32_t max_len) noexcept;

// Rows of the compressed KV / ikeys pool of a kv source with compress ratio `ratio` for `max_model_len` positions.
uint32_t dsv41_comp_rows(uint32_t max_model_len, uint32_t ratio) noexcept;

// Pure slot-count rule (host-testable): min(max(1, requested_slots), effective_budget / slot_bytes), where
// effective_budget = CudaDevice::kv_budget_bytes(requested_budget). Unbounded (requested_slots) ONLY when meminfo is
// unreadable AND requested_budget == 0; a readable meminfo with zero headroom yields 0 (does not fit). 0 when
// slot_bytes == 0.
uint32_t dsv41_slots_for_budget(bool meminfo_ok, uint64_t requested_budget, uint64_t effective_budget,
                                uint64_t slot_bytes, uint32_t requested_slots) noexcept;

// Slots that fit (dsv41_slots_for_budget over OomGuard::read_meminfo + CudaDevice::kv_budget_bytes, AGENTS.md §2.3);
// cfg.kv_budget_bytes 0 => MemAvailable minus the OS reserve. Fails with OutOfMemory when not even one slot fits.
// Call AFTER the engine's scratch is allocated so MemAvailable already reflects it.
Status dsv41_plan_slots(CudaDevice& dev, uint64_t kv_budget_bytes, uint64_t slot_bytes, uint32_t requested,
                        uint32_t* out_slots);

// A prepared (allocated + zeroed, not yet bound) compressed-pool growth.
struct Dsv41PoolGrowth {
    CudaBuffer buf;
    uint32_t   cap   = 0;   // 0 => nothing prepared
    uint64_t   bytes = 0;   // new pool bytes
    uint64_t   delta = 0;   // new pool bytes - old pool bytes
};

class Dsv41KvState {
public:
    static Status create(CudaDevice& dev, CudaStream& stream, const Dsv41Config& c, uint32_t max_model_len, bool dspark,
                         std::unique_ptr<Dsv41KvState>* out);

    Dsv41SeqCursor&       cursor() noexcept { return cur_; }
    const Dsv41SeqCursor& cursor() const noexcept { return cur_; }

    // New sequence: cursor reset + carries zeroed (stream-ordered). The pools keep their (grown) capacity.
    Status reset(CudaStream& stream);

    // Grow the compressed KV / index-key pools so positions [0, needed_len) fit (doubling from the current capacity,
    // clamped to max_model_len; ContextOverflow beyond it). The growth delta must fit `max_extra_bytes` (the explicit
    // --kv-budget-gb headroom; OutOfMemory otherwise) and the OomGuard; existing rows are copied on `stream`, which is
    // synchronised before the old pool is freed. *reallocated = true when the pool views changed (callers must drop
    // every captured CUDA graph that baked the old views). On ANY failure the existing state is untouched.
    Status ensure_capacity(CudaDevice& dev, CudaStream& stream, uint32_t needed_len, bool* reallocated,
                           uint64_t max_extra_bytes = UINT64_MAX);

    // Two-phase growth (TP = 2 consensus: every rank prepares, the ranks agree, then ALL commit or ALL abort, so the
    // capacity stays identical across ranks): `prepare_growth` checks the budgets and allocates + zeroes the new pool
    // WITHOUT touching the live state (g->cap == 0 when nothing is needed); `commit_growth` copies the rows and swaps;
    // `abort_growth` drops the prepared pool (stream-synchronised first).
    Status prepare_growth(CudaDevice& dev, CudaStream& stream, uint32_t needed_len, uint64_t max_extra_bytes,
                          Dsv41PoolGrowth* g);
    Status commit_growth(CudaStream& stream, Dsv41PoolGrowth* g);
    void   abort_growth(CudaStream& stream, Dsv41PoolGrowth* g) noexcept;

    uint32_t capacity() const noexcept { return cap_len_.load(std::memory_order_relaxed); }
    uint32_t max_len() const noexcept { return max_len_; }
    uint64_t pool_bytes() const noexcept { return pool_bytes_; }

    // Verify transaction (device side + cursor). `begin_verify` backs the ratio-2 carries up.
    Status begin_verify(CudaStream& stream, uint32_t rows);
    // `kvc_tape[i]` / `scc_tape[i]` = F32 [>= rows, 512] kv_c / sc_c outputs of ratio-2 source i in the verify pass.
    Status commit_verify(CudaStream& stream, uint32_t n_commit, const int64_t* committed_c,
                         const BufferView* kvc_tape, const BufferView* scc_tape);
    void   truncate(uint32_t new_len, const int64_t* history_c) noexcept { cur_.truncate(new_len, history_c); }

    // ---- views ----
    BufferView swa_ring(uint32_t layer) const noexcept;            // U8 [256, 584]
    BufferView comp_pool(uint32_t kv_slot) const noexcept;         // U8 [rows_k, 584]
    BufferView ikeys(uint32_t kv_slot) const noexcept;             // BF16 [rows_k, 128]
    BufferView carry(uint32_t r2_idx) const noexcept;              // F32 [1024]
    BufferView ds_ring(uint32_t block) const noexcept;             // U8 [256, 584]
    BufferView stash_x() const noexcept { return stash_x_; }       // BF16 [127, 4 * D]
    BufferView stash_u() const noexcept { return stash_u_; }       // BF16 [127, D]
    BufferView stash_pre() const noexcept { return stash_pre_; }   // F32 [127, 4]
    BufferView stash_post() const noexcept { return stash_post_; } // F32 [127, 4]
    BufferView stash_comb() const noexcept { return stash_comb_; } // F32 [127, 16]
    BufferView stash_enc_tap(uint32_t tap_slot) const noexcept;    // BF16 [127, D] (DSpark slots only; else empty)
    uint32_t   comp_rows(uint32_t kv_slot) const noexcept { return kv_slot < comp_rows_.size() ? comp_rows_[kv_slot] : 0u; }
    uint64_t   bytes() const noexcept { return buf_.size + pool_bytes_; }
    const CudaBuffer& buffer() const noexcept { return buf_; }

private:
    Dsv41KvState() = default;
    void bind_pools(CudaBuffer&& nb, uint32_t cap_len) noexcept;

    Dsv41Config             cfg_;
    uint32_t                max_len_ = 0;
    std::atomic<uint32_t>   cap_len_{0};       // read cross-thread by DeepSeekV41Engine::report()
    uint64_t                pool_bytes_ = 0;
    CudaBuffer              buf_;
    CudaBuffer              pool_buf_;
    Dsv41SeqCursor          cur_;
    uint32_t                num_layers_ = 0;
    uint32_t                num_r2_     = 0;
    uint32_t                ds_layers_  = 0;
    std::vector<uint32_t>   comp_rows_;
    BufferView              swa_;
    std::vector<BufferView> comp_;
    std::vector<BufferView> ikeys_;
    BufferView              carry_;
    BufferView              carry_backup_;
    BufferView              ds_;
    BufferView              stash_x_, stash_u_, stash_pre_, stash_post_, stash_comb_, stash_tap_;
};

} // namespace stator::deepseek_v41
