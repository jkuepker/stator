#pragma once

// src/models/qwen4/qwen4_state_codec.hpp — Qwen4 per-slot recurrent state + `RecurrentStateCodec`.
//
// Qwen4SlotState (one per KV-manager slot, bound through `SequenceKVState::family`):
//   gdn_state[2]  F32  [L_gdn, Hv, 128, 128]  (index `gdn_cur` = committed; the other half is the verify / replay target)
//   gdn_conv[2]   BF16 [L_gdn, 3, C_gdn]      (ping-pong: gdn_conv requires state_out != state_in)
//   gdn_tape      U8   [L_gdn, 7, tape_row]   (commit-by-replay tape, one contiguous [7, tape_row] block per GDN layer)
//   ple_ring[2]   BF16 [9, hc * D]            (ping-pong: ple_conv requires ring_out != ring_in)
//   ple_ctx       I32  [2]                    (last two ids; [EOS, EOS] at sequence start) — host side
//   qsa_tail      BF16 [L_kv, 4, 128]         (raw indexer k of the incomplete group, slot = pos % 4)
//   qsa_keys[l]   BF16 [ceil(max_len/4)+1, 128] per KV layer (contiguous QSA pool read by the kernels; full pages are
//                 mirrored into the paged KV pool's index plane before radix insertion, see mirror_qsa_keys_to_pool)
//   spec_xprev    BF16 [hc * D]               (MTP only: pre-mixer trunk stream of the last committed row)
// `L_kv` = full-attention layers (+1 when the MTP layer is active: it owns KV-plane / QSA index `num_full()`).
//
// Snapshot sections (layout v1, offsets 16 KiB aligned; captured exactly at a 64-token grid point N):
//   GDNS gdn_state[cur] | GDNC gdn_conv[cur] | QSAT qsa_tail | PLEC ple_ring[cur] ++ ple_ctx |
//   PKVS for each KV layer: K rows | V rows | QSA keys of the partially filled pool page [floor_page(N), N)
//
// Layout, validation and (de)serialization are pure host code driven through `StateIO` (function-pointer table), so the
// whole codec is testable without a GPU (tests/qwen4/test_qwen4_state.cpp) while production binds `StateIO` to a
// `CudaStream` (async copies + a single synchronize at the end).

#include "qwen4_config.hpp"
#include "qwen4_constants.hpp"

#include "cache/kv_pool_views.hpp" // FullLayerKVViews (src/cache, cache lane)

#include "stator/cuda_ctx.hpp"
#include "stator/kv_cache.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

namespace stator::qwen4 {

// Data-movement table. All copies are stream-ordered for the CUDA binding; `sync` makes them visible to the host.
struct StateIO {
    void* ctx = nullptr;
    Status (*d2h)(void* ctx, void* dst, const BufferView& src, uint64_t bytes) = nullptr;
    Status (*h2d)(void* ctx, const BufferView& dst, const void* src, uint64_t bytes) = nullptr;
    Status (*d2d)(void* ctx, const BufferView& dst, const BufferView& src, uint64_t bytes) = nullptr;
    Status (*zero)(void* ctx, const BufferView& dst, uint64_t bytes) = nullptr;
    Status (*sync)(void* ctx) = nullptr;
};
StateIO make_stream_io(CudaStream& stream) noexcept;  // production: async copies on `stream`
StateIO make_host_io() noexcept;                      // tests: BufferView::host_ptr memcpy (no device)

struct Qwen4SlotState final : FamilySlotState {
    // Owning allocations (empty for host-backed test states, where `host_backing` owns the bytes).
    std::vector<CudaBuffer>               storage;
    std::vector<std::vector<uint8_t>>     host_backing;

    std::array<BufferView, 2> gdn_state;
    std::array<BufferView, 2> gdn_conv;
    BufferView                gdn_tape;
    std::array<BufferView, 2> ple_ring;
    BufferView                qsa_tail;
    BufferView                spec_xprev;       // invalid unless MTP is active
    std::vector<BufferView>   qsa_keys;         // [num_kv_layers]
    uint32_t gdn_cur  = 0;
    uint32_t conv_cur = 0;
    uint32_t ple_cur  = 0;
    int32_t  ple_ctx[2] = {0, 0};
    uint32_t qsa_groups_cap = 0;
    uint32_t num_kv_layers  = 0;
    bool     mtp            = false;

    // Device-backed slot (production). Zero-initialises every recurrent buffer through `stream`.
    static Status create(CudaDevice& device, CudaStream& stream, const Qwen4Config& cfg, uint32_t max_model_len,
                         bool mtp, std::unique_ptr<Qwen4SlotState>* out);
    // Host-backed slot (tests): every view points at `host_backing` memory (dev_addr == host pointer).
    static Status create_host(const Qwen4Config& cfg, uint32_t max_model_len, bool mtp,
                              std::unique_ptr<Qwen4SlotState>* out);

    // Zero every recurrent buffer and reset cursors / n-gram context (cold admission).
    Status   reset(const StateIO& io, int32_t eos);
    uint64_t wired_bytes() const noexcept;
    // Wired (device-resident, non-demand-paged) buffers, for residency accounting.
    template <class Fn>
    void for_each_wired(Fn&& fn) const {
        for (uint32_t i = 0; i < 2; ++i) {
            fn(gdn_state[i]);
            fn(gdn_conv[i]);
            fn(ple_ring[i]);
        }
        fn(gdn_tape);
        fn(qsa_tail);
        if (spec_xprev.valid()) fn(spec_xprev);
    }
};

class Qwen4StateCodec final : public RecurrentStateCodec {
public:
    // `page_tokens` = EngineConfig::kv_page_tokens used for the KVPoolGeometry; `mtp` = the MTP layer is an extra KV layer.
    Qwen4StateCodec(const Qwen4Config& cfg, uint32_t page_tokens, bool mtp);

    // The manager is created with this codec, so the back-pointer is bound right after KVCacheManager::create.
    void set_manager(const KVCacheManager* mgr) noexcept { mgr_ = mgr; }

    // Pool-plane accessor override (tests bind a host-backed fake pool; production resolves through `mgr_`).
    using PoolViewsFn = FullLayerKVViews (*)(void* ctx, const SequenceKVState& slot, uint32_t layer);
    void set_pool_views(PoolViewsFn fn, void* ctx) noexcept { pool_fn_ = fn; pool_ctx_ = ctx; }

    ModelFamily family() const noexcept override { return ModelFamily::Qwen4; }
    uint16_t layout_version() const noexcept override;
    uint32_t resume_granularity() const noexcept override;
    uint32_t max_resume_backoff() const noexcept override { return 0; }
    uint32_t min_pass_rows() const noexcept override { return 0; }
    bool     is_snapshot_boundary(int32_t token_id) const noexcept override;
    uint64_t snapshot_bytes(const SequenceKVState& slot, uint32_t prompt_len) const noexcept override;
    Status   capture(const SequenceKVState& slot, CudaStream& stream, uint32_t prompt_len,
                     RecurrentStateSnapshot* out) override;
    Status   restore(SequenceKVState& slot, CudaStream& stream, const RecurrentStateSnapshot& snap,
                     uint32_t resume_len) override;

    // Same as capture()/restore() but over an explicit data-movement table (GPU-free in tests).
    Status capture_io(const StateIO& io, const SequenceKVState& slot, uint32_t prompt_len, RecurrentStateSnapshot* out);
    Status restore_io(const StateIO& io, SequenceKVState& slot, const RecurrentStateSnapshot& snap, uint32_t resume_len);

    // Copy the QSA keys of every FULL page of [0, n_tokens) into the pool's index plane (before radix insertion).
    Status mirror_qsa_keys_to_pool(const StateIO& io, const SequenceKVState& slot, uint32_t n_tokens) const;
    // Same without trailing `io.sync(io.ctx)` (for async post-token-0 staging on a secondary stream).
    Status mirror_qsa_keys_to_pool_async(const StateIO& io, const SequenceKVState& slot, uint32_t n_tokens) const;

    // ---- Round 1 single-pass floor64(P) mid-chunk checkpoint + async capture hooks -----------------------------
    // Device checkpoint captured mid-pass at row `floor64(P)` (D2D ~0.29 ms) so [0..P) runs in ONE 40-layer pass
    // and token 0 is emitted before the 64+ MB D2H / radix-insert / SSD-write runs asynchronously.
    struct MidSnapSource {
        const SequenceKVState* slot       = nullptr;
        uint32_t               prompt_len = 0;
        BufferView             gdn_state;
        BufferView             gdn_conv;
        BufferView             qsa_tail;
        BufferView             ple_ring;
        int32_t                ple_ctx[2] = {0, 0};
    };

    // ---- pure layout / validation (static, no state; the unit-testable core) -------------------------------------
    struct Layout {
        uint64_t gdn_state = 0, gdn_conv = 0, qsa_tail = 0, ple = 0, pkv = 0;
        uint64_t off[kNumSnapshotSections] = {};
        uint64_t total = 0;
        uint32_t partial_rows = 0, partial_groups = 0, base = 0;
        uint64_t size_of(uint32_t i) const noexcept {
            const uint64_t s[kNumSnapshotSections] = {gdn_state, gdn_conv, qsa_tail, ple, pkv};
            return s[i];
        }
    };
    static Layout compute_layout(const Qwen4Config& cfg, uint32_t page_tokens, bool mtp, uint32_t prompt_len) noexcept;
    // Validates family / layout version / section count / per-section tag, size and 16 KiB-aligned in-bounds offsets.
    static Status validate_snapshot(const Layout& expected, const RecurrentStateSnapshot& snap, uint32_t resume_len);
    // Fill `snap` section table + identity for a payload laid out as `L` (does not touch payload bytes).
    static void   describe_snapshot(const Layout& L, uint32_t prompt_len, RecurrentStateSnapshot* snap);

    // Enqueue async D2H of all 5 snapshot sections into a caller-owned pinned buffer (no `io.sync`).
    // When `mid_src != nullptr` and matches (&slot, prompt_len), sections 0..3 read from `mid_src` (device checkpoint
    // at floor64(P)); section 4 (PKVS) reads [L.base .. prompt_len) from `slot` (append-only, untouched by tail rows).
    Status stage_snapshot_d2h_async(const StateIO& io, const SequenceKVState& slot, const MidSnapSource* mid_src,
                                    uint32_t prompt_len, void* dst_pinned, uint64_t dst_bytes,
                                    Layout* out_layout = nullptr) const;

    // Bind a mid-pass checkpoint source for a synchronous `capture_io` call (clears after use or via nullptr).
    void set_mid_snap_source(const MidSnapSource* src) noexcept { mid_snap_src_ = src; }
    // Bind a prebuilt snapshot (copied out of pinned staging after async D2H completed) so `KVCacheManager::capture_prompt_snapshot`
    // inserts it into RAM/SSD without repeating D2H or synchronizing the compute stream.
    void set_prebuilt_snapshot(const SequenceKVState* slot, uint32_t prompt_len, RecurrentStateSnapshot&& snap) noexcept;
    void clear_prebuilt_snapshot() noexcept;

private:
    uint32_t kv_layers() const noexcept { return cfg_.num_full() + (mtp_ ? 1u : 0u); }
    bool     pool_bound() const noexcept { return mgr_ != nullptr || pool_fn_ != nullptr; }
    FullLayerKVViews pool_views(const SequenceKVState& slot, uint32_t layer) const;

    Qwen4Config            cfg_;
    uint32_t               page_tokens_         = 256;
    bool                   mtp_                 = false;
    const KVCacheManager*  mgr_                 = nullptr;
    PoolViewsFn            pool_fn_             = nullptr;
    void*                  pool_ctx_            = nullptr;
    const MidSnapSource*   mid_snap_src_        = nullptr;
    const SequenceKVState* prebuilt_slot_       = nullptr;
    uint32_t               prebuilt_prompt_len_ = 0;
    RecurrentStateSnapshot prebuilt_snap_{};
};

// ---------------------------------------------------------------------------------------------------------------
// Round 1 single-pass floor64(P) prefill planner (rollback STATOR_NO_Q4_R1_SINGLE_PASS_SNAP=1, latched at init).
// Pure host function tested across P = 1..8192, 64n, 64n+-1, cold/warm/partial-hit resume cursors.
// ---------------------------------------------------------------------------------------------------------------
inline constexpr const char* kSinglePassSnapDisableEnv = "STATOR_NO_Q4_R1_SINGLE_PASS_SNAP";

struct PrefillPassPlan {
    uint32_t start         = 0;
    uint32_t end           = 0;
    uint32_t rows          = 0;
    uint32_t snap_at       = 0;     // floor64(P) captured by this pass, or 0 if none
    uint32_t mid_snap_rows = 0;     // > 0 iff snap_at lies strictly inside (start, end): mid_snap_rows = snap_at - start
    bool     end_snap      = false; // true iff snap_at == end (state at end of pass is the snapshot boundary)
    bool     is_last       = false; // end == prompt_len
};

inline PrefillPassPlan plan_single_pass_prefill(uint32_t pos, uint32_t prompt_len, uint32_t max_rows,
                                                uint32_t pass_cap, bool capture_enabled,
                                                bool single_pass_enabled, bool mid_snap_ready) noexcept {
    PrefillPassPlan p{};
    if (pos >= prompt_len || pass_cap == 0u) return p;
    const uint32_t ns     = (prompt_len / kResumeGranularity) * kResumeGranularity;
    const uint32_t cap_at = (capture_enabled && ns > pos) ? ns : 0u;
    const uint32_t step   = max_rows < 1u ? 1u : (max_rows > pass_cap ? pass_cap : max_rows);
    uint32_t       end    = (prompt_len - pos < step) ? prompt_len : (pos + step);

    if (cap_at != 0u && pos < cap_at && end > cap_at) {
        const uint32_t mid_rows = cap_at - pos;
        const bool can_mid = single_pass_enabled && mid_snap_ready && ((pos % kResumeGranularity) == 0u) &&
                             mid_rows >= kResumeGranularity;
        if (can_mid) {
            p.snap_at       = cap_at;
            p.mid_snap_rows = mid_rows;
            p.end_snap      = false;
        } else {
            end             = cap_at;
            p.snap_at       = cap_at;
            p.mid_snap_rows = 0u;
            p.end_snap      = true;
        }
    } else if (cap_at != 0u && end == cap_at) {
        p.snap_at       = cap_at;
        p.mid_snap_rows = 0u;
        p.end_snap      = true;
    }

    p.start   = pos;
    p.end     = end;
    p.rows    = end - pos;
    p.is_last = (end == prompt_len);
    return p;
}

// Per-slot buffer sizes (also used by the engine for scratch accounting and by tests).
uint64_t gdn_state_bytes(const Qwen4Config& c) noexcept;  // ONE half: [L_gdn, Hv, 128, 128] F32
uint64_t gdn_conv_bytes(const Qwen4Config& c) noexcept;   // ONE half: [L_gdn, 3, C] BF16
uint64_t ple_ring_bytes(const Qwen4Config& c) noexcept;   // ONE half: [9, hc * D] BF16
uint64_t qsa_tail_bytes(uint32_t kv_layers) noexcept;     // [L_kv, 4, 128] BF16
uint64_t gdn_tape_bytes(const Qwen4Config& c) noexcept;   // [L_gdn, 7, tape_row] U8

} // namespace stator::qwen4
