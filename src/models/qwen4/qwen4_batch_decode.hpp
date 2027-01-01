#pragma once

// src/models/qwen4/qwen4_batch_decode.hpp — Phase 3 (v0.3.0) batched R = 1 decode for Qwen4: up to 16 concurrent
// sequences in ONE CUDA Graph step (GraphKey::step_kind = 3, rows = 1, batch_bucket in {1, 2, 4, 8, 16}).
// Pure C++20 (no <cuda_runtime.h>); the device kernels live in kernels/qw4_batch_decode.cu.
//
//   * Qw4BatchCtrl: ONE device-resident control block holding every per-sequence value of the step (position, QSA
//     regime, page table, recurrent / conv / ring / tail / landmark-key pointers). It is refreshed by a single tiny
//     async H2D copy before the graph launch, so the captured graph is never re-captured as positions grow, as
//     sequences flip dense <-> sparse, or as the live batch size changes inside a bucket.
//   * qw4_batch_* launchers: grids are sized for the capture-time `batch_bucket`; blocks with b >= active_count
//     return block-uniformly before any barrier and never touch slot b's pointers or rows.
//   * Qwen4BatchDecodeRunner: ctrl staging ring + capture/replay. Env rollbacks are read on EVERY run_step call
//     (never cached across steps): STATOR_NO_V03_BATCH_DECODE=1 (eager / caller-supplied sequential fallback), the
//     v0.2 STATOR_NO_V02_GRAPHS=1 (eager steps), and the v0.20 STATOR_NO_V20_BATCH_DECODE_V2=1 (re-read once per
//     step into a cached flag the launchers consult, so kernel launches never call getenv).

#include "models/qwen4/kernels/qwen4_kernels.hpp"

#include "stator/cuda_ctx.hpp"
#include "stator/types.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <type_traits>

namespace stator::qwen4 {

inline constexpr uint32_t kMaxBatchDecode     = 16; // concurrent sequences per step
inline constexpr uint32_t kMaxBatchFullLayers = 16; // Qwen4: 10 full-attention layers + 1 MTP layer = 11
inline constexpr uint8_t  kBatchDecodeStepKind = 3; // GraphKey::step_kind of a batched R = 1 decode step

// Bucket of a batch size: 1, 2, 4, 8, 16 (b <= 1 maps to 1; b > kMaxBatchDecode maps to 0).
constexpr uint16_t batch_bucket_of(uint32_t b) noexcept {
    if (b > kMaxBatchDecode) return 0;
    if (b <= 1) return 1;
    if (b <= 2) return 2;
    if (b <= 4) return 4;
    if (b <= 8) return 8;
    return 16;
}

// Per-sequence QSA regime of an R = 1 step: sparse iff the step's position sees more than `budget_groups` complete
// groups. Identical to qw4_step_is_sparse(pos, 1, budget_groups).
inline bool qw4_batch_slot_is_sparse(uint32_t pos, uint32_t budget_groups = kQsaBudgetGroups) noexcept {
    return ((pos + 1u) / QW4_QSA_RATIO) > budget_groups;
}

// Environment toggle (read on every call): set, non-empty and not "0" => true.
inline bool qw4_batch_env_flag_set(const char* name) noexcept {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && !(v[0] == '0' && v[1] == '\0');
}

// ---------------------------------------------------------------------------------------------------------------
// Qw4BatchCtrl. Slot b (0 .. active_count - 1) is one live sequence; slots >= active_count are never dereferenced.
// ---------------------------------------------------------------------------------------------------------------
struct alignas(64) Qw4BatchCtrl {
    uint32_t active_count;                         // 1 .. kMaxBatchDecode live sequences in this step
    uint32_t step_idx;                             // diagnostics counter
    uint32_t flags;
    uint32_t num_full_layers;                      // informational / validation (<= kMaxBatchFullLayers)
    uint32_t pos[kMaxBatchDecode];                 // absolute position of sequence b
    uint32_t sparse[kMaxBatchDecode];              // 1: ((pos + 1) / 4) > budget_groups (QSA), 0: dense causal
    int32_t  ple_ctx0[kMaxBatchDecode];            // PLE history h[pos - 2]
    int32_t  ple_ctx1[kMaxBatchDecode];            // PLE history h[pos - 1]
    const int32_t* page_table[kMaxBatchDecode];    // device page table of sequence b
    float*         gdn_state[kMaxBatchDecode];     // committed GDN state [L_gdn, Hv, 128, 128] F32 (updated in place)
    const uint16_t* gdn_conv_in[kMaxBatchDecode];  // GDN conv ring [L_gdn, 3, C_gdn] BF16
    uint16_t*       gdn_conv_out[kMaxBatchDecode]; // next ring (must not alias gdn_conv_in[b])
    const uint16_t* ple_ring_in[kMaxBatchDecode];  // PLE conv ring [9, C_ple] BF16
    uint16_t*       ple_ring_out[kMaxBatchDecode]; // next ring (must not alias ple_ring_in[b])
    const uint16_t* qsa_tail_in[kMaxBatchDecode];  // QSA raw-k tail [L_full, 4, 128] BF16 (read by compress)
    uint16_t*       qsa_tail_out[kMaxBatchDecode]; // written by tail_commit (may equal qsa_tail_in[b])
    uint16_t*       qsa_keys[kMaxBatchDecode][kMaxBatchFullLayers]; // landmark key pool [Gcap, 128] BF16 per slot / layer
    uint8_t         _pad[48];
};

static_assert(std::is_trivially_copyable_v<Qw4BatchCtrl>, "Qw4BatchCtrl must be trivially copyable");
static_assert(std::is_standard_layout_v<Qw4BatchCtrl>, "Qw4BatchCtrl must be standard layout");
static_assert(alignof(Qw4BatchCtrl) == 64, "Qw4BatchCtrl is cache-line aligned");
static_assert(sizeof(Qw4BatchCtrl) % 64 == 0, "Qw4BatchCtrl is a whole number of cache lines");
static_assert(sizeof(Qw4BatchCtrl) == 3392, "Qw4BatchCtrl layout");
static_assert(sizeof(void*) == 8, "Qw4BatchCtrl assumes 64-bit pointers");
static_assert(offsetof(Qw4BatchCtrl, active_count) == 0, "Qw4BatchCtrl::active_count offset");
static_assert(offsetof(Qw4BatchCtrl, pos) == 16, "Qw4BatchCtrl::pos offset");
static_assert(offsetof(Qw4BatchCtrl, sparse) == 80, "Qw4BatchCtrl::sparse offset");
static_assert(offsetof(Qw4BatchCtrl, ple_ctx0) == 144, "Qw4BatchCtrl::ple_ctx0 offset");
static_assert(offsetof(Qw4BatchCtrl, ple_ctx1) == 208, "Qw4BatchCtrl::ple_ctx1 offset");
static_assert(offsetof(Qw4BatchCtrl, page_table) == 272, "Qw4BatchCtrl::page_table offset");
static_assert(offsetof(Qw4BatchCtrl, gdn_state) == 400, "Qw4BatchCtrl::gdn_state offset");
static_assert(offsetof(Qw4BatchCtrl, qsa_keys) == 1296, "Qw4BatchCtrl::qsa_keys offset");
static_assert(offsetof(Qw4BatchCtrl, _pad) == 3344, "Qw4BatchCtrl::_pad offset");

// ---------------------------------------------------------------------------------------------------------------
// Batched kernel dispatch arguments. All strides are in ELEMENTS; 0 means "dense / natural" exactly like the eager
// Qwen4Kernels argument structs. Views must cover `batch_bucket` rows (the capture-time row count).
// ---------------------------------------------------------------------------------------------------------------
struct BatchPleConvArgs {
    BufferView gn;          // BF16 [batch_bucket, gn_stride]
    BufferView w;           // BF16 [channels, 4]
    BufferView g;           // BF16 [batch_bucket, g_stride]
    BufferView x;           // BF16 [batch_bucket, x_stride] in / out
    BufferView ple_out;     // BF16 [batch_bucket, ple_stride] (write_ple)
    uint32_t   batch_bucket = 1;
    uint32_t   channels     = 8192;
    uint32_t   gn_stride    = 0;
    uint32_t   g_stride     = 0;
    uint32_t   x_stride     = 0;
    bool       write_ple    = false;
    uint32_t   ple_stride   = 0;
};

struct BatchGdnConvArgs {
    BufferView mixed;       // BF16 [batch_bucket, x_stride] pre-conv
    BufferView w;           // BF16 [channels, 4]
    BufferView y;           // BF16 [batch_bucket, y_stride]
    uint32_t   batch_bucket   = 1;
    uint32_t   gdn_layer_idx  = 0; // 0 .. L_gdn - 1 (offset into the per-slot ring / state)
    uint32_t   channels       = 8192;
    uint32_t   x_stride       = 0;
    uint32_t   y_stride       = 0;
};

struct BatchGdnRecurrentArgs {
    BufferView qkv;         // BF16 [batch_bucket, qkv_stride] post-conv (q | k | v)
    BufferView beta;        // F32 [batch_bucket, beta_stride]
    BufferView g;           // F32 [batch_bucket, g_stride]
    BufferView out;         // BF16 [batch_bucket, out_stride] (write_out)
    uint32_t   batch_bucket  = 1;
    uint32_t   gdn_layer_idx = 0;
    uint32_t   hv            = 32;
    uint32_t   hk            = 16;
    uint32_t   qkv_stride    = 0; // 0 => 2*hk*128 + hv*128
    uint32_t   beta_stride   = 0; // 0 => hv
    uint32_t   g_stride      = 0; // 0 => hv
    uint32_t   out_stride    = 0; // 0 => hv*128
    bool       write_out     = true;
};

struct BatchRopeArgs {
    BufferView x;           // BF16
    BufferView inv_freq;    // F32 [32]
    BufferView y;           // BF16 (may alias x)
    uint32_t   batch_bucket  = 1;
    uint32_t   heads         = 1;
    uint32_t   head_dim      = 256;
    uint32_t   x_row_stride  = 0;
    uint32_t   x_head_stride = 0;
    uint32_t   y_row_stride  = 0;
    uint32_t   y_head_stride = 0;
};

struct BatchKvAppendArgs {
    BufferView k, v;            // BF16 [batch_bucket, *_row_stride]
    BufferView k_pool, v_pool;  // BF16 paged pools (shared by all slots; per-slot page tables in the ctrl block)
    uint32_t   batch_bucket = 1;
    uint32_t   hk           = 2;
    uint32_t   head_dim     = 256;
    uint32_t   page_tokens  = 256;
    uint32_t   k_row_stride = 0;
    uint32_t   v_row_stride = 0;
};

struct BatchQsaCompressArgs {
    BufferView k_rows;      // BF16 [batch_bucket, k_stride] raw indexer k
    BufferView w_norm;      // BF16 [128]
    BufferView inv_freq;    // F32 [32]
    uint32_t   batch_bucket   = 1;
    uint32_t   full_layer_idx = 0;
    uint32_t   k_stride       = 0;
    float      eps            = kRmsEps;
};

struct BatchQsaTailCommitArgs {
    BufferView k_rows;      // BF16 [batch_bucket, k_stride]
    uint32_t   batch_bucket   = 1;
    uint32_t   full_layer_idx = 0;
    uint32_t   k_stride       = 0;
};

struct BatchQsaScoreArgs {
    BufferView q;           // BF16 [batch_bucket, q_row_stride]
    BufferView scores;      // F32 [batch_bucket, score_stride]
    uint32_t   batch_bucket   = 1;
    uint32_t   full_layer_idx = 0;
    uint32_t   n_heads        = 4;
    uint32_t   q_row_stride   = 0;
    uint32_t   q_head_stride  = 128;
    uint32_t   score_stride   = 0; // capture-time column capacity (>= any cg); REQUIRED > 0
};

struct BatchQsaTopkArgs {
    BufferView scores;      // F32 [batch_bucket, score_stride]
    BufferView sel;         // I32 [batch_bucket, sel_stride]
    BufferView sel_count;   // U32 [batch_bucket]
    uint32_t   batch_bucket  = 1;
    uint32_t   budget_groups = kQsaBudgetGroups;
    uint32_t   score_stride  = 0;
    uint32_t   sel_stride    = 0; // 0 => budget_groups
};

struct BatchAttnDecodeArgs {
    BufferView q;           // BF16 (after q_norm + rope)
    BufferView gate;        // BF16 output gate
    BufferView k_pool, v_pool;
    BufferView sel;         // I32 [batch_bucket, sel_stride]
    BufferView sel_count;   // U32 [batch_bucket]
    BufferView out;         // BF16
    uint32_t   batch_bucket   = 1;
    uint32_t   heads          = 16;
    uint32_t   hk             = 2;
    uint32_t   head_dim       = 256;
    uint32_t   page_tokens    = 256;
    uint32_t   q_row_stride   = 0;
    uint32_t   q_head_stride  = 0;
    uint32_t   g_row_stride   = 0;
    uint32_t   g_head_stride  = 0;
    uint32_t   o_row_stride   = 0;
    uint32_t   o_head_stride  = 0;
    uint32_t   sel_stride     = kQsaBudgetGroups;
    float      scale          = 0.0f; // 0 => 1 / sqrt(head_dim)
};

// ---------------------------------------------------------------------------------------------------------------
// Host launchers (defined in kernels/qw4_batch_decode.cu). `ctrl` is a DEVICE pointer to a Qw4BatchCtrl
// (Qwen4BatchDecodeRunner::device_ctrl()). Capture-time validation depends only on batch_bucket / geometry.
// ---------------------------------------------------------------------------------------------------------------
Status qw4_batch_ple_conv(CudaStream& s, const Qw4BatchCtrl* ctrl, const BatchPleConvArgs& a);
Status qw4_batch_gdn_conv(CudaStream& s, const Qw4BatchCtrl* ctrl, const BatchGdnConvArgs& a);
Status qw4_batch_gdn_recurrent(CudaStream& s, const Qw4BatchCtrl* ctrl, const BatchGdnRecurrentArgs& a);
Status qw4_batch_rope64(CudaStream& s, const Qw4BatchCtrl* ctrl, const BatchRopeArgs& a);
Status qw4_batch_kv_append(CudaStream& s, const Qw4BatchCtrl* ctrl, const BatchKvAppendArgs& a);
Status qw4_batch_qsa_compress(CudaStream& s, const Qw4BatchCtrl* ctrl, const BatchQsaCompressArgs& a);
Status qw4_batch_qsa_tail_commit(CudaStream& s, const Qw4BatchCtrl* ctrl, const BatchQsaTailCommitArgs& a);
Status qw4_batch_qsa_score(CudaStream& s, const Qw4BatchCtrl* ctrl, const BatchQsaScoreArgs& a);
Status qw4_batch_qsa_topk(CudaStream& s, const Qw4BatchCtrl* ctrl, const BatchQsaTopkArgs& a);
Status qw4_batch_attn_decode(CudaStream& s, const Qw4BatchCtrl* ctrl, const BatchAttnDecodeArgs& a);

// ---------------------------------------------------------------------------------------------------------------
// v0.20 batch-decode V2 kernels (qw4_batch_attn_decode_v2, qw4_batch_qsa_score_v2), 0-bit identical to the v0.3 /
// vec256 kernels. Rollback STATOR_NO_V20_BATCH_DECODE_V2 (set, non-empty, not "0"). The value is CACHED (zero getenv
// per kernel launch): it is (re)read by qw4_batch_decode_v2_refresh_env(), which Qwen4BatchDecodeRunner::init and
// every run_step call (once per step, outside capture) invoke, so toggling the variable takes effect at the next
// step. Tests driving the launchers directly call qw4_batch_decode_v2_refresh_env() after setenv / unsetenv.
// Defined in qwen4_batch_decode.cpp.
// ---------------------------------------------------------------------------------------------------------------
bool qw4_batch_decode_v2_enabled() noexcept;
void qw4_batch_decode_v2_refresh_env() noexcept;

// Host-side launch counters of the attention / score paths (test observability; defined in qw4_batch_decode.cu).
struct Qw4BatchV20Counters {
    uint64_t attn_v2     = 0; // qw4_batch_attn_decode_v2
    uint64_t attn_vec256 = 0; // qw4_batch_attn_decode_vec256 (16 streams)
    uint64_t score_v2    = 0; // qw4_batch_qsa_score_v2
    uint64_t score_v1    = 0; // qw4_batch_qsa_score
};
Qw4BatchV20Counters qw4_batch_v20_counters_for_test() noexcept;
// cudaFuncGetAttributes (max localSizeBytes / numRegs) over {attn_vec256, attn_v2, score_v2} (STACK / LOCAL / REG gate).
Status qw4_batch_v20_func_attrs_for_test(uint32_t* max_local, uint32_t* max_regs, uint32_t* n_kernels);

// ---------------------------------------------------------------------------------------------------------------
// Runner
// ---------------------------------------------------------------------------------------------------------------
class Qwen4BatchDecodeRunner final {
public:
    static constexpr uint32_t kStagingSlots = 8; // pinned staging ring (a slot is reused only after its H2D ran)

    // STATOR_NO_V03_BATCH_DECODE set (non-empty, not "0") => false. Re-read on every call.
    static bool batch_decode_enabled() noexcept;
    // batch_decode_enabled() && STATOR_NO_V02_GRAPHS not set.
    static bool graphs_enabled() noexcept;

    // {1, 2, 4, 8, 16} for 1 .. 16; 0 for 0 or > 16.
    static uint16_t bucket_of(uint32_t active_count) noexcept;

    static GraphKey make_key(uint32_t active_count, uint8_t spec_mode = 0, uint8_t flags = 0) noexcept;

    Status init(CudaDevice& device);

    const Qw4BatchCtrl* device_ctrl() const noexcept;
    Qw4BatchCtrl&       host_ctrl() noexcept { return host_ctrl_; }
    BufferView          ctrl_view() const noexcept;

    // Writes `ctrl` to a pinned staging slot and enqueues ONE async H2D copy into the device ctrl block.
    // Must be called OUTSIDE graph capture.
    Status update_ctrl_async(CudaStream& stream, const Qw4BatchCtrl& ctrl);

    // Validation, then:
    //   STATOR_NO_V03_BATCH_DECODE set : rollback_eager_fn() if supplied (the caller runs B sequential single-sequence
    //                                    steps itself), else update_ctrl_async + record_step_fn() eagerly. Counts
    //                                    eager_steps and rollback_steps; never captures or replays.
    //   !allow_graphs or STATOR_NO_V02_GRAPHS set : update_ctrl_async + record_step_fn() eagerly (eager_steps).
    //   otherwise                      : update_ctrl_async (outside capture), then replay the graph of `key`, capturing
    //                                    record_step_fn() the first time (graph_captures / graph_replays).
    Status run_step(CudaStream& stream, const GraphKey& key, const Qw4BatchCtrl& ctrl,
                    const std::function<Status()>& record_step_fn,
                    const std::function<Status()>& rollback_eager_fn = {},
                    bool allow_graphs = true);

    void invalidate(CudaStream& stream) noexcept;

    uint64_t graph_captures() const noexcept { return graph_captures_; }
    uint64_t graph_replays() const noexcept { return graph_replays_; }
    uint64_t eager_steps() const noexcept { return eager_steps_; }
    uint64_t rollback_steps() const noexcept { return rollback_steps_; }

private:
    CudaBuffer   ctrl_dev_;                    // device Qw4BatchCtrl (256 B aligned)
    CudaBuffer   staging_;                     // pinned mapped ring: kStagingSlots x Qw4BatchCtrl
    Qw4BatchCtrl host_ctrl_{};
    std::array<uint64_t, kStagingSlots> slot_event_{}; // event value recorded after each slot's H2D
    uint32_t     slot_used_ = 0;               // bit i set once slot i has a recorded event
    uint32_t     next_slot_ = 0;
    uint64_t     graph_captures_ = 0;
    uint64_t     graph_replays_  = 0;
    uint64_t     eager_steps_    = 0;
    uint64_t     rollback_steps_ = 0;
    bool         inited_         = false;
};

static_assert(std::is_final_v<Qwen4BatchDecodeRunner>, "Qwen4BatchDecodeRunner must be final (AGENTS.md §3.1)");

// ===============================================================================================================
// Round 1 Cross-Slot Batched MTP Verify (c = 2..4 greedy slots, rollback STATOR_NO_Q4_R1_BATCH_MTP=1).
//
// Packs B in [2, 4] active greedy decoding slots into one contiguous R_total <= 16 row batch (each slot s owns
// [cu_seqlens[s], cu_seqlens[s + 1]) with R_s = 1 + K_s <= 8 rows), so all dense / shared-expert / lm_head weights
// stream ONCE across all slots while keeping routed MoE strictly rows-exact (`nvfp4_moe_exact_chunked`, 0-bit
// identical to c = 1 spec=off; opt-in `STATOR_Q4_R1_BATCH_MTP_MOE_MMA=1` enables grouped MoE MMA for A/B sweeps).
// Per-slot GDN / PLE / QSA attention read dynamic pos0 / sparse / page_table from device Qw4StepCtrl[B] refreshed
// via one async H2D copy outside graph capture; bounded LRU graph cache (cap 32) evicts the least-recently-used
// `cudaGraphExec_t` without ever invalidating c == 1 graphs.
// ===============================================================================================================
inline constexpr const char* kBatchMtpDisableEnv   = "STATOR_NO_Q4_R1_BATCH_MTP";
inline constexpr uint32_t    kBatchMtpMinSlots     = 2u;
inline constexpr uint32_t    kBatchMtpMaxSlots     = 4u;
inline constexpr uint32_t    kBatchMtpMaxTotalRows = kMaxBatchDecode; // 16
inline constexpr uint32_t    kBatchMtpDefaultK     = 3u;              // B=2..4 => up to R_total = 16
inline constexpr uint32_t    kBatchMtpDraftStride  = 16u;             // 64 B cache-line aligned int32 stride (>= 9)
inline constexpr uint32_t    kBatchMtpGraphCap     = 32u;             // bounded LRU graph cache capacity
inline constexpr uint8_t     kBatchMtpStepKind     = 8u;              // distinct from 0..7 (decode/verify/draft/batch/commit/chain/dflash)

static_assert(kBatchMtpDraftStride >= kMaxTokensPerStep + 1u && (kBatchMtpDraftStride * sizeof(int32_t)) % 64u == 0u,
              "kBatchMtpDraftStride must fit anchor+drafts and be 64-byte cache-line aligned");

struct BatchMtpSlotSpec {
    uint32_t slot_idx = 0;
    uint32_t pos0     = 0;
    uint32_t k_draft  = 0;
    uint32_t gdn_cur  = 0;
    uint32_t conv_cur = 0;
    uint32_t ple_cur  = 0;
};

struct BatchMtpLayout {
    uint32_t n_slots    = 0;
    uint32_t total_rows = 0;
    uint32_t slot_idx[kBatchMtpMaxSlots]{};
    uint32_t orig_idx[kBatchMtpMaxSlots]{}; // index into caller's input array before canonical slot_idx sort
    uint32_t pos0[kBatchMtpMaxSlots]{};
    uint32_t k_draft[kBatchMtpMaxSlots]{};
    uint32_t row_count[kBatchMtpMaxSlots]{};
    uint32_t cu_seqlens[kBatchMtpMaxSlots + 1u]{};
    uint32_t row_to_slot[kBatchMtpMaxTotalRows]{};
    uint32_t row_pos[kBatchMtpMaxTotalRows]{};
    uint32_t gdn_cur[kBatchMtpMaxSlots]{};
    uint32_t conv_cur[kBatchMtpMaxSlots]{};
    uint32_t ple_cur[kBatchMtpMaxSlots]{};
    bool     valid = false;
};

// Pure host planner: sorts specs canonically by slot_idx ascending (rejecting duplicates / invalid counts),
// clamps per-slot k_draft to [0, kMaxTokensPerStep - 1] and trims largest k_drafts round-robin so total_rows
// fits `max_total_rows` (<= kBatchMtpMaxTotalRows), and populates disjoint contiguous slices.
BatchMtpLayout plan_batch_mtp_layout(const BatchMtpSlotSpec* specs, uint32_t n_slots,
                                     uint32_t max_total_rows = kBatchMtpMaxTotalRows) noexcept;

// Independent greedy chain verification for one slot inside a packed batch verify pass.
// `dtok_slot` has length k_draft + 1 ([0] = anchor, [1..k_draft] = drafts); `mb_slot` has length k_draft + 1
// (exact greedy targets for rows [0..k_draft]). Returns n_commit = accepted + 1 and writes emitted tokens.
uint32_t batch_mtp_verify_slot_chain(const int32_t* dtok_slot, const int32_t* mb_slot, uint32_t k_draft,
                                     uint32_t* out_accepted, int32_t* out_emitted) noexcept;

// Pure phase-ordering planner for BatchMtp drafting: enforces that ALL catch-up flushes (which rewrite shared
// pinned sc.mtp_ids / sc.mtp_pos) and ALL host MorphSpec draft fills run strictly BEFORE ANY GPU MTP neural
// draft chain is enqueued (eliminating host/GPU races on shared scratch buffers).
enum class BatchMtpDraftOpKind : uint8_t { Catchup = 0, MorphFill = 1, NeuralDraft = 2 };

struct BatchMtpDraftOp {
    BatchMtpDraftOpKind kind = BatchMtpDraftOpKind::Catchup;
    uint32_t            slot = 0; // canonical batch slot index 0..n_slots-1
};

struct BatchMtpDraftPlan {
    std::array<BatchMtpDraftOp, kBatchMtpMaxSlots * 2u> ops{};
    uint32_t count = 0;
};

BatchMtpDraftPlan plan_batch_mtp_draft_phases(uint32_t n_slots, const uint32_t* k_draft, const bool* used_morph,
                                              const bool* needs_catchup) noexcept;

// Canonical key identifying a captured BatchMtp CUDA graph (independent of pos0 / sparse / page_table, which
// live in the device Qw4StepCtrl[B] array).
struct BatchMtpGraphDesc {
    uint8_t  n_slots = 0;
    uint8_t  flags   = 0;
    uint16_t slot_idx[kBatchMtpMaxSlots]{};
    uint8_t  row_count[kBatchMtpMaxSlots]{};
    uint8_t  cur_bits[kBatchMtpMaxSlots]{}; // bit 0: gdn_cur, bit 1: conv_cur, bit 2: ple_cur

    bool operator==(const BatchMtpGraphDesc& o) const noexcept {
        if (n_slots != o.n_slots || flags != o.flags) return false;
        for (uint32_t s = 0; s < n_slots; ++s) {
            if (slot_idx[s] != o.slot_idx[s] || row_count[s] != o.row_count[s] || cur_bits[s] != o.cur_bits[s]) {
                return false;
            }
        }
        return true;
    }
};

inline BatchMtpGraphDesc make_batch_mtp_graph_desc(const BatchMtpLayout& lay, uint8_t flags) noexcept {
    BatchMtpGraphDesc d{};
    d.n_slots = static_cast<uint8_t>(lay.n_slots);
    d.flags   = flags;
    for (uint32_t s = 0; s < lay.n_slots && s < kBatchMtpMaxSlots; ++s) {
        d.slot_idx[s]  = static_cast<uint16_t>(lay.slot_idx[s]);
        d.row_count[s] = static_cast<uint8_t>(lay.row_count[s]);
        d.cur_bits[s]  = static_cast<uint8_t>((lay.gdn_cur[s] & 1u) | ((lay.conv_cur[s] & 1u) << 1) |
                                              ((lay.ple_cur[s] & 1u) << 2));
    }
    return d;
}

// Round 2 (rollback STATOR_NO_Q4_R2_BATCH_MTP_V2=1): the ping-pong cursors live in Qw4StepCtrl::flags, so the key is only
// (live slot set, rows per slot, flags) and a cursor flip never captures a new graph.
inline constexpr uint8_t kBatchMtpGraphFlagCursorFree = 1u << 7;
inline BatchMtpGraphDesc make_batch_mtp_graph_desc_v2(const BatchMtpLayout& lay, uint8_t flags) noexcept {
    BatchMtpGraphDesc d = make_batch_mtp_graph_desc(lay, static_cast<uint8_t>(flags | kBatchMtpGraphFlagCursorFree));
    for (uint8_t& c : d.cur_bits) c = 0u;
    return d;
}

// Row order of the batched MTP draft forward over the neural slots of a layout: deepest first (ties by batch slot), so
// the slots still drafting at depth j are always the row prefix [0, rows_at[j]).
struct BatchMtpDraftRows {
    uint32_t n     = 0;                          // neural slots
    uint32_t k_max = 0;
    uint32_t slot[kBatchMtpMaxSlots]{};          // batch slot of draft row i
    uint32_t k[kBatchMtpMaxSlots]{};             // its depth, non-increasing
    uint32_t rows_at[kMaxTokensPerStep]{};       // rows active at depth j < k_max
};
BatchMtpDraftRows plan_batch_mtp_draft_rows(uint32_t n_slots, const uint32_t* k_draft, const bool* used_morph) noexcept;

// True bounded cap-32 LRU table for BatchMtp CUDA graphs (opaque `void*` exec handles so this header stays
// pure C++20 without <cuda_runtime.h>). When full, evicts the least-recently-used entry and returns its
// previous `exec` handle for destruction by the caller.
class BatchMtpGraphCache final {
public:
    enum class Lookup : uint8_t { Hit = 0, Capture = 1, EvictAndCapture = 2 };

    Lookup   lookup_or_reserve(const BatchMtpGraphDesc& desc, uint32_t* out_slot,
                               void** out_evicted_exec = nullptr) noexcept;
    void     set_slot_exec(uint32_t slot, void* exec) noexcept;
    void*    slot_exec(uint32_t slot) const noexcept;
    void     rollback_slot(uint32_t slot) noexcept;
    void     clear() noexcept;

    uint32_t size() const noexcept { return count_; }
    uint64_t hits() const noexcept { return hits_; }
    uint64_t captures() const noexcept { return captures_; }
    uint64_t evictions() const noexcept { return evictions_; }

private:
    struct Entry {
        BatchMtpGraphDesc desc{};
        uint64_t          last_used = 0;
        void*             exec      = nullptr;
        bool              valid     = false;
    };
    std::array<Entry, kBatchMtpGraphCap> entries_{};
    uint32_t count_     = 0;
    uint64_t clock_     = 0;
    uint64_t hits_      = 0;
    uint64_t captures_  = 0;
    uint64_t evictions_ = 0;
};

struct Qw4StepCtrl; // defined in kernels/qw4_graph_ctrl.cuh

// Device Qw4StepCtrl[kBatchMtpMaxSlots] staging ring + bounded LRU graph runner for cross-slot batched MTP verify.
class Qwen4BatchMtpRunner final {
public:
    static constexpr uint32_t kStagingSlots = 8;

    Qwen4BatchMtpRunner() = default;
    ~Qwen4BatchMtpRunner();
    Qwen4BatchMtpRunner(const Qwen4BatchMtpRunner&) = delete;
    Qwen4BatchMtpRunner& operator=(const Qwen4BatchMtpRunner&) = delete;

    Status init(CudaDevice& device);
    const Qw4StepCtrl* device_ctrl(uint32_t slot_in_batch) const noexcept;
    Status update_ctrls_async(CudaStream& stream, const Qw4StepCtrl* ctrls, uint32_t n_slots);
    Status run_step(CudaStream& stream, const BatchMtpGraphDesc& desc, const Qw4StepCtrl* ctrls, uint32_t n_slots,
                    const std::function<Status()>& record_step_fn, bool allow_graphs = true);
    void   invalidate(CudaStream* stream = nullptr) noexcept;

    uint64_t graph_captures() const noexcept { return cache_.captures(); }
    uint64_t graph_replays() const noexcept { return cache_.hits(); }
    uint64_t graph_evictions() const noexcept { return cache_.evictions(); }
    uint64_t eager_steps() const noexcept { return eager_steps_; }

private:
    CudaBuffer        ctrls_dev_; // Qw4StepCtrl[kBatchMtpMaxSlots]
    CudaBuffer        staging_;   // pinned mapped ring: kStagingSlots x Qw4StepCtrl[kBatchMtpMaxSlots]
    std::array<uint64_t, kStagingSlots> slot_event_{};
    uint32_t          slot_used_   = 0;
    uint32_t          next_slot_   = 0;
    uint64_t          eager_steps_ = 0;
    BatchMtpGraphCache cache_;
    bool              inited_      = false;
};

static_assert(std::is_final_v<Qwen4BatchMtpRunner>, "Qwen4BatchMtpRunner must be final (AGENTS.md §3.1)");

// Round 1 observability counters (atomic; read by GPU tests to verify BatchMtp and single-pass mid-snap executed).
void     qwen4_r1_reset_counters() noexcept;
void     qwen4_r1_note_batch_mtp_step() noexcept;
void     qwen4_r1_note_single_pass_mid_snap() noexcept;
uint64_t qwen4_r1_batch_mtp_steps() noexcept;
// Round 2 (reset by qwen4_r1_reset_counters too): batched B-row draft forwards and payoff-gate probes executed.
void     qwen4_r2_note_batch_draft() noexcept;
void     qwen4_r2_note_batch_probe() noexcept;
uint64_t qwen4_r2_batch_drafts() noexcept;
uint64_t qwen4_r2_batch_probes() noexcept;
uint64_t qwen4_r1_single_pass_mid_snaps() noexcept;

} // namespace stator::qwen4
