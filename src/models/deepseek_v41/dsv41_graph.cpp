// src/models/deepseek_v41/dsv41_graph.cpp — DeepSeekV41Engine: forward graph (contract §2–§6), CED bounded-replay
// prefill (§3.7), R = 1 decode, R = 2..8 rows-exact verify, DSpark / Suffix speculative decoding, TP = 2 lockstep and the
// scheduler. See dsv41_graph.hpp for the design summary.
//
// KERNEL-LANE COUPLING: every device op is a frozen `kernels::` launcher from kernels/dsv41_kernels.hpp (argument order
// verified against that header), the shared `st_dispatch_sample_*` sampler (stator/kernels.hpp), or a CudaStream copy.
//
// Layout workarounds (no dedicated reorder / convert kernels exist in the frozen contract):
//   * grouped wo_a (R > 1): attention output [R, G, 4096] -> group-major [G, R, 4096] and the per-group outputs
//     [G, R, 1024] -> [R, G * 1024] are row gathers through `embed_lookup_sharded` (a raw uint16 row copy, ids = perm;
//     target passes use md.perm_in / perm_out written per pass, DSpark draft blocks the constant d_perm_in / out).
//   * DSpark taps [3, R, D] -> [R, 3D] concat: same row gather.
//   * AllGather results are rank-major [W, R, X]: the mHC kernels consume that layout natively (gathered_partials);
//     TP = 2 Engram raw records [W, R, cols/W, 264] -> [R, 24, 264] are re-interleaved by ONE embed_lookup_sharded row
//     gather (bit-exact uint16 copy of the FP8 / UE8M0 bytes, ids = md.eng_perm); DSpark candidates (F32 / I32 records)
//     likewise through one gather each (constant md.d_cand_perm); full logits use per-(rank, row) D2D copies.
//   * Host-written pinned metadata groups (pass / draft / commit) are guarded by recorded stream events (fence_*), not
//     full stream synchronisations: a decode step syncs only at its host decision points (drafts, greedy targets).
//   * TP = 2 embedding: the owning rank's row is non-zero, the other is zero: mhc_post_only(streams = 0, post = 1,
//     comb = 0) sums the gathered halves rank-0-first straight into all 4 streams (exact).
//   * MoE partials are F32 (exl3_moe_routed writes F32); they travel as raw 16-bit words through all_gather_bf16 and
//     are summed rank-0-first in FP32 by the mHC kernels (partials_f32 = true). Wave 2B: on TP = 2 without
//     strict_rows_exact they are cast to BF16 first (half the RoCE bytes; partials_f32 = false at every consumer).
//   * Wave 2C: grouped wo_a runs as ONE exl3_grouped_linear over row-major [R, Gl, 4096] (no transposes); the
//     per-group loop + perm gathers below remain as the STATOR_NO_DS41_GROUPED_WOA=1 fallback.
//   * Lightning-indexer workspace: the frozen header gives no size function; calls are row-blocked so that each block
//     gets rows * (n_vis_max * 9/8 + 16384) * 4 bytes (scores + block maxima + candidate positions).

#include "dsv41_graph.hpp"

#include "dsv41_config.hpp"
#include "dsv41_constants.hpp"
#include "dsv41_engram_store.hpp"
#include "dsv41_kv_state.hpp"
#include "dsv41_weights.hpp"
#include "kernels/dsv41_kernels.hpp"

#include "format/hash.hpp"
#include "kernels/host_sampling.hpp"

#include "stator/collective.hpp"
#include "stator/cuda_ctx.hpp"
#include "stator/kernels.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace stator::deepseek_v41 {

namespace {

#define DS41_TRY(expr)                    \
    do {                                  \
        Status _st = (expr);              \
        if (!_st.ok()) return _st;        \
    } while (0)

namespace kn = ::stator::deepseek_v41::kernels;
using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

bool env_flag(const char* name) noexcept {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && !(v[0] == '0' && v[1] == '\0');
}

inline constexpr uint32_t kMaxPassRows     = 4096;  // encoder chunk / full prefill rows per pass (upper bound)
inline constexpr uint32_t kHeadRowBlock    = 64;    // logits rows per head block (prompt_logprobs)
inline constexpr uint32_t kDsCands         = 64;    // DSpark top candidates per rank (contract §6.2: K_c = 64)
inline constexpr uint32_t kCtxCommitRows   = 128;   // DSpark context rows per commit block (only the last 128 matter)
inline constexpr uint32_t kMaxEngramSlots  = kDsv41MaxEngramLayers;  // == config bound == Engram store job slots
inline constexpr uint64_t kIdxScratchCap   = 512ull << 20;  // lightning-indexer workspace cap (row-blocked)
inline constexpr uint32_t kMaxBatchStreams = 4;     // decode streams batched into one target pass (R_total <= 8)
// Batched pass shapes that may be captured. A shape = ordered (slot, rows) of its streams: 4 slots give 11 shapes with
// spec off and up to 144 with per-stream drafts. Shapes beyond the cap stay eager (bounds graph memory).
inline constexpr uint32_t kMaxBatchGraphs  = 64;
// Adaptive DSpark confidence cut (per slot): starts at 0.40, EWMA of the accept rate moves it within [0.20, 0.75].
inline constexpr float    kCutInit = 0.40f, kCutMin = 0.20f, kCutMax = 0.75f, kCutStep = 0.05f;
inline constexpr float    kAccEwmaAlpha = 0.20f, kAccHigh = 0.75f, kAccLow = 0.35f;
inline constexpr uint32_t kProfDecodeEvery = 16;   // STATOR_DS41_PROFILE=1: summary every 16 decode steps
static_assert(kMaxBatchStreams <= kEngramMaxSegments, "one Engram segment per batched stream");

enum class PassKind : uint8_t { Full = 0, Encoder = 1, Replay = 2 };
enum class HeadKind : uint8_t { None = 0, Greedy = 1, Logits = 2 };
enum class Phase : uint8_t { Encoder = 0, Replay = 1, FullPrefill = 2, Decode = 3 };
enum class DraftSrc : uint8_t { None = 0, DSpark = 1, Suffix = 2 };

// One stream's contiguous row slice of a (possibly batched) target pass.
struct PassSeg {
    Dsv41KvState*  st     = nullptr;
    uint32_t       slot   = 0;
    const int32_t* ids    = nullptr;  // host token ids of the slice
    const int64_t* hist_c = nullptr;  // compressed ids of the stream's positions [0, pos0) (Engram lookback)
    uint32_t       pos0   = 0;        // position of the slice's first row
    uint32_t       row0   = 0;        // first pass row of the slice
    uint32_t       rows   = 0;
};

// One target pass (prepare_pass writes its metadata, enqueue_pass records the device work). Single-stream passes fill
// the scalar fields (normalised into seg[0]); batched decode passes (B = 2..4 streams) fill seg[0 .. nseg) directly.
// Everything row-wise runs once on all `rows`; only the KV-state-touching CSA2 steps loop over the segments.
struct PassCtx {
    Dsv41KvState*  st        = nullptr;
    uint32_t       slot      = 0;
    const int32_t* ids       = nullptr;  // host token ids of the rows
    const int64_t* hist_c    = nullptr;  // compressed ids of positions [0, pos0) (Engram lookback)
    uint32_t       pos0      = 0;
    uint32_t       rows      = 0;
    PassKind       kind      = PassKind::Full;
    HeadKind       head      = HeadKind::None;
    bool           taps      = false;    // write DSpark taps at the target tap layers
    bool           exact     = true;     // rows-exact kernels
    int32_t        min_swa   = 0;        // decoder SWA clamp (CED replay / CED-equivalent full prefill)
    uint64_t       eng_ticket[kMaxEngramSlots] = {};
    uint32_t       nseg      = 0;        // 0 => single stream (scalar fields)
    std::array<PassSeg, kMaxBatchStreams> seg{};
};

void normalize_segments(PassCtx& pc) noexcept {
    if (pc.nseg != 0u) return;
    pc.nseg = 1;
    PassSeg& s = pc.seg[0];
    s.st = pc.st;
    s.slot = pc.slot;
    s.ids = pc.ids;
    s.hist_c = pc.hist_c;
    s.pos0 = pc.pos0;
    s.row0 = 0;
    s.rows = pc.rows;
}

// Per-stage profiler buckets (STATOR_DS41_PROFILE=1).
enum ProfBucket : uint32_t {
    kPAttnExl3 = 0, kPCsa2Idx, kPCsa2Attn, kPMoeRoute, kPMoeShared, kPMoeRouted, kPMhc, kPEngramWait, kPEngramGpu,
    kPRoceAg, kPHead, kPDsDraft, kPDsCommit, kPTpSync, kPGraphReplay, kPCount
};
constexpr const char* kProfNames[kPCount] = {"attn_exl3", "csa2_idx", "csa2_attn", "moe_route", "moe_shared",
                                             "moe_routed", "mhc", "engram_wait", "engram_gpu", "roce_ag", "head",
                                             "ds_draft", "ds_commit", "tp_sync", "graph_replay"};

#define DS41_PROF_CAT2(a, b) a##b
#define DS41_PROF_CAT(a, b) DS41_PROF_CAT2(a, b)
// Scoped stage timer (no-op unless profiling; never inside a CUDA-graph capture). Only inside Impl member functions.
#define DS41_PROF(bucket) ProfScope DS41_PROF_CAT(ds41_prof_, __LINE__)(this, (bucket))

// Teacher-forced log-softmax row -> top-k entries (+ the actual token when outside the top-k).
std::vector<LogprobEntry> logprob_row(const float* l, uint32_t V, uint32_t top_k, int32_t actual) {
    double mx = -std::numeric_limits<double>::infinity();
    for (uint32_t i = 0; i < V; ++i) mx = std::max(mx, double(l[i]));
    double se = 0.0;
    for (uint32_t i = 0; i < V; ++i) se += std::exp(double(l[i]) - mx);
    const double lse = mx + std::log(se);
    auto better = [&](int32_t a, int32_t b) { return l[a] > l[b] || (l[a] == l[b] && a < b); };
    const uint32_t k = std::min(top_k, V);
    std::vector<int32_t> idx(V);
    for (uint32_t i = 0; i < V; ++i) idx[i] = static_cast<int32_t>(i);
    if (k > 0) std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), better);
    std::vector<LogprobEntry> out;
    out.reserve(k + 1u);
    bool have_actual = false;
    for (uint32_t r = 0; r < k; ++r) {
        LogprobEntry e{};
        e.token_id = idx[r];
        e.logprob = static_cast<float>(double(l[idx[r]]) - lse);
        e.rank = static_cast<int32_t>(r + 1u);
        out.push_back(e);
        if (idx[r] == actual) have_actual = true;
    }
    if (!have_actual && actual >= 0 && static_cast<uint32_t>(actual) < V) {
        int32_t rank = 1;
        for (uint32_t i = 0; i < V; ++i) {
            if (better(static_cast<int32_t>(i), actual)) ++rank;
        }
        LogprobEntry e{};
        e.token_id = actual;
        e.logprob = static_cast<float>(double(l[actual]) - lse);
        e.rank = rank;
        out.push_back(e);
    }
    return out;
}

// (value desc, id asc) with NaN losing to everything (shared greedy comparator).
inline bool better_cand(float va, int32_t ia, float vb, int32_t ib) noexcept {
    const bool na = std::isnan(va), nb = std::isnan(vb);
    if (na != nb) return nb;
    if (na) return ia < ib;
    if (va != vb) return va > vb;
    return ia < ib;
}

// ---- TP = 2 lockstep channel (rank 0 -> rank 1) ------------------------------------------------------------------------
enum class TpKind : uint32_t {
    Heartbeat = 0,
    Admit     = 1,  // payload = serialized request; seq_id = request sequence
    Prefill   = 2,  // one prefill action of seq_id (encoder chunk / full chunk / replay); arg0 = cursor cross-check
    Decode    = 3,  // one decode / spec step of seq_id; flags bit0 cancel, bit1 spec_rt; arg0 = seq_len cross-check
    Release   = 4,  // rank 0 dropped seq_id before it finished on rank 1 (cancel during admission)
    Debug     = 5,  // payload = Dsv41DebugOptions + prompt ids
    Logprobs  = 6,  // payload = prompt ids
    Shutdown  = 7,
    DecodeBatch = 8,  // one batched decode step; arg0 = B, payload = TpBatchEntry[B]; flags / arg1 = spec knobs
};
inline constexpr uint32_t kTpMagic = 0x44533431u;  // "DS41"
inline constexpr uint32_t kTpFlagCancel = 1u;
inline constexpr uint32_t kTpFlagSpecRt = 2u;
constexpr auto kTpHeartbeat = std::chrono::milliseconds(500);

struct TpCmd {
    uint32_t magic;
    uint32_t kind;
    uint64_t seq;            // strictly increasing command sequence
    uint32_t seq_id;
    uint32_t arg0;
    uint32_t arg1;
    uint32_t flags;
    uint64_t payload_bytes;
    uint64_t checksum;       // FNV-1a over the bytes before it
};
static_assert(std::is_trivially_copyable_v<TpCmd> && sizeof(TpCmd) == 48, "TpCmd is a padding-free 48 B POD");

// Per-spec-step draft decision of rank 0 (control-plane broadcast inside decode_step on BOTH ranks). Drafts and DSpark
// confidences are the only host decisions computed from rank-local (non-gathered) device results; making rank 0's
// decision authoritative keeps the verify width R -- and therefore every later collective count -- identical.
struct TpDraftSync {
    uint32_t magic;
    uint32_t k;
    uint32_t seq_len;
    uint32_t gen;
    uint32_t src;      // DraftSrc of rank 0's drafts (suffix bookkeeping / adaptive cut follow rank 0)
    uint32_t reserved;
    int32_t  ids[kMaxTokensPerStep];
};
static_assert(std::is_trivially_copyable_v<TpDraftSync> && sizeof(TpDraftSync) == 24u + 4u * kMaxTokensPerStep,
              "TpDraftSync is a padding-free POD");

// One stream of a TpKind::DecodeBatch command.
struct TpBatchEntry {
    uint32_t seq_id;
    uint32_t seq_len;  // cross-check
    uint32_t cancel;   // latched cancel flag
    uint32_t reserved;
};
static_assert(std::is_trivially_copyable_v<TpBatchEntry> && sizeof(TpBatchEntry) == 16u, "TpBatchEntry is 16 B");

uint64_t fnv1a(const void* p, size_t n) noexcept {
    const auto* b = static_cast<const uint8_t*>(p);
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) {
        h ^= b[i];
        h *= 1099511628211ull;
    }
    return h;
}

uint64_t tp_checksum(const TpCmd& c) noexcept { return fnv1a(&c, offsetof(TpCmd, checksum)); }

struct TpReqHeader {
    uint64_t request_id;
    uint64_t seed;
    uint64_t sp_seed;
    float    temperature, top_p, min_p;
    int32_t  top_k;
    uint32_t max_tokens, min_tokens, has_seed, ignore_eos;
    uint32_t n_prompt, n_stop, n_bias, magic;
};
static_assert(std::is_trivially_copyable_v<TpReqHeader> && sizeof(TpReqHeader) == 72, "TpReqHeader is 72 B");

std::vector<uint8_t> tp_pack_request(const GenerationRequest& r, uint64_t seed) {
    const SamplingParams& sp = r.sampling;
    TpReqHeader h{};
    h.request_id = r.request_id;
    h.seed = seed;
    h.sp_seed = sp.seed;
    h.temperature = sp.temperature;
    h.top_p = sp.top_p;
    h.min_p = sp.min_p;
    h.top_k = sp.top_k;
    h.max_tokens = sp.max_tokens;
    h.min_tokens = sp.min_tokens;
    h.has_seed = sp.has_seed ? 1u : 0u;
    h.ignore_eos = sp.ignore_eos ? 1u : 0u;
    h.n_prompt = static_cast<uint32_t>(r.prompt_tokens.size());
    h.n_stop = static_cast<uint32_t>(sp.stop_token_ids.size());
    h.n_bias = static_cast<uint32_t>(sp.logit_bias.size());
    h.magic = kTpMagic;
    std::vector<uint8_t> out(sizeof(h) + (size_t(h.n_prompt) + h.n_stop + 2u * size_t(h.n_bias)) * 4u);
    uint8_t* p = out.data();
    std::memcpy(p, &h, sizeof(h));
    p += sizeof(h);
    if (h.n_prompt > 0u) std::memcpy(p, r.prompt_tokens.data(), size_t(h.n_prompt) * 4u);
    p += size_t(h.n_prompt) * 4u;
    if (h.n_stop > 0u) std::memcpy(p, sp.stop_token_ids.data(), size_t(h.n_stop) * 4u);
    p += size_t(h.n_stop) * 4u;
    for (const auto& [id, b] : sp.logit_bias) {
        std::memcpy(p, &id, 4u);
        std::memcpy(p + 4u, &b, 4u);
        p += 8u;
    }
    return out;
}

Status tp_unpack_request(const std::vector<uint8_t>& in, GenerationRequest* r, uint64_t* seed) {
    TpReqHeader h{};
    if (in.size() < sizeof(h)) return Status::Err(ErrorCode::FormatError, "dsv41 tp: short request payload");
    std::memcpy(&h, in.data(), sizeof(h));
    const uint64_t need = sizeof(h) + (uint64_t(h.n_prompt) + h.n_stop + 2u * uint64_t(h.n_bias)) * 4u;
    if (h.magic != kTpMagic || need != in.size()) {
        return Status::Err(ErrorCode::FormatError, "dsv41 tp: malformed request payload");
    }
    *r = GenerationRequest{};
    r->request_id = h.request_id;
    SamplingParams& sp = r->sampling;
    sp.temperature = h.temperature;
    sp.top_p = h.top_p;
    sp.min_p = h.min_p;
    sp.top_k = h.top_k;
    sp.seed = h.sp_seed;
    sp.has_seed = h.has_seed != 0u;
    sp.max_tokens = h.max_tokens;
    sp.min_tokens = h.min_tokens;
    sp.ignore_eos = h.ignore_eos != 0u;
    const uint8_t* p = in.data() + sizeof(h);
    r->prompt_tokens.resize(h.n_prompt);
    if (h.n_prompt > 0u) std::memcpy(r->prompt_tokens.data(), p, size_t(h.n_prompt) * 4u);
    p += size_t(h.n_prompt) * 4u;
    sp.stop_token_ids.resize(h.n_stop);
    if (h.n_stop > 0u) std::memcpy(sp.stop_token_ids.data(), p, size_t(h.n_stop) * 4u);
    p += size_t(h.n_stop) * 4u;
    sp.logit_bias.resize(h.n_bias);
    for (auto& [id, b] : sp.logit_bias) {
        std::memcpy(&id, p, 4u);
        std::memcpy(&b, p + 4u, 4u);
        p += 8u;
    }
    *seed = h.seed;
    return Status::Ok();
}

} // namespace

// =====================================================================================================================
// Impl
// =====================================================================================================================
struct DeepSeekV41Engine::Impl {
    // ---- immutable after create ----------------------------------------------------------------------------------
    EngineConfig cfg;
    BundleInfo   info;
    Dsv41Config  mc;
    Hash256      build_fp{};
    std::unique_ptr<CudaDevice>        dev;
    std::unique_ptr<CudaStream>        stream;
    std::unique_ptr<CollectiveBackend> comm;   // destroyed before stream / dev (declared after them)
    std::unique_ptr<Dsv41Weights>      w;
    std::unique_ptr<Dsv41EngramStore>  engram;
    std::vector<std::unique_ptr<Dsv41KvState>>    slots;
    std::vector<std::unique_ptr<SuffixAutomaton>> sfx;   // one per slot (SuffixOnly, and DSpark's zero-cost fallback)
    std::vector<uint8_t> slot_busy;
    std::vector<float>   slot_cut;   // adaptive DSpark confidence cut per slot
    std::vector<float>   slot_acc;   // EWMA of the DSpark accept rate per slot

    bool     tp = false;
    uint32_t W = 1, rank = 0;
    uint32_t D = 0, V = 0, Vl = 0, Hl = 0, Gl = 0, Il = 0, L = 0, E = 0;
    int32_t  vlo = 0;
    uint32_t chunk_rows = 0;   // encoder / full prefill rows per pass
    uint32_t Rmax = 0;         // scratch rows
    uint32_t idx_block = 1;    // lightning-indexer rows per call
    // Lightning-indexer workspace bytes PER ROW. Every call gets exactly n * idx_row_bytes, so the kernel's per-row
    // scratch stride (scratch.size / (rows * 4)) -- which selects scratch vs streaming scoring -- never depends on the
    // number of rows in the call (rows-exact: R = 1 decode and R = 199 prefill take the same path for each row).
    uint64_t idx_row_bytes = 0;
    uint32_t kc = 1;           // DSpark candidates per rank
    uint64_t scratch_bytes = 0;
    uint64_t slot_bytes = 0;
    bool     dspark_on = false, suffix_on = false, engram_on = false, graphs_on = false;
    uint32_t spec_k = 0;
    std::atomic<bool>  spec_rt{true};
    std::atomic<float> cut_override{-1.0f};
    // Counters read by report() / prof_report() from other threads: relaxed atomics.
    std::atomic<uint64_t> graph_captures{0}, graph_launches{0};
    bool     draft_graphs_on = false;  // capture ds_draft / ds_commit (rollback STATOR_NO_DS41_DRAFT_GRAPHS=1)
    bool     batch_on = false;         // batched multi-stream decode (rollback STATOR_NO_DS41_BATCH_DECODE=1)
    // Wave 2B: TP = 2 non-strict MoE partials gathered as BF16 (rollback STATOR_NO_DS41_BF16_MOE_AG=1). Never on TP = 1
    // (the F32 local partial feeds the mHC directly) nor with strict_rows_exact (F32 partials, bit-exact contract).
    bool     bf16_moe_ag = false;
    // Wave 2C: fused grouped wo_a over the Gl local groups (rollback STATOR_NO_DS41_GROUPED_WOA=1).
    bool     grouped_woa = false;
    // Wave 7 (latched in create()).
    bool     tc_router = false;        // non-strict prefill MoE router on tensor cores (STATOR_NO_DSV41_W7_TC_ROUTER=1)
    bool     mhc_l2 = false;           // 256-row L2-sliced mHC prefill, 0-bit identical (STATOR_NO_DSV41_W7_MHC_L2=1)
    bool     batch_graphs_on = false;  // captured B = 2..4 decode passes (STATOR_NO_DSV41_W7_BATCH_DEC=1)
    std::array<GraphKey, kMaxBatchGraphs> batch_keys{};  // batched pass shapes seen so far (stream-order state)
    uint32_t n_batch_keys = 0;
    std::atomic<uint64_t> batched_graph_steps{0};
    std::atomic<uint64_t> batched_steps{0}, batched_rows{0};
    std::atomic<uint64_t> kv_regrows{0};
    uint64_t kv_bytes_total = 0;       // all slots' KV state (fixed + pools), kept exact across pool growth
    // TP = 2: slot index chosen by rank 0 for the next admission (Admit / Debug / Logprobs commands carry it) so both
    // ranks use the SAME slot index -- and hence identical pool capacities, a lockstep invariant of grow_slot.
    uint32_t forced_slot = UINT32_MAX;

    // ---- stage profiler (STATOR_DS41_PROFILE=1; zero work otherwise) -----------------------------------------------
    bool     profile_on = false;
    bool     capturing  = false;       // inside a CUDA-graph capture: stage timers are no-ops
    double   prof_ms[kPCount] = {};
    uint64_t prof_n[kPCount]  = {};
    uint32_t prof_decode_steps = 0;
    Clock::time_point prof_t0{};

    // Stage timers measure EXCLUSIVE time: opening a nested scope charges the enclosing scope's elapsed time to the
    // enclosing bucket and pauses it; closing the nested scope resumes it (no double counting of nested stages).
    struct ProfScope;
    ProfScope* prof_top = nullptr;
    static double ms_between(Clock::time_point a, Clock::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    }
    struct ProfScope {
        Impl*             I;
        uint32_t          b;
        bool              live;
        ProfScope*        parent = nullptr;
        Clock::time_point t0{};
        ProfScope(Impl* impl, uint32_t bucket) : I(impl), b(bucket), live(impl->profile_on && !impl->capturing) {
            if (!live) return;
            (void)I->stream->synchronize();
            t0 = Clock::now();
            parent = I->prof_top;
            if (parent != nullptr) I->prof_ms[parent->b] += ms_between(parent->t0, t0);  // pause the parent
            I->prof_top = this;
        }
        ~ProfScope() {
            if (!live) return;
            (void)I->stream->synchronize();
            const Clock::time_point now = Clock::now();
            I->prof_ms[b] += ms_between(t0, now);
            I->prof_n[b] += 1u;
            I->prof_top = parent;
            if (parent != nullptr) parent->t0 = now;  // resume the parent
        }
        ProfScope(const ProfScope&) = delete;
        ProfScope& operator=(const ProfScope&) = delete;
    };

    // One concise summary line (rank 0 only), then the window resets.
    void prof_report(const char* what) {
        if (!profile_on || rank != 0u) return;
        std::string line = "[ds41-prof r0] ";
        line += what;
        char buf[256];
        std::snprintf(buf, sizeof(buf), " wall=%.1fms", ms_since(prof_t0));
        line += buf;
        for (uint32_t i = 0; i < kPCount; ++i) {
            if (prof_n[i] == 0u) continue;
            std::snprintf(buf, sizeof(buf), " %s=%.2fms/%llu", kProfNames[i], prof_ms[i],
                          static_cast<unsigned long long>(prof_n[i]));
            line += buf;
        }
        uint64_t prop = 0, acc = 0;
        {
            std::lock_guard<std::mutex> lk(state_mu);
            prop = metrics.spec_draft_tokens_total;
            acc = metrics.spec_accepted_total;
        }
        std::snprintf(buf, sizeof(buf), " graphs=%llu/%llu accept=%llu/%llu(%.2f) batched=%llu",
                      static_cast<unsigned long long>(graph_captures.load(std::memory_order_relaxed)),
                      static_cast<unsigned long long>(graph_launches.load(std::memory_order_relaxed)),
                      static_cast<unsigned long long>(acc), static_cast<unsigned long long>(prop),
                      prop > 0u ? double(acc) / double(prop) : 0.0,
                      static_cast<unsigned long long>(batched_steps.load(std::memory_order_relaxed)));
        line += buf;
        std::fprintf(stderr, "%s\n", line.c_str());
        for (uint32_t i = 0; i < kPCount; ++i) {
            prof_ms[i] = 0.0;
            prof_n[i] = 0u;
        }
        prof_t0 = Clock::now();
    }
    void prof_decode_tick(uint32_t steps) {
        if (!profile_on) return;
        prof_decode_steps += steps;
        if (prof_decode_steps >= kProfDecodeEvery) {
            prof_decode_steps = 0;
            prof_report("decode x16");
        }
    }

    // ---- host-metadata fences: a pinned metadata group is rewritten only after the device work that read it is done
    // (replaces full stream synchronisations between target pass -> commit -> ds_commit -> ds_draft).
    uint64_t fence_pass = 0, fence_draft = 0, fence_commit = 0;
    Status fence_wait(uint64_t& ev) {
        if (ev != 0u) {
            const uint64_t e = ev;
            ev = 0;
            DS41_TRY(stream->wait_event(e));
        }
        return Status::Ok();
    }
    Status fence_mark(uint64_t& ev) { return stream->record_event(&ev); }

    // ---- device scratch (all rows-major, Rmax rows) --------------------------------------------------------------
    struct Scratch {
        CudaBuffer X, u, hidden, normed, e;
        CudaBuffer a_pre, a_post, a_comb, f_pre, f_post, f_comb;
        CudaBuffer qr, kvx, q, attn, zg, z, part, gattn;
        std::vector<CudaBuffer> kvc, scc;      // [kv sources] F32 [Rmax, 512] (scc: ratio-2 sources only)
        CudaBuffer qidx, widx, topk, cand, idx_ws;
        CudaBuffer rids, rwts, y, gffn, moe_ws;
        CudaBuffer s16, s32;                   // exl3_linear scratch
        CudaBuffer mhc_rinv;                   // F32 [Rmax]: per-row stream 1 / RMS of the sliced mHC prefill path
        CudaBuffer e_eng, kv_eng, eng_raw, eng_send, eng_gath;
        CudaBuffer logits, lgath, logits_full, tk_vals, tk_ids, tk_gvals, tk_gids;
        CudaBuffer cand_ids, cand_vals;
        CudaBuffer taps, taps_cat, main_x, dskv;
        CudaBuffer post_ones, comb_zero, post_zero, comb_eye, zero_part;
        CudaBuffer inv_plain, inv_yarn;
        // Shared prefill SWA ring (big_ring_size = Rmax + 128 records): csa2_attention rejects causal passes with
        // rows + 127 > ring size (review-csa2 M3), so passes wider than a slot ring (256) run every layer's SWA write +
        // attention on this ring, seeded from / written back to the slot ring (layers run sequentially: one ring).
        CudaBuffer big_ring;
        // DSpark draft-block SWA ring: the 5 draft rows always sit at FIXED slots 0..4 (block_start_pos = 0, ring size 5),
        // so csa2_attention's by-value block arguments are constant and the whole draft forward is graph-capturable.
        CudaBuffer ds_block;
        CudaBuffer cons;   // TP = 2 grow consensus: [0, 8) send, [64, 80) gathered
    } sc;
    uint32_t big_ring_size = 0;
    // ---- pinned-mapped host metadata (device-visible; written only while the stream is idle) ----------------------
    struct Meta {
        CudaBuffer ids, pos, swa_slot, big_slot, keep, perm_in, perm_out, tap_perm, eng_perm;
        CudaBuffer d_ids, d_pos, d_slot, ctx_slots, c_pos, c_slot;
        CudaBuffer d_perm_in, d_perm_out;      // constant grouped-attention perms of a DSpark block (R = 5)
        CudaBuffer d_cand_perm;                // constant [W, 5, kc] -> [5, W, kc] candidate re-interleave (TP = 2)
        std::vector<CudaBuffer> eng_stage;     // [engram layers] [Rmax, local_cols, 264]
        CudaBuffer h_vals, h_ids;              // greedy readback [W * Rh]
        CudaBuffer h_draft, h_conf;            // DSpark draft ids / confidences [5]
        CudaBuffer h_logits;                   // [Rh, V] F32 readback (logits / logprobs)
        CudaBuffer sample_out, draft_probs;    // Mode B: out tokens [8], one-hot q [7, V]
    } md;
    std::array<int32_t, kMaxTokensPerStep> qhot{};   // draft_probs one-hot ids currently set (-1 none)

    // ---- scheduler ------------------------------------------------------------------------------------------------
    struct Active {
        GenerationRequest    req;
        TokenCallback        cb;
        uint32_t             seq_id = 0;
        uint32_t             slot = UINT32_MAX;
        std::vector<int32_t> toks;      // prompt + generated (toks.size() == seq_len + 1 while decoding)
        std::vector<int64_t> comp;      // compressed ids of toks (Engram lookback / truncate)
        uint32_t             prompt_len = 0;
        uint32_t             gen = 0;
        uint64_t             seed = 0;
        RequestMetrics       m;
        Clock::time_point    t0, t_dec;
        CedPlan              plan;
        Phase                phase = Phase::Encoder;
        uint32_t             prefill_done = 0;
        uint32_t             chunk = 0;
        bool                 done = false;
        bool                 cancel_latched = false;
        bool                 events = true;      // rank 0 serving requests emit callbacks
        bool                 use_spec = true;
        bool                 tp_announced = false;
    };
    struct Pending {
        GenerationRequest req;
        TokenCallback     cb;
    };
    mutable std::mutex      exec_mu;
    mutable std::mutex      queue_mu;
    std::condition_variable queue_cv;
    std::deque<Pending>     pending;
    std::vector<Active>     active;      // worker (rank 0) / follower mirrors (rank 1)
    std::thread             worker;
    bool                    stop_req = false;
    std::atomic<bool>       running{false};
    uint32_t                next_seq_id = 1;

    mutable std::mutex      state_mu;
    PrometheusSnapshot      metrics;
    std::vector<SlotStatus> status;

    // ---- TP lockstep ----------------------------------------------------------------------------------------------
    uint64_t          tp_seq = 0;
    std::atomic<bool> tp_dead{false};
    std::atomic<bool> tp_ready{false};
    std::atomic<bool> tp_stop{false};
    bool              tp_shutdown_sent = false;
    bool              tp_created = false;

    bool tp_leader() const noexcept { return tp && rank == 0u; }
    bool tp_follower() const noexcept { return tp && rank != 0u; }

    // =================================================================================================================
    // Allocation
    // =================================================================================================================
    // Dry run of build_scratch(): only counts bytes (init_scratch pre-checks the total against the OOM guard, since most
    // buffers are individually below the allocator's 256 MiB per-allocation guard threshold).
    bool scratch_dry = false;

    Status alloc(uint64_t bytes, CudaBuffer* out) {
        const uint64_t b = std::max<uint64_t>(bytes, 256u);
        if (scratch_dry) {
            scratch_bytes += (b + 255u) / 256u * 256u;
            return Status::Ok();
        }
        DS41_TRY(dev->alloc_device(b, 256u, out));
        scratch_bytes += out->size;
        return Status::Ok();
    }
    Status alloc_pinned(uint64_t bytes, CudaBuffer* out) {
        const uint64_t b = std::max<uint64_t>(bytes, 64u);
        if (scratch_dry) {
            scratch_bytes += (b + 4095u) / 4096u * 4096u;
            return Status::Ok();
        }
        DS41_TRY(dev->alloc_pinned_mapped(b, out));
        std::memset(out->host_ptr, 0, out->size);
        scratch_bytes += out->size;
        return Status::Ok();
    }

    // Grouped-attention row permutations for R rows and G groups (see attention()):
    //   pin [G, R] <- [R, G]   (group-major gather of the attention output)
    //   pout[R, G] <- [G, R]   (row-major gather of the per-group wo_a outputs)
    static void write_group_perms(int32_t* pin, int32_t* pout, uint32_t R, uint32_t G) noexcept {
        for (uint32_t o = 0; o < R * G; ++o) {
            pin[o] = static_cast<int32_t>((o % R) * G + o / R);
            pout[o] = static_cast<int32_t>((o % G) * R + o / G);
        }
    }

    // Device scratch + pinned metadata. Called BEFORE the per-slot KV planning so the KV auto-budget sees the memory
    // the engine already committed (AGENTS.md §2.2). Independent of the slot count and of graphs_on.
    Status init_scratch() {
        scratch_dry = true;
        scratch_bytes = 0;
        const Status dry = build_scratch();
        scratch_dry = false;
        DS41_TRY(dry);
        const uint64_t planned = scratch_bytes;
        scratch_bytes = 0;
        DS41_TRY(OomGuard::check_budget(planned, OomGuard::recommended_os_reserve_bytes(),
                                        "dsv41 engine scratch + pinned metadata"));
        return build_scratch();
    }

    Status build_scratch() {
        const uint64_t R = Rmax, B2 = 2u, B4 = 4u;
        const uint64_t HD = uint64_t(Hl) * kHeadDim;
        const uint64_t ZD = uint64_t(Gl) * kOLoraRank;
        const uint32_t Rh = std::max<uint32_t>(kHeadRowBlock, kMaxTokensPerStep);
        Scratch& s = sc;
        DS41_TRY(alloc(R * kHcFlatDim * B2, &s.X));
        DS41_TRY(alloc(R * D * B2, &s.u));
        DS41_TRY(alloc(R * D * B2, &s.hidden));
        DS41_TRY(alloc(R * D * B2, &s.normed));
        DS41_TRY(alloc(R * D * B2, &s.e));
        for (CudaBuffer* b : {&s.a_pre, &s.a_post, &s.f_pre, &s.f_post}) DS41_TRY(alloc(R * 4u * B4, b));
        DS41_TRY(alloc(R * B4, &s.mhc_rinv));
        DS41_TRY(alloc(R * 16u * B4, &s.a_comb));
        DS41_TRY(alloc(R * 16u * B4, &s.f_comb));
        DS41_TRY(alloc(R * mc.q_lora_rank * B2, &s.qr));
        DS41_TRY(alloc(R * kHeadDim * B2, &s.kvx));
        DS41_TRY(alloc(R * HD * B2, &s.q));
        DS41_TRY(alloc(R * HD * B2, &s.attn));
        DS41_TRY(alloc(R * ZD * B2, &s.zg));
        DS41_TRY(alloc(R * ZD * B2, &s.z));
        DS41_TRY(alloc(R * D * B2, &s.part));
        if (tp) DS41_TRY(alloc(uint64_t(W) * R * D * B2, &s.gattn));
        s.kvc.resize(mc.num_kv_sources());
        s.scc.resize(mc.num_kv_sources());
        uint32_t comp_rows_max = 1;
        for (uint32_t k = 0; k < mc.num_kv_sources(); ++k) {
            DS41_TRY(alloc(R * kHeadDim * B4, &s.kvc[k]));
            if (mc.kv_source_ratio[k] == 2) DS41_TRY(alloc(R * kHeadDim * B4, &s.scc[k]));
            comp_rows_max = std::max(comp_rows_max,
                                     dsv41_comp_rows(cfg.max_model_len, static_cast<uint32_t>(mc.kv_source_ratio[k])));
        }
        DS41_TRY(alloc(R * kIndexNumHeads * kIndexHeadDim * B2, &s.qidx));
        DS41_TRY(alloc(R * kIndexNumHeads * B2, &s.widx));
        DS41_TRY(alloc(R * kIndexTopK * B4, &s.topk));
        DS41_TRY(alloc(R * kCandTopKBlocks * B4, &s.cand));
        {
            const uint64_t per_row = (uint64_t(comp_rows_max) * 9u / 8u + kCandMaxPositions + 64u) * 4u;
            idx_row_bytes = per_row;
            idx_block = static_cast<uint32_t>(std::clamp<uint64_t>(kIdxScratchCap / per_row, 1u, R));
            DS41_TRY(alloc(uint64_t(idx_block) * per_row, &s.idx_ws));
        }
        const uint32_t kmax = std::max(mc.num_experts_per_tok, dspark_on ? mc.dspark_num_experts_per_tok : 0u);
        DS41_TRY(alloc(R * kmax * B4, &s.rids));
        DS41_TRY(alloc(R * kmax * B4, &s.rwts));
        DS41_TRY(alloc(R * D * B4, &s.y));
        if (tp) DS41_TRY(alloc(uint64_t(W) * R * D * B4, &s.gffn));
        {
            uint64_t ws = kn::exl3_moe_scratch_bytes(static_cast<uint32_t>(R), D, Il, mc.num_experts_per_tok);
            ws = std::max<uint64_t>(ws, kn::exl3_moe_scratch_bytes(static_cast<uint32_t>(R), D, Il, 1u));
            if (dspark_on) {
                ws = std::max<uint64_t>(ws, kn::exl3_moe_scratch_bytes(kDsparkBlockSize, D, Il,
                                                                        mc.dspark_num_experts_per_tok));
            }
            DS41_TRY(alloc(ws, &s.moe_ws));
        }
        {
            // exl3_linear: scratch_f16 >= rows * K * 2, scratch_f32 >= rows * N * 4 over every call site.
            const uint64_t kmax_main = std::max<uint64_t>({uint64_t(D), uint64_t(mc.q_lora_rank), uint64_t(kOGroupInDim),
                                                           ZD});
            const uint64_t nmax_main = std::max<uint64_t>({uint64_t(D), uint64_t(mc.q_lora_rank), HD,
                                                           uint64_t(kIndexNumHeads) * kIndexHeadDim, uint64_t(kOLoraRank)});
            const uint64_t f16 = std::max<uint64_t>({R * kmax_main, uint64_t(Rh) * D,
                                                     uint64_t(kCtxCommitRows) * 3u * D}) * B2;
            const uint64_t f32 = std::max<uint64_t>({R * nmax_main, uint64_t(Rh) * Vl,
                                                     uint64_t(kCtxCommitRows) * D}) * B4;
            DS41_TRY(alloc(f16, &s.s16));
            DS41_TRY(alloc(f32, &s.s32));
        }
        if (engram_on) {
            DS41_TRY(alloc(R * kEngramEmbedDim * B2, &s.e_eng));
            DS41_TRY(alloc(R * kEngramWkvOutDim * B2, &s.kv_eng));
            if (tp) {
                const uint64_t lrb = engram->local_row_bytes();
                DS41_TRY(alloc(R * kEngramTotalCols * kEngramRowBytes, &s.eng_raw));
                DS41_TRY(alloc(R * lrb, &s.eng_send));
                DS41_TRY(alloc(uint64_t(W) * R * lrb, &s.eng_gath));
            }
        }
        DS41_TRY(alloc(uint64_t(Rh) * Vl * B4, &s.logits));
        if (tp) {
            DS41_TRY(alloc(uint64_t(W) * Rh * Vl * B4, &s.lgath));
            DS41_TRY(alloc(uint64_t(Rh) * V * B4, &s.logits_full));
        }
        kc = std::min<uint32_t>(kDsCands, Vl);
        DS41_TRY(alloc(uint64_t(Rh) * kc * B4, &s.tk_vals));
        DS41_TRY(alloc(uint64_t(Rh) * kc * B4, &s.tk_ids));
        if (tp) {
            DS41_TRY(alloc(uint64_t(W) * Rh * kc * B4, &s.tk_gvals));
            DS41_TRY(alloc(uint64_t(W) * Rh * kc * B4, &s.tk_gids));
        }
        if (dspark_on) {
            DS41_TRY(alloc(uint64_t(kDsparkBlockSize) * W * kc * B4, &s.cand_ids));
            DS41_TRY(alloc(uint64_t(kDsparkBlockSize) * W * kc * B4, &s.cand_vals));
            DS41_TRY(alloc(3u * R * D * B2, &s.taps));
            DS41_TRY(alloc(uint64_t(kCtxCommitRows) * 3u * D * B2, &s.taps_cat));
            DS41_TRY(alloc(uint64_t(kCtxCommitRows) * D * B2, &s.main_x));
            DS41_TRY(alloc(uint64_t(kCtxCommitRows) * kHeadDim * B2, &s.dskv));
            DS41_TRY(alloc(uint64_t(kDsparkBlockSize) * kKvRecordBytes, &s.ds_block));
        }
        // Constant mHC coefficient blocks (embedding sum on TP = 2 and identity taps of stashed CED rows).
        {
            DS41_TRY(alloc(R * 4u * B4, &s.post_ones));
            DS41_TRY(alloc(R * 16u * B4, &s.comb_zero));
            DS41_TRY(alloc(R * 4u * B4, &s.post_zero));
            DS41_TRY(alloc(R * 16u * B4, &s.comb_eye));
            DS41_TRY(alloc(R * D * B2, &s.zero_part));
            DS41_TRY(alloc(32u * B4, &s.inv_plain));
            DS41_TRY(alloc(32u * B4, &s.inv_yarn));
            if (!scratch_dry) {
                std::vector<float> ones(size_t(R) * 4u, 1.0f), eye(size_t(R) * 16u, 0.0f);
                for (uint64_t r = 0; r < R; ++r) {
                    for (uint32_t i = 0; i < 4u; ++i) eye[size_t(r) * 16u + i * 4u + i] = 1.0f;
                }
                DS41_TRY(stream->copy_h2d_async(s.post_ones.view(), ones.data(), R * 4u * B4));
                DS41_TRY(stream->copy_h2d_async(s.comb_eye.view(), eye.data(), R * 16u * B4));
                DS41_TRY(stream->memset_async(s.comb_zero.view(), 0, s.comb_zero.size));
                DS41_TRY(stream->memset_async(s.post_zero.view(), 0, s.post_zero.size));
                DS41_TRY(stream->memset_async(s.zero_part.view(), 0, s.zero_part.size));
                float fp[32], fy[32];
                kn::compute_rope_inv_freq(false, fp);
                kn::compute_rope_inv_freq(true, fy);
                DS41_TRY(stream->copy_h2d_async(s.inv_plain.view(0, sizeof(fp)), fp, sizeof(fp)));
                DS41_TRY(stream->copy_h2d_async(s.inv_yarn.view(0, sizeof(fy)), fy, sizeof(fy)));
                DS41_TRY(stream->synchronize());  // host vectors / arrays die here
            }
        }
        DS41_TRY(alloc(256u, &s.cons));
        big_ring_size = static_cast<uint32_t>(R) + kSlidingWindow;
        if (static_cast<uint64_t>(R) + (kSlidingWindow - 1u) > kSwaRingSize) {
            DS41_TRY(alloc(uint64_t(big_ring_size) * kKvRecordBytes, &s.big_ring));
        }

        Meta& m = md;
        DS41_TRY(alloc_pinned(R * 4u, &m.ids));
        DS41_TRY(alloc_pinned(R * 4u, &m.pos));
        DS41_TRY(alloc_pinned(R * 4u, &m.swa_slot));
        DS41_TRY(alloc_pinned(R * 4u, &m.big_slot));
        DS41_TRY(alloc_pinned(R * W * 4u, &m.eng_perm));
        DS41_TRY(alloc_pinned(R, &m.keep));
        DS41_TRY(alloc_pinned(R * Gl * 4u, &m.perm_in));
        DS41_TRY(alloc_pinned(R * Gl * 4u, &m.perm_out));
        DS41_TRY(alloc_pinned(uint64_t(kCtxCommitRows) * 3u * 4u, &m.tap_perm));
        DS41_TRY(alloc_pinned(kDsparkBlockSize * 4u, &m.d_ids));
        DS41_TRY(alloc_pinned(kDsparkBlockSize * 4u, &m.d_pos));
        DS41_TRY(alloc_pinned(kDsparkBlockSize * 4u, &m.d_slot));
        // DSpark block perms are constant (R = 5): written once here, never by prepare_pass (which only serves target
        // passes), so a draft never reads a previous target pass's (R, G) permutation.
        DS41_TRY(alloc_pinned(uint64_t(kDsparkBlockSize) * Gl * 4u, &m.d_perm_in));
        DS41_TRY(alloc_pinned(uint64_t(kDsparkBlockSize) * Gl * 4u, &m.d_perm_out));
        DS41_TRY(alloc_pinned(uint64_t(kDsparkBlockSize) * W * 4u, &m.d_cand_perm));
        if (!scratch_dry) {
            write_group_perms(host<int32_t>(m.d_perm_in), host<int32_t>(m.d_perm_out), kDsparkBlockSize, Gl);
            // Draft-block KV rows live at the fixed block-ring slots 0..4 (see sc.ds_block).
            int32_t* dsl = host<int32_t>(m.d_slot);
            for (uint32_t i = 0; i < kDsparkBlockSize; ++i) dsl[i] = static_cast<int32_t>(i);
            // all_gather result [W, 5, kc] (rank-major) -> [5, W, kc]: output row r * W + k <- rank k's row r.
            int32_t* cp = host<int32_t>(m.d_cand_perm);
            for (uint32_t o = 0; o < kDsparkBlockSize * W; ++o) {
                cp[o] = static_cast<int32_t>((o % W) * kDsparkBlockSize + o / W);
            }
        }
        DS41_TRY(alloc_pinned(uint64_t(kDsparkBlockSize) * kIndexTopK * 4u, &m.ctx_slots));
        DS41_TRY(alloc_pinned(kCtxCommitRows * 4u, &m.c_pos));
        DS41_TRY(alloc_pinned(kCtxCommitRows * 4u, &m.c_slot));
        if (engram_on) {
            m.eng_stage.resize(mc.num_engram_layers());
            for (auto& b : m.eng_stage) DS41_TRY(alloc_pinned(R * engram->local_row_bytes(), &b));
        }
        DS41_TRY(alloc_pinned(uint64_t(W) * Rh * 4u, &m.h_vals));
        DS41_TRY(alloc_pinned(uint64_t(W) * Rh * 4u, &m.h_ids));
        DS41_TRY(alloc_pinned(kDsparkBlockSize * 4u, &m.h_draft));
        DS41_TRY(alloc_pinned(kDsparkBlockSize * 4u, &m.h_conf));
        DS41_TRY(alloc_pinned(uint64_t(Rh) * V * 4u, &m.h_logits));
        DS41_TRY(alloc_pinned(kMaxTokensPerStep * 4u, &m.sample_out));
        DS41_TRY(alloc_pinned(uint64_t(kMaxTokensPerStep - 1u) * V * 4u, &m.draft_probs));
        qhot.fill(-1);
        return Status::Ok();
    }

    // Row views.
    static BufferView rows_of(const CudaBuffer& b, uint64_t row_bytes, uint32_t row0, uint32_t n) {
        return b.view(uint64_t(row0) * row_bytes, uint64_t(n) * row_bytes);
    }
    BufferView xrows(uint32_t n) const { return sc.X.view(0, uint64_t(n) * kHcFlatDim * 2u); }
    BufferView drows(const CudaBuffer& b, uint32_t n) const { return b.view(0, uint64_t(n) * D * 2u); }
    BufferView frows(const CudaBuffer& b, uint32_t n, uint32_t w) const { return b.view(0, uint64_t(n) * w * 4u); }
    BufferView tap_view(uint32_t t, uint32_t n) const {
        return sc.taps.view(uint64_t(t) * Rmax * D * 2u, uint64_t(n) * D * 2u);
    }

    template <typename T>
    T* host(const CudaBuffer& b) const noexcept { return static_cast<T*>(b.host_ptr); }

    // =================================================================================================================
    // Pass metadata (stream idle) + Engram prefetch
    // =================================================================================================================
    Status prepare_pass(PassCtx& pc, bool wait_engram) {
        normalize_segments(pc);
        const uint32_t R = pc.rows;
        int32_t* ids = host<int32_t>(md.ids);
        int32_t* pos = host<int32_t>(md.pos);
        int32_t* slot = host<int32_t>(md.swa_slot);
        int32_t* big = host<int32_t>(md.big_slot);
        uint8_t* keep = host<uint8_t>(md.keep);
        for (uint32_t s = 0; s < pc.nseg; ++s) {
            const PassSeg& g = pc.seg[s];
            for (uint32_t j = 0; j < g.rows; ++j) {
                const uint32_t r = g.row0 + j, p = g.pos0 + j;
                ids[r] = g.ids[j];
                pos[r] = static_cast<int32_t>(p);
                slot[r] = static_cast<int32_t>(p % kSwaRingSize);
                big[r] = static_cast<int32_t>(p % big_ring_size);
                keep[r] = engram_on ? engram_keep(engram->compress(g.ids[j])) : uint8_t{1};
            }
        }
        if (tp && engram_on) {
            // [W, R, cols/W, 264] -> [R, 24, 264] row gather: output row r * W + k <- rank k's row r.
            int32_t* ep = host<int32_t>(md.eng_perm);
            for (uint32_t o = 0; o < R * W; ++o) ep[o] = static_cast<int32_t>((o % W) * R + o / W);
        }
        if (R > 1u && Gl > 1u) write_group_perms(host<int32_t>(md.perm_in), host<int32_t>(md.perm_out), R, Gl);
        for (uint64_t& t : pc.eng_ticket) t = 0;
        if (engram_on) {
            // One Engram segment per stream: each hashes with ITS OWN 3-token lookback (no cross-stream N-grams).
            std::array<EngramSegment, kMaxBatchStreams> es{};
            for (uint32_t s = 0; s < pc.nseg; ++s) {
                const PassSeg& g = pc.seg[s];
                const uint32_t lb_lo = g.pos0 > kEngramLookback ? g.pos0 - kEngramLookback : 0u;
                for (uint32_t p = lb_lo; p < g.pos0; ++p) es[s].lb.push(g.hist_c[p]);
                es[s].ids = g.ids;
                es[s].n = g.rows;
            }
            // Replay starts AFTER layer E's attention site (applied by the encoder pass, Engram included).
            const uint32_t l_lo = pc.kind == PassKind::Replay ? E + 1u : 0u;
            const uint32_t l_hi = pc.kind == PassKind::Encoder ? E + 1u : L;
            for (uint32_t s = 0; s < mc.num_engram_layers() && s < kMaxEngramSlots; ++s) {
                const uint32_t l = mc.engram_layer_ids[s];
                if (l < l_lo || l >= l_hi) continue;
                DS41_TRY(engram->prefetch_segments(s, es.data(), pc.nseg, host<uint8_t>(md.eng_stage[s]),
                                                   &pc.eng_ticket[s]));
            }
            if (wait_engram) {
                for (uint64_t& t : pc.eng_ticket) {
                    if (t != 0u) DS41_TRY(engram->wait(t));
                    t = 0;
                }
            }
        }
        return Status::Ok();
    }

    // =================================================================================================================
    // Layer pieces
    // =================================================================================================================
    // plain_linear has NO strict flag: rows <= 8 run the G0 rows-exact GEMV, rows > 8 a 64x128 tiled GEMM with a
    // different accumulation grouping (1-ULP differences vs the R = 1 decode). Rows-exact passes (`exact`, i.e.
    // strict_rows_exact or R <= 8) therefore run it in <= 8-row slices; fast prefill keeps the single GEMM call.
    Status plain_rows(const BufferView& x, const BufferView& w_mat, const BufferView& y, uint32_t R, uint32_t k,
                      uint32_t n, bool w_is_f16, bool out_is_f32, bool exact) {
        if (!exact || R <= kMaxTokensPerStep) {
            return kn::plain_linear(*stream, x, w_mat, y, R, k, n, w_is_f16, out_is_f32);
        }
        const uint64_t xb = uint64_t(k) * 2u, yb = uint64_t(n) * (out_is_f32 ? 4u : 2u);
        for (uint32_t r0 = 0; r0 < R; r0 += kMaxTokensPerStep) {
            const uint32_t m = std::min(kMaxTokensPerStep, R - r0);
            DS41_TRY(kn::plain_linear(*stream, x.slice(uint64_t(r0) * xb, uint64_t(m) * xb), w_mat,
                                      y.slice(uint64_t(r0) * yb, uint64_t(m) * yb), m, k, n, w_is_f16, out_is_f32));
        }
        return Status::Ok();
    }

    // All-gather (TP = 2) of a rank partial [R, X] into [W, R, X]; TP = 1 returns the partial itself.
    Status gather_partial(const BufferView& part, const CudaBuffer& gath, uint64_t elems16, BufferView* out) {
        if (!tp) {
            *out = part;
            return Status::Ok();
        }
        DS41_PROF(kPRoceAg);
        const BufferView g = gath.view(0, uint64_t(W) * elems16 * 2u);
        DS41_TRY(comm->all_gather_bf16(part, g, elems16, *stream));
        *out = g;
        return Status::Ok();
    }

    // Copy the KV records of positions [p_lo, p_hi) (<= 128) between two rings indexed `pos % size` (<= 3 runs).
    Status ring_copy(const BufferView& dst, uint32_t dst_size, const BufferView& src, uint32_t src_size, uint32_t p_lo,
                     uint32_t p_hi) {
        uint32_t p = p_lo;
        while (p < p_hi) {
            const uint32_t so = p % src_size, d_o = p % dst_size;
            const uint32_t n = std::min({p_hi - p, src_size - so, dst_size - d_o});
            DS41_TRY(stream->copy_d2d_async(dst.slice(uint64_t(d_o) * kKvRecordBytes, uint64_t(n) * kKvRecordBytes),
                                            src.slice(uint64_t(so) * kKvRecordBytes, uint64_t(n) * kKvRecordBytes),
                                            uint64_t(n) * kKvRecordBytes));
            p += n;
        }
        return Status::Ok();
    }

    // CSA2 attention block of `lw` on u [R, D] -> rank partial gathered into *g_attn (BF16 [W, R, D]).
    // Target passes: `segs[0 .. nseg)` are the streams' row slices; projections run once on all R rows, the
    // KV-state-touching steps (SWA write, compressor store, lightning indexer, attention) loop over the segments with
    // each stream's own rings / pools / carries. `ring_layer` = backbone layer (target) or DSpark block (draft).
    // Draft blocks (nseg = 1, segs[0].st = the slot): the 5 rows write / attend the FIXED block ring (slots 0..4,
    // block_start_pos = 0) and read the committed DSpark context through the "compressed-list" slots (§6.2).
    Status attention(const Dsv41LayerWeights& lw, const LayerTopology& T, uint32_t ring_layer, const PassSeg* segs,
                     uint32_t nseg, uint32_t R, bool exact, int32_t min_swa, bool comp_done, bool draft,
                     BufferView* g_attn) {
        CudaStream& s = *stream;
        const Dsv41AttnWeights& a = lw.attn;
        const BufferView u = drows(sc.u, R);
        const BufferView inv = T.compress_ratio > 0u ? sc.inv_yarn.view(0, 128) : sc.inv_plain.view(0, 128);
        const uint32_t ql = mc.q_lora_rank;
        const BufferView qr = sc.qr.view(0, uint64_t(R) * ql * 2u);
        const BufferView kvx = sc.kvx.view(0, uint64_t(R) * kHeadDim * 2u);
        const uint64_t HD = uint64_t(Hl) * kHeadDim;
        const BufferView q = sc.q.view(0, uint64_t(R) * HD * 2u);
        const BufferView attn = sc.attn.view(0, uint64_t(R) * HD * 2u);
        const BufferView s16 = sc.s16.view(), s32 = sc.s32.view();
        const bool comp_layer = !draft && T.compress_ratio > 0u;
        const bool do_compress = comp_layer && T.role == LayerAttnRole::Full && !comp_done;
        const bool do_index = comp_layer && T.index_source == static_cast<int32_t>(T.layer_id);
        const uint32_t ks = comp_layer ? static_cast<uint32_t>(T.kv_slot) : 0u;

        // ---- row-wise projections (all R rows of all streams in one call each) -----------------------------------
        {
            DS41_PROF(kPAttnExl3);
            const BufferView pos_all = draft ? md.d_pos.view(0, R * 4u) : md.pos.view(0, uint64_t(R) * 4u);
            DS41_TRY(kn::exl3_linear(s, u, a.wq_a, qr, s16, s32, R, false, false, exact));
            DS41_TRY(kn::rmsnorm_fp64_exact(s, qr, a.q_norm, qr, R, ql));
            DS41_TRY(kn::exl3_linear(s, u, a.wkv, kvx, s16, s32, R, false, false, exact));
            DS41_TRY(kn::rmsnorm_fp64_exact(s, kvx, a.kv_norm, kvx, R, kHeadDim));
            DS41_TRY(kn::exl3_linear(s, qr, a.wq_b, q, s16, s32, R, false, false, exact));
            DS41_TRY(kn::apply_rope_gptj(s, q, inv, pos_all, R, Hl, kHeadDim, false));  // per-row positions
        }
        if (do_compress || do_index) {
            DS41_PROF(kPCsa2Idx);
            const BufferView pos_all = md.pos.view(0, uint64_t(R) * 4u);
            if (do_compress) {
                DS41_TRY(plain_rows(u, a.comp_wkv, sc.kvc[ks].view(0, uint64_t(R) * kHeadDim * 4u), R, D, kHeadDim,
                                    a.comp_wkv_f16, true, exact));
                if (T.compress_ratio == 2u) {
                    DS41_TRY(plain_rows(u, a.comp_wgate, sc.scc[ks].view(0, uint64_t(R) * kHeadDim * 4u), R, D,
                                        kHeadDim, a.comp_wgate_f16, true, exact));
                }
            }
            if (do_index) {
                const BufferView qidx = sc.qidx.view(0, uint64_t(R) * kIndexNumHeads * kIndexHeadDim * 2u);
                DS41_TRY(kn::exl3_linear(s, qr, a.idx_wq_b, qidx, s16, s32, R, false, false, exact));
                DS41_TRY(kn::apply_rope_gptj(s, qidx, sc.inv_yarn.view(0, 128), pos_all, R, kIndexNumHeads,
                                             kIndexHeadDim, false));
                DS41_TRY(plain_rows(u, a.idx_wproj, sc.widx.view(0, uint64_t(R) * kIndexNumHeads * 2u), R, D,
                                    kIndexNumHeads, false, false, exact));
            }
        }

        // ---- KV-state-touching steps, per stream --------------------------------------------------------------------
        for (uint32_t si = 0; si < nseg; ++si) {
            const PassSeg& g = segs[si];
            Dsv41KvState* st = g.st;
            const uint32_t r0 = g.row0, n = g.rows;
            const uint64_t ro4 = uint64_t(r0) * 4u, rn4 = uint64_t(n) * 4u;
            const BufferView pos = draft ? md.d_pos.view(0, R * 4u) : md.pos.view(ro4, rn4);
            // Causal single-stream passes wider than a slot ring (rows + 127 > 256; csa2_attention's wraparound
            // guard) run on the shared big prefill ring: seed the <= 127 preceding positions, write back the last 128.
            const bool big = !draft && nseg == 1u && uint64_t(n) + (kSlidingWindow - 1u) > kSwaRingSize;
            const BufferView slot_ring = draft ? BufferView{} : st->swa_ring(ring_layer);
            BufferView ring = slot_ring;
            uint32_t ring_size = kSwaRingSize;
            BufferView dst = md.swa_slot.view(ro4, rn4);
            if (draft) {
                ring = sc.ds_block.view(0, uint64_t(kDsparkBlockSize) * kKvRecordBytes);
                ring_size = kDsparkBlockSize;
                dst = md.d_slot.view(0, R * 4u);
            } else if (big) {
                ring = sc.big_ring.view(0, uint64_t(big_ring_size) * kKvRecordBytes);
                ring_size = big_ring_size;
                dst = md.big_slot.view(ro4, rn4);
                if (g.pos0 > 0u) {
                    const uint32_t lo = g.pos0 > kSlidingWindow - 1u ? g.pos0 - (kSlidingWindow - 1u) : 0u;
                    DS41_TRY(ring_copy(ring, ring_size, slot_ring, kSwaRingSize, lo, g.pos0));
                }
            }
            const BufferView kv_s = kvx.slice(uint64_t(r0) * kHeadDim * 2u, uint64_t(n) * kHeadDim * 2u);
            BufferView comp, topk;
            {
                DS41_PROF(kPCsa2Idx);
                DS41_TRY(kn::kv_rope_and_quantize_584(s, kv_s, inv, pos, dst, ring, n));
                if (comp_layer) {
                    comp = st->comp_pool(ks);
                    topk = sc.topk.view(uint64_t(r0) * kIndexTopK * 4u, uint64_t(n) * kIndexTopK * 4u);
                    if (do_compress) {
                        const BufferView kvc = sc.kvc[ks].view(uint64_t(r0) * kHeadDim * 4u, uint64_t(n) * kHeadDim * 4u);
                        BufferView scc, carry;
                        if (T.compress_ratio == 2u) {
                            scc = sc.scc[ks].view(uint64_t(r0) * kHeadDim * 4u, uint64_t(n) * kHeadDim * 4u);
                            carry = st->carry(static_cast<uint32_t>(mc.kv_slot_ratio2_index[ks]));
                        }
                        DS41_TRY(kn::csa2_compress_and_store(s, kvc, scc, carry, a.comp_norm, a.idx_wk, a.idx_knorm,
                                                             sc.inv_yarn.view(0, 128), pos, comp, st->ikeys(ks), n,
                                                             T.compress_ratio));
                    }
                    // Lightning indexer (index-source layers); reuse layers keep the last selection in sc.topk.
                    // In strict rows-exact mode, cap calls to <= 8 rows so the indexer stays on its IEEE-strict
                    // exact scorer (rows > 8 dispatches the fast MMA prefill scorer).
                    if (do_index) {
                        const uint32_t idx_step = exact ? std::min<uint32_t>(idx_block, kMaxTokensPerStep) : idx_block;
                        for (uint32_t b0 = 0; b0 < n; b0 += idx_step) {
                            const uint32_t m = std::min(idx_step, n - b0);
                            const uint32_t rr = r0 + b0;
                            DS41_TRY(kn::csa2_lightning_indexer(
                                s, rows_of(sc.qidx, uint64_t(kIndexNumHeads) * kIndexHeadDim * 2u, rr, m),
                                rows_of(sc.widx, uint64_t(kIndexNumHeads) * 2u, rr, m), st->ikeys(ks),
                                md.pos.view(uint64_t(rr) * 4u, uint64_t(m) * 4u), rows_of(sc.topk, kIndexTopK * 4u, rr, m),
                                rows_of(sc.cand, kCandTopKBlocks * 4u, rr, m),
                                sc.idx_ws.view(0, uint64_t(m) * idx_row_bytes), m, T.compress_ratio, T.writes_cands,
                                T.reads_cands));
                        }
                    }
                } else if (draft) {
                    comp = st->ds_ring(ring_layer);
                    topk = md.ctx_slots.view(0, uint64_t(R) * kIndexTopK * 4u);
                }
            }
            {
                DS41_PROF(kPCsa2Attn);
                const uint64_t qo = uint64_t(r0) * HD * 2u, qn = uint64_t(n) * HD * 2u;
                DS41_TRY(kn::csa2_attention(s, q.slice(qo, qn), ring, comp, topk, a.attn_sink, inv, pos,
                                            attn.slice(qo, qn), n, Hl, ring_size, min_swa, draft, 0,
                                            draft ? n : 0u, exact));
            }
            if (big) {
                const uint32_t hi = g.pos0 + n;
                const uint32_t lo = hi > kSlidingWindow ? hi - kSlidingWindow : 0u;
                DS41_TRY(ring_copy(slot_ring, kSwaRingSize, ring, ring_size, lo, hi));
            }
        }

        // Grouped output projection: [R, G, 4096] -> per-group wo_a -> [R, G * 1024] -> wo_b partial.
        const bool direct = (R == 1u || Gl == 1u);
        // Target passes: perms written by prepare_pass for this R. DSpark blocks: the constant R = 5 perms.
        if (draft && R != kDsparkBlockSize && !direct) {
            return Status::Err(ErrorCode::InvalidArgument, "deepseek_v41: DSpark draft block must have 5 rows");
        }
        const BufferView part = drows(sc.part, R);
        DS41_TRY(output_projection(a, R, direct, draft, exact, attn, q, part));
        return gather_partial(part, sc.gattn, uint64_t(R) * D, g_attn);
    }

    // Grouped wo_a (per local group) + wo_b of the attention output `attn` ([R, Gl * 8 heads * 512]) into `part`.
    Status output_projection(const Dsv41AttnWeights& a, uint32_t R, bool direct, bool draft, bool exact,
                             const BufferView& attn, const BufferView& q, const BufferView& part) {
        DS41_PROF(kPAttnExl3);
        CudaStream& s = *stream;
        const BufferView s16 = sc.s16.view(), s32 = sc.s32.view();
        // Wave 2C: ONE fused grouped launch pair reads attn [R, Gl, 4096] row-major and writes z [R, Gl, 1024] row-major
        // (no group-major transposes). F16 pre-rotation scratch = the dead q buffer (exactly R * Gl * 4096 BF16
        // elements: csa2_attention has consumed q); F32 scratch = s32 (>= R * Hl * 512 >= R * Gl * 1024 floats).
        bool woa_uniform = grouped_woa && Gl > 1u && Gl <= kOGroups &&
                           q.size >= uint64_t(R) * Gl * kOGroupInDim * 2u;
        for (uint32_t g = 1u; woa_uniform && g < Gl; ++g) {
            if (a.wo_a[g].k2 != a.wo_a[0].k2 || a.wo_a[g].mul1 != a.wo_a[0].mul1) woa_uniform = false;
        }
        if (woa_uniform) {
            const BufferView z = sc.zg.view(0, uint64_t(R) * Gl * kOLoraRank * 2u);
            DS41_TRY(kn::exl3_grouped_linear(s, attn, a.wo_a.data(), Gl, z, q, s32, R, exact));
            return kn::exl3_linear(s, z, a.wo_b, part, s16, s32, R, false, false, exact);
        }
        const CudaBuffer& perm_in = draft ? md.d_perm_in : md.perm_in;
        const CudaBuffer& perm_out = draft ? md.d_perm_out : md.perm_out;
        BufferView gin = attn;
        if (!direct) {
            gin = q;  // q is dead after attention: reuse as the group-major buffer
            DS41_TRY(kn::embed_lookup_sharded(s, perm_in.view(0, uint64_t(R) * Gl * 4u), attn, gin, R * Gl,
                                              kOGroupInDim, 0, R * Gl));
        }
        for (uint32_t g = 0; g < Gl; ++g) {
            const BufferView xin = gin.slice(uint64_t(g) * R * kOGroupInDim * 2u, uint64_t(R) * kOGroupInDim * 2u);
            const BufferView zo = sc.zg.view(uint64_t(g) * R * kOLoraRank * 2u, uint64_t(R) * kOLoraRank * 2u);
            DS41_TRY(kn::exl3_linear(s, xin, a.wo_a[g], zo, s16, s32, R, false, false, exact));
        }
        BufferView z = sc.zg.view(0, uint64_t(R) * Gl * kOLoraRank * 2u);
        if (!direct) {
            z = sc.z.view(0, uint64_t(R) * Gl * kOLoraRank * 2u);
            DS41_TRY(kn::embed_lookup_sharded(s, perm_out.view(0, uint64_t(R) * Gl * 4u),
                                              sc.zg.view(0, uint64_t(R) * Gl * kOLoraRank * 2u), z, R * Gl, kOLoraRank,
                                              0, R * Gl));
        }
        return kn::exl3_linear(s, z, a.wo_b, part, s16, s32, R, false, false, exact);
    }

    // MoE block on u [R, D] -> F32 rank partial gathered into *g_ffn ([W, R, D] F32).
    Status moe(const Dsv41MoeWeights& mw, uint32_t R, bool exact, BufferView* g_ffn) {
        CudaStream& s = *stream;
        const BufferView u = drows(sc.u, R);
        const uint32_t k = mw.top_k;
        const BufferView ids = sc.rids.view(0, uint64_t(R) * k * 4u);
        const BufferView wts = sc.rwts.view(0, uint64_t(R) * k * 4u);
        const BufferView y = frows(sc.y, R, D);
        {
            DS41_PROF(kPMoeRoute);
            if (tc_router && !exact && R > kMaxTokensPerStep) {
                // Logits scratch = sc.s32 (>= R * D floats, D > E): dead between the attention's last exl3_linear and
                // the next layer's first one.
                DS41_TRY(kn::moe_route_sqrtsoftplus_tc(s, u, mw.gate_w, mw.gate_b,
                                                       sc.s32.view(0, uint64_t(R) * mw.num_experts * 4u), ids, wts, R,
                                                       mw.num_experts, k, mc.routed_scaling_factor));
            } else {
                DS41_TRY(kn::moe_route_sqrtsoftplus(s, u, mw.gate_w, mw.gate_b, ids, wts, R, mw.num_experts, k,
                                                    mc.routed_scaling_factor));
            }
        }
        {
            DS41_PROF(kPMoeShared);
            DS41_TRY(kn::exl3_moe_shared(s, u, mw.sh_w1, mw.sh_w3, mw.sh_w2, y, sc.moe_ws.view(), R, mc.swiglu_limit,
                                         false, exact));
        }
        {
            DS41_PROF(kPMoeRouted);
            DS41_TRY(kn::exl3_moe_routed(s, u, ids, wts, mw.w1, mw.w3, mw.w2, y, sc.moe_ws.view(), R, k,
                                         mc.swiglu_limit, true, exact));
        }
        if (bf16_moe_ag) {
            // Wave 2B (TP = 2, non-strict): round the F32 rank partial to BF16 once and gather HALF the bytes. sc.part
            // (BF16 [R, D]) is dead here: the attention wo_b partial in it was gathered into sc.gattn and consumed by
            // the FFN boundary (stream-ordered before this cast). Consumers pass partials_f32 = ffn_f32() = false.
            const BufferView pb = drows(sc.part, R);
            DS41_TRY(kn::cast_f32_to_bf16(s, y, pb, uint64_t(R) * D));
            return gather_partial(pb, sc.gffn, uint64_t(R) * D, g_ffn);
        }
        return gather_partial(y, sc.gffn, uint64_t(R) * D * 2u, g_ffn);
    }

    // Dtype of the gathered MoE partials (g_ffn) handed to the next mHC boundary / post-only / final boundary.
    bool ffn_f32() const noexcept { return !bf16_moe_ag; }

    // Engram (contract §5.3/§5.4) of Engram slot `es` on the streams of R rows.
    Status engram_apply(const Dsv41LayerWeights& lw, uint32_t es, uint32_t R, uint64_t ticket, bool exact) {
        CudaStream& s = *stream;
        if (ticket != 0u) {
            DS41_PROF(kPEngramWait);
            DS41_TRY(engram->wait(ticket));
        }
        DS41_PROF(kPEngramGpu);
        const CudaBuffer& stage = md.eng_stage[es];
        BufferView raw;
        if (!tp) {
            raw = stage.view(0, uint64_t(R) * kEngramTotalCols * kEngramRowBytes);  // pinned-mapped, read in place
        } else {
            const uint64_t lrb = engram->local_row_bytes();
            DS41_TRY(s.copy_h2d_async(sc.eng_send.view(0, uint64_t(R) * lrb), stage.host_ptr, uint64_t(R) * lrb));
            const BufferView g = sc.eng_gath.view(0, uint64_t(W) * R * lrb);
            DS41_TRY(comm->all_gather_bf16(sc.eng_send.view(0, uint64_t(R) * lrb), g, uint64_t(R) * lrb / 2u, s));
            raw = sc.eng_raw.view(0, uint64_t(R) * kEngramTotalCols * kEngramRowBytes);
            // [W, R, cols/W, 264] -> [R, 24, 264]: rank k holds head columns [k * cols/W, (k + 1) * cols/W). One row
            // gather through embed_lookup_sharded (a raw uint16 copy: bit-exact for FP8 / UE8M0 bytes), rows of
            // lrb / 2 16-bit words, ids = md.eng_perm (written by prepare_pass).
            DS41_TRY(kn::embed_lookup_sharded(s, md.eng_perm.view(0, uint64_t(R) * W * 4u), g, raw, R * W,
                                              static_cast<uint32_t>(lrb / 2u), 0, W * R));
        }
        const BufferView e = sc.e_eng.view(0, uint64_t(R) * kEngramEmbedDim * 2u);
        const BufferView kv = sc.kv_eng.view(0, uint64_t(R) * kEngramWkvOutDim * 2u);
        DS41_TRY(kn::engram_dequant_rows(s, raw, e, R));
        DS41_TRY(plain_rows(e, lw.engram.wkv, kv, R, kEngramEmbedDim, kEngramWkvOutDim, lw.engram.wkv_f16, false, exact));
        return kn::engram_gated_fuse(s, xrows(R), kv, lw.engram.qk, md.keep.view(0, R), R);
    }

    // Embedding -> 4 replicated streams in sc.X (contract §2.1). `ids` is a device I32 [R] view.
    Status embed_streams(const BufferView& ids, uint32_t R) {
        CudaStream& s = *stream;
        const BufferView e = drows(sc.e, R);
        if (!tp) {
            DS41_TRY(kn::embed_lookup_sharded(s, ids, w->embed, e, R, D, 0, V));
            return kn::mhc_init_streams(s, e, xrows(R), R, D);
        }
        DS41_TRY(kn::embed_lookup_sharded(s, ids, w->embed, e, R, D, vlo, Vl));
        BufferView g;
        DS41_TRY(gather_partial(e, sc.gattn, uint64_t(R) * D, &g));
        DS41_TRY(s.memset_async(xrows(R), 0, uint64_t(R) * kHcFlatDim * 2u));
        return kn::mhc_post_only(s, xrows(R), g, sc.post_ones.view(0, uint64_t(R) * 16u),
                                 sc.comb_zero.view(0, uint64_t(R) * 64u), BufferView{}, R, W, false);
    }

    // mHC coefficient views of R rows.
    BufferView c4(const CudaBuffer& b, uint32_t R) const { return b.view(0, uint64_t(R) * 16u); }
    BufferView c16(const CudaBuffer& b, uint32_t R) const { return b.view(0, uint64_t(R) * 64u); }
    // Sliced mHC scratch for prefill passes; empty (= original kernels) for decode / verify rows and on rollback.
    BufferView mhc_rinv(uint32_t R) const {
        return (mhc_l2 && R > kMaxTokensPerStep) ? sc.mhc_rinv.view(0, uint64_t(R) * 4u) : BufferView{};
    }

    // =================================================================================================================
    // Target pass (pure device enqueue; graph-capturable for Full passes of R <= 8)
    // =================================================================================================================
    // DSpark tap slots whose tap is produced by the CED ENCODER pass (tap layer <= E: the boundary entering layer t is
    // computed from layers < t, so layer E's own entry tap comes from the encoder tail's attention site).
    bool enc_tap(uint32_t t) const noexcept {
        return mc.ced_enabled() && t < mc.dspark_target_layer_ids.size() && mc.dspark_target_layer_ids[t] <= E;
    }

    Status enqueue_pass(const PassCtx& pc) {
        CudaStream& s = *stream;
        const uint32_t R = pc.rows;
        Dsv41KvState* st = pc.seg[0].st;
        const bool replay = pc.kind == PassKind::Replay;
        const uint32_t l_begin = replay ? E : 0u;
        const uint32_t l_end = pc.kind == PassKind::Encoder ? E : L;
        BufferView g_ffn, g_attn;

        if (!replay) {
            DS41_TRY(embed_streams(md.ids.view(0, uint64_t(R) * 4u), R));
            const int32_t t0 = mc.topo[0].dspark_tap_slot;
            if (pc.taps && t0 >= 0) {
                // Tap entering layer 0 = mean of the 4 replicated embedding streams (identity post update:
                // post = 0, comb = I, zero partial; writes the stream mean into the tap).
                DS41_PROF(kPMhc);
                DS41_TRY(kn::mhc_post_only(s, xrows(R), drows(sc.zero_part, R), c4(sc.post_zero, R),
                                           c16(sc.comb_eye, R), tap_view(static_cast<uint32_t>(t0), R), R, 1u, false));
            }
        } else {
            // Rows entering the first decoder layer come from the CED stash (X', u, and the layer-E attention site).
            DS41_TRY(s.copy_d2d_async(xrows(R), st->stash_x(), uint64_t(R) * kHcFlatDim * 2u));
            DS41_TRY(s.copy_d2d_async(drows(sc.u, R), st->stash_u(), uint64_t(R) * D * 2u));
            DS41_TRY(s.copy_d2d_async(c4(sc.a_pre, R), st->stash_pre(), uint64_t(R) * 16u));
            DS41_TRY(s.copy_d2d_async(c4(sc.a_post, R), st->stash_post(), uint64_t(R) * 16u));
            DS41_TRY(s.copy_d2d_async(c16(sc.a_comb, R), st->stash_comb(), uint64_t(R) * 64u));
            if (pc.taps) {
                // Encoder-layer taps (tap layer <= E) of the replay rows were stashed by the encoder pass: restore them
                // so after the replay ALL tap slots hold the true taps of [R_0, n - 1) (review: CED tap poisoning).
                for (uint32_t t = 0; t < kDsv41NumTaps; ++t) {
                    if (!enc_tap(t)) continue;
                    DS41_TRY(s.copy_d2d_async(tap_view(t, R), st->stash_enc_tap(t), uint64_t(R) * D * 2u));
                }
            }
        }

        for (uint32_t l = l_begin; l < l_end; ++l) {
            const LayerTopology& T = mc.topo[l];
            const Dsv41LayerWeights& lw = w->layers[l];
            const BufferView tap = (pc.taps && T.dspark_tap_slot >= 0 && l > 0u && !(replay && l == E))
                                       ? tap_view(static_cast<uint32_t>(T.dspark_tap_slot), R)
                                       : BufferView{};
            if (!(replay && l == E)) {
                DS41_TRY(attn_site(lw, T, l, R, g_ffn, tap, pc));
            }
            const bool decoder = l >= E && mc.ced_enabled();
            DS41_TRY(attention(lw, T, l, pc.seg.data(), pc.nseg, R, pc.exact, decoder ? pc.min_swa : 0,
                               replay && l == E, false, &g_attn));
            {
                DS41_PROF(kPMhc);
                DS41_TRY(kn::mhc_boundary_fused(s, xrows(R), g_attn, c4(sc.a_pre, R), c4(sc.a_post, R),
                                                c16(sc.a_comb, R), lw.ffn_norm, lw.hc_ffn.fn, lw.hc_ffn.base,
                                                lw.hc_ffn.scale, drows(sc.u, R), c4(sc.f_pre, R), c4(sc.f_post, R),
                                                c16(sc.f_comb, R), BufferView{}, R, W, false, mhc_rinv(R)));
            }
            DS41_TRY(moe(lw.moe, R, pc.exact, &g_ffn));
        }

        if (pc.kind == PassKind::Encoder) {
            // CED tail: the first decoder layer's attention site (X', u, coefficients; and its entry tap when layer E is
            // a tap layer) + its compressor; stash rows.
            const LayerTopology& T = mc.topo[E];
            const Dsv41LayerWeights& lw = w->layers[E];
            const BufferView tap_e = (pc.taps && T.dspark_tap_slot >= 0)
                                         ? tap_view(static_cast<uint32_t>(T.dspark_tap_slot), R)
                                         : BufferView{};
            DS41_TRY(attn_site(lw, T, E, R, g_ffn, tap_e, pc));
            if (T.role == LayerAttnRole::Full) DS41_TRY(compressor_only(lw, T, st, R, pc.exact));
            uint32_t src = 0, dst = 0, n = 0;
            const CedPlan& plan = *ced_plan_cur;
            if (ced_stash_overlap(plan, pc.pos0, pc.pos0 + R, &src, &dst, &n)) {
                if (pc.taps) {
                    for (uint32_t t = 0; t < kDsv41NumTaps; ++t) {
                        if (!enc_tap(t)) continue;
                        DS41_TRY(s.copy_d2d_async(st->stash_enc_tap(t).slice(uint64_t(dst) * D * 2u, uint64_t(n) * D * 2u),
                                                  tap_view(t, R).slice(uint64_t(src) * D * 2u, uint64_t(n) * D * 2u),
                                                  uint64_t(n) * D * 2u));
                    }
                }
                DS41_TRY(s.copy_d2d_async(st->stash_x().slice(uint64_t(dst) * kHcFlatDim * 2u, uint64_t(n) * kHcFlatDim * 2u),
                                          sc.X.view(uint64_t(src) * kHcFlatDim * 2u, uint64_t(n) * kHcFlatDim * 2u),
                                          uint64_t(n) * kHcFlatDim * 2u));
                DS41_TRY(s.copy_d2d_async(st->stash_u().slice(uint64_t(dst) * D * 2u, uint64_t(n) * D * 2u),
                                          sc.u.view(uint64_t(src) * D * 2u, uint64_t(n) * D * 2u), uint64_t(n) * D * 2u));
                DS41_TRY(s.copy_d2d_async(st->stash_pre().slice(uint64_t(dst) * 16u, uint64_t(n) * 16u),
                                          sc.a_pre.view(uint64_t(src) * 16u, uint64_t(n) * 16u), uint64_t(n) * 16u));
                DS41_TRY(s.copy_d2d_async(st->stash_post().slice(uint64_t(dst) * 16u, uint64_t(n) * 16u),
                                          sc.a_post.view(uint64_t(src) * 16u, uint64_t(n) * 16u), uint64_t(n) * 16u));
                DS41_TRY(s.copy_d2d_async(st->stash_comb().slice(uint64_t(dst) * 64u, uint64_t(n) * 64u),
                                          sc.a_comb.view(uint64_t(src) * 64u, uint64_t(n) * 64u), uint64_t(n) * 64u));
            }
            return Status::Ok();
        }
        if (pc.kind == PassKind::Replay || pc.head == HeadKind::None) return Status::Ok();
        {
            DS41_PROF(kPMhc);
            DS41_TRY(kn::mhc_final_boundary(s, xrows(R), g_ffn, c4(sc.f_pre, R), c4(sc.f_post, R), c16(sc.f_comb, R),
                                            w->final_norm, drows(sc.hidden, R), drows(sc.normed, R), R, W,
                                            ffn_f32()));
        }
        if (R <= std::max<uint32_t>(kHeadRowBlock, kMaxTokensPerStep)) {
            DS41_TRY(enqueue_head(0, R, pc.head, pc.exact));
        }
        return Status::Ok();
    }

    // Attention-side mHC of layer l: site at layer 0, Engram split boundary, else the fused boundary.
    Status attn_site(const Dsv41LayerWeights& lw, const LayerTopology& T, uint32_t l, uint32_t R,
                     const BufferView& g_ffn, const BufferView& tap, const PassCtx& pc) {
        CudaStream& s = *stream;
        if (l == 0u) {
            DS41_PROF(kPMhc);
            return kn::mhc_site_only(s, xrows(R), BufferView{}, lw.attn_norm, lw.hc_attn.fn, lw.hc_attn.base,
                                     lw.hc_attn.scale, drows(sc.u, R), c4(sc.a_pre, R), c4(sc.a_post, R),
                                     c16(sc.a_comb, R), R, mhc_rinv(R));
        }
        if (T.engram_slot >= 0 && engram_on) {
            const uint32_t es = static_cast<uint32_t>(T.engram_slot);
            {
                DS41_PROF(kPMhc);
                DS41_TRY(kn::mhc_post_only(s, xrows(R), g_ffn, c4(sc.f_post, R), c16(sc.f_comb, R), tap, R, W,
                                           ffn_f32()));
            }
            DS41_TRY(engram_apply(lw, es, R, es < kMaxEngramSlots ? pc.eng_ticket[es] : 0u, pc.exact));
            DS41_PROF(kPMhc);
            return kn::mhc_site_only(s, xrows(R), c4(sc.f_pre, R), lw.attn_norm, lw.hc_attn.fn, lw.hc_attn.base,
                                     lw.hc_attn.scale, drows(sc.u, R), c4(sc.a_pre, R), c4(sc.a_post, R),
                                     c16(sc.a_comb, R), R, mhc_rinv(R));
        }
        DS41_PROF(kPMhc);
        return kn::mhc_boundary_fused(s, xrows(R), g_ffn, c4(sc.f_pre, R), c4(sc.f_post, R), c16(sc.f_comb, R),
                                      lw.attn_norm, lw.hc_attn.fn, lw.hc_attn.base, lw.hc_attn.scale, drows(sc.u, R),
                                      c4(sc.a_pre, R), c4(sc.a_post, R), c16(sc.a_comb, R), tap, R, W, ffn_f32(),
                                      mhc_rinv(R));
    }

    // CED encoder pass: compressor of the first decoder layer on u (no attention).
    Status compressor_only(const Dsv41LayerWeights& lw, const LayerTopology& T, Dsv41KvState* st, uint32_t R,
                           bool exact) {
        CudaStream& s = *stream;
        const Dsv41AttnWeights& a = lw.attn;
        const uint32_t ks = static_cast<uint32_t>(T.kv_slot);
        const BufferView u = drows(sc.u, R);
        const BufferView kvc = sc.kvc[ks].view(0, uint64_t(R) * kHeadDim * 4u);
        DS41_TRY(plain_rows(u, a.comp_wkv, kvc, R, D, kHeadDim, a.comp_wkv_f16, true, exact));
        BufferView scc, carry;
        if (T.compress_ratio == 2u) {
            scc = sc.scc[ks].view(0, uint64_t(R) * kHeadDim * 4u);
            DS41_TRY(plain_rows(u, a.comp_wgate, scc, R, D, kHeadDim, a.comp_wgate_f16, true, exact));
            carry = st->carry(static_cast<uint32_t>(mc.kv_slot_ratio2_index[ks]));
        }
        return kn::csa2_compress_and_store(s, kvc, scc, carry, a.comp_norm, a.idx_wk, a.idx_knorm,
                                           sc.inv_yarn.view(0, 128), md.pos.view(0, uint64_t(R) * 4u),
                                           st->comp_pool(ks), st->ikeys(ks), R, T.compress_ratio);
    }

    // Vocab-parallel head of normed rows [row0, row0 + n): Greedy -> per-rank top-1 (gathered) into pinned h_vals /
    // h_ids [W, n]; Logits -> full F32 logits [n, V] (TP = 2 re-interleaved) left in logits_view(n).
    // `exact` = the pass's rows-exact flag (strict_rows_exact || rows <= 8): decode / verify (R <= 8) and strict passes
    // keep the exact GEMV; multi-row non-strict prompt_logprobs blocks may take the MMA prefill path.
    Status enqueue_head(uint32_t row0, uint32_t n, HeadKind kind, bool exact) {
        DS41_PROF(kPHead);
        CudaStream& s = *stream;
        const BufferView x = sc.normed.view(uint64_t(row0) * D * 2u, uint64_t(n) * D * 2u);
        const BufferView lg = sc.logits.view(0, uint64_t(n) * Vl * 4u);
        DS41_TRY(kn::exl3_linear(s, x, w->head, lg, sc.s16.view(), sc.s32.view(), n, true, false, exact));
        if (kind == HeadKind::Greedy) {
            const BufferView tv = sc.tk_vals.view(0, uint64_t(n) * 4u), ti = sc.tk_ids.view(0, uint64_t(n) * 4u);
            DS41_TRY(kn::logits_topk_local(s, lg, tv, ti, n, Vl, vlo, 1u));
            BufferView gv = tv, gi = ti;
            if (tp) {
                gv = sc.tk_gvals.view(0, uint64_t(W) * n * 4u);
                gi = sc.tk_gids.view(0, uint64_t(W) * n * 4u);
                DS41_TRY(comm->all_gather_bf16(tv, gv, uint64_t(n) * 2u, s));
                DS41_TRY(comm->all_gather_bf16(ti, gi, uint64_t(n) * 2u, s));
            }
            DS41_TRY(s.copy_d2h_async(md.h_vals.host_ptr, gv, uint64_t(W) * n * 4u));
            return s.copy_d2h_async(md.h_ids.host_ptr, gi, uint64_t(W) * n * 4u);
        }
        if (tp) {
            const uint64_t rb = uint64_t(Vl) * 4u;
            const BufferView g = sc.lgath.view(0, uint64_t(W) * n * rb);
            DS41_TRY(comm->all_gather_bf16(lg, g, uint64_t(n) * Vl * 2u, s));
            for (uint32_t r = 0; r < n; ++r) {
                for (uint32_t k = 0; k < W; ++k) {
                    DS41_TRY(s.copy_d2d_async(sc.logits_full.view((uint64_t(r) * W + k) * rb, rb),
                                              g.slice((uint64_t(k) * n + r) * rb, rb), rb));
                }
            }
        }
        return Status::Ok();
    }

    BufferView logits_view(uint32_t n) const {
        return tp ? sc.logits_full.view(0, uint64_t(n) * V * 4u) : sc.logits.view(0, uint64_t(n) * V * 4u);
    }

    // Host merge of the gathered greedy candidates of row r (after the stream synchronised).
    int32_t greedy_row(uint32_t r, uint32_t n) const {
        const float* vals = host<float>(md.h_vals);
        const int32_t* ids = host<int32_t>(md.h_ids);
        float bv = vals[r];
        int32_t bi = ids[r];
        for (uint32_t k = 1; k < W; ++k) {
            const float v = vals[uint64_t(k) * n + r];
            const int32_t i = ids[uint64_t(k) * n + r];
            if (better_cand(v, i, bv, bi)) {
                bv = v;
                bi = i;
            }
        }
        return bi;
    }

    // TP = 2 ok / fail consensus (both ranks call it at the same lockstep point): true iff EVERY rank reported ok.
    // One 4-byte all-gather on a dedicated device buffer, host-synchronised (growth is rare).
    Status tp_consensus(bool local_ok, bool* all_ok) {
        *all_ok = local_ok;
        if (!tp) return Status::Ok();
        DS41_PROF(kPTpSync);
        const uint32_t mine[2] = {kTpMagic, local_ok ? 1u : 0u};
        uint32_t both[2 * 2] = {};
        DS41_TRY(stream->copy_h2d_async(sc.cons.view(0, sizeof(mine)), mine, sizeof(mine)));
        DS41_TRY(comm->all_gather_bf16(sc.cons.view(0, sizeof(mine)), sc.cons.view(64, sizeof(both)), sizeof(mine) / 2u,
                                       *stream));
        DS41_TRY(stream->copy_d2h_async(both, sc.cons.view(64, sizeof(both)), sizeof(both)));
        DS41_TRY(stream->synchronize());  // `mine` / `both` are stack arrays
        if (both[0] != kTpMagic || both[2] != kTpMagic) return desync("corrupt grow consensus");
        *all_ok = both[1] == 1u && both[3] == 1u;
        return Status::Ok();
    }

    // Grow a slot's compressed pools so positions [0, needed) fit (doubling; the explicit --kv-budget-gb and the
    // OomGuard are checked BEFORE the live state is touched). TP = 2: every rank prepares the growth, the ranks agree,
    // and then ALL commit or ALL abort -- slot indices are identical across ranks (rank 0 picks them), so capacities
    // (and therefore this function's `needed > capacity` entry decision) stay identical: a lockstep invariant. Any
    // reallocation drops every captured graph (they baked the old pool views); the next steps recapture.
    // MUST only be called at lockstep points (prefill / decode / batch / debug / logprobs bodies), never in admission.
    Status grow_slot(Dsv41KvState* st, uint32_t needed) {
        if (needed <= st->capacity()) return Status::Ok();
        const uint64_t budget = cfg.kv_budget_bytes;
        const uint64_t max_extra =
            budget == 0u ? UINT64_MAX : (budget > kv_bytes_total ? budget - kv_bytes_total : 0u);
        Dsv41PoolGrowth g;
        const Status local = st->prepare_growth(*dev, *stream, needed, max_extra, &g);
        bool all_ok = local.ok();
        const Status cs = tp_consensus(local.ok(), &all_ok);
        if (!cs.ok() || !all_ok) {
            st->abort_growth(*stream, &g);  // capacity / pools / byte total untouched on EVERY rank
            if (!cs.ok()) return cs;
            return local.ok() ? Status::Err(ErrorCode::OutOfMemory,
                                            "deepseek_v41 tp: the peer rank could not grow its KV pools")
                              : local;
        }
        if (g.cap == 0u) return Status::Ok();
        const uint64_t delta = g.delta;
        DS41_TRY(st->commit_growth(*stream, &g));
        kv_bytes_total += delta;
        stream->invalidate_graphs();
        kv_regrows.fetch_add(1u, std::memory_order_relaxed);
        return Status::Ok();
    }

    // Re-arms a pinned-metadata fence at scope exit -- on success AND on every error return -- so device work already
    // enqueued against that metadata is always waited for before the host rewrites it.
    struct FenceArm {
        Impl*     I;
        uint64_t* ev;
        ~FenceArm() { (void)I->fence_mark(*ev); }
    };

    // Runs one target pass: metadata + Engram prefetch, then eager enqueue or a captured graph (Full, R <= 8).
    Status run_pass(PassCtx& pc) {
        normalize_segments(pc);
        for (uint32_t s = 0; s < pc.nseg; ++s) DS41_TRY(grow_slot(pc.seg[s].st, pc.seg[s].pos0 + pc.seg[s].rows));
        // The pinned pass metadata is rewritten below: wait only for the last pass that read it (no full sync).
        DS41_TRY(fence_wait(fence_pass));
        const FenceArm arm{this, &fence_pass};
        GraphKey key{};
        const bool graph = graphs_on && pc.kind == PassKind::Full && pc.rows <= kMaxTokensPerStep &&
                           pc.head != HeadKind::None && pc.exact &&
                           (pc.nseg == 1u ? single_pass_key(pc, &key) : batch_pass_key(pc, &key));
        // Release every Engram job slot even when a step failed midway (wait on a consumed ticket is a no-op).
        auto release_tickets = [&pc, this]() {
            for (uint64_t t : pc.eng_ticket) {
                if (t != 0u) (void)engram->wait(t);
            }
        };
        const Status ps = prepare_pass(pc, graph);
        if (!ps.ok()) {
            release_tickets();
            return ps;
        }
        if (!graph) {
            const Status st = enqueue_pass(pc);
            release_tickets();
            return st;
        }
        if (pc.nseg > 1u) batched_graph_steps.fetch_add(1u, std::memory_order_relaxed);
        return launch_graph_or_capture(key, [this, cap = pc]() { return enqueue_pass(cap); });
    }

    bool single_pass_key(const PassCtx& pc, GraphKey* key) const noexcept {
        key->step_kind = pc.rows == 1u ? uint8_t{0} : uint8_t{1};
        key->rows = static_cast<uint16_t>(pc.rows);
        key->batch_bucket = static_cast<uint16_t>(pc.slot + 1u);
        fill_key_flags(pc, key);
        return true;
    }

    void fill_key_flags(const PassCtx& pc, GraphKey* key) const noexcept {
        key->spec_mode = static_cast<uint8_t>(cfg.spec.mode);
        key->flags = static_cast<uint8_t>((pc.head == HeadKind::Logits ? 1u : 0u) | (pc.taps ? 2u : 0u));
    }

    // Batched pass (B = 2..4): everything by value in the captured body is a function of each stream's (slot, rows), so
    // the key packs them in segment order: `rows` = 4-bit row counts, `batch_bucket` = 4-bit slot + 1 (0 = no segment).
    // Positions, ids and ring slots only reach the device through the pinned metadata. Returns false (run eagerly) the
    // first time a shape appears, for slots > 14 and past kMaxBatchGraphs shapes: one-off shapes never pay for a
    // capture. Both TP ranks see the same pass sequence, and the collectives are the same either way.
    bool batch_pass_key(const PassCtx& pc, GraphKey* key) noexcept {
        if (!batch_graphs_on) return false;
        uint32_t rows = 0, bucket = 0;
        for (uint32_t b = 0; b < pc.nseg; ++b) {
            const uint32_t r = pc.seg[b].rows, id = pc.seg[b].slot + 1u;
            if (r == 0u || r > 15u || id > 15u) return false;
            rows |= r << (4u * b);
            bucket |= id << (4u * b);
        }
        key->step_kind = 4;
        key->rows = static_cast<uint16_t>(rows);
        key->batch_bucket = static_cast<uint16_t>(bucket);
        fill_key_flags(pc, key);
        for (uint32_t i = 0; i < n_batch_keys; ++i) {
            if (batch_keys[i] == *key) return true;
        }
        if (n_batch_keys < kMaxBatchGraphs) batch_keys[n_batch_keys++] = *key;
        return false;
    }

    // Replays the graph of `key`, or captures `fn` (BY VALUE: host-fallback streams keep the callable for later
    // launch_graph() replays) and launches it. Every per-step input of a captured body reaches the device through pinned
    // metadata buffers; by-value kernel scalars inside a body are constants of the key.
    template <typename Fn>
    Status launch_graph_or_capture(const GraphKey& key, Fn fn) {
        if (stream->has_graph(key)) {
            DS41_PROF(kPGraphReplay);
            ++graph_launches;
            return stream->launch_graph(key);
        }
        ++graph_captures;
        capturing = true;
        const Status st = stream->capture_and_launch(key, fn);  // std::function holds a COPY of fn
        capturing = false;
        return st;
    }

    // =================================================================================================================
    // DSpark (contract §6)
    // =================================================================================================================
    // Commit DSpark context: tap rows [tap_row0, tap_row0 + n) of the last pass (sc.taps) are the committed positions
    // [pos_first, pos_first + n) of slot `slot`. Graph-captured for n <= 8 (decode / verify commits).
    Status ds_commit(Dsv41KvState* st, uint32_t slot, uint32_t pos_first, uint32_t tap_row0, uint32_t n) {
        if (!dspark_on || n == 0u) return Status::Ok();
        DS41_PROF(kPDsCommit);
        // Only the last 128 committed rows are ever read (§6.1).
        if (n > kCtxCommitRows) {
            const uint32_t skip = n - kCtxCommitRows;
            tap_row0 += skip;
            pos_first += skip;
            n = kCtxCommitRows;
        }
        DS41_TRY(fence_wait(fence_commit));  // c_pos / c_slot / tap_perm are pinned metadata
        {
            const FenceArm arm{this, &fence_commit};  // re-armed on success and on every error return
            DS41_TRY(write_and_enqueue_ds_commit(st, slot, pos_first, tap_row0, n));
        }
        Dsv41SeqCursor& c = st->cursor();
        const uint32_t lo = pos_first, hi = pos_first + n;
        if (c.ds_ctx_hi != lo) c.ds_ctx_lo = lo;  // non-contiguous history => restart the window
        c.ds_ctx_hi = hi;
        return Status::Ok();
    }

    Status write_and_enqueue_ds_commit(Dsv41KvState* st, uint32_t slot, uint32_t pos_first, uint32_t tap_row0,
                                       uint32_t n) {
        int32_t* cp = host<int32_t>(md.c_pos);
        int32_t* cs = host<int32_t>(md.c_slot);
        int32_t* tpm = host<int32_t>(md.tap_perm);
        for (uint32_t r = 0; r < n; ++r) {
            const uint32_t p = pos_first + r;
            cp[r] = static_cast<int32_t>(p);
            cs[r] = static_cast<int32_t>(p % kSwaRingSize);
            for (uint32_t t = 0; t < kDsv41NumTaps; ++t) tpm[r * 3u + t] = static_cast<int32_t>(t * Rmax + tap_row0 + r);
        }
        if (draft_graphs_on && n <= kMaxTokensPerStep) {
            GraphKey key{};
            key.step_kind = 3;
            key.rows = static_cast<uint16_t>(n);
            key.batch_bucket = static_cast<uint16_t>(slot + 1u);
            key.spec_mode = static_cast<uint8_t>(cfg.spec.mode);
            return launch_graph_or_capture(key, [this, st, n]() { return enqueue_ds_commit(st, n); });
        }
        return enqueue_ds_commit(st, n);
    }

    // Device body of ds_commit (positions / ring slots / tap rows only through the pinned metadata).
    Status enqueue_ds_commit(Dsv41KvState* st, uint32_t n) {
        CudaStream& s = *stream;
        const BufferView cat = sc.taps_cat.view(0, uint64_t(n) * 3u * D * 2u);
        DS41_TRY(kn::embed_lookup_sharded(s, md.tap_perm.view(0, uint64_t(n) * 12u), sc.taps.view(), cat, n * 3u, D, 0,
                                          3u * Rmax));
        const BufferView mx = sc.main_x.view(0, uint64_t(n) * D * 2u);
        const Dsv41DsparkWeights& dw = w->dspark;
        DS41_TRY(kn::exl3_linear(s, cat, dw.main_proj, mx, sc.s16.view(), sc.s32.view(), n, false, false, true));
        DS41_TRY(kn::rmsnorm_fp64_exact(s, mx, dw.main_norm, mx, n, D));
        const BufferView kv = sc.dskv.view(0, uint64_t(n) * kHeadDim * 2u);
        for (uint32_t b = 0; b < mc.dspark_num_layers; ++b) {
            const Dsv41AttnWeights& a = dw.blocks[b].attn;
            DS41_TRY(kn::exl3_linear(s, mx, a.wkv, kv, sc.s16.view(), sc.s32.view(), n, false, false, true));
            DS41_TRY(kn::rmsnorm_fp64_exact(s, kv, a.kv_norm, kv, n, kHeadDim));
            DS41_TRY(kn::kv_rope_and_quantize_584(s, kv, sc.inv_plain.view(0, 128), md.c_pos.view(0, uint64_t(n) * 4u),
                                                  md.c_slot.view(0, uint64_t(n) * 4u), st->ds_ring(b), n));
        }
        return Status::Ok();
    }

    // One DSpark draft block for the anchor at position P: fills drafts[0..5) and confidences.
    Status ds_draft(Dsv41KvState* st, uint32_t slot, int32_t anchor, uint32_t P, int32_t* drafts, float* confs) {
        DS41_PROF(kPDsDraft);
        CudaStream& s = *stream;
        const uint32_t N = kDsparkBlockSize;
        DS41_TRY(fence_wait(fence_draft));  // d_ids / d_pos / ctx_slots are pinned metadata
        const FenceArm arm{this, &fence_draft};  // re-armed on success and on every error return
        int32_t* di = host<int32_t>(md.d_ids);
        int32_t* dp = host<int32_t>(md.d_pos);
        for (uint32_t i = 0; i < N; ++i) {
            di[i] = i == 0u ? anchor : mc.dspark_noise_token_id;
            dp[i] = static_cast<int32_t>(P + i);
        }
        int32_t* cs = host<int32_t>(md.ctx_slots);
        const uint32_t lo = P > kSlidingWindow ? P - kSlidingWindow : 0u;
        for (uint32_t i = 0; i < N; ++i) {
            int32_t* row = cs + uint64_t(i) * kIndexTopK;
            uint32_t j = 0;
            for (uint32_t p = lo; p < P; ++p) row[j++] = static_cast<int32_t>(p % kSwaRingSize);
            for (; j < kIndexTopK; ++j) row[j] = -1;
        }
        // mtp.0..2 + head + candidate top-K (+ TP gather / re-interleave): one captured graph per slot. The Markov
        // kernel takes the anchor BY VALUE, so it always runs eagerly after the (replayed) body.
        if (draft_graphs_on) {
            GraphKey key{};
            key.step_kind = 2;
            key.rows = static_cast<uint16_t>(N);
            key.batch_bucket = static_cast<uint16_t>(slot + 1u);
            key.spec_mode = static_cast<uint8_t>(cfg.spec.mode);
            DS41_TRY(launch_graph_or_capture(key, [this, st]() { return enqueue_ds_draft(st); }));
        } else {
            DS41_TRY(enqueue_ds_draft(st));
        }
        const Dsv41DsparkWeights& dw = w->dspark;
        const BufferView cv = tp ? sc.cand_vals.view(0, uint64_t(N) * W * kc * 4u) : sc.tk_vals.view(0, uint64_t(N) * kc * 4u);
        const BufferView ci = tp ? sc.cand_ids.view(0, uint64_t(N) * W * kc * 4u) : sc.tk_ids.view(0, uint64_t(N) * kc * 4u);
        DS41_TRY(kn::dspark_markov_draft(s, ci, cv, drows(sc.hidden, N), dw.markov_w1, dw.markov_w2, dw.conf_w,
                                         md.h_draft.view(0, N * 4u), md.h_conf.view(0, N * 4u), anchor, N, W * kc));
        DS41_TRY(s.synchronize());  // the host decides the verify width from these drafts / confidences
        std::memcpy(drafts, md.h_draft.host_ptr, N * 4u);
        std::memcpy(confs, md.h_conf.host_ptr, N * 4u);
        return Status::Ok();
    }

    // Device body of one DSpark draft block (all inputs device-indirect: d_ids, d_pos, ctx_slots, the slot's rings).
    Status enqueue_ds_draft(Dsv41KvState* st) {
        CudaStream& s = *stream;
        const uint32_t N = kDsparkBlockSize;
        const Dsv41DsparkWeights& dw = w->dspark;
        DS41_TRY(embed_streams(md.d_ids.view(0, N * 4u), N));
        BufferView g_ffn, g_attn;
        LayerTopology swa{};
        PassSeg seg{};
        seg.st = st;
        seg.rows = N;
        for (uint32_t b = 0; b < mc.dspark_num_layers; ++b) {
            const Dsv41LayerWeights& lw = dw.blocks[b];
            swa.layer_id = b;
            if (b == 0u) {
                DS41_TRY(kn::mhc_site_only(s, xrows(N), BufferView{}, lw.attn_norm, lw.hc_attn.fn, lw.hc_attn.base,
                                           lw.hc_attn.scale, drows(sc.u, N), c4(sc.a_pre, N), c4(sc.a_post, N),
                                           c16(sc.a_comb, N), N));
            } else {
                DS41_TRY(kn::mhc_boundary_fused(s, xrows(N), g_ffn, c4(sc.f_pre, N), c4(sc.f_post, N),
                                                c16(sc.f_comb, N), lw.attn_norm, lw.hc_attn.fn, lw.hc_attn.base,
                                                lw.hc_attn.scale, drows(sc.u, N), c4(sc.a_pre, N), c4(sc.a_post, N),
                                                c16(sc.a_comb, N), BufferView{}, N, W, ffn_f32()));
            }
            DS41_TRY(attention(lw, swa, b, &seg, 1u, N, true, 0, false, true, &g_attn));
            DS41_TRY(kn::mhc_boundary_fused(s, xrows(N), g_attn, c4(sc.a_pre, N), c4(sc.a_post, N), c16(sc.a_comb, N),
                                            lw.ffn_norm, lw.hc_ffn.fn, lw.hc_ffn.base, lw.hc_ffn.scale, drows(sc.u, N),
                                            c4(sc.f_pre, N), c4(sc.f_post, N), c16(sc.f_comb, N), BufferView{}, N, W,
                                            false));
            DS41_TRY(moe(lw.moe, N, true, &g_ffn));
        }
        DS41_TRY(kn::mhc_final_boundary(s, xrows(N), g_ffn, c4(sc.f_pre, N), c4(sc.f_post, N), c16(sc.f_comb, N),
                                        dw.final_norm, drows(sc.hidden, N), drows(sc.normed, N), N, W, ffn_f32()));
        const BufferView lg = sc.logits.view(0, uint64_t(N) * Vl * 4u);
        DS41_TRY(kn::exl3_linear(s, drows(sc.normed, N), w->head, lg, sc.s16.view(), sc.s32.view(), N, true, false,
                                 true));
        const BufferView tv = sc.tk_vals.view(0, uint64_t(N) * kc * 4u);
        const BufferView ti = sc.tk_ids.view(0, uint64_t(N) * kc * 4u);
        DS41_TRY(kn::logits_topk_local(s, lg, tv, ti, N, Vl, vlo, kc));
        if (tp) {
            DS41_PROF(kPRoceAg);
            const BufferView gv = sc.tk_gvals.view(0, uint64_t(W) * N * kc * 4u);
            const BufferView gi = sc.tk_gids.view(0, uint64_t(W) * N * kc * 4u);
            DS41_TRY(comm->all_gather_bf16(tv, gv, uint64_t(N) * kc * 2u, s));
            DS41_TRY(comm->all_gather_bf16(ti, gi, uint64_t(N) * kc * 2u, s));
            // [W, 5, kc] -> [5, W, kc] in ONE row gather each (raw uint16 copies: bit-exact for F32 / I32 records).
            const uint32_t words = kc * 2u;  // 16-bit words per kc-record row
            DS41_TRY(kn::embed_lookup_sharded(s, md.d_cand_perm.view(0, uint64_t(N) * W * 4u), gv,
                                              sc.cand_vals.view(0, uint64_t(N) * W * kc * 4u), N * W, words, 0, N * W));
            DS41_TRY(kn::embed_lookup_sharded(s, md.d_cand_perm.view(0, uint64_t(N) * W * 4u), gi,
                                              sc.cand_ids.view(0, uint64_t(N) * W * kc * 4u), N * W, words, 0, N * W));
        }
        return Status::Ok();
    }

    // =================================================================================================================
    // Request flow
    // =================================================================================================================
    const CedPlan* ced_plan_cur = nullptr;  // plan of the request whose encoder chunk is being enqueued

    static bool cancel_flag_set(const Active& a) {
        return a.req.cancel_flag && a.req.cancel_flag->load(std::memory_order_relaxed);
    }

    // Stop-token membership alone (min_tokens not applied).
    bool is_stop_id(const SamplingParams& sp, int32_t tok) const {
        if (!sp.ignore_eos && tok == mc.eos_token_id) return true;
        return std::find(sp.stop_token_ids.begin(), sp.stop_token_ids.end(), tok) != sp.stop_token_ids.end();
    }

    // `a.gen` already counts `tok`.
    bool is_stop(const Active& a, int32_t tok) const {
        const SamplingParams& sp = a.req.sampling;
        return !host_sampling::min_tokens_blocks_stop(a.gen, sp.min_tokens) && is_stop_id(sp, tok);
    }

    // `undelivered`: committed rows whose tokens were not emitted yet (the cursor runs ahead inside a verified block).
    uint32_t remaining(const Active& a, uint32_t undelivered = 0u) const {
        const uint32_t by_tokens = a.req.sampling.max_tokens > a.gen ? a.req.sampling.max_tokens - a.gen : 0u;
        const uint32_t cur_len = a.slot < slots.size() ? slots[a.slot]->cursor().seq_len : 0u;
        const uint32_t seq = cur_len > undelivered ? cur_len - undelivered : 0u;
        const uint32_t by_ctx = cfg.max_model_len > seq + 1u ? cfg.max_model_len - seq - 1u : 0u;
        return std::min(by_tokens, by_ctx);
    }

    void set_status(uint32_t slot, bool busy, uint32_t prompt, uint32_t decoded) {
        if (slot >= status.size()) return;
        std::lock_guard<std::mutex> lk(state_mu);
        status[slot].is_processing = busy;
        status[slot].prompt_tokens = prompt;
        status[slot].cached_tokens = 0;
        status[slot].decoded_tokens = decoded;
    }

    // First free slot index (UINT32_MAX when none). Rank 0 sends it with Admit / Debug / Logprobs.
    uint32_t peek_free_slot() const noexcept {
        for (uint32_t i = 0; i < slot_busy.size(); ++i) {
            if (slot_busy[i] == 0u) return i;
        }
        return UINT32_MAX;
    }

    Status acquire_slot(uint32_t* out) {
        // TP: rank 0 chose the slot index; both ranks must take that very slot (identical capacities across ranks).
        const uint32_t forced = forced_slot;
        forced_slot = UINT32_MAX;
        for (uint32_t i = 0; i < slot_busy.size(); ++i) {
            if (forced != UINT32_MAX && i != forced) continue;
            if (slot_busy[i] == 0u) {
                slot_busy[i] = 1u;
                DS41_TRY(slots[i]->reset(*stream));
                if (i < sfx.size() && sfx[i]) sfx[i]->reset();
                if (i < slot_cut.size()) {
                    slot_cut[i] = kCutInit;
                    slot_acc[i] = 0.5f * (kAccHigh + kAccLow);  // neutral start: no immediate cut move
                }
                *out = i;
                return Status::Ok();
            }
        }
        return Status::Err(ErrorCode::Busy, "deepseek_v41: no free sequence slot");
    }

    void release_slot(uint32_t slot) {
        if (slot < slot_busy.size()) slot_busy[slot] = 0u;
        set_status(slot, false, 0, 0);
    }

    void finish(Active& a, FinishReason fr, std::vector<int32_t> toks, std::string err = {}) {
        if (a.done) return;
        a.done = true;
        a.m.completion_tokens = a.gen;
        if (a.gen > 0u) a.m.decode_ms = ms_since(a.t_dec);
        if (a.slot != UINT32_MAX) {
            release_slot(a.slot);
            a.slot = UINT32_MAX;
        }
        {
            std::lock_guard<std::mutex> lk(state_mu);
            metrics.requests_running = metrics.requests_running > 0u ? metrics.requests_running - 1u : 0u;
        }
        if (a.events && a.cb) {
            TokenStreamEvent ev;
            ev.token_ids = std::move(toks);
            ev.finish_reason = fr;
            ev.metrics = a.m;
            ev.error_message = std::move(err);
            a.cb(ev);
        }
    }

    // Emit one token; true when the request finished. `undelivered`: later tokens of the same verified block.
    bool emit(Active& a, int32_t tok, uint32_t undelivered = 0u) {
        a.toks.push_back(tok);
        a.comp.push_back(engram_on ? engram->compress(tok) : kEngramDead);
        a.gen += 1u;
        if (a.slot < sfx.size() && sfx[a.slot]) sfx[a.slot]->ingest(&tok, 1u);
        {
            std::lock_guard<std::mutex> lk(state_mu);
            metrics.generation_tokens_total += 1u;
        }
        set_status(a.slot, true, a.prompt_len, a.gen);
        FinishReason fr = FinishReason::None;
        if (is_stop(a, tok)) fr = FinishReason::Stop;
        else if (a.cancel_latched) fr = FinishReason::Cancelled;
        else if (remaining(a, undelivered) == 0u) fr = FinishReason::Length;
        if (fr != FinishReason::None) {
            finish(a, fr, {tok});
            return true;
        }
        if (a.events && a.cb) {
            TokenStreamEvent ev;
            ev.token_ids = {tok};
            a.cb(ev);
        }
        return false;
    }

    bool admit_begin(Active&& in) {
        Active a = std::move(in);
        a.t0 = Clock::now();
        a.prompt_len = static_cast<uint32_t>(a.req.prompt_tokens.size());
        a.m.prompt_tokens = a.prompt_len;
        {
            std::lock_guard<std::mutex> lk(state_mu);
            metrics.requests_running += 1u;
            metrics.prompt_tokens_total += a.prompt_len;
        }
        if (a.prompt_len == 0u || a.prompt_len + 1u > cfg.max_model_len) {
            finish(a, FinishReason::Error, {}, a.prompt_len == 0u ? "deepseek_v41: empty prompt"
                                                                  : "deepseek_v41: prompt exceeds max_model_len");
            return false;
        }
        if (a.req.sampling.max_tokens == 0u) {
            finish(a, FinishReason::Length, {});  // nothing to generate: no slot, no prefill, no TP command
            return false;
        }
        uint32_t slot = 0;
        const Status st = acquire_slot(&slot);
        if (!st.ok()) {
            finish(a, FinishReason::Error, {}, st.message);
            return false;
        }
        a.slot = slot;
        // (No pool growth here: on TP = 2 rank 0 admits OUTSIDE lockstep, before the Admit command reaches rank 1. The
        // growth hint runs at the first prefill action instead -- a lockstep point on both ranks.)
        a.toks = a.req.prompt_tokens;
        a.toks.reserve(size_t(a.prompt_len) + std::min<uint32_t>(a.req.sampling.max_tokens, cfg.max_model_len) + 8u);
        a.comp.resize(a.toks.size());
        for (size_t i = 0; i < a.toks.size(); ++i) a.comp[i] = engram_on ? engram->compress(a.toks[i]) : kEngramDead;
        a.comp.reserve(a.toks.capacity());
        a.plan = compute_ced_plan(a.prompt_len);
        if (a.chunk == 0u) a.chunk = chunk_rows;
        a.phase = mc.ced_enabled() && a.plan.prefill_end > 0u && a.phase != Phase::FullPrefill ? Phase::Encoder
                                                                                                : Phase::FullPrefill;
        a.prefill_done = 0;
        if (a.slot < sfx.size() && sfx[a.slot]) sfx[a.slot]->ingest(a.req.prompt_tokens.data(), a.prompt_len);
        set_status(slot, true, a.prompt_len, 0);
        active.push_back(std::move(a));
        return true;
    }

    // One prefill action (encoder chunk / full chunk / replay). Leaves a.phase == Decode when the prompt is consumed.
    Status prefill_step(Active& a) {
        Dsv41KvState* st = slots[a.slot].get();
        const CedPlan& plan = a.plan;
        if ((a.phase == Phase::Encoder || a.phase == Phase::FullPrefill) && a.prefill_done == 0u) {
            // On-demand pool growth hint (lockstep on both TP ranks): room for the prompt + 1024 tokens, clamped to
            // max_model_len HERE only; past that the pools double when a pass actually needs it (run_pass catches
            // genuine overflow), so a huge max_tokens never pre-grows to max_model_len.
            DS41_TRY(grow_slot(st, std::min<uint32_t>(cfg.max_model_len, a.prompt_len + 1024u)));
        }
        if (a.phase == Phase::Encoder || a.phase == Phase::FullPrefill) {
            if (a.prefill_done < plan.prefill_end) {
                const uint32_t n = std::min(a.chunk, plan.prefill_end - a.prefill_done);
                PassCtx pc{};
                pc.st = st;
                pc.slot = a.slot;
                pc.ids = a.toks.data() + a.prefill_done;
                pc.hist_c = a.comp.data();
                pc.pos0 = a.prefill_done;
                pc.rows = n;
                pc.kind = a.phase == Phase::Encoder ? PassKind::Encoder : PassKind::Full;
                pc.head = HeadKind::None;
                pc.exact = cfg.strict_rows_exact || n <= kMaxTokensPerStep;
                // CED-equivalent full prefill: decoder layers clamp their SWA window at R_0 exactly like the replay.
                if (pc.kind == PassKind::Full && mc.ced_enabled()) pc.min_swa = static_cast<int32_t>(plan.r0);
                bool want_taps = false;
                if (dspark_on && pc.kind == PassKind::Full) {
                    // Full prefill: DSpark context for the last 128 prompt rows.
                    want_taps = a.prefill_done + n + kCtxCommitRows > plan.prefill_end;
                } else if (dspark_on) {
                    // Encoder chunk overlapping the replay tail [R_0, n - 1): compute (and stash) the ENCODER-layer
                    // taps of those rows -- the replay never visits layers < E (review: CED tap poisoning).
                    uint32_t s0 = 0, d0 = 0, m0 = 0;
                    want_taps = ced_stash_overlap(plan, a.prefill_done, a.prefill_done + n, &s0, &d0, &m0);
                }
                pc.taps = want_taps;
                ced_plan_cur = &plan;
                DS41_TRY(run_pass(pc));
                if (want_taps && pc.kind == PassKind::Full) DS41_TRY(ds_commit(st, a.slot, pc.pos0, 0, n));
                st->cursor().advance(n, a.comp.data() + a.prefill_done);
                a.prefill_done += n;
                prof_report("prefill chunk");
                if (a.prefill_done < plan.prefill_end) return Status::Ok();
            }
            if (a.phase == Phase::Encoder && plan.keep > 0u) {
                a.phase = Phase::Replay;
                return Status::Ok();
            }
        } else if (a.phase == Phase::Replay) {
            PassCtx pc{};
            pc.st = st;
            pc.slot = a.slot;
            pc.ids = a.toks.data() + plan.r0;
            pc.hist_c = a.comp.data();
            pc.pos0 = plan.r0;
            pc.rows = plan.keep;
            pc.kind = PassKind::Replay;
            pc.head = HeadKind::None;
            pc.exact = cfg.strict_rows_exact || plan.keep <= kMaxTokensPerStep;
            pc.min_swa = static_cast<int32_t>(plan.r0);
            pc.taps = dspark_on;
            DS41_TRY(run_pass(pc));
            if (dspark_on) DS41_TRY(ds_commit(st, a.slot, plan.r0, 0, plan.keep));
            prof_report("ced replay");
        }
        // CED and the CED-equivalent full prefill both leave decoder rings valid from R_0 on.
        st->cursor().r0 = mc.ced_enabled() ? plan.r0 : 0u;
        a.phase = Phase::Decode;
        a.m.prompt_ms = ms_since(a.t0);
        a.t_dec = Clock::now();
        return Status::Ok();
    }

    // Target pass of rows [anchor, drafts...] at P with the head; returns greedy targets or leaves full logits.
    Status target_rows(Active& a, const int32_t* ids, uint32_t R, bool full_logits, bool verify) {
        Dsv41KvState* st = slots[a.slot].get();
        PassCtx pc{};
        pc.st = st;
        pc.slot = a.slot;
        pc.ids = ids;
        pc.hist_c = a.comp.data();
        pc.pos0 = st->cursor().seq_len;
        pc.rows = R;
        pc.kind = PassKind::Full;
        pc.head = full_logits ? HeadKind::Logits : HeadKind::Greedy;
        pc.taps = dspark_on;
        pc.exact = true;
        if (verify) DS41_TRY(st->begin_verify(*stream, R));
        return run_pass(pc);
    }

    bool needs_full_logits(const Active& a) const {
        return a.req.sampling.temperature > 0.0f || !a.req.sampling.logit_bias.empty();
    }

    // Full-logit sampling (T > 0 and/or logit_bias): Mode B over R rows with R - 1 deterministic drafts (q = one-hot).
    // Returns the emitted tokens (n >= 1) in out[0..n).
    Status sample_full(Active& a, uint32_t R, const int32_t* drafts, int32_t* out, uint32_t* n_out) {
        CudaStream& s = *stream;
        BufferView logits = logits_view(R);
        if (!a.req.sampling.logit_bias.empty()) {
            DS41_TRY(s.copy_d2h_async(md.h_logits.host_ptr, logits, uint64_t(R) * V * 4u));
            DS41_TRY(s.synchronize());
            float* hl = host<float>(md.h_logits);
            for (uint32_t r = 0; r < R; ++r) {
                for (const auto& [id, b] : a.req.sampling.logit_bias) {
                    if (id >= 0 && static_cast<uint32_t>(id) < V) hl[uint64_t(r) * V + uint32_t(id)] += b;
                }
            }
            DS41_TRY(s.copy_h2d_async(logits, md.h_logits.host_ptr, uint64_t(R) * V * 4u));
        }
        DS41_TRY(s.synchronize());
        float* q = host<float>(md.draft_probs);
        for (uint32_t t = 0; t + 1u < kMaxTokensPerStep; ++t) {
            if (qhot[t] >= 0) q[uint64_t(t) * V + uint32_t(qhot[t])] = 0.0f;
            qhot[t] = -1;
        }
        int32_t* so = host<int32_t>(md.sample_out);
        for (uint32_t t = 0; t < kMaxTokensPerStep; ++t) so[t] = -1;
        for (uint32_t t = 0; t + 1u < R; ++t) {
            so[t] = drafts[t];
            if (drafts[t] >= 0 && static_cast<uint32_t>(drafts[t]) < V) {
                q[uint64_t(t) * V + uint32_t(drafts[t])] = 1.0f;
                qhot[t] = drafts[t];
            }
        }
        SamplerDispatchParams p{};
        p.logits_f32 = logits;
        p.draft_probs_f32 = R > 1u ? md.draft_probs.view(0, uint64_t(R - 1u) * V * 4u) : BufferView{};
        p.out_tokens_i32 = md.sample_out.view(0, uint64_t(R) * 4u);
        p.rows = R;
        p.vocab_real = V;
        p.vocab_stride = V;
        p.temperature = a.req.sampling.temperature;
        p.top_p = a.req.sampling.top_p;
        p.top_k = a.req.sampling.top_k;
        p.min_p = a.req.sampling.min_p;
        p.logit_softcap = 0.0f;
        p.philox_seed = a.seed;
        p.philox_offset = slots[a.slot]->cursor().seq_len;
        DS41_TRY(a.req.sampling.temperature > 0.0f ? st_dispatch_sample_mode_b(s, p) : st_dispatch_sample_greedy(s, p));
        DS41_TRY(s.synchronize());
        uint32_t n = 0;
        if (a.req.sampling.temperature > 0.0f) {
            while (n < R && so[n] >= 0) ++n;
        } else {
            // Greedy over biased logits: accept drafts while they match the row targets.
            n = 0;
            for (uint32_t t = 0; t < R; ++t) {
                const int32_t tgt = so[t];
                ++n;
                if (t + 1u >= R || tgt != drafts[t]) break;
            }
        }
        for (uint32_t i = 0; i < n; ++i) out[i] = so[i];
        *n_out = std::max<uint32_t>(n, 1u);
        return Status::Ok();
    }

    // ---- speculative drafting ---------------------------------------------------------------------------------------
    // Draft budget of a stream: spec_k, the remaining tokens and the context room (minus the anchor row), <= 7.
    uint32_t base_kcap(const Active& a) const {
        const uint32_t P = slots[a.slot]->cursor().seq_len;
        const uint32_t rem = remaining(a);
        const uint32_t room = cfg.max_model_len > P + 1u ? cfg.max_model_len - P - 1u : 0u;
        return std::min({spec_k, rem > 0u ? rem - 1u : 0u, room > 0u ? room - 1u : 0u, kMaxTokensPerStep - 1u});
    }

    // DSpark confidence cut of a slot: the debug / A-B override, else the per-slot adaptive cut, else spec.fixed_cut.
    float current_cut(uint32_t slot) const {
        const float ov = cut_override.load(std::memory_order_relaxed);
        if (ov >= 0.0f) return ov;
        if (!cfg.spec.adaptive_cut) return cfg.spec.fixed_cut;
        return slot < slot_cut.size() ? slot_cut[slot] : kCutInit;
    }

    // EWMA of the accept rate of DSpark-drafted verify steps steers the slot's cut: lower when drafts land (draft more),
    // higher when they miss (hard prose: stop wasting verify rows). Inputs are lockstep on both TP ranks (rank 0's
    // synced drafts + all-gathered greedy targets), and rank 0's (k, drafts) stay authoritative anyway.
    void update_cut(uint32_t slot, uint32_t proposed, uint32_t accepted) {
        if (!cfg.spec.adaptive_cut || proposed == 0u || slot >= slot_cut.size()) return;
        const float rate = static_cast<float>(accepted) / static_cast<float>(proposed);
        float& e = slot_acc[slot];
        e = (1.0f - kAccEwmaAlpha) * e + kAccEwmaAlpha * rate;
        float& c = slot_cut[slot];
        if (e > kAccHigh) c = std::max(kCutMin, c - kCutStep);
        else if (e < kAccLow) c = std::min(kCutMax, c + kCutStep);
    }

    struct StepDraft {
        uint32_t P   = 0;
        uint32_t k   = 0;
        DraftSrc src = DraftSrc::None;
        int32_t  rows_ids[kMaxTokensPerStep] = {};  // [anchor, drafts...]
        int32_t  drafts[kMaxTokensPerStep] = {};
    };

    // Drafts up to `kcap` tokens for `a`: DSpark (when its context is complete) cut at the slot's confidence threshold,
    // falling back to the zero-GPU-cost suffix automaton whenever DSpark yields nothing (also the SuffixOnly mode).
    // TP = 2: one rank-0-authoritative sync whenever a drafting branch ran (both ranks take it together).
    Status draft_for(Active& a, uint32_t kcap, StepDraft* d) {
        Dsv41KvState* st = slots[a.slot].get();
        Dsv41SeqCursor& cur = st->cursor();
        d->P = cur.seq_len;
        d->k = 0;
        d->src = DraftSrc::None;
        d->rows_ids[0] = a.toks.back();
        const bool spec_allowed = a.use_spec && spec_rt.load(std::memory_order_relaxed) && kcap > 0u;
        SuffixAutomaton* sa = (a.slot < sfx.size() && sfx[a.slot]) ? sfx[a.slot].get() : nullptr;
        bool drafted = false;  // a drafting branch ran (identical on both TP ranks: lockstep inputs only)
        if (spec_allowed && dspark_on && cur.dspark_ready(d->P)) {
            drafted = true;
            int32_t dd[kDsparkBlockSize] = {};
            float conf[kDsparkBlockSize] = {};
            DS41_TRY(ds_draft(st, a.slot, d->rows_ids[0], d->P, dd, conf));
            const float cut = current_cut(a.slot);
            const uint32_t kmax = std::min<uint32_t>(kcap, kDsparkBlockSize);
            while (d->k < kmax && conf[d->k] >= cut && dd[d->k] >= 0 && static_cast<uint32_t>(dd[d->k]) < V) {
                d->drafts[d->k] = dd[d->k];
                ++d->k;
            }
            if (d->k > 0u) d->src = DraftSrc::DSpark;
        } else if (spec_allowed && sa != nullptr) {
            drafted = true;
        }
        if (drafted && d->k == 0u && sa != nullptr) {
            d->k = std::min(sa->propose(d->drafts, kcap), kcap);
            if (d->k > 0u) d->src = DraftSrc::Suffix;
        }
        if (tp && drafted) {
            DS41_PROF(kPTpSync);
            DS41_TRY(tp_sync_drafts(a, d->P, &d->k, d->drafts, &d->src));
        }
        for (uint32_t i = 0; i < d->k; ++i) d->rows_ids[i + 1u] = d->drafts[i];
        return Status::Ok();
    }

    // After the verify pass: commit the accepted prefix of stream `a` (pass rows [row0, row0 + k + 1)), update spec
    // bookkeeping, the DSpark context, and emit the tokens `out[0 .. n_emit)`.
    Status commit_stream(Active& a, const StepDraft& d, uint32_t row0, const int32_t* out, uint32_t n_emit,
                         Dsv41DebugResult* dbg) {
        Dsv41KvState* st = slots[a.slot].get();
        const uint32_t k = d.k;
        const uint32_t n_commit = n_emit;  // anchor + accepted drafts (rows whose inputs were correct)
        // Spec accounting counts only the accepted drafts emit() will deliver (a block may end early on a stop token or on
        // the token budget). Evaluated before the commit below advances the cursor.
        const SamplingParams& sp = a.req.sampling;
        const uint32_t budget = a.cancel_latched ? 1u : remaining(a);
        const uint32_t delivered =
            host_sampling::deliverable_count(out, n_emit, a.gen, sp.min_tokens, budget,
                                             [&](int32_t t) { return is_stop_id(sp, t); });
        const uint32_t accepted = k > 0u ? host_sampling::delivered_accepts(n_commit - 1u, delivered) : 0u;
        int64_t committed_c[kMaxTokensPerStep] = {};
        for (uint32_t i = 0; i < n_commit; ++i) {
            committed_c[i] = engram_on ? engram->compress(d.rows_ids[i]) : kEngramDead;
        }
        if (k > 0u) {
            // The stream's kv_c / sc_c rows of this pass start at row0 (exact M2 carry rebuild per stream).
            BufferView kt[kDsv41MaxRatio2], stt[kDsv41MaxRatio2];
            for (uint32_t ks = 0, i = 0; ks < mc.num_kv_sources(); ++ks) {
                if (mc.kv_slot_ratio2_index[ks] < 0 || i >= kDsv41MaxRatio2) continue;
                kt[i] = sc.kvc[ks].view(uint64_t(row0) * kHeadDim * 4u);
                stt[i] = sc.scc[ks].view(uint64_t(row0) * kHeadDim * 4u);
                ++i;
            }
            DS41_TRY(st->commit_verify(*stream, n_commit, committed_c, kt, stt));
            std::lock_guard<std::mutex> lk(state_mu);
            metrics.spec_drafts_total += 1u;
            metrics.spec_draft_tokens_total += k;
            metrics.spec_accepted_total += accepted;
            if (d.src == DraftSrc::Suffix) {
                metrics.suffix_draft_tokens_tot += k;
                metrics.suffix_accepted_tot += accepted;
            }
        } else {
            st->cursor().advance(1u, committed_c);
        }
        if (k > 0u && d.src == DraftSrc::Suffix && a.slot < sfx.size() && sfx[a.slot]) {
            sfx[a.slot]->record_outcome(k, accepted);
        }
        if (k > 0u && d.src == DraftSrc::DSpark) update_cut(a.slot, k, accepted);
        a.m.spec_proposed += k;
        a.m.spec_accepted += accepted;
        a.m.spec_steps += k > 0u ? 1u : 0u;
        if (dbg != nullptr) {
            dbg->spec_steps += k > 0u ? 1u : 0u;
            dbg->spec_drafted += k;
            dbg->spec_accepted += accepted;
        }
        // DSpark context for the committed positions [P, P + n_commit) (their taps are pass rows [row0, ...)).
        if (dspark_on) DS41_TRY(ds_commit(st, a.slot, d.P, row0, n_commit));
        // Emit anchor successors: the accepted drafts then the corrected / bonus token (the next anchor).
        for (uint32_t i = 0; i < n_emit; ++i) {
            if (a.done) break;
            if (emit(a, out[i], n_emit - 1u - i)) break;
        }
        return Status::Ok();
    }

    void note_step(Clock::time_point t_step) {
        {
            std::lock_guard<std::mutex> lk(state_mu);
            metrics.gpu_step_seconds_sum += ms_since(t_step) * 1e-3;
            metrics.gpu_step_count += 1u;
        }
        prof_decode_tick(1u);
    }

    // One decode / speculative step of `a` (anchor = a.toks.back() at P = seq_len). Emits tokens.
    Status decode_step(Active& a, Dsv41DebugResult* dbg = nullptr) {
        StepDraft d;
        DS41_TRY(draft_for(a, base_kcap(a), &d));
        const bool full = needs_full_logits(a);
        const uint32_t R = d.k + 1u;
        const auto t_step = Clock::now();
        DS41_TRY(target_rows(a, d.rows_ids, R, full, d.k > 0u));
        int32_t out[kMaxTokensPerStep] = {};
        uint32_t n_emit = 0;
        if (full) {
            DS41_TRY(sample_full(a, R, d.drafts, out, &n_emit));
        } else {
            DS41_TRY(stream->synchronize());  // greedy targets readback (the single host decision point)
            for (uint32_t t = 0; t < R; ++t) {
                out[t] = greedy_row(t, R);
                ++n_emit;
                if (t + 1u >= R || out[t] != d.drafts[t]) break;
            }
        }
        DS41_TRY(commit_stream(a, d, 0, out, n_emit, dbg));
        note_step(t_step);
        return Status::Ok();
    }

    // Batched decode of B = 2..4 greedy streams in ONE multi-row target pass (R = sum r_b <= 8): weights are read once
    // for all streams; only the KV-state-touching CSA2 steps loop over the streams. Per-stream draft budget
    // (8 / B) - 1 keeps R <= 8 (B = 2: 1 + 3 rows each; B = 3, 4: 1 + 1). Row-exact kernels make every stream's rows
    // bit-identical to its isolated decode (G0), so the token streams equal serial execution at T = 0.
    Status decode_batch(const std::vector<Active*>& streams) {
        const uint32_t B = static_cast<uint32_t>(streams.size());
        if (B < 2u || B > kMaxBatchStreams) return Status::Err(ErrorCode::InvalidArgument, "deepseek_v41: bad batch");
        // Slot order: one graph shape per set of streams, whatever their arrival order (rows-exact kernels make the row
        // order irrelevant to the tokens; slot indices are identical on both TP ranks).
        std::array<Active*, kMaxBatchStreams> v{};
        std::copy(streams.begin(), streams.end(), v.begin());
        if (batch_graphs_on) {
            for (uint32_t i = 1; i < B; ++i) {
                for (uint32_t j = i; j > 0u && v[j]->slot < v[j - 1u]->slot; --j) std::swap(v[j], v[j - 1u]);
            }
        }
        const uint32_t per = kMaxTokensPerStep / B - 1u;
        std::array<StepDraft, kMaxBatchStreams> d{};
        std::array<uint32_t, kMaxBatchStreams> row0{};
        uint32_t rows = 0;
        for (uint32_t b = 0; b < B; ++b) {
            Active& a = *v[b];
            DS41_TRY(draft_for(a, std::min(base_kcap(a), per), &d[b]));
            row0[b] = rows;
            rows += d[b].k + 1u;
        }
        PassCtx pc{};
        pc.nseg = B;
        for (uint32_t b = 0; b < B; ++b) {
            Active& a = *v[b];
            Dsv41KvState* st = slots[a.slot].get();
            if (d[b].k > 0u) DS41_TRY(st->begin_verify(*stream, d[b].k + 1u));
            PassSeg& g = pc.seg[b];
            g.st = st;
            g.slot = a.slot;
            g.ids = d[b].rows_ids;
            g.hist_c = a.comp.data();
            g.pos0 = d[b].P;
            g.row0 = row0[b];
            g.rows = d[b].k + 1u;
        }
        pc.st = pc.seg[0].st;
        pc.slot = pc.seg[0].slot;
        pc.pos0 = pc.seg[0].pos0;
        pc.rows = rows;
        pc.kind = PassKind::Full;
        pc.head = HeadKind::Greedy;
        pc.taps = dspark_on;
        pc.exact = true;
        const auto t_step = Clock::now();
        DS41_TRY(run_pass(pc));
        DS41_TRY(stream->synchronize());  // greedy targets of every stream
        for (uint32_t b = 0; b < B; ++b) {
            const uint32_t R = d[b].k + 1u;
            int32_t out[kMaxTokensPerStep] = {};
            uint32_t n_emit = 0;
            for (uint32_t t = 0; t < R; ++t) {
                out[t] = greedy_row(row0[b] + t, rows);
                ++n_emit;
                if (t + 1u >= R || out[t] != d[b].drafts[t]) break;
            }
            DS41_TRY(commit_stream(*v[b], d[b], row0[b], out, n_emit, nullptr));
        }
        batched_steps.fetch_add(1u, std::memory_order_relaxed);
        batched_rows.fetch_add(rows, std::memory_order_relaxed);
        note_step(t_step);
        return Status::Ok();
    }

    // =================================================================================================================
    // Prompt logprobs (every prompt row through all layers; logits of row t predict token t + 1)
    // =================================================================================================================
    Status logprobs_body(const std::vector<int32_t>& ids, uint32_t top_k, PromptLogprobsResult* out) {
        const uint32_t P = static_cast<uint32_t>(ids.size());
        if (P == 0u) return Status::Err(ErrorCode::InvalidArgument, "deepseek_v41: empty prompt");
        if (P > cfg.max_model_len) {
            return Status::Err(ErrorCode::ContextOverflow, "deepseek_v41: prompt exceeds max_model_len");
        }
        for (int32_t t : ids) {
            if (t < 0 || static_cast<uint32_t>(t) >= V) {
                return Status::Err(ErrorCode::InvalidArgument, "deepseek_v41: token id out of range");
            }
        }
        uint32_t slot = 0;
        DS41_TRY(acquire_slot(&slot));
        std::vector<int64_t> comp(P);
        for (uint32_t i = 0; i < P; ++i) comp[i] = engram_on ? engram->compress(ids[i]) : kEngramDead;
        if (out != nullptr) {
            out->prompt_token_ids = ids;
            out->rows.assign(P, {});
        }
        Status s = Status::Ok();
        const uint32_t step = std::min<uint32_t>(chunk_rows, Rmax);
        for (uint32_t p0 = 0; p0 < P && s.ok(); p0 += step) {
            const uint32_t n = std::min(step, P - p0);
            PassCtx pc{};
            pc.st = slots[slot].get();
            pc.slot = slot;
            pc.ids = ids.data() + p0;
            pc.hist_c = comp.data();
            pc.pos0 = p0;
            pc.rows = n;
            pc.kind = PassKind::Full;
            pc.head = HeadKind::Logits;
            pc.exact = cfg.strict_rows_exact || n <= kMaxTokensPerStep;
            s = run_pass(pc);
            for (uint32_t h0 = 0; h0 < n && s.ok(); h0 += kHeadRowBlock) {
                const uint32_t hn = std::min(kHeadRowBlock, n - h0);
                if (n > std::max<uint32_t>(kHeadRowBlock, kMaxTokensPerStep) || h0 > 0u) {
                    s = enqueue_head(h0, hn, HeadKind::Logits, cfg.strict_rows_exact || hn <= kMaxTokensPerStep);
                }
                if (s.ok()) s = stream->copy_d2h_async(md.h_logits.host_ptr, logits_view(hn), uint64_t(hn) * V * 4u);
                if (s.ok()) s = stream->synchronize();
                if (s.ok() && out != nullptr) {
                    const float* hl = host<float>(md.h_logits);
                    for (uint32_t r = 0; r < hn; ++r) {
                        const uint32_t j = p0 + h0 + r + 1u;
                        if (j < P) out->rows[j] = logprob_row(hl + uint64_t(r) * V, V, top_k, ids[j]);
                    }
                }
            }
            if (s.ok()) pc.st->cursor().advance(n, comp.data() + p0);
        }
        (void)stream->synchronize();
        release_slot(slot);
        return s;
    }

    // =================================================================================================================
    // Debug generation (test hook)
    // =================================================================================================================
    Status debug_body(const std::vector<int32_t>& prompt, const Dsv41DebugOptions& o, Dsv41DebugResult* out) {
        *out = Dsv41DebugResult{};
        if (prompt.empty() || uint64_t(prompt.size()) + uint64_t(o.new_tokens) + 1u > cfg.max_model_len) {
            return Status::Err(ErrorCode::InvalidArgument, "deepseek_v41 debug: bad prompt length");
        }
        for (int32_t t : prompt) {
            if (t < 0 || static_cast<uint32_t>(t) >= V) {
                return Status::Err(ErrorCode::InvalidArgument, "deepseek_v41 debug: token id out of range");
            }
        }
        Active a;
        a.req.prompt_tokens = prompt;
        a.req.sampling.temperature = 0.0f;
        a.req.sampling.max_tokens = std::max<uint32_t>(1u, o.new_tokens);
        a.req.sampling.ignore_eos = true;
        a.events = false;
        a.use_spec = o.use_spec;
        a.seq_id = 0x40000000u | (next_seq_id++ & 0x3FFFFFFFu);
        if (o.token_by_token) {
            a.chunk = 1u;
            a.phase = Phase::FullPrefill;
        } else {
            a.chunk = o.prefill_chunk > 0u ? std::min(o.prefill_chunk, chunk_rows) : chunk_rows;
            a.phase = o.ced_prefill ? Phase::Encoder : Phase::FullPrefill;
        }
        if (!admit_begin(std::move(a))) return Status::Err(ErrorCode::Busy, "deepseek_v41 debug: no free slot");
        Active& r = active.back();
        Status s = Status::Ok();
        while (s.ok() && !r.done && r.phase != Phase::Decode) s = prefill_step(r);
        out->r0 = r.plan.r0;
        bool first = true;
        while (s.ok() && !r.done) {
            const size_t before = r.toks.size();
            s = decode_step(r, out);
            for (size_t i = before; i < r.toks.size(); ++i) out->tokens.push_back(r.toks[i]);
            if (s.ok() && first && o.keep_logits) {
                // Full logits of the first decode row (token n - 1 at position n - 1): its normed hidden is still row 0
                // of sc.normed (the step's later work never touches it) and the head is rows-exact.
                s = enqueue_head(0, 1, HeadKind::Logits, true);
                if (s.ok()) s = stream->copy_d2h_async(md.h_logits.host_ptr, logits_view(1), uint64_t(V) * 4u);
                if (s.ok()) s = stream->synchronize();
                if (s.ok()) {
                    const float* hl = host<float>(md.h_logits);
                    out->first_logits.assign(hl, hl + V);
                }
            }
            first = false;
        }
        if (!r.done) finish(r, s.ok() ? FinishReason::Stop : FinishReason::Error, {});
        active.pop_back();
        return s;
    }

    // Test hook body (see DeepSeekV41Engine::debug_dspark_probe).
    Status dspark_probe_body(const std::vector<int32_t>& prompt, const Dsv41DebugOptions& o, uint32_t prior_rows,
                             std::vector<int32_t>* drafts, std::vector<float>* confs) {
        if (!dspark_on) return Status::Err(ErrorCode::Unsupported, "deepseek_v41 probe: spec mode is not dspark");
        if (prompt.empty() || prompt.size() + kDsparkBlockSize + 2u > cfg.max_model_len) {
            return Status::Err(ErrorCode::InvalidArgument, "deepseek_v41 probe: bad prompt length");
        }
        for (int32_t t : prompt) {
            if (t < 0 || static_cast<uint32_t>(t) >= V) {
                return Status::Err(ErrorCode::InvalidArgument, "deepseek_v41 probe: token id out of range");
            }
        }
        Active a;
        a.req.prompt_tokens = prompt;
        a.req.sampling.temperature = 0.0f;
        a.req.sampling.max_tokens = 2u;  // the plain step emits 1 token; the request stays live for the draft
        a.req.sampling.ignore_eos = true;
        a.events = false;
        a.use_spec = false;
        a.seq_id = 0x20000000u | (next_seq_id++ & 0x1FFFFFFFu);
        if (o.token_by_token) {
            a.chunk = 1u;
            a.phase = Phase::FullPrefill;
        } else {
            a.chunk = o.prefill_chunk > 0u ? std::min(o.prefill_chunk, chunk_rows) : chunk_rows;
            a.phase = o.ced_prefill ? Phase::Encoder : Phase::FullPrefill;
        }
        if (!admit_begin(std::move(a))) return Status::Err(ErrorCode::Busy, "deepseek_v41 probe: no free slot");
        Active& r = active.back();
        Status s = Status::Ok();
        while (s.ok() && !r.done && r.phase != Phase::Decode) s = prefill_step(r);
        if (s.ok() && !r.done) s = decode_step(r);  // plain R = 1 step at n - 1: completes the DSpark context
        if (s.ok() && r.done) s = Status::Err(ErrorCode::InvalidArgument, "deepseek_v41 probe: request ended early");
        if (s.ok()) {
            Dsv41KvState* st = slots[r.slot].get();
            const uint32_t P = st->cursor().seq_len;
            if (!st->cursor().dspark_ready(P)) {
                s = Status::Err(ErrorCode::InvalidArgument, "deepseek_v41 probe: DSpark context incomplete");
            } else {
                if (prior_rows > 1u && Gl > 1u) {
                    // Exactly what prepare_pass leaves behind after an R = prior_rows target pass.
                    s = stream->synchronize();
                    write_group_perms(host<int32_t>(md.perm_in), host<int32_t>(md.perm_out),
                                      std::min(prior_rows, Rmax), Gl);
                }
                int32_t dd[kDsparkBlockSize] = {};
                float cf[kDsparkBlockSize] = {};
                if (s.ok()) s = ds_draft(st, r.slot, r.toks.back(), P, dd, cf);
                if (s.ok()) {
                    drafts->assign(dd, dd + kDsparkBlockSize);
                    confs->assign(cf, cf + kDsparkBlockSize);
                }
            }
        }
        if (!r.done) finish(r, s.ok() ? FinishReason::Stop : FinishReason::Error, {});
        active.pop_back();
        return s;
    }

    // =================================================================================================================
    // TP = 2 lockstep
    // =================================================================================================================
    Status tp_send(TpCmd cmd, const std::vector<uint8_t>& payload = {}) {
        if (!tp_leader()) return Status::Ok();
        if (tp_dead.load(std::memory_order_acquire)) {
            return Status::Err(ErrorCode::IoError, "deepseek_v41 tp: lockstep channel to rank 1 is down");
        }
        cmd.magic = kTpMagic;
        cmd.seq = ++tp_seq;
        cmd.payload_bytes = payload.size();
        cmd.checksum = tp_checksum(cmd);
        Status st = comm->broadcast_bytes(&cmd, sizeof(cmd));
        if (st.ok() && !payload.empty()) st = comm->broadcast_bytes(const_cast<uint8_t*>(payload.data()), payload.size());
        if (!st.ok()) {
            tp_dead.store(true, std::memory_order_release);
            std::fprintf(stderr, "[deepseek_v41 tp] rank 0: lockstep broadcast failed: %s\n", st.message.c_str());
        }
        return st;
    }

    // TP = 2, inside decode_step on BOTH ranks right after drafting (both ranks take the drafting branch together:
    // its inputs -- seq_len, gen, DSpark context bounds, spec knobs -- are lockstep state): rank 0 broadcasts its
    // (k, drafts); rank 1 adopts them. A mismatch on rank 1 is reported once (it would otherwise change rank 1's verify
    // width / accept count and desynchronise every later collective); a seq_len / gen mismatch is a hard desync.
    bool draft_mismatch_logged = false;
    Status tp_sync_drafts(const Active& a, uint32_t seq_len, uint32_t* k, int32_t* drafts, DraftSrc* src) {
        TpDraftSync d{};
        d.magic = kTpMagic;
        d.k = std::min<uint32_t>(*k, kMaxTokensPerStep - 1u);
        d.seq_len = seq_len;
        d.gen = a.gen;
        d.src = static_cast<uint32_t>(*src);
        for (uint32_t i = 0; i < d.k; ++i) d.ids[i] = drafts[i];
        const TpDraftSync mine = d;
        DS41_TRY(comm->broadcast_bytes(&d, sizeof(d)));  // rank 0 sends, rank 1 receives rank 0's
        if (rank == 0u) return Status::Ok();
        if (d.magic != kTpMagic || d.k > kMaxTokensPerStep - 1u || d.src > 2u) return desync("corrupt draft sync");
        if (d.seq_len != mine.seq_len || d.gen != mine.gen) {
            return desync("draft sync at seq_len " + std::to_string(mine.seq_len) + " / gen " +
                          std::to_string(mine.gen) + " but rank 0 is at " + std::to_string(d.seq_len) + " / " +
                          std::to_string(d.gen));
        }
        if ((d.k != mine.k || std::memcmp(d.ids, mine.ids, sizeof(d.ids)) != 0) && !draft_mismatch_logged) {
            draft_mismatch_logged = true;
            std::fprintf(stderr,
                         "[deepseek_v41 tp] rank %u: local draft decision (k = %u) differs from rank 0 (k = %u) at "
                         "seq_len %u; adopting rank 0's (reported once)\n",
                         rank, mine.k, d.k, seq_len);
        }
        *k = d.k;
        *src = static_cast<DraftSrc>(d.src);
        for (uint32_t i = 0; i < d.k; ++i) drafts[i] = d.ids[i];
        return Status::Ok();
    }

    static TpCmd make_cmd(TpKind k, uint32_t seq_id = 0, uint32_t arg0 = 0, uint32_t flags = 0) {
        TpCmd c{};
        c.kind = static_cast<uint32_t>(k);
        c.seq_id = seq_id;
        c.arg0 = arg0;
        c.flags = flags;
        return c;
    }

    // Runtime spec knobs every spec decision depends on (carried by Decode / Debug commands so rank 1 decides alike).
    void stamp_spec_knobs(TpCmd* c) const noexcept {
        if (spec_rt.load(std::memory_order_relaxed)) c->flags |= kTpFlagSpecRt;
        const float cut = cut_override.load(std::memory_order_relaxed);
        std::memcpy(&c->arg1, &cut, sizeof(cut));
    }
    void apply_spec_knobs(const TpCmd& c) noexcept {
        spec_rt.store((c.flags & kTpFlagSpecRt) != 0u, std::memory_order_relaxed);
        float cut = -1.0f;
        std::memcpy(&cut, &c.arg1, sizeof(cut));
        cut_override.store(cut, std::memory_order_relaxed);
    }

    void tp_shutdown() {
        if (!tp_leader() || !tp_created || comm == nullptr) return;
        std::lock_guard<std::mutex> ex(exec_mu);
        if (tp_shutdown_sent) return;
        tp_shutdown_sent = true;
        if (tp_dead.load(std::memory_order_acquire)) return;
        if (stream) (void)stream->synchronize();
        (void)tp_send(make_cmd(TpKind::Shutdown));
        tp_dead.store(true, std::memory_order_release);
    }

    Active* find_active(uint32_t seq_id) {
        for (Active& a : active) {
            if (a.seq_id == seq_id && !a.done) return &a;
        }
        return nullptr;
    }

    static Status desync(const std::string& what) {
        return Status::Err(ErrorCode::InvalidArgument, "deepseek_v41 tp: rank 1 out of lockstep: " + what);
    }

    Status tp_execute(const TpCmd& cmd) {
        std::vector<uint8_t> payload;
        if (cmd.payload_bytes > 0u) {
            if (cmd.payload_bytes > (1ull << 31)) return desync("oversized payload");
            payload.assign(static_cast<size_t>(cmd.payload_bytes), 0u);
            DS41_TRY(comm->broadcast_bytes(payload.data(), payload.size()));
        }
        switch (static_cast<TpKind>(cmd.kind)) {
            case TpKind::Admit: {
                Active a;
                uint64_t seed = 0;
                DS41_TRY(tp_unpack_request(payload, &a.req, &seed));
                a.seed = seed;
                a.seq_id = cmd.seq_id;
                a.events = false;
                a.use_spec = true;
                forced_slot = cmd.arg0;  // rank 0's slot index (identical pool capacities on both ranks)
                const bool admitted = admit_begin(std::move(a));
                forced_slot = UINT32_MAX;
                if (!admitted) return desync("admission of request " + std::to_string(cmd.seq_id) + " into slot " +
                                             std::to_string(cmd.arg0) + " failed");
                break;
            }
            case TpKind::Prefill: {
                Active* a = find_active(cmd.seq_id);
                if (a == nullptr || a->phase == Phase::Decode) return desync("prefill of an unknown request");
                if (a->prefill_done != cmd.arg0) return desync("prefill cursor mismatch");
                const Status s = prefill_step(*a);
                if (!s.ok()) finish(*a, FinishReason::Error, {}, s.message);
                break;
            }
            case TpKind::Decode: {
                Active* a = find_active(cmd.seq_id);
                if (a == nullptr || a->phase != Phase::Decode) return desync("decode of an unknown request");
                if (slots[a->slot]->cursor().seq_len != cmd.arg0) return desync("decode position mismatch");
                a->cancel_latched = (cmd.flags & kTpFlagCancel) != 0u;
                apply_spec_knobs(cmd);
                if (a->cancel_latched) {
                    finish(*a, FinishReason::Cancelled, {});
                } else {
                    const Status s = decode_step(*a);
                    if (!s.ok()) finish(*a, FinishReason::Error, {}, s.message);
                }
                break;
            }
            case TpKind::DecodeBatch: {
                const uint32_t B = cmd.arg0;
                if (B == 0u || B > kMaxBatchStreams || payload.size() != size_t(B) * sizeof(TpBatchEntry)) {
                    return desync("bad decode-batch payload");
                }
                std::vector<Active*> list;
                for (uint32_t b = 0; b < B; ++b) {
                    TpBatchEntry e{};
                    std::memcpy(&e, payload.data() + size_t(b) * sizeof(e), sizeof(e));
                    Active* a = find_active(e.seq_id);
                    if (a == nullptr || a->phase != Phase::Decode) return desync("batched decode of an unknown request");
                    if (slots[a->slot]->cursor().seq_len != e.seq_len) return desync("batched decode position mismatch");
                    a->cancel_latched = e.cancel != 0u;
                    list.push_back(a);
                }
                apply_spec_knobs(cmd);
                run_decode_batch(list);
                break;
            }
            case TpKind::Release: {
                Active* a = find_active(cmd.seq_id);
                if (a != nullptr) finish(*a, FinishReason::Cancelled, {});
                break;
            }
            case TpKind::Debug: {
                if (payload.size() < sizeof(Dsv41DebugOptions) || ((payload.size() - sizeof(Dsv41DebugOptions)) % 4u) != 0u) {
                    return desync("bad debug payload");
                }
                Dsv41DebugOptions o{};
                std::memcpy(&o, payload.data(), sizeof(o));
                std::vector<int32_t> ids((payload.size() - sizeof(o)) / 4u);
                if (!ids.empty()) std::memcpy(ids.data(), payload.data() + sizeof(o), ids.size() * 4u);
                apply_spec_knobs(cmd);
                Dsv41DebugResult r;
                forced_slot = cmd.arg0;  // rank 0's slot index
                const Status ds = debug_body(ids, o, &r);
                forced_slot = UINT32_MAX;
                // Deterministic failures fail identically on rank 0; anything else desynchronises the collectives.
                if (!ds.ok()) std::fprintf(stderr, "[deepseek_v41 tp] rank %u: debug pass failed: %s\n", rank, ds.message.c_str());
                break;
            }
            case TpKind::Logprobs: {
                if ((payload.size() % 4u) != 0u) return desync("bad logprobs payload");
                std::vector<int32_t> ids(payload.size() / 4u);
                if (!ids.empty()) std::memcpy(ids.data(), payload.data(), payload.size());
                forced_slot = cmd.arg0;  // rank 0's slot index
                const Status ls = logprobs_body(ids, 0u, nullptr);
                forced_slot = UINT32_MAX;
                if (!ls.ok()) {
                    std::fprintf(stderr, "[deepseek_v41 tp] rank %u: prompt_logprobs pass failed: %s\n", rank,
                                 ls.message.c_str());
                }
                break;
            }
            default:
                return desync("unknown command kind " + std::to_string(cmd.kind));
        }
        active.erase(std::remove_if(active.begin(), active.end(), [](const Active& m) { return m.done; }),
                     active.end());
        return Status::Ok();
    }

    void tp_worker_loop() {
        bool clean = false;
        std::string why;
        for (;;) {
            if (tp_stop.load(std::memory_order_acquire)) {
                why = "local stop() before rank 0 shutdown";
                break;
            }
            TpCmd cmd{};
            Status st = comm->broadcast_bytes(&cmd, sizeof(cmd));
            if (!st.ok()) {
                why = "channel: " + st.message;
                break;
            }
            if (cmd.magic != kTpMagic || cmd.checksum != tp_checksum(cmd)) {
                why = "corrupt command";
                break;
            }
            if (cmd.seq != tp_seq + 1u) {
                why = "command sequence gap";
                break;
            }
            tp_seq = cmd.seq;
            const TpKind kind = static_cast<TpKind>(cmd.kind);
            if (kind == TpKind::Shutdown) {
                clean = true;
                break;
            }
            if (kind == TpKind::Heartbeat) continue;
            std::lock_guard<std::mutex> ex(exec_mu);
            st = tp_execute(cmd);
            if (!st.ok()) {
                why = st.message;
                break;
            }
        }
        {
            std::lock_guard<std::mutex> ex(exec_mu);
            if (stream) (void)stream->synchronize();
            for (Active& a : active) {
                if (!a.done) finish(a, FinishReason::Cancelled, {});
            }
            active.clear();
        }
        if (!clean) std::fprintf(stderr, "[deepseek_v41 tp] rank %u follower stopped: %s\n", rank, why.c_str());
        tp_ready.store(false, std::memory_order_release);
    }

    // Build-fingerprint / geometry cross-check of both ranks (one tiny all-gather after a barrier).
    Status tp_check_peer() {
        constexpr uint32_t kN = 12;
        uint32_t fp32 = 0;
        std::memcpy(&fp32, build_fp.data(), sizeof(fp32));
        const uint32_t mine[kN] = {kTpMagic, V, D, L, E, mc.num_heads, Rmax, chunk_rows, cfg.max_model_len,
                                   static_cast<uint32_t>(slots.size()),
                                   // bf16_moe_ag changes every MoE all-gather's size: a rank mismatch would desync.
                                   static_cast<uint32_t>(cfg.spec.mode) | (engram_on ? 0x100u : 0u) |
                                       (graphs_on ? 0x200u : 0u) | (bf16_moe_ag ? 0x400u : 0u) |
                                       // Different routers could pick different experts per rank; the other two are
                                       // 0-bit identical but kept equal so both ranks run the same work.
                                       (tc_router ? 0x800u : 0u) | (mhc_l2 ? 0x1000u : 0u) |
                                       (batch_graphs_on ? 0x2000u : 0u),
                                   fp32};
        uint32_t both[2 * kN] = {};
        DS41_TRY(stream->copy_h2d_async(sc.tk_vals.view(0, sizeof(mine)), mine, sizeof(mine)));
        DS41_TRY(stream->synchronize());
        DS41_TRY(comm->barrier());
        DS41_TRY(comm->all_gather_bf16(sc.tk_vals.view(0, sizeof(mine)), sc.tk_gvals.view(0, sizeof(both)),
                                       sizeof(mine) / 2u, *stream));
        DS41_TRY(stream->copy_d2h_async(both, sc.tk_gvals.view(0, sizeof(both)), sizeof(both)));
        DS41_TRY(stream->synchronize());
        static const char* const kNames[kN] = {"magic", "vocab", "hidden", "layers", "encoder layers", "heads",
                                               "scratch rows", "prefill chunk", "max_model_len", "slots",
                                               "spec / engram / graphs / bf16 MoE all-gather / wave 7 flags",
                                               "model fingerprint"};
        for (uint32_t i = 0; i < kN; ++i) {
            if (both[i] == both[kN + i]) continue;
            if (i == kN - 1u) continue;  // per-rank bundles hash differently (different shards)
            return Status::Err(ErrorCode::InvalidArgument, std::string("deepseek_v41 tp: ranks disagree on ") +
                                                               kNames[i] + " (" + std::to_string(both[i]) + " vs " +
                                                               std::to_string(both[kN + i]) + ")");
        }
        return Status::Ok();
    }

    // =================================================================================================================
    // Rank 0 worker
    // =================================================================================================================
    // Rank 0 error exit of a request rank 1 already mirrors: tell rank 1 to drop its mirror (frees the slot there).
    void lead_fail(Active& a, const std::string& msg) {
        if (tp_leader() && a.tp_announced && !tp_dead.load(std::memory_order_acquire)) {
            (void)tp_send(make_cmd(TpKind::Release, a.seq_id));
        }
        finish(a, FinishReason::Error, {}, msg);
    }

    // Rank 0 wrappers: broadcast first, then run the same action locally.
    void lead_prefill(Active& a) {
        if (tp_leader()) {
            if (!a.tp_announced) {
                TpCmd c = make_cmd(TpKind::Admit, a.seq_id, a.slot);  // rank 1 takes the SAME slot index
                if (!tp_send(c, tp_pack_request(a.req, a.seed)).ok()) {
                    finish(a, FinishReason::Error, {}, "deepseek_v41 tp: lockstep channel down");
                    return;
                }
                a.tp_announced = true;
            }
            if (!tp_send(make_cmd(TpKind::Prefill, a.seq_id, a.prefill_done)).ok()) {
                finish(a, FinishReason::Error, {}, "deepseek_v41 tp: lockstep channel down");
                return;
            }
        }
        const Status s = prefill_step(a);
        if (!s.ok()) lead_fail(a, s.message);
    }

    void lead_decode(Active& a) {
        a.cancel_latched = cancel_flag_set(a);
        if (tp_leader()) {
            TpCmd c = make_cmd(TpKind::Decode, a.seq_id, slots[a.slot]->cursor().seq_len,
                               a.cancel_latched ? kTpFlagCancel : 0u);
            stamp_spec_knobs(&c);
            if (!tp_send(c).ok()) {
                finish(a, FinishReason::Error, {}, "deepseek_v41 tp: lockstep channel down");
                return;
            }
        }
        if (a.cancel_latched) {
            finish(a, FinishReason::Cancelled, {});
            return;
        }
        const Status s = decode_step(a);
        if (!s.ok()) lead_fail(a, s.message);
    }

    // Both ranks: cancelled streams finish, the rest run one batched step (B >= 2) or a plain step (B == 1). The
    // stream list and cancel flags come from the DecodeBatch command, so both ranks make identical choices.
    void run_decode_batch(const std::vector<Active*>& list) {
        std::vector<Active*> live;
        live.reserve(list.size());
        for (Active* a : list) {
            if (a->cancel_latched) {
                finish(*a, FinishReason::Cancelled, {});
            } else {
                live.push_back(a);
            }
        }
        if (live.empty()) return;
        const Status s = live.size() == 1u ? decode_step(*live[0]) : decode_batch(live);
        if (!s.ok()) {
            for (Active* a : live) {
                if (!a->done) lead_fail(*a, s.message);
            }
        }
    }

    // Rank 0: one batched decode step of 2..4 greedy streams (broadcast to rank 1 first).
    void lead_decode_batch(const std::vector<Active*>& group) {
        std::vector<uint8_t> payload(group.size() * sizeof(TpBatchEntry));
        for (size_t b = 0; b < group.size(); ++b) {
            Active& a = *group[b];
            a.cancel_latched = cancel_flag_set(a);
            TpBatchEntry e{};
            e.seq_id = a.seq_id;
            e.seq_len = slots[a.slot]->cursor().seq_len;
            e.cancel = a.cancel_latched ? 1u : 0u;
            std::memcpy(payload.data() + b * sizeof(e), &e, sizeof(e));
        }
        if (tp_leader()) {
            TpCmd c = make_cmd(TpKind::DecodeBatch, 0, static_cast<uint32_t>(group.size()));
            stamp_spec_knobs(&c);
            if (!tp_send(c, payload).ok()) {
                for (Active* a : group) finish(*a, FinishReason::Error, {}, "deepseek_v41 tp: lockstep channel down");
                return;
            }
        }
        run_decode_batch(group);
    }

    void worker_loop() {
        for (;;) {
            std::vector<Pending> admit_now;
            bool idle = false;
            {
                std::unique_lock<std::mutex> lk(queue_mu);
                const auto has_work = [&] { return stop_req || !pending.empty() || !active.empty(); };
                if (tp_leader()) {
                    idle = !queue_cv.wait_for(lk, kTpHeartbeat, has_work);
                } else {
                    queue_cv.wait(lk, has_work);
                }
                if (stop_req) break;
                uint32_t free_slots = 0;
                for (uint8_t b : slot_busy) free_slots += b == 0u ? 1u : 0u;
                while (!idle && !pending.empty() && admit_now.size() < free_slots) {
                    admit_now.push_back(std::move(pending.front()));
                    pending.pop_front();
                }
                std::lock_guard<std::mutex> sl(state_mu);
                metrics.requests_waiting = pending.size();
            }
            std::lock_guard<std::mutex> ex(exec_mu);
            if (idle) {
                if (tp_leader() && !tp_dead.load(std::memory_order_acquire)) (void)tp_send(make_cmd(TpKind::Heartbeat));
                continue;
            }
            for (Pending& pd : admit_now) {
                Active a;
                a.req = std::move(pd.req);
                a.cb = std::move(pd.cb);
                a.seq_id = next_seq_id++;
                a.seed = armature::resolve_request_seed(a.req.sampling, a.req.request_id);
                if (cancel_flag_set(a)) {
                    a.t0 = Clock::now();
                    a.done = false;
                    {
                        std::lock_guard<std::mutex> lk(state_mu);
                        metrics.requests_running += 1u;
                    }
                    finish(a, FinishReason::Cancelled, {});
                    continue;
                }
                (void)admit_begin(std::move(a));
            }
            // FCFS: one prefill action for the oldest prefilling request, one decode step for every decoding one.
            for (Active& a : active) {
                if (a.done || a.phase == Phase::Decode) continue;
                if (cancel_flag_set(a)) {
                    if (tp_leader() && a.tp_announced) (void)tp_send(make_cmd(TpKind::Release, a.seq_id));
                    finish(a, FinishReason::Cancelled, {});
                    continue;
                }
                lead_prefill(a);
                break;
            }
            // Decode: greedy, bias-free streams are batched (2..4 per pass, weights read once); the rest step serially.
            std::vector<Active*> batchable, serial;
            for (Active& a : active) {
                if (a.done || a.phase != Phase::Decode) continue;
                if (batch_on && !needs_full_logits(a)) {
                    batchable.push_back(&a);
                } else {
                    serial.push_back(&a);
                }
            }
            if (batchable.size() >= 2u) {
                for (size_t i = 0; i < batchable.size(); i += kMaxBatchStreams) {
                    const size_t n = std::min<size_t>(kMaxBatchStreams, batchable.size() - i);
                    if (n == 1u) {
                        lead_decode(*batchable[i]);
                    } else {
                        lead_decode_batch(std::vector<Active*>(batchable.begin() + static_cast<std::ptrdiff_t>(i),
                                                               batchable.begin() + static_cast<std::ptrdiff_t>(i + n)));
                    }
                }
            } else {
                for (Active* a : batchable) lead_decode(*a);
            }
            for (Active* a : serial) {
                if (!a->done) lead_decode(*a);
            }
            active.erase(std::remove_if(active.begin(), active.end(), [](const Active& a) { return a.done; }),
                         active.end());
        }
        std::lock_guard<std::mutex> ex(exec_mu);
        for (Active& a : active) {
            if (!a.done) finish(a, FinishReason::Cancelled, {});
        }
        active.clear();
        std::deque<Pending> left;
        {
            std::lock_guard<std::mutex> lk(queue_mu);
            left.swap(pending);
        }
        for (Pending& pd : left) {
            TokenStreamEvent ev;
            ev.finish_reason = FinishReason::Cancelled;
            if (pd.cb) pd.cb(ev);
        }
    }
};

// =====================================================================================================================
// DeepSeekV41Engine
// =====================================================================================================================
DeepSeekV41Engine::DeepSeekV41Engine() : impl_(std::make_unique<Impl>()) {}

DeepSeekV41Engine::~DeepSeekV41Engine() {
    stop();
    if (impl_) impl_->tp_shutdown();  // TP rank 0 never started (debug / eval-only use): release rank 1 all the same
    if (impl_ && impl_->stream) {
        (void)impl_->stream->synchronize();
        impl_->stream->invalidate_graphs();
    }
}

Status DeepSeekV41Engine::create(const EngineConfig& cfg_in, const BundleInfo& info,
                                 std::unique_ptr<DeepSeekV41Engine>* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "DeepSeekV41Engine::create: null out");
    out->reset();
    if (info.family != ModelFamily::DeepSeekV41 || info.format_version != kFormatVersionV2) {
        return Status::Err(ErrorCode::Unsupported, "deepseek_v41: engine requires a DeepSeekV41 v2 bundle");
    }
    const SpecMode sm = cfg_in.spec.mode;
    if (sm != SpecMode::Off && sm != SpecMode::SuffixOnly && sm != SpecMode::DSpark) {
        return Status::Err(ErrorCode::Unsupported, "deepseek_v41: spec mode must be off, suffix or dspark");
    }
    std::unique_ptr<DeepSeekV41Engine> e(new DeepSeekV41Engine());
    Impl& I = *e->impl_;
    I.cfg = cfg_in;
    I.info = info;
    if (I.cfg.model_path.empty()) I.cfg.model_path = info.path;
    DS41_TRY(parse_dsv41_config(info, &I.mc));
    DS41_TRY(check_dsv41_tp(I.mc, cfg_in.tp_size, cfg_in.tp_rank));
    const Dsv41Config& mc = I.mc;
    I.tp = cfg_in.tp_size > 1u;
    I.W = cfg_in.tp_size;
    I.rank = cfg_in.tp_rank;
    I.D = mc.hidden_size;
    I.V = mc.vocab_size;
    I.Vl = mc.vocab_local();
    I.vlo = mc.vocab_lo();
    I.Hl = mc.local_heads();
    I.Gl = mc.local_groups();
    I.Il = mc.inter_local();
    I.L = mc.num_layers;
    I.E = mc.ced_enabled() ? mc.num_encoder_layers : mc.num_layers;
    if (I.cfg.max_model_len == 0u || I.cfg.max_model_len > mc.max_position_embeddings) {
        I.cfg.max_model_len = std::min<uint32_t>(std::max<uint32_t>(I.cfg.max_model_len, 1u), mc.max_position_embeddings);
    }
    I.chunk_rows = std::clamp<uint32_t>(I.cfg.prefill_chunk, 1u, kMaxPassRows);
    I.Rmax = std::max<uint32_t>({I.chunk_rows, kDsv41CedKeepMax + 1u, kHeadRowBlock, kMaxTokensPerStep});
    I.dspark_on = sm == SpecMode::DSpark;
    I.suffix_on = sm == SpecMode::SuffixOnly;
    I.spec_k = I.dspark_on ? std::clamp<uint32_t>(cfg_in.spec.max_draft_k, 1u, kDsparkBlockSize)
                           : (I.suffix_on ? std::clamp<uint32_t>(std::min(cfg_in.spec.max_draft_k, cfg_in.spec.suffix_max_k),
                                                                 1u, kMaxTokensPerStep - 1u)
                                          : 0u);

    DS41_TRY(CudaDevice::create(&I.dev, 0));
    DS41_TRY(CudaStream::create(*I.dev, &I.stream));
    if (!I.tp) {
        DS41_TRY(CollectiveBackend::create_null(&I.comm));
    } else {
        RoceConfig rc{};
        rc.rank = static_cast<int>(I.cfg.tp_rank);
        rc.world_size = static_cast<int>(I.cfg.tp_size);
        rc.master_addr = I.cfg.tp_master_addr;
        rc.master_port = I.cfg.tp_master_port;
        rc.hca_list = I.cfg.tp_hca_list;
        rc.loopback = I.cfg.tp_loopback;
        rc.bind_ip = I.cfg.roce_bind_ip;
        rc.peer_ip = I.cfg.roce_peer_ip;
        rc.auth_token = I.cfg.roce_auth_token;
        DS41_TRY(CollectiveBackend::create_roce(rc, &I.comm));
        if (I.comm == nullptr || I.comm->world_size() != static_cast<int>(I.W) ||
            I.comm->rank() != static_cast<int>(I.rank)) {
            return Status::Err(ErrorCode::InvalidArgument, "deepseek_v41 tp: collective rank / world size mismatch");
        }
    }

    Dsv41WeightOptions wo{};
    wo.wire_weights_on_start = I.cfg.wire_weights_on_start;
    wo.load_dspark = I.dspark_on;
    wo.require_dspark = I.dspark_on;
    DS41_TRY(Dsv41Weights::load(*I.dev, *I.stream, I.cfg.model_path, mc, wo, &I.w));
    if (I.dspark_on && !I.w->dspark.present) {
        return Status::Err(ErrorCode::InvalidArgument, "deepseek_v41: spec dspark requires a bundle with mtp.* tensors");
    }

    // Engram: "synthetic:<seed>" selects procedural tables (tests); "" disables Engram (zero contribution => no-op).
    {
        Dsv41EngramStore::Options eo{};
        eo.tp_rank = I.rank;
        eo.tp_size = I.W;
        eo.io_threads = std::max<uint32_t>(1u, I.cfg.ssd_io_threads);  // NVMe stores raise this to >= 24 (QD)
        eo.max_rows = I.Rmax;
        const std::string& ep = I.cfg.engram_path;
        if (ep.rfind("synthetic:", 0) == 0) {
            eo.synthetic = true;
            eo.synthetic_seed = std::strtoull(ep.c_str() + 10, nullptr, 10);
        } else {
            eo.engram_path = ep;
        }
        DS41_TRY(Dsv41EngramStore::open(mc, eo, &I.engram));
        I.engram_on = I.engram && I.engram->enabled() && mc.num_engram_layers() > 0u;
        if (!I.engram_on && mc.num_engram_layers() > 0u && I.rank == 0u) {
            std::fprintf(stderr, "[deepseek_v41] warning: no --engram-path: Engram layers contribute zero (no-op)\n");
        }
        if (mc.num_engram_layers() > kMaxEngramSlots && I.engram_on) {
            return Status::Err(ErrorCode::Unsupported, "deepseek_v41: at most 8 Engram layers are supported");
        }
    }

    // Engine scratch + pinned metadata FIRST (OomGuard pre-checked inside): the KV auto-budget below must see the memory
    // the engine already holds, or the slots could fill MemAvailable up to the OS reserve and starve the scratch.
    // init_scratch depends on neither the slot count nor graphs_on.
    DS41_TRY(I.init_scratch());

    // Per-slot state (SWA rings, compressed KV pools, carries, DSpark rings, CED stash) within the KV budget.
    I.slot_bytes = dsv41_slot_state_bytes(mc, I.cfg.max_model_len, I.dspark_on);
    uint32_t nslots = 0;
    DS41_TRY(dsv41_plan_slots(*I.dev, I.cfg.kv_budget_bytes, I.slot_bytes, std::max<uint32_t>(1u, I.cfg.max_num_seqs),
                              &nslots));
    for (uint32_t i = 0; i < nslots; ++i) {
        std::unique_ptr<Dsv41KvState> s;
        DS41_TRY(Dsv41KvState::create(*I.dev, *I.stream, mc, I.cfg.max_model_len, I.dspark_on, &s));
        I.slots.push_back(std::move(s));
        // Suffix automaton per slot: the SuffixOnly drafter, and DSpark's zero-GPU-cost fallback whenever DSpark
        // proposes nothing (incomplete context on the first step, or every confidence below the cut).
        if (I.suffix_on || I.dspark_on) {
            I.sfx.push_back(SuffixAutomaton::create(I.cfg.spec.suffix_min_ngram, I.cfg.spec.suffix_confident_match,
                                                    I.cfg.spec.suffix_max_k, I.cfg.spec.suffix_cooldown_steps));
        }
    }
    I.slot_busy.assign(nslots, 0u);
    I.kv_bytes_total = 0;
    for (const auto& s : I.slots) I.kv_bytes_total += s->bytes();  // explicit --kv-budget-gb accounting base
    I.slot_cut.assign(nslots, kCutInit);
    I.slot_acc.assign(nslots, 0.5f * (kAccHigh + kAccLow));

    // Graphs: TP = 1 and TP = 2 (RoCE collectives are graph-capturable); rollback STATOR_NO_DS41_CUDA_GRAPHS=1
    // (all) / STATOR_NO_DS41_TP2_GRAPHS=1 (TP = 2 only) / STATOR_NO_DS41_DRAFT_GRAPHS=1 (ds_draft / ds_commit only).
    I.graphs_on = I.cfg.enable_cuda_graphs && !env_flag("STATOR_NO_DS41_CUDA_GRAPHS") &&
                  !(I.tp && env_flag("STATOR_NO_DS41_TP2_GRAPHS"));
    I.draft_graphs_on = I.graphs_on && I.dspark_on && !env_flag("STATOR_NO_DS41_DRAFT_GRAPHS");
    I.batch_on = !env_flag("STATOR_NO_DS41_BATCH_DECODE");
    I.bf16_moe_ag = I.tp && !I.cfg.strict_rows_exact && !env_flag("STATOR_NO_DS41_BF16_MOE_AG");
    I.grouped_woa = !env_flag("STATOR_NO_DS41_GROUPED_WOA");
    // Wave 7 (STATOR_NO_DSV41_W7_EXL3_OPT is read by the EXL3 dispatcher, like its other rollback flags).
    I.tc_router = !I.cfg.strict_rows_exact && !env_flag("STATOR_NO_DSV41_W7_TC_ROUTER");
    I.mhc_l2 = !env_flag("STATOR_NO_DSV41_W7_MHC_L2");
    I.batch_graphs_on = I.graphs_on && I.batch_on && !env_flag("STATOR_NO_DSV41_W7_BATCH_DEC");
    I.profile_on = env_flag("STATOR_DS41_PROFILE");
    I.prof_t0 = Clock::now();

    {
        std::string buf = "stator.deepseek_v41.build_fp";
        const uint32_t fields[] = {kDsv41FamilyConfigVersion, static_cast<uint32_t>(ModelFamily::DeepSeekV41),
                                   info.format_version, info.weight_tier, I.chunk_rows, I.cfg.tp_size, I.cfg.tp_rank,
                                   static_cast<uint32_t>(sm)};
        buf.append(reinterpret_cast<const char*>(fields), sizeof(fields));
        buf.append(reinterpret_cast<const char*>(I.w->model_fp().data()), I.w->model_fp().size());
        buf.append(mc.json_sha);
        I.build_fp = format::blake3_hash(buf.data(), buf.size());
    }
    I.status.resize(nslots);
    for (uint32_t i = 0; i < nslots; ++i) {
        I.status[i].id = i;
        I.status[i].n_ctx = I.cfg.max_model_len;
    }
    I.metrics.spec_enabled = I.dspark_on || I.suffix_on;
    I.metrics.ple_gather_seconds = I.engram_on ? 0.0 : -1.0;
    if (I.tp) DS41_TRY(I.tp_check_peer());
    I.tp_created = true;
    *out = std::move(e);
    return Status::Ok();
}

Status DeepSeekV41Engine::start() {
    Impl& I = *impl_;
    if (I.running.load()) return Status::Ok();
    if (I.tp_follower()) {
        I.tp_stop.store(false, std::memory_order_release);
        I.tp_ready.store(true, std::memory_order_release);
        I.worker = std::thread([&I] { I.tp_worker_loop(); });
        I.running.store(true);
        return Status::Ok();
    }
    if (I.tp_leader() && I.tp_dead.load(std::memory_order_acquire)) {
        return Status::Err(ErrorCode::InvalidArgument, "deepseek_v41 tp: the TP group was shut down (restart both ranks)");
    }
    {
        std::lock_guard<std::mutex> lk(I.queue_mu);
        I.stop_req = false;
    }
    I.worker = std::thread([&I] { I.worker_loop(); });
    I.running.store(true);
    return Status::Ok();
}

void DeepSeekV41Engine::stop() {
    if (!impl_) return;
    Impl& I = *impl_;
    if (!I.running.load()) return;
    if (I.tp_follower()) {
        I.tp_stop.store(true, std::memory_order_release);
        if (I.worker.joinable()) I.worker.join();
        I.running.store(false);
        return;
    }
    {
        std::lock_guard<std::mutex> lk(I.queue_mu);
        I.stop_req = true;
    }
    I.queue_cv.notify_all();
    if (I.worker.joinable()) I.worker.join();
    I.tp_shutdown();
    I.running.store(false);
}

bool DeepSeekV41Engine::is_ready() const noexcept {
    if (!impl_ || !impl_->running.load()) return false;
    if (impl_->tp_follower()) return impl_->tp_ready.load(std::memory_order_acquire);
    return !(impl_->tp_leader() && impl_->tp_dead.load(std::memory_order_acquire));
}

Status DeepSeekV41Engine::submit(GenerationRequest req, TokenCallback on_event) {
    Impl& I = *impl_;
    if (I.tp_follower()) {
        return Status::Err(ErrorCode::InvalidArgument, "deepseek_v41 tp: rank > 0 follows rank 0; submit to rank 0");
    }
    if (!I.running.load()) return Status::Err(ErrorCode::InvalidArgument, "deepseek_v41: engine not started");
    if (!req.json_schema.empty()) {
        return Status::Err(ErrorCode::Unsupported, "deepseek_v41: response_format json_schema is not supported");
    }
    if (req.prompt_tokens.empty()) return Status::Err(ErrorCode::InvalidArgument, "deepseek_v41: empty prompt");
    if (req.prompt_tokens.size() + 1u > I.cfg.max_model_len) {
        return Status::Err(ErrorCode::ContextOverflow, "deepseek_v41: prompt exceeds max_model_len");
    }
    for (int32_t t : req.prompt_tokens) {
        if (t < 0 || static_cast<uint32_t>(t) >= I.V) {
            return Status::Err(ErrorCode::InvalidArgument, "deepseek_v41: token id out of range");
        }
    }
    {
        std::lock_guard<std::mutex> lk(I.queue_mu);
        I.pending.push_back({std::move(req), std::move(on_event)});
    }
    I.queue_cv.notify_all();
    return Status::Ok();
}

Status DeepSeekV41Engine::eval_prompt_logprobs(const std::vector<int32_t>& ids, uint32_t top_k,
                                               PromptLogprobsResult* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "deepseek_v41: null out");
    Impl& I = *impl_;
    const uint32_t P = static_cast<uint32_t>(ids.size());
    if (P == 0u) return Status::Err(ErrorCode::InvalidArgument, "deepseek_v41: empty prompt");
    if (P > I.cfg.max_model_len) return Status::Err(ErrorCode::ContextOverflow, "deepseek_v41: prompt exceeds max_model_len");
    for (int32_t t : ids) {
        if (t < 0 || static_cast<uint32_t>(t) >= I.V) {
            return Status::Err(ErrorCode::InvalidArgument, "deepseek_v41: token id out of range");
        }
    }
    if (I.tp_follower()) return Status::Err(ErrorCode::Unsupported, "deepseek_v41 tp: prompt_logprobs runs on rank 0");
    const auto t0 = Clock::now();
    std::lock_guard<std::mutex> ex(I.exec_mu);
    if (I.tp_leader()) {
        std::vector<uint8_t> payload(size_t(P) * 4u);
        std::memcpy(payload.data(), ids.data(), payload.size());
        I.forced_slot = I.peek_free_slot();  // both ranks take this slot index
        DS41_TRY(I.tp_send(Impl::make_cmd(TpKind::Logprobs, 0, I.forced_slot), payload));
    }
    const Status s = I.logprobs_body(ids, top_k, out);
    I.forced_slot = UINT32_MAX;
    out->eval_ms = ms_since(t0);
    return s;
}

Status DeepSeekV41Engine::set_runtime_ab_flags(bool spec_enabled, bool, float cut_override) {
    impl_->spec_rt.store(spec_enabled, std::memory_order_relaxed);
    impl_->cut_override.store(cut_override, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lk(impl_->state_mu);
    impl_->metrics.spec_enabled = (impl_->dspark_on || impl_->suffix_on) && spec_enabled;
    return Status::Ok();
}

armature::RuntimeAbFlags DeepSeekV41Engine::runtime_ab_flags() const {
    armature::RuntimeAbFlags f;
    f.spec_enabled        = impl_->spec_rt.load(std::memory_order_relaxed);
    f.head_screen_enabled = false;  // this family has no head screen
    f.cut_override        = impl_->cut_override.load(std::memory_order_relaxed);
    return f;
}

PrometheusSnapshot DeepSeekV41Engine::metrics_snapshot() const {
    const Impl& I = *impl_;
    PrometheusSnapshot s;
    {
        std::lock_guard<std::mutex> lk(I.state_mu);
        s = I.metrics;
    }
    s.spec_enabled = (I.dspark_on || I.suffix_on) && I.spec_rt.load(std::memory_order_relaxed);
    uint64_t used = 0;
    {
        std::lock_guard<std::mutex> lk(I.state_mu);
        for (const SlotStatus& st : I.status) used += st.is_processing ? 1u : 0u;
    }
    s.kv_pages_used = used;
    s.kv_pages_total = I.slots.size();
    s.ple_gather_seconds = I.engram_on ? I.engram->gather_seconds() : -1.0;
    return s;
}

std::vector<SlotStatus> DeepSeekV41Engine::slots_status() const {
    std::lock_guard<std::mutex> lk(impl_->state_mu);
    return impl_->status;
}

ServerInfo DeepSeekV41Engine::server_info() const {
    const Impl& I = *impl_;
    ServerInfo s;
    s.model_id = I.cfg.served_model_name.empty() ? std::string("DeepSeek-V4.1-Flash-1214") : I.cfg.served_model_name;
    s.model_root = I.cfg.model_path;
    s.system_fingerprint = "fp_" + format::hex_encode(I.build_fp).substr(0, 12);
    s.weight_tier = "exl3-mul1";
    s.draft_tier = I.dspark_on ? "dspark-mtp.0..2" : (I.suffix_on ? "suffix" : "none");
    s.kv_dtype = "fp8_e4m3";
    s.spec_mode = I.dspark_on ? "dspark" : (I.suffix_on ? "suffix" : "off");
    s.model_family = "deepseek_v41";
    s.bundle_format_version = I.info.format_version;
    s.max_model_len = I.cfg.max_model_len;
    s.max_num_seqs = static_cast<uint32_t>(I.slots.size());
    s.prefill_chunk = I.chunk_rows;
    s.busy_chunk = I.cfg.busy_chunk;
    s.spec_max_k = I.spec_k;
    s.tp_size = I.cfg.tp_size;
    s.ssd_cache_on = false;
    s.cuda_graphs_on = I.graphs_on;
    return s;
}

Status DeepSeekV41Engine::debug_generate(const std::vector<int32_t>& prompt, const Dsv41DebugOptions& opts,
                                         Dsv41DebugResult* out) {
    if (out == nullptr || prompt.empty()) return Status::Err(ErrorCode::InvalidArgument, "deepseek_v41 debug: bad args");
    Impl& I = *impl_;
    if (I.tp_follower()) return Status::Err(ErrorCode::Unsupported, "deepseek_v41 tp: debug_generate runs on rank 0");
    // Validate length and vocab bounds BEFORE any TP=2 RoCE broadcast so rank 0 never sends OOB tokens to rank 1.
    if (uint64_t(prompt.size()) + uint64_t(opts.new_tokens) + 1u > I.cfg.max_model_len) {
        return Status::Err(ErrorCode::InvalidArgument, "deepseek_v41 debug: bad prompt length");
    }
    for (int32_t t : prompt) {
        if (t < 0 || static_cast<uint32_t>(t) >= I.V) {
            return Status::Err(ErrorCode::InvalidArgument, "deepseek_v41 debug: token id out of range");
        }
    }
    std::lock_guard<std::mutex> ex(I.exec_mu);
    if (I.tp_leader()) {
        std::vector<uint8_t> payload(sizeof(Dsv41DebugOptions) + prompt.size() * 4u);
        std::memcpy(payload.data(), &opts, sizeof(Dsv41DebugOptions));
        std::memcpy(payload.data() + sizeof(Dsv41DebugOptions), prompt.data(), prompt.size() * 4u);
        I.forced_slot = I.peek_free_slot();  // both ranks take this slot index
        TpCmd c = Impl::make_cmd(TpKind::Debug, 0, I.forced_slot);
        I.stamp_spec_knobs(&c);
        const Status ss = I.tp_send(c, payload);
        if (!ss.ok()) {
            I.forced_slot = UINT32_MAX;
            return ss;
        }
    }
    const Status s = I.debug_body(prompt, opts, out);
    I.forced_slot = UINT32_MAX;
    return s;
}

Status DeepSeekV41Engine::debug_dspark_probe(const std::vector<int32_t>& prompt, uint32_t prior_rows,
                                             std::vector<int32_t>* drafts, std::vector<float>* confs) {
    return debug_dspark_probe(prompt, Dsv41DebugOptions{}, prior_rows, drafts, confs);
}

Status DeepSeekV41Engine::debug_dspark_probe(const std::vector<int32_t>& prompt, const Dsv41DebugOptions& opts,
                                             uint32_t prior_rows, std::vector<int32_t>* drafts,
                                             std::vector<float>* confs) {
    if (drafts == nullptr || confs == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "deepseek_v41 probe: null out");
    }
    drafts->clear();
    confs->clear();
    Impl& I = *impl_;
    if (I.tp) return Status::Err(ErrorCode::Unsupported, "deepseek_v41 probe: TP = 1 only");
    std::lock_guard<std::mutex> ex(I.exec_mu);
    return I.dspark_probe_body(prompt, opts, prior_rows, drafts, confs);
}

const Dsv41Config& DeepSeekV41Engine::config() const noexcept { return impl_->mc; }

Dsv41EngineReport DeepSeekV41Engine::report() const noexcept {
    const Impl& I = *impl_;
    Dsv41EngineReport r;
    r.slots = static_cast<uint32_t>(I.slots.size());
    r.slot_state_bytes = I.slot_bytes;
    r.scratch_bytes = I.scratch_bytes;
    r.pass_rows = I.chunk_rows;
    r.dspark_on = I.dspark_on;
    r.suffix_on = I.suffix_on;
    r.engram_on = I.engram_on;
    r.cuda_graphs_on = I.graphs_on;
    r.graph_captures = I.graph_captures.load(std::memory_order_relaxed);
    r.graph_launches = I.graph_launches.load(std::memory_order_relaxed);
    r.draft_graphs_on = I.draft_graphs_on;
    r.batch_decode_on = I.batch_on;
    r.profile_on = I.profile_on;
    r.batched_steps = I.batched_steps.load(std::memory_order_relaxed);
    r.batch_graphs_on = I.batch_graphs_on;
    r.batched_graph_steps = I.batched_graph_steps.load(std::memory_order_relaxed);
    r.tc_router_on = I.tc_router;
    r.mhc_l2_on = I.mhc_l2;
    r.batched_rows = I.batched_rows.load(std::memory_order_relaxed);
    r.kv_regrows = I.kv_regrows.load(std::memory_order_relaxed);
    uint32_t cap = 0;
    for (const auto& s : I.slots) cap = std::max(cap, s->capacity());
    r.kv_cap_max = cap;
    return r;
}

} // namespace stator::deepseek_v41
