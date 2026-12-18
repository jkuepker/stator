// src/models/muse_glimmer/mg_graph.cpp — MuseGlimmerEngine: forward graph (contract §3), exact R = 1..16 passes
// (decode / verify / strict prefill) captured as CUDA graphs, chunked mg_mma prefill, TP = 2 lockstep, vocab-sharded
// head (greedy argmax merge / gathered softcapped logits for T > 0 and prompt_logprobs) and the scheduler.
// See mg_graph.hpp for the design summary.
//
// KERNEL-LANE COUPLING: every device op is a launcher of kernels/mg_kernels.hpp (argument order verified against that
// header), the shared `st_dispatch_sample_*` sampler (stator/kernels.hpp), a CollectiveBackend collective, or a
// CudaStream copy. Protocol (mg-kernels):
//   * one fixed-address device block { MgStepMetaDev | ids[16] } refreshed by ONE async H2D before every exact pass;
//   * SWA layers: qk_norm_rope -> swa_attn (ring history + step K/V) -> swa_kv_write (commits n_commit rows);
//   * Full layers: qk_norm_rope -> paged_kv_write -> full_attn;
//   * scalar_scale (weight_scale_2) is passed in MgNvfp4Weight and applied once by the GEMV / GEMM epilogue;
//   * FP4 KV is not supported (BF16 pool only).

#include "mg_graph.hpp"

#include "kernels/mg_kernels.hpp"
#include "mg_config.hpp"
#include "mg_constants.hpp"
#include "mg_kv_state.hpp"
#include "mg_weights.hpp"

#include "format/hash.hpp"

#include "stator/collective.hpp"
#include "stator/cuda_ctx.hpp"
#include "stator/kernels.hpp"

#include <algorithm>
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
#include <random>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace stator::muse_glimmer {

namespace {

#define MGE_TRY(expr)                     \
    do {                                  \
        Status _st = (expr);              \
        if (!_st.ok()) return _st;        \
    } while (0)

namespace kn = ::stator::muse_glimmer::kernels;
using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }

bool env_flag(const char* name) noexcept {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && !(v[0] == '0' && v[1] == '\0');
}

inline constexpr uint32_t kRows           = kn::kMgMaxRows;  // exact pass rows (R = 1..16)
inline constexpr uint32_t kMaxChunk       = 4096;            // prefill rows per chunk (upper bound)
inline constexpr uint64_t kGemmScratchCap = 256ull << 20;    // prefill GEMM BF16 dequant tile scratch
inline constexpr uint64_t kLtWorkspace    = 32ull << 20;     // cuBLASLt workspace

static_assert(kRows == kMaxVerifyRows, "mg_constants kMaxVerifyRows == kernels kMgMaxRows");
static_assert(kn::kMgHeadDim == head_dim && kn::kMgSwaRingCap == kSwaRingCap, "geometry agrees with mg-kernels");

// Device step block: ONE async H2D per exact pass.
struct StepIn {
    kn::MgStepMetaDev meta;
    int32_t           ids[kRows];
};
static_assert(std::is_trivially_copyable_v<StepIn> && sizeof(StepIn) == 144u + 4u * kRows, "StepIn is a POD");
static_assert(offsetof(StepIn, ids) == sizeof(kn::MgStepMetaDev), "ids follow the step metadata");

enum class Head : uint8_t { None = 0, Greedy = 1, Logits = 2 };

// (value desc, id asc) with NaN losing to everything (merge of per-rank argmax records).
inline bool better_cand(float va, int32_t ia, float vb, int32_t ib) noexcept {
    const bool na = std::isnan(va), nb = std::isnan(vb);
    if (na != nb) return nb;
    if (na) return ia < ib;
    return kn::mg_argmax_better(va, ia, vb, ib);
}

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
    if (k > 0u) std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), better);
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

// ---- TP = 2 lockstep channel (rank 0 -> rank 1) ------------------------------------------------------------------------
enum class TpKind : uint32_t {
    Heartbeat = 0,
    Admit     = 1,  // payload = serialized request
    Prefill   = 2,  // one prefill chunk of seq_id; arg0 = prefill cursor cross-check
    Decode    = 3,  // one decode step of seq_id; arg0 = seq_len cross-check; flags bit0 = cancel
    Release   = 4,  // rank 0 dropped seq_id
    Debug     = 5,  // payload = MgDebugOptions + prompt ids
    Logprobs  = 6,  // payload = prompt ids
    Shutdown  = 7,
};
inline constexpr uint32_t kTpMagic      = 0x4D474C31u;  // "MGL1"
inline constexpr uint32_t kTpFlagCancel = 1u;
constexpr auto kTpHeartbeat = std::chrono::milliseconds(500);

struct TpCmd {
    uint32_t magic;
    uint32_t kind;
    uint64_t seq;
    uint32_t seq_id;
    uint32_t arg0;
    uint32_t arg1;
    uint32_t flags;
    uint64_t payload_bytes;
    uint64_t checksum;
};
static_assert(std::is_trivially_copyable_v<TpCmd> && sizeof(TpCmd) == 48, "TpCmd is a padding-free 48 B POD");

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
    if (in.size() < sizeof(h)) return Status::Err(ErrorCode::FormatError, "muse_glimmer tp: short request payload");
    std::memcpy(&h, in.data(), sizeof(h));
    const uint64_t need = sizeof(h) + (uint64_t(h.n_prompt) + h.n_stop + 2u * uint64_t(h.n_bias)) * 4u;
    if (h.magic != kTpMagic || need != in.size()) {
        return Status::Err(ErrorCode::FormatError, "muse_glimmer tp: malformed request payload");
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

template <class T>
T* host(const CudaBuffer& b) noexcept {
    return static_cast<T*>(b.host_ptr);
}

template <class T>
T* dptr(const CudaBuffer& b, uint64_t byte_off = 0) noexcept {
    return reinterpret_cast<T*>(static_cast<uintptr_t>(b.dev_addr + byte_off));
}

kn::MgNvfp4Weight w4(const MgNvfp4View& v) noexcept {
    kn::MgNvfp4Weight w{};
    w.w = v.data.dev_ptr<const uint8_t>();
    w.s_block = v.scales.dev_ptr<const uint8_t>();
    w.scalar_scale = v.scale2;
    w.n = v.n;
    w.k = v.k;
    return w;
}

} // namespace

// =====================================================================================================================
// Impl
// =====================================================================================================================
struct MuseGlimmerEngine::Impl {
    // ---- immutable after create ----------------------------------------------------------------------------------
    EngineConfig cfg;
    BundleInfo   info;
    MgConfig     mc;
    Hash256      build_fp{};
    std::unique_ptr<CudaDevice>        dev;
    std::unique_ptr<CudaStream>        stream;
    std::unique_ptr<CollectiveBackend> comm;  // destroyed before stream / dev
    std::unique_ptr<MgWeights>         w;
    std::unique_ptr<MgSwaRingPool>     rings;
    std::vector<std::unique_ptr<MgSlotState>> slots;
    std::vector<uint8_t>               slot_busy;

    bool     tp = false;
    uint32_t W = 1, rank = 0;
    uint32_t D = 0, V = 0, Vl = 0, L = 0, Hql = 0, Hkvl = 0, QDl = 0, KDl = 0, Il = 0;
    int32_t  vlo = 0;
    uint32_t cap = 0, win = 0, pt = 0, max_blocks = 0;
    uint32_t chunk_rows = 0, Rmax = 0;
    float    sm_scale = 0.0f;
    DType    odt = DType::BF16;  // o_proj / down_proj output dtype (F32 at TP = 2: AllReduce in FP32)
    uint64_t scratch_bytes = 0, slot_bytes = 0, paged_bytes = 0, gemm_scratch_bytes = 0;
    bool     graphs_on = false, taps_on = false, rope_any = false;
    uint64_t graph_captures = 0, graph_launches = 0;

    // ---- device buffers -------------------------------------------------------------------------------------------
    struct Scratch {
        CudaBuffer h, x, q, k, v, g, attn, o, mg, mu, partial, gemm, lt;
        CudaBuffer logits, am_send, am_recv, lgath, lfull;
        CudaBuffer step, pids, inv_freq, taps;
    } sc;
    struct Pinned {
        CudaBuffer step, pids, am, logits, sample_out;
    } md;
    CudaBuffer kv_pool;   // [num_full][K | V][pages_total, pt, Hkv_l, 128] BF16
    CudaBuffer blk_tab;   // I32 [slots, max_blocks]
    uint64_t   kv_plane_bytes = 0;

    // ---- scheduler ------------------------------------------------------------------------------------------------
    struct Active {
        GenerationRequest    req;
        TokenCallback        cb;
        uint32_t             seq_id = 0;
        uint32_t             slot = UINT32_MAX;
        std::vector<int32_t> toks;  // prompt + generated
        uint32_t             prompt_len = 0;
        uint32_t             gen = 0;
        uint64_t             seed = 0;
        RequestMetrics       m;
        Clock::time_point    t0, t_dec;
        bool                 decoding = false;
        uint32_t             prefill_done = 0;
        uint32_t             prefill_end = 0;  // prompt_len - 1: the last prompt token is the first decode row
        uint32_t             chunk = 0;
        bool                 exact_prefill = false;
        bool                 done = false;
        bool                 cancel_latched = false;
        bool                 events = true;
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
    std::vector<Active>     active;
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
    cudaStream_t cs() const noexcept { return static_cast<cudaStream_t>(stream->raw_stream()); }

    // =================================================================================================================
    // Allocation
    // =================================================================================================================
    bool dry = false;

    Status alloc(uint64_t bytes, CudaBuffer* out) {
        const uint64_t b = (std::max<uint64_t>(bytes, 256u) + 255u) / 256u * 256u;
        if (dry) {
            scratch_bytes += b;
            return Status::Ok();
        }
        MGE_TRY(dev->alloc_device(b, 256u, out));
        scratch_bytes += out->size;
        return Status::Ok();
    }
    Status alloc_pinned(uint64_t bytes, CudaBuffer* out) {
        const uint64_t b = std::max<uint64_t>(bytes, 64u);
        if (dry) {
            scratch_bytes += (b + 4095u) / 4096u * 4096u;
            return Status::Ok();
        }
        MGE_TRY(dev->alloc_pinned_mapped(b, out));
        std::memset(out->host_ptr, 0, static_cast<size_t>(out->size));
        scratch_bytes += out->size;
        return Status::Ok();
    }

    Status build_scratch() {
        const uint64_t R = Rmax;
        MGE_TRY(alloc(R * D * 2u, &sc.h));
        MGE_TRY(alloc(R * D * 2u, &sc.x));
        MGE_TRY(alloc(R * QDl * 2u, &sc.q));
        MGE_TRY(alloc(R * KDl * 2u, &sc.k));
        MGE_TRY(alloc(R * KDl * 2u, &sc.v));
        MGE_TRY(alloc(R * QDl * 2u, &sc.g));
        MGE_TRY(alloc(R * QDl * 2u, &sc.attn));
        MGE_TRY(alloc(R * D * 4u, &sc.o));  // BF16 at TP = 1, F32 at TP = 2
        MGE_TRY(alloc(R * Il * 2u, &sc.mg));
        MGE_TRY(alloc(R * Il * 2u, &sc.mu));
        MGE_TRY(alloc(kn::mg_attn_partial_bytes(kRows, Hql, head_dim), &sc.partial));
        if (R > kRows) {
            MGE_TRY(alloc(gemm_scratch_bytes, &sc.gemm));
            MGE_TRY(alloc(kLtWorkspace, &sc.lt));
        }
        MGE_TRY(alloc(uint64_t(kRows) * Vl * 4u, &sc.logits));
        MGE_TRY(alloc(uint64_t(kRows) * 8u, &sc.am_send));
        MGE_TRY(alloc(uint64_t(W) * kRows * 8u, &sc.am_recv));
        if (tp) {
            MGE_TRY(alloc(uint64_t(W) * kRows * Vl * 4u, &sc.lgath));
            MGE_TRY(alloc(uint64_t(kRows) * V * 4u, &sc.lfull));
        }
        MGE_TRY(alloc(sizeof(StepIn), &sc.step));
        MGE_TRY(alloc(R * 4u, &sc.pids));
        MGE_TRY(alloc(uint64_t(head_dim / 2u) * 4u, &sc.inv_freq));
        if (taps_on) MGE_TRY(alloc(uint64_t(mc.tap_layer_ids.size()) * R * D * 2u, &sc.taps));
        MGE_TRY(alloc_pinned(sizeof(StepIn), &md.step));
        MGE_TRY(alloc_pinned(R * 4u, &md.pids));
        MGE_TRY(alloc_pinned(uint64_t(W) * kRows * 8u, &md.am));
        MGE_TRY(alloc_pinned(uint64_t(kRows) * V * 4u, &md.logits));
        MGE_TRY(alloc_pinned(uint64_t(kRows) * 4u, &md.sample_out));
        return Status::Ok();
    }

    Status init_scratch() {
        dry = true;
        scratch_bytes = 0;
        const Status d = build_scratch();
        dry = false;
        MGE_TRY(d);
        const uint64_t planned = scratch_bytes;
        scratch_bytes = 0;
        MGE_TRY(OomGuard::check_budget(planned, OomGuard::recommended_os_reserve_bytes(),
                                       "muse_glimmer engine scratch + pinned metadata"));
        MGE_TRY(build_scratch());
        // RoPE inverse frequencies (host FP64, rounded once; contract via mg_rope_inv_freq_host).
        float inv[head_dim / 2u] = {};
        float theta = 0.0f;
        for (uint32_t l = 0; l < L; ++l) {
            if (mc.uses_rope(l)) theta = mc.layer_rope_theta[l];
        }
        if (theta > 0.0f) kn::mg_rope_inv_freq_host(theta, head_dim, inv);
        MGE_TRY(stream->copy_h2d_async(sc.inv_freq.view(0, sizeof(inv)), inv, sizeof(inv)));
        return stream->synchronize();
    }

    // Paged full-attention pool: every slot owns max_blocks consecutive pages (static block table).
    Status init_kv(uint32_t nslots) {
        const uint64_t row = uint64_t(Hkvl) * head_dim * 2u;
        const uint64_t pages = uint64_t(nslots) * max_blocks;
        kv_plane_bytes = pages * pt * row;
        paged_bytes = uint64_t(mc.num_full_layers) * 2u * kv_plane_bytes;
        if (paged_bytes > 0u) {
            MGE_TRY(dev->alloc_device(paged_bytes, 4096u, &kv_pool));
            MGE_TRY(stream->memset_async(kv_pool.view(0, paged_bytes), 0, paged_bytes));
        }
        std::vector<int32_t> tab(static_cast<size_t>(pages));
        for (uint64_t i = 0; i < pages; ++i) tab[i] = static_cast<int32_t>(i);
        MGE_TRY(dev->alloc_device(std::max<uint64_t>(pages * 4u, 256u), 256u, &blk_tab));
        MGE_TRY(stream->copy_h2d_async(blk_tab.view(0, pages * 4u), tab.data(), pages * 4u));
        return stream->synchronize();
    }

    kn::MgPagedKv paged(uint32_t full_idx, uint32_t slot) const noexcept {
        kn::MgPagedKv kv{};
        kv.k_pool = dptr<void>(kv_pool, (uint64_t(full_idx) * 2u + 0u) * kv_plane_bytes);
        kv.v_pool = dptr<void>(kv_pool, (uint64_t(full_idx) * 2u + 1u) * kv_plane_bytes);
        kv.k_scale = nullptr;
        kv.v_scale = nullptr;
        kv.block_table = dptr<const int32_t>(blk_tab, uint64_t(slot) * max_blocks * 4u);
        kv.page_tokens = pt;
        kv.num_pages = static_cast<uint32_t>(uint64_t(slots.size()) * max_blocks);
        kv.max_blocks = max_blocks;
        kv.kv_dtype = KVDtype::BF16;
        return kv;
    }

    // =================================================================================================================
    // Forward
    // =================================================================================================================
    // Linear [R, K] -> [R, N]: rows-exact GEMV (exact passes) or the mg_mma prefill GEMM (chunks).
    Status linear(const uint16_t* x, const MgNvfp4View& wv, void* out, DType out_dt, uint32_t R, bool exact) {
        if (exact) return kn::mg_nvfp4_gemv_exact(cs(), x, w4(wv), out, out_dt, R);
        return kn::mg_nvfp4_gemm_prefill(cs(), dev->cublaslt_handle(), x, w4(wv), out, out_dt, R,
                                         dptr<uint16_t>(sc.gemm), sc.gemm.size, dptr<void>(sc.lt), sc.lt.size);
    }

    Status allreduce_o(uint32_t R) {
        if (!tp) return Status::Ok();
        return comm->all_reduce_f32(sc.o.view(0, uint64_t(R) * D * 4u), size_t(R) * D, *stream);
    }

    // DFlash-2 tap export (Wave 2): post-layer residual h of the tap layers. No-op while spec is off.
    Status tap_hook(uint32_t l, uint32_t R) {
        if (!taps_on || !sc.taps.valid() || mc.tap_slot[l] < 0) return Status::Ok();
        const uint64_t b = uint64_t(R) * D * 2u;
        return stream->copy_d2d_async(sc.taps.view(uint64_t(mc.tap_slot[l]) * Rmax * D * 2u, b), sc.h.view(0, b), b);
    }

    // All layers of one pass. exact: R <= 16 rows, positions from the device step block (d_meta) — capture-safe.
    // !exact: prefill chunk of R rows at host position pos0 (mg_mma GEMM + flash prefill attention).
    Status enqueue_layers(uint32_t slot, uint32_t R, bool exact, int32_t pos0) {
        const cudaStream_t s = cs();
        const kn::MgStepMetaDev* dm = exact ? dptr<const kn::MgStepMetaDev>(sc.step) : nullptr;
        const int32_t* ids = exact ? dptr<const int32_t>(sc.step, offsetof(StepIn, ids)) : dptr<const int32_t>(sc.pids);
        const int32_t p0 = exact ? 0 : pos0;
        uint16_t* h = dptr<uint16_t>(sc.h);
        uint16_t* x = dptr<uint16_t>(sc.x);
        uint16_t* q = dptr<uint16_t>(sc.q);
        uint16_t* k = dptr<uint16_t>(sc.k);
        uint16_t* v = dptr<uint16_t>(sc.v);
        uint16_t* g = dptr<uint16_t>(sc.g);
        uint16_t* at = dptr<uint16_t>(sc.attn);
        uint16_t* mgp = dptr<uint16_t>(sc.mg);
        uint16_t* mup = dptr<uint16_t>(sc.mu);
        void* o = dptr<void>(sc.o);
        float* part = dptr<float>(sc.partial);
        const uint64_t pbytes = sc.partial.size;
        const float* inv = rope_any ? dptr<const float>(sc.inv_freq) : nullptr;
        const float eps = mc.rms_norm_eps, peps = mc.post_norm_eps;

        MGE_TRY(kn::mg_embed_nvfp4_exact(s, ids, w4(w->embed), h, R, 0, true, eps));
        MGE_TRY(kn::mg_centered_rmsnorm_exact(s, h, w->layers[0].input_norm.dev_ptr<const uint16_t>(), x, R, D, eps));
        for (uint32_t l = 0; l < L; ++l) {
            const MgLayerWeights& lw = w->layers[l];
            MGE_TRY(linear(x, lw.q, q, DType::BF16, R, exact));
            MGE_TRY(linear(x, lw.k, k, DType::BF16, R, exact));
            MGE_TRY(linear(x, lw.v, v, DType::BF16, R, exact));
            MGE_TRY(linear(x, lw.gate, g, DType::BF16, R, exact));
            const bool rope = mc.uses_rope(l);
            MGE_TRY(kn::mg_qk_norm_rope_exact(s, q, k, q, k, rope ? inv : nullptr, R, Hql, Hkvl, head_dim, dm, p0, rope,
                                              mc.qk_scale_factor, 1.0f, eps));
            if (mc.is_full(l)) {
                const kn::MgPagedKv kv = paged(static_cast<uint32_t>(mc.full_index[l]), slot);
                MGE_TRY(kn::mg_paged_kv_write_exact(s, k, v, kv, R, Hkvl, head_dim, dm, p0));
                if (exact) {
                    MGE_TRY(kn::mg_full_attn_exact(s, q, kv, at, part, pbytes, R, Hql, Hkvl, head_dim, dm, p0, sm_scale));
                } else {
                    MGE_TRY(kn::mg_prefill_full_attn(s, q, kv, at, R, p0, Hql, Hkvl, head_dim, sm_scale));
                }
            } else {
                const MgSlotState& st = *slots[slot];
                const uint32_t si = static_cast<uint32_t>(mc.swa_index[l]);
                uint16_t* kr = st.plane(si, 0).dev_ptr<uint16_t>();
                uint16_t* vr = st.plane(si, 1).dev_ptr<uint16_t>();
                if (exact) {
                    MGE_TRY(kn::mg_swa_attn_exact(s, q, k, v, kr, vr, at, part, pbytes, R, Hql, Hkvl, head_dim, cap, win,
                                                  dm, p0, sm_scale));
                } else {
                    MGE_TRY(kn::mg_prefill_swa_attn(s, q, k, v, kr, vr, at, R, p0, Hql, Hkvl, head_dim, cap, win, sm_scale));
                }
                // Commit AFTER attention (SWA ring protocol). Speculative verify (Wave 2) moves this after acceptance.
                MGE_TRY(kn::mg_swa_kv_write_exact(s, k, v, kr, vr, R, Hkvl, head_dim, cap, dm, p0));
            }
            MGE_TRY(kn::mg_attn_gate_exact(s, at, g, at, R, QDl));
            MGE_TRY(linear(at, lw.o, o, odt, R, exact));
            MGE_TRY(allreduce_o(R));
            MGE_TRY(kn::mg_centered_rmsnorm_res_add_exact(s, o, odt, lw.post_attn_norm.dev_ptr<const uint16_t>(), h, R, D,
                                                          peps, lw.pre_ff_norm.dev_ptr<const uint16_t>(), x, eps, true));
            MGE_TRY(linear(x, lw.mlp_gate, mgp, DType::BF16, R, exact));
            MGE_TRY(linear(x, lw.mlp_up, mup, DType::BF16, R, exact));
            MGE_TRY(kn::mg_swiglu_exact(s, mgp, mup, mgp, R, Il));
            MGE_TRY(linear(mgp, lw.mlp_down, o, odt, R, exact));
            MGE_TRY(allreduce_o(R));
            const bool last = l + 1u == L;
            const uint16_t* next_w = last ? w->final_norm.dev_ptr<const uint16_t>()
                                          : w->layers[l + 1u].input_norm.dev_ptr<const uint16_t>();
            // Fused next norm: next layer's centered input_layernorm, or the final standard norm (x * w).
            MGE_TRY(kn::mg_centered_rmsnorm_res_add_exact(s, o, odt, lw.post_ff_norm.dev_ptr<const uint16_t>(), h, R, D,
                                                          peps, next_w, x, eps, !last));
            MGE_TRY(tap_hook(l, R));
        }
        return Status::Ok();
    }

    // Greedy head over final-normed rows [r0, r0 + n) of sc.x (n <= 16): per-rank argmax records -> sc.am_send
    // ([n] F32 values | [n] I32 global ids); TP = 2 gathers them rank-major into sc.am_recv.
    Status enqueue_head_greedy(uint32_t r0, uint32_t n) {
        const cudaStream_t s = cs();
        const uint16_t* xr = dptr<const uint16_t>(sc.x, uint64_t(r0) * D * 2u);
        float* lg = dptr<float>(sc.logits);
        MGE_TRY(kn::mg_nvfp4_gemv_exact(s, xr, w4(w->lm_head), lg, DType::F32, n));
        float* vals = dptr<float>(sc.am_send);
        int32_t* ids = dptr<int32_t>(sc.am_send, uint64_t(n) * 4u);
        // T = 0 argmax on raw logits: 20 * tanh(x * m / 20) is strictly monotonic (contract §3.3).
        MGE_TRY(kn::mg_argmax_exact(s, lg, DType::F32, ids, vals, n, Vl, vlo));
        if (tp) {
            MGE_TRY(comm->all_gather_bf16(sc.am_send.view(0, uint64_t(n) * 8u), sc.am_recv.view(0, uint64_t(W) * n * 8u),
                                          size_t(n) * 4u, *stream));
        }
        return Status::Ok();
    }

    // Full softcapped logits [n, V] F32 of rows [r0, r0 + n) of sc.x (n <= 16) -> logits_full().
    BufferView logits_full(uint32_t n) const noexcept {
        return (tp ? sc.lfull : sc.logits).view(0, uint64_t(n) * V * 4u);
    }
    Status enqueue_head_logits(uint32_t r0, uint32_t n) {
        const cudaStream_t s = cs();
        const uint16_t* xr = dptr<const uint16_t>(sc.x, uint64_t(r0) * D * 2u);
        float* lg = dptr<float>(sc.logits);
        MGE_TRY(kn::mg_nvfp4_gemv_exact(s, xr, w4(w->lm_head), lg, DType::F32, n));
        if (tp) {
            const uint64_t shard = uint64_t(n) * Vl * 4u;
            MGE_TRY(comm->all_gather_bf16(sc.logits.view(0, shard), sc.lgath.view(0, uint64_t(W) * shard), size_t(n) * Vl * 2u,
                                          *stream));
            // Rank-major [W, n, Vl] -> row-major [n, V] (rank r owns token ids [r * Vl, (r + 1) * Vl)).
            const uint64_t rb = uint64_t(Vl) * 4u;
            for (uint32_t r = 0; r < W; ++r) {
                for (uint32_t i = 0; i < n; ++i) {
                    MGE_TRY(stream->copy_d2d_async(sc.lfull.view((uint64_t(i) * V + uint64_t(r) * Vl) * 4u, rb),
                                                   sc.lgath.view(uint64_t(r) * shard + uint64_t(i) * rb, rb), rb));
                }
            }
        }
        float* full = logits_full(n).dev_ptr<float>();
        if (mc.final_logit_softcap > 0.0f) {
            return kn::mg_logit_softcap_exact(s, full, DType::F32, full, n, V, mc.output_multiplier,
                                              mc.final_logit_softcap);
        }
        if (mc.output_multiplier != 1.0f) {
            return Status::Err(ErrorCode::Unsupported,
                               "muse_glimmer: non-unit output_multiplier requires final_logit_softcap > 0");
        }
        return Status::Ok();
    }

    Status enqueue_exact(uint32_t slot, uint32_t R, Head head) {
        MGE_TRY(enqueue_layers(slot, R, true, 0));
        if (head == Head::Greedy) return enqueue_head_greedy(0, R);
        if (head == Head::Logits) return enqueue_head_logits(0, R);
        return Status::Ok();
    }

    // One exact pass of R (1..16) rows at positions pos0 .. pos0 + R - 1 (all committed). Single H2D of the step block,
    // then eager enqueue or a CUDA graph keyed by (slot, R, head).
    Status run_exact(uint32_t slot, const int32_t* ids, uint32_t R, uint32_t pos0, Head head) {
        if (R == 0u || R > kRows) return Status::Err(ErrorCode::InvalidArgument, "muse_glimmer: exact pass rows must be 1..16");
        MGE_TRY(stream->synchronize());  // the pinned step block is rewritten below
        StepIn* si = host<StepIn>(md.step);
        std::memset(si, 0, sizeof(StepIn));
        si->meta.hist_len = static_cast<int32_t>(pos0);
        si->meta.n_commit = static_cast<int32_t>(R);
        for (uint32_t r = 0; r < kRows; ++r) {
            si->meta.pos[r] = r < R ? static_cast<int32_t>(pos0 + r) : -1;
            si->meta.kv_len[r] = r < R ? static_cast<int32_t>(pos0 + r + 1u) : 0;
            si->ids[r] = r < R ? ids[r] : 0;
        }
        MGE_TRY(stream->copy_h2d_async(sc.step.view(0, sizeof(StepIn)), si, sizeof(StepIn)));
        if (!graphs_on) return enqueue_exact(slot, R, head);
        GraphKey key{};
        key.step_kind = R == 1u ? uint8_t{0} : uint8_t{1};
        key.rows = static_cast<uint16_t>(R);
        key.batch_bucket = static_cast<uint16_t>(slot + 1u);
        key.spec_mode = static_cast<uint8_t>(SpecMode::Off);
        key.flags = static_cast<uint8_t>(head);
        if (stream->has_graph(key)) {
            ++graph_launches;
            return stream->launch_graph(key);
        }
        ++graph_captures;
        return stream->capture_and_launch(key, [this, slot, R, head]() { return enqueue_exact(slot, R, head); });
    }

    // Prefill chunk of n rows at pos0 (mg_mma path, eager).
    Status run_prefill(uint32_t slot, const int32_t* ids, uint32_t n, uint32_t pos0) {
        MGE_TRY(stream->synchronize());
        std::memcpy(md.pids.host_ptr, ids, size_t(n) * 4u);
        MGE_TRY(stream->copy_h2d_async(sc.pids.view(0, uint64_t(n) * 4u), md.pids.host_ptr, uint64_t(n) * 4u));
        return enqueue_layers(slot, n, false, static_cast<int32_t>(pos0));
    }

    // Commit n prompt rows at pos0 == the slot's seq_len (exact sub-passes of <= 16 rows or one prefill chunk).
    Status run_rows(uint32_t slot, const int32_t* ids, uint32_t n, uint32_t pos0, bool exact) {
        if (exact || n <= kRows) {
            for (uint32_t o = 0; o < n; o += kRows) {
                const uint32_t m = std::min(kRows, n - o);
                MGE_TRY(run_exact(slot, ids + o, m, pos0 + o, Head::None));
            }
            return Status::Ok();
        }
        return run_prefill(slot, ids, n, pos0);
    }

    // Read back the greedy tokens of the last head (n rows) and merge the per-rank records.
    Status read_greedy(uint32_t n, int32_t* out) {
        const uint64_t bytes = uint64_t(W) * n * 8u;
        MGE_TRY(stream->copy_d2h_async(md.am.host_ptr, (tp ? sc.am_recv : sc.am_send).view(0, bytes), bytes));
        MGE_TRY(stream->synchronize());
        const uint8_t* base = host<const uint8_t>(md.am);
        for (uint32_t i = 0; i < n; ++i) {
            float bv = std::numeric_limits<float>::quiet_NaN();
            int32_t bi = -1;
            for (uint32_t r = 0; r < W; ++r) {
                const uint8_t* blk = base + uint64_t(r) * n * 8u;
                float v = 0.0f;
                int32_t id = 0;
                std::memcpy(&v, blk + uint64_t(i) * 4u, 4u);
                std::memcpy(&id, blk + uint64_t(n) * 4u + uint64_t(i) * 4u, 4u);
                if (bi < 0 || better_cand(v, id, bv, bi)) {
                    bv = v;
                    bi = id;
                }
            }
            out[i] = bi;
        }
        return Status::Ok();
    }

    Status read_logits(uint32_t n, float* dst) {
        const uint64_t bytes = uint64_t(n) * V * 4u;
        MGE_TRY(stream->copy_d2h_async(md.logits.host_ptr, logits_full(n), bytes));
        MGE_TRY(stream->synchronize());
        std::memcpy(dst, md.logits.host_ptr, static_cast<size_t>(bytes));
        return Status::Ok();
    }

    // =================================================================================================================
    // Scheduler helpers
    // =================================================================================================================
    static bool cancel_flag_set(const Active& a) noexcept {
        return a.req.cancel_flag != nullptr && a.req.cancel_flag->load(std::memory_order_relaxed);
    }

    bool is_stop(const Active& a, int32_t tok) const {
        const SamplingParams& sp = a.req.sampling;
        if (a.gen < sp.min_tokens) return false;
        if (!sp.ignore_eos && mc.is_stop(tok)) return true;
        return std::find(sp.stop_token_ids.begin(), sp.stop_token_ids.end(), tok) != sp.stop_token_ids.end();
    }

    uint32_t remaining(const Active& a) const {
        const uint32_t by_tokens = a.req.sampling.max_tokens > a.gen ? a.req.sampling.max_tokens - a.gen : 0u;
        const uint32_t seq = a.slot < slots.size() ? slots[a.slot]->cursor.seq_len : 0u;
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

    Status acquire_slot(uint32_t* out) {
        for (uint32_t i = 0; i < slot_busy.size(); ++i) {
            if (slot_busy[i] == 0u) {
                slot_busy[i] = 1u;
                slots[i]->reset();
                *out = i;
                return Status::Ok();
            }
        }
        return Status::Err(ErrorCode::Busy, "muse_glimmer: no free sequence slot");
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

    // Emit one token; true when the request finished.
    bool emit(Active& a, int32_t tok) {
        a.toks.push_back(tok);
        a.gen += 1u;
        {
            std::lock_guard<std::mutex> lk(state_mu);
            metrics.generation_tokens_total += 1u;
        }
        set_status(a.slot, true, a.prompt_len, a.gen);
        FinishReason fr = FinishReason::None;
        if (is_stop(a, tok)) {
            fr = FinishReason::Stop;
        } else if (a.cancel_latched) {
            fr = FinishReason::Cancelled;
        } else if (remaining(a) == 0u) {
            fr = FinishReason::Length;
        }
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
            finish(a, FinishReason::Error, {},
                   a.prompt_len == 0u ? "muse_glimmer: empty prompt" : "muse_glimmer: prompt exceeds max_model_len");
            return false;
        }
        uint32_t slot = 0;
        const Status st = acquire_slot(&slot);
        if (!st.ok()) {
            finish(a, FinishReason::Error, {}, st.message);
            return false;
        }
        a.slot = slot;
        a.toks = a.req.prompt_tokens;
        a.toks.reserve(size_t(a.prompt_len) + std::min<uint32_t>(a.req.sampling.max_tokens, cfg.max_model_len) + 1u);
        a.prefill_end = a.prompt_len - 1u;
        a.prefill_done = 0;
        if (a.chunk == 0u) a.chunk = chunk_rows;
        a.exact_prefill = a.exact_prefill || cfg.strict_rows_exact;
        a.decoding = false;
        set_status(slot, true, a.prompt_len, 0);
        active.push_back(std::move(a));
        return true;
    }

    // One prefill chunk (rows [prefill_done, min(prefill_done + chunk, prompt_len - 1))). Sets decoding when done.
    Status prefill_step(Active& a) {
        MgSlotState& st = *slots[a.slot];
        if (a.prefill_done < a.prefill_end) {
            const uint32_t n = std::min(a.chunk, a.prefill_end - a.prefill_done);
            if (st.cursor.seq_len != a.prefill_done) return Status::Err(ErrorCode::InvalidArgument, "muse_glimmer: prefill cursor");
            MGE_TRY(run_rows(a.slot, a.toks.data() + a.prefill_done, n, a.prefill_done, a.exact_prefill));
            st.cursor.advance(n);
            a.prefill_done += n;
            if (a.prefill_done < a.prefill_end) return Status::Ok();
        }
        a.decoding = true;
        a.m.prompt_ms = ms_since(a.t0);
        a.t_dec = Clock::now();
        return Status::Ok();
    }

    bool needs_full_logits(const Active& a) const {
        return a.req.sampling.temperature > 0.0f || !a.req.sampling.logit_bias.empty();
    }

    // T > 0 (Mode B, exact Philox) and / or logit_bias over the softcapped full logits of the last 1-row head.
    Status sample_full(Active& a, uint32_t P, int32_t* out) {
        CudaStream& s = *stream;
        const BufferView lf = logits_full(1);
        if (!a.req.sampling.logit_bias.empty()) {
            MGE_TRY(s.copy_d2h_async(md.logits.host_ptr, lf, uint64_t(V) * 4u));
            MGE_TRY(s.synchronize());
            float* hl = host<float>(md.logits);
            for (const auto& [id, b] : a.req.sampling.logit_bias) {
                if (id >= 0 && static_cast<uint32_t>(id) < V) hl[uint32_t(id)] += b;
            }
            MGE_TRY(s.copy_h2d_async(lf, md.logits.host_ptr, uint64_t(V) * 4u));
        }
        MGE_TRY(s.synchronize());
        int32_t* so = host<int32_t>(md.sample_out);
        so[0] = -1;
        SamplerDispatchParams p{};
        p.logits_f32 = lf;
        p.out_tokens_i32 = md.sample_out.view(0, 4u);
        p.rows = 1;
        p.vocab_real = V;
        p.vocab_stride = V;
        p.temperature = a.req.sampling.temperature;
        p.top_p = a.req.sampling.top_p;
        p.top_k = a.req.sampling.top_k;
        p.min_p = a.req.sampling.min_p;
        p.logit_softcap = 0.0f;  // Muse-Glimmer's softcap (with output_multiplier) is already applied
        p.philox_seed = a.seed;
        p.philox_offset = P;
        MGE_TRY(a.req.sampling.temperature > 0.0f ? st_dispatch_sample_mode_b(s, p) : st_dispatch_sample_greedy(s, p));
        MGE_TRY(s.synchronize());
        if (so[0] < 0 || static_cast<uint32_t>(so[0]) >= V) {
            return Status::Err(ErrorCode::CudaError, "muse_glimmer: sampler produced no token");
        }
        *out = so[0];
        return Status::Ok();
    }

    // One decode step: anchor a.toks.back() at P = seq_len. Emits one token. `logits_out` (debug) receives [V].
    Status decode_step(Active& a, std::vector<float>* logits_out = nullptr) {
        if (remaining(a) == 0u) {
            finish(a, FinishReason::Length, {});
            return Status::Ok();
        }
        MgSlotState& st = *slots[a.slot];
        const uint32_t P = st.cursor.seq_len;
        const int32_t anchor = a.toks.back();
        const bool full = needs_full_logits(a) || logits_out != nullptr;
        MGE_TRY(run_exact(a.slot, &anchor, 1u, P, full ? Head::Logits : Head::Greedy));
        st.cursor.advance(1u);
        int32_t tok = -1;
        if (logits_out != nullptr) {
            logits_out->assign(V, 0.0f);
            MGE_TRY(read_logits(1u, logits_out->data()));
        }
        if (needs_full_logits(a)) {
            MGE_TRY(sample_full(a, P, &tok));
        } else if (full) {
            // Debug logits head: greedy over the softcapped logits (same argmax up to softcap saturation ties).
            const float* l = logits_out->data();
            tok = 0;
            for (uint32_t i = 1; i < V; ++i) {
                if (better_cand(l[i], int32_t(i), l[uint32_t(tok)], tok)) tok = int32_t(i);
            }
        } else {
            MGE_TRY(read_greedy(1u, &tok));
        }
        (void)emit(a, tok);
        return Status::Ok();
    }

    // =================================================================================================================
    // prompt_logprobs / debug bodies (run on both TP ranks with identical control flow)
    // =================================================================================================================
    Status logprobs_body(const std::vector<int32_t>& ids, uint32_t top_k, PromptLogprobsResult* out) {
        const uint32_t P = static_cast<uint32_t>(ids.size());
        if (P == 0u) return Status::Err(ErrorCode::InvalidArgument, "muse_glimmer: empty prompt");
        uint32_t slot = 0;
        MGE_TRY(acquire_slot(&slot));
        if (out != nullptr) {
            out->prompt_token_ids = ids;
            out->rows.assign(P, {});
        }
        std::vector<float> lg;
        if (out != nullptr) lg.resize(size_t(kRows) * V);
        const bool exact = cfg.strict_rows_exact;
        const uint32_t step = exact ? kRows : chunk_rows;
        Status s = Status::Ok();
        for (uint32_t p0 = 0; p0 < P && s.ok(); p0 += step) {
            const uint32_t n = std::min(step, P - p0);
            s = run_rows(slot, ids.data() + p0, n, p0, exact || n <= kRows);
            if (s.ok()) slots[slot]->cursor.advance(n);
            // sc.x now holds the final-normed rows of this step: one exact pass (n <= 16) or one prefill chunk.
            for (uint32_t h0 = 0; h0 < n && s.ok(); h0 += kRows) {
                const uint32_t hn = std::min(kRows, n - h0);
                s = enqueue_head_logits(h0, hn);
                if (s.ok() && out != nullptr) s = read_logits(hn, lg.data());
                if (s.ok() && out == nullptr) s = stream->synchronize();
                if (s.ok() && out != nullptr) {
                    for (uint32_t r = 0; r < hn; ++r) {
                        const uint32_t j = p0 + h0 + r + 1u;
                        if (j < P) out->rows[j] = logprob_row(lg.data() + uint64_t(r) * V, V, top_k, ids[j]);
                    }
                }
            }
        }
        (void)stream->synchronize();
        release_slot(slot);
        return s;
    }

    Status debug_body(const std::vector<int32_t>& prompt, const MgDebugOptions& o, MgDebugResult* out) {
        *out = MgDebugResult{};
        const uint32_t P = static_cast<uint32_t>(prompt.size());
        if (P == 0u || uint64_t(P) + o.new_tokens + 1u > cfg.max_model_len) {
            return Status::Err(ErrorCode::InvalidArgument, "muse_glimmer debug: bad prompt length");
        }
        for (int32_t t : prompt) {
            if (t < 0 || static_cast<uint32_t>(t) >= V) {
                return Status::Err(ErrorCode::InvalidArgument, "muse_glimmer debug: token id out of range");
            }
        }
        if (o.verify_rows > kRows) return Status::Err(ErrorCode::InvalidArgument, "muse_glimmer debug: verify_rows > 16");
        Active a;
        a.req.prompt_tokens = prompt;
        a.req.sampling.temperature = 0.0f;
        a.req.sampling.max_tokens = std::max<uint32_t>(1u, o.new_tokens);
        a.req.sampling.ignore_eos = true;
        a.events = false;
        a.seq_id = 0x40000000u | (next_seq_id++ & 0x3FFFFFFFu);
        a.chunk = o.token_by_token != 0u ? 1u : (o.prefill_chunk > 0u ? std::min(o.prefill_chunk, chunk_rows) : chunk_rows);
        a.exact_prefill = o.token_by_token != 0u;
        if (!admit_begin(std::move(a))) return Status::Err(ErrorCode::Busy, "muse_glimmer debug: no free slot");
        Active& r = active.back();
        MgSlotState& st = *slots[r.slot];
        Status s = Status::Ok();
        if (o.verify_rows > 0u) {
            // Prompt[0, P - R) prefilled, then ONE exact pass over the last R rows (rows-exact G0 check).
            const uint32_t R = std::min(o.verify_rows, P);
            r.prefill_end = P - R;
            while (s.ok() && !r.done && !r.decoding) s = prefill_step(r);
            if (s.ok()) s = run_exact(r.slot, prompt.data() + (P - R), R, P - R, Head::Logits);
            if (s.ok()) {
                st.cursor.advance(R);
                out->verify_logits.resize(size_t(R) * V);
                s = read_logits(R, out->verify_logits.data());
            }
            if (s.ok()) {
                const float* l = out->verify_logits.data() + size_t(R - 1u) * V;
                int32_t tok = 0;
                for (uint32_t i = 1; i < V; ++i) {
                    if (better_cand(l[i], int32_t(i), l[uint32_t(tok)], tok)) tok = int32_t(i);
                }
                out->tokens.push_back(tok);
            }
        } else if (o.token_by_token != 0u && o.record_prompt_logits != 0u) {
            // Every prompt row as its own exact R = 1 pass with the logits head.
            out->prompt_logits.resize(size_t(P) * V);
            for (uint32_t p = 0; p < P && s.ok(); ++p) {
                s = run_exact(r.slot, prompt.data() + p, 1u, p, Head::Logits);
                if (s.ok()) {
                    st.cursor.advance(1u);
                    s = read_logits(1u, out->prompt_logits.data() + size_t(p) * V);
                }
            }
            r.prefill_done = r.prefill_end;
        } else {
            while (s.ok() && !r.done && !r.decoding) s = prefill_step(r);
            bool first = true;
            while (s.ok() && !r.done) {
                const size_t before = r.toks.size();
                std::vector<float> lgt;
                s = decode_step(r, (first && o.keep_logits != 0u) ? &lgt : nullptr);
                if (s.ok() && first && o.keep_logits != 0u) out->first_logits = std::move(lgt);
                for (size_t i = before; i < r.toks.size(); ++i) out->tokens.push_back(r.toks[i]);
                first = false;
            }
        }
        if (!r.done) finish(r, s.ok() ? FinishReason::Stop : FinishReason::Error, {});
        active.pop_back();
        return s;
    }

    // =================================================================================================================
    // TP = 2 lockstep
    // =================================================================================================================
    static TpCmd make_cmd(TpKind k, uint32_t seq_id = 0, uint32_t arg0 = 0, uint32_t flags = 0) {
        TpCmd c{};
        c.kind = static_cast<uint32_t>(k);
        c.seq_id = seq_id;
        c.arg0 = arg0;
        c.flags = flags;
        return c;
    }

    Status tp_send(TpCmd cmd, const std::vector<uint8_t>& payload = {}) {
        if (!tp_leader()) return Status::Ok();
        if (tp_dead.load(std::memory_order_acquire)) {
            return Status::Err(ErrorCode::IoError, "muse_glimmer tp: lockstep channel to rank 1 is down");
        }
        cmd.magic = kTpMagic;
        cmd.seq = ++tp_seq;
        cmd.payload_bytes = payload.size();
        cmd.checksum = tp_checksum(cmd);
        Status st = comm->broadcast_bytes(&cmd, sizeof(cmd));
        if (st.ok() && !payload.empty()) st = comm->broadcast_bytes(const_cast<uint8_t*>(payload.data()), payload.size());
        if (!st.ok()) {
            tp_dead.store(true, std::memory_order_release);
            std::fprintf(stderr, "[muse_glimmer tp] rank 0: lockstep broadcast failed: %s\n", st.message.c_str());
        }
        return st;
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
        return Status::Err(ErrorCode::InvalidArgument, "muse_glimmer tp: rank 1 out of lockstep: " + what);
    }

    Status tp_execute(const TpCmd& cmd) {
        std::vector<uint8_t> payload;
        if (cmd.payload_bytes > 0u) {
            if (cmd.payload_bytes > (1ull << 31)) return desync("oversized payload");
            payload.assign(static_cast<size_t>(cmd.payload_bytes), 0u);
            MGE_TRY(comm->broadcast_bytes(payload.data(), payload.size()));
        }
        switch (static_cast<TpKind>(cmd.kind)) {
            case TpKind::Admit: {
                Active a;
                uint64_t seed = 0;
                MGE_TRY(tp_unpack_request(payload, &a.req, &seed));
                a.seed = seed;
                a.seq_id = cmd.seq_id;
                a.events = false;
                (void)admit_begin(std::move(a));
                break;
            }
            case TpKind::Prefill: {
                Active* a = find_active(cmd.seq_id);
                if (a == nullptr || a->decoding) return desync("prefill of an unknown request");
                if (a->prefill_done != cmd.arg0) return desync("prefill cursor mismatch");
                const Status s = prefill_step(*a);
                if (!s.ok()) finish(*a, FinishReason::Error, {}, s.message);
                break;
            }
            case TpKind::Decode: {
                Active* a = find_active(cmd.seq_id);
                if (a == nullptr || !a->decoding) return desync("decode of an unknown request");
                if (slots[a->slot]->cursor.seq_len != cmd.arg0) return desync("decode position mismatch");
                a->cancel_latched = (cmd.flags & kTpFlagCancel) != 0u;
                if (a->cancel_latched) {
                    finish(*a, FinishReason::Cancelled, {});
                } else {
                    const Status s = decode_step(*a);
                    if (!s.ok()) finish(*a, FinishReason::Error, {}, s.message);
                }
                break;
            }
            case TpKind::Release: {
                Active* a = find_active(cmd.seq_id);
                if (a != nullptr) finish(*a, FinishReason::Cancelled, {});
                break;
            }
            case TpKind::Debug: {
                if (payload.size() < sizeof(MgDebugOptions) || ((payload.size() - sizeof(MgDebugOptions)) % 4u) != 0u) {
                    return desync("bad debug payload");
                }
                MgDebugOptions o{};
                std::memcpy(&o, payload.data(), sizeof(o));
                std::vector<int32_t> ids((payload.size() - sizeof(o)) / 4u);
                if (!ids.empty()) std::memcpy(ids.data(), payload.data() + sizeof(o), ids.size() * 4u);
                MgDebugResult r;
                const Status ds = debug_body(ids, o, &r);
                if (!ds.ok()) std::fprintf(stderr, "[muse_glimmer tp] rank %u: debug pass failed: %s\n", rank, ds.message.c_str());
                break;
            }
            case TpKind::Logprobs: {
                if ((payload.size() % 4u) != 0u) return desync("bad logprobs payload");
                std::vector<int32_t> ids(payload.size() / 4u);
                if (!ids.empty()) std::memcpy(ids.data(), payload.data(), payload.size());
                const Status ls = logprobs_body(ids, 0u, nullptr);
                if (!ls.ok()) {
                    std::fprintf(stderr, "[muse_glimmer tp] rank %u: prompt_logprobs failed: %s\n", rank, ls.message.c_str());
                }
                break;
            }
            default:
                return desync("unknown command kind " + std::to_string(cmd.kind));
        }
        active.erase(std::remove_if(active.begin(), active.end(), [](const Active& m) { return m.done; }), active.end());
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
        if (!clean) std::fprintf(stderr, "[muse_glimmer tp] rank %u follower stopped: %s\n", rank, why.c_str());
        tp_ready.store(false, std::memory_order_release);
    }

    // Geometry / build cross-check of both ranks (one tiny all-gather after a barrier).
    Status tp_check_peer() {
        constexpr uint32_t kN = 10;
        uint32_t fp32 = 0;
        std::memcpy(&fp32, build_fp.data(), sizeof(fp32));
        const uint32_t mine[kN] = {kTpMagic, V, D, L, mc.num_q_heads, Rmax, chunk_rows, cfg.max_model_len,
                                   static_cast<uint32_t>(slots.size()) | (graphs_on ? 0x10000u : 0u), fp32};
        uint32_t both[2 * kN] = {};
        static_assert(sizeof(mine) <= kRows * 8u, "fits the argmax record buffer");
        MGE_TRY(stream->copy_h2d_async(sc.am_send.view(0, sizeof(mine)), mine, sizeof(mine)));
        MGE_TRY(stream->synchronize());
        MGE_TRY(comm->barrier());
        MGE_TRY(comm->all_gather_bf16(sc.am_send.view(0, sizeof(mine)), sc.am_recv.view(0, sizeof(both)), sizeof(mine) / 2u,
                                      *stream));
        MGE_TRY(stream->copy_d2h_async(both, sc.am_recv.view(0, sizeof(both)), sizeof(both)));
        MGE_TRY(stream->synchronize());
        static const char* const kNames[kN] = {"magic", "vocab", "hidden", "layers", "heads", "scratch rows",
                                               "prefill chunk", "max_model_len", "slots / graphs", "build fingerprint"};
        for (uint32_t i = 0; i < kN; ++i) {
            if (both[i] == both[kN + i]) continue;
            if (i == kN - 1u) continue;  // the build fingerprint salts the rank
            return Status::Err(ErrorCode::InvalidArgument, std::string("muse_glimmer tp: ranks disagree on ") + kNames[i] +
                                                               " (" + std::to_string(both[i]) + " vs " +
                                                               std::to_string(both[kN + i]) + ")");
        }
        return Status::Ok();
    }

    // =================================================================================================================
    // Rank 0 worker
    // =================================================================================================================
    void lead_fail(Active& a, const std::string& msg) {
        if (tp_leader() && a.tp_announced && !tp_dead.load(std::memory_order_acquire)) {
            (void)tp_send(make_cmd(TpKind::Release, a.seq_id));
        }
        finish(a, FinishReason::Error, {}, msg);
    }

    void lead_prefill(Active& a) {
        if (tp_leader()) {
            if (!a.tp_announced) {
                if (!tp_send(make_cmd(TpKind::Admit, a.seq_id), tp_pack_request(a.req, a.seed)).ok()) {
                    finish(a, FinishReason::Error, {}, "muse_glimmer tp: lockstep channel down");
                    return;
                }
                a.tp_announced = true;
            }
            if (!tp_send(make_cmd(TpKind::Prefill, a.seq_id, a.prefill_done)).ok()) {
                finish(a, FinishReason::Error, {}, "muse_glimmer tp: lockstep channel down");
                return;
            }
        }
        const Status s = prefill_step(a);
        if (!s.ok()) lead_fail(a, s.message);
    }

    void lead_decode(Active& a) {
        a.cancel_latched = cancel_flag_set(a);
        if (tp_leader()) {
            const TpCmd c = make_cmd(TpKind::Decode, a.seq_id, slots[a.slot]->cursor.seq_len,
                                     a.cancel_latched ? kTpFlagCancel : 0u);
            if (!tp_send(c).ok()) {
                finish(a, FinishReason::Error, {}, "muse_glimmer tp: lockstep channel down");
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
                a.seed = a.req.sampling.has_seed ? a.req.sampling.seed
                                                 : (uint64_t(std::random_device{}()) << 32) ^ a.req.request_id;
                if (cancel_flag_set(a)) {
                    a.t0 = Clock::now();
                    {
                        std::lock_guard<std::mutex> lk(state_mu);
                        metrics.requests_running += 1u;
                    }
                    finish(a, FinishReason::Cancelled, {});
                    continue;
                }
                (void)admit_begin(std::move(a));
            }
            // FCFS: one prefill chunk for the oldest prefilling request, one decode step for every decoding one.
            for (Active& a : active) {
                if (a.done || a.decoding) continue;
                if (cancel_flag_set(a)) {
                    if (tp_leader() && a.tp_announced) (void)tp_send(make_cmd(TpKind::Release, a.seq_id));
                    finish(a, FinishReason::Cancelled, {});
                    continue;
                }
                lead_prefill(a);
                break;
            }
            for (size_t i = 0; i < active.size(); ++i) {
                Active& a = active[i];
                if (a.done || !a.decoding) continue;
                lead_decode(a);
            }
            active.erase(std::remove_if(active.begin(), active.end(), [](const Active& m) { return m.done; }),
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
// MuseGlimmerEngine
// =====================================================================================================================
MuseGlimmerEngine::MuseGlimmerEngine() : impl_(std::make_unique<Impl>()) {}

MuseGlimmerEngine::~MuseGlimmerEngine() {
    stop();
    if (impl_) impl_->tp_shutdown();
    if (impl_ && impl_->stream) {
        (void)impl_->stream->synchronize();
        impl_->stream->invalidate_graphs();
    }
}

Status MuseGlimmerEngine::create(const EngineConfig& cfg_in, const BundleInfo& info,
                                 std::unique_ptr<MuseGlimmerEngine>* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "MuseGlimmerEngine::create: null out");
    out->reset();
    if (info.family != ModelFamily::MuseGlimmer || info.format_version != kFormatVersionV2) {
        return Status::Err(ErrorCode::Unsupported, "muse_glimmer: engine requires a MuseGlimmer v2 bundle");
    }
    if (cfg_in.spec.mode != SpecMode::Off) {
        return Status::Err(ErrorCode::Unsupported,
                           "muse_glimmer: spec mode must be off (the DFlash-2 drafter lands in Wave 2)");
    }
    if (cfg_in.kv_dtype != KVDtype::BF16) {
        return Status::Err(ErrorCode::Unsupported, "muse_glimmer: only BF16 KV is supported (FP4 KV is a kernel hook)");
    }
    std::unique_ptr<MuseGlimmerEngine> e(new MuseGlimmerEngine());
    Impl& I = *e->impl_;
    I.cfg = cfg_in;
    I.info = info;
    if (I.cfg.model_path.empty()) I.cfg.model_path = info.path;
    MGE_TRY(parse_mg_config(info, &I.mc));
    MGE_TRY(set_mg_tp(&I.mc, cfg_in.tp_size, cfg_in.tp_rank));
    const MgConfig& mc = I.mc;
    if (mc.head_dim != head_dim) return Status::Err(ErrorCode::Unsupported, "muse_glimmer: kernels require head_dim 128");
    if (mc.hidden_size > kn::kMgMaxNormDim) {
        return Status::Err(ErrorCode::Unsupported, "muse_glimmer: hidden_size exceeds the norm kernel limit (8192)");
    }
    {
        float theta = 0.0f;
        for (uint32_t l = 0; l < mc.num_layers; ++l) {
            if (!mc.uses_rope(l)) continue;
            if (theta != 0.0f && mc.layer_rope_theta[l] != theta) {
                return Status::Err(ErrorCode::Unsupported, "muse_glimmer: all RoPE layers must share one rope_theta");
            }
            theta = mc.layer_rope_theta[l];
        }
        I.rope_any = theta > 0.0f;
    }
    I.tp = cfg_in.tp_size > 1u;
    I.W = cfg_in.tp_size;
    I.rank = cfg_in.tp_rank;
    I.D = mc.hidden_size;
    I.V = mc.vocab_size;
    I.Vl = mc.vocab_local();
    I.vlo = static_cast<int32_t>(mc.vocab_lo());
    I.L = mc.num_layers;
    I.Hql = mc.q_heads_local();
    I.Hkvl = mc.kv_heads_local();
    I.QDl = mc.q_dim_local();
    I.KDl = mc.kv_dim_local();
    I.Il = mc.inter_local();
    I.cap = mc.ring_cap();
    I.win = mc.sliding_window;
    I.pt = I.cfg.kv_page_tokens > 0u ? I.cfg.kv_page_tokens : kv_page_tokens;
    I.odt = I.tp ? DType::F32 : DType::BF16;
    I.sm_scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(mc.head_dim)));
    if (I.cfg.max_model_len == 0u) {
        I.cfg.max_model_len = std::min<uint32_t>(65536u, mc.max_position_embeddings);
    } else if (I.cfg.max_model_len > mc.max_position_embeddings) {
        I.cfg.max_model_len = mc.max_position_embeddings;
    }
    I.max_blocks = (I.cfg.max_model_len + I.pt - 1u) / I.pt;
    I.chunk_rows = std::clamp<uint32_t>(I.cfg.prefill_chunk, kRows, kMaxChunk);
    I.Rmax = std::max<uint32_t>(I.chunk_rows, kRows);
    I.taps_on = false;  // DFlash-2 (Wave 2)
    {
        const uint64_t maxk = std::max<uint64_t>({I.D, I.QDl, I.Il});
        const uint64_t max_nk = std::max<uint64_t>(uint64_t(I.QDl) * I.D, uint64_t(I.Il) * I.D);
        I.gemm_scratch_bytes = std::clamp<uint64_t>(2u * max_nk, kn::mg_nvfp4_gemm_prefill_scratch_bytes(16u, uint32_t(maxk)),
                                                    std::max<uint64_t>(kGemmScratchCap,
                                                                       kn::mg_nvfp4_gemm_prefill_scratch_bytes(16u, uint32_t(maxk))));
    }

    MGE_TRY(CudaDevice::create(&I.dev, 0));
    MGE_TRY(CudaStream::create(*I.dev, &I.stream));
    if (!I.tp) {
        MGE_TRY(CollectiveBackend::create_null(&I.comm));
    } else {
        RoceConfig rc{};
        rc.rank = static_cast<int>(I.cfg.tp_rank);
        rc.world_size = static_cast<int>(I.cfg.tp_size);
        rc.master_addr = I.cfg.tp_master_addr;
        rc.master_port = I.cfg.tp_master_port;
        rc.hca_list = I.cfg.tp_hca_list;
        rc.loopback = I.cfg.tp_loopback;
        MGE_TRY(CollectiveBackend::create_roce(rc, &I.comm));
        if (I.comm == nullptr || I.comm->world_size() != static_cast<int>(I.W) ||
            I.comm->rank() != static_cast<int>(I.rank)) {
            return Status::Err(ErrorCode::InvalidArgument, "muse_glimmer tp: collective rank / world size mismatch");
        }
    }

    MgWeightOptions wo{};
    MGE_TRY(MgWeights::load(*I.dev, *I.stream, I.cfg.model_path, mc, wo, &I.w));

    // Scratch + pinned metadata FIRST so the KV auto-budget below sees the memory the engine already holds.
    MGE_TRY(I.init_scratch());

    // Slots: SWA rings + this slot's full-attention pages, within the KV budget.
    const uint64_t page_slot_bytes = uint64_t(mc.num_full_layers) * 2u * I.max_blocks * I.pt * I.Hkvl * head_dim * 2u;
    I.slot_bytes = mg_slot_state_bytes(mc) + page_slot_bytes;
    uint32_t nslots = 0;
    MGE_TRY(mg_plan_slots(*I.dev, I.cfg.kv_budget_bytes, I.slot_bytes, std::max<uint32_t>(1u, I.cfg.max_num_seqs), &nslots));
    MGE_TRY(MgSwaRingPool::create(*I.dev, *I.stream, mc, nslots, &I.rings));
    I.slots.clear();
    for (uint32_t i = 0; i < nslots; ++i) {
        I.slots.push_back(std::make_unique<MgSlotState>());
        MGE_TRY(MgSlotState::bind(*I.rings, i, I.slots.back().get()));
    }
    I.slot_busy.assign(nslots, 0u);
    MGE_TRY(I.init_kv(nslots));

    // Graphs (rollback STATOR_NO_MG_CUDA_GRAPHS=1, TP = 2 only: STATOR_NO_MG_TP2_GRAPHS=1).
    I.graphs_on = I.cfg.enable_cuda_graphs && !env_flag("STATOR_NO_MG_CUDA_GRAPHS") &&
                  !(I.tp && env_flag("STATOR_NO_MG_TP2_GRAPHS"));
    {
        std::string buf = "stator.muse_glimmer.build_fp";
        const uint32_t fields[] = {kMgFamilyConfigVersion, static_cast<uint32_t>(ModelFamily::MuseGlimmer),
                                   info.format_version, info.weight_tier, I.chunk_rows, I.cfg.tp_size, I.cfg.tp_rank,
                                   static_cast<uint32_t>(cfg_in.spec.mode), I.pt};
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
    I.metrics.spec_enabled = false;
    if (I.tp) MGE_TRY(I.tp_check_peer());
    I.tp_created = true;
    *out = std::move(e);
    return Status::Ok();
}

Status MuseGlimmerEngine::start() {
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
        return Status::Err(ErrorCode::InvalidArgument, "muse_glimmer tp: the TP group was shut down (restart both ranks)");
    }
    {
        std::lock_guard<std::mutex> lk(I.queue_mu);
        I.stop_req = false;
    }
    I.worker = std::thread([&I] { I.worker_loop(); });
    I.running.store(true);
    return Status::Ok();
}

void MuseGlimmerEngine::stop() {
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

bool MuseGlimmerEngine::is_ready() const noexcept {
    if (!impl_ || !impl_->running.load()) return false;
    if (impl_->tp_follower()) return impl_->tp_ready.load(std::memory_order_acquire);
    return !(impl_->tp_leader() && impl_->tp_dead.load(std::memory_order_acquire));
}

Status MuseGlimmerEngine::submit(GenerationRequest req, TokenCallback on_event) {
    Impl& I = *impl_;
    if (I.tp_follower()) {
        return Status::Err(ErrorCode::InvalidArgument, "muse_glimmer tp: rank > 0 follows rank 0; submit to rank 0");
    }
    if (!I.running.load()) return Status::Err(ErrorCode::InvalidArgument, "muse_glimmer: engine not started");
    if (req.prompt_tokens.empty()) return Status::Err(ErrorCode::InvalidArgument, "muse_glimmer: empty prompt");
    if (req.prompt_tokens.size() + 1u > I.cfg.max_model_len) {
        return Status::Err(ErrorCode::ContextOverflow, "muse_glimmer: prompt exceeds max_model_len");
    }
    for (int32_t t : req.prompt_tokens) {
        if (t < 0 || static_cast<uint32_t>(t) >= I.V) {
            return Status::Err(ErrorCode::InvalidArgument, "muse_glimmer: token id out of range");
        }
    }
    {
        std::lock_guard<std::mutex> lk(I.queue_mu);
        I.pending.push_back({std::move(req), std::move(on_event)});
    }
    I.queue_cv.notify_all();
    return Status::Ok();
}

Status MuseGlimmerEngine::eval_prompt_logprobs(const std::vector<int32_t>& ids, uint32_t top_k,
                                               PromptLogprobsResult* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "muse_glimmer: null out");
    Impl& I = *impl_;
    const uint32_t P = static_cast<uint32_t>(ids.size());
    if (P == 0u) return Status::Err(ErrorCode::InvalidArgument, "muse_glimmer: empty prompt");
    if (P > I.cfg.max_model_len) return Status::Err(ErrorCode::ContextOverflow, "muse_glimmer: prompt exceeds max_model_len");
    for (int32_t t : ids) {
        if (t < 0 || static_cast<uint32_t>(t) >= I.V) {
            return Status::Err(ErrorCode::InvalidArgument, "muse_glimmer: token id out of range");
        }
    }
    if (I.tp_follower()) return Status::Err(ErrorCode::Unsupported, "muse_glimmer tp: prompt_logprobs runs on rank 0");
    const auto t0 = Clock::now();
    std::lock_guard<std::mutex> ex(I.exec_mu);
    if (I.tp_leader()) {
        std::vector<uint8_t> payload(size_t(P) * 4u);
        std::memcpy(payload.data(), ids.data(), payload.size());
        MGE_TRY(I.tp_send(Impl::make_cmd(TpKind::Logprobs), payload));
    }
    const Status s = I.logprobs_body(ids, top_k, out);
    out->eval_ms = ms_since(t0);
    return s;
}

Status MuseGlimmerEngine::set_runtime_ab_flags(bool, bool, float) {
    std::lock_guard<std::mutex> lk(impl_->state_mu);
    impl_->metrics.spec_enabled = false;  // no drafter in v1
    return Status::Ok();
}

PrometheusSnapshot MuseGlimmerEngine::metrics_snapshot() const {
    const Impl& I = *impl_;
    PrometheusSnapshot s;
    uint64_t used = 0;
    {
        std::lock_guard<std::mutex> lk(I.state_mu);
        s = I.metrics;
        for (uint32_t i = 0; i < I.status.size(); ++i) {
            if (I.status[i].is_processing) used += I.max_blocks;
        }
    }
    s.spec_enabled = false;
    s.kv_pages_used = used;
    s.kv_pages_total = uint64_t(I.slots.size()) * I.max_blocks;
    s.ple_gather_seconds = -1.0;
    return s;
}

std::vector<SlotStatus> MuseGlimmerEngine::slots_status() const {
    std::lock_guard<std::mutex> lk(impl_->state_mu);
    return impl_->status;
}

ServerInfo MuseGlimmerEngine::server_info() const {
    const Impl& I = *impl_;
    ServerInfo s;
    s.model_id = I.cfg.served_model_name.empty() ? std::string("muse-glimmer-1.5-30b") : I.cfg.served_model_name;
    s.model_root = I.cfg.model_path;
    s.system_fingerprint = "fp_" + format::hex_encode(I.build_fp).substr(0, 12);
    s.weight_tier = "nvfp4";
    s.draft_tier = "none";
    s.kv_dtype = "bf16";
    s.spec_mode = "off";
    s.model_family = "muse_glimmer";
    s.bundle_format_version = I.info.format_version;
    s.max_model_len = I.cfg.max_model_len;
    s.max_num_seqs = static_cast<uint32_t>(I.slots.size());
    s.prefill_chunk = I.chunk_rows;
    s.busy_chunk = I.cfg.busy_chunk;
    s.spec_max_k = 0;
    s.tp_size = I.cfg.tp_size;
    s.ssd_cache_on = false;
    s.cuda_graphs_on = I.graphs_on;
    return s;
}

Status MuseGlimmerEngine::debug_generate(const std::vector<int32_t>& prompt, const MgDebugOptions& opts,
                                         MgDebugResult* out) {
    if (out == nullptr || prompt.empty()) return Status::Err(ErrorCode::InvalidArgument, "muse_glimmer debug: bad args");
    Impl& I = *impl_;
    if (I.tp_follower()) return Status::Err(ErrorCode::Unsupported, "muse_glimmer tp: debug_generate runs on rank 0");
    std::lock_guard<std::mutex> ex(I.exec_mu);
    if (I.tp_leader()) {
        std::vector<uint8_t> payload(sizeof(MgDebugOptions) + prompt.size() * 4u);
        std::memcpy(payload.data(), &opts, sizeof(MgDebugOptions));
        std::memcpy(payload.data() + sizeof(MgDebugOptions), prompt.data(), prompt.size() * 4u);
        MGE_TRY(I.tp_send(Impl::make_cmd(TpKind::Debug), payload));
    }
    return I.debug_body(prompt, opts, out);
}

const MgConfig& MuseGlimmerEngine::config() const noexcept { return impl_->mc; }

MgEngineReport MuseGlimmerEngine::report() const noexcept {
    const Impl& I = *impl_;
    MgEngineReport r;
    r.slots = static_cast<uint32_t>(I.slots.size());
    r.weight_bytes = I.w ? I.w->device_bytes() : 0u;
    r.ring_bytes = I.rings ? I.rings->bytes() : 0u;
    r.paged_kv_bytes = I.paged_bytes;
    r.scratch_bytes = I.scratch_bytes;
    r.max_pass_rows = I.chunk_rows;
    r.dflash_on = false;
    r.cuda_graphs_on = I.graphs_on;
    r.graph_captures = I.graph_captures;
    r.graph_launches = I.graph_launches;
    return r;
}

} // namespace stator::muse_glimmer
