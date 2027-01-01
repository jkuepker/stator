// src/models/muse_glimmer/mg_dflash.cpp — Muse-Glimmer DFlash-2 drafter: config.json + multi-file safetensors loader
// (pread, never mmap; pre-quantised NVFP4 loaded as-is and TP-sliced on the host), per-slot KV rings, context ingest,
// block body + target head + candidate selector as ONE CUDA graph per slot, and the gated suffix bypass.
// Host-only translation unit: every device op is a launcher of kernels/mg_dflash_kernels.hpp / kernels/mg_kernels.hpp,
// a CollectiveBackend collective, or a CudaStream copy. Contract: mg_dflash.hpp.
//
// Block body (rows B = block_size = 16, NON-causal, all norms STANDARD x * w):
//   x   = raw_embed([anchor, mask x 15])                                   (mg_embed_nvfp4_exact, no embed_norm)
//   n   = RMS(x, ln1[0])
//   per layer l:
//     kp  = attention_conv.kernel_projection(n)                            (BF16 linear)
//     c   = dyn_conv(n, kp, attention_conv.base, side 0)
//     q|k|v = NVFP4 GEMV(c); q/k RMS(w) + RoPE; K / V -> ring at anchor_pos + r
//     a   = block_attn(q, ring)  ;  o = o_proj(a) (TP = 2: BF16 / FP32 AllReduce)
//     x  += dyn_conv(o, kp, attention_conv.base, side 1)                    (BF16 residual)
//     n   = RMS(x, post_attention_layernorm)
//     kp  = mlp_conv.kernel_projection(n) ; c = dyn_conv(n, kp, mlp_conv.base, side 0)
//     o   = down(silu(gate(c)) * up(c)) (TP = 2: BF16 / FP32 AllReduce)
//     x  += dyn_conv(o, kp, mlp_conv.base, side 1)
//     n   = RMS(x, ln1[l + 1])   |  h = RMS(x, norm) after the last layer
//   head (rows 1 .. B - 1): logits = target lm_head shard(h) -> top-16 (TP = 2: all_gather + merge)
//   selector: hp = hidden_projection(h) (F32) -> chain of B - 1 tokens from the anchor (prob = pick's softmax share).
// Context ingest: taps [n, T * H] -> fc (NVFP4) -> RMS(hidden_norm) -> per layer {k|v GEMV -> k_norm + RoPE -> ring}.
// Every NVFP4 GEMV is mg_nvfp4_gemv_or_mma (W4A16 warp MMA; rollback STATOR_NO_MG_W4A16_MMA=1 or
// STATOR_NO_MG_DFLASH_MMA=1 => exact CUDA-core GEMV), chosen once at load. With the W4A16 MMA on (and every weight
// eligible) the drafter additionally fuses (each chosen once at load):
//   q|k|v (and the ingest's k|v)  -> mg_df_qkv_w4a16_mma            (bitwise == 3 GEMVs; STATOR_NO_MG_DFLASH_FUSED=1)
//   gate, up, swiglu              -> mg_df_gate_up_swiglu_w4a16_mma (~1 BF16 ulp; OPT-IN STATOR_MG_DFLASH_FUSED_MLP=1:
//                                    GB10 microbench: unfused 739.8 us beat fused 756.8 us, so unfused by default)
//   lm_head + top-16              -> mg_df_lm_head_top16_mma        (no logits buffer; STATOR_NO_MG_DF_FUSED_HEAD=1)
// Wave G6a (latched once at load; kernels/mg_decode_fused_mma.hpp, BITWISE == the r16 W4A16 MMA calls they replace, so
// proposals / scores, G0 / G1 and TP = 2 rank parity are unchanged; only when the W4A16 MMA itself runs):
//   gate, up, swiglu (block body) -> mg_nvfp4_gate_up_swiglu_w4a16_mma (ONE launch, no gate / up BF16 round trip;
//                                    default ON, rollback STATOR_NO_MG_DF_W4F=1 => r16 gate -> r16 up -> mg_swiglu_exact)
//   o_proj, down, NVFP4 kp        -> mg_nvfp4_w4a16_single_mma (OPT-IN A/B STATOR_MG_DF_W4F_LINEAR=1; default stays
//                                    on r16: GB10 R = 16 r16 beat single on [6656, 2048] 1.24x and [6656, 9984] 1.04x)
//   q|k|v stays on mg_df_qkv_w4a16_mma (already one launch).
// TP = 2: o_proj / down write BF16 partials reduced by comm->all_reduce_bf16 (STATOR_NO_MG_BF16_AR=1 => F32 + FP32 AR).
// Wave D (each latched once at load, see mg_dflash.hpp rollback flags):
//   D3a  local top-16 -> mg_df_head_screen_top16 (SVD screen built per rank at load; TP = 2 merge unchanged)
//   D3b  kp + side-0 conv -> mg_df_kp_dyn_conv_side0_exact; side-1 conv + RMSNorm -> mg_df_dyn_conv_side1_rmsnorm_exact
//   D2   after the candidate selector (kept: main chain for linear / T > 0 / fallback): mg_df_tree_selector_exact ->
//        tree_pack, copied on the same propose() sync, validated and pruned to depth <= k into MgDFlashProposal::tree_*
// Host syncs (audited): load-time uploads only (pageable temporaries) + ONE per propose (pinned D2H of the selector
// pack); ingest / ingest_append enqueue only.
//
// Prefill ingest (TTFT): an ingest with more than kMgDfChunkRows live rows runs BATCHED on the sm_121a MXF4 W4A4 path
// (mg_prefill_mxf4.hpp) in tiles of up to kMgDfIngestTile rows instead of 16-row GEMV chunks (which re-streamed fc
// (124.6 MB) + 5 x k|v (38 MB) once per 16 rows: ~20.8 GB for a 2048-row window vs ~0.33 GB batched):
//   taps tile -> ONE quant (T = 2) -> ONE fc GEMM -> [TP = 2 K-sharded fc: ONE AllReduce] -> fused hidden_norm + quant
//   (mg_rmsnorm_mxf4_quant_rows, no BF16 round trip) -> per layer ONE k GEMM + ONE v GEMM on the shared MXF4 rows ->
//   k_norm + RoPE + ring write of the whole tile.
// W4A4 changes the drafter's context K / V numerics (acceptance rate, never target correctness: verify is exact). The
// path, its tile buffers (bounded, allocated at load) and every weight's eligibility are fixed at create().
// Rollback: STATOR_NO_MG_DF_MXF4_INGEST=1 (or STATOR_NO_MG_MXF4_PREFILL=1) => 16-row GEMV chunks.
// TP = 2 fc K-shard: fc [H, T * H] is split along K (rank r holds tap columns [r * T H / 2, (r + 1) * T H / 2), 62.3 MB
// instead of 124.6 MB); every ingest path reads its column slice of the taps (x + rank * T H / 2, ldx = T H) and sums
// the [rows, H] partials with ONE AllReduce per chunk / tile (BF16, or FP32 under STATOR_NO_MG_BF16_AR=1). Needs the
// W4A16 MMA (the exact GEMV has no ldx). Rollback: STATOR_NO_MG_DF_SHARD_FC=1 (replicated fc, no collective).
// Both flags MUST be set identically on both ranks (they change the collective sequence).
//
// Wave F3 (each latched once at load; kernels/mg_dflash_mxf4.hpp, rollback flags in mg_dflash.hpp):
//   W4A4 body : every NVFP4 projection of the 5 layers on the native sm_121a mxf4nvf4 m16 path: activation quant (T =
//               STATOR_MG_DF_MXF4_TERMS, default 2) into ONE pre-allocated scratch (mxf4_scr, reused by every call) ->
//               mg_df_mxf4_qkv | mg_df_mxf4_linear (o_proj, down, NVFP4 kp) | mg_df_mxf4_gate_up_swiglu. <= 16-row
//               ingest chunks: fc + k|v on the same kernels with T = 2. Norms / conv / attention / selector unchanged.
//   W4A4 head : (Wave G4a: independent of the body, e.g. W4A16 body + W4A4 head) the target lm_head top-16 ->
//               mg_df_mxf4_quant of the final-normed draft rows (T = STATOR_MG_DF_MXF4_HEAD_TERMS, default 2) into the
//               same mxf4_scr (sized max(body, head)) -> mg_df_mxf4_lm_head_top16 (no logits buffer).
//   kp NVFP4  : a_kp / m_kp [kp_n, H] BF16 (10 x 22.15 MB = 221.5 MB read per draft step) are quantized ONCE on the
//               host at load to NVFP4_G16 (10 x 6.23 MB = 62.3 MB; the BF16 never reaches the device) and run as an
//               NVFP4 linear (W4A4 with the body, else W4A16 / exact GEMV) + mg_df_dyn_conv_exact side 0 (the BF16
//               fused kp + side-0 conv needs BF16 weights; the side-1 conv + RMSNorm fusion is unaffected).
//   W4A4 changes the drafter's numerics only (acceptance), never target correctness; both ranks stay bit-identical.

#include "mg_dflash.hpp"

#include "format/json_meta.hpp"
#include "kernels/mg_decode_fused_mma.hpp"
#include "kernels/mg_dflash_fused_exact.hpp"
#include "kernels/mg_dflash_kernels.hpp"
#include "kernels/mg_dflash_mxf4.hpp"
#include "kernels/mg_dflash_screen.hpp"
#include "kernels/mg_dflash_tree_exact.hpp"
#include "kernels/mg_kernels.hpp"
#include "kernels/mg_prefill_mxf4.hpp"
#include "kernels/mg_verify_mxf4.hpp"
#include "mg_r1_helpers.hpp"
#include "mg_tree_spec.hpp"
#include "mg_w12_helpers.hpp"
#include "mg_weights.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iterator>
#include <system_error>
#include <thread>
#include <utility>

namespace stator::muse_glimmer {

namespace kn = ::stator::muse_glimmer::kernels;

namespace {

Status err(ErrorCode c, std::string m) { return Status::Err(c, "mg dflash: " + std::move(m)); }
Status bad(std::string m) { return err(ErrorCode::InvalidArgument, std::move(m)); }
Status fmt_err(std::string m) { return err(ErrorCode::FormatError, std::move(m)); }

// Opt-in (not a rollback): set, non-empty and not exactly "0" => fused gate + up + SwiGLU. Default off: on GB10 the
// unfused gate GEMV -> up GEMV -> mg_swiglu_exact chain measured faster (739.8 us vs 756.8 us).
constexpr const char* kMgDfFusedMlpEnv = "STATOR_MG_DFLASH_FUSED_MLP";
bool env_flag_enables(const char* v) noexcept { return mg_df_detail::env_flag_disables(v); }  // same "set" rule

// Wave G6a (cached at create(); BITWISE-transparent, so neither flag changes a proposal bit):
//   rollback: set => body gate / up / SwiGLU back to r16 gate -> r16 up -> mg_swiglu_exact (also kills the A/B below).
constexpr const char* kMgDfNoW4fEnv = "STATOR_NO_MG_DF_W4F";
//   opt-in A/B: set => o_proj / down / NVFP4 kp on mg_nvfp4_w4a16_single_mma instead of mg_nvfp4_w4a16_r16_mma.
constexpr const char* kMgDfW4fLinearEnv = "STATOR_MG_DF_W4F_LINEAR";

// Prefill-ingest rollback flags (local to the drafter TU; cached at create()).
constexpr const char* kMgDfNoMxf4IngestEnv = "STATOR_NO_MG_DF_MXF4_INGEST";  // batched MXF4 ingest -> 16-row chunks
constexpr const char* kMgDfNoShardFcEnv    = "STATOR_NO_MG_DF_SHARD_FC";     // TP = 2 K-sharded fc -> replicated
// W4A4 lm_head activation terms (latched at load): exactly "1" => T = 1, anything else => T = 2 (GB10 T = 2 head
// 2.016 ms beat T = 1 2.144 ms and the W4A16 fused head 2.201 ms, and keeps the top-16 closest to BF16).
constexpr const char* kMgDfMxf4HeadTermsEnv = "STATOR_MG_DF_MXF4_HEAD_TERMS";
// Rows per batched ingest tile: fc is streamed once per tile (2 x for a 2048-row window) while the tile buffers stay
// bounded (TP = 1: ~38 MB MXF4 scratch for K = 33280 + 13.6 MB fc output + 4 MB k|v).
constexpr uint32_t kMgDfIngestTile  = 1024;
// T = 2 residual activation terms: high-precision drafter KV ingest, pinned here independently of the engine's prefill
// default (MuseGlimmerEngine runs T = 1 since Wave E-C; the drafter context keeps T = 2).
constexpr uint32_t kMgDfIngestTerms = 2u;
static_assert(kMgDfIngestTile > kMgDfChunkRows && kMgDfIngestTile + kMgDfRingSlack <= kMgDfRingCap,
              "an ingest tile is a whole-tile ring write (rows <= ring_cap)");

#define MDF_TRY(expr)                 \
    do {                              \
        Status _mdf_s = (expr);       \
        if (!_mdf_s.ok()) return _mdf_s; \
    } while (0)

bool mul_ovf(uint64_t a, uint64_t b, uint64_t* r) {
    if (a != 0u && b > UINT64_MAX / a) return true;
    *r = a * b;
    return false;
}

std::string json_ptr_escape(std::string_view s) {
    std::string o;
    o.reserve(s.size());
    for (const char c : s) {
        if (c == '~') o += "~0";
        else if (c == '/') o += "~1";
        else o += c;
    }
    return o;
}

constexpr uint64_t kMaxHeaderBytes = 64ULL << 20;
constexpr uint64_t kMaxConfigBytes = 16ULL << 20;
constexpr uint32_t kPinParamSlots  = 8;
constexpr uint64_t kPinParamBytes  = 128;
constexpr uint64_t kPinOutOff      = kPinParamSlots * kPinParamBytes;
// Merged top-16 lists of the draft rows (tree-verify runner-up candidates): [Hr <= 15][16] I32 ids, then F32 values,
// copied by propose() on the SAME synchronize as the selector pack (2 x 960 B).
constexpr uint64_t kPinTopBytes    = uint64_t(kMgDfMaxK) * kMgDfTopK * 4u;
constexpr uint64_t kPinTopIdsOff   = kPinOutOff + 256u;
constexpr uint64_t kPinTopValsOff  = kPinTopIdsOff + kPinTopBytes;
// Smart-tree pack (Wave D2): MgDfTreePackDev, copied on the SAME synchronize.
constexpr uint64_t kPinTreeOff     = kPinTopValsOff + kPinTopBytes;
constexpr uint64_t kPinTreeBytes   = 512;
constexpr uint64_t kPinBytes       = kPinTreeOff + kPinTreeBytes;
static_assert(sizeof(kn::MgDfStepParamsDev) <= kPinParamBytes, "param slot holds MgDfStepParamsDev");
static_assert(sizeof(kn::MgDfTreePackDev) <= kPinTreeBytes && kPinTreeOff % 8u == 0u, "tree pack fits its pinned slot");
static_assert(kMgDfMaxTreeNodes == kn::kMgDfTreeMaxNodes && kMgDfMaxTreeNodes <= kMgTreeMaxNodes,
              "proposal tree capacity == selector capacity (32) <= verify tree capacity (64)");
// Off-chain branch threshold (Phase 2 only; the main chain is always kept): 0 => the selector fills the whole node budget
// (STATOR_MG_TREE_NODES clamped to the selector's 32 nodes); propose() prunes nodes deeper than the step's k.
constexpr float kMgDfTreeMinBranchProb = 0.0f;
static_assert(kn::kMgDfPackInts * 4u <= 256u, "selector pack fits the pinned output slot");

constexpr uint64_t align_up(uint64_t v, uint64_t a) noexcept { return (v + a - 1u) / a * a; }

// Round 2 batched propose (c = 2..4, TP = 1): up to 4 slots x 16 rows = 64 rows in ONE weight sweep + ONE host sync.
constexpr uint32_t kBatchMax = kMgDfMaxBatchSlots;
struct alignas(128) BatchParamSlot {
    kn::MgDfStepParamsDev sp;
    uint8_t               pad[128u - sizeof(kn::MgDfStepParamsDev)];
};
static_assert(sizeof(BatchParamSlot) == 128u && alignof(BatchParamSlot) == 128u, "128 B aligned batch param slot");
struct BatchProposeIn {
    BatchParamSlot slots[kBatchMax];
    int32_t        ids[kBatchMax * kMgDfMaxBlock];
};
static_assert(std::is_trivially_copyable_v<BatchProposeIn> &&
                  sizeof(BatchProposeIn) == kBatchMax * 128u + kBatchMax * kMgDfMaxBlock * 4u,
              "BatchProposeIn is a POD");
constexpr uint64_t kBatchPackStride      = align_up(uint64_t(kn::kMgDfPackInts) * 4u, 64u);
constexpr uint64_t kBatchTreePackStride  = align_up(sizeof(kn::MgDfTreePackDev), 64u);
constexpr uint64_t kBatchPinInSlotBytes  = align_up(sizeof(BatchProposeIn), 128u);
constexpr uint64_t kBatchPinInTotalBytes = kPinParamSlots * kBatchPinInSlotBytes;
constexpr uint64_t kBatchPinOutPackOff   = 0u;
constexpr uint64_t kBatchPinOutTopIdsOff = 256u;
constexpr uint64_t kBatchPinOutTopValOff = kBatchPinOutTopIdsOff + kPinTopBytes;
constexpr uint64_t kBatchPinOutTreeOff   = kBatchPinOutTopValOff + kPinTopBytes;
constexpr uint64_t kBatchPinOutSlotBytes = align_up(kBatchPinOutTreeOff + kPinTreeBytes, 64u);
constexpr uint64_t kBatchPinBytes        = kBatchPinInTotalBytes + kBatchMax * kBatchPinOutSlotBytes;

// Per-instance GraphKey::flags id: a drafter must never replay a graph captured by another (destroyed) instance on the
// same stream. 8 bits; once 256 instances were created further ones run eager.
std::atomic<uint32_t> g_next_inst{0};

bool pread_exact(int fd, void* dst, uint64_t n, uint64_t off) {
    auto* p = static_cast<uint8_t*>(dst);
    while (n > 0) {
        const ssize_t r = ::pread(fd, p, static_cast<size_t>(std::min<uint64_t>(n, 1ull << 30)), static_cast<off_t>(off));
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return false;
        p += r;
        off += static_cast<uint64_t>(r);
        n -= static_cast<uint64_t>(r);
    }
    return true;
}

struct FdGuard {
    int fd = -1;
    explicit FdGuard(int f) : fd(f) {}
    ~FdGuard() {
        if (fd >= 0) ::close(fd);
    }
    FdGuard(FdGuard&& o) noexcept : fd(o.fd) { o.fd = -1; }
    FdGuard(const FdGuard&)            = delete;
    FdGuard& operator=(const FdGuard&) = delete;
    FdGuard& operator=(FdGuard&&)      = delete;
};

template <class T>
T* dptr(const CudaBuffer& b, uint64_t byte_off = 0) noexcept {
    return reinterpret_cast<T*>(static_cast<uintptr_t>(b.dev_addr + byte_off));
}

} // namespace

// =====================================================================================================================
// mg_df_detail: suffix lookup
// =====================================================================================================================
namespace mg_df_detail {

SuffixMatch suffix_lookup(std::span<const int32_t> hist, uint32_t k_max, uint32_t block_size, bool enabled, int32_t* out,
                          size_t window) noexcept {
    SuffixMatch      r{};
    constexpr size_t G = kSuffixMinMatch;
    const size_t     N = hist.size();
    if (!enabled || out == nullptr || k_max == 0u || block_size < 2u || N < G + 1u) return r;
    const uint32_t       cap = suffix_cap(k_max, block_size);
    const int32_t* const h   = hist.data();
    // e = index of the LAST token of an earlier occurrence, e in [e_min, N - 2], most recent first.
    size_t e_min = G - 1u;
    if (window != 0u && N > window + G) e_min = std::max<size_t>(e_min, N - 1u - window);
    for (size_t e = N - 2u;; --e) {
        bool eq = true;
        for (size_t j = 0; j < G && eq; ++j) eq = (h[e - j] == h[N - 1u - j]);
        if (eq) {
            size_t L = G;  // backwards extension, bounded
            while (L < kSuffixMaxMatch && L <= e && h[e - L] == h[N - 1u - L]) ++L;
            const size_t   avail = N - 1u - e;  // >= 1 real continuation tokens (never extrapolated)
            const uint32_t n     = uint32_t(std::min<size_t>({size_t(cap), avail, L}));
            r.n                  = n;
            r.match_end          = uint32_t(e);
            r.match_len          = uint32_t(L);
            for (uint32_t w = 0; w < n; ++w) out[w] = h[e + 1u + w];
            return r;  // the most recent occurrence decides
        }
        if (e == e_min) break;
    }
    return r;
}

uint32_t suffix_lookup_multi(std::span<const int32_t> hist, uint32_t max_k, uint32_t max_matches, bool enabled,
                             SuffixMultiMatch* out, size_t window) noexcept {
    constexpr size_t G = kSuffixMinMatch;
    const size_t     N = hist.size();
    if (!enabled || out == nullptr || max_matches == 0u || N < G + 1u) return 0u;
    const uint32_t       kmax     = std::clamp<uint32_t>(max_k, 1u, kMgDfSuffixMaxExtK);
    const uint32_t       min_cont = std::min(kmax, kSuffixStrongMinCont);
    const int32_t* const h        = hist.data();
    size_t               e_min    = G - 1u;  // same scan range as suffix_lookup
    if (window != 0u && N > window + G) e_min = std::max<size_t>(e_min, N - 1u - window);
    uint32_t cnt = 0;
    for (size_t e = N - 2u;; --e) {
        bool eq = true;
        for (size_t j = 0; j < G && eq; ++j) eq = (h[e - j] == h[N - 1u - j]);
        if (eq) {
            size_t L = G;
            while (L < kSuffixMaxMatch && L <= e && h[e - L] == h[N - 1u - L]) ++L;
            const size_t   avail = N - 1u - e;
            const uint32_t n     = uint32_t(std::min<size_t>({size_t(kmax), avail, L}));
            bool           keep  = n >= min_cont;
            for (uint32_t m = 0; m < cnt && keep; ++m) {  // subsumed by an earlier (more recent) continuation?
                const uint32_t c    = std::min(n, out[m].n);
                bool           same = true;
                for (uint32_t w = 0; w < c && same; ++w) same = (out[m].ids[w] == h[e + 1u + w]);
                keep = !same;
            }
            if (keep) {
                SuffixMultiMatch& o = out[cnt++];
                o                   = SuffixMultiMatch{};
                o.n                 = n;
                o.match_end         = uint32_t(e);
                o.match_len         = uint32_t(L);
                for (uint32_t w = 0; w < n; ++w) o.ids[w] = h[e + 1u + w];
                if (cnt == max_matches) break;
            }
        }
        if (e == e_min) break;
    }
    return cnt;
}

bool suffix_propose_ext(std::span<const int32_t> hist, uint32_t k_max_ext, uint32_t max_k_ext, uint32_t block_size,
                        bool enabled, MgDFlashProposal* out, size_t window) noexcept {
    if (out == nullptr) return false;
    const uint32_t k15 = std::min(k_max_ext, kMgDfMaxK);
    if (!suffix_propose(hist, k15, block_size, enabled, out, window)) return false;  // same occurrence + gate
    // Re-derive the decided occurrence (suffix_lookup is deterministic) for its end index / match length.
    int32_t           tmp[kMgDfMaxBlock] = {};
    const SuffixMatch r                  = suffix_lookup(hist, k15, block_size, enabled, tmp, window);
    const size_t      N                  = hist.size();
    const size_t      avail              = N - 1u - size_t(r.match_end);
    const uint32_t    want = std::min({k_max_ext, max_k_ext, kMgDfSuffixMaxExtK});
    const uint32_t    n    = std::max<uint32_t>(out->k, uint32_t(std::min<size_t>({size_t(want), avail, size_t(r.match_len)})));
    for (uint32_t w = 0; w < n; ++w) out->ext_ids[w] = hist[size_t(r.match_end) + 1u + w];
    out->ext_k = n;
    return true;
}

// =====================================================================================================================
// mg_df_detail: config.json
// =====================================================================================================================
namespace {

using format::JsonMeta;

Status get_u32(const JsonMeta& j, const std::string& ptr, uint32_t* out) {
    uint64_t v  = 0;
    Status   st = j.get_u64(ptr, &v);
    if (!st.ok()) return fmt_err("config: " + st.message);
    if (v > 0xffffffffULL) return fmt_err("config: '" + ptr + "' out of range");
    *out = static_cast<uint32_t>(v);
    return Status::Ok();
}

// `dflash_config` first, then the top level. Returns the pointer that exists ("" when neither does).
std::string df_ptr(const JsonMeta& j, std::string_view key) {
    std::string p = "/dflash_config/" + std::string(key);
    if (j.has(p)) return p;
    p = "/" + std::string(key);
    return j.has(p) ? p : std::string();
}

Status opt_u32_df(const JsonMeta& j, std::string_view key, uint32_t* out) {
    const std::string p = df_ptr(j, key);
    return p.empty() ? Status::Ok() : get_u32(j, p, out);
}

Status req_u32_top(const JsonMeta& j, std::string_view key, uint32_t* out) {
    const std::string p = "/" + std::string(key);
    if (!j.has(p)) return fmt_err("config: missing required key '" + std::string(key) + "'");
    return get_u32(j, p, out);
}

Status opt_f32(const JsonMeta& j, const std::string& p, float* out) {
    if (!j.has(p)) return Status::Ok();
    double v  = 0.0;
    Status st = j.get_double(p, &v);
    if (!st.ok()) return fmt_err("config: " + st.message);
    if (!std::isfinite(v) || std::fabs(v) > 3.0e38) return fmt_err("config: '" + p + "' is not a finite float");
    *out = static_cast<float>(v);
    return Status::Ok();
}

// JsonMeta has no null accessor: a PRESENT value is JSON null iff no typed getter accepts it, it is not an object and
// it has no array element 0 (the empty array `[]` is the only non-null value this treats as null).
bool json_is_null(const JsonMeta& j, const std::string& p) {
    if (!j.has(p) || j.is_object(p) || j.has(p + "/0")) return false;
    int64_t     i = 0;
    double      d = 0.0;
    bool        b = false;
    std::string s;
    return !j.get_i64(p, &i).ok() && !j.get_double(p, &d).ok() && !j.get_bool(p, &b).ok() && !j.get_string(p, &s).ok();
}

} // namespace

Status parse_config_json(std::string_view json, MgDFlashConfig* out) {
    if (out == nullptr) return bad("parse_config_json: null out");
    if (!format::json_meta_backend_available()) return err(ErrorCode::Unsupported, "JSON backend (simdjson) not built in");
    JsonMeta j;
    MDF_TRY(JsonMeta::parse(json, &j));
    if (!j.is_object("")) return fmt_err("config: root must be a JSON object");

    MgDFlashConfig c;
    if (j.has("/model_type")) {
        std::string mt;
        if (!j.get_string("/model_type", &mt).ok() || mt != "qwen3")
            return err(ErrorCode::Unsupported, "config: model_type must be \"qwen3\"");
    }
    MDF_TRY(req_u32_top(j, "hidden_size", &c.hidden_size));
    MDF_TRY(req_u32_top(j, "num_hidden_layers", &c.num_layers));
    MDF_TRY(req_u32_top(j, "num_attention_heads", &c.num_q_heads));
    MDF_TRY(req_u32_top(j, "num_key_value_heads", &c.num_kv_heads));
    MDF_TRY(req_u32_top(j, "intermediate_size", &c.intermediate_size));
    if (j.has("/head_dim")) MDF_TRY(get_u32(j, "/head_dim", &c.head_dim));
    if (j.has("/vocab_size")) MDF_TRY(get_u32(j, "/vocab_size", &c.vocab_size));
    if (j.has("/sliding_window")) {
        // `null` (use_sliding_window false) keeps the contract window; anything else must be a non-negative integer
        // that fits u32 (0 / > 2048 are rejected by the geometry check below). A string, bool, float, negative number,
        // object or array is a FormatError (it used to fall back to the default window silently).
        uint64_t v = 0;
        if (j.get_u64("/sliding_window", &v).ok()) {
            if (v > 0xffffffffULL) return fmt_err("config: sliding_window out of range");
            c.sliding_window = static_cast<uint32_t>(v);
        } else if (!json_is_null(j, "/sliding_window")) {
            return fmt_err("config: sliding_window must be a non-negative integer or null");
        }
    }
    MDF_TRY(opt_u32_df(j, "block_size", &c.block_size));
    MDF_TRY(opt_u32_df(j, "conv_kernel_size", &c.conv_kernel_size));
    MDF_TRY(opt_u32_df(j, "conv_group_size", &c.conv_group_size));
    MDF_TRY(opt_u32_df(j, "selector_rank", &c.selector_rank));
    MDF_TRY(opt_u32_df(j, "selector_top_k", &c.selector_top_k));
    if (const std::string p = df_ptr(j, "mask_token_id"); !p.empty()) {
        int64_t v  = 0;
        Status  st = j.get_i64(p, &v);
        if (!st.ok()) return fmt_err("config: " + st.message);
        if (v < 0 || v > 0x7fffffffLL) return fmt_err("config: mask_token_id out of range");
        c.mask_token_id = static_cast<int32_t>(v);
    }
    MDF_TRY(opt_f32(j, "/rms_norm_eps", &c.rms_norm_eps));
    if (j.has("/rope_theta")) MDF_TRY(opt_f32(j, "/rope_theta", &c.rope_theta));
    else MDF_TRY(opt_f32(j, "/rope_parameters/rope_theta", &c.rope_theta));
    for (const char* p : {"/partial_rotary_factor", "/rope_parameters/partial_rotary_factor"}) {
        if (!j.has(p)) continue;
        double v  = 0.0;
        Status st = j.get_double(p, &v);
        if (!st.ok() || std::fabs(v - 1.0) > 1e-9) return err(ErrorCode::Unsupported, "partial_rotary_factor != 1.0");
    }
    // Block mask: the contract says non-causal; a present key must be a JSON bool (first hit wins, top level first).
    bool causal_set = false;
    for (const char* key : {"is_causal", "causal"}) {
        for (const char* base : {"/", "/dflash_config/"}) {
            const std::string p = std::string(base) + key;
            if (!j.has(p)) continue;
            bool   flag = false;
            Status st   = j.get_bool(p, &flag);
            if (!st.ok()) return fmt_err("config: '" + p + "' must be true / false");
            if (!causal_set) {
                c.is_causal = flag;
                causal_set  = true;
            }
        }
    }
    // target_layer_ids: array of non-negative integers (JsonMeta cannot enumerate: probe "/.../0", "/.../1", ...).
    const std::string ids_ptr = df_ptr(j, "target_layer_ids");
    if (ids_ptr.empty()) return fmt_err("config: missing dflash_config.target_layer_ids");
    c.target_layer_ids.clear();
    for (uint32_t i = 0; j.has(ids_ptr + "/" + std::to_string(i)); ++i) {
        if (i >= kMgDfMaxTaps) return fmt_err("config: too many target_layer_ids");
        uint32_t v = 0;
        MDF_TRY(get_u32(j, ids_ptr + "/" + std::to_string(i), &v));
        c.target_layer_ids.push_back(v);
    }
    if (c.target_layer_ids.empty()) return fmt_err("config: empty / invalid target_layer_ids");

    // Geometry the kernels support.
    if (!(c.rope_theta > 1.0f) || !std::isfinite(c.rope_theta)) return fmt_err("config: rope_theta must be > 1");
    if (!(c.rms_norm_eps > 0.0f) || !std::isfinite(c.rms_norm_eps)) return fmt_err("config: rms_norm_eps must be > 0");
    if (c.num_layers == 0u || c.num_layers > kMgDfMaxLayers) return fmt_err("config: num_hidden_layers out of range");
    if (c.hidden_size == 0u || c.intermediate_size == 0u || c.vocab_size == 0u) return fmt_err("config: zero dimension");
    if (c.head_dim != 128u) return err(ErrorCode::Unsupported, "head_dim != 128");
    if (c.num_kv_heads == 0u || c.num_q_heads == 0u || c.num_q_heads % c.num_kv_heads != 0u)
        return fmt_err("config: q heads % kv heads != 0");
    if (c.conv_group_size == 0u || c.hidden_size % c.conv_group_size != 0u) return fmt_err("config: hidden % conv_group != 0");
    if ((c.hidden_size % 16u) != 0u || (c.intermediate_size % 16u) != 0u) return fmt_err("config: H / I must be % 16");
    if (c.block_size < 2u || c.block_size > kMgDfMaxBlock) return fmt_err("config: block_size out of range (2..16)");
    if (c.conv_kernel_size < 1u || c.conv_kernel_size > 2u) return err(ErrorCode::Unsupported, "conv_kernel_size must be 1 or 2");
    if (c.selector_rank == 0u || c.selector_rank > 256u) return err(ErrorCode::Unsupported, "selector_rank must be 1..256");
    if (c.selector_top_k != kMgDfTopK) return err(ErrorCode::Unsupported, "selector_top_k != 16");
    if (c.sliding_window == 0u || c.sliding_window + kMgDfRingSlack > kMgDfRingCap)
        return err(ErrorCode::Unsupported, "sliding_window must be in 1..2048");
    if (c.mask_token_id < 0 || uint32_t(c.mask_token_id) >= c.vocab_size) return fmt_err("config: mask_token_id out of vocab");
    *out = std::move(c);
    return Status::Ok();
}

// =====================================================================================================================
// mg_df_detail: safetensors
// =====================================================================================================================
const char* st_dtype_name(StDtype d) noexcept {
    switch (d) {
        case StDtype::BF16: return "BF16";
        case StDtype::U8: return "U8";
        case StDtype::F8E4M3: return "F8_E4M3";
        case StDtype::F32: return "F32";
    }
    return "?";
}

std::vector<StSpec> expected_tensors(const MgDFlashConfig& c, uint32_t target_vocab) {
    const uint64_t H = c.hidden_size, I = c.intermediate_size, hd = c.head_dim;
    const uint64_t qd = uint64_t(c.num_q_heads) * hd, kvd = uint64_t(c.num_kv_heads) * hd;
    const uint64_t Kc = c.conv_kernel_size;
    const uint64_t G  = c.conv_group_size != 0u ? H / c.conv_group_size : 0u;
    const uint64_t kp = 2u * Kc * G;
    const uint64_t T  = c.target_layer_ids.size();
    const uint64_t R  = c.selector_rank;
    std::vector<StSpec> v;
    v.reserve(8u + size_t(c.num_layers) * 29u);
    const auto add = [&](std::string name, StDtype dt, StRole role, StLin lin, uint32_t layer, uint32_t rank, uint64_t d0,
                         uint64_t d1 = 0, uint64_t d2 = 0, bool min_rows = false) {
        StSpec s;
        s.name     = std::move(name);
        s.dtype    = dt;
        s.role     = role;
        s.lin      = lin;
        s.layer    = layer;
        s.rank     = rank;
        s.dims[0]  = d0;
        s.dims[1]  = d1;
        s.dims[2]  = d2;
        s.min_rows = min_rows;
        v.push_back(std::move(s));
    };
    const auto lin = [&](const std::string& stem, StLin l, uint32_t layer, uint64_t n, uint64_t k) {
        add(stem + ".weight", StDtype::U8, StRole::LinW, l, layer, 2u, n, k / 2u);
        add(stem + ".weight_scale", StDtype::F8E4M3, StRole::LinScale, l, layer, 2u, n, k / 16u);
        add(stem + ".weight_scale_2", StDtype::F32, StRole::LinScale2, l, layer, 0u, 0u);
    };
    lin("fc", StLin::Fc, 0u, H, T * H);
    add("hidden_norm.weight", StDtype::BF16, StRole::HiddenNorm, StLin::None, 0u, 1u, H);
    add("norm.weight", StDtype::BF16, StRole::FinalNorm, StLin::None, 0u, 1u, H);
    add("candidate_selector.hidden_projection.weight", StDtype::BF16, StRole::SelProj, StLin::None, 0u, 2u, R, H);
    add("candidate_selector.predecessor_codebook", StDtype::BF16, StRole::PredCb, StLin::None, 0u, 2u, target_vocab, R, 0u,
        true);
    add("candidate_selector.successor_codebook", StDtype::BF16, StRole::SuccCb, StLin::None, 0u, 2u, target_vocab, R, 0u,
        true);
    for (uint32_t l = 0; l < c.num_layers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        add(p + "input_layernorm.weight", StDtype::BF16, StRole::Ln1, StLin::None, l, 1u, H);
        add(p + "post_attention_layernorm.weight", StDtype::BF16, StRole::Ln2, StLin::None, l, 1u, H);
        add(p + "self_attn.q_norm.weight", StDtype::BF16, StRole::QNorm, StLin::None, l, 1u, hd);
        add(p + "self_attn.k_norm.weight", StDtype::BF16, StRole::KNorm, StLin::None, l, 1u, hd);
        lin(p + "self_attn.q_proj", StLin::Q, l, qd, H);
        lin(p + "self_attn.k_proj", StLin::K, l, kvd, H);
        lin(p + "self_attn.v_proj", StLin::V, l, kvd, H);
        lin(p + "self_attn.o_proj", StLin::O, l, H, qd);
        lin(p + "mlp.gate_proj", StLin::Gate, l, I, H);
        lin(p + "mlp.up_proj", StLin::Up, l, I, H);
        lin(p + "mlp.down_proj", StLin::Down, l, H, I);
        add(p + "attention_conv.base_kernel", StDtype::BF16, StRole::ABase, StLin::None, l, 3u, 2u, Kc, H);
        add(p + "attention_conv.kernel_projection.weight", StDtype::BF16, StRole::AKp, StLin::None, l, 2u, kp, H);
        add(p + "mlp_conv.base_kernel", StDtype::BF16, StRole::MBase, StLin::None, l, 3u, 2u, Kc, H);
        add(p + "mlp_conv.kernel_projection.weight", StDtype::BF16, StRole::MKp, StLin::None, l, 2u, kp, H);
    }
    return v;
}

Status parse_st_prefix(const uint8_t* prefix8, uint64_t file_size, uint64_t* header_len) {
    if (prefix8 == nullptr || header_len == nullptr) return bad("parse_st_prefix: null argument");
    if (file_size < 8u) return fmt_err("safetensors: file smaller than the 8-byte header prefix");
    uint64_t len = 0;
    for (int i = 7; i >= 0; --i) len = (len << 8) | prefix8[i];  // little endian
    if (len == 0u) return fmt_err("safetensors: empty header");
    if (len > kMaxHeaderBytes) return fmt_err("safetensors: header larger than 64 MiB");
    if (len > file_size - 8u) return fmt_err("safetensors: header length exceeds the file size");
    *header_len = len;
    return Status::Ok();
}

Status validate_st_headers(const std::vector<std::string>& headers, const std::vector<uint64_t>& data_off,
                           const std::vector<uint64_t>& data_bytes, const std::vector<StSpec>& specs,
                           std::vector<StLoc>* out) {
    if (out == nullptr) return bad("validate_st_headers: null out");
    if (headers.empty() || data_off.size() != headers.size() || data_bytes.size() != headers.size())
        return bad("validate_st_headers: header / offset lists disagree");
    if (!format::json_meta_backend_available()) return err(ErrorCode::Unsupported, "JSON backend (simdjson) not built in");
    std::vector<JsonMeta> js(headers.size());
    for (size_t f = 0; f < headers.size(); ++f) {
        MDF_TRY(JsonMeta::parse(headers[f], &js[f]));
        if (!js[f].is_object("")) return fmt_err("safetensors: header " + std::to_string(f) + " is not a JSON object");
    }
    std::vector<StLoc> locs;
    locs.reserve(specs.size());
    for (const StSpec& sp : specs) {
        const std::string what = "safetensors: tensor '" + sp.name + "'";
        int32_t           file = -1;
        std::string       base;
        for (size_t f = 0; f < js.size(); ++f) {
            for (const char* pre : {"", "model."}) {
                const std::string p = "/" + json_ptr_escape(std::string(pre) + sp.name);
                if (!js[f].has(p)) continue;
                if (file >= 0) return fmt_err(what + " is present more than once");
                file = static_cast<int32_t>(f);
                base = p;
            }
        }
        if (file < 0) return fmt_err(what + " missing");
        const JsonMeta& j = js[size_t(file)];
        std::string     dtype;
        if (Status st = j.get_string(base + "/dtype", &dtype); !st.ok()) return fmt_err(what + ": " + st.message);
        if (dtype != st_dtype_name(sp.dtype)) return fmt_err(what + " is " + dtype + ", expected " + st_dtype_name(sp.dtype));
        uint64_t dims[4] = {};
        uint32_t rank    = 0;
        while (j.has(base + "/shape/" + std::to_string(rank))) {
            if (rank >= 4u) return fmt_err(what + ": rank > 4");
            if (Status st = j.get_u64(base + "/shape/" + std::to_string(rank), &dims[rank]); !st.ok())
                return fmt_err(what + ": bad shape entry");
            ++rank;
        }
        bool ok = false;
        if (sp.rank == 0u) {
            ok = rank == 0u || (rank == 1u && dims[0] == 1u);
        } else if (rank == sp.rank) {
            ok = true;
            for (uint32_t d = 0; d < rank; ++d) {
                ok = ok && ((sp.min_rows && d == 0u) ? dims[d] >= sp.dims[d] : dims[d] == sp.dims[d]) && dims[d] > 0u;
            }
        }
        if (!ok) return fmt_err(what + ": shape mismatch (rank " + std::to_string(rank) + ")");
        uint64_t numel = 1;
        for (uint32_t d = 0; d < rank; ++d) {
            if (mul_ovf(numel, dims[d], &numel)) return fmt_err(what + ": element count overflows");
        }
        uint64_t nbytes = 0;
        if (mul_ovf(numel, st_dtype_bytes(sp.dtype), &nbytes)) return fmt_err(what + ": byte size overflows");
        if (!j.has(base + "/data_offsets/0") || !j.has(base + "/data_offsets/1") || j.has(base + "/data_offsets/2"))
            return fmt_err(what + ": data_offsets must be [begin, end]");
        uint64_t b = 0, e = 0;
        if (!j.get_u64(base + "/data_offsets/0", &b).ok() || !j.get_u64(base + "/data_offsets/1", &e).ok())
            return fmt_err(what + ": bad data_offsets");
        if (b > e) return fmt_err(what + ": data_offsets begin > end");
        if (e > data_bytes[size_t(file)]) return fmt_err(what + ": data_offsets exceed the data section");
        if (e - b != nbytes) return fmt_err(what + ": data_offsets span != numel * dtype bytes");
        StLoc loc;
        loc.file  = static_cast<uint32_t>(file);
        loc.begin = data_off[size_t(file)] + b;
        loc.bytes = nbytes;
        loc.dim0  = rank > 0u ? dims[0] : 1u;
        locs.push_back(loc);
    }
    // No overlap between required tensors of one file.
    std::vector<size_t> order(locs.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b2) {
        return locs[a].file != locs[b2].file ? locs[a].file < locs[b2].file : locs[a].begin < locs[b2].begin;
    });
    for (size_t i = 1; i < order.size(); ++i) {
        const StLoc& p = locs[order[i - 1]];
        const StLoc& q = locs[order[i]];
        if (p.file == q.file && q.begin < p.begin + p.bytes) {
            return fmt_err("safetensors: tensors '" + specs[order[i - 1]].name + "' and '" + specs[order[i]].name +
                           "' overlap");
        }
    }
    *out = std::move(locs);
    return Status::Ok();
}

} // namespace mg_df_detail

// =====================================================================================================================
// Drafter implementation
// =====================================================================================================================
struct MgDFlashDrafter::Impl {
    // ---- configuration ----
    MgDFlashConfig  cfg;
    MgDFlashTarget  tgt;
    MgDFlashOptions opt;
    CudaDevice*     dev  = nullptr;
    bool            graphs = false;
    bool            suffix = true;
    bool            use_mma = true;
    bool            w4a16   = true;  // NVFP4 linears: W4A16 warp MMA (rollback STATOR_NO_MG_W4A16_MMA / _DFLASH_MMA)
    bool            fused   = true;  // fused q|k|v (STATOR_NO_MG_DFLASH_FUSED; needs w4a16 + eligible)
    bool            fused_mlp = false;  // fused gate/up/SwiGLU: fused && opt-in STATOR_MG_DFLASH_FUSED_MLP=1
    bool            fused_head = true;  // fused lm_head -> top-16 (STATOR_NO_MG_DF_FUSED_HEAD; needs w4a16 + eligible)
    bool            bf16_ar = false;    // TP = 2 BF16 AllReduce of the o_proj / down partials (STATOR_NO_MG_BF16_AR)
    bool            df_mxf4 = false;    // batched MXF4 prefill ingest (STATOR_NO_MG_DF_MXF4_INGEST; eligibility at load)
    bool            shard_fc = false;   // TP = 2 K-sharded fc + AllReduce (STATOR_NO_MG_DF_SHARD_FC; needs w4a16)
    // Wave D (latched ONCE at load; body() / propose() never re-decide):
    bool            df_head_screen = false;  // SVD lm_head screen (opt-in STATOR_MG_DF_HEAD_SCREEN=1; build ok)
    bool            df_fused_conv  = false;  // side-1 conv + RMSNorm fused (STATOR_NO_MG_DF_FUSED_CONV)
    bool            df_kp_conv     = false;  // kp projection + side-0 conv fused (df_fused_conv && shape fusable)
    bool            df_smart_tree  = false;  // best-first tree selector (opt.smart_tree && STATOR_MG_SMART_TREE opt-in)
    uint32_t        df_tree_nodes  = kMgDfMaxTreeNodes;  // selector budget (STATOR_MG_TREE_NODES clamped to [1, 32])
    uint32_t        screen_M       = 0;      // screen shortlist size (STATOR_MG_DF_SCREEN_M)
    // Wave F3 (latched ONCE at load; body() / ingest never re-decide):
    bool            df_mxf4_body   = false;  // native W4A4 drafter body (OPT-IN STATOR_MG_DF_MXF4_BODY=1, kill switch
                                             // STATOR_NO_MG_DF_MXF4_BODY; eligibility at load)
    bool            df_mxf4_head   = false;  // native W4A4 lm_head top-16 (OPT-IN STATOR_MG_DF_MXF4_HEAD=1, kill switch
                                             // STATOR_NO_MG_DF_MXF4_HEAD; independent of the body)
    bool            df_mxf4_chunk  = false;  // W4A4 <= 16-row ingest chunks (body && !STATOR_NO_MG_DF_MXF4_INGEST)
    bool            df_kp_nvfp4    = false;  // a_kp / m_kp quantized to NVFP4 at load (STATOR_NO_MG_DF_KP_NVFP4)
    uint32_t        df_mxf4_terms  = 0;      // body activation terms (STATOR_MG_DF_MXF4_TERMS: 2 default, or 1)
    uint32_t        df_mxf4_head_terms = 0;  // head activation terms (STATOR_MG_DF_MXF4_HEAD_TERMS: 2 default, or 1)
    uint32_t        suffix_max_k   = kMgDfSuffixDefaultMaxK;  // STATOR_MG_SUFFIX_MAX_K (1..63)
    // Wave G6a (latched ONCE at load; both need w4a16: they are bitwise == the r16 MMA, NOT the exact GEMV):
    bool            df_w4f     = false;  // body gate + up + SwiGLU in ONE w4f launch (rollback STATOR_NO_MG_DF_W4F)
    bool            df_w4f_lin = false;  // o_proj / down / NVFP4 kp via w4f single (OPT-IN STATOR_MG_DF_W4F_LINEAR=1)
    // Wave G11 (latched ONCE at load; rollback STATOR_NO_MG_G11_DF_CONV0_QUANT=1): fuse side-0 conv + MXF4 quant.
    bool            df_g11_conv0_quant = false;
    // Wave G13 (latched ONCE at load; rollbacks STATOR_NO_MG_G13_DF_T2_CFG=1 / STATOR_NO_MG_G13_DF_CONV1_QUANT=1).
    bool            df_g13_t2_cfg      = true;
    bool            df_g13_conv1_quant = false;
    // Round 2 batched propose / ingest (latched ONCE at load; rollback STATOR_NO_MG_R2_BATCH_DRAFT=1).
    bool            batch_propose_on   = false;  // TP = 1 && num_slots >= 2 && !STATOR_NO_MG_R2_BATCH_DRAFT
    bool            batch_sweep_on     = false;  // single weight sweep over 2..4 slots (batch_mxf4_ok || batch_w4a16_ok)
    bool            batch_mxf4_ok      = false;  // W4A4 verify_mxf4 batched 5-layer body
    bool            batch_mxf4_head_ok = false;  // W4A4 verify_mxf4 batched lm_head
    bool            batch_w4a16_ok     = false;  // W4A16 r16 batched 5-layer body fallback
    uint32_t        batch_graph_caps   = 0;      // bounded graph captures (<= kMgBatchTreeMaxGraphCaptures)
    uint8_t         batch_warmed_n[kBatchMax + 1u] = {};
    uint32_t        fc_col0 = 0;        // first taps column of this rank's fc K slice (0 unless shard_fc)
    uint32_t        ing_tile = 0;       // rows per batched ingest tile (0 while df_mxf4 is off)
    uint32_t        H = 0, Il = 0, Hql = 0, Hkvl = 0, QDl = 0, KVl = 0, G = 0, kp_n = 0, B = 0, T = 0, Hr = 0, V = 0;
    uint32_t        W = 1, rank = 0;
    DType           odt = DType::BF16;
    float           sm_scale = 0.0f;
    uint64_t        dev_bytes = 0;
    uint64_t        captures = 0, launches = 0;
    uint64_t        batch_propose_calls_n = 0, batch_propose_sweeps_n = 0, batch_ingest_calls_n = 0;
    uint32_t        inst = 0;  // GraphKey::flags instance id

    // ---- weights ----
    struct Lin {
        CudaBuffer data, scales;
        float      s2 = 1.0f;
        uint32_t   n = 0, k = 0;
        kn::MgNvfp4Weight w() const noexcept {
            kn::MgNvfp4Weight x{};
            x.w            = dptr<const uint8_t>(data);
            x.s_block      = dptr<const uint8_t>(scales);
            x.scalar_scale = s2;
            x.n            = n;
            x.k            = k;
            return x;
        }
    };
    struct Layer {
        CudaBuffer ln1, ln2, q_norm, k_norm, a_base, a_kp, m_base, m_kp;  // a_kp / m_kp: BF16 (empty when df_kp_nvfp4)
        Lin        q, k, v, o, gate, up, down;
        Lin        a_kpq, m_kpq;  // NVFP4 kernel projections [kp_n, H] (df_kp_nvfp4)
    };
    std::vector<Layer> layers;
    Lin                fc;
    CudaBuffer         hidden_norm, final_norm, sel_proj, pred_cb, succ_cb;

    // ---- workspace ----
    CudaBuffer x, nrm, cr, dr, q, k, v, qr, attn, o, g, u, hf, partial, logits, top_scr, top_ids, top_vals, tp_send,
        tp_recv, hp, pack, params, inv_freq, hc, kc, vc;
    CudaBuffer ing_scr, ing_x;  // batched ingest: MXF4 scratch [tile, max(fc.k, H)] | fc output tile [tile, H]
    CudaBuffer fc_zero;         // [16, H] BF16 zeros: F32 -> BF16 of the sharded-fc sum (FP32 AllReduce, chunk path)
    CudaBuffer kv_slab;
    CudaBuffer screen_scr;  // mg_df_head_screen_top16 scratch (df_head_screen)
    CudaBuffer tree_pack;   // MgDfTreePackDev (df_smart_tree)
    CudaBuffer mxf4_scr;    // W4A4 activation rows (ONE buffer reused by every quant: stream-ordered consumers)
    kn::MgDfHeadScreen head_screen;  // device-resident SVD screen of this rank's lm_head shard (df_head_screen)
    uint64_t   plane_bytes = 0, slot_bytes = 0;
    CudaBuffer pin;  // pinned: param ring | selector pack
    uint32_t   param_ring = 0;
    // Round 2 batched propose workspace (allocated only when batch_propose_on / batch_sweep_on).
    CudaBuffer bx, bnrm, bcr, bdr, bq, bk, bv, bqr, battn, bo, bg, bu, bhf, bhd;
    CudaBuffer b_mxf4, b_logits, b_top_ids, b_top_vals, b_pack, b_tree_pack, b_params;
    CudaBuffer pin_batch;
    uint32_t   batch_param_ring = 0;

    // ---- per-slot state ----
    std::vector<mg_df_detail::SlotKv> slots;
    std::vector<uint8_t>              warm;  // 0 cold, 1 eager warm-up done, 2 captured

    cudaStream_t cs(CudaStream& s) const noexcept { return static_cast<cudaStream_t>(s.raw_stream()); }

    // ---------------------------------------------------------------------------------------------------------------
    // allocation
    // ---------------------------------------------------------------------------------------------------------------
    Status alloc(uint64_t bytes, CudaBuffer* out) {
        const uint64_t b = align_up(std::max<uint64_t>(bytes, 256u), 256u);
        MDF_TRY(dev->alloc_device(b, 256u, out));
        dev_bytes += out->size;
        return Status::Ok();
    }
    Status upload(CudaStream& s, const void* src, uint64_t bytes, CudaBuffer* out) {
        MDF_TRY(alloc(bytes, out));
        MDF_TRY(s.copy_h2d_async(out->view(0, bytes), src, bytes));
        return s.synchronize();  // `src` is a pageable temporary
    }

    // ---------------------------------------------------------------------------------------------------------------
    // loading
    // ---------------------------------------------------------------------------------------------------------------
    enum class Shard : uint8_t { Rep, Rows, Cols };

    std::vector<FdGuard>                files;
    std::vector<mg_df_detail::StSpec>   specs;
    std::vector<mg_df_detail::StLoc>    locs;

    const mg_df_detail::StLoc* find(const std::string& name) const {
        for (size_t i = 0; i < specs.size(); ++i) {
            if (specs[i].name == name) return &locs[i];
        }
        return nullptr;
    }
    Status read_at(const mg_df_detail::StLoc& l, uint64_t rel, uint64_t n, void* dst) {
        if (rel + n > l.bytes) return fmt_err("internal: read beyond a tensor");
        if (!pread_exact(files[l.file].fd, dst, n, l.begin + rel)) return err(ErrorCode::IoError, "short read of a drafter tensor");
        return Status::Ok();
    }
    Status load_bf16(CudaStream& s, const std::string& name, uint64_t bytes, CudaBuffer* out) {
        const mg_df_detail::StLoc* l = find(name);
        if (l == nullptr) return fmt_err("internal: tensor '" + name + "' not located");
        std::vector<uint8_t> h(bytes);
        MDF_TRY(read_at(*l, 0u, bytes, h.data()));
        return upload(s, h.data(), bytes, out);
    }
    // Conv kernel projection [kp_n, H] BF16: as-is (load_bf16) or, df_kp_nvfp4, quantized ONCE on the host to NVFP4_G16
    // (mg_df_quant_bf16_to_nvfp4_host, rows split over <= 16 threads; deterministic) and uploaded as an NVFP4 Lin — the
    // 22.15 MB BF16 never reaches the device (no double buffer in GB10 unified memory).
    Status load_kp(CudaStream& s, const std::string& name, CudaBuffer* bf16_out, Lin* q_out) {
        const uint64_t bytes = uint64_t(kp_n) * H * 2u;
        if (!df_kp_nvfp4) return load_bf16(s, name, bytes, bf16_out);
        const mg_df_detail::StLoc* l = find(name);
        if (l == nullptr) return fmt_err("internal: tensor '" + name + "' not located");
        std::vector<uint16_t> h(size_t(kp_n) * H);
        MDF_TRY(read_at(*l, 0u, bytes, h.data()));
        bool        fin = true;
        const float s2  = kn::mg_df_nvfp4_scale2_host(h.data(), h.size(), &fin);
        if (!fin) return fmt_err(name + " holds non-finite values (set " + std::string(kn::kMgNoDfKpNvfp4Env) + "=1)");
        std::vector<uint8_t> q(size_t(kp_n) * (H / 2u)), sc(size_t(kp_n) * (H / 16u));
        const uint32_t           nt  = std::clamp<uint32_t>(std::thread::hardware_concurrency(), 1u, 16u);
        const uint32_t           per = (kp_n + nt - 1u) / nt;
        std::vector<std::thread> th;
        uint32_t                 r0 = 0;
        for (; r0 < kp_n; r0 += per) {
            const uint32_t nr = std::min(per, kp_n - r0);
            try {
                th.emplace_back([&h, &q, &sc, s2, r0, nr, this] {
                    kn::mg_df_quant_bf16_to_nvfp4_host(h.data(), H, s2, q.data(), sc.data(), r0, nr);
                });
            } catch (...) {
                break;  // no thread: the remaining rows run inline below
            }
        }
        if (r0 < kp_n) kn::mg_df_quant_bf16_to_nvfp4_host(h.data(), H, s2, q.data(), sc.data(), r0, kp_n - r0);
        for (std::thread& t : th) t.join();
        MDF_TRY(upload(s, q.data(), q.size(), &q_out->data));
        MDF_TRY(upload(s, sc.data(), sc.size(), &q_out->scales));
        q_out->s2 = s2;
        q_out->n  = kp_n;
        q_out->k  = H;
        return Status::Ok();
    }
    // NVFP4 linear stem -> rank-local block (Rows: output rows split; Cols: K split; Rep: whole).
    Status load_lin(CudaStream& s, const std::string& stem, uint32_t N, uint32_t K, Shard sh, Lin* out) {
        const mg_df_detail::StLoc* lw = find(stem + ".weight");
        const mg_df_detail::StLoc* ls = find(stem + ".weight_scale");
        const mg_df_detail::StLoc* l2 = find(stem + ".weight_scale_2");
        if (lw == nullptr || ls == nullptr || l2 == nullptr) return fmt_err("internal: NVFP4 '" + stem + "' not located");
        float s2 = 0.0f;
        MDF_TRY(read_at(*l2, 0u, 4u, &s2));
        if (!std::isfinite(s2) || !(s2 > 0.0f)) return fmt_err(stem + ".weight_scale_2 must be finite and > 0");
        const uint64_t rb = K / 2u, sb = K / 16u;
        std::vector<uint8_t> d, sc;
        uint32_t             n = N, k = K;
        if (sh == Shard::Rep || W == 1u) {
            d.resize(uint64_t(N) * rb);
            sc.resize(uint64_t(N) * sb);
            MDF_TRY(read_at(*lw, 0u, d.size(), d.data()));
            MDF_TRY(read_at(*ls, 0u, sc.size(), sc.data()));
        } else if (sh == Shard::Rows) {
            n = N / W;
            const uint64_t r0 = uint64_t(rank) * n;
            d.resize(uint64_t(n) * rb);
            sc.resize(uint64_t(n) * sb);
            MDF_TRY(read_at(*lw, r0 * rb, d.size(), d.data()));
            MDF_TRY(read_at(*ls, r0 * sb, sc.size(), sc.data()));
        } else {
            k = K / W;
            const uint64_t c0 = uint64_t(rank) * k;
            std::vector<uint8_t> full(uint64_t(N) * rb);
            MDF_TRY(read_at(*lw, 0u, full.size(), full.data()));
            d.resize(uint64_t(N) * (k / 2u));
            mg_gather_byte_cols(full.data(), N, rb, c0 / 2u, k / 2u, d.data());
            full.assign(uint64_t(N) * sb, 0u);
            MDF_TRY(read_at(*ls, 0u, full.size(), full.data()));
            sc.resize(uint64_t(N) * (k / 16u));
            mg_gather_byte_cols(full.data(), N, sb, c0 / 16u, k / 16u, sc.data());
        }
        MDF_TRY(upload(s, d.data(), d.size(), &out->data));
        MDF_TRY(upload(s, sc.data(), sc.size(), &out->scales));
        out->s2 = s2;
        out->n  = n;
        out->k  = k;
        return Status::Ok();
    }

    Status load(CudaStream& s, const std::string& path) {
        namespace fs = std::filesystem;
        graphs  = opt.enable_cuda_graphs && !mg_df_detail::env_flag_disables(std::getenv(kMgDfNoGraphsEnv));
        suffix  = !mg_df_detail::env_flag_disables(std::getenv(kMgDfNoSuffixEnv));
        use_mma = !mg_df_detail::env_flag_disables(std::getenv(kMgDfNoMmaEnv));
        w4a16   = use_mma && !mg_df_detail::env_flag_disables(std::getenv(kn::kMgNoW4a16MmaEnv));
        fused   = w4a16 && !mg_df_detail::env_flag_disables(std::getenv(kMgDfNoFusedEnv));
        fused_head = w4a16 && !mg_df_detail::env_flag_disables(std::getenv(kMgDfNoFusedHeadEnv));
        bf16_ar = opt.tp_size > 1u && !mg_df_detail::env_flag_disables(std::getenv(kMgDfNoBf16ArEnv));
        // Wave G6a (gate / up eligibility re-checked once the weights are resident).
        df_w4f     = w4a16 && !mg_df_detail::env_flag_disables(std::getenv(kMgDfNoW4fEnv));
        df_w4f_lin = df_w4f && env_flag_enables(std::getenv(kMgDfW4fLinearEnv));
        // Wave F3 / G10 flags (eligibility re-checked once the weights are resident).
        // W4A4 body / head are default ON (Wave G10 verified 89.80 tok/s BetterBench with bt2/ht2);
        // explicit STATOR_MG_DF_MXF4_{BODY,HEAD}=0 or kill switch STATOR_NO_MG_DF_MXF4_{BODY,HEAD}=1 disables them.
        const char* be            = std::getenv(kMgDfMxf4BodyEnv);
        const bool  body_off      = (be != nullptr && be[0] == '0' && be[1] == '\0');
        const char* he            = std::getenv(kMgDfMxf4HeadEnv);
        const bool  head_off      = (he != nullptr && he[0] == '0' && he[1] == '\0');
        const bool want_mxf4_body = w4a16 && !body_off &&
                                    !mg_df_detail::env_flag_disables(std::getenv(kn::kMgNoDfMxf4BodyEnv)) &&
                                    kn::mg_df_mxf4_device_ok();
        const bool want_mxf4_head = w4a16 && !head_off &&
                                    !mg_df_detail::env_flag_disables(std::getenv(kn::kMgNoDfMxf4HeadEnv)) &&
                                    kn::mg_df_mxf4_device_ok();
        df_kp_nvfp4   = !mg_df_detail::env_flag_disables(std::getenv(kn::kMgNoDfKpNvfp4Env));
        const bool want_g11_conv0_quant = !mg_df_detail::env_flag_disables(std::getenv(kn::kMgNoG11DfConv0QuantEnv));
        df_g13_t2_cfg = !mg_df_detail::env_flag_disables(std::getenv(kn::kMgNoG13DfT2CfgEnv));
        const bool want_g13_conv1_quant = !mg_df_detail::env_flag_disables(std::getenv(kn::kMgNoG13DfConv1QuantEnv));
        {
            const char* tv = std::getenv(kn::kMgDfMxf4TermsEnv);
            df_mxf4_terms  = (tv != nullptr && tv[0] == '1' && tv[1] == '\0') ? 1u : 2u;
            const char* hv = std::getenv(kMgDfMxf4HeadTermsEnv);
            df_mxf4_head_terms = (hv != nullptr && hv[0] == '1' && hv[1] == '\0') ? 1u : 2u;
        }
        suffix_max_k = mg_df_detail::parse_suffix_max_k(std::getenv(kMgDfSuffixMaxKEnv));
        inst    = g_next_inst.fetch_add(1u, std::memory_order_relaxed);
        if (inst > 0xffu) graphs = false;  // key space exhausted: a stale-graph collision must be impossible
        W       = opt.tp_size;
        rank    = opt.tp_rank;
        if (W != 1u && W != 2u) return bad("tp_size must be 1 or 2");
        if (rank >= W) return bad("tp_rank out of range");
        if (W > 1u && opt.comm == nullptr) return bad("TP = 2 needs a CollectiveBackend");
        if (opt.num_slots == 0u || opt.num_slots > 4096u) return bad("num_slots must be in 1..4096");

        // ---- locate config.json + *.safetensors ----
        std::error_code       ec;
        const fs::path        pp(path);
        fs::path              dir;
        std::vector<fs::path> wfiles;
        if (fs::is_directory(pp, ec)) {
            dir = pp;
            for (const fs::directory_entry& e : fs::directory_iterator(pp, ec)) {
                if (e.is_regular_file(ec) && e.path().extension() == ".safetensors") wfiles.push_back(e.path());
            }
            std::sort(wfiles.begin(), wfiles.end());
        } else if (fs::is_regular_file(pp, ec) && pp.extension() == ".safetensors") {
            dir = pp.parent_path();
            wfiles.push_back(pp);
        } else {
            return err(ErrorCode::IoError, "no drafter directory / .safetensors file at: " + path);
        }
        if (wfiles.empty()) return err(ErrorCode::IoError, "no *.safetensors in " + dir.string());
        const fs::path cfgp = dir / "config.json";
        {
            FdGuard fd(::open(cfgp.c_str(), O_RDONLY));
            if (fd.fd < 0) return err(ErrorCode::IoError, "cannot open " + cfgp.string());
            const off_t sz = ::lseek(fd.fd, 0, SEEK_END);
            if (sz <= 0 || uint64_t(sz) > kMaxConfigBytes) return fmt_err("config.json empty or too large");
            std::string text(static_cast<size_t>(sz), '\0');
            if (!pread_exact(fd.fd, text.data(), uint64_t(sz), 0)) return err(ErrorCode::IoError, "cannot read config.json");
            MDF_TRY(mg_df_detail::parse_config_json(text, &cfg));
        }

        // ---- geometry vs target / TP ----
        V = tgt.vocab_size;
        if (V == 0u || tgt.embed_w == nullptr || tgt.embed_s == nullptr || tgt.lm_w == nullptr || tgt.lm_s == nullptr ||
            tgt.taps == nullptr || tgt.taps_rows == 0u || tgt.vocab_local == 0u)
            return bad("incomplete target views");
        if (cfg.hidden_size != tgt.hidden_size) return bad("hidden_size mismatch with the target");
        if (cfg.vocab_size != V) return bad("vocab_size mismatch with the target");
        if (uint32_t(cfg.mask_token_id) >= V) return bad("mask_token_id outside the target vocab");
        if (cfg.is_causal) return err(ErrorCode::Unsupported, "causal DFlash-2 blocks are not supported (contract: non-causal)");
        H    = cfg.hidden_size;
        B    = cfg.block_size;
        Hr   = B - 1u;
        T    = static_cast<uint32_t>(cfg.target_layer_ids.size());
        G    = H / cfg.conv_group_size;
        kp_n = 2u * cfg.conv_kernel_size * G;
        if (cfg.num_q_heads % W != 0u || cfg.num_kv_heads % W != 0u || cfg.intermediate_size % W != 0u ||
            ((cfg.intermediate_size / W) % 16u) != 0u || ((cfg.num_q_heads / W) * cfg.head_dim) % 16u != 0u)
            return bad("drafter geometry is not shardable over tp_size");
        if (H > kn::kMgMaxNormDim) return err(ErrorCode::Unsupported, "hidden_size exceeds the norm kernel limit");
        if ((kp_n % 16u) != 0u) return err(ErrorCode::Unsupported, "kernel projection rows must be % 16");
        df_kp_nvfp4 = df_kp_nvfp4 && H % 32u == 0u;  // NVFP4 linear (W4A16 MMA needs K % 32; W4A4 re-checked below)
        Hql  = cfg.num_q_heads / W;
        Hkvl = cfg.num_kv_heads / W;
        QDl  = Hql * cfg.head_dim;
        KVl  = Hkvl * cfg.head_dim;
        Il   = cfg.intermediate_size / W;
        odt  = (W > 1u && !bf16_ar) ? DType::F32 : DType::BF16;
        sm_scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(cfg.head_dim)));

        // ---- prefill-ingest plan (fixed for the drafter's lifetime; identical on both ranks for identical env) ----
        // fc K-shard: K_local = T H / 2 must be a whole MXF4 k-tile multiple (=> also % 32 for the W4A16 MMA) and the
        // rank's taps column slice 16-byte aligned with a % 8 row stride (5 x 6656: K_local = 16640 = 260 x 64).
        const uint32_t TH = T * H;
        shard_fc = W == 2u && w4a16 && !mg_df_detail::env_flag_disables(std::getenv(kMgDfNoShardFcEnv)) &&
                   TH % (2u * kn::kMgMxf4KAlign) == 0u && TH % 8u == 0u &&
                   (reinterpret_cast<uintptr_t>(tgt.taps) & 15u) == 0u;
        fc_col0 = shard_fc ? rank * (TH / W) : 0u;
        const uint32_t fck = shard_fc ? TH / W : TH;
        // Batched MXF4 ingest: weight / activation eligibility is re-checked after the weights are resident.
        const bool want_mxf4 = !mg_df_detail::env_flag_disables(std::getenv(kMgDfNoMxf4IngestEnv)) &&
                               kn::mg_nvfp4_prefill_mxf4_enabled() && kn::mg_nvfp4_prefill_mxf4_device_ok() &&
                               kn::mg_mxf4_norm_quant_k_ok(H) && fck % kn::kMgMxf4KAlign == 0u &&
                               fck <= kn::kMgMxf4MaxK && kn::mg_nvfp4_prefill_mxf4_x_eligible(tgt.taps + fc_col0, fck, TH);
        const DType    fc_dt     = shard_fc ? odt : DType::BF16;  // fc output tile dtype (BF16 at W = 1)
        const uint64_t ing_bytes = want_mxf4 ? kn::mg_nvfp4_prefill_mxf4_scratch_bytes(kMgDfIngestTile, std::max(fck, H),
                                                                                        kMgDfIngestTerms) +
                                                   uint64_t(kMgDfIngestTile) * H * (fc_dt == DType::F32 ? 4u : 2u) +
                                                   2u * uint64_t(kMgDfIngestTile) * KVl * 2u
                                             : 0u;

        // ---- safetensors headers ----
        std::vector<std::string> headers;
        std::vector<uint64_t>    doff, dbytes;
        for (const fs::path& wp : wfiles) {
            FdGuard fd(::open(wp.c_str(), O_RDONLY));
            if (fd.fd < 0) return err(ErrorCode::IoError, "cannot open " + wp.string());
            const off_t fsz = ::lseek(fd.fd, 0, SEEK_END);
            if (fsz < 8) return fmt_err("safetensors file too small: " + wp.string());
            uint8_t prefix[8] = {};
            if (!pread_exact(fd.fd, prefix, 8u, 0u)) return err(ErrorCode::IoError, "cannot read the safetensors prefix");
            uint64_t hlen = 0;
            MDF_TRY(mg_df_detail::parse_st_prefix(prefix, uint64_t(fsz), &hlen));
            std::string header(static_cast<size_t>(hlen), '\0');
            if (!pread_exact(fd.fd, header.data(), hlen, 8u)) return err(ErrorCode::IoError, "cannot read the safetensors header");
            headers.push_back(std::move(header));
            doff.push_back(8u + hlen);
            dbytes.push_back(uint64_t(fsz) - 8u - hlen);
            files.push_back(std::move(fd));
        }
        specs = mg_df_detail::expected_tensors(cfg, V);
        MDF_TRY(mg_df_detail::validate_st_headers(headers, doff, dbytes, specs, &locs));

        // ---- budget: weights (upper bound) + KV rings + workspace ----
        uint64_t est = 0;
        for (const auto& l : locs) est += l.bytes;
        plane_bytes = uint64_t(kMgDfRingCap) * KVl * 2u;
        slot_bytes  = uint64_t(cfg.num_layers) * 2u * plane_bytes;
        est += slot_bytes * opt.num_slots + (64ull << 20) + ing_bytes;
        // Wave D3a SVD lm_head screen: resident W_proj (FP8 [Vl, S]) + row scales + basis P (BF16 [S, H]) + the bounded
        // build temporaries (freed before load returns). Its exact rescore needs H % 32 == 0 and a 16-byte aligned
        // lm_head shard (the launcher's Unsupported conditions) — checked here so the captured body never falls back.
        const bool     want_screen = kn::mg_df_head_screen_enabled() && H % 32u == 0u &&
                                 (reinterpret_cast<uintptr_t>(tgt.lm_w) & 15u) == 0u;
        const uint32_t screen_S    = want_screen ? kn::mg_df_screen_rank_from_env() : 0u;
        if (want_screen) {
            est += uint64_t(tgt.vocab_local) * (screen_S + 4u) + uint64_t(screen_S) * H * 2u + kn::kMgDfScreenBuildTempMax;
        }
        batch_propose_on =
            W == 1u && opt.num_slots >= 2u && !mg_df_detail::env_flag_disables(std::getenv(kMgNoR2BatchDraftEnv));
        if (batch_propose_on) {
            const uint64_t br  = uint64_t(kBatchMax) * B;
            const uint64_t bhr = uint64_t(kBatchMax) * Hr;
            est += br * (uint64_t(H) * 12u + uint64_t(kp_n) * 2u + uint64_t(QDl) * 6u + uint64_t(KVl) * 4u +
                         uint64_t(Il) * 4u) +
                   kn::mg_nvfp4_prefill_mxf4_scratch_bytes(uint32_t(br), std::max({H, QDl, Il}),
                                                           kn::kMgMxf4MaxTerms) +
                   (want_screen ? 0ull : bhr * uint64_t(tgt.vocab_local) * 4u) + (4ull << 20);
        }
        MDF_TRY(OomGuard::check_budget(est, OomGuard::recommended_os_reserve_bytes(), "muse_glimmer dflash drafter"));

        // ---- weights ----
        const uint32_t I = cfg.intermediate_size, qd = cfg.num_q_heads * cfg.head_dim, kvd = cfg.num_kv_heads * cfg.head_dim;
        MDF_TRY(load_lin(s, "fc", H, TH, shard_fc ? Shard::Cols : Shard::Rep, &fc));
        if (shard_fc && !kn::mg_nvfp4_w4a16_r16_mma_eligible(tgt.taps + fc_col0, fc.w(), TH))
            return err(ErrorCode::Unsupported, "K-sharded fc is not W4A16-MMA eligible (set STATOR_NO_MG_DF_SHARD_FC=1)");
        MDF_TRY(load_bf16(s, "hidden_norm.weight", uint64_t(H) * 2u, &hidden_norm));
        MDF_TRY(load_bf16(s, "norm.weight", uint64_t(H) * 2u, &final_norm));
        MDF_TRY(load_bf16(s, "candidate_selector.hidden_projection.weight", uint64_t(cfg.selector_rank) * H * 2u, &sel_proj));
        MDF_TRY(load_bf16(s, "candidate_selector.predecessor_codebook", uint64_t(V) * cfg.selector_rank * 2u, &pred_cb));
        MDF_TRY(load_bf16(s, "candidate_selector.successor_codebook", uint64_t(V) * cfg.selector_rank * 2u, &succ_cb));
        layers.assign(cfg.num_layers, Layer{});
        for (uint32_t l = 0; l < cfg.num_layers; ++l) {
            Layer&            L = layers[l];
            const std::string p = "layers." + std::to_string(l) + ".";
            MDF_TRY(load_bf16(s, p + "input_layernorm.weight", uint64_t(H) * 2u, &L.ln1));
            MDF_TRY(load_bf16(s, p + "post_attention_layernorm.weight", uint64_t(H) * 2u, &L.ln2));
            MDF_TRY(load_bf16(s, p + "self_attn.q_norm.weight", uint64_t(cfg.head_dim) * 2u, &L.q_norm));
            MDF_TRY(load_bf16(s, p + "self_attn.k_norm.weight", uint64_t(cfg.head_dim) * 2u, &L.k_norm));
            MDF_TRY(load_lin(s, p + "self_attn.q_proj", qd, H, Shard::Rows, &L.q));
            MDF_TRY(load_lin(s, p + "self_attn.k_proj", kvd, H, Shard::Rows, &L.k));
            MDF_TRY(load_lin(s, p + "self_attn.v_proj", kvd, H, Shard::Rows, &L.v));
            MDF_TRY(load_lin(s, p + "self_attn.o_proj", H, qd, Shard::Cols, &L.o));
            MDF_TRY(load_lin(s, p + "mlp.gate_proj", I, H, Shard::Rows, &L.gate));
            MDF_TRY(load_lin(s, p + "mlp.up_proj", I, H, Shard::Rows, &L.up));
            MDF_TRY(load_lin(s, p + "mlp.down_proj", H, I, Shard::Cols, &L.down));
            const uint64_t base_b = 2u * uint64_t(cfg.conv_kernel_size) * H * 2u;
            MDF_TRY(load_bf16(s, p + "attention_conv.base_kernel", base_b, &L.a_base));
            MDF_TRY(load_kp(s, p + "attention_conv.kernel_projection.weight", &L.a_kp, &L.a_kpq));
            MDF_TRY(load_bf16(s, p + "mlp_conv.base_kernel", base_b, &L.m_base));
            MDF_TRY(load_kp(s, p + "mlp_conv.kernel_projection.weight", &L.m_kp, &L.m_kpq));
        }
        files.clear();
        specs.clear();
        locs.clear();

        // ---- workspace ----
        const uint64_t Bu = B, hb = uint64_t(H) * 2u;
        MDF_TRY(alloc(Bu * hb, &x));
        MDF_TRY(alloc(Bu * hb, &nrm));
        MDF_TRY(alloc(Bu * hb, &cr));
        MDF_TRY(alloc(Bu * kp_n * 2u, &dr));
        MDF_TRY(alloc(Bu * QDl * 2u, &q));
        MDF_TRY(alloc(Bu * KVl * 2u, &k));
        MDF_TRY(alloc(Bu * KVl * 2u, &v));
        MDF_TRY(alloc(Bu * QDl * 2u, &qr));
        MDF_TRY(alloc(Bu * QDl * 2u, &attn));
        // o also holds the F32 partials of a K-sharded fc chunk (up to kMgDfChunkRows rows, block_size may be smaller).
        MDF_TRY(alloc(std::max<uint64_t>(Bu, kMgDfChunkRows) * H * 4u, &o));
        MDF_TRY(alloc(Bu * Il * 2u, &g));
        MDF_TRY(alloc(Bu * Il * 2u, &u));
        MDF_TRY(alloc(Bu * hb, &hf));
        MDF_TRY(alloc(kn::mg_df_attn_partial_bytes(Hql, B), &partial));
        MDF_TRY(alloc(uint64_t(kMgDfChunkRows) * hb, &hc));
        // ---- fused-path eligibility (fixed for the drafter's lifetime: weights / workspace never move) ----
        if (fused) {
            const uint16_t* const cx = dptr<const uint16_t>(cr);
            const uint16_t* const ix = dptr<const uint16_t>(hc);
            for (const Layer& L : layers) {
                for (const Lin* li : {&L.q, &L.k, &L.v, &L.gate, &L.up}) {
                    fused = fused && kn::mg_nvfp4_w4a16_r16_mma_eligible(cx, li->w());
                }
                fused = fused && kn::mg_nvfp4_w4a16_r16_mma_eligible(ix, L.k.w()) &&
                        kn::mg_nvfp4_w4a16_r16_mma_eligible(ix, L.v.w());
            }
        }
        fused_mlp = fused && env_flag_enables(std::getenv(kMgDfFusedMlpEnv));
        // Wave G6a: the w4f gate / up / SwiGLU is bitwise == r16 gate -> r16 up -> mg_swiglu_exact only where lin()
        // itself takes the r16 MMA (w4a16 && r16-eligible on the body input view cr) and gate / up share (N, K).
        if (df_w4f) {
            const uint16_t* const cx = dptr<const uint16_t>(cr);
            for (const Layer& L : layers) {
                df_w4f = df_w4f && L.gate.n == L.up.n && L.gate.k == L.up.k &&
                         kn::mg_nvfp4_w4a16_r16_mma_eligible(cx, L.gate.w()) &&
                         kn::mg_nvfp4_w4a16_r16_mma_eligible(cx, L.up.w());
            }
        }
        if (fused_head) fused_head = kn::mg_nvfp4_w4a16_r16_mma_eligible(dptr<const uint16_t>(hf, hb), lm_weight());
        // ---- Wave F3: native W4A4 body / head / ingest chunks (every weight checked ONCE; never re-decided) ----
        df_mxf4_body = want_mxf4_body;
        for (const Layer& L : layers) {
            for (const Lin* li : {&L.q, &L.k, &L.v, &L.o, &L.gate, &L.up, &L.down})
                df_mxf4_body = df_mxf4_body && kn::mg_df_mxf4_w_eligible(li->w());
            if (df_kp_nvfp4)
                df_mxf4_body = df_mxf4_body && kn::mg_df_mxf4_w_eligible(L.a_kpq.w()) && kn::mg_df_mxf4_w_eligible(L.m_kpq.w());
        }
        // Head: independent of the body (a W4A16 body + W4A4 head is the intended split). The quant reads the final-
        // normed draft rows hf[1 .. Hr] ([Hr, H] BF16, k = H, ldx = H).
        df_mxf4_head  = want_mxf4_head && Hr >= 1u && Hr <= kn::kMgDfMxf4Rows &&
                       kn::mg_df_mxf4_w_eligible(lm_weight()) && kn::mg_df_mxf4_x_eligible(dptr<const uint16_t>(hf, hb), H);
        df_mxf4_chunk = df_mxf4_body && !mg_df_detail::env_flag_disables(std::getenv(kMgDfNoMxf4IngestEnv)) &&
                        kn::mg_df_mxf4_w_eligible(fc.w()) && fc.k == fck &&
                        kn::mg_df_mxf4_x_eligible(tgt.taps + fc_col0, fc.k, TH);
        if (!df_mxf4_body) df_mxf4_terms = 0u;
        if (!df_mxf4_head) df_mxf4_head_terms = 0u;
        df_g11_conv0_quant = want_g11_conv0_quant && df_mxf4_body && df_kp_nvfp4 && H >= kn::kMgDfMxf4KAlign &&
                             H % kn::kMgDfMxf4KAlign == 0u && H <= kn::kMgDfMxf4ConvMaxH &&
                             (cfg.conv_kernel_size == 1u || cfg.conv_kernel_size == 2u) &&
                             cfg.conv_group_size != 0u && H % cfg.conv_group_size == 0u;
        df_g13_conv1_quant = want_g13_conv1_quant && df_mxf4_body && H >= kn::kMgDfMxf4KAlign &&
                             H % kn::kMgDfMxf4KAlign == 0u && H <= kn::kMgDfMxf4ConvMaxH &&
                             (cfg.conv_kernel_size == 1u || cfg.conv_kernel_size == 2u) &&
                             cfg.conv_group_size != 0u && H % cfg.conv_group_size == 0u;
        // ONE scratch shared by every quant (stream-ordered): max(body layout, head layout).
        uint64_t mxf4_bytes = 0;
        if (df_mxf4_body) {
            const uint32_t scr_k = std::max({H, QDl, Il, df_mxf4_chunk ? fc.k : 0u});
            mxf4_bytes = kn::mg_df_mxf4_scratch_bytes(scr_k, kn::kMgDfMxf4MaxTerms);
        }
        if (df_mxf4_head) mxf4_bytes = std::max(mxf4_bytes, kn::mg_df_mxf4_scratch_bytes(H, df_mxf4_head_terms));
        if (mxf4_bytes != 0u) MDF_TRY(alloc(mxf4_bytes, &mxf4_scr));
        uint64_t top_need = fused_head ? kn::mg_df_lm_head_top16_scratch_bytes(Hr) : kn::mg_df_top16_scratch_bytes(Hr);
        if (df_mxf4_head) top_need = std::max(top_need, kn::mg_df_lm_head_top16_scratch_bytes(Hr));
        if (batch_propose_on) top_need = std::max(top_need, kn::mg_df_top16_scratch_bytes(Hr));
        if (fused_head) {
            MDF_TRY(alloc(top_need, &top_scr));  // no [Hr, V_local] logits buffer
        } else {
            MDF_TRY(alloc(uint64_t(Hr) * tgt.vocab_local * 4u, &logits));
            MDF_TRY(alloc(top_need, &top_scr));
        }
        MDF_TRY(alloc(uint64_t(Hr) * kMgDfTopK * 4u, &top_ids));
        MDF_TRY(alloc(uint64_t(Hr) * kMgDfTopK * 4u, &top_vals));
        MDF_TRY(alloc(uint64_t(Hr) * kMgDfTopK * 8u, &tp_send));
        MDF_TRY(alloc(uint64_t(W) * Hr * kMgDfTopK * 8u, &tp_recv));
        MDF_TRY(alloc(uint64_t(Hr) * cfg.selector_rank * 4u, &hp));
        MDF_TRY(alloc(uint64_t(kn::kMgDfPackInts) * 4u, &pack));
        MDF_TRY(alloc(sizeof(kn::MgDfStepParamsDev), &params));
        // ---- Wave D (latched ONCE; the captured body never re-decides) ----
        // D3b fused conv / norm. Side-1 conv + RMSNorm: conv_k in {1, 2}, H % conv_g == 0 (H <= kMgMaxNormDim checked
        // above). kp + side-0 conv additionally needs the fusable kp shape. Launchers still fall back on Unsupported.
        const uint32_t Kc = cfg.conv_kernel_size, Cg = cfg.conv_group_size;
        df_fused_conv = !mg_df_detail::env_flag_disables(std::getenv(kn::kMgNoDfFusedConvEnv)) && (Kc == 1u || Kc == 2u) &&
                        Cg != 0u && H % Cg == 0u;
        df_kp_conv    = df_fused_conv && kn::mg_df_kp_conv_fusable(B, H, kp_n, Kc, Cg);
        // D2 best-first tree: the selector takes k_draft <= 15 and sel_rank <= 256.
        df_smart_tree = opt.smart_tree && mg_smart_tree_enabled() && Hr >= 1u && Hr <= kn::kMgDfTreeMaxDepth &&
                        cfg.selector_rank >= 1u && cfg.selector_rank <= 256u;
        // Node budget (Wave E-A): anchor + full greedy main chain first, off-chain branches with the rest. Wave E-C:
        // STATOR_MG_TREE_NODES now ranges up to 64 (comb64 verify rows) but the selector / MgDfTreePackDev hold 32.
        df_tree_nodes = std::min(mg_tree_nodes_from_env(), kn::kMgDfTreeMaxNodes);
        if (df_smart_tree) MDF_TRY(alloc(sizeof(kn::MgDfTreePackDev), &tree_pack));
        // D3a SVD head screen (per rank, over this rank's shard; NOT capturable => built here). Any failure (build
        // Unsupported / OOM, scratch allocation) falls back cleanly to the full-shard top-16 path allocated above.
        if (want_screen) {
            const uint32_t sm = kn::mg_df_screen_m_from_env();
            Status         ss = screen_S <= H ? kn::mg_df_head_screen_build(cs(s), dev->cublaslt_handle(), lm_weight(),
                                                                            screen_S, &head_screen)
                                              : bad("screen rank exceeds hidden_size");
            if (ss.ok() && !head_screen.valid()) ss = err(ErrorCode::Unsupported, "screen build returned an empty screen");
            if (ss.ok()) ss = alloc(kn::mg_df_head_screen_scratch_bytes(Hr, screen_S, sm), &screen_scr);
            if (ss.ok()) {
                df_head_screen = true;
                screen_M       = sm;
                dev_bytes += uint64_t(head_screen.vocab_local) * (head_screen.rank_S + 4u) +
                             uint64_t(head_screen.rank_S) * head_screen.d_model * 2u;
            } else {
                std::fprintf(stderr, "[muse_glimmer dflash] rank %u: lm_head screen disabled (%s); full top-16 head\n",
                             rank, ss.message.c_str());
                head_screen.free();  // screen_scr is the last fallible step: never allocated on this path
            }
        }
        // ---- batched MXF4 ingest: every weight / view eligible (checked ONCE; the call path never re-decides) ----
        df_mxf4 = want_mxf4 && kn::mg_nvfp4_prefill_mxf4_eligible(fc.w()) && fc.k == fck;
        for (const Layer& L : layers) {
            df_mxf4 = df_mxf4 && kn::mg_nvfp4_prefill_mxf4_eligible(L.k.w()) && kn::mg_nvfp4_prefill_mxf4_eligible(L.v.w());
        }
        ing_tile = df_mxf4 ? kMgDfIngestTile : 0u;
        if (df_mxf4) {
            MDF_TRY(alloc(kn::mg_nvfp4_prefill_mxf4_scratch_bytes(ing_tile, std::max(fc.k, H), kMgDfIngestTerms),
                          &ing_scr));
            MDF_TRY(alloc(uint64_t(ing_tile) * H * (fc_dt == DType::F32 ? 4u : 2u), &ing_x));
        }
        const uint64_t kv_rows = std::max<uint64_t>(kMgDfChunkRows, ing_tile);
        MDF_TRY(alloc(kv_rows * KVl * 2u, &kc));
        MDF_TRY(alloc(kv_rows * KVl * 2u, &vc));
        if (shard_fc && !bf16_ar) {
            MDF_TRY(alloc(uint64_t(kMgDfChunkRows) * hb, &fc_zero));
            MDF_TRY(s.memset_async(fc_zero.view(0, uint64_t(kMgDfChunkRows) * hb), 0, uint64_t(kMgDfChunkRows) * hb));
        }
        float inv[64] = {};
        kn::mg_rope_inv_freq_host(cfg.rope_theta, cfg.head_dim, inv);
        MDF_TRY(upload(s, inv, sizeof(inv), &inv_freq));
        MDF_TRY(dev->alloc_device(slot_bytes * opt.num_slots, 4096u, &kv_slab));
        dev_bytes += kv_slab.size;
        MDF_TRY(s.memset_async(kv_slab.view(0, slot_bytes * opt.num_slots), 0, slot_bytes * opt.num_slots));
        MDF_TRY(s.memset_async(params.view(0, sizeof(kn::MgDfStepParamsDev)), 0, sizeof(kn::MgDfStepParamsDev)));
        MDF_TRY(dev->alloc_pinned_mapped(kPinBytes, &pin));
        std::memset(pin.host_ptr, 0, kPinBytes);
        if (batch_propose_on) {
            MDF_TRY(dev->alloc_pinned_mapped(kBatchPinBytes, &pin_batch));
            std::memset(pin_batch.host_ptr, 0, kBatchPinBytes);
            const uint32_t br = kBatchMax * B;
            bool mxf4_w_ok = df_mxf4_body && br <= kn::kMgVerifyMxf4MaxRows &&
                             H >= kn::kMgMxf4KAlign && (H % kn::kMgMxf4KAlign) == 0u &&
                             QDl >= kn::kMgMxf4KAlign && (QDl % kn::kMgMxf4KAlign) == 0u &&
                             Il >= kn::kMgMxf4KAlign && (Il % kn::kMgMxf4KAlign) == 0u &&
                             kn::mg_nvfp4_prefill_mxf4_device_ok();
            for (const Layer& L : layers) {
                for (const Lin* li : {&L.q, &L.k, &L.v, &L.o, &L.gate, &L.up, &L.down}) {
                    mxf4_w_ok = mxf4_w_ok && kn::mg_nvfp4_prefill_mxf4_eligible(li->w());
                }
                mxf4_w_ok = mxf4_w_ok && L.gate.n == L.up.n && L.gate.k == L.up.k;
                if (df_kp_nvfp4) {
                    mxf4_w_ok = mxf4_w_ok && kn::mg_nvfp4_prefill_mxf4_eligible(L.a_kpq.w()) &&
                                kn::mg_nvfp4_prefill_mxf4_eligible(L.m_kpq.w());
                }
            }
            bool w4a16_w_ok = !mxf4_w_ok && w4a16 && br <= kn::kMgW4fPassRows;
            for (const Layer& L : layers) {
                for (const Lin* li : {&L.q, &L.k, &L.v, &L.o, &L.gate, &L.up, &L.down}) {
                    w4a16_w_ok = w4a16_w_ok && kn::mg_nvfp4_w4a16_r16_mma_eligible(dptr<const uint16_t>(cr), li->w());
                }
                if (df_kp_nvfp4) {
                    w4a16_w_ok = w4a16_w_ok &&
                                 kn::mg_nvfp4_w4a16_r16_mma_eligible(dptr<const uint16_t>(nrm), L.a_kpq.w()) &&
                                 kn::mg_nvfp4_w4a16_r16_mma_eligible(dptr<const uint16_t>(nrm), L.m_kpq.w());
                }
            }
            batch_mxf4_ok      = mxf4_w_ok;
            batch_w4a16_ok     = w4a16_w_ok;
            batch_sweep_on     = batch_mxf4_ok || batch_w4a16_ok;
            batch_mxf4_head_ok = batch_sweep_on && df_mxf4_head && !df_head_screen &&
                                 kBatchMax * Hr <= kn::kMgVerifyMxf4MaxRows &&
                                 kn::mg_nvfp4_prefill_mxf4_eligible(lm_weight());
            if (batch_sweep_on) {
                const uint64_t bru  = br;
                const uint64_t bhru = uint64_t(kBatchMax) * Hr;
                MDF_TRY(alloc(bru * hb, &bx));
                MDF_TRY(alloc(bru * hb, &bnrm));
                MDF_TRY(alloc(bru * hb, &bcr));
                MDF_TRY(alloc(bru * kp_n * 2u, &bdr));
                MDF_TRY(alloc(bru * QDl * 2u, &bq));
                MDF_TRY(alloc(bru * KVl * 2u, &bk));
                MDF_TRY(alloc(bru * KVl * 2u, &bv));
                MDF_TRY(alloc(bru * QDl * 2u, &bqr));
                MDF_TRY(alloc(bru * QDl * 2u, &battn));
                MDF_TRY(alloc(bru * hb, &bo));
                MDF_TRY(alloc(bru * Il * 2u, &bg));
                if (!batch_mxf4_ok && !df_w4f) MDF_TRY(alloc(bru * Il * 2u, &bu));
                MDF_TRY(alloc(bru * hb, &bhf));
                MDF_TRY(alloc(bhru * hb, &bhd));
                if (batch_mxf4_ok || batch_mxf4_head_ok) {
                    MDF_TRY(alloc(kn::mg_nvfp4_prefill_mxf4_scratch_bytes(br, std::max({H, QDl, Il}),
                                                                          kn::kMgMxf4MaxTerms),
                                  &b_mxf4));
                }
                if (!df_head_screen) {
                    MDF_TRY(alloc(bhru * tgt.vocab_local * 4u, &b_logits));
                }
                MDF_TRY(alloc(bhru * kMgDfTopK * 4u, &b_top_ids));
                MDF_TRY(alloc(bhru * kMgDfTopK * 4u, &b_top_vals));
                MDF_TRY(alloc(uint64_t(kBatchMax) * kBatchPackStride, &b_pack));
                if (df_smart_tree) MDF_TRY(alloc(uint64_t(kBatchMax) * kBatchTreePackStride, &b_tree_pack));
                MDF_TRY(alloc(sizeof(BatchProposeIn), &b_params));
                MDF_TRY(s.memset_async(b_params.view(0, sizeof(BatchProposeIn)), 0, sizeof(BatchProposeIn)));
            }
        }
        MDF_TRY(s.synchronize());
        slots.assign(opt.num_slots, mg_df_detail::SlotKv{});
        warm.assign(opt.num_slots, 0u);
        return Status::Ok();
    }

    // ---------------------------------------------------------------------------------------------------------------
    // device flow
    // ---------------------------------------------------------------------------------------------------------------
    uint16_t* k_ring(uint32_t slot, uint32_t l) const {
        return dptr<uint16_t>(kv_slab, uint64_t(slot) * slot_bytes + uint64_t(l) * 2u * plane_bytes);
    }
    uint16_t* v_ring(uint32_t slot, uint32_t l) const {
        return dptr<uint16_t>(kv_slab, uint64_t(slot) * slot_bytes + (uint64_t(l) * 2u + 1u) * plane_bytes);
    }
    const kn::MgDfStepParamsDev* dparams() const { return dptr<const kn::MgDfStepParamsDev>(params); }

    // BF16 projection (conv kernel projections, selector hidden projection): warp MMA or the exact CUDA-core linear.
    Status proj(cudaStream_t s, const uint16_t* xin, const CudaBuffer& w, void* out, DType dt, uint32_t rows, uint32_t n) {
        if (use_mma) return kn::mg_dfm_linear_bf16_mma(s, xin, dptr<const uint16_t>(w), out, dt, rows, n, H);
        return kn::mg_df_linear_bf16_exact(s, xin, dptr<const uint16_t>(w), out, dt, rows, n, H);
    }
    // NVFP4 linear (rows <= 16): W4A16 warp MMA or the exact CUDA-core GEMV (w4a16 fixed at load, never per call).
    Status lin(cudaStream_t s, const uint16_t* xin, const kn::MgNvfp4Weight& w, void* out, DType dt, uint32_t rows) {
        return kn::mg_nvfp4_gemv_or_mma(s, xin, w, out, dt, rows, w4a16);
    }
    // Sum of the TP partials in `o` ([rows, H], odt): BF16 (default at TP = 2) or F32 (STATOR_NO_MG_BF16_AR=1).
    Status allreduce(CudaStream& s, uint32_t rows) {
        if (W == 1u) return Status::Ok();
        if (bf16_ar) return opt.comm->all_reduce_bf16(o.view(0, uint64_t(rows) * H * 2u), size_t(rows) * H, s);
        return opt.comm->all_reduce_f32(o.view(0, uint64_t(rows) * H * 4u), size_t(rows) * H, s);
    }
    // The target's (vocab-sharded) NVFP4 lm_head.
    kn::MgNvfp4Weight lm_weight() const noexcept {
        kn::MgNvfp4Weight lm{};
        lm.w            = tgt.lm_w;
        lm.s_block      = tgt.lm_s;
        lm.scalar_scale = tgt.lm_scale2;
        lm.n            = tgt.vocab_local;
        lm.k            = H;
        return lm;
    }
    // q|k|v (q_out == nullptr: k|v only, context ingest): one fused launch or the per-projection GEMVs.
    Status qkv(cudaStream_t s, const uint16_t* xin, const Layer& L, uint16_t* q_out, uint16_t* k_out, uint16_t* v_out,
               uint32_t rows) {
        if (fused) return kn::mg_df_qkv_w4a16_mma(s, xin, L.q.w(), q_out, L.k.w(), k_out, L.v.w(), v_out, rows);
        if (q_out != nullptr) MDF_TRY(lin(s, xin, L.q.w(), q_out, DType::BF16, rows));
        MDF_TRY(lin(s, xin, L.k.w(), k_out, DType::BF16, rows));
        return lin(s, xin, L.v.w(), v_out, DType::BF16, rows);
    }
    // silu(gate(x)) * up(x) -> out ([rows, Il] BF16); the unfused path uses `tmp` for up(x).
    Status gate_up(cudaStream_t s, const uint16_t* xin, const Layer& L, uint16_t* out, uint16_t* tmp, uint32_t rows) {
        if (fused_mlp) return kn::mg_df_gate_up_swiglu_w4a16_mma(s, xin, L.gate.w(), L.up.w(), out, rows);
        // G6a: ONE launch, BITWISE == the three below (tmp untouched). Unsupported (host validation, nothing enqueued)
        // => the unfused chain, which then takes the same per-weight kernel as before.
        if (df_w4f) {
            const Status st = kn::mg_nvfp4_gate_up_swiglu_w4a16_mma(s, xin, L.gate.w(), L.up.w(), out, rows);
            if (st.code != ErrorCode::Unsupported) return st;
        }
        MDF_TRY(lin(s, xin, L.gate.w(), out, DType::BF16, rows));
        MDF_TRY(lin(s, xin, L.up.w(), tmp, DType::BF16, rows));
        return kn::mg_swiglu_exact(s, out, tmp, out, rows, Il);
    }
    // kp = kernel_projection(nin) -> kp_out [rows, kp_n] (ALL taps: side 1 reads it later) and conv_out = side-0 dyn conv.
    // df_kp_conv: ONE launch, bitwise == the EXACT CUDA-core linear + conv (NOT the default warp-MMA projection: the
    // drafter's kp bits change deterministically). Unsupported (nothing enqueued) => the unfused pair.
    Status kp_conv0(cudaStream_t s, const uint16_t* nin, const CudaBuffer& kp_w, const CudaBuffer& base, uint16_t* kp_out,
                    uint16_t* conv_out, uint32_t rows) {
        if (df_kp_conv) {
            const Status st = kn::mg_df_kp_dyn_conv_side0_exact(s, nin, dptr<const uint16_t>(kp_w), dptr<const uint16_t>(base),
                                                                kp_out, conv_out, rows, H, kp_n, cfg.conv_kernel_size,
                                                                cfg.conv_group_size);
            if (st.code != ErrorCode::Unsupported) return st;
        }
        MDF_TRY(proj(s, nin, kp_w, kp_out, DType::BF16, rows, kp_n));
        return kn::mg_df_dyn_conv_exact(s, nin, DType::BF16, kp_out, dptr<const uint16_t>(base), conv_out, nullptr, rows, H,
                                        cfg.conv_kernel_size, cfg.conv_group_size, 0u);
    }
    // res += side-1 dyn conv(o (odt), kp) then norm_out = RMS(res, norm_w): ONE launch when df_fused_conv (bitwise ==
    // the unfused pair on every path). Unsupported => the unfused pair.
    Status conv1_norm(cudaStream_t s, const void* oin, const uint16_t* kp_in, const CudaBuffer& base, uint16_t* res,
                      const uint16_t* norm_w, uint16_t* norm_out, uint32_t rows) {
        const float eps = cfg.rms_norm_eps;
        if (df_fused_conv) {
            const Status st = kn::mg_df_dyn_conv_side1_rmsnorm_exact(s, oin, odt, kp_in, dptr<const uint16_t>(base), res,
                                                                     norm_w, norm_out, rows, H, cfg.conv_kernel_size,
                                                                     cfg.conv_group_size, eps);
            if (st.code != ErrorCode::Unsupported) return st;
        }
        MDF_TRY(kn::mg_df_dyn_conv_exact(s, oin, odt, kp_in, dptr<const uint16_t>(base), nullptr, res, rows, H,
                                         cfg.conv_kernel_size, cfg.conv_group_size, 1u));
        return kn::mg_rmsnorm_exact(s, res, norm_w, norm_out, rows, H, eps);
    }

    // ---- Wave F3 W4A4 wrappers: quantize the BF16 rows into mxf4_scr, then the mxf4nvf4 kernel. Eligibility was fixed
    // at load, so Unsupported (enqueued nothing, or only the harmless quant) only ever falls back to the W4A16 path.
    Status mq(cudaStream_t s, const uint16_t* xin, uint32_t rows, uint32_t k, uint32_t terms, kn::MgDfMxf4Act* a,
              uint32_t ldx = 0u) {
        return kn::mg_df_mxf4_quant(s, xin, rows, k, terms, dptr<void>(mxf4_scr), mxf4_scr.size, a, ldx);
    }
    // NVFP4 linear of the block body (o_proj, down, NVFP4 kp): W4A4 when df_mxf4_body, else lin().
    Status body_lin(cudaStream_t s, const uint16_t* xin, const kn::MgNvfp4Weight& w, void* out, DType dt, uint32_t rows) {
        if (df_mxf4_body) {
            kn::MgDfMxf4Act a{};
            Status          st = mq(s, xin, rows, w.k, df_mxf4_terms, &a);
            if (st.ok()) st = kn::mg_df_mxf4_linear(s, a, w, out, dt);
            if (st.code != ErrorCode::Unsupported) return st;
        }
        // G6a opt-in A/B: BITWISE == lin()'s r16 MMA. Unsupported (r16-ineligible weight / view, nothing enqueued) =>
        // lin(), which then takes the exact GEMV for that weight exactly as without the flag.
        if (df_w4f_lin) {
            const Status st = kn::mg_nvfp4_w4a16_single_mma(s, xin, w, out, dt, rows);
            if (st.code != ErrorCode::Unsupported) return st;
        }
        return lin(s, xin, w, out, dt, rows);
    }
    int body_cfg(uint32_t n_cols, uint32_t k, uint32_t terms, bool paired) const noexcept {
        if (!df_g13_t2_cfg && terms == 2u && !paired && (n_cols <= 3072u || k <= 2048u)) {
            return kn::mg_df_mxf4_auto_cfg(n_cols, k, 1u, paired);
        }
        return -1;
    }
    Status body_qkv(cudaStream_t s, const uint16_t* xin, const Layer& L, uint16_t* q_out, uint16_t* k_out,
                    uint16_t* v_out, uint32_t rows) {
        if (df_mxf4_body) {
            kn::MgDfMxf4Act a{};
            Status          st = mq(s, xin, rows, H, df_mxf4_terms, &a);
            if (st.ok())
                st = kn::mg_df_mxf4_qkv(s, a, L.q.w(), q_out, L.k.w(), k_out, L.v.w(), v_out,
                                        body_cfg(L.q.n + L.k.n + L.v.n, H, df_mxf4_terms, false));
            if (st.code != ErrorCode::Unsupported) return st;
        }
        return qkv(s, xin, L, q_out, k_out, v_out, rows);
    }
    Status body_gate_up(cudaStream_t s, const uint16_t* xin, const Layer& L, uint16_t* out, uint16_t* tmp, uint32_t rows) {
        if (df_mxf4_body) {
            kn::MgDfMxf4Act a{};
            Status          st = mq(s, xin, rows, H, df_mxf4_terms, &a);
            if (st.ok()) st = kn::mg_df_mxf4_gate_up_swiglu(s, a, L.gate.w(), L.up.w(), out);
            if (st.code != ErrorCode::Unsupported) return st;
        }
        return gate_up(s, xin, L, out, tmp, rows);
    }
    // kp projection + side-0 conv: BF16 kp => kp_conv0 (fused / unfused, unchanged); NVFP4 kp => NVFP4 linear (W4A4 or
    // W4A16 / exact GEMV) -> kp_out [rows, kp_n] BF16 (side 1 reads it later) -> mg_df_dyn_conv_exact side 0.
    Status kp_side0(cudaStream_t s, const uint16_t* nin, const CudaBuffer& kp_w, const Lin& kpq, const CudaBuffer& base,
                    uint16_t* kp_out, uint16_t* conv_out, uint32_t rows, const kn::MgDfMxf4Act* pre_act = nullptr) {
        if (!df_kp_nvfp4) return kp_conv0(s, nin, kp_w, base, kp_out, conv_out, rows);
        if (pre_act != nullptr) {
            const Status st = kn::mg_df_mxf4_linear(s, *pre_act, kpq.w(), kp_out, DType::BF16, 0u,
                                                    body_cfg(kpq.n, kpq.k, pre_act->layout.terms, false));
            if (st.code != ErrorCode::Unsupported) {
                MDF_TRY(st);
                return kn::mg_df_dyn_conv_exact(s, nin, DType::BF16, kp_out, dptr<const uint16_t>(base), conv_out,
                                                nullptr, rows, H, cfg.conv_kernel_size, cfg.conv_group_size, 0u);
            }
        }
        MDF_TRY(body_lin(s, nin, kpq.w(), kp_out, DType::BF16, rows));
        return kn::mg_df_dyn_conv_exact(s, nin, DType::BF16, kp_out, dptr<const uint16_t>(base), conv_out, nullptr, rows, H,
                                        cfg.conv_kernel_size, cfg.conv_group_size, 0u);
    }
    // Wave G11: when df_g11_conv0_quant (df_mxf4_body && df_kp_nvfp4 && !STATOR_NO_MG_G11_DF_CONV0_QUANT), compute kp
    // into kp_out (still needed by side 1), then fuse side-0 conv + MXF4 quant directly into mxf4_scr (ZERO cp DRAM
    // round-trip) and launch mg_df_mxf4_qkv / mg_df_mxf4_gate_up_swiglu. Clean fallback on Unsupported.
    Status body_attn_kp_qkv(cudaStream_t s, const uint16_t* nin, const Layer& L, uint16_t* kp_out, uint16_t* conv_out,
                            uint16_t* q_out, uint16_t* k_out, uint16_t* v_out, uint32_t rows,
                            const kn::MgDfMxf4Act* pre_act = nullptr) {
        if (df_g11_conv0_quant) {
            if (pre_act != nullptr) {
                Status st = kn::mg_df_mxf4_linear(s, *pre_act, L.a_kpq.w(), kp_out, DType::BF16, 0u,
                                                  body_cfg(L.a_kpq.n, L.a_kpq.k, pre_act->layout.terms, false));
                if (st.code == ErrorCode::Unsupported) st = body_lin(s, nin, L.a_kpq.w(), kp_out, DType::BF16, rows);
                MDF_TRY(st);
            } else {
                MDF_TRY(body_lin(s, nin, L.a_kpq.w(), kp_out, DType::BF16, rows));
            }
            kn::MgDfMxf4Act a{};
            Status          st = kn::mg_df_dyn_conv_side0_mxf4_quant(
                s, nin, kp_out, dptr<const uint16_t>(L.a_base), rows, H, cfg.conv_kernel_size, cfg.conv_group_size,
                df_mxf4_terms, dptr<void>(mxf4_scr), mxf4_scr.size, &a);
            if (st.ok())
                st = kn::mg_df_mxf4_qkv(s, a, L.q.w(), q_out, L.k.w(), k_out, L.v.w(), v_out,
                                        body_cfg(L.q.n + L.k.n + L.v.n, H, df_mxf4_terms, false));
            if (st.code != ErrorCode::Unsupported) return st;
            MDF_TRY(kn::mg_df_dyn_conv_exact(s, nin, DType::BF16, kp_out, dptr<const uint16_t>(L.a_base), conv_out,
                                             nullptr, rows, H, cfg.conv_kernel_size, cfg.conv_group_size, 0u));
            return body_qkv(s, conv_out, L, q_out, k_out, v_out, rows);
        }
        MDF_TRY(kp_side0(s, nin, L.a_kp, L.a_kpq, L.a_base, kp_out, conv_out, rows, pre_act));
        return body_qkv(s, conv_out, L, q_out, k_out, v_out, rows);
    }
    Status body_mlp_kp_gate_up(cudaStream_t s, const uint16_t* nin, const Layer& L, uint16_t* kp_out,
                               uint16_t* conv_out, uint16_t* out, uint16_t* tmp, uint32_t rows,
                               const kn::MgDfMxf4Act* pre_act = nullptr) {
        if (df_g11_conv0_quant) {
            if (pre_act != nullptr) {
                Status st = kn::mg_df_mxf4_linear(s, *pre_act, L.m_kpq.w(), kp_out, DType::BF16, 0u,
                                                  body_cfg(L.m_kpq.n, L.m_kpq.k, pre_act->layout.terms, false));
                if (st.code == ErrorCode::Unsupported) st = body_lin(s, nin, L.m_kpq.w(), kp_out, DType::BF16, rows);
                MDF_TRY(st);
            } else {
                MDF_TRY(body_lin(s, nin, L.m_kpq.w(), kp_out, DType::BF16, rows));
            }
            kn::MgDfMxf4Act a{};
            Status          st = kn::mg_df_dyn_conv_side0_mxf4_quant(
                s, nin, kp_out, dptr<const uint16_t>(L.m_base), rows, H, cfg.conv_kernel_size, cfg.conv_group_size,
                df_mxf4_terms, dptr<void>(mxf4_scr), mxf4_scr.size, &a);
            if (st.ok()) st = kn::mg_df_mxf4_gate_up_swiglu(s, a, L.gate.w(), L.up.w(), out);
            if (st.code != ErrorCode::Unsupported) return st;
            MDF_TRY(kn::mg_df_dyn_conv_exact(s, nin, DType::BF16, kp_out, dptr<const uint16_t>(L.m_base), conv_out,
                                             nullptr, rows, H, cfg.conv_kernel_size, cfg.conv_group_size, 0u));
            return body_gate_up(s, conv_out, L, out, tmp, rows);
        }
        MDF_TRY(kp_side0(s, nin, L.m_kp, L.m_kpq, L.m_base, kp_out, conv_out, rows, pre_act));
        return body_gate_up(s, conv_out, L, out, tmp, rows);
    }

    // Block body + head + selector for `slot` (graph-capturable: every per-step scalar lives in `params`).
    Status body(CudaStream& stream, uint32_t slot) {
        const cudaStream_t           s   = cs(stream);
        const kn::MgDfStepParamsDev* dp  = dparams();
        const float                  eps = cfg.rms_norm_eps;
        const uint32_t               R   = B;
        uint16_t* const xp = dptr<uint16_t>(x);
        uint16_t* const np = dptr<uint16_t>(nrm);
        uint16_t* const cp = dptr<uint16_t>(cr);
        uint16_t* const dk = dptr<uint16_t>(dr);
        uint16_t* const qp = dptr<uint16_t>(q);
        uint16_t* const kp = dptr<uint16_t>(k);
        uint16_t* const vp = dptr<uint16_t>(v);
        uint16_t* const qrp = dptr<uint16_t>(qr);
        uint16_t* const ap = dptr<uint16_t>(attn);
        void* const     op = dptr<void>(o);
        uint16_t* const gp = dptr<uint16_t>(g);
        uint16_t* const up = dptr<uint16_t>(u);
        uint16_t* const hp_ = dptr<uint16_t>(hf);

        kn::MgNvfp4Weight emb{};
        emb.w            = tgt.embed_w;
        emb.s_block      = tgt.embed_s;
        emb.scalar_scale = tgt.embed_scale2;
        emb.n            = V;
        emb.k            = H;
        const int32_t* ids = reinterpret_cast<const int32_t*>(reinterpret_cast<const uint8_t*>(dp) +
                                                              offsetof(kn::MgDfStepParamsDev, ids));
        MDF_TRY(kn::mg_embed_nvfp4_exact(s, ids, emb, xp, R, 0, /*apply_embed_norm=*/false, eps));
        MDF_TRY(kn::mg_rmsnorm_exact(s, xp, dptr<const uint16_t>(layers[0].ln1), np, R, H, eps));
        kn::MgDfMxf4Act next_act{};
        bool            has_next_act = false;
        kn::MgDfMxf4Act head_act{};
        bool            has_head_act = false;
        for (uint32_t l = 0; l < cfg.num_layers; ++l) {
            const Layer& L    = layers[l];
            const bool   last = l + 1u == cfg.num_layers;
            // ---- attention ----
            MDF_TRY(body_attn_kp_qkv(s, np, L, dk, cp, qp, kp, vp, R, has_next_act ? &next_act : nullptr));
            has_next_act = false;
            MDF_TRY(kn::mg_df_qk_norm_rope_ring_exact(s, qp, kp, vp, dptr<const uint16_t>(L.q_norm),
                                                      dptr<const uint16_t>(L.k_norm), dptr<const float>(inv_freq), qrp,
                                                      k_ring(slot, l), v_ring(slot, l), R, 0u, Hql, Hkvl, kMgDfRingCap,
                                                      eps, dp, 0));
            MDF_TRY(kn::mg_df_block_attn_exact(s, qrp, k_ring(slot, l), v_ring(slot, l), ap, dptr<float>(partial),
                                               partial.size, R, Hql, Hkvl, kMgDfRingCap, cfg.sliding_window,
                                               cfg.is_causal, dp, 0, sm_scale));
            MDF_TRY(body_lin(s, ap, L.o.w(), op, odt, R));
            MDF_TRY(allreduce(stream, R));
            if (df_g13_conv1_quant) {
                const Status st = kn::mg_df_dyn_conv_side1_rmsnorm_mxf4_quant(
                    s, op, odt, dk, dptr<const uint16_t>(L.a_base), xp, dptr<const uint16_t>(L.ln2), np, R, H,
                    cfg.conv_kernel_size, cfg.conv_group_size, eps, df_mxf4_terms, 0u, dptr<void>(mxf4_scr),
                    mxf4_scr.size, &next_act);
                if (st.ok()) {
                    has_next_act = true;
                } else if (st.code == ErrorCode::Unsupported) {
                    MDF_TRY(conv1_norm(s, op, dk, L.a_base, xp, dptr<const uint16_t>(L.ln2), np, R));
                } else {
                    return st;
                }
            } else {
                MDF_TRY(conv1_norm(s, op, dk, L.a_base, xp, dptr<const uint16_t>(L.ln2), np, R));
            }
            // ---- MLP ----
            MDF_TRY(body_mlp_kp_gate_up(s, np, L, dk, cp, gp, up, R, has_next_act ? &next_act : nullptr));
            has_next_act = false;
            MDF_TRY(body_lin(s, gp, L.down.w(), op, odt, R));
            MDF_TRY(allreduce(stream, R));
            // Next layer's input norm into nrm, or (last layer) the final norm into hf (head input).
            const uint16_t* const next_w = last ? dptr<const uint16_t>(final_norm) : dptr<const uint16_t>(layers[l + 1u].ln1);
            if (df_g13_conv1_quant && (!last || (df_mxf4_head && !df_head_screen && df_mxf4_head_terms == df_mxf4_terms))) {
                kn::MgDfMxf4Act* const dst_act = last ? &head_act : &next_act;
                const uint32_t         qoff    = last ? 1u : 0u;
                const Status           st      = kn::mg_df_dyn_conv_side1_rmsnorm_mxf4_quant(
                    s, op, odt, dk, dptr<const uint16_t>(L.m_base), xp, next_w, last ? hp_ : np, R, H,
                    cfg.conv_kernel_size, cfg.conv_group_size, eps, df_mxf4_terms, qoff, dptr<void>(mxf4_scr),
                    mxf4_scr.size, dst_act);
                if (st.ok()) {
                    if (last) has_head_act = true;
                    else has_next_act = true;
                } else if (st.code == ErrorCode::Unsupported) {
                    MDF_TRY(conv1_norm(s, op, dk, L.m_base, xp, next_w, last ? hp_ : np, R));
                } else {
                    return st;
                }
            } else {
                MDF_TRY(conv1_norm(s, op, dk, L.m_base, xp, next_w, last ? hp_ : np, R));
            }
        }
        // ---- head over the draft rows 1 .. B - 1 ----
        const uint16_t*         hd = hp_ + H;  // row 1
        const kn::MgNvfp4Weight lm = lm_weight();
        // All Hr = B - 1 draft rows, even when the step's k_req < Hr: the body is ONE CUDA graph per (slot, B) whose
        // k_req varies per step (propose() truncates to k_req on the host), the TP = 2 top-16 all_gather sizes /
        // offsets (ne = Hr * 16) are baked into that graph, and the selector consumes the full chain. Passing
        // min(k_req, Hr) would need a graph per k and a k-dependent gather layout for no gain: the W4A16 MMA head
        // streams the lm_head shard once for ANY row count 1..16 (memory-bound), so the extra rows are ~free.
        const uint64_t ne = uint64_t(Hr) * kMgDfTopK;
        // Local top-16 of this rank's vocab shard -> (ids, vals): fused (no logits buffer) or GEMV + two-stage top-16.
        const auto local_top16 = [&](int32_t* ids_out, float* vals_out) -> Status {
            const int32_t off = static_cast<int32_t>(tgt.vocab_lo);
            // D3a: SVD screen over THIS rank's shard (exact (id, value) pairs, screened recall); at TP = 2 the local
            // lists feed the unchanged all_gather + merge below.
            if (df_head_screen) {
                const Status st = kn::mg_df_head_screen_top16(s, hd, head_screen, lm, Hr, off, screen_M,
                                                              dptr<void>(screen_scr), screen_scr.size, ids_out, vals_out);
                if (st.code != ErrorCode::Unsupported) return st;
            }
            // F3 / G4a: native W4A4 head over the quantized draft rows (exact top-16 of the W4A4 logits, no logits
            // buffer), T = df_mxf4_head_terms, independent of the body path (W4A16 or W4A4).
            if (df_mxf4_head) {
                kn::MgDfMxf4Act a{};
                Status          st = has_head_act ? Status::Ok() : mq(s, hd, Hr, H, df_mxf4_head_terms, &a);
                if (has_head_act) a = head_act;
                if (st.ok())
                    st = kn::mg_df_mxf4_lm_head_top16(s, a, lm, off, dptr<void>(top_scr), top_scr.size, ids_out, vals_out);
                if (st.code != ErrorCode::Unsupported) return st;
            }
            if (fused_head) {
                return kn::mg_df_lm_head_top16_mma(s, hd, lm, Hr, off, dptr<void>(top_scr), top_scr.size, ids_out,
                                                   vals_out);
            }
            MDF_TRY(lin(s, hd, lm, dptr<void>(logits), DType::F32, Hr));
            return kn::mg_df_top16_exact(s, dptr<const float>(logits), Hr, tgt.vocab_local, 0u, off, dptr<void>(top_scr),
                                         top_scr.size, ids_out, vals_out);
        };
        if (W == 1u) {
            MDF_TRY(local_top16(dptr<int32_t>(top_ids), dptr<float>(top_vals)));
        } else {
            // local top-16 -> [ids | vals] send block -> all_gather (rank-major) -> merge of W lists.
            MDF_TRY(local_top16(dptr<int32_t>(tp_send), dptr<float>(tp_send, ne * 4u)));
            MDF_TRY(opt.comm->all_gather_bf16(tp_send.view(0, ne * 8u), tp_recv.view(0, uint64_t(W) * ne * 8u),
                                              size_t(ne) * 4u, stream));
            MDF_TRY(kn::mg_df_top16_merge_exact(s, dptr<const int32_t>(tp_recv), dptr<const float>(tp_recv, ne * 4u), W,
                                                2u * ne, Hr, dptr<int32_t>(top_ids), dptr<float>(top_vals)));
        }
        MDF_TRY(proj(s, hd, sel_proj, dptr<void>(hp), DType::F32, Hr, cfg.selector_rank));
        // Main chain (ids / probs / alt_ids): ALWAYS (linear verify, T > 0, smart-tree fallback, TP = 2 parity).
        MDF_TRY(kn::mg_df_candidate_selector_exact(s, dptr<const float>(hp), dptr<const uint16_t>(pred_cb),
                                                   dptr<const uint16_t>(succ_cb), dptr<const int32_t>(top_ids),
                                                   dptr<const float>(top_vals), 0, Hr, V, cfg.selector_rank,
                                                   tgt.output_multiplier, tgt.final_logit_softcap,
                                                   dptr<int32_t>(pack), dp));
        // D2 / E-A: chain-preserving general tree over the same top-16 lists (one CTA; root id from the step params):
        // nodes 1 .. min(Hr, df_tree_nodes - 1) == the greedy main chain above, best-first branches with the rest.
        if (df_smart_tree) {
            MDF_TRY(kn::mg_df_tree_selector_exact(s, dptr<const float>(hp), dptr<const uint16_t>(pred_cb),
                                                  dptr<const uint16_t>(succ_cb), dptr<const int32_t>(top_ids),
                                                  dptr<const float>(top_vals), 0, Hr, df_tree_nodes, V,
                                                  cfg.selector_rank, tgt.output_multiplier, tgt.final_logit_softcap,
                                                  kMgDfTreeMinBranchProb, dptr<kn::MgDfTreePackDev>(tree_pack), dp));
        }
        return Status::Ok();
    }

    // Validates the selector's tree pack and keeps the nodes of depth <= out->k (re-indexed; parents precede children,
    // so the order stays topological). Any malformed entry => no tree (the engine keeps the chain + alternates tree).
    void tree_from_pack(const kn::MgDfTreePackDev& pk, int32_t anchor_tok, MgDFlashProposal* out) const noexcept {
        if (pk.n_nodes < 1 || pk.n_nodes > static_cast<int32_t>(kMgDfMaxTreeNodes)) return;
        if (pk.ids[0] != anchor_tok || pk.parents[0] != -1) return;
        const uint32_t n = static_cast<uint32_t>(pk.n_nodes);
        int32_t        ids[kMgDfMaxTreeNodes];
        int32_t        par[kMgDfMaxTreeNodes];
        int32_t        depth[kMgDfMaxTreeNodes] = {};
        int32_t        remap[kMgDfMaxTreeNodes] = {};
        std::fill(std::begin(ids), std::end(ids), int32_t{-1});
        std::fill(std::begin(par), std::end(par), int32_t{-1});
        ids[0]          = anchor_tok;
        uint32_t kept   = 1u;
        uint32_t max_d  = 0u;
        for (uint32_t i = 1; i < n; ++i) {
            const int32_t id = pk.ids[i];
            const int32_t p  = pk.parents[i];
            if (id < 0 || uint32_t(id) >= V || p < 0 || p >= static_cast<int32_t>(i)) return;
            depth[i] = depth[p] + 1;
            if (static_cast<uint32_t>(depth[i]) > out->k || remap[p] < 0) {
                remap[i] = -1;
                continue;
            }
            remap[i]  = static_cast<int32_t>(kept);
            ids[kept] = id;
            par[kept] = remap[p];
            max_d     = std::max(max_d, static_cast<uint32_t>(depth[i]));
            ++kept;
        }
        if (kept < 2u) return;
        out->has_tree       = true;
        out->tree_n_nodes   = kept;
        out->tree_max_depth = max_d;
        std::memcpy(out->tree_ids, ids, sizeof(ids));
        std::memcpy(out->tree_parents, par, sizeof(par));
    }

    Status upload_params(CudaStream& s, const kn::MgDfStepParamsDev& sp) {
        uint8_t* const p = static_cast<uint8_t*>(pin.host_ptr) + uint64_t(param_ring++ % kPinParamSlots) * kPinParamBytes;
        std::memcpy(p, &sp, sizeof(sp));
        return s.copy_h2d_async(params.view(0, sizeof(sp)), p, sizeof(sp));
    }

    // Sum of the TP partials [rows, H] held in `b` (BF16 or F32 per dt). ONE collective; no-op at W = 1.
    Status allreduce_buf(CudaStream& s, const CudaBuffer& b, uint32_t rows, DType dt) {
        if (W == 1u) return Status::Ok();
        if (dt == DType::BF16) return opt.comm->all_reduce_bf16(b.view(0, uint64_t(rows) * H * 2u), size_t(rows) * H, s);
        return opt.comm->all_reduce_f32(b.view(0, uint64_t(rows) * H * 4u), size_t(rows) * H, s);
    }

    // hc[rows, H] (BF16) = fc(taps rows starting at tx), rows <= 16. Replicated fc: one GEMV / W4A16 MMA. K-sharded
    // fc (TP = 2): W4A16 MMA over this rank's column slice (ldx = T H) -> partials -> ONE AllReduce (BF16 in place in
    // hc, or F32 in `o` then bf16(0 + sum) into hc).
    Status fc_chunk(CudaStream& stream, const uint16_t* tx, uint32_t rows) {
        const cudaStream_t s   = cs(stream);
        uint16_t* const    hcp = dptr<uint16_t>(hc);
        // F3 W4A4 chunk: ONE T = 2 quant of this rank's taps slice (ldx = T H) -> mxf4 fc (replicated: BF16 into hc;
        // K-sharded: partials -> the same AllReduce sequence as below). Unsupported (nothing but the quant enqueued, no
        // collective yet) => the W4A16 path; identical on both ranks.
        if (df_mxf4_chunk) {
            kn::MgDfMxf4Act a{};
            Status          st = mq(s, tx + fc_col0, rows, fc.k, kMgDfIngestTerms, &a, T * H);
            if (!shard_fc || bf16_ar) {
                if (st.ok()) st = kn::mg_df_mxf4_linear(s, a, fc.w(), hcp, DType::BF16);
                if (st.ok()) return shard_fc ? allreduce_buf(stream, hc, rows, DType::BF16) : Status::Ok();
            } else {
                if (st.ok()) st = kn::mg_df_mxf4_linear(s, a, fc.w(), dptr<void>(o), DType::F32);
                if (st.ok()) {
                    MDF_TRY(allreduce_buf(stream, o, rows, DType::F32));
                    return kn::mg_residual_add_exact(s, dptr<const uint16_t>(fc_zero), dptr<const void>(o), DType::F32,
                                                     hcp, rows, H);
                }
            }
            if (st.code != ErrorCode::Unsupported) return st;
        }
        if (!shard_fc) return lin(s, tx, fc.w(), hcp, DType::BF16, rows);
        const uint16_t* const xs  = tx + fc_col0;
        const uint32_t        ldx = T * H;
        if (bf16_ar) {
            MDF_TRY(kn::mg_nvfp4_w4a16_r16_mma(s, xs, fc.w(), hcp, DType::BF16, rows, 0u, ldx));
            return allreduce_buf(stream, hc, rows, DType::BF16);
        }
        MDF_TRY(kn::mg_nvfp4_w4a16_r16_mma(s, xs, fc.w(), dptr<void>(o), DType::F32, rows, 0u, ldx));
        MDF_TRY(allreduce_buf(stream, o, rows, DType::F32));
        return kn::mg_residual_add_exact(s, dptr<const uint16_t>(fc_zero), dptr<const void>(o), DType::F32, hcp, rows, H);
    }

    // Batched ingest tile (rows <= ing_tile, MXF4 W4A4): taps -> ONE quant -> ONE fc GEMM (fc streamed once per tile)
    // -> [K-sharded fc: ONE AllReduce] -> fused hidden_norm (standard x * w) + quant -> per layer ONE k GEMM + ONE v GEMM
    // on the shared MXF4 rows -> k_norm + RoPE + ring write of all rows. The MXF4 scratch is reused by the second
    // quantization: stream order puts the fc GEMM (its only reader) before it.
    Status ingest_tile_mxf4(CudaStream& stream, uint32_t slot, uint32_t tap_row, uint32_t pos0, uint32_t rows) {
        const cudaStream_t    s     = cs(stream);
        const float           eps   = cfg.rms_norm_eps;
        const uint32_t        TH    = T * H;
        const uint16_t* const tx    = tgt.taps + uint64_t(tap_row) * TH + fc_col0;
        void* const           scr   = dptr<void>(ing_scr);
        const uint64_t        scr_b = ing_scr.size;
        const DType           fdt   = shard_fc ? odt : DType::BF16;
        kn::MgMxf4Rows        a{};
        MDF_TRY(kn::mg_nvfp4_prefill_mxf4_quant_rows(s, tx, rows, fc.k, kMgDfIngestTerms, scr, scr_b, &a, TH));
        MDF_TRY(kn::mg_nvfp4_prefill_mxf4_gemm(s, a, fc.w(), dptr<void>(ing_x), fdt));
        if (shard_fc) MDF_TRY(allreduce_buf(stream, ing_x, rows, fdt));
        kn::MgMxf4Rows hq{};
        MDF_TRY(kn::mg_rmsnorm_mxf4_quant_rows(s, dptr<const void>(ing_x), fdt, dptr<const uint16_t>(hidden_norm), eps,
                                               /*centered=*/false, rows, H, kMgDfIngestTerms, scr, scr_b, &hq));
        uint16_t* const kcp = dptr<uint16_t>(kc);
        uint16_t* const vcp = dptr<uint16_t>(vc);
        for (uint32_t l = 0; l < cfg.num_layers; ++l) {
            const Layer& L = layers[l];
            MDF_TRY(kn::mg_nvfp4_prefill_mxf4_gemm(s, hq, L.k.w(), kcp, DType::BF16));
            MDF_TRY(kn::mg_nvfp4_prefill_mxf4_gemm(s, hq, L.v.w(), vcp, DType::BF16));
            MDF_TRY(kn::mg_df_qk_norm_rope_ring_exact(s, nullptr, kcp, vcp, nullptr, dptr<const uint16_t>(L.k_norm),
                                                      dptr<const float>(inv_freq), nullptr, k_ring(slot, l),
                                                      v_ring(slot, l), rows, 0u, 0u, Hkvl, kMgDfRingCap, eps, nullptr,
                                                      static_cast<int32_t>(pos0)));
        }
        return Status::Ok();
    }

    // One ingest chunk (<= 16 rows): fc -> hidden_norm -> per layer k|v -> k_norm + RoPE -> ring.
    Status ingest_chunk(CudaStream& stream, uint32_t slot, uint32_t tap_row, uint32_t pos0, uint32_t rows) {
        const cudaStream_t s   = cs(stream);
        const float        eps = cfg.rms_norm_eps;
        const uint16_t*    tx  = tgt.taps + uint64_t(tap_row) * T * H;
        uint16_t* const    hcp = dptr<uint16_t>(hc);
        MDF_TRY(fc_chunk(stream, tx, rows));
        MDF_TRY(kn::mg_rmsnorm_exact(s, hcp, dptr<const uint16_t>(hidden_norm), hcp, rows, H, eps));
        // F3 W4A4 chunk: hidden rows quantized ONCE (T = 2) and reused by the 5 k|v GEMMs (only they and the ring
        // writes run until the last one, so the scratch is never overwritten in between).
        kn::MgDfMxf4Act ha{};
        bool            w4a4 = df_mxf4_chunk && mq(s, hcp, rows, H, kMgDfIngestTerms, &ha).ok();
        for (uint32_t l = 0; l < cfg.num_layers; ++l) {
            const Layer& L = layers[l];
            if (w4a4) {
                const Status st = kn::mg_df_mxf4_qkv(s, ha, L.q.w(), nullptr, L.k.w(), dptr<uint16_t>(kc), L.v.w(),
                                                     dptr<uint16_t>(vc));
                if (st.code != ErrorCode::Unsupported && !st.ok()) return st;
                w4a4 = st.ok();
                if (!w4a4) MDF_TRY(qkv(s, hcp, L, nullptr, dptr<uint16_t>(kc), dptr<uint16_t>(vc), rows));
            } else {
                MDF_TRY(qkv(s, hcp, L, nullptr, dptr<uint16_t>(kc), dptr<uint16_t>(vc), rows));
            }
            MDF_TRY(kn::mg_df_qk_norm_rope_ring_exact(s, nullptr, dptr<const uint16_t>(kc), dptr<const uint16_t>(vc),
                                                      nullptr, dptr<const uint16_t>(L.k_norm), dptr<const float>(inv_freq),
                                                      nullptr, k_ring(slot, l), v_ring(slot, l), rows, 0u, 0u, Hkvl,
                                                      kMgDfRingCap, eps, nullptr, static_cast<int32_t>(pos0)));
        }
        return Status::Ok();
    }

    // Writes tap rows [tap_row0, tap_row0 + n) as positions [pos0, pos0 + n) (rows a later row of the same call would
    // overwrite are skipped) and commits the slot bookkeeping. Callers checked the precondition.
    // More than kMgDfChunkRows live rows + df_mxf4 => batched MXF4 tiles (the collective sequence depends only on
    // (n, pos0, ing_tile), identical on both ranks); otherwise 16-row chunks.
    Status ingest_rows(CudaStream& stream, uint32_t slot, uint32_t pos0, uint32_t n, uint32_t tap_row0) {
        const uint32_t first = mg_df_detail::ingest_first_row(pos0, n);
        uint32_t       off   = first;
        if (df_mxf4 && n - first > kMgDfChunkRows) {
            while (off < n) {
                const uint32_t c  = std::min<uint32_t>(ing_tile, n - off);
                const Status   st = ingest_tile_mxf4(stream, slot, tap_row0 + off, pos0 + off, c);
                if (!st.ok()) {
                    // Eligibility was fixed at load, so this is not expected. A W = 1 drafter re-runs the tile (and the
                    // rest) on the 16-row path — every buffer / ring row the tile touched is rewritten — and stays
                    // there; TP = 2 must keep both ranks' collective sequences identical, so it fails instead.
                    if (W > 1u || st.code != ErrorCode::Unsupported) return st;
                    df_mxf4 = false;
                    break;
                }
                off += c;
            }
        }
        for (; off < n; off += kMgDfChunkRows) {
            const uint32_t c = std::min<uint32_t>(kMgDfChunkRows, n - off);
            MDF_TRY(ingest_chunk(stream, slot, tap_row0 + off, pos0 + off, c));
        }
        mg_df_detail::ingest_commit(&slots[slot], pos0, n);
        return Status::Ok();
    }

    // ---- Round 2 batched ingest across `count` distinct slots in ONE fc + 5 x k|v weight sweep ----------------------
    Status ingest_batch_rows(CudaStream& stream, const MgDfIngestItem* items, uint32_t count, uint32_t tap0,
                             uint32_t total_rows) {
        const cudaStream_t s   = cs(stream);
        const float        eps = cfg.rms_norm_eps;
        const uint32_t     TH  = T * H;
        if (total_rows <= kMgDfChunkRows) {
            const uint16_t* const tx  = tgt.taps + uint64_t(tap0) * TH;
            uint16_t* const       hcp = dptr<uint16_t>(hc);
            MDF_TRY(fc_chunk(stream, tx, total_rows));
            MDF_TRY(kn::mg_rmsnorm_exact(s, hcp, dptr<const uint16_t>(hidden_norm), hcp, total_rows, H, eps));
            kn::MgDfMxf4Act ha{};
            bool            w4a4 = df_mxf4_chunk && mq(s, hcp, total_rows, H, kMgDfIngestTerms, &ha).ok();
            uint16_t* const kcp  = dptr<uint16_t>(kc);
            uint16_t* const vcp  = dptr<uint16_t>(vc);
            for (uint32_t l = 0; l < cfg.num_layers; ++l) {
                const Layer& L = layers[l];
                if (w4a4) {
                    const Status st = kn::mg_df_mxf4_qkv(s, ha, L.q.w(), nullptr, L.k.w(), kcp, L.v.w(), vcp);
                    if (st.code != ErrorCode::Unsupported && !st.ok()) return st;
                    w4a4 = st.ok();
                    if (!w4a4) MDF_TRY(qkv(s, hcp, L, nullptr, kcp, vcp, total_rows));
                } else {
                    MDF_TRY(qkv(s, hcp, L, nullptr, kcp, vcp, total_rows));
                }
                uint32_t off = 0u;
                for (uint32_t i = 0; i < count; ++i) {
                    MDF_TRY(kn::mg_df_qk_norm_rope_ring_exact(
                        s, nullptr, kcp + uint64_t(off) * KVl, vcp + uint64_t(off) * KVl, nullptr,
                        dptr<const uint16_t>(L.k_norm), dptr<const float>(inv_freq), nullptr, k_ring(items[i].slot, l),
                        v_ring(items[i].slot, l), items[i].n, 0u, 0u, Hkvl, kMgDfRingCap, eps, nullptr,
                        static_cast<int32_t>(items[i].pos0)));
                    off += items[i].n;
                }
            }
        } else if (df_mxf4 && total_rows <= ing_tile) {
            const uint16_t* const tx    = tgt.taps + uint64_t(tap0) * TH + fc_col0;
            void* const           scr   = dptr<void>(ing_scr);
            const uint64_t        scr_b = ing_scr.size;
            const DType           fdt   = shard_fc ? odt : DType::BF16;
            kn::MgMxf4Rows        a{};
            MDF_TRY(kn::mg_nvfp4_prefill_mxf4_quant_rows(s, tx, total_rows, fc.k, kMgDfIngestTerms, scr, scr_b, &a, TH));
            MDF_TRY(kn::mg_nvfp4_prefill_mxf4_gemm(s, a, fc.w(), dptr<void>(ing_x), fdt));
            if (shard_fc) MDF_TRY(allreduce_buf(stream, ing_x, total_rows, fdt));
            kn::MgMxf4Rows hq{};
            MDF_TRY(kn::mg_rmsnorm_mxf4_quant_rows(s, dptr<const void>(ing_x), fdt, dptr<const uint16_t>(hidden_norm),
                                                   eps, /*centered=*/false, total_rows, H, kMgDfIngestTerms, scr, scr_b,
                                                   &hq));
            uint16_t* const kcp = dptr<uint16_t>(kc);
            uint16_t* const vcp = dptr<uint16_t>(vc);
            for (uint32_t l = 0; l < cfg.num_layers; ++l) {
                const Layer& L = layers[l];
                MDF_TRY(kn::mg_nvfp4_prefill_mxf4_gemm(s, hq, L.k.w(), kcp, DType::BF16));
                MDF_TRY(kn::mg_nvfp4_prefill_mxf4_gemm(s, hq, L.v.w(), vcp, DType::BF16));
                uint32_t off = 0u;
                for (uint32_t i = 0; i < count; ++i) {
                    MDF_TRY(kn::mg_df_qk_norm_rope_ring_exact(
                        s, nullptr, kcp + uint64_t(off) * KVl, vcp + uint64_t(off) * KVl, nullptr,
                        dptr<const uint16_t>(L.k_norm), dptr<const float>(inv_freq), nullptr, k_ring(items[i].slot, l),
                        v_ring(items[i].slot, l), items[i].n, 0u, 0u, Hkvl, kMgDfRingCap, eps, nullptr,
                        static_cast<int32_t>(items[i].pos0)));
                    off += items[i].n;
                }
            }
        } else {
            for (uint32_t i = 0; i < count; ++i) {
                MDF_TRY(ingest_rows(stream, items[i].slot, items[i].pos0, items[i].n, items[i].tap_row0));
            }
            return Status::Ok();
        }
        for (uint32_t i = 0; i < count; ++i) mg_df_detail::ingest_commit(&slots[items[i].slot], items[i].pos0, items[i].n);
        return Status::Ok();
    }

    // ---- Round 2 batched propose helpers (TP = 1, n in [2, 4] slots, R = n * B <= 64) -------------------------------
    const kn::MgDfStepParamsDev* d_bparams(uint32_t bi) const noexcept {
        return dptr<const kn::MgDfStepParamsDev>(b_params, uint64_t(bi) * sizeof(BatchParamSlot));
    }
    int32_t* b_top_ids_ptr(uint32_t bi) const noexcept {
        return dptr<int32_t>(b_top_ids, uint64_t(bi) * Hr * kMgDfTopK * 4u);
    }
    float* b_top_vals_ptr(uint32_t bi) const noexcept {
        return dptr<float>(b_top_vals, uint64_t(bi) * Hr * kMgDfTopK * 4u);
    }
    int32_t* b_pack_ptr(uint32_t bi) const noexcept { return dptr<int32_t>(b_pack, uint64_t(bi) * kBatchPackStride); }
    kn::MgDfTreePackDev* b_tree_pack_ptr(uint32_t bi) const noexcept {
        return dptr<kn::MgDfTreePackDev>(b_tree_pack, uint64_t(bi) * kBatchTreePackStride);
    }

    Status upload_batch_params(CudaStream& s, const BatchProposeIn& bp) {
        uint8_t* const p =
            static_cast<uint8_t*>(pin_batch.host_ptr) + uint64_t(batch_param_ring++ % kPinParamSlots) * kBatchPinInSlotBytes;
        std::memcpy(p, &bp, sizeof(bp));
        return s.copy_h2d_async(b_params.view(0, sizeof(bp)), p, sizeof(bp));
    }

    Status batch_quant(cudaStream_t s, const uint16_t* xin, uint32_t rows, uint32_t k, uint32_t terms,
                       kn::MgMxf4Rows* out) {
        const uint32_t rz = (rows + 63u) & ~63u;
        return kn::mg_nvfp4_prefill_mxf4_quant_rows(s, xin, rows, k, terms, dptr<void>(b_mxf4), b_mxf4.size, out, 0u, rz);
    }

    Status batch_lin(cudaStream_t s, const uint16_t* xin, const kn::MgNvfp4Weight& w, void* out, DType dt, uint32_t rows) {
        if (batch_mxf4_ok) {
            kn::MgMxf4Rows a{};
            MDF_TRY(batch_quant(s, xin, rows, w.k, df_mxf4_terms, &a));
            return kn::mg_verify_mxf4_linear(s, a, w, out, dt);
        }
        return kn::mg_nvfp4_w4a16_r16_mma(s, xin, w, out, dt, rows);
    }

    // ONE batched 5-layer + lm_head weight sweep for `n` in [2, 4] distinct slots (sorted ascending in slot_ids).
    Status body_batch(CudaStream& stream, const uint32_t* slot_ids, uint32_t n) {
        const cudaStream_t s   = cs(stream);
        const float        eps = cfg.rms_norm_eps;
        const uint32_t     R   = n * B;
        const uint32_t     nHr = n * Hr;
        uint16_t* const    xp  = dptr<uint16_t>(bx);
        uint16_t* const    np  = dptr<uint16_t>(bnrm);
        uint16_t* const    cp  = dptr<uint16_t>(bcr);
        uint16_t* const    dk  = dptr<uint16_t>(bdr);
        uint16_t* const    qp  = dptr<uint16_t>(bq);
        uint16_t* const    kp  = dptr<uint16_t>(bk);
        uint16_t* const    vp  = dptr<uint16_t>(bv);
        uint16_t* const    qrp = dptr<uint16_t>(bqr);
        uint16_t* const    ap  = dptr<uint16_t>(battn);
        uint16_t* const    op  = dptr<uint16_t>(bo);
        uint16_t* const    gp  = dptr<uint16_t>(bg);
        uint16_t* const    hp_ = dptr<uint16_t>(bhf);
        uint16_t* const    hdp = dptr<uint16_t>(bhd);

        kn::MgNvfp4Weight emb{};
        emb.w            = tgt.embed_w;
        emb.s_block      = tgt.embed_s;
        emb.scalar_scale = tgt.embed_scale2;
        emb.n            = V;
        emb.k            = H;
        const int32_t* ids = dptr<const int32_t>(b_params, offsetof(BatchProposeIn, ids));
        MDF_TRY(kn::mg_embed_nvfp4_exact(s, ids, emb, xp, R, 0, /*apply_embed_norm=*/false, eps));
        MDF_TRY(kn::mg_rmsnorm_exact(s, xp, dptr<const uint16_t>(layers[0].ln1), np, R, H, eps));

        for (uint32_t l = 0; l < cfg.num_layers; ++l) {
            const Layer& L    = layers[l];
            const bool   last = l + 1u == cfg.num_layers;
            // ---- attention kp + per-slot side-0 conv ----
            if (df_kp_nvfp4) {
                MDF_TRY(batch_lin(s, np, L.a_kpq.w(), dk, DType::BF16, R));
                for (uint32_t i = 0; i < n; ++i) {
                    MDF_TRY(kn::mg_df_dyn_conv_exact(s, np + uint64_t(i) * B * H, DType::BF16,
                                                     dk + uint64_t(i) * B * kp_n, dptr<const uint16_t>(L.a_base),
                                                     cp + uint64_t(i) * B * H, nullptr, B, H, cfg.conv_kernel_size,
                                                     cfg.conv_group_size, 0u));
                }
            } else {
                for (uint32_t i = 0; i < n; ++i) {
                    MDF_TRY(kp_conv0(s, np + uint64_t(i) * B * H, L.a_kp, L.a_base, dk + uint64_t(i) * B * kp_n,
                                     cp + uint64_t(i) * B * H, B));
                }
            }
            // ---- batched Q | K | V (1 weight sweep across all n slots) ----
            if (batch_mxf4_ok) {
                kn::MgMxf4Rows aq{};
                MDF_TRY(batch_quant(s, cp, R, H, df_mxf4_terms, &aq));
                MDF_TRY(kn::mg_verify_mxf4_linear(s, aq, L.q.w(), qp, DType::BF16));
                MDF_TRY(kn::mg_verify_mxf4_linear(s, aq, L.k.w(), kp, DType::BF16));
                MDF_TRY(kn::mg_verify_mxf4_linear(s, aq, L.v.w(), vp, DType::BF16));
            } else {
                MDF_TRY(kn::mg_nvfp4_w4a16_r16_mma(s, cp, L.q.w(), qp, DType::BF16, R));
                MDF_TRY(kn::mg_nvfp4_w4a16_r16_mma(s, cp, L.k.w(), kp, DType::BF16, R));
                MDF_TRY(kn::mg_nvfp4_w4a16_r16_mma(s, cp, L.v.w(), vp, DType::BF16, R));
            }
            // ---- per-slot QK norm + RoPE + KV ring + block attention ----
            for (uint32_t i = 0; i < n; ++i) {
                const uint32_t sl = slot_ids[i];
                MDF_TRY(kn::mg_df_qk_norm_rope_ring_exact(
                    s, qp + uint64_t(i) * B * QDl, kp + uint64_t(i) * B * KVl, vp + uint64_t(i) * B * KVl,
                    dptr<const uint16_t>(L.q_norm), dptr<const uint16_t>(L.k_norm), dptr<const float>(inv_freq),
                    qrp + uint64_t(i) * B * QDl, k_ring(sl, l), v_ring(sl, l), B, 0u, Hql, Hkvl, kMgDfRingCap, eps,
                    d_bparams(i), 0));
                MDF_TRY(kn::mg_df_block_attn_exact(s, qrp + uint64_t(i) * B * QDl, k_ring(sl, l), v_ring(sl, l),
                                                   ap + uint64_t(i) * B * QDl, dptr<float>(partial), partial.size, B, Hql,
                                                   Hkvl, kMgDfRingCap, cfg.sliding_window, cfg.is_causal, d_bparams(i), 0,
                                                   sm_scale));
            }
            // ---- batched o_proj + per-slot side-1 conv + ln2 ----
            MDF_TRY(batch_lin(s, ap, L.o.w(), op, DType::BF16, R));
            for (uint32_t i = 0; i < n; ++i) {
                MDF_TRY(conv1_norm(s, op + uint64_t(i) * B * H, dk + uint64_t(i) * B * kp_n, L.a_base,
                                   xp + uint64_t(i) * B * H, dptr<const uint16_t>(L.ln2), np + uint64_t(i) * B * H, B));
            }
            // ---- MLP kp + per-slot side-0 conv ----
            if (df_kp_nvfp4) {
                MDF_TRY(batch_lin(s, np, L.m_kpq.w(), dk, DType::BF16, R));
                for (uint32_t i = 0; i < n; ++i) {
                    MDF_TRY(kn::mg_df_dyn_conv_exact(s, np + uint64_t(i) * B * H, DType::BF16,
                                                     dk + uint64_t(i) * B * kp_n, dptr<const uint16_t>(L.m_base),
                                                     cp + uint64_t(i) * B * H, nullptr, B, H, cfg.conv_kernel_size,
                                                     cfg.conv_group_size, 0u));
                }
            } else {
                for (uint32_t i = 0; i < n; ++i) {
                    MDF_TRY(kp_conv0(s, np + uint64_t(i) * B * H, L.m_kp, L.m_base, dk + uint64_t(i) * B * kp_n,
                                     cp + uint64_t(i) * B * H, B));
                }
            }
            // ---- batched MLP gate + up + SwiGLU ----
            if (batch_mxf4_ok) {
                kn::MgMxf4Rows ag{};
                MDF_TRY(batch_quant(s, cp, R, H, df_mxf4_terms, &ag));
                MDF_TRY(kn::mg_verify_mxf4_gate_up_swiglu(s, ag, L.gate.w(), L.up.w(), gp));
            } else if (df_w4f) {
                MDF_TRY(kn::mg_nvfp4_gate_up_swiglu_w4a16_mma(s, cp, L.gate.w(), L.up.w(), gp, R));
            } else {
                uint16_t* const up = dptr<uint16_t>(bu);
                MDF_TRY(kn::mg_nvfp4_w4a16_r16_mma(s, cp, L.gate.w(), gp, DType::BF16, R));
                MDF_TRY(kn::mg_nvfp4_w4a16_r16_mma(s, cp, L.up.w(), up, DType::BF16, R));
                MDF_TRY(kn::mg_swiglu_exact(s, gp, up, gp, R, Il));
            }
            // ---- batched MLP down + per-slot side-1 conv + next/final norm ----
            MDF_TRY(batch_lin(s, gp, L.down.w(), op, DType::BF16, R));
            const uint16_t* const next_w = last ? dptr<const uint16_t>(final_norm) : dptr<const uint16_t>(layers[l + 1u].ln1);
            uint16_t* const       nout   = last ? hp_ : np;
            for (uint32_t i = 0; i < n; ++i) {
                MDF_TRY(conv1_norm(s, op + uint64_t(i) * B * H, dk + uint64_t(i) * B * kp_n, L.m_base,
                                   xp + uint64_t(i) * B * H, next_w, nout + uint64_t(i) * B * H, B));
            }
        }

        // ---- head: pack draft rows [1..B-1] of each slot contiguously -> ONE lm_head sweep -> per-slot top-16 + selector ----
        const uint64_t slice_b = uint64_t(Hr) * H * 2u;
        for (uint32_t i = 0; i < n; ++i) {
            const uint64_t src_off = (uint64_t(i) * B + 1u) * H * 2u;
            const uint64_t dst_off = uint64_t(i) * slice_b;
            MDF_TRY(stream.copy_d2d_async(bhd.view(dst_off, slice_b), bhf.view(src_off, slice_b), slice_b));
        }
        const kn::MgNvfp4Weight lm  = lm_weight();
        const int32_t           off = static_cast<int32_t>(tgt.vocab_lo);
        bool                    lm_batched = false;
        if (batch_mxf4_head_ok && b_logits.valid()) {
            kn::MgMxf4Rows ah{};
            MDF_TRY(batch_quant(s, hdp, nHr, H, df_mxf4_head_terms, &ah));
            MDF_TRY(kn::mg_verify_mxf4_linear(s, ah, lm, dptr<void>(b_logits), DType::F32));
            lm_batched = true;
        } else if (!df_head_screen && w4a16 && b_logits.valid() && kn::mg_nvfp4_w4a16_r16_mma_eligible(hdp, lm)) {
            MDF_TRY(kn::mg_nvfp4_w4a16_r16_mma(s, hdp, lm, dptr<void>(b_logits), DType::F32, nHr));
            lm_batched = true;
        }
        for (uint32_t i = 0; i < n; ++i) {
            const uint16_t* hdi  = hdp + uint64_t(i) * Hr * H;
            int32_t*        tids = b_top_ids_ptr(i);
            float*          tval = b_top_vals_ptr(i);
            if (lm_batched) {
                const float* lgi = dptr<const float>(b_logits, uint64_t(i) * Hr * tgt.vocab_local * 4u);
                MDF_TRY(kn::mg_df_top16_exact(s, lgi, Hr, tgt.vocab_local, 0u, off, dptr<void>(top_scr), top_scr.size,
                                              tids, tval));
            } else if (df_head_screen) {
                MDF_TRY(kn::mg_df_head_screen_top16(s, hdi, head_screen, lm, Hr, off, screen_M, dptr<void>(screen_scr),
                                                    screen_scr.size, tids, tval));
            } else if (fused_head) {
                MDF_TRY(kn::mg_df_lm_head_top16_mma(s, hdi, lm, Hr, off, dptr<void>(top_scr), top_scr.size, tids, tval));
            } else {
                MDF_TRY(lin(s, hdi, lm, dptr<void>(logits), DType::F32, Hr));
                MDF_TRY(kn::mg_df_top16_exact(s, dptr<const float>(logits), Hr, tgt.vocab_local, 0u, off,
                                              dptr<void>(top_scr), top_scr.size, tids, tval));
            }
            MDF_TRY(proj(s, hdi, sel_proj, dptr<void>(hp), DType::F32, Hr, cfg.selector_rank));
            MDF_TRY(kn::mg_df_candidate_selector_exact(s, dptr<const float>(hp), dptr<const uint16_t>(pred_cb),
                                                       dptr<const uint16_t>(succ_cb), tids, tval, 0, Hr, V,
                                                       cfg.selector_rank, tgt.output_multiplier, tgt.final_logit_softcap,
                                                       b_pack_ptr(i), d_bparams(i)));
            if (df_smart_tree) {
                MDF_TRY(kn::mg_df_tree_selector_exact(s, dptr<const float>(hp), dptr<const uint16_t>(pred_cb),
                                                      dptr<const uint16_t>(succ_cb), tids, tval, 0, Hr, df_tree_nodes, V,
                                                      cfg.selector_rank, tgt.output_multiplier, tgt.final_logit_softcap,
                                                      kMgDfTreeMinBranchProb, b_tree_pack_ptr(i), d_bparams(i)));
            }
        }
        return Status::Ok();
    }

    // Shared host decode of one synchronized pinned output slot (used by both propose() and propose_batch()).
    void decode_proposal_host(const uint8_t* pack_bytes, const uint8_t* top_ids_bytes, const uint8_t* top_vals_bytes,
                              const uint8_t* tree_bytes, int32_t anchor_tok, uint32_t k_req,
                              MgDFlashProposal* out) const noexcept {
        int32_t words[kn::kMgDfPackInts];
        std::memcpy(words, pack_bytes, sizeof(words));
        const uint32_t nk = words[0] < 0 ? 0u : std::min<uint32_t>(uint32_t(words[0]), k_req);
        uint32_t       kk = 0;
        for (; kk < nk; ++kk) {
            const int32_t id = words[1u + kk];
            if (id < 0 || uint32_t(id) >= V) break;
            float pr = 0.0f;
            std::memcpy(&pr, &words[1u + kn::kMgDfTopK + kk], 4u);
            out->ids[kk]   = id;
            out->probs[kk] = pr;
        }
        out->k           = kk;
        out->from_suffix = false;
        if (df_smart_tree && tree_bytes != nullptr) {
            kn::MgDfTreePackDev pk{};
            std::memcpy(&pk, tree_bytes, sizeof(pk));
            tree_from_pack(pk, anchor_tok, out);
        }
        static_assert(kPinTopBytes == uint64_t(kMgDfMaxK) * kMgDfTopK * sizeof(int32_t), "pinned top-16 slot");
        const float mult = tgt.output_multiplier, capv = tgt.final_logit_softcap;
        for (uint32_t i = 0; i < kk && i < Hr; ++i) {
            int32_t tid[kMgDfTopK];
            float   tval[kMgDfTopK];
            std::memcpy(tid, top_ids_bytes + uint64_t(i) * kMgDfTopK * 4u, sizeof(tid));
            std::memcpy(tval, top_vals_bytes + uint64_t(i) * kMgDfTopK * 4u, sizeof(tval));
            float zv[kMgDfTopK] = {};
            float zmax          = -INFINITY;
            for (uint32_t j = 0; j < kMgDfTopK; ++j) {
                const float x = tval[j] * mult;
                zv[j]         = capv > 0.0f ? capv * std::tanh(x / capv) : x;
                if (tid[j] >= 0 && uint32_t(tid[j]) < V && std::isfinite(zv[j]) && zv[j] > zmax) zmax = zv[j];
            }
            int32_t alt  = -1;
            int32_t alt2 = -1;
            int32_t alt3 = -1;
            float   za   = 0.0f;
            float   zsum = 0.0f;
            for (uint32_t j = 0; j < kMgDfTopK; ++j) {
                if (tid[j] < 0 || uint32_t(tid[j]) >= V || !std::isfinite(zv[j])) continue;
                zsum += std::exp(zv[j] - zmax);
                const int32_t c = tid[j];
                if (c == out->ids[i]) continue;
                if (alt < 0) {
                    alt = c;
                    za  = zv[j];
                } else if (alt2 < 0 && c != alt) {
                    alt2 = c;
                } else if (alt3 < 0 && alt2 >= 0 && c != alt && c != alt2) {
                    alt3 = c;
                }
            }
            out->alt2_ids[i] = alt2;
            out->alt3_ids[i] = alt3;
            if (alt < 0) continue;
            out->alt_ids[i]   = alt;
            out->alt_probs[i] = zsum > 0.0f ? std::exp(za - zmax) / zsum : 0.0f;
        }
    }
};

// =====================================================================================================================
// Public API
// =====================================================================================================================
MgDFlashDrafter::MgDFlashDrafter() : impl_(std::make_unique<Impl>()) {}
MgDFlashDrafter::~MgDFlashDrafter() = default;

Status MgDFlashDrafter::create(CudaDevice& dev, CudaStream& stream, const std::string& path, const MgDFlashOptions& opts,
                               const MgDFlashTarget& target, std::unique_ptr<MgDFlashDrafter>* out) {
    if (out == nullptr) return bad("create: null out");
    out->reset();
    std::unique_ptr<MgDFlashDrafter> d(new MgDFlashDrafter());
    d->impl_->dev = &dev;
    d->impl_->opt = opts;
    d->impl_->tgt = target;
    MDF_TRY(d->impl_->load(stream, path));
    *out = std::move(d);
    return Status::Ok();
}

const MgDFlashConfig& MgDFlashDrafter::config() const noexcept { return impl_->cfg; }
uint32_t MgDFlashDrafter::num_taps() const noexcept { return impl_->T; }
uint64_t MgDFlashDrafter::device_bytes() const noexcept { return impl_->dev_bytes; }
bool     MgDFlashDrafter::graphs_enabled() const noexcept { return impl_->graphs; }
bool     MgDFlashDrafter::suffix_enabled() const noexcept { return impl_->suffix; }
bool     MgDFlashDrafter::fused_enabled() const noexcept { return impl_->fused; }
bool     MgDFlashDrafter::fused_head_enabled() const noexcept { return impl_->fused_head; }
bool     MgDFlashDrafter::bf16_allreduce_enabled() const noexcept { return impl_->bf16_ar; }
bool     MgDFlashDrafter::head_screen_enabled() const noexcept { return impl_->df_head_screen; }
bool     MgDFlashDrafter::fused_conv_enabled() const noexcept { return impl_->df_fused_conv; }
bool     MgDFlashDrafter::smart_tree_enabled() const noexcept { return impl_->df_smart_tree; }
bool     MgDFlashDrafter::mxf4_body_enabled() const noexcept { return impl_->df_mxf4_body; }
bool     MgDFlashDrafter::mxf4_head_enabled() const noexcept { return impl_->df_mxf4_head; }
bool     MgDFlashDrafter::kp_nvfp4_enabled() const noexcept { return impl_->df_kp_nvfp4; }
uint32_t MgDFlashDrafter::mxf4_terms() const noexcept { return impl_->df_mxf4_terms; }
uint32_t MgDFlashDrafter::suffix_max_k() const noexcept { return impl_->suffix_max_k; }
bool     MgDFlashDrafter::batch_draft_enabled() const noexcept { return impl_->batch_propose_on; }
bool     MgDFlashDrafter::batch_sweep_enabled() const noexcept { return impl_->batch_sweep_on; }
uint64_t MgDFlashDrafter::batch_propose_calls() const noexcept { return impl_->batch_propose_calls_n; }
uint64_t MgDFlashDrafter::batch_propose_sweeps() const noexcept { return impl_->batch_propose_sweeps_n; }
uint64_t MgDFlashDrafter::batch_ingest_calls() const noexcept { return impl_->batch_ingest_calls_n; }
uint64_t MgDFlashDrafter::graph_captures() const noexcept { return impl_->captures; }
uint64_t MgDFlashDrafter::graph_launches() const noexcept { return impl_->launches; }

void MgDFlashDrafter::reset_slot(uint32_t slot) noexcept {
    if (slot < impl_->slots.size()) impl_->slots[slot] = mg_df_detail::SlotKv{};
}
uint32_t MgDFlashDrafter::slot_kv_len(uint32_t slot) const noexcept {
    return slot < impl_->slots.size() ? impl_->slots[slot].kv_len : 0u;
}
Status MgDFlashDrafter::truncate_slot(uint32_t slot, uint32_t new_kv_len) {
    if (slot >= impl_->slots.size()) return bad("truncate_slot: slot out of range");
    (void)mg_df_detail::truncate_kv(&impl_->slots[slot], new_kv_len, impl_->cfg.sliding_window);
    return Status::Ok();
}
Status MgDFlashDrafter::skip_to(uint32_t slot, uint32_t pos) {
    if (slot >= impl_->slots.size()) return bad("skip_to: slot out of range");
    if (!mg_df_detail::skip_to(&impl_->slots[slot], pos)) return bad("skip_to: position below kv_len");
    return Status::Ok();
}

uint64_t MgDFlashDrafter::slot_snapshot_bytes(uint32_t prompt_len) const noexcept {
    const Impl&    m         = *impl_;
    const uint32_t first_pos = mg_df_detail::window_lo(prompt_len, m.cfg.sliding_window);
    const uint32_t w         = prompt_len - first_pos;
    return uint64_t(m.cfg.num_layers) * 2u * uint64_t(w) * uint64_t(m.KVl) * 2u;
}

Status MgDFlashDrafter::export_slot_kv_async(CudaStream& stream, uint32_t slot, uint32_t prompt_len, void* dst,
                                             uint64_t dst_bytes) const {
    const Impl& m = *impl_;
    if (slot >= m.slots.size()) return bad("export_slot_kv: slot out of range");
    const uint32_t first_pos = mg_df_detail::window_lo(prompt_len, m.cfg.sliding_window);
    const uint32_t w         = prompt_len - first_pos;
    const uint64_t want      = slot_snapshot_bytes(prompt_len);
    if (w == 0u || want == 0u) return Status::Ok();
    if (dst == nullptr || dst_bytes < want) return bad("export_slot_kv: destination buffer too small");
    const mg_df_detail::SlotKv& sk = m.slots[slot];
    if (sk.kv_len < prompt_len || sk.lo > first_pos) {
        return bad("export_slot_kv: drafter window not resident for prompt_len");
    }
    const uint64_t rb    = uint64_t(m.KVl) * 2u;
    const uint32_t s0    = mg_df_detail::ring_slot(first_pos, kMgDfRingCap);
    const uint32_t first = std::min(w, kMgDfRingCap - s0);
    auto*          q     = static_cast<uint8_t*>(dst);
    for (uint32_t l = 0u; l < m.cfg.num_layers; ++l) {
        for (uint32_t kv = 0u; kv < 2u; ++kv) {
            const uint64_t base = uint64_t(slot) * m.slot_bytes + (uint64_t(l) * 2u + kv) * m.plane_bytes;
            MDF_TRY(stream.copy_d2h_async(q, m.kv_slab.view(base + uint64_t(s0) * rb, uint64_t(first) * rb),
                                          uint64_t(first) * rb));
            if (w > first) {
                MDF_TRY(stream.copy_d2h_async(q + uint64_t(first) * rb,
                                              m.kv_slab.view(base, uint64_t(w - first) * rb),
                                              uint64_t(w - first) * rb));
            }
            q += uint64_t(w) * rb;
        }
    }
    return Status::Ok();
}

Status MgDFlashDrafter::export_slot_kv(CudaStream& stream, uint32_t slot, uint32_t prompt_len, void* dst,
                                       uint64_t dst_bytes) const {
    MDF_TRY(export_slot_kv_async(stream, slot, prompt_len, dst, dst_bytes));
    return stream.synchronize();
}

Status MgDFlashDrafter::import_slot_kv(CudaStream& stream, uint32_t slot, uint32_t prompt_len, const void* src,
                                       uint64_t src_bytes) {
    Impl& m = *impl_;
    if (slot >= m.slots.size()) return bad("import_slot_kv: slot out of range");
    const uint32_t first_pos = mg_df_detail::window_lo(prompt_len, m.cfg.sliding_window);
    const uint32_t w         = prompt_len - first_pos;
    const uint64_t want      = slot_snapshot_bytes(prompt_len);
    if (w == 0u || want == 0u) {
        m.slots[slot].kv_len = prompt_len;
        m.slots[slot].lo     = prompt_len;
        return Status::Ok();
    }
    if (src == nullptr || src_bytes < want) return bad("import_slot_kv: source buffer too small");
    const uint64_t rb    = uint64_t(m.KVl) * 2u;
    const uint32_t s0    = mg_df_detail::ring_slot(first_pos, kMgDfRingCap);
    const uint32_t first = std::min(w, kMgDfRingCap - s0);
    const auto*    q     = static_cast<const uint8_t*>(src);
    for (uint32_t l = 0u; l < m.cfg.num_layers; ++l) {
        for (uint32_t kv = 0u; kv < 2u; ++kv) {
            const uint64_t base = uint64_t(slot) * m.slot_bytes + (uint64_t(l) * 2u + kv) * m.plane_bytes;
            MDF_TRY(stream.copy_h2d_async(m.kv_slab.view(base + uint64_t(s0) * rb, uint64_t(first) * rb), q,
                                          uint64_t(first) * rb));
            if (w > first) {
                MDF_TRY(stream.copy_h2d_async(m.kv_slab.view(base, uint64_t(w - first) * rb),
                                              q + uint64_t(first) * rb, uint64_t(w - first) * rb));
            }
            q += uint64_t(w) * rb;
        }
    }
    MDF_TRY(stream.synchronize());
    m.slots[slot].kv_len = prompt_len;
    m.slots[slot].lo     = first_pos;
    return Status::Ok();
}

Status MgDFlashDrafter::ingest(CudaStream& stream, uint32_t slot, uint32_t pos0, uint32_t n, uint32_t tap_row0) {
    Impl& m = *impl_;
    if (slot >= m.slots.size()) return bad("ingest: slot out of range");
    if (n == 0u) return Status::Ok();
    if (uint64_t(tap_row0) + n > m.tgt.taps_rows) return bad("ingest: tap rows beyond the target tap buffer");
    if (!mg_df_detail::ingest_ok(m.slots[slot], pos0, n, m.cfg.sliding_window))
        return bad("ingest: pos0 > kv_len (hole), position overflow, or ring lost rows below pos0 (re-ingest from 0)");
    return m.ingest_rows(stream, slot, pos0, n, tap_row0);
}

Status MgDFlashDrafter::ingest_batch(CudaStream& stream, const MgDfIngestItem* items, uint32_t count) {
    Impl& m = *impl_;
    if (count == 0u) return Status::Ok();
    if (items == nullptr) return bad("ingest_batch: null items");
    if (count == 1u) return ingest(stream, items[0].slot, items[0].pos0, items[0].n, items[0].tap_row0);
    if (count > 16u) return bad("ingest_batch: count > 16");
    const uint32_t tap0       = items[0].tap_row0;
    uint32_t       total_rows = 0u;
    bool           all_direct = true;
    for (uint32_t i = 0; i < count; ++i) {
        const MgDfIngestItem& it = items[i];
        if (it.slot >= m.slots.size()) return bad("ingest_batch: slot out of range");
        if (it.n == 0u) return bad("ingest_batch: zero-row item");
        for (uint32_t j = 0; j < i; ++j) {
            if (items[j].slot == it.slot) return bad("ingest_batch: duplicate slot");
        }
        if (it.tap_row0 != tap0 + total_rows) return bad("ingest_batch: non-contiguous tap_row0");
        if (!mg_df_detail::ingest_ok(m.slots[it.slot], it.pos0, it.n, m.cfg.sliding_window)) {
            return bad("ingest_batch: pos0 > kv_len, overflow, or window lost");
        }
        if (mg_df_detail::ingest_first_row(it.pos0, it.n) != 0u) all_direct = false;
        total_rows += it.n;
    }
    if (uint64_t(tap0) + total_rows > m.tgt.taps_rows) return bad("ingest_batch: tap rows beyond target tap buffer");
    if (!all_direct) {
        for (uint32_t i = 0; i < count; ++i) {
            MDF_TRY(m.ingest_rows(stream, items[i].slot, items[i].pos0, items[i].n, items[i].tap_row0));
        }
        return Status::Ok();
    }
    MDF_TRY(m.ingest_batch_rows(stream, items, count, tap0, total_rows));
    ++m.batch_ingest_calls_n;
    return Status::Ok();
}

Status MgDFlashDrafter::ingest_append(CudaStream& stream, uint32_t slot, uint32_t pos0, uint32_t n, uint32_t tap_row0) {
    Impl& m = *impl_;
    if (slot >= m.slots.size()) return bad("ingest_append: slot out of range");
    if (n == 0u) return Status::Ok();
    if (uint64_t(tap_row0) + n > m.tgt.taps_rows) return bad("ingest_append: tap rows beyond the target tap buffer");
    if (!mg_df_detail::ingest_append_ok(m.slots[slot], pos0, n)) return bad("ingest_append: pos0 != kv_len");
    return m.ingest_rows(stream, slot, pos0, n, tap_row0);
}

Status MgDFlashDrafter::propose(CudaStream& stream, uint32_t slot, int32_t anchor_tok, uint32_t anchor_pos, uint32_t k_req,
                                MgDFlashProposal* out, bool need_host_pack) {
    Impl& m = *impl_;
    if (out == nullptr) return bad("propose: null out");
    *out = MgDFlashProposal{};
    if (slot >= m.slots.size()) return bad("propose: slot out of range");
    if (k_req == 0u || k_req > m.Hr) return bad("propose: k_req must be in 1..block_size - 1");
    if (anchor_tok < 0 || uint32_t(anchor_tok) >= m.V) return bad("propose: anchor token out of vocab");
    if (uint64_t(anchor_pos) + m.B > 0x7fffffffULL) return bad("propose: anchor_pos out of range");
    mg_df_detail::SlotKv& st = m.slots[slot];
    if (!mg_df_detail::propose_ok(st, anchor_pos, m.cfg.sliding_window))
        return bad("propose: draft KV does not cover the window before anchor_pos");

    kn::MgDfStepParamsDev sp{};
    sp.anchor_pos = static_cast<int32_t>(anchor_pos);
    sp.rows       = static_cast<int32_t>(m.B);
    sp.ids[0]     = anchor_tok;
    for (uint32_t r = 1; r < kn::kMgDfMaxBlock; ++r) sp.ids[r] = m.cfg.mask_token_id;
    MDF_TRY(m.upload_params(stream, sp));

    bool ran = false;
    if (m.graphs) {
        GraphKey key{};
        key.step_kind    = static_cast<uint8_t>(kMgDfStepBody);
        key.rows         = static_cast<uint16_t>(m.B);
        key.batch_bucket = static_cast<uint16_t>(slot + 1u);
        key.spec_mode    = static_cast<uint8_t>(SpecMode::DFlash);
        key.flags        = static_cast<uint8_t>(m.inst & 0xffu);
        uint8_t& w = m.warm[slot];
        if (w == 2u && stream.has_graph(key)) {
            MDF_TRY(stream.launch_graph(key));
            ++m.launches;
            ran = true;
        } else if (w >= 1u) {
            const Status cs = stream.capture_and_launch(key, [&m, &stream, slot]() { return m.body(stream, slot); });
            if (cs.ok()) {
                w = 2u;
                ++m.captures;
                ran = true;
            } else if (m.W > 1u) {
                return cs;  // TP = 2: the peer is inside the same capture; never fall back asymmetrically
            } else {
                m.graphs = false;
            }
        } else {
            w = 1u;  // first use: eager warm-up (lazy kernel setup must not happen inside a capture)
        }
    }
    if (!ran) MDF_TRY(m.body(stream, slot));

    // Wave G8a (TP = 2 rank 1): nothing is read back. Unsynchronized reuse is safe: upload_params cycles kPinParamSlots
    // (8) pinned slots and is called once per propose, while the body's collectives keep this rank's GPU within one
    // step of the peer's synchronized propose; the device `params` / pack buffers are stream-ordered.
    static_assert(kPinParamSlots >= 2u, "unsynchronized propose needs a multi-slot param ring");
    if (!need_host_pack) {
        mg_df_detail::propose_commit(&st, anchor_pos, m.B);
        out->k           = k_req;
        out->from_suffix = false;
        return Status::Ok();
    }

    uint8_t* const host = static_cast<uint8_t*>(m.pin.host_ptr) + kPinOutOff;
    MDF_TRY(stream.copy_d2h_async(host, m.pack.view(0, uint64_t(kn::kMgDfPackInts) * 4u), uint64_t(kn::kMgDfPackInts) * 4u));
    // Runner-up candidates for the engine's tree verify: the merged top-16 of every draft row (same sync as the pack).
    const uint64_t top_bytes = uint64_t(m.Hr) * kMgDfTopK * 4u;
    uint8_t* const pin_base  = static_cast<uint8_t*>(m.pin.host_ptr);
    MDF_TRY(stream.copy_d2h_async(pin_base + kPinTopIdsOff, m.top_ids.view(0, top_bytes), top_bytes));
    MDF_TRY(stream.copy_d2h_async(pin_base + kPinTopValsOff, m.top_vals.view(0, top_bytes), top_bytes));
    // Smart tree (D2): the best-first tree pack rides the same synchronize.
    if (m.df_smart_tree) {
        MDF_TRY(stream.copy_d2h_async(pin_base + kPinTreeOff, m.tree_pack.view(0, sizeof(kn::MgDfTreePackDev)),
                                      sizeof(kn::MgDfTreePackDev)));
    }
    MDF_TRY(stream.synchronize());
    mg_df_detail::propose_commit(&st, anchor_pos, m.B);
    m.decode_proposal_host(host, pin_base + kPinTopIdsOff, pin_base + kPinTopValsOff,
                           m.df_smart_tree ? (pin_base + kPinTreeOff) : nullptr, anchor_tok, k_req, out);
    return Status::Ok();
}

Status MgDFlashDrafter::propose_batch(CudaStream& stream, const MgDfProposeReq* reqs, uint32_t count,
                                      MgDFlashProposal* outs) {
    Impl& m = *impl_;
    if (count == 0u) return Status::Ok();
    if (reqs == nullptr || outs == nullptr) return bad("propose_batch: null argument");
    if (count > kBatchMax) return bad("propose_batch: count exceeds kMgDfMaxBatchSlots");
    for (uint32_t i = 0; i < count; ++i) outs[i] = MgDFlashProposal{};
    if (count == 1u) {
        return propose(stream, reqs[0].slot, reqs[0].anchor_tok, reqs[0].anchor_pos, reqs[0].k_req, &outs[0], true);
    }
    if (!m.batch_propose_on || !m.pin_batch.valid()) {
        for (uint32_t i = 0; i < count; ++i) {
            MDF_TRY(propose(stream, reqs[i].slot, reqs[i].anchor_tok, reqs[i].anchor_pos, reqs[i].k_req, &outs[i], true));
        }
        return Status::Ok();
    }

    // Validate all requests before enqueueing anything (reject duplicate slots so KV rings never alias).
    for (uint32_t i = 0; i < count; ++i) {
        const MgDfProposeReq& r = reqs[i];
        if (r.slot >= m.slots.size()) return bad("propose_batch: slot out of range");
        if (r.k_req == 0u || r.k_req > m.Hr) return bad("propose_batch: k_req must be in 1..block_size - 1");
        if (r.anchor_tok < 0 || uint32_t(r.anchor_tok) >= m.V) return bad("propose_batch: anchor token out of vocab");
        if (uint64_t(r.anchor_pos) + m.B > 0x7fffffffULL) return bad("propose_batch: anchor_pos out of range");
        if (!mg_df_detail::propose_ok(m.slots[r.slot], r.anchor_pos, m.cfg.sliding_window)) {
            return bad("propose_batch: draft KV does not cover the window before anchor_pos");
        }
        for (uint32_t j = 0; j < i; ++j) {
            if (reqs[j].slot == r.slot) return bad("propose_batch: duplicate slot");
        }
    }

    const uint64_t pack_bytes = uint64_t(kn::kMgDfPackInts) * 4u;
    const uint64_t top_bytes  = uint64_t(m.Hr) * kMgDfTopK * 4u;
    uint8_t* const out_base   = static_cast<uint8_t*>(m.pin_batch.host_ptr) + kBatchPinInTotalBytes;

    if (m.batch_sweep_on) {
        // Canonical order: ascending slot id so (slot_mask, count) uniquely identifies every baked KV ring pointer.
        uint32_t order[kBatchMax]    = {0u, 1u, 2u, 3u};
        uint32_t slot_ids[kBatchMax] = {};
        std::sort(order, order + count, [&](uint32_t a, uint32_t b) { return reqs[a].slot < reqs[b].slot; });
        BatchProposeIn bp{};
        uint16_t       slot_mask   = 0u;
        bool           all_under16 = true;
        for (uint32_t bi = 0; bi < count; ++bi) {
            const MgDfProposeReq& r = reqs[order[bi]];
            slot_ids[bi]            = r.slot;
            if (r.slot < 16u) {
                slot_mask = static_cast<uint16_t>(slot_mask | (uint16_t{1u} << r.slot));
            } else {
                all_under16 = false;
            }
            kn::MgDfStepParamsDev& sp = bp.slots[bi].sp;
            sp.anchor_pos             = static_cast<int32_t>(r.anchor_pos);
            sp.rows                   = static_cast<int32_t>(m.B);
            sp.ids[0]                 = r.anchor_tok;
            bp.ids[bi * m.B]          = r.anchor_tok;
            for (uint32_t k = 1u; k < kn::kMgDfMaxBlock; ++k) sp.ids[k] = m.cfg.mask_token_id;
            for (uint32_t k = 1u; k < m.B; ++k) bp.ids[bi * m.B + k] = m.cfg.mask_token_id;
        }
        MDF_TRY(m.upload_batch_params(stream, bp));

        bool ran = false;
        if (m.graphs && all_under16 && slot_mask != 0u) {
            GraphKey key{};
            key.step_kind    = static_cast<uint8_t>(kMgDfStepBodyBatch);
            key.rows         = static_cast<uint16_t>(count);
            key.batch_bucket = slot_mask;
            key.spec_mode    = static_cast<uint8_t>(SpecMode::DFlash);
            key.flags        = static_cast<uint8_t>(m.inst & 0xffu);
            if (stream.has_graph(key)) {
                MDF_TRY(stream.launch_graph(key));
                ++m.launches;
                ran = true;
            } else if (m.batch_warmed_n[count] != 0u && m.batch_graph_caps < kMgBatchTreeMaxGraphCaptures) {
                std::array<uint32_t, kBatchMax> cap_slots{};
                for (uint32_t bi = 0; bi < count; ++bi) cap_slots[bi] = slot_ids[bi];
                const Status cs = stream.capture_and_launch(
                    key, [&m, &stream, cap_slots, count]() { return m.body_batch(stream, cap_slots.data(), count); });
                if (cs.ok()) {
                    ++m.batch_graph_caps;
                    ++m.captures;
                    ran = true;
                } else {
                    // Stop retrying batch graph capture on subsequent steps (matches single-slot propose()).
                    m.batch_graph_caps = kMgBatchTreeMaxGraphCaptures;
                }
            }
        }
        if (!ran) {
            MDF_TRY(m.body_batch(stream, slot_ids, count));
            m.batch_warmed_n[count] = 1u;
        }

        for (uint32_t bi = 0; bi < count; ++bi) {
            uint8_t* const dst = out_base + uint64_t(bi) * kBatchPinOutSlotBytes;
            MDF_TRY(stream.copy_d2h_async(dst + kBatchPinOutPackOff,
                                          m.b_pack.view(uint64_t(bi) * kBatchPackStride, pack_bytes), pack_bytes));
            MDF_TRY(stream.copy_d2h_async(dst + kBatchPinOutTopIdsOff,
                                          m.b_top_ids.view(uint64_t(bi) * top_bytes, top_bytes), top_bytes));
            MDF_TRY(stream.copy_d2h_async(dst + kBatchPinOutTopValOff,
                                          m.b_top_vals.view(uint64_t(bi) * top_bytes, top_bytes), top_bytes));
            if (m.df_smart_tree) {
                MDF_TRY(stream.copy_d2h_async(
                    dst + kBatchPinOutTreeOff,
                    m.b_tree_pack.view(uint64_t(bi) * kBatchTreePackStride, sizeof(kn::MgDfTreePackDev)),
                    sizeof(kn::MgDfTreePackDev)));
            }
        }
        MDF_TRY(stream.synchronize());
        ++m.batch_propose_calls_n;
        ++m.batch_propose_sweeps_n;
        for (uint32_t bi = 0; bi < count; ++bi) {
            const uint32_t        orig = order[bi];
            const MgDfProposeReq& r    = reqs[orig];
            mg_df_detail::propose_commit(&m.slots[r.slot], r.anchor_pos, m.B);
            const uint8_t* const src = out_base + uint64_t(bi) * kBatchPinOutSlotBytes;
            m.decode_proposal_host(src + kBatchPinOutPackOff, src + kBatchPinOutTopIdsOff, src + kBatchPinOutTopValOff,
                                   m.df_smart_tree ? (src + kBatchPinOutTreeOff) : nullptr, r.anchor_tok, r.k_req,
                                   &outs[orig]);
        }
        return Status::Ok();
    }

    // Fallback when batched MXF4 / W4A16 sweep is ineligible: pipeline per-slot bodies into disjoint pinned output slots
    // and perform ONE stream synchronize across all `count` slots instead of `count` serial syncs.
    for (uint32_t i = 0; i < count; ++i) {
        const MgDfProposeReq& r = reqs[i];
        kn::MgDfStepParamsDev sp{};
        sp.anchor_pos = static_cast<int32_t>(r.anchor_pos);
        sp.rows       = static_cast<int32_t>(m.B);
        sp.ids[0]     = r.anchor_tok;
        for (uint32_t k = 1u; k < kn::kMgDfMaxBlock; ++k) sp.ids[k] = m.cfg.mask_token_id;
        MDF_TRY(m.upload_params(stream, sp));
        bool ran = false;
        if (m.graphs) {
            GraphKey key{};
            key.step_kind    = static_cast<uint8_t>(kMgDfStepBody);
            key.rows         = static_cast<uint16_t>(m.B);
            key.batch_bucket = static_cast<uint16_t>(r.slot + 1u);
            key.spec_mode    = static_cast<uint8_t>(SpecMode::DFlash);
            key.flags        = static_cast<uint8_t>(m.inst & 0xffu);
            uint8_t& w       = m.warm[r.slot];
            if (w == 2u && stream.has_graph(key)) {
                MDF_TRY(stream.launch_graph(key));
                ++m.launches;
                ran = true;
            } else if (w >= 1u) {
                const Status cs =
                    stream.capture_and_launch(key, [&m, &stream, sl = r.slot]() { return m.body(stream, sl); });
                if (cs.ok()) {
                    w = 2u;
                    ++m.captures;
                    ran = true;
                } else {
                    m.graphs = false;
                }
            } else {
                w = 1u;
            }
        }
        if (!ran) MDF_TRY(m.body(stream, r.slot));
        uint8_t* const dst = out_base + uint64_t(i) * kBatchPinOutSlotBytes;
        MDF_TRY(stream.copy_d2h_async(dst + kBatchPinOutPackOff, m.pack.view(0, pack_bytes), pack_bytes));
        MDF_TRY(stream.copy_d2h_async(dst + kBatchPinOutTopIdsOff, m.top_ids.view(0, top_bytes), top_bytes));
        MDF_TRY(stream.copy_d2h_async(dst + kBatchPinOutTopValOff, m.top_vals.view(0, top_bytes), top_bytes));
        if (m.df_smart_tree) {
            MDF_TRY(stream.copy_d2h_async(dst + kBatchPinOutTreeOff, m.tree_pack.view(0, sizeof(kn::MgDfTreePackDev)),
                                          sizeof(kn::MgDfTreePackDev)));
        }
    }
    MDF_TRY(stream.synchronize());
    ++m.batch_propose_calls_n;
    for (uint32_t i = 0; i < count; ++i) {
        const MgDfProposeReq& r = reqs[i];
        mg_df_detail::propose_commit(&m.slots[r.slot], r.anchor_pos, m.B);
        const uint8_t* const src = out_base + uint64_t(i) * kBatchPinOutSlotBytes;
        m.decode_proposal_host(src + kBatchPinOutPackOff, src + kBatchPinOutTopIdsOff, src + kBatchPinOutTopValOff,
                               m.df_smart_tree ? (src + kBatchPinOutTreeOff) : nullptr, r.anchor_tok, r.k_req,
                               &outs[i]);
    }
    return Status::Ok();
}

bool MgDFlashDrafter::try_suffix_propose(const std::vector<int32_t>& history, uint32_t k_max, MgDFlashProposal* out) const {
    return mg_df_detail::suffix_propose(std::span<const int32_t>(history.data(), history.size()), k_max, impl_->cfg.block_size,
                                        impl_->suffix, out);
}

bool MgDFlashDrafter::try_suffix_propose_ext(const std::vector<int32_t>& history, uint32_t k_max_ext,
                                             MgDFlashProposal* out) const {
    return mg_df_detail::suffix_propose_ext(std::span<const int32_t>(history.data(), history.size()), k_max_ext,
                                            impl_->suffix_max_k, impl_->cfg.block_size, impl_->suffix, out);
}

uint32_t MgDFlashDrafter::suffix_candidates(const std::vector<int32_t>& history, uint32_t max_k, uint32_t max_matches,
                                            mg_df_detail::SuffixMultiMatch* out) const {
    return mg_df_detail::suffix_lookup_multi(std::span<const int32_t>(history.data(), history.size()),
                                             std::min(max_k, impl_->suffix_max_k), max_matches, impl_->suffix, out);
}

} // namespace stator::muse_glimmer
