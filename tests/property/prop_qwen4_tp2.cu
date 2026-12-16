// tests/property/prop_qwen4_tp2.cu — randomized property suite for Qwen4 TP = 2 (qwen4_tp.hpp / qw4_tp_exact.cu).
//
//   P0 (CPU) Qwen4TpLayout invariants: 35B tp = 1 identity, tp = 2 ranks 0 / 1 (GDN 8 / 8 / 16 heads, conv 4096,
//      Hq_l = 8, Hkv_l = 1, d_ff_l = Is_l = 256 with 256 % 128 == 0 and 256 % 16 == 0, V0 = 124160, V0 % 128 == 0,
//      V0 + V1 == V, contiguous per-tensor ranges, GQA / repeat_interleave head maps), the wired budget (NVFP4 tier
//      ~10.8 GiB per rank, FP8 tier ~18 GiB), the shard table, invalid tp_size / tp_rank / geometry rejection, and
//      randomized configs vs an independent divisibility predicate + exact range tiling.
//   P1 (CPU) TpStepCommand: layout static_asserts, rank 0 -> rank 1 broadcast_step_command round trips over a threaded
//      in-process loopback CollectiveBackend, single-byte in-flight corruption => FormatError, root-side rejection.
//   P2 qw4_tp_slice_* / copy_box / gdn_qkv GPU slicing == host byte extraction (random shapes, offsets, batches),
//      guard bytes intact, invalid arguments => InvalidArgument with nothing written.
//   P3 GDN qkv + conv + z / b / a / A_log / dt_bias + out (BF16 / FP8_PerRow / NVFP4_G16) sliced on the GPU for
//      ranks 0 / 1: bytes == head ranges; per-head GDN outputs BITWISE == the tp = 1 heads; y0 + y1 == y (exact).
//   P4 FullAttn q (per-head interleaved q | gate) / k / v / o: per-head gated attention outputs BITWISE == tp = 1;
//      o0 + o1 == o (exact).
//   P5 MoE FP8_Block128 (+ BF16 shared) and NVFP4_G16 (+ BF16 / FP8_PerRow / NVFP4 shared) routed + gated shared
//      experts: sliced bytes, NVFP4 aux layout (s_block | zero pad | F32 [E]), h BITWISE, out0 + out1 == out (exact).
//   P6 vocab-parallel greedy argmax (pack + all-gather + reduce, scan mode and local-argmax mode) BITWISE == tp = 1
//      qw4_argmax (ids + value bits) incl. cross-rank ties (lowest id), -inf / NaN / negative rows, +-0, boundary ids
//      0, V0 - 1, V0, V - 1; lm_head [V, hidden] row slices (BF16 view + BF16 / FP8_PerRow / NVFP4 DenseWeight tiers,
//      [V, D/2] buffers rejected on every tp_size); full-vocab qw4_tp_vocab_allgather_or_merge bit-identical [R, V].
//   P7 (GPU, tiny Qwen4 bundle) end-to-end Qwen4Engine TP = 2 over the in-process RoCE loopback: rank 0 and rank 1 are
//      created concurrently on two threads (ephemeral loopback key), rank 1 follows rank 0's lockstep commands.
//      a. --spec off, T = 0, CUDA graphs on: prefill + decode tokens == the TP = 1 engine, token for token (a first
//         divergence is only tolerated where the TP = 1 top-2 log-prob gap marks a near tie).
//      b. --spec mtp, T = 0: TP = 2 tokens == TP = 2 spec off EXACTLY (G1 under TP) and == TP = 1, drafts proposed.
//      c. eval_prompt_logprobs (x2) + debug_forward(all_logits, decisions) on P = 9 / 40 / 77 / 200 (1..4 prefill passes
//         and logit blocks; id arrays far beyond kTpMaxCmdTokens travel as the command payload): every call succeeds,
//         every row is compared (failures print their status), TP = 2 is bitwise deterministic. Drift is judged against
//         its cause: TP = 2 rounds each rank's partial sum to BF16 before the AllReduce (2 x L extra roundings), a
//         continuous perturbation -- until it tips a discrete decision (MoE top-k route / QSA top-k groups, recorded on
//         both TP sizes), after which that row and every later (causal) row legitimately diverge further. Rows before
//         the first decision flip: logits rel-L2 <= 1/16, actual-token log-probs within 4 BF16 ULP + 4e-2, argmax ==
//         TP = 1 outside near ties. Later rows: sanity bounds only (a wrong / misplaced shard is O(1)).
//         Regression: >= 8-row logit blocks (P >= 40) used to run the rank-ASYMMETRIC vocab-shard lm_head through
//         cuBLASLt ([rows, V0] vs [rows, V1]) and failed; TP lm_head GEMVs now always take the exact in-house kernel.
//      e. exact TP = 2 cross-path invariants: e1 serving greedy tokens (vocab-parallel top-1, captured decode graphs)
//         == debug_forward greedy tokens (all-gathered logits + greedy sampler); e2 G0 under TP = 2 (R = 4 verify logits
//         bitwise == 4 x R = 1 decode logits).
//      d. lifecycle: rank 1 start() returns at once and refuses submit / prompt_logprobs; ServerInfo::tp_size == 2;
//         rank 0 stop() => rank 1 is_ready() false within 10 s, rank 1 stop() joins at once; each engine's CudaDevice
//         live bytes are unchanged across warm requests (exact accounting via a test-only hook -- the OS-wide
//         cudaMemGetInfo of a unified-memory GB10 moves with the page cache and other processes and is only printed).
//   P8a (CPU) v24 draft scan ranges: tp_draft_scan_range (legacy shortlist N) / tp_draft_scan_split (explicit head /
//      tail, overlap, (0, 0), empty shards) give per-rank (head, tail) whose qw4_draft_scan_plan rows partition the
//      TP = 1 scan set with every row visited exactly once; legacy N == explicit (N, N ? 512 : 0).
//   P8b (GPU) mode-A vocab top-1 all-reduce at rows 1..16: invalid local ids (-1, >= V_local) => no candidate, +-0
//      cross-rank ties (lowest id, rank 0's value bits), -inf / subnormal / max values == host merge on both ranks.
//   P8 (GPU) v24 sharded HeadScreen: per-rank qw4_head_screen_candidates (out_logit) / qw4_head_screen_batch
//      (out_logits, buckets 1..16, active_count < bucket) on lm_head shards + mode-A all-reduce == TP = 1 HeadScreen ==
//      exact BF16 GEMV argmax (ids + logit bits, ties -> lowest id), FP8-only and NVFP4-first screens; out_logits ==
//      exact GEMV logit at the token; dead slots (-1, qNaN) with out_logits and untouched without; planted cross-rank /
//      intra-rank exact ties, all-zero x rows (every logit +0), zero / BF16-subnormal / +-3e4 rows, negative worlds.
//   P9 (GPU) v24 sharded NVFP4 draft head: (a) synthetic records through qw4_tp_draft_top2_allreduce (key order,
//      NaN / -0 canonicalisation, cross-rank ties, runner-up on the same / other rank, 1-row / 0-row ranks, subnormal
//      differences flushed like sub.ftz, -inf - -inf); (b) randomized per-rank heads (legacy shortlist split by
//      tp_draft_scan_range, explicit head / tail ranges incl. overlap and skipped ranks, fit_grid / fused on / off)
//      => token, margin and global record BITWISE == TP = 1 qw4_head_screen_draft_nvfp4; out_top2 never perturbs the
//      token / margin; the TP = 1 null-backend all-reduce == the direct head.
//   P10 (GPU, tiny bundle) v24 engine wiring (v24-wire-tp2-fast) on real TP = 2 engine pairs (RoCE loopback, which
//      implements the fused all_reduce_bf16_hc_write): a. v24 c = 1 spec off == TP = 1 (near ties), every AllReduce +
//      HcWrite fused, every greedy head sharded-HeadScreen; a'. warm repeat bitwise + zero graph re-recordings;
//      b. BatchDecode c = 4 (staggered max_tokens) / c = 3 (dead slot) == c = 1 bitwise via the sharded batched screen;
//      c. live STATOR_NO_V24_ROCE_FAST / STATOR_NO_V24_TP2_HEADSCREEN flips (alone, both, back): tokens bitwise, the
//      flipped path's record-time counters move and graphs are re-recorded under the new key bits only (no stale
//      replay); d. spec mtp (shortlist N = 64 => explicit per-shard draft scans): NVFP4 / FP8-screen / exact draft
//      heads per live flag, T = 0 tokens == spec off EXACTLY; e. rollbacks set at startup (HeadScreen never built, agreed
//      by both ranks), then unset live: fused hc_write resumes, heads stay exact, tokens bitwise.
//   P6b (GPU) cuBLASLt (prefill_bf16_gemm) vs the exact BF16 GEMV on the lm_head shard shapes: never an error, bitwise
//      equal when handled (dyadic data) -- separates a deterministic cuBLASLt failure from a stalled collective.
//      Bundle: $STATOR_QWEN4_FIXTURE_DIR/tiny.stator or ./qwen4_forward_fixture/tiny.stator (tests/qwen4/
//      test_qwen4_forward writes it); absent => SKIP. CUDA_MODULE_LOADING=EAGER is set before CUDA starts (one GPU hosts
//      both ranks: a lazy module load could otherwise wait behind the peer's spinning collective kernel).
//
// Exactness of the "partial sums" checks: activations entering every row-parallel (K-split) projection are snapped to
// a 2^-8 fixed-point grid (|v| <= 2^10) and all weights are dyadic with bounded exponents, so every product / partial
// sum is an integer multiple of 2^-27 below 2^26 => exactly representable in FP64, and the rank sum is EXACT.
//
// Seed / trials: `--seed` / STATOR_PROP_SEED, `--trials` / STATOR_PROP_TRIALS (scale; default 8 => ~260 trials).
// Exit code: 0 pass, 1 failure, 77 no CUDA device (after the CPU properties pass), 2 usage.

#include "models/qwen4/kernels/qw4_graph_ctrl.cuh"  // v24: HeadScreen / NVFP4 draft head, Qw4DraftTop2, scan plans
#include "models/qwen4/kernels/qw4_nvfp4_dispatch.hpp"
#include "models/qwen4/kernels/qw4_prefill_dispatch.hpp"
#include "models/qwen4/kernels/qwen4_kernels.hpp"
#include "models/qwen4/qwen4_batch_decode.hpp"  // Qw4BatchCtrl (batched HeadScreen)
#include "models/qwen4/qwen4_graph.hpp"
#include "models/qwen4/qwen4_tp.hpp"
#include "models/qwen4/qwen4_weights.hpp"

#include "format/bundle_mmap.hpp" // peek_bundle_info
#include "stator/collective.hpp"
#include "stator/cuda_ctx.hpp"
#include "stator/engine.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <condition_variable>
#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

using stator::BufferView;
using stator::CollectiveBackend;
using stator::CudaBuffer;
using stator::CudaDevice;
using stator::CudaStream;
using stator::ErrorCode;
using stator::QuantKind;
using stator::Status;
using namespace stator::qwen4;
namespace nv  = stator::qwen4::nvfp4;
namespace tpk = stator::qwen4::tp;

static_assert(sizeof(TpStepCommand) == 304, "TpStepCommand wire size");
static_assert(offsetof(TpStepCommand, magic) == 0 && offsetof(TpStepCommand, cmd_kind) == 4 &&
                  offsetof(TpStepCommand, seq) == 8 && offsetof(TpStepCommand, slot_id) == 16 &&
                  offsetof(TpStepCommand, pos0) == 20 && offsetof(TpStepCommand, rows) == 24 &&
                  offsetof(TpStepCommand, k_draft) == 28 && offsetof(TpStepCommand, tokens) == 40 &&
                  offsetof(TpStepCommand, checksum) == 296,
              "TpStepCommand offsets");
static_assert(std::is_trivially_copyable_v<TpStepCommand> && std::is_standard_layout_v<TpStepCommand>,
              "TpStepCommand is a POD wire struct");
static_assert(std::has_unique_object_representations_v<TpStepCommand>, "TpStepCommand has no padding");

// Test-only hook defined in qwen4_graph.cpp (no public header): live CudaDevice allocation bytes of an engine.
namespace stator::qwen4 {
uint64_t qw4_v23_engine_live_bytes_for_test(const Qwen4Engine& eng) noexcept;
// v24 (qwen4_graph.cpp, test-only): process-wide record-time counters in V24TpCounter order; returns their count.
uint32_t qw4_v24_tp2_counts_for_test(uint64_t* out, uint32_t n, bool reset) noexcept;
}

namespace {

constexpr uint64_t kDefaultSeed   = 0x7A2D5EED20261215ULL;
constexpr uint32_t kDefaultTrials = 8;

// =================================================================================================================
// Reporting / RNG
// =================================================================================================================
uint64_t g_seed     = kDefaultSeed;
uint32_t g_trials   = kDefaultTrials;
int      g_checks   = 0;
int      g_failures = 0;

void vreport(bool ok, bool always, const char* f, va_list ap) {
    ++g_checks;
    if (!ok) ++g_failures;
    if (ok && !always) return;
    std::printf("  [%s] ", ok ? "PASS" : "FAIL");
    std::vprintf(f, ap);
    if (!ok) std::printf("   (reproduce: --seed 0x%016" PRIx64 " --trials %u)", g_seed, g_trials);
    std::printf("\n");
}
// Always printed.
__attribute__((format(printf, 2, 3))) bool check(bool ok, const char* f, ...) {
    va_list ap;
    va_start(ap, f);
    vreport(ok, true, f, ap);
    va_end(ap);
    return ok;
}
// Printed on failure only (per-trial detail).
__attribute__((format(printf, 2, 3))) bool expect(bool ok, const char* f, ...) {
    va_list ap;
    va_start(ap, f);
    vreport(ok, false, f, ap);
    va_end(ap);
    return ok;
}
void section(const char* t) { std::printf("\n== %s ==\n", t); }

struct Rng {
    uint64_t s = 0;
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z          = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z          = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    uint32_t below(uint32_t n) { return n == 0 ? 0u : uint32_t(next() % n); }
    uint32_t range(uint32_t lo, uint32_t hi) { return lo + below(hi - lo + 1u); }  // inclusive
    bool     coin() { return (next() & 1u) != 0; }
};
Rng rng_for(uint32_t prop, uint32_t trial) {
    Rng r;
    r.s = g_seed ^ (uint64_t(prop) << 52) ^ (uint64_t(trial) * 0xD1B54A32D192ED03ULL);
    r.next();
    return r;
}

bool parse_u64(const char* s, uint64_t* out) {
    if (s == nullptr || *s == '\0') return false;
    char* end = nullptr;
    errno     = 0;
    const unsigned long long v = std::strtoull(s, &end, 0);
    if (errno != 0 || end == nullptr || *end != '\0') return false;
    *out = v;
    return true;
}

// =================================================================================================================
// Numerics helpers (dyadic generators, FP64 oracle pieces)
// =================================================================================================================
uint32_t f2u(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
float    u2f(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
double   bf2d(uint16_t b) { return double(u2f(uint32_t(b) << 16)); }
uint16_t dyadic_bf16(Rng& r) { return f32_to_bf16_rne(std::ldexp(float(int(r.range(0, 30)) - 15), -6)); }
double   e2m1(uint8_t nib) {
    static const double kLut[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    const double v = kLut[nib & 7u];
    return (nib & 8u) != 0 ? -v : v;
}
// E4M3 with exponent field in [6, 9] (|v| in [0.5, 7.5], 3-bit mantissa): exact, bounded, never NaN.
uint8_t gen_e4m3(Rng& r, bool allow_neg) {
    const uint32_t s = allow_neg && r.coin() ? 1u : 0u;
    return uint8_t((s << 7) | (r.range(6, 9) << 3) | r.below(8));
}
double snap(double v) {
    const double q = std::nearbyint(v * 256.0) / 256.0;
    return std::max(-1024.0, std::min(1024.0, q));
}
double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }
double silu(double x) { return x * sigmoid(x); }
std::vector<double> gen_x(Rng& r, size_t n) {  // dyadic activations in [-2, 2]
    std::vector<double> x(n);
    for (double& v : x) v = double(int(r.range(0, 64)) - 32) / 16.0;
    return x;
}
std::vector<uint16_t> gen_bf16(Rng& r, size_t n) {
    std::vector<uint16_t> v(n);
    for (uint16_t& b : v) b = dyadic_bf16(r);
    return v;
}

// Byte box extraction: src [batch, rows, pitch] -> [batch, rc, cw] from (r0, c0).
std::vector<uint8_t> host_box(const std::vector<uint8_t>& src, uint32_t batch, uint32_t rows, uint64_t pitch,
                              uint32_t r0, uint32_t rc, uint64_t c0, uint64_t cw) {
    std::vector<uint8_t> out(size_t(batch) * rc * cw);
    for (uint32_t b = 0; b < batch; ++b) {
        for (uint32_t i = 0; i < rc; ++i) {
            std::memcpy(out.data() + (size_t(b) * rc + i) * cw, src.data() + (size_t(b) * rows + r0 + i) * pitch + c0,
                        size_t(cw));
        }
    }
    return out;
}
template <class T>
std::vector<uint8_t> as_bytes(const std::vector<T>& v) {
    std::vector<uint8_t> b(v.size() * sizeof(T));
    if (!b.empty()) std::memcpy(b.data(), v.data(), b.size());
    return b;
}
template <class T>
std::vector<T> from_bytes(const std::vector<uint8_t>& b) {
    std::vector<T> v(b.size() / sizeof(T));
    if (!v.empty()) std::memcpy(v.data(), b.data(), v.size() * sizeof(T));
    return v;
}

// =================================================================================================================
// Host dense projection [n, k] (BF16 / FP8_PerRow / NVFP4_G16) + stacked experts [e, n, k] (FP8_Block128 / NVFP4)
// =================================================================================================================
struct HostDense {
    QuantKind            q = QuantKind::None;
    uint32_t             n = 0, k = 0;
    std::vector<uint8_t> w;          // BF16 bytes | E4M3 [n, k] | packed E2M1 [n, k / 2]
    std::vector<float>   row_scale;  // FP8_PerRow [n]
    std::vector<uint8_t> s_block;    // NVFP4 [n, k / 16]
    float                s_tensor = 1.0f;
    double at(uint32_t r, uint32_t c) const {
        if (q == QuantKind::None) {
            uint16_t b;
            std::memcpy(&b, &w[(size_t(r) * k + c) * 2u], 2);
            return bf2d(b);
        }
        if (q == QuantKind::FP8_PerRow) return double(e4m3_to_f32(w[size_t(r) * k + c])) * double(row_scale[r]);
        const uint8_t byte = w[size_t(r) * (k / 2u) + c / 2u];
        return double(s_tensor) *
               (double(e4m3_to_f32(s_block[size_t(r) * (k / 16u) + c / 16u])) * e2m1((c & 1u) ? (byte >> 4) : (byte & 15u)));
    }
};

HostDense gen_dense(Rng& r, QuantKind q, uint32_t n, uint32_t k) {
    HostDense h;
    h.q = q;
    h.n = n;
    h.k = k;
    if (q == QuantKind::None) {
        h.w = as_bytes(gen_bf16(r, size_t(n) * k));
    } else if (q == QuantKind::FP8_PerRow) {
        h.w.resize(size_t(n) * k);
        for (uint8_t& b : h.w) b = gen_e4m3(r, true);
        h.row_scale.resize(n);
        for (float& s : h.row_scale) s = std::ldexp(1.0f, -int(r.range(2, 5)));
    } else {
        h.w.resize(size_t(n) * (k / 2u));
        for (uint8_t& b : h.w) b = uint8_t(r.next());
        h.s_block.resize(size_t(n) * (k / 16u));
        for (uint8_t& b : h.s_block) b = gen_e4m3(r, false);
        h.s_tensor = std::ldexp(1.0f, -int(r.range(4, 6)));
    }
    return h;
}

// Expected host slice (rows or K columns) of a dense projection.
HostDense host_slice(const HostDense& f, TpSplitAxis axis, TpRange rg) {
    HostDense      o  = f;
    const bool     rw = axis == TpSplitAxis::Rows;
    const uint32_t r0 = rw ? rg.offset : 0u, rc = rw ? rg.count : f.n;
    o.n               = rc;
    o.k               = rw ? f.k : rg.count;
    const uint64_t eb2 = f.q == QuantKind::None ? 4u : (f.q == QuantKind::FP8_PerRow ? 2u : 1u);  // 2 * elem bytes
    const uint64_t c0 = rw ? 0u : uint64_t(rg.offset) * eb2 / 2u, cw = uint64_t(o.k) * eb2 / 2u;
    o.w = host_box(f.w, 1, f.n, uint64_t(f.k) * eb2 / 2u, r0, rc, c0, cw);
    if (f.q == QuantKind::FP8_PerRow && rw) {
        o.row_scale.assign(f.row_scale.begin() + rg.offset, f.row_scale.begin() + rg.end());
    }
    if (f.q == QuantKind::NVFP4_G16) {
        o.s_block = host_box(f.s_block, 1, f.n, f.k / 16u, r0, rc, rw ? 0u : rg.offset / 16u, o.k / 16u);
    }
    return o;
}
// Concatenated row segments (GDN [q | k | v]).
HostDense host_rows_cat(const HostDense& f, const std::vector<TpRange>& segs) {
    HostDense o = f;
    o.n         = 0;
    o.w.clear();
    o.row_scale.clear();
    o.s_block.clear();
    for (const TpRange& s : segs) {
        const HostDense p = host_slice(f, TpSplitAxis::Rows, s);
        o.n += p.n;
        o.w.insert(o.w.end(), p.w.begin(), p.w.end());
        o.row_scale.insert(o.row_scale.end(), p.row_scale.begin(), p.row_scale.end());
        o.s_block.insert(o.s_block.end(), p.s_block.begin(), p.s_block.end());
    }
    return o;
}
bool same(const HostDense& a, const HostDense& b) {
    return a.q == b.q && a.n == b.n && a.k == b.k && a.w == b.w && as_bytes(a.row_scale) == as_bytes(b.row_scale) &&
           a.s_block == b.s_block && f2u(a.s_tensor) == f2u(b.s_tensor);
}

// =================================================================================================================
// Threaded in-process loopback CollectiveBackend (world 2). all_gather_bf16 / broadcast_bytes block until both ranks
// arrive (30 s timeout => Busy), then move raw bytes: rank q's block lands at recv + q * bytes.
// =================================================================================================================
class LoopbackHub {
public:
    explicit LoopbackHub(int world) : world_(world) {}
    int  world() const { return world_; }
    bool arrive() {
        std::unique_lock<std::mutex> lk(bmu_);
        const uint64_t gen = gen_;
        if (++arrived_ == world_) {
            arrived_ = 0;
            ++gen_;
            cv_.notify_all();
            return true;
        }
        return cv_.wait_for(lk, std::chrono::seconds(30), [&] { return gen_ != gen; });
    }
    std::mutex           mu;
    std::vector<uint8_t> bcast;
    int                  corrupt_byte = -1;  // rank 0 flips this byte in flight (>= 0)
    BufferView           send[2];
    uint64_t             send_bytes[2] = {0, 0};

private:
    int                     world_;
    std::mutex              bmu_;
    std::condition_variable cv_;
    int                     arrived_ = 0;
    uint64_t                gen_     = 0;
};

Status timeout() { return Status::Err(ErrorCode::Busy, "loopback: peer timeout"); }

class LoopbackComm final : public CollectiveBackend {
public:
    LoopbackComm(LoopbackHub* hub, int rank) : hub_(hub), rank_(rank) {}
    int    rank() const noexcept override { return rank_; }
    int    world_size() const noexcept override { return hub_->world(); }
    bool   is_distributed() const noexcept override { return true; }
    Status all_reduce_bf16(const BufferView&, size_t, CudaStream&) override {
        return Status::Err(ErrorCode::Unsupported, "loopback: all_reduce unused (TP vocab paths never all-reduce)");
    }
    Status all_reduce_f32(const BufferView&, size_t, CudaStream&) override {
        return Status::Err(ErrorCode::Unsupported, "loopback: all_reduce unused (TP vocab paths never all-reduce)");
    }
    Status all_gather_bf16(const BufferView& send, const BufferView& recv, size_t count, CudaStream& s) override {
        const uint64_t bytes = uint64_t(count) * 2u, world = uint64_t(hub_->world());
        Status         st    = s.synchronize();
        const bool     ok    = st.ok() && (bytes == 0 || (send.size >= bytes && recv.size >= bytes * world));
        {
            std::lock_guard<std::mutex> lk(hub_->mu);
            hub_->send[rank_]       = send;
            hub_->send_bytes[rank_] = ok ? bytes : UINT64_MAX;
        }
        if (!hub_->arrive()) return timeout();
        bool agree = true;
        for (uint64_t q = 0; q < world; ++q) agree = agree && hub_->send_bytes[q] == bytes;
        if (agree && bytes > 0) {
            for (uint64_t q = 0; q < world && st.ok(); ++q) st = s.copy_d2d_async(recv.slice(q * bytes, bytes), hub_->send[q], bytes);
            if (st.ok()) st = s.synchronize();
        }
        if (!hub_->arrive()) return timeout();
        return agree ? st : Status::Err(ErrorCode::InvalidArgument, "loopback: mismatched all_gather");
    }
    Status broadcast_bytes(void* buf, size_t bytes) override {
        if (rank_ == 0) {
            std::lock_guard<std::mutex> lk(hub_->mu);
            hub_->bcast.assign(static_cast<uint8_t*>(buf), static_cast<uint8_t*>(buf) + bytes);
            if (hub_->corrupt_byte >= 0 && size_t(hub_->corrupt_byte) < bytes) hub_->bcast[size_t(hub_->corrupt_byte)] ^= 0x5Au;
        }
        if (!hub_->arrive()) return timeout();
        Status st = Status::Ok();
        if (rank_ != 0) {
            std::lock_guard<std::mutex> lk(hub_->mu);
            if (hub_->bcast.size() != bytes) {
                st = Status::Err(ErrorCode::InvalidArgument, "loopback: broadcast size mismatch");
            } else if (bytes > 0) {
                std::memcpy(buf, hub_->bcast.data(), bytes);
            }
        }
        if (!hub_->arrive()) return timeout();
        return st;
    }
    Status barrier() override { return hub_->arrive() ? Status::Ok() : timeout(); }

private:
    LoopbackHub* hub_;
    int          rank_;
};

// Runs rank 0 on this thread and rank 1 on a helper thread.
template <class F0, class F1>
void run_pair(F0&& f0, F1&& f1) {
    std::thread t([&] { f1(); });
    f0();
    t.join();
}

// =================================================================================================================
// Configs
// =================================================================================================================
struct CfgSpec {
    uint32_t layers = 4, full_every = 4, hidden = 128, hk = 2, hv = 4, heads = 4, kv = 2, head_dim = 64;
    uint32_t experts = 8, top_k = 2, inter = 128, shared = 128, vocab = 640, hc_lowrank = 64;
    bool     mtp = false, ple = false;
};
CfgSpec spec_35b() {
    CfgSpec s;
    s.layers = k35bLayers; s.hidden = k35bHidden; s.hk = k35bLinKHeads; s.hv = k35bLinVHeads; s.heads = k35bHeads;
    s.kv = k35bKvHeads; s.head_dim = k35bHeadDim; s.experts = k35bExperts; s.top_k = k35bTopK; s.inter = k35bMoeInter;
    s.shared = k35bSharedInter; s.vocab = k35bVocab; s.hc_lowrank = k35bHcLowrank; s.mtp = true; s.ple = true;
    return s;
}
Qwen4Config make_cfg(const CfgSpec& s) {
    Qwen4Config c;
    c.hidden = s.hidden; c.vocab = s.vocab; c.num_layers = s.layers; c.hc_count = 4; c.hc_lowrank = s.hc_lowrank;
    c.num_heads = s.heads; c.num_kv_heads = s.kv; c.head_dim = s.head_dim; c.rotary_dim = 64;
    c.idx_heads = k35bIndexerHeads; c.idx_head_dim = kQsaDim; c.idx_budget = 8; c.idx_ratio = kQsaRatio;
    c.lin_k_heads = s.hk; c.lin_v_heads = s.hv; c.lin_k_dim = kGdnHeadDim; c.lin_v_dim = kGdnHeadDim;
    c.conv_kernel = kGdnConvTaps; c.num_experts = s.experts; c.top_k = s.top_k; c.moe_inter = s.inter;
    c.shared_inter = s.shared; c.mtp_layers = s.mtp ? 1u : 0u; c.mtp_included = s.mtp;
    c.is_full.assign(s.layers, 0);
    c.sub_index.assign(s.layers, 0);
    for (uint32_t i = 0; i < s.layers; ++i) {
        if (((i + 1u) % s.full_every) == 0) {
            c.is_full[i] = 1;
            c.sub_index[i] = c.num_full();
            c.full_layers.push_back(i);
        } else {
            c.sub_index[i] = c.num_gdn();
            c.gdn_layers.push_back(i);
        }
    }
    c.ple.present   = s.ple;
    c.ple.embed_dim = s.ple ? s.hidden : 0u;
    return c;
}
bool is_inval(const Status& st) { return st.code == ErrorCode::InvalidArgument; }

// =================================================================================================================
// P0 (CPU) layout invariants
// =================================================================================================================
void prop_layout(uint32_t trials) {
    section("P0 Qwen4TpLayout invariants (35B tp=1 / tp=2 ranks 0,1 + randomized configs)");
    const int         f0  = g_failures;
    const Qwen4Config c35 = make_cfg(spec_35b());
    const uint32_t    V   = k35bVocab;
    Qwen4TpLayout     L1, L[2];
    check(Qwen4TpLayout::create(c35, 1, 0, &L1).ok() && Qwen4TpLayout::create(c35, 2, 0, &L[0]).ok() &&
              Qwen4TpLayout::create(c35, 2, 1, &L[1]).ok(),
          "35B: create tp=1 rank 0 and tp=2 ranks 0 / 1");
    check(L1.gdn_hk_local == 16 && L1.gdn_hv_local == 32 && L1.gdn_conv_dim_local == c35.gdn_conv_dim() &&
              L1.attn_hq_local == 16 && L1.attn_hkv_local == 2 && L1.moe_inter_local == 512 &&
              L1.vocab_split == V && L1.vocab_rows == TpRange{0, V} && L1.allreduces_per_token() == 0,
          "tp=1 is the identity layout (V0 = V, no AllReduce)");
    for (uint32_t r = 0; r < 2; ++r) {
        const Qwen4TpLayout& l = L[r];
        bool map_ok = true;
        for (uint32_t j = 0; j < l.gdn_hv_local; ++j) {
            map_ok = map_ok && l.gdn_k_heads.offset + l.gdn_local_k_head_of_v(j) == (l.gdn_v_heads.offset + j) / 2u;
        }
        for (uint32_t h = 0; h < l.attn_hq_local; ++h) {  // query head h reads KV head h / (Hq / Hkv)
            map_ok = map_ok && (l.attn_q_heads.offset + h) / (16u / 2u) == l.attn_kv_heads.offset + h / (8u / 1u);
        }
        check(l.gdn_hk_local == 8 && l.gdn_hv_local == 16 && l.gdn_conv_dim_local == 4096 && l.attn_hq_local == 8 &&
                  l.attn_hkv_local == 1 && l.moe_inter_local == 256 && l.shared_inter_local == 256 &&
                  (l.moe_inter_local % 128) == 0 && (l.moe_inter_local % 16) == 0 &&
                  l.gdn_qkv_q_rows() == TpRange{r * 1024, 1024} && l.gdn_qkv_k_rows() == TpRange{2048 + r * 1024, 1024} &&
                  l.gdn_qkv_v_rows() == TpRange{4096 + r * 2048, 2048} && l.gdn_out_cols() == TpRange{r * 2048, 2048} &&
                  l.attn_q_rows() == TpRange{r * 4096, 4096} && l.attn_kv_rows() == TpRange{r * 256, 256} &&
                  l.attn_o_cols() == TpRange{r * 2048, 2048} && l.moe_ff == TpRange{r * 256, 256} && map_ok &&
                  l.allreduces_per_token() == 2u * 41u,
              "35B tp=2 rank %u: GDN 8/8/16 heads, conv 4096, Hq_l 8, Hkv_l 1, d_ff_l 256 (%%128, %%16), ranges, maps", r);
        check(l.validate_quant(TpQuantPlan::nvfp4_tier()).ok() && l.validate_quant(TpQuantPlan::fp8_tier()).ok(),
              "35B tp=2 rank %u: NVFP4 and FP8 tiers divide with zero padding", r);
    }
    check(L[0].vocab_split == 124160 && (L[0].vocab_split % kTpVocabAlign) == 0 &&
              L[0].vocab_rows.count + L[1].vocab_rows.count == V && L[1].vocab_rows.offset == L[0].vocab_rows.end() &&
              L[1].vocab_rows.end() == V,
          "vocab-parallel: V0 = %u (%% 128 == 0), V0 + V1 == V = %u", L[0].vocab_split, V);
    const TpWiredEstimate n1 = L1.estimate_wired_bytes(TpQuantPlan::nvfp4_tier());
    const TpWiredEstimate n2 = L[0].estimate_wired_bytes(TpQuantPlan::nvfp4_tier());
    const TpWiredEstimate n3 = L[1].estimate_wired_bytes(TpQuantPlan::nvfp4_tier());
    const TpWiredEstimate f2 = L[0].estimate_wired_bytes(TpQuantPlan::fp8_tier());
    const uint64_t        d2 = 2u * n2.sharded_bytes > n1.sharded_bytes ? 2u * n2.sharded_bytes - n1.sharded_bytes
                                                                        : n1.sharded_bytes - 2u * n2.sharded_bytes;
    check(n2.total_gib() > 10.5 && n2.total_gib() < 11.0 && n2.total_bytes == n3.total_bytes &&
              n1.replicated_bytes == n2.replicated_bytes && d2 < (1ull << 20) && f2.total_gib() > 16.5 &&
              f2.total_gib() < 19.5 && f2.total_bytes > n2.total_bytes,
          "wired per rank: NVFP4 tier %.3f GiB (tp=1 %.3f), FP8 tier %.3f GiB; sharded halves", n2.total_gib(),
          n1.total_gib(), f2.total_gib());
    const TpTensor rep[] = {TpTensor::Embed,    TpTensor::Ple,       TpTensor::FinalMixer, TpTensor::HcDown,
                            TpTensor::HcInject, TpTensor::GdnNorm,   TpTensor::AttnQNorm,  TpTensor::IdxQk,
                            TpTensor::IdxKNorm, TpTensor::MoeRouter, TpTensor::SharedGateScalar, TpTensor::MtpFcHidden};
    bool table = tp_shard_of(TpTensor::LmHead) == TpShard::VocabSplit && tp_shard_of(TpTensor::GdnOut) == TpShard::ColSplit &&
                 tp_shard_of(TpTensor::AttnO) == TpShard::ColSplit && tp_shard_of(TpTensor::MoeDown) == TpShard::ColSplit &&
                 tp_shard_of(TpTensor::SharedDown) == TpShard::ColSplit && tp_shard_of(TpTensor::GdnQkv) == TpShard::RowSplit &&
                 tp_shard_of(TpTensor::AttnQ) == TpShard::RowSplit && tp_shard_of(TpTensor::MoeGate) == TpShard::RowSplit;
    for (TpTensor t : rep) table = table && tp_shard_of(t) == TpShard::Replicated;
    const Qwen4Config lc = L[1].make_local_config(c35);
    check(table && lc.gdn_conv_dim() == 4096 && lc.num_heads == 8 && lc.num_kv_heads == 1 && lc.moe_inter == 256,
          "shard table (embed / PLE / HC / norms / indexer / router / sh_gate_scalar replicated) + local config");

    // Invalid tp_size / tp_rank / geometry.
    Qwen4TpLayout x;
    CfgSpec       bad_kv = spec_35b();
    bad_kv.kv           = 1;
    CfgSpec bad_hv      = spec_35b();
    bad_hv.hv           = 24;
    CfgSpec odd_ff      = spec_35b();
    odd_ff.inter        = 513;
    CfgSpec ff384       = spec_35b();
    ff384.inter         = 384;  // d_ff_l = 192: FP8_Block128 rejects, NVFP4 (192 % 64 == 0) accepts
    CfgSpec ff320       = spec_35b();
    ff320.inter         = 320;  // d_ff_l = 160: % 16 ok, % 64 (kernel K) rejects
    Qwen4TpLayout l384, l320;
    TpQuantPlan   nv_sh = TpQuantPlan::fp8_tier();
    nv_sh.shared        = QuantKind::NVFP4_G16;
    check(is_inval(Qwen4TpLayout::create(c35, 0, 0, &x)) && is_inval(Qwen4TpLayout::create(c35, 3, 0, &x)) &&
              is_inval(Qwen4TpLayout::create(c35, 4, 1, &x)) && is_inval(Qwen4TpLayout::create(c35, 2, 2, &x)) &&
              is_inval(Qwen4TpLayout::create(c35, 1, 1, &x)) && is_inval(Qwen4TpLayout::create(c35, 2, 0, nullptr)) &&
              is_inval(Qwen4TpLayout::create(make_cfg(bad_kv), 2, 0, &x)) &&
              is_inval(Qwen4TpLayout::create(make_cfg(bad_hv), 2, 0, &x)) &&
              is_inval(Qwen4TpLayout::create(make_cfg(odd_ff), 2, 1, &x)) &&
              Qwen4TpLayout::create(make_cfg(ff384), 2, 0, &l384).ok() &&
              is_inval(l384.validate_quant(TpQuantPlan::fp8_tier())) &&
              l384.validate_quant(TpQuantPlan::nvfp4_tier()).ok() &&
              Qwen4TpLayout::create(make_cfg(ff320), 2, 0, &l320).ok() &&
              is_inval(l320.validate_quant(TpQuantPlan::nvfp4_tier())) && is_inval(L[0].validate_quant(nv_sh)),
          "invalid tp_size {0,3,4} / tp_rank >= tp_size / Hkv=1 / Hv%%Hk / odd d_ff / FP8 d_ff_l=192 / NVFP4 d_ff_l=160 "
          "/ quantised shared + FP8 experts rejected");

    // Randomized configs vs an independent predicate + exact tiling of every per-rank range.
    static const uint32_t kVocab[] = {1, 2, 100, 127, 128, 129, 255, 256, 257, 4095, 151936, 248320};
    for (uint32_t t = 0; t < trials; ++t) {
        Rng     rng = rng_for(0, t);
        CfgSpec s;
        s.hk       = rng.range(1, 16);
        s.hv       = s.hk * rng.range(1, 3);
        s.kv       = rng.range(1, 4);
        s.heads    = s.kv * rng.range(1, 4);
        s.head_dim = 64u << rng.below(3);
        s.inter    = 32u * rng.range(1, 24);
        s.shared   = 32u * rng.range(1, 24);
        s.vocab    = rng.coin() ? kVocab[rng.below(12)] : rng.range(1, 300000);
        if (rng.below(6) == 0) s.inter += 1;
        const uint32_t tp = rng.below(4), rank = rng.below(3);
        const bool exp_ok = (tp == 1 || tp == 2) && rank < tp && s.hk % tp == 0 && s.hv % tp == 0 && s.heads % tp == 0 &&
                            s.kv % tp == 0 && s.inter % tp == 0 && s.shared % tp == 0;
        const Qwen4Config c = make_cfg(s);
        Qwen4TpLayout     l;
        const Status      st = Qwen4TpLayout::create(c, tp, rank, &l);
        if (!expect(st.ok() == exp_ok, "trial %u: create(tp=%u, rank=%u) ok=%d expected %d (%s)", t, tp, rank,
                    int(st.ok()), int(exp_ok), st.message.c_str()) ||
            !exp_ok) {
            continue;
        }
        uint32_t q_end = 0, k_end = s.hk * 128u, v_end = 2u * s.hk * 128u, a_end = 0, o_end = 0, ff_end = 0, v_tok = 0;
        bool     ok    = true;
        for (uint32_t q = 0; q < tp; ++q) {  // ranks tile every tensor contiguously in rank order
            Qwen4TpLayout m;
            ok = ok && Qwen4TpLayout::create(c, tp, q, &m).ok();
            ok = ok && m.gdn_qkv_q_rows().offset == q_end && m.gdn_qkv_k_rows().offset == k_end &&
                 m.gdn_qkv_v_rows().offset == v_end && m.attn_q_rows().offset == a_end &&
                 m.attn_o_cols().offset == o_end && m.moe_ff.offset == ff_end && m.vocab_rows.offset == v_tok;
            q_end = m.gdn_qkv_q_rows().end(); k_end = m.gdn_qkv_k_rows().end(); v_end = m.gdn_qkv_v_rows().end();
            a_end = m.attn_q_rows().end(); o_end = m.attn_o_cols().end(); ff_end = m.moe_ff.end(); v_tok = m.vocab_rows.end();
            for (uint32_t j = 0; j < m.gdn_hv_local; ++j) {
                ok = ok && m.gdn_k_heads.offset + m.gdn_local_k_head_of_v(j) == (m.gdn_v_heads.offset + j) / (s.hv / s.hk);
            }
            ok = ok && m.gdn_conv_dim_local * tp == c.gdn_conv_dim();
        }
        const uint32_t v0 = l.vocab_split;
        ok = ok && q_end == s.hk * 128u && k_end == 2u * s.hk * 128u && v_end == c.gdn_conv_dim() &&
             a_end == 2u * s.heads * s.head_dim && o_end == s.heads * s.head_dim && ff_end == s.inter &&
             v_tok == s.vocab && v0 >= s.vocab - v0 && (tp == 1 || v0 == s.vocab || (v0 % kTpVocabAlign) == 0);
        expect(ok, "trial %u: tp=%u ranges tile [0, full) contiguously (Hk %u Hv %u Hq %u Hkv %u I %u V %u)", t, tp,
               s.hk, s.hv, s.heads, s.kv, s.inter, s.vocab);
    }
    check(g_failures == f0, "P0 randomized layouts: %u trials", trials);
}

// =================================================================================================================
// P1 (CPU) step-command broadcast
// =================================================================================================================
TpStepCommand random_cmd(Rng& r, uint64_t seq) {
    static const TpCmdKind kKinds[] = {TpCmdKind::kStepDecode, TpCmdKind::kStepVerify, TpCmdKind::kStepPrefill,
                                       TpCmdKind::kStepDraft,  TpCmdKind::kResetSlot,  TpCmdKind::kPromptLogprobs,
                                       TpCmdKind::kShutdown};
    const TpCmdKind kind = kKinds[r.below(7)];
    const bool      spec = kind == TpCmdKind::kStepVerify || kind == TpCmdKind::kStepDraft;
    const uint32_t  k    = spec ? r.below(kMaxSpecDraft + 1u) : 0u;
    const uint32_t  n    = spec ? k + 1u : r.below(kTpMaxCmdTokens + 1u);
    std::vector<int32_t> tok(n);
    for (int32_t& v : tok) v = int32_t(r.next());
    return make_step_command(kind, seq, r.below(16), uint32_t(r.next() & 0xFFFFFu), tok.data(), n, k);
}

void prop_step_command(uint32_t trials) {
    section("P1 TpStepCommand layout + rank 0 -> rank 1 broadcast_step_command (loopback)");
    const int f0 = g_failures;
    for (uint32_t t = 0; t < trials; ++t) {
        Rng           rng  = rng_for(1, t);
        LoopbackHub   hub(2);
        LoopbackComm  c0(&hub, 0), c1(&hub, 1);
        TpStepCommand sent = random_cmd(rng, 1000u + t);
        TpStepCommand recv{};
        const bool    corrupt = (t % 3) == 2;
        hub.corrupt_byte      = corrupt ? int(rng.below(sizeof(TpStepCommand))) : -1;
        Status s0, s1;
        TpStepCommand root = sent;
        run_pair([&] { s0 = broadcast_step_command(c0, root); }, [&] { s1 = broadcast_step_command(c1, recv); });
        if (corrupt) {
            expect(s0.ok() && s1.code == ErrorCode::FormatError, "trial %u: byte %d flipped in flight => FormatError (%s)",
                   t, hub.corrupt_byte, s1.message.c_str());
        } else {
            expect(s0.ok() && s1.ok() && std::memcmp(&recv, &sent, sizeof(sent)) == 0 &&
                       std::memcmp(&root, &sent, sizeof(sent)) == 0,
                   "trial %u: round trip bit-identical (%s / %s)", t, s0.message.c_str(), s1.message.c_str());
        }
    }
    check(g_failures == f0, "P1 broadcast round trips + in-flight corruption: %u trials", trials);

    std::unique_ptr<CollectiveBackend> null_comm;
    Rng           rng = rng_for(1, 0xFFFF);
    TpStepCommand ok_cmd = random_cmd(rng, 7), bad_magic = ok_cmd, bad_kind = ok_cmd, bad_n = ok_cmd, bad_rows = ok_cmd;
    bad_magic.magic = 0x12345678u;
    bad_kind.cmd_kind = 99u;
    bad_n.n_tokens = kTpMaxCmdTokens + 1u;
    bad_rows.cmd_kind = uint32_t(TpCmdKind::kStepVerify);
    bad_rows.rows = kRowsPerStepMax + 1u;
    const TpStepCommand before = ok_cmd;
    check(CollectiveBackend::create_null(&null_comm).ok() && broadcast_step_command(*null_comm, ok_cmd).ok() &&
              std::memcmp(&ok_cmd, &before, sizeof(before)) == 0 && validate_step_command(ok_cmd).ok() &&
              is_inval(broadcast_step_command(*null_comm, bad_magic)) &&
              is_inval(broadcast_step_command(*null_comm, bad_kind)) && is_inval(broadcast_step_command(*null_comm, bad_n)) &&
              is_inval(broadcast_step_command(*null_comm, bad_rows)),
          "root (world 1): valid command unchanged; bad magic / kind / n_tokens / verify rows => InvalidArgument");
}

// =================================================================================================================
// GPU helpers
// =================================================================================================================
struct Gpu {
    std::unique_ptr<CudaDevice> dev;
    std::unique_ptr<CudaStream> s0, s1;
    Qwen4Kernels                k;
};
Gpu* g_gpu = nullptr;
using Keep = std::vector<CudaBuffer>;

void must(const Status& st, const char* what) {
    if (!st.ok()) {
        std::fprintf(stderr, "FATAL: %s: %s\n", what, st.message.c_str());
        std::exit(1);
    }
}
void sync_all() {
    must(g_gpu->s0->synchronize(), "sync s0");
    must(g_gpu->s1->synchronize(), "sync s1");
}
BufferView dalloc(uint64_t bytes, Keep& keep) {  // filled with 0xA5 canary bytes
    CudaBuffer     b;
    const uint64_t n = bytes == 0 ? 256u : bytes;
    must(g_gpu->dev->alloc_device(n, 256, &b), "alloc_device");
    const BufferView v = b.view(0, n);
    must(g_gpu->s0->memset_async(v, 0xA5, n), "memset_async");
    must(g_gpu->s0->synchronize(), "sync");
    keep.push_back(b);
    return v;
}
template <class T>
BufferView dup(const std::vector<T>& h, Keep& keep) {
    const uint64_t   bytes = h.size() * sizeof(T);
    const BufferView v     = dalloc(bytes, keep);
    if (bytes > 0) {
        must(g_gpu->s0->copy_h2d_async(v, h.data(), bytes), "h2d");
        must(g_gpu->s0->synchronize(), "sync");
    }
    return v;
}
std::vector<uint8_t> dget(const BufferView& v, uint64_t bytes) {
    sync_all();
    std::vector<uint8_t> h(bytes);
    if (bytes > 0) {
        must(g_gpu->s0->copy_d2h_async(h.data(), v, bytes), "d2h");
        must(g_gpu->s0->synchronize(), "sync");
    }
    return h;
}
// Downloads exp.size() + 64 bytes: payload == exp and the 64 guard bytes still hold the 0xA5 canary.
bool got(const BufferView& v, const std::vector<uint8_t>& exp) {
    const std::vector<uint8_t> h = dget(v, exp.size() + 64u);
    return std::equal(exp.begin(), exp.end(), h.begin()) &&
           std::all_of(h.begin() + std::ptrdiff_t(exp.size()), h.end(), [](uint8_t b) { return b == 0xA5u; });
}
std::vector<uint8_t> rows_cat(const std::vector<uint8_t>& src, uint32_t rows, uint64_t rb, const std::vector<TpRange>& segs) {
    std::vector<uint8_t> o;
    for (const TpRange& s : segs) {
        const std::vector<uint8_t> p = host_box(src, 1, rows, rb, s.offset, s.count, 0, rb);
        o.insert(o.end(), p.begin(), p.end());
    }
    return o;
}

DenseWeight up_dense(const HostDense& h, Keep& keep) {
    DenseWeight d{};
    d.n_rows = h.n;
    d.k_cols = h.k;
    d.quant  = h.q;
    if (h.q == QuantKind::NVFP4_G16) {
        std::vector<uint8_t> aux(nv::Nvfp4ExpertWeights::total_aux_bytes(1, h.n, h.k), 0);
        std::memcpy(aux.data(), h.s_block.data(), h.s_block.size());
        std::memcpy(aux.data() + nv::Nvfp4ExpertWeights::tensor_scale_offset(1, h.n, h.k), &h.s_tensor, 4);
        must(nv::Nvfp4ExpertWeights::bind_projection(dup(h.w, keep), dup(aux, keep), 1, h.n, h.k, &d.w, &d.s_block,
                                                     &d.s_tensor),
             "bind_projection");
    } else {
        d.w = dup(h.w, keep);
        if (h.q == QuantKind::FP8_PerRow) d.row_scale = dup(h.row_scale, keep);
    }
    return d;
}
HostDense get_dense(const DenseWeight& d) {
    HostDense h;
    h.q = d.quant;
    h.n = d.n_rows;
    h.k = d.k_cols;
    const uint64_t nk = uint64_t(h.n) * h.k;
    if (h.q == QuantKind::None) {
        h.w = dget(d.w, nk * 2u);
    } else if (h.q == QuantKind::FP8_PerRow) {
        h.w         = dget(d.w, nk);
        h.row_scale = from_bytes<float>(dget(d.row_scale, uint64_t(h.n) * 4u));
    } else {
        h.w        = dget(d.w, nk / 2u);
        h.s_block  = dget(d.s_block, nk / 16u);
        h.s_tensor = from_bytes<float>(dget(d.s_tensor, 4))[0];
    }
    return h;
}
// `.stator` NVFP4 aux layout proof: tensor scales at s_block + tensor_scale_offset, zero pad bytes in between.
bool nvfp4_aux_ok(const BufferView& sb, const BufferView& st, uint32_t e, uint32_t n, uint32_t k) {
    const uint64_t blk = nv::Nvfp4ExpertWeights::block_scale_bytes(e, n, k);
    const uint64_t off = nv::Nvfp4ExpertWeights::tensor_scale_offset(e, n, k);
    if (st.dev_addr != sb.dev_addr + off) return false;
    if (off == blk) return true;
    const std::vector<uint8_t> pad = dget(sb.slice(blk, off - blk), off - blk);
    return std::all_of(pad.begin(), pad.end(), [](uint8_t b) { return b == 0; });
}

// =================================================================================================================
// P2 GPU slicing primitives
// =================================================================================================================
void prop_slicing(uint32_t trials) {
    section("P2 qw4_tp_slice_* / copy_box / gdn_qkv == host byte extraction (+ guards, invalid args)");
    const int   f0 = g_failures;
    CudaStream& s  = *g_gpu->s0;
    for (uint32_t t = 0; t < trials; ++t) {
        Rng            rng  = rng_for(2, t);
        Keep           keep;
        const uint32_t kind = t % 9, B = rng.range(1, 3);
        uint32_t       n = rng.range(1, 96), k = rng.range(1, 80);
        if (kind == 4 || kind == 5) {
            n = 128u * rng.range(1, 3);
            k = 128u * rng.range(1, 2);
        }
        if (kind == 6 || kind == 7) k = 16u * rng.range(1, 12);
        auto rnd = [&](uint32_t ext, uint32_t al) {
            const uint32_t u = ext / al, off = rng.below(u + 1u);
            return TpRange{off * al, rng.below(u - off + 1u) * al};
        };
        std::vector<uint8_t> ew, es;
        BufferView           dw, ds;
        Status               st;
        if (kind <= 2) {  // BF16 rows / cols, F32 box
            const uint32_t       eb  = kind == 2 ? 4u : 2u;
            const std::vector<uint8_t> src = [&] { std::vector<uint8_t> v(size_t(B) * n * k * eb); for (uint8_t& b : v) b = uint8_t(rng.next()); return v; }();
            const BufferView     d_src = dup(src, keep);
            const TpRange        rr = kind == 1 ? TpRange{0, n} : rnd(n, 1), cc = kind == 0 ? TpRange{0, k} : rnd(k, 1);
            ew = host_box(src, B, n, uint64_t(k) * eb, rr.offset, rr.count, uint64_t(cc.offset) * eb, uint64_t(cc.count) * eb);
            dw = dalloc(ew.size() + 64u, keep);
            st = kind == 0 ? tpk::slice_bf16_rows(s, d_src, dw, B, n, k, rr)
                 : kind == 1 ? tpk::slice_bf16_cols(s, d_src, dw, B, n, k, cc)
                             : tpk::slice_f32_box(s, d_src, dw, B, n, k, rr, cc);
        } else if (kind <= 5) {  // FP8 data + per-row (3) / block128 rows (4) / block128 cols (5) scales
            const bool rows = kind == 4 || (kind == 3 && rng.coin());
            std::vector<uint8_t> w(size_t(B) * n * k);
            for (uint8_t& b : w) b = uint8_t(rng.next());
            const uint32_t     sn = kind == 3 ? 1u : n / 128u, sk = kind == 3 ? 1u : k / 128u;
            std::vector<float> sc(size_t(B) * (kind == 3 ? n : sn * sk));
            for (float& f : sc) f = std::ldexp(1.0f, -int(rng.below(20)));
            const TpRange r = rows ? rnd(n, kind == 3 ? 1u : 128u) : rnd(k, kind == 3 ? 1u : 128u);
            tpk::Fp8SliceArgs a;
            a.w_src = dup(w, keep);
            a.s_src = dup(sc, keep);
            a.batch = B; a.n = n; a.k = k; a.range = r;
            a.scale = kind == 3 ? tpk::Fp8ScaleMode::PerRow : tpk::Fp8ScaleMode::Block128;
            const std::vector<uint8_t> sb = as_bytes(sc);
            ew = rows ? host_box(w, B, n, k, r.offset, r.count, 0, k) : host_box(w, B, n, k, 0, n, r.offset, r.count);
            if (kind == 3) {
                es = rows ? host_box(sb, B, n, 4, r.offset, r.count, 0, 4) : sb;
            } else {
                es = rows ? host_box(sb, B, sn, sk * 4u, r.offset / 128u, r.count / 128u, 0, sk * 4u)
                          : host_box(sb, B, sn, sk * 4u, 0, sn, r.offset / 128u * 4u, r.count / 128u * 4u);
            }
            dw = a.w_dst = dalloc(ew.size() + 64u, keep);
            ds = a.s_dst = dalloc(es.size() + 64u, keep);
            st = rows ? tpk::slice_fp8_rows(s, a) : tpk::slice_fp8_cols(s, a);
        } else if (kind <= 7) {  // NVFP4 rows (6) / cols (7)
            std::vector<uint8_t> w(size_t(B) * n * (k / 2u)), sb(size_t(B) * n * (k / 16u));
            for (uint8_t& b : w) b = uint8_t(rng.next());
            for (uint8_t& b : sb) b = uint8_t(rng.next());
            const TpRange      r = kind == 6 ? rnd(n, 1) : rnd(k, 16);
            tpk::Nvfp4SliceArgs a;
            a.w_src = dup(w, keep);
            a.sb_src = dup(sb, keep);
            a.batch = B; a.n = n; a.k = k; a.range = r;
            ew = kind == 6 ? host_box(w, B, n, k / 2u, r.offset, r.count, 0, k / 2u)
                           : host_box(w, B, n, k / 2u, 0, n, r.offset / 2u, r.count / 2u);
            es = kind == 6 ? host_box(sb, B, n, k / 16u, r.offset, r.count, 0, k / 16u)
                           : host_box(sb, B, n, k / 16u, 0, n, r.offset / 16u, r.count / 16u);
            dw = a.w_dst = dalloc(ew.size() + 64u, keep);
            ds = a.sb_dst = dalloc(es.size() + 64u, keep);
            st = kind == 6 ? tpk::slice_nvfp4_rows(s, a) : tpk::slice_nvfp4_cols(s, a);
        } else {  // GDN fused [q | k | v] rows for every row width the slicer is used with
            tpk::GdnQkvSliceArgs a;
            a.hk = 2u * rng.range(1, 4); a.hv = a.hk * rng.range(1, 2); a.dk = a.dv = 8u * rng.range(1, 4);
            a.tp_size = rng.range(1, 2); a.tp_rank = rng.below(a.tp_size);
            static const uint64_t kRb[] = {128, 64, 32, 4, 8};
            a.row_bytes            = kRb[rng.below(5)];
            const uint32_t C       = 2u * a.hk * a.dk + a.hv * a.dv, hkl = a.hk / a.tp_size, hvl = a.hv / a.tp_size;
            std::vector<uint8_t> src(size_t(C) * a.row_bytes);
            for (uint8_t& b : src) b = uint8_t(rng.next());
            a.src = dup(src, keep);
            ew    = rows_cat(src, C, a.row_bytes,
                             {{a.tp_rank * hkl * a.dk, hkl * a.dk}, {a.hk * a.dk + a.tp_rank * hkl * a.dk, hkl * a.dk},
                              {2u * a.hk * a.dk + a.tp_rank * hvl * a.dv, hvl * a.dv}});
            dw = a.dst = dalloc(ew.size() + 64u, keep);
            st = tpk::slice_gdn_qkv(s, a);
        }
        expect(st.ok() && got(dw, ew) && (es.empty() || got(ds, es)), "trial %u kind %u: B %u n %u k %u (%s)", t, kind,
               B, n, k, st.message.c_str());
    }
    check(g_failures == f0, "P2 slicing primitives bit-exact: %u trials", trials);

    // Invalid arguments: InvalidArgument and the destination keeps its canary.
    Keep                       keep;
    const std::vector<uint8_t> src(4096, 0x11);
    const BufferView           d_src = dup(src, keep), dst = dalloc(4096, keep);
    const std::vector<uint8_t> canary(4096 - 64, 0xA5);
    tpk::Nvfp4SliceArgs na;
    na.w_src = na.sb_src = d_src;
    na.w_dst = na.sb_dst = dst;
    na.n = 8; na.k = 64; na.range = TpRange{8, 16};
    tpk::Fp8SliceArgs fa;
    fa.w_src = fa.s_src = d_src;
    fa.w_dst = fa.s_dst = dst;
    fa.n = 256; fa.k = 128; fa.range = TpRange{64, 128}; fa.scale = tpk::Fp8ScaleMode::Block128;
    tpk::GdnQkvSliceArgs ga;
    ga.src = d_src; ga.dst = dst; ga.hk = 2; ga.hv = 4; ga.dk = ga.dv = 8; ga.tp_size = 2; ga.tp_rank = 2; ga.row_bytes = 4;
    tpk::GdnQkvSliceArgs godd = ga;
    godd.tp_rank = 0; godd.hk = 3; godd.hv = 6;
    tpk::VocabTop1ReduceArgs ra;
    ra.gathered = d_src; ra.out_ids = dst; ra.rows = 4; ra.tp_size = 3;
    const bool inv = is_inval(tpk::slice_bf16_rows(s, d_src, dst, 1, 16, 16, TpRange{10, 7})) &&
                     is_inval(tpk::slice_nvfp4_cols(s, na)) && is_inval(tpk::slice_fp8_rows(s, fa)) &&
                     is_inval(tpk::slice_bf16_rows(s, d_src, dst.slice(0, 63), 1, 16, 16, TpRange{0, 2})) &&
                     is_inval(tpk::slice_gdn_qkv(s, ga)) && is_inval(tpk::slice_gdn_qkv(s, godd)) &&
                     is_inval(tpk::vocab_top1_reduce(s, ra)) &&
                     tpk::slice_bf16_rows(s, d_src, dst, 1, 16, 16, TpRange{3, 0}).ok();
    check(inv && got(dst, canary), "out-of-range rows, NVFP4 col offset 8, FP8 block offset 64, short dst, tp_rank 2, "
                                   "Hk %% tp, tp_size 3 => InvalidArgument; empty range => Ok; dst untouched");
}

// =================================================================================================================
// P3 GDN parity
// =================================================================================================================
struct GdnHost {
    uint32_t              hk = 0, hv = 0, D = 0;
    HostDense             qkv, z, out;
    std::vector<uint16_t> b, a, conv, a_log, dt_bias, norm;
};

// One-token-at-a-time gated delta rule (contract §4 shape) from state S [hv, 128, 128]; o = snapped gated-norm
// head outputs [R, hv * 128], y = out . o [R, D].
template <class KHead>
void gdn_forward(const GdnHost& w, const std::vector<double>& x, uint32_t R, std::vector<double> S, KHead khead,
                 std::vector<double>* o_out, std::vector<double>* y_out) {
    const uint32_t D = w.D, C = 2u * w.hk * 128u + w.hv * 128u, HV = w.hv * 128u;
    std::vector<double> hist(3u * size_t(C), 0.0), mixed(C), cv(C), o(128), qn(128), kn(128), dl(128);
    o_out->assign(size_t(R) * HV, 0.0);
    y_out->assign(size_t(R) * D, 0.0);
    for (uint32_t t = 0; t < R; ++t) {
        const double* xt = &x[size_t(t) * D];
        for (uint32_t c = 0; c < C; ++c) {
            double acc = 0.0;
            for (uint32_t k = 0; k < D; ++k) acc += w.qkv.at(c, k) * xt[k];
            mixed[c] = acc;
        }
        for (uint32_t c = 0; c < C; ++c) {
            double acc = bf2d(w.conv[c * 4u + 3u]) * mixed[c];
            for (uint32_t j = 0; j < 3u; ++j) acc += bf2d(w.conv[c * 4u + j]) * hist[j * size_t(C) + c];
            cv[c] = silu(acc);
            hist[c] = hist[C + c];
            hist[C + c] = hist[2u * C + c];
            hist[2u * C + c] = mixed[c];
        }
        for (uint32_t j = 0; j < w.hv; ++j) {
            const uint32_t kh = khead(j);
            const double*  q  = &cv[kh * 128u];
            const double*  k  = &cv[(w.hk + kh) * 128u];
            const double*  v  = &cv[2u * w.hk * 128u + j * 128u];
            double qs = 0.0, ks = 0.0, bx = 0.0, ax = 0.0;
            for (uint32_t i = 0; i < 128u; ++i) { qs += q[i] * q[i]; ks += k[i] * k[i]; }
            for (uint32_t i = 0; i < 128u; ++i) {
                qn[i] = q[i] / std::sqrt(qs + 1e-6) / std::sqrt(128.0);
                kn[i] = k[i] / std::sqrt(ks + 1e-6);
            }
            for (uint32_t d = 0; d < D; ++d) {
                bx += bf2d(w.b[size_t(j) * D + d]) * xt[d];
                ax += bf2d(w.a[size_t(j) * D + d]) * xt[d];
            }
            const double beta = sigmoid(bx);
            const double g    = -std::exp(bf2d(w.a_log[j])) * std::log1p(std::exp(ax + bf2d(w.dt_bias[j])));
            double*      Sj   = &S[size_t(j) * 128u * 128u];
            for (size_t i = 0; i < 128u * 128u; ++i) Sj[i] *= std::exp(g);
            for (uint32_t c = 0; c < 128u; ++c) {
                double kv = 0.0;
                for (uint32_t i = 0; i < 128u; ++i) kv += Sj[i * 128u + c] * kn[i];
                dl[c] = (v[c] - kv) * beta;
            }
            double ms = 0.0;
            for (uint32_t c = 0; c < 128u; ++c) {
                double acc = 0.0;
                for (uint32_t i = 0; i < 128u; ++i) {
                    Sj[i * 128u + c] += kn[i] * dl[c];
                    acc += Sj[i * 128u + c] * qn[i];
                }
                o[c] = acc;
                ms += acc * acc;
            }
            const double inv = 1.0 / std::sqrt(ms / 128.0 + 1e-6);
            for (uint32_t c = 0; c < 128u; ++c) {
                double zc = 0.0;
                for (uint32_t d = 0; d < D; ++d) zc += w.z.at(j * 128u + c, d) * xt[d];
                (*o_out)[size_t(t) * HV + j * 128u + c] = snap(o[c] * inv * bf2d(w.norm[c]) * silu(zc));
            }
        }
        for (uint32_t d = 0; d < D; ++d) {
            double acc = 0.0;
            for (uint32_t c = 0; c < HV; ++c) acc += w.out.at(d, c) * (*o_out)[size_t(t) * HV + c];
            (*y_out)[size_t(t) * D + d] = acc;
        }
    }
}

const QuantKind kDenseQ[3] = {QuantKind::None, QuantKind::FP8_PerRow, QuantKind::NVFP4_G16};

void prop_gdn(uint32_t trials) {
    section("P3 GDN qkv + conv + out sharded parity (rank0 + rank1 == tp=1)");
    const int f0 = g_failures;
    for (uint32_t t = 0; t < trials; ++t) {
        Rng       rng = rng_for(3, t);
        Keep      keep;
        CfgSpec   s   = t == 0 ? spec_35b() : CfgSpec{};
        if (t != 0) {
            s.hk     = 2u << rng.below(3);
            s.hv     = s.hk * rng.range(1, 2);
            s.hidden = 64u << rng.below(3);
        }
        const QuantKind   q = kDenseQ[t % 3];
        const Qwen4Config c = make_cfg(s);
        Qwen4TpLayout     L[2];
        must(Qwen4TpLayout::create(c, 2, 0, &L[0]), "layout r0");
        must(Qwen4TpLayout::create(c, 2, 1, &L[1]), "layout r1");
        const uint32_t D = s.hidden, C = c.gdn_conv_dim(), HV = s.hv * 128u, R = t == 0 ? 1u : rng.range(1, 3);
        GdnHost        F;
        F.hk = s.hk; F.hv = s.hv; F.D = D;
        F.qkv = gen_dense(rng, q, C, D); F.z = gen_dense(rng, q, HV, D); F.out = gen_dense(rng, q, D, HV);
        F.b = gen_bf16(rng, size_t(s.hv) * D); F.a = gen_bf16(rng, size_t(s.hv) * D); F.conv = gen_bf16(rng, size_t(C) * 4u);
        F.a_log = gen_bf16(rng, s.hv); F.dt_bias = gen_bf16(rng, s.hv); F.norm = gen_bf16(rng, 128);
        GdnWeights G{};
        G.qkv = up_dense(F.qkv, keep); G.z = up_dense(F.z, keep); G.out = up_dense(F.out, keep);
        G.b = dup(F.b, keep); G.a = dup(F.a, keep); G.conv = dup(F.conv, keep); G.a_log = dup(F.a_log, keep);
        G.dt_bias = dup(F.dt_bias, keep); G.norm = dup(F.norm, keep);
        const std::vector<double> x = gen_x(rng, size_t(R) * D);
        std::vector<double>       S0(size_t(HV) * 128u);
        for (double& v : S0) v = double(int(rng.range(0, 16)) - 8) / 64.0;
        std::vector<double> o_full, y_full, y_sum(size_t(R) * D, 0.0);
        const uint32_t      grp = s.hv / s.hk;
        gdn_forward(F, x, R, S0, [&](uint32_t j) { return j / grp; }, &o_full, &y_full);
        bool ok = true;
        for (uint32_t r = 0; r < 2; ++r) {
            const Qwen4TpLayout& l = L[r];
            TpShardStorage       st;
            GdnWeights           W{};
            must(tp_slice_gdn(l, *g_gpu->dev, *g_gpu->s0, G, &st, &W), "tp_slice_gdn");
            const uint32_t hvl = l.gdn_hv_local, Cl = l.gdn_conv_dim_local, HVl = hvl * 128u;
            const std::vector<TpRange> qkv_rows = {l.gdn_qkv_q_rows(), l.gdn_qkv_k_rows(), l.gdn_qkv_v_rows()};
            GdnHost Lh;
            Lh.hk = l.gdn_hk_local; Lh.hv = hvl; Lh.D = D;
            Lh.qkv = get_dense(W.qkv); Lh.z = get_dense(W.z); Lh.out = get_dense(W.out);
            Lh.b = from_bytes<uint16_t>(dget(W.b, uint64_t(hvl) * D * 2u));
            Lh.a = from_bytes<uint16_t>(dget(W.a, uint64_t(hvl) * D * 2u));
            Lh.conv = from_bytes<uint16_t>(dget(W.conv, uint64_t(Cl) * 8u));
            Lh.a_log = from_bytes<uint16_t>(dget(W.a_log, uint64_t(hvl) * 2u));
            Lh.dt_bias = from_bytes<uint16_t>(dget(W.dt_bias, uint64_t(hvl) * 2u));
            Lh.norm = from_bytes<uint16_t>(dget(W.norm, 256));
            const bool bytes_ok =
                same(Lh.qkv, host_rows_cat(F.qkv, qkv_rows)) && same(Lh.z, host_slice(F.z, TpSplitAxis::Rows, l.gdn_z_rows())) &&
                same(Lh.out, host_slice(F.out, TpSplitAxis::Cols, l.gdn_out_cols())) &&
                as_bytes(Lh.b) == rows_cat(as_bytes(F.b), s.hv, uint64_t(D) * 2u, {l.gdn_head_rows()}) &&
                as_bytes(Lh.a) == rows_cat(as_bytes(F.a), s.hv, uint64_t(D) * 2u, {l.gdn_head_rows()}) &&
                as_bytes(Lh.conv) == rows_cat(as_bytes(F.conv), C, 8u, qkv_rows) &&
                as_bytes(Lh.a_log) == rows_cat(as_bytes(F.a_log), s.hv, 2u, {l.gdn_head_rows()}) &&
                as_bytes(Lh.dt_bias) == rows_cat(as_bytes(F.dt_bias), s.hv, 2u, {l.gdn_head_rows()}) &&
                W.norm.dev_addr == G.norm.dev_addr &&
                (q != QuantKind::NVFP4_G16 || nvfp4_aux_ok(W.qkv.s_block, W.qkv.s_tensor, 1, Cl, D));
            std::vector<double> S(S0.begin() + std::ptrdiff_t(size_t(l.gdn_v_heads.offset) * 128u * 128u),
                                  S0.begin() + std::ptrdiff_t(size_t(l.gdn_v_heads.end()) * 128u * 128u));
            std::vector<double> o_l, y_l;
            gdn_forward(Lh, x, R, S, [&](uint32_t j) { return l.gdn_local_k_head_of_v(j); }, &o_l, &y_l);
            bool heads_ok = true;
            for (uint32_t row = 0; row < R; ++row) {
                for (uint32_t i = 0; i < HVl; ++i) {
                    heads_ok = heads_ok && o_l[size_t(row) * HVl + i] == o_full[size_t(row) * HV + l.gdn_v_heads.offset * 128u + i];
                }
            }
            for (size_t i = 0; i < y_sum.size(); ++i) y_sum[i] += y_l[i];
            ok = ok && expect(bytes_ok && heads_ok, "trial %u rank %u: GDN bytes %d heads %d (Hk %u Hv %u D %u q %d)", t,
                              r, int(bytes_ok), int(heads_ok), s.hk, s.hv, D, int(q));
        }
        expect(ok && y_sum == y_full, "trial %u: out_rank0(y0) + out_rank1(y1) == out_full(y) exactly", t);
    }
    check(g_failures == f0, "P3 GDN parity: %u trials (incl. 35B Hk 16 / Hv 32 / D 2048)", trials);
}

// =================================================================================================================
// P4 FullAttn parity
// =================================================================================================================
struct AttnHost {
    uint32_t              hq = 0, hkv = 0, hd = 0, D = 0;
    HostDense             q, k, v, o;
    std::vector<uint16_t> qn, kn;
};

// Causal gated GQA over T positions; q_proj rows are per-head interleaved [q_h | gate_h]. o = snapped gated head
// outputs [T, hq * hd], y = o_proj . o [T, D].
template <class KvHead>
void attn_forward(const AttnHost& w, const std::vector<double>& x, uint32_t T, KvHead kvh, std::vector<double>* o_out,
                  std::vector<double>* y_out) {
    const uint32_t hd = w.hd, D = w.D, QG = 2u * w.hq * hd, KV = w.hkv * hd, HO = w.hq * hd;
    std::vector<double> qg(size_t(T) * QG), K(size_t(T) * KV), V(size_t(T) * KV), sc(T);
    auto proj = [&](const HostDense& m, uint32_t n, std::vector<double>* out) {
        for (uint32_t p = 0; p < T; ++p) {
            for (uint32_t i = 0; i < n; ++i) {
                double acc = 0.0;
                for (uint32_t d = 0; d < D; ++d) acc += m.at(i, d) * x[size_t(p) * D + d];
                (*out)[size_t(p) * n + i] = acc;
            }
        }
    };
    proj(w.q, QG, &qg);
    proj(w.k, KV, &K);
    proj(w.v, KV, &V);
    auto rms = [&](double* v, const std::vector<uint16_t>& g) {
        double ms = 0.0;
        for (uint32_t i = 0; i < hd; ++i) ms += v[i] * v[i];
        const double inv = 1.0 / std::sqrt(ms / hd + 1e-6);
        for (uint32_t i = 0; i < hd; ++i) v[i] = v[i] * inv * (1.0 + bf2d(g[i]));
    };
    for (uint32_t p = 0; p < T; ++p) {
        for (uint32_t h = 0; h < w.hq; ++h) rms(&qg[size_t(p) * QG + h * 2u * hd], w.qn);
        for (uint32_t g = 0; g < w.hkv; ++g) rms(&K[size_t(p) * KV + g * hd], w.kn);
    }
    o_out->assign(size_t(T) * HO, 0.0);
    y_out->assign(size_t(T) * D, 0.0);
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t h = 0; h < w.hq; ++h) {
            const uint32_t g  = kvh(h);
            const double*  qh = &qg[size_t(t) * QG + h * 2u * hd];
            double         m  = -1e300, sum = 0.0;
            for (uint32_t p = 0; p <= t; ++p) {
                double acc = 0.0;
                for (uint32_t i = 0; i < hd; ++i) acc += qh[i] * K[size_t(p) * KV + g * hd + i];
                sc[p] = acc / std::sqrt(double(hd));
                m     = std::max(m, sc[p]);
            }
            for (uint32_t p = 0; p <= t; ++p) sum += (sc[p] = std::exp(sc[p] - m));
            for (uint32_t c = 0; c < hd; ++c) {
                double acc = 0.0;
                for (uint32_t p = 0; p <= t; ++p) acc += sc[p] / sum * V[size_t(p) * KV + g * hd + c];
                (*o_out)[size_t(t) * HO + h * hd + c] = snap(acc * sigmoid(qh[hd + c]));
            }
        }
        for (uint32_t d = 0; d < D; ++d) {
            double acc = 0.0;
            for (uint32_t c = 0; c < HO; ++c) acc += w.o.at(d, c) * (*o_out)[size_t(t) * HO + c];
            (*y_out)[size_t(t) * D + d] = acc;
        }
    }
}

void prop_attn(uint32_t trials) {
    section("P4 FullAttn q (interleaved gate) / k / v / o sharded parity (rank0 + rank1 == tp=1)");
    const int f0 = g_failures;
    for (uint32_t t = 0; t < trials; ++t) {
        Rng     rng = rng_for(4, t);
        Keep    keep;
        CfgSpec s   = t == 0 ? spec_35b() : CfgSpec{};
        if (t != 0) {
            s.kv       = 2u * rng.range(1, 2);
            s.heads    = s.kv << rng.below(3);
            s.head_dim = 64u << rng.below(3);
            s.hidden   = 64u << rng.below(3);
        }
        const QuantKind   q = kDenseQ[t % 3];
        const Qwen4Config c = make_cfg(s);
        Qwen4TpLayout     L[2];
        must(Qwen4TpLayout::create(c, 2, 0, &L[0]), "layout r0");
        must(Qwen4TpLayout::create(c, 2, 1, &L[1]), "layout r1");
        const uint32_t D = s.hidden, hd = s.head_dim, T = t == 0 ? 2u : rng.range(1, 4);
        AttnHost       F;
        F.hq = s.heads; F.hkv = s.kv; F.hd = hd; F.D = D;
        F.q = gen_dense(rng, q, 2u * s.heads * hd, D); F.k = gen_dense(rng, q, s.kv * hd, D);
        F.v = gen_dense(rng, q, s.kv * hd, D); F.o = gen_dense(rng, q, D, s.heads * hd);
        F.qn = gen_bf16(rng, hd); F.kn = gen_bf16(rng, hd);
        AttnWeights G{};
        G.q = up_dense(F.q, keep); G.k = up_dense(F.k, keep); G.v = up_dense(F.v, keep); G.o = up_dense(F.o, keep);
        G.q_norm = dup(F.qn, keep); G.k_norm = dup(F.kn, keep);
        G.idx_qk = up_dense(gen_dense(rng, QuantKind::None, (c.idx_heads + 1u) * kQsaDim, D), keep);
        G.idx_q_norm = dup(gen_bf16(rng, kQsaDim), keep); G.idx_k_norm = dup(gen_bf16(rng, kQsaDim), keep);
        const std::vector<double> x = gen_x(rng, size_t(T) * D);
        std::vector<double>       o_full, y_full, y_sum(size_t(T) * D, 0.0);
        const uint32_t            grp = s.heads / s.kv, HO = s.heads * hd;
        attn_forward(F, x, T, [&](uint32_t h) { return h / grp; }, &o_full, &y_full);
        bool ok = true;
        for (uint32_t r = 0; r < 2; ++r) {
            const Qwen4TpLayout& l = L[r];
            TpShardStorage       st;
            AttnWeights          W{};
            must(tp_slice_attn(l, *g_gpu->dev, *g_gpu->s0, G, &st, &W), "tp_slice_attn");
            AttnHost Lh;
            Lh.hq = l.attn_hq_local; Lh.hkv = l.attn_hkv_local; Lh.hd = hd; Lh.D = D;
            Lh.q = get_dense(W.q); Lh.k = get_dense(W.k); Lh.v = get_dense(W.v); Lh.o = get_dense(W.o);
            Lh.qn = from_bytes<uint16_t>(dget(W.q_norm, uint64_t(hd) * 2u));
            Lh.kn = from_bytes<uint16_t>(dget(W.k_norm, uint64_t(hd) * 2u));
            const bool bytes_ok =
                same(Lh.q, host_slice(F.q, TpSplitAxis::Rows, l.attn_q_rows())) &&
                same(Lh.k, host_slice(F.k, TpSplitAxis::Rows, l.attn_kv_rows())) &&
                same(Lh.v, host_slice(F.v, TpSplitAxis::Rows, l.attn_kv_rows())) &&
                same(Lh.o, host_slice(F.o, TpSplitAxis::Cols, l.attn_o_cols())) && W.q_norm.dev_addr == G.q_norm.dev_addr &&
                W.k_norm.dev_addr == G.k_norm.dev_addr && W.idx_qk.w.dev_addr == G.idx_qk.w.dev_addr &&
                W.idx_q_norm.dev_addr == G.idx_q_norm.dev_addr && (t != 0 || (Lh.hq == 8 && Lh.hkv == 1));
            const uint32_t      lgrp = Lh.hq / Lh.hkv, HOl = Lh.hq * hd;
            std::vector<double> o_l, y_l;
            attn_forward(Lh, x, T, [&](uint32_t h) { return h / lgrp; }, &o_l, &y_l);
            bool heads_ok = true;
            for (uint32_t row = 0; row < T; ++row) {
                for (uint32_t i = 0; i < HOl; ++i) {
                    heads_ok = heads_ok && o_l[size_t(row) * HOl + i] == o_full[size_t(row) * HO + l.attn_q_heads.offset * hd + i];
                }
            }
            for (size_t i = 0; i < y_sum.size(); ++i) y_sum[i] += y_l[i];
            ok = ok && expect(bytes_ok && heads_ok, "trial %u rank %u: attn bytes %d heads %d (Hq %u Hkv %u hd %u D %u q %d)",
                              t, r, int(bytes_ok), int(heads_ok), s.heads, s.kv, hd, D, int(q));
        }
        expect(ok && y_sum == y_full, "trial %u: o_rank0 + o_rank1 == o_full exactly", t);
    }
    check(g_failures == f0, "P4 FullAttn parity: %u trials (incl. 35B Hq_l 8 / Hkv_l 1)", trials);
}

// =================================================================================================================
// P5 MoE parity (FP8_Block128 / NVFP4_G16 routed + gated shared expert)
// =================================================================================================================
struct HostExperts {
    bool                 nvfp4 = false;
    uint32_t             E = 0, N = 0, K = 0;
    std::vector<uint8_t> w, sb;  // FP8 [E, N, K] | NVFP4 [E, N, K / 2] ; NVFP4 block scales [E, N, K / 16]
    std::vector<float>   s, st;  // FP8 block128 [E, N / 128, K / 128] ; NVFP4 tensor scales [E]
    double at(uint32_t e, uint32_t n, uint32_t k) const {
        if (!nvfp4) {
            return double(e4m3_to_f32(w[(size_t(e) * N + n) * K + k])) *
                   double(s[(size_t(e) * (N / 128u) + n / 128u) * (K / 128u) + k / 128u]);
        }
        const uint8_t byte = w[(size_t(e) * N + n) * (K / 2u) + k / 2u];
        return double(st[e]) * (double(e4m3_to_f32(sb[(size_t(e) * N + n) * (K / 16u) + k / 16u])) *
                                e2m1((k & 1u) ? (byte >> 4) : (byte & 15u)));
    }
};
HostExperts gen_experts(Rng& r, bool nvfp4, uint32_t E, uint32_t N, uint32_t K) {
    HostExperts h;
    h.nvfp4 = nvfp4; h.E = E; h.N = N; h.K = K;
    if (!nvfp4) {
        h.w.resize(size_t(E) * N * K);
        for (uint8_t& b : h.w) b = gen_e4m3(r, true);
        h.s.resize(size_t(E) * (N / 128u) * (K / 128u));
        for (float& f : h.s) f = std::ldexp(1.0f, -int(r.range(3, 6)));
    } else {
        h.w.resize(size_t(E) * N * (K / 2u));
        for (uint8_t& b : h.w) b = uint8_t(r.next());
        h.sb.resize(size_t(E) * N * (K / 16u));
        for (uint8_t& b : h.sb) b = gen_e4m3(r, false);
        h.st.resize(E);
        for (float& f : h.st) f = std::ldexp(1.0f, -int(r.range(4, 6)));
    }
    return h;
}
HostExperts slice_experts(const HostExperts& f, TpSplitAxis axis, TpRange g) {
    HostExperts    o = f;
    const bool     rw = axis == TpSplitAxis::Rows;
    const uint32_t r0 = rw ? g.offset : 0u, rc = rw ? g.count : f.N, c0 = rw ? 0u : g.offset;
    o.N = rc;
    o.K = rw ? f.K : g.count;
    if (!f.nvfp4) {
        o.w = host_box(f.w, f.E, f.N, f.K, r0, rc, c0, o.K);
        o.s = from_bytes<float>(host_box(as_bytes(f.s), f.E, f.N / 128u, (f.K / 128u) * 4u, r0 / 128u, rc / 128u,
                                         (c0 / 128u) * 4u, (o.K / 128u) * 4u));
    } else {
        o.w  = host_box(f.w, f.E, f.N, f.K / 2u, r0, rc, c0 / 2u, o.K / 2u);
        o.sb = host_box(f.sb, f.E, f.N, f.K / 16u, r0, rc, c0 / 16u, o.K / 16u);
    }
    return o;
}
bool same(const HostExperts& a, const HostExperts& b) {
    return a.nvfp4 == b.nvfp4 && a.E == b.E && a.N == b.N && a.K == b.K && a.w == b.w && a.sb == b.sb &&
           as_bytes(a.s) == as_bytes(b.s) && as_bytes(a.st) == as_bytes(b.st);
}
// Device views of one stacked projection: FP8 (w, s) or NVFP4 (data, aux = s_block | pad | F32 [E]).
std::pair<BufferView, BufferView> up_experts(const HostExperts& h, Keep& keep) {
    if (!h.nvfp4) return {dup(h.w, keep), dup(h.s, keep)};
    std::vector<uint8_t> aux(nv::Nvfp4ExpertWeights::total_aux_bytes(h.E, h.N, h.K), 0);
    std::memcpy(aux.data(), h.sb.data(), h.sb.size());
    std::memcpy(aux.data() + nv::Nvfp4ExpertWeights::tensor_scale_offset(h.E, h.N, h.K), h.st.data(), h.st.size() * 4u);
    return {dup(h.w, keep), dup(aux, keep)};
}
// proj: 0 gate [E, I, D], 1 up, 2 down [E, D, I].
HostExperts get_experts(const ExpertStack& es, uint32_t proj) {
    HostExperts h;
    h.nvfp4 = es.is_nvfp4; h.E = es.n_experts;
    h.N = proj < 2u ? es.d_ff : es.d_model;
    h.K = proj < 2u ? es.d_model : es.d_ff;
    const uint64_t enk = uint64_t(h.E) * h.N * h.K;
    if (!h.nvfp4) {
        const BufferView w[3] = {es.w_gate, es.w_up, es.w_down}, s[3] = {es.s_gate, es.s_up, es.s_down};
        h.w = dget(w[proj], enk);
        h.s = from_bytes<float>(dget(s[proj], enk / (128u * 128u) * 4u));
    } else {
        const nv::Nvfp4ExpertWeights& n = es.nvfp4;
        const BufferView w[3] = {n.w_gate, n.w_up, n.w_down}, sb[3] = {n.s_gate_block, n.s_up_block, n.s_down_block},
                         st[3] = {n.s_gate_tensor, n.s_up_tensor, n.s_down_tensor};
        h.w  = dget(w[proj], enk / 2u);
        h.sb = dget(sb[proj], enk / 16u);
        h.st = from_bytes<float>(dget(st[proj], uint64_t(h.E) * 4u));
    }
    return h;
}
struct MoeHost {
    HostExperts g, u, d;
    HostDense   shg, shu, shd;
};
// out[r] = sum_s w_s * down_e(h) + sgate[r] * sh_down(h_sh), h = snap(silu(gate . x) * (up . x)).
void moe_forward(const MoeHost& m, const std::vector<double>& x, uint32_t R, uint32_t topk,
                 const std::vector<uint32_t>& ids, const std::vector<double>& wts, const std::vector<double>& sgate,
                 std::vector<double>* h_out, std::vector<double>* out) {
    const uint32_t I = m.g.N, D = m.g.K, Is = m.shg.n;
    std::vector<double> hv(std::max(I, Is));
    h_out->assign(size_t(R) * topk * I, 0.0);
    out->assign(size_t(R) * D, 0.0);
    for (uint32_t r = 0; r < R; ++r) {
        const double* xr = &x[size_t(r) * D];
        for (uint32_t sl = 0; sl < topk; ++sl) {
            const uint32_t e = ids[r * topk + sl];
            for (uint32_t i = 0; i < I; ++i) {
                double g = 0.0, u = 0.0;
                for (uint32_t k = 0; k < D; ++k) { g += m.g.at(e, i, k) * xr[k]; u += m.u.at(e, i, k) * xr[k]; }
                hv[i] = (*h_out)[(size_t(r) * topk + sl) * I + i] = snap(silu(g) * u);
            }
            for (uint32_t d = 0; d < D; ++d) {
                double acc = 0.0;
                for (uint32_t i = 0; i < I; ++i) acc += m.d.at(e, d, i) * hv[i];
                (*out)[size_t(r) * D + d] += wts[r * topk + sl] * acc;
            }
        }
        for (uint32_t i = 0; i < Is; ++i) {
            double g = 0.0, u = 0.0;
            for (uint32_t k = 0; k < D; ++k) { g += m.shg.at(i, k) * xr[k]; u += m.shu.at(i, k) * xr[k]; }
            hv[i] = snap(silu(g) * u);
        }
        for (uint32_t d = 0; d < D; ++d) {
            double acc = 0.0;
            for (uint32_t i = 0; i < Is; ++i) acc += m.shd.at(d, i) * hv[i];
            (*out)[size_t(r) * D + d] += sgate[r] * acc;
        }
    }
}

void prop_moe(uint32_t trials) {
    section("P5 MoE FP8_Block128 / NVFP4_G16 routed + gated shared expert parity (rank0 + rank1 == tp=1)");
    const int f0 = g_failures;
    for (uint32_t t = 0; t < trials; ++t) {
        Rng            rng = rng_for(5, t);
        Keep           keep;
        const bool     nvq = (t & 1u) != 0, big = t < 2u;
        CfgSpec        s;
        s.experts = big ? 8u : rng.range(2, 6);
        s.inter   = big ? 512u : (nvq ? 128u * rng.range(1, 4) : 256u * rng.range(1, 2));
        s.hidden  = big ? 2048u : (nvq ? 64u * rng.range(1, 4) : 128u * rng.range(1, 2));
        s.shared  = big ? 512u : (nvq ? 128u * rng.range(1, 3) : 32u * rng.range(1, 8));
        const QuantKind shq = nvq ? kDenseQ[rng.below(3)] : QuantKind::None;
        const uint32_t  E = s.experts, I = s.inter, D = s.hidden, Is = s.shared;
        const uint32_t  R = big ? 1u : rng.range(1, 3), topk = big ? 2u : rng.range(1, std::min(E, 4u));
        const Qwen4Config c = make_cfg(s);
        Qwen4TpLayout     L[2];
        must(Qwen4TpLayout::create(c, 2, 0, &L[0]), "layout r0");
        must(Qwen4TpLayout::create(c, 2, 1, &L[1]), "layout r1");
        TpQuantPlan plan;
        plan.experts = nvq ? QuantKind::NVFP4_G16 : QuantKind::FP8_Block128;
        plan.shared  = shq;
        MoeHost F;
        F.g = gen_experts(rng, nvq, E, I, D); F.u = gen_experts(rng, nvq, E, I, D); F.d = gen_experts(rng, nvq, E, D, I);
        F.shg = gen_dense(rng, shq, Is, D); F.shu = gen_dense(rng, shq, Is, D); F.shd = gen_dense(rng, shq, D, Is);
        const std::vector<uint16_t> scalar = gen_bf16(rng, D);
        MoeWeights G{};
        G.router = dup(gen_bf16(rng, size_t(E) * D), keep);
        G.sh_gate_scalar = dup(scalar, keep);
        G.sh_gate = up_dense(F.shg, keep); G.sh_up = up_dense(F.shu, keep); G.sh_down = up_dense(F.shd, keep);
        const auto pg = up_experts(F.g, keep), pu = up_experts(F.u, keep), pd = up_experts(F.d, keep);
        G.experts.n_experts = E; G.experts.d_model = D; G.experts.d_ff = I; G.experts.is_nvfp4 = nvq;
        if (nvq) {
            must(nv::Nvfp4ExpertWeights::bind_stacked(pg.first, pg.second, pu.first, pu.second, pd.first, pd.second, E,
                                                      D, I, &G.experts.nvfp4),
                 "bind_stacked");
        } else {
            G.experts.w_gate = pg.first; G.experts.s_gate = pg.second; G.experts.w_up = pu.first;
            G.experts.s_up = pu.second; G.experts.w_down = pd.first; G.experts.s_down = pd.second;
        }
        const std::vector<double> x = gen_x(rng, size_t(R) * D);
        std::vector<uint32_t>     ids(size_t(R) * topk);
        std::vector<double>       wts(ids.size()), sgate(R);
        for (uint32_t r = 0; r < R; ++r) {
            for (uint32_t sl = 0; sl < topk; ++sl) {  // distinct experts per row (the replicated router's top-k)
                uint32_t e = rng.below(E);
                while (std::find(ids.begin() + r * topk, ids.begin() + r * topk + sl, e) != ids.begin() + r * topk + sl) e = (e + 1u) % E;
                ids[r * topk + sl] = e;
                wts[r * topk + sl] = double(rng.range(1, 256)) / 256.0;
            }
            double acc = 0.0;
            for (uint32_t d = 0; d < D; ++d) acc += bf2d(scalar[d]) * x[size_t(r) * D + d];
            sgate[r] = snap(sigmoid(acc));
        }
        std::vector<double> h_full, out_full, out_sum(size_t(R) * D, 0.0);
        moe_forward(F, x, R, topk, ids, wts, sgate, &h_full, &out_full);
        bool ok = true;
        for (uint32_t r = 0; r < 2; ++r) {
            const Qwen4TpLayout& l = L[r];
            TpShardStorage       st;
            MoeWeights           W{};
            const bool           plan_ok = l.validate_quant(plan).ok();
            must(tp_slice_moe(l, *g_gpu->dev, *g_gpu->s0, G, &st, &W), "tp_slice_moe");
            const uint32_t Il = l.moe_inter_local;
            MoeHost        Lh;
            Lh.g = get_experts(W.experts, 0); Lh.u = get_experts(W.experts, 1); Lh.d = get_experts(W.experts, 2);
            Lh.shg = get_dense(W.sh_gate); Lh.shu = get_dense(W.sh_up); Lh.shd = get_dense(W.sh_down);
            bool bytes_ok = plan_ok && same(Lh.g, slice_experts(F.g, TpSplitAxis::Rows, l.moe_ff)) &&
                            same(Lh.u, slice_experts(F.u, TpSplitAxis::Rows, l.moe_ff)) &&
                            same(Lh.d, slice_experts(F.d, TpSplitAxis::Cols, l.moe_ff)) &&
                            same(Lh.shg, host_slice(F.shg, TpSplitAxis::Rows, l.shared_ff)) &&
                            same(Lh.shu, host_slice(F.shu, TpSplitAxis::Rows, l.shared_ff)) &&
                            same(Lh.shd, host_slice(F.shd, TpSplitAxis::Cols, l.shared_ff)) &&
                            W.router.dev_addr == G.router.dev_addr && W.sh_gate_scalar.dev_addr == G.sh_gate_scalar.dev_addr &&
                            W.experts.d_ff == Il && (!big || Il == 256u);
            if (nvq) {
                const nv::Nvfp4ExpertWeights& n = W.experts.nvfp4;
                bytes_ok = bytes_ok && nvfp4_aux_ok(n.s_gate_block, n.s_gate_tensor, E, Il, D) &&
                           nvfp4_aux_ok(n.s_up_block, n.s_up_tensor, E, Il, D) &&
                           nvfp4_aux_ok(n.s_down_block, n.s_down_tensor, E, D, Il) &&
                           (shq != QuantKind::NVFP4_G16 || nvfp4_aux_ok(W.sh_down.s_block, W.sh_down.s_tensor, 1, D, Is / 2u));
            }
            std::vector<double> h_l, out_l;
            moe_forward(Lh, x, R, topk, ids, wts, sgate, &h_l, &out_l);
            bool h_ok = true;
            for (size_t rs = 0; rs < size_t(R) * topk; ++rs) {
                for (uint32_t i = 0; i < Il; ++i) h_ok = h_ok && h_l[rs * Il + i] == h_full[rs * I + l.moe_ff.offset + i];
            }
            for (size_t i = 0; i < out_sum.size(); ++i) out_sum[i] += out_l[i];
            ok = ok && expect(bytes_ok && h_ok, "trial %u rank %u: %s E %u I %u D %u Is %u shared %d: bytes %d h %d", t, r,
                              nvq ? "NVFP4" : "FP8_Block128", E, I, D, Is, int(shq), int(bytes_ok), int(h_ok));
        }
        expect(ok && out_sum == out_full, "trial %u: (routed + g * shared)_0 + (...)_1 == full exactly", t);
    }
    check(g_failures == f0, "P5 MoE parity: %u trials (FP8_Block128 / NVFP4_G16, incl. I 512 -> 256 at D 2048)", trials);
}

// =================================================================================================================
// P6 vocab-parallel lm_head: greedy top-1, full-vocab merge, lm_head slices
// =================================================================================================================
bool better(uint32_t va, uint32_t ia, uint32_t vb, uint32_t ib) {  // qw4_argmax order
    const bool na = (va & 0x7FFFFFFFu) > 0x7F800000u, nb = (vb & 0x7FFFFFFFu) > 0x7F800000u;
    if (na != nb) return !na;
    if (na) return ia < ib;
    if (u2f(va) != u2f(vb)) return u2f(va) > u2f(vb);
    return ia < ib;
}

void prop_vocab(uint32_t trials) {
    section("P6 vocab-parallel lm_head: top-1 pack/reduce vs qw4_argmax, allgather_or_merge, lm_head slices");
    const int                          f0 = g_failures;
    std::unique_ptr<CollectiveBackend> null_comm;
    must(CollectiveBackend::create_null(&null_comm), "create_null");
    CudaStream&           s0  = *g_gpu->s0;
    static const uint32_t kV[] = {1, 2, 127, 128, 129, 255, 256, 257, 1000, 4097};
    for (uint32_t t = 0; t < trials; ++t) {
        Rng            rng = rng_for(6, t);
        Keep           keep;
        const uint32_t R = rng.range(1, 8), V = t == 0 ? k35bVocab : (rng.coin() ? kV[rng.below(10)] : rng.range(2, 5000));
        CfgSpec        cs;
        cs.vocab = V;
        const Qwen4Config c = make_cfg(cs);
        Qwen4TpLayout     L1, L[2];
        must(Qwen4TpLayout::create(c, 1, 0, &L1), "L1");
        must(Qwen4TpLayout::create(c, 2, 0, &L[0]), "L r0");
        must(Qwen4TpLayout::create(c, 2, 1, &L[1]), "L r1");
        const uint32_t        V0 = L[0].vocab_split, M = f2u(1.0e4f);
        std::vector<uint32_t> lg(size_t(R) * V);
        for (uint32_t& v : lg) v = f2u(float(int(rng.range(0, 2000)) - 1000) * 0.125f);  // many natural ties
        for (uint32_t r = 0; r < R; ++r) {
            uint32_t* row = &lg[size_t(r) * V];
            switch ((t + 5u * r) % 12u) {
                case 1: row[rng.below(V0)] = M; if (V > V0) row[V0 + rng.below(V - V0)] = M; break;  // cross-rank tie
                case 2: for (uint32_t i = 0; i < V; ++i) row[i] = f2u(-std::fabs(u2f(row[i])) - 1.0f); break;
                case 3: for (uint32_t i = 0; i < V; ++i) row[i] = 0xFF800000u; break;  // all -inf
                case 4: for (uint32_t i = 0; i < V; ++i) row[i] = 0x7FC00000u | uint32_t(rng.next() & 0x3FFFFFu) | (rng.coin() ? 0x80000000u : 0u); break;
                case 5: for (uint32_t i = 0; i < V; ++i) if (rng.below(4) == 0) row[i] = 0x7FC00001u; row[rng.below(V)] = M; break;
                case 6: row[0] = M; break;
                case 7: row[V0 - 1u] = M; break;
                case 8: row[V0 < V ? V0 : V - 1u] = M; break;
                case 9: row[V - 1u] = M; break;
                case 10: {  // +-0 tie: lowest id wins, value bits are that element's
                    for (uint32_t i = 0; i < V; ++i) row[i] = f2u(-1.0f);
                    const uint32_t a = rng.below(V), b = rng.below(V);
                    if (a != b) { row[std::min(a, b)] = 0x80000000u; row[std::max(a, b)] = 0u; }
                    break;
                }
                case 11: if (V - V0 >= 2u) { row[V0 + rng.below(V - V0)] = M; row[V0 + rng.below(V - V0)] = M; } else { row[rng.below(V)] = M; } break;
                default: break;
            }
        }
        std::vector<int32_t>  ref_id(R);
        std::vector<uint32_t> ref_val(R);
        for (uint32_t r = 0; r < R; ++r) {
            uint32_t bv = 0x7FC00000u, bi = 0xFFFFFFFFu;
            for (uint32_t i = 0; i < V; ++i) {
                if (better(lg[size_t(r) * V + i], i, bv, bi)) { bv = lg[size_t(r) * V + i]; bi = i; }
            }
            ref_id[r]  = int32_t(bi);
            ref_val[r] = bv;
        }
        auto matches = [&](const BufferView& ids, const BufferView& vals) {
            return from_bytes<int32_t>(dget(ids, uint64_t(R) * 4u)) == ref_id &&
                   from_bytes<uint32_t>(dget(vals, uint64_t(R) * 4u)) == ref_val;
        };
        const BufferView d_lg = dup(lg, keep);
        ArgmaxArgs       aa;  // tp = 1 reference: the engine's qw4_argmax
        aa.logits = d_lg; aa.ids = dalloc(R * 4u, keep); aa.vals = dalloc(R * 4u, keep); aa.rows = R; aa.vocab = V; aa.stride = V;
        must(g_gpu->k.argmax(s0, aa), "qw4_argmax");
        bool ok = matches(aa.ids, aa.vals);
        TpVocabTop1Args a1;  // tp = 1 TP path (null backend, no collective)
        a1.local_logits = d_lg; a1.logit_stride = V; a1.packed = dalloc(R * 8u, keep);
        a1.out_ids = dalloc(R * 4u, keep); a1.out_vals = dalloc(R * 4u, keep); a1.rows = R;
        ok = ok && qw4_tp_vocab_top1_allreduce(*null_comm, s0, L1, a1).ok() && matches(a1.out_ids, a1.out_vals);
        for (uint32_t mode = 0; mode < 2; ++mode) {  // 0: scan local logits, 1: local qw4_argmax -> pack
            TpVocabTop1Args A[2];
            for (uint32_t r = 0; r < 2; ++r) {
                const uint64_t   off = uint64_t(L[r].vocab_offset()) * 4u;
                const BufferView loc = d_lg.slice(off, d_lg.size - off);
                A[r].rows = R; A[r].packed = dalloc(R * 8u, keep); A[r].gathered = dalloc(R * 16u, keep);
                A[r].out_ids = dalloc(R * 4u, keep); A[r].out_vals = dalloc(R * 4u, keep);
                if (mode == 0) {
                    A[r].local_logits = loc;
                    A[r].logit_stride = V;
                } else if (L[r].vocab_local() > 0) {
                    ArgmaxArgs la;
                    la.logits = loc; la.ids = dalloc(R * 4u, keep); la.vals = dalloc(R * 4u, keep);
                    la.rows = R; la.vocab = L[r].vocab_local(); la.stride = V;
                    must(g_gpu->k.argmax(s0, la), "local qw4_argmax");
                    A[r].local_ids = la.ids;
                    A[r].local_vals = la.vals;
                }
            }
            sync_all();
            LoopbackHub  hub(2);
            LoopbackComm c0(&hub, 0), c1(&hub, 1);
            Status       st[2];
            run_pair([&] { st[0] = qw4_tp_vocab_top1_allreduce(c0, *g_gpu->s0, L[0], A[0]); },
                     [&] { st[1] = qw4_tp_vocab_top1_allreduce(c1, *g_gpu->s1, L[1], A[1]); });
            for (uint32_t r = 0; r < 2; ++r) ok = ok && st[r].ok() && matches(A[r].out_ids, A[r].out_vals);
        }
        expect(ok, "trial %u: top-1 R %u V %u V0 %u: tp=2 (scan + local argmax) == tp=1 TP == qw4_argmax", t, R, V, V0);

        // Full-vocab merge: arbitrary bit patterns (NaN payloads, -0, Inf) must survive bit-exactly.
        const uint32_t             eb = (t & 1u) ? 2u : 4u, fs = V + rng.below(3);
        std::vector<uint8_t>       full_h(size_t(R) * V * eb);
        for (uint8_t& b : full_h) b = uint8_t(rng.next());
        TpVocabMergeArgs           MA[2];
        for (uint32_t r = 0; r < 2; ++r) {
            const TpRange vr = L[r].vocab_rows;
            const uint32_t ls = (r == 0 && rng.coin()) ? V0 : vr.count + rng.below(3);  // V0 => zero-copy send
            std::vector<uint8_t> loc(size_t(R) * ls * eb, 0xEE);
            for (uint32_t row = 0; row < R && ls > 0; ++row) {
                std::memcpy(&loc[size_t(row) * ls * eb], &full_h[(size_t(row) * V + vr.offset) * eb], size_t(vr.count) * eb);
            }
            MA[r].local_logits = dup(loc, keep); MA[r].local_stride = ls; MA[r].send = dalloc(uint64_t(R) * V0 * eb, keep);
            MA[r].gathered = dalloc(2u * uint64_t(R) * V0 * eb, keep); MA[r].full = dalloc(uint64_t(R) * fs * eb, keep);
            MA[r].full_stride = fs; MA[r].rows = R; MA[r].elem_bytes = eb;
        }
        LoopbackHub  hub(2);
        LoopbackComm c0(&hub, 0), c1(&hub, 1);
        Status       st[2];
        run_pair([&] { st[0] = qw4_tp_vocab_allgather_or_merge(c0, *g_gpu->s0, L[0], MA[0]); },
                 [&] { st[1] = qw4_tp_vocab_allgather_or_merge(c1, *g_gpu->s1, L[1], MA[1]); });
        bool mok = st[0].ok() && st[1].ok();
        for (uint32_t r = 0; r < 2 && mok; ++r) {
            const std::vector<uint8_t> out = dget(MA[r].full, uint64_t(R) * fs * eb);
            for (uint32_t row = 0; row < R; ++row) {
                const uint8_t* o = &out[size_t(row) * fs * eb];
                mok = mok && std::memcmp(o, &full_h[size_t(row) * V * eb], size_t(V) * eb) == 0 &&
                      std::all_of(o + size_t(V) * eb, o + size_t(fs) * eb, [](uint8_t b) { return b == 0xA5u; });
            }
        }
        TpVocabMergeArgs m1;  // tp = 1: in place (no-op) and copy into a padded buffer
        m1.local_logits = m1.full = dup(full_h, keep); m1.rows = R; m1.elem_bytes = eb;
        mok = mok && qw4_tp_vocab_allgather_or_merge(*null_comm, s0, L1, m1).ok() && dget(m1.full, full_h.size()) == full_h;
        m1.full = dalloc(full_h.size(), keep);
        mok = mok && qw4_tp_vocab_allgather_or_merge(*null_comm, s0, L1, m1).ok() && dget(m1.full, full_h.size()) == full_h;
        expect(mok, "trial %u: allgather_or_merge R %u V %u elem %u stride %u bit-identical [R, V] on both ranks + tp=1",
               t, R, V, eb, fs);

        if ((t % 4u) == 0) {  // lm_head [V, D] row slices (BF16 view + BF16 / FP8_PerRow / NVFP4 DenseWeight tiers)
            // D MUST come from the layout (lm_head is [vocab, hidden]); a hard-coded D (formerly 64 vs hidden 128) made
            // the buffer half the size tp_slice_lm_head expects.
            const uint32_t              D  = L[0].hidden;
            const std::vector<uint16_t> lm = gen_bf16(rng, size_t(V) * D);
            const BufferView            dl = dup(lm, keep);
            bool                        lok = true;
            for (uint32_t r = 0; r < 2; ++r) {
                TpShardStorage stg;
                BufferView     out;
                const TpRange  vr = L[r].lm_head_rows();
                must(tp_slice_lm_head(L[r], *g_gpu->dev, s0, dl, &stg, &out), "tp_slice_lm_head");
                lok = lok && (vr.count == 0 ? !out.valid()
                                            : dget(out, uint64_t(vr.count) * D * 2u) ==
                                                  host_box(as_bytes(lm), 1, V, D * 2u, vr.offset, vr.count, 0, D * 2u));
            }
            TpShardStorage stg;
            BufferView     out1, bad;
            lok = lok && tp_slice_lm_head(L1, *g_gpu->dev, s0, dl, &stg, &out1).ok() && out1.dev_addr == dl.dev_addr;
            // Regression: a [V, D / 2] buffer (half the bytes) is rejected with InvalidArgument on every tp_size,
            // including tp = 1, which only aliases and therefore must validate up front.
            const BufferView half = dl.slice(0, dl.size / 2u);
            lok = lok && is_inval(tp_slice_lm_head(L[0], *g_gpu->dev, s0, half, &stg, &bad)) &&
                  is_inval(tp_slice_lm_head(L[1], *g_gpu->dev, s0, half, &stg, &bad)) &&
                  is_inval(tp_slice_lm_head(L1, *g_gpu->dev, s0, half, &stg, &bad));
            expect(lok, "trial %u: BF16 lm_head [%u, %u] rows [0, V0) / [V0, V) bit-exact; tp=1 aliases; [V, D/2] "
                        "rejected", t, V, D);
            for (const QuantKind q : kDenseQ) {  // tiered lm_head: rows + per-row scales / block scales + s_tensor
                const HostDense   h   = gen_dense(rng, q, V, D);
                const DenseWeight dw  = up_dense(h, keep);
                bool              qok = true;
                for (uint32_t r = 0; r < 2; ++r) {
                    TpShardStorage qs;
                    DenseWeight    o{};
                    const TpRange  vr = L[r].lm_head_rows();
                    must(tp_slice_lm_head_dense(L[r], *g_gpu->dev, s0, dw, &qs, &o), "tp_slice_lm_head_dense");
                    qok = qok && (vr.count == 0 ? !o.w.valid()
                                                : same(get_dense(o), host_slice(h, TpSplitAxis::Rows, vr)) &&
                                                      (q != QuantKind::NVFP4_G16 ||
                                                       nvfp4_aux_ok(o.s_block, o.s_tensor, 1, vr.count, D)));
                }
                TpShardStorage qs;
                DenseWeight    o1{}, ob{};
                DenseWeight    wrong = dw;
                wrong.k_cols         = D / 2u;
                qok = qok && tp_slice_lm_head_dense(L1, *g_gpu->dev, s0, dw, &qs, &o1).ok() && o1.w.dev_addr == dw.w.dev_addr &&
                      is_inval(tp_slice_lm_head_dense(L[0], *g_gpu->dev, s0, wrong, &qs, &ob)) &&
                      is_inval(tp_slice_lm_head_dense(L1, *g_gpu->dev, s0, wrong, &qs, &ob));
                expect(qok, "trial %u: lm_head DenseWeight quant %d [%u, %u] rank slices bit-exact; tp=1 aliases; "
                            "[V, D/2] rejected", t, int(q), V, D);
            }
        }
    }
    check(g_failures == f0, "P6 vocab-parallel: %u trials (ties, -inf, NaN, +-0, ids 0 / V0-1 / V0 / V-1)", trials);
}

// =================================================================================================================
// v24 TP2_HEADSCREEN helpers: HeadScreen key order / canonical values / sub.ftz on the host
// =================================================================================================================
uint32_t hs_key(uint32_t u) {  // == detail::qw4_hs_order_key
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        u = 0xFF800000u;
    } else if ((u & 0x7FFFFFFFu) == 0u) {
        u = 0u;
    }
    return (u & 0x80000000u) != 0u ? ~u : (u | 0x80000000u);
}
uint32_t hs_canon(uint32_t u) {  // key round trip: NaN -> -inf, -0 -> +0
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0xFF800000u;
    if ((u & 0x7FFFFFFFu) == 0u) return 0u;
    return u;
}
uint64_t hs_pack(uint32_t v, uint32_t id) { return (uint64_t(hs_key(v)) << 32) | uint64_t(0xFFFFFFFFu - id); }
uint32_t ftz_bits(uint32_t u) { return (u & 0x7F800000u) == 0u ? (u & 0x80000000u) : u; }
// sub.ftz.f32 (the TP = 1 draft margin): flushed operands, IEEE-RN host subtraction, flushed result.
uint32_t sub_ftz_bits(uint32_t a, uint32_t b) { return ftz_bits(f2u(u2f(ftz_bits(a)) - u2f(ftz_bits(b)))); }
bool     is_nan_bits(uint32_t u) { return (u & 0x7FFFFFFFu) > 0x7F800000u; }
// Bitwise equality, except that any two NaNs match (host vs device default-NaN encodings differ; device-vs-device
// comparisons always use plain ==).
bool     same_or_nan(uint32_t a, uint32_t b) { return a == b || (is_nan_bits(a) && is_nan_bits(b)); }

constexpr uint32_t kHsRows = kMaxHeadScreenBatch;  // x rows per trial (== the largest batch bucket)

// One randomized lm_head [V, D] + x [16, D], its vocab shards and the TP = 1 / per-rank HeadScreen states.
struct HsShards {
    Keep                  keep;
    uint32_t              V = 0, D = 0, V0 = 0;
    Qwen4TpLayout         L1, L[2];
    std::vector<uint16_t> lm, x;
    BufferView            d_lm, d_x, lm_r[2];
    HeadScreenState       full, st[2];
};

// flavor (planted rows use the sign pattern of x row 0; `hot` = 0.5 * sign, `second` = 0.25 * sign):
//   0 random | 1 hot on rank 0 + duplicate on rank 1 (cross-rank tie) | 2 hot duplicated on one rank (intra tie)
//   3 hot + second on rank 1 | 4 hot on rank 0, second on rank 1 | 5 hot outside the draft shortlist, second in the
//   always-scanned tail | 6 negative world (every random row anti-aligned with x row 0; zero / subnormal rows win).
// Edge rows everywhere: all-zero rows, BF16-subnormal rows (+ +-1e4..3e4 rows in flavor 0 only, where nothing is
// planted); x rows may all equal row 0 and the last x row may be all zero (every logit +0: maximal tie).
void hs_make(Rng& rng, uint32_t V, uint32_t D, uint32_t flavor, bool fp8, bool nvfp4, HsShards* h) {
    CfgSpec cs;
    cs.vocab = V;
    const Qwen4Config c = make_cfg(cs);
    must(Qwen4TpLayout::create(c, 1, 0, &h->L1), "hs L1");
    must(Qwen4TpLayout::create(c, 2, 0, &h->L[0]), "hs L r0");
    must(Qwen4TpLayout::create(c, 2, 1, &h->L[1]), "hs L r1");
    h->V  = V;
    h->D  = D;
    h->V0 = h->L[0].vocab_split;
    h->x.assign(size_t(kHsRows) * D, 0);
    for (uint16_t& b : h->x) b = f32_to_bf16_rne(float(int(rng.range(0, 64)) - 32) / 16.0f);
    if (rng.below(3) == 0) {
        for (uint32_t b = 1; b < kHsRows; ++b) std::memcpy(&h->x[size_t(b) * D], h->x.data(), size_t(D) * 2u);
    }
    if (rng.below(3) == 0) std::fill(h->x.begin() + std::ptrdiff_t(size_t(kHsRows - 1u) * D), h->x.end(), uint16_t(0));
    const uint16_t* x0 = h->x.data();
    h->lm.assign(size_t(V) * D, 0);
    for (uint32_t v = 0; v < V; ++v) {
        uint16_t*      row  = &h->lm[size_t(v) * D];
        const uint32_t kind = rng.below(24);
        for (uint32_t d = 0; d < D; ++d) {
            uint16_t e = 0;
            if (kind == 0u) {
                e = 0;
            } else if (kind == 1u) {
                e = uint16_t((rng.coin() ? 0x8000u : 0u) | (1u + rng.below(0x7Fu)));  // BF16 subnormal
            } else if (kind == 2u && flavor == 0u) {  // large rows only in the random flavor: they would out-score
                                                      // every planted row (|logit| ~ 1e5 vs ~0.5 * sum |x0|)
                e = f32_to_bf16_rne(float(rng.range(1, 3)) * 1.0e4f * (rng.coin() ? -1.0f : 1.0f));
            } else if (flavor == 6u) {
                const float mag = float(rng.range(1, 8)) / 16.0f;
                e               = f32_to_bf16_rne((x0[d] & 0x8000u) != 0 ? mag : -mag);
            } else {
                e = f32_to_bf16_rne(float(int(rng.range(0, 2000)) - 1000) / 2000.0f);
            }
            row[d] = e;
        }
    }
    auto plant = [&](uint32_t v, float scale) {
        if (v >= V) return;
        for (uint32_t d = 0; d < D; ++d) h->lm[size_t(v) * D + d] = f32_to_bf16_rne((x0[d] & 0x8000u) != 0 ? -scale : scale);
    };
    const uint32_t V0 = h->V0, V1 = V - V0;
    auto           p0 = [&]() { return rng.below(V0); };
    auto           p1 = [&]() { return V1 > 0 ? V0 + rng.below(V1) : rng.below(V0); };
    switch (flavor) {
        case 1: { const uint32_t a = p0(); plant(a, 0.5f); plant(p1(), 0.5f); break; }
        case 2: plant(V1 >= 2 ? p1() : p0(), 0.5f); plant(V1 >= 2 ? p1() : p0(), 0.5f); break;
        case 3: plant(p1(), 0.5f); plant(p1(), 0.25f); break;
        case 4: plant(p0(), 0.5f); plant(p1(), 0.25f); break;
        case 5: plant(V / 4u + rng.below(V / 4u + 1u), 0.5f); plant(V - 1u - rng.below(std::min(V, 512u)), 0.25f); break;
        default: break;
    }
    h->d_lm = dup(h->lm, h->keep);
    h->d_x  = dup(h->x, h->keep);
    CudaStream& s0 = *g_gpu->s0;
    if (fp8) must(head_screen_build(*g_gpu->dev, s0, h->d_lm, V, D, &h->full), "head_screen_build (full)");
    if (nvfp4) must(head_screen_build_draft_nvfp4(*g_gpu->dev, s0, h->d_lm, V, D, &h->full), "draft build (full)");
    for (uint32_t r = 0; r < 2; ++r) {
        const TpRange vr = h->L[r].vocab_rows;
        if (vr.count == 0) continue;
        h->lm_r[r] = h->d_lm.slice(uint64_t(vr.offset) * D * 2u, uint64_t(vr.count) * D * 2u);
        if (fp8) must(head_screen_build(*g_gpu->dev, s0, h->lm_r[r], vr.count, D, &h->st[r]), "head_screen_build (rank)");
        if (nvfp4) {
            must(head_screen_build_draft_nvfp4(*g_gpu->dev, s0, h->lm_r[r], vr.count, D, &h->st[r]), "draft build (rank)");
        }
    }
    sync_all();
}

// Host HeadScreen argmax of one exact logit row: largest key, ties -> lowest id; value canonical.
void hs_host_top1(const uint32_t* row, uint32_t V, int32_t* id, uint32_t* val) {
    uint64_t best = 0;
    for (uint32_t i = 0; i < V; ++i) best = std::max(best, hs_pack(row[i], i));
    *id  = int32_t(0xFFFFFFFFu - uint32_t(best & 0xFFFFFFFFull));
    *val = hs_canon(row[uint32_t(*id)]);
}

// =================================================================================================================
// P8a (CPU) draft scan ranges: tp_draft_scan_range / tp_draft_scan_split partition the TP = 1 scan set
// =================================================================================================================
// Rows visited by qw4_draft_scan_plan(vocab, n, tail): exactly-once check + membership mask.
bool plan_rows(uint32_t vocab, uint32_t n, uint32_t tail, uint32_t offset, std::vector<uint8_t>* mask) {
    const Qw4DraftScanPlan p  = qw4_draft_scan_plan(vocab, n, tail);
    bool                   ok = p.n_rows <= vocab && p.head_n <= p.n_rows;
    for (uint32_t i = 0; i < p.n_rows && ok; ++i) {
        const uint32_t row = i < p.head_n ? i : p.tail_base + (i - p.head_n);
        ok                 = row < vocab && (*mask)[size_t(offset) + row] == 0;
        if (ok) (*mask)[size_t(offset) + row] = 1;
    }
    return ok;
}

void prop_draft_scan(uint32_t trials) {
    section("P8a (CPU) v24 draft scan ranges: per-rank (head, tail) partition the TP = 1 scan set, each row once");
    const int             f0   = g_failures;
    static const uint32_t kV[] = {1, 2, 100, 129, 257, 512, 513, 1000, 1024, 1025, 4097, 248320};
    for (uint32_t t = 0; t < trials; ++t) {
        Rng            rng = rng_for(80, t);
        const uint32_t V   = rng.coin() ? kV[rng.below(12)] : rng.range(1, 300000);
        CfgSpec        cs;
        cs.vocab = V;
        const Qwen4Config c = make_cfg(cs);
        Qwen4TpLayout     L1, L[2];
        must(Qwen4TpLayout::create(c, 1, 0, &L1), "scan L1");
        must(Qwen4TpLayout::create(c, 2, 0, &L[0]), "scan L r0");
        must(Qwen4TpLayout::create(c, 2, 1, &L[1]), "scan L r1");
        const uint32_t V0     = L[0].vocab_split;
        const uint32_t pick[] = {0u, 1u, V0, V0 + 1u, V0 > 0 ? V0 - 1u : 0u, V > 513 ? V - 513u : 1u, V > 512 ? V - 512u : 2u,
                                 V, V + 7u, rng.below(V + 1u), kDraftShortlistDefault, kDraftShortlistMaxN};
        bool ok = true;
        for (uint32_t mode = 0; mode < 2 && ok; ++mode) {  // 0: legacy shortlist N, 1: explicit (H, T)
            const uint32_t H = pick[rng.below(12)];
            const uint32_t T = mode == 0 ? kDraftScanLegacyTail : (rng.coin() ? pick[rng.below(12)] : kDraftShortlistTailRows);
            std::vector<uint8_t> ref(V, 0), got(V, 0), one(V, 0);
            ok = ok && plan_rows(V, H, mode == 0 ? kDraftScanLegacyTail : T, 0, &ref);
            // Legacy == explicit (N, N ? kDraftShortlistTailRows : 0).
            if (mode == 0) {
                std::vector<uint8_t> ex(V, 0);
                ok = ok && plan_rows(V, H, H > 0 ? kDraftShortlistTailRows : 0u, 0, &ex) && ex == ref;
            }
            for (uint32_t r = 0; r < 2 && ok; ++r) {
                const TpDraftScan sc = mode == 0 ? tp_draft_scan_range(L[r], H) : tp_draft_scan_split(V, 2, r, H, T);
                const TpRange     vr = L[r].vocab_rows;
                ok = ok && (sc.skip == (vr.count == 0 || (sc.head_rows == 0 && sc.tail_rows == 0 && mode == 1 &&
                                                            qw4_draft_scan_plan(V, H, T).n_rows < V)));
                if (!sc.skip) ok = ok && plan_rows(vr.count, sc.head_rows, sc.tail_rows, vr.offset, &got);
                // An active legacy shortlist never leaves a non-empty shard without rows.
                if (mode == 0 && vr.count > 0) ok = ok && !sc.skip;
            }
            ok = ok && got == ref;
            const TpDraftScan s1 = mode == 0 ? tp_draft_scan_range(L1, H) : tp_draft_scan_split(V, 1, 0, H, T);
            ok = ok && !s1.skip && plan_rows(V, s1.head_rows, s1.tail_rows, 0, &one) && one == ref;
            expect(ok, "trial %u: V %u V0 %u mode %u H %u T %u: rank scans partition the TP = 1 set (each row once)", t, V,
                   V0, mode, H, T);
        }
    }
    check(g_failures == f0, "P8a draft scan ranges: %u trials (legacy shortlist + explicit head/tail, overlap, empty shards)",
          trials);
}

// =================================================================================================================
// P8b (GPU) mode-A vocab top-1 over rows 1..16 with invalid ids, +-0 cross-rank ties, -inf / subnormal values
// =================================================================================================================
void prop_mode_a_rows16(uint32_t trials) {
    section("P8b mode-A vocab top-1 allreduce, rows 1..16: invalid ids => no candidate, +-0 / cross-rank ties");
    const int             f0     = g_failures;
    static const uint32_t kVals[] = {0x00000000u, 0x80000000u, 0xFF800000u, 0x00000001u, 0x80000001u, 0x3F800000u,
                                     0xBF800000u, 0x7F7FFFFFu, 0x461C4000u, 0x007FFFFFu};
    for (uint32_t t = 0; t < trials; ++t) {
        Rng            rng = rng_for(81, t);
        Keep           keep;
        const uint32_t R = rng.range(1, kMaxHeadScreenBatch), V = rng.coin() ? rng.range(2, 3000) : 129u + rng.below(3);
        CfgSpec        cs;
        cs.vocab = V;
        const Qwen4Config c = make_cfg(cs);
        Qwen4TpLayout     L[2];
        must(Qwen4TpLayout::create(c, 2, 0, &L[0]), "A L r0");
        must(Qwen4TpLayout::create(c, 2, 1, &L[1]), "A L r1");
        std::vector<int32_t>  ids[2];
        std::vector<uint32_t> vals[2];
        for (uint32_t r = 0; r < 2; ++r) {
            const uint32_t vl = L[r].vocab_local();
            ids[r].resize(R);
            vals[r].resize(R);
            for (uint32_t i = 0; i < R; ++i) {
                const uint32_t k = rng.below(8);
                ids[r][i]        = k == 0 ? -1 : (k == 1 ? int32_t(vl + rng.below(3)) : int32_t(rng.below(std::max(vl, 1u))));
                vals[r][i]       = kVals[rng.below(10)];
            }
        }
        for (uint32_t i = 0; i < R; ++i) {  // force +-0 cross-rank ties on some rows
            if (rng.below(3) == 0) {
                vals[0][i] = 0x80000000u;
                vals[1][i] = 0u;
            }
        }
        std::vector<int32_t>  ref_id(R);
        std::vector<uint32_t> ref_v(R);
        for (uint32_t i = 0; i < R; ++i) {
            uint32_t bv = 0, bi = 0;
            for (uint32_t r = 0; r < 2; ++r) {
                const uint32_t vl  = L[r].vocab_local();
                const bool     has = vl > 0 && ids[r][i] >= 0 && uint32_t(ids[r][i]) < vl;
                const uint32_t v   = has ? vals[r][i] : 0x7FC00000u;
                const uint32_t id  = has ? uint32_t(ids[r][i]) + L[r].vocab_offset() : 0xFFFFFFFFu;
                if (r == 0 || better(v, id, bv, bi)) { bv = v; bi = id; }
            }
            ref_id[i] = bi == 0xFFFFFFFFu ? -1 : int32_t(bi);
            ref_v[i]  = bv;
        }
        TpVocabTop1Args A[2];
        for (uint32_t r = 0; r < 2; ++r) {
            A[r].local_ids = dup(ids[r], keep); A[r].local_vals = dup(vals[r], keep);
            A[r].packed = dalloc(uint64_t(R) * 8u, keep); A[r].gathered = dalloc(tp_top1_gathered_bytes(2, R), keep);
            A[r].out_ids = dalloc(uint64_t(R) * 4u, keep); A[r].out_vals = dalloc(uint64_t(R) * 4u, keep); A[r].rows = R;
        }
        LoopbackHub  hub(2);
        LoopbackComm c0(&hub, 0), c1(&hub, 1);
        Status       st[2];
        run_pair([&] { st[0] = qw4_tp_vocab_top1_allreduce(c0, *g_gpu->s0, L[0], A[0]); },
                 [&] { st[1] = qw4_tp_vocab_top1_allreduce(c1, *g_gpu->s1, L[1], A[1]); });
        bool ok = true;
        for (uint32_t r = 0; r < 2; ++r) {
            ok = ok && st[r].ok() && from_bytes<int32_t>(dget(A[r].out_ids, uint64_t(R) * 4u)) == ref_id &&
                 from_bytes<uint32_t>(dget(A[r].out_vals, uint64_t(R) * 4u)) == ref_v;
        }
        expect(ok, "trial %u: R %u V %u mode-A ids / value bits == host merge on both ranks", t, R, V);
    }
    check(g_failures == f0, "P8b mode-A rows 1..16: %u trials (ids -1 / >= V_local, +-0 ties, -inf, subnormal, max)",
          trials);
}

// =================================================================================================================
// P8 (GPU) sharded FP8 / NVFP4 HeadScreen + mode-A all-reduce == TP = 1 HeadScreen == exact BF16 GEMV argmax
// =================================================================================================================
void prop_tp2_headscreen(uint32_t trials) {
    section("P8 v24 sharded HeadScreen (single-row + batched out_logits) + mode-A all-reduce == TP = 1 (bitwise)");
    const int             f0   = g_failures;
    CudaStream&           s0   = *g_gpu->s0;
    CudaStream*           S[2] = {g_gpu->s0.get(), g_gpu->s1.get()};
    static const uint32_t kV[] = {129, 257, 300, 1000, 1500, 2500, 4097};
    static const uint32_t kD[] = {64, 128, 256};
    uint32_t              n_tie_rows = 0, n_dead = 0;
    for (uint32_t t = 0; t < trials; ++t) {
        Rng            rng = rng_for(82, t);
        const uint32_t V   = (t % 3u) == 2u ? rng.range(130, 6000) : kV[rng.below(7)];
        const uint32_t D   = kD[rng.below(3)];
        HsShards       h;
        const bool     nv  = rng.below(4) != 0;  // 2-tier NVFP4-first screen, else the FP8-only screen
        hs_make(rng, V, D, t % 7u, /*fp8=*/true, nv, &h);
        Keep& keep = h.keep;

        // Exact reference: eager BF16 GEMV (out_f32, one R = 1 launch per x row), the order the HeadScreen verify
        // reproduces bit for bit.
        const BufferView gy = dalloc(uint64_t(kHsRows) * V * 4u, keep);
        for (uint32_t b = 0; b < kHsRows; ++b) {
            Bf16GemvArgs g{};
            g.x = h.d_x.slice(uint64_t(b) * D * 2u, uint64_t(D) * 2u);
            g.w = h.d_lm; g.y = gy.slice(uint64_t(b) * V * 4u, uint64_t(V) * 4u);
            g.rows = 1; g.n = V; g.k = D; g.out_f32 = true;
            must(g_gpu->k.bf16_gemv(s0, g), "exact bf16_gemv");
        }
        const std::vector<uint32_t> G = from_bytes<uint32_t>(dget(gy, uint64_t(kHsRows) * V * 4u));
        std::vector<int32_t>        ref_tok(kHsRows);
        std::vector<uint32_t>       ref_val(kHsRows);
        for (uint32_t b = 0; b < kHsRows; ++b) {
            hs_host_top1(&G[size_t(b) * V], V, &ref_tok[b], &ref_val[b]);
            uint32_t ties = 0;
            for (uint32_t i = 0; i < V; ++i) ties += hs_key(G[size_t(b) * V + i]) == hs_key(ref_val[b]) ? 1u : 0u;
            n_tie_rows += ties > 1u ? 1u : 0u;
        }
        auto exact_at = [&](uint32_t b, uint32_t gid) { return hs_canon(G[size_t(b) * V + gid]); };

        // (a) single row: qw4_head_screen_candidates (+ out_logit) per rank -> mode A rows = 1.
        bool ok = true;
        for (uint32_t rep = 0; rep < 2; ++rep) {
            const uint32_t   b  = rep == 0 ? 0u : rng.below(kHsRows);
            const BufferView xb = h.d_x.slice(uint64_t(b) * D * 2u, uint64_t(D) * 2u);
            const BufferView t1 = dalloc(4, keep), l1 = dalloc(4, keep);
            must(qw4_head_screen_candidates(s0, h.full, h.d_lm, xb, t1, l1), "HeadScreen tp=1");
            const int32_t  tok1 = from_bytes<int32_t>(dget(t1, 4))[0];
            const uint32_t val1 = from_bytes<uint32_t>(dget(l1, 4))[0];
            ok = ok && tok1 == ref_tok[b] && val1 == ref_val[b];
            TpVocabTop1Args A[2];
            for (uint32_t r = 0; r < 2; ++r) {
                if (h.L[r].vocab_local() > 0) {
                    A[r].local_ids  = dalloc(4, keep);
                    A[r].local_vals = dalloc(4, keep);
                    must(qw4_head_screen_candidates(*S[r], h.st[r], h.lm_r[r], xb, A[r].local_ids, A[r].local_vals),
                         "HeadScreen rank");
                    const int32_t lt = from_bytes<int32_t>(dget(A[r].local_ids, 4))[0];
                    ok = ok && lt >= 0 && uint32_t(lt) < h.L[r].vocab_local() &&
                         from_bytes<uint32_t>(dget(A[r].local_vals, 4))[0] == exact_at(b, h.L[r].vocab_offset() + uint32_t(lt));
                }
                A[r].packed = dalloc(8, keep); A[r].gathered = dalloc(16, keep);
                A[r].out_ids = dalloc(4, keep); A[r].out_vals = dalloc(4, keep); A[r].rows = 1;
            }
            sync_all();
            LoopbackHub  hub(2);
            LoopbackComm c0(&hub, 0), c1(&hub, 1);
            Status       st[2];
            run_pair([&] { st[0] = qw4_tp_vocab_top1_allreduce(c0, *g_gpu->s0, h.L[0], A[0]); },
                     [&] { st[1] = qw4_tp_vocab_top1_allreduce(c1, *g_gpu->s1, h.L[1], A[1]); });
            for (uint32_t r = 0; r < 2; ++r) {
                ok = ok && st[r].ok() && from_bytes<int32_t>(dget(A[r].out_ids, 4))[0] == tok1 &&
                     from_bytes<uint32_t>(dget(A[r].out_vals, 4))[0] == val1;
            }
        }
        expect(ok, "trial %u: V %u D %u nvfp4 %d single-row: tp=2 (id, logit bits) == tp=1 HeadScreen == exact GEMV",
               t, V, D, int(nv));

        // (b) batched: bucket 1..16, active_count <= bucket (dead slots), out_logits.
        for (uint32_t rep = 0; rep < 2; ++rep) {
            const uint32_t bucket = rep == 0 ? kHsRows : rng.range(1, kHsRows);
            const uint32_t live   = rng.coin() ? bucket : rng.range(1, bucket);
            n_dead += bucket - live;
            std::vector<uint8_t> cb(sizeof(Qw4BatchCtrl), 0);
            Qw4BatchCtrl         hc{};
            hc.active_count = live;
            std::memcpy(cb.data(), &hc, sizeof(hc));
            const BufferView          dc     = dup(cb, keep);
            const Qw4BatchCtrl* const d_ctrl = dc.dev_ptr<const Qw4BatchCtrl>();
            const BufferView          xs     = h.d_x.slice(0, uint64_t(bucket) * D * 2u);
            const uint64_t            rb     = uint64_t(bucket) * 4u;
            // TP = 1 with and without out_logits.
            const BufferView ot = dalloc(rb, keep), ol = dalloc(rb, keep), ot0 = dalloc(rb, keep);
            must(qw4_head_screen_batch(s0, h.full, d_ctrl, h.d_lm, xs, bucket, ot, ol), "batch tp=1 (+logits)");
            must(qw4_head_screen_batch(s0, h.full, d_ctrl, h.d_lm, xs, bucket, ot0), "batch tp=1 (legacy)");
            const std::vector<int32_t>  t1  = from_bytes<int32_t>(dget(ot, rb));
            const std::vector<uint32_t> l1  = from_bytes<uint32_t>(dget(ol, rb));
            const std::vector<uint32_t> t0  = from_bytes<uint32_t>(dget(ot0, rb));
            bool                        bok = true;
            for (uint32_t b = 0; b < bucket; ++b) {
                if (b < live) {
                    bok = bok && t1[b] == ref_tok[b] && l1[b] == ref_val[b] && t0[b] == uint32_t(t1[b]);
                } else {  // dead: (-1, qNaN) with out_logits; untouched (canary) without
                    bok = bok && t1[b] == -1 && l1[b] == 0x7FC00000u && t0[b] == 0xA5A5A5A5u;
                }
            }
            // TP = 2: per-rank batched HeadScreen (local ids + exact logits) -> mode A rows = bucket.
            TpVocabTop1Args A[2];
            for (uint32_t r = 0; r < 2; ++r) {
                if (h.L[r].vocab_local() > 0) {
                    A[r].local_ids  = dalloc(rb, keep);
                    A[r].local_vals = dalloc(rb, keep);
                    must(qw4_head_screen_batch(*S[r], h.st[r], d_ctrl, h.lm_r[r], xs, bucket, A[r].local_ids,
                                               A[r].local_vals),
                         "batch rank");
                    const std::vector<int32_t>  lt = from_bytes<int32_t>(dget(A[r].local_ids, rb));
                    const std::vector<uint32_t> lv = from_bytes<uint32_t>(dget(A[r].local_vals, rb));
                    for (uint32_t b = 0; b < bucket; ++b) {
                        if (b < live) {
                            bok = bok && lt[b] >= 0 && uint32_t(lt[b]) < h.L[r].vocab_local() &&
                                  lv[b] == exact_at(b, h.L[r].vocab_offset() + uint32_t(lt[b]));
                        } else {
                            bok = bok && lt[b] == -1 && lv[b] == 0x7FC00000u;
                        }
                    }
                }
                A[r].packed = dalloc(rb * 2u, keep); A[r].gathered = dalloc(tp_top1_gathered_bytes(2, bucket), keep);
                A[r].out_ids = dalloc(rb, keep); A[r].out_vals = dalloc(rb, keep); A[r].rows = bucket;
            }
            sync_all();
            LoopbackHub  hub(2);
            LoopbackComm c0(&hub, 0), c1(&hub, 1);
            Status       st[2];
            run_pair([&] { st[0] = qw4_tp_vocab_top1_allreduce(c0, *g_gpu->s0, h.L[0], A[0]); },
                     [&] { st[1] = qw4_tp_vocab_top1_allreduce(c1, *g_gpu->s1, h.L[1], A[1]); });
            for (uint32_t r = 0; r < 2; ++r) {
                bok = bok && st[r].ok();
                if (!st[r].ok()) continue;
                const std::vector<int32_t>  oi = from_bytes<int32_t>(dget(A[r].out_ids, rb));
                const std::vector<uint32_t> ov = from_bytes<uint32_t>(dget(A[r].out_vals, rb));
                for (uint32_t b = 0; b < bucket; ++b) {
                    bok = bok && (b < live ? (oi[b] == t1[b] && ov[b] == l1[b]) : (oi[b] == -1 && ov[b] == 0x7FC00000u));
                }
            }
            expect(bok, "trial %u: V %u D %u nvfp4 %d bucket %u live %u: batched out_logits == exact GEMV at the token; "
                        "dead slots (-1, qNaN); tp=2 mode A == tp=1 on both ranks",
                   t, V, D, int(nv), bucket, live);
        }
    }
    check(g_failures == f0, "P8 sharded HeadScreen: %u trials (%u exact-tie rows, %u dead batch slots; ties -> lowest id)",
          trials, n_tie_rows, n_dead);
    if (trials >= 14u) {  // >= 2 full flavor cycles
        check(n_tie_rows > 0u && n_dead > 0u, "P8 coverage: exact top-1 ties and dead batch slots exercised");
    }
}

// =================================================================================================================
// P9 (GPU) sharded NVFP4 draft head: per-rank top-2 + qw4_tp_draft_top2_allreduce == TP = 1 token / margin, bitwise
// =================================================================================================================
struct DraftOut {
    int32_t  tok    = 0;
    uint32_t margin = 0;
    uint32_t top2[4] = {0, 0, 0, 0};
    bool     operator==(const DraftOut& o) const {
        return tok == o.tok && margin == o.margin && std::memcmp(top2, o.top2, sizeof(top2)) == 0;
    }
};

// Host model of pack + reduce (wire records u32[4]; `local` nullptr => no row).
void draft_pack_ref(const uint32_t* local, uint32_t vl, uint32_t off, uint32_t* out) {
    out[0] = 0xFF800000u; out[1] = 0xFFFFFFFFu; out[2] = 0xFF800000u; out[3] = 0u;
    if (local == nullptr || vl == 0 || (local[3] & kQw4DraftTop2HasTop1) == 0u || local[1] >= vl) return;
    out[0] = hs_canon(local[0]); out[1] = local[1] + off; out[3] = kQw4DraftTop2HasTop1;
    if ((local[3] & kQw4DraftTop2HasRunnerUp) != 0u) { out[2] = hs_canon(local[2]); out[3] |= kQw4DraftTop2HasRunnerUp; }
}
DraftOut draft_reduce_ref(const uint32_t* g, uint32_t tp) {
    uint64_t best = 0;
    uint32_t win  = 0xFFFFFFFFu;
    for (uint32_t q = 0; q < tp; ++q) {
        if ((g[4 * q + 3] & kQw4DraftTop2HasTop1) == 0u) continue;
        const uint64_t k = hs_pack(g[4 * q], g[4 * q + 1]);
        if (k > best) { best = k; win = q; }
    }
    bool     has_ru = false;
    uint32_t ru     = 0;
    for (uint32_t q = 0; q < tp; ++q) {
        const bool mine = q == win;
        if ((g[4 * q + 3] & (mine ? kQw4DraftTop2HasRunnerUp : kQw4DraftTop2HasTop1)) == 0u) continue;
        const uint32_t v = hs_canon(g[4 * q + (mine ? 2u : 0u)]);
        if (!has_ru || hs_key(v) > hs_key(ru)) { ru = v; has_ru = true; }
    }
    DraftOut o;
    const bool has1 = win != 0xFFFFFFFFu;
    o.tok     = has1 ? int32_t(g[4 * win + 1]) : 0;
    o.top2[0] = has1 ? hs_canon(g[4 * win]) : 0xFF800000u;
    o.top2[1] = has1 ? g[4 * win + 1] : 0xFFFFFFFFu;
    o.top2[2] = has_ru ? ru : 0xFF800000u;
    o.top2[3] = (has1 ? kQw4DraftTop2HasTop1 : 0u) | (has_ru ? kQw4DraftTop2HasRunnerUp : 0u);
    o.margin  = has_ru ? sub_ftz_bits(o.top2[0], ru) : 0x7F800000u;
    return o;
}

DraftOut read_draft(const BufferView& tok, const BufferView& margin, const BufferView& top2) {
    DraftOut o;
    o.tok = from_bytes<int32_t>(dget(tok, 4))[0];
    if (margin.valid()) o.margin = from_bytes<uint32_t>(dget(margin, 4))[0];
    if (top2.valid()) {
        const std::vector<uint32_t> w = from_bytes<uint32_t>(dget(top2, 16));
        std::memcpy(o.top2, w.data(), 16);
    }
    return o;
}

// Runs the TP = 2 draft top-2 all-reduce over the loopback (local records already on the device; invalid => none).
bool draft_allreduce_pair(const Qwen4TpLayout L[2], const BufferView local[2], Keep& keep, DraftOut out[2]) {
    TpDraftTop2Args A[2];
    for (uint32_t r = 0; r < 2; ++r) {
        A[r].local_top2 = local[r];
        A[r].packed = dalloc(kTpDraftTop2Bytes, keep); A[r].gathered = dalloc(tp_draft_top2_gathered_bytes(2), keep);
        A[r].out_token = dalloc(4, keep); A[r].out_margin = dalloc(4, keep); A[r].out_top2 = dalloc(16, keep);
    }
    sync_all();
    LoopbackHub  hub(2);
    LoopbackComm c0(&hub, 0), c1(&hub, 1);
    Status       st[2];
    run_pair([&] { st[0] = qw4_tp_draft_top2_allreduce(c0, *g_gpu->s0, L[0], A[0]); },
             [&] { st[1] = qw4_tp_draft_top2_allreduce(c1, *g_gpu->s1, L[1], A[1]); });
    if (!st[0].ok() || !st[1].ok()) return false;
    for (uint32_t r = 0; r < 2; ++r) out[r] = read_draft(A[r].out_token, A[r].out_margin, A[r].out_top2);
    return true;
}

void prop_tp2_draft_top2(uint32_t trials) {
    section("P9 v24 sharded NVFP4 draft head: per-rank top-2 + draft_top2_allreduce == TP = 1 token / margin (bitwise)");
    const int             f0   = g_failures;
    CudaStream&           s0   = *g_gpu->s0;
    CudaStream*           S[2] = {g_gpu->s0.get(), g_gpu->s1.get()};
    std::unique_ptr<CollectiveBackend> null_comm;
    must(CollectiveBackend::create_null(&null_comm), "create_null");

    // (a) synthetic records through pack + all-gather + reduce: key order, canonicalisation, sub.ftz margins.
    {
        const uint32_t V = 1000;  // V0 = 512, V1 = 488
        CfgSpec        cs;
        cs.vocab = V;
        const Qwen4Config c = make_cfg(cs);
        Qwen4TpLayout     L[2];
        must(Qwen4TpLayout::create(c, 2, 0, &L[0]), "syn L r0");
        must(Qwen4TpLayout::create(c, 2, 1, &L[1]), "syn L r1");
        struct Case {
            const char* what;
            bool        has[2];
            uint32_t    rec[2][4];
            int32_t     want_tok;     // -2 => model only
            uint32_t    want_margin;  // checked when want_tok != -2
        };
        const uint32_t H1 = kQw4DraftTop2HasTop1, H3 = kQw4DraftTop2HasTop1 | kQw4DraftTop2HasRunnerUp;
        const Case cases[] = {
            {"cross-rank tie: lower id wins, margin +0", {true, true}, {{0x3F800000u, 5, 0x3F000000u, H3}, {0x3F800000u, 2, 0xFF800000u, H1}}, 5, 0u},
            {"subnormal difference flushes (sub.ftz)", {true, true}, {{0x00C00000u, 7, 0xFF800000u, H1}, {0x00800000u, 3, 0xFF800000u, H1}}, 7, 0u},
            {"other rank only, single row: +inf", {false, true}, {{0, 0, 0, 0}, {0xFF800000u, 0, 0xFF800000u, H1}}, 512, 0x7F800000u},
            {"runner-up on the winner's rank", {true, true}, {{0x3F800000u, 1, 0x3F400000u, H3}, {0x3E800000u, 9, 0x3E000000u, H3}}, 1, 0x3E800000u},
            {"runner-up on the other rank", {true, true}, {{0x3E800000u, 1, 0x3E000000u, H3}, {0x3F800000u, 9, 0x3F400000u, H3}}, 521, 0x3E800000u},
            {"-0 vs +0 tie: rank 0, canonical +0", {true, true}, {{0x80000000u, 4, 0xBF800000u, H3}, {0x00000000u, 0, 0xFF800000u, H1}}, 4, 0u},
            {"NaN canonicalised to -inf", {true, true}, {{0x7FC00001u, 3, 0xFF800000u, H1}, {0xBF800000u, 6, 0xC0000000u, H3}}, 518, 0x3F800000u},
            {"no rows anywhere: token 0, +inf", {false, false}, {{0, 0, 0, 0}, {0, 0, 0, 0}}, 0, 0x7F800000u},
            {"local id >= V_local dropped", {true, true}, {{0x40000000u, 600, 0x3F800000u, H3}, {0x3F800000u, 0, 0xFF800000u, H1}}, 512, 0x7F800000u},
            {"-inf - -inf => NaN (as TP = 1)", {true, false}, {{0xFF800000u, 2, 0xFF800000u, H3}, {0, 0, 0, 0}}, 2, 0x7FFFFFFFu},
        };
        for (const Case& cz : cases) {
            Keep       keep;
            BufferView loc[2];
            uint32_t   wire[8];
            for (uint32_t r = 0; r < 2; ++r) {
                if (cz.has[r]) loc[r] = dup(std::vector<uint32_t>(cz.rec[r], cz.rec[r] + 4), keep);
                draft_pack_ref(cz.has[r] ? cz.rec[r] : nullptr, L[r].vocab_local(), L[r].vocab_offset(), &wire[4 * r]);
            }
            const DraftOut ref = draft_reduce_ref(wire, 2);
            DraftOut       out[2];
            bool           ok = draft_allreduce_pair(L, loc, keep, out);
            for (uint32_t r = 0; r < 2 && ok; ++r) {
                ok = out[r].tok == ref.tok && same_or_nan(out[r].margin, ref.margin) &&
                     std::memcmp(out[r].top2, ref.top2, 16) == 0 && out[r] == out[0];
                if (cz.want_tok != -2) ok = ok && out[r].tok == cz.want_tok && same_or_nan(out[r].margin, cz.want_margin);
            }
            check(ok, "P9a synthetic draft top-2: %s (token %d, margin 0x%08x)", cz.what, out[0].tok, out[0].margin);
        }
    }

    // (b) randomized: real per-rank NVFP4 draft heads vs the TP = 1 head (legacy shortlist + explicit ranges).
    static const uint32_t kV[] = {100, 129, 257, 1000, 1025, 1500, 2500, 4097};
    static const uint32_t kD[] = {64, 128, 256};
    uint32_t              n_zero_margin = 0, n_single = 0, n_skip = 0, n_short = 0, n_ru_same = 0, n_ru_other = 0;
    for (uint32_t t = 0; t < trials; ++t) {
        Rng            rng = rng_for(90, t);
        const uint32_t V   = (t % 3u) == 2u ? rng.range(2, 6000) : kV[rng.below(8)];
        const uint32_t D   = kD[rng.below(3)];
        HsShards       h;
        hs_make(rng, V, D, t % 7u, /*fp8=*/false, /*nvfp4=*/true, &h);
        Keep&            keep  = h.keep;
        const uint32_t   V0    = h.V0;
        // Planted rows are aligned with x row 0; the random flavor draws any row (incl. a possibly all-zero last row).
        const uint32_t   xrow  = (t % 7u) == 0u ? rng.below(kHsRows) : 0u;
        const BufferView xb    = h.d_x.slice(uint64_t(xrow) * D * 2u, uint64_t(D) * 2u);
        const bool       fit   = rng.coin();
        const bool       fused = rng.coin();

        // TP = 1 draft head (margin / top2 optional).
        auto draft1 = [&](uint32_t n, uint32_t tail, bool want_margin, bool want_top2, BufferView* top2_out) {
            const BufferView tk = dalloc(4, keep);
            const BufferView mg = want_margin ? dalloc(4, keep) : BufferView{};
            const BufferView t2 = want_top2 ? dalloc(16, keep) : BufferView{};
            must(qw4_head_screen_draft_nvfp4(s0, h.full, xb, tk, n, mg, fit, fused, t2, tail), "draft tp=1");
            if (top2_out != nullptr) *top2_out = t2;
            return read_draft(tk, mg, t2);
        };
        // TP = 2 draft head over per-rank scans; also returns each rank's local record.
        auto draft2 = [&](const TpDraftScan sc[2], DraftOut out[2], DraftOut loc_out[2]) {
            BufferView loc[2];
            for (uint32_t r = 0; r < 2; ++r) {
                if (sc[r].skip) continue;
                const BufferView tk = dalloc(4, keep);
                const BufferView mg = rng.coin() ? dalloc(4, keep) : BufferView{};
                loc[r]              = dalloc(16, keep);
                must(qw4_head_screen_draft_nvfp4(*S[r], h.st[r], xb, tk, sc[r].head_rows, mg, fit, fused, loc[r],
                                                 sc[r].tail_rows),
                     "draft rank");
                loc_out[r] = read_draft(tk, mg, loc[r]);
            }
            return draft_allreduce_pair(h.L, loc, keep, out);
        };

        const uint32_t Ns[] = {0u, 1u + rng.below(V), V0, V0 > 1 ? V0 - 1u : 1u, V0 + 1u, V > 513 ? V - 513u : 1u,
                               V > 512 ? V - 512u : 1u, rng.below(V + 600u)};
        const uint32_t N    = Ns[rng.below(8)];
        BufferView     r1_top2;
        const DraftOut R1   = draft1(N, kDraftScanLegacyTail, true, true, &r1_top2);
        const DraftOut R1m  = draft1(N, kDraftScanLegacyTail, true, false, nullptr);
        const DraftOut R1t  = draft1(N, kDraftScanLegacyTail, false, false, nullptr);
        n_zero_margin += R1.margin == 0u ? 1u : 0u;
        n_short += qw4_draft_scan_plan(V, N, kDraftScanLegacyTail).n_rows < V ? 1u : 0u;
        // out_top2 never perturbs token / margin; the record is self-consistent with them.
        bool ok = R1m.tok == R1.tok && R1m.margin == R1.margin && R1t.tok == R1.tok;
        ok = ok && (R1.top2[3] & kQw4DraftTop2HasTop1) != 0u && R1.top2[1] == uint32_t(R1.tok) &&
             R1.margin == ((R1.top2[3] & kQw4DraftTop2HasRunnerUp) != 0u ? R1.margin : 0x7F800000u) &&
             ((R1.top2[3] & kQw4DraftTop2HasRunnerUp) == 0u || same_or_nan(R1.margin, sub_ftz_bits(R1.top2[0], R1.top2[2])));
        expect(ok, "trial %u: V %u D %u N %u: tp=1 out_top2 leaves token / margin bitwise unchanged, record consistent",
               t, V, D, N);

        // TP = 2 (legacy shortlist rule split per rank) == TP = 1.
        TpDraftScan sc[2] = {tp_draft_scan_range(h.L[0], N), tp_draft_scan_range(h.L[1], N)};
        DraftOut    out[2], loc[2];
        ok = draft2(sc, out, loc);
        for (uint32_t r = 0; r < 2 && ok; ++r) ok = out[r] == R1;
        for (uint32_t r = 0; r < 2; ++r) {
            if (sc[r].skip) { ++n_skip; continue; }
            const uint32_t vl = h.L[r].vocab_local();
            ok = ok && loc[r].top2[1] < vl && loc[r].tok == int32_t(loc[r].top2[1]);
            if (qw4_draft_scan_plan(vl, sc[r].head_rows, sc[r].tail_rows).n_rows == 1u) {
                ++n_single;
                ok = ok && loc[r].top2[3] == kQw4DraftTop2HasTop1 && loc[r].top2[2] == 0xFF800000u;
            }
        }
        // Coverage: where did the global runner-up come from (strictly; ties between the two sources count as neither)?
        if ((R1.top2[3] & kQw4DraftTop2HasRunnerUp) != 0u && !sc[0].skip && !sc[1].skip) {
            const uint32_t w = uint32_t(R1.tok) >= V0 ? 1u : 0u, o = 1u - w, ru = hs_key(R1.top2[2]);
            const bool     w_has = (loc[w].top2[3] & kQw4DraftTop2HasRunnerUp) != 0u;
            const uint32_t kw = w_has ? hs_key(loc[w].top2[2]) : 0u, ko = hs_key(loc[o].top2[0]);
            n_ru_same += (w_has && kw == ru && ko < ru) ? 1u : 0u;
            n_ru_other += (ko == ru && (!w_has || kw < ru)) ? 1u : 0u;
        }
        expect(ok, "trial %u: V %u (V0 %u) D %u N %u fit %d fused %d: tp=2 draft token / margin / record == tp=1 on both "
                   "ranks (tok %d margin 0x%08x)", t, V, V0, D, N, int(fit), int(fused), R1.tok, R1.margin);

        // TP = 1 through the all-reduce entry point (null backend): identical to the direct head.
        {
            TpDraftTop2Args a1;
            a1.local_top2 = r1_top2; a1.packed = dalloc(16, keep); a1.out_token = dalloc(4, keep);
            a1.out_margin = dalloc(4, keep); a1.out_top2 = dalloc(16, keep);
            const bool st = qw4_tp_draft_top2_allreduce(*null_comm, s0, h.L1, a1).ok();
            expect(st && read_draft(a1.out_token, a1.out_margin, a1.out_top2) == R1,
                   "trial %u: tp=1 draft_top2_allreduce (null backend) == direct head", t);
        }

        // Explicit (head, tail) ranges incl. head-only, tail-only, overlap and (0, 0): TP = 2 split == TP = 1 explicit.
        const uint32_t pick[] = {0u, rng.below(V + 2u), V0, V, kDraftShortlistTailRows, V > 1 ? V - 1u : 0u};
        const uint32_t H = pick[rng.below(6)], T = pick[rng.below(6)];
        const DraftOut RE = draft1(H, T, true, true, nullptr);
        bool           eok = true;
        if (qw4_draft_scan_plan(V, H, T).n_rows == V) {  // full fallback == legacy full scan
            eok = eok && RE == draft1(0u, kDraftScanLegacyTail, true, true, nullptr);
        }
        if (H > 0 && T == kDraftShortlistTailRows) {  // explicit (N, tail) == legacy N
            eok = eok && RE == draft1(H, kDraftScanLegacyTail, true, true, nullptr);
        }
        TpDraftScan se[2] = {tp_draft_scan_split(V, 2, 0, H, T), tp_draft_scan_split(V, 2, 1, H, T)};
        eok = eok && draft2(se, out, loc);
        for (uint32_t r = 0; r < 2 && eok; ++r) eok = out[r] == RE;
        n_skip += (se[0].skip ? 1u : 0u) + (se[1].skip ? 1u : 0u);
        expect(eok, "trial %u: V %u (V0 %u) explicit H %u T %u (skip %d/%d): tp=2 == tp=1 explicit (tok %d margin 0x%08x)",
               t, V, V0, H, T, int(se[0].skip), int(se[1].skip), RE.tok, RE.margin);
    }
    check(g_failures == f0, "P9 sharded NVFP4 draft head: %u trials (%u zero margins, %u shortlist scans, %u 1-row "
                            "shards, %u skipped (0-row) ranks, runner-up same rank %u / other rank %u)",
          trials, n_zero_margin, n_short, n_single, n_skip, n_ru_same, n_ru_other);
    if (trials >= 14u) {  // >= 2 full flavor cycles: the planted edge cases must actually have been exercised
        check(n_zero_margin > 0u && n_ru_same > 0u && n_ru_other > 0u && n_skip > 0u,
              "P9 coverage: intra / cross-rank top-1 ties (margin 0), runner-up on the same and the other rank, "
              "0-row ranks all exercised");
    }
}

// =================================================================================================================
// P7 (GPU) end-to-end Qwen4Engine TP = 2 (two threads, in-process RoCE loopback) vs TP = 1
// =================================================================================================================
using stator::EngineConfig;
using stator::FinishReason;
using stator::GenerationRequest;
using stator::PromptLogprobsResult;
using stator::SpecMode;
using stator::TokenStreamEvent;

constexpr uint32_t kE2eGen      = 24;     // greedy tokens per prompt
constexpr double   kE2eNearTie  = 5e-2;   // TP = 1 top-2 log-prob gap below which a divergence is a tie flip
constexpr double   kE2eLpFloor  = 4e-2;   // absolute floor of the clean-row log-prob tolerance
constexpr double   kE2eCleanRel = 1.0 / 16.0;  // clean rows: logits rel-L2 drift budget (2 x L BF16 partial roundings)
constexpr double   kE2eFlipRel  = 0.5;    // rows after a decision flip: sanity only (a wrong shard is O(1))
constexpr double   kE2eFlipLp   = 1.0;    // rows after a decision flip: actual-token log-prob sanity bound
constexpr auto     kE2eWait     = std::chrono::seconds(180);

bool find_tiny_bundle(std::string* out) {
    namespace fs = std::filesystem;
    std::error_code       ec;
    std::vector<fs::path> cands;
    if (const char* dir = std::getenv("STATOR_QWEN4_FIXTURE_DIR"); dir != nullptr && *dir != '\0') {
        cands.push_back(fs::path(dir) / "tiny.stator");
    }
    cands.push_back(fs::current_path(ec) / "qwen4_forward_fixture" / "tiny.stator");
    for (const fs::path& p : cands) {
        if (fs::exists(p, ec)) {
            *out = p.string();
            return true;
        }
    }
    return false;
}

// Unique in-process loopback rendezvous key per TP pair (the port is only a registry key in loopback mode).
std::atomic<uint32_t> g_e2e_pair{0};

EngineConfig e2e_cfg(const std::string& bundle, SpecMode spec, uint32_t tp_size, uint32_t tp_rank, uint16_t port,
                     uint32_t max_seqs = 2u) {
    EngineConfig c;
    c.model_path          = bundle;
    c.family              = stator::ModelFamily::Qwen4;
    c.max_model_len       = 1024;
    c.max_num_seqs        = max_seqs;
    c.prefill_chunk       = 64;
    c.ram_cache_max_bytes = 256ULL << 20;
    c.enable_prefix_cache = false;
    c.spec.mode           = spec;
    c.spec.max_draft_k    = 4;
    c.tp_size             = tp_size;
    c.tp_rank             = tp_rank;
    c.tp_loopback         = tp_size > 1u;
    c.tp_master_addr      = "127.0.0.1";
    c.tp_master_port      = port;
    return c;
}

Status e2e_create(const EngineConfig& c, std::unique_ptr<Qwen4Engine>* out) {
    stator::BundleInfo info;
    Status             st = stator::peek_bundle_info(c.model_path, &info);
    if (!st.ok()) return st;
    return Qwen4Engine::create(c, info, out);
}

// Both ranks are created concurrently (each create() rendezvouses with its peer and exchanges a config fingerprint).
struct TpPair {
    std::unique_ptr<Qwen4Engine> r0, r1;
    Status                       s0, s1;
    bool ok() const { return s0.ok() && s1.ok() && r0 && r1; }
};
TpPair e2e_create_pair(const std::string& bundle, SpecMode spec, uint32_t max_seqs = 2u) {
    const uint16_t port = static_cast<uint16_t>(47000u + (g_e2e_pair.fetch_add(1u) % 1000u));
    TpPair         p;
    run_pair([&] { p.s0 = e2e_create(e2e_cfg(bundle, spec, 2u, 0u, port, max_seqs), &p.r0); },
             [&] { p.s1 = e2e_create(e2e_cfg(bundle, spec, 2u, 1u, port, max_seqs), &p.r1); });
    return p;
}

struct E2eGen {
    std::vector<int32_t> toks;
    FinishReason         fr       = FinishReason::None;
    uint64_t             proposed = 0;
    std::string          err;
    bool                 done = false;
};

// One greedy (T = 0, ignore_eos) request through the scheduler (submit -> worker -> callbacks), waited for.
E2eGen e2e_generate(Qwen4Engine& e, const std::vector<int32_t>& prompt, uint32_t max_tokens, uint64_t id) {
    struct Shared {
        std::mutex              mu;
        std::condition_variable cv;
        E2eGen                  g;
    };
    auto              sh = std::make_shared<Shared>();
    GenerationRequest r;
    r.request_id               = id;
    r.prompt_tokens            = prompt;
    r.sampling.temperature     = 0.0f;
    r.sampling.max_tokens      = max_tokens;
    r.sampling.ignore_eos      = true;
    const Status st = e.submit(std::move(r), [sh](const TokenStreamEvent& ev) {
        std::lock_guard<std::mutex> lk(sh->mu);
        sh->g.toks.insert(sh->g.toks.end(), ev.token_ids.begin(), ev.token_ids.end());
        if (ev.finish_reason != FinishReason::None) {
            sh->g.fr       = ev.finish_reason;
            sh->g.proposed = ev.metrics.spec_proposed;
            sh->g.err      = ev.error_message;
            sh->g.done     = true;
            sh->cv.notify_all();
        }
    });
    if (!st.ok()) {
        E2eGen g;
        g.err  = "submit: " + st.message;
        g.done = true;
        return g;
    }
    std::unique_lock<std::mutex> lk(sh->mu);
    if (!sh->cv.wait_for(lk, kE2eWait, [&] { return sh->g.done; })) {
        E2eGen g;
        g.err = "timed out waiting for the request";
        return g;
    }
    return sh->g;
}

bool gen_ok(const E2eGen& g, uint32_t n) { return g.done && g.err.empty() && g.fr == FinishReason::Length && g.toks.size() == n; }

// First index where a and b differ (min size when one is a prefix of the other; SIZE_MAX when equal).
size_t first_diff(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        if (a[i] != b[i]) return i;
    }
    return a.size() == b.size() ? SIZE_MAX : n;
}

// log-prob entry of `id` in a prompt_logprobs row (NaN when absent).
double lp_of(const std::vector<stator::LogprobEntry>& row, int32_t id) {
    for (const auto& e : row) {
        if (e.token_id == id) return double(e.logprob);
    }
    return std::nan("");
}
// top-1 minus top-2 log-prob of a row with top_k >= 2 entries (rank-ordered), +inf when unknown.
double top2_gap(const std::vector<stator::LogprobEntry>& row) {
    if (row.size() < 2u || row[0].rank != 1 || row[1].rank != 2) return INFINITY;
    return double(row[0].logprob) - double(row[1].logprob);
}
// Clean-row log-prob budget: 4 BF16 ULPs at |v| (>= 1) + the absolute floor.
double lp_tol_clean(double v) {
    const double a = std::max(1.0, std::fabs(v));
    return 4.0 * std::ldexp(1.0, int(std::floor(std::log2(a))) - 7) + kE2eLpFloor;
}
// ||a - b||_2 / ||b||_2 over n entries (+inf on non-finite input).
double rel_l2(const float* a, const float* b, uint32_t n) {
    double num = 0.0, den = 0.0;
    for (uint32_t v = 0; v < n; ++v) {
        const double d = double(a[v]) - double(b[v]);
        num += d * d;
        den += double(b[v]) * double(b[v]);
    }
    const double r = std::sqrt(num) / std::max(std::sqrt(den), 1e-30);
    return std::isfinite(r) ? r : INFINITY;
}
uint32_t argmax_lowest(const float* l, uint32_t n) {  // lowest id on ties (the engine's greedy order)
    uint32_t best = 0;
    for (uint32_t v = 1; v < n; ++v) {
        if (l[v] > l[best]) best = v;
    }
    return best;
}
double top2_gap_logits(const float* l, uint32_t n) {
    const uint32_t b      = argmax_lowest(l, n);
    double         second = -INFINITY;
    for (uint32_t v = 0; v < n; ++v) {
        if (v != b) second = std::max(second, double(l[v]));
    }
    return double(l[b]) - second;
}

// all-row logits + the discrete decisions of every prompt row (QSA selections per full layer, MoE route ids per layer).
DebugForwardOptions e2e_logits_opts() {
    DebugForwardOptions o{};
    o.all_logits        = true;
    o.collect_decisions = true;
    return o;
}

// First prompt row whose discrete decisions differ between two runs of the same prompt (any layer's MoE route ids or
// any full layer's QSA selection count / groups). Rows are causal, so every row before it saw identical decisions in
// every layer. row == P: no flip. A malformed / mismatched decision table counts as a flip at row 0.
struct DecisionFlip {
    size_t      row   = 0;
    const char* kind  = "none";
    uint32_t    layer = 0;
};
template <class T>
void first_row_diff(const std::vector<std::vector<T>>& a, const std::vector<std::vector<T>>& b, size_t P,
                    const char* kind, DecisionFlip* f) {
    if (a.size() != b.size()) {
        *f = DecisionFlip{0, "decision table shape", 0};
        return;
    }
    for (size_t l = 0; l < a.size(); ++l) {
        if (a[l].size() != b[l].size() || P == 0 || (a[l].size() % P) != 0u) {
            *f = DecisionFlip{0, "decision table shape", static_cast<uint32_t>(l)};
            return;
        }
        const size_t w = a[l].size() / P;
        for (size_t r = 0; r < P && r < f->row; ++r) {
            if (!std::equal(a[l].begin() + r * w, a[l].begin() + (r + 1u) * w, b[l].begin() + r * w)) {
                *f = DecisionFlip{r, kind, static_cast<uint32_t>(l)};
                break;
            }
        }
    }
}
DecisionFlip first_decision_flip(const DebugForwardResult& ref, const DebugForwardResult& got, size_t P) {
    DecisionFlip f;
    f.row = P;
    first_row_diff(ref.router_ids, got.router_ids, P, "MoE route", &f);
    first_row_diff(ref.qsa_count, got.qsa_count, P, "QSA count", &f);
    first_row_diff(ref.qsa_sel, got.qsa_sel, P, "QSA groups", &f);
    return f;
}

// Token stream `got` vs the TP = 1 reference `ref`: equal, or diverging first at a TP = 1 near tie (`gaps[i]` = TP = 1
// top-2 gap of generated position i). Returns false on a real mismatch; *tie_at = divergence index (SIZE_MAX if none).
bool tokens_match_ref(const std::vector<int32_t>& got, const std::vector<int32_t>& ref, const std::vector<double>& gaps,
                      size_t* tie_at) {
    *tie_at        = SIZE_MAX;
    const size_t d = first_diff(got, ref);
    if (d == SIZE_MAX) return true;
    if (got.size() != ref.size() || d >= gaps.size() || !(gaps[d] < kE2eNearTie)) return false;
    *tie_at = d;
    return true;
}

// Stops rank 0 (=> Shutdown) and measures how fast rank 1 leaves; then stops rank 1 and destroys both.
void e2e_shutdown(TpPair& p, const char* tag) {
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();
    p.r0->stop();
    const double stop0_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    bool         left     = false;
    const auto   t1       = Clock::now();
    while (Clock::now() - t1 < std::chrono::seconds(10)) {
        if (!p.r1->is_ready()) {
            left = true;
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    const double left_ms = std::chrono::duration<double, std::milli>(Clock::now() - t1).count();
    const auto   t2      = Clock::now();
    p.r1->stop();
    const double stop1_ms = std::chrono::duration<double, std::milli>(Clock::now() - t2).count();
    check(left && !p.r0->is_ready() && stop1_ms < 2000.0,
          "%s shutdown: rank 0 stop() %.1f ms => rank 1 is_ready() false after %.1f ms, rank 1 stop() joined in %.1f ms",
          tag, stop0_ms, left_ms, stop1_ms);
    // Sequential teardown (the engines release process-wide GEMM resources in their destructors).
    p.r1.reset();
    p.r0.reset();
}

// =================================================================================================================
// P6b (GPU) lm_head vocab-shard GEMM: cuBLASLt (prefill_bf16_gemm) vs the exact qw4 BF16 GEMV on the per-rank shard
// shapes [rows, V0] / [rows, V1] next to the full [rows, V] (tiny: 384 / 256 / 640; plus 35B-like D). Dyadic BF16 inputs
// make every product and partial sum exact in FP32, so a handled cuBLASLt call must be BITWISE equal to the GEMV:
// tensor-core vs GEMV contributes nothing but FP32 accumulation-order rounding on real data. A cuBLASLt ERROR (not a
// decline) on a shard shape would be a deterministic, immediate failure of a >= 8-row TP logit block -- this property
// tells that case apart from a stalled collective (the engine's TP lm_head no longer uses cuBLASLt either way).
// =================================================================================================================
void prop_lm_head_shard_gemm() {
    section("P6b lm_head shard GEMM: cuBLASLt vs exact BF16 GEMV on [rows, V_local] (handled => bitwise, never an error)");
    struct Shape {
        uint32_t n, k;
    };
    const Shape shapes[] = {{384u, 128u}, {256u, 128u}, {640u, 128u}, {1152u, 2048u}, {896u, 2048u}};
    uint32_t handled_n = 0, declined_n = 0, errors = 0, mismatches = 0;
    Rng      r = rng_for(66, 0);
    for (const Shape& sh : shapes) {
        for (uint32_t rows : {1u, 9u, 40u, 64u}) {
            Keep                  keep;
            std::vector<uint16_t> x(size_t(rows) * sh.k), w(size_t(sh.n) * sh.k);
            for (uint16_t& v : x) v = dyadic_bf16(r);
            for (uint16_t& v : w) v = dyadic_bf16(r);
            const uint64_t ybytes = uint64_t(rows) * sh.n * 4u;
            Bf16GemvArgs   g{};
            g.x = dup(x, keep); g.w = dup(w, keep); g.y = dalloc(ybytes, keep);
            g.rows = rows; g.n = sh.n; g.k = sh.k; g.out_f32 = true;
            must(g_gpu->k.bf16_gemv(*g_gpu->s0, g), "exact bf16_gemv");
            const std::vector<uint8_t> exact = dget(g.y, ybytes);
            g.y = dalloc(ybytes, keep);
            Status     pe;
            const bool handled = prefill::prefill_bf16_gemm(*g_gpu->s0, g, &pe);
            if (!pe.ok()) {
                ++errors;
                std::printf("    [%u x %u x %u]: cuBLASLt ERROR: %s\n", rows, sh.n, sh.k, pe.message.c_str());
                continue;
            }
            if (!handled) {
                ++declined_n;
                continue;
            }
            ++handled_n;
            const std::vector<float> ye = from_bytes<float>(exact), yl = from_bytes<float>(dget(g.y, ybytes));
            if (ye != yl) {  // float ==: exact values (+-0 compare equal), no NaN on dyadic data
                ++mismatches;
                std::printf("    [%u x %u x %u]: cuBLASLt != exact GEMV on exact dyadic data\n", rows, sh.n, sh.k);
            }
        }
    }
    check(errors == 0u, "P6b cuBLASLt never errors on lm_head shard shapes (%u handled, %u declined, %u errors)",
          handled_n, declined_n, errors);
    check(mismatches == 0u, "P6b every handled cuBLASLt shard GEMM is bitwise == the exact GEMV on dyadic data (%u)",
          handled_n);
}

void prop_engine_e2e() {
    section("P7 engine E2E: Qwen4Engine TP = 2 (2-thread RoCE loopback) == TP = 1 on the tiny bundle");
    std::string bundle;
    if (!find_tiny_bundle(&bundle)) {
        std::printf("  SKIP: no Qwen4 bundle ($STATOR_QWEN4_FIXTURE_DIR/tiny.stator or ./qwen4_forward_fixture/tiny.stator)\n");
        return;
    }
    // ---- TP = 1 references (spec off): greedy tokens, top-2 gaps along them, prompt log-probs -------------------------
    std::vector<std::vector<int32_t>>              prompts;
    std::vector<std::vector<int32_t>>              ref;
    std::vector<std::vector<double>>               ref_gap;   // [prompt][generated position]
    // Teacher-forced references over lp_prompts = prompts + one 200-token prompt (4 prefill passes of <= 64 rows,
    // 4 logit blocks, far more ids than TpStepCommand::tokens[] could ever hold: they travel as a payload).
    std::vector<std::vector<int32_t>>              lp_prompts;
    std::vector<PromptLogprobsResult>              ref_lp;     // top-5 (+ actual) per row
    std::vector<DebugForwardResult>                ref_dbg;    // all_logits [P, V] + QSA / MoE route decisions
    uint32_t                                       vocab  = 0;
    uint64_t                                       req_id = 1;
    {
        std::unique_ptr<Qwen4Engine> e1;
        Status st = e2e_create(e2e_cfg(bundle, SpecMode::Off, 1u, 0u, 0u), &e1);
        if (st.ok()) st = e1->start();
        if (!check(st.ok() && e1 != nullptr, "TP = 1 reference engine (spec off) create + start: %s", st.message.c_str())) return;
        vocab              = e1->config().vocab;
        const int32_t  eos = e1->config().eos_id;
        Rng            r   = rng_for(7, 0);
        for (uint32_t len : {9u, 40u, 77u, 200u}) {  // 77 = one full 64-row prefill chunk + a 13-row tail
            std::vector<int32_t> p(len);
            for (int32_t& t : p) {
                do {
                    t = static_cast<int32_t>(1u + r.below(vocab - 2u));
                } while (t == eos);
            }
            if (len != 200u) prompts.push_back(p);
            lp_prompts.push_back(std::move(p));
        }
        bool ok = true;
        for (const auto& p : prompts) {
            const E2eGen g = e2e_generate(*e1, p, kE2eGen, req_id++);
            ok             = ok && gen_ok(g, kE2eGen);
            ref.push_back(g.toks);
            // Top-2 gap at every generated position from one teacher-forced pass over prompt + reference tokens.
            std::vector<int32_t> seq = p;
            seq.insert(seq.end(), g.toks.begin(), g.toks.end());
            PromptLogprobsResult lr;
            const Status         ls = e1->eval_prompt_logprobs(seq, 2u, &lr);
            std::vector<double>  gaps(kE2eGen, INFINITY);
            for (uint32_t i = 0; ls.ok() && i < kE2eGen && p.size() + i < lr.rows.size(); ++i) {
                gaps[i] = top2_gap(lr.rows[p.size() + i]);
            }
            ok = ok && ls.ok();
            ref_gap.push_back(std::move(gaps));
        }
        for (const auto& p : lp_prompts) {
            PromptLogprobsResult pl;
            const Status         ls = e1->eval_prompt_logprobs(p, 5u, &pl);
            DebugForwardResult   dr;
            const Status         ds = e1->debug_forward(p, e2e_logits_opts(), &dr);
            if (!ls.ok() || !ds.ok()) {
                std::printf("    TP = 1 P = %zu: prompt_logprobs: %s | debug_forward: %s\n", p.size(), ls.message.c_str(),
                            ds.message.c_str());
            }
            ok = ok && ls.ok() && ds.ok() && pl.rows.size() == p.size() && dr.logits.size() == p.size() * size_t(vocab);
            ref_lp.push_back(std::move(pl));
            ref_dbg.push_back(std::move(dr));
        }
        check(ok, "TP = 1 references: %zu prompts x %u greedy tokens (Length), top-2 gaps; prompt_logprobs + all-row "
                  "logits of P = 9 / 40 / 77 / 200", prompts.size(), kE2eGen);
        e1->stop();
        if (!ok) return;
    }

    // ---- TP = 2, spec off --------------------------------------------------------------------------------------------
    std::vector<std::vector<int32_t>> tp2_off;
    {
        TpPair p = e2e_create_pair(bundle, SpecMode::Off);
        if (!check(p.ok(), "TP = 2 spec off: concurrent rank 0 / rank 1 create (loopback): %s | %s", p.s0.message.c_str(),
                   p.s1.message.c_str())) {
            return;
        }
        // d. lifecycle: rank 1 start() returns immediately and only follows.
        const auto   ts  = std::chrono::steady_clock::now();
        const Status st1 = p.r1->start();
        const double sms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts).count();
        const Status st0 = p.r0->start();
        check(st1.ok() && st0.ok() && sms < 1000.0 && p.r1->is_ready() && p.r0->is_ready(),
              "rank 1 start() returns in %.1f ms and is ready; rank 0 starts (%s | %s)", sms, st1.message.c_str(),
              st0.message.c_str());
        {
            GenerationRequest rq;
            rq.prompt_tokens = prompts[0];
            PromptLogprobsResult lr;
            const Status sub = p.r1->submit(rq, [](const TokenStreamEvent&) {});
            const Status ev  = p.r1->eval_prompt_logprobs(prompts[0], 1u, &lr);
            const stator::ServerInfo si0 = p.r0->server_info(), si1 = p.r1->server_info();
            check(!sub.ok() && ev.code == ErrorCode::Unsupported && si0.tp_size == 2u && si1.tp_size == 2u &&
                      p.r0->config().vocab == p.r1->config().vocab,
                  "rank 1 refuses submit / prompt_logprobs; server_info tp_size == 2 on both ranks (graphs %s)",
                  si0.cuda_graphs_on ? "on" : "off");
        }
        bool ok = true, match = true;
        for (size_t i = 0; i < prompts.size(); ++i) {
            const E2eGen g = e2e_generate(*p.r0, prompts[i], kE2eGen, req_id++);
            ok             = ok && gen_ok(g, kE2eGen);
            if (!gen_ok(g, kE2eGen)) std::printf("    prompt %zu: %s\n", i, g.err.c_str());
            tp2_off.push_back(g.toks);
            size_t tie = SIZE_MAX;
            const bool m = gen_ok(g, kE2eGen) && tokens_match_ref(g.toks, ref[i], ref_gap[i], &tie);
            match        = match && m;
            if (!m) std::printf("    prompt %zu (P = %zu): first token diff at %zu\n", i, prompts[i].size(), first_diff(g.toks, ref[i]));
            if (tie != SIZE_MAX) {
                std::printf("    prompt %zu: TP = 2 leaves TP = 1 at a near tie (position %zu, gap %.4f)\n", i, tie,
                            ref_gap[i][tie]);
            }
        }
        check(ok, "a. TP = 2 spec off: %zu prompts (P = 9 / 40 / 77) x %u greedy tokens finished (Length)",
              prompts.size(), kE2eGen);
        check(match, "a. TP = 2 spec off T = 0 tokens == TP = 1 token for token (near-tie flips only)");

        // c. prompt_logprobs + raw all-row logits (vocab-parallel logits all-gathered on both ranks) on P = 9 / 40 / 77 /
        //    200: single- and multi-pass prefill, 1..4 logit blocks, id arrays longer than kTpMaxCmdTokens. Every call
        //    must succeed and every row must be compared (a failed call is reported with its status, never skipped).
        //    Drift model: TP = 2 rounds each rank's partial sum to BF16 before the AllReduce (2 x L extra roundings) --
        //    a continuous perturbation of the hidden stream that the network carries forward. Where it tips a DISCRETE
        //    decision (MoE top-k route, QSA top-k groups) the affected row -- and through attention / the GDN recurrence
        //    every later row of that prompt -- legitimately leaves the continuous regime. So: rows before the first
        //    decision flip (recorded on both TP sizes) get a tight budget; later rows only a garbage-shard sanity bound.
        const uint64_t live0_r0 = qw4_v23_engine_live_bytes_for_test(*p.r0);  // after the warm-up generations above
        const uint64_t live0_r1 = qw4_v23_engine_live_bytes_for_test(*p.r1);
        bool   calls_ok = true, clean_ok = true, flip_ok = true, top_ok = true, det = true;
        double clean_rel_max = 0.0, clean_lp_max = 0.0, flip_rel_max = 0.0, flip_lp_max = 0.0;
        size_t n_lp = 0, n_lp_expect = 0, n_rows = 0, n_rows_expect = 0, n_clean = 0, n_flip_prompts = 0;
        for (size_t i = 0; i < lp_prompts.size(); ++i) {
            const std::vector<int32_t>& ids = lp_prompts[i];
            const size_t                P   = ids.size();
            n_lp_expect += P - 1u;
            n_rows_expect += P;
            PromptLogprobsResult a, b;
            const Status sa = p.r0->eval_prompt_logprobs(ids, 5u, &a);
            const Status sb = p.r0->eval_prompt_logprobs(ids, 5u, &b);
            DebugForwardResult dr;
            const Status       ds = p.r0->debug_forward(ids, e2e_logits_opts(), &dr);
            if (!sa.ok() || !sb.ok() || a.rows.size() != P || b.rows.size() != P || !ds.ok() ||
                dr.logits.size() != P * size_t(vocab)) {
                std::printf("    P = %zu: TP = 2 prompt_logprobs [%s] / [%s] (rows %zu / %zu), debug_forward [%s] (%zu logits)\n",
                            P, sa.message.c_str(), sb.message.c_str(), a.rows.size(), b.rows.size(), ds.message.c_str(),
                            dr.logits.size());
                calls_ok = false;
                continue;
            }
            const DecisionFlip fl = first_decision_flip(ref_dbg[i], dr, P);
            if (fl.row < P) {
                ++n_flip_prompts;
                std::printf("    P = %zu: first discrete-decision flip at row %zu (%s, layer %u): rows >= %zu leave the "
                            "continuous drift regime\n", P, fl.row, fl.kind, fl.layer, fl.row);
            }
            for (size_t t = 0; t < P; ++t) {
                const float* lt    = dr.logits.data() + t * vocab;
                const float* lr    = ref_dbg[i].logits.data() + t * vocab;
                const double rel   = rel_l2(lt, lr, vocab);
                const bool   clean = t < fl.row;
                if (clean) {
                    ++n_clean;
                    clean_rel_max = std::max(clean_rel_max, rel);
                    if (!(rel <= kE2eCleanRel)) {
                        if (clean_ok) std::printf("    P = %zu row %zu (clean): logits rel-L2 %.5f\n", P, t, rel);
                        clean_ok = false;
                    }
                    const uint32_t at = argmax_lowest(lt, vocab), ar = argmax_lowest(lr, vocab);
                    if (at != ar && !(top2_gap_logits(lr, vocab) < kE2eNearTie)) {
                        if (top_ok) std::printf("    P = %zu row %zu (clean): argmax %u vs TP = 1 %u\n", P, t, at, ar);
                        top_ok = false;
                    }
                } else {
                    flip_rel_max = std::max(flip_rel_max, rel);
                    if (!(rel <= kE2eFlipRel)) {
                        if (flip_ok) std::printf("    P = %zu row %zu (after a flip): logits rel-L2 %.5f\n", P, t, rel);
                        flip_ok = false;
                    }
                }
                ++n_rows;
                if (t == 0u) continue;
                // prompt_logprobs row t scores token t with the logits of row t - 1.
                for (size_t q = 0; q < a.rows[t].size() || q < b.rows[t].size(); ++q) {
                    det = det && q < a.rows[t].size() && q < b.rows[t].size() &&
                          a.rows[t][q].token_id == b.rows[t][q].token_id &&
                          std::memcmp(&a.rows[t][q].logprob, &b.rows[t][q].logprob, sizeof(float)) == 0;
                }
                const double lpr = lp_of(ref_lp[i].rows[t], ids[t]);
                const double lpt = lp_of(a.rows[t], ids[t]);
                const double d   = std::fabs(lpt - lpr);
                ++n_lp;
                if (t - 1u < fl.row) {
                    clean_lp_max = std::isfinite(d) ? std::max(clean_lp_max, d) : INFINITY;
                    if (!(d <= lp_tol_clean(lpr))) {
                        if (clean_ok) std::printf("    P = %zu row %zu (clean): logprob TP=2 %.6f vs TP=1 %.6f\n", P, t, lpt, lpr);
                        clean_ok = false;
                    }
                } else {
                    flip_lp_max = std::isfinite(d) ? std::max(flip_lp_max, d) : INFINITY;
                    if (!(d <= kE2eFlipLp)) flip_ok = false;
                }
            }
        }
        check(calls_ok && n_lp == n_lp_expect && n_rows == n_rows_expect,
              "c. TP = 2 prompt_logprobs (x2) + debug_forward(all_logits, decisions) succeed on P = 9 / 40 / 77 / 200 "
              "(multi-pass; ids > kTpMaxCmdTokens = %u ride the payload): %zu / %zu log-prob rows, %zu / %zu logit rows",
              kTpMaxCmdTokens, n_lp, n_lp_expect, n_rows, n_rows_expect);
        check(clean_ok && top_ok && n_clean > 0u,
              "c. rows before any route / QSA decision flip (%zu rows): logits rel-L2 <= %.4f (max %.5f), actual-token "
              "log-probs within 4 BF16 ULP + %.0e (max %.5f), argmax == TP = 1 outside near ties",
              n_clean, kE2eCleanRel, clean_rel_max, kE2eLpFloor, clean_lp_max);
        check(flip_ok, "c. rows after a decision flip (%zu prompts flip): sanity rel-L2 <= %.2f (max %.4f), log-prob "
                       "|d| <= %.2f (max %.4f)",
              n_flip_prompts, kE2eFlipRel, flip_rel_max, kE2eFlipLp, flip_lp_max);
        check(det && n_lp == n_lp_expect, "c. prompt_logprobs on TP = 2 is bitwise deterministic (two evaluations)");

        // e. exact TP = 2 cross-path invariants (rounding drift cannot break these; a sharding / merge / lockstep bug
        //    would). e1: serving greedy tokens (vocab-parallel argmax head, captured decode graphs) == debug_forward's
        //    greedy tokens (rank-ordered all-gathered [1, V] logits + the shared greedy sampler), token for token.
        //    e2 (G0 under TP = 2): an R = 4 verify pass is bitwise equal to 4 sequential R = 1 decode steps.
        bool e1 = true, e2 = true;
        for (size_t i = 0; i < prompts.size(); ++i) {
            DebugForwardOptions o{};
            o.greedy_tokens = kE2eGen - 1u;
            o.verify_rows   = 4u;
            DebugForwardResult dr;
            const Status       ds = p.r0->debug_forward(prompts[i], o, &dr);
            const bool same = ds.ok() && i < tp2_off.size() && dr.gen_tokens.size() >= kE2eGen &&
                              std::equal(tp2_off[i].begin(), tp2_off[i].end(), dr.gen_tokens.begin());
            const bool g0 = ds.ok() && dr.verify_logits.size() == 4u * size_t(vocab) &&
                            dr.verify_logits.size() == dr.decode_logits.size() &&
                            std::memcmp(dr.verify_logits.data(), dr.decode_logits.data(),
                                        dr.verify_logits.size() * sizeof(float)) == 0;
            if (!same || !g0) {
                std::printf("    P = %zu: debug_forward [%s], greedy %s, G0 %s\n", prompts[i].size(), ds.message.c_str(),
                            same ? "ok" : "MISMATCH", g0 ? "ok" : "MISMATCH");
            }
            e1 = e1 && same;
            e2 = e2 && g0;
        }
        check(e1, "e1. TP = 2 serving tokens (vocab-parallel top-1) == debug_forward greedy tokens (all-gathered logits)");
        check(e2, "e2. G0 rows-exact under TP = 2: R = 4 verify logits == 4 x R = 1 decode logits, bitwise");
        const uint64_t live1_r0 = qw4_v23_engine_live_bytes_for_test(*p.r0);
        const uint64_t live1_r1 = qw4_v23_engine_live_bytes_for_test(*p.r1);
        check(live0_r0 > 0u && live1_r0 == live0_r0 && live1_r1 == live0_r1,
              "d. spec off: CudaDevice live bytes unchanged across 15 prompt_logprobs / debug_forward requests "
              "(rank 0 %.2f -> %.2f MiB, rank 1 %.2f -> %.2f MiB)",
              double(live0_r0) / 1048576.0, double(live1_r0) / 1048576.0, double(live0_r1) / 1048576.0,
              double(live1_r1) / 1048576.0);
        e2e_shutdown(p, "d. spec off");
    }

    // ---- TP = 2, spec mtp ------------------------------------------------------------------------------------------
    {
        TpPair p = e2e_create_pair(bundle, SpecMode::Mtp);
        if (!p.ok()) {
            check(false, "TP = 2 spec mtp: concurrent create: %s | %s", p.s0.message.c_str(), p.s1.message.c_str());
            return;
        }
        const Status st1 = p.r1->start();
        const Status st0 = p.r0->start();
        if (!check(st1.ok() && st0.ok(), "TP = 2 spec mtp: both ranks started")) return;
        bool     ok = true, g1 = true, match = true;
        uint64_t proposed = 0, live0_r0 = 0, live0_r1 = 0;
        // Two rounds over the prompts: round 0 warms every lazily created path (graphs, plans), round 1 must not grow
        // the engines' CudaDevice allocations by a single byte (exact accounting; the OS-wide free memory of a
        // unified-memory GB10 moves with the page cache and other processes and is no leak signal).
        for (uint32_t round = 0; round < 2u; ++round) {
            if (round == 1u) {
                live0_r0 = qw4_v23_engine_live_bytes_for_test(*p.r0);
                live0_r1 = qw4_v23_engine_live_bytes_for_test(*p.r1);
            }
            for (size_t i = 0; i < prompts.size(); ++i) {
                const E2eGen g = e2e_generate(*p.r0, prompts[i], kE2eGen, req_id++);
                ok             = ok && gen_ok(g, kE2eGen);
                if (!gen_ok(g, kE2eGen)) std::printf("    round %u prompt %zu: %s\n", round, i, g.err.c_str());
                proposed += g.proposed;
                g1 = g1 && i < tp2_off.size() && g.toks == tp2_off[i];
                size_t tie = SIZE_MAX;
                match      = match && gen_ok(g, kE2eGen) && tokens_match_ref(g.toks, ref[i], ref_gap[i], &tie);
            }
        }
        check(ok && proposed > 0u, "b. TP = 2 spec mtp: 2 x %zu prompts finished, %" PRIu64 " MTP drafts proposed",
              prompts.size(), proposed);
        check(g1, "b. TP = 2 spec mtp T = 0 tokens == TP = 2 spec off EXACTLY (G1 under TP = 2), both rounds");
        check(match, "b. TP = 2 spec mtp T = 0 tokens == TP = 1 (near-tie flips only)");
        const uint64_t live1_r0 = qw4_v23_engine_live_bytes_for_test(*p.r0);
        const uint64_t live1_r1 = qw4_v23_engine_live_bytes_for_test(*p.r1);
        check(live0_r0 > 0u && live1_r0 == live0_r0 && live1_r1 == live0_r1,
              "d. spec mtp: CudaDevice live bytes unchanged across %zu warm generations (rank 0 %.2f -> %.2f MiB, "
              "rank 1 %.2f -> %.2f MiB)",
              prompts.size(), double(live0_r0) / 1048576.0, double(live1_r0) / 1048576.0, double(live0_r1) / 1048576.0,
              double(live1_r1) / 1048576.0);
        e2e_shutdown(p, "d. spec mtp");
    }
    // Informational only (GB10: unified memory shared with the OS, page cache and other processes).
    size_t free_now = 0, total = 0;
    if (cudaMemGetInfo(&free_now, &total) == cudaSuccess) {
        std::printf("    info: cudaMemGetInfo free %.1f MiB of %.1f MiB after both TP pairs (not a leak gate on GB10)\n",
                    double(free_now) / 1048576.0, double(total) / 1048576.0);
    }
}

// =================================================================================================================
// P10 (GPU, tiny bundle) v24 TP = 2 engine wiring: fused all_reduce_bf16_hc_write, sharded HeadScreen greedy heads
// (prefill Head::Last, R = 1 decode, MTP verify, BatchDecode) and the sharded NVFP4 / FP8-screen MTP draft heads, with
// the live rollbacks STATOR_NO_V24_ROCE_FAST / STATOR_NO_V24_TP2_HEADSCREEN flipped on the SAME engines between requests.
// Exact invariants (rounding drift cannot excuse a mismatch here): every v24 path is BITWISE the v23 path it replaces
// (fused == all_reduce + hc_write; sharded screen + mode-A merge == exact vocab-parallel argmax; NVFP4 draft top-2 merge
// == the TP = 1 draft head on the same h, and drafts never change T = 0 targets), so all TP = 2 token streams --
// c = 1, c = 3 / c = 4 batched, spec off / spec mtp, every rollback state, startup-disabled HeadScreen -- equal ONE
// reference exactly; TP = 2 vs TP = 1 keeps the P7 near-tie tolerance (BF16 partial-sum rounding before the AllReduce).
// Path coverage is proven with the engine's record-time counters (qw4_v24_tp2_counts_for_test): a captured graph
// replays without host code, so a counter for the NEW configuration moving right after a live flip proves the step was
// re-recorded under a new graph key (a warm repeat of an unchanged configuration first shows zero re-recordings).
// The shortlist is forced to N = 64 (V = 640: 64 + 512 < V) so the draft scan is split into explicit per-shard head /
// tail ranges (rank 0: head 64 + its tail part, rank 1: tail only).
// =================================================================================================================
constexpr uint32_t kT24HcFused     = 0;  // == V24TpCounter order in qwen4_graph.cpp
constexpr uint32_t kT24HcUnfused   = 1;
constexpr uint32_t kT24HeadScreen  = 2;
constexpr uint32_t kT24HeadExact   = 3;
constexpr uint32_t kT24BatchScreen = 4;
constexpr uint32_t kT24BatchExact  = 5;
constexpr uint32_t kT24DraftNvfp4  = 6;
constexpr uint32_t kT24DraftScreen = 7;
constexpr uint32_t kT24DraftExact  = 8;
constexpr uint32_t kT24Rec         = 9;  // 4 graph-record slots: (sharded head ? 1 : 0) | (ROCE_FAST ? 2 : 0)
constexpr uint32_t kT24Count       = kT24Rec + 4u;

struct V24Counts {
    uint64_t c[kT24Count] = {};
    uint64_t operator[](uint32_t i) const { return c[i]; }
    uint64_t rec(bool screen, bool fast) const { return c[kT24Rec + (screen ? 1u : 0u) + (fast ? 2u : 0u)]; }
    uint64_t rec_total() const { return c[kT24Rec] + c[kT24Rec + 1u] + c[kT24Rec + 2u] + c[kT24Rec + 3u]; }
};
// Returns the counters accumulated since the previous call and zeroes them.
V24Counts v24_take() {
    V24Counts r;
    (void)qw4_v24_tp2_counts_for_test(r.c, kT24Count, /*reset=*/true);
    return r;
}

// RAII process-env override of one variable (nullptr == unset), restored on destruction. set() only BETWEEN requests:
// both ranks' threads getenv() while they step; the settle lets the follower leave the host tail of the last step.
class V24Env {
public:
    V24Env(const char* name, const char* value) : name_(name) {
        if (const char* old = std::getenv(name); old != nullptr) {
            had_ = true;
            old_ = old;
        }
        set(value);
    }
    ~V24Env() { set(had_ ? old_.c_str() : nullptr); }
    V24Env(const V24Env&)            = delete;
    V24Env& operator=(const V24Env&) = delete;
    void set(const char* v) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        if (v != nullptr) {
            ::setenv(name_.c_str(), v, 1);
        } else {
            ::unsetenv(name_.c_str());
        }
    }

private:
    std::string name_;
    bool        had_ = false;
    std::string old_;
};

// Submits every prompt back to back (greedy, ignore_eos, max_tokens[i]) -- the worker sees them concurrently and routes
// their decode rows through the batched R = 1 decode -- then waits for all of them.
std::vector<E2eGen> e2e_generate_many(Qwen4Engine& e, const std::vector<std::vector<int32_t>>& prompts,
                                      const std::vector<uint32_t>& max_tokens, uint64_t* req_id) {
    struct Shared {
        std::mutex              mu;
        std::condition_variable cv;
        std::vector<E2eGen>     g;
        size_t                  done = 0;
    };
    auto sh = std::make_shared<Shared>();
    sh->g.resize(prompts.size());
    for (size_t i = 0; i < prompts.size(); ++i) {
        GenerationRequest r;
        r.request_id           = (*req_id)++;
        r.prompt_tokens        = prompts[i];
        r.sampling.temperature = 0.0f;
        r.sampling.max_tokens  = max_tokens[i];
        r.sampling.ignore_eos  = true;
        const Status st = e.submit(std::move(r), [sh, i](const TokenStreamEvent& ev) {
            std::lock_guard<std::mutex> lk(sh->mu);
            E2eGen&                     g = sh->g[i];
            g.toks.insert(g.toks.end(), ev.token_ids.begin(), ev.token_ids.end());
            if (ev.finish_reason != FinishReason::None && !g.done) {
                g.fr       = ev.finish_reason;
                g.proposed = ev.metrics.spec_proposed;
                g.err      = ev.error_message;
                g.done     = true;
                ++sh->done;
                sh->cv.notify_all();
            }
        });
        if (!st.ok()) {
            std::lock_guard<std::mutex> lk(sh->mu);
            sh->g[i].err  = "submit: " + st.message;
            sh->g[i].done = true;
            ++sh->done;
        }
    }
    std::unique_lock<std::mutex> lk(sh->mu);
    if (!sh->cv.wait_for(lk, kE2eWait, [&] { return sh->done == sh->g.size(); })) {
        for (E2eGen& g : sh->g) {
            if (!g.done) g.err = "timed out waiting for the request";
        }
    }
    return sh->g;
}

// Sequential (c = 1) greedy generations of every prompt; *proposed (optional) accumulates the MTP drafts proposed.
bool v24_run_seq(Qwen4Engine& e, const std::vector<std::vector<int32_t>>& prompts, uint64_t* req_id,
                 std::vector<std::vector<int32_t>>* out, uint64_t* proposed = nullptr) {
    bool ok = true;
    out->clear();
    for (size_t i = 0; i < prompts.size(); ++i) {
        const E2eGen g = e2e_generate(e, prompts[i], kE2eGen, (*req_id)++);
        if (!gen_ok(g, kE2eGen)) {
            std::printf("    prompt %zu (P = %zu): %s\n", i, prompts[i].size(), g.err.c_str());
            ok = false;
        }
        if (proposed != nullptr) *proposed += g.proposed;
        out->push_back(g.toks);
    }
    return ok;
}

// c concurrent requests (prompts[0 .. c - 1], max_tokens 24 / 20 / 16 / 12: active_count drops inside the bucket as they
// finish) whose tokens must be BITWISE prefixes of the c = 1 reference `ref`.
bool v24_run_batch(Qwen4Engine& e, const std::vector<std::vector<int32_t>>& prompts, size_t c,
                   const std::vector<std::vector<int32_t>>& ref, uint64_t* req_id, const char* tag) {
    const std::vector<std::vector<int32_t>> ps(prompts.begin(), prompts.begin() + std::ptrdiff_t(c));
    std::vector<uint32_t>                   mt;
    for (size_t i = 0; i < c; ++i) mt.push_back(kE2eGen - 4u * static_cast<uint32_t>(i));
    const std::vector<E2eGen> gs = e2e_generate_many(e, ps, mt, req_id);
    bool                      ok = true;
    for (size_t i = 0; i < c; ++i) {
        const bool same = gen_ok(gs[i], mt[i]) && i < ref.size() && ref[i].size() >= gs[i].toks.size() &&
                          std::equal(gs[i].toks.begin(), gs[i].toks.end(), ref[i].begin());
        if (!same) {
            std::printf("    %s request %zu (max_tokens %u): [%s] first diff vs c = 1 at %zu\n", tag, i, mt[i],
                        gs[i].err.c_str(), i < ref.size() ? first_diff(gs[i].toks, ref[i]) : size_t(0));
            ok = false;
        }
    }
    return ok;
}

void prop_engine_v24() {
    section("P10 v24 engine: TP = 2 fused hc_write + sharded HeadScreen / NVFP4 draft head, live rollbacks, graph keys");
    std::string bundle;
    if (!find_tiny_bundle(&bundle)) {
        std::printf("  SKIP: no Qwen4 bundle ($STATOR_QWEN4_FIXTURE_DIR/tiny.stator or ./qwen4_forward_fixture/tiny.stator)\n");
        return;
    }
    {
        uint64_t       probe[kT24Count] = {};
        const uint32_t n                = qw4_v24_tp2_counts_for_test(probe, kT24Count, /*reset=*/true);
        if (!check(n == kT24Count, "P10 v24 counter hook exports %u counters (test layout %u)", n, kT24Count)) return;
    }
    // Every v24 rollback unset at engine creation (the sharded HeadScreen is a startup build) and between phases unless a
    // phase sets it; restored on exit (declared before the engines => outlive them).
    V24Env no_fast("STATOR_NO_V24_ROCE_FAST", nullptr);
    V24Env no_hs("STATOR_NO_V24_TP2_HEADSCREEN", nullptr);
    V24Env no_nvfp4_draft("STATOR_NO_V07_NVFP4_DRAFT_HEAD", nullptr);
    V24Env shortlist("STATOR_QWEN4_DRAFT_SHORTLIST_N", "64");

    // ---- TP = 1 reference (spec off): greedy tokens + top-2 gaps along them -----------------------------------------
    std::vector<std::vector<int32_t>> prompts, ref;
    std::vector<std::vector<double>>  ref_gap;
    uint64_t                          req_id = 50000;
    {
        std::unique_ptr<Qwen4Engine> e1;
        Status                       st = e2e_create(e2e_cfg(bundle, SpecMode::Off, 1u, 0u, 0u), &e1);
        if (st.ok()) st = e1->start();
        if (!check(st.ok() && e1 != nullptr, "P10 TP = 1 reference engine create + start: %s", st.message.c_str())) return;
        const uint32_t vocab = e1->config().vocab;
        const int32_t  eos   = e1->config().eos_id;
        Rng            r     = rng_for(10, 0);
        for (uint32_t len : {9u, 33u, 64u, 77u}) {  // 4 prompts (BatchDecode c = 4); 77 = 64-row chunk + 13-row tail
            std::vector<int32_t> p(len);
            for (int32_t& t : p) {
                do {
                    t = static_cast<int32_t>(1u + r.below(vocab - 2u));
                } while (t == eos);
            }
            prompts.push_back(std::move(p));
        }
        bool ok = v24_run_seq(*e1, prompts, &req_id, &ref);
        for (size_t i = 0; ok && i < prompts.size(); ++i) {
            std::vector<int32_t> seq = prompts[i];
            seq.insert(seq.end(), ref[i].begin(), ref[i].end());
            PromptLogprobsResult lr;
            const Status         ls = e1->eval_prompt_logprobs(seq, 2u, &lr);
            std::vector<double>  gaps(kE2eGen, INFINITY);
            for (uint32_t t = 0; ls.ok() && t < kE2eGen && prompts[i].size() + t < lr.rows.size(); ++t) {
                gaps[t] = top2_gap(lr.rows[prompts[i].size() + t]);
            }
            ok = ok && ls.ok();
            ref_gap.push_back(std::move(gaps));
        }
        e1->stop();
        if (!check(ok, "P10 TP = 1 references: %zu prompts x %u greedy tokens + top-2 gaps", prompts.size(), kE2eGen)) {
            return;
        }
    }

    // ---- TP = 2 spec off, v24 at startup (max_num_seqs 4 for BatchDecode c = 4) ---------------------------------------
    std::vector<std::vector<int32_t>> off;  // THE TP = 2 reference: v24, c = 1, spec off
    {
        TpPair p = e2e_create_pair(bundle, SpecMode::Off, 4u);
        if (!check(p.ok(), "P10 TP = 2 spec off (v24 startup, 4 slots): create: %s | %s", p.s0.message.c_str(),
                   p.s1.message.c_str())) {
            return;
        }
        const Status st1 = p.r1->start();
        const Status st0 = p.r0->start();
        if (!check(st1.ok() && st0.ok(), "P10 TP = 2 spec off: both ranks started (%s | %s)", st0.message.c_str(),
                   st1.message.c_str())) {
            return;
        }
        // a. c = 1 under v24 (fresh engine: every decode graph is captured now).
        (void)v24_take();
        const bool ok_a = v24_run_seq(*p.r0, prompts, &req_id, &off);
        const V24Counts ca = v24_take();
        bool match = ok_a;
        for (size_t i = 0; ok_a && i < prompts.size(); ++i) {
            size_t     tie = SIZE_MAX;
            const bool m   = tokens_match_ref(off[i], ref[i], ref_gap[i], &tie);
            if (!m) std::printf("    prompt %zu: first diff vs TP = 1 at %zu\n", i, first_diff(off[i], ref[i]));
            match = match && m;
        }
        check(match, "P10a TP = 2 v24 spec off c = 1: %zu prompts x %u tokens == TP = 1 (near-tie flips only)",
              prompts.size(), kE2eGen);
        check(ca[kT24HcFused] > 0u && ca[kT24HcUnfused] == 0u,
              "P10a every TP AllReduce + HcWrite ran fused (all_reduce_bf16_hc_write over the RoCE loopback): %" PRIu64
              " fused, %" PRIu64 " unfused",
              ca[kT24HcFused], ca[kT24HcUnfused]);
        check(ca[kT24HeadScreen] > 0u && ca[kT24HeadExact] == 0u,
              "P10a every greedy TP head (prefill Head::Last + R = 1 decode) took the sharded HeadScreen + mode-A merge: "
              "%" PRIu64 " screen, %" PRIu64 " exact",
              ca[kT24HeadScreen], ca[kT24HeadExact]);
        check(ca.rec(true, true) > 0u && ca.rec_total() == ca.rec(true, true),
              "P10a decode graphs captured under key bits (screen, roce_fast) only: %" PRIu64 " of %" PRIu64,
              ca.rec(true, true), ca.rec_total());
        // a'. warm repeat, unchanged configuration: bitwise the same tokens and NOT ONE graph re-recorded (every decode
        //     key replays). The re-recordings after the live flips below therefore come from the flipped key bits alone.
        std::vector<std::vector<int32_t>> again;
        const bool      ok_w = v24_run_seq(*p.r0, prompts, &req_id, &again);
        const V24Counts cw   = v24_take();
        check(ok_w && again == off, "P10a' warm repeat: tokens bitwise == the first c = 1 run");
        check(cw.rec_total() == 0u, "P10a' warm repeat replays every decode graph (%" PRIu64 " re-recordings)",
              cw.rec_total());

        // b. BatchDecode: c = 4 (bucket 4; active_count 4 -> 3 -> 2 -> 1 as max_tokens 24 / 20 / 16 / 12 finish) and
        //    c = 3 (bucket 4 with a dead slot: (-1, qNaN) records merged deterministically on both ranks).
        const bool      b4 = v24_run_batch(*p.r0, prompts, 4u, off, &req_id, "P10b c = 4");
        const bool      b3 = v24_run_batch(*p.r0, prompts, 3u, off, &req_id, "P10b c = 3");
        const V24Counts cb = v24_take();
        check(b4 && b3, "P10b TP = 2 BatchDecode c = 4 (staggered) and c = 3 (dead slot): tokens == c = 1 TP = 2, bitwise");
        check(cb[kT24BatchScreen] > 0u && cb[kT24BatchExact] == 0u,
              "P10b batched head = sharded qw4_head_screen_batch (out_logits) + mode-A merge: %" PRIu64 " screen, %" PRIu64
              " exact",
              cb[kT24BatchScreen], cb[kT24BatchExact]);

        // c. live rollbacks on the same engines (c = 1 + c = 4 per phase). `fresh`: this key-bit combination was never
        //    recorded on these engines, so its decode / batch graphs MUST be re-recorded (a stale replay would leave the
        //    counters of the new configuration at zero).
        struct Phase {
            const char* name;
            bool        no_fast, no_hs, fresh;
        };
        const Phase phases[] = {
            {"STATOR_NO_V24_ROCE_FAST=1", true, false, true},
            {"STATOR_NO_V24_TP2_HEADSCREEN=1", false, true, true},
            {"both rollbacks", true, true, true},
            {"both unset again", false, false, false},
        };
        for (const Phase& ph : phases) {
            no_fast.set(ph.no_fast ? "1" : nullptr);
            no_hs.set(ph.no_hs ? "1" : nullptr);
            (void)v24_take();
            std::vector<std::vector<int32_t>> got;
            const bool      ok_s = v24_run_seq(*p.r0, prompts, &req_id, &got);
            const bool      ok_b = v24_run_batch(*p.r0, prompts, 4u, off, &req_id, ph.name);
            const V24Counts cc   = v24_take();
            const bool      fast = !ph.no_fast, hs = !ph.no_hs;
            check(ok_s && ok_b && got == off, "P10c live %s: c = 1 and c = 4 tokens == the v24 reference, bitwise",
                  ph.name);
            check(fast ? (cc[kT24HcFused] > 0u && cc[kT24HcUnfused] == 0u)
                       : (cc[kT24HcFused] == 0u && cc[kT24HcUnfused] > 0u),
                  "P10c live %s: AllReduce + HcWrite %s (%" PRIu64 " fused, %" PRIu64 " unfused)", ph.name,
                  fast ? "fused" : "falls back to all_reduce_bf16 + hc_write", cc[kT24HcFused], cc[kT24HcUnfused]);
            const bool head_ok =
                hs ? (cc[kT24HeadExact] == 0u && cc[kT24BatchExact] == 0u &&
                      (!ph.fresh || (cc[kT24HeadScreen] > 0u && cc[kT24BatchScreen] > 0u)))
                   : (cc[kT24HeadScreen] == 0u && cc[kT24BatchScreen] == 0u &&
                      (!ph.fresh || (cc[kT24HeadExact] > 0u && cc[kT24BatchExact] > 0u)));
            check(head_ok,
                  "P10c live %s: greedy heads %s (screen %" PRIu64 " / batch %" PRIu64 ", exact %" PRIu64
                  " / batch %" PRIu64 ")",
                  ph.name, hs ? "sharded HeadScreen" : "v23 exact vocab-parallel", cc[kT24HeadScreen],
                  cc[kT24BatchScreen], cc[kT24HeadExact], cc[kT24BatchExact]);
            check(cc.rec_total() == cc.rec(hs, fast) && (!ph.fresh || cc.rec(hs, fast) > 0u),
                  "P10c live %s: graphs %s under key bits (screen %d, roce_fast %d) only (%" PRIu64 " of %" PRIu64
                  "): a flipped flag never replays a stale graph",
                  ph.name, ph.fresh ? "re-recorded" : "recorded (if at all)", hs ? 1 : 0, fast ? 1 : 0,
                  cc.rec(hs, fast), cc.rec_total());
        }
        e2e_shutdown(p, "P10 spec off");
    }

    // ---- d. TP = 2 spec mtp, v24 at startup: NVFP4 / FP8-screen / exact draft heads, live rollbacks ---------------------
    {
        TpPair p = e2e_create_pair(bundle, SpecMode::Mtp);
        if (!check(p.ok(), "P10d TP = 2 spec mtp (v24 startup): create: %s | %s", p.s0.message.c_str(),
                   p.s1.message.c_str())) {
            return;
        }
        const Status st1 = p.r1->start();
        const Status st0 = p.r0->start();
        if (!check(st1.ok() && st0.ok(), "P10d TP = 2 spec mtp: both ranks started")) return;
        struct MPhase {
            const char* name;
            bool        no_fast, no_hs, no_nvfp4, fresh;
        };
        const MPhase phases[] = {
            {"v24 default (NVFP4 draft head, shortlist N = 64)", false, false, false, true},
            {"STATOR_NO_V24_TP2_HEADSCREEN=1", false, true, false, true},
            {"STATOR_NO_V24_ROCE_FAST=1", true, false, false, true},
            {"STATOR_NO_V07_NVFP4_DRAFT_HEAD=1 (sharded FP8-screen drafts)", false, false, true, true},
            {"all unset again", false, false, false, false},
        };
        for (const MPhase& ph : phases) {
            no_fast.set(ph.no_fast ? "1" : nullptr);
            no_hs.set(ph.no_hs ? "1" : nullptr);
            no_nvfp4_draft.set(ph.no_nvfp4 ? "1" : nullptr);
            (void)v24_take();
            std::vector<std::vector<int32_t>> got;
            uint64_t        proposed = 0;
            const bool      ok       = v24_run_seq(*p.r0, prompts, &req_id, &got, &proposed);
            const V24Counts cm       = v24_take();
            const bool      fast = !ph.no_fast, hs = !ph.no_hs;
            check(ok && proposed > 0u && got == off,
                  "P10d spec mtp, %s: T = 0 tokens == TP = 2 spec off EXACTLY (G1 under TP = 2; %" PRIu64
                  " drafts proposed)",
                  ph.name, proposed);
            uint32_t want = kT24DraftExact;  // the one draft head this phase may record
            if (hs) want = ph.no_nvfp4 ? kT24DraftScreen : kT24DraftNvfp4;
            bool only = true;
            for (uint32_t d : {kT24DraftNvfp4, kT24DraftScreen, kT24DraftExact}) {
                if (d != want && cm[d] != 0u) only = false;
            }
            check(only && (!ph.fresh || cm[want] > 0u),
                  "P10d spec mtp, %s: draft heads NVFP4 %" PRIu64 " / screen %" PRIu64 " / exact %" PRIu64
                  " (expected: %s only)",
                  ph.name, cm[kT24DraftNvfp4], cm[kT24DraftScreen], cm[kT24DraftExact],
                  want == kT24DraftNvfp4 ? "NVFP4" : (want == kT24DraftScreen ? "screen" : "exact"));
            check((hs ? (cm[kT24HeadScreen] > 0u || !ph.fresh) : cm[kT24HeadScreen] == 0u) &&
                      (fast ? (cm[kT24HcFused] > 0u && cm[kT24HcUnfused] == 0u)
                            : (cm[kT24HcFused] == 0u && cm[kT24HcUnfused] > 0u)),
                  "P10d spec mtp, %s: target heads screen %" PRIu64 " / exact %" PRIu64 ", hc_write fused %" PRIu64
                  " / unfused %" PRIu64,
                  ph.name, cm[kT24HeadScreen], cm[kT24HeadExact], cm[kT24HcFused], cm[kT24HcUnfused]);
            check(cm.rec(false, !fast) + cm.rec(true, !fast) == 0u && (hs || cm.rec(true, fast) == 0u) &&
                      (!ph.fresh || cm.rec(hs, fast) > 0u),
                  "P10d spec mtp, %s: graphs recorded only under the live key bits (roce_fast %d%s): %" PRIu64
                  " / %" PRIu64 " / %" PRIu64 " / %" PRIu64,
                  ph.name, fast ? 1 : 0, hs ? "" : ", no sharded head", cm.rec(false, false), cm.rec(true, false),
                  cm.rec(false, true), cm.rec(true, true));
        }
        e2e_shutdown(p, "P10d spec mtp");
    }

    // ---- e. TP = 2 spec off with BOTH rollbacks set at startup: HeadScreen never built (agreed by both ranks), then
    //         both flags unset live: ROCE_FAST resumes at once, the target heads stay on the v23 exact path. ----------
    {
        no_fast.set("1");
        no_hs.set("1");
        no_nvfp4_draft.set(nullptr);
        TpPair p = e2e_create_pair(bundle, SpecMode::Off);
        if (!check(p.ok(), "P10e TP = 2 spec off (rollbacks at startup): create: %s | %s", p.s0.message.c_str(),
                   p.s1.message.c_str())) {
            return;
        }
        const Status st1 = p.r1->start();
        const Status st0 = p.r0->start();
        if (!check(st1.ok() && st0.ok(), "P10e TP = 2 spec off (rollbacks at startup): both ranks started")) return;
        (void)v24_take();
        std::vector<std::vector<int32_t>> got;
        const bool      ok0 = v24_run_seq(*p.r0, prompts, &req_id, &got);
        const V24Counts c0  = v24_take();
        check(ok0 && got == off && c0[kT24HeadScreen] == 0u && c0[kT24HeadExact] > 0u && c0[kT24HcFused] == 0u &&
                  c0[kT24HcUnfused] > 0u,
              "P10e startup rollbacks: v23 exact heads (%" PRIu64 ") + unfused hc_write (%" PRIu64 "), tokens == v24 "
              "reference bitwise",
              c0[kT24HeadExact], c0[kT24HcUnfused]);
        no_fast.set(nullptr);
        no_hs.set(nullptr);
        (void)v24_take();
        const bool      ok1 = v24_run_seq(*p.r0, prompts, &req_id, &got);
        const V24Counts c1  = v24_take();
        check(ok1 && got == off && c1[kT24HeadScreen] == 0u && c1[kT24HeadExact] > 0u && c1[kT24HcFused] > 0u &&
                  c1[kT24HcUnfused] == 0u && c1.rec(false, true) > 0u && c1.rec_total() == c1.rec(false, true),
              "P10e flags unset live: ROCE_FAST fused (%" PRIu64 ", graphs re-recorded %" PRIu64 "), heads stay exact (%" PRIu64
              ": the HeadScreen is a startup build), tokens == v24 reference bitwise",
              c1[kT24HcFused], c1.rec(false, true), c1[kT24HeadExact]);
        e2e_shutdown(p, "P10e startup rollbacks");
    }
}

} // namespace

int main(int argc, char** argv) {
    // P7 hosts both TP ranks on one GPU: load every module up front so no lazy module load can ever wait behind the
    // peer's spinning RoCE collective kernel (must precede the first CUDA call; an explicit caller setting wins).
    setenv("CUDA_MODULE_LOADING", "EAGER", /*overwrite=*/0);
    uint64_t seed = kDefaultSeed, trials = kDefaultTrials;
    if (const char* e = std::getenv("STATOR_PROP_SEED"); e != nullptr && *e != '\0' && !parse_u64(e, &seed)) return 2;
    if (const char* e = std::getenv("STATOR_PROP_TRIALS"); e != nullptr && *e != '\0' && !parse_u64(e, &trials)) return 2;
    for (int i = 1; i < argc; ++i) {
        const std::string a  = argv[i];
        bool              ok = true;
        if (a == "--seed" && i + 1 < argc) {
            ok = parse_u64(argv[++i], &seed);
        } else if (a.rfind("--seed=", 0) == 0) {
            ok = parse_u64(a.c_str() + 7, &seed);
        } else if (a == "--trials" && i + 1 < argc) {
            ok = parse_u64(argv[++i], &trials);
        } else if (a.rfind("--trials=", 0) == 0) {
            ok = parse_u64(a.c_str() + 9, &trials);
        } else if (a != "--gpu") {
            ok = false;
        }
        if (!ok) {
            std::fprintf(stderr, "usage: %s [--seed <u64>] [--trials <u32>]\n", argv[0]);
            return 2;
        }
    }
    g_seed   = seed;
    g_trials = uint32_t(std::min<uint64_t>(std::max<uint64_t>(trials, 1u), 10000u));
    std::printf("=== stator Qwen4 TP=2 property suite (tests/property/prop_qwen4_tp2) ===\n");
    std::printf("seed = 0x%016" PRIx64 ", trials = %u\n", g_seed, g_trials);

    prop_layout(8u * g_trials);
    prop_step_command(6u * g_trials);
    prop_draft_scan(8u * g_trials);

    int               n_dev = 0;
    const cudaError_t pe    = cudaGetDeviceCount(&n_dev);
    if (pe != cudaSuccess || n_dev == 0) {
        std::printf("\nSKIP: no CUDA device (%s) -- GPU properties not run\n", cudaGetErrorString(pe));
        return g_failures != 0 ? 1 : 77;
    }
    Gpu gpu;
    g_gpu = &gpu;
    if (!CudaDevice::create(&gpu.dev, 0).ok() || gpu.dev == nullptr) {
        std::printf("\nSKIP: CudaDevice::create failed\n");
        return g_failures != 0 ? 1 : 77;
    }
    must(CudaStream::create(*gpu.dev, &gpu.s0), "stream 0");
    must(CudaStream::create(*gpu.dev, &gpu.s1), "stream 1");
    must(gpu.k.init(*gpu.dev), "Qwen4Kernels::init");
    {
        std::unique_ptr<CollectiveBackend> nc;
        Rng           rng = rng_for(1, 0xFFFE);
        TpStepCommand cmd = random_cmd(rng, 1);
        check(CollectiveBackend::create_null(&nc).ok() &&
                  broadcast_step_command(*nc, cmd, static_cast<CUstream_st*>(gpu.s0->raw_stream())).ok(),
              "broadcast_step_command synchronises the producing stream first");
    }
    prop_slicing(4u * g_trials);
    prop_gdn(2u * g_trials);
    prop_attn(2u * g_trials);
    prop_moe(2u * g_trials);
    prop_vocab(5u * g_trials);
    prop_mode_a_rows16(4u * g_trials);
    prop_tp2_headscreen(2u * g_trials);
    prop_tp2_draft_top2(4u * g_trials);
    prop_lm_head_shard_gemm();
    prop_engine_e2e();
    prop_engine_v24();

    std::printf("\n=== prop_qwen4_tp2: %d checks, %d failures (seed 0x%016" PRIx64 ", trials %u) ===\n", g_checks,
                g_failures, g_seed, g_trials);
    return g_failures != 0 ? 1 : 0;
}
