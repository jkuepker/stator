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
//   * exact-pass linears + heads use mg_nvfp4_gemv_or_mma (W4A16 warp MMA, rows-exact; the exact CUDA-core GEMV under
//     strict_rows_exact / STATOR_NO_MG_W4A16_MMA=1) — one kernel choice for every R, so spec off == on (G1);
//   * FP4 KV is not supported (BF16 pool only).
//
// Wave A / B kernel routing (every flag latched ONCE in create() before init_scratch, cross-checked across TP ranks by
// tp_check_peer; the hot path never calls getenv):
//   * prefill GEMMs (chunks): native sm_121a MXF4 W4A4 (mg_prefill_mxf4.hpp) — each activation (x for q / k / v /
//     gate, x for mlp gate / up, attn for o_proj, swiglu for down) is quantized ONCE into sc.mxf4 and reused by every
//     consumer; ineligible shapes => the cached-descriptor cuBLASLt path. T = 1 term by default since Wave E-C
//     (kMgMxf4EngineDefaultTerms below; live TP = 2 GSM8K n = 50 scored 49/50 = 0.980, an exact tie with T = 2, at
//     3,812 tok/s 8K / 3,612 tok/s 32K prefill). STATOR_MG_MXF4_TERMS=2 opts back into the high-precision two-term
//     quantizer (the header's kMgMxf4DefaultTerms: ~10x lower activation error, rel-Frobenius <= 0.05 vs W4A16 where
//     T = 1 is bounded by 0.20). The DFlash-2 drafter's KV ingest keeps T = 2 regardless (mg_dflash.cpp).
//     STATOR_NO_MG_MXF4_PREFILL=1 => the legacy mg_nvfp4_gemm_prefill everywhere (exact pre-Wave-A behaviour).
//   * prefill attention: GQA-grouped flash kernels (mg_prefill_attn.hpp); STATOR_NO_MG_GQA_PREFILL_ATTN=1 => legacy.
//   * exact passes (w4a16_mma only; BITWISE == the r16 MMA path, so G0 / G1 hold with the flags on or off):
//     fused q|k|v|gate, fused gate+up+SwiGLU (STATOR_NO_MG_DECODE_FUSED=1), fused greedy lm_head + argmax
//     (STATOR_NO_MG_FUSED_LMHEAD=1); o_proj / down stay on the r16 MMA (measured faster than the single MMA on GB10
//     at R = 16: 1.24x / 1.04x). A fused launcher
//     returning Unsupported (shape / alignment, never a function of R) falls back to the unfused calls.
//   * TP = 2: o_proj / down partials are BF16 and reduced by comm->all_reduce_bf16 (half the AR bytes);
//     STATOR_NO_MG_BF16_AR=1 => F32 partials + FP32 AllReduce (same flag as the DFlash-2 drafter).
//
// Wave C routing (latched once in create(); the hot path never calls getenv):
//   * prefill fused norm + quant: the input / pre_feedforward / next-layer norms of a prefill chunk write the MXF4
//     activation rows directly (mg_centered_rmsnorm_mxf4_quant_rows before layer 0, mg_post_norm_res_add_norm_mxf4_
//     quant_rows after the o_proj and mlp_down AllReduce) — BITWISE == norm + mg_nvfp4_prefill_mxf4_quant_rows. sc.x
//     is still written (cuBLASLt fallback consumers). Rollback STATOR_NO_MG_PREFILL_FUSED_QUANT=1.
//   * R = 1 greedy lm_head: CUDA-core mg_nvfp4_gemv_exact + mg_argmax_exact (GB10 TP = 2: 1.7076 vs 2.0495 ms for the
//     fused W4A16 MMA lm_head + argmax); R > 1 keeps the fused MMA head. NOTE: the two kernels are NOT bitwise equal
//     (different FP32 summation order), so a T = 0 argmax near-tie can resolve differently in an R = 1 decode step
//     than in a verify row => strict spec-on == spec-off (G1) token parity needs STATOR_NO_MG_LMHEAD_R1_GEMV=1.
//   * multi-branch DFlash-2 tree verify (mg_tree_spec.hpp, R = 1 + k + n_alt <= 64 rows, T = 0 only, drafter proposals
//     only): ONE target pass over the tree with tree-masked exact attention (kernels/mg_tree_attn_exact.hpp), the step
//     K / V of every layer kept in spec_{k,v} (SWA) / spec_f{k,v} (Full) until acceptance, then
//     mg_tree_kv_commit_{swa,paged}_exact write ONLY the accepted path. Verify + commit are CUDA graphs keyed by
//     (kTreeStepVerify | kTreeStepCommit, R). T > 0, suffix proposals and chains without a runner-up keep the linear
//     R <= 16 verify. Rollback STATOR_NO_MG_TREE_VERIFY=1.
//
// Wave D routing (latched once in create(), cross-checked by tp_check_peer, logged in ONE startup line per rank):
//   * D1 fused RoCE AllReduce + post norm + residual + next norm (roce_fuse = tp && bf16_ar && !STATOR_NO_MG_ROCE_FUSE):
//     every exact / tree-verify o_proj / down AllReduce goes through comm->all_reduce_bf16_res_norm (bitwise == the
//     unfused all_reduce_bf16 + mg_centered_rmsnorm_res_add_exact; Unsupported => that pair). Prefill keeps the pair.
//   * D2 smart tree (smart_tree = tree_verify && the drafter's best-first selector; OPT-IN STATOR_MG_SMART_TREE=1 since
//     Wave E-C, kill switch STATOR_NO_MG_SMART_TREE=1): rank 0 broadcasts the drafter's general tree (TpTreeWire, <= 32
//     nodes, pruned to depth <= k) after the proposal record; both ranks build it with mg_tree_build_general, falling
//     back to the comb64 tree below (without #3 / #4 hedges).
//   * E-C comb64 tree (default; tree_verify && !smart_tree): rank 0 broadcasts the drafter's #3 / #4 candidates per
//     depth (a second TpSpecWire, ids = alt2, ext = alt3) after the proposal record; both ranks build anchor + chain +
//     #2 hedges + depth-2 continuations + #3 / #4 hedges with mg_tree_build_comb64 (R <= 64: ONE kM64 quad-m16 pass).
//   * E-A tree node budget (tree_nodes = STATOR_MG_TREE_NODES, default 32, clamped [1, 64]): bounds both tree builders
//     (bo.max_nodes; the drafter's selector additionally clamps to 32); 16 => pure 1 + 15 chain (linear verify),
//     31 => chain + #2 hedges, 64 => full comb. Below 1 + k the comb64 builder rejects => linear verify.
//   * D3d tree verify: ONE mg_tree_qk_norm_rope_exact over all R rows, attention gate fused into the tree attentions.
//   * D4 prefill: attention gate / SwiGLU fused with the MXF4 quantizer (mg_*_mxf4_quant_rows, prefill_fused_quant).
//   * TP = 2 prefill microbatch overlap (prefill_overlap, !STATOR_NO_MG_PREFILL_OVERLAP): chunks >= kOverlapMinRows
//     split in two; compute stays on the main stream, the AllReduces run on an aux stream (enqueue_prefill_overlap
//     documents the event DAG). The only raw CUDA runtime calls of this file (stream events) live in PrefillOverlap.
//   * STATOR_MG_PROFILE=1: per-phase wall-clock timing (draft / verify / commit / ingest every 64 spec steps, every
//     prefill chunk) to stderr; adds a stream sync per timed phase, so it is a diagnostics mode only.
//
// Wave F routing (latched once in create() before init_scratch, cross-checked by tp_check_peer word 9, logged in the
// startup line; the hot path never calls getenv):
//   * F1 W4A4 verify GEMMs (verify_mxf4 = !strict && !STATOR_NO_MG_VERIFY_MXF4 && sm_120+; T =
//     STATOR_MG_VERIFY_MXF4_TERMS = 1 | 2, default 2): EVERY exact pass (R = 1 decode, R <= 16 linear verify / exact
//     prefill sub-passes) AND the tree verify (R <= 64) quantize their activations ONCE per consumer group into sc.mxf4
//     (row-local quantization) and run mg_verify_mxf4_{qkvg,linear,gate_up_swiglu,lm_head_argmax} (rows-exact:
//     row r of an R-row call == a 1-row call). lmhead_r1_gemv is forced off so R = 1 decode and R = 2..64 verify share
//     the W4A4 lm_head + argmax => G1 (spec off == on) holds for the GEMMs / head. Head::Logits (T > 0,
//     prompt_logprobs) keeps the W4A16 gemv over sc.x. Unsupported (weight / shape) => the W4A16 call it replaces.
//   * F2 MMA tree attention (tree_attn_mma = !strict && !STATOR_NO_MG_TREE_ATTN_MMA && Hq_l / Hkv_l == 16): the tree
//     verify AND every exact pass (via a linear causal MgTreeMetaDev in sc.lin_tree, hist_len = pos0, node r at
//     pos0 + r, parent r - 1) run mg_{swa,full}_attn_tree_mma with the output gate fused. NOTE: the MMA kernels are
//     rows-exact only for a FIXED hist_len (split / tile plan = f(hist_len)); a decode at P + j (hist_len P + j) and
//     tree row j (hist_len P) tile the same keys differently => G1 is a few-ulp tolerance, NOT 0-bit, with this flag on.
//     Strict 0-bit G1: STATOR_NO_MG_TREE_ATTN_MMA=1 (exact tree kernels, bitwise == sequential decode).
//   * F3 / F4 extended suffix chain64 (T = 0, tree_verify, suffix proposal with k = 15 and an extended continuation
//     > 15 tokens, STATOR_MG_SUFFIX_MAX_K): rank 0 sends a TpSuffixWire after the plan (plan.flags bit 1); both ranks
//     verify anchor + chain (<= 63) with mg_tree_build_chain64 and exchange the outcome as TpOutcome64Wire.
//   * F4 hybrid64 (hybrid_tree = tree_verify && !smart_tree && STATOR_MG_HYBRID_TREE=1, kill switch
//     STATOR_NO_MG_HYBRID_TREE=1): rank 0's proposal bundle carries chain probs, #2 probs and <= 4 suffix grafts (Wave
//     G8a TpDraftBundleWire, hybrid bit); both ranks build mg_tree_build_hybrid64 (fallback: comb64). Off when Wave G5b
//     hybrid_v2 or Wave G6b adaptive32 is on.
//   * commit || ingest (commit_overlap = df_on && tree_verify && CUDA && !STATOR_NO_MG_COMMIT_OVERLAP): the tree KV
//     commit runs on an aux stream (own graph pool) while the main stream compacts the taps and runs the drafter
//     ingest (disjoint buffers); joined before spec_step returns.
//
// Wave G2a routing (latched once in create() after verify_mxf4, cross-checked by tp_check_peer word 9 bit 20):
//   * fused RoCE AR + residual + next norm + MXF4 quant (roce_quant_fuse = roce_fuse && verify_mxf4 &&
//     STATOR_MG_ROCE_QUANT_FUSE=1 && !STATOR_NO_MG_ROCE_QUANT_FUSE; OPT-IN: live nsys at R = 31 measured the fused AR
//     at 89.2 vs 42.2 us, +4.65 ms/step, from the 97 padded CTAs polling ctrl->ack_seq with ld.acquire.sys; the kill
//     switch wins): the exact / tree-verify o_proj AR (pre_ff norm) and the non-final mlp_down AR
//     (next input norm) write the W4A4 activation rows (CollectiveResNorm::mxf4, sc.mxf4 in the
//     mg_nvfp4_prefill_mxf4_layout) directly — bitwise == the D1 collective + mg_nvfp4_prefill_mxf4_quant_rows, one
//     quantizer launch fewer per AR. x_discard (sc.x not written) only when every consumer weight is W4A4-eligible
//     (shape / alignment => the W4A16 fallback over sc.x can never run). The final norm keeps the unfused head path.
//
// Wave G2b routing (latched once in create(), cross-checked by tp_check_peer word 9 bits 21 / 22):
//   * FP8 E4M3 group-128 scaled RoCE AllReduce (fp8_ar = roce_fuse && STATOR_MG_FP8_AR=1 && !STATOR_NO_MG_FP8_AR;
//     opt-in until GSM8K n = 50 >= 48 / 50; the kill switch wins): every exact / tree-verify D1 collective sets
//     CollectiveResNorm::fp8_ar (LOSSY wire, see collective.hpp). Unsupported (d_model % 128, CC < 8.9, staging slot;
//     identical on both ranks, returned before anything is rung) => the same call with plain BF16, then the unfused
//     pair.
//   * hybrid W4A16 gate_up + qkvg / W4A4 o_proj + mlp_down + lm_head at R <= 32 (hybrid_w4a16_guq = verify_mxf4 &&
//     STATOR_MG_HYBRID_W4A16_GUQ=1 && !STATOR_NO_MG_HYBRID_W4A16_GUQ; opt-in until benchmarked): live nsys at R = 32
//     gate_up_swiglu W4A16 0.343 vs W4A4 0.429 ms (-4.4 ms/step), qkvg 0.077 vs 0.083 ms; the post-AR / layer-0 MXF4
//     quantizers feeding them are skipped (-0.52 ms/step) and sc.x is always written. R = 1 decode and R = 2 .. 32
//     verify share the path (G1). R > 32 (chain64 / tree64) keeps full W4A4 (1.7x faster there) — NOT bitwise == the
//     R = 1 decode for qkvg / gate_up under the flag.
//   * Wave G8b q-only hybrid (hybrid_w4a16_q_only = verify_mxf4 && STATOR_MG_HYBRID_W4A16_Q_ONLY=1 &&
//     !STATOR_NO_MG_HYBRID_W4A16_GUQ — the G2b kill switch kills both; cross-checked by tp_check_peer word 9 bit 26):
//     only q | k | v | gate take W4A16 at R <= 32 (use_w4a16_qkvg); gate_up stays on the W4A4 verify GEMM (BNW 32
//     CTA ring, 624 CTAs = 13 x 48 SMs) fed by the fused roce_quant_fuse MXF4 rows with x_discard. q_only wins over
//     hybrid_w4a16_guq for gate_up (use_w4a16_gate_up). R = 1 decode and R = 2 .. 32 verify still share each path (G1).
//
// Wave G5b routing (latched once in create(), cross-checked by tp_check_peer word 9 bits 23 / 24, logged in the startup
// line; the step path never calls getenv):
//   * comb31_v2 (= tree_verify && mg_comb31_v2_latched(): STATOR_MG_COMB31_V2=1, kill switch STATOR_NO_MG_COMB31_V2=1):
//     passed explicitly as MgTreeBuildOptions::comb31_v2 to every comb64 build (Wave G3b slot layout at R in [17, 63]).
//   * hybrid_v2 (hybrid_tree_v2 = tree_verify && !smart_tree && STATOR_MG_HYBRID_TREE_V2=1, kill switch
//     STATOR_NO_MG_HYBRID_TREE_V2=1; does NOT need STATOR_MG_HYBRID_TREE and supersedes it — hybrid_tree is forced off):
//     the same hybrid wire data as F4; both ranks build mg_tree_build_hybrid_v2 = the comb31_v2 layout with <= 6
//     suffix-graft nodes after its core (no graft node => comb31_v2 bit for bit), depth <= 15 (fallback: comb64).
//
// Wave G6b routing (latched once in create(), cross-checked by tp_check_peer word 9 bit 25, logged in the startup line;
// the step path never calls getenv):
//   * adaptive32 (adaptive_tree32 = tree_verify && !smart_tree; Wave G10 default ON, disable with
//     STATOR_MG_ADAPTIVE_TREE32=0 or STATOR_NO_MG_ADAPTIVE_TREE32=1; supersedes hybrid_v2 / hybrid64 unless those are explicitly opted in): the same hybrid wire data
//     as F4 (its chain / #2 probabilities drive the ranking); both ranks build mg_tree_build_adaptive32 = anchor + 4-token #1
//     spine + ONE expected-gain queue over the deep #1 chain and every hedge / continuation tier + <= 6 suffix-graft
//     nodes, depth <= 15, budget tree_nodes (fallback: comb64). tree.k may be < k (uncertain steps trade the deep chain
//     for shallow branches): kd stays max(k, tree.k), the walk caps itself at tree.k + 1.
//
// Wave G7b (latched once in create() iff adaptive_tree32, cross-checked by tp_check_peer word 10, logged in the startup
// line as adap(spine=.. graft=.. exact=.. sharp=..); the step path never calls getenv):
//   * adap = mg_adaptive_tree_params_from_env(): STATOR_MG_ADAP_MIN_SPINE (1 .. 15, default 4), STATOR_MG_ADAP_GRAFT_CAP
//     (0 .. 16, default 6), STATOR_MG_ADAP_EXACT_CHAIN=1, STATOR_MG_ADAP_SHARP_CONT=1 => MgTreeBuildOptions::adaptive
//     (defaults == the G6b tree bit for bit; adaptive_tree32 off => defaults, so the knobs never refuse other launches).
//   * STATOR_MG_PROFILE=1: the [muse_glimmer prof] line appends "| avgR .. avgK .. gsteps .." = mean tree.n_nodes /
//     tree.k over the non-chain64 tree steps and the adaptive32 steps whose tree holds >= 1 new graft node.

#include "mg_graph.hpp"

#include "kernels/mg_decode_fused_mma.hpp"
#include "kernels/mg_dflash_kernels.hpp"
#include "kernels/mg_kernels.hpp"
#include "kernels/mg_prefill_attn.hpp"
#include "kernels/mg_prefill_mxf4.hpp"
#include "mg_c2r1_helpers.hpp"
#include "mg_c2r2_helpers.hpp"
#include "kernels/mg_tree_attn_exact.hpp"
#include "kernels/mg_tree_attn_mma.hpp"
#include "kernels/mg_verify_mxf4.hpp"
#include "mg_config.hpp"
#include "mg_constants.hpp"
#include "mg_dflash.hpp"
#include "mg_kv_state.hpp"
#include "mg_r1_helpers.hpp"
#include "mg_tree_spec.hpp"
#include "mg_snap_offload.hpp"
#include "mg_w12_helpers.hpp"
#include "mg_weights.hpp"

#include "format/hash.hpp"
#include "kernels/host_sampling.hpp"
#include "tokenizer/tokenizer_internal.hpp"

#include "stator/collective.hpp"
#include "stator/cuda_ctx.hpp"
#include "stator/kernels.hpp"

#include "armature/morph_spec.hpp"
#include "armature/recurrent_cache.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <climits>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <span>
#include <string>
#include <system_error>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

// CUDA stream events for the TP = 2 prefill microbatch overlap only (PrefillOverlap); same guard as qwen4_graph.cpp.
// Host fallback builds (no CUDA toolkit) keep the overlap off.
#if !defined(STATOR_HAS_CUDA)
#  if defined(__has_include)
#    if __has_include(<cuda_runtime.h>)
#      define STATOR_HAS_CUDA 1
#    endif
#  endif
#endif
#if !defined(STATOR_HAS_CUDA)
#  define STATOR_HAS_CUDA 0
#endif
#if STATOR_HAS_CUDA
#  include <cuda_runtime.h>
#endif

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

int64_t now_ns() noexcept {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();
}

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

// ---- multi-branch tree verify (R <= 64) -------------------------------------------------------------------------------
inline constexpr uint32_t kTreeRows = kMgTreeMaxNodes;  // tree verify rows (one kM64 quad-m16 W4A16 pass)
// MXF4 prefill activation terms when STATOR_MG_MXF4_TERMS is unset (Wave E-C: T = 1; see the file header).
inline constexpr uint32_t kMgMxf4EngineDefaultTerms = 1;
inline constexpr uint32_t kTreeStepVerify = 4;  // GraphKey::step_kind of the tree verify pass
inline constexpr uint32_t kTreeStepCommit = 5;  // ... of the accepted-path KV commit
inline constexpr const char* kMgNoLmHeadR1GemvEnv = "STATOR_NO_MG_LMHEAD_R1_GEMV";
inline constexpr const char* kMgProfileEnv        = "STATOR_MG_PROFILE";
inline constexpr uint64_t kProfileEvery           = 64;  // spec steps per profile summary line
// Wave D rollback flags (latched once in create(); any value but "" / "0" disables).
inline constexpr const char* kMgNoRoceFuseEnv       = "STATOR_NO_MG_ROCE_FUSE";
inline constexpr const char* kMgNoPrefillOverlapEnv = "STATOR_NO_MG_PREFILL_OVERLAP";
// Wave G2a opt-in / rollback flags (latched once in create(); any value but "" / "0" sets): MXF4 quant fused into the
// RoCE AR (opt-in; the kill switch wins).
inline constexpr const char* kMgRoceQuantFuseEnv    = "STATOR_MG_ROCE_QUANT_FUSE";
inline constexpr const char* kMgNoRoceQuantFuseEnv  = "STATOR_NO_MG_ROCE_QUANT_FUSE";
// Wave G2b opt-in / rollback flags (latched once in create(); the kill switches win): FP8 group-128 RoCE AllReduce and
// the hybrid W4A16 gate_up + qkvg routing at R <= 32.
inline constexpr const char* kMgFp8ArEnv            = "STATOR_MG_FP8_AR";
inline constexpr const char* kMgNoFp8ArEnv          = "STATOR_NO_MG_FP8_AR";
inline constexpr const char* kMgHybridW4a16GuqEnv   = "STATOR_MG_HYBRID_W4A16_GUQ";
inline constexpr const char* kMgNoHybridW4a16GuqEnv = "STATOR_NO_MG_HYBRID_W4A16_GUQ";
// Wave G8b opt-in: W4A16 for q | k | v | gate only (gate_up stays W4A4); STATOR_NO_MG_HYBRID_W4A16_GUQ kills it too.
inline constexpr const char* kMgHybridW4a16QOnlyEnv = "STATOR_MG_HYBRID_W4A16_Q_ONLY";
inline constexpr uint32_t    kMgHybridW4a16GuqMaxR  = 32;  // hybrid_w4a16_guq / _q_only apply to R <= 32 (decode incl.)
inline constexpr uint32_t    kOverlapMinRows        = 1024;  // prefill chunks split into two microbatches from here
inline constexpr uint32_t    kOverlapAlign          = 128;   // microbatch boundary granularity (rows)
inline constexpr bool        kHasCudaRuntime        = STATOR_HAS_CUDA != 0;  // stream events available (overlap)
// Wave F rollback flag (latched once in create(); any value but "" / "0" disables): tree KV commit || drafter ingest.
inline constexpr const char* kMgNoCommitOverlapEnv  = "STATOR_NO_MG_COMMIT_OVERLAP";
// Wave G11 rollback flags (latched once in create(); any value but "" / "0" disables):
//   STATOR_NO_MG_G11_QUANT_PAD=1       : pass rows_zero = 0 (full 128-row zero-fill) instead of round_up(R, 64)
//   STATOR_NO_MG_G11_HEAD_QUANT_FUSE=1 : keep standalone verify_act before greedy lm_head instead of fusing into last AR
inline constexpr const char* kMgNoG11QuantPadEnv      = "STATOR_NO_MG_G11_QUANT_PAD";
inline constexpr const char* kMgNoG11HeadQuantFuseEnv = "STATOR_NO_MG_G11_HEAD_QUANT_FUSE";
// Wave G12 / G13 opt-in, rollback & tuning flags (latched once in create(); kill switches win):
//   STATOR_MG_G12_PREFILL_QKVG=1       : opt-in fused qkvg (kGKt=1; default OFF because kGKt=2 4x gemm is 1.15x faster)
//   STATOR_NO_MG_G12_PREFILL_QKVG=1    : kill switch for fused qkvg
//   STATOR_MG_G12_PREFILL_GATE_UP=1    : opt-in fused gate_up_swiglu (kGKt=1; default OFF until upgraded to kGKt=2)
//   STATOR_NO_MG_G12_PREFILL_GATE_UP=1 : kill switch for fused gate_up_swiglu
//   STATOR_MG_G12_PREFILL_CHUNK=N      : override prefill chunk rows (clamped to [16, 4096]; e.g. 4096 => mb 2048)
inline constexpr const char* kMgG12PrefillQkvgEnv     = "STATOR_MG_G12_PREFILL_QKVG";
inline constexpr const char* kMgNoG12PrefillQkvgEnv   = "STATOR_NO_MG_G12_PREFILL_QKVG";
inline constexpr const char* kMgG12PrefillGateUpEnv   = "STATOR_MG_G12_PREFILL_GATE_UP";
inline constexpr const char* kMgNoG12PrefillGateUpEnv = "STATOR_NO_MG_G12_PREFILL_GATE_UP";
inline constexpr const char* kMgG12PrefillChunkEnv    = "STATOR_MG_G12_PREFILL_CHUNK";
// Wave 12 opt-in & kill-switch flags (latched once in create(); kill switches win; all default OFF):
//   STATOR_MG_W12_BATCH_TREE=1           : cross-slot batched tree verify for c >= 2 (tp == 1, T == 0, DFlash)
//   STATOR_MG_W12_PREFILL_FIRST_TOK=1    : prefill all P rows & emit token 0 straight from prefill
//   STATOR_MG_W12_FUSED_GATE_UP_BM128=1  : BM128 split-col fused gate_up_swiglu MXF4 prefill kernel
inline constexpr const char* kMgW12BatchTreeEnv          = "STATOR_MG_W12_BATCH_TREE";
inline constexpr const char* kMgNoW12BatchTreeEnv        = "STATOR_NO_MG_W12_BATCH_TREE";
inline constexpr const char* kMgW12PrefillFirstTokEnv    = "STATOR_MG_W12_PREFILL_FIRST_TOK";
inline constexpr const char* kMgNoW12PrefillFirstTokEnv  = "STATOR_NO_MG_W12_PREFILL_FIRST_TOK";
inline constexpr const char* kMgW12FusedGateUpBm128Env   = "STATOR_MG_W12_FUSED_GATE_UP_BM128";
inline constexpr const char* kMgNoW12FusedGateUpBm128Env = "STATOR_NO_MG_W12_FUSED_GATE_UP_BM128";
inline constexpr uint32_t    kBatchTreeStepVerify        = 8;  // GraphKey::step_kind of cross-slot batched tree verify
inline constexpr uint32_t    kBatchTreeStepCommit        = 9;  // ... of cross-slot batched tree KV commit
static_assert(kBatchTreeStepVerify > kMgDfStepIngest && kBatchTreeStepCommit > kBatchTreeStepVerify,
              "batch tree GraphKey::step_kind must not collide with 0..7");
static_assert(kMgPendingTapSmall == kMgDfChunkRows, "lazy ingest replays <= 16-row segments on the 16-row path");
static_assert(kMaxChunk + kMgTailAbsorbRows <= kn::kMgMaxPrefillRows, "an absorbed tail fits the prefill kernels");
static_assert(kTreeRows <= kn::kMgVerifyMxf4MaxRows, "the W4A4 verify GEMMs cover a 64-row tree pass");
static_assert(kTreeRows == 4u * kRows && kTreeRows == kn::kMgW4fPassRows, "tree pass = ONE kM64 quad-m16 W4A16 pass");
static_assert(kMgDfMaxTreeNodes <= kTreeRows, "the drafter's smart tree fits the tree verify rows");
static_assert(kTreeStepVerify != kMgDfStepVerify && kTreeStepVerify != kMgDfStepCommit &&
                  kTreeStepVerify != kMgDfStepBody && kTreeStepVerify != kMgDfStepIngest &&
                  kTreeStepCommit != kMgDfStepVerify && kTreeStepCommit != kMgDfStepCommit &&
                  kTreeStepCommit != kMgDfStepBody && kTreeStepCommit != kMgDfStepIngest && kTreeStepVerify > 1u &&
                  kTreeStepCommit > 1u,
              "tree GraphKey::step_kind must not collide with decode / verify / DFlash-2 graphs on the same stream");

// Device tree block: ONE async H2D before the tree verify graph and one before the commit graph. half[h] is the
// MgStepMetaDev of tree rows [16 h, 16 h + 16), h < 2 (pos = node_pos; legacy layout kept but NO LONGER READ since D3d's
// single mg_tree_qk_norm_rope_exact reads node_pos from `tree`, so rows 32 .. 63 of an R <= 64 comb64 tree need no
// half), `tree` feeds the QK norm + RoPE, tree attentions / commits and its ids[] are the embedding input.
struct TreeIn {
    kn::MgStepMetaDev half[2];
    MgTreeMetaDev     tree;
};
static_assert(std::is_trivially_copyable_v<TreeIn> && offsetof(TreeIn, tree) == 2u * sizeof(kn::MgStepMetaDev),
              "TreeIn is a POD");
// Wave G10c: pinned TreeIn staging ring (md.tree = kTreePinSlots slots of kTreePinStride bytes). upload_tree takes the
// next slot instead of synchronizing the stream before rewriting a single pinned block (see upload_tree for why 8 slots
// can never alias an in-flight H2D).
inline constexpr uint32_t kTreePinSlots  = 8u;
inline constexpr uint64_t kTreePinStride = (uint64_t(sizeof(TreeIn)) + 63u) & ~uint64_t{63u};
static_assert(kTreePinStride >= sizeof(TreeIn) && kTreePinStride % 64u == 0u && kTreePinStride % alignof(TreeIn) == 0u,
              "64 B-aligned TreeIn slots");

// Wave 12 cross-slot batched tree metadata block (c >= 2, up to 4 slots, R_total <= 64): ONE async H2D per verify /
// commit. meta[i] is 8 B-aligned for mg_tree_*_exact / mma; ids[0 .. R_total) is the concatenated embedding input.
struct BatchTreeIn {
    MgTreeMetaDev meta[kMgBatchTreeMaxSlots];
    int32_t       ids[kTreeRows];
};
static_assert(std::is_trivially_copyable_v<BatchTreeIn> && alignof(MgTreeMetaDev) >= 8u &&
                  (sizeof(MgTreeMetaDev) % 8u) == 0u,
              "BatchTreeIn is a POD with 8 B-aligned MgTreeMetaDev elements");
inline constexpr uint64_t kBatchTreePinStride = (uint64_t(sizeof(BatchTreeIn)) + 63u) & ~uint64_t{63u};
static_assert(kBatchTreePinStride >= sizeof(BatchTreeIn) && kBatchTreePinStride % 64u == 0u &&
                  kBatchTreePinStride % alignof(BatchTreeIn) == 0u,
              "64 B-aligned BatchTreeIn slots");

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
    SpecStep  = 8,  // one DFlash-2 speculative step of seq_id (as Decode); TpCmd::plan = the step plan (Wave G8a), the
                    // step itself exchanges the remaining records
};
inline constexpr uint32_t kTpMagic      = 0x4D474C31u;  // "MGL1"
inline constexpr uint32_t kTpFlagCancel = 1u;

// DFlash-2 step records (rank 0 -> rank 1 inside spec_step, so serving and debug share one protocol):
//   plan     : n = k_req (0 => plain decode), flags bit0 = suffix proposal (aux = k, ids = drafts). Serving (Wave G8a):
//              embedded in the SpecStep TpCmd (ONE control message per step); debug: its own broadcast_bytes.
//   proposal : (drafter proposals) ONE TpDraftBundleWire exchange (below): rank 0 sends the bundle, rank 1 its ok word.
//   outcome  : n = emitted tokens (1..k + 1), aux = accepted drafts, ids = emitted tokens, ext = accepted tree path
//              nodes (tree verify; path_nodes[0] = 0 = anchor; node indices < 64)
// Both ranks build the tree from (anchor, P, bundle ids / alt1 / alt2 / alt3 / probs / grafts) => identical trees.
struct TpSpecWire {
    uint32_t magic;
    uint32_t n;
    uint32_t flags;
    uint32_t aux;
    int32_t  ids[16];
    int32_t  ext[16];
};
static_assert(std::is_trivially_copyable_v<TpSpecWire> && sizeof(TpSpecWire) == 144, "TpSpecWire is a 144 B POD");

// Smart-tree record (Wave D2): rank 0 -> rank 1 right after the proposal bundle exchange, sent iff smart_tree && T = 0 &&
// drafter proposal (identical conditions on both ranks). n_nodes < 2 => no general tree this step (Wave C tree / linear
// verify). ids / parents: the drafter's best-first tree pruned to depth <= k (mg_tree_build_general contract; both
// ranks build it from these bytes only => identical trees); unused slots -1. flags: reserved (0). Sized by the drafter's
// selector capacity (kMgDfMaxTreeNodes = 32), NOT kTreeRows (64): the smart tree never exceeds 32 nodes.
struct TpTreeWire {
    uint32_t magic;
    uint32_t n_nodes;
    uint32_t max_depth;
    uint32_t flags;
    int32_t  ids[kMgDfMaxTreeNodes];
    int32_t  parents[kMgDfMaxTreeNodes];
};
static_assert(std::is_trivially_copyable_v<TpTreeWire> && sizeof(TpTreeWire) == 272, "TpTreeWire is a 272 B POD");

// Extended suffix record (Wave F3 / F4 chain64): rank 0 -> rank 1 right after the plan, sent iff (plan.flags & 2) (both
// ranks read the broadcast plan => identical send / receive sequence). n = extended chain length (16 .. 63), ids[0 .. n)
// = the real history continuation (ids[i] == plan.ids[i] for i < plan.aux), unused -1. flags / aux reserved (0).
struct TpSuffixWire {
    uint32_t magic;
    uint32_t n;
    uint32_t flags;
    uint32_t aux;
    int32_t  ids[kTreeRows];
};
static_assert(std::is_trivially_copyable_v<TpSuffixWire> && sizeof(TpSuffixWire) == 272, "TpSuffixWire is a 272 B POD");

// Wide outcome record (chain64 / hybrid64 trees deeper than 15): sent INSTEAD of the 144 B outcome TpSpecWire iff the
// step's verify depth bound kd (> 15) — a function of broadcast data only (plan / suffix / hybrid records => the same
// tree on both ranks), never of a status, so a failed verify still sends this type (n = UINT32_MAX). n = emitted tokens
// (1 .. kd + 1 <= 64), aux = accepted drafts (n - 1), ids = emitted tokens, ext = accepted tree path nodes.
struct TpOutcome64Wire {
    uint32_t magic;
    uint32_t n;
    uint32_t aux;
    uint32_t flags;
    int32_t  ids[kMgTreeMaxEmit];
    int32_t  ext[kMgTreeMaxEmit];
};
static_assert(std::is_trivially_copyable_v<TpOutcome64Wire> && sizeof(TpOutcome64Wire) == 528,
              "TpOutcome64Wire is a 528 B POD");

// Drafter proposal bundle (Wave G8a; replaces the proposal / hedges / hybrid broadcasts + the tp_all_ok all-gather):
// ONE exchange_host_bytes per drafter step — rank 0 sends this record and receives rank 1's uint32 ok word, rank 1 the
// reverse (TP = 1: filled identically, no exchange). Both ranks read ONLY these bytes after the exchange, so every
// decision below (k, hedges, hybrid grafts, the tree) is identical on both ranks; either rank's propose failure is
// seen by both before the verify's first collective (rank 0: peer ok word, rank 1: ok_flag).
//   ok_flag    : 1 = rank 0's propose succeeded (else n = UINT32_MAX, all candidates -1, no grafts)
//   n          : drafted k (<= plan.n)
//   flags      : bit 0 = hedges (alt2 / alt3, Wave E-C comb64: tree_verify && !smart_tree && T = 0), bit 1 = hybrid
//                (probs / alt1_probs / grafts: (hybrid_tree || hybrid_tree_v2 || adaptive_tree32) && T = 0), bit 2 =
//                smart tree (smart_tree && T = 0: a TpTreeWire broadcast follows). Set from create()-time latches
//                cross-checked by tp_check_peer => both ranks expect the same bits (a mismatch => well-formed fallback).
//   ids / alt1 : drafts / runner-up (#2) per chain position; alt2 / alt3: #3 / #4 hedges (-1 = none / not sent)
//   probs / alt1_probs : the drafter's chain / #2 probabilities (rank-local otherwise; hybrid64 / adaptive32 rank with
//                them, hybrid_v2 ignores them). Grafts: <= kMgMaxSuffixGrafts suffix continuations of graft_len[g]
//                (1 .. 15) tokens below the anchor.
struct TpDraftBundleWire {
    uint32_t magic;
    uint32_t ok_flag;
    uint32_t n;
    uint32_t flags;
    int32_t  ids[kMgDfMaxBlock];
    int32_t  alt1[kMgDfMaxBlock];
    int32_t  alt2[kMgDfMaxBlock];
    int32_t  alt3[kMgDfMaxBlock];
    float    probs[kMgDfMaxBlock];
    float    alt1_probs[kMgDfMaxBlock];
    uint32_t n_grafts;  // 0 .. kMgMaxSuffixGrafts
    uint32_t graft_len[kMgMaxSuffixGrafts];
    int32_t  graft_ids[kMgMaxSuffixGrafts][kMgDfMaxBlock];
};
inline constexpr uint32_t kTpBundleHedges = 1u, kTpBundleHybrid = 2u, kTpBundleSmart = 4u;
static_assert(kMgDfMaxBlock == 16u && kMgMaxSuffixGrafts == 4u, "TpDraftBundleWire geometry");
static_assert(std::is_trivially_copyable_v<TpDraftBundleWire> && sizeof(TpDraftBundleWire) == 676,
              "TpDraftBundleWire is a padding-free 676 B POD (one coalesced <= 4 KiB control frame)");

// TP = 2 prefill microbatch overlap resources: the aux stream (AllReduces) and the cross-stream events. Event ids:
// kEvO / kEvA / kEvF / kEvG + microbatch (0 / 1), fork, join. Destruction synchronizes the aux stream first (CudaStream
// destructor) and then releases the events; owned by Impl after `df`, so it goes before comm / stream / dev.
// Also hosts the Wave F commit || ingest fork / join (kEvCFork / kEvCJoin; the aux stream then runs the tree KV commit
// with its OWN graph pool). Prefill and spec steps never interleave (one worker thread), so sharing aux is safe.
struct PrefillOverlap {
    static constexpr uint32_t kEvO = 0, kEvA = 2, kEvF = 4, kEvG = 6, kEvFork = 8, kEvJoin = 9, kEvCFork = 10,
                              kEvCJoin = 11, kNumEv = 12;
    std::unique_ptr<CudaStream> aux;
    void*                       ev[kNumEv] = {};  // cudaEvent_t (kept opaque so the host fallback build compiles)

    PrefillOverlap() = default;
    PrefillOverlap(const PrefillOverlap&)            = delete;
    PrefillOverlap& operator=(const PrefillOverlap&) = delete;
    ~PrefillOverlap() { release(); }

    bool ready() const noexcept { return aux != nullptr && ev[kNumEv - 1u] != nullptr; }

    void release() noexcept {
        aux.reset();  // synchronizes the aux stream
#if STATOR_HAS_CUDA
        for (void*& e : ev) {
            if (e != nullptr) (void)cudaEventDestroy(static_cast<cudaEvent_t>(e));
            e = nullptr;
        }
#endif
    }

    Status init(CudaDevice& dev) {
#if STATOR_HAS_CUDA
        MGE_TRY(CudaStream::create(dev, &aux));
        for (void*& e : ev) {
            cudaEvent_t       x = nullptr;
            const cudaError_t r = cudaEventCreateWithFlags(&x, cudaEventDisableTiming);
            if (r != cudaSuccess) {
                release();
                return Status::Err(ErrorCode::BackendError,
                                   std::string("muse_glimmer prefill overlap: cudaEventCreateWithFlags: ") +
                                       cudaGetErrorString(r));
            }
            e = x;
        }
        return Status::Ok();
#else
        (void)dev;
        return Status::Err(ErrorCode::Unsupported, "muse_glimmer prefill overlap: built without the CUDA runtime");
#endif
    }

    // Device-side ordering only (no host sync): record event i on `on` / make `on` wait for the latest record of i.
    Status record(uint32_t i, CudaStream& on) {
#if STATOR_HAS_CUDA
        const cudaError_t r = cudaEventRecord(static_cast<cudaEvent_t>(ev[i]), static_cast<cudaStream_t>(on.raw_stream()));
        if (r == cudaSuccess) return Status::Ok();
        return Status::Err(ErrorCode::BackendError,
                           std::string("muse_glimmer prefill overlap: cudaEventRecord: ") + cudaGetErrorString(r));
#else
        (void)i;
        (void)on;
        return Status::Err(ErrorCode::Unsupported, "muse_glimmer prefill overlap: built without the CUDA runtime");
#endif
    }
    Status wait(CudaStream& on, uint32_t i) {
#if STATOR_HAS_CUDA
        const cudaError_t r =
            cudaStreamWaitEvent(static_cast<cudaStream_t>(on.raw_stream()), static_cast<cudaEvent_t>(ev[i]), 0);
        if (r == cudaSuccess) return Status::Ok();
        return Status::Err(ErrorCode::BackendError,
                           std::string("muse_glimmer prefill overlap: cudaStreamWaitEvent: ") + cudaGetErrorString(r));
#else
        (void)i;
        (void)on;
        return Status::Err(ErrorCode::Unsupported, "muse_glimmer prefill overlap: built without the CUDA runtime");
#endif
    }
};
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
    // Wave G8a: the SpecStep plan rides inside the command (ONE control round trip per step instead of command + plan
    // broadcast); zero for every other kind. Covered by the checksum.
    TpSpecWire plan;
    uint64_t   checksum;
};
static_assert(offsetof(TpCmd, plan) == 40 && offsetof(TpCmd, checksum) == 184, "TpCmd layout");
static_assert(std::is_trivially_copyable_v<TpCmd> && sizeof(TpCmd) == 192, "TpCmd is a padding-free 192 B POD");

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

// DFlash-2 drafter location: --dflash-model (SpecConfig::dflash_model_path), else STATOR_MG_DFLASH_DIR, else
// "<bundle dir>/Muse-Glimmer-1.5-30B-NVFP4-assistant" or the same name next to the bundle directory.
Status df_resolve_path(const EngineConfig& c, const BundleInfo& info, std::string* out) {
    namespace fs = std::filesystem;
    std::error_code          ec;
    std::vector<std::string> cand;
    if (!c.spec.dflash_model_path.empty()) {
        cand.push_back(c.spec.dflash_model_path);
    } else {
        if (const char* e = std::getenv(kMgDfDirEnv); e != nullptr && e[0] != '\0') cand.emplace_back(e);
        const fs::path bp(info.path.empty() ? c.model_path : info.path);
        const fs::path bd = fs::is_directory(bp, ec) ? bp : bp.parent_path();
        if (!bd.empty()) {
            cand.push_back((bd / kMgDfDefaultDirName).string());
            cand.push_back((bd.parent_path() / kMgDfDefaultDirName).string());
        }
    }
    for (const std::string& p : cand) {
        if (fs::exists(p, ec)) {
            *out = p;
            return Status::Ok();
        }
    }
    return Status::Err(ErrorCode::InvalidArgument,
                       "muse_glimmer dflash: drafter not found (pass --dflash-model <dir> or set STATOR_MG_DFLASH_DIR)");
}

// Parses the drafter's config.json (directory, or the directory of a *.safetensors path).
Status df_read_config(const std::string& path, MgDFlashConfig* out) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path  p(path);
    const fs::path  cfgp = fs::is_directory(p, ec) ? p / "config.json" : p.parent_path() / "config.json";
    std::ifstream   f(cfgp, std::ios::binary);
    if (!f) return Status::Err(ErrorCode::IoError, "muse_glimmer dflash: cannot open " + cfgp.string());
    const std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    return mg_df_detail::parse_config_json(text, out);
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
    std::unique_ptr<MgDFlashDrafter>   df;    // DFlash-2 drafter (SpecMode::DFlash); destroyed before comm / stream / dev
    PrefillOverlap                     ovl;   // prefill_overlap / commit_overlap aux stream + events; destroyed before df /
                                              // comm / stream / dev
    std::unique_ptr<MgSwaRingPool>        rings;
    std::vector<std::unique_ptr<MgSlotState>> slots;
    std::vector<uint8_t>                  slot_busy;
    std::unique_ptr<MgStateCodec>               codec;
    armature::cache::RecurrentPrefixCache       prefix_cache;
    bool                                        prefix_cache_on   = false;
    bool                                        async_snap_on     = true;
    uint32_t                                    prefix_min_tokens = kMgDefaultPrefixMinTokens;
    CudaBuffer                                  snap_stage;  // reusable pinned/aligned D2H staging buffer
    void*                                       snap_ev           = nullptr;  // cudaEvent_t (cudaEventDisableTiming)
    std::shared_ptr<const std::vector<int32_t>> inflight_snap_ids;
    MgSnapWorker                                snap_worker;  // declared after snap_stage/prefix_cache -> stops first

    ~Impl() { snap_shutdown(); }

    void snap_wait_idle() noexcept {
        if (!async_snap_on) return;
        snap_worker.wait_idle();
        inflight_snap_ids.reset();
    }

    void snap_shutdown() noexcept {
        snap_worker.stop();
        inflight_snap_ids.reset();
#if STATOR_HAS_CUDA
        if (snap_ev != nullptr) {
            (void)cudaEventDestroy(static_cast<cudaEvent_t>(snap_ev));
            snap_ev = nullptr;
        }
#endif
        snap_stage = CudaBuffer{};
    }

    bool     tp = false;
    uint32_t W = 1, rank = 0;
    uint32_t D = 0, V = 0, Vl = 0, L = 0, Hql = 0, Hkvl = 0, QDl = 0, KDl = 0, Il = 0;
    int32_t  vlo = 0;
    uint32_t cap = 0, win = 0, pt = 0, max_blocks = 0;
    uint32_t chunk_rows = 0, Rmax = 0;
    float    sm_scale = 0.0f;
    DType    odt = DType::BF16;  // o_proj / down_proj output dtype (F32 only at TP = 2 with STATOR_NO_MG_BF16_AR=1)
    uint64_t scratch_bytes = 0, slot_bytes = 0, paged_bytes = 0, gemm_scratch_bytes = 0;
    bool     graphs_on = false, taps_on = false, rope_any = false;
    // Campaign 2 Round 1 (latched in create()). tap_clip_first: chunk rows below it skip the tap export (set only
    // around a run_rows prefill chunk, 0 everywhere else).
    bool     c2r1_swa_bm192 = false, c2r1_tap_clip = false;
    // Campaign 2 Round 2 (latched in create(); default ON, see mg_c2r2_helpers.hpp for the kill switches).
    bool     c2r2_burst_drain  = false;  // !strict: prefill a whole burst at the full chunk before its first decode step
    bool     c2r2_batch_z      = false;  // w12_batch_tree: per-slot tree kernels as ONE launch per layer
    bool     c2r2_async_commit = false;  // w12_batch_tree && commit_overlap: batch KV commit on the aux stream
    uint32_t tap_clip_first = 0;
    // Exact-pass linears (decode R = 1, verify R = 2..16, strict prefill, heads): W4A16 warp MMA unless
    // strict_rows_exact or STATOR_NO_MG_W4A16_MMA=1. Fixed at init => every R takes the same kernel (G1 off == on).
    bool     w4a16_mma = false;
    // Wave A / B routing (latched ONCE in create(), before init_scratch; see the file header):
    bool     prefill_legacy   = false;  // STATOR_NO_MG_MXF4_PREFILL=1: mg_nvfp4_gemm_prefill (pre-Wave-A path)
    bool     mxf4_prefill     = false;  // MXF4 W4A4 prefill GEMM (!prefill_legacy && sm_120+ && !strict)
    uint32_t mxf4_terms       = kMgMxf4EngineDefaultTerms;  // STATOR_MG_MXF4_TERMS=1|2 (default 1 since Wave E-C)
    bool     gqa_prefill_attn = false;  // GQA-grouped flash prefill attention (!STATOR_NO_MG_GQA_PREFILL_ATTN)
    bool     decode_fused     = false;  // w4a16_mma && !STATOR_NO_MG_DECODE_FUSED
    bool     fused_lmhead     = false;  // w4a16_mma && !STATOR_NO_MG_FUSED_LMHEAD
    bool     bf16_ar          = false;  // tp && !STATOR_NO_MG_BF16_AR
    // Wave C routing (latched ONCE in create(), before init_scratch; see the file header):
    bool     prefill_fused_quant = false;  // mxf4_prefill && !STATOR_NO_MG_PREFILL_FUSED_QUANT
    bool     lmhead_r1_gemv      = false;  // w4a16_mma && !STATOR_NO_MG_LMHEAD_R1_GEMV: R = 1 greedy head on the GEMV
    bool     tree_verify         = false;  // df_on && w4a16_mma && !STATOR_NO_MG_TREE_VERIFY
    bool     profile_on          = false;  // STATOR_MG_PROFILE=1
    // Wave D routing (latched ONCE in create(); see the file header; cross-checked by tp_check_peer):
    bool     roce_fuse           = false;  // tp && bf16_ar && !STATOR_NO_MG_ROCE_FUSE: fused AR + res + norms (exact)
    bool     smart_tree          = false;  // tree_verify && drafter best-first tree (opt-in STATOR_MG_SMART_TREE=1)
    bool     prefill_overlap     = false;  // tp && !STATOR_NO_MG_PREFILL_OVERLAP (+ CUDA, ring_cap >= window, aux ok)
    // Wave F routing (latched ONCE in create(); see the file header; cross-checked by tp_check_peer word 9):
    bool     tree_attn_mma       = false;  // !strict && !STATOR_NO_MG_TREE_ATTN_MMA && Hq_l / Hkv_l == 16 (exact + tree)
    bool     verify_mxf4         = false;  // !strict && !STATOR_NO_MG_VERIFY_MXF4 && sm_120+: W4A4 exact / tree GEMMs
    uint32_t verify_mxf4_terms   = kn::kMgVerifyMxf4DefaultTerms;  // STATOR_MG_VERIFY_MXF4_TERMS=1|2 (default 2)
    bool     hybrid_tree         = false;  // tree_verify && !smart_tree && STATOR_MG_HYBRID_TREE=1 (kill switch wins)
    bool     commit_overlap      = false;  // df_on && CUDA && !STATOR_NO_MG_COMMIT_OVERLAP (+ aux stream ok)
    // Wave G2a routing (latched ONCE in create() after verify_mxf4; cross-checked by tp_check_peer word 9 bit 20):
    bool     roce_quant_fuse     = false;  // roce_fuse && verify_mxf4 (Wave G10 default ON; =0 / NO_ disables)
    // Wave G2b routing (latched ONCE in create(); cross-checked by tp_check_peer word 9 bits 21 / 22):
    bool     fp8_ar              = false;  // roce_fuse && STATOR_MG_FP8_AR=1 && !STATOR_NO_MG_FP8_AR
    bool     hybrid_w4a16_guq    = false;  // verify_mxf4 && STATOR_MG_HYBRID_W4A16_GUQ=1 (kill switch wins)
    // Wave G8b routing (latched ONCE in create(); cross-checked by tp_check_peer word 9 bit 26):
    bool     hybrid_w4a16_q_only = false;  // verify_mxf4 && STATOR_MG_HYBRID_W4A16_Q_ONLY=1 (G2b kill switch wins)
    // Wave G11 routing (latched ONCE in create(); cross-checked by tp_check_peer word 9 bits 27 / 28):
    bool     g11_quant_pad       = false;  // verify_mxf4 && !STATOR_NO_MG_G11_QUANT_PAD: rows_zero = round_up(R, 64)
    bool     g11_head_quant_fuse = false;  // verify_mxf4 && !STATOR_NO_MG_G11_HEAD_QUANT_FUSE: fuse last AR quant -> head
    // Wave G12 / G13 routing (latched ONCE in create(); cross-checked by tp_check_peer word 10 bits 12..16):
    bool                g12_prefill_qkvg           = false;  // mxf4_prefill && STATOR_MG_G12_PREFILL_QKVG && !NO_
    bool                g12_prefill_gate_up        = false;  // mxf4_prefill && STATOR_MG_G12_PREFILL_GATE_UP && !NO_
    bool                g12_prefill_attn_fast      = false;  // !strict && gqa_prefill_attn && !STATOR_NO_MG_G12_PREFILL_ATTN_FAST
    bool                w10_quant_opt              = false;  // !STATOR_NO_MG_W10_QUANT_OPT (same bits either way)
    bool                w10_rope_rows              = false;  // !STATOR_NO_MG_W10_ROPE_FUSE (same bits either way)
    bool                g12_prefill_attn_gate_fuse = false;  // g12_prefill_attn_fast && !STATOR_NO_MG_G12_PREFILL_ATTN_GATE_FUSE
    bool                g13_adaptive_r16           = false;  // adaptive_tree32 && STATOR_MG_G13_ADAPTIVE_R16 && !NO_
    // Wave 12 opt-in routing (latched ONCE in create(); cross-checked by tp_check_peer word 9 bits 29..31; default OFF):
    bool                w12_batch_tree             = false;  // !tp && tree_verify && STATOR_MG_W12_BATCH_TREE && !NO_
    bool                w12_prefill_first_tok      = false;  // STATOR_MG_W12_PREFILL_FIRST_TOK && !NO_
    bool                w12_fused_gate_up_bm128    = false;  // mxf4_prefill && STATOR_MG_W12_FUSED_GATE_UP_BM128 && !NO_
    // Round 1 routing (latched ONCE in create(); cross-checked by tp_check_peer word 11; default ON, kill switches):
    bool                r1_attn_reuse              = false;  // g12_prefill_attn_fast && !STATOR_NO_MG_R1_ATTN_REUSE
    bool                r1_qkvg_bm128              = false;  // mxf4_prefill && !STATOR_NO_MG_R1_QKVG_BM128
    bool                r1_morph                   = false;  // !tp && df && !STATOR_NO_MG_R1_MORPH_SPEC
    uint32_t            r1_tail_absorb             = 0;      // extra rows a chunk may take (R2: <= 128; R1 rollback: <= 64; 0 = off)
    // Round 2 routing (latched ONCE in create(); cross-checked by tp_check_peer word 11; default ON, kill switches):
    bool                r2_busy_chunk              = false;  // !strict && !STATOR_NO_MG_R2_BUSY_CHUNK
    uint32_t            busy_chunk_rows            = 0;      // effective prefill chunk while decoding_count > 0 (C2R2: cfg.busy_chunk)
    bool                r2_batch_draft             = false;  // w12_batch_tree && !STATOR_NO_MG_R2_BATCH_DRAFT
    bool                r2_multi_graft             = false;  // r1_morph && !STATOR_NO_MG_R2_MULTI_GRAFT
    bool                r2_tail128                 = false;  // !STATOR_NO_MG_R1_TAIL_ABSORB && !STATOR_NO_MG_R2_TAIL128
    // Round 3 routing (latched ONCE in create(); cross-checked by tp_check_peer word 11):
    bool                r3_reg_norm_quant          = false;  // prefill_fused_quant && !strict && !STATOR_NO_MG_R3_REG_NORM_QUANT
    bool                r3_l2_strip                = false;  // w12_fused_gate_up_bm128 && !strict && STATOR_MG_R3_L2_STRIP && !NO_
    bool                r3_morph_curve             = false;  // r1_morph && STATOR_MG_R3_MORPH_CURVE && !STATOR_NO_MG_R3_MORPH_CURVE
    MgAdaptiveBudgetCfg adap_budget_cfg{};                   // STATOR_MG_G13_R16_MS / STATOR_MG_G13_R32_MS (defaults 49/54)
    // Wave G5b routing (latched ONCE in create(); cross-checked by tp_check_peer word 9 bits 23 / 24):
    bool     comb31_v2           = false;  // tree_verify && mg_comb31_v2_latched() (=> MgTreeBuildOptions::comb31_v2)
    bool     hybrid_tree_v2      = false;  // tree_verify && !smart_tree && STATOR_MG_HYBRID_TREE_V2=1 (kill switch wins)
    // Wave G6b routing (latched ONCE in create(); cross-checked by tp_check_peer word 9 bit 25):
    bool     adaptive_tree32     = false;  // tree_verify && !smart_tree (Wave G10 default ON; =0 / NO_ disables)
    // Wave G7b (latched ONCE in create() iff adaptive_tree32, else defaults; cross-checked by tp_check_peer word 10):
    MgAdaptiveTreeParams adap{};  // => MgTreeBuildOptions::adaptive of every adaptive32 build
    uint32_t tree_nodes          = kTreeRows;  // tree node budget (STATOR_MG_TREE_NODES, [1, 64]; buffers keep kTreeRows)
    uint32_t xrows               = kRows;  // exact-pass row capacity: kTreeRows with tree_verify, else kRows
    uint32_t tree_pin_slot       = 0u;     // next md.tree ring slot (upload_tree; wraps mod kTreePinSlots)
    uint32_t batch_tree_pin_slot = 0u;     // next md.batch_tree ring slot (upload_batch_tree; wraps mod kTreePinSlots)
    uint64_t graph_captures = 0, graph_launches = 0;
    uint64_t batch_tree_steps = 0, batch_tree_slots_total = 0;
    uint32_t batch_tree_graph_captures = 0;
    uint64_t r2_in_batch_morph_slots = 0;
    mutable uint64_t r2_multi_graft_branches = 0;
    uint64_t r2_multi_graft_nodes = 0;
    uint64_t r2_busy_chunk_prefills = 0;
    uint64_t r2_busy_chunk_batched_prefills = 0;
    uint64_t r2_tail128_absorbs = 0;
    uint64_t c2r2_burst_drain_prefills = 0, c2r2_async_commits = 0;
    // STATOR_MG_PROFILE accumulators (ms; reset after every summary line).
    struct Prof {
        uint64_t steps = 0, tree_steps = 0, batch_tree_steps = 0, smart_steps = 0, hybrid_steps = 0, chain_steps = 0,
                 tokens = 0, drafts = 0, accepted = 0;
        // Wave G7b: non-chain64 tree steps: sums of tree.n_nodes / tree.k; adaptive32 steps with >= 1 graft node.
        uint64_t tree_nodes_sum = 0, tree_k_sum = 0, graft_steps = 0;
        double   draft = 0.0, verify = 0.0, commit = 0.0, ingest = 0.0;
    } prof;
    // Round 2 per-phase prefill timing breakdown (active only under STATOR_MG_PROFILE=1).
    struct PrefillProf {
        double embed         = 0.0;
        double qkvg_gemm     = 0.0;
        double swa_attn      = 0.0;
        double full_attn     = 0.0;
        double o_proj        = 0.0;
        double mlp_gate_up   = 0.0;
        double mlp_down      = 0.0;
        double norm_quant    = 0.0;
        double dflash_ingest = 0.0;
    } pf_prof;
    bool              pf_prof_active = false;
    Clock::time_point pf_prof_t{};

    Status pf_lap(double* bucket) {
        if (!pf_prof_active) return Status::Ok();
        MGE_TRY(stream->synchronize());
        const Clock::time_point now = Clock::now();
        *bucket += std::chrono::duration<double, std::milli>(now - pf_prof_t).count();
        pf_prof_t = now;
        return Status::Ok();
    }

    // ---- DFlash-2 ------------------------------------------------------------------------------------------------
    bool                df_on = false;      // SpecMode::DFlash
    bool                df_graphs = false;  // spec verify / commit graphs (graphs_on && !STATOR_NO_MG_DFLASH_GRAPHS)
    bool                df_suffix = false;  // --no-dflash-suffix / STATOR_NO_MG_DFLASH_SUFFIX roll the bypass back
    uint32_t            df_k = 0;           // max draft length 1..15
    uint32_t            df_T = 0;           // taps per row
    std::vector<int8_t> df_tap_slot;        // [L] tap index exported after layer l, -1 otherwise
    std::string         df_path;
    std::atomic<bool>   spec_rt{true};      // set_runtime_ab_flags A/B toggle (rank 0 decides; rank 1 follows the plan)

    // ---- device buffers -------------------------------------------------------------------------------------------
    struct Scratch {
        CudaBuffer h, x, q, k, v, g, attn, o, mg, mu, partial, gemm, lt;
        CudaBuffer mxf4;       // MgMxf4Rows scratch: [Rmax, max K] quantized prefill / verify activations
                               // (mxf4_prefill || verify_mxf4; one stream => prefill and exact passes never overlap)
        CudaBuffer lmhead_ws;  // fused / W4A4 lm_head + argmax partials (fused_lmhead || verify_mxf4)
        CudaBuffer logits, am_send, am_recv, lgath, lfull;
        CudaBuffer step, pids, inv_freq, taps;
        CudaBuffer spec_k, spec_v;    // DFlash-2 deferred SWA commit: [num_swa][xrows][KDl] BF16 each
        CudaBuffer spec_fk, spec_fv;  // tree verify deferred paged commit: [num_full][kTreeRows = 64][KDl] BF16 each
        CudaBuffer tree;              // TreeIn (tree_verify)
        CudaBuffer batch_tree;        // BatchTreeIn (w12_batch_tree)
        CudaBuffer lin_tree;          // MgTreeMetaDev: linear causal meta of the exact pass (tree_attn_mma)
    } sc;
    struct Pinned {
        CudaBuffer step, pids, am, logits, sample_out;
        CudaBuffer tree;        // TreeIn staging ring: kTreePinSlots x kTreePinStride (tree_verify)
        CudaBuffer batch_tree;  // BatchTreeIn staging ring: kTreePinSlots x kBatchTreePinStride (w12_batch_tree)
        CudaBuffer lin_tree;    // MgTreeMetaDev staging (tree_attn_mma)
        CudaBuffer dprobs;  // DFlash-2 Mode B one-hot draft distributions [kMaxTokensPerStep - 1][V] F32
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
        MgReqTiming          timing;
        bool                 decoding = false;
        uint32_t             prefill_done = 0;
        uint32_t             prefill_end = 0;  // prompt_len - 1 (default) or prompt_len (prefill_first_tok)
        uint32_t             cached_tokens = 0;
        uint32_t             chunk = 0;
        bool                 exact_prefill = false;
        bool                 prefill_first_tok = false;
        bool                 allow_prefix_cache = true;
        bool                 done = false;
        bool                 cancel_latched = false;
        bool                 events = true;
        bool                 tp_announced = false;
    };
    struct Pending {
        GenerationRequest req;
        TokenCallback     cb;
    };

    // Round 1 MorphSpec state of one slot (TP = 1; touched only under exec_mu).
    struct MorphSlot {
        std::unique_ptr<armature::cache::MorphSpecDrafter> d;
        uint32_t      len        = 0;  // tokens of Active::toks ingested so far (0 => not started for this sequence)
        uint32_t      chain_len  = 0;  // Active::toks size the cached chain was proposed for (0 => none)
        uint32_t      chain_n    = 0;
        double        chain_exp  = 0.0;
        double        neural_ema = kMgNeuralAcceptPrior;  // accepted drafts per DFlash-2 step of this sequence
        int32_t       chain[kMgTreeMaxChain]       = {};
        float         chain_probs[kMgTreeMaxChain] = {};
        MgPendingTaps taps;            // verified rows the drafter has not ingested yet
    };
    mutable std::vector<MorphSlot>                       morph;
    std::shared_ptr<armature::cache::MorphSessionCorpus> morph_corpus;
    MgMorphCost                                          morph_cost{};
    armature::cache::VerifyLatencyCurve                  morph_verify_curve = mg_default_verify_curve();
    armature::cache::DraftLatencyEma                     morph_draft_ema    = mg_default_draft_ema();
    uint32_t                                             morph_share = 1;  // slots a batched tree verify would share
    uint64_t                                             morph_bypass_steps = 0;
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

    // Activation buffers hold Rmax = max(chunk_rows + r1_tail_absorb, xrows) rows; the per-exact-pass buffers (attention
    // partials, argmax records, deferred step K / V) hold xrows = 64 rows when tree verify is on (else 16). The prefill-only GEMM / MXF4
    // scratch exists only when prefill chunks (> 16 rows) run at all.
    Status build_scratch() {
        const uint64_t R = Rmax;
        const uint64_t X = xrows;
        MGE_TRY(alloc(R * D * 2u, &sc.h));
        MGE_TRY(alloc(R * D * 2u, &sc.x));
        MGE_TRY(alloc(R * QDl * 2u, &sc.q));
        MGE_TRY(alloc(R * KDl * 2u, &sc.k));
        MGE_TRY(alloc(R * KDl * 2u, &sc.v));
        MGE_TRY(alloc(R * QDl * 2u, &sc.g));
        MGE_TRY(alloc(R * QDl * 2u, &sc.attn));
        MGE_TRY(alloc(R * D * 4u, &sc.o));  // odt: BF16 (TP = 1 / BF16 AR) or F32 (TP = 2 FP32 AR)
        MGE_TRY(alloc(R * Il * 2u, &sc.mg));
        MGE_TRY(alloc(R * Il * 2u, &sc.mu));
        MGE_TRY(alloc(kn::mg_attn_partial_bytes(xrows, Hql, head_dim), &sc.partial));
        if (chunk_rows > kRows) {
            MGE_TRY(alloc(gemm_scratch_bytes, &sc.gemm));
            MGE_TRY(alloc(kLtWorkspace, &sc.lt));
        }
        // ONE reusable quantized-activation buffer for every prefill projection AND (verify_mxf4) every exact / tree
        // verify W4A4 GEMM: sized for the widest K (q / k / v / gate / mlp gate / up / lm_head read D, o_proj reads QDl,
        // down reads Il), max(Rmax, xrows) rows and kMgMxf4MaxTerms (fits T = 1 too). Prefill chunks and exact passes
        // run on the one main stream, so they never use it concurrently.
        if ((mxf4_prefill && chunk_rows > kRows) || verify_mxf4) {
            const uint32_t mk = std::max<uint32_t>({D, QDl, Il});
            const uint32_t mr = std::max<uint32_t>(Rmax, xrows);
            MGE_TRY(alloc(kn::mg_nvfp4_prefill_mxf4_scratch_bytes(mr, mk, kn::kMgMxf4MaxTerms), &sc.mxf4));
        }
        // Sized for kTreeRows (64): the default `rows` (kMgW4fMaxRows = 32) would make an R = 33..64 tree head fail
        // with InvalidArgument (not Unsupported => no fallback). Shared by the W4A16 fused head and the W4A4 head.
        if (fused_lmhead || verify_mxf4) {
            const uint64_t ws_w4a16 =
                fused_lmhead ? kn::mg_nvfp4_lm_head_argmax_workspace_bytes(w->lm_head.n, kTreeRows) : 0ull;
            const uint64_t ws_w4a4 =
                verify_mxf4 ? kn::mg_verify_mxf4_lm_head_workspace_bytes(w->lm_head.n, kTreeRows) : 0ull;
            MGE_TRY(alloc(std::max<uint64_t>(ws_w4a16, ws_w4a4), &sc.lmhead_ws));
        }
        MGE_TRY(alloc(uint64_t(kRows) * Vl * 4u, &sc.logits));
        MGE_TRY(alloc(X * 8u, &sc.am_send));
        MGE_TRY(alloc(uint64_t(W) * X * 8u, &sc.am_recv));
        if (tp) {
            MGE_TRY(alloc(uint64_t(W) * kRows * Vl * 4u, &sc.lgath));
            MGE_TRY(alloc(uint64_t(kRows) * V * 4u, &sc.lfull));
        }
        MGE_TRY(alloc(sizeof(StepIn), &sc.step));
        MGE_TRY(alloc(R * 4u, &sc.pids));
        MGE_TRY(alloc(uint64_t(head_dim / 2u) * 4u, &sc.inv_freq));
        // Interleaved [Rmax, T * D]; r1_morph appends one kMgPendingTapRows-row area per slot (lazy drafter ingest).
        if (taps_on) MGE_TRY(alloc(uint64_t(df_T) * taps_rows() * D * 2u, &sc.taps));
        if (df_on) {
            MGE_TRY(alloc(uint64_t(mc.num_swa_layers) * X * KDl * 2u, &sc.spec_k));
            MGE_TRY(alloc(uint64_t(mc.num_swa_layers) * X * KDl * 2u, &sc.spec_v));
            MGE_TRY(alloc_pinned(uint64_t(kMaxTokensPerStep - 1u) * V * 4u, &md.dprobs));
        }
        if (tree_verify) {
            MGE_TRY(alloc(uint64_t(mc.num_full_layers) * kTreeRows * KDl * 2u, &sc.spec_fk));
            MGE_TRY(alloc(uint64_t(mc.num_full_layers) * kTreeRows * KDl * 2u, &sc.spec_fv));
            MGE_TRY(alloc(sizeof(TreeIn), &sc.tree));
            MGE_TRY(alloc_pinned(uint64_t(kTreePinSlots) * kTreePinStride, &md.tree));  // ring (upload_tree)
        }
        if (w12_batch_tree) {
            MGE_TRY(alloc(sizeof(BatchTreeIn), &sc.batch_tree));
            MGE_TRY(alloc_pinned(uint64_t(kTreePinSlots) * kBatchTreePinStride, &md.batch_tree));
        }
        if (tree_attn_mma) {  // 256 B-aligned device block (>= the 8 B MgTreeMetaDev alignment)
            MGE_TRY(alloc(sizeof(MgTreeMetaDev), &sc.lin_tree));
            MGE_TRY(alloc_pinned(sizeof(MgTreeMetaDev), &md.lin_tree));
        }
        MGE_TRY(alloc_pinned(sizeof(StepIn), &md.step));
        MGE_TRY(alloc_pinned(R * 4u, &md.pids));
        MGE_TRY(alloc_pinned(uint64_t(W) * X * 8u, &md.am));
        MGE_TRY(alloc_pinned(uint64_t(kRows) * V * 4u, &md.logits));
        MGE_TRY(alloc_pinned(uint64_t(kRows) * 4u, &md.sample_out));
        return Status::Ok();
    }

    uint32_t taps_rows() const noexcept {
        return Rmax + (r1_morph ? std::max<uint32_t>(1u, cfg.max_num_seqs) * kMgPendingTapRows : 0u);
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
    // Rows-exact decode / verify linear [R <= 16, K] -> [R, N]: W4A16 warp MMA or the CUDA-core exact GEMV (w4a16_mma,
    // fixed at init — never a function of R).
    // Tree verify (R = 17..64): ONE dual- / quad-m16 r16 MMA pass when eligible, else rows-exact 16-row chunks of the same
    // dispatch (the CUDA-core GEMV caps at 16 rows) — every row keeps the bits of a 1-row call either way.
    Status gemv(const uint16_t* x, const kn::MgNvfp4Weight& w, void* out, DType out_dt, uint32_t R) {
        if (R <= kRows) return kn::mg_nvfp4_gemv_or_mma(cs(), x, w, out, out_dt, R, w4a16_mma);
        if (w4a16_mma && kn::mg_nvfp4_w4a16_r16_mma_eligible(x, w)) {
            return kn::mg_nvfp4_w4a16_r16_mma(cs(), x, w, out, out_dt, R);
        }
        const uint64_t esz = out_dt == DType::F32 ? 4u : 2u;
        for (uint32_t r0 = 0; r0 < R; r0 += kRows) {
            const uint32_t m = std::min(kRows, R - r0);
            MGE_TRY(kn::mg_nvfp4_gemv_or_mma(cs(), x + uint64_t(r0) * w.k, w,
                                             static_cast<uint8_t*>(out) + uint64_t(r0) * w.n * esz, out_dt, m,
                                             w4a16_mma));
        }
        return Status::Ok();
    }

    // ---- exact passes (R <= 16) ------------------------------------------------------------------------------------
    // Every fused launcher validates on the host before launching and is BITWISE == the r16 MMA calls it replaces;
    // Unsupported (shape / alignment of the weights — never a function of R) falls back to the unfused gemv() calls,
    // which then pick the same kernel per weight as before. decode_fused / fused_lmhead imply w4a16_mma.
    static bool unsupported(const Status& st) noexcept { return st.code == ErrorCode::Unsupported; }

    // Single linear (o_proj / down): stays on mg_nvfp4_w4a16_r16_mma (via gemv) even when decode_fused. GB10 microbench
    // (R = 16): r16 beat mg_nvfp4_w4a16_single_mma on o_proj [6656, 2048] (0.0341 vs 0.0424 ms, 1.24x) and on mlp_down
    // [6656, 9984] (0.1899 vs 0.1969 ms, 1.04x). Both are BITWISE equal, so this is a pure scheduling choice.
    Status exact_linear(const uint16_t* x, const MgNvfp4View& wv, void* out, DType out_dt, uint32_t R) {
        return gemv(x, w4(wv), out, out_dt, R);
    }

    // q | k | v | gate projections of x (ONE launch when decode_fused).
    Status exact_qkvg(const uint16_t* x, const MgLayerWeights& lw, uint16_t* q, uint16_t* k, uint16_t* v, uint16_t* g,
                      uint32_t R) {
        if (decode_fused) {
            const Status st =
                kn::mg_nvfp4_qkvg_w4a16_mma(cs(), x, w4(lw.q), w4(lw.k), w4(lw.v), w4(lw.gate), q, k, v, g, R);
            if (!unsupported(st)) return st;
        }
        MGE_TRY(gemv(x, w4(lw.q), q, DType::BF16, R));
        MGE_TRY(gemv(x, w4(lw.k), k, DType::BF16, R));
        MGE_TRY(gemv(x, w4(lw.v), v, DType::BF16, R));
        return gemv(x, w4(lw.gate), g, DType::BF16, R);
    }

    // silu(mlp_gate(x)) * mlp_up(x) -> mgp (ONE launch, no mgp / mup round trip, when decode_fused).
    Status exact_gate_up(const uint16_t* x, const MgLayerWeights& lw, uint16_t* mgp, uint16_t* mup, uint32_t R) {
        if (decode_fused) {
            const Status st = kn::mg_nvfp4_gate_up_swiglu_w4a16_mma(cs(), x, w4(lw.mlp_gate), w4(lw.mlp_up), mgp, R);
            if (!unsupported(st)) return st;
        }
        MGE_TRY(gemv(x, w4(lw.mlp_gate), mgp, DType::BF16, R));
        MGE_TRY(gemv(x, w4(lw.mlp_up), mup, DType::BF16, R));
        return kn::mg_swiglu_exact(cs(), mgp, mup, mgp, R, Il);
    }

    // ---- prefill chunks (R <= Rmax) ---------------------------------------------------------------------------------
    // One activation operand of the prefill GEMMs: x BF16 [R, k] and (mxf4_prefill) its MXF4 quantization in sc.mxf4,
    // produced ONCE and consumed by every projection reading x. The single scratch is reused by the next prefill_act:
    // safe because every consumer GEMM is enqueued on the same stream before the next quantizer (stream order).
    struct PAct {
        const uint16_t* x = nullptr;
        uint32_t        R = 0;
        kn::MgMxf4Rows  q{};  // q.scratch == nullptr => BF16 cuBLASLt path for every consumer
    };

    Status prefill_act(const uint16_t* x, uint32_t k, uint32_t R, PAct* a) {
        a->x = x;
        a->R = R;
        a->q = kn::MgMxf4Rows{};
        if (!mxf4_prefill || !sc.mxf4.valid()) return Status::Ok();
        const Status st = kn::mg_nvfp4_prefill_mxf4_quant_rows(cs(), x, R, k, mxf4_terms, dptr<void>(sc.mxf4),
                                                               sc.mxf4.size, &a->q);
        if (unsupported(st)) {  // k / alignment not MXF4-eligible: nothing was enqueued
            a->q = kn::MgMxf4Rows{};
            return Status::Ok();
        }
        return st;
    }

    // Fused centered norm + MXF4 quant (prefill_fused_quant): x = bf16(norm(h)) is still written (sc.x feeds the
    // cuBLASLt fallback consumers through a->x) and a->q holds its MXF4 rows — BITWISE == mg_centered_rmsnorm_exact +
    // prefill_act. Unsupported (nothing enqueued) => exactly that unfused pair.
    Status prefill_norm_act(const uint16_t* h, const uint16_t* w_norm, uint16_t* x, uint32_t R, PAct* a, bool need_x) {
        if (prefill_fused_quant && sc.mxf4.valid()) {
            uint16_t* const xo = need_x ? x : nullptr;  // nullptr: a fallback consumer would be rejected, never stale
            a->x = xo;
            a->R = R;
            a->q = kn::MgMxf4Rows{};
            const Status st = kn::mg_centered_rmsnorm_mxf4_quant_rows(cs(), h, w_norm, R, D, mc.rms_norm_eps, mxf4_terms,
                                                                      dptr<void>(sc.mxf4), sc.mxf4.size, &a->q, xo);
            if (!unsupported(st)) return st;
            a->q = kn::MgMxf4Rows{};
        }
        MGE_TRY(kn::mg_centered_rmsnorm_exact(cs(), h, w_norm, x, R, D, mc.rms_norm_eps));
        return prefill_act(x, D, R, a);
    }

    // Row slices of the buffers a prefill microbatch keeps across streams / blocks: residual h, next-norm output x and
    // the AllReduce operand o (odt). Every other activation is consumed on the main stream before the next block.
    uint64_t  o_esz() const noexcept { return odt == DType::F32 ? 4u : 2u; }
    uint16_t* h_rows(uint32_t r0) const noexcept { return dptr<uint16_t>(sc.h, uint64_t(r0) * D * 2u); }
    uint16_t* x_rows(uint32_t r0) const noexcept { return dptr<uint16_t>(sc.x, uint64_t(r0) * D * 2u); }
    void*     o_rows(uint32_t r0) const noexcept { return dptr<void>(sc.o, uint64_t(r0) * D * o_esz()); }

    // Fused elementwise gate + MXF4 quant (prefill_fused_quant, Wave D4): v = attn_gate(a, b) | swiglu(a, b) written IN
    // PLACE to a (cuBLASLt fallback consumers read out->x) and quantized by the same launch — BITWISE ==
    // mg_attn_gate_exact / mg_swiglu_exact + prefill_act. Unsupported (nothing enqueued) => exactly that pair.
    enum class Glu : uint8_t { AttnGate, SwiGlu };
    Status prefill_glu_act(Glu op, uint16_t* a_io, const uint16_t* b, uint32_t k, uint32_t R, PAct* out,
                           bool need_bf16) {
        if (prefill_fused_quant && sc.mxf4.valid()) {
            out->x          = need_bf16 ? a_io : nullptr;
            out->R          = R;
            out->q          = kn::MgMxf4Rows{};
            uint16_t* const bo = need_bf16 ? a_io : nullptr;
            const Status    st =
                op == Glu::AttnGate
                    ? kn::mg_attn_gate_mxf4_quant_rows(cs(), a_io, b, R, k, mxf4_terms, dptr<void>(sc.mxf4), sc.mxf4.size,
                                                       &out->q, bo)
                    : kn::mg_swiglu_mxf4_quant_rows(cs(), a_io, b, R, k, mxf4_terms, dptr<void>(sc.mxf4), sc.mxf4.size,
                                                    &out->q, bo);
            if (!unsupported(st)) return st;
            out->q = kn::MgMxf4Rows{};
            out->x = a_io;
        }
        if (op == Glu::AttnGate) {
            MGE_TRY(kn::mg_attn_gate_exact(cs(), a_io, b, a_io, R, k));
        } else {
            MGE_TRY(kn::mg_swiglu_exact(cs(), a_io, b, a_io, R, k));
        }
        return prefill_act(a_io, k, R, out);
    }

    // Post-sublayer residual + next centered norm + MXF4 quant on the (all-reduced) sc.o rows [r0, r0 + R):
    // h += post_norm(o), x = next_norm(h), a->q = quant(x) — BITWISE == mg_centered_rmsnorm_res_add_exact(next_w) +
    // prefill_act.
    // W10: true when the prefill GEMM of `wv` reads the MXF4 rows only (never the BF16 copy of its activation).
    bool mxf4_reads_only(const MgNvfp4View& wv) const noexcept {
        const kn::MgNvfp4Weight wt = w4(wv);
        return wt.k == D && kn::mg_nvfp4_prefill_mxf4_eligible(wt);
    }
    // Whether the next-norm BF16 copy (sc.x) must be written for q | k | v | gate, resp. mlp gate / up.
    bool qkvg_need_x(const MgLayerWeights& lw) const noexcept {
        return !(w10_quant_opt && mxf4_reads_only(lw.q) && mxf4_reads_only(lw.k) && mxf4_reads_only(lw.v) &&
                 mxf4_reads_only(lw.gate));
    }
    bool gate_up_need_x(const MgLayerWeights& lw) const noexcept {
        return !(w10_quant_opt && mxf4_reads_only(lw.mlp_gate) && mxf4_reads_only(lw.mlp_up));
    }
    Status prefill_res_norm_act(const uint16_t* post_w, const uint16_t* next_w, uint32_t r0, uint32_t R, PAct* a,
                                bool need_x) {
        uint16_t* const h = h_rows(r0);
        uint16_t* const x = x_rows(r0);
        const void*     o = o_rows(r0);
        if (prefill_fused_quant && sc.mxf4.valid()) {
            uint16_t* const xo = need_x ? x : nullptr;
            a->x = xo;
            a->R = R;
            a->q = kn::MgMxf4Rows{};
            const bool   use_reg = r3_reg_norm_quant && R > kTreeRows;
            const Status st = kn::mg_post_norm_res_add_norm_mxf4_quant_rows(
                cs(), o, odt, post_w, h, next_w, R, D, mc.post_norm_eps, mc.rms_norm_eps, true, mxf4_terms,
                dptr<void>(sc.mxf4), sc.mxf4.size, &a->q, xo, 0u, w10_quant_opt, use_reg);
            if (!unsupported(st)) return st;
            a->q = kn::MgMxf4Rows{};
        }
        MGE_TRY(kn::mg_centered_rmsnorm_res_add_exact(cs(), o, odt, post_w, h, R, D, mc.post_norm_eps, next_w, x,
                                                      mc.rms_norm_eps, true));
        return prefill_act(x, D, R, a);
    }

    // out [R, N] = a.x @ W^T: MXF4 W4A4 GEMM when the activation was quantized and W is eligible, else the cached
    // cuBLASLt BF16 GEMM (exact weight dequant; also every GEMM on a pre-sm_120 device);
    // STATOR_NO_MG_MXF4_PREFILL=1 (prefill_legacy) => the legacy mg_nvfp4_gemm_prefill everywhere.
    // Weight precondition of the MXF4 path (not checked on the device): UE4M3 block-scale codes 0x00..0x7E (ModelOpt).
    Status prefill_linear(const PAct& a, const MgNvfp4View& wv, void* out, DType out_dt) {
        const kn::MgNvfp4Weight wt = w4(wv);
        if (prefill_legacy) {
            return kn::mg_nvfp4_gemm_prefill(cs(), dev->cublaslt_handle(), a.x, wt, out, out_dt, a.R,
                                             dptr<uint16_t>(sc.gemm), sc.gemm.size, dptr<void>(sc.lt), sc.lt.size);
        }
        if (a.q.scratch != nullptr && a.q.layout.k == wt.k && kn::mg_nvfp4_prefill_mxf4_eligible(wt)) {
            const Status st = kn::mg_nvfp4_prefill_mxf4_gemm(cs(), a.q, wt, out, out_dt);
            if (!unsupported(st)) return st;
        }
        return kn::mg_nvfp4_prefill_cublaslt_cached(cs(), dev->cublaslt_handle(), a.x, wt, out, out_dt, a.R,
                                                    dptr<uint16_t>(sc.gemm), sc.gemm.size, dptr<void>(sc.lt),
                                                    sc.lt.size);
    }

    // ---- Wave F1: W4A4 verify GEMMs on the exact / tree passes (R <= 64; verify_mxf4) -------------------------------
    // The activation x [R, k] BF16 is quantized ONCE (row-local, T = verify_mxf4_terms) into sc.mxf4 and consumed by
    // every projection reading it before the next quantizer (stream order). a->q.scratch == nullptr (verify_mxf4 off,
    // shape not MXF4-eligible: nothing enqueued) => every consumer takes the W4A16 exact_* call on a->x. Every fallback
    // decision is a function of the weights / shapes only (never of R) => spec off == on (G1) for the GEMMs.
    Status verify_act(const uint16_t* x, uint32_t k, uint32_t R, PAct* a) {
        a->x = x;
        a->R = R;
        a->q = kn::MgMxf4Rows{};
        if (!verify_mxf4 || !sc.mxf4.valid()) return Status::Ok();
        const uint32_t rz = (g11_quant_pad && R <= kn::kMgVerifyMxf4MaxRows) ? ((R + 63u) & ~63u) : 0u;
        const Status st = kn::mg_nvfp4_prefill_mxf4_quant_rows(cs(), x, R, k, verify_mxf4_terms, dptr<void>(sc.mxf4),
                                                               sc.mxf4.size, &a->q, 0u, rz);
        if (unsupported(st)) {
            a->q = kn::MgMxf4Rows{};
            return Status::Ok();
        }
        return st;
    }
    // x = bf16(centered_norm(h)) (always written: fallback consumers / taps) + its quantization — BITWISE ==
    // mg_centered_rmsnorm_exact + verify_act. Unsupported => exactly that unfused pair.
    Status verify_act_from_norm(const uint16_t* h, const uint16_t* w_norm, uint16_t* x, uint32_t R, PAct* a) {
        if (verify_mxf4 && sc.mxf4.valid()) {
            a->x = x;
            a->R = R;
            a->q = kn::MgMxf4Rows{};
            const uint32_t rz = (g11_quant_pad && R <= kn::kMgVerifyMxf4MaxRows) ? ((R + 63u) & ~63u) : 0u;
            const Status st = kn::mg_centered_rmsnorm_mxf4_quant_rows(cs(), h, w_norm, R, D, mc.rms_norm_eps,
                                                                      verify_mxf4_terms, dptr<void>(sc.mxf4),
                                                                      sc.mxf4.size, &a->q, x, rz);
            if (!unsupported(st)) return st;
            a->q = kn::MgMxf4Rows{};
        }
        MGE_TRY(kn::mg_centered_rmsnorm_exact(cs(), h, w_norm, x, R, D, mc.rms_norm_eps));
        return verify_act(x, D, R, a);
    }
    // Layer-0 q | k | v | gate operand: verify_act_from_norm, or (use_w4a16_qkvg(R): exact_qkvg reads only the BF16 x)
    // the norm alone — the same x bits as above, one quantizer launch fewer.
    Status qkvg_act_from_norm(const uint16_t* h, const uint16_t* w_norm, uint16_t* x, uint32_t R, PAct* a) {
        if (!use_w4a16_qkvg(R)) return verify_act_from_norm(h, w_norm, x, R, a);
        a->x = x;
        a->R = R;
        a->q = kn::MgMxf4Rows{};
        return kn::mg_centered_rmsnorm_exact(cs(), h, w_norm, x, R, D, mc.rms_norm_eps);
    }
    bool verify_q_ok(const PAct& a, const kn::MgNvfp4Weight& wt) const noexcept {
        return verify_mxf4 && a.q.scratch != nullptr && a.q.layout.k == wt.k;
    }
    // G2b hybrid: q | k | v | gate and gate_up take W4A16 over the BF16 x at R <= 32 (R = 1 decode included => G1 with
    // R = 2 .. 32 verify); o_proj / mlp_down / lm_head stay W4A4. G8b q-only hybrid: q | k | v | gate only (gate_up
    // stays W4A4; q_only wins over guq for gate_up). Functions of R and latched flags only => identical on both ranks.
    bool use_w4a16_qkvg(uint32_t R) const noexcept {
        return (hybrid_w4a16_guq || hybrid_w4a16_q_only) && R <= kMgHybridW4a16GuqMaxR;
    }
    bool use_w4a16_gate_up(uint32_t R) const noexcept {
        return hybrid_w4a16_guq && !hybrid_w4a16_q_only && R <= kMgHybridW4a16GuqMaxR;
    }
    Status verify_linear(const PAct& a, const MgNvfp4View& wv, void* out, DType out_dt) {
        const kn::MgNvfp4Weight wt = w4(wv);
        if (verify_q_ok(a, wt)) {
            const Status st = kn::mg_verify_mxf4_linear(cs(), a.q, wt, out, out_dt);
            if (!unsupported(st)) return st;
        }
        return exact_linear(a.x, wv, out, out_dt, a.R);
    }
    Status verify_qkvg(const PAct& a, const MgLayerWeights& lw, uint16_t* q, uint16_t* k, uint16_t* v, uint16_t* g) {
        if (use_w4a16_qkvg(a.R)) return exact_qkvg(a.x, lw, q, k, v, g, a.R);
        if (verify_q_ok(a, w4(lw.q))) {
            const Status st = kn::mg_verify_mxf4_qkvg(cs(), a.q, w4(lw.q), w4(lw.k), w4(lw.v), w4(lw.gate), q, k, v, g);
            if (!unsupported(st)) return st;
        }
        return exact_qkvg(a.x, lw, q, k, v, g, a.R);
    }
    // silu(mlp_gate(x)) * mlp_up(x) -> mgp (mup: scratch of the unfused fallback only).
    Status verify_gate_up(const PAct& a, const MgLayerWeights& lw, uint16_t* mgp, uint16_t* mup) {
        if (use_w4a16_gate_up(a.R)) return exact_gate_up(a.x, lw, mgp, mup, a.R);
        if (verify_q_ok(a, w4(lw.mlp_gate))) {
            const Status st = kn::mg_verify_mxf4_gate_up_swiglu(cs(), a.q, w4(lw.mlp_gate), w4(lw.mlp_up), mgp);
            if (!unsupported(st)) return st;
        }
        return exact_gate_up(a.x, lw, mgp, mup, a.R);
    }

    // ---- Wave F2: MMA tree attention on the exact passes (tree_attn_mma) ---------------------------------------------
    // Linear causal tree meta of the current exact pass (staged by upload_step; fixed device address => graph replay ==
    // eager): hist_len = pos0, node r at pos0 + r with ancestors 0 .. r. The MMA kernel then reads keys < pos0 from the
    // ring / pool and keys >= pos0 from the step K / V (k_step / v_step), with the output gate fused.
    const MgTreeMetaDev* lin_meta() const noexcept { return dptr<const MgTreeMetaDev>(sc.lin_tree); }
    static void fill_lin_meta(MgTreeMetaDev* m, uint32_t R, uint32_t pos0) noexcept {
        std::memset(m, 0, sizeof(MgTreeMetaDev));
        m->hist_len = static_cast<int32_t>(pos0);
        m->n_nodes  = static_cast<int32_t>(R);
        m->n_commit = 0;
        for (uint32_t r = 0; r < kMgTreeMaxNodes; ++r) {
            const bool live     = r < R;
            m->ancestor_mask[r] = live ? (r < 63u ? ((1ull << (r + 1u)) - 1ull) : ~0ull) : 0ull;
            m->node_pos[r]      = live ? static_cast<int32_t>(pos0 + r) : -1;
            m->commit_nodes[r]  = -1;
            m->ids[r]           = -1;
        }
    }

    // Sum of the TP partials in sc.o ([R, D], odt): BF16 AllReduce (default) or FP32 (STATOR_NO_MG_BF16_AR=1).
    Status allreduce_o(uint32_t R) {
        if (!tp) return Status::Ok();
        if (bf16_ar) return comm->all_reduce_bf16(sc.o.view(0, uint64_t(R) * D * 2u), size_t(R) * D, *stream);
        return comm->all_reduce_f32(sc.o.view(0, uint64_t(R) * D * 4u), size_t(R) * D, *stream);
    }
    // Same over sc.o rows [r0, r0 + n) on `on` (prefill overlap: the aux stream).
    Status allreduce_o_rows(uint32_t r0, uint32_t n, CudaStream& on) {
        const uint64_t off = uint64_t(r0) * D * o_esz();
        const uint64_t nb  = uint64_t(n) * D * o_esz();
        if (bf16_ar) return comm->all_reduce_bf16(sc.o.view(off, nb), size_t(n) * D, on);
        return comm->all_reduce_f32(sc.o.view(off, nb), size_t(n) * D, on);
    }

    // Exact passes (decode / linear verify / tree verify): sum of the TP partials in sc.o, then h += post_norm(o) and
    // x = next_norm(h) (centered post norm; next norm centered or — final norm — standard). roce_fuse (Wave D1): ONE
    // fused collective, bitwise == the unfused pair; y_discard is safe because nothing reads sc.o afterwards (the next
    // o_proj / down overwrites it). Unsupported (rollback / d_model / staging slot — decided identically on both ranks
    // before anything is rung) => allreduce_o + mg_centered_rmsnorm_res_add_exact.
    // out_act != nullptr (Wave G2a): *out_act = verify_act(sc.x) of the next-norm output on EVERY path. roce_quant_fuse:
    // the collective writes those MXF4 rows itself (sc.mxf4, layout == mg_nvfp4_prefill_mxf4_layout(R, D, T), which
    // check_rows of the verify GEMMs re-derives) — bitwise == D1 + verify_act. x_discard (caller-proven: every consumer
    // weight W4A4-eligible, see w4a4_sure) skips the sc.x write. Unsupported (CC < 12 / host build: identical on both
    // ranks since verify_mxf4 is cross-checked; returned before anything is rung) => the plain D1 call + verify_act.
    // fp8_ar (G2b): every D1 attempt sets rn.fp8_ar; Unsupported => the same attempt again with plain BF16 first.
    // want_w4a16 (G2b / G8b hybrid; the caller passes use_w4a16_gate_up(R) for the pre-FF norm feeding gate_up and
    // use_w4a16_qkvg(R) for the next input norm feeding q | k | v | gate, which then read the BF16 sc.x): no MXF4
    // output, x_discard ignored (sc.x MUST be written), no verify_act — *out_act = {sc.x, R, {}}.
    Status allreduce_o_res_norm(uint32_t R, const BufferView& post_w, const BufferView& next_w, bool next_centered,
                                bool y_discard = true, PAct* out_act = nullptr, bool x_discard = false,
                                bool want_w4a16 = false) {
        const bool guq  = out_act != nullptr && want_w4a16;
        bool       done = false;
        if (roce_fuse) {
            const uint64_t    nb = uint64_t(R) * D * 2u;
            CollectiveResNorm rn{};
            rn.post_w        = post_w;
            rn.h_inout       = sc.h.view(0, nb);
            rn.next_w        = next_w;
            rn.x_out         = sc.x.view(0, nb);
            rn.rows          = R;
            rn.d_model       = D;
            rn.post_eps      = mc.post_norm_eps;
            rn.next_eps      = mc.rms_norm_eps;
            rn.post_centered = true;
            rn.next_centered = next_centered;
            rn.y_discard     = y_discard;
            rn.fp8_ar        = fp8_ar;
            // One D1 attempt; fp8_ar Unsupported => the same attempt with the plain BF16 all-reduce.
            const auto res_norm = [&]() -> Status {
                Status st = comm->all_reduce_bf16_res_norm(sc.o.view(0, nb), rn, *stream);
                if (unsupported(st) && rn.fp8_ar) {
                    rn.fp8_ar = false;
                    st        = comm->all_reduce_bf16_res_norm(sc.o.view(0, nb), rn, *stream);
                }
                return st;
            };
            kn::MgMxf4Rows q{};
            if (out_act != nullptr && !guq && roce_quant_fuse && fused_mxf4_out(R, &rn.mxf4, &q)) {
                rn.x_discard    = x_discard;
                const Status st = res_norm();
                if (!unsupported(st)) {
                    MGE_TRY(st);
                    out_act->x = dptr<const uint16_t>(sc.x);
                    out_act->R = R;
                    out_act->q = q;
                    return Status::Ok();
                }
                rn.mxf4      = CollectiveMxf4Out{};  // x_discard without mxf4 is InvalidArgument: clear both
                rn.x_discard = false;
                rn.fp8_ar    = fp8_ar;  // an mxf4-caused Unsupported must not drop FP8 for the plain call
            }
            const Status st = res_norm();
            if (!unsupported(st)) {
                MGE_TRY(st);
                done = true;
            }
        }
        if (!done) {
            MGE_TRY(allreduce_o(R));
            MGE_TRY(kn::mg_centered_rmsnorm_res_add_exact(cs(), dptr<const void>(sc.o), odt,
                                                          post_w.dev_ptr<const uint16_t>(), dptr<uint16_t>(sc.h), R, D,
                                                          mc.post_norm_eps, next_w.dev_ptr<const uint16_t>(),
                                                          dptr<uint16_t>(sc.x), mc.rms_norm_eps, next_centered));
        }
        if (guq) {
            out_act->x = dptr<const uint16_t>(sc.x);
            out_act->R = R;
            out_act->q = kn::MgMxf4Rows{};
            return Status::Ok();
        }
        if (out_act != nullptr) return verify_act(dptr<const uint16_t>(sc.x), D, R, out_act);
        return Status::Ok();
    }
    // MXF4 output of the fused collective over sc.mxf4 in EXACTLY the verify quantizer's layout (*q: the matching
    // MgMxf4Rows view). false (a function of R / D / T / buffer sizes only => identical on both ranks) => no fuse.
    bool fused_mxf4_out(uint32_t R, CollectiveMxf4Out* mo, kn::MgMxf4Rows* q) const noexcept {
        if (!verify_mxf4 || !sc.mxf4.valid() || R == 0u || R > kn::kMgVerifyMxf4MaxRows) return false;
        const kn::MgMxf4Layout l = kn::mg_nvfp4_prefill_mxf4_layout(R, D, verify_mxf4_terms);
        if (!kn::mg_mxf4_norm_quant_k_ok(D) || l.terms != verify_mxf4_terms || l.total > sc.mxf4.size ||
            l.q_row_bytes % 16u != 0u || uint64_t(l.q_row_bytes) < uint64_t(l.terms) * (D / 2u) ||
            l.s_term_bytes % 4u != 0u || l.s_kt_bytes < uint64_t(l.terms) * l.s_term_bytes ||
            l.rows_padded % kn::kMgMxf4RowAlign != 0u || l.rows_padded < R)
            return false;
        uint8_t* const base = dptr<uint8_t>(sc.mxf4);
        mo->q_out         = base + l.q_off;
        mo->s_out         = reinterpret_cast<uint32_t*>(base + l.s_off);
        mo->row_scale_out = reinterpret_cast<float*>(base + l.r_off);
        mo->q_row_bytes   = l.q_row_bytes;
        mo->s_term_bytes  = l.s_term_bytes;
        mo->s_kt_bytes    = l.s_kt_bytes;
        mo->rows_padded   = l.rows_padded;
        mo->terms         = l.terms;
        // Wave G10b: zero-fill only rows [R, round_up(R, 64)) (<= rows_padded: R <= 64 <= 128 <= rows_padded). The
        // ONLY consumers of *q are the W4A4 verify GEMMs (verify_qkvg / verify_gate_up; their fallbacks read the BF16
        // x, the lm_head and prefill quantize their own rows), and mg_verify_mxf4_kernel reads, for BM =
        // mg_verify_mxf4_bm(R) in {16, 32, 64} <= round_up(R, 64): q rows [0, BM) (warp ring: gid + 8 h + 16 mt;
        // CTA ring: the BM-row A loader), scale words of 64-row slot block 0 only (warp ring: rows < BM; CTA ring:
        // the whole 64-word block) and row_scale[r] only for r < R. So every byte it reads is identical to the
        // full rows_padded zero-fill; rows >= 64 are never read.
        mo->rows_zero     = (R + 63u) & ~63u;
        q->scratch        = base;
        q->layout         = l;
        return true;
    }
    // x_discard safety: the W4A4 verify GEMM of every weight consuming the fused-quantized x is certain to run (shape /
    // alignment eligible, k == D == the activation's k), so its W4A16 fallback over sc.x never does.
    bool w4a4_sure(const MgNvfp4View& wv) const noexcept {
        const kn::MgNvfp4Weight wt = w4(wv);
        return verify_mxf4 && wt.k == D && kn::mg_nvfp4_prefill_mxf4_eligible(wt);
    }
    bool gate_up_w4a4_sure(const MgLayerWeights& lw) const noexcept {
        return w4a4_sure(lw.mlp_gate) && w4a4_sure(lw.mlp_up) && w4(lw.mlp_gate).n == w4(lw.mlp_up).n;
    }
    bool qkvg_w4a4_sure(const MgLayerWeights& lw) const noexcept {
        return w4a4_sure(lw.q) && w4a4_sure(lw.k) && w4a4_sure(lw.v) && w4a4_sure(lw.gate);
    }

    // DFlash-2 tap export: post-layer residual h of the drafter's tap layers -> sc.taps[r, t * D + c] (the fc input
    // column order), rows [r0, r0 + R) of the pass. No-op while spec is off.
    Status tap_hook(uint32_t l, uint32_t R, uint32_t r0 = 0) {
        if (!taps_on || !sc.taps.valid() || l >= df_tap_slot.size() || df_tap_slot[l] < 0) return Status::Ok();
        const MgTapSpan sp = mg_c2r1_tap_span(r0, R, tap_clip_first);
        if (sp.rows == 0u) return Status::Ok();
        return kn::mg_df_capture_tap_exact(cs(), h_rows(sp.r0), dptr<uint16_t>(sc.taps, uint64_t(sp.r0) * df_T * D * 2u),
                                           sp.rows, D,
                                           static_cast<uint32_t>(df_tap_slot[l]), df_T);
    }

    // Deferred-commit step K / V of SWA layer `si` (spec verify): [xrows, KDl] BF16.
    uint16_t* spec_kv(uint32_t which, uint32_t si) const noexcept {
        return dptr<uint16_t>(which == 0u ? sc.spec_k : sc.spec_v, uint64_t(si) * xrows * KDl * 2u);
    }
    // Deferred-commit step K / V of Full layer `fi` (tree verify): [kTreeRows = 64, KDl] BF16.
    uint16_t* spec_fkv(uint32_t which, uint32_t fi) const noexcept {
        return dptr<uint16_t>(which == 0u ? sc.spec_fk : sc.spec_fv, uint64_t(fi) * kTreeRows * KDl * 2u);
    }

    // ---- prefill chunk blocks (rows [r0, r0 + n) of the chunk at positions pos0 + r0 ..; main stream) --------------
    // Attention block: q | k | v | gate of ax -> QK norm + RoPE -> KV write / attention (Full: pool write BEFORE the
    // attention; SWA: ring write AFTER it) -> fused attn gate + quant -> o_proj into sc.o rows [r0, r0 + n).
    Status prefill_attn_block(uint32_t slot, uint32_t l, uint32_t r0, uint32_t n, int32_t pos0, const PAct& ax) {
        const cudaStream_t    s   = cs();
        const MgLayerWeights& lw  = w->layers[l];
        const int32_t         p0  = pos0 + static_cast<int32_t>(r0);
        uint16_t* const       q   = dptr<uint16_t>(sc.q);
        uint16_t* const       k   = dptr<uint16_t>(sc.k);
        uint16_t* const       v   = dptr<uint16_t>(sc.v);
        uint16_t* const       g   = dptr<uint16_t>(sc.g);
        uint16_t* const       at  = dptr<uint16_t>(sc.attn);
        const float*          inv = rope_any ? dptr<const float>(sc.inv_freq) : nullptr;
        bool qkvg_done = false;
        if (r1_qkvg_bm128 && ax.q.scratch != nullptr && ax.q.layout.k == D) {
            const Status qst = kn::mg_nvfp4_prefill_mxf4_qkvg_bm128(s, ax.q, w4(lw.q), w4(lw.k), w4(lw.v), w4(lw.gate),
                                                                    q, k, v, g);
            if (!unsupported(qst)) {
                MGE_TRY(qst);
                qkvg_done = true;
            }
        }
        if (!qkvg_done && g12_prefill_qkvg && ax.q.scratch != nullptr && ax.q.layout.k == D) {
            const Status qst = kn::mg_nvfp4_prefill_mxf4_qkvg(s, ax.q, w4(lw.q), w4(lw.k), w4(lw.v), w4(lw.gate), q, k,
                                                              v, g);
            if (!unsupported(qst)) {
                MGE_TRY(qst);
                qkvg_done = true;
            }
        }
        if (!qkvg_done) {
            MGE_TRY(prefill_linear(ax, lw.q, q, DType::BF16));
            MGE_TRY(prefill_linear(ax, lw.k, k, DType::BF16));
            MGE_TRY(prefill_linear(ax, lw.v, v, DType::BF16));
            MGE_TRY(prefill_linear(ax, lw.gate, g, DType::BF16));
        }
        MGE_TRY(pf_lap(&pf_prof.qkvg_gemm));
        const bool rope = mc.uses_rope(l);
        const auto qk_norm = w10_rope_rows ? &kn::mg_qk_norm_rope_rows_exact : &kn::mg_qk_norm_rope_exact;
        MGE_TRY(qk_norm(s, q, k, q, k, rope ? inv : nullptr, n, Hql, Hkvl, head_dim, nullptr, p0, rope,
                        mc.qk_scale_factor, 1.0f, mc.rms_norm_eps));
        MGE_TRY(pf_lap(&pf_prof.norm_quant));
        bool attn_gated = false;
        if (mc.is_full(l)) {
            const kn::MgPagedKv kv = paged(static_cast<uint32_t>(mc.full_index[l]), slot);
            MGE_TRY(kn::mg_paged_kv_write_exact(s, k, v, kv, n, Hkvl, head_dim, nullptr, p0));
            bool attn_done = false;
            if (g12_prefill_attn_fast) {
                const uint16_t* gp  = g12_prefill_attn_gate_fuse ? g : nullptr;
                const Status    ast = kn::mg_prefill_full_attn_gqa_mma(s, q, kv, at, n, p0, Hql, Hkvl, head_dim,
                                                                       sm_scale, gp, r1_attn_reuse);
                if (!unsupported(ast)) {
                    MGE_TRY(ast);
                    attn_done  = true;
                    attn_gated = gp != nullptr;
                }
            }
            if (!attn_done) {
                MGE_TRY(kn::mg_prefill_full_attn_or_gqa(s, q, kv, at, n, p0, Hql, Hkvl, head_dim, gqa_prefill_attn,
                                                        sm_scale));
            }
            MGE_TRY(pf_lap(&pf_prof.full_attn));
        } else {
            const MgSlotState& st = *slots[slot];
            const uint32_t     si = static_cast<uint32_t>(mc.swa_index[l]);
            uint16_t*          kr = st.plane(si, 0).dev_ptr<uint16_t>();
            uint16_t*          vr = st.plane(si, 1).dev_ptr<uint16_t>();
            bool attn_done = false;
            if (g12_prefill_attn_fast) {
                const uint16_t* gp  = g12_prefill_attn_gate_fuse ? g : nullptr;
                const Status    ast = kn::mg_prefill_swa_attn_gqa_mma(s, q, k, v, kr, vr, at, n, p0, Hql, Hkvl,
                                                                      head_dim, cap, win, sm_scale, gp, r1_attn_reuse,
                                                                      c2r1_swa_bm192);
                if (!unsupported(ast)) {
                    MGE_TRY(ast);
                    attn_done  = true;
                    attn_gated = gp != nullptr;
                }
            }
            if (!attn_done) {
                // NOTE argument order: use_gqa comes BEFORE window / softmax_scale.
                MGE_TRY(kn::mg_prefill_swa_attn_or_gqa(s, q, k, v, kr, vr, at, n, p0, Hql, Hkvl, head_dim, cap,
                                                       gqa_prefill_attn, win, sm_scale));
            }
            // Commit AFTER attention (SWA ring protocol).
            MGE_TRY(kn::mg_swa_kv_write_exact(s, k, v, kr, vr, n, Hkvl, head_dim, cap, nullptr, p0));
            MGE_TRY(pf_lap(&pf_prof.swa_attn));
        }
        PAct aa;
        if (attn_gated) {
            MGE_TRY(prefill_act(at, QDl, n, &aa));
        } else {
            const bool need_o_bf16 = prefill_legacy || !kn::mg_nvfp4_prefill_mxf4_eligible(w4(lw.o));
            MGE_TRY(prefill_glu_act(Glu::AttnGate, at, g, QDl, n, &aa, need_o_bf16));
        }
        MGE_TRY(pf_lap(&pf_prof.norm_quant));
        MGE_TRY(prefill_linear(aa, lw.o, o_rows(r0), odt));
        return pf_lap(&pf_prof.o_proj);
    }
    // MLP block (after the attention AllReduce of rows r0..): post_attn residual + pre_ff norm + quant -> mlp gate / up
    // -> fused SwiGLU + quant -> mlp_down into sc.o rows [r0, r0 + n).
    Status prefill_mlp_block(uint32_t l, uint32_t r0, uint32_t n) {
        const MgLayerWeights& lw  = w->layers[l];
        uint16_t* const       mgp = dptr<uint16_t>(sc.mg);
        uint16_t* const       mup = dptr<uint16_t>(sc.mu);
        PAct                  am;  // x quantized ONCE for mlp gate / up (fused with the post_attn residual + pre_ff norm)
        MGE_TRY(prefill_res_norm_act(lw.post_attn_norm.dev_ptr<const uint16_t>(), lw.pre_ff_norm.dev_ptr<const uint16_t>(),
                                     r0, n, &am, gate_up_need_x(lw)));
        MGE_TRY(pf_lap(&pf_prof.norm_quant));
        PAct ad;
        bool gu_fused = false;
        bool ad_ready = false;
        if (w12_fused_gate_up_bm128 && am.q.scratch != nullptr && am.q.layout.k == D) {
            const kn::MgMxf4Layout l_ad = kn::mg_nvfp4_prefill_mxf4_layout(n, Il, mxf4_terms);
            const kn::MgNvfp4Weight wg_w = w4(lw.mlp_gate);
            const kn::MgNvfp4Weight wu_w = w4(lw.mlp_up);
            const kn::MgNvfp4Weight wd_w = w4(lw.mlp_down);
            const bool use_l2_strip =
                r3_l2_strip && n > kMgR3L2StripRows && sc.mu.valid() && sc.mu.size >= l_ad.total && !prefill_legacy &&
                wg_w.n == wu_w.n && wg_w.k == D && wu_w.k == D && wd_w.k == Il &&
                kn::mg_nvfp4_prefill_mxf4_eligible(wg_w) && kn::mg_nvfp4_prefill_mxf4_eligible(wu_w) &&
                kn::mg_nvfp4_prefill_mxf4_eligible(wd_w) && kn::mg_nvfp4_prefill_mxf4_x_eligible(mgp, Il);
            if (use_l2_strip) {
                ad.x = nullptr;
                ad.R = n;
                ad.q = kn::MgMxf4Rows{};
                for (uint32_t m0 = 0u; m0 < n; m0 += kMgR3L2StripRows) {
                    const uint32_t sr = std::min(kMgR3L2StripRows, n - m0);
                    MGE_TRY(kn::mg_nvfp4_prefill_mxf4_gate_up_swiglu_bm128(cs(), am.q, wg_w, wu_w, mgp, m0, sr));
                    MGE_TRY(pf_lap(&pf_prof.mlp_gate_up));
                    MGE_TRY(kn::mg_nvfp4_prefill_mxf4_quant_rows_slice(cs(), mgp, sr, m0, n, Il, mxf4_terms,
                                                                       dptr<void>(sc.mu), sc.mu.size, &ad.q));
                    MGE_TRY(pf_lap(&pf_prof.norm_quant));
                }
                gu_fused = true;
                ad_ready = true;
            } else {
                const Status gst = kn::mg_nvfp4_prefill_mxf4_gate_up_swiglu_bm128(cs(), am.q, wg_w, wu_w, mgp);
                if (!unsupported(gst)) {
                    MGE_TRY(gst);
                    gu_fused = true;
                }
            }
        } else if (g12_prefill_gate_up && am.q.scratch != nullptr && am.q.layout.k == D) {
            const Status gst = kn::mg_nvfp4_prefill_mxf4_gate_up_swiglu(cs(), am.q, w4(lw.mlp_gate), w4(lw.mlp_up), mgp);
            if (!unsupported(gst)) {
                MGE_TRY(gst);
                gu_fused = true;
            }
        }
        if (ad_ready) {
            // L2 strip loop already quantized all n rows directly into sc.mu (0-bit identical to unstripped).
        } else if (gu_fused) {
            MGE_TRY(pf_lap(&pf_prof.mlp_gate_up));
            MGE_TRY(prefill_act(mgp, Il, n, &ad));
            MGE_TRY(pf_lap(&pf_prof.norm_quant));
        } else {
            MGE_TRY(prefill_linear(am, lw.mlp_gate, mgp, DType::BF16));
            MGE_TRY(prefill_linear(am, lw.mlp_up, mup, DType::BF16));
            MGE_TRY(pf_lap(&pf_prof.mlp_gate_up));
            const bool need_d_bf16 = prefill_legacy || !kn::mg_nvfp4_prefill_mxf4_eligible(w4(lw.mlp_down));
            MGE_TRY(prefill_glu_act(Glu::SwiGlu, mgp, mup, Il, n, &ad, need_d_bf16));
            MGE_TRY(pf_lap(&pf_prof.norm_quant));
        }
        MGE_TRY(prefill_linear(ad, lw.mlp_down, o_rows(r0), odt));
        return pf_lap(&pf_prof.mlp_down);
    }
    // Layer tail (after the mlp AllReduce): post_ff residual + next input_layernorm + quant into *ax (non-final layer)
    // or the final standard norm (x * w) into x rows; then the drafter taps of rows [r0, r0 + n).
    Status prefill_layer_tail(uint32_t l, uint32_t r0, uint32_t n, PAct* ax) {
        const MgLayerWeights& lw = w->layers[l];
        if (l + 1u < L) {
            MGE_TRY(prefill_res_norm_act(lw.post_ff_norm.dev_ptr<const uint16_t>(),
                                         w->layers[l + 1u].input_norm.dev_ptr<const uint16_t>(), r0, n, ax,
                                         qkvg_need_x(w->layers[l + 1u])));
        } else {
            MGE_TRY(kn::mg_centered_rmsnorm_res_add_exact(cs(), o_rows(r0), odt, lw.post_ff_norm.dev_ptr<const uint16_t>(),
                                                          h_rows(r0), n, D, mc.post_norm_eps,
                                                          w->final_norm.dev_ptr<const uint16_t>(), x_rows(r0),
                                                          mc.rms_norm_eps, false));
        }
        MGE_TRY(tap_hook(l, n, r0));
        return pf_lap(&pf_prof.norm_quant);
    }

    // Prefill chunk of R rows at host position pos0 (MXF4 / cuBLASLt GEMMs + flash prefill attention).
    Status enqueue_prefill(uint32_t slot, uint32_t R, int32_t pos0) {
        if (pf_prof_active) {
            MGE_TRY(stream->synchronize());
            pf_prof_t = Clock::now();
        }
        MGE_TRY(kn::mg_embed_nvfp4_exact(cs(), dptr<const int32_t>(sc.pids), w4(w->embed), h_rows(0), R, 0, true,
                                         mc.rms_norm_eps));
        MGE_TRY(pf_lap(&pf_prof.embed));
        uint32_t mb0 = 0;
        if (overlap_split(R, &mb0)) {
            const bool saved = pf_prof_active;
            pf_prof_active   = false;  // never break TP = 2 overlap with mid-layer syncs
            const Status st  = enqueue_prefill_overlap(slot, R, mb0, pos0);
            pf_prof_active   = saved;
            return st;
        }
        // ax = x quantized ONCE for q / k / v / gate — produced by the (fused) norm + quant before layer 0 and by the
        // (fused) post_ff residual + next input_layernorm + quant at the end of every non-final layer.
        PAct ax;
        MGE_TRY(prefill_norm_act(h_rows(0), w->layers[0].input_norm.dev_ptr<const uint16_t>(), x_rows(0), R, &ax,
                                 qkvg_need_x(w->layers[0])));
        MGE_TRY(pf_lap(&pf_prof.norm_quant));
        for (uint32_t l = 0; l < L; ++l) {
            MGE_TRY(prefill_attn_block(slot, l, 0u, R, pos0, ax));
            MGE_TRY(allreduce_o(R));
            MGE_TRY(prefill_mlp_block(l, 0u, R));
            MGE_TRY(allreduce_o(R));
            MGE_TRY(prefill_layer_tail(l, 0u, R, &ax));
        }
        return Status::Ok();
    }

    // Microbatch split of a prefill chunk (prefill_overlap): mb0 = floor(R / 2) rounded down to kOverlapAlign rows, both
    // microbatches >= kOverlapAlign. A pure function of R => both TP ranks split (and sequence collectives) identically.
    bool overlap_split(uint32_t R, uint32_t* mb0) const noexcept {
        if (!prefill_overlap || !ovl.ready() || R < kOverlapMinRows) return false;
        const uint32_t m = (R / 2u) / kOverlapAlign * kOverlapAlign;
        if (m < kOverlapAlign || R - m < kOverlapAlign) return false;
        *mb0 = m;
        return true;
    }

    // TP = 2 two-microbatch prefill (rows [0, mb0) = mb 0, [mb0, R) = mb 1). EVERY compute block runs on the MAIN stream
    // M in causal order (mb 1's attention after mb 0's KV write: SWA rings are written after attention, the Full pool
    // before it — both precede mb 1 in M's program order), and EVERY o_proj / mlp_down AllReduce runs on the AUX stream A
    // in ONE fixed order per layer: attn(0), attn(1), ffn(0), ffn(1) — identical on both ranks, one communicator used
    // from one stream at a time (fork: A waits for M's earlier collectives; join: M waits for A on every exit).
    // Event DAG per layer l (row-sliced o / h / x; q / k / v / g / attn / mg / mu / sc.mxf4 / GEMM scratch stay on M):
    //   M: pre(l, 0) -> attn(l, 0) -> rec O0          A: wait O0 -> AR_attn(0) -> rec A0
    //   M: pre(l, 1) -> attn(l, 1) -> rec O1          A: wait O1 -> AR_attn(1) -> rec A1
    //   M: wait A0 -> mlp(l, 0) -> rec F0             A: wait F0 -> AR_ffn(0)  -> rec G0
    //   M: wait A1 -> mlp(l, 1) -> rec F1             A: wait F1 -> AR_ffn(1)  -> rec G1
    //   pre(0, b) = input norm + quant of mb b; pre(l > 0, b) = M: wait G_b -> layer l - 1 tail of mb b (post_ff residual
    //   + next norm + quant + taps); after the last layer M waits G_b -> final norm + taps of mb b.
    // Overlap: AR_attn(0) || attn(1); AR_attn(1) || mlp(0); AR_ffn(0) || mlp(1); AR_ffn(1) || pre + attn of the next mb 0.
    // Hazards: A reads / writes o[mb b] only after M's producer of it (O_b / F_b); M overwrites o[mb b] (o_proj / down) or
    // reads it (residual) only after A's previous AR of it (G_b in pre, A_b before mlp). Every wait is enqueued after
    // its record (cudaStreamWaitEvent binds the latest record), so re-recording the events per layer is safe.
    // NOT bitwise == the single-pass chunk: mb 1 reads mb 0's keys from the ring / pool instead of the chunk tiles (other
    // flash accumulation order) — deterministic and identical on both ranks. Rollback STATOR_NO_MG_PREFILL_OVERLAP=1.
    Status enqueue_prefill_overlap(uint32_t slot, uint32_t R, uint32_t mb0, int32_t pos0) {
        using PO = PrefillOverlap;
        CudaStream& M = *stream;
        CudaStream& A = *ovl.aux;
        // Join on EVERY exit (also errors): the main stream's synchronize() then covers all aux work.
        struct Join {
            PrefillOverlap& o;
            CudaStream&     m;
            ~Join() {
                if (o.record(PO::kEvJoin, *o.aux).ok()) (void)o.wait(m, PO::kEvJoin);
            }
        } join{ovl, M};
        MGE_TRY(ovl.record(PO::kEvFork, M));
        MGE_TRY(ovl.wait(A, PO::kEvFork));
        const uint32_t r0s[2] = {0u, mb0};
        const uint32_t ns[2]  = {mb0, R - mb0};
        PAct           ax;
        for (uint32_t l = 0; l < L; ++l) {
            for (uint32_t b = 0; b < 2u; ++b) {
                if (l == 0u) {
                    MGE_TRY(prefill_norm_act(h_rows(r0s[b]), w->layers[0].input_norm.dev_ptr<const uint16_t>(),
                                             x_rows(r0s[b]), ns[b], &ax, qkvg_need_x(w->layers[0])));
                } else {
                    MGE_TRY(ovl.wait(M, PO::kEvG + b));
                    MGE_TRY(prefill_layer_tail(l - 1u, r0s[b], ns[b], &ax));
                }
                MGE_TRY(prefill_attn_block(slot, l, r0s[b], ns[b], pos0, ax));
                MGE_TRY(ovl.record(PO::kEvO + b, M));
                MGE_TRY(ovl.wait(A, PO::kEvO + b));
                MGE_TRY(allreduce_o_rows(r0s[b], ns[b], A));
                MGE_TRY(ovl.record(PO::kEvA + b, A));
            }
            for (uint32_t b = 0; b < 2u; ++b) {
                MGE_TRY(ovl.wait(M, PO::kEvA + b));
                MGE_TRY(prefill_mlp_block(l, r0s[b], ns[b]));
                MGE_TRY(ovl.record(PO::kEvF + b, M));
                MGE_TRY(ovl.wait(A, PO::kEvF + b));
                MGE_TRY(allreduce_o_rows(r0s[b], ns[b], A));
                MGE_TRY(ovl.record(PO::kEvG + b, A));
            }
        }
        for (uint32_t b = 0; b < 2u; ++b) {
            MGE_TRY(ovl.wait(M, PO::kEvG + b));
            MGE_TRY(prefill_layer_tail(L - 1u, r0s[b], ns[b], &ax));
        }
        return Status::Ok();
    }

    // All layers of one pass. exact: R <= 16 rows, positions from the device step block (d_meta) — capture-safe.
    // !exact: prefill chunk of R rows at host position pos0 (enqueue_prefill).
    // defer (DFlash-2 verify, exact only): SWA layers keep their step K / V in spec_kv(., si) and do NOT write the
    // rings; run_spec_commit writes the accepted rows afterwards (rows-exact: attention reads the same bits).
    Status enqueue_layers(uint32_t slot, uint32_t R, bool exact, int32_t pos0, bool defer = false,
                          PAct* last_act = nullptr) {
        if (!exact) return enqueue_prefill(slot, R, pos0);
        const cudaStream_t s = cs();
        const kn::MgStepMetaDev* dm = dptr<const kn::MgStepMetaDev>(sc.step);
        const int32_t* ids = dptr<const int32_t>(sc.step, offsetof(StepIn, ids));
        const int32_t p0 = 0;
        uint16_t* h = dptr<uint16_t>(sc.h);
        uint16_t* x = dptr<uint16_t>(sc.x);
        uint16_t* q = dptr<uint16_t>(sc.q);
        uint16_t* k_step = dptr<uint16_t>(sc.k);
        uint16_t* v_step = dptr<uint16_t>(sc.v);
        uint16_t* g = dptr<uint16_t>(sc.g);
        uint16_t* at = dptr<uint16_t>(sc.attn);
        uint16_t* mgp = dptr<uint16_t>(sc.mg);
        uint16_t* mup = dptr<uint16_t>(sc.mu);
        void* o = dptr<void>(sc.o);
        float* part = dptr<float>(sc.partial);
        const uint64_t pbytes = sc.partial.size;
        const float* inv = rope_any ? dptr<const float>(sc.inv_freq) : nullptr;
        const float eps = mc.rms_norm_eps;

        const MgTreeMetaDev* lm = (tree_attn_mma && sc.lin_tree.valid()) ? lin_meta() : nullptr;

        MGE_TRY(kn::mg_embed_nvfp4_exact(s, ids, w4(w->embed), h, R, 0, true, eps));
        // ax: x (input norm) quantized ONCE for q | k | v | gate (verify_mxf4; else a BF16 pass-through).
        PAct ax;
        MGE_TRY(qkvg_act_from_norm(h, w->layers[0].input_norm.dev_ptr<const uint16_t>(), x, R, &ax));
        for (uint32_t l = 0; l < L; ++l) {
            const MgLayerWeights& lw = w->layers[l];
            const bool swa_defer = defer && !mc.is_full(l);
            uint16_t* const k = swa_defer ? spec_kv(0u, static_cast<uint32_t>(mc.swa_index[l])) : k_step;
            uint16_t* const v = swa_defer ? spec_kv(1u, static_cast<uint32_t>(mc.swa_index[l])) : v_step;
            MGE_TRY(verify_qkvg(ax, lw, q, k, v, g));
            const bool rope = mc.uses_rope(l);
            MGE_TRY(kn::mg_qk_norm_rope_exact(s, q, k, q, k, rope ? inv : nullptr, R, Hql, Hkvl, head_dim, dm, p0, rope,
                                              mc.qk_scale_factor, 1.0f, eps));
            // tree_attn_mma: the step rows are the k / v just produced (k_step / v_step, or spec_kv under defer); the
            // MMA kernel reads keys < pos0 from the ring / pool and keys >= pos0 from them, gate fused. Unsupported
            // (shape / alignment: never a function of R) => the exact kernels + mg_attn_gate_exact.
            bool gated = false;
            if (mc.is_full(l)) {
                const kn::MgPagedKv kv = paged(static_cast<uint32_t>(mc.full_index[l]), slot);
                // Pool write BEFORE the attention (Full protocol). Harmless for the MMA path: it reads the pool only for
                // positions < hist_len = pos0, which this write never touches.
                MGE_TRY(kn::mg_paged_kv_write_exact(s, k, v, kv, R, Hkvl, head_dim, dm, p0));
                if (lm != nullptr) {
                    const Status st = kn::mg_full_attn_tree_mma(s, q, k, v, kv, at, part, pbytes, R, Hql, Hkvl, head_dim,
                                                                lm, sm_scale, g);
                    if (!unsupported(st)) {
                        MGE_TRY(st);
                        gated = true;
                    }
                }
                if (!gated) {
                    MGE_TRY(kn::mg_full_attn_exact(s, q, kv, at, part, pbytes, R, Hql, Hkvl, head_dim, dm, p0, sm_scale));
                }
            } else {
                const MgSlotState& st = *slots[slot];
                const uint32_t si = static_cast<uint32_t>(mc.swa_index[l]);
                uint16_t* kr = st.plane(si, 0).dev_ptr<uint16_t>();
                uint16_t* vr = st.plane(si, 1).dev_ptr<uint16_t>();
                if (lm != nullptr) {
                    const Status mst = kn::mg_swa_attn_tree_mma(s, q, k, v, kr, vr, at, part, pbytes, R, Hql, Hkvl,
                                                                head_dim, cap, win, lm, sm_scale, g);
                    if (!unsupported(mst)) {
                        MGE_TRY(mst);
                        gated = true;
                    }
                }
                if (!gated) {
                    MGE_TRY(kn::mg_swa_attn_exact(s, q, k, v, kr, vr, at, part, pbytes, R, Hql, Hkvl, head_dim, cap, win,
                                                  dm, p0, sm_scale));
                }
                // Commit AFTER attention (SWA ring protocol). DFlash-2 verify defers it to run_spec_commit (accepted
                // rows only).
                if (!swa_defer) MGE_TRY(kn::mg_swa_kv_write_exact(s, k, v, kr, vr, R, Hkvl, head_dim, cap, dm, p0));
            }
            if (!gated) MGE_TRY(kn::mg_attn_gate_exact(s, at, g, at, R, QDl));
            PAct aa;
            MGE_TRY(verify_act(at, QDl, R, &aa));
            MGE_TRY(verify_linear(aa, lw.o, o, odt));
            // AR + post_attn residual + pre_ff norm (D1: one fused collective under roce_fuse) + quantize sc.x into am
            // (G2a: fused into the collective under roce_quant_fuse).
            PAct am;
            MGE_TRY(allreduce_o_res_norm(R, lw.post_attn_norm, lw.pre_ff_norm, true, true, &am, gate_up_w4a4_sure(lw),
                                         use_w4a16_gate_up(R)));
            MGE_TRY(verify_gate_up(am, lw, mgp, mup));
            PAct ad;
            MGE_TRY(verify_act(mgp, Il, R, &ad));
            MGE_TRY(verify_linear(ad, lw.mlp_down, o, odt));
            // AR + post_ff residual + next layer's centered input_layernorm (+ its q | k | v | gate operand ax), or the
            // final standard norm (x * w; when last_act != nullptr on greedy passes, fuse the lm_head quant here).
            const bool       last   = l + 1u == L;
            const BufferView next_w = last ? w->final_norm : w->layers[l + 1u].input_norm;
            MGE_TRY(allreduce_o_res_norm(R, lw.post_ff_norm, next_w, !last, true, last ? last_act : &ax,
                                         last ? (last_act != nullptr && w4a4_sure(w->lm_head))
                                              : qkvg_w4a4_sure(w->layers[l + 1u]),
                                         !last && use_w4a16_qkvg(R)));
            MGE_TRY(tap_hook(l, R));
        }
        return Status::Ok();
    }

    // Greedy head over final-normed rows [r0, r0 + n) of sc.x (n <= xrows): per-rank argmax records -> sc.am_send
    // ([n] F32 values | [n] I32 global ids); TP = 2 gathers them rank-major into sc.am_recv.
    // pre_q (optional, Wave G11): pre-quantized MXF4 rows produced by the final-layer allreduce_o_res_norm (r0 == 0,
    // pre_q->R == n), avoiding a standalone verify_act launch before lm_head.
    Status enqueue_head_greedy(uint32_t r0, uint32_t n, const PAct* pre_q = nullptr) {
        const cudaStream_t s = cs();
        const uint16_t* xr = dptr<const uint16_t>(sc.x, uint64_t(r0) * D * 2u);
        float* vals = dptr<float>(sc.am_send);                            // [n] F32 at byte 0
        int32_t* ids = dptr<int32_t>(sc.am_send, uint64_t(n) * 4u);       // [n] I32 at byte n * 4
        // T = 0 argmax on raw logits: 20 * tanh(x * m / 20) is strictly monotonic (contract §3.3).
        // R = 1 (lmhead_r1_gemv): CUDA-core exact GEMV + argmax — measured faster than the fused MMA head at R = 1
        // (GB10 TP = 2: 1.7076 vs 2.0495 ms); NOT bitwise equal to the MMA head of the R > 1 verify rows (file header).
        // fused_lmhead: lm_head W4A16 MMA + argmax in ONE pass (no [n, Vl] F32 logits round trip; sc.logits is NOT
        // written — only Head::Logits passes read it). ids / value bits == mg_argmax_exact(r16 logits). Rows 1..64.
        // verify_mxf4 (F1): sc.x rows hold the final standard-normed output (x * final_norm); quantize them ONCE (or
        // reuse *pre_q fused into the final-layer AR) and run the W4A4 lm_head + argmax for EVERY n (R = 1 decode and
        // R = 2..64 verify: lmhead_r1_gemv is off under verify_mxf4) => rows-exact, G1 for the head. ids / value bits
        // == mg_argmax_exact(W4A4 F32 logits). Unsupported (lm_head not MXF4-eligible) => the W4A16 paths below.
        bool done = false;
        if (verify_mxf4 && n <= kTreeRows) {
            PAct ah;
            if (pre_q != nullptr && r0 == 0u && pre_q->R == n && verify_q_ok(*pre_q, w4(w->lm_head))) {
                ah = *pre_q;
            } else {
                MGE_TRY(verify_act(xr, D, n, &ah));
            }
            if (verify_q_ok(ah, w4(w->lm_head))) {
                const Status st = kn::mg_verify_mxf4_lm_head_argmax(s, ah.q, w4(w->lm_head), ids, vals, vlo,
                                                                    dptr<void>(sc.lmhead_ws), sc.lmhead_ws.size);
                if (!unsupported(st)) {
                    MGE_TRY(st);
                    done = true;
                }
            }
        }
        if (!done && n == 1u && lmhead_r1_gemv) {
            float* lg = dptr<float>(sc.logits);
            MGE_TRY(kn::mg_nvfp4_gemv_exact(s, xr, w4(w->lm_head), lg, DType::F32, 1u));
            MGE_TRY(kn::mg_argmax_exact(s, lg, DType::F32, ids, vals, 1u, Vl, vlo));
            done = true;
        }
        if (!done && fused_lmhead) {
            const Status st = kn::mg_nvfp4_lm_head_argmax_w4a16_mma(s, xr, w4(w->lm_head), ids, vals, n, vlo,
                                                                    dptr<void>(sc.lmhead_ws), sc.lmhead_ws.size);
            if (!unsupported(st)) {
                MGE_TRY(st);
                done = true;
            }
        }
        // Unfused: sc.logits holds 16 rows => 16-row chunks for a tree verify head (rows-exact, same bits).
        for (uint32_t c0 = 0; !done && c0 < n; c0 += kRows) {
            const uint32_t m  = std::min(kRows, n - c0);
            float*         lg = dptr<float>(sc.logits);
            MGE_TRY(gemv(xr + uint64_t(c0) * D, w4(w->lm_head), lg, DType::F32, m));
            MGE_TRY(kn::mg_argmax_exact(s, lg, DType::F32, ids + c0, vals + c0, m, Vl, vlo));
        }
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
        MGE_TRY(gemv(xr, w4(w->lm_head), lg, DType::F32, n));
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

    Status enqueue_exact(uint32_t slot, uint32_t R, Head head, bool defer = false) {
        PAct       ah{};
        const bool fuse_head = (head == Head::Greedy) && g11_head_quant_fuse;
        MGE_TRY(enqueue_layers(slot, R, true, 0, defer, fuse_head ? &ah : nullptr));
        if (head == Head::Greedy) return enqueue_head_greedy(0, R, fuse_head ? &ah : nullptr);
        if (head == Head::Logits) return enqueue_head_logits(0, R);
        return Status::Ok();
    }

    // Stages the step block for an exact pass / spec commit of R rows at pos0 (n_commit rows to commit) and uploads
    // it with ONE async H2D.
    // Kept single-slot on purpose (no kStepSlots ring): (1) the DEVICE block must stay at one fixed address because
    // every captured graph bakes sc.step in (a device ring would multiply graphs by the slot count or need per-launch
    // node updates); (2) a pinned-only ring would need a host event per slot (CudaStream::record_event creates a
    // cudaEvent per call) to know when a slot's H2D has drained, and (3) the decode / verify loops synchronize every
    // step anyway (read_greedy / sample_full need the token before the next anchor), so the ring would only remove the
    // sync between back-to-back headless exact passes (strict prefill sub-passes, spec commit).
    Status upload_step(const int32_t* ids, uint32_t R, uint32_t pos0, uint32_t n_commit) {
        MGE_TRY(stream->synchronize());  // the pinned step block is rewritten below
        StepIn* si = host<StepIn>(md.step);
        std::memset(si, 0, sizeof(StepIn));
        si->meta.hist_len = static_cast<int32_t>(pos0);
        si->meta.n_commit = static_cast<int32_t>(n_commit);
        for (uint32_t r = 0; r < kRows; ++r) {
            si->meta.pos[r] = r < R ? static_cast<int32_t>(pos0 + r) : -1;
            si->meta.kv_len[r] = r < R ? static_cast<int32_t>(pos0 + r + 1u) : 0;
            si->ids[r] = (r < R && ids != nullptr) ? ids[r] : 0;
        }
        if (tree_attn_mma && sc.lin_tree.valid()) {  // linear causal tree meta of this pass (same sync covers it)
            MgTreeMetaDev* lm = host<MgTreeMetaDev>(md.lin_tree);
            fill_lin_meta(lm, R, pos0);
            MGE_TRY(stream->copy_h2d_async(sc.lin_tree.view(0, sizeof(MgTreeMetaDev)), lm, sizeof(MgTreeMetaDev)));
        }
        return stream->copy_h2d_async(sc.step.view(0, sizeof(StepIn)), si, sizeof(StepIn));
    }

    // One exact pass of R (1..16) rows at positions pos0 .. pos0 + R - 1. Single H2D of the step block, then eager
    // enqueue or a CUDA graph keyed by (slot, R, head). spec (DFlash-2 verify): SWA commit deferred (enqueue_layers
    // `defer`), graph step kind kMgDfStepVerify; the rows are committed by run_spec_commit.
    Status run_exact(uint32_t slot, const int32_t* ids, uint32_t R, uint32_t pos0, Head head, bool spec = false) {
        if (R == 0u || R > kRows) return Status::Err(ErrorCode::InvalidArgument, "muse_glimmer: exact pass rows must be 1..16");
        if (spec && !df_on) return Status::Err(ErrorCode::InvalidArgument, "muse_glimmer: spec verify without DFlash-2");
        MGE_TRY(upload_step(ids, R, pos0, spec ? 0u : R));
        if (!(spec ? df_graphs : graphs_on)) return enqueue_exact(slot, R, head, spec);
        GraphKey key{};
        key.step_kind = spec ? static_cast<uint8_t>(kMgDfStepVerify) : (R == 1u ? uint8_t{0} : uint8_t{1});
        key.rows = static_cast<uint16_t>(R);
        key.batch_bucket = static_cast<uint16_t>(slot + 1u);
        key.spec_mode = static_cast<uint8_t>(spec ? SpecMode::DFlash : SpecMode::Off);
        key.flags = static_cast<uint8_t>(head);
        if (stream->has_graph(key)) {
            ++graph_launches;
            return stream->launch_graph(key);
        }
        ++graph_captures;
        return stream->capture_and_launch(key,
                                          [this, slot, R, head, spec]() { return enqueue_exact(slot, R, head, spec); });
    }

    // DFlash-2 commit: the first n (1..R) rows of the last spec verify pass at pos0 -> SWA rings of `slot`
    // (mg_swa_kv_write_exact reads n_commit / hist_len from the step block). Full layers were written by the verify.
    Status enqueue_spec_commit(uint32_t slot, uint32_t R) {
        const kn::MgStepMetaDev* dm = dptr<const kn::MgStepMetaDev>(sc.step);
        const MgSlotState&       st = *slots[slot];
        for (uint32_t l = 0; l < L; ++l) {
            if (mc.is_full(l)) continue;
            const uint32_t si = static_cast<uint32_t>(mc.swa_index[l]);
            MGE_TRY(kn::mg_swa_kv_write_exact(cs(), spec_kv(0u, si), spec_kv(1u, si), st.plane(si, 0).dev_ptr<uint16_t>(),
                                              st.plane(si, 1).dev_ptr<uint16_t>(), R, Hkvl, head_dim, cap, dm, 0));
        }
        return Status::Ok();
    }
    Status run_spec_commit(uint32_t slot, uint32_t R, uint32_t n, uint32_t pos0) {
        if (R == 0u || R > kRows || n == 0u || n > R) return Status::Err(ErrorCode::InvalidArgument, "muse_glimmer: bad spec commit");
        MGE_TRY(upload_step(nullptr, R, pos0, n));
        if (!df_graphs) return enqueue_spec_commit(slot, R);
        GraphKey key{};
        key.step_kind = static_cast<uint8_t>(kMgDfStepCommit);
        key.rows = static_cast<uint16_t>(R);
        key.batch_bucket = static_cast<uint16_t>(slot + 1u);
        key.spec_mode = static_cast<uint8_t>(SpecMode::DFlash);
        key.flags = 0u;
        if (stream->has_graph(key)) {
            ++graph_launches;
            return stream->launch_graph(key);
        }
        ++graph_captures;
        return stream->capture_and_launch(key, [this, slot, R]() { return enqueue_spec_commit(slot, R); });
    }

    // =================================================================================================================
    // Multi-branch DFlash-2 tree verify (tree_verify; R = tree.n_nodes <= 64 rows, T = 0 greedy head only)
    // =================================================================================================================
    // TreeIn::half[] is unused and no longer staged or uploaded (Wave G10c); only `tree` is copied.
    // single mg_tree_qk_norm_rope_exact (D3d) takes node_pos for all R <= 64 rows from the tree metadata.
    const MgTreeMetaDev* tree_meta() const noexcept { return dptr<const MgTreeMetaDev>(sc.tree, offsetof(TreeIn, tree)); }

    // Stages the tree metadata (acc != nullptr: the accepted path as n_commit / commit_nodes) and uploads it with ONE
    // async H2D into sc.tree's `tree` member (fixed device address => graph replay == eager).
    // Wave G10c: NO stream synchronize. Each call stages into the next of kTreePinSlots (8) pinned slots, so a slot is
    // rewritten only 8 calls (= 4 spec steps: <= 1 verify + 1 commit upload per step) after its previous H2D was
    // enqueued. Every rank host-blocks at least once per step on work stream-ordered AFTER that step's uploads:
    //   * rank 0 / TP = 1: read_greedy (and, for drafter proposals, propose) synchronize the stream every step; the
    //     sampling path synchronizes after verify;
    //   * TP = 2 rank 1: bcast_outcome(step N) returns only once rank 0's read_greedy has seen the head all-gather that
    //     rank 1's verify N feeds, i.e. rank 1's GPU has executed past verify N and therefore past every earlier H2D on
    //     its main stream M (the commit_overlap aux stream A only reads the DEVICE sc.tree, after kEvCFork on M).
    // So at most 2 uploads are ever un-retired => a slot is never rewritten while its H2D is in flight. Device-side
    // ordering of sc.tree itself is unchanged (all H2Ds on M; join_tree_commit orders A's reads before the next H2D).
    // TreeIn::half[] is neither staged nor uploaded any more: nothing reads sc.tree below offsetof(TreeIn, tree)
    // (tree_meta() / enqueue_tree_verify's ids are the only device readers), which also shrinks the H2D.
    Status upload_tree(const MgSpecTree& t, const MgTreeAccept* acc) {
        static_assert(kTreePinSlots >= 4u, "unsynchronized upload_tree needs >= 2 steps x 2 uploads of slots");
        TreeIn* const ti = reinterpret_cast<TreeIn*>(static_cast<uint8_t*>(md.tree.host_ptr) +
                                                     uint64_t(tree_pin_slot++ % kTreePinSlots) * kTreePinStride);
        ti->tree = t.meta;
        if (acc != nullptr) mg_tree_meta_set_commit(&ti->tree, *acc);
        return stream->copy_h2d_async(sc.tree.view(offsetof(TreeIn, tree), sizeof(MgTreeMetaDev)), &ti->tree,
                                      sizeof(MgTreeMetaDev));
    }

    // ONE target pass over the R tree rows (order: kernels/mg_tree_attn_exact.hpp):
    //   embed(tree ids) -> per layer: q | k | v | gate of ALL R rows in ONE (dual / quad-m16) launch -> QK norm + RoPE at
    //   node_pos (ONE launch over all R rows) -> tree-masked attention over committed history + the row's root path
    //   with the output gate fused (step K / V kept in spec_kv / spec_fkv; NO ring / pool write) -> o_proj (r16) -> AR
    //   + residual + pre_ff norm (fused under roce_fuse) -> gate_up_swiglu -> down (r16) -> AR + residual + next norm
    //   -> taps; greedy head
    //   over all R rows. Embed / norms / gate / residual / argmax / taps are meta-free row-wise kernels (<= 16384 rows)
    //   and every launcher is rows-exact => tree row r == a sequential 1-row decode along r's path, bitwise.
    Status enqueue_tree_verify(uint32_t slot, uint32_t R) {
        const cudaStream_t   s    = cs();
        const MgTreeMetaDev* tm   = tree_meta();
        const int32_t*       ids  = dptr<const int32_t>(sc.tree, offsetof(TreeIn, tree) + offsetof(MgTreeMetaDev, ids));
        uint16_t*            h    = dptr<uint16_t>(sc.h);
        uint16_t*            x    = dptr<uint16_t>(sc.x);
        uint16_t*            q    = dptr<uint16_t>(sc.q);
        uint16_t*            g    = dptr<uint16_t>(sc.g);
        uint16_t*            at   = dptr<uint16_t>(sc.attn);
        uint16_t*            mgp  = dptr<uint16_t>(sc.mg);
        uint16_t*            mup  = dptr<uint16_t>(sc.mu);
        void*                o    = dptr<void>(sc.o);
        float*               part = dptr<float>(sc.partial);  // non-null: the same split-KV mode as decode / linear verify
        const uint64_t       pbytes = sc.partial.size;
        const float*         inv    = rope_any ? dptr<const float>(sc.inv_freq) : nullptr;
        const float          eps    = mc.rms_norm_eps;

        MGE_TRY(kn::mg_embed_nvfp4_exact(s, ids, w4(w->embed), h, R, 0, true, eps));
        // Same activation / GEMM routing as enqueue_layers (verify_mxf4 => W4A4, rows-exact => tree row r == 1-row call).
        PAct ax;
        PAct ah{};
        MGE_TRY(qkvg_act_from_norm(h, w->layers[0].input_norm.dev_ptr<const uint16_t>(), x, R, &ax));
        for (uint32_t l = 0; l < L; ++l) {
            const MgLayerWeights& lw   = w->layers[l];
            const bool            full = mc.is_full(l);
            const uint32_t        li   = static_cast<uint32_t>(full ? mc.full_index[l] : mc.swa_index[l]);
            uint16_t* const       k    = full ? spec_fkv(0u, li) : spec_kv(0u, li);
            uint16_t* const       v    = full ? spec_fkv(1u, li) : spec_kv(1u, li);
            MGE_TRY(verify_qkvg(ax, lw, q, k, v, g));
            const bool rope = mc.uses_rope(l);
            // D3d: ONE launch over all R rows at node_pos (bitwise == the two 16-row half-meta calls).
            MGE_TRY(kn::mg_tree_qk_norm_rope_exact(s, q, k, q, k, rope ? inv : nullptr, R, Hql, Hkvl, head_dim, tm, rope,
                                                   mc.qk_scale_factor, 1.0f, eps));
            // Output gate fused into the tree attentions (gate_bf16 = g; bitwise == attention + mg_attn_gate_exact).
            // tree_attn_mma (F2): the MMA kernels (same kernel family as the exact passes under the flag); Unsupported
            // (shape / alignment, never a function of R) => the exact tree kernels.
            bool done = false;
            if (full) {
                if (tree_attn_mma) {
                    const Status st = kn::mg_full_attn_tree_mma(s, q, k, v, paged(li, slot), at, part, pbytes, R, Hql,
                                                                Hkvl, head_dim, tm, sm_scale, g);
                    if (!unsupported(st)) {
                        MGE_TRY(st);
                        done = true;
                    }
                }
                if (!done) {
                    MGE_TRY(kn::mg_full_attn_tree_exact(s, q, k, v, paged(li, slot), at, part, pbytes, R, Hql, Hkvl,
                                                        head_dim, tm, sm_scale, g));
                }
            } else {
                const MgSlotState& st = *slots[slot];
                uint16_t* const    kr = st.plane(li, 0).dev_ptr<uint16_t>();
                uint16_t* const    vr = st.plane(li, 1).dev_ptr<uint16_t>();
                if (tree_attn_mma) {
                    const Status mst = kn::mg_swa_attn_tree_mma(s, q, k, v, kr, vr, at, part, pbytes, R, Hql, Hkvl,
                                                                head_dim, cap, win, tm, sm_scale, g);
                    if (!unsupported(mst)) {
                        MGE_TRY(mst);
                        done = true;
                    }
                }
                if (!done) {
                    MGE_TRY(kn::mg_swa_attn_tree_exact(s, q, k, v, kr, vr, at, part, pbytes, R, Hql, Hkvl, head_dim, cap,
                                                       win, tm, sm_scale, g));
                }
            }
            PAct aa;
            MGE_TRY(verify_act(at, QDl, R, &aa));
            MGE_TRY(verify_linear(aa, lw.o, o, odt));
            PAct am;
            MGE_TRY(allreduce_o_res_norm(R, lw.post_attn_norm, lw.pre_ff_norm, true, true, &am, gate_up_w4a4_sure(lw),
                                         use_w4a16_gate_up(R)));
            MGE_TRY(verify_gate_up(am, lw, mgp, mup));
            PAct ad;
            MGE_TRY(verify_act(mgp, Il, R, &ad));
            MGE_TRY(verify_linear(ad, lw.mlp_down, o, odt));
            const bool       last      = l + 1u == L;
            const BufferView next_w    = last ? w->final_norm : w->layers[l + 1u].input_norm;
            const bool       fuse_head = last && g11_head_quant_fuse;
            MGE_TRY(allreduce_o_res_norm(R, lw.post_ff_norm, next_w, !last, true,
                                         last ? (fuse_head ? &ah : nullptr) : &ax,
                                         last ? (fuse_head && w4a4_sure(w->lm_head))
                                              : qkvg_w4a4_sure(w->layers[l + 1u]),
                                         !last && use_w4a16_qkvg(R)));
            MGE_TRY(tap_hook(l, R));
        }
        return enqueue_head_greedy(0, R, g11_head_quant_fuse ? &ah : nullptr);
    }

    // Accepted-path commit (after acceptance; TreeIn carries n_commit / commit_nodes): SWA rings via
    // mg_tree_kv_commit_swa_exact, Full layers' paged pool via mg_tree_kv_commit_paged_exact. Rejected rows never
    // touch a cache.
    // `s`: the main stream, or (commit_overlap) the aux stream — the commit only reads spec_{k,v} / spec_f{k,v} / the
    // TreeIn block and writes the slot's SWA rings / paged pool.
    Status enqueue_tree_commit(uint32_t slot, uint32_t R, cudaStream_t s) {
        const MgTreeMetaDev* tm = tree_meta();
        const MgSlotState&   st = *slots[slot];
        for (uint32_t l = 0; l < L; ++l) {
            if (mc.is_full(l)) {
                const uint32_t fi = static_cast<uint32_t>(mc.full_index[l]);
                MGE_TRY(kn::mg_tree_kv_commit_paged_exact(s, spec_fkv(0u, fi), spec_fkv(1u, fi), paged(fi, slot), R,
                                                          Hkvl, head_dim, tm));
            } else {
                const uint32_t si = static_cast<uint32_t>(mc.swa_index[l]);
                MGE_TRY(kn::mg_tree_kv_commit_swa_exact(s, spec_kv(0u, si), spec_kv(1u, si),
                                                        st.plane(si, 0).dev_ptr<uint16_t>(),
                                                        st.plane(si, 1).dev_ptr<uint16_t>(), R, Hkvl, head_dim, cap, tm));
            }
        }
        return Status::Ok();
    }

    // Eager enqueue, or the CUDA graph keyed by (kind, R, slot) like the linear DFlash-2 verify / commit graphs. `on`:
    // the stream whose graph pool owns the graph (fn must enqueue on that same stream; commit_overlap: the aux stream,
    // whose pool is separate from the main stream's => no key collision).
    Status run_tree_graph(uint32_t kind, uint32_t slot, uint32_t R, const std::function<Status()>& fn,
                          CudaStream* on = nullptr) {
        if (!df_graphs) return fn();
        CudaStream& gs = on != nullptr ? *on : *stream;
        GraphKey    key{};
        key.step_kind    = static_cast<uint8_t>(kind);
        key.rows         = static_cast<uint16_t>(R);
        key.batch_bucket = static_cast<uint16_t>(slot + 1u);
        key.spec_mode    = static_cast<uint8_t>(SpecMode::DFlash);
        key.flags        = static_cast<uint8_t>(kind == kTreeStepVerify ? Head::Greedy : Head::None);
        if (gs.has_graph(key)) {
            ++graph_launches;
            return gs.launch_graph(key);
        }
        ++graph_captures;
        return gs.capture_and_launch(key, fn);
    }
    Status run_tree_verify(uint32_t slot, const MgSpecTree& t) {
        const uint32_t R = t.n_nodes;
        if (!tree_verify || R == 0u || R > kTreeRows) {
            return Status::Err(ErrorCode::InvalidArgument, "muse_glimmer: tree verify rows must be 1..64");
        }
        MGE_TRY(upload_tree(t, nullptr));
        return run_tree_graph(kTreeStepVerify, slot, R, [this, slot, R]() { return enqueue_tree_verify(slot, R); });
    }
    Status run_tree_commit(uint32_t slot, const MgSpecTree& t, const MgTreeAccept& acc) {
        const uint32_t R = t.n_nodes;
        if (!tree_verify || R == 0u || R > kTreeRows || acc.n_emit == 0u || acc.n_emit > t.k + 1u) {
            return Status::Err(ErrorCode::InvalidArgument, "muse_glimmer: bad tree commit");
        }
        MGE_TRY(upload_tree(t, &acc));
        return run_tree_graph(kTreeStepCommit, slot, R, [this, slot, R]() { return enqueue_tree_commit(slot, R, cs()); });
    }

    // commit || ingest (commit_overlap): the TreeIn H2D stays on the main stream M (upload_tree), then the aux stream A
    // waits for it (kEvCFork) and runs the accepted-path commit (eager or A's own graph). The caller keeps enqueueing
    // tap compaction + drafter ingest on M (they touch sc.taps / the drafter rings only: disjoint from spec_{k,v},
    // spec_f{k,v}, TreeIn, SWA rings and the paged pool) and MUST call join_tree_commit() before the step returns: the
    // next step's upload_tree rewrites TreeIn and its verify reads the rings / pool A writes. *forked == false => the
    // commit ran on M (no overlap: aux unavailable); join is then a no-op.
    Status run_tree_commit_async(uint32_t slot, const MgSpecTree& t, const MgTreeAccept& acc, bool* forked) {
        *forked = false;
        if (!commit_overlap || !ovl.ready()) return run_tree_commit(slot, t, acc);
        const uint32_t R = t.n_nodes;
        if (!tree_verify || R == 0u || R > kTreeRows || acc.n_emit == 0u || acc.n_emit > t.k + 1u) {
            return Status::Err(ErrorCode::InvalidArgument, "muse_glimmer: bad tree commit");
        }
        MGE_TRY(upload_tree(t, &acc));
        CudaStream& A = *ovl.aux;
        MGE_TRY(ovl.record(PrefillOverlap::kEvCFork, *stream));
        MGE_TRY(ovl.wait(A, PrefillOverlap::kEvCFork));
        *forked                = true;  // from here on the caller must join (also on error)
        const cudaStream_t as  = static_cast<cudaStream_t>(A.raw_stream());
        return run_tree_graph(kTreeStepCommit, slot, R,
                              [this, slot, R, as]() { return enqueue_tree_commit(slot, R, as); }, &A);
    }
    Status join_tree_commit(bool forked) {
        if (!forked) return Status::Ok();
        MGE_TRY(ovl.record(PrefillOverlap::kEvCJoin, *ovl.aux));
        return ovl.wait(*stream, PrefillOverlap::kEvCJoin);
    }

    // df->ingest reads tap rows [0, n): move the accepted path's rows there (row j <- row path[j]). Both tree builders
    // number nodes in strict topological order (parent < child), so path[] is strictly increasing from path[0] = 0 =>
    // path[j] >= j and path[j] > every row < j already written: an ascending in-place copy never reads a row it
    // overwrote (comb64 trees — mg_tree_build_comb64 appends every node after its parent — AND general smart trees).
    Status compact_tree_taps(const int32_t* path, uint32_t n) {
        return compact_tree_taps_from(0u, path, n);
    }

    // Same as compact_tree_taps, reading from slice offset `row_off`: src = row_off + path[j] > j for all k > j, and
    // j < row_stride <= next_slice.row_off, so iterating batches in ascending row_off order never aliases live taps.
    Status compact_tree_taps_from(uint32_t row_off, const int32_t* path, uint32_t n) {
        return compact_tree_taps_to(0u, row_off, path, n);
    }

    // Compacts `n` accepted path rows from `src_row_off + path[j]` into `dst_row_off + j`.
    // Safe when dst_row_off <= src_row_off (in-place ascending) OR when [dst, dst + n) is disjoint (>= Rmax pending area).
    Status compact_tree_taps_to(uint32_t dst_row_off, uint32_t src_row_off, const int32_t* path, uint32_t n) {
        if (!taps_on || !sc.taps.valid()) return Status::Ok();
        const uint64_t rb = uint64_t(df_T) * D * 2u;
        for (uint32_t j = 0; j < n; ++j) {
            const uint32_t dst = dst_row_off + j;
            const uint32_t src = src_row_off + static_cast<uint32_t>(path[j]);
            if (src == dst) continue;
            MGE_TRY(stream->copy_d2d_async(sc.taps.view(uint64_t(dst) * rb, rb), sc.taps.view(uint64_t(src) * rb, rb),
                                           rb));
        }
        return Status::Ok();
    }

    // =================================================================================================================
    // Wave 12 Cross-Slot Batched Tree Verify (c >= 2, tp == 1, T == 0, DFlash; STATOR_MG_W12_BATCH_TREE=1)
    // =================================================================================================================
    const MgTreeMetaDev* batch_tree_meta(uint32_t bi) const noexcept {
        return dptr<const MgTreeMetaDev>(sc.batch_tree,
                                         offsetof(BatchTreeIn, meta) + uint64_t(bi) * sizeof(MgTreeMetaDev));
    }

    // Per-slot launch descriptors of layer l (paged: li = full index, SWA: li = SWA index); active_mask == nullptr =>
    // every slot. Returns the number of slots written.
    uint32_t batch_tree_descs(const MgBatchTreeLayout& lay, const bool* active_mask, bool full, uint32_t li,
                              MgBatchTreeSlotDesc (&d)[kMgBatchTreeZ]) const noexcept {
        static_assert(kMgBatchTreeZ == kMgBatchTreeMaxSlots, "one blockIdx.z per batched slot");
        uint32_t n = 0u;
        for (uint32_t bi = 0u; bi < lay.n_slots; ++bi) {
            if (active_mask != nullptr && !active_mask[bi]) continue;
            const MgBatchTreeSlice& sl = lay.slices[bi];
            MgBatchTreeSlotDesc&    o  = d[n++];
            o                          = MgBatchTreeSlotDesc{};
            o.meta                     = batch_tree_meta(bi);
            o.row_off                  = sl.row_off;
            if (full) {
                o.block_table = paged(li, sl.slot).block_table;
            } else {
                o.k_ring = slots[sl.slot]->plane(li, 0).dev_ptr<uint16_t>();
                o.v_ring = slots[sl.slot]->plane(li, 1).dev_ptr<uint16_t>();
            }
        }
        return n;
    }

    Status upload_batch_tree(const MgBatchTreeLayout& lay, const MgSpecTree* trees, const MgTreeAccept* accs) {
        static_assert(kTreePinSlots >= 4u, "unsynchronized upload_batch_tree needs >= 4 pinned slots");
        BatchTreeIn* const bti = reinterpret_cast<BatchTreeIn*>(
            static_cast<uint8_t*>(md.batch_tree.host_ptr) +
            uint64_t(batch_tree_pin_slot++ % kTreePinSlots) * kBatchTreePinStride);
        std::memset(bti, 0, sizeof(BatchTreeIn));
        for (uint32_t bi = 0u; bi < lay.n_slots; ++bi) {
            bti->meta[bi] = trees[bi].meta;
            if (accs != nullptr) {
                if (accs[bi].n_emit > 0u) {
                    mg_tree_meta_set_commit(&bti->meta[bi], accs[bi]);
                } else {
                    bti->meta[bi].n_commit = 0;
                }
            } else {
                const uint32_t off = lay.slices[bi].row_off;
                const uint32_t nn  = lay.slices[bi].n_nodes;
                for (uint32_t r = 0u; r < nn; ++r) bti->ids[off + r] = trees[bi].ids[r];
            }
        }
        return stream->copy_h2d_async(sc.batch_tree.view(0, sizeof(BatchTreeIn)), bti, sizeof(BatchTreeIn));
    }

    // ONE shared R_total <= 64 trunk pass over B_batch in [2, 4] slots: dense linears / norms / SwiGLU / lm_head stream
    // weights 1x instead of B_batch x, while per-slot QK-norm/RoPE and tree attention operate on each slot's disjoint
    // [off_i, off_i + row_stride) slice and KV cache. Every op is rows-exact => bit-identical to solo tree verify.
    Status enqueue_batch_tree_verify(const MgBatchTreeLayout& lay) {
        const uint32_t       R      = lay.total_rows;
        const cudaStream_t   s      = cs();
        const int32_t*       ids    = dptr<const int32_t>(sc.batch_tree, offsetof(BatchTreeIn, ids));
        uint16_t*            h      = dptr<uint16_t>(sc.h);
        uint16_t*            x      = dptr<uint16_t>(sc.x);
        uint16_t*            q      = dptr<uint16_t>(sc.q);
        uint16_t*            g      = dptr<uint16_t>(sc.g);
        uint16_t*            at     = dptr<uint16_t>(sc.attn);
        uint16_t*            mgp    = dptr<uint16_t>(sc.mg);
        uint16_t*            mup    = dptr<uint16_t>(sc.mu);
        void*                o      = dptr<void>(sc.o);
        float*               part   = dptr<float>(sc.partial);
        const uint64_t       pbytes = sc.partial.size;
        const float*         inv    = rope_any ? dptr<const float>(sc.inv_freq) : nullptr;
        const float          eps    = mc.rms_norm_eps;

        MGE_TRY(kn::mg_embed_nvfp4_exact(s, ids, w4(w->embed), h, R, 0, true, eps));
        PAct ax;
        PAct ah{};
        MGE_TRY(qkvg_act_from_norm(h, w->layers[0].input_norm.dev_ptr<const uint16_t>(), x, R, &ax));
        for (uint32_t l = 0; l < L; ++l) {
            const MgLayerWeights& lw   = w->layers[l];
            const bool            full = mc.is_full(l);
            const uint32_t        li   = static_cast<uint32_t>(full ? mc.full_index[l] : mc.swa_index[l]);
            uint16_t* const       k    = full ? spec_fkv(0u, li) : spec_kv(0u, li);
            uint16_t* const       v    = full ? spec_fkv(1u, li) : spec_kv(1u, li);
            MGE_TRY(verify_qkvg(ax, lw, q, k, v, g));
            const bool rope      = mc.uses_rope(l);
            bool       attn_done = false;
            if (c2r2_batch_z) {
                MgBatchTreeSlotDesc d[kMgBatchTreeZ];
                const uint32_t      nd = batch_tree_descs(lay, nullptr, full, li, d);
                MGE_TRY(kn::mg_tree_qk_norm_rope_exact_batch(s, q, k, q, k, rope ? inv : nullptr, d, nd,
                                                             lay.slot_budget, Hql, Hkvl, head_dim, rope,
                                                             mc.qk_scale_factor, 1.0f, eps));
                if (tree_attn_mma) {
                    const Status st =
                        full ? kn::mg_full_attn_tree_mma_batch(s, q, k, v, paged(li, lay.slices[0].slot), d, nd, at, part,
                                                               pbytes, lay.slot_budget, Hql, Hkvl, head_dim, sm_scale, g)
                             : kn::mg_swa_attn_tree_mma_batch(s, q, k, v, d, nd, at, part, pbytes, lay.slot_budget, Hql,
                                                              Hkvl, head_dim, cap, win, sm_scale, g);
                    if (!unsupported(st)) {  // Unsupported: nothing enqueued, the per-slot calls below decide
                        MGE_TRY(st);
                        attn_done = true;
                    }
                }
            }
            for (uint32_t bi = 0u; !attn_done && bi < lay.n_slots; ++bi) {
                const MgBatchTreeSlice& sl  = lay.slices[bi];
                const MgTreeMetaDev*    tm  = batch_tree_meta(bi);
                uint16_t* const         qi  = q + uint64_t(sl.row_off) * QDl;
                uint16_t* const         ki  = k + uint64_t(sl.row_off) * KDl;
                uint16_t* const         vi  = v + uint64_t(sl.row_off) * KDl;
                uint16_t* const         gi  = g + uint64_t(sl.row_off) * QDl;
                uint16_t* const         ati = at + uint64_t(sl.row_off) * QDl;
                if (!c2r2_batch_z) {
                    MGE_TRY(kn::mg_tree_qk_norm_rope_exact(s, qi, ki, qi, ki, rope ? inv : nullptr, sl.row_stride, Hql,
                                                           Hkvl, head_dim, tm, rope, mc.qk_scale_factor, 1.0f, eps));
                }
                bool done = false;
                if (full) {
                    if (tree_attn_mma) {
                        const Status st = kn::mg_full_attn_tree_mma(s, qi, ki, vi, paged(li, sl.slot), ati, part,
                                                                    pbytes, sl.row_stride, Hql, Hkvl, head_dim, tm,
                                                                    sm_scale, gi);
                        if (!unsupported(st)) {
                            MGE_TRY(st);
                            done = true;
                        }
                    }
                    if (!done) {
                        MGE_TRY(kn::mg_full_attn_tree_exact(s, qi, ki, vi, paged(li, sl.slot), ati, part, pbytes,
                                                            sl.row_stride, Hql, Hkvl, head_dim, tm, sm_scale, gi));
                    }
                } else {
                    const MgSlotState& sst = *slots[sl.slot];
                    uint16_t* const    kr  = sst.plane(li, 0).dev_ptr<uint16_t>();
                    uint16_t* const    vr  = sst.plane(li, 1).dev_ptr<uint16_t>();
                    if (tree_attn_mma) {
                        const Status mst = kn::mg_swa_attn_tree_mma(s, qi, ki, vi, kr, vr, ati, part, pbytes,
                                                                    sl.row_stride, Hql, Hkvl, head_dim, cap, win, tm,
                                                                    sm_scale, gi);
                        if (!unsupported(mst)) {
                            MGE_TRY(mst);
                            done = true;
                        }
                    }
                    if (!done) {
                        MGE_TRY(kn::mg_swa_attn_tree_exact(s, qi, ki, vi, kr, vr, ati, part, pbytes, sl.row_stride, Hql,
                                                           Hkvl, head_dim, cap, win, tm, sm_scale, gi));
                    }
                }
            }
            PAct aa;
            MGE_TRY(verify_act(at, QDl, R, &aa));
            MGE_TRY(verify_linear(aa, lw.o, o, odt));
            PAct am;
            MGE_TRY(allreduce_o_res_norm(R, lw.post_attn_norm, lw.pre_ff_norm, true, true, &am, gate_up_w4a4_sure(lw),
                                         use_w4a16_gate_up(R)));
            MGE_TRY(verify_gate_up(am, lw, mgp, mup));
            PAct ad;
            MGE_TRY(verify_act(mgp, Il, R, &ad));
            MGE_TRY(verify_linear(ad, lw.mlp_down, o, odt));
            const bool       last      = l + 1u == L;
            const BufferView next_w    = last ? w->final_norm : w->layers[l + 1u].input_norm;
            const bool       fuse_head = last && g11_head_quant_fuse;
            MGE_TRY(allreduce_o_res_norm(R, lw.post_ff_norm, next_w, !last, true,
                                         last ? (fuse_head ? &ah : nullptr) : &ax,
                                         last ? (fuse_head && w4a4_sure(w->lm_head))
                                              : qkvg_w4a4_sure(w->layers[l + 1u]),
                                         !last && use_w4a16_qkvg(R)));
            MGE_TRY(tap_hook(l, R));
        }
        return enqueue_head_greedy(0, R, g11_head_quant_fuse ? &ah : nullptr);
    }

    Status enqueue_batch_tree_commit(const MgBatchTreeLayout& lay, const bool* active_mask, cudaStream_t s) {
        for (uint32_t l = 0; c2r2_batch_z && l < L; ++l) {
            const bool          full = mc.is_full(l);
            const uint32_t      li   = static_cast<uint32_t>(full ? mc.full_index[l] : mc.swa_index[l]);
            MgBatchTreeSlotDesc d[kMgBatchTreeZ];
            const uint32_t      nd = batch_tree_descs(lay, active_mask, full, li, d);
            if (full) {
                MGE_TRY(kn::mg_tree_kv_commit_paged_exact_batch(s, spec_fkv(0u, li), spec_fkv(1u, li),
                                                                paged(li, lay.slices[0].slot), d, nd, lay.slot_budget,
                                                                Hkvl, head_dim));
            } else {
                MGE_TRY(kn::mg_tree_kv_commit_swa_exact_batch(s, spec_kv(0u, li), spec_kv(1u, li), d, nd,
                                                              lay.slot_budget, Hkvl, head_dim, cap));
            }
        }
        if (c2r2_batch_z) return Status::Ok();
        for (uint32_t bi = 0u; bi < lay.n_slots; ++bi) {
            if (active_mask != nullptr && !active_mask[bi]) continue;
            const MgBatchTreeSlice& sl = lay.slices[bi];
            const MgTreeMetaDev*    tm = batch_tree_meta(bi);
            const MgSlotState&      st = *slots[sl.slot];
            for (uint32_t l = 0; l < L; ++l) {
                if (mc.is_full(l)) {
                    const uint32_t fi = static_cast<uint32_t>(mc.full_index[l]);
                    MGE_TRY(kn::mg_tree_kv_commit_paged_exact(s, spec_fkv(0u, fi) + uint64_t(sl.row_off) * KDl,
                                                              spec_fkv(1u, fi) + uint64_t(sl.row_off) * KDl,
                                                              paged(fi, sl.slot), sl.row_stride, Hkvl, head_dim, tm));
                } else {
                    const uint32_t si = static_cast<uint32_t>(mc.swa_index[l]);
                    MGE_TRY(kn::mg_tree_kv_commit_swa_exact(s, spec_kv(0u, si) + uint64_t(sl.row_off) * KDl,
                                                            spec_kv(1u, si) + uint64_t(sl.row_off) * KDl,
                                                            st.plane(si, 0).dev_ptr<uint16_t>(),
                                                            st.plane(si, 1).dev_ptr<uint16_t>(), sl.row_stride, Hkvl,
                                                            head_dim, cap, tm));
                }
            }
        }
        return Status::Ok();
    }

    // Joins an aux-stream KV commit back into the main stream: explicitly through join(), else when the scope exits, so
    // no error path can leave the aux stream racing the next step's uploads / cache reads.
    struct AuxCommitJoin {
        Impl& I;
        bool  forked = false;

        explicit AuxCommitJoin(Impl& impl) noexcept : I(impl) {}
        AuxCommitJoin(const AuxCommitJoin&)            = delete;
        AuxCommitJoin& operator=(const AuxCommitJoin&) = delete;
        ~AuxCommitJoin() { (void)join(); }

        Status join() {
            if (!forked) return Status::Ok();
            forked         = false;
            const Status s = I.join_tree_commit(true);
            // No device-side join: a host wait for the aux stream gives the same ordering.
            return s.ok() ? s : I.ovl.aux->synchronize();
        }
    };

    // `on` (default: the main stream) owns the graph; fn must enqueue on that same stream.
    Status run_batch_tree_graph(uint32_t kind, const MgBatchTreeLayout& lay, const std::function<Status()>& fn,
                                CudaStream* on = nullptr) {
        if (!df_graphs || !lay.graph_eligible) return fn();
        CudaStream& gs = on != nullptr ? *on : *stream;
        GraphKey    key{};
        key.step_kind    = static_cast<uint8_t>(kind);
        key.rows         = static_cast<uint16_t>(lay.total_rows);
        key.batch_bucket = lay.slot_mask;
        key.spec_mode    = static_cast<uint8_t>(SpecMode::DFlash);
        key.flags        = static_cast<uint8_t>(lay.n_slots);
        if (gs.has_graph(key)) {
            ++graph_launches;
            return gs.launch_graph(key);
        }
        if (!mg_batch_tree_may_capture(df_graphs, lay.graph_eligible, batch_tree_graph_captures)) {
            return fn();  // strict cap reached: stay eager rather than growing the non-evicting graph pool
        }
        ++batch_tree_graph_captures;
        ++graph_captures;
        return gs.capture_and_launch(key, fn);
    }

    void prof_report() {
        const double   n  = prof.steps > 0u ? double(prof.steps) : 1.0;
        const uint64_t tn = prof.tree_steps - prof.chain_steps;  // non-chain64 tree steps (tree_nodes_sum / tree_k_sum)
        const double   nt = tn > 0u ? double(tn) : 1.0;
        std::fprintf(stderr,
                     "[muse_glimmer prof] rank %u: %llu spec steps (%llu tree, %llu batch_tree, %llu smart, "
                     "%llu hybrid, %llu chain64) draft %.3f verify %.3f commit %.3f ingest %.3f ms/step | "
                     "%.2f tok/step, %.1f%% drafts accepted | avgR %.1f avgK %.1f gsteps %llu\n",
                     rank, static_cast<unsigned long long>(prof.steps), static_cast<unsigned long long>(prof.tree_steps),
                     static_cast<unsigned long long>(prof.batch_tree_steps),
                     static_cast<unsigned long long>(prof.smart_steps),
                     static_cast<unsigned long long>(prof.hybrid_steps),
                     static_cast<unsigned long long>(prof.chain_steps),
                     prof.draft / n, prof.verify / n, prof.commit / n, prof.ingest / n, double(prof.tokens) / n,
                     prof.drafts > 0u ? 100.0 * double(prof.accepted) / double(prof.drafts) : 0.0,
                     double(prof.tree_nodes_sum) / nt, double(prof.tree_k_sum) / nt,
                     static_cast<unsigned long long>(prof.graft_steps));
        prof = Prof{};
    }

    // DFlash-2 prefill ingest of the pass that just ran (rows [p, p + m), taps rows [0, m)): only positions >= lo (the
    // window of the first anchor) are ingested; earlier ones are skipped (skip_to), later chunks append.
    Status df_ingest_prefill(uint32_t slot, uint32_t p, uint32_t m, uint32_t lo) {
        if (df == nullptr || lo == UINT32_MAX) return Status::Ok();
        const uint32_t a = std::max(p, lo), e = p + m;
        if (a >= e) return Status::Ok();
        if (df->slot_kv_len(slot) > a) MGE_TRY(df->truncate_slot(slot, a));
        if (df->slot_kv_len(slot) < a) MGE_TRY(df->skip_to(slot, a));
        return df->ingest_append(*stream, slot, a, e - a, a - p);
    }

    // Prefill chunk of n rows at pos0 (mg_mma path, eager).
    Status run_prefill(uint32_t slot, const int32_t* ids, uint32_t n, uint32_t pos0) {
        MGE_TRY(stream->synchronize());
        std::memcpy(md.pids.host_ptr, ids, size_t(n) * 4u);
        MGE_TRY(stream->copy_h2d_async(sc.pids.view(0, uint64_t(n) * 4u), md.pids.host_ptr, uint64_t(n) * 4u));
        return enqueue_layers(slot, n, false, static_cast<int32_t>(pos0));
    }

    // Commit n prompt rows at pos0 == the slot's seq_len (exact sub-passes of <= 16 rows or one prefill chunk).
    // df_lo != UINT32_MAX: DFlash-2 ingest of each pass's rows >= df_lo (df_ingest_prefill).
    Status run_rows(uint32_t slot, const int32_t* ids, uint32_t n, uint32_t pos0, bool exact,
                    uint32_t df_lo = UINT32_MAX) {
        if (exact || n <= kRows) {
            for (uint32_t o = 0; o < n; o += kRows) {
                const uint32_t m = std::min(kRows, n - o);
                MGE_TRY(run_exact(slot, ids + o, m, pos0 + o, Head::None));
                MGE_TRY(df_ingest_prefill(slot, pos0 + o, m, df_lo));
            }
            return Status::Ok();
        }
        {
            const MgTapClipScope clip(tap_clip_first, c2r1_tap_clip ? mg_c2r1_tap_first_row(pos0, df_lo) : 0u);
            MGE_TRY(run_prefill(slot, ids, n, pos0));
        }
        if (pf_prof_active) {
            MGE_TRY(stream->synchronize());
            pf_prof_t = Clock::now();
        }
        MGE_TRY(df_ingest_prefill(slot, pos0, n, df_lo));
        return pf_lap(&pf_prof.dflash_ingest);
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

    // Stop-token membership alone (min_tokens not applied).
    bool is_stop_id(const SamplingParams& sp, int32_t tok) const {
        if (!sp.ignore_eos && mc.is_stop(tok)) return true;
        return std::find(sp.stop_token_ids.begin(), sp.stop_token_ids.end(), tok) != sp.stop_token_ids.end();
    }

    // `a.gen` already counts `tok`.
    bool is_stop(const Active& a, int32_t tok) const {
        const SamplingParams& sp = a.req.sampling;
        return !host_sampling::min_tokens_blocks_stop(a.gen, sp.min_tokens) && is_stop_id(sp, tok);
    }

    // Accepted drafts of the verified block `toks[0 .. n_acc]` that emit() will deliver. Call before the block is emitted:
    // the final event already carries the request's spec counters.
    uint32_t delivered_drafts(const Active& a, const int32_t* toks, uint32_t n_acc) const {
        const SamplingParams& sp     = a.req.sampling;
        const uint32_t        budget = a.cancel_latched ? 1u : remaining(a);
        return host_sampling::delivered_accepts(
            n_acc, host_sampling::deliverable_count(toks, n_acc + 1u, a.gen, sp.min_tokens, budget,
                                                    [&](int32_t t) { return is_stop_id(sp, t); }));
    }

    uint32_t remaining(const Active& a) const {
        const uint32_t by_tokens = a.req.sampling.max_tokens > a.gen ? a.req.sampling.max_tokens - a.gen : 0u;
        const uint32_t seq = a.slot < slots.size() ? slots[a.slot]->cursor.seq_len : 0u;
        const uint32_t by_ctx = cfg.max_model_len > seq + 1u ? cfg.max_model_len - seq - 1u : 0u;
        return std::min(by_tokens, by_ctx);
    }

    void set_status(uint32_t slot, bool busy, uint32_t prompt, uint32_t decoded, uint32_t cached = 0u) {
        if (slot >= status.size()) return;
        std::lock_guard<std::mutex> lk(state_mu);
        status[slot].is_processing = busy;
        status[slot].prompt_tokens = prompt;
        status[slot].cached_tokens = cached;
        status[slot].decoded_tokens = decoded;
    }

    // =================================================================================================================
    // Prefix cache (RecurrentPrefixCache + MgStateCodec + whole full-attention KV pages + optional DFlash-2 KV ring)
    // =================================================================================================================
    static constexpr uint64_t align_up_snap(uint64_t v) noexcept {
        return (v + kMgSnapshotAlign - 1u) / kMgSnapshotAlign * kMgSnapshotAlign;
    }

    static FullLayerKVViews codec_pool_views(void* ctx, const SequenceKVState&, uint32_t layer) {
        const auto* self = static_cast<const Impl*>(ctx);
        FullLayerKVViews v{};
        if (layer < self->mc.num_full_layers && self->kv_plane_bytes > 0u) {
            v.kv_cache_k = self->kv_pool.view((uint64_t(layer) * 2u + 0u) * self->kv_plane_bytes, self->kv_plane_bytes);
            v.kv_cache_v = self->kv_pool.view((uint64_t(layer) * 2u + 1u) * self->kv_plane_bytes, self->kv_plane_bytes);
        }
        return v;
    }

    SequenceKVState make_seq_kv(uint32_t slot, uint32_t seq_len) const {
        SequenceKVState kv{};
        kv.seq_len  = seq_len;
        kv.kv_dtype = KVDtype::BF16;
        kv.family   = slots[slot].get();
        kv.full_page_ids.resize(max_blocks);
        for (uint32_t b = 0u; b < max_blocks; ++b) {
            kv.full_page_ids[b] = static_cast<int32_t>(slot * max_blocks + b);
        }
        return kv;
    }

    // Looks up the longest cached prefix <= min(prompt_len - 1, prefill_end) (leaving >= 1 tail token so logits and
    // DFlash taps are 100% fresh and 0-bit identical to cold prefill), restores via MgStateCodec + whole full-attention
    // pages + optional DFlash-2 KV ring, and updates cached_tokens + Prometheus metrics.
    void lookup_and_restore_prefix(Active& a) {
        if (!prefix_cache_on || !codec || !a.allow_prefix_cache || a.prompt_len < 2u || a.prefill_end == 0u) return;
        {
            std::lock_guard<std::mutex> lk(state_mu);
            metrics.prefix_cache_queries_tot += a.prompt_len;
        }
        const uint32_t max_match = std::min<uint32_t>(a.prompt_len - 1u, a.prefill_end);
        // Only wait for an in-flight background snapshot when this prompt shares its exact prefix; disjoint
        // arriving prompts pay 0 ms TTFT stall.
        if (async_snap_on && snap_worker.busy() && inflight_snap_ids != nullptr &&
            mg_prefix_overlaps_inflight(std::span<const int32_t>(a.toks.data(), a.prompt_len), max_match,
                                        *inflight_snap_ids)) {
            snap_worker.wait_idle();
        }
        if (async_snap_on && !snap_worker.busy()) inflight_snap_ids.reset();

        armature::cache::RecurrentPrefixMatch match;
        const Status lst =
            prefix_cache.lookup_longest(std::span<const int32_t>(a.toks.data(), a.prompt_len), max_match, &match);
        if (!lst.ok() || match.matched_tokens == 0u || match.matched_tokens > max_match) return;

        const uint32_t M = static_cast<uint32_t>(match.matched_tokens);
        const MgStateCodec::Layout L = MgStateCodec::compute_layout(mc, pt, M);
        const uint64_t row_bytes = uint64_t(Hkvl) * head_dim * 2u;
        const uint64_t full_pages_bytes = uint64_t(mc.num_full_layers) * 2u * uint64_t(L.base) * row_bytes;
        const uint64_t full_pages_aligned = align_up_snap(full_pages_bytes);
        const uint64_t want_df_bytes = df ? df->slot_snapshot_bytes(M) : 0u;
        const uint64_t df_aligned = align_up_snap(want_df_bytes);
        const uint64_t want_total = L.total + full_pages_aligned + df_aligned;

        if (match.meta.user_meta[0] != uint64_t(M) || match.meta.user_meta[1] != L.total ||
            match.meta.user_meta[2] != full_pages_bytes || match.meta.user_meta[3] != want_df_bytes ||
            match.payload_bytes != want_total || match.payload == nullptr) {
            return;
        }

        RecurrentStateSnapshot snap;
        Status rst = Status::Ok();
        try {
            rst = cache::AlignedBuffer::allocate(L.total, &snap.payload);
        } catch (const std::bad_alloc&) {
            rst = Status::Err(ErrorCode::OutOfMemory, "muse_glimmer prefix restore: std::bad_alloc");
        }
        if (rst.ok()) {
            std::memcpy(snap.payload.ptr, match.payload.get(), static_cast<size_t>(L.total));
            MgStateCodec::describe_snapshot(L, M, &snap);
            SequenceKVState kv = make_seq_kv(a.slot, M);
            rst = codec->restore(kv, *stream, snap, M);
        }
        if (rst.ok() && full_pages_bytes > 0u) {
            const uint8_t* src = match.payload.get() + L.total;
            const uint64_t slot_off = uint64_t(a.slot) * max_blocks * pt * row_bytes;
            const uint64_t copy_len = uint64_t(L.base) * row_bytes;
            for (uint32_t f = 0u; f < mc.num_full_layers && rst.ok(); ++f) {
                for (uint32_t kvi = 0u; kvi < 2u && rst.ok(); ++kvi) {
                    const uint64_t plane_off = (uint64_t(f) * 2u + kvi) * kv_plane_bytes;
                    rst = stream->copy_h2d_async(kv_pool.view(plane_off + slot_off, copy_len), src, copy_len);
                    src += copy_len;
                }
            }
            if (rst.ok()) rst = stream->synchronize();
        }
        if (rst.ok() && want_df_bytes > 0u) {
            const uint8_t* df_src = match.payload.get() + L.total + full_pages_aligned;
            rst = df->import_slot_kv(*stream, a.slot, M, df_src, want_df_bytes);
        } else if (rst.ok() && df != nullptr) {
            rst = df->skip_to(a.slot, M);
        }
        if (!rst.ok()) {
            slots[a.slot]->reset();
            if (df) df->reset_slot(a.slot);
            return;
        }

        a.prefill_done    = M;
        a.cached_tokens   = M;
        a.m.cached_tokens = M;
        if (match.from_ssd) {
            a.m.ssd_load_ms    = match.ssd_secs * 1000.0;
            a.m.ssd_read_bytes = match.ssd_bytes;
        }
        std::lock_guard<std::mutex> lk(state_mu);
        metrics.prefix_cache_hits_total += M;
        if (match.from_ssd) {
            metrics.ssd_cache_hits_total     += 1u;
            metrics.ssd_cache_read_bytes_tot += match.ssd_bytes;
            metrics.ssd_cache_read_secs_tot  += match.ssd_secs;
        }
    }

    // Ensures `snap_stage` holds at least `total_bytes` of pinned/aligned host memory, guarded by OomGuard and
    // try/catch(bad_alloc) so an OOM condition skips caching cleanly instead of terminating the server.
    // Precondition: `!snap_worker.busy()` (caller owns exclusive access to `snap_stage`).
    bool ensure_snap_stage(uint64_t total_bytes) noexcept {
        if (total_bytes == 0u || dev == nullptr) return false;
        const uint64_t stage_delta = (snap_stage.size < total_bytes) ? total_bytes : 0u;
        const uint64_t ram_copy    = (cfg.ram_cache_max_bytes >= total_bytes) ? total_bytes : 0u;
        const uint64_t need_bytes  = stage_delta + ram_copy;
        if (need_bytes > 0u) {
            const Status ost = OomGuard::check_budget(need_bytes, OomGuard::recommended_os_reserve_bytes(),
                                                      "muse_glimmer prefix snapshot");
            if (!ost.ok()) {
                snap_worker.note_error(ost);
                return false;
            }
        }
        if (snap_stage.size >= total_bytes && snap_stage.host_ptr != nullptr) return true;
        // A staging D2H of an earlier capture may still be in flight: never unpin / free its destination under the DMA.
        if (stream != nullptr) (void)stream->synchronize();
        snap_stage = CudaBuffer{};
        try {
            Status ast = dev->alloc_pinned_mapped(total_bytes, &snap_stage);
            if (!ast.ok()) ast = dev->alloc_unwired_host(total_bytes, &snap_stage);
            if (!ast.ok() || snap_stage.host_ptr == nullptr || snap_stage.size < total_bytes) {
                snap_stage = CudaBuffer{};
                snap_worker.note_error(
                    ast.ok() ? Status::Err(ErrorCode::OutOfMemory, "muse_glimmer prefix snapshot: null staging buffer")
                             : ast);
                return false;
            }
            return true;
        } catch (const std::bad_alloc&) {
            snap_stage = CudaBuffer{};
            snap_worker.note_error(Status::Err(ErrorCode::OutOfMemory, "muse_glimmer prefix snapshot: std::bad_alloc"));
            return false;
        }
    }

    // Captures a prompt-boundary snapshot at `snap_len` tokens (after prefill has committed [0, snap_len)).
    // Async offload (default ON; rollback STATOR_NO_MG_ASYNC_SNAP=1): stages D2H directly into the reusable pinned
    // buffer on `*stream` (zero page faults, zero CPU sync before token 0), records `snap_ev`, and hands event wait
    // + BLAKE3 / RAM / SSD `prefix_cache.put()` to `snap_worker`.
    // Once the first copy is enqueued, every exit that does not hand `snap_stage` to `snap_worker` must drain the stream:
    // an idle worker means "`snap_stage` is free", so the next capture would overwrite (or free) it under the DMA.
    void capture_prefix_snapshot(const Active& a, uint32_t snap_len) {
        if (!mg_should_capture_prefix(prefix_cache_on, a.allow_prefix_cache, snap_len, a.cached_tokens,
                                      prefix_min_tokens)) {
            return;
        }
        if (!codec || snap_len > a.prompt_len || slots[a.slot]->cursor.seq_len < snap_len) return;
        const std::span<const int32_t> pfx(a.toks.data(), snap_len);
        if (prefix_cache.contains(pfx)) return;
        if (async_snap_on && snap_worker.busy()) {
            snap_worker.note_drop();  // never stall TTFT or concurrent prefills behind a busy background commit
            return;
        }

        const MgStateCodec::Layout L = MgStateCodec::compute_layout(mc, pt, snap_len);
        const uint64_t row_bytes = uint64_t(Hkvl) * head_dim * 2u;
        const uint64_t full_pages_bytes = uint64_t(mc.num_full_layers) * 2u * uint64_t(L.base) * row_bytes;
        const uint64_t full_pages_aligned = align_up_snap(full_pages_bytes);
        const uint64_t df_bytes = (df && df->slot_kv_len(a.slot) >= snap_len) ? df->slot_snapshot_bytes(snap_len) : 0u;
        if (df != nullptr && df_bytes == 0u && snap_len > 0u && df->slot_snapshot_bytes(snap_len) > 0u) return;
        const uint64_t df_aligned = align_up_snap(df_bytes);
        const uint64_t total_bytes = L.total + full_pages_aligned + df_aligned;
        const bool     fits_ram = (cfg.ram_cache_max_bytes > 0u && total_bytes <= cfg.ram_cache_max_bytes);
        const bool     fits_ssd = (!cfg.ssd_cache_dir.empty() && total_bytes <= cfg.ssd_cache_max_bytes);
        if (!fits_ram && !fits_ssd) return;
        if (!ensure_snap_stage(total_bytes)) return;

        auto* const dst_base = static_cast<uint8_t*>(snap_stage.host_ptr);
        const SequenceKVState kv = make_seq_kv(a.slot, snap_len);
        Status st = codec->stage_d2h_async(*stream, kv, snap_len, dst_base, L.total);
        if (st.ok() && full_pages_bytes > 0u) {
            uint8_t*       dst      = dst_base + L.total;
            const uint64_t slot_off = uint64_t(a.slot) * max_blocks * pt * row_bytes;
            const uint64_t copy_len = uint64_t(L.base) * row_bytes;
            for (uint32_t f = 0u; f < mc.num_full_layers && st.ok(); ++f) {
                for (uint32_t kvi = 0u; kvi < 2u && st.ok(); ++kvi) {
                    const uint64_t plane_off = (uint64_t(f) * 2u + kvi) * kv_plane_bytes;
                    st = stream->copy_d2h_async(dst, kv_pool.view(plane_off + slot_off, copy_len), copy_len);
                    dst += copy_len;
                }
            }
            if (st.ok() && full_pages_aligned > full_pages_bytes) {
                std::memset(dst_base + L.total + full_pages_bytes, 0,
                            static_cast<size_t>(full_pages_aligned - full_pages_bytes));
            }
        }
        if (st.ok() && df_bytes > 0u) {
            st = df->export_slot_kv_async(*stream, a.slot, snap_len, dst_base + L.total + full_pages_aligned, df_bytes);
            if (st.ok() && df_aligned > df_bytes) {
                std::memset(dst_base + L.total + full_pages_aligned + df_bytes, 0,
                            static_cast<size_t>(df_aligned - df_bytes));
            }
        }
        if (!st.ok()) {
            (void)stream->synchronize();
            snap_worker.note_error(st);
            return;
        }

        armature::cache::RecurrentEntryMeta meta{};
        meta.user_meta = {uint64_t(snap_len), L.total, full_pages_bytes, df_bytes};

        if (async_snap_on) {
#if STATOR_HAS_CUDA
            if (snap_ev != nullptr) {
                const cudaError_t er = cudaEventRecord(static_cast<cudaEvent_t>(snap_ev),
                                                       static_cast<cudaStream_t>(stream->raw_stream()));
                if (er != cudaSuccess) {
                    (void)stream->synchronize();
                    snap_worker.note_error(
                        Status::Err(ErrorCode::BackendError,
                                    std::string("muse_glimmer prefix snapshot: cudaEventRecord: ") +
                                        cudaGetErrorString(er)));
                    return;
                }
            } else {
                if (!stream->synchronize().ok()) return;
            }
#endif
            std::shared_ptr<std::vector<int32_t>> pfx_ids;
            try {
                pfx_ids = std::make_shared<std::vector<int32_t>>(a.toks.begin(), a.toks.begin() + snap_len);
            } catch (const std::bad_alloc&) {
                (void)stream->synchronize();
                snap_worker.note_error(
                    Status::Err(ErrorCode::OutOfMemory, "muse_glimmer prefix snapshot: prefix copy bad_alloc"));
                return;
            }
            inflight_snap_ids = pfx_ids;
            const bool queued = snap_worker.try_submit([this, pfx_ids, total_bytes, meta]() -> Status {
#if STATOR_HAS_CUDA
                if (snap_ev != nullptr) {
                    const cudaError_t er = cudaEventSynchronize(static_cast<cudaEvent_t>(snap_ev));
                    if (er != cudaSuccess) {
                        return Status::Err(ErrorCode::BackendError,
                                           std::string("muse_glimmer prefix snapshot: cudaEventSynchronize: ") +
                                               cudaGetErrorString(er));
                    }
                }
#endif
                try {
                    return prefix_cache.put(
                        std::span<const int32_t>(pfx_ids->data(), pfx_ids->size()),
                        std::span<const uint8_t>(static_cast<const uint8_t*>(snap_stage.host_ptr),
                                                 static_cast<size_t>(total_bytes)),
                        meta, /*pinned=*/false);
                } catch (const std::bad_alloc&) {
                    return Status::Err(ErrorCode::OutOfMemory, "muse_glimmer prefix cache put: std::bad_alloc");
                }
            });
            if (!queued) {
                (void)stream->synchronize();
                inflight_snap_ids.reset();
                snap_worker.note_drop();
            }
            return;
        }

        // Synchronous rollback path (STATOR_NO_MG_ASYNC_SNAP=1).
        if (!stream->synchronize().ok()) return;
        try {
            (void)prefix_cache.put(
                pfx, std::span<const uint8_t>(dst_base, static_cast<size_t>(total_bytes)), meta, /*pinned=*/false);
        } catch (const std::bad_alloc&) {
            snap_worker.note_error(Status::Err(ErrorCode::OutOfMemory, "muse_glimmer prefix cache put: std::bad_alloc"));
        }
    }

    // =================================================================================================================
    // Round 1: MorphSpec drafting + lazily deferred DFlash-2 ingest (TP = 1)
    // =================================================================================================================
    // One drafter per slot over a shared vocabulary table and session corpus. Without a readable tokenizer the table stays
    // null: the exact-match and context-mixing channels still work, the identifier-morphism channel does not.
    void init_morph(uint32_t nslots, const BundleInfo& info) {
        namespace mc2 = armature::cache;
        namespace fs  = std::filesystem;
        std::unique_ptr<Tokenizer> tok;
        std::vector<fs::path>      dirs;
        if (!cfg.tokenizer_dir.empty()) dirs.emplace_back(cfg.tokenizer_dir);
        if (!info.path.empty()) {
            std::error_code ec;
            const fs::path  p = info.path;
            dirs.push_back(fs::is_directory(p, ec) ? p : p.parent_path());
            dirs.push_back(dirs.back() / "tokenizer");
        }
        for (const fs::path& dir : dirs) {
            if (load_muse_glimmer_tokenizer(dir.string(), &tok, true).ok() && tok) break;
            tok.reset();
        }
        std::shared_ptr<const mc2::MorphVocabTable> vocab;
        if (tok && tok->vocab_size_real() > 0u && tok->vocab_size_real() <= V)
            vocab = mc2::MorphVocabTable::from_tokenizer(*tok, mc.stop_token_ids);
        if (!vocab) std::fprintf(stderr, "[muse_glimmer] MorphSpec: no tokenizer found, identifier morphism disabled\n");
        const mc2::MorphSpecConfig c =
            nslots >= 8u ? mc2::MorphSpecConfig::compact_slot_preset() : mc2::MorphSpecConfig::default_preset();
        morph_corpus = std::make_shared<mc2::MorphSessionCorpus>(mc2::MorphSpecConfig::default_preset(), vocab);
        morph.clear();
        morph.resize(nslots);
        for (MorphSlot& ms : morph)
            ms.d = std::make_unique<mc2::MorphSpecDrafter>(c, mc.stop_token_ids, vocab, morph_corpus);
        morph_verify_curve = mg_default_verify_curve();
        morph_draft_ema    = mg_default_draft_ema();
        if (const char* e = std::getenv(kMgR1MorphDraftMsEnv); e != nullptr && e[0] != '\0') {
            char*        end = nullptr;
            const double v   = std::strtod(e, &end);
            if (end != e && *end == '\0' && v >= 0.0 && v <= 1000.0) {
                morph_cost.draft_ms             = v;
                morph_draft_ema.default_base_ms = v;
            }
        }
    }

    bool morph_on(const Active& a) const noexcept { return r1_morph && a.slot < morph.size(); }

    // Brings the slot's drafter up to Active::toks (first call of a sequence: reset + prompt). Every emission path only
    // appends to toks, so this one call per step covers spec, batched, plain and first-token emissions.
    void morph_sync(const Active& a) const {
        if (!morph_on(a)) return;
        MorphSlot&     ms = morph[a.slot];
        const uint32_t n  = static_cast<uint32_t>(a.toks.size());
        if (ms.len == 0u) {
            ms.d->reset();
            std::vector<int32_t> stops = mc.stop_token_ids;
            stops.insert(stops.end(), a.req.sampling.stop_token_ids.begin(), a.req.sampling.stop_token_ids.end());
            ms.d->set_stop_ids(stops);
            ms.d->ingest_prompt(a.toks);
        } else if (ms.len < n) {
            ms.d->ingest_committed(std::span<const int32_t>(a.toks).subspan(ms.len));
        }
        ms.len = n;
    }

    // The slot's chain for the current history (proposed once per step: the worker plans a slot twice at c >= 2).
    const MorphSlot& morph_chain(const Active& a) const {
        MorphSlot&     ms = morph[a.slot];
        const uint32_t n  = static_cast<uint32_t>(a.toks.size());
        morph_sync(a);
        if (ms.chain_len != n) {
            ms.chain_len         = n;
            ms.chain_exp         = 0.0;
            const uint32_t room  = remaining(a) > 0u ? remaining(a) - 1u : 0u;
            const uint32_t max_k = std::min({kMgTreeMaxChain, df->suffix_max_k(), room});
            ms.chain_n = max_k > 0u
                             ? ms.d->propose_chain_with_probs(std::span<int32_t>(ms.chain, max_k),
                                                              std::span<float>(ms.chain_probs, max_k), &ms.chain_exp)
                             : 0u;
            for (uint32_t i = 0; i < ms.chain_n; ++i) {
                if (ms.chain[i] >= 0 && static_cast<uint32_t>(ms.chain[i]) < V) continue;
                ms.chain_n = i;
                ms.chain_exp = std::min(ms.chain_exp, double(i));
            }
        }
        return ms;
    }

    // Learns from ALL verified rows of a T = 0 step (off-path tree rows included) and updates the acceptance statistics.
    // Must run before the emitted tokens reach morph_sync. tree == nullptr: linear pass of draft[0 .. k).
    void morph_observe(const Active& a, const MgSpecTree* tree, const int32_t* draft, uint32_t k, const int32_t* tgt,
                       const MgTreeAccept* acc, uint32_t n_acc) {
        if (!morph_on(a) || morph[a.slot].len != a.toks.size()) return;
        armature::cache::MorphSpecDrafter& d = *morph[a.slot].d;
        if (tree == nullptr) {
            d.observe_verify_greedy(std::span<const int32_t>(draft, k), std::span<const int32_t>(tgt, k + 1u), n_acc);
            return;
        }
        armature::cache::DraftTreeNode nodes[kMgTreeMaxNodes];
        const uint32_t                 nn = mg_morph_tree_nodes(*tree, nodes);
        uint32_t                       path[kMgTreeMaxEmit];
        for (uint32_t i = 0; i < n_acc; ++i) path[i] = static_cast<uint32_t>(acc->path_nodes[i + 1u] - 1);
        d.observe_verify_tree_greedy(std::span<const armature::cache::DraftTreeNode>(nodes, nn),
                                     std::span<const int32_t>(tgt, tree->n_nodes),
                                     std::span<const uint32_t>(path, n_acc));
    }
    void morph_outcome(const Active& a, bool from_morph, uint32_t k, uint32_t n_acc) {
        if (!morph_on(a)) return;
        MorphSlot& ms = morph[a.slot];
        ms.d->record_outcome(from_morph ? k : 0u, from_morph ? n_acc : 0u);
        if (from_morph) {
            morph_bypass_steps += 1u;
        } else {
            ms.neural_ema += kMgNeuralAcceptAlpha * (double(n_acc) - ms.neural_ema);
        }
    }

    // Up to gmax tokens of the chain as the first suffix graft; returns the graft length (0 = none).
    uint32_t morph_graft(const Active& a, uint32_t gmax, int32_t* out) const {
        if (!morph_on(a)) return 0u;
        const MorphSlot& ms = morph_chain(a);
        const uint32_t   n  = std::min(ms.chain_n, gmax);
        std::copy_n(ms.chain, n, out);
        return n;
    }

    // Round 2: populate up to kMgMaxSuffixGrafts (4) disjoint comb grafts via MorphSpecDrafter::propose_multi_grafts
    // (or Round 1 single morph_graft under STATOR_NO_MG_R2_MULTI_GRAFT=1), topping up any remaining slots from
    // df->suffix_candidates without duplicating first tokens.
    void morph_fill_grafts(const Active& a, const int32_t* dflash_chain, uint32_t k, uint32_t gmax,
                           int32_t (&out_ids)[kMgMaxSuffixGrafts][kMgDfMaxBlock],
                           uint32_t (&out_len)[kMgMaxSuffixGrafts], uint32_t* out_count,
                           uint32_t* out_from_multi = nullptr) const {
        *out_count = 0u;
        if (out_from_multi != nullptr) *out_from_multi = 0u;
        if (!df_suffix || gmax == 0u) return;
        const uint32_t dcap = std::min<uint32_t>(gmax, kMgDfMaxK);
        if (r2_multi_graft && morph_on(a)) {
            morph_sync(a);
            const uint32_t spine_len = adaptive_tree32 ? std::min<uint32_t>(k, adap.min_spine) : k;
            const std::span<const int32_t> spine =
                (dflash_chain != nullptr && spine_len > 0u) ? std::span<const int32_t>(dflash_chain, spine_len)
                                                            : std::span<const int32_t>{};
            const MgMultiGraftPack pk = mg_propose_multi_grafts_pack(*morph[a.slot].d, dcap, V, spine);
            if (pk.count > 0u) r2_multi_graft_branches += pk.count;
            if (out_from_multi != nullptr) *out_from_multi = pk.count;
            for (uint32_t gi = 0u; gi < pk.count && *out_count < kMgMaxSuffixGrafts; ++gi) {
                const uint32_t idx = (*out_count)++;
                out_len[idx]       = pk.len[gi];
                for (uint32_t j = 0u; j < pk.len[gi]; ++j) out_ids[idx][j] = pk.ids[gi][j];
            }
        } else if (morph_on(a)) {
            if (const uint32_t mg = morph_graft(a, dcap, out_ids[0]); mg > 0u) {
                out_len[0] = mg;
                *out_count = 1u;
            }
        }
        if (*out_count < kMgMaxSuffixGrafts) {
            mg_df_detail::SuffixMultiMatch mm[kMgMaxSuffixGrafts];
            const uint32_t found = df->suffix_candidates(a.toks, dcap, kMgMaxSuffixGrafts, mm);
            for (uint32_t si = 0u; si < found && *out_count < kMgMaxSuffixGrafts; ++si) {
                const uint32_t gl = std::min(mm[si].n, dcap);
                if (gl == 0u) continue;
                bool dup_first = false;
                for (uint32_t ei = 0u; ei < *out_count; ++ei) {
                    if (out_ids[ei][0] == mm[si].ids[0]) {
                        dup_first = true;
                        break;
                    }
                }
                if (dup_first) continue;
                const uint32_t idx = (*out_count)++;
                out_len[idx]       = gl;
                for (uint32_t j = 0u; j < gl; ++j) out_ids[idx][j] = mm[si].ids[j];
            }
        }
    }

    // #2 comb teeth of a DFlash-2 chain: a more probable MorphSpec candidate becomes the #2 and the neural runner-up moves
    // to #3 (the old #3 to #4). alt1_probs keeps the neural value, a lower bound of the new tooth's probability.
    void morph_teeth(const Active& a, const int32_t* chain, uint32_t k, const float* alt1_probs, int32_t* alt1,
                     int32_t* alt2, int32_t* alt3) const {
        if (!morph_on(a) || k == 0u) return;
        morph_sync(a);
        int32_t t[kMgDfMaxBlock];
        std::copy_n(alt1, k, t);
        morph[a.slot].d->augment_neural_comb(std::span<const int32_t>(chain, k), std::span<const float>(alt1_probs, k),
                                             std::span<int32_t>(t, k));
        for (uint32_t i = 0; i < k; ++i) {
            if (t[i] == alt1[i] || t[i] < 0 || static_cast<uint32_t>(t[i]) >= V) continue;
            if (t[i] != alt2[i]) alt3[i] = alt2[i];
            alt2[i] = alt1[i];
            alt1[i] = t[i];
        }
    }

    // Positions the drafter context covers once its pending rows are replayed.
    uint32_t df_ctx_len(uint32_t slot) const noexcept {
        return df->slot_kv_len(slot) + (slot < morph.size() ? morph[slot].taps.rows : 0u);
    }
    uint32_t pending_row0(uint32_t slot) const noexcept { return Rmax + slot * kMgPendingTapRows; }

    // Replays the slot's deferred rows with the calls the eager path would have made (see MgPendingTaps). Required before
    // every propose / ingest of the slot.
    Status df_flush(uint32_t slot) {
        if (slot >= morph.size()) return Status::Ok();
        MgPendingTaps& pt = morph[slot].taps;
        while (!pt.empty()) {
            const MgPendingTaps::Call c = pt.next();
            if (c.n == 0u) return Status::Err(ErrorCode::BackendError, "muse_glimmer dflash: bad deferred ingest record");
            MGE_TRY(df->ingest(*stream, slot, c.pos, c.n, pending_row0(slot) + c.row));
            pt.advance(c.n);
        }
        return Status::Ok();
    }

    // Drafter ingest of a spec step's rows (taps rows [0, n) = positions [P, P + n)). A bypass step defers it: only the tap
    // rows are saved, and a sequence that ends before DFlash-2 runs again never pays for them.
    Status df_ingest_step(uint32_t slot, uint32_t P, uint32_t n, bool defer) {
        if (defer && slot < morph.size()) {
            MgPendingTaps& pt = morph[slot].taps;
            if (!pt.can_append(P, n)) MGE_TRY(df_flush(slot));
            if (pt.can_append(P, n)) {
                const uint64_t rb = uint64_t(df_T) * D * 2u;
                const uint64_t at = uint64_t(pending_row0(slot)) + pt.rows;
                MGE_TRY(stream->copy_d2d_async(sc.taps.view(at * rb, n * rb), sc.taps.view(0, n * rb), n * rb));
                (void)pt.append(P, n);
                return Status::Ok();
            }
        }
        MGE_TRY(df_flush(slot));
        return df->ingest(*stream, slot, P, n, 0u);
    }

    Status acquire_slot(uint32_t* out) {
        for (uint32_t i = 0; i < slot_busy.size(); ++i) {
            if (slot_busy[i] == 0u) {
                slot_busy[i] = 1u;
                slots[i]->reset();
                if (df) df->reset_slot(i);
                if (i < morph.size()) {
                    MorphSlot& ms = morph[i];
                    ms.len = ms.chain_len = ms.chain_n = 0u;
                    ms.neural_ema = kMgNeuralAcceptPrior;
                    ms.taps.clear();
                }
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
        a.timing.on_finish(a.gen, now_ns());
        a.m.prompt_ms = a.timing.prompt_ms;
        a.m.decode_ms = a.timing.decode_ms;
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
        // L2 n-gram corpus, after the final event so it never delays the reply.
        if (morph_corpus && a.events && fr != FinishReason::Error && a.gen > 0u) morph_corpus->publish_sequence(a.toks);
    }

    // Emit one token; true when the request finished.
    bool emit(Active& a, int32_t tok) {
        if (a.gen == 0u) {
            a.timing.on_emit(0u, now_ns());
            a.m.prompt_ms = a.timing.prompt_ms;
        }
        a.toks.push_back(tok);
        a.gen += 1u;
        {
            std::lock_guard<std::mutex> lk(state_mu);
            metrics.generation_tokens_total += 1u;
        }
        set_status(a.slot, true, a.prompt_len, a.gen, a.cached_tokens);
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
        a.timing.on_admit(now_ns());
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
        a.prefill_first_tok = w12_prefill_first_tok;
        if (mg_should_split_first_tok_for_cache(a.prefill_first_tok, prefix_cache_on, a.allow_prefix_cache,
                                                a.prompt_len, prefix_min_tokens)) {
            a.prefill_first_tok = false;
        }
        a.prefill_end = a.prefill_first_tok ? a.prompt_len : (a.prompt_len - 1u);
        a.prefill_done = 0;
        a.cached_tokens = 0;
        if (a.chunk == 0u) a.chunk = chunk_rows;
        a.exact_prefill = a.exact_prefill || cfg.strict_rows_exact;
        a.decoding = false;
        lookup_and_restore_prefix(a);
        set_status(slot, true, a.prompt_len, 0, a.cached_tokens);
        active.push_back(std::move(a));
        return true;
    }

    // One prefill chunk (rows [prefill_done, min(prefill_done + step_chunk, prefill_end))). Sets decoding when done.
    // Under w12_prefill_first_tok (opt-in): prefill_end == prompt_len and token 0 is emitted directly from row P - 1.
    // chunk_cap > 0 (Round 2 busy_chunk while other slots are decoding): caps the chunk to avoid stalling active decoders.
    Status prefill_step(Active& a, uint32_t chunk_cap = 0u) {
        MgSlotState& st = *slots[a.slot];
        uint32_t last_n = 0u;
        if (a.prefill_done < a.prefill_end) {
            const uint32_t step_chunk = (chunk_cap > 0u && chunk_cap < a.chunk) ? chunk_cap : a.chunk;
            // Only full-size batched chunks absorb the tail (exact / debug-sized chunks keep their partition).
            const uint32_t absorb =
                mg_prefill_step_absorb(step_chunk, a.chunk, chunk_rows, r1_tail_absorb, a.exact_prefill, kRows);
            const uint32_t n = mg_prefill_take_rows(step_chunk, a.prefill_end - a.prefill_done, absorb);
            last_n = n;
            if (step_chunk < a.chunk) {
                r2_busy_chunk_prefills += 1u;
                if (!a.exact_prefill && n > kRows) r2_busy_chunk_batched_prefills += 1u;
            }
            if (n > step_chunk + kMgTailAbsorbRowsR1) r2_tail128_absorbs += 1u;
            if (st.cursor.seq_len != a.prefill_done) return Status::Err(ErrorCode::InvalidArgument, "muse_glimmer: prefill cursor");
            // DFlash-2: only the drafter window before the first anchor (position prefill_end) is ingested.
            const uint32_t df_lo =
                df ? mg_df_detail::skip_target(a.prefill_end, df->config().sliding_window) : UINT32_MAX;
            const bool want_pf_prof = profile_on && !a.exact_prefill && n > kRows && !tp;
            pf_prof                 = PrefillProf{};
            pf_prof_active          = want_pf_prof;
            struct PfProfReset {
                bool& flag;
                ~PfProfReset() { flag = false; }
            } pf_guard{pf_prof_active};
            const Clock::time_point t_pf = profile_on ? Clock::now() : Clock::time_point{};
            MGE_TRY(run_rows(a.slot, a.toks.data() + a.prefill_done, n, a.prefill_done, a.exact_prefill, df_lo));
            if (profile_on) {  // incl. the DFlash-2 drafter ingest of the chunk
                MGE_TRY(stream->synchronize());
                const double ms = ms_since(t_pf);
                std::fprintf(stderr, "[muse_glimmer prof] rank %u: prefill %u rows @ %u: %.3f ms (%.0f tok/s)%s\n", rank, n,
                             a.prefill_done, ms, ms > 0.0 ? 1000.0 * double(n) / ms : 0.0,
                             a.exact_prefill ? " [exact]" : "");
                if (want_pf_prof) {
                    std::fprintf(stderr,
                                 "[muse_glimmer prof] rank %u: prefill breakdown (%u rows): "
                                 "qkvg_gemm=%.3f swa_attn=%.3f full_attn=%.3f o_proj=%.3f "
                                 "mlp_gate_up=%.3f mlp_down=%.3f norm_quant=%.3f dflash_ingest=%.3f embed=%.3f ms\n",
                                 rank, n, pf_prof.qkvg_gemm, pf_prof.swa_attn, pf_prof.full_attn, pf_prof.o_proj,
                                 pf_prof.mlp_gate_up, pf_prof.mlp_down, pf_prof.norm_quant, pf_prof.dflash_ingest,
                                 pf_prof.embed);
                }
            }
            st.cursor.advance(n);
            a.prefill_done += n;
            if (a.prefill_done < a.prefill_end) return Status::Ok();
        }
        morph_sync(a);  // host-only n-gram ingest of the prompt (including full prefix-cache hits)
        if (a.prefill_end > a.cached_tokens && a.prefill_end > 0u) {
            capture_prefix_snapshot(a, a.prefill_end);
        }
        if (a.prefill_first_tok && last_n > 0u) {
            if (a.req.sampling.max_tokens == 0u) {
                finish(a, FinishReason::Length, {});
                return Status::Ok();
            }
            const uint32_t last_x_row = mg_prefill_last_x_row(last_n, a.exact_prefill, kRows);
            int32_t tok = -1;
            if (needs_full_logits(a)) {
                MGE_TRY(enqueue_head_logits(last_x_row, 1u));
                MGE_TRY(sample_full(a, a.prompt_len - 1u, &tok));
            } else {
                MGE_TRY(enqueue_head_greedy(last_x_row, 1u));
                MGE_TRY(read_greedy(1u, &tok));
            }
            if (emit(a, tok)) return Status::Ok();
        }
        a.timing.on_prefill_enqueue_done();
        a.decoding = true;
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
            return Status::Err(ErrorCode::BackendError, "muse_glimmer: sampler produced no token");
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
        // DFlash-2: keep the drafter context in step with the target (the anchor's taps of this pass).
        if (df && df_ctx_len(a.slot) == P) MGE_TRY(df_ingest_step(a.slot, P, 1u, /*defer=*/false));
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
    // DFlash-2 speculative step. Runs on BOTH TP ranks in lockstep (rank 0: lead_decode / debug_body; rank 1:
    // TpKind::SpecStep / debug_body): rank 0 decides, rank 1 adopts the TpSpecWire records, so the token stream, the
    // committed rows and the drafter state stay identical on both ranks.
    // =================================================================================================================
    Status bcast_wire(TpSpecWire* wire) {
        if (!tp) return Status::Ok();
        return comm->broadcast_bytes(wire, sizeof(*wire));
    }
    Status bcast_tree(TpTreeWire* wire) {
        if (!tp) return Status::Ok();
        return comm->broadcast_bytes(wire, sizeof(*wire));
    }
    // Fixed-size Wave F records (TpSuffixWire / TpOutcome64Wire).
    template <typename T>
    Status bcast_pod(T* wire) {
        static_assert(std::is_trivially_copyable_v<T>, "wire records are PODs");
        if (!tp) return Status::Ok();
        return comm->broadcast_bytes(wire, sizeof(T));
    }
    // Outcome record: the 144 B TpSpecWire when the step's verify depth bound is <= 15 (every pre-Wave-F step: the
    // protocol is unchanged), else the 528 B TpOutcome64Wire. `wide` is derived from broadcast data only (identical on
    // both ranks), never from a status.
    Status bcast_outcome(TpOutcome64Wire* ow, bool wide) {
        if (!tp) return Status::Ok();
        if (wide) return bcast_pod(ow);
        TpSpecWire w{};
        w.magic = ow->magic;
        w.n     = ow->n;
        w.flags = ow->flags;
        w.aux   = ow->aux;
        for (uint32_t i = 0; i < kMgDfMaxBlock; ++i) {
            w.ids[i] = ow->ids[i];
            w.ext[i] = ow->ext[i];
        }
        MGE_TRY(bcast_wire(&w));
        *ow       = TpOutcome64Wire{};
        ow->magic = w.magic;
        ow->n     = w.n;
        ow->flags = w.flags;
        ow->aux   = w.aux;
        for (uint32_t i = 0; i < kMgDfMaxBlock; ++i) {
            ow->ids[i] = w.ids[i];
            ow->ext[i] = w.ext[i];
        }
        return Status::Ok();
    }
    // Verify transaction of `rows` positions. MgSeqCursor::open_verify caps at kMaxVerifyRows (16); chain64 / deep
    // hybrid trees (<= 64 rows) never write a cache before the commit either, so the same transaction state is set here
    // directly (commit_open then checks n_commit <= open_rows exactly as for <= 16 rows).
    static Status open_verify_rows(MgSeqCursor& c, uint32_t rows) {
        if (rows <= kMaxVerifyRows) return c.open_verify(rows);
        if (c.open) return Status::Err(ErrorCode::InvalidArgument, "muse_glimmer: verify transaction already open");
        if (rows > kMgTreeMaxEmit) {
            return Status::Err(ErrorCode::InvalidArgument, "muse_glimmer: tree verify positions must be in [1, 64]");
        }
        c.open      = true;
        c.open_pos0 = c.seq_len;
        c.open_rows = rows;
        return Status::Ok();
    }

    // Exact Mode B (T > 0) over the gathered softcapped logits of an R-row spec verify (R <= kMaxTokensPerStep): the
    // drafter's chain is deterministic, so q_t = delta(d_t) => accept d_t with probability p_t(d_t), else sample the
    // residual norm(max(0, p_t - q_t)); all accepted => bonus from p_{R-1}. Philox4x32-10 (seed, offset = P).
    Status sample_spec(Active& a, uint32_t R, uint32_t P, const int32_t* d, int32_t* out, uint32_t* n_out) {
        const uint32_t k = R - 1u;
        if (R < 2u || R > kMaxTokensPerStep || !md.dprobs.valid()) {
            return Status::Err(ErrorCode::InvalidArgument, "muse_glimmer dflash: Mode B verify rows out of range");
        }
        MGE_TRY(stream->synchronize());  // pinned draft / token buffers are rewritten below
        float*   q  = host<float>(md.dprobs);
        int32_t* so = host<int32_t>(md.sample_out);
        for (uint32_t j = 0; j < k; ++j) {
            q[uint64_t(j) * V + uint32_t(d[j])] = 1.0f;
            so[j] = d[j];
        }
        for (uint32_t j = k; j < R; ++j) so[j] = -1;
        const SamplingParams& sp = a.req.sampling;
        SamplerDispatchParams p{};
        p.logits_f32      = logits_full(R);
        p.draft_probs_f32 = md.dprobs.view(0, uint64_t(kMaxTokensPerStep - 1u) * V * 4u);
        p.out_tokens_i32  = md.sample_out.view(0, uint64_t(R) * 4u);
        p.rows            = R;
        p.vocab_real      = V;
        p.vocab_stride    = V;
        p.temperature     = sp.temperature;
        p.top_p           = sp.top_p;
        p.top_k           = sp.top_k;
        p.min_p           = sp.min_p;
        p.logit_softcap   = 0.0f;  // output_multiplier + softcap already applied by enqueue_head_logits
        p.philox_seed     = a.seed;
        p.philox_offset   = P;
        const Status ds = st_dispatch_sample_mode_b(*stream, p);
        const Status ws = ds.ok() ? stream->synchronize() : ds;
        for (uint32_t j = 0; j < k; ++j) q[uint64_t(j) * V + uint32_t(d[j])] = 0.0f;
        MGE_TRY(ws);
        uint32_t n = 0;
        while (n < R && so[n] >= 0) ++n;
        if (n == 0u) return Status::Err(ErrorCode::BackendError, "muse_glimmer dflash: Mode B emitted no token");
        for (uint32_t i = 0; i < n; ++i) {
            if (static_cast<uint32_t>(so[i]) >= V) return Status::Err(ErrorCode::BackendError, "muse_glimmer dflash: bad token");
            out[i] = so[i];
        }
        *n_out = n;
        return Status::Ok();
    }

    // ---- plan (rank 0): k_req = min(spec_k, remaining - 1) [T > 0: <= 7], gated suffix bypass ----------------------
    // Pure host work on the accepted history (no device / collective work, no state change). Serving: lead_decode runs it
    // BEFORE tp_send so the plan rides inside the SpecStep TpCmd (Wave G8a); debug: spec_step runs it itself.
    // F3 / F4 extended suffix (chain64): plan.flags bit 1 => *sw holds the full continuation (broadcast by spec_step).
    void build_spec_plan(const Active& a, TpSpecWire* plan, TpSuffixWire* sw) const {
        *plan       = TpSpecWire{};
        *sw         = TpSuffixWire{};
        plan->magic = kTpMagic;
        const SamplingParams& sp     = a.req.sampling;
        const bool            greedy = !(sp.temperature > 0.0f);
        const uint32_t        P      = slots[a.slot]->cursor.seq_len;
        uint32_t              k      = 0u;
        if (spec_rt.load(std::memory_order_relaxed) && sp.logit_bias.empty() && (greedy || cfg.spec.sampled_spec) &&
            df_ctx_len(a.slot) == P) {
            k = mg_df_detail::step_k_cap(df_k, remaining(a));
            if (!greedy) k = std::min<uint32_t>(k, kMaxTokensPerStep - 1u);
        }
        plan->n = k;
        if (r1_morph) {  // replaces the linear suffix lookup; a chain that does not beat DFlash-2 only becomes a graft
            if (k == 0u || !df_suffix || !morph_on(a)) return;
            const MorphSlot& ms = morph_chain(a);
            uint32_t         kx = (tree_verify && greedy && k == kMgDfMaxK) ? ms.chain_n : std::min(ms.chain_n, k);
            if (r3_morph_curve && greedy) {
                const uint32_t nn_rows = tree_verify ? std::max<uint32_t>(2u, tree_nodes) : (k + 1u);
                kx = mg_morph_bypass_depth_curve(std::span<const float>(ms.chain_probs, kx), kx, ms.neural_ema,
                                                 morph_share, nn_rows, /*in_batch=*/false, morph_verify_curve,
                                                 morph_draft_ema, morph_cost.margin);
                if (kx == 0u) return;
            } else {
                const double ex = std::min(ms.chain_exp, double(kx));
                if (!mg_morph_bypass(ex, kx, ms.neural_ema, morph_share, morph_cost)) return;
            }
            plan->flags = 1u;
            plan->aux   = std::min<uint32_t>(kx, k);
            std::copy_n(ms.chain, plan->aux, plan->ids);
            if (kx > kMgDfMaxK) {
                plan->flags |= 2u;
                sw->magic = kTpMagic;
                sw->n     = kx;
                std::fill(std::begin(sw->ids), std::end(sw->ids), int32_t{-1});
                std::copy_n(ms.chain, kx, sw->ids);
            }
            return;
        }
        MgDFlashProposal sprop{};
        if (k > 0u && df_suffix && df->try_suffix_propose(a.toks, k, &sprop)) {
            plan->flags = 1u;
            plan->aux   = sprop.k;
            for (uint32_t i = 0; i < sprop.k; ++i) plan->ids[i] = sprop.ids[i];
            // Extension only when k == 15: try_suffix_propose_ext gates with min(k_max_ext, 15) == 15 == k, i.e. the
            // SAME occurrence / k / ids as the call above (a smaller df_k would gate differently). The tail is used
            // only if it really extends the accepted proposal (> 15 tokens, prefix identical) and fits
            // min(STATOR_MG_SUFFIX_MAX_K, remaining - 1, 63).
            const uint32_t kx = std::min<uint32_t>(df->suffix_max_k(), remaining(a) - 1u);
            MgDFlashProposal eprop{};
            if (tree_verify && greedy && k == kMgDfMaxK && kx > kMgDfMaxK &&
                df->try_suffix_propose_ext(a.toks, kx, &eprop) && eprop.k == sprop.k && eprop.ext_k > kMgDfMaxK &&
                eprop.ext_k <= std::min<uint32_t>(kx, kMgTreeMaxChain) &&
                std::equal(sprop.ids, sprop.ids + sprop.k, eprop.ext_ids)) {
                plan->flags |= 2u;
                sw->magic = kTpMagic;
                sw->n     = eprop.ext_k;
                std::fill(std::begin(sw->ids), std::end(sw->ids), int32_t{-1});
                for (uint32_t i = 0; i < eprop.ext_k; ++i) sw->ids[i] = eprop.ext_ids[i];
            }
        }
    }

    // pre_plan != nullptr (serving, Wave G8a): the step plan already travelled inside the SpecStep TpCmd (rank 0: its
    // own plan + pre_sw; rank 1: the received command's plan, pre_sw == nullptr) => no plan broadcast here. nullptr
    // (debug_body, both ranks): rank 0 builds the plan and broadcasts it exactly as before.
    Status spec_step(Active& a, const TpSpecWire* pre_plan = nullptr, const TpSuffixWire* pre_sw = nullptr) {
        if (remaining(a) == 0u) {
            finish(a, FinishReason::Length, {});
            return Status::Ok();
        }
        const uint32_t        slot   = a.slot;
        MgSlotState&          st     = *slots[slot];
        const uint32_t        P      = st.cursor.seq_len;
        const int32_t         anchor = a.toks.back();
        const SamplingParams& sp     = a.req.sampling;
        const bool            greedy = !(sp.temperature > 0.0f);

        TpSpecWire   plan{};
        TpSuffixWire sw{};
        if (pre_plan != nullptr) {
            plan = *pre_plan;
            if (pre_sw != nullptr) sw = *pre_sw;
        } else {
            plan.magic = kTpMagic;
            if (!tp_follower()) build_spec_plan(a, &plan, &sw);
            MGE_TRY(bcast_wire(&plan));
        }
        if (plan.magic != kTpMagic || plan.n > kMgDfMaxK ||
            ((plan.flags & 1u) != 0u && (plan.aux == 0u || plan.aux > plan.n)) ||
            ((plan.flags & 2u) != 0u && ((plan.flags & 1u) == 0u || !tree_verify || !greedy))) {
            return Status::Err(ErrorCode::InvalidArgument, "muse_glimmer dflash: malformed step plan");
        }
        // Sent iff (plan.flags & 2): both ranks read the broadcast plan => identical broadcast sequence.
        const bool ext_suffix = (plan.flags & 2u) != 0u;
        if (ext_suffix) {
            MGE_TRY(bcast_pod(&sw));
            const uint32_t rem1 = remaining(a) - 1u;  // plan.n > 0 => remaining >= 2
            if (sw.magic != kTpMagic || sw.n <= kMgDfMaxK || sw.n > kMgTreeMaxChain || sw.n > rem1 ||
                !std::equal(plan.ids, plan.ids + plan.aux, sw.ids)) {
                return Status::Err(ErrorCode::InvalidArgument, "muse_glimmer dflash: malformed extended suffix record");
            }
        }
        if (plan.n == 0u) return decode_step(a);

        // STATOR_MG_PROFILE: phase wall clock (draft / verify / commit / ingest), each closed by a stream sync.
        double            ph[4] = {};
        Clock::time_point pt    = profile_on ? Clock::now() : Clock::time_point{};
        const auto        lap   = [&](uint32_t i) -> Status {
            if (!profile_on) return Status::Ok();
            const Status            s   = stream->synchronize();
            const Clock::time_point now = Clock::now();
            ph[i] += std::chrono::duration<double, std::milli>(now - pt).count();
            pt = now;
            return s;
        };

        // ---- proposal: suffix copy or the drafter (TP = 2: its collectives run on both ranks) -----------------------
        const bool from_suffix      = (plan.flags & 1u) != 0u;
        uint32_t   k                = 0u;
        int32_t    draft[kTreeRows] = {};  // <= 63 tokens (chain64); drafter proposals use [0, 15)
        int32_t    alts[kMgDfMaxBlock];  // runner-up (#2) per chain position (tree verify), -1 = none
        int32_t    alt2[kMgDfMaxBlock];  // #3 candidate per chain position (comb64 hedges), -1 = none
        int32_t    alt3[kMgDfMaxBlock];  // #4 candidate per chain position (comb64 hedges), -1 = none
        std::fill(std::begin(alts), std::end(alts), int32_t{-1});
        std::fill(std::begin(alt2), std::end(alt2), int32_t{-1});
        std::fill(std::begin(alt3), std::end(alt3), int32_t{-1});
        TpTreeWire        tw{};               // smart tree (D2): rank 0's drafter tree, adopted by both ranks
        uint32_t          mg_from_multi = 0u;
        TpDraftBundleWire b{};                // drafter bundle (G8a): rank 0's proposal, read by BOTH ranks
        bool              hybrid_ok = false;  // b holds well-formed hybrid data for THIS proposal (wire bytes only)
        if (from_suffix) {
            if (ext_suffix) {  // chain64: the validated extended continuation (prefix == plan.ids)
                k = sw.n;
                for (uint32_t i = 0; i < k; ++i) draft[i] = sw.ids[i];
            } else {
                k = plan.aux;
                for (uint32_t i = 0; i < k; ++i) draft[i] = plan.ids[i];
            }
        } else {
            MgDFlashProposal prop{};
            // Rank 1 adopts rank 0's bundle: its propose runs the device work only (no D2H / sync / host decode).
            MGE_TRY(df_flush(slot));  // no-op unless earlier bypass steps deferred their rows (TP = 1)
            const Clock::time_point t_df0 = (r3_morph_curve && greedy && !tp_follower()) ? Clock::now() : Clock::time_point{};
            const Status ps = df->propose(*stream, slot, anchor, P, plan.n, &prop, /*need_host_pack=*/!tp_follower());
            if (r3_morph_curve && greedy && !tp_follower() && ps.ok() && prop.k > 0u) {
                const double df_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_df0).count();
                morph_draft_ema.observe(std::min(prop.k, plan.n), df_ms);
            }
            // Record contents (create()-time latches cross-checked by tp_check_peer + the shared request's sampling =>
            // identical on both ranks): comb64 hedges (Wave E-C: tree_verify && !smart_tree && T = 0, zero extra drafter
            // work: read from the pinned top-16 lists); hybrid64 (F4) / hybrid_v2 (G5b) / adaptive32 (G6b) data
            // (probabilities are rank-local => carried so both ranks score the same candidates; hybrid_v2 ignores them;
            // grafts: <= 4 distinct suffix continuations of <= min(15, remaining - 1) tokens below the anchor
            // (match_depth 0) => every graft node's depth + 1 <= 16 and <= remaining).
            const bool want_hedges = tree_verify && !smart_tree && greedy;
            const bool want_hybrid = (hybrid_tree || hybrid_tree_v2 || adaptive_tree32) && greedy;
            const bool want_smart  = smart_tree && greedy;
            uint32_t   peer_ok     = 1u;  // rank 0: rank 1's propose verdict (TP = 1: always 1)
            if (!tp_follower()) {
                b.magic   = kTpMagic;
                b.ok_flag = ps.ok() ? 1u : 0u;
                b.n       = ps.ok() ? std::min(prop.k, plan.n) : UINT32_MAX;
                b.flags   = (want_hedges ? kTpBundleHedges : 0u) | (want_hybrid ? kTpBundleHybrid : 0u) |
                          (want_smart ? kTpBundleSmart : 0u);
                std::fill(std::begin(b.alt2), std::end(b.alt2), int32_t{-1});
                std::fill(std::begin(b.alt3), std::end(b.alt3), int32_t{-1});
                for (auto& row : b.graft_ids) std::fill(std::begin(row), std::end(row), int32_t{-1});
                for (uint32_t i = 0; i < kMgDfMaxBlock; ++i) {
                    b.ids[i]  = prop.ids[i];
                    b.alt1[i] = prop.alt_ids[i];
                    if (want_hedges) {
                        b.alt2[i] = prop.alt2_ids[i];
                        b.alt3[i] = prop.alt3_ids[i];
                    }
                }
                if (want_hybrid && ps.ok()) {
                    for (uint32_t i = 0; i < kMgDfMaxBlock; ++i) {
                        b.probs[i]      = prop.probs[i];
                        b.alt1_probs[i] = prop.alt_probs[i];
                    }
                    const uint32_t gmax = std::min<uint32_t>(kMgDfMaxK, remaining(a) - 1u);
                    if (want_hedges) morph_teeth(a, b.ids, b.n, b.alt1_probs, b.alt1, b.alt2, b.alt3);
                    morph_fill_grafts(a, b.ids, b.n, gmax, b.graft_ids, b.graft_len, &b.n_grafts, &mg_from_multi);
                }
                // ONE control round trip carries the whole proposal to rank 1 and rank 1's verdict back (replaces the
                // proposal / hedges / hybrid broadcasts and the tp_all_ok all-gather + H2D / D2H / sync). Sent also when
                // this rank's propose failed, so the control sequence never diverges.
                if (tp) MGE_TRY(comm->exchange_host_bytes(&b, sizeof(b), &peer_ok, sizeof(peer_ok)));
            } else {
                // NOT redundant: rank 1's propose can fail on its own (validation / a launch error) and without its
                // verdict rank 0 would enter the verify's AllReduce alone (hang until the transport times out).
                const uint32_t my_ok = ps.ok() ? 1u : 0u;
                MGE_TRY(comm->exchange_host_bytes(&my_ok, sizeof(my_ok), &b, sizeof(b)));
            }
            // Smart tree (D2): fixed 272 B record, sent iff smart_tree && T = 0 (drafter proposal) — the same condition
            // on both ranks (smart_tree cross-checked at create, sampling from the shared request), also when rank 0's
            // propose failed (n_nodes 0), so the broadcast sequence never diverges.
            if (want_smart) {
                tw.magic = kTpMagic;
                std::fill(std::begin(tw.ids), std::end(tw.ids), int32_t{-1});
                std::fill(std::begin(tw.parents), std::end(tw.parents), int32_t{-1});
                if (!tp_follower() && ps.ok() && prop.has_tree && prop.tree_n_nodes >= 2u &&
                    prop.tree_n_nodes <= kMgDfMaxTreeNodes) {
                    tw.n_nodes   = prop.tree_n_nodes;
                    tw.max_depth = prop.tree_max_depth;
                    for (uint32_t i = 0; i < prop.tree_n_nodes; ++i) {
                        tw.ids[i]     = prop.tree_ids[i];
                        tw.parents[i] = prop.tree_parents[i];
                    }
                }
                MGE_TRY(bcast_tree(&tw));
            }
            // Both verdicts are known to both ranks here (rank 0: peer_ok, rank 1: b.ok_flag) => both abort together
            // before the verify's first collective.
            if (!ps.ok()) return ps;
            if (peer_ok != 1u) return Status::Err(ErrorCode::BackendError, "muse_glimmer dflash: peer rank's draft step failed");
            if (b.magic != kTpMagic || b.ok_flag != 1u || b.n == UINT32_MAX || b.n > plan.n) {
                return Status::Err(ErrorCode::BackendError, "muse_glimmer dflash: rank 0 draft step failed");
            }
            k = b.n;
            // Hedges / hybrid data only from a well-formed record for THIS proposal (else -1 => comb without #3 / #4
            // hedges / comb64 fallback; the checks read the bundle bytes only, so both ranks decide identically).
            const bool hedges_ok = want_hedges && (b.flags & kTpBundleHedges) != 0u;
            hybrid_ok = want_hybrid && (b.flags & kTpBundleHybrid) != 0u && b.n_grafts <= kMgMaxSuffixGrafts;
            for (uint32_t gi = 0; hybrid_ok && gi < b.n_grafts; ++gi) {
                hybrid_ok = b.graft_len[gi] >= 1u && b.graft_len[gi] <= kMgDfMaxK;
            }
            for (uint32_t i = 0; i < k; ++i) {
                draft[i] = b.ids[i];
                alts[i]  = b.alt1[i];  // rank 0's record on BOTH ranks => identical trees
                if (hedges_ok) {
                    alt2[i] = b.alt2[i];
                    alt3[i] = b.alt3[i];
                }
            }
        }
        for (uint32_t i = 0; i < k; ++i) {
            if (draft[i] < 0 || static_cast<uint32_t>(draft[i]) >= V) {
                return Status::Err(ErrorCode::InvalidArgument, "muse_glimmer dflash: draft token out of vocab");
            }
        }
        if (k == 0u) return decode_step(a);  // the drafter declined (empty chain)
        MGE_TRY(lap(0u));

        // ---- tree (T = 0 drafter proposals with >= 1 valid hedge): built from wire data only, so both TP ranks hold the
        // same tree (and a build rejection is just as deterministic => both take the linear verify). The drafter's
        // alt_probs stay rank-local and are not used: the comb64 order is fixed (chain, #2 hedges, depth-2
        // continuations, #3 hedges, #4 hedges) and the default budget (64) fits the full comb for k = 15.
        // Out-of-vocab / duplicate candidates are dropped by mg_tree_build_comb64.
        // Smart tree (D2, opt-in): the drafter's best-first general tree from the TpTreeWire (wire data only =>
        // identical on both ranks), used when it builds, is no deeper than k (so open_verify(k + 1) / max_emit k + 1 /
        // the outcome checks below hold unchanged; mg_tree_accept_greedy caps at max_depth + 1) and actually branches;
        // otherwise the comb64 tree below (alt2 / alt3 stay -1 under smart_tree: chain + #2 hedges + continuations).
        // chain64 (F3 / F4, extended suffix: k = 16 .. 63): anchor + the linear chain as ONE tree pass of k + 1 <= 64 rows
        // (the full kTreeRows budget: STATOR_MG_TREE_NODES bounds hedges, STATOR_MG_SUFFIX_MAX_K the chain). A build
        // rejection (deterministic, wire data only) falls back to the gated <= 15-token suffix on the linear verify.
        // hybrid64 (F4, opt-in): value-ranked hedges + suffix grafts from the bundle's hybrid data; fallback comb64.
        // hybrid_v2 (G5b, opt-in, supersedes hybrid64): the comb31_v2 layout with <= 6 graft nodes after its core (no graft
        // node => comb31_v2 bit for bit), depth <= 15; same wire, same acceptance gate, fallback comb64.
        // adaptive32 (G6b, opt-in, supersedes both): spine + expected-gain queue + <= 6 graft nodes from the same wire;
        // its depth may be BELOW k (uncertain steps drop the deep chain), so its gate is tree.k in [1, 15] instead of
        // tree.k >= k; fallback comb64.
        // comb31_v2 (G3b) is passed explicitly from the create()-time latch (bo.comb31_v2; read by comb64 only).
        MgSpecTree tree{};
        bool       use_tree   = false;
        bool       use_smart  = false;
        bool       use_hybrid = false;
        uint32_t   graft_nodes = 0;  // adaptive32: new graft nodes in the built tree (STATOR_MG_PROFILE gsteps)
        if (from_suffix && ext_suffix) {
            MgTreeBuildOptions co{};
            co.max_nodes = kTreeRows;
            co.vocab     = V;
            use_tree     = mg_tree_build_chain64(anchor, draft, k, static_cast<int32_t>(P), &tree, co).ok() &&
                       tree.k == k && tree.n_nodes == k + 1u;
            if (!use_tree) k = plan.aux;  // draft[0 .. plan.aux) == plan.ids (validated above)
        } else if (tree_verify && greedy && !from_suffix) {
            MgTreeBuildOptions bo{};
            bo.max_nodes = tree_nodes;  // STATOR_MG_TREE_NODES (<= kTreeRows; < 1 + k => comb64 rejects => linear)
            bo.vocab     = V;
            bo.comb31_v2 = comb31_v2 ? int8_t{1} : int8_t{0};  // create()-time latch (tp_check_peer word 9 bit 23)
            bo.adaptive  = adap;  // Wave G7b create()-time latch (tp_check_peer word 10; read by adaptive32 only)
            if (smart_tree && tw.magic == kTpMagic && tw.n_nodes >= 2u && tw.n_nodes <= tree_nodes &&
                tw.n_nodes <= kMgDfMaxTreeNodes && tw.max_depth >= 1u && tw.max_depth <= k) {
                MgSpecTree gt{};
                if (mg_tree_build_general(anchor, tw.n_nodes, tw.ids, tw.parents, static_cast<int32_t>(P), &gt, bo).ok() &&
                    gt.max_depth >= 1u && gt.max_depth <= k && gt.k == gt.max_depth && gt.n_nodes > gt.max_depth + 1u) {
                    tree      = gt;
                    use_tree  = true;
                    use_smart = true;
                }
            }
            if (!use_tree && hybrid_ok) {
                MgSuffixGraft gr[kMgMaxSuffixGrafts] = {};
                for (uint32_t gi = 0; gi < b.n_grafts; ++gi) {
                    gr[gi].match_depth = 0;  // continuations of the history ending in the anchor
                    gr[gi].ids         = b.graft_ids[gi];
                    gr[gi].len         = b.graft_len[gi];
                }
                MgSpecTree ht{};
                Status     hs = Status::Ok();
                if (adaptive_tree32) {
                    if (g13_adaptive_r16 && bo.max_nodes > kMgAdaptiveFastBudget) {
                        bo.max_nodes = mg_select_adaptive_tree_budget(k, b.probs, b.alt1_probs, bo.max_nodes, adap,
                                                                      adap_budget_cfg);
                    }
                    hs = mg_tree_build_adaptive32(anchor, draft, k, b.probs, alts, b.alt1_probs, alt2, alt3, gr,
                                                  b.n_grafts, static_cast<int32_t>(P), &ht, bo, &graft_nodes);
                    if (hs.ok() && r2_multi_graft && mg_from_multi > 0u && graft_nodes > 0u) {
                        r2_multi_graft_nodes += graft_nodes;
                    }
                } else if (hybrid_tree_v2) {
                    hs = mg_tree_build_hybrid_v2(anchor, draft, k, alts, alt2, alt3, gr, b.n_grafts,
                                                 static_cast<int32_t>(P), &ht, bo);
                } else {
                    hs = mg_tree_build_hybrid64(anchor, draft, k, b.probs, alts, b.alt1_probs, alt2, alt3, gr,
                                                b.n_grafts, static_cast<int32_t>(P), &ht, bo);
                }
                // adaptive32: tree.k may be < k (the deep chain traded for shallow branches) => only 1 <= tree.k <= 15.
                const bool depth_ok = adaptive_tree32 ? (ht.k >= 1u && ht.k <= kMgDfMaxK)
                                                      : (ht.k >= k && ht.k <= kMgDfMaxK);
                if (hs.ok() && ht.n_alt > 0u && depth_ok) {
                    tree       = ht;
                    use_tree   = true;
                    use_hybrid = true;
                }
            }
            if (!use_tree) {
                use_tree = mg_tree_build_comb64(anchor, draft, k, alts, alt2, alt3, static_cast<int32_t>(P), &tree, bo)
                               .ok() &&
                           tree.n_alt > 0u && tree.k == k;
            }
        }

        // ---- verify: ONE rows-exact pass of [anchor, d_0 .. d_{k-1}] (+ alternates: tree), cache commit deferred -----
        // kd = verify depth bound: k (linear / comb64 / smart: max_depth <= k / chain64: tree.k == k) or a hybrid64 /
        // hybrid_v2 graft's depth (tree.k >= k, <= 15); adaptive32: max(k, tree.k) <= 15 (tree.k may be < k: the extra
        // open positions are never committed, the walk caps itself at tree.k + 1 and only emitted rows are committed).
        // It bounds the open positions, the acceptance walk and the outcome checks, and picks the outcome record type
        // (`wide`: > 15) — broadcast data only => identical on both ranks.
        const uint32_t R    = use_tree ? tree.n_nodes : k + 1u;
        const uint32_t kd   = use_tree ? std::max(k, tree.k) : k;
        const bool     wide = kd > kMgDfMaxK;
        int32_t        vids[kMgDfMaxBlock] = {};
        if (!use_tree) {  // linear verify: k <= 15 (chain64 fallback included)
            vids[0] = anchor;
            for (uint32_t i = 0; i < k; ++i) vids[i + 1u] = draft[i];
        }
        // A verify failure is carried in the outcome record (n = UINT32_MAX) so TP = 2 never leaves the peer blocked.
        // The cursor tracks POSITIONS (P .. P + kd), not tree rows: at most kd + 1 rows are ever committed.
        Status vs = open_verify_rows(st.cursor, kd + 1u);
        const Clock::time_point t_v0 = (r3_morph_curve && greedy && !tp_follower()) ? Clock::now() : Clock::time_point{};
        if (vs.ok()) {
            vs = use_tree ? run_tree_verify(slot, tree)
                          : run_exact(slot, vids, R, P, greedy ? Head::Greedy : Head::Logits, /*spec=*/true);
        }

        // ---- acceptance (rank 0) -> outcome record (144 B TpSpecWire, or TpOutcome64Wire when wide) ------------------
        TpOutcome64Wire ow{};
        ow.magic  = kTpMagic;
        Status os = vs;
        if (!vs.ok()) {
            ow.n = UINT32_MAX;
        } else if (!tp_follower()) {
            if (greedy) {
                int32_t tgt[kTreeRows] = {};
                os = read_greedy(R, tgt);
                if (r3_morph_curve && os.ok()) {
                    const double v_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_v0).count();
                    morph_verify_curve.observe(1u, R, v_ms);
                }
                if (os.ok() && use_tree) {
                    // Pure argmax walk (no stop ids): emit_block below applies the request's stop / length rules
                    // exactly as on the linear path. max_emit = min(max_depth + 1, kd + 1) (smart tree: max_depth <= k;
                    // chain64: <= 64; hybrid64 / hybrid_v2: <= 16; adaptive32: <= tree.k + 1 <= 16).
                    MgTreeAccept   tacc{};
                    const uint32_t ne = mg_tree_accept_greedy(tree, tgt, kd + 1u, &tacc, nullptr, 0u);
                    if (ne == 0u || ne > kd + 1u) {
                        os = Status::Err(ErrorCode::BackendError, "muse_glimmer dflash: tree acceptance emitted nothing");
                    } else {
                        ow.n   = ne;
                        ow.aux = ne - 1u;
                        for (uint32_t i = 0; i < ne; ++i) {
                            ow.ids[i] = tacc.out_ids[i];
                            ow.ext[i] = tacc.path_nodes[i];
                        }
                        morph_observe(a, &tree, nullptr, 0u, tgt, &tacc, ne - 1u);
                    }
                } else if (os.ok()) {
                    const uint32_t acc = mg_df_detail::accept_len(draft, k, tgt);
                    ow.n               = acc + 1u;
                    ow.aux             = acc;
                    for (uint32_t i = 0; i <= acc; ++i) ow.ids[i] = tgt[i];
                    morph_observe(a, nullptr, draft, k, tgt, nullptr, acc);
                }
            } else {
                uint32_t n = 0;
                os = sample_spec(a, R, P, draft, ow.ids, &n);
                if (os.ok()) {
                    ow.n   = n;
                    ow.aux = n - 1u;
                }
            }
            if (!os.ok()) ow.n = UINT32_MAX;
        } else if (!greedy) {
            os = stream->synchronize();
        }
        // Rank 1, T = 0 (Wave G8a): no host sync before adopting the outcome. Rank 0's read_greedy synchronizes on the
        // head all-gather this rank's verify feeds, and everything rank 1 enqueues next (tree commit / tap compaction /
        // drafter ingest) is stream-ordered after its verify; upload_step synchronizes before rewriting its pinned
        // block, while upload_tree (Wave G10c) rotates an 8-slot pinned ring instead — this bcast returning bounds
        // rank 1's un-retired TreeIn uploads to 2 (see upload_tree). Device faults surface at this rank's next
        // synchronize.
        MGE_TRY(bcast_outcome(&ow, wide));
        MGE_TRY(os);
        if (ow.magic != kTpMagic || ow.n == 0u || ow.n > kd + 1u || ow.n > kMgTreeMaxEmit || ow.aux + 1u != ow.n) {
            return Status::Err(ErrorCode::BackendError, "muse_glimmer dflash: malformed verify outcome");
        }
        // Linear: accepted tokens are the drafts. Tree: the path starts at the anchor, every node is a child of the
        // previous one and carries the previous verified token (alternates included).
        const auto tree_step_ok = [&](uint32_t i) {
            const int32_t node = ow.ext[i];
            if (i == 0u) return node == 0;
            return node > 0 && static_cast<uint32_t>(node) < tree.n_nodes && tree.parent[node] == ow.ext[i - 1u] &&
                   tree.ids[node] == ow.ids[i - 1u];
        };
        for (uint32_t i = 0; i < ow.n; ++i) {
            const bool tok_ok  = ow.ids[i] >= 0 && static_cast<uint32_t>(ow.ids[i]) < V;
            const bool path_ok = use_tree ? tree_step_ok(i) : !(i < ow.aux && ow.ids[i] != draft[i]);
            if (!tok_ok || !path_ok) {
                return Status::Err(ErrorCode::BackendError, "muse_glimmer dflash: inconsistent verify outcome");
            }
        }
        MGE_TRY(lap(1u));

        // ---- emit with the --spec off per-token rules (stop-in-block / max_tokens / max_model_len) -----------------
        const uint32_t n_acc = ow.aux;
        const uint32_t n_del = delivered_drafts(a, ow.ids, n_acc);
        {
            std::lock_guard<std::mutex> lk(state_mu);
            metrics.spec_drafts_total += 1u;
            metrics.spec_draft_tokens_total += k;
            metrics.spec_accepted_total += n_del;
            if (from_suffix) {
                metrics.suffix_draft_tokens_tot += k;
                metrics.suffix_accepted_tot += n_del;
            }
        }
        a.m.spec_proposed += k;
        a.m.spec_accepted += n_del;
        a.m.spec_steps += 1u;
        morph_outcome(a, from_suffix, k, n_del);
        const uint32_t emitted = mg_df_detail::emit_block(ow.ids, n_acc, [&](int32_t t) {
            st.cursor.seq_len += 1u;  // == decode_step's advance-before-emit: remaining() sees the same length
            return emit(a, t);
        });
        if (a.done) return Status::Ok();  // finished inside the block: slot released (cursor / drafter reset on acquire)

        // ---- commit exactly the emitted rows: SWA rings (+ paged pool: tree), cursor, drafter context ---------------
        // commit_overlap (tree steps): the KV commit runs on the aux stream while the main stream compacts the taps and
        // runs the drafter ingest (disjoint buffers); joined below on EVERY exit path before the step returns.
        // (STATOR_MG_PROFILE: lap(2) then only times the TreeIn upload; the commit is hidden behind the ingest.)
        bool   forked = false;
        Status cst    = Status::Ok();
        if (use_tree) {
            MgTreeAccept tacc{};
            tacc.n_emit = emitted;
            for (uint32_t j = 0; j < emitted; ++j) tacc.path_nodes[j] = ow.ext[j];
            cst = run_tree_commit_async(slot, tree, tacc, &forked);
            if (cst.ok()) cst = st.cursor.commit_open(emitted);
            if (cst.ok()) cst = lap(2u);
            // The drafter ingests the taps of the ACCEPTED path only (T = 0 parity of its context K / V).
            if (cst.ok()) cst = compact_tree_taps(tacc.path_nodes, emitted);
        } else {
            cst = run_spec_commit(slot, R, emitted, P);
            if (cst.ok()) cst = st.cursor.commit_open(emitted);
            if (cst.ok()) cst = lap(2u);
        }
        if (cst.ok()) cst = df_ingest_step(slot, P, emitted, /*defer=*/from_suffix && r1_morph);
        const Status js = join_tree_commit(forked);  // the next step's upload_tree / verify must see the commit
        MGE_TRY(cst);
        MGE_TRY(js);
        if (profile_on) {
            MGE_TRY(lap(3u));
            prof.steps += 1u;
            prof.tree_steps += use_tree ? 1u : 0u;
            prof.smart_steps += use_smart ? 1u : 0u;
            prof.hybrid_steps += use_hybrid ? 1u : 0u;
            prof.chain_steps += (use_tree && from_suffix) ? 1u : 0u;
            if (use_tree && !from_suffix) {  // comb64 / smart / hybrid trees (chain64's depth-63 chains excluded)
                prof.tree_nodes_sum += tree.n_nodes;
                prof.tree_k_sum += tree.k;
            }
            prof.graft_steps += (use_hybrid && adaptive_tree32 && graft_nodes > 0u) ? 1u : 0u;
            prof.tokens += emitted;
            prof.drafts += k;
            prof.accepted += n_acc;
            prof.draft += ph[0];
            prof.verify += ph[1];
            prof.commit += ph[2];
            prof.ingest += ph[3];
            if (prof.steps >= kProfileEvery) prof_report();
        }
        return Status::Ok();
    }

    // =================================================================================================================
    // prompt_logprobs / debug bodies (run on both TP ranks with identical control flow)
    // =================================================================================================================
    Status logprobs_body(const std::vector<int32_t>& ids, uint32_t top_k, PromptLogprobsResult* out) {
        const uint32_t P = static_cast<uint32_t>(ids.size());
        if (P == 0u) return Status::Err(ErrorCode::InvalidArgument, "muse_glimmer: empty prompt");
        if (P > cfg.max_model_len) {
            return Status::Err(ErrorCode::ContextOverflow, "muse_glimmer: prompt exceeds max_model_len");
        }
        for (int32_t t : ids) {
            if (t < 0 || static_cast<uint32_t>(t) >= V) {
                return Status::Err(ErrorCode::InvalidArgument, "muse_glimmer: token id out of range");
            }
        }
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
        a.allow_prefix_cache = (o.verify_rows == 0u && o.token_by_token == 0u);
        if (!admit_begin(std::move(a))) return Status::Err(ErrorCode::Busy, "muse_glimmer debug: no free slot");
        Active& r = active.back();
        out->cached_tokens = r.cached_tokens;
        MgSlotState& st = *slots[r.slot];
        Status s = Status::Ok();
        if (o.verify_rows > 0u) {
            // Prompt[0, P - R) prefilled, then ONE exact pass over the last R rows (rows-exact G0 check).
            const uint32_t R = std::min(o.verify_rows, P);
            r.prefill_first_tok = false;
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
            r.prefill_first_tok = false;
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
            if (o.keep_logits != 0u) {
                r.prefill_first_tok = false;
                r.prefill_end = P - 1u;
            }
            while (s.ok() && !r.done && !r.decoding) s = prefill_step(r);
            for (size_t i = P; s.ok() && i < r.toks.size(); ++i) out->tokens.push_back(r.toks[i]);
            bool       first   = true;
            const bool spec    = o.use_spec != 0u && df != nullptr;
            uint64_t   base[3] = {};
            {
                std::lock_guard<std::mutex> lk(state_mu);
                base[0] = metrics.spec_drafts_total;
                base[1] = metrics.spec_draft_tokens_total;
                base[2] = metrics.spec_accepted_total;
            }
            while (s.ok() && !r.done) {
                const size_t before = r.toks.size();
                std::vector<float> lgt;
                const bool keep = first && o.keep_logits != 0u;
                s = (spec && !keep) ? spec_step(r) : decode_step(r, keep ? &lgt : nullptr);
                if (s.ok() && keep) out->first_logits = std::move(lgt);
                for (size_t i = before; i < r.toks.size(); ++i) out->tokens.push_back(r.toks[i]);
                first = false;
            }
            std::lock_guard<std::mutex> lk(state_mu);
            out->spec_drafts       = metrics.spec_drafts_total - base[0];
            out->spec_draft_tokens = metrics.spec_draft_tokens_total - base[1];
            out->spec_accepted     = metrics.spec_accepted_total - base[2];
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
                const Status s = prefill_step(*a, cmd.arg1);
                if (!s.ok()) finish(*a, FinishReason::Error, {}, s.message);
                break;
            }
            case TpKind::Decode:
            case TpKind::SpecStep: {
                const bool spec = static_cast<TpKind>(cmd.kind) == TpKind::SpecStep;
                Active* a = find_active(cmd.seq_id);
                if (a == nullptr || !a->decoding) return desync("decode of an unknown request");
                if (slots[a->slot]->cursor.seq_len != cmd.arg0) return desync("decode position mismatch");
                if (spec && df == nullptr) return desync("spec step without a DFlash-2 drafter");
                a->cancel_latched = (cmd.flags & kTpFlagCancel) != 0u;
                if (a->cancel_latched) {
                    finish(*a, FinishReason::Cancelled, {});
                } else {
                    // SpecStep: the plan travelled inside the command (Wave G8a; validated by spec_step).
                    const Status s = spec ? spec_step(*a, &cmd.plan) : decode_step(*a);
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
        constexpr uint32_t kN = 13;
        uint32_t fp32 = 0;
        std::memcpy(&fp32, build_fp.data(), sizeof(fp32));
        // Word 8: slots [0, 16) | graphs 16 | df graphs 17 | w4a16 18 | BF16 AR 19 (a mismatch would pair a BF16 with an
        // FP32 AllReduce) | df_k [20, 24) | MXF4 prefill 24 | MXF4 T = 1 25 | GQA prefill attn 26 | decode fused 27 |
        // fused lm_head 28 | tree verify 29 (a mismatch would pair a tree pass with a linear one: different collective
        // counts) | R = 1 GEMV lm_head 30. Both ranks latch their own env: any disagreement is refused here.
        // Word 9 (Wave D): roce_fuse 0 (fused vs unfused AR op) | smart_tree 1 (extra TpTreeWire broadcast) |
        // prefill_overlap 2 (AR order / stream) | drafter head screen 3 | drafter fused conv 4 (replicated drafter bits) |
        // Wave E-A tree node budget [8, 15) (tree_nodes 1 .. 64 needs 7 bits: 64 = 0x40 would wrap to 0 under a 6-bit
        // mask; the tree row count / builder budget must agree).
        // Wave F (spare bits of word 9): tree_attn_mma 5 | verify_mxf4 6 | verify_mxf4_terms == 1 7 (replicated
        // activations => both ranks must quantize alike) | hybrid_tree 15 (bundle hybrid data) |
        // commit_overlap 16 (stream-local only; checked for a uniform A/B set) | drafter W4A4 body 17 / head 18 / NVFP4
        // kp 19 (replicated drafter bits) | Wave G2a roce_quant_fuse 20 (RoCE res_norm mxf4 on vs off: both ranks must
        // agree on the fused op's parameters) | Wave G2b fp8_ar 21 (FP8 vs BF16 wire: different sizes) |
        // hybrid_w4a16_guq 22 (replicated activations => both ranks must route alike) | Wave G5b comb31_v2 23 /
        // hybrid_tree_v2 24 (both ranks must build the same tree from the same wire data; hybrid_tree_v2 also adds the
        // bundle hybrid data) | Wave G6b adaptive_tree32 25 (same tree from the same wire data on both ranks; also
        // adds the bundle hybrid data) | Wave G8b hybrid_w4a16_q_only 26 (replicated activations => both ranks must
        // route q | k | v | gate / gate_up alike) | Wave G11 g11_quant_pad 27 / g11_head_quant_fuse 28 |
        // Wave 12 w12_prefill_first_tok 29 / w12_batch_tree 30 / w12_fused_gate_up_bm128 31.
        // Word 10 (Wave G7b adaptive32 knobs; 11 bits do not fit word 9's 6 spare ones): min_spine [0, 5) | graft_cap
        // [5, 10) | exact_chain_gain 10 | sharp_cont 11 — the same tree from the same wire data on both ranks. 0 when
        // adaptive_tree32 is off (the knobs are unused => unrelated env differences never refuse a launch).
        static_assert(kMgTreeMaxDraft <= 0x1Fu && kMgAdaptiveMaxGraftCap <= 0x1Fu, "adaptive32 knobs fit 5-bit fields");
        uint32_t budget_hash = 0u;
        if (g13_adaptive_r16) {
            uint32_t b16 = 0u, b32 = 0u;
            std::memcpy(&b16, &adap_budget_cfg.t16_ms, 4u);
            std::memcpy(&b32, &adap_budget_cfg.t32_ms, 4u);
            budget_hash = ((b16 ^ (b32 * 2654435761u)) >> 17) & 0x7FFFu;
        }
        const uint32_t adap_w =
            (!adaptive_tree32 ? 0u
                              : (adap.min_spine & 0x1Fu) | ((adap.graft_cap & 0x1Fu) << 5) |
                                    (adap.exact_chain_gain ? 0x400u : 0u) | (adap.sharp_cont ? 0x800u : 0u)) |
            (g12_prefill_qkvg ? 0x1000u : 0u) | (g12_prefill_gate_up ? 0x2000u : 0u) |
            (g12_prefill_attn_fast ? 0x4000u : 0u) | (g12_prefill_attn_gate_fuse ? 0x8000u : 0u) |
            (g13_adaptive_r16 ? 0x10000u : 0u) | (budget_hash << 17);
        const bool     df_screen = df != nullptr && df->head_screen_enabled();
        const bool     df_fconv  = df != nullptr && df->fused_conv_enabled();
        const bool     df_mbody  = df != nullptr && df->mxf4_body_enabled();
        const bool     df_mhead  = df != nullptr && df->mxf4_head_enabled();
        const bool     df_kpq    = df != nullptr && df->kp_nvfp4_enabled();
        static_assert(kMgTreeMaxNodes <= 0x7Fu, "tree_nodes fits the 7-bit word-9 field [8, 15)");
        const uint32_t wave_d    = (roce_fuse ? 0x1u : 0u) | (smart_tree ? 0x2u : 0u) | (prefill_overlap ? 0x4u : 0u) |
                                (df_screen ? 0x8u : 0u) | (df_fconv ? 0x10u : 0u) | (tree_attn_mma ? 0x20u : 0u) |
                                (verify_mxf4 ? 0x40u : 0u) | (verify_mxf4_terms == 1u ? 0x80u : 0u) |
                                ((tree_nodes & 0x7Fu) << 8) | (hybrid_tree ? 0x8000u : 0u) |
                                (commit_overlap ? 0x10000u : 0u) | (df_mbody ? 0x20000u : 0u) |
                                (df_mhead ? 0x40000u : 0u) | (df_kpq ? 0x80000u : 0u) |
                                (roce_quant_fuse ? 0x100000u : 0u) | (fp8_ar ? 0x200000u : 0u) |
                                (hybrid_w4a16_guq ? 0x400000u : 0u) | (comb31_v2 ? 0x800000u : 0u) |
                                (hybrid_tree_v2 ? 0x1000000u : 0u) | (adaptive_tree32 ? 0x2000000u : 0u) |
                                (hybrid_w4a16_q_only ? 0x4000000u : 0u) | (g11_quant_pad ? 0x8000000u : 0u) |
                                (g11_head_quant_fuse ? 0x10000000u : 0u) | (w12_prefill_first_tok ? 0x20000000u : 0u) |
                                (w12_batch_tree ? 0x40000000u : 0u) | (w12_fused_gate_up_bm128 ? 0x80000000u : 0u);
        // Word 11 (Round 1 / 2 / 3): attn_reuse 0 | qkvg_bm128 1 | morph 2 (always 0 at TP = 2) |
        // r2_busy_chunk 3 | r2_batch_draft 4 | r2_multi_graft 5 | r2_tail128 6 |
        // r3_reg_norm_quant 7 | r3_l2_strip 8 | r3_morph_curve 9 | c2r1_swa_bm192 10 |
        // c2r2_burst_drain 11 | busy_chunk_rows [16, 32). (c2r2_batch_z / c2r2_async_commit are TP = 1 only.)
        // The tail absorption is also covered by the scratch-rows word (Rmax).
        const uint32_t r1_w = (r1_attn_reuse ? 0x1u : 0u) | (r1_qkvg_bm128 ? 0x2u : 0u) | (r1_morph ? 0x4u : 0u) |
                              (r2_busy_chunk ? 0x8u : 0u) | (r2_batch_draft ? 0x10u : 0u) |
                              (r2_multi_graft ? 0x20u : 0u) | (r2_tail128 ? 0x40u : 0u) |
                              (r3_reg_norm_quant ? 0x80u : 0u) | (r3_l2_strip ? 0x100u : 0u) |
                              (r3_morph_curve ? 0x200u : 0u) | (c2r1_swa_bm192 ? 0x400u : 0u) |
                              (c2r2_burst_drain ? 0x800u : 0u) |
                              ((busy_chunk_rows & 0xFFFFu) << 16);
        const uint32_t mine[kN] = {kTpMagic, V, D, L, mc.num_q_heads, Rmax, chunk_rows, cfg.max_model_len,
                                   static_cast<uint32_t>(slots.size()) | (graphs_on ? 0x10000u : 0u) |
                                       (df_graphs ? 0x20000u : 0u) | (w4a16_mma ? 0x40000u : 0u) |
                                       (bf16_ar ? 0x80000u : 0u) | (df_k << 20) | (mxf4_prefill ? 0x1000000u : 0u) |
                                       (mxf4_terms == 1u ? 0x2000000u : 0u) | (gqa_prefill_attn ? 0x4000000u : 0u) |
                                       (decode_fused ? 0x8000000u : 0u) | (fused_lmhead ? 0x10000000u : 0u) |
                                       (tree_verify ? 0x20000000u : 0u) | (lmhead_r1_gemv ? 0x40000000u : 0u),
                                   wave_d,
                                   adap_w,
                                   r1_w,
                                   fp32};  // the build fingerprint stays LAST (skipped below)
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
                                               "prefill chunk", "max_model_len", "slots / graphs / kernel routing flags",
                                               "Wave D / F routing flags (roce_fuse / smart_tree / prefill_overlap / "
                                               "drafter head screen / fused conv / tree_attn_mma / verify_mxf4 / "
                                               "verify terms / tree node budget / hybrid_tree / commit_overlap / "
                                               "drafter W4A4 body / head / NVFP4 kp / roce_quant_fuse / fp8_ar / "
                                               "hybrid_w4a16_guq / comb31_v2 / hybrid_tree_v2 / adaptive_tree32 / "
                                               "hybrid_w4a16_q_only / g11_quant_pad / g11_head_quant_fuse / "
                                               "w12_prefill_first_tok / w12_batch_tree / w12_fused_gate_up_bm128)",
                                               "adaptive32 knobs (STATOR_MG_ADAP_MIN_SPINE / GRAFT_CAP / EXACT_CHAIN / "
                                               "SHARP_CONT)",
                                               "Round 1 / 2 flags (STATOR_NO_MG_R1_ATTN_REUSE / QKVG_BM128 / "
                                               "R2_BUSY_CHUNK / R2_BATCH_DRAFT / R2_MULTI_GRAFT / R2_TAIL128 / C2R1_SWA_BM192 / "
                                               "C2R2_BURST_DRAIN)",
                                               "build fingerprint"};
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

    void lead_prefill(Active& a, uint32_t chunk_cap = 0u) {
        if (tp_leader()) {
            if (!a.tp_announced) {
                if (!tp_send(make_cmd(TpKind::Admit, a.seq_id), tp_pack_request(a.req, a.seed)).ok()) {
                    finish(a, FinishReason::Error, {}, "muse_glimmer tp: lockstep channel down");
                    return;
                }
                a.tp_announced = true;
            }
            TpCmd pc = make_cmd(TpKind::Prefill, a.seq_id, a.prefill_done);
            pc.arg1  = chunk_cap;
            if (!tp_send(pc).ok()) {
                finish(a, FinishReason::Error, {}, "muse_glimmer tp: lockstep channel down");
                return;
            }
        }
        const Status s = prefill_step(a, chunk_cap);
        if (!s.ok()) lead_fail(a, s.message);
    }

    void lead_decode(Active& a) {
        a.cancel_latched = cancel_flag_set(a);
        const bool spec  = df != nullptr;  // spec_step itself falls back to a plain decode when k == 0
        // Wave G8a: the step plan is built BEFORE the command so it rides inside the SpecStep TpCmd (one control
        // message per step instead of command + plan broadcast); the chain64 TpSuffixWire (plan.flags bit 1) is still
        // broadcast by spec_step.
        TpCmd        c = make_cmd(spec ? TpKind::SpecStep : TpKind::Decode, a.seq_id, slots[a.slot]->cursor.seq_len,
                                  a.cancel_latched ? kTpFlagCancel : 0u);
        TpSuffixWire sw{};
        if (spec && !a.cancel_latched) build_spec_plan(a, &c.plan, &sw);
        if (tp_leader() && !tp_send(c).ok()) {
            finish(a, FinishReason::Error, {}, "muse_glimmer tp: lockstep channel down");
            return;
        }
        if (a.cancel_latched) {
            finish(a, FinishReason::Cancelled, {});
            return;
        }
        const Status s = spec ? spec_step(a, &c.plan, &sw) : decode_step(a);
        if (!s.ok()) lead_fail(a, s.message);
    }

    // Eligible slot descriptor for Wave 12 / Round 2 cross-slot batched tree verify.
    struct BatchTreeElig {
        uint32_t active_idx           = 0;
        uint32_t k_req                = 0;
        bool     has_suffix           = false;
        uint32_t suffix_k             = 0;
        int32_t  suffix_ids[kTreeRows] = {};
    };

    // Wave 12 / Round 2: Cross-slot batched tree verify for one group of 2..4 greedy DFlash/MorphSpec slots (tp == 1).
    // Round 2 (r2_batch_draft): keeps MorphSpec-drafted slots participating IN-BATCH (no 45 ms serial trunk ejection!),
    // batches all DFlash-2 proposes into ONE df->propose_batch sweep + ONE sync, wires multi-grafts via
    // propose_multi_grafts, and batches all non-deferred DFlash-2 ingests into ONE df->ingest_batch sweep.
    void batch_tree_verify_group(const MgBatchTreeGroup& grp, const std::vector<BatchTreeElig>& elig,
                                 std::vector<uint8_t>* batched_done) {
        double            ph[4] = {};
        Clock::time_point pt    = profile_on ? Clock::now() : Clock::time_point{};
        const auto        lap   = [&](uint32_t idx) -> Status {
            if (!profile_on) return Status::Ok();
            const Status            s   = stream->synchronize();
            const Clock::time_point now = Clock::now();
            ph[idx] += std::chrono::duration<double, std::milli>(now - pt).count();
            pt = now;
            return s;
        };
        uint32_t   r_slots[kMgBatchTreeMaxSlots]    = {};
        uint32_t   r_aidx[kMgBatchTreeMaxSlots]     = {};
        uint32_t   r_nodes[kMgBatchTreeMaxSlots]    = {};
        uint32_t   r_k[kMgBatchTreeMaxSlots]        = {};
        uint32_t   r_P[kMgBatchTreeMaxSlots]        = {};
        bool       r_is_morph[kMgBatchTreeMaxSlots] = {};
        uint32_t   r_mg_nodes[kMgBatchTreeMaxSlots] = {};
        MgSpecTree r_trees[kMgBatchTreeMaxSlots];
        uint32_t   n_ready = 0u;

        // Partition group members into (a) train-free MorphSpec/suffix slots staying IN-BATCH and (b) DFlash slots
        // queued for a single batched propose_batch call.
        MgDfProposeReq df_reqs[kMgBatchTreeMaxSlots] = {};
        uint32_t       df_aidx[kMgBatchTreeMaxSlots] = {};
        uint32_t       n_df                          = 0u;

        for (uint32_t gi = 0u; gi < grp.count; ++gi) {
            const BatchTreeElig& el   = elig[grp.indices[gi]];
            const uint32_t       aidx = el.active_idx;
            Active&              a    = active[aidx];
            if (a.done || !a.decoding || a.slot == UINT32_MAX) continue;
            const uint32_t slot   = a.slot;
            const uint32_t P      = slots[slot]->cursor.seq_len;
            const int32_t  anchor = a.toks.back();
            const uint32_t k_plan = std::min(el.k_req, grp.slot_budget - 1u);
            if (k_plan == 0u) continue;

            // Round 2: try train-free MorphSpec / suffix IN-BATCH (zero DFlash propose cost, zero serial trunk sweep).
            if (r2_batch_draft && df_suffix) {
                const int32_t* chain_ptr = nullptr;
                uint32_t       chain_k   = 0u;
                if (morph_on(a)) {
                    const MorphSlot& ms    = morph_chain(a);
                    const uint32_t   k_cap = std::min<uint32_t>({grp.slot_budget - 1u, remaining(a) - 1u, kMgTreeMaxChain});
                    const uint32_t   kx    = std::min(ms.chain_n, k_cap);
                    if (r3_morph_curve) {
                        const uint32_t best_k = mg_morph_bypass_depth_curve(
                            std::span<const float>(ms.chain_probs, kx), kx, ms.neural_ema, grp.count, grp.slot_budget,
                            /*in_batch=*/true, morph_verify_curve, morph_draft_ema, morph_cost.margin);
                        if (best_k > 0u) {
                            chain_ptr = ms.chain;
                            chain_k   = best_k;
                        }
                    } else {
                        const double ex = std::min(ms.chain_exp, double(kx));
                        if (kx > 0u &&
                            mg_morph_bypass_in_batch(ex, kx, ms.neural_ema, grp.count, grp.slot_budget, morph_cost)) {
                            chain_ptr = ms.chain;
                            chain_k   = kx;
                        }
                    }
                } else if (el.has_suffix && el.suffix_k > 0u) {
                    chain_ptr = el.suffix_ids;
                    chain_k   = std::min<uint32_t>({el.suffix_k, grp.slot_budget - 1u, remaining(a) - 1u});
                }
                if (chain_ptr != nullptr && chain_k > 0u) {
                    bool vocab_ok = true;
                    for (uint32_t i = 0u; i < chain_k; ++i) {
                        if (chain_ptr[i] < 0 || static_cast<uint32_t>(chain_ptr[i]) >= V) vocab_ok = false;
                    }
                    if (vocab_ok) {
                        MgSpecTree         tr{};
                        MgTreeBuildOptions co{};
                        co.max_nodes = grp.slot_budget;
                        co.vocab     = V;
                        if (mg_tree_build_chain64(anchor, chain_ptr, chain_k, static_cast<int32_t>(P), &tr, co).ok() &&
                            tr.n_nodes >= 2u && tr.n_nodes <= grp.slot_budget) {
                            r_slots[n_ready]    = slot;
                            r_aidx[n_ready]     = aidx;
                            r_nodes[n_ready]    = tr.n_nodes;
                            r_k[n_ready]        = chain_k;
                            r_P[n_ready]        = P;
                            r_is_morph[n_ready] = true;
                            r_trees[n_ready]    = tr;
                            ++n_ready;
                            continue;
                        }
                    }
                }
            }

            // Otherwise queue for DFlash-2 drafting (flush any deferred pending taps first).
            const Status fs = df_flush(slot);
            if (!fs.ok()) {
                lead_fail(a, fs.message);
                continue;
            }
            df_reqs[n_df] = MgDfProposeReq{slot, anchor, P, k_plan};
            df_aidx[n_df] = aidx;
            ++n_df;
        }

        // Draft all queued DFlash slots (batched ONE-sweep + ONE-sync when r2_batch_draft && n_df >= 2).
        MgDFlashProposal df_props[kMgBatchTreeMaxSlots] = {};
        bool             df_ok[kMgBatchTreeMaxSlots]    = {};
        if (n_df > 0u) {
            bool need_serial_propose = !(r2_batch_draft && n_df >= 2u);
            if (!need_serial_propose) {
                const Clock::time_point t_bdf0 = r3_morph_curve ? Clock::now() : Clock::time_point{};
                const Status ps = df->propose_batch(*stream, df_reqs, n_df, df_props);
                if (ps.ok()) {
                    uint32_t max_dk = 0u;
                    for (uint32_t di = 0u; di < n_df; ++di) {
                        df_ok[di] = true;
                        max_dk    = std::max(max_dk, std::min(df_props[di].k, df_reqs[di].k_req));
                    }
                    if (r3_morph_curve && max_dk > 0u) {
                        const double bdf_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_bdf0).count();
                        morph_draft_ema.observe(max_dk, bdf_ms / double(n_df));
                    }
                } else if (ps.code == ErrorCode::InvalidArgument) {
                    // Pre-enqueue validation failure (nothing enqueued): retry per slot so only the bad slot fails.
                    need_serial_propose = true;
                } else {
                    for (uint32_t di = 0u; di < n_df; ++di) lead_fail(active[df_aidx[di]], ps.message);
                }
            }
            if (need_serial_propose) {
                for (uint32_t di = 0u; di < n_df; ++di) {
                    const MgDfProposeReq& r  = df_reqs[di];
                    const Status          ps = df->propose(*stream, r.slot, r.anchor_tok, r.anchor_pos, r.k_req,
                                                           &df_props[di], true);
                    if (ps.ok()) {
                        df_ok[di] = true;
                    } else {
                        lead_fail(active[df_aidx[di]], ps.message);
                    }
                }
            }
        }

        for (uint32_t di = 0u; di < n_df; ++di) {
            if (!df_ok[di]) continue;
            const uint32_t          aidx   = df_aidx[di];
            Active&                 a      = active[aidx];
            const MgDfProposeReq&   r      = df_reqs[di];
            MgDFlashProposal&       prop   = df_props[di];
            const uint32_t          slot   = r.slot;
            const uint32_t          P      = r.anchor_pos;
            const int32_t           anchor = r.anchor_tok;
            const uint32_t          k      = std::min(prop.k, r.k_req);
            if (k == 0u) continue;
            bool vocab_ok = true;
            for (uint32_t i = 0u; i < k; ++i) {
                if (prop.ids[i] < 0 || static_cast<uint32_t>(prop.ids[i]) >= V) vocab_ok = false;
            }
            if (!vocab_ok) {
                lead_fail(a, "muse_glimmer dflash: draft token out of vocab");
                continue;
            }
            MgSpecTree         tr{};
            bool               built       = false;
            uint32_t           mg_nodes_di = 0u;
            MgTreeBuildOptions bo{};
            bo.max_nodes = grp.slot_budget;
            bo.vocab     = V;
            bo.comb31_v2 = comb31_v2 ? int8_t{1} : int8_t{0};
            bo.adaptive  = adap;
            if (smart_tree && prop.has_tree && prop.tree_n_nodes >= 2u && prop.tree_n_nodes <= grp.slot_budget &&
                prop.tree_n_nodes <= kMgDfMaxTreeNodes && prop.tree_max_depth >= 1u && prop.tree_max_depth <= k) {
                MgSpecTree gt{};
                if (mg_tree_build_general(anchor, prop.tree_n_nodes, prop.tree_ids, prop.tree_parents,
                                          static_cast<int32_t>(P), &gt, bo)
                        .ok() &&
                    gt.max_depth >= 1u && gt.max_depth <= k && gt.k == gt.max_depth) {
                    tr    = gt;
                    built = true;
                }
            }
            if (!built && (adaptive_tree32 || hybrid_tree_v2 || hybrid_tree)) {
                MgSuffixGraft gr[kMgMaxSuffixGrafts]                  = {};
                int32_t       g_ids[kMgMaxSuffixGrafts][kMgDfMaxBlock] = {};
                uint32_t      g_len[kMgMaxSuffixGrafts]               = {};
                uint32_t      ng                                      = 0u;
                uint32_t      mg_from_multi                           = 0u;
                const uint32_t gmax = std::min<uint32_t>(k, remaining(a) - 1u);
                morph_teeth(a, prop.ids, k, prop.alt_probs, prop.alt_ids, prop.alt2_ids, prop.alt3_ids);
                morph_fill_grafts(a, prop.ids, k, gmax, g_ids, g_len, &ng, &mg_from_multi);
                for (uint32_t gi = 0u; gi < ng; ++gi) {
                    gr[gi].match_depth = 0;
                    gr[gi].ids         = g_ids[gi];
                    gr[gi].len         = g_len[gi];
                }
                MgSpecTree ht{};
                Status     hs          = Status::Ok();
                uint32_t   graft_nodes = 0u;
                if (adaptive_tree32) {
                    hs = mg_tree_build_adaptive32(anchor, prop.ids, k, prop.probs, prop.alt_ids, prop.alt_probs,
                                                  prop.alt2_ids, prop.alt3_ids, gr, ng, static_cast<int32_t>(P), &ht,
                                                  bo, &graft_nodes);
                } else if (hybrid_tree_v2) {
                    hs = mg_tree_build_hybrid_v2(anchor, prop.ids, k, prop.alt_ids, prop.alt2_ids, prop.alt3_ids, gr,
                                                 ng, static_cast<int32_t>(P), &ht, bo);
                } else {
                    hs = mg_tree_build_hybrid64(anchor, prop.ids, k, prop.probs, prop.alt_ids, prop.alt_probs,
                                                prop.alt2_ids, prop.alt3_ids, gr, ng, static_cast<int32_t>(P), &ht, bo);
                }
                const bool depth_ok = adaptive_tree32 ? (ht.k >= 1u && ht.k <= kMgDfMaxK)
                                                      : (ht.k >= k && ht.k <= kMgDfMaxK);
                if (hs.ok() && depth_ok && ht.n_nodes >= 1u && ht.n_nodes <= grp.slot_budget) {
                    tr          = ht;
                    built       = true;
                    if (r2_multi_graft && mg_from_multi > 0u) mg_nodes_di = graft_nodes;
                }
            }
            if (!built) {
                MgSpecTree ct{};
                if (mg_tree_build_comb64(anchor, prop.ids, k, prop.alt_ids, prop.alt2_ids, prop.alt3_ids,
                                         static_cast<int32_t>(P), &ct, bo)
                        .ok() &&
                    ct.k == k && ct.n_nodes >= 1u && ct.n_nodes <= grp.slot_budget) {
                    tr    = ct;
                    built = true;
                }
            }
            if (!built) {
                MgTreeBuildOptions co{};
                co.max_nodes = grp.slot_budget;
                co.vocab     = V;
                if (mg_tree_build_chain64(anchor, prop.ids, k, static_cast<int32_t>(P), &tr, co).ok() &&
                    tr.n_nodes >= 1u && tr.n_nodes <= grp.slot_budget) {
                    built = true;
                }
            }
            if (!built) continue;
            r_slots[n_ready]    = slot;
            r_aidx[n_ready]     = aidx;
            r_nodes[n_ready]    = tr.n_nodes;
            r_k[n_ready]        = k;
            r_P[n_ready]        = P;
            r_is_morph[n_ready] = false;
            r_mg_nodes[n_ready] = mg_nodes_di;
            r_trees[n_ready]    = tr;
            ++n_ready;
        }

        if (n_ready < 2u) return;  // fewer than 2 drafted: serial lead_decode handles them cleanly
        (void)lap(0u);

        MgBatchTreeLayout lay{};
        if (!mg_pack_batch_tree_layout(r_slots, r_aidx, r_nodes, n_ready, grp.slot_budget, &lay)) return;

        MgSpecTree trees_ord[kMgBatchTreeMaxSlots];
        uint32_t   k_ord[kMgBatchTreeMaxSlots]        = {};
        uint32_t   kd_ord[kMgBatchTreeMaxSlots]       = {};
        uint32_t   P_ord[kMgBatchTreeMaxSlots]        = {};
        bool       is_morph_ord[kMgBatchTreeMaxSlots] = {};
        for (uint32_t bi = 0u; bi < lay.n_slots; ++bi) {
            const uint32_t sl = lay.slices[bi].slot;
            for (uint32_t r = 0u; r < n_ready; ++r) {
                if (r_slots[r] == sl) {
                    trees_ord[bi]    = r_trees[r];
                    k_ord[bi]        = r_k[r];
                    kd_ord[bi]       = std::max(r_k[r], r_trees[r].k);
                    P_ord[bi]        = r_P[r];
                    is_morph_ord[bi] = r_is_morph[r];
                    if (r_is_morph[r]) r2_in_batch_morph_slots += 1u;
                    r2_multi_graft_nodes += r_mg_nodes[r];
                    break;
                }
            }
            (*batched_done)[lay.slices[bi].active_idx] = 1u;
        }
        batch_tree_steps += 1u;
        batch_tree_slots_total += lay.n_slots;

        auto fail_all = [&](const std::string& msg) {
            for (uint32_t bi = 0u; bi < lay.n_slots; ++bi) {
                Active& a = active[lay.slices[bi].active_idx];
                if (!a.done) lead_fail(a, msg);
            }
        };

        for (uint32_t bi = 0u; bi < lay.n_slots; ++bi) {
            const Status os = open_verify_rows(slots[lay.slices[bi].slot]->cursor, kd_ord[bi] + 1u);
            if (!os.ok()) {
                fail_all(os.message);
                return;
            }
        }

        const Clock::time_point t_bv0 = r3_morph_curve ? Clock::now() : Clock::time_point{};
        Status vs = upload_batch_tree(lay, trees_ord, nullptr);
        if (vs.ok()) {
            vs = run_batch_tree_graph(kBatchTreeStepVerify, lay,
                                      [this, lay]() { return enqueue_batch_tree_verify(lay); });
        }
        int32_t tgt_all[kTreeRows] = {};
        if (vs.ok()) vs = read_greedy(lay.total_rows, tgt_all);
        if (r3_morph_curve && vs.ok()) {
            const double bv_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_bv0).count();
            morph_verify_curve.observe(lay.n_slots, lay.total_rows, bv_ms);
        }
        if (!vs.ok()) {
            fail_all(vs.message);
            return;
        }
        (void)lap(1u);

        MgTreeAccept accs[kMgBatchTreeMaxSlots]     = {};
        uint32_t     emitted[kMgBatchTreeMaxSlots]  = {};
        bool         survived[kMgBatchTreeMaxSlots] = {};
        uint32_t     n_survived                     = 0u;
        uint64_t     sum_emitted = 0u, sum_drafts = 0u, sum_acc = 0u, sum_nodes = 0u, sum_k = 0u;
        for (uint32_t bi = 0u; bi < lay.n_slots; ++bi) {
            const MgBatchTreeSlice& sl = lay.slices[bi];
            Active&                 a  = active[sl.active_idx];
            MgSlotState&            st = *slots[sl.slot];
            const uint32_t ne =
                mg_tree_accept_greedy(trees_ord[bi], tgt_all + sl.row_off, kd_ord[bi] + 1u, &accs[bi], nullptr, 0u);
            bool tok_ok = ne > 0u && ne <= kd_ord[bi] + 1u && ne <= kMgTreeMaxEmit;
            for (uint32_t j = 0u; tok_ok && j < ne; ++j) {
                tok_ok = accs[bi].out_ids[j] >= 0 && static_cast<uint32_t>(accs[bi].out_ids[j]) < V;
            }
            if (!tok_ok) {
                accs[bi].n_emit = 0u;
                lead_fail(a, "muse_glimmer dflash: inconsistent batch tree verify outcome");
                continue;
            }
            const uint32_t n_acc = ne - 1u;
            const uint32_t n_del = delivered_drafts(a, accs[bi].out_ids, n_acc);
            morph_observe(a, &trees_ord[bi], nullptr, 0u, tgt_all + sl.row_off, &accs[bi], n_acc);
            morph_outcome(a, /*from_morph=*/is_morph_ord[bi], k_ord[bi], n_del);
            {
                std::lock_guard<std::mutex> lk(state_mu);
                metrics.spec_drafts_total += 1u;
                metrics.spec_draft_tokens_total += k_ord[bi];
                metrics.spec_accepted_total += n_del;
                if (is_morph_ord[bi]) {
                    metrics.suffix_draft_tokens_tot += k_ord[bi];
                    metrics.suffix_accepted_tot += n_del;
                }
            }
            a.m.spec_proposed += k_ord[bi];
            a.m.spec_accepted += n_del;
            a.m.spec_steps += 1u;
            emitted[bi] = mg_df_detail::emit_block(accs[bi].out_ids, n_acc, [&](int32_t t) {
                st.cursor.seq_len += 1u;
                return emit(a, t);
            });
            sum_emitted += emitted[bi];
            sum_drafts += k_ord[bi];
            sum_acc += n_del;
            sum_nodes += trees_ord[bi].n_nodes;
            sum_k += trees_ord[bi].k;
            if (a.done) {
                accs[bi].n_emit = 0u;
                survived[bi]    = false;
            } else {
                accs[bi].n_emit = emitted[bi];
                survived[bi]    = true;
                ++n_survived;
            }
        }

        if (n_survived > 0u) {
            // c2r2_async_commit: as run_tree_commit_async. The H2D stays on the main stream; the commit then runs on the
            // aux stream while the main stream compacts taps and runs the drafter ingest (disjoint buffers).
            // (STATOR_MG_PROFILE: lap(2) then only times the upload, the commit is hidden behind the ingest.)
            AuxCommitJoin aux_join(*this);
            Status        cst = upload_batch_tree(lay, trees_ord, accs);
            CudaStream*   on  = stream.get();
            if (cst.ok() && c2r2_async_commit) {
                cst = ovl.record(PrefillOverlap::kEvCFork, *stream);
                if (cst.ok()) cst = ovl.wait(*ovl.aux, PrefillOverlap::kEvCFork);
                if (cst.ok()) {
                    aux_join.forked = true;
                    on              = ovl.aux.get();
                    c2r2_async_commits += 1u;
                }
            }
            if (cst.ok()) {
                const cudaStream_t s = static_cast<cudaStream_t>(on->raw_stream());
                if (n_survived == lay.n_slots) {
                    cst = run_batch_tree_graph(
                        kBatchTreeStepCommit, lay,
                        [this, lay, s]() { return enqueue_batch_tree_commit(lay, nullptr, s); }, on);
                } else {
                    cst = enqueue_batch_tree_commit(lay, survived, s);
                }
            }
            if (!cst.ok()) {
                for (uint32_t bi = 0u; bi < lay.n_slots; ++bi) {
                    if (survived[bi]) lead_fail(active[lay.slices[bi].active_idx], cst.message);
                }
                return;
            }
            (void)lap(2u);
            if (r2_batch_draft) {
                uint32_t p_slots[kMgBatchTreeMaxSlots]   = {};
                uint32_t p_offs[kMgBatchTreeMaxSlots]    = {};
                uint32_t p_strides[kMgBatchTreeMaxSlots] = {};
                bool     p_defer[kMgBatchTreeMaxSlots]   = {};
                for (uint32_t bi = 0u; bi < lay.n_slots; ++bi) {
                    p_slots[bi]   = lay.slices[bi].slot;
                    p_offs[bi]    = lay.slices[bi].row_off;
                    p_strides[bi] = lay.slices[bi].row_stride;
                    p_defer[bi]   = is_morph_ord[bi] && r1_morph && (p_slots[bi] < morph.size());
                }
                const MgBatchIngestPlan ip =
                    mg_plan_batch_ingest(p_slots, p_offs, p_strides, P_ord, emitted, survived, p_defer, lay.n_slots);
                if (ip.valid) {
                    // 1. Deferred MorphSpec slots: copy accepted taps directly to per-slot pending area (>= Rmax) first
                    //    so sc.taps[0 .. total_rows) stays pristine for non-deferred compaction below.
                    for (uint32_t di = 0u; di < ip.n_defer; ++di) {
                        const uint32_t          bi  = ip.defer_bi[di];
                        const MgBatchTreeSlice& sl  = lay.slices[bi];
                        Status                  sst = slots[sl.slot]->cursor.commit_open(emitted[bi]);
                        MgPendingTaps&          pt  = morph[sl.slot].taps;
                        if (sst.ok() && !pt.can_append(P_ord[bi], emitted[bi])) sst = df_flush(sl.slot);
                        if (sst.ok() && pt.can_append(P_ord[bi], emitted[bi])) {
                            const uint32_t dst_row = pending_row0(sl.slot) + pt.rows;
                            sst = compact_tree_taps_to(dst_row, sl.row_off, accs[bi].path_nodes, emitted[bi]);
                            if (sst.ok()) (void)pt.append(P_ord[bi], emitted[bi]);
                        } else if (sst.ok()) {
                            // After df_flush(sl.slot), pt is empty and emitted[bi] <= kMgTreeMaxEmit (64) <= 128;
                            // never clobber sc.taps[0 .. total_rows) while other slots' taps await compaction.
                            sst = Status::Err(ErrorCode::BackendError,
                                              "muse_glimmer dflash: pending tap buffer unexpectedly full after flush");
                        }
                        if (!sst.ok()) lead_fail(active[sl.active_idx], sst.message);
                    }
                    // 2. Non-deferred slots: compact accepted taps contiguously into sc.taps[0 .. ip.total_rows) and
                    //    run ONE batched df->ingest_batch sweep across all surviving DFlash slots.
                    MgDfIngestItem b_items[kMgBatchTreeMaxSlots] = {};
                    uint32_t       b_aidx[kMgBatchTreeMaxSlots]  = {};
                    uint32_t       n_ing                         = 0u;
                    for (uint32_t ii = 0u; ii < ip.n_ingest; ++ii) {
                        const MgBatchIngestSlice& is = ip.items[ii];
                        const MgBatchTreeSlice&   sl = lay.slices[is.batch_idx];
                        Status                    sst = slots[sl.slot]->cursor.commit_open(is.n);
                        if (sst.ok()) sst = df_flush(sl.slot);
                        if (sst.ok()) sst = compact_tree_taps_to(is.dst_row0, sl.row_off, accs[is.batch_idx].path_nodes, is.n);
                        if (sst.ok()) {
                            b_items[n_ing] = MgDfIngestItem{is.slot, is.pos0, is.n, is.dst_row0};
                            b_aidx[n_ing]  = sl.active_idx;
                            ++n_ing;
                        } else {
                            lead_fail(active[sl.active_idx], sst.message);
                        }
                    }
                    if (n_ing > 0u) {
                        // Ensure tap_row0s are contiguous (true unless an earlier item failed above).
                        bool contig = true;
                        uint32_t cur = b_items[0].tap_row0;
                        for (uint32_t ii = 0u; ii < n_ing; ++ii) {
                            if (b_items[ii].tap_row0 != cur) contig = false;
                            cur += b_items[ii].n;
                        }
                        bool need_serial_ingest = !(contig && n_ing >= 2u);
                        if (!need_serial_ingest) {
                            const Status ist = df->ingest_batch(*stream, b_items, n_ing);
                            if (!ist.ok()) {
                                if (ist.code == ErrorCode::InvalidArgument) {
                                    // Pre-enqueue validation failure (nothing enqueued): retry per slot for isolation.
                                    need_serial_ingest = true;
                                } else {
                                    for (uint32_t ii = 0u; ii < n_ing; ++ii) lead_fail(active[b_aidx[ii]], ist.message);
                                }
                            }
                        }
                        if (need_serial_ingest) {
                            for (uint32_t ii = 0u; ii < n_ing; ++ii) {
                                const Status ist = df->ingest(*stream, b_items[ii].slot, b_items[ii].pos0,
                                                              b_items[ii].n, b_items[ii].tap_row0);
                                if (!ist.ok()) lead_fail(active[b_aidx[ii]], ist.message);
                            }
                        }
                    }
                } else {
                    for (uint32_t bi = 0u; bi < lay.n_slots; ++bi) {
                        if (!survived[bi]) continue;
                        const MgBatchTreeSlice& sl  = lay.slices[bi];
                        Status                  sst = slots[sl.slot]->cursor.commit_open(emitted[bi]);
                        if (sst.ok()) sst = compact_tree_taps_from(sl.row_off, accs[bi].path_nodes, emitted[bi]);
                        if (sst.ok()) sst = df_ingest_step(sl.slot, P_ord[bi], emitted[bi], /*defer=*/false);
                        if (!sst.ok()) lead_fail(active[sl.active_idx], sst.message);
                    }
                }
            } else {
                for (uint32_t bi = 0u; bi < lay.n_slots; ++bi) {
                    if (!survived[bi]) continue;
                    const MgBatchTreeSlice& sl  = lay.slices[bi];
                    Status                  sst = slots[sl.slot]->cursor.commit_open(emitted[bi]);
                    if (sst.ok()) sst = compact_tree_taps_from(sl.row_off, accs[bi].path_nodes, emitted[bi]);
                    if (sst.ok()) sst = df_ingest_step(sl.slot, P_ord[bi], emitted[bi], /*defer=*/false);
                    if (!sst.ok()) lead_fail(active[sl.active_idx], sst.message);
                }
            }
            if (const Status js = aux_join.join(); !js.ok()) {
                for (uint32_t bi = 0u; bi < lay.n_slots; ++bi) {
                    if (survived[bi]) lead_fail(active[lay.slices[bi].active_idx], js.message);
                }
                return;
            }
            (void)lap(3u);
        }
        if (profile_on) {
            prof.steps += 1u;
            prof.tree_steps += 1u;
            prof.batch_tree_steps += 1u;
            prof.tree_nodes_sum += sum_nodes;
            prof.tree_k_sum += sum_k;
            prof.tokens += sum_emitted;
            prof.drafts += sum_drafts;
            prof.accepted += sum_acc;
            prof.draft += ph[0];
            prof.verify += ph[1];
            prof.commit += ph[2];
            prof.ingest += ph[3];
            if (prof.steps >= kProfileEvery) prof_report();
        }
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
                    a.timing.on_admit(now_ns());
                    {
                        std::lock_guard<std::mutex> lk(state_mu);
                        metrics.requests_running += 1u;
                    }
                    finish(a, FinishReason::Cancelled, {});
                    continue;
                }
                (void)admit_begin(std::move(a));
            }
            // Count active decoders before prefill so arriving prompts throttle to busy_chunk during active decode.
            uint32_t   decoding_count = 0u, prefilling_count = 0u, max_gen = 0u;
            const auto count_active = [&] {
                decoding_count = prefilling_count = max_gen = 0u;
                for (const Active& x : active) {
                    if (x.done) continue;
                    if (x.decoding) {
                        ++decoding_count;
                        max_gen = std::max(max_gen, x.gen);
                    } else {
                        ++prefilling_count;
                    }
                }
            };
            count_active();
            const bool draining = mg_c2r2_burst_drain(c2r2_burst_drain, prefilling_count, decoding_count, max_gen);
            // FCFS: one prefill chunk for the oldest prefilling request, one decode step for every decoding one.
            for (Active& a : active) {
                if (a.done || a.decoding) continue;
                if (cancel_flag_set(a)) {
                    if (tp_leader() && a.tp_announced) (void)tp_send(make_cmd(TpKind::Release, a.seq_id));
                    finish(a, FinishReason::Cancelled, {});
                    continue;
                }
                const uint32_t eff_chunk = mg_effective_prefill_chunk(a.chunk, busy_chunk_rows,
                                                                      draining ? 0u : decoding_count,
                                                                      a.exact_prefill || cfg.strict_rows_exact, kRows);
                if (draining) c2r2_burst_drain_prefills += 1u;
                lead_prefill(a, eff_chunk);
                break;
            }
            // Recompute the counts (prefill above may have just transitioned one request to decoding).
            count_active();
            // Burst drain: while burst peers still wait for prefill, skip the decode step so that all of them enter decode
            // together. Queued requests a free slot can take count as waiting: the first request of a burst usually
            // finishes its prefill before the others are admitted. Only the TP leader runs this loop (rank 1 follows
            // its commands), so the decision cannot diverge between ranks.
            if (c2r2_burst_drain && decoding_count > 0u) {
                uint64_t queued = 0u;
                {
                    std::lock_guard<std::mutex> lk(queue_mu);
                    queued = pending.size();
                }
                const uint32_t free_slots =
                    static_cast<uint32_t>(std::count(slot_busy.begin(), slot_busy.end(), uint8_t{0}));
                if (mg_c2r2_burst_drain(true, mg_c2r2_waiting_prefills(prefilling_count, queued, free_slots),
                                        decoding_count, max_gen)) {
                    for (Active& a : active) {
                        if (!a.done && a.decoding && cancel_flag_set(a)) lead_decode(a);  // only finishes the request
                    }
                    active.erase(std::remove_if(active.begin(), active.end(), [](const Active& m) { return m.done; }),
                                 active.end());
                    continue;
                }
            }
            morph_share = 1u;
            if (r1_morph && w12_batch_tree && !r2_batch_draft) {  // R1 rollback: bypass leaves the batch
                morph_share = std::clamp<uint32_t>(decoding_count, 1u, kMgBatchTreeMaxSlots);
            }
            std::vector<uint8_t> batched_done;
            if (w12_batch_tree && !tp && df != nullptr && tree_verify && spec_rt.load(std::memory_order_relaxed)) {
                std::vector<BatchTreeElig> elig;
                elig.reserve(active.size());
                for (size_t i = 0; i < active.size(); ++i) {
                    const Active& a = active[i];
                    if (a.done || !a.decoding || a.slot == UINT32_MAX || cancel_flag_set(a)) continue;
                    const SamplingParams& sp = a.req.sampling;
                    if (sp.temperature > 0.0f || !sp.logit_bias.empty()) continue;
                    if (remaining(a) < 2u || df_ctx_len(a.slot) != slots[a.slot]->cursor.seq_len) continue;
                    TpSpecWire   plan{};
                    TpSuffixWire sw{};
                    build_spec_plan(a, &plan, &sw);
                    if (plan.n == 0u) continue;
                    const bool is_bypass = (plan.flags & 1u) != 0u;
                    if (is_bypass && !r2_batch_draft) continue;  // R1 rollback: suffix bypass stays on serial path
                    BatchTreeElig el{};
                    el.active_idx = static_cast<uint32_t>(i);
                    el.k_req      = plan.n;
                    if (is_bypass) {
                        el.has_suffix = true;
                        if ((plan.flags & 2u) != 0u && sw.n > 0u) {
                            el.suffix_k = std::min<uint32_t>(sw.n, kMgTreeMaxChain);
                            std::copy_n(sw.ids, el.suffix_k, el.suffix_ids);
                        } else {
                            el.suffix_k = std::min<uint32_t>(plan.aux, kMgDfMaxK);
                            std::copy_n(plan.ids, el.suffix_k, el.suffix_ids);
                        }
                    }
                    elig.push_back(el);
                }
                if (elig.size() >= 2u) {
                    std::vector<MgBatchTreeGroup> groups;
                    mg_plan_batch_tree_groups(static_cast<uint32_t>(elig.size()), tree_nodes, &groups);
                    if (!groups.empty()) {
                        batched_done.assign(active.size(), 0u);
                        for (const MgBatchTreeGroup& grp : groups) {
                            batch_tree_verify_group(grp, elig, &batched_done);
                        }
                    }
                }
            }
            for (size_t i = 0; i < active.size(); ++i) {
                if (i < batched_done.size() && batched_done[i] != 0u) continue;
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
    if (impl_) impl_->snap_shutdown();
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
    if (cfg_in.spec.mode != SpecMode::Off && cfg_in.spec.mode != SpecMode::DFlash) {
        return Status::Err(ErrorCode::Unsupported, "muse_glimmer: spec mode must be off or dflash");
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
    // TP = 2 BF16 AllReduce of the o_proj / down partials (rollback STATOR_NO_MG_BF16_AR=1 => F32 + FP32 AR; the same
    // flag the DFlash-2 drafter reads). mg_centered_rmsnorm_res_add_exact consumes either dtype.
    I.bf16_ar = I.tp && !env_flag(kMgDfNoBf16ArEnv);
    I.odt = (I.tp && !I.bf16_ar) ? DType::F32 : DType::BF16;
    // Wave D1: fused RoCE AllReduce + residual + norms on the exact passes (BF16 AR only; rollback
    // STATOR_NO_MG_ROCE_FUSE=1 — the backend reads the same flag and declines with Unsupported).
    I.roce_fuse = I.tp && I.bf16_ar && !env_flag(kMgNoRoceFuseEnv);
    I.sm_scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(mc.head_dim)));
    if (I.cfg.max_model_len == 0u) {
        I.cfg.max_model_len = std::min<uint32_t>(65536u, mc.max_position_embeddings);
    } else if (I.cfg.max_model_len > mc.max_position_embeddings) {
        I.cfg.max_model_len = mc.max_position_embeddings;
    }
    I.max_blocks = (I.cfg.max_model_len + I.pt - 1u) / I.pt;
    I.chunk_rows = std::clamp<uint32_t>(I.cfg.prefill_chunk, kRows, kMaxChunk);
    if (const char* ec = std::getenv(kMgG12PrefillChunkEnv); ec != nullptr && ec[0] != '\0') {
        const uint32_t v = mg_adaptive_parse_knob(ec, kRows, kMaxChunk, I.chunk_rows);
        I.chunk_rows     = v;
    }
    I.r2_tail128     = !env_flag(kMgNoR1TailAbsorbEnv) && !env_flag(kMgNoR2Tail128Env);
    I.r1_tail_absorb = env_flag(kMgNoR1TailAbsorbEnv)
                           ? 0u
                           : mg_tail_absorb_rows(I.chunk_rows, kRows,
                                                 I.r2_tail128 ? kMgTailAbsorbRows : kMgTailAbsorbRowsR1);
    I.c2r2_burst_drain = !I.cfg.strict_rows_exact && !env_flag(kMgNoC2R2BurstDrainEnv);
    I.r2_busy_chunk   = !I.cfg.strict_rows_exact && !env_flag(kMgNoR2BusyChunkEnv);
    I.busy_chunk_rows = mg_resolve_busy_chunk(I.chunk_rows, I.cfg.busy_chunk, std::getenv(kMgR2BusyChunkEnv),
                                              !I.r2_busy_chunk, I.cfg.strict_rows_exact, kRows, I.c2r2_burst_drain);
    I.Rmax            = std::max<uint32_t>(I.chunk_rows + I.r1_tail_absorb, kRows);
    I.taps_on = false;
    I.df_on   = cfg_in.spec.mode == SpecMode::DFlash;
    if (I.df_on) {
        // Drafter directory + config.json first: the tap layers size the engine's tap buffer (init_scratch below).
        MGE_TRY(df_resolve_path(I.cfg, info, &I.df_path));
        MgDFlashConfig dc;
        MGE_TRY(df_read_config(I.df_path, &dc));
        bool          off_ok = true;
        const int32_t off    = mg_df_detail::parse_tap_offset(std::getenv(kMgDfTapOffsetEnv), &off_ok);
        if (!off_ok) {
            return Status::Err(ErrorCode::InvalidArgument,
                               "muse_glimmer dflash: STATOR_MG_DFLASH_TAP_OFFSET must be an integer in [-8, 8]");
        }
        I.df_T = static_cast<uint32_t>(dc.target_layer_ids.size());
        I.df_tap_slot.assign(I.L, int8_t{-1});
        for (uint32_t t = 0; t < I.df_T; ++t) {
            uint32_t l = 0;
            if (!mg_df_detail::tap_capture_layer(dc.target_layer_ids[t], off, I.L, &l)) {
                return Status::Err(ErrorCode::InvalidArgument,
                                   "muse_glimmer dflash: target_layer_id " + std::to_string(dc.target_layer_ids[t]) +
                                       " + tap offset is outside the target's layers");
            }
            if (I.df_tap_slot[l] >= 0) {
                return Status::Err(ErrorCode::InvalidArgument, "muse_glimmer dflash: two taps map to one target layer");
            }
            I.df_tap_slot[l] = static_cast<int8_t>(t);
        }
        uint32_t kreq = cfg_in.spec.max_draft_k;
        if (const char* ek = std::getenv(kMgDfKEnv); ek != nullptr && ek[0] != '\0') {
            char*               end = nullptr;
            const unsigned long v   = std::strtoul(ek, &end, 10);
            if (end == ek || *end != '\0' || v < 1ul || v > kMgDfMaxK) {
                return Status::Err(ErrorCode::InvalidArgument, "muse_glimmer dflash: STATOR_MG_DFLASH_K must be 1..15");
            }
            kreq = static_cast<uint32_t>(v);
        }
        I.df_k = mg_df_detail::clamp_spec_k(kreq, dc.block_size);
        if (I.df_k == 0u) return Status::Err(ErrorCode::InvalidArgument, "muse_glimmer dflash: block_size leaves no draft");
        I.taps_on = true;
    }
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
        rc.bind_ip = I.cfg.roce_bind_ip;
        rc.peer_ip = I.cfg.roce_peer_ip;
        rc.auth_token = I.cfg.roce_auth_token;
        MGE_TRY(CollectiveBackend::create_roce(rc, &I.comm));
        if (I.comm == nullptr || I.comm->world_size() != static_cast<int>(I.W) ||
            I.comm->rank() != static_cast<int>(I.rank)) {
            return Status::Err(ErrorCode::InvalidArgument, "muse_glimmer tp: collective rank / world size mismatch");
        }
    }
    // TP = 2 prefill microbatch overlap (rollback STATOR_NO_MG_PREFILL_OVERLAP=1): needs the CUDA runtime (stream
    // events), chunks that can split, and ring_cap >= sliding_window (mb 1 reads mb 0's last window rows from the SWA
    // ring). Aux stream / event creation failure => off (tp_check_peer then refuses a one-sided state).
    I.prefill_overlap = I.tp && kHasCudaRuntime && !env_flag(kMgNoPrefillOverlapEnv) && I.cap >= I.win &&
                        I.chunk_rows >= kOverlapMinRows;
    if (I.prefill_overlap) {
        const Status os = I.ovl.init(*I.dev);
        if (!os.ok()) {
            std::fprintf(stderr, "[muse_glimmer] rank %u: prefill overlap disabled (%s)\n", I.rank, os.message.c_str());
            I.ovl.release();
            I.prefill_overlap = false;
        }
    }

    MgWeightOptions wo{};
    MGE_TRY(MgWeights::load(*I.dev, *I.stream, I.cfg.model_path, mc, wo, &I.w));

    // W4A16 warp-MMA decode / verify linears (rollback STATOR_NO_MG_W4A16_MMA=1; strict_rows_exact keeps the IEEE fmaf
    // CUDA-core GEMV). Read ONCE here: the hot path never calls getenv.
    I.w4a16_mma = !I.cfg.strict_rows_exact && !env_flag(kn::kMgNoW4a16MmaEnv);
    // Wave A / B routing — latched BEFORE init_scratch (sc.mxf4 / sc.lmhead_ws are sized from these flags).
    //   decode_fused / fused_lmhead: bit-identical to the r16 MMA path, so they require w4a16_mma (never the exact
    //   CUDA-core GEMV, whose bits differ).
    I.decode_fused = I.w4a16_mma && !kn::mg_env_flag_set(kn::kMgNoDecodeFusedEnv);
    I.fused_lmhead = I.w4a16_mma && !kn::mg_env_flag_set(kn::kMgNoFusedLmHeadEnv) && I.w->lm_head.n == I.Vl;
    I.gqa_prefill_attn = kn::mg_gqa_prefill_attn_enabled_from_env();
    //   MXF4 W4A4 prefill: never under strict_rows_exact (every pass is exact there); sm_120+ only.
    //   STATOR_NO_MG_MXF4_PREFILL=1 => legacy mg_nvfp4_gemm_prefill; enabled but ineligible => cached cuBLASLt.
    I.prefill_legacy = !kn::mg_nvfp4_prefill_mxf4_enabled();
    I.mxf4_prefill = !I.prefill_legacy && !I.cfg.strict_rows_exact && kn::mg_nvfp4_prefill_mxf4_device_ok();
    //   Terms: T = 1 by default since Wave E-C (kMgMxf4EngineDefaultTerms; live TP = 2 GSM8K n = 50: 49/50 = 0.980,
    //   an exact tie with T = 2, at 3,812 / 3,612 tok/s 8K / 32K prefill, 3,774 tok/s peak chunk). STATOR_MG_MXF4_TERMS=2
    //   opts into the high-precision two-term quantizer (kMgMxf4DefaultTerms: ~10x lower activation-quantization error;
    //   the header bounds T = 1 at rel-Frobenius 0.20 per GEMM vs 0.05 for T = 2).
    I.mxf4_terms = kMgMxf4EngineDefaultTerms;
    if (const char* et = std::getenv("STATOR_MG_MXF4_TERMS"); et != nullptr && et[0] != '\0') {
        if ((et[0] != '1' && et[0] != '2') || et[1] != '\0') {
            return Status::Err(ErrorCode::InvalidArgument, "muse_glimmer: STATOR_MG_MXF4_TERMS must be 1 or 2");
        }
        I.mxf4_terms = static_cast<uint32_t>(et[0] - '0');
    }
    // Wave C (latched BEFORE init_scratch: xrows sizes the exact-pass buffers, tree_verify the tree buffers).
    I.prefill_fused_quant = I.mxf4_prefill && kn::mg_prefill_fused_quant_enabled();
    I.lmhead_r1_gemv      = I.w4a16_mma && !kn::mg_env_flag_set(kMgNoLmHeadR1GemvEnv);
    I.tree_verify         = I.df_on && I.w4a16_mma && mg_tree_verify_enabled();
    I.tree_nodes          = mg_tree_nodes_from_env();  // tree node budget (STATOR_MG_TREE_NODES, [1, 64], default 32)
    I.profile_on          = env_flag(kMgProfileEnv);
    I.xrows               = I.tree_verify ? kTreeRows : kRows;
    I.Rmax                = std::max(I.Rmax, I.xrows);  // activation buffers hold a 64-row tree pass
    // Wave F (latched BEFORE init_scratch: sc.mxf4 / sc.lmhead_ws / sc.lin_tree are sized from these flags).
    //   F2 MMA tree attention on the tree verify AND every exact pass (linear causal meta). GQA group 16 only
    //   (TP = 2: 16 / 1, TP = 1: 32 / 2); NOT bitwise vs sequential decode (hist_len-dependent tiling, file header) =>
    //   strict 0-bit G1 needs STATOR_NO_MG_TREE_ATTN_MMA=1.
    //   ring_cap >= window: the MMA launchers reject a smaller ring with InvalidArgument (not Unsupported => no
    //   fallback), and every decode now runs them.
    I.tree_attn_mma = !I.cfg.strict_rows_exact && kn::mg_tree_attn_mma_enabled() &&
                      kn::mg_tree_attn_mma_shape_code(I.Hql, I.Hkvl, head_dim) == ErrorCode::Ok && I.cap >= I.win;
    //   F1 W4A4 verify GEMMs (rows-exact, row-local quantization): decode and verify share the path => G1 for the GEMMs.
    I.verify_mxf4       = !I.cfg.strict_rows_exact && kn::mg_verify_mxf4_enabled() &&
                    kn::mg_nvfp4_prefill_mxf4_device_ok();
    I.verify_mxf4_terms = kn::mg_verify_mxf4_terms_from_env();
    //   G2a: MXF4 quant of the next-norm output fused into the D1 RoCE collective (needs both D1 and the W4A4 GEMMs).
    //   Wave G10 default ON (verified 89.80 tok/s BetterBench with pad32 + rows_zero + fused absmax);
    //   explicit STATOR_MG_ROCE_QUANT_FUSE=0 or kill switch STATOR_NO_MG_ROCE_QUANT_FUSE=1 disables it.
    {
        const char* qfe    = std::getenv(kMgRoceQuantFuseEnv);
        const bool  qf_off = (qfe != nullptr && qfe[0] == '0' && qfe[1] == '\0');
        I.roce_quant_fuse  = I.roce_fuse && I.verify_mxf4 && !qf_off && !env_flag(kMgNoRoceQuantFuseEnv);
    }
    //   G2b: FP8 E4M3 group-128 RoCE AllReduce (opt-in until GSM8K n = 50 >= 48 / 50; the kill switch wins).
    I.fp8_ar = I.roce_fuse && env_flag(kMgFp8ArEnv) && !env_flag(kMgNoFp8ArEnv);
    //   G2b: hybrid W4A16 gate_up + qkvg / W4A4 o_proj + mlp_down + lm_head at R <= 32 (opt-in until benchmarked).
    I.hybrid_w4a16_guq = I.verify_mxf4 && env_flag(kMgHybridW4a16GuqEnv) && !env_flag(kMgNoHybridW4a16GuqEnv);
    //   G8b: q-only hybrid (W4A16 q | k | v | gate, W4A4 BNW 32 gate_up; wins over guq for gate_up). The G2b kill switch
    //   STATOR_NO_MG_HYBRID_W4A16_GUQ disables it too.
    I.hybrid_w4a16_q_only = I.verify_mxf4 && env_flag(kMgHybridW4a16QOnlyEnv) && !env_flag(kMgNoHybridW4a16GuqEnv);
    //   G11: verify quantizer rows_zero = round_up(R, 64) + last-layer AR quant fused into greedy lm_head.
    I.g11_quant_pad       = I.verify_mxf4 && !env_flag(kMgNoG11QuantPadEnv);
    I.g11_head_quant_fuse = I.verify_mxf4 && !env_flag(kMgNoG11HeadQuantFuseEnv);
    //   G12: opt-in fused qkvg / gate_up_swiglu (default OFF until kGKt=2; separate kGKt=2 gemm hits 175-191 TFLOPS),
    //   plus default-ON fast-math MUFU GQA prefill attn + fused attn_gate.
    I.g12_prefill_qkvg           = I.mxf4_prefill && env_flag(kMgG12PrefillQkvgEnv) && !env_flag(kMgNoG12PrefillQkvgEnv);
    I.g12_prefill_gate_up        = I.mxf4_prefill && env_flag(kMgG12PrefillGateUpEnv) && !env_flag(kMgNoG12PrefillGateUpEnv);
    I.g12_prefill_attn_fast      = !I.cfg.strict_rows_exact && I.gqa_prefill_attn && kn::mg_prefill_attn_fast_enabled();
    I.g12_prefill_attn_gate_fuse = I.g12_prefill_attn_fast && kn::mg_prefill_attn_gate_fuse_enabled();
    I.w10_quant_opt              = !mg_w10_killed(std::getenv(kMgNoW10QuantOptEnv));
    I.w10_rope_rows              = !mg_w10_killed(std::getenv(kMgNoW10RopeFuseEnv));
    //   Wave 12: BM128 split-col gate_up_swiglu (0-bit exact, +5.7% 4K prefill) and cross-slot batched tree verify
    //   (+25..28% c=4 agg decode, 0-bit exact vs solo, disabled under hybrid W4A16) promoted to default ON after live
    //   spark1 30B A/B; explicit =0 or STATOR_NO_MG_W12_*=1 disables. prefill_first_tok stays opt-in OFF (shifted 4K
    //   token 0 acceptance).
    {
        const char* bte    = std::getenv(kMgW12BatchTreeEnv);
        const bool  bt_off = (bte != nullptr && bte[0] == '0' && bte[1] == '\0');
        I.w12_batch_tree   = !I.tp && I.tree_verify && !I.hybrid_w4a16_guq && !I.hybrid_w4a16_q_only && !bt_off &&
                           !env_flag(kMgNoW12BatchTreeEnv);
        const char* gue           = std::getenv(kMgW12FusedGateUpBm128Env);
        const bool  gu_off        = (gue != nullptr && gue[0] == '0' && gue[1] == '\0');
        I.w12_fused_gate_up_bm128 = I.mxf4_prefill && !gu_off && !env_flag(kMgNoW12FusedGateUpBm128Env);
    }
    I.w12_prefill_first_tok = env_flag(kMgW12PrefillFirstTokEnv) && !env_flag(kMgNoW12PrefillFirstTokEnv);
    //   The R = 1 GEMV head is not the W4A4 head: R = 1 decode must take the same lm_head + argmax as R = 2..64 verify.
    if (I.verify_mxf4) I.lmhead_r1_gemv = false;
    //   commit || ingest: only tree steps overlap (aux stream + events of `ovl`, created here when prefill_overlap did
    //   not already). Failure => off (harmless: no collective runs on the aux stream).
    I.commit_overlap = I.df_on && I.tree_verify && kHasCudaRuntime && !env_flag(kMgNoCommitOverlapEnv);
    if (I.commit_overlap && !I.ovl.ready()) {
        const Status os = I.ovl.init(*I.dev);
        if (!os.ok()) {
            std::fprintf(stderr, "[muse_glimmer] rank %u: commit overlap disabled (%s)\n", I.rank, os.message.c_str());
            I.ovl.release();
            I.commit_overlap = false;
        }
    }

    // Campaign 2 Round 2 (default ON; burst_drain is latched next to busy_chunk above):
    I.c2r2_batch_z      = I.w12_batch_tree && !env_flag(kMgNoC2R2BatchZEnv);
    I.c2r2_async_commit = I.w12_batch_tree && I.commit_overlap && !env_flag(kMgNoC2R2AsyncCommitEnv);

    // Round 1 (default ON; each with its own kill switch):
    //   STATOR_NO_MG_R1_ATTN_REUSE=1  : 12-warp KV-reuse prefill attention off (8- / 4-warp kernels)
    //   STATOR_NO_MG_R1_QKVG_BM128=1  : BM128 split-column fused q | k | v | gate off (4 GEMMs)
    //   STATOR_NO_MG_R1_MORPH_SPEC=1  : MorphSpec drafting + lazy drafter ingest off (suffix lookup, eager ingest)
    //   STATOR_NO_MG_R1_TAIL_ABSORB=1 : <= 128-row prompt tails (64 under STATOR_NO_MG_R2_TAIL128=1) run as their own pass
    // MorphSpec is TP = 1 only: with two ranks the plan, grafts and deferred ingests would all have to be replicated.
    I.r1_attn_reuse  = I.g12_prefill_attn_fast && kn::mg_prefill_attn_kv_reuse_enabled();
    I.r1_qkvg_bm128  = I.mxf4_prefill && !env_flag(kMgNoR1QkvgBm128Env);
    I.r1_morph       = I.df_on && !I.tp && !env_flag(kMgNoR1MorphSpecEnv);
    // Round 2 (default ON; each with its own kill switch):
    //   STATOR_NO_MG_R2_BUSY_CHUNK=1  : disable busy_chunk throttling during active decode (latched above)
    //   STATOR_NO_MG_R2_TAIL128=1     : revert tail absorb cap from 128 back to Round 1's 64 (latched above)
    //   STATOR_NO_MG_R2_BATCH_DRAFT=1 : revert BatchTree to serial propose/ingest & serial MorphSpec bypass
    //   STATOR_NO_MG_R2_MULTI_GRAFT=1 : revert multi-branch MorphGraft comb grafting to Round 1's single graft
    I.r2_batch_draft = I.w12_batch_tree && !env_flag(kMgNoR2BatchDraftEnv);
    I.r2_multi_graft = I.r1_morph && !env_flag(kMgNoR2MultiGraftEnv);
    // Campaign 2 Round 1:
    //   c2r1_swa_bm192: OPT-IN default OFF (pruned on GB10 #21618: 0.94x-0.98x on sliding-window SWA shapes due to
    //                   aligned-grid mask overhang; opt-in via STATOR_MG_C2R1_SWA_BM192=1).
    //   c2r1_tap_clip : default ON (0-bit exact, skips prefill tap capture below df_lo; rollback STATOR_NO_MG_C2R1_TAP_CLIP=1).
    I.c2r1_swa_bm192 =
        I.r1_attn_reuse && !I.cfg.strict_rows_exact && mg_c2r1_killed(std::getenv(kMgC2R1SwaBm192Env)) &&
        !mg_c2r1_killed(std::getenv(kMgNoC2R1SwaBm192Env));
    I.c2r1_tap_clip = !mg_c2r1_killed(std::getenv(kMgNoC2R1TapClipEnv));
    // Round 3 (reg_norm_quant + busy_chunk=1024 default ON; L2_STRIP #21575 & MORPH_CURVE #21577 opt-in default OFF):
    I.r3_reg_norm_quant = I.prefill_fused_quant && !I.cfg.strict_rows_exact && !env_flag(kMgNoR3RegNormQuantEnv);
    I.r3_l2_strip       = I.w12_fused_gate_up_bm128 && !I.cfg.strict_rows_exact &&
                          env_flag(kMgR3L2StripEnv) && !env_flag(kMgNoR3L2StripEnv);
    I.r3_morph_curve    = I.r1_morph && env_flag(kMgR3MorphCurveEnv) && !env_flag(kMgNoR3MorphCurveEnv);

    // Scratch + pinned metadata FIRST so the KV auto-budget below sees the memory the engine already holds.
    MGE_TRY(I.init_scratch());

    // Graphs (rollback STATOR_NO_MG_CUDA_GRAPHS=1, TP = 2 only: STATOR_NO_MG_TP2_GRAPHS=1; DFlash-2 drafter body / spec
    // verify / commit: STATOR_NO_MG_DFLASH_GRAPHS=1).
    I.graphs_on = I.cfg.enable_cuda_graphs && !env_flag("STATOR_NO_MG_CUDA_GRAPHS") &&
                  !(I.tp && env_flag("STATOR_NO_MG_TP2_GRAPHS"));
    I.df_graphs = I.graphs_on && !env_flag(kMgDfNoGraphsEnv);

    // DFlash-2 drafter (before the KV auto-budget, sized for max_num_seqs slots >= the slots planned below).
    if (I.df_on) {
        MgDFlashTarget t{};
        t.embed_w             = I.w->embed.data.dev_ptr<const uint8_t>();
        t.embed_s             = I.w->embed.scales.dev_ptr<const uint8_t>();
        t.embed_scale2        = I.w->embed.scale2;
        t.lm_w                = I.w->lm_head.data.dev_ptr<const uint8_t>();
        t.lm_s                = I.w->lm_head.scales.dev_ptr<const uint8_t>();
        t.lm_scale2           = I.w->lm_head.scale2;
        t.vocab_size          = I.V;
        t.vocab_local         = I.w->lm_head.n;
        t.vocab_lo            = mc.vocab_lo();
        t.hidden_size         = I.D;
        t.output_multiplier   = mc.output_multiplier;
        t.final_logit_softcap = mc.final_logit_softcap;
        t.taps                = dptr<const uint16_t>(I.sc.taps);
        t.taps_rows           = I.taps_rows();
        MgDFlashOptions o{};
        o.num_slots          = std::max<uint32_t>(1u, I.cfg.max_num_seqs);
        o.enable_cuda_graphs = I.df_graphs;
        o.tp_size            = I.W;
        o.tp_rank            = I.rank;
        o.comm               = I.tp ? I.comm.get() : nullptr;
        o.smart_tree         = I.tree_verify;  // the best-first tree only feeds the tree verify
        MGE_TRY(MgDFlashDrafter::create(*I.dev, *I.stream, I.df_path, o, t, &I.df));
        I.df_suffix = I.cfg.spec.dflash_suffix_bypass && I.df->suffix_enabled();
        // Wave D2: smart tree iff the drafter latched its best-first selector (!STATOR_NO_MG_SMART_TREE).
        I.smart_tree = I.tree_verify && I.df->smart_tree_enabled();
        // Wave G6b / G10: adaptive32 builder (default ON, STATOR_MG_ADAPTIVE_TREE32=0 or
        // STATOR_NO_MG_ADAPTIVE_TREE32=1 disables); explicit comb31_v2 / hybrid_v2 / hybrid64 override the default
        // unless STATOR_MG_ADAPTIVE_TREE32 is explicitly enabled.
        const bool want_hybrid_v2 = mg_hybrid_tree_v2_enabled();
        const bool want_hybrid64  = mg_hybrid_tree_enabled();
        const bool want_comb31_v2 = mg_comb31_v2_latched();
        const char* ae            = std::getenv(kMgAdaptiveTree32Env);
        const bool adap_set_on    = (ae != nullptr && ae[0] != '\0' && !(ae[0] == '0' && ae[1] == '\0'));
        I.adaptive_tree32 = I.tree_verify && !I.smart_tree && mg_adaptive_tree32_enabled() &&
                            (adap_set_on || (!want_hybrid_v2 && !want_hybrid64 && !want_comb31_v2));
        // Wave G7b: adaptive32 knobs latched ONCE here (defaults when adaptive32 is off; tp_check_peer word 10).
        I.adap = I.adaptive_tree32 ? mg_adaptive_tree_params_from_env() : MgAdaptiveTreeParams{};
        // Wave G13: entropy-adaptive R=16/32 budget selector (latched ONCE here; tp_check_peer word 10).
        I.g13_adaptive_r16 = I.adaptive_tree32 && mg_adaptive_r16_enabled();
        I.adap_budget_cfg  = I.g13_adaptive_r16 ? mg_adaptive_budget_cfg_from_env() : MgAdaptiveBudgetCfg{};
        // Wave G5b: hybrid_v2 builder (opt-in STATOR_MG_HYBRID_TREE_V2=1, kill switch STATOR_NO_MG_HYBRID_TREE_V2=1);
        // independent of STATOR_MG_HYBRID_TREE and supersedes it when both are set (same bundle hybrid data).
        I.hybrid_tree_v2 = I.tree_verify && !I.smart_tree && !I.adaptive_tree32 && want_hybrid_v2;
        // Wave F4: hybrid64 builder (opt-in STATOR_MG_HYBRID_TREE=1, kill switch STATOR_NO_MG_HYBRID_TREE=1).
        I.hybrid_tree = I.tree_verify && !I.smart_tree && !I.adaptive_tree32 && !I.hybrid_tree_v2 && want_hybrid64;
        // Wave G3b / G5b: comb64 v2 slot layout (STATOR_MG_COMB31_V2=1, kill switch STATOR_NO_MG_COMB31_V2=1), latched
        // here so the step path passes it explicitly (no lazy getenv on the first build) and tp_check_peer sees it.
        I.comb31_v2 = I.tree_verify && want_comb31_v2;
    }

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
    if (I.r1_morph) I.init_morph(nslots, info);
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
    // Prefix cache (TP=1): MgStateCodec + whole full-attention KV pages + optional DFlash-2 KV ring backed by
    // armature::cache::RecurrentPrefixCache (RAM LRU + optional O_DIRECT SSD tier). Rollback: STATOR_NO_MG_PREFIX_CACHE=1.
    {
        const bool has_cache_tier =
            (I.cfg.ram_cache_max_bytes > 0u) || (!I.cfg.ssd_cache_dir.empty() && I.cfg.ssd_cache_max_bytes > 0u);
        const bool want_prefix_cache =
            I.cfg.enable_prefix_cache && !I.tp && !env_flag(kMgNoPrefixCacheEnv) && has_cache_tier;
        if (want_prefix_cache) {
            I.codec = std::make_unique<MgStateCodec>(mc, I.pt);
            I.codec->set_pool_views(&Impl::codec_pool_views, &I);

            format::Blake3Hasher fh;
            fh.update(I.build_fp.data(), I.build_fp.size());
            fh.update(I.w->model_fp().data(), I.w->model_fp().size());
            const uint32_t numerics_flags =
                (I.cfg.strict_rows_exact ? 1u : 0u) | (I.w4a16_mma ? 2u : 0u) | (I.mxf4_prefill ? 4u : 0u) |
                ((I.mxf4_terms & 3u) << 3) | (I.g12_prefill_attn_fast ? 32u : 0u) |
                (I.r3_reg_norm_quant ? 64u : 0u) | (I.df_on ? 128u : 0u);
            const uint32_t layout_words[12] = {
                uint32_t(kMgCodecLayoutVersion),
                static_cast<uint32_t>(I.cfg.kv_dtype),
                I.pt,
                I.win,
                I.cap,
                I.mc.num_swa_layers,
                I.mc.num_full_layers,
                I.Hkvl,
                head_dim,
                I.cfg.tp_size,
                I.cfg.tp_rank,
                numerics_flags,
            };
            fh.update(layout_words, sizeof(layout_words));
            if (I.df) {
                const uint32_t df_words[5] = {I.df->config().num_layers, I.df->config().sliding_window,
                                              I.df->config().num_kv_heads, I.df->config().head_dim, I.df_T};
                fh.update(df_words, sizeof(df_words));
            }
            I.prefix_min_tokens = mg_parse_prefix_min_tokens(std::getenv(kMgPrefixMinTokensEnv));
            I.async_snap_on     = !env_flag(kMgNoAsyncSnapEnv);
            armature::cache::RecurrentPrefixCacheConfig rcfg{};
            rcfg.ram_max_bytes       = I.cfg.ram_cache_max_bytes;
            rcfg.ssd_dir             = I.cfg.ssd_cache_dir;
            rcfg.ssd_max_bytes       = I.cfg.ssd_cache_dir.empty() ? 0u : I.cfg.ssd_cache_max_bytes;
            rcfg.max_pinned_fraction = 0.50;
            rcfg.min_unpinned_tokens = I.prefix_min_tokens;
            rcfg.family              = "muse_glimmer";
            rcfg.build_fp            = fh.finalize();
            MGE_TRY(I.prefix_cache.open(rcfg));
            I.prefix_cache_on = I.prefix_cache.is_open();
#if STATOR_HAS_CUDA
            if (I.prefix_cache_on && I.async_snap_on) {
                cudaEvent_t ev = nullptr;
                if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess) {
                    I.snap_ev = ev;
                } else {
                    I.async_snap_on = false;
                }
            }
#endif
        }
    }
    I.status.resize(nslots);
    for (uint32_t i = 0; i < nslots; ++i) {
        I.status[i].id = i;
        I.status[i].n_ctx = I.cfg.max_model_len;
    }
    I.metrics.spec_enabled = I.df_on;
    if (I.tp) MGE_TRY(I.tp_check_peer());
    I.tp_created = true;
    {
        // ONE startup line per rank with every latched routing flag (live A/B benches show the exact active set).
        const bool df_screen = I.df != nullptr && I.df->head_screen_enabled();
        const bool df_fconv  = I.df != nullptr && I.df->fused_conv_enabled();
        const bool df_mbody  = I.df != nullptr && I.df->mxf4_body_enabled();
        const bool df_mhead  = I.df != nullptr && I.df->mxf4_head_enabled();
        const bool df_kpq    = I.df != nullptr && I.df->kp_nvfp4_enabled();
        char       adap_s[128] = "";  // Wave G7b knobs, only when adaptive32 is on (same single line)
        if (I.adaptive_tree32)
            std::snprintf(adap_s, sizeof(adap_s), " adap(spine=%u graft=%u exact=%d sharp=%d)", I.adap.min_spine,
                          I.adap.graft_cap, int(I.adap.exact_chain_gain), int(I.adap.sharp_cont));
        std::fprintf(stderr,
                     "[muse_glimmer] rank %u/%u flags: w4a16=%d decode_fused=%d fused_lmhead=%d lmhead_r1_gemv=%d "
                     "bf16_ar=%d mxf4_prefill=%d mxf4_terms=%u prefill_fused_quant=%d gqa_prefill_attn=%d graphs=%d "
                     "df=%d df_graphs=%d tree_verify=%d smart_tree=%d tree_nodes=%u roce_fuse=%d prefill_overlap=%d "
                     "df_head_screen=%d df_fused_conv=%d tree_attn_mma=%d verify_mxf4=%d verify_mxf4_terms=%u "
                     "hybrid_tree=%d commit_overlap=%d df_mxf4_body=%d df_mxf4_head=%d df_kp_nvfp4=%d "
                     "roce_quant_fuse=%d fp8_ar=%d hybrid_w4a16_guq=%d hybrid_w4a16_q_only=%d comb31_v2=%d "
                     "hybrid_tree_v2=%d adaptive_tree32=%d g11_quant_pad=%d g11_head_quant_fuse=%d "
                     "g12_qkvg=%d g12_gate_up=%d g12_attn_fast=%d g12_attn_gate=%d g13_adap_r16=%d w10_quant_opt=%d "
                     "w10_rope_rows=%d w12_batch_tree=%d w12_pf_first_tok=%d w12_gu_bm128=%d "
                     "r1_attn_reuse=%d r1_qkvg_bm128=%d r1_morph=%d r1_tail_absorb=%u "
                     "r2_busy_chunk=%u r2_batch_draft=%d r2_multi_graft=%d r2_tail128=%d "
                     "r3_reg_nq=%d r3_l2_strip=%d r3_morph_curve=%d c2r1_swa_bm192=%d c2r1_tap_clip=%d "
                     "c2r2_burst_drain=%d c2r2_batch_z=%d c2r2_async_commit=%d chunk=%u%s\n",
                     I.rank, I.W, int(I.w4a16_mma), int(I.decode_fused), int(I.fused_lmhead), int(I.lmhead_r1_gemv),
                     int(I.bf16_ar), int(I.mxf4_prefill), I.mxf4_terms, int(I.prefill_fused_quant),
                     int(I.gqa_prefill_attn), int(I.graphs_on), int(I.df_on), int(I.df_graphs), int(I.tree_verify),
                     int(I.smart_tree), I.tree_nodes, int(I.roce_fuse), int(I.prefill_overlap), int(df_screen),
                     int(df_fconv), int(I.tree_attn_mma), int(I.verify_mxf4), I.verify_mxf4_terms, int(I.hybrid_tree),
                     int(I.commit_overlap), int(df_mbody), int(df_mhead), int(df_kpq), int(I.roce_quant_fuse),
                     int(I.fp8_ar), int(I.hybrid_w4a16_guq), int(I.hybrid_w4a16_q_only), int(I.comb31_v2),
                     int(I.hybrid_tree_v2), int(I.adaptive_tree32), int(I.g11_quant_pad), int(I.g11_head_quant_fuse),
                     int(I.g12_prefill_qkvg), int(I.g12_prefill_gate_up), int(I.g12_prefill_attn_fast),
                     int(I.g12_prefill_attn_gate_fuse), int(I.g13_adaptive_r16), int(I.w10_quant_opt),
                     int(I.w10_rope_rows), int(I.w12_batch_tree), int(I.w12_prefill_first_tok),
                     int(I.w12_fused_gate_up_bm128), int(I.r1_attn_reuse), int(I.r1_qkvg_bm128), int(I.r1_morph),
                     I.r1_tail_absorb, I.busy_chunk_rows, int(I.r2_batch_draft), int(I.r2_multi_graft),
                     int(I.r2_tail128), int(I.r3_reg_norm_quant), int(I.r3_l2_strip), int(I.r3_morph_curve),
                     int(I.c2r1_swa_bm192), int(I.c2r1_tap_clip), int(I.c2r2_burst_drain), int(I.c2r2_batch_z),
                     int(I.c2r2_async_commit), I.chunk_rows, adap_s);
    }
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
    {
        std::lock_guard<std::mutex> ex(I.exec_mu);
        I.snap_wait_idle();
    }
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
    if (!req.json_schema.empty()) {
        return Status::Err(ErrorCode::Unsupported, "muse_glimmer: response_format json_schema is not supported");
    }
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

Status MuseGlimmerEngine::set_runtime_ab_flags(bool spec_enabled, bool, float) {
    // DFlash-2 A/B: rank 0's plan carries the decision to rank 1 (spec_step), so only rank 0's flag matters.
    impl_->spec_rt.store(spec_enabled, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lk(impl_->state_mu);
    impl_->metrics.spec_enabled = impl_->df_on && spec_enabled;
    return Status::Ok();
}

armature::RuntimeAbFlags MuseGlimmerEngine::runtime_ab_flags() const {
    armature::RuntimeAbFlags f;
    f.spec_enabled        = impl_->spec_rt.load(std::memory_order_relaxed);
    f.head_screen_enabled = impl_->df != nullptr && impl_->df->head_screen_enabled();
    return f;
}

armature::cache::MorphSessionCorpus* MuseGlimmerEngine::morph_corpus() noexcept {
    return impl_ ? impl_->morph_corpus.get() : nullptr;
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
    s.spec_enabled = I.df_on && I.spec_rt.load(std::memory_order_relaxed);  // vllm:spec_decode_* only when on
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
    s.draft_tier = I.df_on ? "dflash2" : "none";
    s.kv_dtype = "bf16";
    s.spec_mode = I.df_on ? "dflash" : "off";  // /server_info spec_method "dflash", draft_tier "dflash2"
    s.model_family = "muse_glimmer";
    s.bundle_format_version = I.info.format_version;
    s.max_model_len = I.cfg.max_model_len;
    s.max_num_seqs = static_cast<uint32_t>(I.slots.size());
    s.prefill_chunk = I.chunk_rows;
    s.busy_chunk = I.busy_chunk_rows;
    s.spec_max_k = I.df_on ? I.df_k : 0u;
    s.tp_size = I.cfg.tp_size;
    s.ssd_cache_on = I.prefix_cache_on && !I.cfg.ssd_cache_dir.empty();
    s.cuda_graphs_on = I.graphs_on;
    return s;
}

Status MuseGlimmerEngine::debug_generate(const std::vector<int32_t>& prompt, const MgDebugOptions& opts,
                                         MgDebugResult* out) {
    if (out == nullptr || prompt.empty()) return Status::Err(ErrorCode::InvalidArgument, "muse_glimmer debug: bad args");
    Impl& I = *impl_;
    if (I.tp_follower()) return Status::Err(ErrorCode::Unsupported, "muse_glimmer tp: debug_generate runs on rank 0");
    // Validate length, verify_rows, and vocab bounds BEFORE any TP=2 RoCE broadcast so rank 0 never desyncs rank 1.
    if (uint64_t(prompt.size()) + uint64_t(opts.new_tokens) + 1u > I.cfg.max_model_len) {
        return Status::Err(ErrorCode::InvalidArgument, "muse_glimmer debug: bad prompt length");
    }
    if (opts.verify_rows > kRows) {
        return Status::Err(ErrorCode::InvalidArgument, "muse_glimmer debug: verify_rows > 16");
    }
    for (int32_t t : prompt) {
        if (t < 0 || static_cast<uint32_t>(t) >= I.V) {
            return Status::Err(ErrorCode::InvalidArgument, "muse_glimmer debug: token id out of range");
        }
    }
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
    r.dflash_on = I.df_on;
    r.prefix_cache_on = I.prefix_cache_on;
    r.spec_k = I.df_on ? I.df_k : 0u;
    if (I.df) {
        r.dflash_bytes            = I.df->device_bytes();
        r.dflash_graph_captures   = I.df->graph_captures();
        r.dflash_graph_launches   = I.df->graph_launches();
        r.r2_batch_sweep_enabled  = I.df->batch_sweep_enabled();
        r.r2_batch_propose_calls  = I.df->batch_propose_calls();
        r.r2_batch_propose_sweeps = I.df->batch_propose_sweeps();
        r.r2_batch_ingest_calls   = I.df->batch_ingest_calls();
    }
    r.cuda_graphs_on = I.graphs_on;
    r.graph_captures = I.graph_captures;
    r.graph_launches = I.graph_launches;
    r.batch_tree_steps = I.batch_tree_steps;
    r.batch_tree_slots_total = I.batch_tree_slots_total;
    r.batch_tree_graph_captures = I.batch_tree_graph_captures;
    r.r2_in_batch_morph_slots = I.r2_in_batch_morph_slots;
    r.r2_multi_graft_branches = I.r2_multi_graft_branches;
    r.r2_multi_graft_nodes = I.r2_multi_graft_nodes;
    r.r2_busy_chunk_prefills = I.r2_busy_chunk_prefills;
    r.r2_busy_chunk_batched_prefills = I.r2_busy_chunk_batched_prefills;
    r.r2_tail128_absorbs = I.r2_tail128_absorbs;
    r.c2r2_burst_drain_prefills = I.c2r2_burst_drain_prefills;
    r.c2r2_async_commits = I.c2r2_async_commits;
    return r;
}

} // namespace stator::muse_glimmer
