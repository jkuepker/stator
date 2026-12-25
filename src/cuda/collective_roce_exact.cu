// src/cuda/collective_roce_exact.cu — IEEE-strict `st_roce_*` GPU-doorbell collective kernels for RoceCollective
// (`--ftz=false --prec-div=true --prec-sqrt=true`; the only arithmetic is `__fadd_rn` / `__fmul_rn` + BF16 RNE
// rounding — never fast math, no tcgen05 / TMEM, no local arrays, no runtime 64-bit division; STACK:0 LOCAL:0).
//
// FENCE RULE (GB10 / sm_121a): system-scope fences (membar.sys / fence.*.sys) are executed by ONE thread per CTA
// (tid == 0) and never by every thread. A CTA-wide fence.acq_rel.sys (512 threads, f74bde7) serialized ~512
// NVLink-C2C coherence drains and put a ~2.44 ms floor under every chunk (lat4k 2445 us vs 13 us). Ordering instead
// follows the PTX causality chain: writer stores (st.global.cg) -> bar.sync -> tid 0 fence.sc.sys -> st.release.sys
// (producer side), and tid 0 ld.acquire.sys -> bar.sync -> __ldcv loads (consumer side).
//
// ---- v23 single-CTA path (payload <= 64 KiB, and every size under STATOR_NO_V24_ROCE_FAST=1) ----------------------
// One launch = one collective of arbitrary `count` (0 is never launched; counts above the slot capacity are chunked
// INSIDE the kernel), single CTA of kRoceThreads threads. Per chunk c (seq = dev_seq_at_entry + c + 1, slot = seq % 4):
//   1. stage   : all threads copy the local slice into stage_send[slot] (st.global.cg: v4.u32 when 16 B aligned,
//                element tail / fallback otherwise), __syncthreads().
//   2. ring    : thread 0 writes cmd[slot] (relaxed.sys), __threadfence_system() (the CTA's only producer-side .sys
//                fence; cumulative over the stores ordered before it by bar.sync), st.release.sys req_seq = seq.
//   3. wait    : thread 0 spins ld.acquire.sys ack_seq >= seq; every 256 polls it checks abort_flag / shutdown and the
//                timeout (elapsed accumulated from forward %globaltimer steps only -> a non-monotonic timer re-sync
//                can never fake a timeout; timeout -> sticky fault_flag + fault_code + fault_seq, kernel exits without
//                touching dst). Success: dev_seq = seq, fence.sys, __syncthreads() publishes the verdict (thread 0's
//                acquire + bar.sync orders every thread's later stage_recv loads).
//   4. combine : all threads read the peer slice from stage_recv[slot] with __ldcv (system-coherent, never cached:
//                the slot address repeats every 4 seqs) and the local slice from src, then
//                  sum     : acc = __fadd_rn(v0, v1) with v0 = rank 0's element, v1 = rank 1's element on BOTH ranks
//                            (identical operands in identical order -> bit-identical results, NaN payloads included);
//                            BF16 widens exactly (bits << 16) and rounds back with __float2bfloat16_rn.
//                  gather  : dst[rank * count + i] = local[i], dst[peer * count + i] = peer[i].
//                  hc_write: the BF16 sum above (written to y unless y_discard), then for s < hc_count
//                            X[r, s, d] = rA(X[r, s, d] + rA(y_red * inj[r, s])) with (r, d) = divmod(i, d_model) —
//                            qw4_hc_write's exact arithmetic (rA = RNE with NaN quieting, NOT __float2bfloat16_rn).
//                            uint4 fast path (8 BF16 / thread-iteration, one divmod per 8) when d_model,
//                            x_row_stride and e0 are multiples of 8 and y / local / peer / X are 16 B aligned;
//                            scalar per-element path otherwise (and for the < 8-element tail).
//                (__ldcv / __stcg below denote ld.global.cv / st.global.cg, issued through the forceinline PTX
//                helpers st_roce_ld_cv / st_roce_st_cg — never the header intrinsics.)
//                Each element is read and written by the same thread, so dst == src (in place) is safe. The chunk
//                ends with __syncthreads() before chunk c + 1 is staged.
//
// ---- v24 multi-CTA pipeline (payload > 64 KiB) ---------------------------------------------------------------------
// Host launch order per call (lookahead 1): stage(0); for c: { stage(c+1) if any; wait_ack(c); combine(c) }.
//   st_roce_stage_multi_exact   : <= 48 CTAs. seq = dev_seq + seq_ahead (1 for c == 0, else 2 — stream order puts
//                                 stage(c >= 1) after wait_ack(c-2) and before wait_ack(c-1)). Grid-stride __stcg
//                                 copy, __syncthreads(), thread 0 fences (.sys, one per CTA) and takes a
//                                 device-memory atomic ticket (atom.acq_rel.gpu); the LAST CTA's thread 0 fences,
//                                 resets the ticket to 0 (the next
//                                 stream-ordered launch sees 0), re-checks the sticky flags and rings cmd[slot] +
//                                 req_seq. Every CTA always takes its ticket (even when skipping work after a fault),
//                                 so the ticket can never wedge. No CTA ever waits for another (no co-residency need).
//   st_roce_wait_ack_exact      : 1 CTA / 1 warp, thread 0 spins (the only spinning kernel of the pipeline):
//                                 seq = dev_seq + 1; success -> dev_seq = seq; failure -> sticky fault.
//   st_roce_combine_*_multi_exact: <= 48 CTAs. seq = dev_seq (the chunk just acknowledged); thread 0 of every CTA
//                                 re-acquires ack_seq >= seq and checks fault_flag (skip after a failed wait), then the
//                                 same element math as the single-CTA path over a grid-stride index space.
// Every sequence number is derived on device from DoorbellCtrl::dev_seq; kernel arguments only carry chunk-relative
// offsets / lengths, so a captured graph replays any number of times (mixed with eager calls) without re-capture.
//
// ---- Wave D lane D1: fused all-reduce + RMSNorm + res_add + next RMSNorm (kRoceOpResNormBF16) --------------------
// The host guarantees d_model <= 8192 and rows * d_model * 2 <= slot_bytes, so the collective is ONE chunk (seq =
// dev_seq + 1) and a row is never split. Row math runs on kRoceResNormThreads = 256 threads per row (the exact
// thread-strided order of mg_rmsnorm_res_add_kernel; replicated here, family headers are off limits), the reduced row
// staged in a 16 KB __shared__ BF16 buffer (lossless: every staged value is a BF16):
//   1. y_red = st_roce_sum_{vec,elem}<BF16> (rank-0-first, __float2bfloat16_rn) -> s_row (+ y unless y_discard)
//   2. ss: thread t, i = t, t + 256, ...: __fmaf_rn(x, x, acc); warp xor butterfly 16..1 (__fadd_rn); warp partials
//      0..7 in order; inv = __fdiv_rn(1, __fsqrt_rn(__fadd_rn(__fdiv_rn(ss, float(d)), eps)))
//   3. n = bf2f(rA(__fmul_rn(__fmul_rn(x, inv), w'))) with w' = w (standard) or __fadd_rn(1, w) (centered);
//      h = rA(__fadd_rn(h, n)) -> h_inout and s_row
//   4. (next_w) same norm over s_row with next_eps / next_centered -> x_out = rA(...)
// with rA = st_roce_f2bf_q (RNE, NaN quieted with payload). Paths:
//   <= 64 KiB (decode R = 1..4 at d 6656): st_roce_allreduce_bf16_res_norm_exact, 1 CTA x 256: stage -> ring -> spin
//              -> rows 0..R-1 sequentially (__syncthreads between rows).
//   >  64 KiB: st_roce_stage_multi_exact -> st_roce_wait_ack_exact -> st_roce_combine_res_norm_multi_exact<<<R, 256>>>
//              (CTA r = row r; thread 0 re-acquires ack_seq >= dev_seq and checks fault_flag first; never spins).
//
// ---- Wave G2a: + fused MXF4 quantization of the next-norm output (RoceResNormMxf4Params, T = 1 / 2) ------------------
// Same wire format / op (kRoceOpResNormBF16), same row math (st_roce_res_norm_row<kTerms>, kTerms = 0 is the legacy
// row). After step 4 the BF16 x of the row is also written back into s_row (x_out only when requested), then
// st_roce_mx_quant_row quantizes it from SMEM (no DRAM round trip of x): |x| max bits -> power-of-two s_row ->
// per 16-block UE4M3 code + E2M1 nibbles via div.rn + cvt.rn.satfinite.e2m1x2 (+ exact fma.rn residual term for T = 2).
// Padded rows [rows, rows_zero) (rows_zero: 0 -> rows_padded, see RoceResNormMxf4Params) are zero-filled by extra CTAs
// that never wait on the doorbell:
//   <= 64 KiB: st_roce_allreduce_bf16_res_norm_mxf4_exact<T><<<1 + rows_zero - rows, 256>>> (CTA 0 spins + rows).
//   >  64 KiB: stage_multi -> wait_ack -> st_roce_combine_res_norm_mxf4_multi_exact<T><<<rows + pad CTAs, 256>>>
//              (kRocePadRowsPerCta = 32 padded rows per extra CTA).
// The E2M1 cvt is sm_120+ PTX (guarded; traps below sm_120 — the host returns Unsupported for CC < 12.0).
//
// ---- Wave G10b ------------------------------------------------------------------------------------------------------
//  * Fused row max: step 4 of st_roce_res_norm_tail<kTerms != 0> accumulates the |x| max bits of the x it writes
//    (warp butterfly -> s_redm[0..7]) and its single bar.sync publishes s_row AND s_redm, so st_roce_mx_quant_row
//    skips its former Pass 1 (a full SMEM re-read + one bar.sync per row). Bitwise identical (order-free max over the
//    same d elements); the FP8 combine (st_roce_fp8_res_norm_row) shares the tail and gets it too.
//  * BF16 multi-CTA combines prefetch h / post_w / next_w to L2 at entry (as the FP8 combine since G5c).
//  * Padded rows: 32 per extra CTA, padded CTAs probe fault_flag only, optional rows_zero bound.
//  * ST_ROCE_BF16_STAGE_MAX_CTAS: grid cap of the BF16 res_norm stage_multi (Wave G11 default 4u; runtime env
//    STATOR_ROCE_BF16_STAGE_MAX_CTAS=<1..48> / rollback STATOR_NO_ROCE_G11_STAGE_CAP=1).
//
// ---- Wave G2b: FP8 E4M3 group-128 wire (kRoceOpResNormFP8, CollectiveResNorm::fp8_ar) -------------------------------
// Same fused tail (st_roce_res_norm_tail<kTerms>, kTerms 0 / 1 / 2), different step 1. Wire row = [e4m3 codes, d | f32
// group scales, d / 128 | zero pad to 16 B]. Stage (Wave G4b map): 8 lanes x 16 elements per 128-group, every wire
// access a 16 B vector: finite |x| max bits (8-lane shfl butterfly), segment NaN ballot, s = div.rn(amax, 448) (0 for
// an all-zero group), inv = div.rn(1, s) once per group, codes cvt.rn.satfinite.e4m3x2(mul.rn(x, inv)) (div.rn(x, s)
// only when 1 / s overflows, amax < ~448 * 2^-128), +-Inf / NaN elements -> reserved code 0x7F | sign, scale sign bit =
// "group has a NaN"; scale words gathered in SMEM and stored as uint4. Combine: decode BOTH wire rows (our own staged
// row via ld.cg — from the G7a device mirror, else stage_send —, the peer's from stage_recv via ld.cv) exactly (e4m3 ->
// f32, mul.rn by |s|; G5c: hw cvt) and y_red = __float2bfloat16_rn(__fadd_rn(rank 0, rank 1)), so both ranks are
// bit-identical. Paths:
//   rows > 1 or wire > 64 KiB: st_roce_stage_fp8_multi_exact<<<fp8_stage_ctas(rows)>>> -> st_roce_wait_ack_exact ->
//              st_roce_combine_res_norm_fp8_multi_exact<T><<<rows | rows + pad CTAs>>> (never spins).
//   else     : st_roce_allreduce_fp8_res_norm_exact<T><<<1 | 1 + rows_zero - rows>>> (CTA 0 spins).
// The E4M3 cvt is sm_89+ PTX (guarded; traps below — the host returns Unsupported for CC < 8.9).
//
// ---- Wave G7a: few-CTA FP8 stage + device-memory local-row mirror ------------------------------------------------
//  * Stage: grid = fp8_stage_ctas(rows) = min(rows, ST_ROCE_FP8_STAGE_MAX_CTAS = 8); CTA b owns the WHOLE rows b,
//    b + grid, ... (Wave G4b one-CTA-per-row chunk map, chunk iterations whose whole warp is past d / 16 skipped
//    warp-uniformly), bar.sync between rows (s_tail reuse), next row's BF16 loads issued before the current row is
//    quantized. ONE fence.sc.sys + ticket per CTA (the G5c 2-CTAs-per-row map paid 2 * rows of them: 38.4 us at
//    R = 32).
//  * Mirror: with RoceKernelParams::local_fp8 the stage stores every code / tail uint4 to stage_send (for the NIC) AND
//    to the device-memory mirror; the combine decodes its own row from the mirror (L2) instead of mapped stage_send.
//    Same bytes -> same outputs, so a rank with and a rank without the mirror still agree bitwise.
//
// ---- Wave G5c: hardware decode -----------------------------------------------------------------------------------
//  * Combine decode: cvt.rn.f16x2.e4m3x2 + cvt.f32.f16 (every finite e4m3fn value — subnormals and -0 included — is
//    exact in f16, f16 -> f32 is exact, so the decoded FP32 bits equal the former integer decode), then mul.rn by |s|;
//    reserved codes (0x7F / 0xFF) are detected per 32-bit word with one SWAR mask and replaced as before (qNaN when the
//    scale word's NaN flag is set, else +-Inf). The two BF16 roundings of an element pair are one cvt.rn.bf16x2.f32
//    (the same RNE / canonical-NaN F2FP rounding as __float2bfloat16_rn). The row's device-memory tail operands (h row,
//    post_w, next_w) are prefetched to L2 at kernel entry, overlapping the doorbell probe and step 1.

#include "cuda/collective_roce.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <string>
#include <type_traits>

// Wave G7a compile-time A/B knobs (never environment variables):
//   ST_ROCE_FP8_STAGE_MAX_CTAS : multi-CTA FP8 stage grid cap (grid = fp8_stage_ctas(rows, cap) = min(rows, cap)),
//                                default kRoceFp8StageCtas = 8 (R = 32: 4 whole rows per CTA).
//   ST_ROCE_FP8_LOCAL_DEV      : 1 (default) the FP8 stage mirrors its wire rows into RoceKernelParams::local_fp8 and
//                                the FP8 combine reads its own row from there; 0 ignores local_fp8 (stage_send path).
#ifndef ST_ROCE_FP8_STAGE_MAX_CTAS
#  define ST_ROCE_FP8_STAGE_MAX_CTAS 12u
#endif
#ifndef ST_ROCE_FP8_LOCAL_DEV
#  define ST_ROCE_FP8_LOCAL_DEV 1
#endif
// Wave G11: ST_ROCE_BF16_STAGE_MAX_CTAS (default 4u, compile-time overridable) lives in collective_roce.hpp and is
// overridden at runtime via RoceKernelParams::bf16_stage_max_ctas (cached once on RoceCollective::create from
// STATOR_ROCE_BF16_STAGE_MAX_CTAS / STATOR_NO_ROCE_G11_STAGE_CAP=1). Fewer CTAs = fewer per-CTA fence.sc.sys C2C
// drains before the ring (GB10 R=32 d=6656 graph sweep: cap=48 325.7 us -> cap=4 290.4 us).

namespace stator::roce {

static_assert(ST_ROCE_FP8_STAGE_MAX_CTAS >= 1u && ST_ROCE_FP8_STAGE_MAX_CTAS <= kRoceMaxCtas,
              "ST_ROCE_FP8_STAGE_MAX_CTAS in [1, kRoceMaxCtas]");

namespace {

constexpr uint32_t kRoceThreads        = 512;
constexpr uint32_t kRoceWaitThreads    = 32;
constexpr uint32_t kRoceSpinCheck      = 255;    // check flags / timer every 256 polls
constexpr uint32_t kRoceSpinHot        = 4096;   // polls before backing off with __nanosleep
constexpr uint64_t kRoceTimerStepCapNs = 10ULL * 1000ULL * 1000ULL;  // max credited %globaltimer step per check
constexpr uint64_t kRoceSlotMask       = static_cast<uint64_t>(kRoceSlots - 1u);

// ---- System-scope memory operations on mapped host memory (sm_70+) ------------------------------------------------
__device__ __forceinline__ uint64_t st_roce_ld_acquire_sys_u64(const uint64_t* p) {
    uint64_t v;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ uint64_t st_roce_ld_relaxed_sys_u64(const uint64_t* p) {
    uint64_t v;
    asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ uint32_t st_roce_ld_relaxed_sys_u32(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ void st_roce_st_release_sys_u64(uint64_t* p, uint64_t v) {
    asm volatile("st.release.sys.global.u64 [%0], %1;" : : "l"(p), "l"(v) : "memory");
}

__device__ __forceinline__ void st_roce_st_release_sys_u32(uint32_t* p, uint32_t v) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" : : "l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ void st_roce_st_relaxed_sys_u64(uint64_t* p, uint64_t v) {
    asm volatile("st.relaxed.sys.global.u64 [%0], %1;" : : "l"(p), "l"(v) : "memory");
}

__device__ __forceinline__ void st_roce_st_relaxed_sys_u32(uint32_t* p, uint32_t v) {
    asm volatile("st.relaxed.sys.global.u32 [%0], %1;" : : "l"(p), "r"(v) : "memory");
}

// Multi-CTA ticket: acq_rel at GPU scope, so the last CTA acquires every earlier CTA's (system-fenced) staging stores.
__device__ __forceinline__ uint32_t st_roce_atom_add_acq_rel_gpu_u32(uint32_t* p, uint32_t v) {
    uint32_t old;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
    return old;
}

// ---- Bulk cache-operator loads / stores as forceinline PTX --------------------------------------------------------
// The CUDA header __ldcv / __stcg overloads are `__device__ __inline__` (not forceinline); an outlined 32-bit overload
// is an ABI call with an 8 B frame (REG:40 STACK:8 LOCAL:0 on exactly the two F32 kernels, the only users of the
// unsigned-int overloads). These helpers are the only bulk accessors in this file, so no kernel can emit a call.
// Loads carry no "memory" clobber (pure reads of a buffer this kernel never writes; volatile keeps them un-merged and
// ordered after the publishing bar.sync); stores clobber memory like the header versions.
__device__ __forceinline__ uint16_t st_roce_ld_cv(const uint16_t* p) {
    uint16_t v;
    asm volatile("ld.global.cv.u16 %0, [%1];" : "=h"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ uint32_t st_roce_ld_cv(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.global.cv.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ uint4 st_roce_ld_cv(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

// ld.global.cg (L2, never L1): this rank's OWN staged FP8 wire row in stage_send. Only this GPU ever writes stage_send
// (st.global.cg, i.e. at L2 — the NIC only reads it), so an L2 load is coherent with those stores (same kernel after a
// bar.sync, or an earlier stream-ordered kernel) without the system-coherent re-fetch of ld.cv. volatile: kept after
// the publishing bar.sync like st_roce_ld_cv.
__device__ __forceinline__ uint32_t st_roce_ld_cg(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ uint4 st_roce_ld_cg(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ void st_roce_st_cg(uint16_t* p, uint16_t v) {
    asm volatile("st.global.cg.u16 [%0], %1;" : : "l"(p), "h"(v) : "memory");
}

__device__ __forceinline__ void st_roce_st_cg(uint32_t* p, uint32_t v) {
    asm volatile("st.global.cg.u32 [%0], %1;" : : "l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ void st_roce_st_cg(uint4* p, uint4 v) {
    asm volatile("st.global.cg.v4.u32 [%0], {%1, %2, %3, %4};"
                 : : "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

// IEEE RN FP32 add (== __fadd_rn under --ftz=false: no .ftz, never contracted), as PTX for the F32 kernels.
__device__ __forceinline__ float st_roce_fadd_rn(float a, float b) {
    float r;
    asm("add.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ uint64_t st_roce_globaltimer_ns() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

// Sticky-fault / abort / shutdown probe (relaxed.sys; the flags only ever go 0 -> 1).
__device__ __forceinline__ uint32_t st_roce_flags_bad(const DoorbellCtrl* ctrl) {
    return st_roce_ld_relaxed_sys_u32(&ctrl->fault_flag) | st_roce_ld_relaxed_sys_u32(&ctrl->abort_flag) |
           st_roce_ld_relaxed_sys_u32(&ctrl->shutdown);
}

// ---- Element helpers --------------------------------------------------------------------------------------------
// Rank-0-first BF16 pair sum: lo/hi halves of a 32-bit word hold two BF16 elements.
__device__ __forceinline__ uint32_t st_roce_bf16x2_sum(uint32_t r0, uint32_t r1) {
    const float a_lo = __uint_as_float(r0 << 16);
    const float a_hi = __uint_as_float(r0 & 0xFFFF0000u);
    const float b_lo = __uint_as_float(r1 << 16);
    const float b_hi = __uint_as_float(r1 & 0xFFFF0000u);
    const uint32_t lo = static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(__fadd_rn(a_lo, b_lo))));
    const uint32_t hi = static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(__fadd_rn(a_hi, b_hi))));
    return lo | (hi << 16);
}

__device__ __forceinline__ uint32_t st_roce_f32_sum(uint32_t r0, uint32_t r1) {
    return __float_as_uint(st_roce_fadd_rn(__uint_as_float(r0), __uint_as_float(r1)));
}

template <uint32_t kOp>
__device__ __forceinline__ uint32_t st_roce_sum_word(uint32_t local, uint32_t peer, bool rank0) {
    const uint32_t r0 = rank0 ? local : peer;  // operand order fixed to (rank 0, rank 1) on both ranks
    const uint32_t r1 = rank0 ? peer : local;
    if constexpr (kOp == kRoceOpSumF32) {
        return st_roce_f32_sum(r0, r1);
    } else {
        return st_roce_bf16x2_sum(r0, r1);
    }
}

template <uint32_t kOp>
__device__ __forceinline__ uint4 st_roce_sum_vec(uint4 local, uint4 peer, bool rank0) {
    uint4 out;
    out.x = st_roce_sum_word<kOp>(local.x, peer.x, rank0);
    out.y = st_roce_sum_word<kOp>(local.y, peer.y, rank0);
    out.z = st_roce_sum_word<kOp>(local.z, peer.z, rank0);
    out.w = st_roce_sum_word<kOp>(local.w, peer.w, rank0);
    return out;
}

// Scalar element sum (T = uint16_t BF16 bits or uint32_t F32 bits).
template <uint32_t kOp, class T>
__device__ __forceinline__ T st_roce_sum_elem(T local, T peer, bool rank0) {
    const T r0 = rank0 ? local : peer;
    const T r1 = rank0 ? peer : local;
    if constexpr (kOp == kRoceOpSumF32) {
        return static_cast<T>(st_roce_f32_sum(static_cast<uint32_t>(r0), static_cast<uint32_t>(r1)));
    } else {
        const float a = __uint_as_float(static_cast<uint32_t>(r0) << 16);
        const float b = __uint_as_float(static_cast<uint32_t>(r1) << 16);
        return static_cast<T>(__bfloat16_as_ushort(__float2bfloat16_rn(__fadd_rn(a, b))));
    }
}

// ---- Hyper-Connection write (bitwise replica of qw4_hc_write / qw4_hc_write_elem; family headers are off limits) ----
__device__ __forceinline__ float st_roce_bf2f(uint16_t b) { return __uint_as_float(static_cast<uint32_t>(b) << 16); }

// RNE FP32 -> BF16 with NaN quieting (payload kept) == qw4_f2bf. Deliberately NOT __float2bfloat16_rn (canonical NaN).
__device__ __forceinline__ uint16_t st_roce_f2bf_q(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

// X_s <- rA(X_s + rA(y * inj_s)) (contract §3.2), IEEE RN products / sums that nvcc can never contract into an FMA.
__device__ __forceinline__ uint16_t st_roce_hc_elem(uint16_t x_bits, float y, float inj) {
    const float t = st_roce_bf2f(st_roce_f2bf_q(__fmul_rn(y, inj)));
    return st_roce_f2bf_q(__fadd_rn(st_roce_bf2f(x_bits), t));
}

__device__ __forceinline__ bool st_roce_aligned16(const void* a, const void* b) {
    return ((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b)) & 15u) == 0u;
}

__device__ __forceinline__ bool st_roce_aligned16(const void* a, const void* b, const void* c) {
    return ((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b) | reinterpret_cast<uintptr_t>(c)) &
            15u) == 0u;
}

// ---- Bulk helpers. (tid, stride) = (threadIdx.x, kRoceThreads) for the single-CTA path or the global grid-stride
// index space for the multi-CTA kernels; the vector / tail split depends only on the (common) addresses and nbytes, so
// every element is owned by exactly one thread. ---------------------------------------------------------------------

// Stage: src (device / any global memory) -> stage_send slot (mapped host memory, streaming st.global.cg; the caller
// publishes with bar.sync + ONE tid-0 __threadfence_system() before the req_seq release). Bulk accesses avoid
// .STRONG.SYS per 16 B.
// Wave G3a: st_roce_st_cg carries a "memory" clobber (a compiler barrier), so a plain `load; st_cg` grid-stride loop
// (even under `#pragma unroll 4`) can never hoist the next load above the previous store: one full DRAM latency per
// vector. The vector copy therefore runs in guarded batches of kRoceStageBatch vectors per thread-iteration (all loads
// of a batch issued before its first store; one latency per batch). The batch loop itself stays rolled and fully
// guarded (no remainder loop, no runtime trip-count division => no udiv64 / stack frame); same vector -> thread map.
constexpr uint32_t kRoceStageBatch = 4u;

__device__ __forceinline__ void st_roce_stage_vec(uint4* d, const uint4* s, uint64_t nv, uint64_t first,
                                                  uint64_t stride) {
#pragma unroll 1
    for (uint64_t i = first; i < nv; i += kRoceStageBatch * stride) {
        uint4 b[kRoceStageBatch];
#pragma unroll
        for (uint32_t u = 0u; u < kRoceStageBatch; ++u) {
            const uint64_t j = i + u * stride;
            b[u]             = make_uint4(0u, 0u, 0u, 0u);
            if (j < nv) b[u] = s[j];
        }
#pragma unroll
        for (uint32_t u = 0u; u < kRoceStageBatch; ++u) {
            const uint64_t j = i + u * stride;
            if (j < nv) st_roce_st_cg(d + j, b[u]);
        }
    }
}

// Element tail [done, nbytes) of a stage (misaligned buffers: everything).
template <class T>
__device__ __forceinline__ void st_roce_stage_tail(uint8_t* dst, const uint8_t* src, uint64_t nbytes, uint64_t done,
                                                   uint64_t tid, uint64_t stride) {
    const T*       s  = reinterpret_cast<const T*>(src + done);
    T*             d  = reinterpret_cast<T*>(dst + done);
    const uint64_t ne = (nbytes - done) / sizeof(T);
    // STACK:0 rule: element tail kept rolled. A runtime-unrolled grid-stride loop needs its 64-bit trip count
    // ceil((ne - tid) / stride) with a runtime stride => nvcc's udiv64 ABI subroutine => a stack frame.
#pragma unroll 1
    for (uint64_t i = tid; i < ne; i += stride) st_roce_st_cg(d + i, s[i]);
}

template <class T>
__device__ __forceinline__ void st_roce_stage(uint8_t* __restrict__ dst, const uint8_t* __restrict__ src,
                                              uint64_t nbytes, uint64_t tid, uint64_t stride) {
    uint64_t done = 0;
    if (st_roce_aligned16(dst, src)) {
        const uint64_t nv = nbytes >> 4;
        st_roce_stage_vec(reinterpret_cast<uint4*>(dst), reinterpret_cast<const uint4*>(src), nv, tid, stride);
        done = nv << 4;
    }
    st_roce_stage_tail<T>(dst, src, nbytes, done, tid, stride);
}

// Copy with the source read through __ldcv (peer staging) or plain loads (local input). dst / src may be identical
// (in-place gather): every element is read and written by the same thread.
template <class T, bool kPeer>
__device__ __forceinline__ void st_roce_copy_out(uint8_t* dst, const uint8_t* src, uint64_t nbytes, uint64_t tid,
                                                 uint64_t stride) {
    uint64_t done = 0;
    if (st_roce_aligned16(dst, src)) {
        const uint64_t nv = nbytes >> 4;
        const uint4*   s  = reinterpret_cast<const uint4*>(src);
        uint4*         d  = reinterpret_cast<uint4*>(dst);
        for (uint64_t i = tid; i < nv; i += stride) {
            if constexpr (kPeer) {
                d[i] = st_roce_ld_cv(s + i);
            } else {
                d[i] = s[i];
            }
        }
        done = nv << 4;
    }
    const T*       s  = reinterpret_cast<const T*>(src + done);
    T*             d  = reinterpret_cast<T*>(dst + done);
    const uint64_t ne = (nbytes - done) / sizeof(T);
    for (uint64_t i = tid; i < ne; i += stride) {
        if constexpr (kPeer) {
            d[i] = st_roce_ld_cv(s + i);
        } else {
            d[i] = s[i];
        }
    }
}

// Combine: dst = sum(local, peer) in rank-0-first order. dst may equal local (in place).
template <uint32_t kOp, class T>
__device__ __forceinline__ void st_roce_combine(uint8_t* dst, const uint8_t* local, const uint8_t* peer,
                                                uint64_t nbytes, uint64_t tid, uint64_t stride, bool rank0) {
    uint64_t done = 0;
    if (st_roce_aligned16(dst, local, peer)) {
        const uint64_t nv = nbytes >> 4;
        const uint4*   l  = reinterpret_cast<const uint4*>(local);
        const uint4*   p  = reinterpret_cast<const uint4*>(peer);
        uint4*         d  = reinterpret_cast<uint4*>(dst);
        uint64_t       i  = tid;
        // 2-way unrolled BY HAND: both loads of an iteration are issued before either store (same-thread indices
        // only); `unroll 1` keeps ptxas from stacking more uint4 pairs on top.
#pragma unroll 1
        for (; i + stride < nv; i += 2u * stride) {
            const uint4 l0 = l[i];
            const uint4 l1 = l[i + stride];
            const uint4 p0 = st_roce_ld_cv(p + i);
            const uint4 p1 = st_roce_ld_cv(p + i + stride);
            d[i]          = st_roce_sum_vec<kOp>(l0, p0, rank0);
            d[i + stride] = st_roce_sum_vec<kOp>(l1, p1, rank0);
        }
#pragma unroll 1
        for (; i < nv; i += stride) d[i] = st_roce_sum_vec<kOp>(l[i], st_roce_ld_cv(p + i), rank0);
        done = nv << 4;
    }
    const T*       l  = reinterpret_cast<const T*>(local + done);
    const T*       p  = reinterpret_cast<const T*>(peer + done);
    T*             d  = reinterpret_cast<T*>(dst + done);
    const uint64_t ne = (nbytes - done) / sizeof(T);
    // STACK:0 rule (REG:40 STACK:8 on the two F32 kernels, the only instantiation whose tiny 4-byte body invites a
    // runtime unroll here): pinned rolled like the two vector loops above — an unrolled grid-stride loop computes its
    // 64-bit trip count with a runtime stride via the udiv64 ABI subroutine (stack frame). Same element -> thread map.
#pragma unroll 1
    for (uint64_t i = tid; i < ne; i += stride) {
        d[i] = st_roce_sum_elem<kOp, T>(l[i], st_roce_ld_cv(p + i), rank0);
    }
}

// Fused BF16 sum + HcWrite over chunk elements [e0, e0 + n) of y. Element-granular: (r, d) is derived per element from
// the GLOBAL index e0 + i, so a chunk boundary (slot_bytes need not be a multiple of a row) may split a row anywhere.
// y_out / local may alias (in place): element i is read and written by one thread. Distinct (r, s, d) never alias in X
// (host validates x_row_stride >= hc_count * d_model), so every X element is updated by exactly one thread.
// STACK:0 rule: the host guarantees rows * d_model < 2^32, so (r, d) uses an INLINE 32-bit divmod. A 64-bit `/` or `%`
// compiles to a call into nvcc's udiv64 subroutine; inside the single-CTA chunk loop (many live registers across the
// call) that ABI call forced a 24 B stack frame on st_roce_allreduce_bf16_hc_write_exact (v24 9f20301: STACK:24).
// Two packed BF16 X elements (lo = element 2k, hi = 2k + 1) updated with their y values and one stream's inj.
__device__ __forceinline__ uint32_t st_roce_hc_pair(uint32_t x_pair, float y_lo, float y_hi, float inj) {
    const uint32_t lo = st_roce_hc_elem(static_cast<uint16_t>(x_pair & 0xFFFFu), y_lo, inj);
    const uint32_t hi = st_roce_hc_elem(static_cast<uint16_t>(x_pair >> 16), y_hi, inj);
    return lo | (hi << 16);
}

// Vector fast path (Wave 3): 8 BF16 per thread-iteration with uint4 loads / stores on local, peer (ld.cv), y and X.
// Requires d_model % 8 == 0, x_row_stride % 8 == 0, e0 % 8 == 0 (always true: chunk_elems = slot_bytes / 2 is a
// multiple of 2048) and 16 B alignment of y, local, peer and X; then the 8 elements of vector v share one row, so the
// 32-bit divmod runs once per 8 elements. Elements [8 * nv, n) fall through to the scalar loop. Bitwise identical to
// the scalar path: st_roce_sum_vec<BF16> == 8 x st_roce_sum_elem, st_roce_hc_pair == 2 x st_roce_hc_elem. No local
// arrays (named y0..y7 registers), so STACK:0 LOCAL:0.
__device__ __forceinline__ void st_roce_hc_combine(uint16_t* y_out, const uint16_t* local, const uint16_t* peer,
                                                   uint64_t e0, uint64_t n, uint64_t tid, uint64_t stride,
                                                   bool rank0, const RoceHcParams& h) {
    const uint64_t dm      = h.d_model;
    const bool     write_y = h.y_discard == 0u;
    uint64_t       done    = 0;
    if (((h.d_model | h.x_row_stride) & 7u) == 0u && (e0 & 7u) == 0u &&
        ((reinterpret_cast<uintptr_t>(y_out) | reinterpret_cast<uintptr_t>(local) |
          reinterpret_cast<uintptr_t>(peer) | reinterpret_cast<uintptr_t>(h.x)) & 15u) == 0u) {
        const uint64_t nv   = n >> 3;
        const uint32_t dm8  = h.d_model >> 3;
        const uint32_t v0   = static_cast<uint32_t>(e0 >> 3);  // e0 < 2^32 (host-validated rows * d_model)
        const uint4*   l4   = reinterpret_cast<const uint4*>(local);
        const uint4*   p4   = reinterpret_cast<const uint4*>(peer);
        uint4*         y4   = reinterpret_cast<uint4*>(y_out + e0);  // y_out is the BASE of y (index e0 + i)
#pragma unroll 1
        for (uint64_t v = tid; v < nv; v += stride) {
            const uint4 ys = st_roce_sum_vec<kRoceOpSumBF16>(l4[v], st_roce_ld_cv(p4 + v), rank0);
            if (write_y) y4[v] = ys;
            const uint32_t  idx8    = v0 + static_cast<uint32_t>(v);
            const uint32_t  r32     = idx8 / dm8;
            const uint64_t  r       = r32;
            const uint64_t  dv      = idx8 - r32 * dm8;
            const float     y0      = __uint_as_float(ys.x << 16);
            const float     y1      = __uint_as_float(ys.x & 0xFFFF0000u);
            const float     y2      = __uint_as_float(ys.y << 16);
            const float     y3      = __uint_as_float(ys.y & 0xFFFF0000u);
            const float     y4f     = __uint_as_float(ys.z << 16);
            const float     y5      = __uint_as_float(ys.z & 0xFFFF0000u);
            const float     y6      = __uint_as_float(ys.w << 16);
            const float     y7      = __uint_as_float(ys.w & 0xFFFF0000u);
            const uint16_t* inj_row = h.inj + r * h.inj_stride;
            uint16_t*       x_row   = h.x + r * h.x_row_stride + dv * 8u;
#pragma unroll 1
            for (uint32_t s = 0u; s < h.hc_count; ++s) {
                uint4* xp = reinterpret_cast<uint4*>(x_row + static_cast<uint64_t>(s) * dm);
                const uint4 xv  = *xp;
                const float inj = st_roce_bf2f(inj_row[s]);
                uint4       xo;
                xo.x = st_roce_hc_pair(xv.x, y0, y1, inj);
                xo.y = st_roce_hc_pair(xv.y, y2, y3, inj);
                xo.z = st_roce_hc_pair(xv.z, y4f, y5, inj);
                xo.w = st_roce_hc_pair(xv.w, y6, y7, inj);
                *xp  = xo;
            }
        }
        done = nv << 3;
    }
    for (uint64_t i = done + tid; i < n; i += stride) {
        const uint16_t ysum = st_roce_sum_elem<kRoceOpSumBF16, uint16_t>(local[i], st_roce_ld_cv(peer + i), rank0);
        const uint64_t idx  = e0 + i;
        if (write_y) y_out[idx] = ysum;
        const uint32_t  i32     = static_cast<uint32_t>(idx);  // idx < rows * d_model < 2^32 (host-validated)
        const uint32_t  r32     = i32 / h.d_model;
        const uint64_t  r       = r32;
        const uint64_t  d       = i32 - r32 * h.d_model;
        const float     yv      = st_roce_bf2f(ysum);
        const uint16_t* inj_row = h.inj + r * h.inj_stride;
        uint16_t*       x_row   = h.x + r * h.x_row_stride + d;
        for (uint32_t s = 0u; s < h.hc_count; ++s) {
            uint16_t* xp = x_row + static_cast<uint64_t>(s) * dm;
            *xp          = st_roce_hc_elem(*xp, yv, st_roce_bf2f(inj_row[s]));
        }
    }
}

// ---- Fused res_norm row (bitwise replica of mg_rmsnorm_res_add_kernel's block_sum256 / rms_inv / norm_apply) --------
static_assert(kRoceResNormThreads == 256u, "res_norm row math is defined for exactly 8 warps (block_sum256)");
static_assert(kRoceResNormMaxDim % 8u == 0u, "s_row holds whole uint4 vectors");

__device__ __forceinline__ float st_roce_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    return v;
}

// 256-thread block sum, identical bits in every thread; `red` is a __shared__ float[8], safe for back-to-back calls
// (the first bar.sync orders every thread's reads of the previous result before the new partials are written).
__device__ __forceinline__ float st_roce_block_sum256(float v, float* red) {
    v = st_roce_warp_sum(v);
    __syncthreads();
    if ((threadIdx.x & 31u) == 0u) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float s = red[0];
#pragma unroll
    for (int i = 1; i < 8; ++i) s = __fadd_rn(s, red[i]);
    return s;
}

// inv = 1 / sqrt(ss / dim + eps), every step correctly rounded (__fsqrt_rn, never sqrtf / rsqrtf).
__device__ __forceinline__ float st_roce_rms_inv(float ss, uint32_t dim, float eps) {
    return __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(ss, static_cast<float>(dim)), eps)));
}

// x * inv first, then * w (standard) or * (1 + w) (centered) — norm_apply modes 1 / 2.
__device__ __forceinline__ float st_roce_norm_apply(float x, float inv, uint16_t w_bits, uint32_t centered) {
    const float y = __fmul_rn(x, inv);
    const float w = st_roce_bf2f(w_bits);
    return centered != 0u ? __fmul_rn(y, __fadd_rn(1.0f, w)) : __fmul_rn(y, w);
}

// Wave G3a strided-ownership batches. Every per-row loop below keeps the EXACT element -> thread map and per-thread
// order of mg_rmsnorm_res_add_kernel (thread t owns i = t + 256 k, ascending k), but handles kRoceRowBatch consecutive
// k per thread-iteration: all loads of a batch (SMEM row + global h / post_w / next_w) are issued before the first use,
// so a row costs ONE memory latency per batch instead of one per element (the old `unroll 1` loops paid ~26 dependent
// L2 / DRAM round trips per phase at d = 6656). d <= 8192 => <= 32 k per thread => <= 2 batches. Absent elements
// (i >= d) are neither loaded, accumulated nor stored, so the FMA chains are bit-identical to the rolled loops.
// s_row stays: it is the uint4 (coalesced, step 1) -> strided (sum-of-squares order) ownership transpose; its u16
// strided reads are conflict-free (lanes 2 m / 2 m + 1 share one 32-bit word = broadcast).
constexpr uint32_t kRoceRowBatch  = 16u;
constexpr uint32_t kRoceRowStride = kRoceRowBatch * kRoceResNormThreads;  // 4096 elements per batch
static_assert(kRoceResNormMaxDim % kRoceRowStride == 0u && kRoceResNormMaxDim / kRoceRowStride == 2u,
              "<= 2 strided batches per thread and row");
constexpr uint32_t kRoceRowVecs = kRoceResNormMaxDim / (8u * kRoceResNormThreads);  // uint4 per thread in step 1
static_assert(kRoceRowVecs == 4u, "step 1: <= 4 uint4 (8 BF16) vectors per thread and row");

// Sum of squares of the staged BF16 row (thread-strided __fmaf_rn order + block_sum256).
__device__ __forceinline__ float st_roce_row_sumsq(const uint16_t* s_row, uint32_t dim, float* red) {
    float acc = 0.0f;
#pragma unroll 1
    for (uint32_t base = threadIdx.x; base < dim; base += kRoceRowStride) {
        uint16_t xb[kRoceRowBatch];
#pragma unroll
        for (uint32_t j = 0u; j < kRoceRowBatch; ++j) {
            const uint32_t i = base + j * kRoceResNormThreads;
            xb[j]            = 0u;
            if (i < dim) xb[j] = s_row[i];
        }
#pragma unroll
        for (uint32_t j = 0u; j < kRoceRowBatch; ++j) {
            if (base + j * kRoceResNormThreads < dim) {
                const float x = st_roce_bf2f(xb[j]);
                acc           = __fmaf_rn(x, x, acc);
            }
        }
    }
    return st_roce_block_sum256(acc, red);
}

// ---- Wave G2a: fused MXF4 quantization of the next-norm row (see RoceResNormMxf4Params) -----------------------------
// Family-agnostic, IEEE-strict, ftz-immune replica of the 1-pass T-term E2M1 / UE4M3 block-16 row quantizer: every
// value-defining step is an integer bit operation or explicit non-ftz PTX (mul.rn / div.rn / fma.rn .f32) and every
// comparison is done on bit patterns, so the bits never depend on the TU flags. Block b (16 elements, 4 blocks per
// 64-wide k-tile) is owned by thread b % 256 (lanes 4 j .. 4 j + 3 own the 4 blocks of one k-tile, so the 4 UE4M3 codes
// are OR-merged by two xor shuffles into one 32-bit scale word). The per-block arrays (xs[16], q[T][2], sc[T]) are
// fully unrolled with constant indices: registers only (STACK:0 LOCAL:0). Only the E2M1 cvt is sm_120+ PTX; it is
// guarded (trap below sm_120: the host returns Unsupported for CC < 12.0 before anything is launched).
static_assert(kRoceResNormMaxDim / 16u <= 2u * kRoceResNormThreads, "<= 2 blocks of 16 per thread and row");
static_assert(kRoceResNormThreads % 32u == 0u && kRoceResNormThreads / 32u == 8u, "8 warp partials (s_redm[8])");

__device__ __forceinline__ float st_roce_mx_mul_rn(float a, float b) {
    float d;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
    return d;
}

__device__ __forceinline__ float st_roce_mx_div_rn(float a, float b) {
    float d;
    asm("div.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
    return d;
}

__device__ __forceinline__ float st_roce_mx_fma_rn(float a, float b, float c) {
    float d;
    asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(d) : "f"(a), "f"(b), "f"(c));
    return d;
}

// Word index of row r inside one (k-tile, term) scale plane: 64-row blocks; within a block row j = 16 mt + 8 h + g
// (g < 8, h < 2, mt < 4) -> (2 g + h) * 4 + mt (the 4 m16 rows one MMA lane covers are 4 consecutive words).
__device__ __forceinline__ uint32_t st_roce_mx_slot(uint32_t r) {
    return (r & ~63u) | ((((r & 7u) << 1) | ((r >> 3) & 1u)) << 2) | ((r >> 4) & 3u);
}

// E2M1 nibble -> FP32 (integer only; code 8 = -0.0f).
__device__ __forceinline__ float st_roce_mx_e2m1f(uint32_t c) {
    const uint32_t mag  = c & 7u;
    uint32_t       bits = mag < 2u ? (mag != 0u ? 0x3F000000u : 0u) : ((((mag >> 1) + 126u) << 23) | ((mag & 1u) << 22));
    bits |= (c & 8u) << 28;
    return __uint_as_float(bits);
}

// Running max of the |BF16| bit patterns of one packed BF16 pair; non-finite (>= 0x7F80) saturates at 0x7F80 (= Inf).
__device__ __forceinline__ uint32_t st_roce_mx_absmax_pair(uint32_t acc, uint32_t w) {
    const uint32_t lo0 = w & 0x7FFFu;
    const uint32_t hi0 = (w >> 16) & 0x7FFFu;
    const uint32_t lo  = lo0 < 0x7F80u ? lo0 : 0x7F80u;
    const uint32_t hi  = hi0 < 0x7F80u ? hi0 : 0x7F80u;
    const uint32_t m   = lo > hi ? lo : hi;
    return acc > m ? acc : m;
}

// s_row = 2^e, e = max(-126, ceil(log2(amax)) - 10) from the |BF16| max bits; 0 (zero row) / qNaN (non-finite row).
// inv_row = 2^-e (normal: e in [-126, 118]) or 0 when the row produces all-zero codes.
__device__ __forceinline__ void st_roce_mx_row_scale(uint32_t am16, float* s_row, float* inv_row) {
    if (am16 >= 0x7F80u) {
        *s_row   = __uint_as_float(0x7FC00000u);
        *inv_row = 0.0f;
        return;
    }
    if (am16 == 0u) {
        *s_row   = 0.0f;
        *inv_row = 0.0f;
        return;
    }
    const uint32_t ab = am16 << 16;
    int            e  = int(ab >> 23) - 127 + ((ab & 0x007FFFFFu) != 0u ? 1 : 0) - 10;
    if (e < -126) e = -126;
    *s_row   = __uint_as_float(uint32_t(e + 127) << 23);
    *inv_row = __uint_as_float(uint32_t(127 - e) << 23);
}

// UE4M3 code of a block with |.| max bits `amb` (finite): 0 iff amb == 0, else the smallest normal code 8..126 whose
// value is >= div.rn(amax, 6), clamped to [2^-6, 448]. Integer only (ftz-immune).
__device__ __forceinline__ uint32_t st_roce_mx_block_code(uint32_t amb) {
    if (amb == 0u) return 0u;
    const uint32_t vb = __float_as_uint(st_roce_mx_div_rn(__uint_as_float(amb), 6.0f));
    if (vb <= 0x3C800000u) return 8u;    // <= 2^-6 (incl. a quotient that underflowed to 0)
    if (vb >= 0x43E00000u) return 126u;  // >= 448
    const uint32_t c = ((vb + 0x000FFFFFu) >> 20) - 960u;
    return c > 126u ? 126u : c;
}

__device__ __forceinline__ float st_roce_mx_ue4m3_f32(uint32_t c) {
    return c == 0u ? 0.0f : __uint_as_float((c + 960u) << 20);
}

// 8 FP32 -> 8 packed E2M1 nibbles, cvt.rn.satfinite (nibble j = v_j, low nibble = v0). sm_120+ PTX only.
__device__ __forceinline__ uint32_t st_roce_mx_cvt_e2m1x8(float v0, float v1, float v2, float v3, float v4, float v5,
                                                          float v6, float v7) {
    uint32_t packed = 0u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm("{\n"
        "  .reg .b8 q0, q1, q2, q3;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 q0, %2, %1;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 q1, %4, %3;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 q2, %6, %5;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 q3, %8, %7;\n"
        "  mov.b32 %0, {q0, q1, q2, q3};\n"
        "}\n"
        : "=r"(packed)
        : "f"(v0), "f"(v1), "f"(v2), "f"(v3), "f"(v4), "f"(v5), "f"(v6), "f"(v7));
#else
    (void)v0, (void)v1, (void)v2, (void)v3, (void)v4, (void)v5, (void)v6, (void)v7;
#  if defined(__CUDA_ARCH__)
    __trap();  // unreachable: all_reduce_bf16_res_norm rejects mxf4 on CC < 12.0 devices (Unsupported)
#  endif
#endif
    return packed;
}

// 8 residuals r[kOff .. kOff + 7] -> 8 packed E2M1 nibbles of r / s_blk; with compute_res, r[j] = fma.rn(-q[j], s_blk,
// r[j]) (exact). live == false (all-zero block, s_blk == 0) => zero codes, r unchanged.
template <uint32_t kOff>
__device__ __forceinline__ uint32_t st_roce_mx_quant8(float (&r)[16], float s_blk, bool live, bool compute_res) {
    const uint32_t packed = st_roce_mx_cvt_e2m1x8(
        live ? st_roce_mx_div_rn(r[kOff + 0u], s_blk) : 0.0f, live ? st_roce_mx_div_rn(r[kOff + 1u], s_blk) : 0.0f,
        live ? st_roce_mx_div_rn(r[kOff + 2u], s_blk) : 0.0f, live ? st_roce_mx_div_rn(r[kOff + 3u], s_blk) : 0.0f,
        live ? st_roce_mx_div_rn(r[kOff + 4u], s_blk) : 0.0f, live ? st_roce_mx_div_rn(r[kOff + 5u], s_blk) : 0.0f,
        live ? st_roce_mx_div_rn(r[kOff + 6u], s_blk) : 0.0f, live ? st_roce_mx_div_rn(r[kOff + 7u], s_blk) : 0.0f);
    if (compute_res && live) {
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            r[kOff + j] = st_roce_mx_fma_rn(-st_roce_mx_e2m1f((packed >> (4u * j)) & 0xFu), s_blk, r[kOff + j]);
        }
    }
    return packed;
}

// T residual E2M1 terms of one 16-element block xs[0..15] (finite, |.| <= 1024; consumed): q[t][0 | 1] = elements
// 0..7 | 8..15, sc[t] = UE4M3 code (0 for an all-zero residual block).
template <uint32_t kTerms>
__device__ __forceinline__ void st_roce_mx_quant_block(float (&xs)[16], uint32_t (&q)[kTerms][2],
                                                       uint32_t (&sc)[kTerms]) {
#pragma unroll
    for (uint32_t t = 0u; t < kTerms; ++t) {
        uint32_t amb = 0u;
#pragma unroll
        for (uint32_t j = 0u; j < 16u; ++j) {
            const uint32_t a = __float_as_uint(xs[j]) & 0x7FFFFFFFu;
            amb              = amb > a ? amb : a;
        }
        const uint32_t c      = st_roce_mx_block_code(amb);
        const float    s_blk  = st_roce_mx_ue4m3_f32(c);
        const bool     do_res = (t + 1u < kTerms);
        q[t][0]               = st_roce_mx_quant8<0u>(xs, s_blk, c != 0u, do_res);
        q[t][1]               = st_roce_mx_quant8<8u>(xs, s_blk, c != 0u, do_res);
        sc[t]                 = c;
    }
}

// Element (2 j | 2 j + 1) of a packed BF16 pair scaled by inv_row (0 for a dead row).
__device__ __forceinline__ float st_roce_mx_lo(uint32_t w, bool live, float inv_row) {
    return live ? st_roce_mx_mul_rn(__uint_as_float(w << 16), inv_row) : 0.0f;
}
__device__ __forceinline__ float st_roce_mx_hi(uint32_t w, bool live, float inv_row) {
    return live ? st_roce_mx_mul_rn(__uint_as_float(w & 0xFFFF0000u), inv_row) : 0.0f;
}

// Quantize block b of `row` (BF16 pairs x0 | x1, low half = even element) and store its E2M1 bytes and (lane
// sub == 0) the OR-merged k-tile scale word. EVERY lane of the warp must call it (shuffles); act = b < nblk (4-aligned
// lane groups are all active or all inactive since nblk % 4 == 0); inactive lanes pass zeros and store nothing.
template <uint32_t kTerms>
__device__ __forceinline__ void st_roce_mx_emit(const RoceResNormMxf4Params& mx, uint8_t* qrow, uint32_t slot,
                                                uint32_t b, bool act, uint4 x0, uint4 x1, bool live, float inv_row,
                                                uint32_t sub) {
    float xs[16] = {st_roce_mx_lo(x0.x, live, inv_row), st_roce_mx_hi(x0.x, live, inv_row),
                    st_roce_mx_lo(x0.y, live, inv_row), st_roce_mx_hi(x0.y, live, inv_row),
                    st_roce_mx_lo(x0.z, live, inv_row), st_roce_mx_hi(x0.z, live, inv_row),
                    st_roce_mx_lo(x0.w, live, inv_row), st_roce_mx_hi(x0.w, live, inv_row),
                    st_roce_mx_lo(x1.x, live, inv_row), st_roce_mx_hi(x1.x, live, inv_row),
                    st_roce_mx_lo(x1.y, live, inv_row), st_roce_mx_hi(x1.y, live, inv_row),
                    st_roce_mx_lo(x1.z, live, inv_row), st_roce_mx_hi(x1.z, live, inv_row),
                    st_roce_mx_lo(x1.w, live, inv_row), st_roce_mx_hi(x1.w, live, inv_row)};
    uint32_t q[kTerms][2];
    uint32_t sc[kTerms];
    st_roce_mx_quant_block<kTerms>(xs, q, sc);
    const uint32_t kt = b >> 2;
#pragma unroll
    for (uint32_t t = 0u; t < kTerms; ++t) {
        uint32_t w = (sc[t] & 0xFFu) << (8u * sub);
        w |= __shfl_xor_sync(0xFFFFFFFFu, w, 1);
        w |= __shfl_xor_sync(0xFFFFFFFFu, w, 2);
        if (act) {
            *reinterpret_cast<uint2*>(qrow + (static_cast<uint64_t>(kt) * kTerms + t) * 32u + (b & 3u) * 8u) =
                make_uint2(q[t][0], q[t][1]);
            if (sub == 0u) mx.s[static_cast<uint64_t>(kt) * mx.s_kt + t * mx.s_term + slot] = w;
        }
    }
}

// MXF4 rows of the BF16 row x staged in s_row (all 256 threads; no bar.sync; s_row / s_redm are only read). Wave G10b:
// the row's |x| max bits arrive PRE-REDUCED as 8 warp partials s_redm[0..7] — produced by st_roce_res_norm_tail's step
// 4 over exactly the x elements it writes into s_row (every i < d once, st_roce_mx_absmax_pair saturation, warp xor
// butterfly) and published together with s_row by the caller's single bar.sync. That replaces the former Pass 1 (a
// uint4 re-read of the whole row + a second bar.sync); max is order-free and covers the same d elements, so rmax is
// bit-identical. Then: uniform trip count (every lane runs every iteration for the shuffles), each owned block b = t,
// t + 256 re-read from SMEM and quantized. Bitwise == the register-resident 1-pass quantizer (every block depends only
// on its 16 elements, inv_row and live).
template <uint32_t kTerms>
__device__ __forceinline__ void st_roce_mx_quant_row(const RoceResNormMxf4Params& mx, uint32_t row,
                                                     const uint16_t* s_row, uint32_t dm, const uint32_t* s_redm) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t nblk = dm >> 4;  // multiple of 4 (host: d_model % 64 == 0), <= 512
    const uint4*   s4   = reinterpret_cast<const uint4*>(s_row);  // block b = s4[2 b], s4[2 b + 1] (32 B aligned)
    uint32_t       rmax = s_redm[0];
#pragma unroll
    for (uint32_t w = 1u; w < kRoceResNormThreads / 32u; ++w) rmax = rmax > s_redm[w] ? rmax : s_redm[w];
    float s_rs    = 0.0f;
    float inv_row = 0.0f;
    st_roce_mx_row_scale(rmax, &s_rs, &inv_row);
    const bool     live = rmax != 0u && rmax < 0x7F80u;  // finite, non-zero row
    const uint32_t slot = st_roce_mx_slot(row);
    const uint32_t sub  = tid & 3u;  // == b & 3 (256 % 4 == 0)
    uint8_t* const qrow = mx.q + static_cast<uint64_t>(row) * mx.q_row;
#pragma unroll 1
    for (uint32_t b0 = 0u; b0 < nblk; b0 += kRoceResNormThreads) {
        const uint32_t b   = b0 + tid;
        const bool     act = b < nblk;
        uint4          x0  = make_uint4(0u, 0u, 0u, 0u);
        uint4          x1  = make_uint4(0u, 0u, 0u, 0u);
        if (act) {
            x0 = s4[2u * b];
            x1 = s4[2u * b + 1u];
        }
        st_roce_mx_emit<kTerms>(mx, qrow, slot, b, act, x0, x1, live, inv_row, sub);
    }
    if (tid == 0u) mx.row_scale[row] = s_rs;
}

// Padded row (row >= rows): exact zeros (q bytes [0, T * d / 2) = 0, scale words 0, row_scale +0). Any thread count /
// no barrier (callers branch block-uniformly). q rows are 16 B aligned (host: q 16 B aligned, q_row % 16 == 0) and
// T * d / 2 is a multiple of 32 (d % 64 == 0), so the E2M1 bytes are zeroed with uint4 stores.
template <uint32_t kTerms>
__device__ __forceinline__ void st_roce_mx_zero_row(const RoceResNormMxf4Params& mx, uint32_t row, uint32_t dm) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t nq16 = (kTerms * dm) >> 5;  // (T * d / 2) / 16
    const uint32_t nkt  = dm >> 6;
    const uint32_t slot = st_roce_mx_slot(row);
    uint4* const   q4   = reinterpret_cast<uint4*>(mx.q + static_cast<uint64_t>(row) * mx.q_row);
#pragma unroll 1
    for (uint32_t i = tid; i < nq16; i += kRoceResNormThreads) q4[i] = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll 1
    for (uint32_t j = tid; j < nkt; j += kRoceResNormThreads) {
#pragma unroll
        for (uint32_t t = 0u; t < kTerms; ++t) mx.s[static_cast<uint64_t>(j) * mx.s_kt + t * mx.s_term + slot] = 0u;
    }
    if (tid == 0u) mx.row_scale[row] = 0.0f;
}

// Wave G3a: the multi-CTA MXF4 combines zero-fill the padded rows [rows, rows_zero) with kRocePadRowsPerCta rows per
// extra CTA (grid = rows + st_roce_pad_ctas) instead of one CTA per padded row. Wave G10b: 32 rows per CTA (R = 32 /
// rows_zero = 128: 3 instead of 12 extra CTAs; the padded CTAs never touch the wire and only probe fault_flag, so
// fewer, longer CTAs cost no latency next to the live rows), and rows_zero (RoceResNormMxf4Params, resolved on the
// host: 0 -> rows_padded) bounds the zero-fill.
constexpr uint32_t kRocePadRowsPerCta = 32u;
constexpr uint32_t st_roce_pad_ctas(uint32_t rows, uint32_t rows_zero) {  // host only (rows <= rows_zero)
    return (rows_zero - rows + kRocePadRowsPerCta - 1u) / kRocePadRowsPerCta;
}
static_assert(st_roce_pad_ctas(32u, 128u) == 3u && st_roce_pad_ctas(31u, 128u) == 4u &&
                  st_roce_pad_ctas(1u, 128u) == 4u && st_roce_pad_ctas(32u, 64u) == 1u &&
                  st_roce_pad_ctas(32u, 65u) == 2u && st_roce_pad_ctas(64u, 64u) == 0u &&
                  st_roce_pad_ctas(63u, 64u) == 1u && st_roce_pad_ctas(0u, 32u) == 1u &&
                  st_roce_pad_ctas(0u, 33u) == 2u,
              "padded-row CTAs = ceil((rows_zero - rows) / 32)");

// Padded-row CTA `pad_cta` (0-based among the extra CTAs): rows [rows + 32 pad_cta, min(+ 32, rows_zero)).
template <uint32_t kTerms>
__device__ __forceinline__ void st_roce_mx_zero_pad_rows(const RoceResNormMxf4Params& mx, uint32_t rows,
                                                         uint32_t pad_cta, uint32_t dm) {
    const uint32_t first = rows + pad_cta * kRocePadRowsPerCta;
    const uint32_t end   = (mx.rows_zero - first < kRocePadRowsPerCta) ? mx.rows_zero : first + kRocePadRowsPerCta;
#pragma unroll 1
    for (uint32_t r = first; r < end; ++r) st_roce_mx_zero_row<kTerms>(mx, r, dm);
}

// Steps 2-4 (+ MXF4) of a row whose y_red is staged in s_row (shared by the BF16 and the FP8 wire rows; the caller
// publishes s_row with bar.sync first). kTerms as in st_roce_res_norm_row below.
template <uint32_t kTerms>
__device__ __forceinline__ void st_roce_res_norm_tail(const RoceResNormParams& rn, uint16_t* h_row, uint16_t* x_row,
                                                      uint16_t* s_row, float* s_red, const RoceResNormMxf4Params* mx,
                                                      uint32_t row, uint32_t* s_redm) {
    const uint32_t dm  = rn.d_model;
    const uint32_t tid = threadIdx.x;
    // Post norm + residual add: n = rA(norm(y_red)); h = rA(h + n). Each thread owns i = t + 256 k from here on, in
    // batches of kRoceRowBatch k (s_row + h + post_w loads of a batch in flight together). The next-norm sum of squares
    // is fused here: acc2 = __fmaf_rn(h, h, acc2) over the same i in the same ascending order == st_roce_row_sumsq over
    // the written-back s_row (bit-identical; saves one SMEM pass and its barrier). The write-back s_row[i] = h stays
    // (step 4 re-reads its OWN elements from it, so no bar.sync is needed between the two phases).
    const float inv  = st_roce_rms_inv(st_roce_row_sumsq(s_row, dm, s_red), dm, rn.post_eps);
    float       acc2 = 0.0f;
#pragma unroll 1
    for (uint32_t base = tid; base < dm; base += kRoceRowStride) {
        uint16_t xb[kRoceRowBatch];
        uint16_t hb[kRoceRowBatch];
        uint16_t wb[kRoceRowBatch];
#pragma unroll
        for (uint32_t j = 0u; j < kRoceRowBatch; ++j) {
            const uint32_t i = base + j * kRoceResNormThreads;
            xb[j]            = 0u;
            hb[j]            = 0u;
            wb[j]            = 0u;
            if (i < dm) {
                xb[j] = s_row[i];
                hb[j] = h_row[i];
                wb[j] = __ldg(rn.post_w + i);
            }
        }
#pragma unroll
        for (uint32_t j = 0u; j < kRoceRowBatch; ++j) {
            const uint32_t i = base + j * kRoceResNormThreads;
            if (i < dm) {
                const float    n = st_roce_bf2f(
                    st_roce_f2bf_q(st_roce_norm_apply(st_roce_bf2f(xb[j]), inv, wb[j], rn.post_centered)));
                const uint16_t h  = st_roce_f2bf_q(__fadd_rn(st_roce_bf2f(hb[j]), n));
                const float    hf = st_roce_bf2f(h);
                h_row[i]          = h;
                s_row[i]          = h;
                acc2              = __fmaf_rn(hf, hf, acc2);
            }
        }
    }
    if (rn.next_w == nullptr) return;  // block-uniform
    // Wave G11: preload batch 0 of broadcast next_w via __ldg BEFORE block_sum256's two CTA barriers so its load
    // latency overlaps the reduction. Step 4 is peeled into batch 0 (consuming nw0, which then dies) and batch 1
    // (dm > kRoceRowStride = 4096, reusing the same registers for __ldg(rn.next_w + i)), keeping STACK:0 LOCAL:0.
    static_assert(kRoceResNormMaxDim == 2u * kRoceRowStride, "step 4 covers <= 2 strided batches");
    uint16_t nw0[kRoceRowBatch];
#pragma unroll
    for (uint32_t j = 0u; j < kRoceRowBatch; ++j) {
        const uint32_t i = tid + j * kRoceResNormThreads;
        nw0[j]           = i < dm ? __ldg(rn.next_w + i) : 0u;
    }
    // block_sum256's leading bar.sync orders every thread's s_red reads of inv's sum before the new partials.
    const float inv2 = st_roce_rms_inv(st_roce_block_sum256(acc2, s_red), dm, rn.next_eps);
    // Wave G10b (kTerms != 0): running max of the |xo| BF16 bits of THIS thread's step-4 elements (the MXF4 row max,
    // st_roce_mx_absmax_pair's 0x7F80 saturation; a lone BF16 in the low half, high half 0 -> bit-identical).
    uint32_t am = 0u;
    // Batch 0: base == tid (elements [0, min(dm, 4096))), consumes preloaded nw0.
    {
        uint16_t hb[kRoceRowBatch];
#pragma unroll
        for (uint32_t j = 0u; j < kRoceRowBatch; ++j) {
            const uint32_t i = tid + j * kRoceResNormThreads;
            hb[j]            = i < dm ? s_row[i] : 0u;  // own element, written above by this thread
        }
#pragma unroll
        for (uint32_t j = 0u; j < kRoceRowBatch; ++j) {
            const uint32_t i = tid + j * kRoceResNormThreads;
            if (i < dm) {
                const uint16_t xo =
                    st_roce_f2bf_q(st_roce_norm_apply(st_roce_bf2f(hb[j]), inv2, nw0[j], rn.next_centered));
                if constexpr (kTerms == 0u) {
                    x_row[i] = xo;
                } else {
                    if (x_row != nullptr) x_row[i] = xo;  // block-uniform (x_out optional / x_discard)
                    s_row[i] = xo;
                    am       = st_roce_mx_absmax_pair(am, static_cast<uint32_t>(xo));
                }
            }
        }
    }
    // Batch 1 (block-uniform: dm > 4096): nw0 is dead, so wb reuses its registers.
    if (dm > kRoceRowStride) {
        uint16_t hb[kRoceRowBatch];
        uint16_t wb[kRoceRowBatch];
#pragma unroll
        for (uint32_t j = 0u; j < kRoceRowBatch; ++j) {
            const uint32_t i = tid + kRoceRowStride + j * kRoceResNormThreads;
            hb[j]            = 0u;
            wb[j]            = 0u;
            if (i < dm) {
                hb[j] = s_row[i];
                wb[j] = __ldg(rn.next_w + i);
            }
        }
#pragma unroll
        for (uint32_t j = 0u; j < kRoceRowBatch; ++j) {
            const uint32_t i = tid + kRoceRowStride + j * kRoceResNormThreads;
            if (i < dm) {
                const uint16_t xo =
                    st_roce_f2bf_q(st_roce_norm_apply(st_roce_bf2f(hb[j]), inv2, wb[j], rn.next_centered));
                if constexpr (kTerms == 0u) {
                    x_row[i] = xo;
                } else {
                    if (x_row != nullptr) x_row[i] = xo;  // block-uniform (x_out optional / x_discard)
                    s_row[i] = xo;
                    am       = st_roce_mx_absmax_pair(am, static_cast<uint32_t>(xo));
                }
            }
        }
    }
    if constexpr (kTerms != 0u) {
        // Row |x| max = max over the 8 warp partials (every thread reaches here: the loop above is the only
        // thread-dependent part, so the full-mask butterfly is convergent). s_redm's previous readers (the last
        // row's quantizer) are separated from these writes by the caller's inter-row bar.sync and this row's
        // block_sum256 barriers.
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const uint32_t o = __shfl_xor_sync(0xFFFFFFFFu, am, off);
            am               = am > o ? am : o;
        }
        if ((tid & 31u) == 0u) s_redm[tid >> 5] = am;
        __syncthreads();  // publishes BOTH the strided x writes (s_row, read as block-owned uint4) and s_redm[0..7]
        st_roce_mx_quant_row<kTerms>(*mx, row, s_row, dm, s_redm);
    } else {
        (void)am;
    }
}

// One row: rank-0-first BF16 sum of (local, peer) -> s_row (and y unless y_discard), post norm + res_add into h (and
// s_row), optional next norm -> x_out. Must be called by all 256 threads (contains bar.sync); every branch is
// block-uniform. y_row may alias local_row (in place): the sum step reads and writes each element in one thread.
// Thread ownership differs between the uint4 sum step and the strided norm loops, hence the bar.sync after step 1;
// the caller separates consecutive rows with __syncthreads().
// kTerms == 0: the legacy res_norm row (mx / row / s_redm unused). kTerms == 1 / 2 (Wave G2a, next_w host-guaranteed):
// the next-norm BF16 x is also written back into s_row (same-thread read-then-write), x_out only when x_row != nullptr,
// then MXF4 row `row` of x is quantized from s_row (st_roce_mx_quant_row). Steps 2-4 live in st_roce_res_norm_tail
// (above), shared with the FP8 wire row (st_roce_fp8_res_norm_row).
template <uint32_t kTerms = 0u, bool kPreloaded = false>
__device__ __forceinline__ void st_roce_res_norm_row_body(const RoceResNormParams& rn, uint16_t* y_row,
                                                          const uint16_t* local_row, const uint16_t* peer_row,
                                                          uint16_t* h_row, uint16_t* x_row, bool rank0, uint16_t* s_row,
                                                          float* s_red, const RoceResNormMxf4Params* mx, uint32_t row,
                                                          uint32_t* s_redm, const uint4 (&pre_lv)[kRoceRowVecs],
                                                          bool preloaded) {
    if constexpr (!kPreloaded) {
        (void)pre_lv;
        (void)preloaded;
    }
    const uint32_t dm      = rn.d_model;
    const uint32_t tid     = threadIdx.x;
    const bool     write_y = rn.y_discard == 0u;
    uint32_t       done    = 0u;
    if ((dm & 7u) == 0u && st_roce_aligned16(y_row, local_row, peer_row)) {
        // nv <= 1024 => v = t + 256 u, u < kRoceRowVecs (4): every local + peer (ld.cv) vector of this thread is in
        // flight before the first sum (one latency instead of up to 4 serial round trips). Wave G11: multi-CTA combines
        // preload local vectors into pre_lv BEFORE tid 0's .sys barrier, so after __syncthreads() only ld.cv(p4 + v)
        // needs to issue. All loads precede all stores and each vector is owned by one thread, so y_row == local_row
        // (in place) stays safe.
        const uint32_t nv = dm >> 3;
        const uint4*   l4 = reinterpret_cast<const uint4*>(local_row);
        const uint4*   p4 = reinterpret_cast<const uint4*>(peer_row);
        uint4*         y4 = reinterpret_cast<uint4*>(y_row);
        uint4*         s4 = reinterpret_cast<uint4*>(s_row);
        uint4          lv[kRoceRowVecs];
        uint4          pv[kRoceRowVecs];
#pragma unroll
        for (uint32_t u = 0u; u < kRoceRowVecs; ++u) {
            const uint32_t v = tid + u * kRoceResNormThreads;
            if constexpr (kPreloaded) {
                lv[u] = pre_lv[u];
            } else {
                lv[u] = make_uint4(0u, 0u, 0u, 0u);
            }
            pv[u] = make_uint4(0u, 0u, 0u, 0u);
            if (v < nv) {
                if constexpr (kPreloaded) {
                    if (!preloaded) lv[u] = l4[v];
                } else {
                    lv[u] = l4[v];
                }
                pv[u] = st_roce_ld_cv(p4 + v);
            }
        }
#pragma unroll
        for (uint32_t u = 0u; u < kRoceRowVecs; ++u) {
            const uint32_t v = tid + u * kRoceResNormThreads;
            if (v < nv) {
                const uint4 ys = st_roce_sum_vec<kRoceOpSumBF16>(lv[u], pv[u], rank0);
                if (write_y) y4[v] = ys;
                s4[v] = ys;
            }
        }
        done = nv << 3;
    }
#pragma unroll 1
    for (uint32_t i = done + tid; i < dm; i += kRoceResNormThreads) {
        const uint16_t ys =
            st_roce_sum_elem<kRoceOpSumBF16, uint16_t>(local_row[i], st_roce_ld_cv(peer_row + i), rank0);
        if (write_y) y_row[i] = ys;
        s_row[i] = ys;
    }
    __syncthreads();
    st_roce_res_norm_tail<kTerms>(rn, h_row, x_row, s_row, s_red, mx, row, s_redm);
}

template <uint32_t kTerms = 0u>
__device__ __forceinline__ void st_roce_res_norm_row(const RoceResNormParams& rn, uint16_t* y_row,
                                                     const uint16_t* local_row, const uint16_t* peer_row,
                                                     uint16_t* h_row, uint16_t* x_row, bool rank0, uint16_t* s_row,
                                                     float* s_red, const RoceResNormMxf4Params* mx = nullptr,
                                                     uint32_t row = 0u, uint32_t* s_redm = nullptr) {
    const uint4 dummy[kRoceRowVecs] = {};
    st_roce_res_norm_row_body<kTerms, false>(rn, y_row, local_row, peer_row, h_row, x_row, rank0, s_row, s_red, mx, row,
                                             s_redm, dummy, false);
}

// ---- Wave G2b: FP8 E4M3 group-128 wire (kRoceOpResNormFP8, see include/stator/collective.hpp fp8_ar) ---------------
// Wave G4b layout: a row is split into 16-element CHUNKS v = 0 .. d / 16 - 1 (elements 16 v .. 16 v + 15 = one uint4
// of wire codes = two uint4 of BF16); thread t owns chunks v = t + 256 u (u < kRoceFp8Chunks), so the 8 lanes
// 8 j .. 8 j + 7 of a warp hold one 128-group (g = v >> 3) and every wire / BF16 access is a 16 B vector (the G2b
// one-warp-per-group map stored d / 128 scattered 4 B scale words per row into mapped memory, which the per-CTA
// fence.sc.sys must drain, and issued one broadcast ld.cv scale load per group per wire row). Every
// value-defining step is integer bit logic or explicit non-ftz PTX (div.rn / mul.rn), the encode cvt is the hardware
// cvt.rn.satfinite.e4m3x2.f32 (sm_89+), the decode is exact integer / power-of-two math, so the bits never depend on
// the TU flags and a host replica is bit exact. Registers only (no local arrays). The element -> thread map never
// changes a value (amax is an order-free integer max, every code / sum is per element).
static_assert(kRoceFp8Group == 128u && kRoceResNormThreads == 256u, "8 lanes x 16 elements per 128-group");
constexpr uint32_t kRoceFp8Special = 0x7Fu;  // reserved E4M3 code (e4m3fn NaN pattern): +-Inf / NaN element
constexpr uint32_t kRoceFp8Chunk   = 16u;    // elements (= wire bytes) per lane chunk
constexpr uint32_t kRoceFp8Chunks  = kRoceResNormMaxDim / (kRoceFp8Chunk * kRoceResNormThreads);
static_assert(kRoceFp8Chunks == 2u, "<= 2 chunks of 16 per thread and row");
// Wire row tail [d, wire_row(d)) = d / 128 f32 scale words + zero pad, <= 256 B (d <= 8192, d % 128 == 0).
constexpr uint32_t kRoceFp8TailWords = 64u;
static_assert(kRoceResNormMaxDim % kRoceFp8Group == 0u &&
                  (((kRoceResNormMaxDim >> 5) + 15u) & ~15u) <= 4u * kRoceFp8TailWords &&
                  kRoceFp8TailWords <= kRoceResNormThreads,
              "wire tail (scales + pad, monotonic in d) fits s_tail; one thread per tail word");

__device__ __forceinline__ uint32_t st_roce_fp8_wire_row(uint32_t dm) { return (dm + (dm >> 5) + 15u) & ~15u; }

// 8 consecutive BF16 as one uint4 (16 B aligned: block-uniform, rows are 256 B multiples apart, so only the base of
// the buffer decides) or 8 scalar loads / stores.
__device__ __forceinline__ uint4 st_roce_ld_bf16x8(const uint16_t* p, bool a16) {
    if (a16) return *reinterpret_cast<const uint4*>(p);
    return make_uint4(uint32_t(p[0]) | (uint32_t(p[1]) << 16), uint32_t(p[2]) | (uint32_t(p[3]) << 16),
                      uint32_t(p[4]) | (uint32_t(p[5]) << 16), uint32_t(p[6]) | (uint32_t(p[7]) << 16));
}

__device__ __forceinline__ void st_roce_st_bf16x8(uint16_t* p, uint4 v, bool a16) {
    if (a16) {
        *reinterpret_cast<uint4*>(p) = v;
        return;
    }
    p[0] = static_cast<uint16_t>(v.x & 0xFFFFu);
    p[1] = static_cast<uint16_t>(v.x >> 16);
    p[2] = static_cast<uint16_t>(v.y & 0xFFFFu);
    p[3] = static_cast<uint16_t>(v.y >> 16);
    p[4] = static_cast<uint16_t>(v.z & 0xFFFFu);
    p[5] = static_cast<uint16_t>(v.z >> 16);
    p[6] = static_cast<uint16_t>(v.w & 0xFFFFu);
    p[7] = static_cast<uint16_t>(v.w >> 16);
}

// Word i (constant after unrolling) of a uint4.
__device__ __forceinline__ uint32_t st_roce_u4_word(const uint4& v, uint32_t i) {
    return i == 0u ? v.x : (i == 1u ? v.y : (i == 2u ? v.z : v.w));
}

// 4 FP32 -> 4 packed E4M3 bytes (byte j = v_j), cvt.rn.satfinite: RNE, |v| > 448 -> +-448, -0 -> 0x80. PTX packs the
// FIRST source into the UPPER byte of the .b16 result, so each pair is passed (odd, even); mov.b32 {lo, hi} puts the
// first .b16 into bits [15:0]. sm_89+ PTX only.
__device__ __forceinline__ uint32_t st_roce_fp8_cvt_e4m3x4(float v0, float v1, float v2, float v3) {
    uint32_t packed = 0u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    asm("{\n"
        "  .reg .b16 p01, p23;\n"
        "  cvt.rn.satfinite.e4m3x2.f32 p01, %2, %1;\n"
        "  cvt.rn.satfinite.e4m3x2.f32 p23, %4, %3;\n"
        "  mov.b32 %0, {p01, p23};\n"
        "}\n"
        : "=r"(packed)
        : "f"(v0), "f"(v1), "f"(v2), "f"(v3));
#else
    (void)v0, (void)v1, (void)v2, (void)v3;
#  if defined(__CUDA_ARCH__)
    __trap();  // unreachable: all_reduce_bf16_res_norm rejects fp8_ar on CC < 8.9 devices (Unsupported)
#  endif
#endif
    return packed;
}

// Encode input of BF16 element b (bits) of a group with finite |max| bits am, scale s and inv = div.rn(1, s): 0 for a
// non-finite element (its byte is replaced by the reserved code), x itself when am == 0 (+-0 keeps its sign, no 0 / 0),
// else mul.rn(x, inv) (Wave G4b: one div.rn per GROUP instead of one per element) — or div.rn(x, s) when inv is not
// finite (rcp == false: s < 2^-128, i.e. amax < ~448 * 2^-128, where 1 / s overflows and 0 * inf would be NaN).
// |x| <= amax => |mul.rn(x, inv)| <= 448 (1 + 2^-22) and satfinite clamps the excess to 448; a quotient that differs
// from div.rn(x, s) by one f32 ulp moves the RNE e4m3 code by at most one step. The host replicas mirror this rule.
__device__ __forceinline__ float st_roce_fp8_pre(uint32_t b, uint32_t am, float s, float inv, bool rcp) {
    if ((b & 0x7FFFu) >= 0x7F80u) return 0.0f;
    const float x = st_roce_bf2f(static_cast<uint16_t>(b));
    if (am == 0u) return x;
    return rcp ? st_roce_mx_mul_rn(x, inv) : st_roce_mx_div_rn(x, s);
}

// Byte j of w := 0x7F | sign(b) when BF16 b is +-Inf / NaN.
__device__ __forceinline__ uint32_t st_roce_fp8_special(uint32_t w, uint32_t b, uint32_t j) {
    if ((b & 0x7FFFu) < 0x7F80u) return w;
    const uint32_t code = kRoceFp8Special | ((b >> 8) & 0x80u);
    return (w & ~(0xFFu << (8u * j))) | (code << (8u * j));
}

// BF16 element k (constant after unrolling) of a 16-element chunk held as 8 words (element 2 i | 2 i + 1 << 16).
__device__ __forceinline__ uint32_t st_roce_fp8_elem(const uint32_t (&w)[8], uint32_t k) {
    return (w[k >> 1] >> (16u * (k & 1u))) & 0xFFFFu;
}

// One 16-element chunk v (elements 16 v .. + 15 of the row, group g = v >> 3) -> its uint4 of codes at wire[16 v] (and
// at mirror[16 v] when mirror != nullptr: Wave G7a device-memory copy, block-uniform) and, from the group's first lane,
// the scale word into s_tail[g]. ALL 32 lanes call it together (8-lane segment shuffles + ballot; callers only skip it
// warp-uniformly); `live` (8-lane-segment uniform: d % 128 == 0) only gates the stores, a dead segment reduces zeros.
// amax = max |x| bits over the FINITE elements of the group (order-free integer max, xor 4 / 2 / 1 stays inside the
// segment); s = amax == 0 ? +0 : div.rn(amax, 448) (>= 2^-142 > 0 for any nonzero BF16), inv = div.rn(1, s) once per
// group; scale word = bits(s) | (group has a NaN) << 31 (segment-masked ballot).
__device__ __forceinline__ void st_roce_fp8_quant_chunk(const uint32_t (&w)[8], bool live, uint8_t* wire,
                                                        uint8_t* mirror, uint32_t v, uint32_t* s_tail) {
    const uint32_t lane = threadIdx.x & 31u;
    uint32_t       am   = 0u;
    bool           nan  = false;
#pragma unroll
    for (uint32_t k = 0u; k < kRoceFp8Chunk; ++k) {
        const uint32_t a = st_roce_fp8_elem(w, k) & 0x7FFFu;
        am               = (a < 0x7F80u && a > am) ? a : am;
        nan              = nan || a > 0x7F80u;
    }
#pragma unroll
    for (uint32_t off = 4u; off > 0u; off >>= 1) {
        const uint32_t o = __shfl_xor_sync(0xFFFFFFFFu, am, off);
        am               = am > o ? am : o;
    }
    const uint32_t seg_nan = ((__ballot_sync(0xFFFFFFFFu, nan) >> (lane & 24u)) & 0xFFu) != 0u ? 1u : 0u;
    const float    s       = am == 0u ? 0.0f : st_roce_mx_div_rn(st_roce_bf2f(static_cast<uint16_t>(am)), 448.0f);
    const float    inv     = am == 0u ? 0.0f : st_roce_mx_div_rn(1.0f, s);
    const bool     rcp     = (__float_as_uint(inv) & 0x7FFFFFFFu) < 0x7F800000u;  // 1 / s finite
    uint32_t       c[4];
#pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        const uint32_t b0 = st_roce_fp8_elem(w, 4u * j), b1 = st_roce_fp8_elem(w, 4u * j + 1u);
        const uint32_t b2 = st_roce_fp8_elem(w, 4u * j + 2u), b3 = st_roce_fp8_elem(w, 4u * j + 3u);
        uint32_t       q  = st_roce_fp8_cvt_e4m3x4(
            st_roce_fp8_pre(b0, am, s, inv, rcp), st_roce_fp8_pre(b1, am, s, inv, rcp),
            st_roce_fp8_pre(b2, am, s, inv, rcp), st_roce_fp8_pre(b3, am, s, inv, rcp));
        q    = st_roce_fp8_special(q, b0, 0u);
        q    = st_roce_fp8_special(q, b1, 1u);
        q    = st_roce_fp8_special(q, b2, 2u);
        c[j] = st_roce_fp8_special(q, b3, 3u);
    }
    if (live) {
        const uint4 q4 = make_uint4(c[0], c[1], c[2], c[3]);
        st_roce_st_cg(reinterpret_cast<uint4*>(wire) + v, q4);
        if (mirror != nullptr) st_roce_st_cg(reinterpret_cast<uint4*>(mirror) + v, q4);
        if ((lane & 7u) == 0u) s_tail[v >> 3] = __float_as_uint(s) | (seg_nan << 31);
    }
}

// The BF16 inputs of the thread's owned chunks v = tid + 256 u (u < kRoceFp8Chunks, live iff v < nv) of one row are
// loaded first (one DRAM latency per row; the multi-CTA stage issues row b's before its tid-0 .sys probes, Wave G3a
// style, and row r + grid's before quantizing row r), then quantized (st_roce_fp8_emit_chunks). Absent chunks (nv = 0:
// no next row) load zeros and store nothing. `src` is the row base.
__device__ __forceinline__ void st_roce_fp8_load_chunks(const uint16_t* src, uint32_t nv,
                                                        uint32_t (&x)[kRoceFp8Chunks][8]) {
    const bool a16 = (reinterpret_cast<uintptr_t>(src) & 15u) == 0u;
#pragma unroll
    for (uint32_t u = 0u; u < kRoceFp8Chunks; ++u) {
        const uint32_t v  = threadIdx.x + u * kRoceResNormThreads;
        uint4          lo = make_uint4(0u, 0u, 0u, 0u);
        uint4          hi = make_uint4(0u, 0u, 0u, 0u);
        if (v < nv) {
            lo = st_roce_ld_bf16x8(src + v * kRoceFp8Chunk, a16);
            hi = st_roce_ld_bf16x8(src + v * kRoceFp8Chunk + 8u, a16);
        }
        x[u][0] = lo.x;
        x[u][1] = lo.y;
        x[u][2] = lo.z;
        x[u][3] = lo.w;
        x[u][4] = hi.x;
        x[u][5] = hi.y;
        x[u][6] = hi.z;
        x[u][7] = hi.w;
    }
}

// One whole BF16 row (preloaded by st_roce_fp8_load_chunks) -> its FP8 wire row: the codes of chunks [0, d / 16) and
// the tail words [0, tail_words) (scale words + zero pad words >= d / 128), to `wire` and — when mirror != nullptr
// (block-uniform, Wave G7a) — to the same offsets of the device-memory mirror. All 256 threads (bar.sync inside; s_tail
// is a __shared__ __align__(16) uint32_t[kRoceFp8TailWords], tail_words <= 64): codes as uint4 st.cg, the tail gathered
// in s_tail and written as tail_words / 4 coalesced uint4 st.cg (instead of scattered 4 B stores to mapped memory). A
// chunk iteration is skipped when the WHOLE warp is past d / 16 (warp-uniform, so the segment shuffles stay convergent:
// warps 5..7 skip the second chunk at d = 6656). The caller separates consecutive rows (s_tail reuse: the tail-store
// threads still read s_tail after the internal bar.sync) with bar.sync.
__device__ __forceinline__ void st_roce_fp8_emit_chunks(const uint32_t (&x)[kRoceFp8Chunks][8], uint8_t* wire,
                                                        uint8_t* mirror, uint32_t dm, uint32_t* s_tail) {
    const uint32_t tid   = threadIdx.x;
    const uint32_t ng    = dm / kRoceFp8Group;
    const uint32_t nv    = dm / kRoceFp8Chunk;
    const uint32_t tailw = (st_roce_fp8_wire_row(dm) - dm) >> 2;  // multiple of 4, <= kRoceFp8TailWords
#pragma unroll
    for (uint32_t u = 0u; u < kRoceFp8Chunks; ++u) {
        const uint32_t v = tid + u * kRoceResNormThreads;
        if ((tid & ~31u) + u * kRoceResNormThreads < nv) {  // warp-uniform: some lane of this warp is live
            st_roce_fp8_quant_chunk(x[u], v < nv, wire, mirror, v, s_tail);
        }
    }
    if (tid >= ng && tid < tailw) s_tail[tid] = 0u;  // pad words (disjoint from the scale words [0, ng))
    __syncthreads();
    if (tid < (tailw >> 2)) {
        const uint4 t4 = reinterpret_cast<const uint4*>(s_tail)[tid];
        st_roce_st_cg(reinterpret_cast<uint4*>(wire + dm) + tid, t4);
        if (mirror != nullptr) st_roce_st_cg(reinterpret_cast<uint4*>(mirror + dm) + tid, t4);
    }
}

// Whole row (single-CTA kernel, no mirror).
__device__ __forceinline__ void st_roce_fp8_stage_row(const uint16_t* src, uint8_t* wire, uint32_t dm,
                                                      uint32_t* s_tail) {
    uint32_t x[kRoceFp8Chunks][8];
    st_roce_fp8_load_chunks(src, dm / kRoceFp8Chunk, x);
    st_roce_fp8_emit_chunks(x, wire, nullptr, dm, s_tail);
}

// Wave G5c: 4 packed E4M3 codes (byte j = element j) -> their exact FP32 values through the hardware decode:
// cvt.rn.f16x2.e4m3x2 converts the low / high byte of a .b16 into the low / high f16 half (every finite e4m3fn value,
// subnormals m 2^-9 and -0 included, is exactly representable in f16), cvt.f32.f16 widens exactly. So the bits equal
// the former integer decode ((1 + m / 8) 2^(e - 7) | m 2^-9, signed). Reserved codes 0x7F / 0xFF decode to NaN here and
// are replaced by st_roce_fp8_dec4. sm_89+ PTX (guarded; traps below — CC < 8.9 is rejected by the host first).
__device__ __forceinline__ void st_roce_fp8_cvt_f32x4(uint32_t w, float& f0, float& f1, float& f2, float& f3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    asm("{\n"
        "  .reg .b16 c01, c23, h0, h1, h2, h3;\n"
        "  .reg .b32 p01, p23;\n"
        "  mov.b32 {c01, c23}, %4;\n"
        "  cvt.rn.f16x2.e4m3x2 p01, c01;\n"
        "  cvt.rn.f16x2.e4m3x2 p23, c23;\n"
        "  mov.b32 {h0, h1}, p01;\n"
        "  mov.b32 {h2, h3}, p23;\n"
        "  cvt.f32.f16 %0, h0;\n"
        "  cvt.f32.f16 %1, h1;\n"
        "  cvt.f32.f16 %2, h2;\n"
        "  cvt.f32.f16 %3, h3;\n"
        "}\n"
        : "=f"(f0), "=f"(f1), "=f"(f2), "=f"(f3)
        : "r"(w));
#else
    (void)w;
    f0 = f1 = f2 = f3 = 0.0f;
#  if defined(__CUDA_ARCH__)
    __trap();  // unreachable: all_reduce_bf16_res_norm rejects fp8_ar on CC < 8.9 devices (Unsupported)
#  endif
#endif
}

// Byte-wise reserved-code mask of a word of codes: bit 8 j + 7 set iff (byte j & 0x7F) == 0x7F (no inter-byte carry:
// (b & 0x7F) + 1 <= 0x80).
__device__ __forceinline__ uint32_t st_roce_fp8_special_mask(uint32_t w) {
    return ((w & 0x7F7F7F7Fu) + 0x01010101u) & 0x80808080u;
}

// Decode the 4 codes of word w with group scale word sw: mul.rn(e4m3, |s|); a reserved code -> qNaN (the group had a
// NaN: scale bit 31) or +-Inf (sign of the code). Bitwise == the Wave G2b per-byte decode (same values, same mul.rn).
__device__ __forceinline__ void st_roce_fp8_dec4(uint32_t w, uint32_t sw, float (&v)[4]) {
    st_roce_fp8_cvt_f32x4(w, v[0], v[1], v[2], v[3]);
    const float sa = __uint_as_float(sw & 0x7FFFFFFFu);
#pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) v[j] = st_roce_mx_mul_rn(v[j], sa);
    const uint32_t sp = st_roce_fp8_special_mask(w);
    if (sp != 0u) {  // rare (non-finite inputs): the common word takes one compare
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            if ((sp >> (8u * j + 7u)) & 1u) {
                v[j] = __uint_as_float((sw >> 31) != 0u ? 0x7FC00000u
                                                        : (0x7F800000u | ((w << (24u - 8u * j)) & 0x80000000u)));
            }
        }
    }
}

// Two FP32 -> packed BF16 pair (lo in bits [15:0]), each RNE with canonical NaN: cvt.rn.bf16x2.f32 packs its FIRST
// source into the UPPER half, so (hi, lo) is passed. Same F2FP rounding as __float2bfloat16_rn (cvt.rn.bf16.f32).
__device__ __forceinline__ uint32_t st_roce_bf16x2_rn(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t r;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
#else
    return static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(lo))) |
           (static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(hi))) << 16);
#endif
}

// One 16-element chunk: rank 0 codes c0 (scale word s0), rank 1 codes c1 (s1) -> 8 words of packed BF16 y_red,
// word i = elements 2 i (low) and 2 i + 1: __float2bfloat16_rn(add.rn(dec(rank 0), dec(rank 1))) per element.
__device__ __forceinline__ void st_roce_fp8_sum_chunk(uint4 c0, uint32_t s0, uint4 c1, uint32_t s1, uint32_t (&o)[8]) {
#pragma unroll
    for (uint32_t q = 0u; q < 4u; ++q) {
        float a[4], b[4];
        st_roce_fp8_dec4(st_roce_u4_word(c0, q), s0, a);
        st_roce_fp8_dec4(st_roce_u4_word(c1, q), s1, b);
        o[2u * q]      = st_roce_bf16x2_rn(__fadd_rn(a[0], b[0]), __fadd_rn(a[1], b[1]));
        o[2u * q + 1u] = st_roce_bf16x2_rn(__fadd_rn(a[2], b[2]), __fadd_rn(a[3], b[3]));
    }
}

// FP8 row: y_red = sum of the decoded local (our own staged wire row) and peer wire rows -> s_row (+ y unless
// y_discard), then steps 2-4 (+ MXF4). All 256 threads (bar.sync inside). Wave G4b: thread t owns chunks
// v = t + 256 u (16 codes = one uint4 per wire row; the group's scale word g = v >> 3 is shared by 8 lanes); every load
// of both wire rows is issued before the first decode. The PEER row (written by the NIC) is read with ld.global.cv; the
// LOCAL row (written only by this GPU's st.cg stage and untouched until this rank's next FP8 stage — stage_send by
// invariant R3, the Wave G7a device mirror by stream order) with ld.global.cg. The bytes are identical either way, so
// rank 0 and rank 1 still decode the same two wire rows. The rank-0-first operand order is applied to the loaded values
// (the two rows use different load types).
template <uint32_t kTerms>
__device__ __forceinline__ void st_roce_fp8_res_norm_row(const RoceResNormParams& rn, uint16_t* y_row,
                                                         const uint8_t* local_w, const uint8_t* peer_w, uint16_t* h_row,
                                                         uint16_t* x_row, bool rank0, uint16_t* s_row, float* s_red,
                                                         const RoceResNormMxf4Params* mx, uint32_t row,
                                                         uint32_t* s_redm) {
    const uint32_t  dm      = rn.d_model;
    const uint32_t  nv      = dm / kRoceFp8Chunk;
    const bool      write_y = rn.y_discard == 0u;
    const bool      y16     = (reinterpret_cast<uintptr_t>(y_row) & 15u) == 0u;  // block-uniform (256 B row pitch)
    const uint4*    lc4     = reinterpret_cast<const uint4*>(local_w);
    const uint4*    pc4     = reinterpret_cast<const uint4*>(peer_w);
    const uint32_t* ls      = reinterpret_cast<const uint32_t*>(local_w + dm);
    const uint32_t* ps      = reinterpret_cast<const uint32_t*>(peer_w + dm);
    uint4           lc[kRoceFp8Chunks];
    uint4           pc[kRoceFp8Chunks];
    uint32_t        lsw[kRoceFp8Chunks];
    uint32_t        psw[kRoceFp8Chunks];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t leader = lane & ~7u;
#pragma unroll
    for (uint32_t u = 0u; u < kRoceFp8Chunks; ++u) {
        const uint32_t v  = threadIdx.x + u * kRoceResNormThreads;
        const bool     ok = v < nv;
        lc[u]             = ok ? st_roce_ld_cg(lc4 + v) : make_uint4(0u, 0u, 0u, 0u);
        pc[u]             = ok ? st_roce_ld_cv(pc4 + v) : make_uint4(0u, 0u, 0u, 0u);
        // One lane per 8-lane 128-group loads the scale word (8x fewer uncached .cv PCIe reads), then broadcasts.
        uint32_t l_one = (ok && (lane & 7u) == 0u) ? st_roce_ld_cg(ls + (v >> 3)) : 0u;
        uint32_t p_one = (ok && (lane & 7u) == 0u) ? st_roce_ld_cv(ps + (v >> 3)) : 0u;
        lsw[u]         = __shfl_sync(0xFFFFFFFFu, l_one, leader);
        psw[u]         = __shfl_sync(0xFFFFFFFFu, p_one, leader);
    }
#pragma unroll
    for (uint32_t u = 0u; u < kRoceFp8Chunks; ++u) {
        const uint32_t v = threadIdx.x + u * kRoceResNormThreads;
        if (v < nv) {
            const uint4    c0 = rank0 ? lc[u] : pc[u];  // operand order fixed to (rank 0, rank 1) on both ranks
            const uint4    c1 = rank0 ? pc[u] : lc[u];
            const uint32_t s0 = rank0 ? lsw[u] : psw[u];
            const uint32_t s1 = rank0 ? psw[u] : lsw[u];
            uint32_t       o[8];  // y word i = elements 2 i, 2 i + 1 of the chunk
            st_roce_fp8_sum_chunk(c0, s0, c1, s1, o);
            const uint4 ylo = make_uint4(o[0], o[1], o[2], o[3]);
            const uint4 yhi = make_uint4(o[4], o[5], o[6], o[7]);
            uint4*      s4  = reinterpret_cast<uint4*>(s_row + v * kRoceFp8Chunk);  // 32 B aligned (s_row align 16)
            s4[0]           = ylo;
            s4[1]           = yhi;
            if (write_y) {
                st_roce_st_bf16x8(y_row + v * kRoceFp8Chunk, ylo, y16);
                st_roce_st_bf16x8(y_row + v * kRoceFp8Chunk + 8u, yhi, y16);
            }
        }
    }
    __syncthreads();
    st_roce_res_norm_tail<kTerms>(rn, h_row, x_row, s_row, s_red, mx, row, s_redm);
}

// Writes the per-slot descriptor and rings req_seq (one thread).
__device__ __forceinline__ void st_roce_ring(DoorbellCtrl* ctrl, uint64_t seq, uint64_t nbytes, uint32_t op,
                                             uint32_t chunk_idx, uint32_t nchunks) {
    const uint32_t slot = static_cast<uint32_t>(seq & kRoceSlotMask);
    RoceCmd*       cmd  = &ctrl->cmd[slot];
    st_roce_st_relaxed_sys_u64(&cmd->seq, seq);
    st_roce_st_relaxed_sys_u64(&cmd->nbytes, nbytes);
    st_roce_st_relaxed_sys_u32(&cmd->op, op);
    st_roce_st_relaxed_sys_u32(&cmd->slot, slot);
    st_roce_st_relaxed_sys_u32(&cmd->chunk_idx, chunk_idx);
    st_roce_st_relaxed_sys_u32(&cmd->num_chunks, nchunks);
    __threadfence_system();
    st_roce_st_release_sys_u64(&ctrl->req_seq, seq);
}

// Thread 0 only. Returns 1 once ack_seq >= seq; 0 after recording a sticky fault (timeout / abort / shutdown).
// %globaltimer is NOT guaranteed monotonic (the driver periodically re-synchronizes it to host time). Elapsed time is
// accumulated from forward steps only, each capped, so neither a backward nor a forward re-sync can fake a timeout.
__device__ __forceinline__ uint32_t st_roce_wait_ack(DoorbellCtrl* ctrl, uint64_t seq, uint64_t timeout_ns) {
    uint64_t prev    = st_roce_globaltimer_ns();
    uint64_t elapsed = 0;
    uint32_t spins   = 0;
    for (;;) {
        if (st_roce_ld_acquire_sys_u64(&ctrl->ack_seq) >= seq) return 1u;
        ++spins;
        if ((spins & kRoceSpinCheck) == 0u) {
            const uint64_t now = st_roce_globaltimer_ns();
            if (now > prev) elapsed += (now - prev < kRoceTimerStepCapNs) ? (now - prev) : kRoceTimerStepCapNs;
            prev = now;
            uint32_t code = 0u;
            if ((st_roce_ld_relaxed_sys_u32(&ctrl->abort_flag) | st_roce_ld_relaxed_sys_u32(&ctrl->shutdown)) != 0u) {
                code = kRoceFaultAborted;
            } else if (elapsed > timeout_ns) {
                code = kRoceFaultTimeout;
            }
            if (code != 0u) {
                st_roce_st_relaxed_sys_u32(&ctrl->fault_code, code);
                st_roce_st_relaxed_sys_u64(&ctrl->fault_seq, seq);
                __threadfence_system();
                st_roce_st_release_sys_u32(&ctrl->fault_flag, 1u);
                return 0u;
            }
        }
        if (spins > kRoceSpinHot) __nanosleep(128u);
    }
}

// Thread 0 of EVERY CTA of a multi-CTA stage grid, after the CTA's staging stores + bar.sync (always called, even when
// the CTA skipped its work after a fault, so the ticket can never wedge). Ordering chain to the CPU proxy / NIC
// (system scope), .sys fences on tid 0 only (FENCE RULE):
//   CTA      : writer __stcg stores -> bar.sync -> thread 0 fence.sc.sys (one per CTA)
//   ticket   : atom.acq_rel.gpu (releases this CTA's history; the last CTA acquires every earlier CTA's)
//   last CTA : fence.sc.sys -> reset ticket -> cmd[slot] (relaxed.sys) -> fence.sc.sys -> st.release.sys req_seq
__device__ __forceinline__ void st_roce_stage_ticket_ring(const RoceKernelParams& p, uint64_t seq, uint64_t nbytes,
                                                          uint32_t chunk_idx, uint32_t nchunks, bool go) {
    __threadfence_system();
    const uint32_t prev = st_roce_atom_add_acq_rel_gpu_u32(p.ticket, 1u);
    if (prev == gridDim.x - 1u) {
        __threadfence_system();
        // Every other CTA already took its ticket and touches it no more; the next stream-ordered launch starts only
        // after this grid retires, so the reset cannot race.
        (void)atomicExch(p.ticket, 0u);
        if (go && st_roce_flags_bad(p.ctrl) == 0u) st_roce_ring(p.ctrl, seq, nbytes, p.op, chunk_idx, nchunks);
    }
}

// ---- v23 single-CTA body (+ the fused small-payload hc_write) --------------------------------------------------------
template <uint32_t kOp>
__device__ __forceinline__ void st_roce_collective_body(const RoceKernelParams& p) {
    using Elem = typename std::conditional<kOp == kRoceOpSumF32, uint32_t, uint16_t>::type;
    constexpr uint64_t kElem = sizeof(Elem);

    __shared__ uint32_t           s_go;
    __shared__ unsigned long long s_base;
    DoorbellCtrl*  ctrl = p.ctrl;
    const uint32_t tid  = threadIdx.x;
    if (tid == 0u) {
        s_go   = (st_roce_flags_bad(ctrl) == 0u) ? 1u : 0u;
        s_base = static_cast<unsigned long long>(st_roce_ld_relaxed_sys_u64(&ctrl->dev_seq));
    }
    __syncthreads();
    if (s_go == 0u) return;  // dead communicator: skip (host reports the fault)
    const uint64_t base        = static_cast<uint64_t>(s_base);
    const uint64_t chunk_elems = p.slot_bytes / kElem;  // kElem is a power-of-two constant: a shift, not a division
    const uint32_t nchunks     = p.nchunks;              // host-computed (no runtime 64-bit division on the device)
    const uint8_t* src         = static_cast<const uint8_t*>(p.src);
    uint8_t*       dst         = static_cast<uint8_t*>(p.dst);

    // Kept rolled: one chunk in flight at a time (an unrolled body only adds live state / register pressure).
#pragma unroll 1
    for (uint32_t c = 0; c < nchunks; ++c) {
        const uint64_t seq    = base + c + 1u;
        const uint64_t slot   = seq & kRoceSlotMask;
        const uint64_t e0     = static_cast<uint64_t>(c) * chunk_elems;
        const uint64_t left   = p.count - e0;
        const uint64_t n      = left < chunk_elems ? left : chunk_elems;
        const uint64_t nbytes = n * kElem;
        const uint8_t* local  = src + e0 * kElem;
        uint8_t*       ssend  = p.stage_send + slot * p.slot_bytes;
        const uint8_t* srecv  = p.stage_recv + slot * p.slot_bytes;

        // 1. stage the local slice for the proxy (no per-thread .sys fence: see FENCE RULE)
        st_roce_stage<Elem>(ssend, local, nbytes, tid, kRoceThreads);
        __syncthreads();

        // 2 + 3. ring the doorbell (tid 0: fence.sc.sys inside st_roce_ring, then st.release.sys) and wait for the
        //        peer's slice of the same seq
        if (tid == 0u) {
            st_roce_ring(ctrl, seq, nbytes, p.op, c, nchunks);
            const uint32_t ok = st_roce_wait_ack(ctrl, seq, p.timeout_ns);
            if (ok != 0u) st_roce_st_relaxed_sys_u64(&ctrl->dev_seq, seq);
            __threadfence_system();
            s_go = ok;
        }
        __syncthreads();
        if (s_go == 0u) return;  // timeout / abort: sticky fault recorded, dst left untouched (host health() reports)
        // tid 0's ld.acquire.sys of ack_seq + the bar.sync above order every thread's __ldcv stage_recv loads.

        // 4. combine (stage_recv[slot] stays untouched by the peer until this CTA rings seq + 2 — invariant R2)
        if constexpr (kOp == kRoceOpGatherBF16) {
            uint8_t* mine   = dst + (static_cast<uint64_t>(p.rank) * p.count + e0) * kElem;
            uint8_t* theirs = dst + (static_cast<uint64_t>(1 - p.rank) * p.count + e0) * kElem;
            st_roce_copy_out<Elem, false>(mine, local, nbytes, tid, kRoceThreads);
            st_roce_copy_out<Elem, true>(theirs, srecv, nbytes, tid, kRoceThreads);
        } else if constexpr (kOp == kRoceOpHcWriteBF16) {
            st_roce_hc_combine(reinterpret_cast<uint16_t*>(dst), reinterpret_cast<const uint16_t*>(local),
                               reinterpret_cast<const uint16_t*>(srecv), e0, n, tid, kRoceThreads, p.rank == 0,
                               p.hc);
        } else {
            st_roce_combine<kOp, Elem>(dst + e0 * kElem, local, srecv, nbytes, tid, kRoceThreads, p.rank == 0);
        }
        // Wait for all threads to finish reading stage_recv[slot] before any thread starts staging chunk c + 1.
        __syncthreads();
    }
}

// ---- v24 multi-CTA combine body ----------------------------------------------------------------------------------
template <uint32_t kOp>
__device__ __forceinline__ void st_roce_combine_multi_body(const RoceKernelParams& p, uint64_t e0, uint64_t n) {
    using Elem = typename std::conditional<kOp == kRoceOpSumF32, uint32_t, uint16_t>::type;
    constexpr uint64_t kElem = sizeof(Elem);

    __shared__ uint32_t           s_go;
    __shared__ unsigned long long s_seq;
    DoorbellCtrl*  ctrl = p.ctrl;
    const uint32_t tid  = threadIdx.x;
    if (tid == 0u) {
        const uint64_t seq = st_roce_ld_relaxed_sys_u64(&ctrl->dev_seq);
        // Acquire: the proxy's ack release orders the peer payload of `seq` before this CTA's stage_recv loads
        // (thread 0's acquire + bar.sync covers every thread of the CTA).
        const uint64_t ack = st_roce_ld_acquire_sys_u64(&ctrl->ack_seq);
        const uint32_t ok  = (st_roce_ld_relaxed_sys_u32(&ctrl->fault_flag) == 0u && seq != 0u && ack >= seq) ? 1u : 0u;
        s_go  = ok;
        s_seq = static_cast<unsigned long long>(seq);
    }
    __syncthreads();
    if (s_go == 0u) return;  // the wait for this chunk failed (sticky fault): output undefined, host reports
    // tid 0's ld.acquire.sys of ack_seq + the bar.sync above order every thread's __ldcv stage_recv loads.
    const uint64_t slot   = static_cast<uint64_t>(s_seq) & kRoceSlotMask;
    const uint8_t* srecv  = p.stage_recv + slot * p.slot_bytes;
    const uint8_t* local  = static_cast<const uint8_t*>(p.src) + e0 * kElem;
    uint8_t*       dst    = static_cast<uint8_t*>(p.dst);
    const uint64_t gtid   = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    if constexpr (kOp == kRoceOpGatherBF16) {
        const uint64_t nbytes = n * kElem;
        uint8_t*       mine   = dst + (static_cast<uint64_t>(p.rank) * p.count + e0) * kElem;
        uint8_t*       theirs = dst + (static_cast<uint64_t>(1 - p.rank) * p.count + e0) * kElem;
        st_roce_copy_out<Elem, false>(mine, local, nbytes, gtid, stride);
        st_roce_copy_out<Elem, true>(theirs, srecv, nbytes, gtid, stride);
    } else if constexpr (kOp == kRoceOpHcWriteBF16) {
        st_roce_hc_combine(reinterpret_cast<uint16_t*>(dst), reinterpret_cast<const uint16_t*>(local),
                           reinterpret_cast<const uint16_t*>(srecv), e0, n, gtid, stride, p.rank == 0, p.hc);
    } else {
        st_roce_combine<kOp, Elem>(dst + e0 * kElem, local, srecv, n * kElem, gtid, stride, p.rank == 0);
    }
}

} // namespace

// ---- Kernels: v23 single-CTA ----------------------------------------------------------------------------------------
__launch_bounds__(kRoceThreads)
__global__ void st_roce_allreduce_bf16_exact(RoceKernelParams p) { st_roce_collective_body<kRoceOpSumBF16>(p); }

__launch_bounds__(kRoceThreads)
__global__ void st_roce_allreduce_f32_exact(RoceKernelParams p) { st_roce_collective_body<kRoceOpSumF32>(p); }

__launch_bounds__(kRoceThreads)
__global__ void st_roce_allgather_bf16_exact(RoceKernelParams p) { st_roce_collective_body<kRoceOpGatherBF16>(p); }

// ---- Kernels: v24 single-CTA fused small payload (<= 64 KiB, c = 1..16 decode rows) -------------------------------
__launch_bounds__(kRoceThreads)
__global__ void st_roce_allreduce_bf16_hc_write_exact(RoceKernelParams p) {
    st_roce_collective_body<kRoceOpHcWriteBF16>(p);
}

// ---- Kernels: v24 multi-CTA pipeline ---------------------------------------------------------------------------------
// Stage chunk bytes [src_off, src_off + nbytes) of p.src into stage_send[slot(seq)], seq = dev_seq + seq_ahead; the
// last CTA (device-memory atomic ticket) rings. p.ticket is 0 at entry and 0 again when the grid retires.
__launch_bounds__(kRoceThreads, 1)
__global__ void st_roce_stage_multi_exact(RoceKernelParams p, uint64_t src_off, uint64_t nbytes, uint32_t chunk_idx,
                                          uint32_t nchunks, uint32_t seq_ahead) {
    __shared__ uint32_t           s_go;
    __shared__ unsigned long long s_seq;
    DoorbellCtrl*  ctrl   = p.ctrl;
    const uint32_t tid    = threadIdx.x;
    const uint64_t gtid   = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    const uint8_t* src    = static_cast<const uint8_t*>(p.src) + src_off;
    // Wave G3a: the thread's first batch of source vectors is loaded BEFORE the flag / dev_seq barrier, so its DRAM
    // latency overlaps tid 0's .sys probes (pure reads of device memory; nothing is stored unless s_go). The slot
    // offset is a multiple of 16 (slot_bytes % 16 == 0, host-validated), so dst's alignment == stage_send's and the
    // uint4 / element split (== st_roce_stage's) is known before seq is.
    const bool     vec = st_roce_aligned16(p.stage_send, src);
    const uint64_t nv  = vec ? (nbytes >> 4) : 0u;
    const uint4*   s4  = reinterpret_cast<const uint4*>(src);
    uint4          b[kRoceStageBatch];
#pragma unroll
    for (uint32_t u = 0u; u < kRoceStageBatch; ++u) {
        const uint64_t j = gtid + u * stride;
        b[u]             = make_uint4(0u, 0u, 0u, 0u);
        if (j < nv) b[u] = s4[j];
    }
    if (tid == 0u) {
        s_go  = (st_roce_flags_bad(ctrl) == 0u) ? 1u : 0u;
        s_seq = static_cast<unsigned long long>(st_roce_ld_relaxed_sys_u64(&ctrl->dev_seq) + seq_ahead);
    }
    __syncthreads();
    const uint64_t seq = static_cast<uint64_t>(s_seq);
    if (s_go != 0u) {
        uint8_t* dst = p.stage_send + (seq & kRoceSlotMask) * p.slot_bytes;
        uint4*   d4  = reinterpret_cast<uint4*>(dst);
#pragma unroll
        for (uint32_t u = 0u; u < kRoceStageBatch; ++u) {
            const uint64_t j = gtid + u * stride;
            if (j < nv) st_roce_st_cg(d4 + j, b[u]);
        }
        st_roce_stage_vec(d4, s4, nv, gtid + kRoceStageBatch * stride, stride);
        st_roce_stage_tail<uint16_t>(dst, src, nbytes, nv << 4, gtid, stride);
    }
    __syncthreads();
    if (tid == 0u) st_roce_stage_ticket_ring(p, seq, nbytes, chunk_idx, nchunks, s_go != 0u);
}

// Waits for ack_seq >= dev_seq + 1 and advances dev_seq (1 warp; only thread 0 spins).
__launch_bounds__(kRoceWaitThreads)
__global__ void st_roce_wait_ack_exact(RoceKernelParams p) {
    if (threadIdx.x != 0u) return;
    DoorbellCtrl* ctrl = p.ctrl;
    if (st_roce_ld_relaxed_sys_u32(&ctrl->fault_flag) != 0u) return;  // sticky: later combines skip too
    const uint64_t seq = st_roce_ld_relaxed_sys_u64(&ctrl->dev_seq) + 1u;
    if (st_roce_wait_ack(ctrl, seq, p.timeout_ns) != 0u) {
        st_roce_st_relaxed_sys_u64(&ctrl->dev_seq, seq);
        __threadfence_system();
    }
}

__launch_bounds__(kRoceThreads)
__global__ void st_roce_combine_bf16_multi_exact(RoceKernelParams p, uint64_t e0, uint64_t n) {
    st_roce_combine_multi_body<kRoceOpSumBF16>(p, e0, n);
}

__launch_bounds__(kRoceThreads)
__global__ void st_roce_combine_f32_multi_exact(RoceKernelParams p, uint64_t e0, uint64_t n) {
    st_roce_combine_multi_body<kRoceOpSumF32>(p, e0, n);
}

__launch_bounds__(kRoceThreads)
__global__ void st_roce_combine_gather_bf16_multi_exact(RoceKernelParams p, uint64_t e0, uint64_t n) {
    st_roce_combine_multi_body<kRoceOpGatherBF16>(p, e0, n);
}

__launch_bounds__(kRoceThreads)
__global__ void st_roce_combine_hc_write_multi_exact(RoceKernelParams p, uint64_t e0, uint64_t n) {
    st_roce_combine_multi_body<kRoceOpHcWriteBF16>(p, e0, n);
}

// ---- Kernels: Wave D lane D1 fused all-reduce + RMSNorm + res_add + next RMSNorm (one chunk, see file header) -------
// Single CTA x 256 (payload <= 64 KiB, or no device ticket): stage -> ring -> spin -> rows 0..R-1.
__launch_bounds__(kRoceResNormThreads)
__global__ void st_roce_allreduce_bf16_res_norm_exact(RoceKernelParams p, RoceResNormParams rn) {
    __shared__ __align__(16) uint16_t s_row[kRoceResNormMaxDim];
    __shared__ float                  s_red[8];
    __shared__ uint32_t               s_go;
    __shared__ unsigned long long     s_base;
    DoorbellCtrl*  ctrl = p.ctrl;
    const uint32_t tid  = threadIdx.x;
    if (tid == 0u) {
        s_go   = (st_roce_flags_bad(ctrl) == 0u) ? 1u : 0u;
        s_base = static_cast<unsigned long long>(st_roce_ld_relaxed_sys_u64(&ctrl->dev_seq));
    }
    __syncthreads();
    if (s_go == 0u) return;  // dead communicator: skip (host reports the fault)
    const uint64_t seq    = static_cast<uint64_t>(s_base) + 1u;
    const uint64_t slot   = seq & kRoceSlotMask;
    const uint64_t nbytes = p.count * 2u;
    const uint8_t* src    = static_cast<const uint8_t*>(p.src);
    uint8_t*       ssend  = p.stage_send + slot * p.slot_bytes;
    const uint8_t* srecv  = p.stage_recv + slot * p.slot_bytes;

    // 1. stage the local y for the proxy (no per-thread .sys fence: see FENCE RULE)
    st_roce_stage<uint16_t>(ssend, src, nbytes, tid, kRoceResNormThreads);
    __syncthreads();
    // 2 + 3. ring (tid 0: fence.sc.sys + st.release.sys) and wait for the peer's slice of the same seq
    if (tid == 0u) {
        st_roce_ring(ctrl, seq, nbytes, p.op, 0u, 1u);
        const uint32_t ok = st_roce_wait_ack(ctrl, seq, p.timeout_ns);
        if (ok != 0u) st_roce_st_relaxed_sys_u64(&ctrl->dev_seq, seq);
        __threadfence_system();
        s_go = ok;
    }
    __syncthreads();
    if (s_go == 0u) return;  // timeout / abort: sticky fault recorded, outputs left untouched
    // tid 0's ld.acquire.sys of ack_seq + the bar.sync above order every thread's __ldcv stage_recv loads.

    // 4. rows (stage_recv[slot] stays untouched by the peer until this rank rings seq + 2 — invariant R2)
    const uint64_t           dm    = rn.d_model;
    const uint16_t*          local = static_cast<const uint16_t*>(p.src);
    const uint16_t*          peer  = reinterpret_cast<const uint16_t*>(srecv);
    uint16_t*                y     = static_cast<uint16_t*>(p.dst);
    const bool               rank0 = p.rank == 0;
#pragma unroll 1
    for (uint32_t r = 0u; r < rn.rows; ++r) {
        const uint64_t off = static_cast<uint64_t>(r) * dm;
        st_roce_res_norm_row(rn, y + off, local + off, peer + off, rn.h + off,
                             rn.x_out != nullptr ? rn.x_out + off : nullptr, rank0, s_row, s_red);
        __syncthreads();  // s_row / s_red of row r fully consumed before row r + 1 overwrites them
    }
}

// Wave G5c: L2 prefetch (hint only, no register / ordering effect) of the device-memory operands the fused tail reads
// AFTER step 1 and two block reductions — the row's h (read-modify-write) and the shared post_w / next_w — one 128 B
// line per thread (<= 128 lines per BF16 row of <= 8192 elements), issued at kernel entry so their DRAM latency
// overlaps the doorbell probe and the wire-row loads. Wave G10b: used by the BF16 (+ MXF4) multi-CTA combines too.
namespace {
__device__ __forceinline__ void st_roce_prefetch_l2(const void* p) {
    asm volatile("prefetch.global.L2 [%0];" : : "l"(p));
}
__device__ __forceinline__ void st_roce_res_norm_prefetch(const RoceResNormParams& rn, const uint16_t* h_row) {
    const uint32_t lines = (rn.d_model * 2u + 127u) >> 7;
    const uint32_t t     = threadIdx.x;
    if (t < lines) {
        const uint32_t e = t * 64u;  // 64 BF16 = 128 B
        st_roce_prefetch_l2(h_row + e);
        st_roce_prefetch_l2(rn.post_w + e);
        if (rn.next_w != nullptr) st_roce_prefetch_l2(rn.next_w + e);
    }
}
} // namespace

// Multi-CTA combine (payload > 64 KiB): grid = rows, CTA r owns row r. Runs after st_roce_wait_ack_exact advanced
// dev_seq to the (single) chunk's seq; thread 0 re-acquires ack_seq and checks the sticky fault flag. Never spins.
// Wave G10b / G11: prefetches h / post_w / next_w to L2 and preloads the row's local p.src vectors BEFORE tid 0's .sys
// probes + bar.sync (pure reads only; if s_go == 0 returns immediately with zero writes).
__launch_bounds__(kRoceResNormThreads)
__global__ void st_roce_combine_res_norm_multi_exact(RoceKernelParams p, RoceResNormParams rn) {
    __shared__ __align__(16) uint16_t s_row[kRoceResNormMaxDim];
    __shared__ float                  s_red[8];
    __shared__ uint32_t               s_go;
    __shared__ unsigned long long     s_seq;
    DoorbellCtrl*   ctrl      = p.ctrl;
    const uint32_t  tid       = threadIdx.x;
    const uint32_t  row       = blockIdx.x;
    const uint64_t  off       = static_cast<uint64_t>(row) * rn.d_model;
    const uint16_t* local_row = static_cast<const uint16_t*>(p.src) + off;
    st_roce_res_norm_prefetch(rn, rn.h + off);  // hints only (grid == rows)
    // Pure reads of device memory p.src (slot_bytes % 16 == 0 and d_model % 8 == 0 preserve 16 B alignment across
    // slots and rows); nothing is written if s_go == 0.
    const bool     vec_pre = (rn.d_model & 7u) == 0u && st_roce_aligned16(p.dst, p.src, p.stage_recv);
    const uint32_t nv_pre  = vec_pre ? (rn.d_model >> 3) : 0u;
    const uint4*   l4_pre  = reinterpret_cast<const uint4*>(local_row);
    uint4          lv[kRoceRowVecs];
#pragma unroll
    for (uint32_t u = 0u; u < kRoceRowVecs; ++u) {
        const uint32_t v = tid + u * kRoceResNormThreads;
        lv[u]            = make_uint4(0u, 0u, 0u, 0u);
        if (v < nv_pre) lv[u] = l4_pre[v];
    }
    if (tid == 0u) {
        const uint64_t seq = st_roce_ld_relaxed_sys_u64(&ctrl->dev_seq);
        const uint64_t ack = st_roce_ld_acquire_sys_u64(&ctrl->ack_seq);
        const uint32_t ok  = (st_roce_ld_relaxed_sys_u32(&ctrl->fault_flag) == 0u && seq != 0u && ack >= seq) ? 1u : 0u;
        s_go  = ok;
        s_seq = static_cast<unsigned long long>(seq);
    }
    __syncthreads();
    if (s_go == 0u) return;  // the wait for this chunk failed (sticky fault): outputs untouched, host reports
    // tid 0's ld.acquire.sys of ack_seq + the bar.sync above order every thread's __ldcv stage_recv loads.
    const uint64_t  slot = static_cast<uint64_t>(s_seq) & kRoceSlotMask;
    const uint16_t* peer = reinterpret_cast<const uint16_t*>(p.stage_recv + slot * p.slot_bytes);
    uint16_t*       y    = static_cast<uint16_t*>(p.dst);
    st_roce_res_norm_row_body<0u, true>(rn, y + off, local_row, peer + off, rn.h + off,
                                        rn.x_out != nullptr ? rn.x_out + off : nullptr, p.rank == 0, s_row, s_red,
                                        nullptr, 0u, nullptr, lv, vec_pre);
}

// ---- Kernels: Wave G2a fused all-reduce + RMSNorm + res_add + next RMSNorm + MXF4 quantization (one chunk) --------
// Single launch (payload <= 64 KiB, or no device ticket), grid 1 + (rows_zero - rows) x 256:
//   CTA 0      : exactly st_roce_allreduce_bf16_res_norm_exact (stage -> ring -> spin -> rows 0..R-1), every row also
//                quantized from s_row (x_out written only when rn.x_out != nullptr). The ONLY spinning CTA of the grid.
//   CTA b >= 1 : zero-fills padded row rows + b - 1 (< rows_zero) and exits; never waits on the doorbell (no inter-CTA
//                dependency), so the padding overlaps the network round trip instead of serializing ~T * d / 2 B x
//                (rows_zero - R) rows of stores behind it on one SM. Skipped (like CTA 0) when the communicator is
//                already dead at entry.
template <uint32_t kTerms>
__launch_bounds__(kRoceResNormThreads, 2)
__global__ void st_roce_allreduce_bf16_res_norm_mxf4_exact(RoceKernelParams p, RoceResNormParams rn,
                                                           RoceResNormMxf4Params mx) {
    static_assert(kTerms == 1u || kTerms == 2u, "1 or 2 activation terms");
    __shared__ __align__(16) uint16_t s_row[kRoceResNormMaxDim];
    __shared__ float                  s_red[8];
    __shared__ uint32_t               s_redm[8];
    __shared__ uint32_t               s_go;
    __shared__ unsigned long long     s_base;
    DoorbellCtrl*  ctrl = p.ctrl;
    const uint32_t tid  = threadIdx.x;
    if (tid == 0u) {
        s_go   = (st_roce_flags_bad(ctrl) == 0u) ? 1u : 0u;
        s_base = static_cast<unsigned long long>(st_roce_ld_relaxed_sys_u64(&ctrl->dev_seq));
    }
    __syncthreads();
    if (s_go == 0u) return;  // dead communicator: skip (host reports the fault)
    if (blockIdx.x != 0u) {  // padded-row CTA (block-uniform): rows_zero - rows of them, host-validated
        st_roce_mx_zero_row<kTerms>(mx, rn.rows + (blockIdx.x - 1u), rn.d_model);
        return;
    }
    const uint64_t seq    = static_cast<uint64_t>(s_base) + 1u;
    const uint64_t slot   = seq & kRoceSlotMask;
    const uint64_t nbytes = p.count * 2u;
    const uint8_t* src    = static_cast<const uint8_t*>(p.src);
    uint8_t*       ssend  = p.stage_send + slot * p.slot_bytes;
    const uint8_t* srecv  = p.stage_recv + slot * p.slot_bytes;

    // 1. stage the local y for the proxy (no per-thread .sys fence: see FENCE RULE)
    st_roce_stage<uint16_t>(ssend, src, nbytes, tid, kRoceResNormThreads);
    __syncthreads();
    // 2 + 3. ring (tid 0: fence.sc.sys + st.release.sys) and wait for the peer's slice of the same seq
    if (tid == 0u) {
        st_roce_ring(ctrl, seq, nbytes, p.op, 0u, 1u);
        const uint32_t ok = st_roce_wait_ack(ctrl, seq, p.timeout_ns);
        if (ok != 0u) st_roce_st_relaxed_sys_u64(&ctrl->dev_seq, seq);
        __threadfence_system();
        s_go = ok;
    }
    __syncthreads();
    if (s_go == 0u) return;  // timeout / abort: sticky fault recorded, outputs left untouched
    // tid 0's ld.acquire.sys of ack_seq + the bar.sync above order every thread's __ldcv stage_recv loads.

    // 4. rows (stage_recv[slot] stays untouched by the peer until this rank rings seq + 2 — invariant R2)
    const uint64_t  dm    = rn.d_model;
    const uint16_t* local = static_cast<const uint16_t*>(p.src);
    const uint16_t* peer  = reinterpret_cast<const uint16_t*>(srecv);
    uint16_t*       y     = static_cast<uint16_t*>(p.dst);
    const bool      rank0 = p.rank == 0;
#pragma unroll 1
    for (uint32_t r = 0u; r < rn.rows; ++r) {
        const uint64_t off = static_cast<uint64_t>(r) * dm;
        st_roce_res_norm_row<kTerms>(rn, y + off, local + off, peer + off, rn.h + off,
                                     rn.x_out != nullptr ? rn.x_out + off : nullptr, rank0, s_row, s_red, &mx, r,
                                     s_redm);
        __syncthreads();  // s_row / s_red / s_redm of row r fully consumed before row r + 1 overwrites them
    }
}

// Multi-CTA combine (payload > 64 KiB): grid = rows + st_roce_pad_ctas(rows, rows_zero), after st_roce_wait_ack_exact
// advanced dev_seq to the (single) chunk's seq. EVERY CTA first checks the sticky fault flag (s_go), then CTA r < rows
// runs row r (res_norm + MXF4), CTA r >= rows zero-fills padded rows (kRocePadRowsPerCta each). Never spins.
// Live CTAs also re-acquire ack_seq >= dev_seq (orders their stage_recv loads). Wave G10b: padded CTAs read neither
// stage_recv nor p.src, so they only need "the wait did not fail": wait_ack either returns early on an already-set
// fault_flag or sets it (st.release.sys) before exiting, and this grid is stream-ordered after it, so fault_flag == 0
// <=> the wait succeeded (== the live CTAs' verdict) — one relaxed .sys load instead of dev_seq + acquire(ack_seq).
// The live rows' h / post_w / next_w lines are prefetched to L2 at entry (hints only, as the FP8 combine).
// Wave G11: live (!pad) CTAs also preload their local p.src vectors BEFORE tid 0's .sys probes + bar.sync (pure reads
// only; padded CTAs have nv_pre == 0 and never read p.src; if s_go == 0 returns immediately with zero writes).
template <uint32_t kTerms>
__launch_bounds__(kRoceResNormThreads)
__global__ void st_roce_combine_res_norm_mxf4_multi_exact(RoceKernelParams p, RoceResNormParams rn,
                                                          RoceResNormMxf4Params mx) {
    static_assert(kTerms == 1u || kTerms == 2u, "1 or 2 activation terms");
    __shared__ __align__(16) uint16_t s_row[kRoceResNormMaxDim];
    __shared__ float                  s_red[8];
    __shared__ uint32_t               s_redm[8];
    __shared__ uint32_t               s_go;
    __shared__ unsigned long long     s_seq;
    DoorbellCtrl*   ctrl      = p.ctrl;
    const uint32_t  tid       = threadIdx.x;
    const uint32_t  row       = blockIdx.x;
    const bool      pad       = row >= rn.rows;  // block-uniform
    const uint64_t  off       = pad ? uint64_t{0} : static_cast<uint64_t>(row) * rn.d_model;
    const uint16_t* local_row = static_cast<const uint16_t*>(p.src) + off;
    if (!pad) st_roce_res_norm_prefetch(rn, rn.h + off);  // hints only
    const bool     vec_pre = !pad && (rn.d_model & 7u) == 0u && st_roce_aligned16(p.dst, p.src, p.stage_recv);
    const uint32_t nv_pre  = vec_pre ? (rn.d_model >> 3) : 0u;
    const uint4*   l4_pre  = reinterpret_cast<const uint4*>(local_row);
    uint4          lv[kRoceRowVecs];
#pragma unroll
    for (uint32_t u = 0u; u < kRoceRowVecs; ++u) {
        const uint32_t v = tid + u * kRoceResNormThreads;
        lv[u]            = make_uint4(0u, 0u, 0u, 0u);
        if (v < nv_pre) lv[u] = l4_pre[v];
    }
    if (tid == 0u) {
        if (pad) {
            s_go = st_roce_ld_relaxed_sys_u32(&ctrl->fault_flag) == 0u ? 1u : 0u;
        } else {
            const uint64_t seq = st_roce_ld_relaxed_sys_u64(&ctrl->dev_seq);
            const uint64_t ack = st_roce_ld_acquire_sys_u64(&ctrl->ack_seq);
            const uint32_t ok =
                (st_roce_ld_relaxed_sys_u32(&ctrl->fault_flag) == 0u && seq != 0u && ack >= seq) ? 1u : 0u;
            s_go  = ok;
            s_seq = static_cast<unsigned long long>(seq);
        }
    }
    __syncthreads();
    if (s_go == 0u) return;  // the wait for this chunk failed (sticky fault): outputs untouched, host reports
    if (pad) {  // padded rows (block-uniform; kRocePadRowsPerCta rows per extra CTA, up to rows_zero)
        st_roce_mx_zero_pad_rows<kTerms>(mx, rn.rows, row - rn.rows, rn.d_model);
        return;
    }
    // tid 0's ld.acquire.sys of ack_seq + the bar.sync above order every thread's __ldcv stage_recv loads.
    const uint64_t  slot = static_cast<uint64_t>(s_seq) & kRoceSlotMask;
    const uint16_t* peer = reinterpret_cast<const uint16_t*>(p.stage_recv + slot * p.slot_bytes);
    uint16_t*       y    = static_cast<uint16_t*>(p.dst);
    st_roce_res_norm_row_body<kTerms, true>(rn, y + off, local_row, peer + off, rn.h + off,
                                            rn.x_out != nullptr ? rn.x_out + off : nullptr, p.rank == 0, s_row, s_red,
                                            &mx, row, s_redm, lv, vec_pre);
}

// ---- Kernels: Wave G2b fused FP8-wire all-reduce + RMSNorm + res_add + next RMSNorm (+ MXF4 for kTerms 1 / 2) -------
// One chunk of rows * wire_row bytes (host-validated <= slot_bytes, d_model % 128 == 0). kTerms == 0: mx unused.
// Single launch (rows == 1 with <= 64 KiB, or no device ticket), grid 1 (kTerms 0) or 1 + rows_zero - rows:
//   CTA 0      : quantize rows 0..R-1 into stage_send[slot] -> ring -> spin -> FP8 rows 0..R-1 (the ONLY spinning CTA).
//   CTA b >= 1 : zero-fills padded row rows + b - 1 (< rows_zero) and exits (kTerms 1 / 2 only; never waits on the
//                doorbell).
template <uint32_t kTerms>
__launch_bounds__(kRoceResNormThreads, 2)
__global__ void st_roce_allreduce_fp8_res_norm_exact(RoceKernelParams p, RoceResNormParams rn,
                                                     RoceResNormMxf4Params mx) {
    static_assert(kTerms <= 2u, "0 (no MXF4), 1 or 2 activation terms");
    __shared__ __align__(16) uint16_t s_row[kRoceResNormMaxDim];
    __shared__ float                  s_red[8];
    __shared__ uint32_t               s_redm[8];
    __shared__ __align__(16) uint32_t s_tail[kRoceFp8TailWords];
    __shared__ uint32_t               s_go;
    __shared__ unsigned long long     s_base;
    DoorbellCtrl*  ctrl = p.ctrl;
    const uint32_t tid  = threadIdx.x;
    if (tid == 0u) {
        s_go   = (st_roce_flags_bad(ctrl) == 0u) ? 1u : 0u;
        s_base = static_cast<unsigned long long>(st_roce_ld_relaxed_sys_u64(&ctrl->dev_seq));
    }
    __syncthreads();
    if (s_go == 0u) return;  // dead communicator: skip (host reports the fault)
    if constexpr (kTerms != 0u) {
        if (blockIdx.x != 0u) {  // padded-row CTA (block-uniform): rows_zero - rows of them, host-validated
            st_roce_mx_zero_row<kTerms>(mx, rn.rows + (blockIdx.x - 1u), rn.d_model);
            return;
        }
    }
    const uint32_t  dm    = rn.d_model;
    const uint64_t  wrow  = st_roce_fp8_wire_row(dm);
    const uint64_t  seq   = static_cast<uint64_t>(s_base) + 1u;
    const uint64_t  slot  = seq & kRoceSlotMask;
    const uint16_t* local = static_cast<const uint16_t*>(p.src);
    uint8_t*        ssend = p.stage_send + slot * p.slot_bytes;
    const uint8_t*  srecv = p.stage_recv + slot * p.slot_bytes;

    // 1. quantize the local y rows into the FP8 wire (no per-thread .sys fence: see FENCE RULE). The per-row bar.sync
    //    separates s_tail reuse; the last one publishes every staging store before the ring.
#pragma unroll 1
    for (uint32_t r = 0u; r < rn.rows; ++r) {
        st_roce_fp8_stage_row(local + static_cast<uint64_t>(r) * dm, ssend + r * wrow, dm, s_tail);
        __syncthreads();
    }
    // 2 + 3. ring (tid 0: fence.sc.sys + st.release.sys) and wait for the peer's wire rows of the same seq
    if (tid == 0u) {
        st_roce_ring(ctrl, seq, static_cast<uint64_t>(rn.rows) * wrow, p.op, 0u, 1u);
        const uint32_t ok = st_roce_wait_ack(ctrl, seq, p.timeout_ns);
        if (ok != 0u) st_roce_st_relaxed_sys_u64(&ctrl->dev_seq, seq);
        __threadfence_system();
        s_go = ok;
    }
    __syncthreads();
    if (s_go == 0u) return;  // timeout / abort: sticky fault recorded, outputs left untouched
    // tid 0's ld.acquire.sys of ack_seq + the bar.sync above order every thread's __ldcv stage_recv loads.

    // 4. rows (stage_recv[slot] stays untouched by the peer until this rank rings seq + 2 — invariant R2)
    uint16_t*  y     = static_cast<uint16_t*>(p.dst);
    const bool rank0 = p.rank == 0;
#pragma unroll 1
    for (uint32_t r = 0u; r < rn.rows; ++r) {
        const uint64_t off = static_cast<uint64_t>(r) * dm;
        st_roce_fp8_res_norm_row<kTerms>(rn, y + off, ssend + r * wrow, srecv + r * wrow, rn.h + off,
                                         rn.x_out != nullptr ? rn.x_out + off : nullptr, rank0, s_row, s_red, &mx, r,
                                         s_redm);
        __syncthreads();  // s_row / s_red / s_redm of row r fully consumed before row r + 1 overwrites them
    }
}

// Multi-CTA FP8 stage (rows > 1 or wire > 64 KiB), Wave G7a: grid = fp8_stage_ctas(rows) <= rows (host-computed, <= 8
// by default), CTA b quantizes the WHOLE rows b, b + grid, b + 2 grid, ... into stage_send[slot(seq)] (seq = dev_seq +
// 1) and, when p.local_fp8 != nullptr, into the device-memory mirror (row r at local_fp8 + r * wire_row). Each CTA's
// thread 0 fences + takes the device ticket ONCE after all its rows (st_roce_stage_ticket_ring compares against
// gridDim.x); the last CTA rings rows * wire_row bytes. Few CTAs = few per-CTA fence.sc.sys drains (the G5c
// 2-CTAs-per-row map paid 64 of them at R = 32). The BF16 source (device memory; nothing is stored unless s_go) of
// the CTA's first row is loaded BEFORE the flag / dev_seq barrier (overlapping tid 0's .sys probes, Wave G3a / G4b),
// and row r + grid's is loaded into a second register set before row r is quantized (one DRAM latency in flight behind
// the quantization; both sets are compile-time indexed -> registers, 1 CTA / SM bound: no spill pressure).
__launch_bounds__(kRoceResNormThreads, 1)
__global__ void st_roce_stage_fp8_multi_exact(RoceKernelParams p, RoceResNormParams rn) {
    __shared__ __align__(16) uint32_t s_tail[kRoceFp8TailWords];
    __shared__ uint32_t               s_go;
    __shared__ unsigned long long     s_seq;
    const uint32_t  tid  = threadIdx.x;
    const uint32_t  dm   = rn.d_model;
    const uint32_t  rows = rn.rows;
    const uint32_t  nv   = dm / kRoceFp8Chunk;
    const uint16_t* src  = static_cast<const uint16_t*>(p.src);
    uint32_t        row  = blockIdx.x;  // < rows: grid <= rows (fp8_stage_ctas)
    uint32_t        x[kRoceFp8Chunks][8];
    st_roce_fp8_load_chunks(src + static_cast<uint64_t>(row) * dm, nv, x);
    if (tid == 0u) {
        s_go  = (st_roce_flags_bad(p.ctrl) == 0u) ? 1u : 0u;
        s_seq = static_cast<unsigned long long>(st_roce_ld_relaxed_sys_u64(&p.ctrl->dev_seq) + 1u);
    }
    __syncthreads();
    const uint64_t seq  = static_cast<uint64_t>(s_seq);
    const uint64_t wrow = st_roce_fp8_wire_row(dm);
    if (s_go != 0u) {  // block-uniform (emit_chunks contains a bar.sync)
        uint8_t* ssend  = p.stage_send + (seq & kRoceSlotMask) * p.slot_bytes;
        uint8_t* mirror = p.local_fp8;
#pragma unroll 1
        for (; row < rows; row += gridDim.x) {
            const uint32_t nxt  = row + gridDim.x;
            const bool     more = nxt < rows;  // block-uniform
            uint32_t       xn[kRoceFp8Chunks][8];
            st_roce_fp8_load_chunks(src + static_cast<uint64_t>(more ? nxt : row) * dm, more ? nv : 0u, xn);
            st_roce_fp8_emit_chunks(x, ssend + row * wrow, mirror != nullptr ? mirror + row * wrow : nullptr, dm,
                                    s_tail);
            __syncthreads();  // the tail-store threads' s_tail reads of row r precede row r + grid's s_tail writes
#pragma unroll
            for (uint32_t u = 0u; u < kRoceFp8Chunks; ++u) {
#pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) x[u][i] = xn[u][i];
            }
        }
    }
    __syncthreads();
    if (tid == 0u) st_roce_stage_ticket_ring(p, seq, static_cast<uint64_t>(rows) * wrow, 0u, 1u, s_go != 0u);
}

// Multi-CTA FP8 combine: grid = rows (kTerms 0) or rows + st_roce_pad_ctas(rows, rows_zero), after
// st_roce_wait_ack_exact advanced dev_seq to the chunk's seq. Every CTA checks the sticky fault flag first (live CTAs
// also re-acquire ack_seq; padded CTAs probe fault_flag only — see st_roce_combine_res_norm_mxf4_multi_exact); CTA
// r < rows runs FP8 row r, CTA r >= rows zero-fills kRocePadRowsPerCta padded rows (kTerms 1 / 2). Never spins.
template <uint32_t kTerms>
__launch_bounds__(kRoceResNormThreads)
__global__ void st_roce_combine_res_norm_fp8_multi_exact(RoceKernelParams p, RoceResNormParams rn,
                                                         RoceResNormMxf4Params mx) {
    static_assert(kTerms <= 2u, "0 (no MXF4), 1 or 2 activation terms");
    __shared__ __align__(16) uint16_t s_row[kRoceResNormMaxDim];
    __shared__ float                  s_red[8];
    __shared__ uint32_t               s_redm[8];
    __shared__ uint32_t               s_go;
    __shared__ unsigned long long     s_seq;
    DoorbellCtrl*  ctrl = p.ctrl;
    const uint32_t tid  = threadIdx.x;
    const uint32_t row  = blockIdx.x;
    const bool     pad  = kTerms != 0u && row >= rn.rows;  // block-uniform (kTerms 0: grid == rows)
    if (!pad) st_roce_res_norm_prefetch(rn, rn.h + static_cast<uint64_t>(row) * rn.d_model);  // hints only
    if (tid == 0u) {
        if (pad) {
            s_go = st_roce_ld_relaxed_sys_u32(&ctrl->fault_flag) == 0u ? 1u : 0u;
        } else {
            const uint64_t seq = st_roce_ld_relaxed_sys_u64(&ctrl->dev_seq);
            const uint64_t ack = st_roce_ld_acquire_sys_u64(&ctrl->ack_seq);
            const uint32_t ok =
                (st_roce_ld_relaxed_sys_u32(&ctrl->fault_flag) == 0u && seq != 0u && ack >= seq) ? 1u : 0u;
            s_go  = ok;
            s_seq = static_cast<unsigned long long>(seq);
        }
    }
    __syncthreads();
    if (s_go == 0u) return;  // the wait for this chunk failed (sticky fault): outputs untouched, host reports
    if constexpr (kTerms != 0u) {
        if (pad) {  // padded rows (block-uniform; kRocePadRowsPerCta rows per extra CTA, up to rows_zero)
            st_roce_mx_zero_pad_rows<kTerms>(mx, rn.rows, row - rn.rows, rn.d_model);
            return;
        }
    }
    // tid 0's ld.acquire.sys of ack_seq + the bar.sync above order every thread's __ldcv stage_recv loads.
    // Wave G7a: our own wire row from the device-memory mirror (written by this stream's stage kernel, L2-resident)
    // when present, else from mapped stage_send; the bytes are identical, so both ranks still decode the same rows.
    const uint64_t slot  = static_cast<uint64_t>(s_seq) & kRoceSlotMask;
    const uint64_t rofs  = static_cast<uint64_t>(row) * st_roce_fp8_wire_row(rn.d_model);
    const uint64_t wofs  = slot * p.slot_bytes + rofs;
    const uint64_t off   = static_cast<uint64_t>(row) * rn.d_model;
    const uint8_t* own_w = p.local_fp8 != nullptr ? p.local_fp8 + rofs : p.stage_send + wofs;
    st_roce_fp8_res_norm_row<kTerms>(rn, static_cast<uint16_t*>(p.dst) + off, own_w, p.stage_recv + wofs, rn.h + off,
                                     rn.x_out != nullptr ? rn.x_out + off : nullptr, p.rank == 0, s_row, s_red, &mx,
                                     row, s_redm);
}

// ---- Eager kernel load -------------------------------------------------------------------------------------------
// Under CUDA_MODULE_LOADING=LAZY (the default) the first launch of a function loads it, and loading may require a
// context synchronization. With two ranks in one context (loopback on one GPU) a first launch on one rank while the
// other rank's st_roce kernel spins on the doorbell can stall until the GPU timeout fires. cudaFuncGetAttributes
// forces the load, so RoceCollective::create loads EVERY st_roce kernel (v23 + v24) before any doorbell kernel exists.
Status preload_roce_kernels() {
    cudaError_t e    = cudaSuccess;
    auto        load = [&e](auto* kernel) {  // typed cudaFuncGetAttributes<T> overload (no function -> void* cast)
        if (e != cudaSuccess) return;
        cudaFuncAttributes attr{};
        e = cudaFuncGetAttributes(&attr, kernel);
    };
    load(st_roce_allreduce_bf16_exact);
    load(st_roce_allreduce_f32_exact);
    load(st_roce_allgather_bf16_exact);
    load(st_roce_allreduce_bf16_hc_write_exact);
    load(st_roce_stage_multi_exact);
    load(st_roce_wait_ack_exact);
    load(st_roce_combine_bf16_multi_exact);
    load(st_roce_combine_f32_multi_exact);
    load(st_roce_combine_gather_bf16_multi_exact);
    load(st_roce_combine_hc_write_multi_exact);
    load(st_roce_allreduce_bf16_res_norm_exact);
    load(st_roce_combine_res_norm_multi_exact);
    load(st_roce_allreduce_bf16_res_norm_mxf4_exact<1u>);
    load(st_roce_allreduce_bf16_res_norm_mxf4_exact<2u>);
    load(st_roce_combine_res_norm_mxf4_multi_exact<1u>);
    load(st_roce_combine_res_norm_mxf4_multi_exact<2u>);
    load(st_roce_allreduce_fp8_res_norm_exact<0u>);
    load(st_roce_allreduce_fp8_res_norm_exact<1u>);
    load(st_roce_allreduce_fp8_res_norm_exact<2u>);
    load(st_roce_stage_fp8_multi_exact);
    load(st_roce_combine_res_norm_fp8_multi_exact<0u>);
    load(st_roce_combine_res_norm_fp8_multi_exact<1u>);
    load(st_roce_combine_res_norm_fp8_multi_exact<2u>);
    if (e != cudaSuccess) {
        return Status::Err(ErrorCode::BackendError, std::string("st_roce kernel preload: ") + cudaGetErrorString(e));
    }
    return Status::Ok();
}

Status roce_kernel_attrs_for_test(uint64_t* max_local_bytes, uint64_t* max_static_smem_bytes) {
    if (max_local_bytes == nullptr || max_static_smem_bytes == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "roce_kernel_attrs_for_test: null out");
    }
    *max_local_bytes       = 0;
    *max_static_smem_bytes = 0;
    cudaError_t e          = cudaSuccess;
    // Every kernel with a non-zero local frame (STACK or LOCAL) is named on stderr, so a failing audit points at the
    // culprit without a cuobjdump round trip. The returned maxima (the strict test contract) are unchanged.
    auto probe = [&](const char* name, auto* kernel) {
        if (e != cudaSuccess) return;
        cudaFuncAttributes attr{};
        e = cudaFuncGetAttributes(&attr, kernel);
        if (e != cudaSuccess) return;
        const uint64_t local = static_cast<uint64_t>(attr.localSizeBytes);
        const uint64_t smem  = static_cast<uint64_t>(attr.sharedSizeBytes);
        if (local != 0u) {
            std::fprintf(stderr, "[roce audit] %s: localSizeBytes %llu (regs %d)\n", name,
                         static_cast<unsigned long long>(local), attr.numRegs);
        }
        if (local > *max_local_bytes) *max_local_bytes = local;
        if (smem > *max_static_smem_bytes) *max_static_smem_bytes = smem;
    };
    probe("st_roce_allreduce_bf16_exact", st_roce_allreduce_bf16_exact);
    probe("st_roce_allreduce_f32_exact", st_roce_allreduce_f32_exact);
    probe("st_roce_allgather_bf16_exact", st_roce_allgather_bf16_exact);
    probe("st_roce_allreduce_bf16_hc_write_exact", st_roce_allreduce_bf16_hc_write_exact);
    probe("st_roce_stage_multi_exact", st_roce_stage_multi_exact);
    probe("st_roce_wait_ack_exact", st_roce_wait_ack_exact);
    probe("st_roce_combine_bf16_multi_exact", st_roce_combine_bf16_multi_exact);
    probe("st_roce_combine_f32_multi_exact", st_roce_combine_f32_multi_exact);
    probe("st_roce_combine_gather_bf16_multi_exact", st_roce_combine_gather_bf16_multi_exact);
    probe("st_roce_combine_hc_write_multi_exact", st_roce_combine_hc_write_multi_exact);
    probe("st_roce_allreduce_bf16_res_norm_exact", st_roce_allreduce_bf16_res_norm_exact);
    probe("st_roce_combine_res_norm_multi_exact", st_roce_combine_res_norm_multi_exact);
    probe("st_roce_allreduce_bf16_res_norm_mxf4_exact<1>", st_roce_allreduce_bf16_res_norm_mxf4_exact<1u>);
    probe("st_roce_allreduce_bf16_res_norm_mxf4_exact<2>", st_roce_allreduce_bf16_res_norm_mxf4_exact<2u>);
    probe("st_roce_combine_res_norm_mxf4_multi_exact<1>", st_roce_combine_res_norm_mxf4_multi_exact<1u>);
    probe("st_roce_combine_res_norm_mxf4_multi_exact<2>", st_roce_combine_res_norm_mxf4_multi_exact<2u>);
    probe("st_roce_allreduce_fp8_res_norm_exact<0>", st_roce_allreduce_fp8_res_norm_exact<0u>);
    probe("st_roce_allreduce_fp8_res_norm_exact<1>", st_roce_allreduce_fp8_res_norm_exact<1u>);
    probe("st_roce_allreduce_fp8_res_norm_exact<2>", st_roce_allreduce_fp8_res_norm_exact<2u>);
    probe("st_roce_stage_fp8_multi_exact", st_roce_stage_fp8_multi_exact);
    probe("st_roce_combine_res_norm_fp8_multi_exact<0>", st_roce_combine_res_norm_fp8_multi_exact<0u>);
    probe("st_roce_combine_res_norm_fp8_multi_exact<1>", st_roce_combine_res_norm_fp8_multi_exact<1u>);
    probe("st_roce_combine_res_norm_fp8_multi_exact<2>", st_roce_combine_res_norm_fp8_multi_exact<2u>);
    if (e != cudaSuccess) {
        return Status::Err(ErrorCode::BackendError, std::string("st_roce kernel attributes: ") + cudaGetErrorString(e));
    }
    return Status::Ok();
}

// ---- Host launcher (no sync / copy / allocation: CUDA-graph capturable) ------------------------------------------
namespace {

Status st_roce_launch_status(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        return Status::Err(ErrorCode::BackendError, std::string("st_roce ") + what + " launch: " + cudaGetErrorString(e));
    }
    return Status::Ok();
}

// v24 pipeline (see the file header). Launch order per chunk keeps <= kRoceMaxInFlight chunks rung-but-unacked.
Status st_roce_launch_pipeline(const RoceKernelParams& p, cudaStream_t s) {
    const uint64_t elem        = op_elem_bytes(p.op);
    const uint64_t chunk_elems = p.slot_bytes / elem;
    const uint64_t nchunks     = p.nchunks;  // validated / filled by launch_roce_collective
    const uint32_t nch         = p.nchunks;
    auto chunk_len = [&](uint64_t c) -> uint64_t {
        const uint64_t left = p.count - c * chunk_elems;
        return left < chunk_elems ? left : chunk_elems;
    };
    auto stage = [&](uint64_t c) {
        const uint64_t nb = chunk_len(c) * elem;
        st_roce_stage_multi_exact<<<pipeline_ctas(nb), kRoceThreads, 0, s>>>(
            p, c * chunk_elems * elem, nb, static_cast<uint32_t>(c), nch, c == 0u ? 1u : 2u);
    };
    stage(0u);
    Status st = st_roce_launch_status("stage_multi");
    for (uint64_t c = 0; c < nchunks && st.ok(); ++c) {
        if (c + 1u < nchunks) stage(c + 1u);
        st_roce_wait_ack_exact<<<1, kRoceWaitThreads, 0, s>>>(p);
        const uint64_t e0 = c * chunk_elems;
        const uint64_t n  = chunk_len(c);
        const uint32_t g  = pipeline_ctas(n * elem);
        switch (p.op) {
            case kRoceOpSumBF16:     st_roce_combine_bf16_multi_exact<<<g, kRoceThreads, 0, s>>>(p, e0, n); break;
            case kRoceOpSumF32:      st_roce_combine_f32_multi_exact<<<g, kRoceThreads, 0, s>>>(p, e0, n); break;
            case kRoceOpGatherBF16:  st_roce_combine_gather_bf16_multi_exact<<<g, kRoceThreads, 0, s>>>(p, e0, n); break;
            case kRoceOpHcWriteBF16: st_roce_combine_hc_write_multi_exact<<<g, kRoceThreads, 0, s>>>(p, e0, n); break;
            default:
                return Status::Err(ErrorCode::InvalidArgument, "st_roce pipeline: op has no chunked combine");
        }
        st = st_roce_launch_status("pipeline");
    }
    return st;
}

// Fused res_norm (exactly one chunk, host-validated): pipeline stage -> wait_ack -> per-row combine for payloads
// > 64 KiB when a device ticket exists, else the single-CTA kernel. seq = dev_seq + 1 on both paths.
// With mx (terms 1 / 2, Wave G2a; rows_zero already resolved by launch_roce_collective): the same two paths with the
// MXF4 kernels — pipeline combine grid = rows + st_roce_pad_ctas(rows, rows_zero), single launch grid = 1 +
// (rows_zero - rows) (CTA 0 is the single spinning CTA). Wave G11: the stage grid is capped at
// p.bf16_stage_max_ctas (0 -> ST_ROCE_BF16_STAGE_MAX_CTAS, default 4; clamped to [1, kRoceMaxCtas]).
Status st_roce_launch_res_norm(const RoceKernelParams& p, const RoceResNormParams& rn,
                               const RoceResNormMxf4Params* mx, cudaStream_t s) {
    const uint64_t nbytes = p.count * 2u;
    const uint32_t terms  = mx != nullptr ? mx->terms : 0u;
    if (use_pipeline(nbytes, p.fast != 0u) && p.ticket != nullptr) {
        const uint32_t sg = bf16_stage_ctas(nbytes, p.bf16_stage_max_ctas);
        st_roce_stage_multi_exact<<<sg, kRoceThreads, 0, s>>>(p, uint64_t{0}, nbytes, 0u, 1u, 1u);
        Status st = st_roce_launch_status("res_norm stage_multi");
        if (!st.ok()) return st;
        st_roce_wait_ack_exact<<<1, kRoceWaitThreads, 0, s>>>(p);
        if (terms == 1u) {
            const uint32_t g = rn.rows + st_roce_pad_ctas(rn.rows, mx->rows_zero);
            st_roce_combine_res_norm_mxf4_multi_exact<1u><<<g, kRoceResNormThreads, 0, s>>>(p, rn, *mx);
        } else if (terms == 2u) {
            const uint32_t g = rn.rows + st_roce_pad_ctas(rn.rows, mx->rows_zero);
            st_roce_combine_res_norm_mxf4_multi_exact<2u><<<g, kRoceResNormThreads, 0, s>>>(p, rn, *mx);
        } else {
            st_roce_combine_res_norm_multi_exact<<<rn.rows, kRoceResNormThreads, 0, s>>>(p, rn);
        }
        return st_roce_launch_status("res_norm pipeline");
    }
    if (terms != 0u) {
        const uint32_t grid = 1u + (mx->rows_zero - rn.rows);  // rows <= rows_zero (validated)
        if (terms == 1u) {
            st_roce_allreduce_bf16_res_norm_mxf4_exact<1u><<<grid, kRoceResNormThreads, 0, s>>>(p, rn, *mx);
        } else {
            st_roce_allreduce_bf16_res_norm_mxf4_exact<2u><<<grid, kRoceResNormThreads, 0, s>>>(p, rn, *mx);
        }
        return st_roce_launch_status("res_norm mxf4");
    }
    st_roce_allreduce_bf16_res_norm_exact<<<1, kRoceResNormThreads, 0, s>>>(p, rn);
    return st_roce_launch_status("res_norm");
}

// FP8 wire res_norm (Wave G2b, exactly one chunk of rows * wire_row bytes, host-validated): rows > 1 or wire > 64 KiB
// with a device ticket -> stage_fp8_multi (grid fp8_stage_ctas(rows)) -> wait_ack -> combine_fp8_multi (grid rows |
// rows + st_roce_pad_ctas(rows, rows_zero)); else the single launch (grid 1 | 1 + rows_zero - rows). seq = dev_seq + 1
// on both paths. mx: nullptr or terms 1 / 2 (rows_zero resolved by launch_roce_collective). p.local_fp8 (the device
// mirror) is only used by the multi-CTA pair; launch_roce_collective clears it under ST_ROCE_FP8_LOCAL_DEV=0.
Status st_roce_launch_res_norm_fp8(const RoceKernelParams& p, const RoceResNormParams& rn,
                                   const RoceResNormMxf4Params* mx, cudaStream_t s) {
    const uint64_t              wire  = static_cast<uint64_t>(rn.rows) * fp8_row_wire_bytes(rn.d_model);
    const uint32_t              terms = mx != nullptr ? mx->terms : 0u;
    const RoceResNormMxf4Params m     = mx != nullptr ? *mx : RoceResNormMxf4Params{};
    const uint32_t              rows  = rn.rows;
    if (p.fast != 0u && p.ticket != nullptr && (rows > 1u || wire > kRoceFastMinBytes)) {
        // Wave G7a: few CTAs, whole rows each (one fence + ticket per CTA); grid <= rows, so every CTA owns a row.
        st_roce_stage_fp8_multi_exact<<<fp8_stage_ctas(rows, ST_ROCE_FP8_STAGE_MAX_CTAS), kRoceResNormThreads, 0, s>>>(
            p, rn);
        Status st = st_roce_launch_status("res_norm fp8 stage_multi");
        if (!st.ok()) return st;
        st_roce_wait_ack_exact<<<1, kRoceWaitThreads, 0, s>>>(p);
        if (terms == 1u) {
            const uint32_t g = rows + st_roce_pad_ctas(rows, m.rows_zero);
            st_roce_combine_res_norm_fp8_multi_exact<1u><<<g, kRoceResNormThreads, 0, s>>>(p, rn, m);
        } else if (terms == 2u) {
            const uint32_t g = rows + st_roce_pad_ctas(rows, m.rows_zero);
            st_roce_combine_res_norm_fp8_multi_exact<2u><<<g, kRoceResNormThreads, 0, s>>>(p, rn, m);
        } else {
            st_roce_combine_res_norm_fp8_multi_exact<0u><<<rows, kRoceResNormThreads, 0, s>>>(p, rn, m);
        }
        return st_roce_launch_status("res_norm fp8 pipeline");
    }
    const uint32_t grid = terms != 0u ? 1u + (m.rows_zero - rows) : 1u;  // rows <= rows_zero (validated)
    if (terms == 1u) {
        st_roce_allreduce_fp8_res_norm_exact<1u><<<grid, kRoceResNormThreads, 0, s>>>(p, rn, m);
    } else if (terms == 2u) {
        st_roce_allreduce_fp8_res_norm_exact<2u><<<grid, kRoceResNormThreads, 0, s>>>(p, rn, m);
    } else {
        st_roce_allreduce_fp8_res_norm_exact<0u><<<grid, kRoceResNormThreads, 0, s>>>(p, rn, m);
    }
    return st_roce_launch_status("res_norm fp8");
}

// Device-side contract of the fused MXF4 parameters (all_reduce_bf16_res_norm validates the user-facing form and
// returns InvalidArgument / Unsupported first; this is the last line of defence before a launch).
bool st_roce_mxf4_params_ok(const RoceResNormParams& rn, const RoceResNormMxf4Params& mx) {
    const auto a16 = [](const void* ptr) { return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u; };
    const auto a4  = [](const void* ptr) { return (reinterpret_cast<uintptr_t>(ptr) & 3u) == 0u; };
    return (mx.terms == 1u || mx.terms == 2u) && rn.next_w != nullptr && mx.q != nullptr && mx.s != nullptr &&
           mx.row_scale != nullptr && a16(mx.q) && a4(mx.s) && a4(mx.row_scale) && rn.d_model % 64u == 0u &&
           mx.rows_padded >= rn.rows && mx.rows_padded % 128u == 0u && mx.q_row % 16u == 0u &&
           mx.q_row >= static_cast<uint64_t>(mx.terms) * (rn.d_model / 2u) && mx.s_term >= mx.rows_padded &&
           mx.s_kt >= static_cast<uint64_t>(mx.terms) * mx.s_term &&
           (mx.rows_zero == 0u || (mx.rows_zero >= rn.rows && mx.rows_zero <= mx.rows_padded));
}

} // namespace

Status launch_roce_collective(const RoceKernelParams& p, void* stream, const RoceResNormParams* rn,
                              const RoceResNormMxf4Params* mx) {
    if (p.count == 0) return Status::Ok();
    const bool mx_on = mx != nullptr && mx->terms != 0u;
    if (mx_on && !is_res_norm_op(p.op)) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_roce_collective: mxf4 parameters need the res_norm op");
    }
    if (p.ctrl == nullptr || p.stage_send == nullptr || p.stage_recv == nullptr || p.src == nullptr ||
        p.dst == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_roce_collective: null pointer");
    }
    if (p.slot_bytes < 16 || p.slot_bytes % 16 != 0 || (p.rank != 0 && p.rank != 1)) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_roce_collective: bad slot size / rank");
    }
    if ((reinterpret_cast<uintptr_t>(p.local_fp8) & 15u) != 0u) {  // uint4 mirror stores / loads
        return Status::Err(ErrorCode::InvalidArgument, "launch_roce_collective: local_fp8 not 16 B aligned");
    }
    if (p.op != kRoceOpSumBF16 && p.op != kRoceOpSumF32 && p.op != kRoceOpGatherBF16 && p.op != kRoceOpHcWriteBF16 &&
        !is_res_norm_op(p.op)) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_roce_collective: unknown op");
    }
    if (is_res_norm_op(p.op)) {
        // Pairing: legacy next_w <=> x_out; with mxf4 next_w is required and x_out optional (x_out => next_w).
        // One chunk: the BF16 vector (op 5) or the FP8 wire rows (op 6, d_model % 128 == 0) fit ONE slot.
        const bool fp8 = p.op == kRoceOpResNormFP8;
        if (rn == nullptr || rn->post_w == nullptr || rn->h == nullptr || rn->rows == 0u || rn->d_model == 0u ||
            rn->d_model > kRoceResNormMaxDim ||
            (mx_on ? (rn->x_out != nullptr && rn->next_w == nullptr)
                   : ((rn->next_w == nullptr) != (rn->x_out == nullptr))) ||
            p.count != static_cast<uint64_t>(rn->rows) * rn->d_model ||
            (fp8 ? (rn->d_model % kRoceFp8Group != 0u ||
                    static_cast<uint64_t>(rn->rows) * fp8_row_wire_bytes(rn->d_model) > p.slot_bytes)
                 : p.count * 2u > p.slot_bytes)) {
            return Status::Err(ErrorCode::InvalidArgument, "launch_roce_collective: bad res_norm parameters");
        }
        if (mx_on && !st_roce_mxf4_params_ok(*rn, *mx)) {
            return Status::Err(ErrorCode::InvalidArgument, "launch_roce_collective: bad res_norm mxf4 parameters");
        }
    }
    if (p.op == kRoceOpHcWriteBF16 &&
        (p.hc.x == nullptr || p.hc.inj == nullptr || p.hc.d_model == 0 || p.hc.hc_count == 0 ||
         p.hc.x_row_stride == 0 || p.hc.inj_stride == 0 || p.count > UINT32_MAX)) {
        return Status::Err(ErrorCode::InvalidArgument, "launch_roce_collective: bad hc_write parameters");
    }
    // Chunk count computed HERE (host): device code never divides 64-bit integers (udiv64 is an ABI subroutine call
    // that costs a stack frame). The value is identical for every replay of a captured graph.
    const uint64_t elem        = op_elem_bytes(p.op);
    const uint64_t chunk_elems = p.slot_bytes / elem;
    const uint64_t nchunks     = (p.count + chunk_elems - 1u) / chunk_elems;
    if (nchunks > UINT32_MAX) return Status::Err(ErrorCode::InvalidArgument, "launch_roce_collective: too many chunks");
    RoceKernelParams q = p;
    q.nchunks          = static_cast<uint32_t>(nchunks);
#if !ST_ROCE_FP8_LOCAL_DEV
    q.local_fp8 = nullptr;  // Wave G7a rollback: FP8 combine reads its own row from mapped stage_send
#endif

    const cudaStream_t s      = static_cast<cudaStream_t>(stream);
    const uint64_t     nbytes = q.count * elem;
    // Wave G10b: resolve the optional zero-fill bound once (0 -> rows_padded, the legacy contract), so the launchers
    // and kernels only ever see rows <= rows_zero <= rows_padded (validated above).
    RoceResNormMxf4Params mz{};
    if (mx_on) {
        mz = *mx;
        if (mz.rows_zero == 0u) mz.rows_zero = mz.rows_padded;
    }
    if (q.op == kRoceOpResNormFP8) return st_roce_launch_res_norm_fp8(q, *rn, mx_on ? &mz : nullptr, s);  // one chunk
    if (q.op == kRoceOpResNormBF16) {  // nchunks == 1 (validated above)
        return st_roce_launch_res_norm(q, *rn, mx_on ? &mz : nullptr, s);
    }
    if (use_pipeline(nbytes, q.fast != 0u)) {
        if (q.ticket == nullptr) {
            return Status::Err(ErrorCode::InvalidArgument, "launch_roce_collective: pipeline needs a device ticket");
        }
        return st_roce_launch_pipeline(q, s);
    }
    switch (q.op) {
        case kRoceOpSumBF16:     st_roce_allreduce_bf16_exact<<<1, kRoceThreads, 0, s>>>(q); break;
        case kRoceOpSumF32:      st_roce_allreduce_f32_exact<<<1, kRoceThreads, 0, s>>>(q); break;
        case kRoceOpGatherBF16:  st_roce_allgather_bf16_exact<<<1, kRoceThreads, 0, s>>>(q); break;
        case kRoceOpHcWriteBF16: st_roce_allreduce_bf16_hc_write_exact<<<1, kRoceThreads, 0, s>>>(q); break;
        default:                 return Status::Err(ErrorCode::InvalidArgument, "launch_roce_collective: unknown op");
    }
    return st_roce_launch_status("collective");
}

} // namespace stator::roce
