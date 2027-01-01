#pragma once

// src/cuda/collective_roce.hpp — TP=2 RoceCollective (v23-roce-comm + v24-roce-fast): 1..4-HCA ConnectX-7 RoCEv2 +
// in-process loopback transport behind CollectiveBackend::create_roce (include/stator/collective.hpp).
//
// Private header shared by src/cuda/collective_roce.cpp (host backend, CPU proxy, TCP / loopback control plane,
// libibverbs data plane), src/cuda/collective_roce_exact.cu (IEEE-strict `st_roce_*` GPU doorbell kernels) and the
// tests (tests/common/test_collective_roce.cpp, tests/property/prop_collective_roce.cu). Pure C++20: never includes
// <cuda_runtime.h> or <infiniband/verbs.h>, so it compiles in every translation unit and on non-IB / macOS hosts.
//
// ---- Data path (graph-capture safe) ---------------------------------------------------------------------------------
//  Pinned host-mapped staging (cudaHostAlloc Mapped|Portable): [DoorbellCtrl | stage_send | stage_recv]. Each stage
//  region is `staging_bytes` (<= 32 MiB) split into kRoceSlots = 4 slots of slot_bytes = staging_bytes / 4. A
//  collective of nbytes is chunked by slot_bytes; chunk c of a call gets seq = (dev_seq at call entry) + c + 1 and
//  slot = seq % kRoceSlots, and the GPU writes the descriptor cmd[slot] (seq, nbytes, op) before ringing req_seq = seq.
//  Sequence numbers are always derived ON DEVICE from DoorbellCtrl::dev_seq (never a kernel argument), so captured
//  CUDA graphs replay any number of times, freely mixed with eager calls.
//
//  Small payloads (nbytes <= kRoceFastMinBytes = 64 KiB, decode) and the STATOR_NO_V24_ROCE_FAST=1 rollback: ONE
//  single-CTA kernel per call (v23 path), synchronous per chunk:
//    stage -> ring seq -> spin ld.acquire.sys ack_seq >= seq (bounded, abort aware) -> dev_seq = seq -> combine.
//  Large payloads (> 64 KiB, prefill; v24): a launch pipeline with lookahead 1 (at most 2 chunks rung, unacked):
//    stage(0); for c in 0..N-1 { if c+1 < N: stage(c+1); wait_ack(c); combine(c) }
//      stage(c)   : st_roce_stage_multi_exact, <= 48 CTAs. seq = dev_seq + (c == 0 ? 1 : 2) (c >= 1 runs after
//                   wait_ack(c-2) and before wait_ack(c-1)). Every CTA stages its grid-stride share, fences
//                   (system), takes a device-memory atomic ticket; the LAST CTA re-checks the fault flags, resets the
//                   ticket, writes cmd[slot], fences and st.release.sys req_seq = seq.
//      wait_ack(c): st_roce_wait_ack_exact, 1 CTA / 1 warp. seq = dev_seq + 1; spins until ack_seq >= seq; dev_seq = seq.
//      combine(c) : st_roce_combine_{bf16,f32,gather_bf16,hc_write}_multi_exact, <= 48 CTAs. seq = dev_seq (slot of
//                   the chunk just acknowledged); skipped after a sticky GPU fault.
//  Only the 1-CTA kernels ever spin (both loopback ranks may share one GPU; a spinning multi-CTA grid could starve the
//  peer's kernels).
//  Fused res_norm (kRoceOpResNormBF16, Wave D lane D1) is always ONE chunk (host-validated: payload <= slot_bytes,
//  d_model <= 8192): <= 64 KiB -> st_roce_allreduce_bf16_res_norm_exact (1 CTA x 256), else stage_multi ->
//  wait_ack -> st_roce_combine_res_norm_multi_exact<<<rows, 256>>> (one CTA per row, never spins).
//  With fused MXF4 quantization (Wave G2a, RoceResNormMxf4Params): <= 64 KiB ->
//  st_roce_allreduce_bf16_res_norm_mxf4_exact<T><<<1 + rows_zero - rows, 256>>> (CTA 0 = the single spinning CTA,
//  CTAs >= 1 zero-fill one padded row each and never wait), else stage_multi -> wait_ack ->
//  st_roce_combine_res_norm_mxf4_multi_exact<T><<<rows + ceil((rows_zero - rows) / 32), 256>>> (CTA r < rows: row r,
//  r >= rows: 32 zero rows; Wave G10b). rows_zero = RoceResNormMxf4Params::rows_zero (0 -> rows_padded).
//  FP8 wire (Wave G2b, kRoceOpResNormFP8, one chunk of rows * fp8_row_wire_bytes(d) <= slot_bytes, host-validated):
//  rows > 1 or wire > 64 KiB (with a device ticket) -> st_roce_stage_fp8_multi_exact<<<fp8_stage_ctas(rows), 256>>>
//  (Wave G7a: <= 8 CTAs, CTA b quantizes the WHOLE rows b, b + grid, ... into stage_send and, when
//  RoceKernelParams::local_fp8 is set, into the device-memory mirror; ONE fence + ticket per CTA, the last CTA rings)
//  -> wait_ack -> st_roce_combine_res_norm_fp8_multi_exact<T><<<rows | rows + pad CTAs, 256>>> (own row from
//  local_fp8, else stage_send); else st_roce_allreduce_fp8_res_norm_exact<T><<<1 (+ rows_zero - rows), 256>>> (T = 0:
//  no MXF4).
//
// ---- Slot-reuse invariants (kRoceSlots = 4, lookahead 1 => kRoceMaxInFlight = 2) ---------------------------------------
//  R1 (GPU ring rule)  : a rank rings seq k only after its stream completed wait_ack(k-2) AND combine(k-2) (pipeline)
//                        or combine(k-1) (single-CTA path); in particular combine(k-4) finished long before.
//  R2 (peer stage_recv): the peer's proxy RDMA-writes seq k into OUR stage_recv[k % 4] only after the peer rang k
//                        => (R1) the peer finished wait_ack(k-2) => we delivered k-2 => we rang k-2 => (R1) our
//                        combine(k-4), the previous reader of slot k % 4, has completed. No overwrite mid-combine.
//  R3 (our stage_send) : the GPU overwrites stage_send[k % 4] (stage(k)) only after ack(k-2) (dev_seq <= ack_seq), so
//                        the NIC must have finished reading slot k % 4 for seq k-4 before ack(k-2) is published, i.e.
//                        ack(j) requires send_done >= j - (kRoceSlots - kRoceMaxInFlight) = j - 2, where send_done is
//                        the highest seq s such that every NON-inline send WR of every seq <= s completed (inline
//                        payloads are copied into the WQE at post time and never count).
//                        Legacy (STATOR_NO_ROCE_R3_PIPE=1, and the loopback plane): ack(j) waits for send_done >= j,
//                        i.e. the local send CQEs of j itself — a full local send-completion round trip (the peer's
//                        RC ACK) on EVERY ack.
//                        Pipelined (Wave G5c, IB plane default): ack(j) waits for send_done + kRoceR3PipeLag >= j
//                        (lag 1: one seq of margin over the tight bound 2). The send CQEs of j are then reaped while
//                        the GPU combines j and runs the next layer. RoceSendTracker (below) keeps a per-seq HCA mask
//                        for the <= kRoceR3PipeLag + 1 seqs with outstanding sends (send wr_id carries seq's low 32
//                        bits; a CQE is accepted only for an outstanding (seq, HCA)); every HCA with outstanding sends
//                        is polled even when the current seq's stripe plan does not use it. Teardown drains them
//                        (bounded) before the QPs are destroyed. barrier() / broadcast need no drain: they are
//                        TCP-only, and the NIC only ever reads communicator-owned staging, never user buffers.
//  R4 (descriptor)     : cmd[k % 4] is rewritten for seq k only after ack(k-2), i.e. after the proxy consumed cmd for
//                        k-4. The proxy validates cmd.seq == k and req_seq - ack_seq <= kRoceMaxInFlight.
//  R5 (proxy skew)     : the proxy is strictly sequential (post k, wait for the peer's k and the R3 send condition,
//                        ack k, then k+1), so a peer can be at most ONE seq ahead on the wire: per-HCA early-arrival
//                        counters for seq k+1 absorb any cross-HCA interleaving (1..4 HCAs) deterministically. The
//                        skew depends only on the recv gate (a peer posts k+1 only after it received our k), so the
//                        pipelined R3 leaves R5 unchanged.
//
// ---- Contract --------------------------------------------------------------------------------------------------------
//  * Both ranks issue the same sequence of collectives with identical counts / ops (like NCCL). One communicator
//    must not be used from two streams concurrently. (Ranks may disagree on STATOR_NO_V24_ROCE_FAST: both paths chunk
//    identically and obey R1, so the wire protocol is compatible.)
//  * Callers synchronize their streams before destroying a RoceCollective (the destructor raises `shutdown`, so an
//    in-flight kernel exits instead of hanging, but its output is then undefined).
//  * After a fault (GPU doorbell timeout, proxy / transport error) the communicator is dead: every later collective
//    returns an error and in-flight kernels skip their work.

#include "stator/collective.hpp"
#include "stator/types.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

namespace stator {

namespace roce {

inline constexpr uint32_t kRoceSlots           = 4;                    // staging slots (seq % kRoceSlots)
inline constexpr uint32_t kRoceMaxInFlight     = 2;                    // rung-but-unacked chunks (lookahead 1)
inline constexpr uint64_t kRoceDefaultStaging  = 16ULL << 20;          // 16 MiB per direction (4 x 4 MiB slots)
inline constexpr uint64_t kRoceMinStaging      = kRoceSlots * 4096ULL; // 16 KiB = 4 x 4 KiB slots
inline constexpr uint64_t kRoceMaxStaging      = 32ULL << 20;          // GB10 OOM safety cap (per direction / HCA)
inline constexpr uint64_t kRoceStagingQuantum  = kRoceSlots * 4096ULL; // slots stay 4 KiB multiples
inline constexpr uint64_t kRoceCtrlBytes       = 4096;                 // DoorbellCtrl page at the head of the block
inline constexpr uint64_t kRoceInlineMaxBytes  = 4096;                 // IBV_SEND_INLINE regime (<= 4 KiB, <= HW cap)
inline constexpr uint64_t kRoceStripeMinBytes  = 16384;                // multi-HCA striping only above 16 KiB
inline constexpr uint64_t kRoceStripeAlign     = 64;                   // stripe split granularity
inline constexpr uint32_t kRoceMaxHcas         = 4;
inline constexpr uint64_t kRoceFastMinBytes    = 64ULL << 10;          // > 64 KiB: v24 multi-CTA pipeline
inline constexpr uint32_t kRoceMaxCtas         = 48;                   // GB10 SM count: multi-CTA grid cap
inline constexpr uint64_t kRoceBytesPerCta     = 32ULL << 10;          // multi-CTA work granule (512 thr x 64 B)
// Wave G11: default CTA cap for the BF16 res_norm stage_multi launch (426 KiB across 4 CTAs x 512 thr = 13 uint4/thr,
// cutting per-CTA fence.sc.sys C2C drains from 13 to 4; GB10 sweep res_norm_bf16_R32_d6656_T1_rz64 graph: cap=48
// 325.7 us -> cap=8 300.5 us -> cap=4 290.4 us). Overridable at compile time via -DST_ROCE_BF16_STAGE_MAX_CTAS=N
// (define for both CXX and CUDA if overriding the host accessor too; CUDA-only overrides are also honored when no
// runtime env is set) and at runtime via STATOR_ROCE_BF16_STAGE_MAX_CTAS / STATOR_NO_ROCE_G11_STAGE_CAP=1.
#ifndef ST_ROCE_BF16_STAGE_MAX_CTAS
#  define ST_ROCE_BF16_STAGE_MAX_CTAS 4u
#endif
inline constexpr uint32_t kRoceBf16StageMaxCtas = ST_ROCE_BF16_STAGE_MAX_CTAS;
static_assert(kRoceBf16StageMaxCtas >= 1u && kRoceBf16StageMaxCtas <= kRoceMaxCtas,
              "ST_ROCE_BF16_STAGE_MAX_CTAS in [1, kRoceMaxCtas]");

static_assert((kRoceSlots & (kRoceSlots - 1)) == 0, "kRoceSlots must be a power of two (slot = seq & mask)");
static_assert(kRoceSlots >= 2 * kRoceMaxInFlight, "R2: slot reuse distance must cover the peer's ring lag");
static_assert(kRoceMinStaging % kRoceStagingQuantum == 0 && kRoceDefaultStaging % kRoceStagingQuantum == 0 &&
                  kRoceMaxStaging % kRoceStagingQuantum == 0,
              "staging bounds are quantum multiples");

// Collective op codes carried in RoceKernelParams::op and RoceCmd::op.
inline constexpr uint32_t kRoceOpSumBF16     = 1;
inline constexpr uint32_t kRoceOpSumF32      = 2;
inline constexpr uint32_t kRoceOpGatherBF16  = 3;
inline constexpr uint32_t kRoceOpHcWriteBF16 = 4;  // BF16 sum + fused Hyper-Connection write (wire == kRoceOpSumBF16)
inline constexpr uint32_t kRoceOpResNormBF16 = 5;  // BF16 sum + fused RMSNorm / res_add / next norm (wire == SumBF16)
inline constexpr uint32_t kRoceOpResNormFP8  = 6;  // Wave G2b: same fused tail, FP8 E4M3 group-128 wire (see below)
// Highest valid op code (the proxy range-checks cmd.op against [kRoceOpSumBF16, kRoceOpMax] and otherwise only moves
// cmd.nbytes opaque bytes: ops 4 / 5 carry a plain BF16 vector, op 6 rows * fp8_row_wire_bytes(d_model) bytes).
inline constexpr uint32_t kRoceOpMax         = kRoceOpResNormFP8;

// Fused res_norm geometry: one CTA of kRoceResNormThreads per row (== mg_rmsnorm_res_add_kernel's kNormThreads, so the
// thread-strided sum-of-squares order is identical), the whole row staged in a 16 KB BF16 shared buffer.
inline constexpr uint32_t kRoceResNormThreads = 256;
inline constexpr uint32_t kRoceResNormMaxDim  = 8192;

// Wave G2b FP8 wire (kRoceOpResNormFP8): per row [e4m3 codes, d | f32 group scales, d / 128 | zero pad to 16 B] with
// one scale per kRoceFp8Group elements (d % 128 == 0, host-validated). Codes and scales both start 16 B aligned.
inline constexpr uint32_t kRoceFp8Group = 128;
constexpr uint64_t fp8_row_wire_bytes(uint32_t d_model) noexcept {
    return (static_cast<uint64_t>(d_model) + (d_model >> 5) + 15u) & ~uint64_t{15};
}
static_assert(fp8_row_wire_bytes(6656) == 6864 && fp8_row_wire_bytes(128) == 144 && fp8_row_wire_bytes(8192) == 8448,
              "FP8 wire row = d + 4 * d / 128 rounded up to 16 B");

// A wire row's tail [d, wire_row) is `fp8_tail_words(ng)` 32-bit words (ng = d / 128 group scales + zero pad to 16 B).
constexpr uint32_t fp8_tail_words(uint32_t ng) noexcept { return (ng + 3u) & ~3u; }
static_assert(fp8_tail_words(6656 / 128) * 4 == fp8_row_wire_bytes(6656) - 6656 &&
                  fp8_tail_words(1) * 4 == fp8_row_wire_bytes(128) - 128 &&
                  fp8_tail_words(64) * 4 == fp8_row_wire_bytes(8192) - 8192,
              "tail words == (wire_row - d) / 4");

// Wave G7a: multi-CTA FP8 stage geometry. Every CTA's thread 0 executes a fence.sc.sys + device ticket before the last
// CTA rings, and those per-CTA .sys drains dominated the Wave G5c 2-CTAs-per-row map (R = 32: 64 CTAs, 38.4 us vs 21.1
// us at 31 CTAs). So the stage runs FEW CTAs, each owning WHOLE rows b, b + grid, b + 2 grid, ... (grid =
// fp8_stage_ctas(rows) = min(rows, max_ctas), every CTA >= 1 row; R = 32 at d = 6656: 8 CTAs x 4 rows = 27 KiB of wire
// per CTA, ~ the BF16 stage's 32 KiB granule). collective_roce_exact.cu passes ST_ROCE_FP8_STAGE_MAX_CTAS (compile-time
// A/B knob, default kRoceFp8StageCtas) as max_ctas.
inline constexpr uint32_t kRoceFp8StageCtas = 8;
constexpr uint32_t fp8_stage_ctas(uint32_t rows, uint32_t max_ctas = kRoceFp8StageCtas) noexcept {
    const uint32_t m = max_ctas == 0u ? 1u : (max_ctas > kRoceMaxCtas ? kRoceMaxCtas : max_ctas);
    return rows == 0u ? 1u : (rows < m ? rows : m);
}
static_assert(fp8_stage_ctas(32) == 8 && fp8_stage_ctas(31) == 8 && fp8_stage_ctas(2) == 2 && fp8_stage_ctas(1) == 1 &&
                  fp8_stage_ctas(64, 12) == 12 && fp8_stage_ctas(5, 12) == 5 &&
                  fp8_stage_ctas(100, 64) == kRoceMaxCtas && fp8_stage_ctas(7, 0) == 1,
              "FP8 stage grid = min(rows, max_ctas) clamped to [1, kRoceMaxCtas]");
constexpr bool is_res_norm_op(uint32_t op) noexcept { return op == kRoceOpResNormBF16 || op == kRoceOpResNormFP8; }

// DoorbellCtrl::fault_code values (set by the GPU together with the sticky fault_flag).
inline constexpr uint32_t kRoceFaultTimeout = 1;  // ack_seq did not arrive within the bounded timeout
inline constexpr uint32_t kRoceFaultAborted = 2;  // proxy abort_flag / host shutdown observed while waiting

// Per-slot doorbell command descriptor (GPU writes cmd[seq % kRoceSlots] with st.relaxed.sys before the req_seq release).
struct RoceCmd {
    uint64_t seq;         // sequence this descriptor belongs to (proxy checks == the seq it processes)
    uint64_t nbytes;      // payload bytes in stage_send[slot]
    uint32_t op;          // kRoceOp*
    uint32_t slot;        // seq % kRoceSlots
    uint32_t chunk_idx;   // chunk index within the current collective (diagnostics)
    uint32_t num_chunks;  // chunks of the current collective (diagnostics)
};
static_assert(sizeof(RoceCmd) == 32, "RoceCmd is 32 B");
static_assert(offsetof(RoceCmd, seq) == 0 && offsetof(RoceCmd, nbytes) == 8 && offsetof(RoceCmd, op) == 16 &&
                  offsetof(RoceCmd, slot) == 20 && offsetof(RoceCmd, chunk_idx) == 24 &&
                  offsetof(RoceCmd, num_chunks) == 28,
              "RoceCmd layout");

// Mapped doorbell shared by the GPU kernels (PTX ld.acquire.sys / st.release.sys) and the CPU proxy (__atomic_*).
// Every group lives on its own 128 B line so GPU-written and CPU-written fields never false-share.
struct alignas(128) DoorbellCtrl {
    // Line 0 — GPU -> proxy doorbell (written by the ringing thread, read by the proxy).
    uint64_t req_seq;                        // last rung chunk sequence (monotonic, st.release.sys)
    uint8_t  pad0[120];
    // Line 1 — per-slot command descriptors (GPU writes, proxy reads after acquiring req_seq).
    alignas(128) RoceCmd cmd[kRoceSlots];
    // Line 2 — proxy -> GPU completion.
    alignas(128) uint64_t ack_seq;
    uint8_t  pad2[120];
    // Line 3 — host control flags (host writes, GPU polls).
    alignas(128) uint32_t shutdown;          // destructor: in-flight kernels bail out
    uint32_t abort_flag;                     // proxy / transport failure
    uint8_t  pad3[120];
    // Line 4 — GPU-owned state (GPU writes, host reads for diagnostics).
    alignas(128) uint64_t dev_seq;           // last acknowledged sequence (every seq derivation starts here)
    uint64_t fault_seq;                      // sequence that faulted
    uint32_t fault_flag;                     // sticky: 1 after a GPU-side fault
    uint32_t fault_code;                     // kRoceFault*
    uint8_t  pad4[104];
};
static_assert(alignof(DoorbellCtrl) == 128, "DoorbellCtrl is cache-line (128 B) aligned");
static_assert(sizeof(DoorbellCtrl) == 640, "DoorbellCtrl is 5 x 128 B lines");
static_assert(sizeof(RoceCmd) * kRoceSlots == 128, "per-slot descriptors fill exactly one line");
static_assert(offsetof(DoorbellCtrl, req_seq) == 0, "doorbell line");
static_assert(offsetof(DoorbellCtrl, cmd) == 128, "descriptor line");
static_assert(offsetof(DoorbellCtrl, ack_seq) == 256, "ack line");
static_assert(offsetof(DoorbellCtrl, shutdown) == 384 && offsetof(DoorbellCtrl, abort_flag) == 388,
              "host control line");
static_assert(offsetof(DoorbellCtrl, dev_seq) == 512 && offsetof(DoorbellCtrl, fault_seq) == 520 &&
                  offsetof(DoorbellCtrl, fault_flag) == 528 && offsetof(DoorbellCtrl, fault_code) == 532,
              "GPU state line");
static_assert(kRoceCtrlBytes >= sizeof(DoorbellCtrl) && kRoceCtrlBytes % 128 == 0, "ctrl page holds the doorbell");

// Fused Hyper-Connection write (kRoceOpHcWriteBF16), strides resolved on the host (never 0):
//   y_red[i] = rank-0-first BF16 sum (written to dst[i] unless y_discard), r = i / d_model, d = i % d_model,
//   X[r * x_row_stride + s * d_model + d] = rA(X + rA(y_red * inj[r * inj_stride + s])) for s < hc_count
// with qw4_hc_write's exact arithmetic (__fmul_rn / __fadd_rn, RNE with NaN quieting).
struct RoceHcParams {
    uint16_t*       x            = nullptr;  // BF16 bits, updated in place
    const uint16_t* inj          = nullptr;  // BF16 bits
    uint32_t        d_model      = 0;
    uint32_t        hc_count     = 0;
    uint32_t        x_row_stride = 0;
    uint32_t        inj_stride   = 0;
    uint32_t        y_discard    = 0;        // 1: the reduced y is not written back
    uint32_t        reserved     = 0;
};

// Fused all-reduce + RMSNorm + res_add + next RMSNorm (kRoceOpResNormBF16). count == rows * d_model and the whole
// payload fits ONE staging slot (host-validated), so the collective is exactly one chunk. Per row r (one 256-thread CTA
// pass, bitwise == mg_rmsnorm_res_add_kernel on the unfused all_reduce_bf16 output):
//   y_red = rank-0-first BF16 sum (__float2bfloat16_rn), written to y unless y_discard
//   n     = rA(norm(y_red, post_w, post_eps, post_mode)); h = rA(h + n)
//   x_out = rA(norm(h, next_w, next_eps, next_mode))   (next_w != nullptr only)
// with norm(x) = x * inv [* w | * (1 + w)], inv = 1 / sqrt(ss / d + eps), rA = RNE with NaN quieting.
// kRoceOpResNormFP8 (Wave G2b) uses the same parameters (host-validated d_model % 128 == 0 and rows *
// fp8_row_wire_bytes(d_model) <= slot_bytes); only y_red changes: y_red = __float2bfloat16_rn(add.rn(dec(rank 0 row),
// dec(rank 1 row))) where dec decodes the FP8 wire row (each rank decodes its OWN staged row too).
struct RoceResNormParams {
    const uint16_t* post_w        = nullptr;  // BF16 [d_model]
    uint16_t*       h             = nullptr;  // BF16 [rows, d_model], updated in place
    const uint16_t* next_w        = nullptr;  // BF16 [d_model] or nullptr (then x_out == nullptr)
    uint16_t*       x_out         = nullptr;  // BF16 [rows, d_model] or nullptr
    uint32_t        rows          = 0;
    uint32_t        d_model       = 0;        // 1 .. kRoceResNormMaxDim
    float           post_eps      = 0.0f;
    float           next_eps      = 0.0f;
    uint32_t        post_centered = 0;        // 1: x * inv * (1 + w), 0: x * inv * w
    uint32_t        next_centered = 0;
    uint32_t        y_discard     = 0;        // 1: the reduced y is not written back
    uint32_t        reserved      = 0;
};

// Optional fused MXF4 quantization of the next-norm output (Wave G2a), passed ALONGSIDE RoceResNormParams to the
// dedicated st_roce_*_res_norm_mxf4_* kernels only (RoceKernelParams / RoceResNormParams and every legacy kernel are
// unchanged; kRoceOpResNormBF16 wire format unchanged). terms == 0: disabled. Host-validated
// (all_reduce_bf16_res_norm): terms in {1, 2}, next_w != nullptr (x_out may then be nullptr), d_model % 64 == 0,
// rows <= rows_padded, rows_padded % 128 == 0, q 16 B / s / row_scale 4 B aligned, q_row % 16 == 0,
// q_row >= T * d / 2, s_term >= rows_padded, s_kt >= T * s_term. Strides of s are in 32-bit WORDS (divided on the
// host: no device division).
// Per row r < rows (256-thread CTA, x = the BF16 next-norm row staged in SMEM), bitwise == a 1-pass T-term quantizer:
//   amax  = max over the row of |x| BF16 bit patterns (non-finite saturates to 0x7F80)
//   s_row = 2^e, e = max(-126, ceil(log2(amax)) - 10)    (0 for a zero row, qNaN + all-zero codes for a non-finite row)
//   per 16-element block, term t: xs = mul.rn(x, 2^-e) (term 0) or the exact fma.rn residual (term 1);
//     code = smallest UE4M3 >= div.rn(|xs| max, 6) in [2^-6, 448] (0 for an all-zero block); nibble =
//     cvt.rn.satfinite.e2m1(div.rn(xs, code value))
// Rows [rows, rows_zero) are exact zeros (q = 0, scale words 0, row_scale +0); rows [rows_zero, rows_padded) are never
// written (Wave G10b, CollectiveMxf4Out::rows_zero). rows_zero == 0 means rows_padded (legacy); else host-validated
// rows <= rows_zero <= rows_padded. launch_roce_collective resolves 0 -> rows_padded before any launcher / kernel.
struct RoceResNormMxf4Params {
    uint8_t*  q           = nullptr;  // E2M1 [rows_padded][q_row]
    uint32_t* s           = nullptr;  // UE4M3 words [d / 64][T][rows_padded] (slot-permuted rows)
    float*    row_scale   = nullptr;  // F32 [rows_padded]
    uint64_t  q_row       = 0;        // bytes
    uint64_t  s_term      = 0;        // WORDS between the terms of one k-tile
    uint64_t  s_kt        = 0;        // WORDS between k-tiles
    uint32_t  rows_padded = 0;
    uint32_t  terms       = 0;        // 0 (disabled), 1, 2
    uint32_t  rows_zero   = 0;        // zero-fill bound (0: rows_padded)
};

// Fixed kernel arguments (identical on every CUDA-graph replay; the sequence lives in DoorbellCtrl::dev_seq).
struct RoceKernelParams {
    const void*    src        = nullptr;  // local input (count elements)
    void*          dst        = nullptr;  // output (all-reduce: count elements, may == src; gather: 2 * count)
    uint64_t       count      = 0;        // elements contributed per rank
    uint8_t*       stage_send = nullptr;  // device-mapped stage_send base (kRoceSlots * slot_bytes)
    const uint8_t* stage_recv = nullptr;  // device-mapped stage_recv base
    DoorbellCtrl*  ctrl       = nullptr;  // device-mapped doorbell
    uint32_t*      ticket     = nullptr;  // device-memory last-CTA ticket (0 between launches); pipeline only
    // Wave G7a: device-memory (cudaMalloc, >= slot_bytes, 16 B aligned) mirror of this rank's own FP8 wire rows, or
    // nullptr. The multi-CTA FP8 stage writes every wire byte to stage_send AND here (row r at
    // local_fp8 + r * wire_row, no slot offset); the FP8 combine then decodes its own row from L2-resident device
    // memory instead of re-reading mapped stage_send. One buffer suffices: the FP8 res_norm is ONE chunk, so
    // stage(k) -> wait_ack(k) -> combine(k) -> the next FP8 call's stage are strictly stream ordered (the same
    // argument as the single `ticket`).
    uint8_t*       local_fp8  = nullptr;
    uint64_t       slot_bytes = 0;        // bytes per slot (multiple of 4096)
    uint64_t       timeout_ns = 0;        // bounded ack wait
    uint32_t       op         = 0;        // kRoceOp*
    int32_t        rank       = 0;        // 0 or 1
    uint32_t       fast       = 0;        // 1: v24 multi-CTA pipeline for payloads > kRoceFastMinBytes
    uint32_t       nchunks    = 0;        // ceil(count / chunk_elems): filled by launch_roce_collective on the host
                                          // (device code never performs a runtime 64-bit division: those compile to
                                          // an ABI subroutine call that forces a stack frame -> STACK != 0)
    // Wave G11: runtime CTA cap for the BF16 res_norm stage_multi launch (0 -> compile-time ST_ROCE_BF16_STAGE_MAX_CTAS,
    // clamped to [1, kRoceMaxCtas]). Cached once on RoceCollective::create() — never read from env on the hot path.
    uint32_t       bf16_stage_max_ctas = 0u;
    RoceHcParams   hc{};                  // kRoceOpHcWriteBF16 only (count = rows * d_model must be < 2^32)
};

// Element size of an op's SOURCE elements (F32: 4, BF16 / gather / hc_write / res_norm BF16 + FP8: 2). For
// kRoceOpResNormFP8 the wire payload is rows * fp8_row_wire_bytes(d_model) instead of count * 2.
constexpr uint64_t op_elem_bytes(uint32_t op) noexcept { return op == kRoceOpSumF32 ? 4u : 2u; }
// v24 path selection: multi-CTA pipeline iff fast mode is on and the per-rank payload exceeds 64 KiB.
constexpr bool use_pipeline(uint64_t nbytes, bool fast) noexcept { return fast && nbytes > kRoceFastMinBytes; }
// Grid size of a multi-CTA stage / combine over `nbytes`: ceil(nbytes / 32 KiB) clamped to [1, kRoceMaxCtas].
constexpr uint32_t pipeline_ctas(uint64_t nbytes) noexcept {
    const uint64_t g = (nbytes + kRoceBytesPerCta - 1) / kRoceBytesPerCta;
    return g == 0 ? 1u : (g > kRoceMaxCtas ? kRoceMaxCtas : static_cast<uint32_t>(g));
}
// Wave G11: grid size of the BF16 res_norm stage_multi launch: pipeline_ctas(nbytes) capped to max_ctas
// (0 -> kRoceBf16StageMaxCtas, clamped to [1, kRoceMaxCtas]).
constexpr uint32_t bf16_stage_ctas(uint64_t nbytes, uint32_t max_ctas = 0u) noexcept {
    const uint32_t raw = max_ctas == 0u ? kRoceBf16StageMaxCtas : max_ctas;
    const uint32_t cap = raw > kRoceMaxCtas ? kRoceMaxCtas : raw;
    const uint32_t g   = pipeline_ctas(nbytes);
    return g < cap ? g : cap;
}
static_assert(bf16_stage_ctas(425984, 48) == 13 && bf16_stage_ctas(425984, 8) == 8 &&
                  bf16_stage_ctas(425984, 1) == 1 && bf16_stage_ctas(425984, 99) == 13 &&
                  bf16_stage_ctas(65538, 8) == 3,
              "bf16_stage_ctas = min(pipeline_ctas(nbytes), clamp(max_ctas, 1, kRoceMaxCtas))");

// Launches the collective on `stream` (cudaStream_t): the single-CTA `st_roce_*_exact` kernel, or (p.fast and
// payload > 64 KiB) the multi-CTA pipeline. No sync / copy / allocation: CUDA-graph capturable. Defined in
// collective_roce_exact.cu (CUDA builds only). `mx` (res_norm ops only, nullptr or terms == 0: disabled) selects
// the fused MXF4 res_norm kernels; the caller guarantees a CC >= 12.0 device (the kernels trap below sm_120).
// kRoceOpResNormFP8 needs `rn` and a CC >= 8.9 device (e4m3 cvt; the kernels trap below sm_89).
Status launch_roce_collective(const RoceKernelParams& p, void* stream, const RoceResNormParams* rn = nullptr,
                              const RoceResNormMxf4Params* mx = nullptr);

// Forces every (lazily loaded) st_roce_* kernel — v23 single-CTA and v24 pipeline — to load now
// (cudaFuncGetAttributes). Called by RoceCollective::create before the rendezvous so no first-launch module load can
// ever happen while a peer kernel spins in the same context. Defined in collective_roce_exact.cu (CUDA builds only).
Status preload_roce_kernels();

// Test hook (STACK:0 LOCAL:0 audit): the maximum cudaFuncAttributes::localSizeBytes and ::sharedSizeBytes (static
// SMEM) over every st_roce_* kernel. Defined in collective_roce_exact.cu (CUDA builds only).
Status roce_kernel_attrs_for_test(uint64_t* max_local_bytes, uint64_t* max_static_smem_bytes);

// Extra knobs not carried by RoceConfig (create_roce uses options_from_env()).
struct RoceOptions {
    uint64_t staging_bytes      = kRoceDefaultStaging;  // per-direction region, kRoceSlots slots, <= 32 MiB
    uint32_t connect_timeout_ms = 120000;               // rendezvous (TCP accept / connect retry, loopback join)
    uint32_t op_timeout_ms      = 60000;                // GPU ack wait + proxy peer wait
    bool     stripe             = true;                 // multi-HCA striping (> 16 KiB)
    int      gid_index          = -1;                   // RoCEv2 GID index override (-1 = auto)
    // Wave G7a: allocate the device-memory FP8 local-row mirror (RoceKernelParams::local_fp8, slot_bytes). false (or
    // a failed cudaMalloc) keeps the stage_send fallback; the wire bytes and both ranks' outputs are identical either
    // way, so ranks may disagree (tests run one rank with and one without). Not read from the environment.
    bool     fp8_local_dev      = true;
};

// ---- Env / pure helpers (unit-tested) -------------------------------------------------------------------------------
// Env flag is "set" when present, non-empty and not "0".
bool env_flag_set(const char* name) noexcept;
// Live rollback: STATOR_NO_V23_ROCE=1 disables the backend (create_roce -> Unsupported).
bool roce_v23_enabled() noexcept;
// STATOR_NO_V23_ROCE_STRIPE=1 forces the single-HCA data path.
bool roce_stripe_enabled() noexcept;
// Live rollback (re-read on every collective call, never cached): STATOR_NO_V24_ROCE_FAST=1 restores the v23 1-CTA
// synchronous kernel for every payload size and makes all_reduce_bf16_hc_write return Unsupported.
bool roce_v24_fast_enabled() noexcept;
// Live rollback (re-read on every call): STATOR_NO_MG_ROCE_FUSE=1 makes all_reduce_bf16_res_norm return Unsupported
// (callers fall back to all_reduce_bf16 + the unfused norm / res_add kernel). STATOR_NO_V24_ROCE_FAST=1 does too.
bool roce_mg_fuse_enabled() noexcept;
// Wave G5c rollback, read ONCE at create: STATOR_NO_ROCE_R3_PIPE=1 restores the legacy R3 ack gate (ack(j) waits for
// the local send CQEs of j itself). Default: pipelined R3 on the IB plane (the loopback plane has no send CQEs).
bool roce_r3_pipe_enabled() noexcept;
// Wave G9b rollback, read ONCE at create: STATOR_NO_ROCE_RDMA_CTL=1 keeps the small control exchanges (barrier,
// broadcast_bytes, exchange_host_bytes with both payloads <= kRoceCtlSmallMax) on TCP instead of the dedicated RC
// control QP on HCA 0. Either rank opting out (or failing to build / connect its control QP) keeps BOTH on TCP.
bool roce_rdma_ctl_enabled() noexcept;
// Wave G11, read ONCE at create and cached on RoceCollective:
//   STATOR_NO_ROCE_G11_STAGE_CAP=1     -> kRoceMaxCtas (48, uncapped baseline rollback)
//   STATOR_ROCE_BF16_STAGE_MAX_CTAS=N  -> N clamped to [1, kRoceMaxCtas] (zero-rebuild A/B sweep knob)
//   otherwise                          -> kRoceBf16StageMaxCtas (compile-time ST_ROCE_BF16_STAGE_MAX_CTAS, default 4)
uint32_t roce_bf16_stage_max_ctas_from_env() noexcept;
// Defaults overridden by STATOR_ROCE_STAGING_BYTES, STATOR_ROCE_TIMEOUT_MS, STATOR_ROCE_CONNECT_TIMEOUT_MS,
// STATOR_ROCE_GID_INDEX and STATOR_NO_V23_ROCE_STRIPE.
RoceOptions options_from_env();
// "a,b,..." -> {"a","b",...} (whitespace trimmed). 1..kRoceMaxHcas unique non-empty names, else InvalidArgument.
Status parse_hca_list(std::string_view list, std::vector<std::string>* out);
// Port-1 fallback of a port-0 HCA name ("rocep1s0f0" -> "rocep1s0f1"); empty when there is none.
std::string fallback_hca_name(std::string_view name);
// Validates RoceConfig + RoceOptions (world_size == 2, rank, port, master_addr, staging bounds, timeouts, HCAs).
Status validate_config(const RoceConfig& cfg, const RoceOptions& opt);

struct StripePlan {
    uint32_t parts              = 0;   // 0 (nothing to send) or 1..kRoceMaxHcas (HCA 0 .. parts-1)
    uint64_t len[kRoceMaxHcas]  = {};  // bytes per part; part p starts at len[0] + ... + len[p-1]
};
// <= 16 KiB (or 1 HCA / striping off): single HCA 0. Otherwise parts = min(num_hcas, 4) and every part but the last
// gets (nbytes / parts) & ~63 bytes, the last part the rest (64 B aligned offsets, remainder on the last HCA).
StripePlan plan_stripes(uint64_t nbytes, uint32_t num_hcas, bool stripe_enabled) noexcept;
// IBV_SEND_INLINE iff nbytes <= 4 KiB and nbytes <= the QP's actual max_inline_data.
bool use_inline(uint64_t nbytes, uint32_t max_inline_data) noexcept;

// ---- Wave G5c: pipelined R3 (see "Slot-reuse invariants" above) ------------------------------------------------------
// Pipelined ack gate: ack(j) once send_done + kRoceR3PipeLag >= j. The tight bound is kRoceSlots - kRoceMaxInFlight
// (= 2: after ack(j) the GPU may stage j + 2 into the slot last sent as j - 2); lag 1 keeps one seq of margin.
inline constexpr uint32_t kRoceR3PipeLag = 1;
static_assert(kRoceR3PipeLag + kRoceMaxInFlight <= kRoceSlots, "R3 pipe: slot k % 4 send-complete before stage(k + 4)");
static_assert(kRoceR3PipeLag + 1 <= kRoceSlots, "R3 pipe: outstanding send seqs fit the tracker ring");

// ---- Wave G9b: RDMA control QP (IB plane) -----------------------------------------------------------------------------
// Each small control exchange (seq = 1, 2, ... per communicator, identical on both ranks because both route a matched
// call the same way) is ONE signaled IBV_WR_RDMA_WRITE of the first kRoceCtlWriteBytes of the local send slot
// [seq % 2] into the peer's recv slot [seq % 2]; the receiver spins on the slot's tail_seq (the last 8 B of the write),
// then re-checks head_seq and the frame header (magic / tag / aux / bytes, exactly as TCP does). Every call reaps its
// own send CQE before returning. Slot reuse (seq k overwrites the slot of seq k - 2):
//   * local send slot: the send CQE of k - 2 was reaped inside call k - 2.
//   * peer recv slot:  call k - 1 only returned after the peer's write of k - 1 landed, which the peer posts only after
//                      it returned from k - 2 (i.e. after it copied the k - 2 payload out of that slot).
// The fixed tail offset makes the receiver independent of the payload size (a peer frame of the wrong size still
// completes, then fails the header check instead of hanging).
inline constexpr uint32_t kRoceCtlSlots    = 2;
inline constexpr uint64_t kRoceCtlSmallMax = 4096;  // payload cap per direction (== the TCP single-packet path)
static_assert((kRoceCtlSlots & (kRoceCtlSlots - 1)) == 0, "ctl slot = seq & (kRoceCtlSlots - 1)");

struct alignas(64) RoceCtlSlot {
    uint64_t head_seq;                    // first 8 B of the write
    uint32_t magic;
    uint32_t tag;
    uint64_t aux;
    uint64_t bytes;
    uint8_t  payload[kRoceCtlSmallMax];
    uint64_t tail_seq;                    // last 8 B of the write: completion sentinel
};
inline constexpr uint64_t kRoceCtlWriteBytes = offsetof(RoceCtlSlot, tail_seq) + sizeof(uint64_t);
static_assert(offsetof(RoceCtlSlot, head_seq) == 0 && offsetof(RoceCtlSlot, magic) == 8 &&
                  offsetof(RoceCtlSlot, tag) == 12 && offsetof(RoceCtlSlot, aux) == 16 &&
                  offsetof(RoceCtlSlot, bytes) == 24 && offsetof(RoceCtlSlot, payload) == 32 &&
                  offsetof(RoceCtlSlot, tail_seq) == 4128,
              "RoceCtlSlot wire layout");
static_assert(kRoceCtlWriteBytes == 4136 && sizeof(RoceCtlSlot) == 4160 && alignof(RoceCtlSlot) == 64 &&
                  sizeof(RoceCtlSlot) % 64 == 0 && offsetof(RoceCtlSlot, tail_seq) % 8 == 0,
              "RoceCtlSlot: 65 cache lines, 8 B-aligned sentinels");
// A matched call has (send, recv) on one rank == (recv, send) on the other, so this predicate routes it identically.
constexpr bool rdma_ctl_eligible(uint64_t send_bytes, uint64_t recv_bytes) noexcept {
    return send_bytes <= kRoceCtlSmallMax && recv_bytes <= kRoceCtlSmallMax;
}

// Per-seq outstanding NON-inline send WRs, one bit per HCA (each seq posts at most one WR per HCA), for the seqs
// (done, posted] (<= kRoceSlots of them, ring index seq % kRoceSlots). Proxy-thread only; pure (unit-tested). Usage per
// seq: begin(seq) -> add(hca) after each non-inline post -> seal(); complete(wseq, hca) per signaled non-inline send CQE
// (wseq = the low 32 bits carried in wr_id, unambiguous inside a <= 4-seq window across the 2^32 wrap). The open seq is
// never retired before seal(), so a CQE that arrives between two of its posts cannot release it early.
class RoceSendTracker {
public:
    // Every seq <= seq has no outstanding send (proxy start: seq = ack_seq).
    void reset(uint64_t seq) noexcept {
        posted_ = seq;
        done_   = seq;
        open_   = false;
        for (uint32_t& m : mask_) m = 0;
    }
    // Opens seq (== posted + 1, nothing open, ring entry free: seq - kRoceSlots <= done). false: protocol error.
    bool begin(uint64_t seq) noexcept {
        if (open_ || seq != posted_ + 1 || seq - done_ > kRoceSlots) return false;
        mask_[seq % kRoceSlots] = 0;
        posted_                 = seq;
        open_                   = true;
        return true;
    }
    // A non-inline WR of the open seq was posted on `hca`. false: nothing open, bad HCA or a second WR on that HCA.
    bool add(uint32_t hca) noexcept {
        if (!open_ || hca >= kRoceMaxHcas) return false;
        uint32_t& m = mask_[posted_ % kRoceSlots];
        if ((m >> hca) & 1u) return false;
        m |= 1u << hca;
        return true;
    }
    // Every WR of the open seq is posted.
    void seal() noexcept {
        open_ = false;
        advance();
    }
    // Signaled non-inline send CQE of the seq with low 32 bits `wseq` on `hca`. false: no such outstanding (seq, hca)
    // (stale, duplicate or foreign completion).
    bool complete(uint32_t wseq, uint32_t hca) noexcept {
        const uint32_t d = wseq - static_cast<uint32_t>(done_);  // 1 .. posted - done for an outstanding seq
        if (d == 0 || d > posted_ - done_ || hca >= kRoceMaxHcas) return false;
        uint32_t& m = mask_[(done_ + d) % kRoceSlots];
        if (((m >> hca) & 1u) == 0) return false;
        m &= ~(1u << hca);
        advance();
        return true;
    }
    // R3 ack gate (lag 0: legacy, the seq's own sends; kRoceR3PipeLag: pipelined). Never underflows.
    bool     ack_ready(uint64_t seq, uint32_t lag) const noexcept { return done_ + lag >= seq; }
    bool     settled() const noexcept { return !open_ && done_ == posted_; }
    uint64_t send_done() const noexcept { return done_; }
    uint64_t posted() const noexcept { return posted_; }
    // HCAs that still owe a send CQE (they must be polled even when the current seq's stripe plan skips them).
    uint32_t busy_hcas() const noexcept {
        uint32_t b = 0;
        for (uint64_t s = done_ + 1; s <= posted_; ++s) b |= mask_[s % kRoceSlots];
        return b;
    }

private:
    void advance() noexcept {
        while (done_ < posted_ && !(open_ && done_ + 1 == posted_) && mask_[(done_ + 1) % kRoceSlots] == 0) ++done_;
    }
    uint64_t posted_ = 0;
    uint64_t done_   = 0;
    uint32_t mask_[kRoceSlots] = {};
    bool     open_   = false;
};
// IPv4-mapped GID (::ffff:a.b.c.d) -> host-order IPv4; false otherwise.
bool gid_ipv4(const uint8_t raw[16], uint32_t* ipv4_host_order) noexcept;
// GID preference: 3 = RoCEv2 IPv4 on the 10.100.154/155.x direct cable, 2 = RoCEv2 IPv4, 1 = RoCEv2 other,
// 0 = unusable (zero GID or not RoCEv2).
int gid_score(const uint8_t raw[16], bool is_rocev2) noexcept;

// ---- RDMA bootstrap security & WireExchange validation (pure C++20, tested without IB) ------------------------------
inline constexpr uint32_t kRoceWireMagic     = 0x53545243u;  // "STRC"
inline constexpr uint16_t kRoceWireVersion   = 2u;
inline constexpr uint64_t kRoceRecvAddrAlign = 4096u;        // staging / control MR page alignment
inline constexpr uint32_t kRoceMtuMin        = 1u;           // IBV_MTU_256
inline constexpr uint32_t kRoceMtuMax        = 5u;           // IBV_MTU_4096

// Fixed-layout QP/MR bootstrap metadata exchanged over the control channel. Validated strictly on ALL connections
// before transitioning any QP to RTR/RTS.
struct WireExchange {
    uint32_t magic     = 0;
    uint16_t version   = 0;
    uint16_t rank      = 0;
    uint16_t tp_size   = 0;
    uint16_t lid       = 0;
    uint32_t qpn       = 0;
    uint32_t psn       = 0;
    uint32_t rkey      = 0;
    uint32_t mtu       = 0;  // ibv_mtu enum value in [1, 5]
    uint32_t flags     = 0;  // reserved (must be 0)
    uint8_t  gid[16]   = {};
    uint64_t recv_addr = 0;
};
static_assert(sizeof(WireExchange) == 56 && std::is_trivially_copyable_v<WireExchange>,
              "WireExchange wire layout");

// Strictly validates every field of a peer's WireExchange before QP RTR/RTS transition.
Status validate_wire_exchange(const WireExchange& w, int expected_peer_rank, int expected_tp_size = 2,
                              bool require_gid = true);

// Parses dotted-quad IPv4 to host byte order (rejects empty / trailing garbage / non-IPv4).
bool parse_ipv4_host_order(std::string_view ip, uint32_t* out_host_order) noexcept;
// True iff expected_ip is empty (allow any) or parses as an IPv4 address equal to actual_ipv4_host_order.
bool peer_ipv4_matches(std::string_view expected_ip, uint32_t actual_ipv4_host_order) noexcept;

// Resolves effective RoCE auth key: cfg_token if non-empty, else STATOR_ROCE_AUTH_KEY environment variable.
std::string resolve_auth_key(std::string_view cfg_token);
// Resolves bind_ip, peer_ip, and auth_token with STATOR_ROCE_BIND_IP / STATOR_ROCE_PEER_IP / STATOR_ROCE_AUTH_KEY
// environment fallbacks (explicit config fields always take precedence over env).
RoceConfig resolve_roce_config(const RoceConfig& cfg);

inline constexpr uint32_t kRoceDefaultHandshakeTimeoutMs = 2000u;

// Keyed BLAKE3 challenge-nonce MAC (HMAC-BLAKE3-256 with domain separation, binding both ranks and both 32 B nonces).
Hash256 compute_roce_auth_mac(std::string_view key, int sender_rank, int receiver_rank,
                              const uint8_t sender_nonce[32], const uint8_t receiver_nonce[32]) noexcept;
// Constant-time 32-byte digest comparison.
bool constant_time_hash_eq(const Hash256& a, const Hash256& b) noexcept;

// ---- TCP control plane (rendezvous, broadcast, barrier). Plain POSIX: always compiled, testable without IB. ------
// Framed full-duplex exchange (poll-driven, EINTR / partial send-recv safe, SIGPIPE-free): both sides send
// {magic, tag, aux, payload_bytes} + payload and receive the peer's frame. Mismatched tag / aux / size -> error and
// the connection is closed (the stream is desynchronized).
class TcpControl {
public:
    TcpControl() = default;
    ~TcpControl();
    TcpControl(const TcpControl&) = delete;
    TcpControl& operator=(const TcpControl&) = delete;

    // Rank 0: bind bind_ip:port (or INADDR_ANY:port when bind_ip is empty) with SO_REUSEADDR and listen.
    Status listen_on(uint16_t port, uint16_t* bound_port = nullptr, const std::string& bind_ip = {});
    // Rank 0: accept a single peer (bounded); if expected_peer_ip is non-empty, rejects mismatched peers and keeps
    // listening until timeout. Leaves listen_fd_ open so callers (e.g. rendezvous) can close ONLY fd_ on failed
    // auth/handshake and keep listening until a valid peer authenticates.
    Status accept_peer(uint32_t timeout_ms, const std::string& expected_peer_ip = {});
    // Rank 1: bounded connect retry loop (startup order independent).
    Status connect_peer(const std::string& host, uint16_t port, uint32_t timeout_ms);
    // listen+accept (rank 0) or connect (rank 1), HELLO handshake validating peer rank, plus mutual BLAKE3
    // challenge-nonce authentication when auth_key is non-empty. On rank 0, keeps listen_fd_ open across failed
    // handshakes/auth/slowloris (bounded by per_peer_handshake_ms) and closes listen_fd_ ONLY after success.
    Status rendezvous(int rank, const std::string& host, uint16_t port, uint32_t timeout_ms,
                      const std::string& bind_ip = {}, const std::string& expected_peer_ip = {},
                      const std::string& auth_key = {},
                      uint32_t per_peer_handshake_ms = kRoceDefaultHandshakeTimeoutMs);

    Status sendrecv(uint32_t tag, uint64_t aux, const void* send_buf, uint64_t send_bytes, void* recv_buf,
                    uint64_t recv_bytes, uint32_t timeout_ms);
    Status barrier(uint32_t timeout_ms);
    Status broadcast(int my_rank, int root, void* buf, uint64_t bytes, uint32_t timeout_ms);

    void close() noexcept;
    bool connected() const noexcept { return fd_ >= 0; }
    // Non-blocking probe (poll with 0 timeout): true when the socket is closed locally or is readable / hung up /
    // in error. Never consumes data. While an RDMA control exchange still waits for the peer's frame, the peer cannot
    // have sent anything on TCP yet, so any of these means it left (process exit, or its teardown Bye) — the RDMA wait
    // then fails fast instead of timing out.
    bool peer_signaled() const noexcept;

private:
    void   close_peer_fd() noexcept;
    void   close_listener() noexcept;
    Status handshake_peer(int rank, const std::string& auth_key, uint32_t handshake_timeout_ms);
    Status duplex(const uint8_t* sbuf, uint64_t sbytes, uint8_t* rbuf, uint64_t rbytes, uint32_t timeout_ms);
    // send_bytes, recv_bytes <= 4096: ONE coalesced [header | payload] packet out, the peer's frame staged on the stack
    // and validated as soon as its 24 B header arrived (same wire bytes / errors as the two-step path).
    Status sendrecv_small(uint32_t tag, uint64_t aux, const void* send_buf, uint64_t send_bytes, void* recv_buf,
                          uint64_t recv_bytes, uint32_t timeout_ms);

    int        fd_        = -1;
    int        listen_fd_ = -1;
    std::mutex mu_;
};

} // namespace roce

// TP=2 collective backend. Constructed through CollectiveBackend::create_roce (env options) or
// RoceCollective::create (explicit options, used by tests / benchmarks).
class RoceCollective final : public CollectiveBackend {
public:
    static Status create(const RoceConfig& cfg, const roce::RoceOptions& opt, std::unique_ptr<RoceCollective>* out);
    ~RoceCollective() override;

    int  rank() const noexcept override;
    int  world_size() const noexcept override { return 2; }
    bool is_distributed() const noexcept override { return true; }

    Status all_reduce_bf16(const BufferView& buf, size_t count, CudaStream& stream) override;
    // Fused in-place BF16 all-reduce of y [rows, d_model] (y_stride 0 or d_model) + Hyper-Connection write, bitwise
    // identical to all_reduce_bf16(y, rows * d_model) followed by qw4_hc_write. Unsupported under
    // STATOR_NO_V24_ROCE_FAST=1 (callers fall back to the unfused pair). rows == 0 or d_model == 0: no-op.
    Status all_reduce_bf16_hc_write(const BufferView& y, const CollectiveHcWrite& hc, CudaStream& stream) override;
    // Fused in-place BF16 all-reduce of y [rows, d_model] + post RMSNorm + res_add into h_inout + optional next RMSNorm
    // into x_out (Wave D lane D1), bitwise identical to all_reduce_bf16(y, rows * d_model) followed by
    // mg_centered_rmsnorm_res_add_exact. One collective chunk (seq advances by exactly 1). Unsupported under
    // STATOR_NO_MG_ROCE_FUSE=1 / STATOR_NO_V24_ROCE_FAST=1, for d_model > 8192 or rows * d_model * 2 > slot_bytes()
    // (callers fall back to the unfused pair). rows == 0 or d_model == 0: no-op.
    // Optional rn.mxf4 (Wave G2a): the next-norm output is also quantized to MXF4 (T = 1 / 2) in the same kernel (rows
    // [rows, rows_zero) zero-filled, rows_zero 0 -> rows_padded), x_out optional; Unsupported on host-fallback builds
    // and CC < 12.0 devices.
    // Optional rn.fp8_ar (Wave G2b): lossy FP8 E4M3 group-128 wire (kRoceOpResNormFP8, ~51.6 % of the BF16 bytes; the
    // slot-fit check is rows * fp8_row_wire_bytes(d_model) <= slot_bytes() instead of rows * d_model * 2);
    // Unsupported for d_model % 128 != 0, a wire payload above one slot, host-fallback builds and CC < 8.9 devices
    // (callers retry with fp8_ar = false).
    Status all_reduce_bf16_res_norm(const BufferView& y, const CollectiveResNorm& rn, CudaStream& stream) override;
    Status all_reduce_f32(const BufferView& buf, size_t count, CudaStream& stream) override;
    Status all_gather_bf16(const BufferView& send_buf, const BufferView& recv_buf, size_t send_count,
                           CudaStream& stream) override;
    Status broadcast_bytes(void* buf, size_t bytes) override;  // root = rank 0
    Status barrier() override;
    // ONE control round trip (TCP / loopback bus, tag "EXCH"): send send_bytes, receive exactly recv_bytes (asymmetric
    // sizes allowed; the frame aux = send_bytes + recv_bytes is symmetric, the peer's frame size is checked against
    // recv_bytes => a disagreement fails on both ranks).
    Status exchange_host_bytes(const void* send_buf, size_t send_bytes, void* recv_buf, size_t recv_bytes) override;

    // ---- Extensions (not part of the CollectiveBackend contract) ----
    // Out-of-place (or in-place when send == recv) sum all-reduce; dtype F32 or BF16.
    Status all_reduce(const BufferView& send_buf, const BufferView& recv_buf, size_t count, DType dtype,
                      CudaStream& stream);
    // Broadcast from an arbitrary root (0 or 1).
    Status broadcast_from(void* buf, size_t bytes, int root);

    bool                     loopback() const noexcept;
    uint32_t                 num_hcas() const noexcept;        // active HCAs (0 for loopback)
    std::vector<std::string> hca_names() const;
    uint64_t                 slot_bytes() const noexcept;
    uint64_t                 completed_seq() const noexcept;   // proxy ack_seq (chunks completed)
    bool                     gpu_ready() const noexcept;       // mapped staging available to the GPU
    bool                     healthy() const noexcept;         // no proxy / GPU fault recorded
    bool                     r3_pipe() const noexcept;         // Wave G5c pipelined R3 active (IB plane, no rollback)
    bool                     fp8_local_dev() const noexcept;   // Wave G7a device FP8 local-row mirror allocated
    uint32_t                 bf16_stage_max_ctas() const noexcept;  // Wave G11 cached BF16 res_norm stage CTA cap
    std::string              last_error() const;

    struct Impl;

private:
    explicit RoceCollective(std::unique_ptr<Impl> impl);
    Status submit(uint32_t op, const BufferView& src, const BufferView& dst, size_t count, CudaStream& stream,
                  const roce::RoceHcParams* hc = nullptr, const roce::RoceResNormParams* rn = nullptr,
                  const roce::RoceResNormMxf4Params* mx = nullptr);

    std::unique_ptr<Impl> impl_;
};

} // namespace stator
