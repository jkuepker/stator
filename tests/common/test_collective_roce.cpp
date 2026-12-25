// tests/common/test_collective_roce.cpp — unit tests for the TP=2 RoceCollective (src/cuda/collective_roce.*).
//
// Sections 1-6 never touch a GPU and always run: pure helpers (HCA list parsing 1..4 HCAs / fallback, 1..4-way stripe
// plan, v24 pipeline thresholds / grid sizing, DoorbellCtrl layout static_asserts, inline threshold, RoCEv2 GID
// scoring, env rollback flags incl. live STATOR_NO_V24_ROCE_FAST toggling), RoceConfig / RoceOptions validation
// (16 KiB staging quantum), the non-IB `Unsupported` contract, the TCP control plane on 127.0.0.1 (rendezvous,
// barrier, broadcast, full-duplex exchange, mismatch and timeout handling; Wave G8a coalesced <= 4 KiB frames across
// the 4096 / 4097 boundary, asymmetric sizes, back-to-back random frames and their tag / aux / size / timeout errors),
// the in-process loopback bus (two threads: barrier, broadcast_bytes root 0 / root 1 over 0 B .. 1 MiB, Wave G8a
// exchange_host_bytes symmetric / asymmetric 0 B .. 64 KiB + size disagreement + NullCollective self exchange,
// teardown, port reuse, duplicate-rank / timeout / staging-mismatch errors) and the all_reduce_bf16_hc_write argument
// contract. Without a device the staging falls back
// to plain host memory, so the loopback control plane is still exercised.
// Section 7 runs GPU all_reduce / all_gather sanity (multi-chunk, in-place and out-of-place) and section 8 the v24
// suite (fused hc_write bitwise == all_reduce_bf16 + qw4_hc_write reference for hc_count 1..4, odd / padded shapes,
// y_discard, rows 0..40, single-CTA <= 64 KiB and multi-CTA pipeline > 64 KiB with up to 49 chunks on a 4-slot ring;
// STATOR_NO_V24_ROCE_FAST=1 rollback bitwise parity) when a CudaDevice is available; otherwise the binary exits 77
// after the host sections passed. Section 10 (Wave D lane D1) checks the fused all_reduce_bf16_res_norm bitwise against
// all_reduce_bf16 + a host replica of mg_rmsnorm_res_add_kernel (GPU; host-fallback builds run 10h over host memory),
// and its STATOR_NO_MG_ROCE_FUSE / STATOR_NO_V24_ROCE_FAST rollbacks; section 6 covers its argument contract.
// Section 10b (Wave G2a) checks the optional fused MXF4 quantization (T = 1 / 2, x_out written / empty / discarded,
// padded rows [rows, rows_padded) zero, stride padding untouched, NaN / zero rows) bitwise against the unfused
// res_norm + a host MXF4 quantizer replica (skipped when the device reports Unsupported, CC < 12.0); section 6 covers
// the MXF4 argument contract (InvalidArgument before the Unsupported capability gate). Wave G10b: rows_zero cases
// (R 32 / rows_zero 64 = the Muse-Glimmer verify shape, rows_zero = rows, 33 / 96 padded rows, single launch) check
// rows [rows, rows_zero) zero and [rows_zero, rows_padded) untouched; section 6 rejects rows_zero outside
// {0} u [rows, rows_padded].
// Section 10c (Wave G2b) checks the FP8 E4M3 group-128 wire (fp8_ar, T = 0 / 1 / 2, x_out written / empty / discarded,
// single CTA + pipeline, FP8-only slot fit, NaN / Inf / zero rows) bitwise against a host FP8 encode / decode replica
// feeding the BF16 fused res_norm, plus per-element error bounds and tensor cosine >= 0.999 vs the exact sum; section 6
// covers the fp8_ar argument / fit contract (d_model % 128, wire > slot -> Unsupported).
// Sections 1b / 1c (host only): the Wave G7a few-CTA FP8 stage geometry (fp8_stage_ctas grid, strided whole-row map:
// every row owned by exactly one CTA, every CTA >= 1 row; whole-row chunk map for every d % 128 == 0 up to 8192: each
// 16 B wire unit written once, no un-gathered s_tail word reaches the wire) and the Wave G5c pipelined-R3
// RoceSendTracker (out-of-order CQEs across HCAs / seqs, open-seq protection, window, 2^32 wrap, plus a randomized
// proxy / NIC / GPU model check that no slot is re-staged while its previous seq's RDMA send is in flight, for lag
// 0 / 1 / 2); STATOR_NO_ROCE_R3_PIPE parsing and r3_pipe() == false on loopback. Section 1d (host only): the Wave G9b
// RDMA control slot ring (RoceCtlSlot layout, randomized two-rank slot-reuse model, write image), with
// STATOR_NO_ROCE_RDMA_CTL parsing in section 1 and the TcpControl::peer_signaled liveness probe in section 3.

#include "cuda/collective_roce.hpp"
#include "cuda/cuda_internal.hpp"
#include "stator/collective.hpp"
#include "stator/cuda_ctx.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <string>
#include <thread>
#include <vector>

#include <stdlib.h>  // setenv / unsetenv

using namespace stator;

#define CHECK(cond)                                                                    \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond);    \
            std::abort();                                                              \
        }                                                                              \
    } while (0)

#define CHECK_OK(expr)                                                                          \
    do {                                                                                        \
        const Status st__ = (expr);                                                             \
        if (!st__.ok()) {                                                                       \
            std::fprintf(stderr, "[FAIL] %s:%d: %s -> %s\n", __FILE__, __LINE__, #expr,         \
                         st__.message.c_str());                                                 \
            std::abort();                                                                       \
        }                                                                                       \
    } while (0)

namespace {

constexpr uint64_t kKiB = 1024;
constexpr uint64_t kMiB = 1024 * 1024;

// ---- v24 layout / geometry proofs (DoorbellCtrl is shared by GPU PTX, the CPU proxy and the host emulation) ----
static_assert(sizeof(roce::DoorbellCtrl) == 640 && alignof(roce::DoorbellCtrl) == 128, "5 x 128 B lines");
static_assert(offsetof(roce::DoorbellCtrl, req_seq) == 0 && offsetof(roce::DoorbellCtrl, cmd) == 128 &&
                  offsetof(roce::DoorbellCtrl, ack_seq) == 256 && offsetof(roce::DoorbellCtrl, shutdown) == 384 &&
                  offsetof(roce::DoorbellCtrl, abort_flag) == 388 && offsetof(roce::DoorbellCtrl, dev_seq) == 512 &&
                  offsetof(roce::DoorbellCtrl, fault_seq) == 520 && offsetof(roce::DoorbellCtrl, fault_flag) == 528 &&
                  offsetof(roce::DoorbellCtrl, fault_code) == 532,
              "DoorbellCtrl field offsets");
static_assert(offsetof(roce::DoorbellCtrl, cmd) % 128 == 0 && offsetof(roce::DoorbellCtrl, ack_seq) % 128 == 0 &&
                  offsetof(roce::DoorbellCtrl, shutdown) % 128 == 0 && offsetof(roce::DoorbellCtrl, dev_seq) % 128 == 0,
              "GPU-written and CPU-written groups never share a 128 B line");
static_assert(sizeof(roce::RoceCmd) == 32 && sizeof(roce::RoceCmd) * roce::kRoceSlots == 128, "one descriptor line");
static_assert(roce::kRoceSlots == 4 && roce::kRoceMaxInFlight == 2 && roce::kRoceSlots >= 2 * roce::kRoceMaxInFlight,
              "4-slot ring, lookahead 1");
static_assert(roce::kRoceMaxHcas == 4 && roce::kRoceMinStaging == 16 * kKiB && roce::kRoceStagingQuantum == 16 * kKiB,
              "v24 geometry");
static_assert(roce::kRoceDefaultStaging / roce::kRoceSlots == 4 * kMiB && roce::kRoceDefaultStaging <= 32 * kMiB,
              "default: 4 x 4 MiB slots, OOM-safe");
static_assert(roce::kRoceFastMinBytes == 64 * kKiB && roce::kRoceMaxCtas == 48, "v24 thresholds");
// Wave G9b RDMA control slot: 65 cache lines, head first / tail last 8 B of the 4136 B write, 2-slot ring.
static_assert(sizeof(roce::RoceCtlSlot) == 4160 && alignof(roce::RoceCtlSlot) == 64 &&
                  sizeof(roce::RoceCtlSlot) % 64 == 0, "RoceCtlSlot: whole cache lines");
static_assert(offsetof(roce::RoceCtlSlot, head_seq) == 0 && offsetof(roce::RoceCtlSlot, payload) == 32 &&
                  offsetof(roce::RoceCtlSlot, tail_seq) == 32 + roce::kRoceCtlSmallMax &&
                  roce::kRoceCtlWriteBytes == offsetof(roce::RoceCtlSlot, tail_seq) + 8 &&
                  roce::kRoceCtlWriteBytes == 4136 && roce::kRoceCtlWriteBytes <= sizeof(roce::RoceCtlSlot),
              "RoceCtlSlot wire layout");
static_assert(roce::kRoceCtlSlots == 2 && roce::kRoceCtlSmallMax == 4096, "Wave G9b control ring");
static_assert(roce::rdma_ctl_eligible(0, 0) && roce::rdma_ctl_eligible(4096, 4096) &&
                  roce::rdma_ctl_eligible(4096, 0) && !roce::rdma_ctl_eligible(4097, 0) &&
                  !roce::rdma_ctl_eligible(0, 4097),
              "RDMA control routing: both payloads <= 4 KiB");

// Scoped environment override (restores the previous value).
class EnvGuard {
public:
    EnvGuard(const char* name, const char* value) : name_(name) {
        const char* old = std::getenv(name);
        had_ = old != nullptr;
        if (had_) old_ = old;
        if (value != nullptr) {
            ::setenv(name, value, 1);
        } else {
            ::unsetenv(name);
        }
    }
    ~EnvGuard() {
        if (had_) {
            ::setenv(name_.c_str(), old_.c_str(), 1);
        } else {
            ::unsetenv(name_.c_str());
        }
    }
    EnvGuard(const EnvGuard&) = delete;
    EnvGuard& operator=(const EnvGuard&) = delete;

private:
    std::string name_;
    std::string old_;
    bool        had_ = false;
};

RoceConfig loop_cfg(int rank, uint16_t port) {
    RoceConfig c;
    c.rank        = rank;
    c.world_size  = 2;
    c.master_addr = "test-collective-roce";
    c.master_port = port;
    c.loopback    = true;
    return c;
}

// 20 s defaults; STATOR_ROCE_TIMEOUT_MS / STATOR_ROCE_CONNECT_TIMEOUT_MS override them (e.g. 180000 under
// compute-sanitizer, whose instrumentation slowdown otherwise exceeds the GPU ack wait: the wait faults with
// kRoceFaultTimeout and the kernel skips its combine, leaving the buffer holding the rank's own input).
roce::RoceOptions test_opts(uint64_t staging = 64 * kKiB) {
    roce::RoceOptions o;
    o.staging_bytes      = staging;
    o.connect_timeout_ms = 20000;
    o.op_timeout_ms      = 20000;
    const roce::RoceOptions env = roce::options_from_env();
    if (std::getenv("STATOR_ROCE_TIMEOUT_MS") != nullptr) o.op_timeout_ms = env.op_timeout_ms;
    if (std::getenv("STATOR_ROCE_CONNECT_TIMEOUT_MS") != nullptr) o.connect_timeout_ms = env.connect_timeout_ms;
    return o;
}

// After every stream synchronize that follows a collective: a GPU doorbell fault (timed-out / aborted ack wait) makes
// the kernel exit WITHOUT writing its output while synchronize() still succeeds, so a fault must be reported as such
// before any data comparison (never as a silent "BF16 MISMATCH").
#define CHECK_HEALTHY(comm)                                                                            \
    do {                                                                                               \
        if (!(comm).healthy()) {                                                                       \
            std::fprintf(stderr, "[FAIL] %s:%d: communicator unhealthy: %s\n", __FILE__, __LINE__,    \
                         (comm).last_error().c_str());                                                 \
            std::abort();                                                                              \
        }                                                                                              \
    } while (0)

struct Pair {
    std::unique_ptr<RoceCollective> c[2];
};

// Both ranks must create concurrently (the rendezvous blocks until the partner joins).
Pair make_pair(uint16_t port, const roce::RoceOptions& o0, const roce::RoceOptions& o1) {
    Pair        p;
    Status      st1;
    std::thread t([&] { st1 = RoceCollective::create(loop_cfg(1, port), o1, &p.c[1]); });
    const Status st0 = RoceCollective::create(loop_cfg(0, port), o0, &p.c[0]);
    t.join();
    CHECK_OK(st0);
    CHECK_OK(st1);
    CHECK(p.c[0] != nullptr && p.c[1] != nullptr);
    return p;
}
Pair make_pair(uint16_t port, const roce::RoceOptions& o) { return make_pair(port, o, o); }

template <class F>
void on_both(F&& f) {
    std::thread t([&] { f(1); });
    f(0);
    t.join();
}

std::vector<uint8_t> pattern(size_t n, uint32_t salt) {
    std::vector<uint8_t> v(n);
    uint32_t             x = 0x9E3779B9u ^ salt;
    for (size_t i = 0; i < n; ++i) {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        v[i] = static_cast<uint8_t>(x >> 24);
    }
    return v;
}

// ================================================================================================
// 1. Pure helpers
// ================================================================================================
void test_pure_helpers() {
    std::printf("[TEST 1] HCA list parsing, fallback names, stripe plan, inline threshold, GID scoring...\n");
    std::vector<std::string> h;
    CHECK_OK(roce::parse_hca_list("rocep1s0f0,roceP2p1s0f0", &h));
    CHECK(h.size() == 2 && h[0] == "rocep1s0f0" && h[1] == "roceP2p1s0f0");
    CHECK_OK(roce::parse_hca_list("  rocep1s0f1 ,\troceP2p1s0f1 ", &h));
    CHECK(h.size() == 2 && h[0] == "rocep1s0f1" && h[1] == "roceP2p1s0f1");
    CHECK_OK(roce::parse_hca_list("mlx5_0", &h));
    CHECK(h.size() == 1 && h[0] == "mlx5_0");
    CHECK(roce::parse_hca_list("", &h).code == ErrorCode::InvalidArgument);
    CHECK(roce::parse_hca_list(" ", &h).code == ErrorCode::InvalidArgument);
    CHECK(roce::parse_hca_list("a,,b", &h).code == ErrorCode::InvalidArgument);
    CHECK(roce::parse_hca_list("a,", &h).code == ErrorCode::InvalidArgument);
    // v24: up to 4 HCAs, every pair unique.
    CHECK_OK(roce::parse_hca_list("a,b,c", &h));
    CHECK(h.size() == 3 && h[0] == "a" && h[2] == "c");
    CHECK_OK(roce::parse_hca_list("rocep1s0f0, roceP2p1s0f0 ,rocep1s0f1,\troceP2p1s0f1", &h));
    CHECK(h.size() == 4 && h[1] == "roceP2p1s0f0" && h[2] == "rocep1s0f1" && h[3] == "roceP2p1s0f1");
    CHECK(roce::parse_hca_list("a,b,c,d,e", &h).code == ErrorCode::InvalidArgument);
    CHECK(roce::parse_hca_list("a,a", &h).code == ErrorCode::InvalidArgument);
    CHECK(roce::parse_hca_list("a,b,a", &h).code == ErrorCode::InvalidArgument);
    CHECK(roce::parse_hca_list("a,b,c,b", &h).code == ErrorCode::InvalidArgument);
    CHECK(roce::parse_hca_list("a,b,c,c", &h).code == ErrorCode::InvalidArgument);
    CHECK(roce::parse_hca_list("a", nullptr).code == ErrorCode::InvalidArgument);

    CHECK(roce::fallback_hca_name("rocep1s0f0") == "rocep1s0f1");
    CHECK(roce::fallback_hca_name("roceP2p1s0f0") == "roceP2p1s0f1");
    CHECK(roce::fallback_hca_name("rocep1s0f1").empty());
    CHECK(roce::fallback_hca_name("mlx5_0").empty());
    CHECK(roce::fallback_hca_name("f0").empty());

    // Stripe plan: <= 16 KiB single HCA 0; > 16 KiB split 50/50 at 64 B granularity when 2 HCAs + striping.
    roce::StripePlan p = roce::plan_stripes(0, 2, true);
    CHECK(p.parts == 0);
    p = roce::plan_stripes(4096, 2, true);
    CHECK(p.parts == 1 && p.len[0] == 4096);
    p = roce::plan_stripes(16384, 2, true);
    CHECK(p.parts == 1 && p.len[0] == 16384);
    p = roce::plan_stripes(16385, 2, true);
    CHECK(p.parts == 2 && p.len[0] == 8192 && p.len[1] == 8193);
    p = roce::plan_stripes(16 * kMiB, 2, true);
    CHECK(p.parts == 2 && p.len[0] == 8 * kMiB && p.len[1] == 8 * kMiB);
    p = roce::plan_stripes(16 * kMiB, 1, true);
    CHECK(p.parts == 1 && p.len[0] == 16 * kMiB);
    p = roce::plan_stripes(16 * kMiB, 2, false);
    CHECK(p.parts == 1 && p.len[0] == 16 * kMiB);
    for (uint64_t n = 16385; n < 16385 + 300; ++n) {
        p = roce::plan_stripes(n, 2, true);
        CHECK(p.parts == 2 && p.len[0] % 64 == 0 && p.len[0] + p.len[1] == n && p.len[0] > 0 && p.len[1] > 0);
    }
    // v24 3 / 4 HCAs: every part but the last gets (n / parts) & ~63, the last the remainder; <= 16 KiB stays 1-HCA.
    p = roce::plan_stripes(16384, 4, true);
    CHECK(p.parts == 1 && p.len[0] == 16384);
    p = roce::plan_stripes(4096, 3, true);
    CHECK(p.parts == 1 && p.len[0] == 4096);
    p = roce::plan_stripes(16385, 4, true);
    CHECK(p.parts == 4 && p.len[0] == 4096 && p.len[1] == 4096 && p.len[2] == 4096 && p.len[3] == 4097);
    p = roce::plan_stripes(16385, 3, true);
    CHECK(p.parts == 3 && p.len[0] == 5440 && p.len[1] == 5440 && p.len[2] == 5505);
    p = roce::plan_stripes(16 * kMiB, 4, true);
    CHECK(p.parts == 4 && p.len[0] == 4 * kMiB && p.len[1] == 4 * kMiB && p.len[2] == 4 * kMiB && p.len[3] == 4 * kMiB);
    p = roce::plan_stripes(12 * kMiB, 3, true);
    CHECK(p.parts == 3 && p.len[0] == 4 * kMiB && p.len[1] == 4 * kMiB && p.len[2] == 4 * kMiB);
    p = roce::plan_stripes(16 * kMiB, 4, false);
    CHECK(p.parts == 1 && p.len[0] == 16 * kMiB);
    p = roce::plan_stripes(16 * kMiB, 9, true);  // more HCAs than supported: clamped to kRoceMaxHcas
    CHECK(p.parts == roce::kRoceMaxHcas && p.len[0] == 4 * kMiB);
    p = roce::plan_stripes(0, 4, true);
    CHECK(p.parts == 0);
    {
        const uint64_t sizes[] = {16385, 16386, 16447, 16448, 16449, 20000, 65535, 65536, 65537,
                                  kMiB - 1, kMiB + 63, 4 * kMiB - 7, 4 * kMiB, 8 * kMiB + 1};
        for (uint32_t ways = 2; ways <= roce::kRoceMaxHcas; ++ways) {
            for (const uint64_t base : sizes) {
                for (uint64_t d = 0; d < 70; ++d) {
                    const uint64_t n = base + d;
                    p = roce::plan_stripes(n, ways, true);
                    CHECK(p.parts == ways);
                    uint64_t sum = 0;
                    for (uint32_t i = 0; i < ways; ++i) {
                        CHECK(p.len[i] > 0);
                        if (i + 1 < ways) CHECK(p.len[i] % roce::kRoceStripeAlign == 0 && p.len[i] == p.len[0]);
                        sum += p.len[i];
                    }
                    CHECK(sum == n);
                    CHECK(p.len[ways - 1] >= p.len[0] && p.len[ways - 1] - p.len[0] < roce::kRoceStripeAlign * ways);
                    for (uint32_t i = ways; i < roce::kRoceMaxHcas; ++i) CHECK(p.len[i] == 0);
                }
            }
        }
    }

    // v24 path selection + multi-CTA grid sizing.
    CHECK(!roce::use_pipeline(64 * kKiB, true) && roce::use_pipeline(64 * kKiB + 2, true));
    CHECK(!roce::use_pipeline(16 * kMiB, false) && !roce::use_pipeline(0, true));
    CHECK(roce::pipeline_ctas(0) == 1 && roce::pipeline_ctas(1) == 1 && roce::pipeline_ctas(32 * kKiB) == 1);
    CHECK(roce::pipeline_ctas(32 * kKiB + 1) == 2 && roce::pipeline_ctas(64 * kKiB + 2) == 3);
    CHECK(roce::pipeline_ctas(4 * kMiB) == roce::kRoceMaxCtas && roce::pipeline_ctas(UINT64_MAX / 2) == 48);
    CHECK(roce::op_elem_bytes(roce::kRoceOpSumF32) == 4 && roce::op_elem_bytes(roce::kRoceOpSumBF16) == 2 &&
          roce::op_elem_bytes(roce::kRoceOpGatherBF16) == 2 && roce::op_elem_bytes(roce::kRoceOpHcWriteBF16) == 2);
    // Wave D lane D1: fused res_norm is a plain BF16 payload on the wire (proxy range [1, kRoceOpMax]).
    CHECK(roce::kRoceOpResNormBF16 == 5 && roce::op_elem_bytes(roce::kRoceOpResNormBF16) == 2);
    CHECK(roce::kRoceResNormThreads == 256 && roce::kRoceResNormMaxDim == 8192);
    // Wave G2b: FP8 wire res_norm = op 6, the new proxy ceiling; BF16 source elements; group-128 wire rows 16 B aligned
    // (d + d / 32 rounded up to 16: 6656 -> 6864 = 51.6 % of the BF16 row).
    CHECK(roce::kRoceOpResNormFP8 == 6 && roce::kRoceOpMax == roce::kRoceOpResNormFP8 &&
          roce::op_elem_bytes(roce::kRoceOpResNormFP8) == 2 && roce::kRoceFp8Group == 128);
    CHECK(roce::is_res_norm_op(5) && roce::is_res_norm_op(6) && !roce::is_res_norm_op(1) && !roce::is_res_norm_op(4));
    CHECK(roce::fp8_row_wire_bytes(128) == 144 && roce::fp8_row_wire_bytes(256) == 272 &&
          roce::fp8_row_wire_bytes(384) == 400 && roce::fp8_row_wire_bytes(512) == 528 &&
          roce::fp8_row_wire_bytes(6656) == 6864 && roce::fp8_row_wire_bytes(8192) == 8448);
    CHECK(31 * roce::fp8_row_wire_bytes(6656) == 212784 && 64 * roce::fp8_row_wire_bytes(6656) == 439296);

    // DoorbellCtrl: value-initialized doorbell is all zero (alloc_staging placement-news it into a memset page).
    {
        alignas(128) static unsigned char raw[sizeof(roce::DoorbellCtrl)];
        std::memset(raw, 0xA5, sizeof(raw));
        const roce::DoorbellCtrl* d = new (raw) roce::DoorbellCtrl();
        CHECK(d->req_seq == 0 && d->ack_seq == 0 && d->dev_seq == 0 && d->fault_flag == 0 && d->abort_flag == 0);
        for (uint32_t s = 0; s < roce::kRoceSlots; ++s) CHECK(d->cmd[s].seq == 0 && d->cmd[s].nbytes == 0);
        CHECK(reinterpret_cast<uintptr_t>(&d->cmd[1]) - reinterpret_cast<uintptr_t>(&d->cmd[0]) == 32);
    }

    // Inline: <= 4 KiB AND <= the QP's actual max_inline_data.
    CHECK(!roce::use_inline(0, 512));
    CHECK(roce::use_inline(1, 512));
    CHECK(roce::use_inline(512, 512));
    CHECK(!roce::use_inline(513, 512));
    CHECK(roce::use_inline(4096, 8192));
    CHECK(!roce::use_inline(4097, 8192));
    CHECK(!roce::use_inline(64, 0));

    // GIDs: ::ffff:10.100.154.7 (direct cable) > ::ffff:192.168.1.2 > fe80::1 (RoCEv2) > anything not RoCEv2.
    const uint8_t cable[16] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff, 10, 100, 154, 7};
    const uint8_t cable2[16] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff, 10, 100, 155, 9};
    const uint8_t lan[16]   = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff, 192, 168, 1, 2};
    const uint8_t v6[16]    = {0xfe, 0x80, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1};
    const uint8_t zero[16]  = {};
    uint32_t      ip        = 0;
    CHECK(roce::gid_ipv4(cable, &ip) && ip == 0x0A649A07u);
    CHECK(!roce::gid_ipv4(v6, &ip));
    CHECK(roce::gid_score(cable, true) == 3);
    CHECK(roce::gid_score(cable2, true) == 3);
    CHECK(roce::gid_score(lan, true) == 2);
    CHECK(roce::gid_score(v6, true) == 1);
    CHECK(roce::gid_score(cable, false) == 0);
    CHECK(roce::gid_score(zero, true) == 0);

    // Env flags / rollback switches.
    {
        EnvGuard g("STATOR_NO_V23_ROCE", nullptr);
        CHECK(roce::roce_v23_enabled());
    }
    {
        EnvGuard g("STATOR_NO_V23_ROCE", "1");
        CHECK(!roce::roce_v23_enabled());
    }
    {
        EnvGuard g("STATOR_NO_V23_ROCE", "0");
        CHECK(roce::roce_v23_enabled());
    }
    {
        EnvGuard g("STATOR_NO_V23_ROCE", "");
        CHECK(roce::roce_v23_enabled());
    }
    {
        EnvGuard g("STATOR_NO_V23_ROCE_STRIPE", "1");
        CHECK(!roce::roce_stripe_enabled());
        CHECK(!roce::options_from_env().stripe);
    }
    // STATOR_NO_V24_ROCE_FAST is re-read on every call (never cached): runtime setenv / unsetenv toggles it live.
    {
        EnvGuard g("STATOR_NO_V24_ROCE_FAST", nullptr);
        CHECK(roce::roce_v24_fast_enabled());
    }
    {
        EnvGuard g("STATOR_NO_V24_ROCE_FAST", "1");
        CHECK(!roce::roce_v24_fast_enabled());
        ::unsetenv("STATOR_NO_V24_ROCE_FAST");
        CHECK(roce::roce_v24_fast_enabled());
        ::setenv("STATOR_NO_V24_ROCE_FAST", "yes", 1);
        CHECK(!roce::roce_v24_fast_enabled());
    }
    {
        EnvGuard g("STATOR_NO_V24_ROCE_FAST", "0");
        CHECK(roce::roce_v24_fast_enabled());
    }
    {
        EnvGuard g("STATOR_NO_V24_ROCE_FAST", "");
        CHECK(roce::roce_v24_fast_enabled());
    }
    // STATOR_NO_MG_ROCE_FUSE (fused res_norm rollback) is re-read on every call as well.
    {
        EnvGuard g("STATOR_NO_MG_ROCE_FUSE", nullptr);
        CHECK(roce::roce_mg_fuse_enabled());
        ::setenv("STATOR_NO_MG_ROCE_FUSE", "1", 1);
        CHECK(!roce::roce_mg_fuse_enabled());
        ::setenv("STATOR_NO_MG_ROCE_FUSE", "0", 1);
        CHECK(roce::roce_mg_fuse_enabled());
        ::setenv("STATOR_NO_MG_ROCE_FUSE", "", 1);
        CHECK(roce::roce_mg_fuse_enabled());
    }
    // Wave G5c STATOR_NO_ROCE_R3_PIPE (read once at create; the helper itself reads the env on every call).
    {
        EnvGuard g("STATOR_NO_ROCE_R3_PIPE", nullptr);
        CHECK(roce::roce_r3_pipe_enabled());
        ::setenv("STATOR_NO_ROCE_R3_PIPE", "1", 1);
        CHECK(!roce::roce_r3_pipe_enabled());
        ::setenv("STATOR_NO_ROCE_R3_PIPE", "0", 1);
        CHECK(roce::roce_r3_pipe_enabled());
        ::setenv("STATOR_NO_ROCE_R3_PIPE", "", 1);
        CHECK(roce::roce_r3_pipe_enabled());
    }
    // Wave G9b STATOR_NO_ROCE_RDMA_CTL (read once at create; the helper itself reads the env on every call).
    {
        EnvGuard g("STATOR_NO_ROCE_RDMA_CTL", nullptr);
        CHECK(roce::roce_rdma_ctl_enabled());
        ::setenv("STATOR_NO_ROCE_RDMA_CTL", "1", 1);
        CHECK(!roce::roce_rdma_ctl_enabled());
        ::setenv("STATOR_NO_ROCE_RDMA_CTL", "0", 1);
        CHECK(roce::roce_rdma_ctl_enabled());
        ::setenv("STATOR_NO_ROCE_RDMA_CTL", "", 1);
        CHECK(roce::roce_rdma_ctl_enabled());
    }
    {
        EnvGuard a("STATOR_ROCE_STAGING_BYTES", "65536");
        EnvGuard b("STATOR_ROCE_TIMEOUT_MS", "1234");
        EnvGuard c("STATOR_ROCE_CONNECT_TIMEOUT_MS", "99999999999");
        EnvGuard d("STATOR_ROCE_GID_INDEX", "3");
        EnvGuard e("STATOR_NO_V23_ROCE_STRIPE", nullptr);
        const roce::RoceOptions o = roce::options_from_env();
        CHECK(o.staging_bytes == 65536 && o.op_timeout_ms == 1234 && o.connect_timeout_ms == UINT32_MAX);
        CHECK(o.gid_index == 3 && o.stripe);
    }
    {
        EnvGuard a("STATOR_ROCE_STAGING_BYTES", "garbage");
        EnvGuard b("STATOR_ROCE_GID_INDEX", "-1");
        const roce::RoceOptions o = roce::options_from_env();
        CHECK(o.staging_bytes == roce::kRoceDefaultStaging && o.gid_index == -1);
    }
    // Wave G11: BF16 res_norm stage CTA cap (bf16_stage_ctas + STATOR_ROCE_BF16_STAGE_MAX_CTAS /
    // STATOR_NO_ROCE_G11_STAGE_CAP=1 env parsing and clamping).
    {
        CHECK(roce::kRoceBf16StageMaxCtas >= 1u && roce::kRoceBf16StageMaxCtas <= roce::kRoceMaxCtas);
        CHECK(roce::bf16_stage_ctas(425984, 0) == std::min(13u, roce::kRoceBf16StageMaxCtas));
        CHECK(roce::bf16_stage_ctas(425984, 1) == 1 && roce::bf16_stage_ctas(425984, 2) == 2 &&
              roce::bf16_stage_ctas(425984, 4) == 4 && roce::bf16_stage_ctas(425984, 6) == 6 &&
              roce::bf16_stage_ctas(425984, 8) == 8 && roce::bf16_stage_ctas(425984, 13) == 13 &&
              roce::bf16_stage_ctas(425984, 48) == 13 && roce::bf16_stage_ctas(425984, 99) == 13);
        CHECK(roce::bf16_stage_ctas(65538, 8) == 3 && roce::bf16_stage_ctas(4 * kMiB, 8) == 8 &&
              roce::bf16_stage_ctas(4 * kMiB, 48) == 48 && roce::bf16_stage_ctas(4 * kMiB, 999) == 48);

        EnvGuard rb("STATOR_NO_ROCE_G11_STAGE_CAP", nullptr);
        EnvGuard tu("STATOR_ROCE_BF16_STAGE_MAX_CTAS", nullptr);
        CHECK(roce::roce_bf16_stage_max_ctas_from_env() == roce::kRoceBf16StageMaxCtas);

        ::setenv("STATOR_NO_ROCE_G11_STAGE_CAP", "1", 1);
        CHECK(roce::roce_bf16_stage_max_ctas_from_env() == roce::kRoceMaxCtas);
        ::setenv("STATOR_ROCE_BF16_STAGE_MAX_CTAS", "6", 1);
        CHECK(roce::roce_bf16_stage_max_ctas_from_env() == roce::kRoceMaxCtas);  // rollback takes precedence
        ::setenv("STATOR_NO_ROCE_G11_STAGE_CAP", "0", 1);
        CHECK(roce::roce_bf16_stage_max_ctas_from_env() == 6u);
        ::setenv("STATOR_NO_ROCE_G11_STAGE_CAP", "", 1);
        CHECK(roce::roce_bf16_stage_max_ctas_from_env() == 6u);

        const uint32_t valid_caps[] = {1u, 2u, 4u, 6u, 8u, 13u, 48u};
        for (const uint32_t c : valid_caps) {
            const std::string s = std::to_string(c);
            ::setenv("STATOR_ROCE_BF16_STAGE_MAX_CTAS", s.c_str(), 1);
            CHECK(roce::roce_bf16_stage_max_ctas_from_env() == c);
        }
        // Out-of-range clamping to [1, kRoceMaxCtas].
        ::setenv("STATOR_ROCE_BF16_STAGE_MAX_CTAS", "0", 1);
        CHECK(roce::roce_bf16_stage_max_ctas_from_env() == 1u);
        ::setenv("STATOR_ROCE_BF16_STAGE_MAX_CTAS", "-5", 1);
        CHECK(roce::roce_bf16_stage_max_ctas_from_env() == 1u);
        ::setenv("STATOR_ROCE_BF16_STAGE_MAX_CTAS", "-999999999999999999999", 1);
        CHECK(roce::roce_bf16_stage_max_ctas_from_env() == 1u);
        ::setenv("STATOR_ROCE_BF16_STAGE_MAX_CTAS", "49", 1);
        CHECK(roce::roce_bf16_stage_max_ctas_from_env() == roce::kRoceMaxCtas);
        ::setenv("STATOR_ROCE_BF16_STAGE_MAX_CTAS", "999999999999999999999", 1);
        CHECK(roce::roce_bf16_stage_max_ctas_from_env() == roce::kRoceMaxCtas);
        // Empty / malformed falls back to compile-time default.
        ::setenv("STATOR_ROCE_BF16_STAGE_MAX_CTAS", "", 1);
        CHECK(roce::roce_bf16_stage_max_ctas_from_env() == roce::kRoceBf16StageMaxCtas);
        ::setenv("STATOR_ROCE_BF16_STAGE_MAX_CTAS", "garbage", 1);
        CHECK(roce::roce_bf16_stage_max_ctas_from_env() == roce::kRoceBf16StageMaxCtas);
        ::setenv("STATOR_ROCE_BF16_STAGE_MAX_CTAS", "8abc", 1);
        CHECK(roce::roce_bf16_stage_max_ctas_from_env() == roce::kRoceBf16StageMaxCtas);
    }
    std::printf("  -> PASS\n");
}

// ------------------------------------------------------------------------------------------------
// 1b. Wave G7a few-CTA FP8 stage geometry. (a) fp8_stage_ctas(rows, cap) = min(rows, cap) clamped to [1, 48], and the
// device's strided row map (CTA b owns rows b, b + grid, ...; collective_roce_exact.cu st_roce_stage_fp8_multi_exact)
// assigns every row to exactly one CTA and >= 1 row to every CTA (so the pre-barrier first-row load is always in
// range and every CTA takes exactly one ticket), balanced to ceil / floor(rows / grid). (b) Host replica of the
// whole-row chunk map (st_roce_fp8_load_chunks / st_roce_fp8_emit_chunks): every (thread, chunk iteration) is walked
// exactly as the kernel does (incl. the warp-uniform skip); every 16 B wire unit (codes + gathered tail) is written
// exactly once per row, every s_tail word is produced before its uint4 store, 8-lane segments == groups. The same
// unit set goes to stage_send and the device mirror. Covers every d % 128 == 0 up to 8192.
// ------------------------------------------------------------------------------------------------
void test_fp8_stage_ctas() {
    std::printf("[TEST 1b] Wave G7a FP8 stage geometry (fp8_stage_ctas, strided whole-row map, d 128..8192)...\n");
    constexpr uint32_t kT      = roce::kRoceResNormThreads;  // 256
    constexpr uint32_t kChunks = 2;                          // kRoceFp8Chunks: 8192 / (16 * 256)
    // (a) grid + row ownership
    const uint32_t caps[] = {0u, 1u, 2u, 7u, roce::kRoceFp8StageCtas, 12u, 16u, roce::kRoceMaxCtas, 64u};
    for (const uint32_t cap : caps) {
        const uint32_t eff = cap == 0u ? 1u : std::min(cap, roce::kRoceMaxCtas);
        for (uint32_t rows = 1; rows <= 200; ++rows) {
            const uint32_t g = roce::fp8_stage_ctas(rows, cap);
            CHECK(g == std::min(rows, eff) && g >= 1u && g <= rows && g <= roce::kRoceMaxCtas);
            std::vector<uint32_t> owner(rows, 0u), per_cta(g, 0u);
            for (uint32_t b = 0; b < g; ++b) {
                for (uint32_t row = b; row < rows; row += g) {
                    CHECK(owner[row] == 0u);
                    owner[row] = b + 1u;
                    ++per_cta[b];
                }
            }
            for (const uint32_t o : owner) CHECK(o != 0u);
            for (const uint32_t n : per_cta) CHECK(n >= rows / g && n <= (rows + g - 1u) / g && n >= 1u);
        }
    }
    CHECK(roce::fp8_stage_ctas(32) == 8u && roce::fp8_stage_ctas(31) == 8u && roce::fp8_stage_ctas(2) == 2u);
    CHECK(roce::fp8_stage_ctas(1) == 1u && roce::fp8_stage_ctas(64) == roce::kRoceFp8StageCtas);
    // The decode / verify shape: R = 32, d = 6656 -> 8 CTAs x 4 rows = 27 456 wire bytes per CTA (< the BF16 32 KiB).
    CHECK(4u * roce::fp8_row_wire_bytes(6656) == 27456u && 27456u <= roce::kRoceBytesPerCta);
    // (b) whole-row chunk map
    for (uint32_t d = 128; d <= roce::kRoceResNormMaxDim; d += 128) {
        const uint32_t ng    = d / 128u;
        const uint32_t nv    = d / 16u;
        const uint32_t tailw = roce::fp8_tail_words(ng);
        const uint64_t wrow  = roce::fp8_row_wire_bytes(d);
        CHECK(uint64_t(tailw) * 4u == wrow - d && tailw % 4u == 0u && tailw <= 64u && tailw >= ng && tailw - ng < 4u);
        CHECK(nv <= kChunks * kT && wrow % 16u == 0u);  // <= 2 chunks per thread, rows stay 16 B aligned
        // 16 B wire units: codes [0, nv), tail [nv, nv + tailw / 4). 1 = written.
        std::vector<uint32_t> unit(nv + tailw / 4u, 0u);
        std::vector<int>      s_tail(tailw, 0);
        for (uint32_t tid = 0; tid < kT; ++tid) {
            for (uint32_t u = 0; u < kChunks; ++u) {
                const uint32_t v = tid + u * kT;
                if ((tid & ~31u) + u * kT >= nv) continue;  // warp-uniform skip
                if (v >= nv) continue;                      // dead lane of a live warp: computes, stores nothing
                CHECK((v & ~7u) + 8u <= nv);                // the whole 8-lane segment (group) is live
                CHECK(unit[v] == 0u);
                unit[v] = 1u;
                if ((tid & 7u) == 0u) {  // segment leader: scale word of group v / 8
                    const uint32_t g = v >> 3;
                    CHECK(g < ng && s_tail[g] == 0);
                    s_tail[g] = 1;
                }
            }
            if (tid >= ng && tid < tailw) {  // pad word
                CHECK(s_tail[tid] == 0);
                s_tail[tid] = 1;
            }
        }
        for (size_t i = 0; i < s_tail.size(); ++i) CHECK(s_tail[i] == 1);  // no garbage reaches the wire
        for (uint32_t tid = 0; tid < tailw / 4u; ++tid) {
            CHECK(unit[nv + tid] == 0u);
            unit[nv + tid] = 1u;
        }
        for (const uint32_t o : unit) CHECK(o == 1u);  // the whole wire row, once
    }
    std::printf("  -> PASS\n");
}

// ------------------------------------------------------------------------------------------------
// 1c. Wave G5c pipelined R3: RoceSendTracker unit cases + a randomized proxy / NIC / GPU model check of the slot-reuse
// invariant (the GPU never re-stages a slot whose previous seq still has a local RDMA send in flight).
// ------------------------------------------------------------------------------------------------
void test_r3_send_tracker() {
    std::printf("[TEST 1c] Wave G5c R3 send tracker (out-of-order CQEs, window, wrap, lag 0 / 1 / 2 model check)...\n");
    static_assert(roce::kRoceR3PipeLag == 1 && roce::kRoceR3PipeLag + roce::kRoceMaxInFlight <= roce::kRoceSlots,
                  "lag 1, within the tight bound");
    {
        roce::RoceSendTracker t;
        t.reset(0);
        CHECK(t.settled() && t.send_done() == 0 && t.posted() == 0 && t.busy_hcas() == 0);
        CHECK(!t.complete(0, 0) && !t.complete(1, 0));  // nothing outstanding
        CHECK(!t.add(0));                               // nothing open
        CHECK(!t.begin(2));                             // not sequential
        CHECK(t.begin(1));
        CHECK(!t.begin(2));                             // seq 1 still open
        CHECK(t.add(0) && t.add(1) && !t.add(1) && !t.add(roce::kRoceMaxHcas));
        CHECK(t.complete(1, 1));                        // a CQE between two posts: the open seq is NOT retired
        CHECK(t.send_done() == 0 && !t.settled() && t.busy_hcas() == 0x1u);
        t.seal();
        CHECK(t.send_done() == 0 && !t.ack_ready(1, 0) && t.ack_ready(1, 1));  // lag 1 acks before the send CQE
        CHECK(!t.complete(1, 1));                       // duplicate
        CHECK(!t.complete(2, 0));                       // future seq
        CHECK(t.complete(1, 0) && t.send_done() == 1 && t.settled() && t.ack_ready(1, 0));
        CHECK(!t.complete(1, 0));                       // stale
        // Inline-only seq: retired at seal.
        CHECK(t.begin(2));
        t.seal();
        CHECK(t.send_done() == 2 && t.settled());
        // Out-of-order across HCAs and seqs: seq 3 on HCAs 0..3, seq 4 on 0..1; seq 4's CQEs first on HCA 1.
        CHECK(t.begin(3) && t.add(0) && t.add(1) && t.add(2) && t.add(3));
        t.seal();
        CHECK(t.begin(4) && t.add(0) && t.add(1));
        t.seal();
        CHECK(t.busy_hcas() == 0xFu && !t.ack_ready(4, 1) && !t.ack_ready(4, 0) && t.ack_ready(4, 2));
        CHECK(t.complete(4, 1) && t.send_done() == 2);
        CHECK(t.complete(3, 0) && t.complete(3, 2) && t.complete(3, 1) && t.send_done() == 2);
        CHECK(t.busy_hcas() == 0x9u);  // HCA 3 (seq 3) and HCA 0 (seq 4)
        CHECK(t.complete(3, 3) && t.send_done() == 3 && t.ack_ready(4, 1) && t.busy_hcas() == 0x1u);
        CHECK(t.complete(4, 0) && t.send_done() == 4 && t.settled());
    }
    {
        // Window: at most kRoceSlots seqs outstanding (ring entry seq % 4 must be free).
        roce::RoceSendTracker t;
        t.reset(10);
        for (uint64_t s = 11; s <= 14; ++s) {
            CHECK(t.begin(s) && t.add(0));
            t.seal();
        }
        CHECK(t.send_done() == 10 && !t.begin(15));
        CHECK(t.complete(11, 0) && t.send_done() == 11 && t.begin(15));
        t.seal();
        CHECK(t.send_done() == 11);
        for (uint64_t s = 12; s <= 14; ++s) CHECK(t.complete(static_cast<uint32_t>(s), 0));
        CHECK(t.send_done() == 15 && t.settled());
    }
    {
        // 2^32 wrap of the wr_id seq field.
        roce::RoceSendTracker t;
        const uint64_t        s0 = 0xFFFFFFFEull;
        t.reset(s0);
        CHECK(t.begin(s0 + 1) && t.add(0));
        t.seal();
        CHECK(t.begin(s0 + 2) && t.add(1));
        t.seal();
        CHECK(t.begin(s0 + 3) && t.add(2));  // low 32 bits 1
        t.seal();
        CHECK(!t.complete(0xFFFFFFFEu, 0));  // == done
        CHECK(t.complete(0u, 1) && t.send_done() == s0);  // seq 2^32 (low bits 0) before 2^32 - 1
        CHECK(t.complete(0xFFFFFFFFu, 0) && t.send_done() == s0 + 2);
        CHECK(t.complete(1u, 2) && t.send_done() == s0 + 3 && t.settled());
    }
    {
        // Randomized model check. Proxy: begin(seq), parts on HCAs 0..parts-1 (random inline / non-inline), seal; CQEs
        // are delivered FIFO per HCA, interleaved randomly across HCAs, also between two posts of one seq; the peer's
        // recv of seq arrives at a random poll. ack(seq) once recv && ack_ready(seq, lag). GPU (R1, most aggressive):
        // right after ack(seq) it re-stages slot (seq + 2) % 4, whose previous user is seq - 2: no WR of seq - 2 may
        // still be in flight. Lags 0 .. 2 (the tight bound) must never violate it.
        uint32_t rng      = 0x12345678u;
        auto     next     = [&rng]() {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            return rng;
        };
        uint64_t acks_before_cqe = 0;
        for (uint32_t lag = 0; lag <= roce::kRoceSlots - roce::kRoceMaxInFlight; ++lag) {
            for (uint32_t n = 1; n <= roce::kRoceMaxHcas; ++n) {
                roce::RoceSendTracker t;
                std::vector<uint64_t> q[roce::kRoceMaxHcas];  // in-flight non-inline WRs (seq) per HCA, FIFO
                size_t                head[roce::kRoceMaxHcas] = {};
                t.reset(0);
                auto deliver_one = [&]() {
                    const uint32_t start = next() % n;
                    for (uint32_t k = 0; k < n; ++k) {
                        const uint32_t i = (start + k) % n;
                        if (head[i] < q[i].size()) {
                            CHECK(t.complete(static_cast<uint32_t>(q[i][head[i]]), i));
                            ++head[i];
                            return;
                        }
                    }
                };
                auto in_flight = [&](uint64_t s) {
                    for (uint32_t i = 0; i < n; ++i) {
                        for (size_t j = head[i]; j < q[i].size(); ++j) {
                            if (q[i][j] == s) return true;
                        }
                    }
                    return false;
                };
                for (uint64_t seq = 1; seq <= 4000; ++seq) {
                    CHECK(t.begin(seq));
                    const uint32_t parts = 1u + next() % n;
                    for (uint32_t p = 0; p < parts; ++p) {
                        if (next() % 3u != 0u) {  // non-inline
                            q[p].push_back(seq);
                            CHECK(t.add(p));
                        }
                        if (next() % 4u == 0u) deliver_one();  // SQ drain poll between posts
                    }
                    t.seal();
                    bool recv = false;
                    for (;;) {
                        if (recv && t.ack_ready(seq, lag)) break;
                        if (next() % 3u == 0u) recv = true;
                        if (next() % 2u == 0u) deliver_one();
                    }
                    // ack(seq) published. Tracker == ground truth for HCA business and the gate.
                    uint32_t busy = 0;
                    for (uint32_t i = 0; i < n; ++i) busy |= head[i] < q[i].size() ? (1u << i) : 0u;
                    CHECK(t.busy_hcas() == busy && t.send_done() + lag >= seq);
                    if (in_flight(seq)) ++acks_before_cqe;
                    // GPU may now stage seq + 2 into the slot last sent as seq - 2 (and seq + 1 over seq - 3).
                    if (seq >= 2) CHECK(!in_flight(seq - 2));
                    if (seq >= 3) CHECK(!in_flight(seq - 3));
                    if (lag == 0) CHECK(!in_flight(seq) && t.settled());
                }
                while (t.busy_hcas() != 0u) deliver_one();  // teardown drain
                CHECK(t.settled() && t.send_done() == 4000);
            }
        }
        CHECK(acks_before_cqe > 0);  // the pipelined gate really acks ahead of the seq's own send CQEs
    }
    std::printf("  -> PASS\n");
}

// Wave G9b: the RDMA control QP's 2-slot ring. A randomized two-rank model of rdma_ctl_sendrecv (post the write of seq
// k into the peer's slot k & 1 -> the write lands at any later point -> the call returns once its own write's CQE was
// reaped (= landed) AND the peer's frame k is in the local slot) checks that a landing write only ever overwrites a slot
// the peer has already consumed (k - 2) and that a rank never sees a frame newer than the one it waits for. Plus the
// byte image of one slot write: kRoceCtlWriteBytes copies head .. tail and nothing past it.
void test_rdma_ctl_slots() {
    std::printf("[TEST 1d] Wave G9b RDMA control slot ring (2 slots, randomized two-rank model, write image)...\n");
    uint32_t x = 0x9B9Bu;
    const auto next = [&x]() {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        return x;
    };
    struct Rank {
        uint64_t seq      = 0;      // current call
        bool     posted   = false;  // inside call `seq`
        bool     landed   = false;  // own write of `seq` landed at the peer (send CQE available)
        uint64_t consumed = 0;      // last frame copied out of the local recv slots
        uint64_t tail[roce::kRoceCtlSlots] = {};
    };
    constexpr uint64_t kCalls = 300;
    for (int trial = 0; trial < 200; ++trial) {
        Rank R[2];
        for (;;) {
            int acts[6];
            int na = 0;
            for (int r = 0; r < 2; ++r) {
                const Rank& m = R[r];
                if (!m.posted && m.seq < kCalls) acts[na++] = r * 3 + 0;                     // post the next seq
                if (m.posted && !m.landed) acts[na++] = r * 3 + 1;                           // the write lands
                if (m.posted && m.landed && m.tail[m.seq & 1u] == m.seq) acts[na++] = r * 3 + 2;  // return
            }
            if (na == 0) break;
            const int a = acts[next() % static_cast<uint32_t>(na)];
            Rank&     m = R[a / 3];
            Rank&     p = R[1 - a / 3];
            switch (a % 3) {
            case 0:
                ++m.seq;
                m.posted = true;
                m.landed = false;
                break;
            case 1: {
                const uint32_t s = static_cast<uint32_t>(m.seq & 1u);
                CHECK(p.tail[s] + 2 == m.seq || (m.seq <= 2 && p.tail[s] == 0));  // overwrites only frame k - 2
                CHECK(p.consumed + 2 >= m.seq);                                    // ... which the peer consumed
                p.tail[s] = m.seq;
                m.landed  = true;
                break;
            }
            default:
                CHECK(m.consumed + 1 == m.seq);
                m.consumed = m.seq;
                m.posted   = false;
                break;
            }
            for (const Rank& q : R) CHECK(q.tail[0] <= q.seq + 1 && q.tail[1] <= q.seq + 1);  // peer <= 1 call ahead
        }
        CHECK(R[0].seq == kCalls && R[1].seq == kCalls && R[0].consumed == kCalls && R[1].consumed == kCalls);
    }
    // Byte image: the write covers [head_seq, tail_seq] exactly; the padding past it is never transferred.
    {
        roce::RoceCtlSlot src{};  // stack (alignas(64) locals: no aligned operator new needed)
        roce::RoceCtlSlot dst;
        std::memset(static_cast<void*>(&dst), 0xEE, sizeof(dst));
        src.head_seq   = 7;
        src.magic      = 0x434F5253u;
        src.tag        = 0x42415252u;
        src.aux        = 3;
        src.bytes      = 3;
        src.payload[0] = 1;
        src.payload[1] = 2;
        src.payload[2] = 3;
        src.tail_seq   = 7;
        std::memcpy(static_cast<void*>(&dst), &src, static_cast<size_t>(roce::kRoceCtlWriteBytes));
        CHECK(dst.head_seq == 7 && dst.tail_seq == 7 && dst.bytes == 3 && dst.payload[2] == 3);
        const uint8_t* pad = reinterpret_cast<const uint8_t*>(&dst) + roce::kRoceCtlWriteBytes;
        for (size_t i = 0; i < sizeof(roce::RoceCtlSlot) - roce::kRoceCtlWriteBytes; ++i) CHECK(pad[i] == 0xEE);
    }
    std::printf("  -> PASS\n");
}

// ================================================================================================
// 2. Config validation + rollback + non-IB contract
// ================================================================================================
void test_config_validation() {
    std::printf("[TEST 2] RoceConfig / RoceOptions validation, STATOR_NO_V23_ROCE, non-IB Unsupported...\n");
    const roce::RoceOptions ok_opt = test_opts();
    RoceConfig              c      = loop_cfg(0, 40001);
    CHECK_OK(roce::validate_config(c, ok_opt));

    RoceConfig bad = c;
    bad.world_size = 1;
    CHECK(roce::validate_config(bad, ok_opt).code == ErrorCode::InvalidArgument);
    bad.world_size = 3;
    CHECK(roce::validate_config(bad, ok_opt).code == ErrorCode::InvalidArgument);
    bad = c;
    bad.rank = -1;
    CHECK(roce::validate_config(bad, ok_opt).code == ErrorCode::InvalidArgument);
    bad.rank = 2;
    CHECK(roce::validate_config(bad, ok_opt).code == ErrorCode::InvalidArgument);
    bad = c;
    bad.master_port = 0;
    CHECK(roce::validate_config(bad, ok_opt).code == ErrorCode::InvalidArgument);
    bad = c;
    bad.loopback    = false;
    bad.master_addr = "";
    CHECK(roce::validate_config(bad, ok_opt).code == ErrorCode::InvalidArgument);
    bad.master_addr = "10.100.154.1";
    bad.hca_list    = "a,,b";
    CHECK(roce::validate_config(bad, ok_opt).code == ErrorCode::InvalidArgument);
    bad.hca_list = "rocep1s0f0";
    CHECK_OK(roce::validate_config(bad, ok_opt));  // single HCA is valid
    RoceConfig empty_addr_loop = c;
    empty_addr_loop.master_addr = "";
    CHECK_OK(roce::validate_config(empty_addr_loop, ok_opt));  // loopback keys may be empty

    // v24: kRoceSlots = 4 slots x 4 KiB multiples -> 16 KiB quantum, [16 KiB, 32 MiB].
    const uint64_t staging_cases[][2] = {
        {0, 0},          {4096, 0},       {8 * kKiB, 0},   {12 * kKiB, 0},           {16 * kKiB, 1},
        {24 * kKiB, 0},  {32 * kKiB, 1},  {48 * kKiB, 1},  {64 * kKiB, 1},           {16 * kMiB, 1},
        {16 * kMiB + 8 * kKiB, 0},        {32 * kMiB, 1},  {32 * kMiB + 16 * kKiB, 0}, {64 * kMiB, 0},
    };
    for (const auto& sc : staging_cases) {
        roce::RoceOptions o = ok_opt;
        o.staging_bytes     = sc[0];
        CHECK(roce::validate_config(c, o).ok() == (sc[1] == 1));
    }
    roce::RoceOptions t0 = ok_opt;
    t0.op_timeout_ms     = 0;
    CHECK(roce::validate_config(c, t0).code == ErrorCode::InvalidArgument);
    t0                    = ok_opt;
    t0.connect_timeout_ms = 0;
    CHECK(roce::validate_config(c, t0).code == ErrorCode::InvalidArgument);

    // Factories: null out, invalid configs fail fast (no rendezvous attempted).
    std::unique_ptr<CollectiveBackend> cb;
    CHECK(CollectiveBackend::create_roce(c, nullptr).code == ErrorCode::InvalidArgument);
    CHECK(RoceCollective::create(c, ok_opt, nullptr).code == ErrorCode::InvalidArgument);
    bad = c;
    bad.world_size = 4;
    CHECK(CollectiveBackend::create_roce(bad, &cb).code == ErrorCode::InvalidArgument);
    CHECK(cb == nullptr);
    {
        EnvGuard g("STATOR_ROCE_STAGING_BYTES", "4096");  // below the 16 KiB floor -> InvalidArgument
        CHECK(CollectiveBackend::create_roce(c, &cb).code == ErrorCode::InvalidArgument);
    }
    {
        EnvGuard g("STATOR_NO_V23_ROCE", "1");
        CHECK(CollectiveBackend::create_roce(c, &cb).code == ErrorCode::Unsupported);
        std::unique_ptr<RoceCollective> rc;
        CHECK(RoceCollective::create(c, ok_opt, &rc).code == ErrorCode::Unsupported);
        CHECK(rc == nullptr);
    }
#if !defined(STATOR_HAS_IBVERBS)
    RoceConfig net = c;
    net.loopback    = false;
    net.master_addr = "127.0.0.1";
    const Status st = CollectiveBackend::create_roce(net, &cb);
    CHECK(st.code == ErrorCode::Unsupported);
    CHECK(cb == nullptr);
    std::printf("  -> PASS (non-IB build: RoCE path reports Unsupported)\n");
#else
    std::printf("  -> PASS (IB build: network path exercised by prop_collective_roce --bench-tp2)\n");
#endif
}

// ================================================================================================
// 3. TCP control plane on 127.0.0.1
// ================================================================================================
uint16_t free_tcp_port() {
    roce::TcpControl probe;
    uint16_t         port = 0;
    CHECK_OK(probe.listen_on(0, &port));
    CHECK(port != 0);
    probe.close();
    return port;
}

void test_tcp_control() {
    std::printf("[TEST 3] TcpControl rendezvous / barrier / broadcast / duplex / errors on 127.0.0.1...\n");
    // Accept / connect timeouts are bounded.
    {
        roce::TcpControl a;
        uint16_t         port = 0;
        CHECK_OK(a.listen_on(0, &port));
        const auto t0 = std::chrono::steady_clock::now();
        CHECK(a.accept_peer(150).code == ErrorCode::IoError);
        CHECK(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(10));
        a.close();
        roce::TcpControl b;
        CHECK(b.connect_peer("127.0.0.1", port, 200).code == ErrorCode::IoError);  // nobody listening any more
        CHECK(!b.connected());
    }

    const uint16_t   port = free_tcp_port();
    roce::TcpControl ctl[2];
    Status           rs[2];
    // Rank 1 starts FIRST: its bounded retry loop must survive the listener appearing later.
    std::thread t1([&] { rs[1] = ctl[1].rendezvous(1, "127.0.0.1", port, 10000); });
    std::this_thread::sleep_for(std::chrono::milliseconds(150));
    rs[0] = ctl[0].rendezvous(0, "127.0.0.1", port, 10000);
    t1.join();
    CHECK_OK(rs[0]);
    CHECK_OK(rs[1]);
    CHECK(ctl[0].connected() && ctl[1].connected());
    // Wave G9b liveness probe: nothing pending after a completed exchange; a closed socket always reports.
    CHECK(!ctl[0].peer_signaled() && !ctl[1].peer_signaled());
    {
        roce::TcpControl idle;
        CHECK(idle.peer_signaled());
    }

    for (int i = 0; i < 5; ++i) {
        on_both([&](int r) { CHECK_OK(ctl[r].barrier(5000)); });
    }
    const size_t sizes[] = {0, 1, 17, 4096, 65537, 1 << 20};
    for (const size_t n : sizes) {
        for (int root = 0; root < 2; ++root) {
            const std::vector<uint8_t> src = pattern(n, static_cast<uint32_t>(n * 2 + static_cast<size_t>(root)));
            std::vector<uint8_t>       buf[2];
            on_both([&](int r) {
                buf[r] = (r == root) ? src : std::vector<uint8_t>(n, 0xEE);
                CHECK_OK(ctl[r].broadcast(r, root, buf[r].data(), n, 5000));
            });
            CHECK(buf[0] == src && buf[1] == src);
        }
    }
    // Symmetric large payloads in both directions at once (full duplex: no send/send deadlock).
    {
        const size_t         n = 4 << 20;
        std::vector<uint8_t> out[2] = {pattern(n, 1), pattern(n, 2)};
        std::vector<uint8_t> in[2]  = {std::vector<uint8_t>(n), std::vector<uint8_t>(n)};
        on_both([&](int r) { CHECK_OK(ctl[r].sendrecv(0x1234u, 7, out[r].data(), n, in[r].data(), n, 10000)); });
        CHECK(in[0] == out[1] && in[1] == out[0]);
    }
    // Wave G8a coalesced small frames: send and receive payloads <= 4096 B go out as ONE [header | payload] packet and
    // come in through a staged exact-length read; anything larger keeps the two-step path. Every (rank 0 out, rank 1
    // out) size pair across the boundary, both directions at once (asymmetric exchange: aux = n0 + n1 on both ranks).
    {
        const uint64_t sz[] = {0, 1, 7, 23, 24, 25, 676, 4095, 4096, 4097, 65536};
        uint32_t       salt = 0x6A8u;
        for (const uint64_t n0 : sz) {
            for (const uint64_t n1 : sz) {
                const std::vector<uint8_t> out[2] = {pattern(n0, salt), pattern(n1, salt + 1u)};
                std::vector<uint8_t>       in[2]  = {std::vector<uint8_t>(n1, 0xEE), std::vector<uint8_t>(n0, 0xEE)};
                salt += 2u;
                on_both([&](int r) {
                    const uint64_t sn = r == 0 ? n0 : n1;
                    const uint64_t rn = r == 0 ? n1 : n0;
                    CHECK_OK(ctl[r].sendrecv(0x45584348u, n0 + n1, out[r].data(), sn, in[r].data(), rn, 5000));
                });
                CHECK(in[0] == out[1] && in[1] == out[0]);
            }
        }
        // Back-to-back frames of random small sizes (a staged read never consumes the next frame's bytes), mixed with
        // the 0 / 0 barrier frame, the 4-byte verdict / 676-byte bundle shape and one-way broadcasts.
        uint32_t x = 0xC0FFEEu;
        for (int i = 0; i < 300; ++i) {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            const uint64_t a = x % 4097u, b = (x >> 12) % 4097u;
            const std::vector<uint8_t> out[2] = {pattern(a, x), pattern(b, ~x)};
            std::vector<uint8_t>       in[2]  = {std::vector<uint8_t>(b), std::vector<uint8_t>(a)};
            on_both([&](int r) {
                CHECK_OK(ctl[r].sendrecv(0x77u, a + b, out[r].data(), r == 0 ? a : b, in[r].data(), r == 0 ? b : a, 5000));
                if ((i % 7) == 0) CHECK_OK(ctl[r].barrier(5000));
            });
            CHECK(in[0] == out[1] && in[1] == out[0]);
        }
        CHECK(ctl[0].connected() && ctl[1].connected());
        CHECK(!ctl[0].peer_signaled() && !ctl[1].peer_signaled());  // staged reads never left bytes behind
    }
    // Small-frame error paths (each on a fresh connection: a mismatch drops it). Codes are those of the two-step path:
    // tag -> FormatError, aux / payload size -> InvalidArgument, on BOTH ranks, then both sides are disconnected.
    {
        struct Mis {
            uint32_t tag[2];
            uint64_t aux[2], sn[2], rn[2];
            ErrorCode want;
        };
        const Mis cases[] = {
            {{0x10u, 0x11u}, {8, 8}, {4, 4}, {4, 4}, ErrorCode::FormatError},          // tag (small frames)
            {{0x10u, 0x10u}, {8, 9}, {4, 4}, {4, 4}, ErrorCode::InvalidArgument},      // aux
            {{0x10u, 0x10u}, {24, 24}, {8, 12}, {16, 12}, ErrorCode::InvalidArgument}, // sizes, equal aux
            {{0x10u, 0x10u}, {0, 0}, {0, 0}, {4, 4}, ErrorCode::InvalidArgument},      // header-only peer, 4 B expected
            // Fast (<= 4096) vs two-step (> 4096) sides: the wire is identical, so the mismatch is still detected.
            {{0x10u, 0x10u}, {4096, 4097}, {4096, 4097}, {0, 0}, ErrorCode::InvalidArgument},
        };
        for (const Mis& m : cases) {
            const uint16_t       pm = free_tcp_port();
            roce::TcpControl     c[2];
            std::vector<uint8_t> so[2], ri[2];
            on_both([&](int r) { CHECK_OK(c[r].rendezvous(r, "127.0.0.1", pm, 10000)); });
            Status st[2];
            on_both([&](int r) {
                so[r].assign(m.sn[r], static_cast<uint8_t>(r + 1));
                ri[r].assign(m.rn[r], 0);
                st[r] = c[r].sendrecv(m.tag[r], m.aux[r], so[r].data(), m.sn[r], ri[r].data(), m.rn[r], 5000);
            });
            CHECK(st[0].code == m.want || (m.want == ErrorCode::InvalidArgument && st[0].code == ErrorCode::IoError));
            CHECK(st[1].code == m.want || (m.want == ErrorCode::InvalidArgument && st[1].code == ErrorCode::IoError));
            CHECK(st[0].code == m.want || st[1].code == m.want);  // at least one side names the real cause
            CHECK(!c[0].connected() && !c[1].connected());
        }
        // Bounded wait when the peer never answers a small frame; the timed-out side drops the connection.
        const uint16_t   pt = free_tcp_port();
        roce::TcpControl c[2];
        on_both([&](int r) { CHECK_OK(c[r].rendezvous(r, "127.0.0.1", pt, 10000)); });
        uint32_t   v  = 0;
        const auto t0 = std::chrono::steady_clock::now();
        CHECK(c[0].sendrecv(0x20u, 8, &v, 4, &v, 4, 200).code == ErrorCode::IoError);
        CHECK(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(10));
        CHECK(!c[0].connected());
    }
    CHECK(ctl[0].broadcast(0, 2, nullptr, 0, 100).code == ErrorCode::InvalidArgument);
    CHECK(ctl[0].broadcast(0, 0, nullptr, 8, 100).code == ErrorCode::InvalidArgument);
    // Size disagreement: both sides fail cleanly and drop the (now desynchronized) connection.
    {
        std::vector<uint8_t> a(32), b(64);
        Status               st[2];
        on_both([&](int r) {
            st[r] = (r == 0) ? ctl[0].broadcast(0, 0, a.data(), a.size(), 5000)
                             : ctl[1].broadcast(1, 0, b.data(), b.size(), 5000);
        });
        CHECK(st[0].code == ErrorCode::InvalidArgument && st[1].code == ErrorCode::InvalidArgument);
        CHECK(!ctl[0].connected() && !ctl[1].connected());
        CHECK(ctl[0].barrier(100).code == ErrorCode::IoError);
    }
    // Peer disappearing mid-exchange: error, not a hang.
    {
        const uint16_t   p2 = free_tcp_port();
        roce::TcpControl c2[2];
        on_both([&](int r) { CHECK_OK(c2[r].rendezvous(r, "127.0.0.1", p2, 10000)); });
        CHECK(!c2[0].peer_signaled());
        c2[1].close();
        // Wave G9b: the peer's close is visible to the liveness probe (what an RDMA control wait polls) within a
        // bounded time, without consuming anything.
        const auto t0 = std::chrono::steady_clock::now();
        while (!c2[0].peer_signaled()) {
            CHECK(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(5));
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        CHECK(c2[0].connected());
        CHECK(!c2[0].barrier(5000).ok());
    }
    // A pending peer frame (the peer moved on / sent its Bye while this side waits elsewhere) is signaled as well.
    {
        const uint16_t   p3 = free_tcp_port();
        roce::TcpControl c3[2];
        on_both([&](int r) { CHECK_OK(c3[r].rendezvous(r, "127.0.0.1", p3, 10000)); });
        Status     st1;
        std::thread t([&] { st1 = c3[1].barrier(2000); });  // its frame reaches c3[0] unanswered
        const auto t0 = std::chrono::steady_clock::now();
        while (!c3[0].peer_signaled()) {
            CHECK(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(5));
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        CHECK_OK(c3[0].barrier(5000));  // the probe consumed nothing: the frame is still there to match
        t.join();
        CHECK_OK(st1);
    }
    std::printf("  -> PASS\n");
}

// ================================================================================================
// 4. Loopback control plane (two threads)
// ================================================================================================
void test_loopback_control() {
    std::printf("[TEST 4] loopback rendezvous, barrier, broadcast_bytes (root 0 / root 1)...\n");
    Pair p = make_pair(40100, test_opts());
    for (int r = 0; r < 2; ++r) {
        CHECK(p.c[r]->rank() == r && p.c[r]->world_size() == 2 && p.c[r]->is_distributed());
        CHECK(p.c[r]->loopback() && p.c[r]->num_hcas() == 0 && p.c[r]->hca_names().empty());
        CHECK(p.c[r]->slot_bytes() == 64 * kKiB / roce::kRoceSlots && p.c[r]->healthy() && p.c[r]->completed_seq() == 0);
        CHECK(p.c[r]->last_error().empty());
        CHECK(!p.c[r]->r3_pipe());  // Wave G5c: loopback has no send CQEs to pipeline (IB plane only)
        CHECK(!p.c[r]->fp8_local_dev() || p.c[r]->gpu_ready());  // Wave G7a: the device mirror needs a CUDA device
        CHECK(p.c[r]->bf16_stage_max_ctas() >= 1u && p.c[r]->bf16_stage_max_ctas() <= roce::kRoceMaxCtas);
    }
    // Wave G11: bf16_stage_max_ctas is read ONCE at create() and cached (later env changes do not affect live comms).
    {
        EnvGuard rb("STATOR_NO_ROCE_G11_STAGE_CAP", nullptr);
        EnvGuard tu("STATOR_ROCE_BF16_STAGE_MAX_CTAS", "6");
        Pair     p6 = make_pair(40101, test_opts());
        CHECK(p6.c[0]->bf16_stage_max_ctas() == 6u && p6.c[1]->bf16_stage_max_ctas() == 6u);
        ::setenv("STATOR_ROCE_BF16_STAGE_MAX_CTAS", "2", 1);
        ::setenv("STATOR_NO_ROCE_G11_STAGE_CAP", "1", 1);
        CHECK(p6.c[0]->bf16_stage_max_ctas() == 6u && p6.c[1]->bf16_stage_max_ctas() == 6u);
        Pair p48 = make_pair(40102, test_opts());
        CHECK(p48.c[0]->bf16_stage_max_ctas() == roce::kRoceMaxCtas &&
              p48.c[1]->bf16_stage_max_ctas() == roce::kRoceMaxCtas);
    }
    for (int i = 0; i < 20; ++i) {
        on_both([&](int r) { CHECK_OK(p.c[r]->barrier()); });
    }
    const size_t sizes[] = {0, 1, 17, 4096, 4097, 1 << 20};
    for (const size_t n : sizes) {
        // broadcast_bytes (the CollectiveBackend contract): root 0.
        {
            const std::vector<uint8_t> src = pattern(n, static_cast<uint32_t>(n));
            std::vector<uint8_t>       buf[2];
            on_both([&](int r) {
                buf[r] = (r == 0) ? src : std::vector<uint8_t>(n, 0x5A);
                CollectiveBackend& cb = *p.c[r];
                CHECK_OK(cb.broadcast_bytes(n > 0 ? buf[r].data() : nullptr, n));
            });
            CHECK(buf[0] == src && buf[1] == src);
        }
        // broadcast_from root 1.
        {
            const std::vector<uint8_t> src = pattern(n, static_cast<uint32_t>(n) ^ 0xABCDu);
            std::vector<uint8_t>       buf[2];
            on_both([&](int r) {
                buf[r] = (r == 1) ? src : std::vector<uint8_t>(n, 0xA5);
                CHECK_OK(p.c[r]->broadcast_from(buf[r].data(), n, 1));
            });
            CHECK(buf[0] == src && buf[1] == src);
        }
    }
    CHECK(p.c[0]->broadcast_bytes(nullptr, 4).code == ErrorCode::InvalidArgument);
    CHECK(p.c[0]->broadcast_from(nullptr, 0, 2).code == ErrorCode::InvalidArgument);
    // Size disagreement is reported on both ranks; the loopback session stays usable afterwards.
    {
        std::vector<uint8_t> a(8), b(16);
        Status               st[2];
        on_both([&](int r) { st[r] = (r == 0) ? p.c[0]->broadcast_bytes(a.data(), 8) : p.c[1]->broadcast_bytes(b.data(), 16); });
        CHECK(st[0].code == ErrorCode::InvalidArgument && st[1].code == ErrorCode::InvalidArgument);
        on_both([&](int r) { CHECK_OK(p.c[r]->barrier()); });
    }
    // Wave G8a exchange_host_bytes (CollectiveBackend contract): symmetric and asymmetric sizes in ONE round trip,
    // seeded payloads, interleaved with broadcasts / barriers on the same control channel.
    {
        const size_t xs[] = {0, 1, 4, 17, 676, 4095, 4096, 4097, 1 << 16};
        uint32_t     salt = 0xE8C4u;
        for (const size_t n0 : xs) {
            for (const size_t n1 : xs) {
                const std::vector<uint8_t> out[2] = {pattern(n0, salt), pattern(n1, salt ^ 0x5555u)};
                std::vector<uint8_t>       in[2]  = {std::vector<uint8_t>(n1, 0x11), std::vector<uint8_t>(n0, 0x22)};
                ++salt;
                on_both([&](int r) {
                    CollectiveBackend& cb = *p.c[r];
                    CHECK_OK(cb.exchange_host_bytes(out[r].data(), r == 0 ? n0 : n1, in[r].data(), r == 0 ? n1 : n0));
                });
                CHECK(in[0] == out[1] && in[1] == out[0]);
            }
            on_both([&](int r) { CHECK_OK(p.c[r]->barrier()); });
        }
        // The spec_step shape: rank 0 sends a 676 B bundle and receives a 4 B verdict, rank 1 the reverse.
        for (uint32_t step = 0; step < 50; ++step) {
            const std::vector<uint8_t> bundle = pattern(676, step);
            std::vector<uint8_t>       got(676, 0);
            uint32_t                   ok0 = 0, ok1 = 1u + step;
            on_both([&](int r) {
                if (r == 0) {
                    CHECK_OK(p.c[0]->exchange_host_bytes(bundle.data(), bundle.size(), &ok0, sizeof(ok0)));
                } else {
                    CHECK_OK(p.c[1]->exchange_host_bytes(&ok1, sizeof(ok1), got.data(), got.size()));
                }
            });
            CHECK(got == bundle && ok0 == 1u + step);
        }
        uint32_t w = 0;
        CHECK(p.c[0]->exchange_host_bytes(nullptr, 4, &w, 4).code == ErrorCode::InvalidArgument);
        CHECK(p.c[0]->exchange_host_bytes(&w, 4, nullptr, 4).code == ErrorCode::InvalidArgument);
        // Size disagreement (rank 0: 8 out / 8 in; rank 1: 8 out / 4 in => aux 16 vs 12) fails on BOTH ranks; the
        // loopback session stays usable.
        Status  st[2];
        uint8_t sb[2][16] = {{1}, {2}}, rb[2][16] = {};
        on_both([&](int r) { st[r] = p.c[r]->exchange_host_bytes(sb[r], 8, rb[r], r == 0 ? 8 : 4); });
        CHECK(st[0].code == ErrorCode::InvalidArgument && st[1].code == ErrorCode::InvalidArgument);
        // Same aux, mismatched split (rank 0: 8 / 8; rank 1: 4 / 12): the payload-size check catches it on both ranks.
        on_both([&](int r) { st[r] = p.c[r]->exchange_host_bytes(sb[r], r == 0 ? 8 : 4, rb[r], r == 0 ? 8 : 12); });
        CHECK(st[0].code == ErrorCode::InvalidArgument && st[1].code == ErrorCode::InvalidArgument);
        on_both([&](int r) { CHECK_OK(p.c[r]->barrier()); });
    }
    // NullCollective (world size 1): a self exchange copies send -> recv; sizes must match; 0 / 0 is a no-op.
    {
        std::unique_ptr<CollectiveBackend> nc;
        CHECK_OK(CollectiveBackend::create_null(&nc));
        const std::vector<uint8_t> src = pattern(676, 0x4E554Cu);
        std::vector<uint8_t>       dst(676, 0);
        CHECK_OK(nc->exchange_host_bytes(src.data(), src.size(), dst.data(), dst.size()));
        CHECK(dst == src);
        CHECK_OK(nc->exchange_host_bytes(nullptr, 0, nullptr, 0));
        CHECK(nc->exchange_host_bytes(src.data(), 8, dst.data(), 4).code == ErrorCode::InvalidArgument);
        CHECK(nc->exchange_host_bytes(nullptr, 8, dst.data(), 8).code == ErrorCode::InvalidArgument);
        CHECK(nc->exchange_host_bytes(src.data(), 8, nullptr, 8).code == ErrorCode::InvalidArgument);
    }
    std::printf("  -> PASS\n");
}

// ================================================================================================
// 5. Loopback lifecycle: teardown, port reuse, duplicate rank, rendezvous timeout, staging mismatch
// ================================================================================================
void test_loopback_lifecycle() {
    std::printf("[TEST 5] loopback teardown / port reuse / duplicate rank / timeout / staging mismatch...\n");
    const uint16_t port = 40200;
    for (int round = 0; round < 6; ++round) {
        Pair p = make_pair(port, test_opts());
        on_both([&](int r) { CHECK_OK(p.c[r]->barrier()); });
        uint8_t v[3] = {static_cast<uint8_t>(round), 1, 2};
        on_both([&](int r) {
            uint8_t mine[3] = {0, 0, 0};
            if (r == 0) std::memcpy(mine, v, 3);
            CHECK_OK(p.c[r]->broadcast_bytes(mine, 3));
            CHECK(std::memcmp(mine, v, 3) == 0);
        });
        p.c[round & 1].reset();  // alternate which rank tears down first
        // The survivor notices the departed peer instead of hanging.
        CHECK(!p.c[1 - (round & 1)]->barrier().ok());
        p.c[1 - (round & 1)].reset();
    }

    // Duplicate rank while the first one is still waiting for a partner -> Busy (no hang, no corruption).
    {
        Status                          st_first;
        std::unique_ptr<RoceCollective> first;
        std::thread t([&] { st_first = RoceCollective::create(loop_cfg(0, 40201), test_opts(), &first); });
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        std::unique_ptr<RoceCollective> dup;
        CHECK(RoceCollective::create(loop_cfg(0, 40201), test_opts(), &dup).code == ErrorCode::Busy);
        CHECK(dup == nullptr);
        std::unique_ptr<RoceCollective> second;
        CHECK_OK(RoceCollective::create(loop_cfg(1, 40201), test_opts(), &second));
        t.join();
        CHECK_OK(st_first);
        on_both([&](int r) { CHECK_OK((r == 0 ? first : second)->barrier()); });
    }

    // Rendezvous timeout: a lone rank gives up after connect_timeout_ms and leaves no stale state behind.
    {
        roce::RoceOptions o = test_opts();
        o.connect_timeout_ms = 150;
        std::unique_ptr<RoceCollective> lone;
        CHECK(RoceCollective::create(loop_cfg(1, 40202), o, &lone).code == ErrorCode::IoError);
        CHECK(lone == nullptr);
        Pair p = make_pair(40202, test_opts());
        on_both([&](int r) { CHECK_OK(p.c[r]->barrier()); });
    }

    // Both ranks must agree on the staging geometry.
    {
        Status                          st[2];
        std::unique_ptr<RoceCollective> c[2];
        on_both([&](int r) {
            st[r] = RoceCollective::create(loop_cfg(r, 40203), test_opts(r == 0 ? 64 * kKiB : 128 * kKiB), &c[r]);
        });
        CHECK(st[0].code == ErrorCode::InvalidArgument && st[1].code == ErrorCode::InvalidArgument);
        CHECK(c[0] == nullptr && c[1] == nullptr);
        Pair p = make_pair(40203, test_opts());  // key is reusable afterwards
        on_both([&](int r) { CHECK_OK(p.c[r]->barrier()); });
    }

    // create_roce (env options) builds the same backend through the public factory.
    {
        std::unique_ptr<CollectiveBackend> cb[2];
        Status                             st[2];
        EnvGuard                           g("STATOR_ROCE_STAGING_BYTES", "65536");
        on_both([&](int r) { st[r] = CollectiveBackend::create_roce(loop_cfg(r, 40204), &cb[r]); });
        CHECK_OK(st[0]);
        CHECK_OK(st[1]);
        CHECK(cb[0]->rank() == 0 && cb[1]->rank() == 1 && cb[0]->world_size() == 2 && cb[0]->is_distributed());
        on_both([&](int r) { CHECK_OK(cb[r]->barrier()); });
    }
    std::printf("  -> PASS\n");
}

// ================================================================================================
// 6. No-GPU path: collectives report Unsupported (never crash) when the staging is not GPU-mapped
// ================================================================================================
// Inert stream: lets the argument checks run without a device. Never reaches a kernel launch in these tests.
class NullStream final : public CudaStream {
public:
    void*    raw_stream() const noexcept override { return nullptr; }
    Status   copy_h2d_async(const BufferView&, const void*, uint64_t) override { return Status::Ok(); }
    Status   copy_d2h_async(void*, const BufferView&, uint64_t) override { return Status::Ok(); }
    Status   copy_d2d_async(const BufferView&, const BufferView&, uint64_t) override { return Status::Ok(); }
    Status   memset_async(const BufferView&, int, uint64_t) override { return Status::Ok(); }
    Status   record_event(uint64_t* out) override {
        if (out != nullptr) *out = 0;
        return Status::Ok();
    }
    Status   wait_event(uint64_t) override { return Status::Ok(); }
    uint64_t completed_event_value() const noexcept override { return 0; }
    Status   synchronize() override { return Status::Ok(); }
    bool     has_graph(const GraphKey&) const noexcept override { return false; }
    Status   capture_and_launch(const GraphKey&, const std::function<Status()>&) override { return Status::Ok(); }
    Status   launch_graph(const GraphKey&) override { return Status::Ok(); }
    void     invalidate_graphs() noexcept override {}
    double   last_gpu_duration_us() const noexcept override { return 0.0; }
};

// Structurally valid fused res_norm + MXF4 descriptor over the never-dereferenced `fake` view (dev_addr 0x100000):
// rows 2, d_model 64, T 2 -> h [0, 256), post_w [256, 384), next_w [512, 640), x_out [1024, 1280) (y = [3072, 3328));
// q / s / row_scale at fake device addresses 0x200000 / 0x300000 / 0x400000 (outside `fake`).
CollectiveResNorm mx_contract_base(const BufferView& fake) {
    CollectiveResNorm b;
    b.post_w             = fake.slice(256, 128);
    b.h_inout            = fake.slice(0, 256);
    b.next_w             = fake.slice(512, 128);
    b.x_out              = fake.slice(1024, 256);
    b.rows               = 2;
    b.d_model            = 64;
    b.mxf4.q_out         = reinterpret_cast<uint8_t*>(uintptr_t{0x200000});
    b.mxf4.s_out         = reinterpret_cast<uint32_t*>(uintptr_t{0x300000});
    b.mxf4.row_scale_out = reinterpret_cast<float*>(uintptr_t{0x400000});
    b.mxf4.q_row_bytes   = 64;    // T * d / 2
    b.mxf4.s_term_bytes  = 512;   // rows_padded * 4
    b.mxf4.s_kt_bytes    = 1024;  // T * s_term_bytes
    b.mxf4.rows_padded   = 128;
    b.mxf4.terms         = 2;
    return b;
}

// Structurally valid fused FP8-wire res_norm descriptor (Wave G2b) over the never-dereferenced `fake` view: rows 2,
// d_model 128 -> h [0, 512), post_w [512, 768), next_w [768, 1024), x_out [1024, 1536) (y = [3072, 3584)).
CollectiveResNorm fp8_contract_base(const BufferView& fake) {
    CollectiveResNorm b;
    b.post_w  = fake.slice(512, 256);
    b.h_inout = fake.slice(0, 512);
    b.next_w  = fake.slice(768, 256);
    b.x_out   = fake.slice(1024, 512);
    b.rows    = 2;
    b.d_model = 128;
    b.fp8_ar  = true;
    return b;
}

void test_no_gpu_contract() {
    std::printf("[TEST 6] one-sided argument checks + no-GPU contract...\n");
    Pair       p = make_pair(40300, test_opts());
    NullStream ns;
    BufferView fake;  // never dereferenced: every call below fails validation or the GPU-mapping check
    fake.size     = 4096;
    fake.dev_addr = 0x100000;
    for (int r = 0; r < 2; ++r) {
        RoceCollective& c = *p.c[r];
        CHECK_OK(c.all_reduce_f32(BufferView{}, 0, ns));  // count == 0: no-op (matches NullCollective)
        CHECK_OK(c.all_gather_bf16(BufferView{}, BufferView{}, 0, ns));
        CHECK(c.all_reduce_f32(BufferView{}, 1, ns).code == ErrorCode::InvalidArgument);
        CHECK(c.all_reduce_f32(fake, 1025, ns).code == ErrorCode::InvalidArgument);
        CHECK(c.all_reduce_bf16(fake, 2049, ns).code == ErrorCode::InvalidArgument);
        CHECK(c.all_reduce_f32(fake, SIZE_MAX, ns).code == ErrorCode::InvalidArgument);
        CHECK(c.all_gather_bf16(fake, fake, 1025, ns).code == ErrorCode::InvalidArgument);
        CHECK(c.all_reduce(fake.slice(2, 1024), fake.slice(2048, 1024), 4, DType::F32, ns).code ==
              ErrorCode::InvalidArgument);  // misaligned send
        CHECK(c.all_reduce(fake.slice(0, 1024), fake.slice(256, 1024), 128, DType::F32, ns).code ==
              ErrorCode::InvalidArgument);  // partial overlap [0,512) vs [256,768)
        CHECK(c.all_reduce(fake.slice(0, 1024), fake.slice(512, 1024), 256, DType::F32, ns).code ==
              ErrorCode::InvalidArgument);  // partial overlap [0,1024) vs [512,1536)
        if (r == 1) {  // in-place gather must sit at recv + rank * count; rank 1's send at recv + 0 overlaps wrongly
            CHECK(c.all_gather_bf16(fake.slice(0, 1024), fake.slice(0, 4096), 512, ns).code ==
                  ErrorCode::InvalidArgument);
        }
        CHECK(c.all_reduce(fake, fake, 4, DType::F16, ns).code == ErrorCode::Unsupported);

        // all_reduce_bf16_hc_write argument contract (every failure is returned before anything is rung).
        // Valid base: rows 2, d_model 8, hc 4 -> X [0, 128 B), inj [2048, 2064 B), y [3072, 3104 B).
        CollectiveHcWrite hw;
        hw.x        = fake.slice(0, 2048);
        hw.inj      = fake.slice(2048, 256);
        hw.rows     = 2;
        hw.d_model  = 8;
        hw.hc_count = 4;
        const BufferView y = fake.slice(3072, 64);
        CollectiveBackend& cb = c;  // virtual dispatch reaches the RoCE override (not the base Unsupported stub)
        auto hcw = [&](const BufferView& yv, const CollectiveHcWrite& w) { return cb.all_reduce_bf16_hc_write(yv, w, ns); };
        CollectiveHcWrite bad_hw = hw;
        bad_hw.hc_count = 0;
        CHECK(hcw(y, bad_hw).code == ErrorCode::InvalidArgument);
        bad_hw = hw;
        bad_hw.y_stride = 9;  // padded y is not supported (the reduced y is contiguous)
        CHECK(hcw(y, bad_hw).code == ErrorCode::InvalidArgument);
        bad_hw = hw;
        bad_hw.x_row_stride = 31;  // < hc_count * d_model: rows would overlap
        CHECK(hcw(y, bad_hw).code == ErrorCode::InvalidArgument);
        bad_hw = hw;
        bad_hw.inj_stride = 3;  // < hc_count
        CHECK(hcw(y, bad_hw).code == ErrorCode::InvalidArgument);
        CHECK(hcw(BufferView{}, hw).code == ErrorCode::InvalidArgument);
        CHECK(hcw(fake.slice(3072, 30), hw).code == ErrorCode::InvalidArgument);  // y < rows * d_model
        CHECK(hcw(fake.slice(3073, 32), hw).code == ErrorCode::InvalidArgument);  // y misaligned
        bad_hw   = hw;
        bad_hw.x = fake.slice(0, 126);  // X extent is 64 elements = 128 B
        CHECK(hcw(y, bad_hw).code == ErrorCode::InvalidArgument);
        bad_hw   = hw;
        bad_hw.x = fake.slice(1, 2048);
        CHECK(hcw(y, bad_hw).code == ErrorCode::InvalidArgument);  // X misaligned
        bad_hw     = hw;
        bad_hw.inj = fake.slice(2048, 14);  // inj extent is 8 elements = 16 B
        CHECK(hcw(y, bad_hw).code == ErrorCode::InvalidArgument);
        CHECK(hcw(fake.slice(64, 64), hw).code == ErrorCode::InvalidArgument);    // y inside X
        bad_hw     = hw;
        bad_hw.inj = fake.slice(96, 64);  // inj inside X
        CHECK(hcw(y, bad_hw).code == ErrorCode::InvalidArgument);
        CHECK(hcw(fake.slice(2056, 64), hw).code == ErrorCode::InvalidArgument);  // y overlaps inj (y written)
        // Empty shapes are a no-op on both ranks (like count == 0), even with empty buffers.
        CollectiveHcWrite empty;
        empty.hc_count = 4;
        empty.d_model  = 2048;
        CHECK_OK(hcw(BufferView{}, empty));  // rows == 0
        empty.rows    = 16;
        empty.d_model = 0;
        CHECK_OK(hcw(BufferView{}, empty));  // d_model == 0
        CollectiveHcWrite huge = hw;
        huge.rows    = 65536;
        huge.d_model = 65536;  // rows * d_model == 2^32: kernels use an inline 32-bit divmod (STACK:0)
        CHECK(hcw(y, huge).code == ErrorCode::InvalidArgument);
        // Live rollback: Unsupported before any other check (callers fall back to all_reduce_bf16 + hc_write).
        {
            EnvGuard g("STATOR_NO_V24_ROCE_FAST", "1");
            CHECK(hcw(y, hw).code == ErrorCode::Unsupported);
            CHECK(hcw(BufferView{}, empty).code == ErrorCode::Unsupported);
            CHECK(hcw(y, bad_hw).code == ErrorCode::Unsupported);
        }

        // all_reduce_bf16_res_norm argument contract (Wave D lane D1; every failure returned before anything is rung).
        // Valid base: rows 2, d_model 8 -> y [3072, 3104), h [0, 32), post_w [256, 272), next_w [512, 528),
        // x_out [1024, 1056). test_opts(): 16 KiB slots.
        CollectiveResNorm rn;
        rn.post_w  = fake.slice(256, 16);
        rn.h_inout = fake.slice(0, 64);
        rn.next_w  = fake.slice(512, 16);
        rn.x_out   = fake.slice(1024, 64);
        rn.rows    = 2;
        rn.d_model = 8;
        auto rnc   = [&](const BufferView& yv, const CollectiveResNorm& w) {
            return cb.all_reduce_bf16_res_norm(yv, w, ns);
        };
        auto bad_rn = [&](auto&& mutate) {
            CollectiveResNorm b = rn;
            mutate(b);
            return rnc(y, b).code;
        };
        CHECK(rnc(BufferView{}, rn).code == ErrorCode::InvalidArgument);                  // y invalid
        CHECK(bad_rn([](CollectiveResNorm& b) { b.post_w = BufferView{}; }) == ErrorCode::InvalidArgument);
        CHECK(bad_rn([](CollectiveResNorm& b) { b.h_inout = BufferView{}; }) == ErrorCode::InvalidArgument);
        CHECK(bad_rn([](CollectiveResNorm& b) { b.x_out = BufferView{}; }) == ErrorCode::InvalidArgument);  // unpaired
        CHECK(bad_rn([](CollectiveResNorm& b) { b.next_w = BufferView{}; }) == ErrorCode::InvalidArgument);
        CHECK(rnc(fake.slice(3073, 64), rn).code == ErrorCode::InvalidArgument);          // y misaligned
        CHECK(bad_rn([&](CollectiveResNorm& b) { b.h_inout = fake.slice(1, 64); }) == ErrorCode::InvalidArgument);
        CHECK(bad_rn([&](CollectiveResNorm& b) { b.post_w = fake.slice(257, 16); }) == ErrorCode::InvalidArgument);
        CHECK(bad_rn([&](CollectiveResNorm& b) { b.next_w = fake.slice(513, 16); }) == ErrorCode::InvalidArgument);
        CHECK(bad_rn([&](CollectiveResNorm& b) { b.x_out = fake.slice(1025, 64); }) == ErrorCode::InvalidArgument);
        CHECK(rnc(fake.slice(3072, 30), rn).code == ErrorCode::InvalidArgument);          // y < rows * d_model
        CHECK(bad_rn([&](CollectiveResNorm& b) { b.h_inout = fake.slice(0, 30); }) == ErrorCode::InvalidArgument);
        CHECK(bad_rn([&](CollectiveResNorm& b) { b.post_w = fake.slice(256, 14); }) == ErrorCode::InvalidArgument);
        CHECK(bad_rn([&](CollectiveResNorm& b) { b.next_w = fake.slice(512, 14); }) == ErrorCode::InvalidArgument);
        CHECK(bad_rn([&](CollectiveResNorm& b) { b.x_out = fake.slice(1024, 30); }) == ErrorCode::InvalidArgument);
        // Aliasing: y / h / x_out pairwise, h / x_out vs either weight, y vs a weight while y is written back.
        CHECK(rnc(fake.slice(16, 64), rn).code == ErrorCode::InvalidArgument);            // y overlaps h
        CHECK(rnc(fake.slice(1040, 64), rn).code == ErrorCode::InvalidArgument);          // y overlaps x_out
        CHECK(bad_rn([&](CollectiveResNorm& b) { b.post_w = fake.slice(24, 16); }) == ErrorCode::InvalidArgument);
        CHECK(bad_rn([&](CollectiveResNorm& b) { b.next_w = fake.slice(16, 16); }) == ErrorCode::InvalidArgument);
        CHECK(bad_rn([&](CollectiveResNorm& b) { b.x_out = fake.slice(16, 64); }) == ErrorCode::InvalidArgument);
        CHECK(bad_rn([&](CollectiveResNorm& b) { b.post_w = fake.slice(1030, 16); }) == ErrorCode::InvalidArgument);
        CHECK(bad_rn([&](CollectiveResNorm& b) { b.next_w = fake.slice(1030, 16); }) == ErrorCode::InvalidArgument);
        CHECK(bad_rn([&](CollectiveResNorm& b) { b.post_w = fake.slice(3080, 16); }) == ErrorCode::InvalidArgument);
        CHECK(bad_rn([&](CollectiveResNorm& b) { b.next_w = fake.slice(3080, 16); }) == ErrorCode::InvalidArgument);
        // Fit: d_model > 8192 or a payload above ONE slot -> Unsupported (checked before the buffers; both ranks share
        // slot_bytes, so both fall back to the unfused pair together).
        CHECK(bad_rn([](CollectiveResNorm& b) {
                  b.rows    = 1;
                  b.d_model = 8193;
              }) == ErrorCode::Unsupported);
        CHECK(bad_rn([](CollectiveResNorm& b) {
                  b.rows    = 2;
                  b.d_model = 8192;  // 32 KiB > 16 KiB slot
              }) == ErrorCode::Unsupported);
        CHECK(bad_rn([](CollectiveResNorm& b) {
                  b.rows    = 1025;
                  b.d_model = 8;  // 16400 B > 16384 B slot
              }) == ErrorCode::Unsupported);
        // Empty shapes: no-op (no doorbell), even with empty buffers.
        CollectiveResNorm rn_empty;
        rn_empty.d_model = 6656;
        CHECK_OK(rnc(BufferView{}, rn_empty));  // rows == 0
        rn_empty.rows    = 4;
        rn_empty.d_model = 0;
        CHECK_OK(rnc(BufferView{}, rn_empty));  // d_model == 0
        // Live rollbacks: Unsupported before any other check.
        {
            EnvGuard g("STATOR_NO_MG_ROCE_FUSE", "1");
            CHECK(rnc(y, rn).code == ErrorCode::Unsupported);
            CHECK(rnc(BufferView{}, rn_empty).code == ErrorCode::Unsupported);
            CHECK(rnc(BufferView{}, rn).code == ErrorCode::Unsupported);
        }
        {
            EnvGuard g("STATOR_NO_V24_ROCE_FAST", "1");
            CHECK(rnc(y, rn).code == ErrorCode::Unsupported);
            CHECK(rnc(BufferView{}, rn_empty).code == ErrorCode::Unsupported);
        }

        // Wave G2a: optional fused MXF4 argument contract. Structural checks return InvalidArgument BEFORE the
        // capability gate (host-fallback build / CC < 12.0 -> Unsupported), so these hold in every build.
        const CollectiveResNorm mxr = mx_contract_base(fake);
        const BufferView        my  = fake.slice(3072, 256);
        auto mx_code = [&](auto&& mutate) {
            CollectiveResNorm b = mxr;
            mutate(b);
            return rnc(my, b).code;
        };
        auto mx_bad = [&](auto&& mutate) { return mx_code(mutate) == ErrorCode::InvalidArgument; };
        auto fake_u8  = [](uintptr_t a) { return reinterpret_cast<uint8_t*>(a); };
        auto fake_u32 = [](uintptr_t a) { return reinterpret_cast<uint32_t*>(a); };
        auto fake_f32 = [](uintptr_t a) { return reinterpret_cast<float*>(a); };
        CHECK(mx_bad([](CollectiveResNorm& b) { b.mxf4.terms = 3; }));
        CHECK(mx_bad([](CollectiveResNorm& b) { b.d_model = 32; }));                            // d % 64 != 0
        CHECK(mx_bad([](CollectiveResNorm& b) { b.mxf4.q_out = nullptr; }));
        CHECK(mx_bad([](CollectiveResNorm& b) { b.mxf4.s_out = nullptr; }));
        CHECK(mx_bad([](CollectiveResNorm& b) { b.mxf4.row_scale_out = nullptr; }));
        CHECK(mx_bad([&](CollectiveResNorm& b) { b.mxf4.q_out = fake_u8(0x200008); }));           // not 16 B aligned
        CHECK(mx_bad([&](CollectiveResNorm& b) { b.mxf4.s_out = fake_u32(0x300002); }));          // not 4 B aligned
        CHECK(mx_bad([&](CollectiveResNorm& b) { b.mxf4.row_scale_out = fake_f32(0x400001); }));
        CHECK(mx_bad([](CollectiveResNorm& b) { b.mxf4.rows_padded = 0; }));                    // < rows
        CHECK(mx_bad([](CollectiveResNorm& b) { b.mxf4.rows_padded = 64; }));                   // % 128 != 0
        CHECK(mx_bad([](CollectiveResNorm& b) { b.mxf4.rows_padded = 130; }));
        CHECK(mx_bad([](CollectiveResNorm& b) { b.mxf4.rows_zero = 1; }));                     // G10b: < rows
        CHECK(mx_bad([](CollectiveResNorm& b) { b.mxf4.rows_zero = 129; }));                   // > rows_padded
        CHECK(mx_bad([](CollectiveResNorm& b) {                                                // > rows_padded 256
                  b.mxf4.rows_padded  = 256;
                  b.mxf4.s_term_bytes = 1024;
                  b.mxf4.s_kt_bytes   = 2048;
                  b.mxf4.rows_zero    = 257;
              }));
        CHECK(mx_bad([](CollectiveResNorm& b) { b.mxf4.q_row_bytes = 48; }));                   // < T * d / 2
        CHECK(mx_bad([](CollectiveResNorm& b) { b.mxf4.q_row_bytes = 72; }));                   // % 16 != 0
        CHECK(mx_bad([](CollectiveResNorm& b) { b.mxf4.s_term_bytes = 508; }));                 // < rows_padded * 4
        CHECK(mx_bad([](CollectiveResNorm& b) { b.mxf4.s_term_bytes = 514; }));                 // % 4 != 0
        CHECK(mx_bad([](CollectiveResNorm& b) { b.mxf4.s_kt_bytes = 1020; }));                  // < T * s_term
        CHECK(mx_bad([](CollectiveResNorm& b) { b.mxf4.s_kt_bytes = 1026; }));                  // % 4 != 0
        CHECK(mx_bad([](CollectiveResNorm& b) { b.mxf4.q_row_bytes = uint64_t{1} << 60; }));    // extent overflow
        CHECK(mx_bad([](CollectiveResNorm& b) {                                                // mxf4 needs next_w
                  b.next_w = BufferView{};
                  b.x_out  = BufferView{};
              }));
        CHECK(mx_bad([](CollectiveResNorm& b) { b.next_w = BufferView{}; }));                  // x_out needs next_w
        CHECK(mx_bad([](CollectiveResNorm& b) {                                                // x_discard needs mxf4
                  b.mxf4.terms = 0;
                  b.x_discard  = true;
              }));
        CHECK(mx_bad([](CollectiveResNorm& b) {                                                // next_w alone, no mxf4
                  b.mxf4.terms = 0;
                  b.x_out      = BufferView{};
              }));
        // Aliasing: outputs vs y / h / x_out / weights and vs each other (q extent = 128 rows x 64 B = 8 KiB).
        CHECK(mx_bad([&](CollectiveResNorm& b) { b.mxf4.q_out = fake_u8(0x100000 + 3072); }));    // q in y
        CHECK(mx_bad([&](CollectiveResNorm& b) { b.mxf4.s_out = fake_u32(0x100000); }));          // s in h
        CHECK(mx_bad([&](CollectiveResNorm& b) { b.mxf4.row_scale_out = fake_f32(0x100000 + 1024); }));  // in x_out
        CHECK(mx_bad([&](CollectiveResNorm& b) { b.mxf4.row_scale_out = fake_f32(0x100000 + 512); }));   // in next_w
        CHECK(mx_bad([&](CollectiveResNorm& b) { b.mxf4.s_out = fake_u32(0x200000 + 4096); }));   // s in q
        CHECK(mx_bad([&](CollectiveResNorm& b) { b.mxf4.row_scale_out = fake_f32(0x300000 + 64); }));  // rs in s
#if !STATOR_HAS_CUDA
        // Host-fallback build: structurally valid fused MXF4 -> Unsupported (no host emulation; callers use the pair).
        // (Valid descriptors are only probed here: on a CUDA build with a CC >= 12 device they would launch on `fake`.)
        CHECK(rnc(my, mxr).code == ErrorCode::Unsupported);
        for (const uint32_t rz : {2u, 3u, 64u, 128u}) {  // G10b: rows_zero in [rows, rows_padded] passes validation
            CHECK(mx_code([rz](CollectiveResNorm& b) { b.mxf4.rows_zero = rz; }) == ErrorCode::Unsupported);
        }
        CHECK(mx_code([&](CollectiveResNorm& b) {  // a discarded x_out is ignored entirely (here: misaligned)
                  b.x_discard = true;
                  b.x_out     = fake.slice(1025, 256);
              }) == ErrorCode::Unsupported);
        CHECK(mx_code([](CollectiveResNorm& b) { b.x_out = BufferView{}; }) == ErrorCode::Unsupported);
        CHECK(mx_code([](CollectiveResNorm& b) { b.x_discard = true; }) == ErrorCode::Unsupported);
        CHECK(mx_code([](CollectiveResNorm& b) { b.mxf4.terms = 1; }) == ErrorCode::Unsupported);
#endif

        // Wave G2b: fp8_ar contract. Fit (Unsupported, before the buffers): d_model % 128 != 0 and FP8 wire rows above
        // ONE slot; the BF16 slot fit no longer applies (FP8 rows that only fit as FP8 proceed to buffer validation).
        // Structural checks stay InvalidArgument; the capability gate (CC < 8.9 / host build) comes last.
        const CollectiveResNorm f8 = fp8_contract_base(fake);
        const BufferView        fy = fake.slice(3072, 512);
        auto f8_code = [&](auto&& mutate) {
            CollectiveResNorm b = f8;
            mutate(b);
            return rnc(fy, b).code;
        };
        CHECK(bad_rn([](CollectiveResNorm& b) { b.fp8_ar = true; }) == ErrorCode::Unsupported);  // d 8: % 128 != 0
        CHECK(f8_code([](CollectiveResNorm& b) { b.d_model = 64; }) == ErrorCode::Unsupported);
        CHECK(f8_code([](CollectiveResNorm& b) { b.d_model = 192; }) == ErrorCode::Unsupported);
        CHECK(mx_code([](CollectiveResNorm& b) { b.fp8_ar = true; }) == ErrorCode::Unsupported);  // + mxf4, d 64
        CHECK(f8_code([](CollectiveResNorm& b) {
                  b.rows    = 2;
                  b.d_model = 8192;  // 2 x 8448 B > 16 KiB slot
              }) == ErrorCode::Unsupported);
        CHECK(f8_code([](CollectiveResNorm& b) { b.rows = 114; }) == ErrorCode::Unsupported);  // 114 x 144 > 16384
        CHECK(f8_code([](CollectiveResNorm& b) { b.rows = 113; }) ==  // 16272 B fits as FP8 (BF16: 28.9 KiB would
              ErrorCode::InvalidArgument);                              // not): reaches the (too small) buffers
        CHECK(bad_rn([](CollectiveResNorm& b) {  // the same shape over the BF16 wire: 28.9 KiB > one slot
                  b.rows    = 113;
                  b.d_model = 128;
              }) == ErrorCode::Unsupported);
        CHECK(rnc(fake.slice(3073, 512), f8).code == ErrorCode::InvalidArgument);        // y misaligned
        CHECK(rnc(fake.slice(3072, 510), f8).code == ErrorCode::InvalidArgument);        // y < rows * d_model
        CHECK(rnc(fake.slice(256, 512), f8).code == ErrorCode::InvalidArgument);         // y overlaps h
        CHECK(f8_code([](CollectiveResNorm& b) { b.x_out = BufferView{}; }) == ErrorCode::InvalidArgument);
        CHECK(f8_code([](CollectiveResNorm& b) { b.x_discard = true; }) == ErrorCode::InvalidArgument);  // no mxf4
        {
            CollectiveResNorm e = f8;  // empty shapes stay a no-op with fp8_ar too
            e.rows              = 0;
            CHECK_OK(rnc(BufferView{}, e));
            EnvGuard g("STATOR_NO_MG_ROCE_FUSE", "1");  // live rollback wins over fp8_ar
            CHECK(rnc(fy, f8).code == ErrorCode::Unsupported);
        }
#if !STATOR_HAS_CUDA
        // Host-fallback build: structurally valid FP8 (with / without MXF4) -> Unsupported (no host FP8 emulation).
        CHECK(rnc(fy, f8).code == ErrorCode::Unsupported);
        CHECK(f8_code([](CollectiveResNorm& b) { b.y_discard = true; }) == ErrorCode::Unsupported);
#endif
        CHECK(c.healthy() && c.completed_seq() == 0);
    }
    // The CollectiveBackend default (backends without a fused path) reports Unsupported.
    {
        std::unique_ptr<CollectiveBackend> nc;
        CHECK_OK(CollectiveBackend::create_null(&nc));
        CollectiveResNorm rn;
        rn.rows    = 1;
        rn.d_model = 8;
        CHECK(nc->all_reduce_bf16_res_norm(fake.slice(0, 16), rn, ns).code == ErrorCode::Unsupported);
    }
    if (p.c[0]->gpu_ready()) {
        std::printf("  -> PASS (GPU-mapped staging available)\n");
        return;
    }
    // Valid arguments but no GPU mapping: Unsupported, never a launch.
    CHECK(p.c[0]->all_reduce_f32(fake, 1024, ns).code == ErrorCode::Unsupported);
    CHECK(p.c[1]->all_reduce_bf16(fake, 2048, ns).code == ErrorCode::Unsupported);
    CHECK(p.c[0]->all_gather_bf16(fake.slice(0, 1024), fake.slice(0, 4096), 512, ns).code ==
          ErrorCode::Unsupported);  // rank 0 in-place gather is valid -> reaches the GPU-mapping check
    {
        CollectiveHcWrite hw;
        hw.x        = fake.slice(0, 2048);
        hw.inj      = fake.slice(2048, 256);
        hw.rows     = 2;
        hw.d_model  = 8;
        hw.hc_count = 4;
        CHECK(p.c[1]->all_reduce_bf16_hc_write(fake.slice(3072, 64), hw, ns).code == ErrorCode::Unsupported);
        CollectiveResNorm rn;
        rn.post_w  = fake.slice(256, 16);
        rn.h_inout = fake.slice(0, 64);
        rn.rows    = 2;
        rn.d_model = 8;
        CHECK(p.c[0]->all_reduce_bf16_res_norm(fake.slice(3072, 64), rn, ns).code == ErrorCode::Unsupported);
        // Structurally valid fused MXF4 without a mapped device: Unsupported (CC unknown), never a launch.
        CHECK(p.c[1]->all_reduce_bf16_res_norm(fake.slice(3072, 256), mx_contract_base(fake), ns).code ==
              ErrorCode::Unsupported);
        // Structurally valid FP8 wire without a mapped device: Unsupported (CC unknown), never a launch.
        CHECK(p.c[0]->all_reduce_bf16_res_norm(fake.slice(3072, 512), fp8_contract_base(fake), ns).code ==
              ErrorCode::Unsupported);
    }
    std::printf("  -> PASS (staging not GPU-mapped: collectives report Unsupported)\n");
}

// ================================================================================================
// 7. GPU all_reduce / all_gather sanity (2 threads, loopback, single device)
// ================================================================================================
void test_loopback_gpu(CudaDevice& dev) {
    std::printf("[TEST 7] loopback GPU all_reduce f32 / bf16, all_gather bf16, out-of-place, multi-chunk...\n");
    // 16 KiB staging -> 4 x 4 KiB slots: 1024 f32 / 2048 bf16 elements per chunk, so n = 5000 spans several chunks
    // (payloads <= 64 KiB: single-CTA path; the slot index wraps the 4-slot ring every 4 chunks).
    Pair p = make_pair(40400, test_opts(16 * kKiB));
    CHECK(p.c[0]->gpu_ready() && p.c[1]->gpu_ready());
    constexpr size_t n = 5000;
    uint64_t         seq_after[2] = {0, 0};

    on_both([&](int r) {
        RoceCollective&             c = *p.c[r];
        std::unique_ptr<CudaStream> s;
        CHECK_OK(CudaStream::create(dev, &s));
        CudaBuffer f32, bf, gat, outp;
        CHECK_OK(dev.alloc_device(n * 4, 256, &f32));
        CHECK_OK(dev.alloc_device(n * 2, 256, &bf));
        CHECK_OK(dev.alloc_device(n * 4, 256, &gat));
        CHECK_OK(dev.alloc_device(n * 4, 256, &outp));
        // Wait for both ranks to complete synchronous cudaMalloc before either launches a spinning loopback kernel.
        CHECK_OK(c.barrier());

        // f32 in place: rank0 k/4, rank1 k/4 + 1000 -> exact k/2 + 1000.
        std::vector<float> hf(n);
        for (size_t i = 0; i < n; ++i) hf[i] = static_cast<float>(i % 97) * 0.25f + static_cast<float>(r) * 1000.0f;
        CHECK_OK(s->copy_h2d_async(f32.view(), hf.data(), n * 4));
        CHECK_OK(c.all_reduce_f32(f32.view(), n, *s));
        std::vector<float> got(n);
        CHECK_OK(s->copy_d2h_async(got.data(), f32.view(), n * 4));
        CHECK_OK(s->synchronize());
        CHECK_HEALTHY(c);
        for (size_t i = 0; i < n; ++i) CHECK(got[i] == static_cast<float>(i % 97) * 0.5f + 1000.0f);

        // bf16 in place: small integers (exact): rank0 k, rank1 16 + k -> 16 + 2k.
        std::vector<uint16_t> hb(n);
        auto bf_of = [](float f) {
            uint32_t u;
            std::memcpy(&u, &f, 4);
            return static_cast<uint16_t>(u >> 16);  // exact for small integers
        };
        for (size_t i = 0; i < n; ++i) hb[i] = bf_of(static_cast<float>(i % 13) + static_cast<float>(r) * 16.0f);
        CHECK_OK(s->copy_h2d_async(bf.view(), hb.data(), n * 2));
        CHECK_OK(c.all_reduce_bf16(bf.view(), n, *s));
        std::vector<uint16_t> gb(n);
        CHECK_OK(s->copy_d2h_async(gb.data(), bf.view(), n * 2));
        CHECK_OK(s->synchronize());
        CHECK_HEALTHY(c);
        for (size_t i = 0; i < n; ++i) {
            const uint16_t exp = bf_of(16.0f + 2.0f * static_cast<float>(i % 13));
            if (gb[i] != exp) {
                std::fprintf(stderr, "BF16 MISMATCH r=%d i=%zu got=0x%04x exp=0x%04x (in0=0x%04x in1=0x%04x)\n",
                             r, i, static_cast<unsigned>(gb[i]), static_cast<unsigned>(exp),
                             static_cast<unsigned>(bf_of(static_cast<float>(i % 13))),
                             static_cast<unsigned>(bf_of(static_cast<float>(i % 13) + 16.0f)));
                CHECK(gb[i] == exp);
            }
        }

        // all_gather bf16: recv[rank * n + i] = rank's input.
        for (size_t i = 0; i < n; ++i) hb[i] = static_cast<uint16_t>(i * 7 + static_cast<size_t>(r) * 50000);
        CHECK_OK(s->copy_h2d_async(bf.view(), hb.data(), n * 2));
        CHECK_OK(c.all_gather_bf16(bf.view(), gat.view(), n, *s));
        std::vector<uint16_t> gg(2 * n);
        CHECK_OK(s->copy_d2h_async(gg.data(), gat.view(), 2 * n * 2));
        CHECK_OK(s->synchronize());
        CHECK_HEALTHY(c);
        for (size_t q = 0; q < 2; ++q) {
            for (size_t i = 0; i < n; ++i) CHECK(gg[q * n + i] == static_cast<uint16_t>(i * 7 + q * 50000));
        }

        // Out-of-place f32 (send untouched).
        for (size_t i = 0; i < n; ++i) hf[i] = static_cast<float>(i) * (r == 0 ? 1.0f : -0.5f);
        CHECK_OK(s->copy_h2d_async(f32.view(), hf.data(), n * 4));
        CHECK_OK(c.all_reduce(f32.view(), outp.view(), n, DType::F32, *s));
        std::vector<float> send_back(n);
        CHECK_OK(s->copy_d2h_async(got.data(), outp.view(), n * 4));
        CHECK_OK(s->copy_d2h_async(send_back.data(), f32.view(), n * 4));
        CHECK_OK(s->synchronize());
        CHECK_HEALTHY(c);
        for (size_t i = 0; i < n; ++i) {
            CHECK(got[i] == static_cast<float>(i) * 1.0f + static_cast<float>(i) * -0.5f);
            CHECK(send_back[i] == hf[i]);
        }

        // One-sided argument errors never ring the doorbell (safe to call on one rank only).
        CHECK_OK(c.all_reduce_f32(f32.view(), 0, *s));
        CHECK(c.all_reduce_f32(f32.view(), n + 1, *s).code == ErrorCode::InvalidArgument);
        CHECK(c.all_reduce_f32(f32.view(), SIZE_MAX, *s).code == ErrorCode::InvalidArgument);
        CHECK(c.all_reduce_bf16(BufferView{}, 1, *s).code == ErrorCode::InvalidArgument);
        CHECK(c.all_gather_bf16(bf.view(), bf.view(), n, *s).code == ErrorCode::InvalidArgument);  // recv too small
        CHECK(c.all_reduce(f32.view(0, 4 * 100), f32.view(4, 4 * 100), 100, DType::F32, *s).code ==
              ErrorCode::InvalidArgument);  // partial overlap
        CHECK(c.all_reduce(f32.view(2, 400), outp.view(), 10, DType::F32, *s).code ==
              ErrorCode::InvalidArgument);  // misaligned
        CHECK(c.all_reduce(f32.view(), outp.view(), 10, DType::F16, *s).code == ErrorCode::Unsupported);
        CHECK(c.healthy());
        seq_after[r] = c.completed_seq();
        // Wait for both ranks to drain kernels before CudaBuffer destructors run synchronous cudaFree.
        CHECK_OK(c.barrier());
    });
    // f32: 5 chunks, bf16: 3, gather: 3, out-of-place f32: 5 -> 16 doorbells per rank.
    CHECK(seq_after[0] == 16 && seq_after[1] == 16);
    std::printf("  -> PASS\n");
}

// ================================================================================================
// 8. v24: fused all_reduce_bf16_hc_write, multi-CTA pipeline (> 64 KiB, >= 9 chunks), STATOR_NO_V24_ROCE_FAST
// ================================================================================================
float h_bf2f(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float          f;
    std::memcpy(&f, &u, 4);
    return f;
}
uint32_t h_f32_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}
// __float2bfloat16_rn (the all-reduce sum rounding): RNE, canonical NaN.
uint16_t h_f2bf_rn(float f) {
    uint32_t u = h_f32_bits(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FFFu;
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}
// qw4_f2bf (the HcWrite rounding): RNE, NaN quieted with its payload.
uint16_t h_f2bf_q(float f) {
    uint32_t u = h_f32_bits(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}
uint16_t h_bf16_sum(uint16_t r0, uint16_t r1) { return h_f2bf_rn(h_bf2f(r0) + h_bf2f(r1)); }
// qw4_hc_write_elem: X <- rA(X + rA(y * inj)).
uint16_t h_hc_elem(uint16_t x, float y, float inj) {
    const float t = h_bf2f(h_f2bf_q(y * inj));
    return h_f2bf_q(h_bf2f(x) + t);
}

struct Xs {
    uint32_t s;
    uint32_t next() {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        return s;
    }
};
// Finite BF16, |x| in [2^-7, 2^8), random sign, 1/16 signed zeros: exercises RNE in sums and products (no NaN, no
// subnormal products), so the host reference is bit-exact against the GPU.
uint16_t rand_bf16(Xs& x) {
    const uint32_t v = x.next();
    if ((v & 15u) == 0u) return (v & 16u) != 0u ? 0x8000u : 0u;
    const uint32_t sign = (v >> 31) << 15;
    const uint32_t ex   = 120u + ((v >> 8) % 15u);
    const uint32_t man  = (v >> 16) & 0x7Fu;
    return static_cast<uint16_t>(sign | (ex << 7) | man);
}
uint32_t rand_f32_bits(Xs& x) {
    const uint32_t v  = x.next();
    const uint32_t ex = 100u + (x.next() % 51u);  // |x| ~ 2^-27 .. 2^24
    return (v & 0x80000000u) | (ex << 23) | (v & 0x7FFFFFu);
}

constexpr uint64_t kV24Staging = 16 * kKiB;
constexpr uint64_t kV24Slot    = kV24Staging / roce::kRoceSlots;  // 4 KiB: 2048 BF16 / 1024 F32 per chunk

struct V24Rank {
    std::unique_ptr<CudaStream> s;
    CudaBuffer                  y, y2, x, inj, big, out;
};

struct HcCase {
    uint32_t rows;
    uint32_t d_model;
    uint32_t hc_count;
    uint32_t x_row_stride;  // 0 = hc_count * d_model
    uint32_t inj_stride;    // 0 = hc_count
    bool     y_discard;
};

template <class T>
bool same_bits(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0);
}

// Fused hc_write vs the unfused pair (all_reduce_bf16 on the same partial y + host qw4_hc_write over its output),
// both ranks, bitwise. X / inj are replicated (identical on both ranks), y is each rank's partial.
void run_hc_case(Pair& p, V24Rank rk[2], const HcCase& hc, uint32_t salt) {
    const uint64_t n      = static_cast<uint64_t>(hc.rows) * hc.d_model;
    const uint64_t dm     = hc.d_model;
    const uint64_t x_rs   = hc.x_row_stride != 0 ? hc.x_row_stride : static_cast<uint64_t>(hc.hc_count) * dm;
    const uint64_t inj_s  = hc.inj_stride != 0 ? hc.inj_stride : hc.hc_count;
    const uint64_t x_el   = hc.rows != 0 ? (hc.rows - 1u) * x_rs + static_cast<uint64_t>(hc.hc_count) * dm : 0;
    const uint64_t inj_el = hc.rows != 0 ? (hc.rows - 1u) * inj_s + hc.hc_count : 0;
    CHECK(n * 2 <= rk[0].y.size && x_el * 2 <= rk[0].x.size && inj_el * 2 <= rk[0].inj.size);
    Xs rng{0x2545F491u ^ (salt * 0x9E3779B9u)};
    std::vector<uint16_t> y_in[2] = {std::vector<uint16_t>(n), std::vector<uint16_t>(n)};
    std::vector<uint16_t> x0(x_el), inj(inj_el);
    for (int r = 0; r < 2; ++r) {
        for (auto& v : y_in[r]) v = rand_bf16(rng);
    }
    for (auto& v : x0) v = rand_bf16(rng);
    for (auto& v : inj) v = rand_bf16(rng);

    std::vector<uint16_t> y_out[2], x_out[2], y_unfused[2];
    uint64_t              seq0[2] = {0, 0}, seq1[2] = {0, 0};
    on_both([&](int r) {
        V24Rank&        k = rk[r];
        RoceCollective& c = *p.c[r];
        seq0[r]           = c.completed_seq();
        y_out[r].assign(n, 0);
        x_out[r].assign(x_el, 0);
        y_unfused[r].assign(n, 0);
        CollectiveHcWrite w;
        w.x            = k.x.view();
        w.inj          = k.inj.view();
        w.rows         = hc.rows;
        w.d_model      = hc.d_model;
        w.hc_count     = hc.hc_count;
        w.x_row_stride = hc.x_row_stride;
        w.inj_stride   = hc.inj_stride;
        w.y_stride     = (salt & 1u) != 0u ? hc.d_model : 0u;  // both spellings of a contiguous y
        w.y_discard    = hc.y_discard;
        if (n > 0) {
            CHECK_OK(k.s->copy_h2d_async(k.y.view(), y_in[r].data(), n * 2));
            CHECK_OK(k.s->copy_h2d_async(k.x.view(), x0.data(), x_el * 2));
            CHECK_OK(k.s->copy_h2d_async(k.inj.view(), inj.data(), inj_el * 2));
        }
        CHECK_OK(c.all_reduce_bf16_hc_write(k.y.view(), w, *k.s));
        if (n > 0) {
            CHECK_OK(k.s->copy_d2h_async(y_out[r].data(), k.y.view(), n * 2));
            CHECK_OK(k.s->copy_d2h_async(x_out[r].data(), k.x.view(), x_el * 2));
            // Unfused reference collective: all_reduce_bf16 of the same partial y.
            CHECK_OK(k.s->copy_h2d_async(k.y2.view(), y_in[r].data(), n * 2));
            CHECK_OK(c.all_reduce_bf16(k.y2.view(), static_cast<size_t>(n), *k.s));
            CHECK_OK(k.s->copy_d2h_async(y_unfused[r].data(), k.y2.view(), n * 2));
        }
        CHECK_OK(k.s->synchronize());
        CHECK_HEALTHY(c);
        seq1[r] = c.completed_seq();
    });
    const uint64_t chunk  = p.c[0]->slot_bytes() / 2;
    const uint64_t chunks = (n + chunk - 1) / chunk;
    for (int r = 0; r < 2; ++r) CHECK(seq1[r] - seq0[r] == 2 * chunks);  // fused + unfused, identical chunking

    std::vector<uint16_t> y_red(n);
    for (uint64_t i = 0; i < n; ++i) y_red[i] = h_bf16_sum(y_in[0][i], y_in[1][i]);
    CHECK(same_bits(y_unfused[0], y_red) && same_bits(y_unfused[1], y_red));
    std::vector<uint16_t> x_ref = x0;  // qw4_hc_write over the unfused all_reduce_bf16 output
    for (uint64_t idx = 0; idx < n; ++idx) {
        const uint64_t row = idx / dm;
        const uint64_t col = idx % dm;
        const float    yv  = h_bf2f(y_unfused[0][idx]);
        for (uint64_t s = 0; s < hc.hc_count; ++s) {
            const uint64_t xi = row * x_rs + s * dm + col;
            x_ref[xi]         = h_hc_elem(x_ref[xi], yv, h_bf2f(inj[row * inj_s + s]));
        }
    }
    for (int r = 0; r < 2; ++r) {
        if (!same_bits(x_out[r], x_ref)) {
            for (uint64_t i = 0; i < x_el; ++i) {
                if (x_out[r][i] != x_ref[i]) {
                    std::fprintf(stderr, "HC MISMATCH rank %d rows=%u d=%u hc=%u x[%llu] got 0x%04x ref 0x%04x\n", r,
                                 hc.rows, hc.d_model, hc.hc_count, static_cast<unsigned long long>(i),
                                 static_cast<unsigned>(x_out[r][i]), static_cast<unsigned>(x_ref[i]));
                    break;
                }
            }
            CHECK(same_bits(x_out[r], x_ref));
        }
        // y_discard skips the writeback: y keeps the rank's partial; otherwise y == the unfused reduced y.
        CHECK(same_bits(y_out[r], hc.y_discard ? y_in[r] : y_red));
    }
    std::printf("  hc_write rows=%u d_model=%u hc=%u x_rs=%llu inj_s=%llu discard=%d chunks=%llu path=%s: OK\n",
                hc.rows, hc.d_model, hc.hc_count, static_cast<unsigned long long>(x_rs),
                static_cast<unsigned long long>(inj_s), hc.y_discard ? 1 : 0, static_cast<unsigned long long>(chunks),
                roce::use_pipeline(n * 2, roce::roce_v24_fast_enabled()) ? "pipeline" : "single-CTA");
}

struct LargeOut {
    std::vector<uint32_t> f32[2];
    std::vector<uint16_t> bf[2];
    std::vector<uint16_t> gat[2];
};

// > 64 KiB collectives on 4 KiB slots: f32 in place (49 chunks), bf16 out of place (35), gather in place (20).
LargeOut run_large(Pair& p, V24Rank rk[2], uint32_t salt) {
    constexpr size_t nf = 50000, nb = 70000, ng = 40000;
    Xs                    rng{0x68E31DA4u ^ (salt * 0x85EBCA6Bu)};
    std::vector<uint32_t> fin[2] = {std::vector<uint32_t>(nf), std::vector<uint32_t>(nf)};
    std::vector<uint16_t> bin[2] = {std::vector<uint16_t>(nb), std::vector<uint16_t>(nb)};
    std::vector<uint16_t> gin[2] = {std::vector<uint16_t>(ng), std::vector<uint16_t>(ng)};
    for (int r = 0; r < 2; ++r) {
        for (auto& v : fin[r]) v = rand_f32_bits(rng);
        for (auto& v : bin[r]) v = rand_bf16(rng);
        for (auto& v : gin[r]) v = static_cast<uint16_t>(rng.next());
    }
    LargeOut o;
    uint64_t seq0[2] = {0, 0}, seq1[2] = {0, 0};
    on_both([&](int r) {
        V24Rank&        k = rk[r];
        RoceCollective& c = *p.c[r];
        seq0[r]           = c.completed_seq();
        o.f32[r].assign(nf, 0);
        o.bf[r].assign(nb, 0);
        o.gat[r].assign(2 * ng, 0);
        CHECK_OK(k.s->copy_h2d_async(k.big.view(), fin[r].data(), nf * 4));
        CHECK_OK(c.all_reduce_f32(k.big.view(0, nf * 4), nf, *k.s));
        CHECK_OK(k.s->copy_d2h_async(o.f32[r].data(), k.big.view(), nf * 4));
        CHECK_OK(k.s->copy_h2d_async(k.big.view(), bin[r].data(), nb * 2));
        CHECK_OK(c.all_reduce(k.big.view(0, nb * 2), k.out.view(0, nb * 2), nb, DType::BF16, *k.s));
        CHECK_OK(k.s->copy_d2h_async(o.bf[r].data(), k.out.view(), nb * 2));
        const BufferView send = k.out.view(static_cast<uint64_t>(r) * ng * 2, ng * 2);  // in-place gather
        CHECK_OK(k.s->copy_h2d_async(send, gin[r].data(), ng * 2));
        CHECK_OK(c.all_gather_bf16(send, k.out.view(0, 2 * ng * 2), ng, *k.s));
        CHECK_OK(k.s->copy_d2h_async(o.gat[r].data(), k.out.view(), 2 * ng * 2));
        CHECK_OK(k.s->synchronize());
        CHECK_HEALTHY(c);
        seq1[r] = c.completed_seq();
    });
    const uint64_t chunks = (nf + 1023) / 1024 + (nb + 2047) / 2048 + (ng + 2047) / 2048;
    CHECK(chunks == 104);
    for (int r = 0; r < 2; ++r) {
        CHECK(seq1[r] - seq0[r] == chunks);
        for (size_t i = 0; i < nf; ++i) {
            float a, b;
            std::memcpy(&a, &fin[0][i], 4);
            std::memcpy(&b, &fin[1][i], 4);
            CHECK(o.f32[r][i] == h_f32_bits(a + b));  // finite inputs: rank-0-first IEEE sum, bitwise
        }
        for (size_t i = 0; i < nb; ++i) CHECK(o.bf[r][i] == h_bf16_sum(bin[0][i], bin[1][i]));
        CHECK(std::memcmp(o.gat[r].data(), gin[0].data(), ng * 2) == 0);
        CHECK(std::memcmp(o.gat[r].data() + ng, gin[1].data(), ng * 2) == 0);
    }
    return o;
}

void test_loopback_gpu_v24(CudaDevice& dev) {
    std::printf("[TEST 8] v24 fused all_reduce_bf16_hc_write + multi-CTA pipeline (>= 9 chunks) + "
                "STATOR_NO_V24_ROCE_FAST rollback...\n");
    Pair p = make_pair(40500, test_opts(kV24Staging));
    CHECK(p.c[0]->slot_bytes() == kV24Slot && p.c[1]->slot_bytes() == kV24Slot);
    V24Rank rk[2];
    on_both([&](int r) {
        V24Rank& k = rk[r];
        CHECK_OK(CudaStream::create(dev, &k.s));
        CHECK_OK(dev.alloc_device(4 * kMiB, 256, &k.y));   // replay shape rows=503 x d=2085: 2,097,510 B
        CHECK_OK(dev.alloc_device(4 * kMiB, 256, &k.y2));
        CHECK_OK(dev.alloc_device(8 * kMiB, 256, &k.x));   // replay shape X: 503 x 2 x 2085 x 2 B = 4,195,020 B
        CHECK_OK(dev.alloc_device(16 * kKiB, 256, &k.inj));
        CHECK_OK(dev.alloc_device(256 * kKiB, 256, &k.big));
        CHECK_OK(dev.alloc_device(512 * kKiB, 256, &k.out));
        // Both ranks finish their synchronous allocations before either launches a spinning doorbell kernel.
        CHECK_OK(p.c[r]->barrier());
    });
    // 4 KiB slots -> 2048 BF16 per chunk; payloads > 64 KiB take the multi-CTA pipeline.
    const HcCase cases[] = {
        {1, 1, 1, 0, 0, false},                  // single element
        {3, 37, 4, 0, 0, false},                 // odd d_model, 1 chunk
        {2, 2048, 4, 0, 0, true},                // decode c = 2, y_discard
        {16, 200, 2, 2 * 200 + 3, 5, false},     // 2 chunks, boundary splits a row, padded X / inj strides
        {16, 2048, 4, 0, 0, false},              // exactly 64 KiB: single-CTA, 16 chunks (4-slot ring wraps 4x)
        {40, 1000, 3, 3 * 1000 + 5, 6, false},   // 80 KB: pipeline, 20 chunks, rows split across chunks
        {40, 1000, 3, 3 * 1000 + 5, 6, true},    // same, y_discard
        {9, 4099, 4, 0, 0, false},               // odd d_model (non-uint4 rows), pipeline, 19 chunks
        {33, 1023, 1, 0, 0, false},              // hc_count 1, pipeline, 17 chunks
        {0, 2048, 4, 0, 0, false},               // rows == 0: no-op, no doorbell
    };
    uint32_t salt = 1;
    for (const HcCase& hc : cases) run_hc_case(p, rk, hc, salt++);
    // Deterministic regressions: the exact prop_collective_roce replay shapes from the 9f20301 Spark run (even salt ->
    // y_stride 0, odd salt -> y_stride = d_model, matching each replay). On 4 KiB slots they run 513 / 127 chunks.
    run_hc_case(p, rk, HcCase{503, 2085, 2, 0, 0, false}, 200);       // y 2,097,510 B, pipeline
    run_hc_case(p, rk, HcCase{67, 3876, 2, 7759, 5, true}, 201);      // y_discard, padded strides, pipeline
    // Wave 3 uint4 fast path, Qwen4 geometry (d_model 2048, hc 4): decode R = 1..16 (single-CTA) and prefill R = 128 /
    // 256 (pipeline, 128 / 256 chunks on 4 KiB slots, every chunk boundary splits the index space at a multiple of 8).
    {
        const uint32_t rows_list[] = {1, 2, 3, 7, 8, 16, 128, 256};
        for (const uint32_t rows : rows_list) {
            run_hc_case(p, rk, HcCase{rows, 2048, 4, 0, 0, (rows & 1u) != 0u}, 300 + rows);
        }
        run_hc_case(p, rk, HcCase{64, 2048, 4, 4 * 2048 + 8, 4, false}, 299);  // padded (8-aligned) X rows: vector
        run_hc_case(p, rk, HcCase{64, 2048, 4, 4 * 2048 + 4, 4, false}, 298);  // non-8 X stride: scalar fallback
    }
    const LargeOut fast = run_large(p, rk, 77);
    std::printf("  large f32 / bf16 / gather (49 + 35 + 20 chunks, fast path): OK\n");

    // Live rollback: hc_write -> Unsupported (nothing rung), every other collective takes the v23 1-CTA kernel and is
    // bitwise identical to the v24 pipeline result for the same inputs.
    {
        EnvGuard g("STATOR_NO_V24_ROCE_FAST", "1");
        uint64_t seq0[2] = {0, 0}, seq1[2] = {0, 0};
        on_both([&](int r) {
            V24Rank&          k = rk[r];
            CollectiveHcWrite w;
            w.x        = k.x.view();
            w.inj      = k.inj.view();
            w.rows     = 4;
            w.d_model  = 2048;
            w.hc_count = 4;
            seq0[r]    = p.c[r]->completed_seq();
            CHECK(p.c[r]->all_reduce_bf16_hc_write(k.y.view(), w, *k.s).code == ErrorCode::Unsupported);
            seq1[r] = p.c[r]->completed_seq();
        });
        CHECK(seq0[0] == seq1[0] && seq0[1] == seq1[1]);
        const LargeOut slow = run_large(p, rk, 77);
        for (int r = 0; r < 2; ++r) {
            CHECK(same_bits(slow.f32[r], fast.f32[r]) && same_bits(slow.bf[r], fast.bf[r]) &&
                  same_bits(slow.gat[r], fast.gat[r]));
        }
        std::printf("  STATOR_NO_V24_ROCE_FAST=1: hc_write Unsupported, v23 1-CTA results bitwise == v24: OK\n");
    }
    // The fast path resumes after the rollback window (dev_seq / slot ring stay consistent across mixed paths).
    run_hc_case(p, rk, cases[5], 99);
    run_hc_case(p, rk, cases[3], 100);
    on_both([&](int r) {
        CHECK(p.c[r]->healthy());
        CHECK_OK(rk[r].s->synchronize());
        CHECK_OK(p.c[r]->barrier());  // both ranks idle before the CudaBuffer destructors run synchronous cudaFree
    });
    std::printf("  -> PASS\n");
}

// ================================================================================================
// 9. v24 Wave 3: uint4 fused hc_write on the DEFAULT geometry (16 MiB staging = 4 x 4 MiB slots), Qwen4 d_model 2048,
//    hc 4, R = 1 .. 4096 (4096 rows = 16 MiB = 4 chunks: multi-chunk pipeline with lookahead), y_discard both ways.
// ================================================================================================
void test_loopback_gpu_v24_wave3(CudaDevice& dev) {
    std::printf("[TEST 9] v24 Wave 3 uint4 hc_write, default 16 MiB staging, d_model 2048 hc 4, R = 1 .. 4096...\n");
    Pair p = make_pair(40600, test_opts(roce::kRoceDefaultStaging));
    CHECK(p.c[0]->slot_bytes() == roce::kRoceDefaultStaging / roce::kRoceSlots);
    V24Rank rk[2];
    on_both([&](int r) {
        V24Rank& k = rk[r];
        CHECK_OK(CudaStream::create(dev, &k.s));
        CHECK_OK(dev.alloc_device(16 * kMiB, 256, &k.y));   // 4096 x 2048 BF16
        CHECK_OK(dev.alloc_device(16 * kMiB, 256, &k.y2));
        CHECK_OK(dev.alloc_device(64 * kMiB, 256, &k.x));   // 4096 x 4 x 2048 BF16
        CHECK_OK(dev.alloc_device(64 * kKiB, 256, &k.inj));
        CHECK_OK(p.c[r]->barrier());
    });
    const uint32_t rows_list[] = {1, 4, 16, 33, 128, 512, 2048, 4096};
    for (const uint32_t rows : rows_list) {
        run_hc_case(p, rk, HcCase{rows, 2048, 4, 0, 0, (rows & 1u) != 0u}, 400 + rows);
        run_hc_case(p, rk, HcCase{rows, 2048, 4, 0, 0, (rows & 1u) == 0u}, 500 + rows);
    }
    run_hc_case(p, rk, HcCase{2048, 2051, 4, 0, 0, false}, 600);  // odd d_model, 2 chunks: scalar path at scale
    on_both([&](int r) {
        CHECK(p.c[r]->healthy());
        CHECK_OK(rk[r].s->synchronize());
        CHECK_OK(p.c[r]->barrier());
    });
    std::printf("  -> PASS\n");
}

// ================================================================================================
// 10. Wave D lane D1: fused all_reduce_bf16_res_norm == all_reduce_bf16 + mg_centered_rmsnorm_res_add_exact
// ================================================================================================
// Host replica of mg_rmsnorm_res_add_kernel (256 threads / row): thread t accumulates i = t, t + 256, ... with
// fma(x, x, acc); warp xor butterfly 16..1 (lane l: v[l] + v[l ^ off]); warp partials 0..7 in order. Every other step is
// a single IEEE op (no multiply feeding an add outside std::fma), so FP contraction cannot change the bits. Finite
// inputs only (host and GPU NaN payload propagation differ; the property suite covers NaN with a GPU replica).
float rn_row_sumsq(const float* xs, uint32_t dim) {
    float s = 0.0f;
    for (uint32_t w = 0; w < 8u; ++w) {
        float v[32];
        for (uint32_t l = 0; l < 32u; ++l) {
            float acc = 0.0f;
            for (uint32_t i = w * 32u + l; i < dim; i += 256u) acc = std::fma(xs[i], xs[i], acc);
            v[l] = acc;
        }
        for (uint32_t off = 16u; off > 0u; off >>= 1) {
            float nv[32];
            for (uint32_t l = 0; l < 32u; ++l) nv[l] = v[l] + v[l ^ off];
            std::memcpy(v, nv, sizeof(v));
        }
        s = (w == 0u) ? v[0] : s + v[0];
    }
    return s;
}
float rn_inv(float ss, uint32_t dim, float eps) { return 1.0f / std::sqrt(ss / static_cast<float>(dim) + eps); }
float rn_apply(float x, float inv, uint16_t w_bits, bool centered) {
    const float y = x * inv;
    const float w = h_bf2f(w_bits);
    return centered ? y * (1.0f + w) : y * w;
}
// h <- rA(h + rA(norm(y_red))), x_out <- rA(next_norm(h)) when next_w != nullptr.
void rn_reference(const std::vector<uint16_t>& y_red, const std::vector<uint16_t>& post_w, std::vector<uint16_t>* h,
                  const std::vector<uint16_t>* next_w, std::vector<uint16_t>* x_out, uint32_t rows, uint32_t dm,
                  float post_eps, float next_eps, bool post_c, bool next_c) {
    std::vector<float> xs(dm);
    for (uint32_t r = 0; r < rows; ++r) {
        const uint64_t base = static_cast<uint64_t>(r) * dm;
        for (uint32_t i = 0; i < dm; ++i) xs[i] = h_bf2f(y_red[base + i]);
        const float inv = rn_inv(rn_row_sumsq(xs.data(), dm), dm, post_eps);
        for (uint32_t i = 0; i < dm; ++i) {
            const float    n  = h_bf2f(h_f2bf_q(rn_apply(xs[i], inv, post_w[i], post_c)));
            const uint16_t hb = h_f2bf_q(h_bf2f((*h)[base + i]) + n);
            (*h)[base + i]    = hb;
            xs[i]             = h_bf2f(hb);
        }
        if (next_w == nullptr) continue;
        const float inv2 = rn_inv(rn_row_sumsq(xs.data(), dm), dm, next_eps);
        for (uint32_t i = 0; i < dm; ++i) (*x_out)[base + i] = h_f2bf_q(rn_apply(xs[i], inv2, (*next_w)[i], next_c));
    }
}

struct RnCase {
    uint32_t rows;
    uint32_t d_model;
    bool     post_centered;
    bool     next_centered;
    bool     next;
    bool     y_discard;
};

struct RnValues {
    std::vector<uint16_t> y[2], h0, pw, nw;
    float                 post_eps = 1e-6f, next_eps = 1e-5f;
};

RnValues rn_values(const RnCase& c, uint32_t salt) {
    const uint64_t n = static_cast<uint64_t>(c.rows) * c.d_model;
    Xs             rng{0x3C6EF372u ^ (salt * 0x9E3779B9u)};
    RnValues       v;
    for (int r = 0; r < 2; ++r) {
        v.y[r].resize(n);
        for (auto& e : v.y[r]) e = rand_bf16(rng);
    }
    v.h0.resize(n);
    v.pw.resize(c.d_model);
    v.nw.resize(c.d_model);
    for (auto& e : v.h0) e = rand_bf16(rng);
    for (auto& e : v.pw) e = rand_bf16(rng);
    for (auto& e : v.nw) e = rand_bf16(rng);
    v.post_eps = (salt & 1u) != 0u ? 1e-8f : 1e-6f;
    v.next_eps = (salt & 2u) != 0u ? 1e-5f : 1e-6f;
    return v;
}

CollectiveResNorm rn_desc(const RnCase& c, const RnValues& v, const BufferView& pw, const BufferView& h,
                          const BufferView& nw, const BufferView& x) {
    CollectiveResNorm d;
    d.post_w        = pw;
    d.h_inout       = h;
    d.next_w        = c.next ? nw : BufferView{};
    d.x_out         = c.next ? x : BufferView{};
    d.rows          = c.rows;
    d.d_model       = c.d_model;
    d.post_eps      = v.post_eps;
    d.next_eps      = v.next_eps;
    d.post_centered = c.post_centered;
    d.next_centered = c.next_centered;
    d.y_discard     = c.y_discard;
    return d;
}

// Fused outputs (per rank) vs the unfused all_reduce_bf16 output + the host replica, bitwise.
void rn_check(const RnCase& c, const RnValues& v, const std::vector<uint16_t> y_unfused[2],
              const std::vector<uint16_t> y_f[2], const std::vector<uint16_t> h_f[2],
              const std::vector<uint16_t> x_f[2]) {
    const uint64_t        n = static_cast<uint64_t>(c.rows) * c.d_model;
    std::vector<uint16_t> y_red(n);
    for (uint64_t i = 0; i < n; ++i) y_red[i] = h_bf16_sum(v.y[0][i], v.y[1][i]);
    CHECK(same_bits(y_unfused[0], y_red) && same_bits(y_unfused[1], y_red));
    std::vector<uint16_t> h_ref = v.h0, x_ref(n, 0);
    rn_reference(y_red, v.pw, &h_ref, c.next ? &v.nw : nullptr, &x_ref, c.rows, c.d_model, v.post_eps, v.next_eps,
                 c.post_centered, c.next_centered);
    for (int r = 0; r < 2; ++r) {
        if (!same_bits(h_f[r], h_ref)) {
            for (uint64_t i = 0; i < n; ++i) {
                if (h_f[r][i] != h_ref[i]) {
                    std::fprintf(stderr, "RES_NORM h MISMATCH rank %d rows=%u d=%u h[%llu] got 0x%04x ref 0x%04x\n",
                                 r, c.rows, c.d_model, static_cast<unsigned long long>(i),
                                 static_cast<unsigned>(h_f[r][i]), static_cast<unsigned>(h_ref[i]));
                    break;
                }
            }
            CHECK(same_bits(h_f[r], h_ref));
        }
        if (c.next) CHECK(same_bits(x_f[r], x_ref));
        CHECK(same_bits(y_f[r], c.y_discard ? v.y[r] : y_red));
    }
}

struct RnRank {
    std::unique_ptr<CudaStream> s;
    CudaBuffer                  y, y2, h, x, pw, nw;
};

void run_rn_case(Pair& p, RnRank rk[2], const RnCase& c, uint32_t salt) {
    const uint64_t n  = static_cast<uint64_t>(c.rows) * c.d_model;
    const uint64_t nb = n * 2;
    const uint64_t wb = static_cast<uint64_t>(c.d_model) * 2;
    CHECK(n > 0 && nb <= rk[0].y.size && nb <= p.c[0]->slot_bytes());
    const RnValues        v = rn_values(c, salt);
    std::vector<uint16_t> y_f[2], h_f[2], x_f[2], y_u[2];
    uint64_t              seq0[2] = {0, 0}, seq1[2] = {0, 0}, seq_mid[2] = {0, 0};
    on_both([&](int r) {
        RnRank&         k  = rk[r];
        RoceCollective& cm = *p.c[r];
        y_f[r].assign(n, 0);
        h_f[r].assign(n, 0);
        x_f[r].assign(n, 0);
        y_u[r].assign(n, 0);
        seq0[r] = cm.completed_seq();
        CHECK_OK(k.s->copy_h2d_async(k.y.view(), v.y[r].data(), nb));
        CHECK_OK(k.s->copy_h2d_async(k.h.view(), v.h0.data(), nb));
        CHECK_OK(k.s->copy_h2d_async(k.pw.view(), v.pw.data(), wb));
        CHECK_OK(k.s->copy_h2d_async(k.nw.view(), v.nw.data(), wb));
        CHECK_OK(k.s->memset_async(k.x.view(), 0, nb));
        const CollectiveResNorm d = rn_desc(c, v, k.pw.view(0, wb), k.h.view(0, nb), k.nw.view(0, wb), k.x.view(0, nb));
        CHECK_OK(cm.all_reduce_bf16_res_norm(k.y.view(0, nb), d, *k.s));
        CHECK_OK(k.s->synchronize());
        CHECK_HEALTHY(cm);
        seq_mid[r] = cm.completed_seq();
        CHECK_OK(k.s->copy_d2h_async(y_f[r].data(), k.y.view(), nb));
        CHECK_OK(k.s->copy_d2h_async(h_f[r].data(), k.h.view(), nb));
        CHECK_OK(k.s->copy_d2h_async(x_f[r].data(), k.x.view(), nb));
        // Unfused reference collective: all_reduce_bf16 of the same partial y.
        CHECK_OK(k.s->copy_h2d_async(k.y2.view(), v.y[r].data(), nb));
        CHECK_OK(cm.all_reduce_bf16(k.y2.view(0, nb), static_cast<size_t>(n), *k.s));
        CHECK_OK(k.s->copy_d2h_async(y_u[r].data(), k.y2.view(), nb));
        CHECK_OK(k.s->synchronize());
        CHECK_HEALTHY(cm);
        seq1[r] = cm.completed_seq();
    });
    for (int r = 0; r < 2; ++r) CHECK(seq_mid[r] - seq0[r] == 1 && seq1[r] - seq_mid[r] == 1);  // one chunk each
    rn_check(c, v, y_u, y_f, h_f, x_f);
    std::printf("  res_norm rows=%u d=%u post_c=%d next_c=%d next=%d discard=%d path=%s: OK\n", c.rows, c.d_model,
                c.post_centered ? 1 : 0, c.next_centered ? 1 : 0, c.next ? 1 : 0, c.y_discard ? 1 : 0,
                roce::use_pipeline(nb, true) ? "pipeline" : "single-CTA");
}

void test_loopback_gpu_res_norm(CudaDevice& dev) {
    std::printf("[TEST 10] Wave D lane D1 fused all_reduce_bf16_res_norm (single-CTA + per-row pipeline) + "
                "STATOR_NO_MG_ROCE_FUSE rollback...\n");
    Pair p = make_pair(40700, test_opts(roce::kRoceDefaultStaging));  // 4 MiB slots: up to R = 32 at d = 8192
    RnRank rk[2];
    on_both([&](int r) {
        RnRank& k = rk[r];
        CHECK_OK(CudaStream::create(dev, &k.s));
        CHECK_OK(dev.alloc_device(1 * kMiB, 256, &k.y));
        CHECK_OK(dev.alloc_device(1 * kMiB, 256, &k.y2));
        CHECK_OK(dev.alloc_device(1 * kMiB, 256, &k.h));
        CHECK_OK(dev.alloc_device(1 * kMiB, 256, &k.x));
        CHECK_OK(dev.alloc_device(64 * kKiB, 256, &k.pw));
        CHECK_OK(dev.alloc_device(64 * kKiB, 256, &k.nw));
        CHECK_OK(p.c[r]->barrier());  // both ranks allocated before either launches a spinning doorbell kernel
    });
    // rows x d sweep (d 999: scalar sum path; 1000 / 6656 / 8192: uint4 path). <= 64 KiB: single CTA; larger: the
    // multi-CTA pipeline with one combine CTA per row. The flag tuple rotates with the case index.
    const uint32_t rows_list[] = {1, 2, 4, 5, 8, 16, 31, 32};
    const uint32_t dms[]       = {256, 999, 1024, 6656};
    uint32_t       salt        = 1;
    for (const uint32_t rows : rows_list) {
        for (const uint32_t dm : dms) {
            const RnCase c{rows, dm, (salt & 1u) != 0u, (salt & 2u) != 0u, (salt & 4u) == 0u, (salt & 8u) != 0u};
            run_rn_case(p, rk, c, salt++);
        }
    }
    // Full flag cross product on one single-CTA and one pipeline shape, plus the d_model = 8192 ceiling.
    for (uint32_t f = 0; f < 16u; ++f) {
        const bool pc = (f & 1u) != 0u, nc = (f & 2u) != 0u, nx = (f & 4u) != 0u, yd = (f & 8u) != 0u;
        run_rn_case(p, rk, RnCase{4, 1024, pc, nc, nx, yd}, 100 + f);
        run_rn_case(p, rk, RnCase{32, 6656, pc, nc, nx, yd}, 200 + f);
    }
    run_rn_case(p, rk, RnCase{1, 8192, true, true, true, false}, 300);
    run_rn_case(p, rk, RnCase{32, 8192, true, false, true, true}, 301);

    // Live rollbacks: Unsupported with nothing rung; the fused path resumes afterwards.
    for (const char* flag : {"STATOR_NO_MG_ROCE_FUSE", "STATOR_NO_V24_ROCE_FAST"}) {
        EnvGuard g(flag, "1");
        uint64_t seq0[2] = {0, 0}, seq1[2] = {0, 0};
        on_both([&](int r) {
            RnRank&           k = rk[r];
            CollectiveResNorm d;
            d.post_w  = k.pw.view(0, 2048);
            d.h_inout = k.h.view();
            d.rows    = 4;
            d.d_model = 1024;
            seq0[r]   = p.c[r]->completed_seq();
            CHECK(p.c[r]->all_reduce_bf16_res_norm(k.y.view(), d, *k.s).code == ErrorCode::Unsupported);
            seq1[r] = p.c[r]->completed_seq();
        });
        CHECK(seq0[0] == seq1[0] && seq0[1] == seq1[1]);
        std::printf("  %s=1: res_norm Unsupported, nothing rung: OK\n", flag);
    }
    run_rn_case(p, rk, RnCase{8, 6656, true, true, true, false}, 400);
    run_rn_case(p, rk, RnCase{3, 1024, false, true, true, true}, 401);
    on_both([&](int r) {
        CHECK(p.c[r]->healthy());
        CHECK_OK(rk[r].s->synchronize());
        CHECK_OK(p.c[r]->barrier());  // both ranks idle before the CudaBuffer destructors run synchronous cudaFree
    });
    std::printf("  -> PASS\n");
}

// ================================================================================================
// 10b. Wave G2a: fused all_reduce_bf16_res_norm + MXF4 == unfused all_reduce_bf16_res_norm + host MXF4 quantizer
// ================================================================================================
// Host replica of the 1-pass T-term row quantizer (power-of-two row scale from the |BF16| max bits, UE4M3 block-16
// codes, E2M1 nibbles, exact residual term). Every value-defining FP step is ONE IEEE single op (mul, div standalone;
// the residual through an explicit std::fma), the rest is integer bit logic, so host FP contraction cannot change bits.
// E2M1 (cvt.rn.satfinite.e2m1x2.f32): nearest point of {0, .5, 1, 1.5, 2, 3, 4, 6}, ties to the even code, |v| > 6
// saturates to 6, sign kept (a negative value that rounds to zero gives code 8 = -0). The property suite cross-checks
// the same outputs against a GPU replica that uses the hardware cvt.
float h_f32(uint32_t u) {
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

uint32_t mx_slot(uint32_t r) { return (r & ~63u) | ((((r & 7u) << 1) | ((r >> 3) & 1u)) << 2) | ((r >> 4) & 3u); }

constexpr float kE2m1Grid[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};

uint32_t mx_e2m1_code(float v) {
    const uint32_t sign = (h_f32_bits(v) >> 31) << 3;
    const float    a    = std::fabs(v);
    uint32_t       c    = 7u;
    for (uint32_t i = 0; i < 7u; ++i) {
        const float mid = 0.5f * (kE2m1Grid[i] + kE2m1Grid[i + 1]);  // exact (dyadic)
        if (a < mid) {
            c = i;
            break;
        }
        if (a == mid) {
            c = (i % 2u == 0u) ? i : i + 1u;  // tie -> even code (even mantissa bit)
            break;
        }
    }
    return sign | c;
}

float mx_e2m1_val(uint32_t c) {
    const float m = kE2m1Grid[c & 7u];
    return (c & 8u) != 0u ? -m : m;
}

uint32_t mx_block_code(uint32_t amb) {
    if (amb == 0u) return 0u;
    const uint32_t vb = h_f32_bits(h_f32(amb) / 6.0f);
    if (vb <= 0x3C800000u) return 8u;
    if (vb >= 0x43E00000u) return 126u;
    const uint32_t c = ((vb + 0x000FFFFFu) >> 20) - 960u;
    return c > 126u ? 126u : c;
}

float mx_ue4m3_val(uint32_t c) { return c == 0u ? 0.0f : h_f32((c + 960u) << 20); }

struct MxLayout {
    uint32_t terms = 1, rows_padded = 128;
    uint64_t q_row = 0, s_term = 0, s_kt = 0;  // bytes
    uint64_t q_bytes() const { return uint64_t(rows_padded) * q_row; }
};

// Quantizes BF16 row x[0..d) as row `row` into the host images of q / s / row_scale (padded rows: call with x null).
void mx_quant_row_ref(const uint16_t* x, uint32_t d, uint32_t row, const MxLayout& L, std::vector<uint8_t>* q,
                      std::vector<uint8_t>* s, std::vector<float>* rs) {
    const uint32_t T    = L.terms;
    const uint32_t slot = mx_slot(row);
    uint8_t*       qrow = q->data() + uint64_t(row) * L.q_row;
    auto s_byte = [&](uint32_t kt, uint32_t t, uint32_t j) -> uint8_t& {
        return (*s)[uint64_t(kt) * L.s_kt + uint64_t(t) * L.s_term + uint64_t(slot) * 4u + j];  // little endian
    };
    if (x == nullptr) {  // padded row: exact zeros
        std::memset(qrow, 0, uint64_t(T) * d / 2u);
        for (uint32_t kt = 0; kt < d / 64u; ++kt)
            for (uint32_t t = 0; t < T; ++t)
                for (uint32_t j = 0; j < 4u; ++j) s_byte(kt, t, j) = 0;
        (*rs)[row] = 0.0f;
        return;
    }
    uint32_t am = 0;
    for (uint32_t i = 0; i < d; ++i) am = std::max(am, std::min<uint32_t>(x[i] & 0x7FFFu, 0x7F80u));
    float s_row = 0.0f, inv = 0.0f;
    if (am >= 0x7F80u) {
        s_row = h_f32(0x7FC00000u);
    } else if (am != 0u) {
        const uint32_t ab = am << 16;
        int            e  = int(ab >> 23) - 127 + ((ab & 0x007FFFFFu) != 0u ? 1 : 0) - 10;
        if (e < -126) e = -126;
        s_row = h_f32(uint32_t(e + 127) << 23);
        inv   = h_f32(uint32_t(127 - e) << 23);
    }
    const bool live = am != 0u && am < 0x7F80u;
    for (uint32_t b = 0; b < d / 16u; ++b) {
        float xs[16];
        for (uint32_t j = 0; j < 16u; ++j) xs[j] = live ? h_bf2f(x[b * 16u + j]) * inv : 0.0f;
        for (uint32_t t = 0; t < T; ++t) {
            uint32_t amb = 0;
            for (uint32_t j = 0; j < 16u; ++j) amb = std::max(amb, h_f32_bits(xs[j]) & 0x7FFFFFFFu);
            const uint32_t c     = mx_block_code(amb);
            const float    s_blk = mx_ue4m3_val(c);
            uint32_t       codes[16];
            for (uint32_t j = 0; j < 16u; ++j) codes[j] = c != 0u ? mx_e2m1_code(xs[j] / s_blk) : 0u;
            if (t + 1u < T && c != 0u) {
                for (uint32_t j = 0; j < 16u; ++j) xs[j] = std::fma(-mx_e2m1_val(codes[j]), s_blk, xs[j]);
            }
            uint8_t* dst = qrow + (uint64_t(b >> 2) * T + t) * 32u + (b & 3u) * 8u;
            for (uint32_t j = 0; j < 8u; ++j) dst[j] = static_cast<uint8_t>(codes[2u * j] | (codes[2u * j + 1u] << 4));
            s_byte(b >> 2, t, b & 3u) = static_cast<uint8_t>(c);
        }
    }
    (*rs)[row] = s_row;
}

struct MxCase {
    uint32_t rows;
    uint32_t d_model;
    uint32_t terms;
    uint32_t rows_padded;
    uint32_t x_mode;   // 0: x_out written, 1: x_out empty, 2: x_out valid + x_discard
    uint32_t pad;      // extra q_row / s_term / s_kt bytes (layout strides beyond the minimum)
    bool     post_centered, next_centered, y_discard;
    bool     special;  // row 0 NaN (rows >= 1), row 1 all-zero (rows >= 2)
};

struct MxRank {
    std::unique_ptr<CudaStream> s;
    CudaBuffer                  y, y2, h, h2, x, x2, pw, nw, q, sc, rs;
};

constexpr uint8_t kMxPoison = 0xA5;  // q / s / row_scale poison (padding bytes must stay untouched)
constexpr int     kXPoison  = 0x7B;  // x_out poison when it must not be written

// Returns false (SKIP) when the fused MXF4 path reports Unsupported (CC < 12.0) on both ranks. rows_zero (Wave G10b,
// CollectiveMxf4Out::rows_zero; 0 = rows_padded): rows [rows, rows_zero) must be exact zeros and rows [rows_zero,
// rows_padded) keep the poison.
bool run_mx_case(Pair& p, MxRank rk[2], const MxCase& c, uint32_t salt, uint32_t rows_zero = 0) {
    const uint32_t rz = rows_zero == 0u ? c.rows_padded : rows_zero;
    const uint32_t d  = c.d_model;
    const uint64_t n  = uint64_t(c.rows) * d;
    const uint64_t nb = n * 2;
    const uint64_t wb = uint64_t(d) * 2;
    MxLayout       L;
    L.terms       = c.terms;
    L.rows_padded = c.rows_padded;
    L.q_row       = uint64_t(c.terms) * d / 2u + uint64_t(c.pad) * 16u;
    L.s_term      = uint64_t(c.rows_padded) * 4u + uint64_t(c.pad) * 4u;
    L.s_kt        = uint64_t(c.terms) * L.s_term + uint64_t(c.pad) * 4u;
    const uint64_t q_bytes = L.q_bytes();
    const uint64_t s_bytes = uint64_t(d / 64u) * L.s_kt;
    const uint64_t r_bytes = uint64_t(c.rows_padded) * 4u;
    CHECK(nb <= rk[0].y.size && nb <= p.c[0]->slot_bytes() && q_bytes <= rk[0].q.size && s_bytes <= rk[0].sc.size &&
          r_bytes <= rk[0].rs.size);
    RnValues v = rn_values(RnCase{c.rows, d, c.post_centered, c.next_centered, true, c.y_discard}, salt);
    if (c.special) {
        v.y[0][3 % d] = 0x7FC1u;  // row 0: NaN -> non-finite next-norm row -> qNaN row scale, all-zero codes
        if (c.rows >= 2) {
            for (uint32_t i = 0; i < d; ++i) v.y[0][d + i] = v.y[1][d + i] = v.h0[d + i] = 0;  // row 1: exact zeros
        }
    }
    std::vector<uint16_t> y_f[2], h_f[2], x_f[2], y_u[2], h_u[2], x_u[2];
    std::vector<uint8_t>  q_f[2], s_f[2];
    std::vector<float>    r_f[2];
    Status                st[2];
    uint64_t              seq0[2] = {0, 0}, seq_mid[2] = {0, 0}, seq1[2] = {0, 0};
    on_both([&](int r) {
        MxRank&         k  = rk[r];
        RoceCollective& cm = *p.c[r];
        for (auto* vec : {&y_f[r], &h_f[r], &x_f[r], &y_u[r], &h_u[r], &x_u[r]}) vec->assign(n, 0);
        q_f[r].assign(q_bytes, 0);
        s_f[r].assign(s_bytes, 0);
        r_f[r].assign(c.rows_padded, 0.0f);
        seq0[r] = cm.completed_seq();
        CHECK_OK(k.s->copy_h2d_async(k.y.view(), v.y[r].data(), nb));
        CHECK_OK(k.s->copy_h2d_async(k.h.view(), v.h0.data(), nb));
        CHECK_OK(k.s->copy_h2d_async(k.pw.view(), v.pw.data(), wb));
        CHECK_OK(k.s->copy_h2d_async(k.nw.view(), v.nw.data(), wb));
        CHECK_OK(k.s->memset_async(k.x.view(), kXPoison, nb));
        CHECK_OK(k.s->memset_async(k.q.view(), kMxPoison, q_bytes));
        CHECK_OK(k.s->memset_async(k.sc.view(), kMxPoison, s_bytes));
        CHECK_OK(k.s->memset_async(k.rs.view(), kMxPoison, r_bytes));
        CollectiveResNorm f = rn_desc(RnCase{c.rows, d, c.post_centered, c.next_centered, true, c.y_discard}, v,
                                      k.pw.view(0, wb), k.h.view(0, nb), k.nw.view(0, wb), k.x.view(0, nb));
        if (c.x_mode == 1u) f.x_out = BufferView{};
        f.x_discard          = c.x_mode == 2u;
        f.mxf4.q_out         = k.q.view().dev_ptr<uint8_t>();
        f.mxf4.s_out         = k.sc.view().dev_ptr<uint32_t>();
        f.mxf4.row_scale_out = k.rs.view().dev_ptr<float>();
        f.mxf4.q_row_bytes   = L.q_row;
        f.mxf4.s_term_bytes  = L.s_term;
        f.mxf4.s_kt_bytes    = L.s_kt;
        f.mxf4.rows_padded   = c.rows_padded;
        f.mxf4.terms         = c.terms;
        f.mxf4.rows_zero     = rows_zero;
        st[r] = cm.all_reduce_bf16_res_norm(k.y.view(0, nb), f, *k.s);
        if (st[r].code == ErrorCode::Unsupported) return;  // CC < 12.0: nothing rung (checked below)
        CHECK_OK(st[r]);
        CHECK_OK(k.s->synchronize());
        CHECK_HEALTHY(cm);
        seq_mid[r] = cm.completed_seq();
        CHECK_OK(k.s->copy_d2h_async(y_f[r].data(), k.y.view(), nb));
        CHECK_OK(k.s->copy_d2h_async(h_f[r].data(), k.h.view(), nb));
        CHECK_OK(k.s->copy_d2h_async(x_f[r].data(), k.x.view(), nb));
        CHECK_OK(k.s->copy_d2h_async(q_f[r].data(), k.q.view(), q_bytes));
        CHECK_OK(k.s->copy_d2h_async(s_f[r].data(), k.sc.view(), s_bytes));
        CHECK_OK(k.s->copy_d2h_async(r_f[r].data(), k.rs.view(), r_bytes));
        // Unfused reference: the same res_norm without MXF4 (x_out always written) on identical inputs.
        CHECK_OK(k.s->copy_h2d_async(k.y2.view(), v.y[r].data(), nb));
        CHECK_OK(k.s->copy_h2d_async(k.h2.view(), v.h0.data(), nb));
        CHECK_OK(k.s->memset_async(k.x2.view(), 0, nb));
        const CollectiveResNorm u = rn_desc(RnCase{c.rows, d, c.post_centered, c.next_centered, true, c.y_discard},
                                            v, k.pw.view(0, wb), k.h2.view(0, nb), k.nw.view(0, wb), k.x2.view(0, nb));
        CHECK_OK(cm.all_reduce_bf16_res_norm(k.y2.view(0, nb), u, *k.s));
        CHECK_OK(k.s->copy_d2h_async(y_u[r].data(), k.y2.view(), nb));
        CHECK_OK(k.s->copy_d2h_async(h_u[r].data(), k.h2.view(), nb));
        CHECK_OK(k.s->copy_d2h_async(x_u[r].data(), k.x2.view(), nb));
        CHECK_OK(k.s->synchronize());
        CHECK_HEALTHY(cm);
        seq1[r] = cm.completed_seq();
    });
    if (st[0].code == ErrorCode::Unsupported || st[1].code == ErrorCode::Unsupported) {
        CHECK(st[0].code == st[1].code);
        CHECK(p.c[0]->completed_seq() == seq0[0] && p.c[1]->completed_seq() == seq0[1]);  // nothing rung
        return false;
    }
    for (int r = 0; r < 2; ++r) CHECK(seq_mid[r] - seq0[r] == 1 && seq1[r] - seq_mid[r] == 1);  // one chunk each
    CHECK(same_bits(x_u[0], x_u[1]) && same_bits(h_u[0], h_u[1]));
    // Host MXF4 image of the unfused x_out over the poisoned layout (padded rows [rows, rz) -> zeros, rows [rz,
    // rows_padded) untouched -> poison).
    std::vector<uint8_t> q_ref(q_bytes, kMxPoison), s_ref(s_bytes, kMxPoison);
    std::vector<float>   r_ref(c.rows_padded);
    {
        std::vector<uint8_t> poison(r_bytes, kMxPoison);
        std::memcpy(r_ref.data(), poison.data(), r_bytes);
    }
    for (uint32_t row = 0; row < rz; ++row) {
        mx_quant_row_ref(row < c.rows ? x_u[0].data() + uint64_t(row) * d : nullptr, d, row, L, &q_ref, &s_ref, &r_ref);
    }
    const std::vector<uint16_t> x_poison(n, static_cast<uint16_t>(kXPoison | (kXPoison << 8)));
    for (int r = 0; r < 2; ++r) {
        CHECK(same_bits(y_f[r], y_u[r]));
        CHECK(same_bits(h_f[r], h_u[r]));
        CHECK(same_bits(x_f[r], c.x_mode == 0u ? x_u[r] : x_poison));
        if (!same_bits(q_f[r], q_ref)) {
            for (uint64_t i = 0; i < q_bytes; ++i) {
                if (q_f[r][i] != q_ref[i]) {
                    std::fprintf(stderr, "MXF4 q MISMATCH rank %d rows=%u d=%u T=%u: byte %llu (row %llu) got 0x%02x "
                                 "ref 0x%02x\n", r, c.rows, d, c.terms, static_cast<unsigned long long>(i),
                                 static_cast<unsigned long long>(i / L.q_row), static_cast<unsigned>(q_f[r][i]),
                                 static_cast<unsigned>(q_ref[i]));
                    break;
                }
            }
        }
        CHECK(same_bits(q_f[r], q_ref));
        CHECK(same_bits(s_f[r], s_ref));
        CHECK(std::memcmp(r_f[r].data(), r_ref.data(), r_bytes) == 0);
    }
    std::printf("  res_norm+mxf4 rows=%u d=%u T=%u rows_padded=%u rows_zero=%u x_mode=%u pad=%u special=%d "
                "path=%s: OK\n",
                c.rows, d, c.terms, c.rows_padded, rz, c.x_mode, c.pad, c.special ? 1 : 0,
                roce::use_pipeline(nb, true) ? "pipeline" : "single-CTA");
    return true;
}

void test_loopback_gpu_res_norm_mxf4(CudaDevice& dev) {
    std::printf("[TEST 10b] Wave G2a fused all_reduce_bf16_res_norm + MXF4 (T = 1 / 2, padded rows, x_out optional) "
                "vs unfused res_norm + host quantizer...\n");
    Pair   p = make_pair(40720, test_opts(roce::kRoceDefaultStaging));  // 4 MiB slots
    MxRank rk[2];
    on_both([&](int r) {
        MxRank& k = rk[r];
        CHECK_OK(CudaStream::create(dev, &k.s));
        for (CudaBuffer* b : {&k.y, &k.y2, &k.h, &k.h2, &k.x, &k.x2}) CHECK_OK(dev.alloc_device(1 * kMiB, 256, b));
        CHECK_OK(dev.alloc_device(64 * kKiB, 256, &k.pw));
        CHECK_OK(dev.alloc_device(64 * kKiB, 256, &k.nw));
        CHECK_OK(dev.alloc_device(4 * kMiB, 256, &k.q));
        CHECK_OK(dev.alloc_device(512 * kKiB, 256, &k.sc));
        CHECK_OK(dev.alloc_device(4 * kKiB, 256, &k.rs));
        CHECK_OK(p.c[r]->barrier());  // both ranks allocated before either launches a spinning doorbell kernel
    });
    bool     ran  = true;
    uint32_t salt = 1;
    // rows x d sweep: <= 64 KiB -> single launch (CTA 0 spins, CTAs >= 1 zero-fill padded rows); larger -> pipeline
    // combine over rows_padded CTAs. T, rows_padded, x mode, stride padding and the norm flags rotate with the salt.
    const uint32_t rows_list[] = {1, 2, 4, 5, 8, 31, 32};
    const uint32_t dms[]       = {64, 1024, 6656, 8192};
    for (const uint32_t rows : rows_list) {
        for (const uint32_t dm : dms) {
            const MxCase c{rows,       dm,         1u + (salt & 1u), (salt & 8u) != 0u ? 256u : 128u,
                           salt % 3u,  salt % 2u,  (salt & 2u) != 0u, (salt & 4u) != 0u, (salt & 16u) != 0u,
                           (salt % 5u) == 0u};
            ran = run_mx_case(p, rk, c, salt++) && ran;
            if (!ran) break;
        }
        if (!ran) break;
    }
    if (ran) {
        // Full T x x_mode cross product on one single-launch (R 4) and one pipeline (R 8) decode shape at d 6656,
        // plus specials (NaN row / zero row) on both paths and the d = 8192 ceiling.
        for (uint32_t T = 1; T <= 2u; ++T) {
            for (uint32_t xm = 0; xm < 3u; ++xm) {
                run_mx_case(p, rk, MxCase{4, 6656, T, 128, xm, 0, true, true, false, false}, 500 + T * 4 + xm);
                run_mx_case(p, rk, MxCase{8, 6656, T, 128, xm, 1, true, false, xm == 1u, false}, 600 + T * 4 + xm);
            }
            run_mx_case(p, rk, MxCase{3, 6656, T, 128, 0, 0, true, true, false, true}, 700 + T);
            run_mx_case(p, rk, MxCase{16, 6656, T, 256, 1, 1, false, true, true, true}, 710 + T);
            run_mx_case(p, rk, MxCase{1, 8192, T, 128, 2, 0, true, true, false, false}, 720 + T);
            run_mx_case(p, rk, MxCase{32, 8192, T, 128, 0, 1, true, true, false, true}, 730 + T);
            // Wave G10b rows_zero (32 padded rows per combine CTA): the Muse-Glimmer verify shape (R 32, d 6656,
            // rows_zero = round_up(R, 64) = 64: one full pad CTA) on the pipeline, rows_zero = rows (no pad CTA),
            // partial / multi pad CTAs (33 and 96 padded rows), and the single launch (R 4) with rows_zero 64.
            run_mx_case(p, rk, MxCase{32, 6656, T, 128, 2, 0, true, true, true, false}, 740 + T, 64);
            run_mx_case(p, rk, MxCase{32, 6656, T, 128, 0, 1, true, false, false, true}, 742 + T, 32);
            run_mx_case(p, rk, MxCase{31, 6656, T, 128, 1, 0, false, true, true, false}, 744 + T, 64);
            run_mx_case(p, rk, MxCase{63, 1024, T, 256, 0, 0, true, true, false, true}, 746 + T, 159);
            run_mx_case(p, rk, MxCase{4, 6656, T, 128, 0, 1, true, true, false, true}, 748 + T, 64);
        }
        // (Every case interleaves the fused MXF4 call with a legacy mxf4-off res_norm call on the same communicator.)
    } else {
        std::printf("  SKIP: fused MXF4 res_norm Unsupported on this device (CC < 12.0)\n");
    }
    on_both([&](int r) {
        CHECK(p.c[r]->healthy());
        CHECK_OK(rk[r].s->synchronize());
        CHECK_OK(p.c[r]->barrier());  // both ranks idle before the CudaBuffer destructors run synchronous cudaFree
    });
    std::printf("  -> PASS\n");
}

// ================================================================================================
// 10c. Wave G2b: fused res_norm over the FP8 E4M3 group-128 wire (fp8_ar), T = 0 / 1 / 2
// ================================================================================================
// Host FP8 replica, bit exact vs the kernels: e4m3fn grid, RNE + satfinite encode (== cvt.rn.satfinite.e4m3x2.f32; the
// property suite cross-checks the raw PTX incl. its byte order), the group-128 scale rule, the reserved 0x7F code and
// the exact decode. Every value-defining FP step is ONE IEEE single op in its own statement (1 / s, x * inv — or x / s
// where 1 / s overflows (Wave G4b) —, e4m3 * |s|, v0 + v1), so host contraction cannot change the bits.
// Reference for everything downstream of y_red: the (validated) BF16 fused res_norm fed rank 0 = host y_red8 and
// rank 1 = all -0 (x + -0 == x for every BF16 x; NaN stays the canonical 0x7FFF), so y / h / x_out / MXF4 references
// are bit exact on NaN / Inf rows too.
const std::vector<float>& fp8_grid() {  // |value| of codes 0 .. 126 (ascending)
    static const std::vector<float> g = [] {
        std::vector<float> v(127);
        for (uint32_t c = 0; c < 127u; ++c) {
            const uint32_t e = c >> 3, m = c & 7u;
            v[c] = e != 0u ? h_f32(((e + 120u) << 23) | (m << 20)) : static_cast<float>(m) * 0.001953125f;
        }
        return v;
    }();
    return g;
}

uint32_t fp8_e4m3_rne(float v) {  // finite v -> e4m3fn code (RNE, |v| >= 448 -> 448, sign kept for zeros)
    const uint32_t            sign = (h_f32_bits(v) >> 24) & 0x80u;
    const float               a    = std::fabs(v);
    const std::vector<float>& g    = fp8_grid();
    if (a >= 448.0f) return sign | 0x7Eu;
    const uint32_t lo  = static_cast<uint32_t>(std::upper_bound(g.begin(), g.end(), a) - g.begin()) - 1u;  // g[lo] <= a
    const float    dlo = a - g[lo];      // exact (Sterbenz, or g[lo] == 0)
    const float    dhi = g[lo + 1] - a;  // exact whenever it can tie
    const uint32_t c   = dlo < dhi ? lo : (dhi < dlo ? lo + 1u : ((lo & 1u) == 0u ? lo : lo + 1u));
    return sign | c;
}

float fp8_dec_ref(uint32_t c, uint32_t sw) {
    if ((c & 0x7Fu) == 0x7Fu) return h_f32((sw >> 31) != 0u ? 0x7FC00000u : (0x7F800000u | ((c & 0x80u) << 24)));
    const float mag = fp8_grid()[c & 0x7Fu];
    const float v   = (c & 0x80u) != 0u ? -mag : mag;
    const float p   = v * h_f32(sw & 0x7FFFFFFFu);
    return p;
}

// One BF16 row -> codes [d] + scale words [d / 128].
void fp8_quant_row_ref(const uint16_t* x, uint32_t d, uint8_t* codes, uint32_t* scales) {
    for (uint32_t g = 0; g < d / 128u; ++g) {
        const uint16_t* xg = x + g * 128u;
        uint32_t        am = 0, nan = 0;
        for (uint32_t i = 0; i < 128u; ++i) {
            const uint32_t a = xg[i] & 0x7FFFu;
            if (a < 0x7F80u) am = std::max(am, a);
            if (a > 0x7F80u) nan = 1;
        }
        const float s   = am == 0u ? 0.0f : h_bf2f(static_cast<uint16_t>(am)) / 448.0f;
        const float inv = am == 0u ? 0.0f : 1.0f / s;  // Wave G4b: one reciprocal per group (div.rn(1, s))
        const bool  rcp = std::isfinite(inv);          // 1 / s overflows below amax ~ 448 * 2^-128: x / s instead
        for (uint32_t i = 0; i < 128u; ++i) {
            if ((xg[i] & 0x7FFFu) >= 0x7F80u) {
                codes[g * 128u + i] = static_cast<uint8_t>(0x7Fu | ((xg[i] >> 8) & 0x80u));
                continue;
            }
            const float xv = h_bf2f(xg[i]);
            const float q  = am == 0u ? xv : (rcp ? xv * inv : xv / s);
            codes[g * 128u + i] = static_cast<uint8_t>(fp8_e4m3_rne(q));
        }
        scales[g] = h_f32_bits(s) | (nan << 31);
    }
}

struct Fp8Ref {
    std::vector<uint16_t> y;          // y_red8 (rank-0-first sum of the decoded partials)
    std::vector<uint32_t> scale[2];   // per rank, [rows * d / 128] scale words (global group index = elem / 128)
};

Fp8Ref fp8_reduce_ref(const std::vector<uint16_t> part[2], uint32_t rows, uint32_t d) {
    const uint64_t       n = uint64_t(rows) * d;
    std::vector<uint8_t> codes[2];
    Fp8Ref               ref;
    for (int r = 0; r < 2; ++r) {
        codes[r].assign(n, 0);
        ref.scale[r].assign(n / 128u, 0);
        for (uint32_t row = 0; row < rows; ++row) {
            fp8_quant_row_ref(part[r].data() + uint64_t(row) * d, d, codes[r].data() + uint64_t(row) * d,
                              ref.scale[r].data() + uint64_t(row) * (d / 128u));
        }
    }
    ref.y.assign(n, 0);
    for (uint64_t i = 0; i < n; ++i) {
        const float v0  = fp8_dec_ref(codes[0][i], ref.scale[0][i / 128u]);
        const float v1  = fp8_dec_ref(codes[1][i], ref.scale[1][i / 128u]);
        const float sum = v0 + v1;
        ref.y[i]        = h_f2bf_rn(sum);
    }
    return ref;
}

// |x| log-uniform in [2^-14, 2^10) (~6e-5 .. 1e3) with random sign, plus +-(512 .. 1024) outlier channels every 61st
// element: small and huge values share 128-groups.
uint16_t fp8_outlier_bf16(Xs& rng, uint64_t i) {
    const uint32_t v    = rng.next();
    const uint32_t sign = (v >> 31) << 15;
    const uint32_t ex   = (i % 61u == 7u) ? 136u : 113u + (v >> 8) % 24u;
    return static_cast<uint16_t>(sign | (ex << 7) | ((v >> 16) & 0x7Fu));
}

struct Fp8Case {
    uint32_t rows, d_model, terms, rows_padded;
    uint32_t x_mode;  // 0: x_out written, 1: no x_out (T 0: no next norm at all), 2: x_out valid + x_discard (T >= 1)
    bool     post_centered, next_centered, y_discard;
    uint32_t vmode;   // 0: rand_bf16, 1: heavy outliers, 2: specials (NaN / +-Inf groups, all-zero row)
};

// vmode 2 (per row index, if present): row 0 NaN in rank 1's group 0; row 1 +Inf (rank 0) / -Inf (rank 1) in different
// groups; row 2 all zeros (partials and h); row 3 +Inf + -Inf on the same element (NaN sum); row 4 NaN and +Inf in the
// same group of rank 0 (the Inf decodes as NaN); row 5 tiny groups (1 / s overflow fallback, subnormal scale). Every
// other row stays finite.
void fp8_apply_specials(RnValues* v, uint32_t rows, uint32_t d) {
    auto at = [&](uint32_t row, uint32_t i) { return uint64_t(row) * d + (i % d); };
    if (rows > 0) v->y[1][at(0, 5)] = 0x7FC3u;
    if (rows > 1) {
        v->y[0][at(1, 3)]   = 0x7F80u;
        v->y[1][at(1, 300)] = 0xFF80u;
    }
    if (rows > 2) {
        for (uint32_t i = 0; i < d; ++i) v->y[0][at(2, i)] = v->y[1][at(2, i)] = v->h0[at(2, i)] = 0;
    }
    if (rows > 3) {
        v->y[0][at(3, 77)] = 0x7F80u;
        v->y[1][at(3, 77)] = 0xFF80u;
    }
    if (rows > 4) {
        v->y[0][at(4, 10)] = 0xFFC0u;
        v->y[0][at(4, 11)] = 0x7F80u;
    }
    if (rows > 5) {  // Wave G4b reciprocal edge: tiny groups
        for (uint32_t i = 0; i < 128u; ++i) {
            // rank 0 group 0: BF16 subnormals and +-0 (amax 127 * 2^-133): 1 / s overflows -> the x / s fallback
            v->y[0][at(5, i)] = static_cast<uint16_t>(((i & 1u) << 15) | ((i * 37u) % 128u));
            // rank 1 group 1: |x| in [2^-119, 2^-118) (amax ~ 2^-118): s ~ 2^-126.8 is an f32 subnormal but 1 / s
            // ~ 2^126.8 is finite -> x * (1 / s)
            v->y[1][at(5, 128u + i)] = static_cast<uint16_t>(((i & 2u) << 14) | (8u << 7) | ((i * 53u) & 0x7Fu));
        }
    }
}

bool h_bf16_finite(uint16_t b) { return (b & 0x7F80u) != 0x7F80u; }

// Returns false (SKIP) when the fused FP8 path reports Unsupported (CC < 8.9, or MXF4 on CC < 12.0) on both ranks.
// pf runs the fused FP8 call, pr the BF16 reference (may differ: an FP8-only slot fit). *min_cos tracks accuracy.
bool run_fp8_case(Pair& pf, Pair& pr, MxRank rk[2], const Fp8Case& c, uint32_t salt, double* min_cos) {
    const uint32_t d    = c.d_model;
    const uint64_t n    = uint64_t(c.rows) * d;
    const uint64_t nb   = n * 2;
    const uint64_t wb   = uint64_t(d) * 2;
    const bool     mx   = c.terms != 0u;
    const bool     next = mx || c.x_mode != 1u;
    const bool     x_wr = c.x_mode == 0u;  // x_out written by the fused call
    MxLayout       L;
    L.terms       = mx ? c.terms : 1u;
    L.rows_padded = c.rows_padded;
    L.q_row       = uint64_t(L.terms) * d / 2u;
    L.s_term      = uint64_t(c.rows_padded) * 4u;
    L.s_kt        = uint64_t(L.terms) * L.s_term;
    const uint64_t q_bytes = mx ? L.q_bytes() : 0;
    const uint64_t s_bytes = mx ? uint64_t(d / 64u) * L.s_kt : 0;
    const uint64_t r_bytes = mx ? uint64_t(c.rows_padded) * 4u : 0;
    CHECK(nb <= rk[0].y.size && q_bytes <= rk[0].q.size && s_bytes <= rk[0].sc.size && r_bytes <= rk[0].rs.size);
    const RnCase rc{c.rows, d, c.post_centered, c.next_centered, next, c.y_discard};
    RnValues     v = rn_values(rc, salt);
    if (c.vmode == 1u) {
        Xs rng{0x51ED270Bu ^ (salt * 0x9E3779B9u)};
        for (int r = 0; r < 2; ++r) {
            for (uint64_t i = 0; i < n; ++i) v.y[r][i] = fp8_outlier_bf16(rng, i + uint64_t(r) * 13u);
        }
    } else if (c.vmode == 2u) {
        fp8_apply_specials(&v, c.rows, d);
    }
    const Fp8Ref                ref = fp8_reduce_ref(v.y, c.rows, d);
    const std::vector<uint16_t> ref_part[2] = {ref.y, std::vector<uint16_t>(n, 0x8000u)};  // y_red8 + (-0)
    std::vector<uint16_t>       y_f[2], h_f[2], x_f[2], y_u[2], h_u[2], x_u[2];
    std::vector<uint8_t>        q_f[2], s_f[2];
    std::vector<float>          r_f[2];
    Status                      st[2];
    uint64_t                    f0[2] = {0, 0}, f1[2] = {0, 0}, r0[2] = {0, 0}, r1[2] = {0, 0};
    on_both([&](int r) {
        MxRank&         k  = rk[r];
        RoceCollective& cf = *pf.c[r];
        RoceCollective& cr = *pr.c[r];
        for (auto* vec : {&y_f[r], &h_f[r], &x_f[r], &y_u[r], &h_u[r], &x_u[r]}) vec->assign(n, 0);
        q_f[r].assign(q_bytes, 0);
        s_f[r].assign(s_bytes, 0);
        r_f[r].assign(mx ? c.rows_padded : 0u, 0.0f);
        f0[r] = cf.completed_seq();
        r0[r] = cr.completed_seq();
        CHECK_OK(k.s->copy_h2d_async(k.y.view(), v.y[r].data(), nb));
        CHECK_OK(k.s->copy_h2d_async(k.h.view(), v.h0.data(), nb));
        CHECK_OK(k.s->copy_h2d_async(k.pw.view(), v.pw.data(), wb));
        CHECK_OK(k.s->copy_h2d_async(k.nw.view(), v.nw.data(), wb));
        CHECK_OK(k.s->memset_async(k.x.view(), kXPoison, nb));
        CollectiveResNorm f = rn_desc(rc, v, k.pw.view(0, wb), k.h.view(0, nb), k.nw.view(0, wb), k.x.view(0, nb));
        f.fp8_ar            = true;
        if (mx) {
            CHECK_OK(k.s->memset_async(k.q.view(), kMxPoison, q_bytes));
            CHECK_OK(k.s->memset_async(k.sc.view(), kMxPoison, s_bytes));
            CHECK_OK(k.s->memset_async(k.rs.view(), kMxPoison, r_bytes));
            if (c.x_mode == 1u) f.x_out = BufferView{};
            f.x_discard          = c.x_mode == 2u;
            f.mxf4.q_out         = k.q.view().dev_ptr<uint8_t>();
            f.mxf4.s_out         = k.sc.view().dev_ptr<uint32_t>();
            f.mxf4.row_scale_out = k.rs.view().dev_ptr<float>();
            f.mxf4.q_row_bytes   = L.q_row;
            f.mxf4.s_term_bytes  = L.s_term;
            f.mxf4.s_kt_bytes    = L.s_kt;
            f.mxf4.rows_padded   = c.rows_padded;
            f.mxf4.terms         = c.terms;
        }
        st[r] = cf.all_reduce_bf16_res_norm(k.y.view(0, nb), f, *k.s);
        if (st[r].code == ErrorCode::Unsupported) return;  // nothing rung (checked below)
        CHECK_OK(st[r]);
        CHECK_OK(k.s->synchronize());
        CHECK_HEALTHY(cf);
        f1[r] = cf.completed_seq();
        CHECK_OK(k.s->copy_d2h_async(y_f[r].data(), k.y.view(), nb));
        CHECK_OK(k.s->copy_d2h_async(h_f[r].data(), k.h.view(), nb));
        CHECK_OK(k.s->copy_d2h_async(x_f[r].data(), k.x.view(), nb));
        if (mx) {
            CHECK_OK(k.s->copy_d2h_async(q_f[r].data(), k.q.view(), q_bytes));
            CHECK_OK(k.s->copy_d2h_async(s_f[r].data(), k.sc.view(), s_bytes));
            CHECK_OK(k.s->copy_d2h_async(r_f[r].data(), k.rs.view(), r_bytes));
        }
        // Reference: BF16 fused res_norm (no MXF4, x_out written whenever there is a next norm) on (y_red8, -0).
        CHECK_OK(k.s->copy_h2d_async(k.y2.view(), ref_part[r].data(), nb));
        CHECK_OK(k.s->copy_h2d_async(k.h2.view(), v.h0.data(), nb));
        CHECK_OK(k.s->memset_async(k.x2.view(), 0, nb));
        const CollectiveResNorm u = rn_desc(RnCase{c.rows, d, c.post_centered, c.next_centered, next, false}, v,
                                            k.pw.view(0, wb), k.h2.view(0, nb), k.nw.view(0, wb), k.x2.view(0, nb));
        CHECK_OK(cr.all_reduce_bf16_res_norm(k.y2.view(0, nb), u, *k.s));
        CHECK_OK(k.s->copy_d2h_async(y_u[r].data(), k.y2.view(), nb));
        CHECK_OK(k.s->copy_d2h_async(h_u[r].data(), k.h2.view(), nb));
        CHECK_OK(k.s->copy_d2h_async(x_u[r].data(), k.x2.view(), nb));
        CHECK_OK(k.s->synchronize());
        CHECK_HEALTHY(cr);
        r1[r] = cr.completed_seq();
    });
    if (st[0].code == ErrorCode::Unsupported || st[1].code == ErrorCode::Unsupported) {
        CHECK(st[0].code == st[1].code);
        CHECK(pf.c[0]->completed_seq() == f0[0] && pf.c[1]->completed_seq() == f0[1]);  // nothing rung
        return false;
    }
    for (int r = 0; r < 2; ++r) {
        CHECK(f1[r] - f0[r] == 1);                                // one chunk per fused FP8 call
        CHECK(r1[r] - r0[r] == (&pf == &pr ? 2u : 1u));           // + the reference call
    }
    CHECK(same_bits(y_u[0], ref.y) && same_bits(y_u[1], ref.y));  // (y_red8 + -0) == y_red8
    const std::vector<uint16_t> x_poison(n, static_cast<uint16_t>(kXPoison | (kXPoison << 8)));
    for (int r = 0; r < 2; ++r) {
        CHECK(same_bits(y_f[r], c.y_discard ? v.y[r] : ref.y));
        if (!same_bits(h_f[r], h_u[r])) {
            for (uint64_t i = 0; i < n; ++i) {
                if (h_f[r][i] != h_u[r][i]) {
                    std::fprintf(stderr, "FP8 h MISMATCH rank %d rows=%u d=%u h[%llu] got 0x%04x ref 0x%04x\n", r,
                                 c.rows, d, static_cast<unsigned long long>(i), static_cast<unsigned>(h_f[r][i]),
                                 static_cast<unsigned>(h_u[r][i]));
                    break;
                }
            }
            CHECK(same_bits(h_f[r], h_u[r]));
        }
        CHECK(same_bits(x_f[r], x_wr && next ? x_u[r] : x_poison));
    }
    CHECK(same_bits(h_f[0], h_f[1]) && same_bits(x_f[0], x_f[1]));  // TP ranks never diverge
    if (mx) {
        std::vector<uint8_t> q_ref(q_bytes, kMxPoison), s_ref(s_bytes, kMxPoison);
        std::vector<float>   r_ref(c.rows_padded);
        {
            std::vector<uint8_t> poison(r_bytes, kMxPoison);
            std::memcpy(r_ref.data(), poison.data(), r_bytes);
        }
        for (uint32_t row = 0; row < c.rows_padded; ++row) {
            mx_quant_row_ref(row < c.rows ? x_u[0].data() + uint64_t(row) * d : nullptr, d, row, L, &q_ref, &s_ref,
                             &r_ref);
        }
        for (int r = 0; r < 2; ++r) {
            CHECK(same_bits(q_f[r], q_ref));
            CHECK(same_bits(s_f[r], s_ref));
            CHECK(std::memcmp(r_f[r].data(), r_ref.data(), r_bytes) == 0);
        }
    }
    // Accuracy of y_red8 vs the exact sum of the BF16 partials (finite value modes): per element
    // |y8 - ex| <= 1.01 (2^-4 (|a| + |b|) + 2^-10 (s_a + s_b)) + 2^-8 |ex| + 1e-37, tensor cosine >= 0.999.
    double worst_cos = 1.0;
    if (c.vmode != 2u) {
        double dot = 0, n8 = 0, nx = 0;
        for (uint32_t row = 0; row < c.rows; ++row) {
            for (uint32_t j = 0; j < d; ++j) {
                const uint64_t i   = uint64_t(row) * d + j;
                const double   a   = h_bf2f(v.y[0][i]), b = h_bf2f(v.y[1][i]);
                const double   ex  = a + b;
                const double   y8  = h_bf2f(ref.y[i]);
                const double   sa  = h_f32(ref.scale[0][i / 128u] & 0x7FFFFFFFu);
                const double   sb  = h_f32(ref.scale[1][i / 128u] & 0x7FFFFFFFu);
                const double   tol = 1.01 * (0.0625 * (std::fabs(a) + std::fabs(b)) + (sa + sb) / 1024.0) +
                                   std::fabs(ex) / 256.0 + 1e-37;
                if (!(std::fabs(y8 - ex) <= tol)) {
                    std::fprintf(stderr, "FP8 bound rows=%u d=%u elem %llu: a=%g b=%g y8=%g tol=%g\n", c.rows, d,
                                 static_cast<unsigned long long>(i), a, b, y8, tol);
                    CHECK(std::fabs(y8 - ex) <= tol);
                }
                dot += y8 * ex;
                n8 += y8 * y8;
                nx += ex * ex;
            }
        }
        if (nx > 0) worst_cos = dot / std::sqrt(n8 * nx);
        CHECK(worst_cos >= 0.999);
        *min_cos = std::min(*min_cos, worst_cos);
    } else {
        // Non-finite stays local: exact finite => FP8 finite; exact NaN => NaN; exact +-Inf => same Inf (or NaN when
        // that rank's group also holds a NaN). Rows without specials (>= 5, and row 2 = zeros) stay finite in h too.
        for (uint64_t i = 0; i < n; ++i) {
            const uint16_t ex = h_f2bf_rn(h_bf2f(v.y[0][i]) + h_bf2f(v.y[1][i]));
            const uint16_t y8 = ref.y[i];
            if (h_bf16_finite(ex)) {
                CHECK(h_bf16_finite(y8));
            } else if ((ex & 0x7FFFu) > 0x7F80u) {
                CHECK(y8 == 0x7FFFu);
            } else {
                const bool nan_grp = ((ref.scale[0][i / 128u] | ref.scale[1][i / 128u]) >> 31) != 0u;
                CHECK(y8 == ex || (nan_grp && y8 == 0x7FFFu));
            }
        }
        for (uint32_t row = 2; row < c.rows; ++row) {
            if (row == 3 || row == 4) continue;
            for (uint32_t j = 0; j < d; ++j) CHECK(h_bf16_finite(h_f[0][uint64_t(row) * d + j]));
        }
        if (c.rows > 2) {
            for (uint32_t j = 0; j < d; ++j) CHECK((ref.y[2u * uint64_t(d) + j] & 0x7FFFu) == 0u);  // zero row exact
        }
    }
    const uint64_t wire = c.rows * roce::fp8_row_wire_bytes(d);
    std::printf("  fp8 res_norm rows=%u d=%u T=%u x_mode=%u vmode=%u discard=%d path=%s wire=%llu B (bf16 %llu B) "
                "cos=%.6f: OK\n",
                c.rows, d, c.terms, c.x_mode, c.vmode, c.y_discard ? 1 : 0,
                (c.rows > 1u || wire > 64 * kKiB) ? "pipeline" : "single-CTA", static_cast<unsigned long long>(wire),
                static_cast<unsigned long long>(nb), worst_cos);
    return true;
}

void test_loopback_gpu_res_norm_fp8(CudaDevice& dev) {
    std::printf("[TEST 10c] Wave G2b fused res_norm over the FP8 E4M3 group-128 wire (T = 0 / 1 / 2) vs host FP8 "
                "replica + BF16 fused res_norm...\n");
    Pair   p     = make_pair(40740, test_opts(roce::kRoceDefaultStaging));  // 4 MiB slots
    Pair   small = make_pair(40750, test_opts());                           // 16 KiB slots
    MxRank rk[2];
    on_both([&](int r) {
        MxRank& k = rk[r];
        CHECK_OK(CudaStream::create(dev, &k.s));
        for (CudaBuffer* b : {&k.y, &k.y2, &k.h, &k.h2, &k.x, &k.x2}) CHECK_OK(dev.alloc_device(1 * kMiB, 256, b));
        CHECK_OK(dev.alloc_device(64 * kKiB, 256, &k.pw));
        CHECK_OK(dev.alloc_device(64 * kKiB, 256, &k.nw));
        CHECK_OK(dev.alloc_device(4 * kMiB, 256, &k.q));
        CHECK_OK(dev.alloc_device(512 * kKiB, 256, &k.sc));
        CHECK_OK(dev.alloc_device(4 * kKiB, 256, &k.rs));
        CHECK_OK(p.c[r]->barrier());  // both ranks allocated before either launches a spinning doorbell kernel
    });
    double   min_cos = 1.0;
    uint32_t salt    = 1;
    bool     ran     = true;
    // Sweep: R 1 (single CTA) / 2+ (stage_multi -> wait -> per-row combine) x d (one group .. Muse-Glimmer 6656);
    // T, x mode, rows_padded, value mode and the norm flags rotate with the salt.
    const uint32_t rows_list[] = {1, 2, 4, 5, 16, 31, 64};
    const uint32_t dms[]       = {128, 1024, 6656};
    for (const uint32_t rows : rows_list) {
        for (const uint32_t dm : dms) {
            const uint32_t T = salt % 3u;
            const Fp8Case  c{rows,
                             dm,
                             T,
                             (salt & 8u) != 0u ? 256u : 128u,
                             T == 0u ? (salt / 3u) % 2u : (salt / 3u) % 3u,
                             (salt & 2u) != 0u,
                             (salt & 4u) != 0u,
                             (salt & 16u) != 0u,
                             (salt / 7u) % 3u};
            ran = run_fp8_case(p, p, rk, c, salt++, &min_cos) && ran;
            if (!ran) break;
        }
        if (!ran) break;
    }
    if (ran) {
        // Full T x x_mode cross product on the single-CTA (R 1) and pipeline (R 8) decode shapes at d 6656, specials on
        // both paths, the d = 8192 ceiling and the production prefill shapes (R 31 / 64, T 2, x discarded).
        for (uint32_t T = 0; T <= 2u; ++T) {
            for (uint32_t xm = 0; xm < (T == 0u ? 2u : 3u); ++xm) {
                run_fp8_case(p, p, rk, Fp8Case{1, 6656, T, 128, xm, true, true, xm == 1u, 1}, 800 + T * 4 + xm,
                             &min_cos);
                run_fp8_case(p, p, rk, Fp8Case{8, 6656, T, 128, xm, true, false, false, xm % 2u}, 820 + T * 4 + xm,
                             &min_cos);
            }
            run_fp8_case(p, p, rk, Fp8Case{1, 6656, T, 128, 0, true, true, false, 2}, 840 + T, &min_cos);
            run_fp8_case(p, p, rk, Fp8Case{6, 1024, T, 256, 0, false, true, false, 2}, 850 + T, &min_cos);
            run_fp8_case(p, p, rk, Fp8Case{1, 8192, T, 128, 0, true, true, false, 0}, 860 + T, &min_cos);
        }
        run_fp8_case(p, p, rk, Fp8Case{31, 6656, 2, 128, 2, true, true, true, 1}, 870, &min_cos);
        run_fp8_case(p, p, rk, Fp8Case{64, 6656, 2, 128, 2, true, true, true, 0}, 871, &min_cos);
        run_fp8_case(p, p, rk, Fp8Case{64, 6656, 0, 128, 0, true, true, false, 1}, 872, &min_cos);
        // FP8-only slot fit (16 KiB slots): 15 x 1056 B fits as FP8 while 15 x 2048 B BF16 does not (the BF16 reference
        // runs on the 4 MiB pair).
        run_fp8_case(small, p, rk, Fp8Case{15, 1024, 0, 128, 0, true, true, false, 1}, 880, &min_cos);
        run_fp8_case(small, p, rk, Fp8Case{15, 1024, 2, 128, 2, false, false, true, 0}, 881, &min_cos);
        // Unsupported -> nothing rung on either rank (callers retry with fp8_ar = false): d % 128 != 0, FP8 wire above
        // one slot. The communicator stays usable (next case).
        struct Probe {
            uint32_t rows, d_model;
        };
        for (const Probe pr : {Probe{1, 64}, Probe{1, 6720}, Probe{16, 1024}}) {  // d % 128, d % 128, 16 x 1056 B
            uint64_t s0[2] = {0, 0}, s1[2] = {0, 0};
            on_both([&](int r) {
                CollectiveResNorm d;
                d.post_w  = rk[r].pw.view();
                d.h_inout = rk[r].h.view();
                d.rows    = pr.rows;
                d.d_model = pr.d_model;
                d.fp8_ar  = true;
                s0[r]     = small.c[r]->completed_seq();
                CHECK(small.c[r]->all_reduce_bf16_res_norm(rk[r].y.view(), d, *rk[r].s).code ==
                      ErrorCode::Unsupported);
                s1[r] = small.c[r]->completed_seq();
            });
            CHECK(s0[0] == s1[0] && s0[1] == s1[1]);
        }
        run_fp8_case(small, p, rk, Fp8Case{1, 6656, 1, 128, 1, true, true, false, 0}, 890, &min_cos);
        std::printf("  min tensor cosine(y_red8, exact sum) over finite cases: %.6f\n", min_cos);
    } else {
        std::printf("  SKIP: fused FP8 res_norm Unsupported on this device (CC < 8.9 / MXF4 CC < 12.0)\n");
    }
    on_both([&](int r) {
        CHECK(p.c[r]->healthy() && small.c[r]->healthy());
        CHECK_OK(rk[r].s->synchronize());
        CHECK_OK(small.c[r]->barrier());
        CHECK_OK(p.c[r]->barrier());  // both ranks idle before the CudaBuffer destructors run synchronous cudaFree
    });
    std::printf("  -> PASS\n");
}

#if !STATOR_HAS_CUDA
// Host-fallback build: the "device" pointers are host pointers and RoceCollective emulates the kernels synchronously,
// so the fused res_norm runs end to end over the loopback proxy without a GPU.
BufferView host_view(std::vector<uint16_t>& v) {
    BufferView b;
    b.size     = static_cast<uint64_t>(v.size()) * 2;
    b.host_ptr = v.data();
    b.dev_addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(v.data()));
    return b;
}

void test_host_res_norm() {
    std::printf("[TEST 10h] host-fallback fused all_reduce_bf16_res_norm vs all_reduce_bf16 + reference...\n");
    Pair p = make_pair(40710, test_opts(256 * kKiB));  // 64 KiB slots
    const RnCase cases[] = {
        {1, 256, true, true, true, false}, {3, 999, false, true, true, true}, {4, 1024, true, false, false, false},
        {2, 6656, false, false, true, false}, {4, 8192, true, true, true, true},  // 64 KiB: exactly one slot
    };
    uint32_t salt = 7;
    for (const RnCase& c : cases) {
        const uint64_t        n = static_cast<uint64_t>(c.rows) * c.d_model;
        const RnValues        v = rn_values(c, salt++);
        std::vector<uint16_t> y_f[2], h_f[2], x_f[2], y_u[2], pw[2], nw[2];
        uint64_t              seq0[2] = {0, 0}, seq1[2] = {0, 0};
        on_both([&](int r) {
            NullStream ns;
            y_f[r] = v.y[r];
            h_f[r] = v.h0;
            x_f[r].assign(n, 0);
            y_u[r] = v.y[r];
            pw[r]  = v.pw;
            nw[r]  = v.nw;
            seq0[r] = p.c[r]->completed_seq();
            const CollectiveResNorm d =
                rn_desc(c, v, host_view(pw[r]), host_view(h_f[r]), host_view(nw[r]), host_view(x_f[r]));
            CHECK_OK(p.c[r]->all_reduce_bf16_res_norm(host_view(y_f[r]), d, ns));
            CHECK_OK(p.c[r]->all_reduce_bf16(host_view(y_u[r]), static_cast<size_t>(n), ns));
            seq1[r] = p.c[r]->completed_seq();
        });
        for (int r = 0; r < 2; ++r) CHECK(seq1[r] - seq0[r] == 2);
        rn_check(c, v, y_u, y_f, h_f, x_f);
        std::printf("  host res_norm rows=%u d=%u: OK\n", c.rows, c.d_model);
    }
    // Wave G2a: fused MXF4 has no host emulation -> Unsupported on both ranks with nothing rung (callers use the pair).
    {
        const RnCase          c{2, 64, true, true, true, false};
        const RnValues        v = rn_values(c, 99);
        std::vector<uint16_t> y[2], h[2], x[2], pw[2], nw[2];
        std::vector<uint8_t>  q(2 * 128 * 64);
        std::vector<uint32_t> s(128 * 2);
        std::vector<float>    rs(128);
        uint64_t              seq0[2] = {0, 0}, seq1[2] = {0, 0};
        Status                st[2];
        on_both([&](int r) {
            NullStream ns;
            y[r] = v.y[r];
            h[r] = v.h0;
            x[r].assign(128, 0);
            pw[r] = v.pw;
            nw[r] = v.nw;
            CollectiveResNorm d = rn_desc(c, v, host_view(pw[r]), host_view(h[r]), host_view(nw[r]), host_view(x[r]));
            d.mxf4.q_out         = q.data();
            d.mxf4.s_out         = s.data();
            d.mxf4.row_scale_out = rs.data();
            d.mxf4.q_row_bytes   = 64;
            d.mxf4.s_term_bytes  = 512;
            d.mxf4.s_kt_bytes    = 1024;
            d.mxf4.rows_padded   = 128;
            d.mxf4.terms         = 2;
            seq0[r]              = p.c[r]->completed_seq();
            st[r]                = p.c[r]->all_reduce_bf16_res_norm(host_view(y[r]), d, ns);
            seq1[r]              = p.c[r]->completed_seq();
        });
        for (int r = 0; r < 2; ++r) CHECK(st[r].code == ErrorCode::Unsupported && seq1[r] == seq0[r]);
        std::printf("  host res_norm + mxf4: Unsupported, nothing rung: OK\n");
    }
    on_both([&](int r) { CHECK_OK(p.c[r]->barrier()); });
    std::printf("  -> PASS\n");
}
#endif // !STATOR_HAS_CUDA

} // namespace

int main() {
#if defined(STATOR_HAS_IBVERBS)
    const int has_ib = 1;
#else
    const int has_ib = 0;
#endif
    std::printf("=== test_collective_roce (STATOR_HAS_CUDA=%d, STATOR_HAS_IBVERBS=%d) ===\n", STATOR_HAS_CUDA, has_ib);
    test_pure_helpers();
    test_fp8_stage_ctas();
    test_r3_send_tracker();
    test_rdma_ctl_slots();
    test_config_validation();
    test_tcp_control();
    test_loopback_control();
    test_loopback_lifecycle();
    test_no_gpu_contract();
#if !STATOR_HAS_CUDA
    test_host_res_norm();
#endif

    std::unique_ptr<CudaDevice> dev;
    const Status                st = CudaDevice::create(&dev, 0);
    if (!st.ok() || dev == nullptr) {
        std::printf("SKIP device-dependent tests: %s\n", st.message.c_str());
        std::printf("=== host-only sections PASSED; device sections SKIPPED ===\n");
        return 77;
    }
    test_loopback_gpu(*dev);
    test_loopback_gpu_v24(*dev);
    test_loopback_gpu_v24_wave3(*dev);
    test_loopback_gpu_res_norm(*dev);
    test_loopback_gpu_res_norm_mxf4(*dev);
    test_loopback_gpu_res_norm_fp8(*dev);
    std::printf("=== ALL test_collective_roce SUITES PASSED ===\n");
    return 0;
}
