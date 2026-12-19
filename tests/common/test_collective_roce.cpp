// tests/common/test_collective_roce.cpp — unit tests for the TP=2 RoceCollective (src/cuda/collective_roce.*).
//
// Sections 1-6 never touch a GPU and always run: pure helpers (HCA list parsing 1..4 HCAs / fallback, 1..4-way stripe
// plan, v24 pipeline thresholds / grid sizing, DoorbellCtrl layout static_asserts, inline threshold, RoCEv2 GID
// scoring, env rollback flags incl. live STATOR_NO_V24_ROCE_FAST toggling), RoceConfig / RoceOptions validation
// (16 KiB staging quantum), the non-IB `Unsupported` contract, the TCP control plane on 127.0.0.1 (rendezvous,
// barrier, broadcast, full-duplex exchange, mismatch and timeout handling), the in-process loopback bus (two threads:
// barrier, broadcast_bytes root 0 / root 1 over 0 B .. 1 MiB, teardown, port reuse, duplicate-rank / timeout /
// staging-mismatch errors) and the all_reduce_bf16_hc_write argument contract. Without a device the staging falls back
// to plain host memory, so the loopback control plane is still exercised.
// Section 7 runs GPU all_reduce / all_gather sanity (multi-chunk, in-place and out-of-place) and section 8 the v24
// suite (fused hc_write bitwise == all_reduce_bf16 + qw4_hc_write reference for hc_count 1..4, odd / padded shapes,
// y_discard, rows 0..40, single-CTA <= 64 KiB and multi-CTA pipeline > 64 KiB with up to 49 chunks on a 4-slot ring;
// STATOR_NO_V24_ROCE_FAST=1 rollback bitwise parity) when a CudaDevice is available; otherwise the binary exits 77
// after the host sections passed. Section 10 (Wave D lane D1) checks the fused all_reduce_bf16_res_norm bitwise against
// all_reduce_bf16 + a host replica of mg_rmsnorm_res_add_kernel (GPU; host-fallback builds run 10h over host memory),
// and its STATOR_NO_MG_ROCE_FUSE / STATOR_NO_V24_ROCE_FAST rollbacks; section 6 covers its argument contract.

#include "cuda/collective_roce.hpp"
#include "cuda/cuda_internal.hpp"
#include "stator/collective.hpp"
#include "stator/cuda_ctx.hpp"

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
    CHECK(roce::kRoceOpResNormBF16 == 5 && roce::kRoceOpMax == roce::kRoceOpResNormBF16 &&
          roce::op_elem_bytes(roce::kRoceOpResNormBF16) == 2);
    CHECK(roce::kRoceResNormThreads == 256 && roce::kRoceResNormMaxDim == 8192);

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
        c2[1].close();
        CHECK(!c2[0].barrier(5000).ok());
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
    std::printf("=== ALL test_collective_roce SUITES PASSED ===\n");
    return 0;
}
