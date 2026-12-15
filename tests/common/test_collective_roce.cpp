// tests/common/test_collective_roce.cpp — unit tests for the TP=2 RoceCollective (src/cuda/collective_roce.*).
//
// Sections 1-6 never touch a GPU and always run: pure helpers (HCA list parsing / fallback, stripe plan, inline
// threshold, RoCEv2 GID scoring, env rollback flags), RoceConfig / RoceOptions validation, the non-IB `Unsupported`
// contract, the TCP control plane on 127.0.0.1 (rendezvous, barrier, broadcast, full-duplex exchange, mismatch and
// timeout handling) and the in-process loopback bus (two threads: barrier, broadcast_bytes root 0 / root 1 over
// 0 B .. 1 MiB, teardown, port reuse, duplicate-rank / timeout / staging-mismatch errors). Without a device the
// staging falls back to plain host memory, so the loopback control plane is still exercised.
// Section 7 runs GPU all_reduce / all_gather sanity (multi-chunk, in-place and out-of-place) when a CudaDevice is
// available; otherwise the binary exits 77 after the host sections passed.

#include "cuda/collective_roce.hpp"
#include "cuda/cuda_internal.hpp"
#include "stator/collective.hpp"
#include "stator/cuda_ctx.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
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

roce::RoceOptions test_opts(uint64_t staging = 64 * kKiB) {
    roce::RoceOptions o;
    o.staging_bytes      = staging;
    o.connect_timeout_ms = 20000;
    o.op_timeout_ms      = 20000;
    return o;
}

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
    CHECK(roce::parse_hca_list("a,b,c", &h).code == ErrorCode::InvalidArgument);
    CHECK(roce::parse_hca_list("a,a", &h).code == ErrorCode::InvalidArgument);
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

    const uint64_t staging_cases[][2] = {
        {0, 0}, {4096, 0}, {8 * kKiB, 1}, {12 * kKiB, 0}, {16 * kKiB, 1}, {64 * kKiB, 1},
        {16 * kMiB, 1}, {32 * kMiB, 1}, {32 * kMiB + 8 * kKiB, 0}, {64 * kMiB, 0},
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
        EnvGuard g("STATOR_ROCE_STAGING_BYTES", "4096");  // below the 8 KiB floor -> InvalidArgument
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
        CHECK(p.c[r]->slot_bytes() == 32 * kKiB && p.c[r]->healthy() && p.c[r]->completed_seq() == 0);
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
        CHECK(c.healthy() && c.completed_seq() == 0);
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
    std::printf("  -> PASS (staging not GPU-mapped: collectives report Unsupported)\n");
}

// ================================================================================================
// 7. GPU all_reduce / all_gather sanity (2 threads, loopback, single device)
// ================================================================================================
void test_loopback_gpu(CudaDevice& dev) {
    std::printf("[TEST 7] loopback GPU all_reduce f32 / bf16, all_gather bf16, out-of-place, multi-chunk...\n");
    // 8 KiB staging -> 4 KiB slots: 1024 f32 / 2048 bf16 elements per chunk, so n = 5000 spans several chunks.
    Pair p = make_pair(40400, test_opts(8 * kKiB));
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

    std::unique_ptr<CudaDevice> dev;
    const Status                st = CudaDevice::create(&dev, 0);
    if (!st.ok() || dev == nullptr) {
        std::printf("SKIP device-dependent tests: %s\n", st.message.c_str());
        std::printf("=== host-only sections PASSED; device sections SKIPPED ===\n");
        return 77;
    }
    test_loopback_gpu(*dev);
    std::printf("=== ALL test_collective_roce SUITES PASSED ===\n");
    return 0;
}
