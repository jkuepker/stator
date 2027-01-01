// tests/property/prop_roce_handshake.cpp — Targeted regression + deterministic fuzzing property tests
// for Round 4 RoCE bootstrap hardening (`src/cuda/collective_roce.{hpp,cpp}`):
//   1. Strict `WireExchange` field validation (magic, version, rank, tp_size, flags, 24-bit non-zero QPN,
//      24-bit PSN, non-zero rkey, MTU bounds, page-aligned non-null recv_addr, non-zero GID).
//   2. Keyed BLAKE3 challenge-nonce MAC (`compute_roce_auth_mac`, `constant_time_hash_eq`, reflection immunity).
//   3. IPv4 listener bind & peer-IP filtering (`parse_ipv4_host_order`, `peer_ipv4_matches`, `TcpControl` loopback
//      rendezvous with bind_ip, peer_ip rejection, matching/mismatched auth keys, and anti-downgrade).
//
// Pure C++20 POSIX test (no IB / no CUDA required; compiles & runs on macOS and Linux).

#include "cuda/collective_roce.hpp"
#include "prop_runner.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace stator;
using namespace stator::roce;
using prop::Rng;

int g_checks = 0;
int g_fail   = 0;

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        ++g_checks;                                                                      \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
            ++g_fail;                                                                    \
        }                                                                                \
    } while (0)

WireExchange make_valid_wire(int rank) {
    WireExchange w{};
    w.magic     = kRoceWireMagic;
    w.version   = kRoceWireVersion;
    w.rank      = static_cast<uint16_t>(rank);
    w.tp_size   = 2u;
    w.lid       = 1u;
    w.qpn       = 0x001234u;
    w.psn       = 0x005678u;
    w.rkey      = 0xDEADBEEFu;
    w.mtu       = kRoceMtuMax;
    w.flags     = 0u;
    w.gid[10]   = 0xffu;
    w.gid[11]   = 0xffu;
    w.gid[12]   = 10u;
    w.gid[13]   = 100u;
    w.gid[14]   = 154u;
    w.gid[15]   = static_cast<uint8_t>(rank + 1);
    w.recv_addr = 0x7f0000001000ULL;  // 4096-aligned
    return w;
}

bool wire_should_be_valid(const WireExchange& w, int expected_rank, int expected_tp, bool require_gid) {
    if (w.magic != kRoceWireMagic) return false;
    if (w.version != kRoceWireVersion) return false;
    if (expected_tp != 2 || w.tp_size != static_cast<uint16_t>(expected_tp)) return false;
    if (expected_rank < 0 || expected_rank >= expected_tp || w.rank != static_cast<uint16_t>(expected_rank))
        return false;
    if (w.flags != 0u) return false;
    if (w.qpn == 0u || (w.qpn >> 24) != 0u) return false;
    if ((w.psn >> 24) != 0u) return false;
    if (w.rkey == 0u) return false;
    if (w.mtu < kRoceMtuMin || w.mtu > kRoceMtuMax) return false;
    if (w.recv_addr == 0u || (w.recv_addr % kRoceRecvAddrAlign) != 0u) return false;
    if (require_gid) {
        uint8_t any = 0u;
        for (uint8_t b : w.gid) any |= b;
        if (any == 0u) return false;
    }
    return true;
}

// =====================================================================================================================
// 1. Targeted regression tests
// =====================================================================================================================
void test_targeted_wire_validation() {
    const WireExchange base = make_valid_wire(1);
    CHECK(validate_wire_exchange(base, 1, 2, true).ok());

    { WireExchange w = base; w.magic ^= 1u; CHECK(!validate_wire_exchange(w, 1, 2, true).ok()); }
    { WireExchange w = base; w.version = 1u; CHECK(!validate_wire_exchange(w, 1, 2, true).ok()); }
    { WireExchange w = base; w.rank = 0u; CHECK(!validate_wire_exchange(w, 1, 2, true).ok()); }
    { WireExchange w = base; w.tp_size = 4u; CHECK(!validate_wire_exchange(w, 1, 2, true).ok()); }
    { WireExchange w = base; w.flags = 1u; CHECK(!validate_wire_exchange(w, 1, 2, true).ok()); }
    { WireExchange w = base; w.qpn = 0u; CHECK(!validate_wire_exchange(w, 1, 2, true).ok()); }
    { WireExchange w = base; w.qpn = 0x01000001u; CHECK(!validate_wire_exchange(w, 1, 2, true).ok()); }
    { WireExchange w = base; w.psn = 0x01000000u; CHECK(!validate_wire_exchange(w, 1, 2, true).ok()); }
    { WireExchange w = base; w.rkey = 0u; CHECK(!validate_wire_exchange(w, 1, 2, true).ok()); }
    { WireExchange w = base; w.mtu = 0u; CHECK(!validate_wire_exchange(w, 1, 2, true).ok()); }
    { WireExchange w = base; w.mtu = 6u; CHECK(!validate_wire_exchange(w, 1, 2, true).ok()); }
    { WireExchange w = base; w.recv_addr = 0u; CHECK(!validate_wire_exchange(w, 1, 2, true).ok()); }
    { WireExchange w = base; w.recv_addr += 64u; CHECK(!validate_wire_exchange(w, 1, 2, true).ok()); }
    {
        WireExchange w = base;
        std::memset(w.gid, 0, sizeof(w.gid));
        CHECK(!validate_wire_exchange(w, 1, 2, true).ok());
        CHECK(validate_wire_exchange(w, 1, 2, false).ok());
    }
}

void test_targeted_ip_and_mac() {
    uint32_t ip = 0u;
    CHECK(parse_ipv4_host_order("127.0.0.1", &ip) && ip == 0x7f000001u);
    CHECK(parse_ipv4_host_order("10.100.154.2", &ip) && ip == 0x0a649a02u);
    CHECK(!parse_ipv4_host_order("", &ip));
    CHECK(!parse_ipv4_host_order("not-an-ip", &ip));
    CHECK(!parse_ipv4_host_order("127.0.0.1 ", &ip));
    CHECK(!parse_ipv4_host_order("999.0.0.1", &ip));
    CHECK(!parse_ipv4_host_order("::1", &ip));

    CHECK(peer_ipv4_matches("", 0x7f000001u));
    CHECK(peer_ipv4_matches("127.0.0.1", 0x7f000001u));
    CHECK(!peer_ipv4_matches("127.0.0.2", 0x7f000001u));
    CHECK(!peer_ipv4_matches("bad-ip", 0x7f000001u));

    // Config validation rejects invalid bind_ip / peer_ip.
    RoceConfig cfg{};
    cfg.rank        = 0;
    cfg.world_size  = 2;
    cfg.master_addr = "127.0.0.1";
    cfg.master_port = 29500;
    cfg.loopback    = true;
    RoceOptions opt{};
    CHECK(validate_config(cfg, opt).ok());
    cfg.bind_ip = "bad";
    CHECK(!validate_config(cfg, opt).ok());
    cfg.bind_ip = "127.0.0.1";
    cfg.peer_ip = "bad";
    CHECK(!validate_config(cfg, opt).ok());
    cfg.peer_ip = "127.0.0.1";
    CHECK(validate_config(cfg, opt).ok());

    // BLAKE3 MAC directionality & key sensitivity.
    uint8_t n0[32]{}, n1[32]{};
    for (uint32_t i = 0u; i < 32u; ++i) {
        n0[i] = static_cast<uint8_t>(i + 1u);
        n1[i] = static_cast<uint8_t>(255u - i);
    }
    const Hash256 m01 = compute_roce_auth_mac("secret-key-alpha", 0, 1, n0, n1);
    const Hash256 m10 = compute_roce_auth_mac("secret-key-alpha", 1, 0, n1, n0);
    const Hash256 m01_dup = compute_roce_auth_mac("secret-key-alpha", 0, 1, n0, n1);
    const Hash256 m01_bad = compute_roce_auth_mac("secret-key-beta", 0, 1, n0, n1);
    CHECK(constant_time_hash_eq(m01, m01_dup));
    CHECK(!constant_time_hash_eq(m01, m10));
    CHECK(!constant_time_hash_eq(m01, m01_bad));
}

void test_tcp_control_security_live() {
    // Helper: pick an ephemeral port by binding TcpControl on 127.0.0.1:0, or use listen_on + accept_peer directly.
    // 1. Successful bind_ip="127.0.0.1", peer_ip="127.0.0.1", mutual BLAKE3 auth_key.
    {
        TcpControl srv, cli;
        uint16_t   port = 0u;
        CHECK(srv.listen_on(0u, &port, "127.0.0.1").ok() && port != 0u);
        srv.close();  // re-open via rendezvous on the known free port (fallback if racing: retry once)

        // Exercise full TcpControl::rendezvous() with bind_ip + peer_ip + auth_key.
        const std::string key = "roce-test-key-v4-0123456789abcdef";
        Status            s0, s1;
        std::thread       t0([&] { s0 = srv.rendezvous(0, "127.0.0.1", port, 3000u, "127.0.0.1", "127.0.0.1", key); });
        std::thread       t1([&] { s1 = cli.rendezvous(1, "127.0.0.1", port, 3000u, "", "", key); });
        t0.join();
        t1.join();
        CHECK(s0.ok());
        CHECK(s1.ok());
        Status b0, b1;
        std::thread tb0([&] { b0 = srv.barrier(2000u); });
        std::thread tb1([&] { b1 = cli.barrier(2000u); });
        tb0.join();
        tb1.join();
        CHECK(b0.ok() && b1.ok());
    }

    // 2. Mismatched auth_key -> BOTH ranks reject cleanly.
    {
        TcpControl probe;
        uint16_t   port = 0u;
        CHECK(probe.listen_on(0u, &port, "127.0.0.1").ok());
        probe.close();

        TcpControl  srv, cli;
        Status      s0, s1;
        std::thread t0([&] { s0 = srv.rendezvous(0, "127.0.0.1", port, 2000u, "127.0.0.1", "127.0.0.1", "key-A"); });
        std::thread t1([&] { s1 = cli.rendezvous(1, "127.0.0.1", port, 2000u, "", "", "key-B"); });
        t0.join();
        t1.join();
        CHECK(!s0.ok());
        CHECK(!s1.ok());
        CHECK(!srv.connected() && !cli.connected());
    }

    // 3. One-sided auth (no silent downgrade): rank 0 requires key, rank 1 has none -> rank 0 rejects!
    {
        TcpControl probe;
        uint16_t   port = 0u;
        CHECK(probe.listen_on(0u, &port, "127.0.0.1").ok());
        probe.close();

        TcpControl  srv, cli;
        Status      s0, s1;
        std::thread t0([&] { s0 = srv.rendezvous(0, "127.0.0.1", port, 2000u, "127.0.0.1", "127.0.0.1", "strict-key"); });
        std::thread t1([&] {
            s1 = cli.rendezvous(1, "127.0.0.1", port, 2000u, "", "", "");
            if (s1.ok()) {
                // Unauthenticated peer tries to proceed to next message (barrier) -> frame tag mismatch!
                s1 = cli.barrier(2000u);
            }
        });
        t0.join();
        t1.join();
        CHECK(!s0.ok());
        CHECK(!s1.ok());
    }

    // 4. Peer-IP rejection: listener expects 127.0.0.2; attacker connects from 127.0.0.1 -> rejected and listener
    //    continues waiting until timeout!
    {
        TcpControl srv;
        uint16_t   port = 0u;
        CHECK(srv.listen_on(0u, &port, "127.0.0.1").ok() && port != 0u);

        std::atomic<bool> attacker_connected{false};
        std::thread       attacker([&] {
            const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
            if (fd < 0) return;
            sockaddr_in sa{};
            sa.sin_family      = AF_INET;
            sa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
            sa.sin_port        = htons(port);
            if (::connect(fd, reinterpret_cast<const sockaddr*>(&sa), sizeof(sa)) == 0) {
                attacker_connected.store(true);
                char buf[16];
                (void)::recv(fd, buf, sizeof(buf), 0);  // listener closes rejected socket cleanly
            }
            (void)::close(fd);
        });

        const Status st = srv.accept_peer(/*timeout_ms=*/300u, /*expected_peer_ip=*/"127.0.0.2");
        attacker.join();
        CHECK(attacker_connected.load());
        CHECK(!st.ok());
        CHECK(!srv.connected());
    }

    // 5. Round 5 hardening: listener stays open across rogue EOF, garbage, wrong-MAC, AND slowloris peers;
    //    legitimate rank 1 arriving afterwards authenticates and completes barrier()!
    {
        TcpControl probe;
        uint16_t   port = 0u;
        CHECK(probe.listen_on(0u, &port, "127.0.0.1").ok() && port != 0u);
        probe.close();

        const std::string good_key = "round5-valid-roce-secret-0123456789";
        TcpControl        srv, good_cli;
        Status            s0, s1;
        std::atomic<bool> rogues_done{false};

        // Rank 0 listens with a 4000 ms overall timeout and a short 250 ms per-peer handshake cap against slowloris.
        std::thread t0([&] {
            s0 = srv.rendezvous(0, "127.0.0.1", port, /*timeout_ms=*/4000u, "127.0.0.1", "127.0.0.1", good_key,
                                /*per_peer_handshake_ms=*/250u);
        });

        auto connect_loopback = [&](int* out_fd) -> bool {
            for (int tries = 0; tries < 50; ++tries) {
                const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
                if (fd < 0) return false;
                sockaddr_in sa{};
                sa.sin_family      = AF_INET;
                sa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
                sa.sin_port        = htons(port);
                if (::connect(fd, reinterpret_cast<const sockaddr*>(&sa), sizeof(sa)) == 0) {
                    *out_fd = fd;
                    return true;
                }
                (void)::close(fd);
                std::this_thread::sleep_for(std::chrono::milliseconds(15));
            }
            return false;
        };

        std::thread rogues_and_peer([&] {
            // Rogue A: immediate connect-and-close (EOF).
            {
                int fd = -1;
                if (connect_loopback(&fd)) (void)::close(fd);
            }
            // Rogue B: sends garbage bytes then closes.
            {
                int fd = -1;
                if (connect_loopback(&fd)) {
                    const char junk[32] = "NOT_A_VALID_SROC_HEADER_GARBAGE";
                    (void)::send(fd, junk, sizeof(junk), 0);
                    (void)::close(fd);
                }
            }
            // Rogue C: valid HELLO, wrong BLAKE3 auth key.
            {
                TcpControl bad_cli;
                const Status bs = bad_cli.rendezvous(1, "127.0.0.1", port, 1000u, "", "", "wrong-key-rogue");
                CHECK(!bs.ok());
            }
            // Rogue D (slowloris): connects, drips 1 byte, and stalls past the 250 ms per-peer handshake timeout.
            {
                int fd = -1;
                if (connect_loopback(&fd)) {
                    const uint8_t b = 0x53u;
                    (void)::send(fd, &b, 1u, 0);
                    char sink[64];
                    // Wait until rank 0 evicts us (closes socket after ~250 ms).
                    while (::recv(fd, sink, sizeof(sink), 0) > 0) {}
                    (void)::close(fd);
                }
            }
            rogues_done.store(true);
            // Legitimate rank 1 connects AFTER all 4 rogues -> must succeed!
            s1 = good_cli.rendezvous(1, "127.0.0.1", port, 2500u, "", "", good_key);
        });

        t0.join();
        rogues_and_peer.join();
        CHECK(rogues_done.load());
        CHECK(s0.ok());
        CHECK(s1.ok());
        CHECK(srv.connected() && good_cli.connected());
        Status b0, b1;
        std::thread tb0([&] { b0 = srv.barrier(1500u); });
        std::thread tb1([&] { b1 = good_cli.barrier(1500u); });
        tb0.join();
        tb1.join();
        CHECK(b0.ok() && b1.ok());
    }
}

struct ScopedEnvVar {
    std::string name;
    bool        had_old = false;
    std::string old_val;
    explicit ScopedEnvVar(const char* n) : name(n) {
        if (const char* cur = std::getenv(n); cur != nullptr) {
            had_old = true;
            old_val = cur;
        }
    }
    void set(const std::string& v) const { (void)::setenv(name.c_str(), v.c_str(), 1); }
    void unset() const { (void)::unsetenv(name.c_str()); }
    ~ScopedEnvVar() {
        if (had_old) (void)::setenv(name.c_str(), old_val.c_str(), 1);
        else (void)::unsetenv(name.c_str());
    }
};

void prop_fuzz_config_env_precedence(uint64_t seed) {
    ScopedEnvVar e_bind("STATOR_ROCE_BIND_IP");
    ScopedEnvVar e_peer("STATOR_ROCE_PEER_IP");
    ScopedEnvVar e_auth("STATOR_ROCE_AUTH_KEY");

    Rng r(seed ^ 0xE0F12345ULL);
    for (uint32_t t = 0u; t < 200u; ++t) {
        auto rand_ip = [&]() {
            return std::to_string(10u) + "." + std::to_string(r.below(256u)) + "." + std::to_string(r.below(256u)) +
                   "." + std::to_string(1u + r.below(254u));
        };
        const std::string env_bind = r.chance(2, 3) ? rand_ip() : "";
        const std::string env_peer = r.chance(2, 3) ? rand_ip() : "";
        const std::string env_auth = r.chance(2, 3) ? ("env-key-" + std::to_string(r.next_u32())) : "";
        if (env_bind.empty()) e_bind.unset();
        else e_bind.set(env_bind);
        if (env_peer.empty()) e_peer.unset();
        else e_peer.set(env_peer);
        if (env_auth.empty()) e_auth.unset();
        else e_auth.set(env_auth);

        RoceConfig cfg{};
        cfg.rank        = 0;
        cfg.world_size  = 2;
        cfg.master_addr = "127.0.0.1";
        cfg.master_port = 29500;
        cfg.loopback    = true;
        if (r.chance(1, 2)) cfg.bind_ip = rand_ip();
        if (r.chance(1, 2)) cfg.peer_ip = rand_ip();
        if (r.chance(1, 2)) cfg.auth_token = "cfg-key-" + std::to_string(r.next_u32());

        const RoceConfig eff = resolve_roce_config(cfg);
        // Explicit EngineConfig / RoceConfig fields ALWAYS win over env fallbacks.
        CHECK(eff.bind_ip == (cfg.bind_ip.empty() ? env_bind : cfg.bind_ip));
        CHECK(eff.peer_ip == (cfg.peer_ip.empty() ? env_peer : cfg.peer_ip));
        CHECK(eff.auth_token == (cfg.auth_token.empty() ? env_auth : cfg.auth_token));
        RoceOptions opt{};
        CHECK(validate_config(eff, opt).ok());
    }

    // Invalid env IP must be caught once resolved before validate_config.
    e_bind.set("not-an-ipv4");
    e_peer.unset();
    e_auth.unset();
    RoceConfig bad{};
    bad.rank        = 0;
    bad.world_size  = 2;
    bad.master_addr = "127.0.0.1";
    bad.master_port = 29500;
    bad.loopback    = true;
    RoceOptions opt{};
    CHECK(!validate_config(resolve_roce_config(bad), opt).ok());
}

// =====================================================================================================================
// 2. Deterministic fuzzing property tests
// =====================================================================================================================
void prop_fuzz_wire_exchange(uint64_t seed) {
    Rng r(seed);
    uint32_t valid_seen = 0u, invalid_seen = 0u;
    for (uint32_t t = 0u; t < 2000u; ++t) {
        const int    exp_rank = static_cast<int>(r.below(2u));
        const bool   req_gid  = r.chance(4, 5);
        WireExchange w        = make_valid_wire(exp_rank);

        // With 75% probability, inject 1..3 field mutations (or completely random bytes).
        if (r.chance(3, 4)) {
            if (r.chance(1, 10)) {
                const auto raw = r.bytes(sizeof(WireExchange));
                std::memcpy(&w, raw.data(), sizeof(WireExchange));
            } else {
                const uint32_t nmut = 1u + static_cast<uint32_t>(r.below(3u));
                for (uint32_t m = 0u; m < nmut; ++m) {
                    switch (r.below(11u)) {
                        case 0u: w.magic ^= (1u << r.below(32u)); break;
                        case 1u: w.version = static_cast<uint16_t>(r.below(16u)); break;
                        case 2u: w.rank = static_cast<uint16_t>(r.below(4u)); break;
                        case 3u: w.tp_size = static_cast<uint16_t>(r.below(5u)); break;
                        case 4u: w.flags = static_cast<uint32_t>(r.below(4u)); break;
                        case 5u:
                            w.qpn = r.chance(1, 2) ? 0u : (0x01000000u | static_cast<uint32_t>(r.next_u32()));
                            break;
                        case 6u: w.psn = (1u << 24) | static_cast<uint32_t>(r.next_u32()); break;
                        case 7u: w.rkey = r.chance(3, 4) ? 0u : static_cast<uint32_t>(r.next_u32()); break;
                        case 8u: w.mtu = static_cast<uint32_t>(r.below(10u)); break;
                        case 9u:
                            w.recv_addr = r.chance(1, 3) ? 0u : (w.recv_addr + 1u + r.below(kRoceRecvAddrAlign - 1u));
                            break;
                        case 10u: std::memset(w.gid, 0, sizeof(w.gid)); break;
                    }
                }
            }
        }
        const bool   want = wire_should_be_valid(w, exp_rank, 2, req_gid);
        const Status got  = validate_wire_exchange(w, exp_rank, 2, req_gid);
        CHECK(got.ok() == want);
        if (want) ++valid_seen;
        else ++invalid_seen;
    }
    CHECK(valid_seen > 200u && invalid_seen > 1000u);
}

void prop_fuzz_blake3_mac(uint64_t seed) {
    Rng r(seed ^ 0xB1A4E3ULL);
    for (uint32_t t = 0u; t < 1000u; ++t) {
        const size_t klen = 1u + static_cast<size_t>(r.below(128u));
        std::string  key(klen, '\0');
        for (size_t i = 0u; i < klen; ++i) key[i] = static_cast<char>(1u + r.below(254u));

        uint8_t n0[32]{}, n1[32]{};
        for (uint32_t i = 0u; i < 32u; ++i) {
            n0[i] = static_cast<uint8_t>(r.next_u32());
            n1[i] = static_cast<uint8_t>(r.next_u32());
        }
        const int r0 = static_cast<int>(r.below(2u));
        const int r1 = 1 - r0;

        const Hash256 mac      = compute_roce_auth_mac(key, r0, r1, n0, n1);
        const Hash256 mac_same = compute_roce_auth_mac(key, r0, r1, n0, n1);
        CHECK(constant_time_hash_eq(mac, mac_same));

        // 1-bit flip in key changes MAC.
        std::string key_flip = key;
        key_flip[r.below(klen)] ^= static_cast<char>(1u << r.below(7u));
        if (key_flip != key) {
            CHECK(!constant_time_hash_eq(mac, compute_roce_auth_mac(key_flip, r0, r1, n0, n1)));
        }

        // 1-bit flip in sender nonce changes MAC.
        uint8_t n0_flip[32];
        std::memcpy(n0_flip, n0, 32u);
        n0_flip[r.below(32u)] ^= static_cast<uint8_t>(1u << r.below(8u));
        CHECK(!constant_time_hash_eq(mac, compute_roce_auth_mac(key, r0, r1, n0_flip, n1)));

        // 1-bit flip in receiver nonce changes MAC.
        uint8_t n1_flip[32];
        std::memcpy(n1_flip, n1, 32u);
        n1_flip[r.below(32u)] ^= static_cast<uint8_t>(1u << r.below(8u));
        CHECK(!constant_time_hash_eq(mac, compute_roce_auth_mac(key, r0, r1, n0, n1_flip)));

        // Direction swap (reflection) changes MAC.
        CHECK(!constant_time_hash_eq(mac, compute_roce_auth_mac(key, r1, r0, n0, n1)));

        // Constant-time equality catches arbitrary 1-bit flip in digest.
        Hash256 mac_flip = mac;
        mac_flip[r.below(32u)] ^= static_cast<uint8_t>(1u << r.below(8u));
        CHECK(!constant_time_hash_eq(mac, mac_flip));
    }
}

void prop_fuzz_peer_ipv4(uint64_t seed) {
    Rng r(seed ^ 0x19F117E4ULL);
    for (uint32_t t = 0u; t < 1000u; ++t) {
        const uint32_t a = static_cast<uint32_t>(r.below(256u));
        const uint32_t b = static_cast<uint32_t>(r.below(256u));
        const uint32_t c = static_cast<uint32_t>(r.below(256u));
        const uint32_t d = static_cast<uint32_t>(r.below(256u));
        const uint32_t host_ip = (a << 24) | (b << 16) | (c << 8) | d;
        const std::string ip_s =
            std::to_string(a) + "." + std::to_string(b) + "." + std::to_string(c) + "." + std::to_string(d);

        uint32_t parsed = 0u;
        CHECK(parse_ipv4_host_order(ip_s, &parsed) && parsed == host_ip);
        CHECK(peer_ipv4_matches(ip_s, host_ip));
        CHECK(peer_ipv4_matches("", host_ip));
        const uint32_t other_ip = host_ip ^ (1u << r.below(32u));
        CHECK(!peer_ipv4_matches(ip_s, other_ip));
    }
}

} // namespace

int main(int argc, char** argv) {
    const prop::Config cfg = prop::config_from_args(argc, argv);
    test_targeted_wire_validation();
    test_targeted_ip_and_mac();
    test_tcp_control_security_live();
    prop_fuzz_wire_exchange(cfg.seed);
    prop_fuzz_blake3_mac(cfg.seed);
    prop_fuzz_peer_ipv4(cfg.seed);
    prop_fuzz_config_env_precedence(cfg.seed);
    std::printf("prop_roce_handshake: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail != 0 ? 1 : 0;
}
