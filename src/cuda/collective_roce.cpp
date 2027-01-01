// src/cuda/collective_roce.cpp — RoceCollective (v23-roce-comm + v24-roce-fast): TP=2 CollectiveBackend over 1..4-HCA
// ConnectX-7 RoCEv2 (libibverbs, STATOR_HAS_IBVERBS) or the in-process LoopbackBus (cfg.loopback, always available).
//
// Pieces (see collective_roce.hpp for the doorbell protocol and the slot-reuse invariants R1..R5):
//   * env / pure helpers ............ STATOR_NO_V23_ROCE[_STRIPE], STATOR_NO_V24_ROCE_FAST (re-read per call), HCA list
//                                     parsing + f0 -> f1 fallback, 1..4-way stripe plan, inline threshold, RoCEv2 GID
//                                     scoring (unit-tested).
//   * TcpControl .................... master_addr:master_port rendezvous (rank 0 listens with SO_REUSEADDR, rank 1
//                                     retries a bounded non-blocking connect), framed full-duplex poll() exchange
//                                     (EINTR / partial I/O safe), broadcast and barrier.
//   * LoopbackBus ................... registry of sessions *awaiting a partner*, keyed by (master_addr, master_port);
//                                     the entry is erased the moment both ranks joined, so sequential tests reusing a
//                                     port always get a fresh session. Data plane = memcpy into the peer's mapped
//                                     stage_recv slot (exactly what the RDMA write does), control plane = mailboxes.
//   * IbTransport (STATOR_HAS_IBVERBS) RC QP per HCA (1..4; RESET -> INIT -> RTR -> RTS, RoCEv2 GRH), staging MRs, 128
//                                     pre-posted recv WRs per QP (replenished on every completion), RDMA_WRITE_WITH_IMM
//                                     (imm = htonl(seq)), IBV_SEND_INLINE <= min(4 KiB, max_inline_data) with only every
//                                     16th inline WR signaled (SQ occupancy tracked per QP, drained well before wrap),
//                                     non-inline WRs always signaled; 1..4-way 64 B-aligned striping above 16 KiB; only
//                                     the plan's HCAs (+ any HCA still owing a send CQE) are polled; ack once the
//                                     peer's recv CQE(s) of the seq arrived and (R3, non-inline only) the local send
//                                     CQE(s) of seq - kRoceR3PipeLag (pipelined, Wave G5c default) or of the seq
//                                     itself (STATOR_NO_ROCE_R3_PIPE=1) completed (RoceSendTracker). Recv CQEs of
//                                     seq + 1 on any HCA are banked per HCA (R5: the peer is <= 1 seq ahead).
//   * RDMA control QP (Wave G9b) .... dedicated RC QP + CQ + 2-slot MRs on HCA 0 (kTagCtlQp handshake, both ranks
//                                     agree or both stay on TCP): barrier / broadcast_bytes / exchange_host_bytes with
//                                     payloads <= 4 KiB are one 4136 B RDMA write each way, polled on the slot's
//                                     tail_seq (see RoceCtlSlot). STATOR_NO_ROCE_RDMA_CTL=1: TCP control plane.
//   * CPU proxy thread .............. polls DoorbellCtrl::req_seq (hot spin 65536 polls [+ 50 ms by time on the IB
//                                     plane, pinned to a big core: STATOR_ROCE_PROXY_CPU] -> yield -> 50 us sleep),
//                                     processes seqs strictly in order from the per-slot descriptors cmd[seq % 4]
//                                     (the GPU may ring up to kRoceMaxInFlight = 2 ahead of ack_seq), acq_rel fences
//                                     around doorbell reads and before the ack_seq release store.
//   * STATOR_HAS_CUDA == 0 .......... host emulation of the single-CTA st_roce kernels (same doorbell protocol,
//                                     synchronous, incl. the fused hc_write / res_norm), so the whole proxy /
//                                     loopback path runs in the host-fallback build (macOS / CPU CI).

#include "armature/hash.hpp"
#include "cuda/collective_roce.hpp"
#include "cuda/cuda_internal.hpp"

#if defined(STATOR_HAS_IBVERBS)
#  include <infiniband/verbs.h>
#endif

#include <arpa/inet.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <unistd.h>

#if defined(__linux__)
#  include <pthread.h>
#  include <sched.h>
#endif

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <random>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace stator {

namespace {

using Clock = std::chrono::steady_clock;

// ---- Doorbell field access from the host (the GPU side uses PTX ld.acquire.sys / st.release.sys) ----------------
uint64_t load_acquire_u64(const uint64_t* p) noexcept { return __atomic_load_n(p, __ATOMIC_ACQUIRE); }
uint64_t load_relaxed_u64(const uint64_t* p) noexcept { return __atomic_load_n(p, __ATOMIC_RELAXED); }
uint32_t load_acquire_u32(const uint32_t* p) noexcept { return __atomic_load_n(p, __ATOMIC_ACQUIRE); }
uint32_t load_relaxed_u32(const uint32_t* p) noexcept { return __atomic_load_n(p, __ATOMIC_RELAXED); }
void     store_release_u64(uint64_t* p, uint64_t v) noexcept { __atomic_store_n(p, v, __ATOMIC_RELEASE); }
void     store_release_u32(uint32_t* p, uint32_t v) noexcept { __atomic_store_n(p, v, __ATOMIC_RELEASE); }

inline void cpu_relax() noexcept {
#if defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#elif defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#else
    std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

std::string errno_str(const char* what, int err) { return std::string(what) + ": " + std::strerror(err); }

int remaining_ms(Clock::time_point deadline) noexcept {
    const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now()).count();
    if (left <= 0) return 0;
    return left > 1000 ? 1000 : static_cast<int>(left);  // poll in <= 1 s slices
}

bool env_u64(const char* name, uint64_t* out) {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return false;
    char* end = nullptr;
    errno = 0;
    const unsigned long long x = std::strtoull(v, &end, 0);
    if (errno != 0 || end == v || *end != '\0') return false;
    *out = static_cast<uint64_t>(x);
    return true;
}

uint32_t clamp_u32(uint64_t v) noexcept { return v > UINT32_MAX ? UINT32_MAX : static_cast<uint32_t>(v); }

// Wave G4b: CPU for the IB-plane proxy thread (it busy-polls the doorbell and the CQs; its wake-up latency and the
// speed of its ibv_post_send / ibv_poll_cq path sit on every collective's critical path). Read ONCE at create.
//   STATOR_ROCE_PROXY_CPU = N    : pin to CPU N
//   STATOR_ROCE_PROXY_CPU = off  : (or -1, or anything malformed) no pinning
//   unset                        : among the CPUs this process may run on, ordered by /sys cpu_capacity (descending,
//                                  then CPU index descending), take entry `rank` — a big core on heterogeneous parts
//                                  (GB10: X925 + A725 clusters), and distinct CPUs for two ranks sharing one host.
// Returns -1 for "no pinning" (non-Linux, fewer than 2 allowed CPUs, disabled).
int proxy_cpu_choice(int rank) {
#if defined(__linux__)
    const char* v = std::getenv("STATOR_ROCE_PROXY_CPU");
    if (v != nullptr && v[0] != '\0') {
        uint64_t c = 0;
        if (env_u64("STATOR_ROCE_PROXY_CPU", &c) && c < static_cast<uint64_t>(CPU_SETSIZE)) return static_cast<int>(c);
        return -1;
    }
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0 || CPU_COUNT(&allowed) < 2) return -1;
    std::vector<std::pair<long, int>> cand;  // (capacity, cpu)
    for (int c = 0; c < CPU_SETSIZE; ++c) {
        if (!CPU_ISSET(c, &allowed)) continue;
        long          cap = 0;  // no capacity file (homogeneous CPUs): all equal
        std::ifstream f("/sys/devices/system/cpu/cpu" + std::to_string(c) + "/cpu_capacity");
        if (!(f && (f >> cap))) cap = 0;
        cand.emplace_back(cap, c);
    }
    if (cand.size() < 2) return -1;
    std::sort(cand.begin(), cand.end(), [](const std::pair<long, int>& a, const std::pair<long, int>& b) {
        return a.first != b.first ? a.first > b.first : a.second > b.second;
    });
    return cand[static_cast<size_t>(rank < 0 ? 0 : rank) % cand.size()].second;
#else
    (void)rank;
    return -1;
#endif
}

// Control-plane frame tags.
constexpr uint32_t kFrameMagic   = 0x434F5253u;  // "SROC"
constexpr uint32_t kProtoVersion = 25u;  // v25: validated WireExchange + optional BLAKE3 challenge-nonce auth
constexpr uint32_t kTagHello     = 0x48454C4Fu;
constexpr uint32_t kTagAuthNonce = 0x41554E43u;  // "AUNC": 32 B mutual challenge nonce exchange
constexpr uint32_t kTagAuthMac   = 0x41554D43u;  // "AUMC": 32 B keyed BLAKE3 auth MAC exchange
constexpr uint32_t kTagBarrier   = 0x42415252u;
constexpr uint32_t kTagBcast     = 0x42434153u;
constexpr uint32_t kTagExchange  = 0x45584348u;  // "EXCH": exchange_host_bytes (asymmetric host payloads)
// Frames whose payloads are both <= this go out as ONE coalesced [header | payload] packet (one send syscall) and are
// received through a stack staging buffer; the bytes on the wire are identical to the two-step path.
constexpr uint64_t kSmallFrameBytes = 4096;

struct FrameHeader {
    uint32_t magic;
    uint32_t tag;
    uint64_t aux;
    uint64_t bytes;
};
static_assert(sizeof(FrameHeader) == 24, "fixed control frame header");

#if defined(MSG_NOSIGNAL)
constexpr int kSendFlags = MSG_NOSIGNAL;
#else
constexpr int kSendFlags = 0;
#endif

void configure_stream_socket(int fd) noexcept {
    int one = 1;
    (void)::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#if defined(SO_NOSIGPIPE)
    (void)::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
}

// Non-blocking connect bounded by timeout_ms; leaves the socket blocking on success.
bool connect_with_timeout(int fd, const sockaddr* sa, socklen_t len, int timeout_ms, int* err) {
    const int flags = ::fcntl(fd, F_GETFL, 0);
    if (flags < 0 || ::fcntl(fd, F_SETFL, flags | O_NONBLOCK) != 0) {
        *err = errno;
        return false;
    }
    const int rc = ::connect(fd, sa, len);
    if (rc != 0) {
        if (errno != EINPROGRESS && errno != EINTR) {
            *err = errno;
            return false;
        }
        pollfd p{};
        p.fd = fd;
        p.events = POLLOUT;
        for (;;) {
            const int r = ::poll(&p, 1, timeout_ms);
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) {
                *err = (r == 0) ? ETIMEDOUT : errno;
                return false;
            }
            break;
        }
        int soerr = 0;
        socklen_t sl = sizeof(soerr);
        if (::getsockopt(fd, SOL_SOCKET, SO_ERROR, &soerr, &sl) != 0) {
            *err = errno;
            return false;
        }
        if (soerr != 0) {
            *err = soerr;
            return false;
        }
    }
    if (::fcntl(fd, F_SETFL, flags) != 0) {
        *err = errno;
        return false;
    }
    return true;
}

} // namespace

// =====================================================================================================================
// Env / pure helpers
// =====================================================================================================================
namespace roce {

bool env_flag_set(const char* name) noexcept {
    if (name == nullptr) return false;
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && !(v[0] == '0' && v[1] == '\0');
}

bool roce_v23_enabled() noexcept { return !env_flag_set("STATOR_NO_V23_ROCE"); }
bool roce_stripe_enabled() noexcept { return !env_flag_set("STATOR_NO_V23_ROCE_STRIPE"); }
bool roce_v24_fast_enabled() noexcept { return !env_flag_set("STATOR_NO_V24_ROCE_FAST"); }
bool roce_mg_fuse_enabled() noexcept { return !env_flag_set("STATOR_NO_MG_ROCE_FUSE"); }
bool roce_r3_pipe_enabled() noexcept { return !env_flag_set("STATOR_NO_ROCE_R3_PIPE"); }
bool roce_rdma_ctl_enabled() noexcept { return !env_flag_set("STATOR_NO_ROCE_RDMA_CTL"); }

uint32_t roce_bf16_stage_max_ctas_override_from_env() noexcept {
    if (env_flag_set("STATOR_NO_ROCE_G11_STAGE_CAP")) return kRoceMaxCtas;
    const char* v = std::getenv("STATOR_ROCE_BF16_STAGE_MAX_CTAS");
    if (v != nullptr && v[0] != '\0') {
        char* end         = nullptr;
        errno             = 0;
        const long long x = std::strtoll(v, &end, 0);
        if (end != v && *end == '\0') {
            if (errno == ERANGE) return x < 0 ? 1u : kRoceMaxCtas;
            if (x < 1) return 1u;
            if (x > static_cast<long long>(kRoceMaxCtas)) return kRoceMaxCtas;
            return static_cast<uint32_t>(x);
        }
    }
    return 0u;
}

uint32_t roce_bf16_stage_max_ctas_from_env() noexcept {
    const uint32_t ov = roce_bf16_stage_max_ctas_override_from_env();
    return ov != 0u ? ov : kRoceBf16StageMaxCtas;
}

RoceOptions options_from_env() {
    RoceOptions o;
    uint64_t v = 0;
    if (env_u64("STATOR_ROCE_STAGING_BYTES", &v)) o.staging_bytes = v;
    if (env_u64("STATOR_ROCE_TIMEOUT_MS", &v)) o.op_timeout_ms = clamp_u32(v);
    if (env_u64("STATOR_ROCE_CONNECT_TIMEOUT_MS", &v)) o.connect_timeout_ms = clamp_u32(v);
    if (env_u64("STATOR_ROCE_GID_INDEX", &v) && v < 65536) o.gid_index = static_cast<int>(v);
    o.stripe = roce_stripe_enabled();
    return o;
}

Status parse_hca_list(std::string_view list, std::vector<std::string>* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "parse_hca_list: null out");
    out->clear();
    std::vector<std::string> names;
    size_t pos = 0;
    for (;;) {
        const size_t comma = list.find(',', pos);
        std::string_view tok = list.substr(pos, comma == std::string_view::npos ? std::string_view::npos : comma - pos);
        while (!tok.empty() && (tok.front() == ' ' || tok.front() == '\t')) tok.remove_prefix(1);
        while (!tok.empty() && (tok.back() == ' ' || tok.back() == '\t')) tok.remove_suffix(1);
        if (tok.empty()) {
            return Status::Err(ErrorCode::InvalidArgument,
                               "hca_list: empty HCA name in '" + std::string(list) + "'");
        }
        names.emplace_back(tok);
        if (comma == std::string_view::npos) break;
        pos = comma + 1;
    }
    if (names.size() > kRoceMaxHcas) {
        return Status::Err(ErrorCode::InvalidArgument, "hca_list: at most " + std::to_string(kRoceMaxHcas) +
                                                           " HCAs supported, got " + std::to_string(names.size()));
    }
    for (size_t i = 0; i < names.size(); ++i) {
        for (size_t j = i + 1; j < names.size(); ++j) {
            if (names[i] == names[j]) {
                return Status::Err(ErrorCode::InvalidArgument, "hca_list: duplicate HCA '" + names[i] + "'");
            }
        }
    }
    *out = std::move(names);
    return Status::Ok();
}

std::string fallback_hca_name(std::string_view name) {
    if (name.size() < 3 || name.substr(name.size() - 2) != "f0") return std::string();
    std::string fb(name);
    fb.back() = '1';
    return fb;
}

Status validate_config(const RoceConfig& cfg, const RoceOptions& opt) {
    if (cfg.world_size != 2) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "RoceCollective: world_size must be 2 (TP=2), got " + std::to_string(cfg.world_size));
    }
    if (cfg.rank != 0 && cfg.rank != 1) {
        return Status::Err(ErrorCode::InvalidArgument, "RoceCollective: rank must be 0 or 1, got " +
                                                           std::to_string(cfg.rank));
    }
    if (cfg.master_port == 0) return Status::Err(ErrorCode::InvalidArgument, "RoceCollective: master_port is 0");
    if (!cfg.loopback && cfg.master_addr.empty()) {
        return Status::Err(ErrorCode::InvalidArgument, "RoceCollective: master_addr is required (non-loopback)");
    }
    if (opt.staging_bytes < kRoceMinStaging || opt.staging_bytes > kRoceMaxStaging ||
        opt.staging_bytes % kRoceStagingQuantum != 0) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "RoceCollective: staging_bytes " + std::to_string(opt.staging_bytes) + " must be a multiple of " +
                               std::to_string(kRoceStagingQuantum >> 10) + " KiB (" + std::to_string(kRoceSlots) +
                               " slots x 4 KiB) in [" + std::to_string(kRoceMinStaging >> 10) + " KiB, " +
                               std::to_string(kRoceMaxStaging >> 20) + " MiB]");
    }
    if (opt.op_timeout_ms == 0 || opt.connect_timeout_ms == 0) {
        return Status::Err(ErrorCode::InvalidArgument, "RoceCollective: timeouts must be > 0 ms");
    }
    if (!cfg.bind_ip.empty() && !parse_ipv4_host_order(cfg.bind_ip, nullptr)) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "RoceCollective: invalid bind_ip '" + cfg.bind_ip + "' (expected IPv4)");
    }
    if (!cfg.peer_ip.empty() && !parse_ipv4_host_order(cfg.peer_ip, nullptr)) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "RoceCollective: invalid peer_ip '" + cfg.peer_ip + "' (expected IPv4)");
    }
    if (!cfg.loopback) {
        std::vector<std::string> names;
        Status st = parse_hca_list(cfg.hca_list, &names);
        if (!st.ok()) return st;
    }
    return Status::Ok();
}

// =====================================================================================================================
// RDMA bootstrap security helpers (IPv4 filtering, keyed BLAKE3 challenge-nonce MAC, strict WireExchange validation)
// =====================================================================================================================
bool parse_ipv4_host_order(std::string_view ip, uint32_t* out_host_order) noexcept {
    if (ip.empty() || ip.size() >= INET_ADDRSTRLEN) return false;
    char buf[INET_ADDRSTRLEN]{};
    std::memcpy(buf, ip.data(), ip.size());
    buf[ip.size()] = '\0';
    in_addr a{};
    if (::inet_pton(AF_INET, buf, &a) != 1) return false;
    if (out_host_order != nullptr) *out_host_order = ntohl(a.s_addr);
    return true;
}

bool peer_ipv4_matches(std::string_view expected_ip, uint32_t actual_ipv4_host_order) noexcept {
    if (expected_ip.empty()) return true;
    uint32_t expected_host = 0u;
    if (!parse_ipv4_host_order(expected_ip, &expected_host)) return false;
    return expected_host == actual_ipv4_host_order;
}

std::string resolve_auth_key(std::string_view cfg_token) {
    if (!cfg_token.empty()) return std::string(cfg_token);
    const char* env = std::getenv("STATOR_ROCE_AUTH_KEY");
    return (env != nullptr && env[0] != '\0') ? std::string(env) : std::string();
}

RoceConfig resolve_roce_config(const RoceConfig& cfg) {
    RoceConfig out = cfg;
    if (out.bind_ip.empty()) {
        if (const char* e = std::getenv("STATOR_ROCE_BIND_IP"); e != nullptr && e[0] != '\0') out.bind_ip = e;
    }
    if (out.peer_ip.empty()) {
        if (const char* e = std::getenv("STATOR_ROCE_PEER_IP"); e != nullptr && e[0] != '\0') out.peer_ip = e;
    }
    out.auth_token = resolve_auth_key(out.auth_token);
    return out;
}

Hash256 compute_roce_auth_mac(std::string_view key, int sender_rank, int receiver_rank,
                              const uint8_t sender_nonce[32], const uint8_t receiver_nonce[32]) noexcept {
    // RFC 2104 HMAC-BLAKE3-256 over a 64-byte block with explicit domain separation.
    constexpr size_t kBlock = 64u;
    uint8_t k_block[kBlock]{};
    if (key.size() > kBlock) {
        const Hash256 kh = armature::hash::blake3_256(key);
        std::memcpy(k_block, kh.data(), kh.size());
    } else if (!key.empty()) {
        std::memcpy(k_block, key.data(), key.size());
    }
    uint8_t ipad[kBlock]{};
    uint8_t opad[kBlock]{};
    for (size_t i = 0; i < kBlock; ++i) {
        ipad[i] = static_cast<uint8_t>(k_block[i] ^ 0x36u);
        opad[i] = static_cast<uint8_t>(k_block[i] ^ 0x5cu);
    }

    armature::hash::Blake3Hasher inner;
    inner.update(ipad, kBlock);
    inner.update(std::string_view("stator.roce.auth.v1"));
    inner.update_u32(static_cast<uint32_t>(sender_rank));
    inner.update_u32(static_cast<uint32_t>(receiver_rank));
    if (sender_nonce != nullptr) inner.update(sender_nonce, 32u);
    if (receiver_nonce != nullptr) inner.update(receiver_nonce, 32u);
    const Hash256 inner_digest = inner.finalize();

    armature::hash::Blake3Hasher outer;
    outer.update(opad, kBlock);
    outer.update(inner_digest.data(), inner_digest.size());
    return outer.finalize();
}

bool constant_time_hash_eq(const Hash256& a, const Hash256& b) noexcept {
    uint8_t diff = 0u;
    for (size_t i = 0; i < a.size(); ++i) diff |= static_cast<uint8_t>(a[i] ^ b[i]);
    return diff == 0u;
}

Status validate_wire_exchange(const WireExchange& w, int expected_peer_rank, int expected_tp_size, bool require_gid) {
    if (w.magic != kRoceWireMagic) {
        return Status::Err(ErrorCode::FormatError, "RoceCollective: malformed WireExchange (bad magic)");
    }
    if (w.version != kRoceWireVersion) {
        return Status::Err(ErrorCode::FormatError,
                           "RoceCollective: WireExchange version mismatch (" + std::to_string(w.version) +
                               ", expected " + std::to_string(kRoceWireVersion) + ")");
    }
    if (expected_tp_size != 2 || w.tp_size != static_cast<uint16_t>(expected_tp_size)) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "RoceCollective: WireExchange tp_size mismatch (" + std::to_string(w.tp_size) +
                               ", expected " + std::to_string(expected_tp_size) + ")");
    }
    if (expected_peer_rank < 0 || expected_peer_rank >= expected_tp_size ||
        w.rank != static_cast<uint16_t>(expected_peer_rank)) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "RoceCollective: WireExchange rank mismatch (" + std::to_string(w.rank) + ", expected " +
                               std::to_string(expected_peer_rank) + ")");
    }
    if (w.flags != 0u) {
        return Status::Err(ErrorCode::FormatError, "RoceCollective: WireExchange reserved flags non-zero");
    }
    if (w.qpn == 0u || (w.qpn >> 24) != 0u) {
        return Status::Err(ErrorCode::InvalidArgument, "RoceCollective: WireExchange invalid QPN");
    }
    if ((w.psn >> 24) != 0u) {
        return Status::Err(ErrorCode::InvalidArgument, "RoceCollective: WireExchange invalid PSN (> 24-bit)");
    }
    if (w.rkey == 0u) {
        return Status::Err(ErrorCode::InvalidArgument, "RoceCollective: WireExchange zero rkey");
    }
    if (w.mtu < kRoceMtuMin || w.mtu > kRoceMtuMax) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "RoceCollective: WireExchange invalid MTU enum " + std::to_string(w.mtu));
    }
    if (w.recv_addr == 0u || (w.recv_addr % kRoceRecvAddrAlign) != 0u) {
        return Status::Err(ErrorCode::InvalidArgument, "RoceCollective: WireExchange null or unaligned recv_addr");
    }
    if (require_gid) {
        uint8_t any = 0u;
        for (uint8_t b : w.gid) any |= b;
        if (any == 0u) {
            return Status::Err(ErrorCode::InvalidArgument, "RoceCollective: WireExchange all-zero GID");
        }
    }
    return Status::Ok();
}

StripePlan plan_stripes(uint64_t nbytes, uint32_t num_hcas, bool stripe_enabled) noexcept {
    StripePlan p;
    if (nbytes == 0) return p;
    const uint32_t ways = std::min(num_hcas, kRoceMaxHcas);
    if (ways >= 2 && stripe_enabled && nbytes > kRoceStripeMinBytes) {
        // nbytes > 16 KiB and ways <= 4 => share >= 4 KiB > 0; offsets stay 64 B aligned, remainder on the last part.
        const uint64_t share = (nbytes / ways) & ~(kRoceStripeAlign - 1);
        p.parts = ways;
        for (uint32_t i = 0; i + 1 < ways; ++i) p.len[i] = share;
        p.len[ways - 1] = nbytes - share * (ways - 1);
        return p;
    }
    p.parts  = 1;
    p.len[0] = nbytes;
    return p;
}

bool use_inline(uint64_t nbytes, uint32_t max_inline_data) noexcept {
    return nbytes > 0 && nbytes <= kRoceInlineMaxBytes && nbytes <= max_inline_data;
}

bool gid_ipv4(const uint8_t raw[16], uint32_t* ipv4_host_order) noexcept {
    for (int i = 0; i < 10; ++i) {
        if (raw[i] != 0) return false;
    }
    if (raw[10] != 0xff || raw[11] != 0xff) return false;
    if (ipv4_host_order != nullptr) {
        *ipv4_host_order = (static_cast<uint32_t>(raw[12]) << 24) | (static_cast<uint32_t>(raw[13]) << 16) |
                           (static_cast<uint32_t>(raw[14]) << 8) | static_cast<uint32_t>(raw[15]);
    }
    return true;
}

int gid_score(const uint8_t raw[16], bool is_rocev2) noexcept {
    bool zero = true;
    for (int i = 0; i < 16; ++i) zero = zero && raw[i] == 0;
    if (zero || !is_rocev2) return 0;
    uint32_t ip = 0;
    if (!gid_ipv4(raw, &ip)) return 1;
    const uint32_t net24 = ip >> 8;
    if (net24 == 0x0A649Au || net24 == 0x0A649Bu) return 3;  // 10.100.154.x / 10.100.155.x direct cable
    return 2;
}

// =====================================================================================================================
// TcpControl
// =====================================================================================================================
TcpControl::~TcpControl() { close(); }

void TcpControl::close_peer_fd() noexcept {
    if (fd_ >= 0) {
        (void)::shutdown(fd_, SHUT_RDWR);
        (void)::close(fd_);
        fd_ = -1;
    }
}

void TcpControl::close_listener() noexcept {
    if (listen_fd_ >= 0) {
        (void)::close(listen_fd_);
        listen_fd_ = -1;
    }
}

void TcpControl::close() noexcept {
    close_peer_fd();
    close_listener();
}

bool TcpControl::peer_signaled() const noexcept {
    if (fd_ < 0) return true;
    pollfd p{};
    p.fd     = fd_;
    p.events = POLLIN;
    const int r = ::poll(&p, 1, 0);
    return r > 0 && (p.revents & (POLLIN | POLLHUP | POLLERR | POLLNVAL)) != 0;
}

namespace {

bool fill_auth_nonce(uint8_t out[32]) noexcept {
    if (out == nullptr) return false;
#if defined(__APPLE__)
    ::arc4random_buf(out, 32u);
#else
    const int fd = ::open("/dev/urandom", O_RDONLY);
    if (fd < 0) return false;
    size_t got = 0u;
    while (got < 32u) {
        const ssize_t n = ::read(fd, out + got, 32u - got);
        if (n > 0) {
            got += static_cast<size_t>(n);
        } else if (n < 0 && errno == EINTR) {
            continue;
        } else {
            (void)::close(fd);
            return false;
        }
    }
    (void)::close(fd);
#endif
    uint8_t any = 0u;
    for (size_t i = 0; i < 32u; ++i) any |= out[i];
    return any != 0u;
}

bool nonce_is_all_zero(const uint8_t n[32]) noexcept {
    uint8_t any = 0u;
    for (size_t i = 0; i < 32u; ++i) any |= n[i];
    return any == 0u;
}

} // namespace

Status TcpControl::listen_on(uint16_t port, uint16_t* bound_port, const std::string& bind_ip) {
    std::lock_guard<std::mutex> lk(mu_);
    if (fd_ >= 0 || listen_fd_ >= 0) return Status::Err(ErrorCode::InvalidArgument, "TcpControl: already open");
    uint32_t bind_host = INADDR_ANY;
    if (!bind_ip.empty() && !parse_ipv4_host_order(bind_ip, &bind_host)) {
        return Status::Err(ErrorCode::InvalidArgument, "TcpControl: invalid bind_ip '" + bind_ip + "'");
    }
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return Status::Err(ErrorCode::IoError, errno_str("socket", errno));
    int one = 1;
    (void)::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in addr{};
    addr.sin_family      = AF_INET;
    addr.sin_addr.s_addr = htonl(bind_host);
    addr.sin_port        = htons(port);
    if (::bind(fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) != 0) {
        const int e = errno;
        (void)::close(fd);
        return Status::Err(ErrorCode::IoError, errno_str(("bind port " + std::to_string(port)).c_str(), e));
    }
    if (::listen(fd, 4) != 0) {
        const int e = errno;
        (void)::close(fd);
        return Status::Err(ErrorCode::IoError, errno_str("listen", e));
    }
    if (bound_port != nullptr) {
        sockaddr_in got{};
        socklen_t   len = sizeof(got);
        if (::getsockname(fd, reinterpret_cast<sockaddr*>(&got), &len) != 0) {
            const int e = errno;
            (void)::close(fd);
            return Status::Err(ErrorCode::IoError, errno_str("getsockname", e));
        }
        *bound_port = ntohs(got.sin_port);
    }
    listen_fd_ = fd;
    return Status::Ok();
}

Status TcpControl::accept_peer(uint32_t timeout_ms, const std::string& expected_peer_ip) {
    std::lock_guard<std::mutex> lk(mu_);
    if (listen_fd_ < 0) return Status::Err(ErrorCode::InvalidArgument, "TcpControl: accept without listen");
    if (fd_ >= 0) return Status::Err(ErrorCode::InvalidArgument, "TcpControl: peer already connected");
    if (!expected_peer_ip.empty() && !parse_ipv4_host_order(expected_peer_ip, nullptr)) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "TcpControl: invalid expected peer_ip '" + expected_peer_ip + "'");
    }
    const auto deadline = Clock::now() + std::chrono::milliseconds(timeout_ms);
    for (;;) {
        pollfd p{};
        p.fd = listen_fd_;
        p.events = POLLIN;
        const int r = ::poll(&p, 1, remaining_ms(deadline));
        if (r < 0) {
            if (errno == EINTR) continue;
            return Status::Err(ErrorCode::IoError, errno_str("poll(accept)", errno));
        }
        if (r == 0) {
            if (Clock::now() >= deadline) {
                return Status::Err(ErrorCode::IoError, "TcpControl: timed out waiting for rank 1 to connect");
            }
            continue;
        }
        sockaddr_in peer_addr{};
        socklen_t   peer_len = sizeof(peer_addr);
        const int   fd       = ::accept(listen_fd_, reinterpret_cast<sockaddr*>(&peer_addr), &peer_len);
        if (fd < 0) {
            if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK || errno == ECONNABORTED) continue;
            return Status::Err(ErrorCode::IoError, errno_str("accept", errno));
        }
        if (!expected_peer_ip.empty()) {
            const bool ipv4_ok = (peer_len >= sizeof(sockaddr_in) && peer_addr.sin_family == AF_INET);
            const uint32_t actual_host = ipv4_ok ? ntohl(peer_addr.sin_addr.s_addr) : 0u;
            if (!ipv4_ok || !peer_ipv4_matches(expected_peer_ip, actual_host)) {
                char got_ip[INET_ADDRSTRLEN] = "non-ipv4";
                if (ipv4_ok) (void)::inet_ntop(AF_INET, &peer_addr.sin_addr, got_ip, sizeof(got_ip));
                std::fprintf(stderr,
                             "[stator] TcpControl: rejecting unexpected peer %s (expected %s); continuing to listen\n",
                             got_ip, expected_peer_ip.c_str());
                (void)::close(fd);
                if (Clock::now() >= deadline) {
                    return Status::Err(ErrorCode::IoError,
                                       "TcpControl: timed out waiting for expected peer " + expected_peer_ip);
                }
                continue;
            }
        }
        configure_stream_socket(fd);
        fd_ = fd;
        // Keep listen_fd_ open: rendezvous() closes it ONLY after HELLO + BLAKE3 auth succeed.
        return Status::Ok();
    }
}

Status TcpControl::connect_peer(const std::string& host, uint16_t port, uint32_t timeout_ms) {
    std::lock_guard<std::mutex> lk(mu_);
    if (fd_ >= 0) return Status::Err(ErrorCode::InvalidArgument, "TcpControl: already connected");
    const auto        deadline = Clock::now() + std::chrono::milliseconds(timeout_ms);
    const std::string port_str = std::to_string(port);
    std::string       last     = "no attempt";
    for (;;) {
        addrinfo hints{};
        hints.ai_family   = AF_UNSPEC;
        hints.ai_socktype = SOCK_STREAM;
        addrinfo* res     = nullptr;
        const int gai     = ::getaddrinfo(host.c_str(), port_str.c_str(), &hints, &res);
        if (gai == 0) {
            for (addrinfo* ai = res; ai != nullptr; ai = ai->ai_next) {
                const int fd = ::socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
                if (fd < 0) {
                    last = errno_str("socket", errno);
                    continue;
                }
                int       err   = 0;
                const int slice = std::max(1, remaining_ms(deadline));  // <= 1 s per attempt
                if (connect_with_timeout(fd, ai->ai_addr, ai->ai_addrlen, slice, &err)) {
                    ::freeaddrinfo(res);
                    configure_stream_socket(fd);
                    fd_ = fd;
                    return Status::Ok();
                }
                last = errno_str("connect", err);
                (void)::close(fd);
            }
            ::freeaddrinfo(res);
        } else {
            last = std::string("getaddrinfo: ") + ::gai_strerror(gai);
        }
        if (Clock::now() >= deadline) {
            return Status::Err(ErrorCode::IoError, "TcpControl: connect to " + host + ":" + port_str +
                                                       " timed out (" + last + ")");
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
}

namespace {

uint32_t remaining_total_ms(Clock::time_point deadline) noexcept {
    const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now()).count();
    if (left <= 0) return 0u;
    return left > static_cast<long long>(UINT32_MAX) ? UINT32_MAX : static_cast<uint32_t>(left);
}

void set_socket_io_timeout(int fd, uint32_t timeout_ms) noexcept {
    if (fd < 0) return;
    timeval tv{};
    tv.tv_sec  = static_cast<decltype(tv.tv_sec)>(timeout_ms / 1000u);
    tv.tv_usec = static_cast<decltype(tv.tv_usec)>((timeout_ms % 1000u) * 1000u);
    (void)::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    (void)::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
}

} // namespace

Status TcpControl::handshake_peer(int rank, const std::string& auth_key, uint32_t handshake_timeout_ms) {
    const auto peer_deadline = Clock::now() + std::chrono::milliseconds(handshake_timeout_ms);
    {
        std::lock_guard<std::mutex> lk(mu_);
        set_socket_io_timeout(fd_, handshake_timeout_ms);
    }
    auto step_tmo = [&]() noexcept -> uint32_t { return std::max<uint32_t>(1u, remaining_total_ms(peer_deadline)); };

    const uint32_t mine[2]   = {kProtoVersion, static_cast<uint32_t>(rank)};
    uint32_t       theirs[2] = {0, 0};
    Status         st        = sendrecv(kTagHello, kProtoVersion, mine, sizeof(mine), theirs, sizeof(theirs), step_tmo());
    if (!st.ok()) return st;
    if (theirs[0] != kProtoVersion || theirs[1] != static_cast<uint32_t>(1 - rank)) {
        std::lock_guard<std::mutex> lk(mu_);
        close_peer_fd();
        return Status::Err(ErrorCode::InvalidArgument,
                           "TcpControl: peer announced rank " + std::to_string(theirs[1]) + " (expected " +
                               std::to_string(1 - rank) + ")");
    }
    if (!auth_key.empty()) {
        if (remaining_total_ms(peer_deadline) == 0u) {
            std::lock_guard<std::mutex> lk(mu_);
            close_peer_fd();
            return Status::Err(ErrorCode::IoError, "TcpControl: peer handshake timed out before auth nonce");
        }
        uint8_t my_nonce[32]{};
        uint8_t peer_nonce[32]{};
        if (!fill_auth_nonce(my_nonce)) {
            std::lock_guard<std::mutex> lk(mu_);
            close_peer_fd();
            return Status::Err(ErrorCode::IoError, "TcpControl: failed to generate challenge nonce");
        }
        st = sendrecv(kTagAuthNonce, 0, my_nonce, sizeof(my_nonce), peer_nonce, sizeof(peer_nonce), step_tmo());
        if (!st.ok()) return st;
        if (nonce_is_all_zero(peer_nonce) || std::memcmp(my_nonce, peer_nonce, sizeof(my_nonce)) == 0) {
            std::lock_guard<std::mutex> lk(mu_);
            close_peer_fd();
            return Status::Err(ErrorCode::InvalidArgument, "TcpControl: invalid or reflected peer challenge nonce");
        }
        if (remaining_total_ms(peer_deadline) == 0u) {
            std::lock_guard<std::mutex> lk(mu_);
            close_peer_fd();
            return Status::Err(ErrorCode::IoError, "TcpControl: peer handshake timed out before auth MAC");
        }
        const Hash256 my_mac   = compute_roce_auth_mac(auth_key, rank, 1 - rank, my_nonce, peer_nonce);
        const Hash256 want_mac = compute_roce_auth_mac(auth_key, 1 - rank, rank, peer_nonce, my_nonce);
        Hash256       peer_mac{};
        st = sendrecv(kTagAuthMac, 0, my_mac.data(), my_mac.size(), peer_mac.data(), peer_mac.size(), step_tmo());
        if (!st.ok()) return st;
        if (!constant_time_hash_eq(peer_mac, want_mac)) {
            std::lock_guard<std::mutex> lk(mu_);
            close_peer_fd();
            return Status::Err(ErrorCode::InvalidArgument, "TcpControl: RoCE peer authentication failed");
        }
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        set_socket_io_timeout(fd_, 0u);  // restore default blocking/poll-controlled timeout for post-auth ops
    }
    return Status::Ok();
}

Status TcpControl::rendezvous(int rank, const std::string& host, uint16_t port, uint32_t timeout_ms,
                              const std::string& bind_ip, const std::string& expected_peer_ip,
                              const std::string& auth_key, uint32_t per_peer_handshake_ms) {
    if (rank != 0 && rank != 1) return Status::Err(ErrorCode::InvalidArgument, "TcpControl: rank must be 0 or 1");
    const auto overall_deadline = Clock::now() + std::chrono::milliseconds(timeout_ms);
    const uint32_t hs_cap       = per_peer_handshake_ms == 0u ? kRoceDefaultHandshakeTimeoutMs : per_peer_handshake_ms;

    if (rank == 1) {
        Status st = connect_peer(host, port, timeout_ms);
        if (!st.ok()) {
            std::lock_guard<std::mutex> lk(mu_);
            close();
            return st;
        }
        const uint32_t rem = remaining_total_ms(overall_deadline);
        st = handshake_peer(rank, auth_key, std::max<uint32_t>(1u, rem));
        if (!st.ok()) {
            std::lock_guard<std::mutex> lk(mu_);
            close();
        }
        return st;
    }

    // Rank 0: bind & listen, then accept and authenticate peers in a loop. Keep listen_fd_ open across any failed
    // handshake / bad MAC / rogue EOF / slowloris peer; close listen_fd_ ONLY after handshake + auth succeed!
    Status st = listen_on(port, nullptr, bind_ip);
    if (!st.ok()) {
        std::lock_guard<std::mutex> lk(mu_);
        close();
        return st;
    }
    Status last_err = Status::Ok();
    for (;;) {
        const uint32_t rem_accept = remaining_total_ms(overall_deadline);
        if (rem_accept == 0u) break;
        st = accept_peer(rem_accept, expected_peer_ip);
        if (!st.ok()) {
            std::lock_guard<std::mutex> lk(mu_);
            close();
            return !last_err.ok() ? last_err : st;
        }
        const uint32_t rem_hs = remaining_total_ms(overall_deadline);
        if (rem_hs == 0u) {
            std::lock_guard<std::mutex> lk(mu_);
            close();
            return !last_err.ok()
                       ? last_err
                       : Status::Err(ErrorCode::IoError, "TcpControl: timed out waiting for rank 1 handshake");
        }
        const uint32_t hs_ms = std::min<uint32_t>(rem_hs, hs_cap);
        const Status   hs    = handshake_peer(rank, auth_key, hs_ms);
        if (hs.ok()) {
            std::lock_guard<std::mutex> lk(mu_);
            close_listener();
            return Status::Ok();
        }
        std::fprintf(stderr,
                     "[stator] TcpControl: rejecting peer after failed handshake/auth (%s); keeping listener open\n",
                     hs.message.c_str());
        {
            std::lock_guard<std::mutex> lk(mu_);
            close_peer_fd();
        }
        last_err = hs;
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        close();
    }
    return !last_err.ok()
               ? last_err
               : Status::Err(ErrorCode::IoError, "TcpControl: timed out waiting for authenticated rank 1");
}

// Caller holds mu_. Progresses send and receive together, so two large symmetric payloads never deadlock.
Status TcpControl::duplex(const uint8_t* sbuf, uint64_t sbytes, uint8_t* rbuf, uint64_t rbytes,
                          uint32_t timeout_ms) {
    if (fd_ < 0) return Status::Err(ErrorCode::IoError, "TcpControl: not connected");
    constexpr uint64_t kIoSlice = 1ULL << 20;
    const auto deadline = Clock::now() + std::chrono::milliseconds(timeout_ms);
    uint64_t   sent = 0, got = 0;
    while (sent < sbytes || got < rbytes) {
        pollfd p{};
        p.fd     = fd_;
        p.events = 0;
        if (sent < sbytes) p.events |= POLLOUT;
        if (got < rbytes) p.events |= POLLIN;
        const int r = ::poll(&p, 1, remaining_ms(deadline));
        if (r < 0) {
            if (errno == EINTR) continue;
            return Status::Err(ErrorCode::IoError, errno_str("poll", errno));
        }
        if (r == 0) {
            if (Clock::now() >= deadline) return Status::Err(ErrorCode::IoError, "TcpControl: exchange timed out");
            continue;
        }
        if ((p.revents & (POLLERR | POLLNVAL)) != 0) {
            return Status::Err(ErrorCode::IoError, "TcpControl: socket error");
        }
        if (got < rbytes && (p.revents & (POLLIN | POLLHUP)) != 0) {
            const ssize_t n = ::recv(fd_, rbuf + got, static_cast<size_t>(std::min(rbytes - got, kIoSlice)),
                                     MSG_DONTWAIT);
            if (n > 0) {
                got += static_cast<uint64_t>(n);
            } else if (n == 0) {
                return Status::Err(ErrorCode::IoError, "TcpControl: peer closed the control connection");
            } else if (errno != EINTR && errno != EAGAIN && errno != EWOULDBLOCK) {
                return Status::Err(ErrorCode::IoError, errno_str("recv", errno));
            }
        } else if ((p.revents & POLLHUP) != 0) {
            return Status::Err(ErrorCode::IoError, "TcpControl: peer hung up");
        }
        if (sent < sbytes && (p.revents & POLLOUT) != 0) {
            const ssize_t n = ::send(fd_, sbuf + sent, static_cast<size_t>(std::min(sbytes - sent, kIoSlice)),
                                     kSendFlags | MSG_DONTWAIT);
            if (n > 0) {
                sent += static_cast<uint64_t>(n);
            } else if (n < 0 && errno != EINTR && errno != EAGAIN && errno != EWOULDBLOCK) {
                return Status::Err(ErrorCode::IoError, errno_str("send", errno));
            }
        }
    }
    return Status::Ok();
}

// The peer's frame header against this side's (tag, aux, expected payload size); shared by both sendrecv paths.
static Status check_peer_header(const FrameHeader& theirs, uint32_t tag, uint64_t aux, uint64_t recv_bytes) {
    if (theirs.magic != kFrameMagic || theirs.tag != tag) {
        return Status::Err(ErrorCode::FormatError, "TcpControl: control frame mismatch (peer out of step)");
    }
    if (theirs.aux != aux) {
        return Status::Err(ErrorCode::InvalidArgument, "TcpControl: peer disagrees (aux " + std::to_string(aux) +
                                                           " vs peer " + std::to_string(theirs.aux) + ")");
    }
    if (theirs.bytes != recv_bytes) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "TcpControl: peer payload " + std::to_string(theirs.bytes) + " B, expected " +
                               std::to_string(recv_bytes) + " B");
    }
    return Status::Ok();
}

// Caller holds mu_ (and closes on error). One full-duplex loop: the coalesced outgoing packet is attempted once BEFORE
// the first poll() (a <= 4120 B packet normally leaves in that single send), while the peer's header + payload are
// read into a stack staging buffer (never more than this frame's 24 + recv_bytes, never into recv_buf before the header
// validated). The header is checked as soon as its 24 B arrived (a short / mismatched peer frame fails at once instead
// of waiting for payload bytes that never come). A header mismatch closes the connection exactly as the two-step path.
Status TcpControl::sendrecv_small(uint32_t tag, uint64_t aux, const void* send_buf, uint64_t send_bytes,
                                  void* recv_buf, uint64_t recv_bytes, uint32_t timeout_ms) {
    if (fd_ < 0) return Status::Err(ErrorCode::IoError, "TcpControl: not connected");
    constexpr uint64_t kHdr = sizeof(FrameHeader);
    uint8_t            spkt[kHdr + kSmallFrameBytes];
    uint8_t            rpkt[kHdr + kSmallFrameBytes];
    const FrameHeader  mine{kFrameMagic, tag, aux, send_bytes};
    std::memcpy(spkt, &mine, kHdr);
    if (send_bytes > 0) std::memcpy(spkt + kHdr, send_buf, static_cast<size_t>(send_bytes));
    const uint64_t stot = kHdr + send_bytes;
    const uint64_t rtot = kHdr + recv_bytes;
    uint64_t       sent = 0, got = 0;
    bool           hdr_ok = false;
    const auto try_send = [&]() -> Status {
        const ssize_t n = ::send(fd_, spkt + sent, static_cast<size_t>(stot - sent), kSendFlags | MSG_DONTWAIT);
        if (n > 0) {
            sent += static_cast<uint64_t>(n);
        } else if (n < 0 && errno != EINTR && errno != EAGAIN && errno != EWOULDBLOCK) {
            return Status::Err(ErrorCode::IoError, errno_str("send", errno));
        }
        return Status::Ok();
    };
    Status st = try_send();
    if (!st.ok()) return st;
    const auto deadline = Clock::now() + std::chrono::milliseconds(timeout_ms);
    while (sent < stot || got < rtot) {
        pollfd p{};
        p.fd     = fd_;
        p.events = 0;
        if (sent < stot) p.events |= POLLOUT;
        if (got < rtot) p.events |= POLLIN;
        const int r = ::poll(&p, 1, remaining_ms(deadline));
        if (r < 0) {
            if (errno == EINTR) continue;
            return Status::Err(ErrorCode::IoError, errno_str("poll", errno));
        }
        if (r == 0) {
            if (Clock::now() >= deadline) return Status::Err(ErrorCode::IoError, "TcpControl: exchange timed out");
            continue;
        }
        if ((p.revents & (POLLERR | POLLNVAL)) != 0) {
            return Status::Err(ErrorCode::IoError, "TcpControl: socket error");
        }
        if (got < rtot && (p.revents & (POLLIN | POLLHUP)) != 0) {
            const ssize_t n = ::recv(fd_, rpkt + got, static_cast<size_t>(rtot - got), MSG_DONTWAIT);
            if (n > 0) {
                got += static_cast<uint64_t>(n);
            } else if (n == 0) {
                return Status::Err(ErrorCode::IoError, "TcpControl: peer closed the control connection");
            } else if (errno != EINTR && errno != EAGAIN && errno != EWOULDBLOCK) {
                return Status::Err(ErrorCode::IoError, errno_str("recv", errno));
            }
            if (!hdr_ok && got >= kHdr) {
                FrameHeader theirs{};
                std::memcpy(&theirs, rpkt, kHdr);
                st = check_peer_header(theirs, tag, aux, recv_bytes);
                if (!st.ok()) return st;
                hdr_ok = true;
            }
        } else if ((p.revents & POLLHUP) != 0) {
            return Status::Err(ErrorCode::IoError, "TcpControl: peer hung up");
        }
        if (sent < stot && (p.revents & POLLOUT) != 0) {
            st = try_send();
            if (!st.ok()) return st;
        }
    }
    if (recv_bytes > 0) std::memcpy(recv_buf, rpkt + kHdr, static_cast<size_t>(recv_bytes));
    return Status::Ok();
}

Status TcpControl::sendrecv(uint32_t tag, uint64_t aux, const void* send_buf, uint64_t send_bytes, void* recv_buf,
                            uint64_t recv_bytes, uint32_t timeout_ms) {
    if ((send_bytes > 0 && send_buf == nullptr) || (recv_bytes > 0 && recv_buf == nullptr)) {
        return Status::Err(ErrorCode::InvalidArgument, "TcpControl::sendrecv: null buffer");
    }
    std::lock_guard<std::mutex> lk(mu_);
    if (send_bytes <= kSmallFrameBytes && recv_bytes <= kSmallFrameBytes) {
        const Status st = sendrecv_small(tag, aux, send_buf, send_bytes, recv_buf, recv_bytes, timeout_ms);
        if (!st.ok()) close_peer_fd();
        return st;
    }
    FrameHeader mine{kFrameMagic, tag, aux, send_bytes};
    FrameHeader theirs{};
    Status st = duplex(reinterpret_cast<const uint8_t*>(&mine), sizeof(mine), reinterpret_cast<uint8_t*>(&theirs),
                       sizeof(theirs), timeout_ms);
    if (!st.ok()) {
        close_peer_fd();
        return st;
    }
    st = check_peer_header(theirs, tag, aux, recv_bytes);
    if (!st.ok()) {
        close_peer_fd();
        return st;
    }
    st = duplex(static_cast<const uint8_t*>(send_buf), send_bytes, static_cast<uint8_t*>(recv_buf), recv_bytes,
                timeout_ms);
    if (!st.ok()) close_peer_fd();
    return st;
}

Status TcpControl::barrier(uint32_t timeout_ms) {
    return sendrecv(kTagBarrier, 0, nullptr, 0, nullptr, 0, timeout_ms);
}

Status TcpControl::broadcast(int my_rank, int root, void* buf, uint64_t bytes, uint32_t timeout_ms) {
    if ((root != 0 && root != 1) || (my_rank != 0 && my_rank != 1)) {
        return Status::Err(ErrorCode::InvalidArgument, "TcpControl::broadcast: rank / root must be 0 or 1");
    }
    if (bytes > 0 && buf == nullptr) return Status::Err(ErrorCode::InvalidArgument, "broadcast: null buffer");
    if (my_rank == root) return sendrecv(kTagBcast, bytes, buf, bytes, nullptr, 0, timeout_ms);
    return sendrecv(kTagBcast, bytes, nullptr, 0, buf, bytes, timeout_ms);
}

} // namespace roce

// =====================================================================================================================
// LoopbackBus (in-process rank 0 <-> rank 1)
// =====================================================================================================================
namespace {

struct LoopbackSession {
    struct Mail {
        bool                 full = false;
        uint32_t             tag  = 0;
        uint64_t             aux  = 0;
        std::vector<uint8_t> data;
    };

    std::mutex              mu;
    std::condition_variable cv;
    bool                    joined[2]     = {false, false};
    bool                    open[2]       = {false, false};
    uint64_t                slot_bytes[2] = {0, 0};
    uint8_t*                recv_host[2]  = {nullptr, nullptr};  // where the PEER writes rank r's incoming data
    uint32_t                writers[2]    = {0, 0};              // in-flight memcpys into recv_host[r]
    uint64_t                posted[2]     = {0, 0};              // highest seq rank r delivered to its peer
    Mail                    box[2];                              // control mail destined to rank r
};

using LoopbackKey = std::pair<std::string, uint16_t>;

std::mutex& loopback_registry_mu() {
    static std::mutex m;
    return m;
}
std::map<LoopbackKey, std::shared_ptr<LoopbackSession>>& loopback_registry() {
    static std::map<LoopbackKey, std::shared_ptr<LoopbackSession>> r;
    return r;
}

std::string loopback_name(const LoopbackKey& k) { return "loopback " + k.first + ":" + std::to_string(k.second); }

Status loopback_join(const std::string& addr, uint16_t port, int rank, uint64_t slot_bytes, uint8_t* recv_host,
                     uint32_t timeout_ms, std::shared_ptr<LoopbackSession>* out) {
    const LoopbackKey key(addr, port);
    const int         peer = 1 - rank;
    std::shared_ptr<LoopbackSession> s;
    {
        std::lock_guard<std::mutex> g(loopback_registry_mu());
        auto& reg = loopback_registry();
        auto  it  = reg.find(key);
        if (it != reg.end()) {
            s = it->second;
            std::lock_guard<std::mutex> lk(s->mu);
            if (s->joined[rank]) {
                return Status::Err(ErrorCode::Busy, loopback_name(key) + ": rank " + std::to_string(rank) +
                                                        " is already waiting for a partner");
            }
            s->joined[rank]     = true;
            s->open[rank]       = true;
            s->slot_bytes[rank] = slot_bytes;
            s->recv_host[rank]  = recv_host;
            reg.erase(it);  // complete: later joins on the same key start a fresh session
            s->cv.notify_all();
        } else {
            s = std::make_shared<LoopbackSession>();
            s->joined[rank]     = true;
            s->open[rank]       = true;
            s->slot_bytes[rank] = slot_bytes;
            s->recv_host[rank]  = recv_host;
            reg.emplace(key, s);
        }
    }
    bool partner = false;
    {
        std::unique_lock<std::mutex> lk(s->mu);
        partner = s->cv.wait_for(lk, std::chrono::milliseconds(timeout_ms), [&] { return s->joined[peer]; });
    }
    if (!partner) {
        std::lock_guard<std::mutex> g(loopback_registry_mu());
        std::lock_guard<std::mutex> lk(s->mu);
        if (!s->joined[peer]) {
            auto& reg = loopback_registry();
            auto  it  = reg.find(key);
            if (it != reg.end() && it->second == s) reg.erase(it);
            s->open[rank]      = false;
            s->recv_host[rank] = nullptr;
            return Status::Err(ErrorCode::IoError, loopback_name(key) + ": rendezvous timed out waiting for rank " +
                                                       std::to_string(peer));
        }
    }
    std::lock_guard<std::mutex> lk(s->mu);
    if (s->slot_bytes[0] != s->slot_bytes[1]) {
        s->open[rank]      = false;
        s->recv_host[rank] = nullptr;
        s->cv.notify_all();
        return Status::Err(ErrorCode::InvalidArgument,
                           loopback_name(key) + ": ranks disagree on staging slot size (" +
                               std::to_string(s->slot_bytes[0]) + " vs " + std::to_string(s->slot_bytes[1]) + ")");
    }
    *out = std::move(s);
    return Status::Ok();
}

// After return, the peer never writes into rank's staging again (memory may be freed).
void loopback_leave(LoopbackSession& s, int rank) {
    std::unique_lock<std::mutex> lk(s.mu);
    s.open[rank]      = false;
    s.recv_host[rank] = nullptr;
    s.cv.notify_all();
    s.cv.wait(lk, [&] { return s.writers[rank] == 0; });
}

// Proxy data plane: "RDMA write" stage_send[slot] into the peer's stage_recv[slot], then wait for the peer's seq.
Status loopback_exchange(LoopbackSession& s, int rank, uint64_t seq, uint64_t offset, const uint8_t* src,
                         uint64_t nbytes, const std::atomic<bool>& stop, uint32_t timeout_ms) {
    const int peer = 1 - rank;
    uint8_t*  dst  = nullptr;
    {
        std::lock_guard<std::mutex> lk(s.mu);
        if (!s.open[peer] || s.recv_host[peer] == nullptr) {
            return Status::Err(ErrorCode::IoError, "loopback: peer left before seq " + std::to_string(seq));
        }
        ++s.writers[peer];
        dst = s.recv_host[peer];
    }
    std::memcpy(dst + offset, src, static_cast<size_t>(nbytes));
    std::unique_lock<std::mutex> lk(s.mu);
    --s.writers[peer];
    s.posted[rank] = seq;
    s.cv.notify_all();
    const auto deadline = Clock::now() + std::chrono::milliseconds(timeout_ms);
    while (s.posted[peer] < seq) {
        if (stop.load(std::memory_order_acquire)) return Status::Err(ErrorCode::Cancelled, "loopback: proxy stopping");
        if (!s.open[peer]) {
            return Status::Err(ErrorCode::IoError, "loopback: peer left while waiting for seq " + std::to_string(seq));
        }
        if (Clock::now() >= deadline) {
            return Status::Err(ErrorCode::IoError, "loopback: timed out waiting for peer seq " + std::to_string(seq));
        }
        s.cv.wait_for(lk, std::chrono::milliseconds(2));
    }
    return Status::Ok();
}

Status loopback_sendrecv(LoopbackSession& s, int rank, uint32_t tag, uint64_t aux, const void* send_buf,
                         uint64_t send_bytes, void* recv_buf, uint64_t recv_bytes, uint32_t timeout_ms) {
    if ((send_bytes > 0 && send_buf == nullptr) || (recv_bytes > 0 && recv_buf == nullptr)) {
        return Status::Err(ErrorCode::InvalidArgument, "loopback sendrecv: null buffer");
    }
    const int  peer     = 1 - rank;
    const auto deadline = Clock::now() + std::chrono::milliseconds(timeout_ms);
    std::unique_lock<std::mutex> lk(s.mu);
    while (s.box[peer].full) {  // previous message not yet consumed by the peer
        if (!s.open[peer]) return Status::Err(ErrorCode::IoError, "loopback: peer left");
        if (s.cv.wait_until(lk, deadline) == std::cv_status::timeout && s.box[peer].full) {
            return Status::Err(ErrorCode::IoError, "loopback: control send timed out");
        }
    }
    if (!s.open[peer]) return Status::Err(ErrorCode::IoError, "loopback: peer left");
    LoopbackSession::Mail& m = s.box[peer];
    const uint8_t*         sp = static_cast<const uint8_t*>(send_buf);
    m.full = true;
    m.tag  = tag;
    m.aux  = aux;
    m.data.assign(sp, sp + send_bytes);
    s.cv.notify_all();
    while (!s.box[rank].full) {
        if (!s.open[peer]) return Status::Err(ErrorCode::IoError, "loopback: peer left");
        if (s.cv.wait_until(lk, deadline) == std::cv_status::timeout && !s.box[rank].full) {
            return Status::Err(ErrorCode::IoError, "loopback: control receive timed out");
        }
    }
    LoopbackSession::Mail got = std::move(s.box[rank]);
    s.box[rank] = LoopbackSession::Mail{};
    s.cv.notify_all();
    lk.unlock();
    if (got.tag != tag) return Status::Err(ErrorCode::FormatError, "loopback: control frame mismatch");
    if (got.aux != aux) {
        return Status::Err(ErrorCode::InvalidArgument, "loopback: peer disagrees (aux " + std::to_string(aux) +
                                                           " vs peer " + std::to_string(got.aux) + ")");
    }
    if (got.data.size() != recv_bytes) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "loopback: peer payload " + std::to_string(got.data.size()) + " B, expected " +
                               std::to_string(recv_bytes) + " B");
    }
    if (recv_bytes > 0) std::memcpy(recv_buf, got.data.data(), static_cast<size_t>(recv_bytes));
    return Status::Ok();
}

} // namespace

// =====================================================================================================================
// libibverbs data plane (dual-HCA ConnectX-7 RoCEv2)
// =====================================================================================================================
#if defined(STATOR_HAS_IBVERBS)
namespace {

constexpr uint8_t  kIbPort          = 1;
constexpr int      kIbCqDepth       = 512;
constexpr uint32_t kIbSendDepth     = 64;
constexpr uint32_t kIbRecvDepth     = 128;
constexpr uint32_t kIbInlineRequest = 512;   // CX-7 mlx5 caps vary (~256..900 B); read back the actual value
constexpr int      kIbPollBatch     = 16;
// Selective signaling of inline WRs: every kIbSignalEvery-th inline WR (and every non-inline WR) is signaled. One
// signaled CQE retires every earlier WR of the QP, so SQ occupancy stays <= kIbSignalEvery + in-flight signaled WRs.
// Posting forces a signal at kIbSqSignalMark outstanding WRs and drains the CQ at kIbSqDrainMark (never wraps).
constexpr uint32_t kIbSignalEvery   = 16;
constexpr uint32_t kIbSqSignalMark  = kIbSendDepth / 2;
constexpr uint32_t kIbSqDrainMark   = kIbSendDepth - 8;
static_assert(kIbSignalEvery < kIbSqSignalMark && kIbSqSignalMark < kIbSqDrainMark && kIbSqDrainMark < kIbSendDepth,
              "SQ watermarks");
// Send wr_id layout: [63:32] seq (low 32 bits), [31] "counts for the ack" (non-inline), [30:0] per-QP post index.
// The seq field is matched by RoceSendTracker::complete inside its <= kRoceSlots-seq window (wrap safe).
constexpr uint64_t kIbWrAckBit      = 1ULL << 31;
constexpr uint32_t kIbWrIdxMask     = 0x7FFFFFFFu;
constexpr uint32_t kTagConfig       = 0x43464721u;
constexpr uint32_t kTagHcaCount     = 0x4843414Eu;
constexpr uint32_t kTagIbInfo       = 0x49424E46u;
constexpr uint32_t kTagBye          = 0x42594521u;
constexpr uint32_t kTagCtlQp        = 0x43544C51u;  // "CTLQ": Wave G9b control QP (aux 0: CtlQpWire, aux 1: RTS ok)
// Wave G9b control QP on HCA 0: one signaled RDMA write per call, its CQE reaped before the call returns, so the SQ
// holds <= 1 WR and the CQ <= 1 CQE. No recv WRs are ever consumed (plain RDMA_WRITE); max_recv_wr only keeps the
// QP init attributes conventional. Every write is kRoceCtlWriteBytes (4136 B): never inline (max_inline_data = 0).
constexpr int      kIbCtlCqDepth    = 16;
constexpr uint32_t kIbCtlSendDepth  = 8;
constexpr uint32_t kIbCtlRecvDepth  = 2;
constexpr auto     kIbCtlHotSpin    = std::chrono::milliseconds(5);  // hot spin, then 50 us sleeps
constexpr auto     kIbCtlPeerGrace  = std::chrono::milliseconds(2);  // tail re-check before "peer left"

struct IbHca {
    std::string  name;
    ibv_context* ctx        = nullptr;
    ibv_pd*      pd         = nullptr;
    ibv_cq*      cq         = nullptr;
    ibv_qp*      qp         = nullptr;
    ibv_mr*      send_mr    = nullptr;
    ibv_mr*      recv_mr    = nullptr;
    int          gid_index  = -1;
    uint8_t      gid[16]    = {};
    int          active_mtu = 0;   // enum ibv_mtu value
    uint16_t     lid        = 0;
    uint32_t     psn        = 0;
    uint32_t     max_inline = 0;
    uint32_t     early_recv = 0;   // recv CQEs already seen for the NEXT seq (peer may run one seq ahead, R5)
    uint32_t     sq_posted  = 0;   // post index of the last posted send WR (mod 2^31)
    uint32_t     sq_done    = 0;   // post index of the last completed SIGNALED send WR (retires all earlier WRs)
    uint32_t     unsignaled = 0;   // inline WRs posted unsignaled since the last signaled WR
};

// Send WRs not yet retired by a polled signaled completion (SQ occupancy).
uint32_t ib_sq_outstanding(const IbHca& h) noexcept { return (h.sq_posted - h.sq_done) & kIbWrIdxMask; }

// Wave G9b control-QP metadata (kTagCtlQp, aux 0). LID / GID / MTU are HCA 0's, already exchanged in WireExchange.
// enabled == 0: STATOR_NO_ROCE_RDMA_CTL=1 or local creation failed (the other fields are then zero).
struct CtlQpWire {
    uint32_t enabled;
    uint32_t qpn;
    uint32_t psn;
    uint32_t rkey;
    uint64_t recv_addr;
};
static_assert(sizeof(CtlQpWire) == 24 && std::is_trivially_copyable_v<CtlQpWire>, "CtlQpWire wire layout");

// Wave G9b control QP + its own CQ (send AND recv) and two kRoceCtlSlots-slot MRs on HCA 0's PD. Its own CQ keeps
// its CQEs away from ib_poll / ib_drain_sends (which reject foreign opcodes / wr_ids).
struct IbCtl {
    ibv_cq*            cq          = nullptr;
    ibv_qp*            qp          = nullptr;
    ibv_mr*            send_mr     = nullptr;
    ibv_mr*            recv_mr     = nullptr;
    roce::RoceCtlSlot* send        = nullptr;  // kRoceCtlSlots slots, posix_memalign(4096), zeroed
    roce::RoceCtlSlot* recv        = nullptr;  // kRoceCtlSlots slots, remote-writable by the peer
    uint64_t           remote_addr = 0;        // peer's recv slots
    uint32_t           remote_rkey = 0;
    uint32_t           psn         = 0;
    uint64_t           seq         = 0;        // last control seq (both ranks advance in lock step)
};
constexpr size_t kIbCtlRegionBytes = roce::kRoceCtlSlots * sizeof(roce::RoceCtlSlot);

struct IbState {
    std::vector<IbHca>  hcas;
    roce::WireExchange  remote[roce::kRoceMaxHcas] = {};
    IbCtl               ctl;
};

bool gid_is_rocev2(const std::string& dev, int idx) {
    std::ifstream f("/sys/class/infiniband/" + dev + "/ports/1/gid_attrs/types/" + std::to_string(idx));
    std::string   line;
    if (!f || !std::getline(f, line)) return false;
    return line.find("v2") != std::string::npos || line.find("V2") != std::string::npos;
}

void ib_destroy(IbHca& h) noexcept {
    if (h.qp != nullptr) (void)ibv_destroy_qp(h.qp);
    if (h.cq != nullptr) (void)ibv_destroy_cq(h.cq);
    if (h.send_mr != nullptr) (void)ibv_dereg_mr(h.send_mr);
    if (h.recv_mr != nullptr) (void)ibv_dereg_mr(h.recv_mr);
    if (h.pd != nullptr) (void)ibv_dealloc_pd(h.pd);
    if (h.ctx != nullptr) (void)ibv_close_device(h.ctx);
    h.qp = nullptr;
    h.cq = nullptr;
    h.send_mr = nullptr;
    h.recv_mr = nullptr;
    h.pd = nullptr;
    h.ctx = nullptr;
}

Status ib_err(const IbHca& h, const char* what, int err) {
    return Status::Err(ErrorCode::IoError, h.name + ": " + what + ": " + std::strerror(err));
}

Status ib_open(const std::string& name, int gid_override, IbHca* h) {
    int          num  = 0;
    ibv_device** list = ibv_get_device_list(&num);
    if (list == nullptr) return Status::Err(ErrorCode::Unsupported, errno_str("ibv_get_device_list", errno));
    ibv_device* dev = nullptr;
    for (int i = 0; i < num; ++i) {
        const char* n = ibv_get_device_name(list[i]);
        if (n != nullptr && name == n) {
            dev = list[i];
            break;
        }
    }
    if (dev == nullptr) {
        ibv_free_device_list(list);
        return Status::Err(ErrorCode::Unsupported, "RDMA device '" + name + "' not found");
    }
    h->name = name;
    h->ctx  = ibv_open_device(dev);
    ibv_free_device_list(list);
    if (h->ctx == nullptr) return ib_err(*h, "ibv_open_device", errno);

    ibv_port_attr pa;
    std::memset(&pa, 0, sizeof(pa));
    if (ibv_query_port(h->ctx, kIbPort, &pa) != 0) {
        const Status st = ib_err(*h, "ibv_query_port", errno);
        ib_destroy(*h);
        return st;
    }
    if (pa.state != IBV_PORT_ACTIVE) {
        ib_destroy(*h);
        return Status::Err(ErrorCode::Unsupported, name + ": port 1 is not ACTIVE");
    }
    h->active_mtu = static_cast<int>(pa.active_mtu);
    h->lid        = pa.lid;

    int best = -1;
    if (gid_override >= 0) {
        if (gid_override >= pa.gid_tbl_len) {
            ib_destroy(*h);
            return Status::Err(ErrorCode::InvalidArgument, name + ": STATOR_ROCE_GID_INDEX out of range");
        }
        best = gid_override;
    } else {
        int best_score = 0;
        for (int i = 0; i < pa.gid_tbl_len; ++i) {
            ibv_gid g;
            std::memset(&g, 0, sizeof(g));
            if (ibv_query_gid(h->ctx, kIbPort, i, &g) != 0) continue;
            const int s = roce::gid_score(g.raw, gid_is_rocev2(name, i));
            if (s > best_score) {
                best_score = s;
                best       = i;
            }
        }
    }
    if (best < 0) {
        ib_destroy(*h);
        return Status::Err(ErrorCode::Unsupported, name + ": no RoCEv2 GID found (set STATOR_ROCE_GID_INDEX)");
    }
    ibv_gid g;
    std::memset(&g, 0, sizeof(g));
    if (ibv_query_gid(h->ctx, kIbPort, best, &g) != 0) {
        const Status st = ib_err(*h, "ibv_query_gid", errno);
        ib_destroy(*h);
        return st;
    }
    std::memcpy(h->gid, g.raw, 16);
    h->gid_index = best;
    return Status::Ok();
}

Status ib_post_recv(IbHca& h, uint64_t wr_id) {
    ibv_recv_wr wr;
    std::memset(&wr, 0, sizeof(wr));
    wr.wr_id   = wr_id;
    wr.sg_list = nullptr;  // RDMA_WRITE_WITH_IMM: the WR only carries the immediate
    wr.num_sge = 0;
    ibv_recv_wr* bad = nullptr;
    const int    rc  = ibv_post_recv(h.qp, &wr, &bad);
    if (rc != 0) return ib_err(h, "ibv_post_recv", rc);
    return Status::Ok();
}

// RESET -> INIT on port kIbPort, remote-writable (h names the HCA in errors).
Status ib_qp_to_init(const IbHca& h, ibv_qp* qp) {
    ibv_qp_attr a;
    std::memset(&a, 0, sizeof(a));
    a.qp_state        = IBV_QPS_INIT;
    a.pkey_index      = 0;
    a.port_num        = kIbPort;
    a.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE;
    const int rc = ibv_modify_qp(qp, &a, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS);
    if (rc != 0) return ib_err(h, "ibv_modify_qp(INIT)", rc);
    return Status::Ok();
}

uint32_t ib_random_psn() {
    std::random_device rd;
    return static_cast<uint32_t>(rd()) & 0xFFFFFFu;
}

// PD, MRs, CQ, RC QP (RESET -> INIT) and the pre-posted recv ring (posted before RTR: no RNR window).
Status ib_create(IbHca& h, uint8_t* send_base, uint8_t* recv_base, uint64_t region_bytes) {
    h.pd = ibv_alloc_pd(h.ctx);
    if (h.pd == nullptr) return ib_err(h, "ibv_alloc_pd", errno);
    h.send_mr = ibv_reg_mr(h.pd, send_base, static_cast<size_t>(region_bytes), IBV_ACCESS_LOCAL_WRITE);
    if (h.send_mr == nullptr) return ib_err(h, "ibv_reg_mr(stage_send)", errno);
    h.recv_mr = ibv_reg_mr(h.pd, recv_base, static_cast<size_t>(region_bytes),
                           IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
    if (h.recv_mr == nullptr) return ib_err(h, "ibv_reg_mr(stage_recv)", errno);
    h.cq = ibv_create_cq(h.ctx, kIbCqDepth, nullptr, nullptr, 0);
    if (h.cq == nullptr) return ib_err(h, "ibv_create_cq", errno);

    ibv_qp_init_attr ia;
    std::memset(&ia, 0, sizeof(ia));
    ia.send_cq             = h.cq;
    ia.recv_cq             = h.cq;
    ia.qp_type             = IBV_QPT_RC;
    ia.sq_sig_all          = 0;
    ia.cap.max_send_wr     = kIbSendDepth;
    ia.cap.max_recv_wr     = kIbRecvDepth;
    ia.cap.max_send_sge    = 1;
    ia.cap.max_recv_sge    = 1;
    ia.cap.max_inline_data = kIbInlineRequest;
    h.qp = ibv_create_qp(h.pd, &ia);
    if (h.qp == nullptr) {  // provider rejected the inline request: fall back to no inline
        ia.cap.max_inline_data = 0;
        h.qp = ibv_create_qp(h.pd, &ia);
    }
    if (h.qp == nullptr) return ib_err(h, "ibv_create_qp", errno);
    h.max_inline = ia.cap.max_inline_data;  // actual value written back by the provider

    Status st = ib_qp_to_init(h, h.qp);
    if (!st.ok()) return st;
    for (uint32_t i = 0; i < kIbRecvDepth; ++i) {
        st = ib_post_recv(h, i);
        if (!st.ok()) return st;
    }
    h.psn = ib_random_psn();
    return Status::Ok();
}

// Wave G9b: releases the control QP's resources (any subset may exist; QP before CQ, both before the MRs, all before
// HCA 0's PD is deallocated by ib_destroy). Idempotent.
void ib_ctl_destroy(IbCtl& c) noexcept {
    if (c.qp != nullptr) (void)ibv_destroy_qp(c.qp);
    if (c.cq != nullptr) (void)ibv_destroy_cq(c.cq);
    if (c.send_mr != nullptr) (void)ibv_dereg_mr(c.send_mr);
    if (c.recv_mr != nullptr) (void)ibv_dereg_mr(c.recv_mr);
    std::free(c.send);
    std::free(c.recv);
    c = IbCtl{};
}

// Wave G9b: control slots + MRs on HCA 0's PD, a dedicated CQ and an RC QP in INIT (remote-writable recv slots). On
// failure the partial state is left in `c` for ib_ctl_destroy.
Status ib_ctl_create(const IbHca& h, IbCtl& c) {
    void* p = nullptr;
    if (::posix_memalign(&p, 4096, kIbCtlRegionBytes) != 0 || p == nullptr) {
        return Status::Err(ErrorCode::OutOfMemory, h.name + ": control slot allocation failed");
    }
    std::memset(p, 0, kIbCtlRegionBytes);
    c.send = static_cast<roce::RoceCtlSlot*>(p);
    p      = nullptr;
    if (::posix_memalign(&p, 4096, kIbCtlRegionBytes) != 0 || p == nullptr) {
        return Status::Err(ErrorCode::OutOfMemory, h.name + ": control slot allocation failed");
    }
    std::memset(p, 0, kIbCtlRegionBytes);
    c.recv = static_cast<roce::RoceCtlSlot*>(p);
    // Plain ibv_reg_mr (no IBV_ACCESS_RELAXED_ORDERING): the tail_seq sentinel relies on in-order placement.
    c.send_mr = ibv_reg_mr(h.pd, c.send, kIbCtlRegionBytes, IBV_ACCESS_LOCAL_WRITE);
    if (c.send_mr == nullptr) return ib_err(h, "ibv_reg_mr(ctl_send)", errno);
    c.recv_mr = ibv_reg_mr(h.pd, c.recv, kIbCtlRegionBytes, IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
    if (c.recv_mr == nullptr) return ib_err(h, "ibv_reg_mr(ctl_recv)", errno);
    c.cq = ibv_create_cq(h.ctx, kIbCtlCqDepth, nullptr, nullptr, 0);
    if (c.cq == nullptr) return ib_err(h, "ibv_create_cq(ctl)", errno);

    ibv_qp_init_attr ia;
    std::memset(&ia, 0, sizeof(ia));
    ia.send_cq             = c.cq;
    ia.recv_cq             = c.cq;
    ia.qp_type             = IBV_QPT_RC;
    ia.sq_sig_all          = 0;
    ia.cap.max_send_wr     = kIbCtlSendDepth;
    ia.cap.max_recv_wr     = kIbCtlRecvDepth;
    ia.cap.max_send_sge    = 1;
    ia.cap.max_recv_sge    = 1;
    ia.cap.max_inline_data = 0;
    c.qp = ibv_create_qp(h.pd, &ia);
    if (c.qp == nullptr) return ib_err(h, "ibv_create_qp(ctl)", errno);
    const Status st = ib_qp_to_init(h, c.qp);
    if (!st.ok()) return st;
    c.psn = ib_random_psn();
    return Status::Ok();
}

// INIT -> RTR -> RTS with a RoCEv2 global route (source GID index / name from h, which owns qp's PD).
Status ib_connect_qp(const IbHca& h, ibv_qp* qp, uint32_t sq_psn, const roce::WireExchange& r, int mtu) {
    ibv_qp_attr a;
    std::memset(&a, 0, sizeof(a));
    a.qp_state                  = IBV_QPS_RTR;
    a.path_mtu                  = static_cast<ibv_mtu>(mtu);
    a.dest_qp_num               = r.qpn;
    a.rq_psn                    = r.psn;
    a.max_dest_rd_atomic        = 1;
    a.min_rnr_timer             = 12;
    a.ah_attr.is_global         = 1;
    std::memcpy(a.ah_attr.grh.dgid.raw, r.gid, 16);
    a.ah_attr.grh.sgid_index    = static_cast<uint8_t>(h.gid_index);
    a.ah_attr.grh.hop_limit     = 64;
    a.ah_attr.grh.traffic_class = 0;
    a.ah_attr.grh.flow_label    = 0;
    a.ah_attr.dlid              = r.lid;
    a.ah_attr.sl                = 0;
    a.ah_attr.src_path_bits     = 0;
    a.ah_attr.port_num          = kIbPort;
    int rc = ibv_modify_qp(qp, &a,
                           IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
                               IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER);
    if (rc != 0) return ib_err(h, "ibv_modify_qp(RTR)", rc);

    std::memset(&a, 0, sizeof(a));
    a.qp_state      = IBV_QPS_RTS;
    a.timeout       = 14;
    a.retry_cnt     = 7;
    a.rnr_retry     = 7;
    a.sq_psn        = sq_psn;
    a.max_rd_atomic = 1;
    rc = ibv_modify_qp(qp, &a,
                       IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN |
                           IBV_QP_MAX_QP_RD_ATOMIC);
    if (rc != 0) return ib_err(h, "ibv_modify_qp(RTS)", rc);
    return Status::Ok();
}

} // namespace
#endif // STATOR_HAS_IBVERBS

// =====================================================================================================================
// Host emulation of the st_roce kernel (host-fallback builds only: STATOR_HAS_CUDA == 0)
// =====================================================================================================================
#if !STATOR_HAS_CUDA
namespace {

void store_relaxed_u64(uint64_t* p, uint64_t v) noexcept { __atomic_store_n(p, v, __ATOMIC_RELAXED); }
void store_relaxed_u32(uint32_t* p, uint32_t v) noexcept { __atomic_store_n(p, v, __ATOMIC_RELAXED); }

float host_bf16_to_f32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float          f;
    std::memcpy(&f, &u, 4);
    return f;
}

uint16_t host_f32_to_bf16_rn(float f) noexcept {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FFFu;  // canonical NaN (matches __float2bfloat16_rn)
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

// qw4_f2bf: RNE with NaN quieting (payload kept) — the HcWrite rounding (differs from the sum's canonical NaN).
uint16_t host_f32_to_bf16_q(float f) noexcept {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

// X_s <- rA(X_s + rA(y * inj_s)). The product is rounded through a function call before the add, so the host compiler
// can never contract it into an FMA (single-precision IEEE RN on aarch64 / x86-64 SSE).
uint16_t host_hc_elem(uint16_t x_bits, float y, float inj) noexcept {
    const float t = host_bf16_to_f32(host_f32_to_bf16_q(y * inj));
    return host_f32_to_bf16_q(host_bf16_to_f32(x_bits) + t);
}

// ---- Fused res_norm (kRoceOpResNormBF16): lane-by-lane emulation of the 256-thread st_roce res_norm row ----------
// Sum of squares: thread t accumulates i = t, t + 256, ... with fmaf(x, x, acc); warp xor butterfly 16, 8, 4, 2, 1
// (lane l: v[l] + v[l ^ off]); warp partials (lane 0) summed 0..7 in order. No step multiplies-then-adds outside the
// explicit std::fma, so host FP contraction cannot change the bits.
float host_row_sumsq(const float* xs, uint32_t dim) noexcept {
    constexpr uint32_t kT = roce::kRoceResNormThreads;
    float              s  = 0.0f;
    for (uint32_t w = 0; w < kT / 32u; ++w) {
        float v[32];
        for (uint32_t l = 0; l < 32u; ++l) {
            float acc = 0.0f;
            for (uint32_t i = w * 32u + l; i < dim; i += kT) acc = std::fma(xs[i], xs[i], acc);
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

// inv = 1 / sqrt(ss / dim + eps), every step correctly rounded (IEEE single on aarch64 / x86-64 SSE).
float host_rms_inv(float ss, uint32_t dim, float eps) noexcept {
    return 1.0f / std::sqrt(ss / static_cast<float>(dim) + eps);
}

// x * inv * w (standard) or x * inv * (1 + w) (centered); products only, never contracted.
float host_norm_apply(float x, float inv, uint16_t w_bits, uint32_t centered) noexcept {
    const float y = x * inv;
    const float w = host_bf16_to_f32(w_bits);
    return centered != 0u ? y * (1.0f + w) : y * w;
}

// One chunk == the whole collective (host-validated). y_out may alias local (in place): element i is read before it
// is written.
void host_res_norm(const roce::RoceKernelParams& p, const roce::RoceResNormParams& rn, const uint8_t* local,
                   const uint8_t* peer, uint8_t* y_out) {
    const uint32_t                 dm = rn.d_model;
    std::vector<float>             xs(dm);
    for (uint32_t r = 0; r < rn.rows; ++r) {
        const uint64_t base = static_cast<uint64_t>(r) * dm;
        for (uint32_t i = 0; i < dm; ++i) {
            uint16_t a, b;
            std::memcpy(&a, local + (base + i) * 2, 2);
            std::memcpy(&b, peer + (base + i) * 2, 2);
            const float    v0 = host_bf16_to_f32((p.rank == 0) ? a : b);
            const float    v1 = host_bf16_to_f32((p.rank == 0) ? b : a);
            const uint16_t ys = host_f32_to_bf16_rn(v0 + v1);
            if (rn.y_discard == 0u) std::memcpy(y_out + (base + i) * 2, &ys, 2);
            xs[i] = host_bf16_to_f32(ys);
        }
        const float inv = host_rms_inv(host_row_sumsq(xs.data(), dm), dm, rn.post_eps);
        for (uint32_t i = 0; i < dm; ++i) {
            const float n =
                host_bf16_to_f32(host_f32_to_bf16_q(host_norm_apply(xs[i], inv, rn.post_w[i], rn.post_centered)));
            const uint16_t hb = host_f32_to_bf16_q(host_bf16_to_f32(rn.h[base + i]) + n);
            rn.h[base + i]    = hb;
            xs[i]             = host_bf16_to_f32(hb);
        }
        if (rn.next_w == nullptr || rn.x_out == nullptr) continue;
        const float inv2 = host_rms_inv(host_row_sumsq(xs.data(), dm), dm, rn.next_eps);
        for (uint32_t i = 0; i < dm; ++i) {
            rn.x_out[base + i] = host_f32_to_bf16_q(host_norm_apply(xs[i], inv2, rn.next_w[i], rn.next_centered));
        }
    }
}

Status host_collective(const roce::RoceKernelParams& p, const roce::RoceResNormParams* rn = nullptr) {
    roce::DoorbellCtrl* c = p.ctrl;
    if ((load_relaxed_u32(&c->fault_flag) | load_relaxed_u32(&c->abort_flag) | load_relaxed_u32(&c->shutdown)) != 0) {
        return Status::Err(ErrorCode::IoError, "RoceCollective: communicator faulted");
    }
    const uint64_t elem        = roce::op_elem_bytes(p.op);
    const uint64_t chunk_elems = p.slot_bytes / elem;
    const uint64_t nchunks     = (p.count + chunk_elems - 1) / chunk_elems;
    const uint64_t base        = load_relaxed_u64(&c->dev_seq);
    const auto*    src         = static_cast<const uint8_t*>(p.src);
    auto*          dst         = static_cast<uint8_t*>(p.dst);
    for (uint64_t ci = 0; ci < nchunks; ++ci) {
        const uint64_t seq    = base + ci + 1;
        const uint64_t slot   = seq % roce::kRoceSlots;
        const uint64_t e0     = ci * chunk_elems;
        const uint64_t n      = std::min(chunk_elems, p.count - e0);
        const uint64_t nbytes = n * elem;
        uint8_t*       ssend  = p.stage_send + slot * p.slot_bytes;
        const uint8_t* srecv  = p.stage_recv + slot * p.slot_bytes;
        std::memcpy(ssend, src + e0 * elem, static_cast<size_t>(nbytes));
        std::atomic_thread_fence(std::memory_order_release);
        roce::RoceCmd* cmd = &c->cmd[slot];
        store_relaxed_u64(&cmd->seq, seq);
        store_relaxed_u64(&cmd->nbytes, nbytes);
        store_relaxed_u32(&cmd->op, p.op);
        store_relaxed_u32(&cmd->slot, static_cast<uint32_t>(slot));
        store_relaxed_u32(&cmd->chunk_idx, static_cast<uint32_t>(ci));
        store_relaxed_u32(&cmd->num_chunks, static_cast<uint32_t>(nchunks));
        store_release_u64(&c->req_seq, seq);
        const auto deadline = Clock::now() + std::chrono::nanoseconds(p.timeout_ns);
        uint32_t   spins    = 0;
        while (load_acquire_u64(&c->ack_seq) < seq) {
            uint32_t code = 0;
            if ((load_relaxed_u32(&c->abort_flag) | load_relaxed_u32(&c->shutdown)) != 0) {
                code = roce::kRoceFaultAborted;
            } else if (Clock::now() >= deadline) {
                code = roce::kRoceFaultTimeout;
            }
            if (code != 0) {
                store_relaxed_u32(&c->fault_code, code);
                store_relaxed_u64(&c->fault_seq, seq);
                store_release_u32(&c->fault_flag, 1);
                return Status::Err(ErrorCode::IoError, "RoceCollective: doorbell wait failed at seq " +
                                                           std::to_string(seq));
            }
            if (++spins > 256) std::this_thread::yield();
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        store_relaxed_u64(&c->dev_seq, seq);
        const uint8_t* local = src + e0 * elem;
        if (p.op == roce::kRoceOpGatherBF16) {
            uint8_t* mine   = dst + (static_cast<uint64_t>(p.rank) * p.count + e0) * elem;
            uint8_t* theirs = dst + (static_cast<uint64_t>(1 - p.rank) * p.count + e0) * elem;
            std::memmove(mine, local, static_cast<size_t>(nbytes));
            std::memcpy(theirs, srecv, static_cast<size_t>(nbytes));
            continue;
        }
        if (p.op == roce::kRoceOpResNormBF16) {  // single chunk (e0 == 0, n == count): host-validated
            if (rn == nullptr) return Status::Err(ErrorCode::InvalidArgument, "host_collective: missing res_norm params");
            host_res_norm(p, *rn, local, srecv, dst);
            continue;
        }
        uint8_t* out = dst + e0 * elem;
        for (uint64_t i = 0; i < n; ++i) {
            if (p.op == roce::kRoceOpHcWriteBF16) {
                uint16_t a, b;
                std::memcpy(&a, local + i * 2, 2);
                std::memcpy(&b, srecv + i * 2, 2);
                const float    v0  = host_bf16_to_f32((p.rank == 0) ? a : b);
                const float    v1  = host_bf16_to_f32((p.rank == 0) ? b : a);
                const uint16_t ys  = host_f32_to_bf16_rn(v0 + v1);
                const uint64_t idx = e0 + i;
                if (p.hc.y_discard == 0) std::memcpy(out + i * 2, &ys, 2);
                const uint64_t  dm      = p.hc.d_model;
                const uint64_t  r       = idx / dm;
                const uint64_t  d       = idx - r * dm;
                const float     yv      = host_bf16_to_f32(ys);
                const uint16_t* inj_row = p.hc.inj + r * p.hc.inj_stride;
                uint16_t*       x_row   = p.hc.x + r * p.hc.x_row_stride + d;
                for (uint32_t s = 0; s < p.hc.hc_count; ++s) {
                    uint16_t* xp = x_row + static_cast<uint64_t>(s) * dm;
                    *xp          = host_hc_elem(*xp, yv, host_bf16_to_f32(inj_row[s]));
                }
            } else if (p.op == roce::kRoceOpSumF32) {
                float a, b;
                std::memcpy(&a, local + i * 4, 4);
                std::memcpy(&b, srecv + i * 4, 4);
                const float v0 = (p.rank == 0) ? a : b;  // fixed operand order: rank 0 + rank 1
                const float v1 = (p.rank == 0) ? b : a;
                const float s  = v0 + v1;
                std::memcpy(out + i * 4, &s, 4);
            } else {
                uint16_t a, b;
                std::memcpy(&a, local + i * 2, 2);
                std::memcpy(&b, srecv + i * 2, 2);
                const float    v0 = host_bf16_to_f32((p.rank == 0) ? a : b);
                const float    v1 = host_bf16_to_f32((p.rank == 0) ? b : a);
                const uint16_t s  = host_f32_to_bf16_rn(v0 + v1);
                std::memcpy(out + i * 2, &s, 2);
            }
        }
    }
    return Status::Ok();
}

} // namespace
#endif // !STATOR_HAS_CUDA

// =====================================================================================================================
// RoceCollective::Impl
// =====================================================================================================================
struct RoceCollective::Impl {
    RoceConfig        cfg;
    roce::RoceOptions opt;
    int               rank         = 0;
    uint64_t          slot_bytes   = 0;
    uint64_t          region_bytes = 0;

    // One pinned block: [DoorbellCtrl page | stage_send (kRoceSlots slots) | stage_recv (kRoceSlots slots)].
    void*               block       = nullptr;
    uint64_t            block_bytes = 0;
    bool                block_cuda  = false;  // cudaHostAlloc'd (else posix_memalign)
    bool                gpu_mapped  = false;  // device pointers below are valid
    roce::DoorbellCtrl* ctrl        = nullptr;
    uint8_t*            send_host   = nullptr;
    uint8_t*            recv_host   = nullptr;
    roce::DoorbellCtrl* ctrl_dev    = nullptr;
    uint8_t*            send_dev    = nullptr;
    uint8_t*            recv_dev    = nullptr;
    // Device-memory word for the multi-CTA stage ticket (GPU-only atomics stay in device memory; never on mapped host
    // memory). nullptr -> the v24 pipeline is unavailable and every payload takes the single-CTA kernel.
    uint32_t*           ticket_dev  = nullptr;
    // Wave G7a: device-memory mirror (slot_bytes) of this rank's own FP8 wire rows (RoceKernelParams::local_fp8), so
    // the FP8 combine reads its own row from L2 instead of mapped stage_send. nullptr (opt.fp8_local_dev false, no
    // ticket, or cudaMalloc failure) -> the kernels fall back to stage_send.
    uint8_t*            local_fp8_dev = nullptr;
    // Compute-capability major of the current device, queried ONCE in alloc_staging (0: unknown / no device). Gates the
    // fused MXF4 res_norm (sm_120+ E2M1 cvt) without any per-call device query; cc_minor (same query) gates the FP8
    // res_norm wire (CC >= 8.9 E4M3 cvt).
    int                 cc_major    = 0;
    int                 cc_minor    = 0;

    roce::TcpControl                 tcp;      // control plane (IB path)
    std::shared_ptr<LoopbackSession> session;  // control + data plane (loopback)
#if defined(STATOR_HAS_IBVERBS)
    IbState ib;
#endif
    std::vector<std::string> hca_names;

    std::thread        proxy;
    int                proxy_cpu = -1;  // IB plane only: CPU the proxy pins itself to (-1: none, proxy_cpu_choice)
    // Wave G5c: pipelined R3 ack gate (IB plane, STATOR_NO_ROCE_R3_PIPE unset; read once at create). Loopback: false
    // (its exchange is a synchronous memcpy, there are no send completions to pipeline).
    bool               r3_pipe   = false;
    // Wave G9b: small control exchanges ride the RDMA control QP (ib.ctl). Agreed by both ranks at create (both built
    // and reached RTS); guarded by ctl_mu afterwards. Cleared (and tcp closed) on the first RDMA control error, so every
    // later control call fails like a closed TCP control plane would — a rank never falls back to TCP on its own.
    bool               rdma_ctl  = false;
    // Wave G11: cached CTA cap for the BF16 res_norm stage_multi launch (parsed ONCE in create(), never per-call).
    uint32_t           bf16_stage_max_ctas          = roce::kRoceBf16StageMaxCtas;
    uint32_t           bf16_stage_max_ctas_override = 0u;  // 0 -> let CUDA's ST_ROCE_BF16_STAGE_MAX_CTAS apply
#if defined(STATOR_HAS_IBVERBS)
    roce::RoceSendTracker r3;  // outstanding non-inline send WRs; proxy thread only (the destructor after the join)
#endif
    std::atomic<bool>  stop{false};
    std::atomic<bool>  proxy_failed{false};
    mutable std::mutex err_mu;
    std::string        error;
    std::mutex         ctl_mu;

    Impl() = default;
    Impl(const Impl&) = delete;
    Impl& operator=(const Impl&) = delete;
    ~Impl();

    Status   alloc_staging();
    Status   connect();
    Status   health() const;
    Status   ctl_sendrecv(uint32_t tag, uint64_t aux, const void* s, uint64_t sn, void* r, uint64_t rn);
    uint32_t ctl_timeout_ms() const noexcept { return std::max(opt.op_timeout_ms, opt.connect_timeout_ms); }
    void     proxy_main();
    Status   exchange(uint64_t seq, uint32_t slot, uint64_t nbytes);
    void     fail(const std::string& msg);
#if defined(STATOR_HAS_IBVERBS)
    Status ib_connect();
    Status ib_poll(uint32_t i, uint64_t seq, uint32_t* got);
    Status ib_exchange(uint64_t seq, uint64_t offset, uint64_t nbytes);
    void   ib_drain_sends(std::chrono::milliseconds budget);
    Status ib_ctl_connect(uint32_t tmo);
    Status rdma_ctl_sendrecv(uint32_t tag, uint64_t aux, const void* s, uint64_t sn, void* r, uint64_t rn);
    Status rdma_ctl_error(Status st, bool fatal);
#endif
};

RoceCollective::Impl::~Impl() {
    if (ctrl != nullptr) store_release_u32(&ctrl->shutdown, 1);  // in-flight kernels bail out
    stop.store(true, std::memory_order_release);
    if (proxy.joinable()) proxy.join();
    if (session) {
        loopback_leave(*session, rank);
        session.reset();
    }
#if defined(STATOR_HAS_IBVERBS)
    // Pipelined R3: the last acked seqs may still have local RDMA writes in flight (their CQEs were not required for
    // the ack). Reap them (bounded) while the QPs are alive, before the Bye / ib_destroy.
    if (!ib.hcas.empty() && !proxy_failed.load(std::memory_order_acquire)) ib_drain_sends(std::chrono::milliseconds(200));
    if (tcp.connected()) (void)tcp.sendrecv(kTagBye, 0, nullptr, 0, nullptr, 0, 2000);  // peer proxy stopped too
    ib_ctl_destroy(ib.ctl);  // before HCA 0's PD goes (its QP / CQ / MRs live on it)
    for (IbHca& h : ib.hcas) ib_destroy(h);
    ib.hcas.clear();
#endif
    tcp.close();
#if STATOR_HAS_CUDA
    if (ticket_dev != nullptr) {
        (void)cudaFree(ticket_dev);
        ticket_dev = nullptr;
    }
    if (local_fp8_dev != nullptr) {
        (void)cudaFree(local_fp8_dev);
        local_fp8_dev = nullptr;
    }
#endif
    if (block != nullptr) {
#if STATOR_HAS_CUDA
        if (block_cuda) {
            (void)cudaFreeHost(block);
        } else {
            std::free(block);
        }
#else
        std::free(block);
#endif
        block = nullptr;
    }
}

Status RoceCollective::Impl::alloc_staging() {
    region_bytes = opt.staging_bytes;
    slot_bytes   = region_bytes / roce::kRoceSlots;
    block_bytes  = roce::kRoceCtrlBytes + 2 * region_bytes;
#if STATOR_HAS_CUDA
    {
        void*       p = nullptr;
        cudaError_t e = cudaHostAlloc(&p, static_cast<size_t>(block_bytes), cudaHostAllocMapped | cudaHostAllocPortable);
        if (e == cudaSuccess && p != nullptr) {
            block      = p;
            block_cuda = true;
            void* d    = nullptr;
            e          = cudaHostGetDevicePointer(&d, p, 0);
            if (e == cudaSuccess && d != nullptr) {
                gpu_mapped = true;
                ctrl_dev   = static_cast<roce::DoorbellCtrl*>(d);
                send_dev   = static_cast<uint8_t*>(d) + roce::kRoceCtrlBytes;
                recv_dev   = send_dev + region_bytes;
            } else {
                (void)cudaGetLastError();
            }
        } else {
            (void)cudaGetLastError();  // no device: host-only control plane (barrier / broadcast) still works
        }
    }
#endif
    if (block == nullptr) {
        void* p = nullptr;
        if (::posix_memalign(&p, 4096, static_cast<size_t>(block_bytes)) != 0 || p == nullptr) {
            return Status::Err(ErrorCode::OutOfMemory, "RoceCollective: staging allocation failed");
        }
        block = p;
    }
    std::memset(block, 0, static_cast<size_t>(block_bytes));
    ctrl      = new (block) roce::DoorbellCtrl();
    send_host = static_cast<uint8_t*>(block) + roce::kRoceCtrlBytes;
    recv_host = send_host + region_bytes;
#if !STATOR_HAS_CUDA
    gpu_mapped = true;  // host fallback: "device" pointers are host pointers
    ctrl_dev   = ctrl;
    send_dev   = send_host;
    recv_dev   = recv_host;
#else
    if (gpu_mapped) {
        // Multi-CTA stage ticket: one zeroed device word (128 B line). Zeroed by a synchronous copy from the zero tail
        // of the (pinned, memset) ctrl page, so no kernel can ever observe a stale ticket. Failure only disables the
        // v24 pipeline (single-CTA path for every size), never the communicator.
        static_assert(roce::kRoceCtrlBytes >= sizeof(roce::DoorbellCtrl) + 128, "zero tail in the ctrl page");
        void*       t = nullptr;
        cudaError_t e = cudaMalloc(&t, 128);
        if (e == cudaSuccess && t != nullptr) {
            e = cudaMemcpy(t, static_cast<const uint8_t*>(block) + roce::kRoceCtrlBytes - 128, 128,
                           cudaMemcpyHostToDevice);
            if (e == cudaSuccess) {
                ticket_dev = static_cast<uint32_t*>(t);
            } else {
                (void)cudaFree(t);
            }
        }
        if (ticket_dev == nullptr) (void)cudaGetLastError();
        // Wave G7a FP8 local-row mirror: only the multi-CTA FP8 path (which needs the ticket) reads it. One slot of
        // device memory (the FP8 res_norm is one chunk of <= slot_bytes, host-validated). Failure only disables it.
        if (ticket_dev != nullptr && opt.fp8_local_dev) {
            void* m = nullptr;
            if (cudaMalloc(&m, static_cast<size_t>(slot_bytes)) == cudaSuccess && m != nullptr) {
                local_fp8_dev = static_cast<uint8_t*>(m);
            } else {
                (void)cudaGetLastError();
            }
        }
        int dev = 0, major = 0, minor = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess) {
            cc_major = major;
            cc_minor = minor;
        } else {
            (void)cudaGetLastError();  // unknown CC: the fused MXF4 / FP8 res_norm report Unsupported
        }
    }
#endif
    return Status::Ok();
}

Status RoceCollective::Impl::connect() {
    if (cfg.loopback) {
        return loopback_join(cfg.master_addr, cfg.master_port, rank, slot_bytes, recv_host, opt.connect_timeout_ms,
                             &session);
    }
#if defined(STATOR_HAS_IBVERBS)
    return ib_connect();
#else
    return Status::Err(ErrorCode::Unsupported, "RoceCollective: built without libibverbs");
#endif
}

Status RoceCollective::Impl::health() const {
    if (proxy_failed.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lk(err_mu);
        return Status::Err(ErrorCode::IoError, "RoceCollective: proxy failed: " + error);
    }
    if (load_acquire_u32(&ctrl->fault_flag) != 0) {
        return Status::Err(ErrorCode::IoError,
                           "RoceCollective: GPU doorbell fault (code " +
                               std::to_string(load_relaxed_u32(&ctrl->fault_code)) + " at seq " +
                               std::to_string(load_relaxed_u64(&ctrl->fault_seq)) + ")");
    }
    if (load_acquire_u32(&ctrl->abort_flag) != 0) {
        return Status::Err(ErrorCode::IoError, "RoceCollective: communicator aborted");
    }
    return Status::Ok();
}

Status RoceCollective::Impl::ctl_sendrecv(uint32_t tag, uint64_t aux, const void* s, uint64_t sn, void* r,
                                          uint64_t rn) {
    if (session) return loopback_sendrecv(*session, rank, tag, aux, s, sn, r, rn, ctl_timeout_ms());
#if defined(STATOR_HAS_IBVERBS)
    if (rdma_ctl && roce::rdma_ctl_eligible(sn, rn)) return rdma_ctl_sendrecv(tag, aux, s, sn, r, rn);
#endif
    return tcp.sendrecv(tag, aux, s, sn, r, rn, ctl_timeout_ms());
}

void RoceCollective::Impl::fail(const std::string& msg) {
    {
        std::lock_guard<std::mutex> lk(err_mu);
        if (error.empty()) error = msg;
    }
    proxy_failed.store(true, std::memory_order_release);
    store_release_u32(&ctrl->abort_flag, 1);  // spinning kernels exit with a fault instead of hanging
}

Status RoceCollective::Impl::exchange(uint64_t seq, uint32_t slot, uint64_t nbytes) {
    const uint64_t off = static_cast<uint64_t>(slot) * slot_bytes;
    if (session) {
        return loopback_exchange(*session, rank, seq, off, send_host + off, nbytes, stop, opt.op_timeout_ms);
    }
#if defined(STATOR_HAS_IBVERBS)
    return ib_exchange(seq, off, nbytes);
#else
    return Status::Err(ErrorCode::Unsupported, "RoceCollective: no data-plane transport");
#endif
}

// CPU proxy: req_seq (GPU) -> transport exchange -> ack_seq (GPU), strictly in seq order (R5). The GPU pipeline may
// ring up to kRoceMaxInFlight seqs past ack_seq (R1); each seq's descriptor lives in its own slot cmd[seq % 4] (R4),
// so ringing seq + 1 while seq is still on the wire never clobbers seq's command.
//
// Idle policy (Wave G4b). First kHotSpins back-to-back polls — on aarch64 an L1-hit acquire load + the `yield` hint is
// only a few ns, so that is ~0.1-0.3 ms, LESS than the ~0.5 ms of GEMMs between two collectives of a decode / verify
// step. The IB data plane (one proxy per node) therefore keeps spinning hot by TIME for kIbHotWindow after the last
// doorbell before the sched_yield phase (a yield may hand the core to another runnable thread for a whole timeslice)
// and the 50 us sleeps: the core is burned either way, only the wake-up path changes. Loopback (two proxies in one
// process, possibly on a CI host with few cores) keeps the short count-based window and its 2 ms yield phase.
void RoceCollective::Impl::proxy_main() {
    constexpr uint32_t kHotSpins     = 65536;
    constexpr auto     kIbHotWindow  = std::chrono::milliseconds(50);
    constexpr auto     kIbYieldUntil = std::chrono::milliseconds(200);
    constexpr auto     kLbYieldUntil = std::chrono::milliseconds(2);
    const bool         ib_plane      = !session;
    const auto         hot_window    = ib_plane ? kIbHotWindow : std::chrono::milliseconds(0);
    const auto         yield_until   = ib_plane ? kIbYieldUntil : kLbYieldUntil;
#if defined(__linux__)
    if (ib_plane && proxy_cpu >= 0) {  // best effort: a failure (cgroup / offline CPU) leaves the scheduler in charge
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(proxy_cpu, &set);
        (void)pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
    }
#endif
    uint64_t done       = load_acquire_u64(&ctrl->ack_seq);
    uint32_t spins      = 0;
    auto     idle_start = Clock::now();
#if defined(STATOR_HAS_IBVERBS)
    r3.reset(done);
    // Pipelined R3 (Wave G5c): no idle CQ polling is needed. Sends still outstanding after an ack are reaped by the
    // next exchange (which polls every HCA owing a CQE before its ack can pass the R3 gate) or the teardown drain.
#endif
    while (!stop.load(std::memory_order_acquire)) {
        const uint64_t req = load_acquire_u64(&ctrl->req_seq);
        if (req == done) {
            if (spins < kHotSpins) {
                ++spins;
                cpu_relax();
                continue;
            }
            if (spins == kHotSpins) {
                ++spins;
                idle_start = Clock::now();
            }
            const auto idle = Clock::now() - idle_start;
            if (idle < hot_window) {
                cpu_relax();
            } else if (idle < yield_until) {
                std::this_thread::yield();
            } else {
                std::this_thread::sleep_for(std::chrono::microseconds(50));
            }
            continue;
        }
        spins = 0;
        if (req < done || req - done > roce::kRoceMaxInFlight) {
            fail("doorbell protocol violation: req_seq " + std::to_string(req) + " after " + std::to_string(done));
            return;
        }
        const uint64_t seq = done + 1;
        std::atomic_thread_fence(std::memory_order_acq_rel);  // doorbell -> cmd fields / staging payload
        const roce::RoceCmd& cmd    = ctrl->cmd[seq % roce::kRoceSlots];
        const uint64_t       cseq   = load_relaxed_u64(&cmd.seq);
        const uint64_t       nbytes = load_relaxed_u64(&cmd.nbytes);
        const uint32_t       slot   = load_relaxed_u32(&cmd.slot);
        const uint32_t       op     = load_relaxed_u32(&cmd.op);
        if (cseq != seq || nbytes == 0 || nbytes > slot_bytes || slot != static_cast<uint32_t>(seq % roce::kRoceSlots) ||
            op < roce::kRoceOpSumBF16 || op > roce::kRoceOpMax) {  // payload bytes are opaque here (ops 4..6 too)
            fail("invalid doorbell command at seq " + std::to_string(seq) + " (cmd seq " + std::to_string(cseq) +
                 ", nbytes " + std::to_string(nbytes) + ", slot " + std::to_string(slot) + ", op " +
                 std::to_string(op) + ")");
            return;
        }
        const Status st = exchange(seq, slot, nbytes);
        if (!st.ok()) {
            if (!stop.load(std::memory_order_acquire)) fail("seq " + std::to_string(seq) + ": " + st.message);
            return;
        }
        std::atomic_thread_fence(std::memory_order_acq_rel);  // peer payload visible before the ack
        store_release_u64(&ctrl->ack_seq, seq);
        done = seq;
    }
}

#if defined(STATOR_HAS_IBVERBS)
Status RoceCollective::Impl::ib_connect() {
    const uint32_t tmo = opt.connect_timeout_ms;
    Status st = tcp.rendezvous(rank, cfg.master_addr, cfg.master_port, tmo, cfg.bind_ip, cfg.peer_ip, cfg.auth_token);
    if (!st.ok()) return st;
    uint64_t peer_slot = 0;
    st = tcp.sendrecv(kTagConfig, 0, &slot_bytes, sizeof(slot_bytes), &peer_slot, sizeof(peer_slot), tmo);
    if (!st.ok()) return st;
    if (peer_slot != slot_bytes) {
        return Status::Err(ErrorCode::InvalidArgument, "RoceCollective: ranks disagree on staging slot size (" +
                                                           std::to_string(slot_bytes) + " vs " +
                                                           std::to_string(peer_slot) + ")");
    }

    // Open the configured HCAs, probing the port-1 fallback ("...f0" -> "...f1") when one is absent / down.
    std::vector<std::string> names;
    st = roce::parse_hca_list(cfg.hca_list, &names);
    if (!st.ok()) return st;
    std::string open_errors;
    for (const std::string& n : names) {
        IbHca  h;
        Status o = ib_open(n, opt.gid_index, &h);
        if (!o.ok()) {
            const std::string fb = roce::fallback_hca_name(n);
            if (!fb.empty()) {
                IbHca  h2;
                Status o2 = ib_open(fb, opt.gid_index, &h2);
                if (o2.ok()) {
                    ib.hcas.push_back(std::move(h2));
                    continue;
                }
                open_errors += o2.message + "; ";
            }
            open_errors += o.message + "; ";
            continue;
        }
        ib.hcas.push_back(std::move(h));
    }
    if (!opt.stripe) {
        while (ib.hcas.size() > 1) {
            ib_destroy(ib.hcas.back());
            ib.hcas.pop_back();
        }
    }
    const uint32_t mine   = static_cast<uint32_t>(ib.hcas.size());
    uint32_t       theirs = 0;
    st = tcp.sendrecv(kTagHcaCount, 0, &mine, sizeof(mine), &theirs, sizeof(theirs), tmo);
    if (!st.ok()) return st;
    if (theirs > roce::kRoceMaxHcas) {
        return Status::Err(ErrorCode::FormatError,
                           "RoceCollective: peer announced invalid HCA count " + std::to_string(theirs));
    }
    const uint32_t n = std::min(mine, theirs);
    if (n == 0) {
        return Status::Err(ErrorCode::Unsupported, "RoceCollective: no usable RoCE HCA (local " +
                                                       std::to_string(mine) + ", peer " + std::to_string(theirs) +
                                                       "): " + open_errors);
    }
    while (ib.hcas.size() > n) {
        ib_destroy(ib.hcas.back());
        ib.hcas.pop_back();
    }

    roce::WireExchange local[roce::kRoceMaxHcas]  = {};
    roce::WireExchange remote[roce::kRoceMaxHcas] = {};
    for (uint32_t i = 0; i < n; ++i) {
        IbHca& h = ib.hcas[i];
        st = ib_create(h, send_host, recv_host, region_bytes);
        if (!st.ok()) return st;
        local[i].magic     = roce::kRoceWireMagic;
        local[i].version   = roce::kRoceWireVersion;
        local[i].rank      = static_cast<uint16_t>(rank);
        local[i].tp_size   = 2u;
        local[i].lid       = h.lid;
        local[i].qpn       = h.qp->qp_num;
        local[i].psn       = h.psn;
        local[i].rkey      = h.recv_mr->rkey;
        local[i].mtu       = static_cast<uint32_t>(h.active_mtu);
        local[i].flags     = 0u;
        local[i].recv_addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(recv_host));
        std::memcpy(local[i].gid, h.gid, 16);
    }
    st = tcp.sendrecv(kTagIbInfo, n, local, sizeof(local), remote, sizeof(remote), tmo);
    if (!st.ok()) return st;
    for (uint32_t i = 0; i < n; ++i) {
        st = roce::validate_wire_exchange(remote[i], 1 - rank, 2, /*require_gid=*/true);
        if (!st.ok()) {
            tcp.close();
            return st;
        }
    }
    for (uint32_t i = 0; i < n; ++i) {
        const int mtu = std::min({ib.hcas[i].active_mtu, static_cast<int>(remote[i].mtu), static_cast<int>(IBV_MTU_4096)});
        st = ib_connect_qp(ib.hcas[i], ib.hcas[i].qp, ib.hcas[i].psn, remote[i], mtu);
        if (!st.ok()) return st;
        ib.remote[i] = remote[i];
        hca_names.push_back(ib.hcas[i].name);
    }
    st = ib_ctl_connect(tmo);
    if (!st.ok()) return st;
    return tcp.barrier(tmo);  // both sides at RTS (recv rings posted, control QP up) before the first RDMA write
}

// Wave G9b: the control QP on HCA 0 (after the data QPs reached RTS, before the final barrier of ib_connect). Two TCP
// rounds that BOTH ranks always run, whatever happens locally, so the stream never desyncs:
//   aux 0: CtlQpWire (enabled = 0 when STATOR_NO_ROCE_RDMA_CTL=1 or the local QP / MRs could not be built);
//   aux 1: uint32 "my control QP reached RTS" (attempted only when both sides are enabled).
// rdma_ctl = both RTS. A local failure is never an error (TCP control plane), only a TCP or wire-validation failure is.
// Called with ib.hcas non-empty (ib_connect returned earlier otherwise).
Status RoceCollective::Impl::ib_ctl_connect(uint32_t tmo) {
    const IbHca& h0 = ib.hcas[0];
    CtlQpWire    mine{};
    CtlQpWire theirs{};
    if (roce::roce_rdma_ctl_enabled()) {
        const Status cs = ib_ctl_create(h0, ib.ctl);
        if (cs.ok()) {
            mine.enabled   = 1;
            mine.qpn       = ib.ctl.qp->qp_num;
            mine.psn       = ib.ctl.psn;
            mine.rkey      = ib.ctl.recv_mr->rkey;
            mine.recv_addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ib.ctl.recv));
        } else {
            std::fprintf(stderr, "[stator] RoceCollective rank %d: RDMA control QP unavailable (%s); TCP control\n",
                         rank, cs.message.c_str());
            ib_ctl_destroy(ib.ctl);
        }
    }
    Status st = tcp.sendrecv(kTagCtlQp, 0, &mine, sizeof(mine), &theirs, sizeof(theirs), tmo);
    if (!st.ok()) return st;
    if (theirs.enabled > 1u) {
        tcp.close();
        ib_ctl_destroy(ib.ctl);
        return Status::Err(ErrorCode::FormatError, "RoceCollective: malformed CtlQpWire enabled flag");
    }
    uint32_t ok = 0;
    if (theirs.enabled != 0) {
        roce::WireExchange rw = ib.remote[0];  // HCA 0's LID / GID / MTU; the control QP's own qpn / psn / rkey / addr
        rw.qpn                = theirs.qpn;
        rw.psn                = theirs.psn;
        rw.rkey               = theirs.rkey;
        rw.recv_addr          = theirs.recv_addr;
        const Status vs       = roce::validate_wire_exchange(rw, 1 - rank, 2, /*require_gid=*/true);
        if (!vs.ok()) {
            tcp.close();
            ib_ctl_destroy(ib.ctl);
            return vs;
        }
        if (mine.enabled != 0) {
            const int    mtu = std::min({h0.active_mtu, static_cast<int>(rw.mtu), static_cast<int>(IBV_MTU_4096)});
            const Status cs  = ib_connect_qp(h0, ib.ctl.qp, ib.ctl.psn, rw, mtu);
            if (cs.ok()) {
                ok                 = 1;
                ib.ctl.remote_addr = theirs.recv_addr;
                ib.ctl.remote_rkey = theirs.rkey;
            } else {
                std::fprintf(stderr,
                             "[stator] RoceCollective rank %d: RDMA control QP connect failed (%s); TCP control\n",
                             rank, cs.message.c_str());
            }
        }
    }
    uint32_t peer_ok = 0;
    st = tcp.sendrecv(kTagCtlQp, 1, &ok, sizeof(ok), &peer_ok, sizeof(peer_ok), tmo);
    if (!st.ok()) return st;
    rdma_ctl = ok != 0 && peer_ok != 0;
    if (!rdma_ctl) ib_ctl_destroy(ib.ctl);  // nothing was ever posted on it
    return Status::Ok();
}

// Sticky failure of the RDMA control plane (caller holds ctl_mu): the TCP control connection is closed too, so every
// later control call (any size) fails at once and the peer — spinning on RDMA, or blocked in TCP — sees the hang-up
// instead of a timeout. fatal (completion error / timeout / peer left): the data plane is aborted as well.
Status RoceCollective::Impl::rdma_ctl_error(Status st, bool fatal) {
    rdma_ctl = false;
    tcp.close();
    if (fatal && !stop.load(std::memory_order_acquire)) fail("RDMA control: " + st.message);
    return st;
}

// Wave G9b small control exchange over the control QP (caller holds ctl_mu; rdma_ctl and both payloads <=
// kRoceCtlSmallMax — the same routing decision on both ranks). Slot-reuse proof: see RoceCtlSlot (header). Wait
// policy: kIbCtlHotSpin of back-to-back polls, then 50 us sleeps (an idle TP worker waiting for the next command burns
// ~1% of a core), checking stop / deadline / TCP peer liveness (while the peer's frame is missing) on every sleep.
// The local send CQE is always reaped before returning (so the send slot and the SQ are free for the next call).
Status RoceCollective::Impl::rdma_ctl_sendrecv(uint32_t tag, uint64_t aux, const void* s, uint64_t sn, void* r,
                                               uint64_t rn) {
    IbCtl&         c    = ib.ctl;
    const uint64_t seq  = ++c.seq;
    const uint32_t slot = static_cast<uint32_t>(seq & (roce::kRoceCtlSlots - 1u));

    roce::RoceCtlSlot& out = c.send[slot];
    out.head_seq = seq;
    out.magic    = kFrameMagic;
    out.tag      = tag;
    out.aux      = aux;
    out.bytes    = sn;
    if (sn > 0) std::memcpy(out.payload, s, static_cast<size_t>(sn));
    out.tail_seq = seq;

    ibv_sge sge;
    std::memset(&sge, 0, sizeof(sge));
    sge.addr   = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&out));
    sge.length = static_cast<uint32_t>(roce::kRoceCtlWriteBytes);
    sge.lkey   = c.send_mr->lkey;
    ibv_send_wr wr;
    std::memset(&wr, 0, sizeof(wr));
    wr.wr_id               = seq;
    wr.sg_list             = &sge;
    wr.num_sge             = 1;
    wr.opcode              = IBV_WR_RDMA_WRITE;
    wr.send_flags          = IBV_SEND_SIGNALED;
    wr.wr.rdma.remote_addr = c.remote_addr + static_cast<uint64_t>(slot) * sizeof(roce::RoceCtlSlot);
    wr.wr.rdma.rkey        = c.remote_rkey;
    ibv_send_wr* bad = nullptr;
    const int    prc = ibv_post_send(c.qp, &wr, &bad);  // includes the store -> DMA barrier for `out`
    if (prc != 0) return rdma_ctl_error(ib_err(ib.hcas[0], "ibv_post_send(ctl)", prc), true);

    const roce::RoceCtlSlot& in       = c.recv[slot];
    const auto               start    = Clock::now();
    const auto               hot_end  = start + kIbCtlHotSpin;
    const auto               deadline = start + std::chrono::milliseconds(ctl_timeout_ms());
    bool                     sent     = false;
    bool                     arrived  = false;
    bool                     hot      = true;
    uint32_t                 polls    = 0;
    for (;;) {
        if (!sent) {
            ibv_wc    wc;
            const int k = ibv_poll_cq(c.cq, 1, &wc);
            if (k < 0) {
                return rdma_ctl_error(Status::Err(ErrorCode::IoError, ib.hcas[0].name + ": ibv_poll_cq(ctl) failed"),
                                      true);
            }
            if (k == 1) {
                if (wc.status != IBV_WC_SUCCESS) {
                    return rdma_ctl_error(
                        Status::Err(ErrorCode::IoError, ib.hcas[0].name + ": control write completion error " +
                                                            ibv_wc_status_str(wc.status) + " (vendor_err " +
                                                            std::to_string(wc.vendor_err) + ") at ctl seq " +
                                                            std::to_string(seq)),
                        true);
                }
                if (wc.opcode != IBV_WC_RDMA_WRITE || wc.wr_id != seq) {
                    return rdma_ctl_error(Status::Err(ErrorCode::IoError, ib.hcas[0].name +
                                                                              ": unexpected control completion (wr_id " +
                                                                              std::to_string(wc.wr_id) + ", ctl seq " +
                                                                              std::to_string(seq) + ")"),
                                          true);
                }
                sent = true;
            }
        }
        if (!arrived) arrived = __atomic_load_n(&in.tail_seq, __ATOMIC_ACQUIRE) == seq;
        if (sent && arrived) break;
        if (hot) {
            cpu_relax();
            if ((++polls & 255u) != 0u) continue;
            const auto now = Clock::now();
            if (now < hot_end && now < deadline) continue;
            hot = false;
        }
        if (stop.load(std::memory_order_acquire)) {
            return rdma_ctl_error(Status::Err(ErrorCode::Cancelled, "RDMA control exchange: shutting down"), false);
        }
        if (Clock::now() >= deadline) {
            return rdma_ctl_error(Status::Err(ErrorCode::IoError, "RDMA control exchange timed out at ctl seq " +
                                                                      std::to_string(seq) + (sent ? "" : " (send)") +
                                                                      (arrived ? "" : " (peer frame)")),
                                  true);
        }
        // Peer liveness, only while its frame k is still missing: once frame k landed, the peer may legitimately have
        // returned and moved on to a > 4 KiB (TCP) control frame or its teardown Bye. The peer sends no TCP byte after
        // call k - 1 before its write k landed here, so TCP activity with tail_seq still old (re-read over a short
        // grace window: the RC ACK may precede host visibility of the placement) means the peer really left.
        if (!arrived && tcp.peer_signaled()) {
            const auto grace_end = Clock::now() + kIbCtlPeerGrace;
            while (!arrived && Clock::now() < grace_end) {
                arrived = __atomic_load_n(&in.tail_seq, __ATOMIC_ACQUIRE) == seq;
                cpu_relax();
            }
            if (!arrived) {
                return rdma_ctl_error(Status::Err(ErrorCode::IoError, "RDMA control exchange: peer left (TCP control "
                                                                      "connection closed / active) at ctl seq " +
                                                                          std::to_string(seq)),
                                      true);
            }
            continue;  // frame k is here: keep reaping the local send CQE (deadline-bounded)
        }
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }

    // tail_seq == seq: the whole 4136 B write landed (in-order placement of one RC write). head_seq is the first
    // word of the same write — a mismatch means the platform reorders placement (relaxed ordering): fail loudly.
    const uint64_t head = __atomic_load_n(&in.head_seq, __ATOMIC_ACQUIRE);
    if (head != seq) {
        return rdma_ctl_error(Status::Err(ErrorCode::IoError, "RDMA control slot torn at ctl seq " +
                                                                  std::to_string(seq) + " (head_seq " +
                                                                  std::to_string(head) + "); set "
                                                                  "STATOR_NO_ROCE_RDMA_CTL=1"),
                              true);
    }
    const FrameHeader theirs{in.magic, in.tag, in.aux, in.bytes};
    const Status      st = roce::check_peer_header(theirs, tag, aux, rn);
    if (!st.ok()) return rdma_ctl_error(st, false);  // peer out of step: like TCP (closes, no data-plane abort)
    if (rn > 0) std::memcpy(r, in.payload, static_cast<size_t>(rn));
    return Status::Ok();
}

// Polls HCA i once and accounts its completions against `seq` (got[i]: peer recv CQEs of seq). Recv CQEs of seq + 1
// are banked in early_recv (R5). got == nullptr (teardown drain, seq = the last acked seq): only seq + 1 is legal.
// Signaled non-inline send CQEs (ack bit) retire their (seq, HCA) in the R3 tracker (any outstanding seq: pipelined R3
// acks before them); a signaled inline WR only retires SQ entries; any other seq / opcode is a protocol error.
Status RoceCollective::Impl::ib_poll(uint32_t i, uint64_t seq, uint32_t* got) {
    IbHca&    h = ib.hcas[i];
    ibv_wc    wc[kIbPollBatch];
    const int k = ibv_poll_cq(h.cq, kIbPollBatch, wc);
    if (k < 0) return Status::Err(ErrorCode::IoError, h.name + ": ibv_poll_cq failed");
    for (int j = 0; j < k; ++j) {
        const ibv_wc& w = wc[j];
        if (w.status != IBV_WC_SUCCESS) {
            return Status::Err(ErrorCode::IoError, h.name + ": completion error " + ibv_wc_status_str(w.status) +
                                                       " (vendor_err " + std::to_string(w.vendor_err) + ")");
        }
        if (w.opcode == IBV_WC_RDMA_WRITE) {
            h.sq_done = static_cast<uint32_t>(w.wr_id) & kIbWrIdxMask;  // retires this WR and every earlier one
            if ((w.wr_id & kIbWrAckBit) != 0) {
                const uint32_t wseq = static_cast<uint32_t>(w.wr_id >> 32);
                if (!r3.complete(wseq, i)) {
                    return Status::Err(ErrorCode::IoError, h.name + ": unexpected non-inline send completion (seq " +
                                                               std::to_string(wseq) + ", outstanding (" +
                                                               std::to_string(r3.send_done()) + ", " +
                                                               std::to_string(r3.posted()) + "])");
                }
            }
        } else if (w.opcode == IBV_WC_RECV_RDMA_WITH_IMM) {
            const uint32_t imm = ntohl(w.imm_data);
            if (got != nullptr && imm == static_cast<uint32_t>(seq)) {
                ++got[i];
            } else if (imm == static_cast<uint32_t>(seq + 1)) {
                ++h.early_recv;
            } else {
                return Status::Err(ErrorCode::IoError, h.name + ": out-of-order imm " + std::to_string(imm) +
                                                           " at seq " + std::to_string(seq));
            }
            Status r = ib_post_recv(h, w.wr_id);  // replenish the recv ring immediately
            if (!r.ok()) return r;
        } else {
            return Status::Err(ErrorCode::IoError, h.name + ": unexpected completion opcode");
        }
    }
    return Status::Ok();
}

// One seq, strictly sequential (R5): post this rank's parts, then wait until the peer's parts of the same seq arrived
// on every planned HCA and the R3 send condition holds (RoceSendTracker: every NON-inline send WR of seq itself, or of
// seq - kRoceR3PipeLag when r3_pipe). Inline WRs never delay the ack: their payload was copied into the WQE by
// ibv_post_send. The plan's HCAs (i < plan.parts) are polled, plus every HCA that still owes a send CQE of an earlier
// seq (a previous seq may have been striped wider than this one).
Status RoceCollective::Impl::ib_exchange(uint64_t seq, uint64_t offset, uint64_t nbytes) {
    const uint32_t         n    = static_cast<uint32_t>(ib.hcas.size());
    const roce::StripePlan plan = roce::plan_stripes(nbytes, n, opt.stripe);
    const uint32_t         lag  = r3_pipe ? roce::kRoceR3PipeLag : 0u;
    uint32_t need[roce::kRoceMaxHcas] = {};
    uint32_t got[roce::kRoceMaxHcas]  = {};
    for (uint32_t i = 0; i < n; ++i) {
        got[i]                = ib.hcas[i].early_recv;
        ib.hcas[i].early_recv = 0;
    }
    // Ring entry seq % 4 is free: after ack(seq - 1), send_done >= seq - 1 - lag, so <= lag + 1 seqs are outstanding.
    if (!r3.begin(seq)) {
        return Status::Err(ErrorCode::IoError, "R3 send tracker: cannot open seq " + std::to_string(seq) +
                                                   " (send_done " + std::to_string(r3.send_done()) + ", posted " +
                                                   std::to_string(r3.posted()) + ")");
    }
    const auto deadline   = Clock::now() + std::chrono::milliseconds(opt.op_timeout_ms);
    uint64_t   part_off   = offset;
    for (uint32_t p = 0; p < plan.parts; ++p) {
        IbHca& h = ib.hcas[p];
        // SQ never wraps: retire WRs through polled signaled completions before getting close to kIbSendDepth.
        uint32_t drain_polls = 0;
        while (ib_sq_outstanding(h) >= kIbSqDrainMark) {
            Status r = ib_poll(p, seq, got);
            if (!r.ok()) return r;
            if ((++drain_polls & 1023u) == 0 && Clock::now() >= deadline) {
                return Status::Err(ErrorCode::IoError, h.name + ": send queue drain timed out at seq " +
                                                           std::to_string(seq));
            }
        }
        const bool     inl      = roce::use_inline(plan.len[p], h.max_inline);
        const bool     signaled = !inl || h.unsignaled + 1u >= kIbSignalEvery ||
                              ib_sq_outstanding(h) + 1u >= kIbSqSignalMark;
        const uint32_t idx      = (h.sq_posted + 1u) & kIbWrIdxMask;
        ibv_sge sge;
        std::memset(&sge, 0, sizeof(sge));
        sge.addr   = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(send_host + part_off));
        sge.length = static_cast<uint32_t>(plan.len[p]);
        sge.lkey   = h.send_mr->lkey;
        ibv_send_wr wr;
        std::memset(&wr, 0, sizeof(wr));
        wr.wr_id   = (static_cast<uint64_t>(static_cast<uint32_t>(seq)) << 32) | (inl ? 0ULL : kIbWrAckBit) |
                   static_cast<uint64_t>(idx);
        wr.sg_list = &sge;
        wr.num_sge = 1;
        wr.opcode  = IBV_WR_RDMA_WRITE_WITH_IMM;
        unsigned int flags = 0u;
        if (signaled) flags |= IBV_SEND_SIGNALED;
        if (inl) flags |= IBV_SEND_INLINE;
        wr.send_flags          = flags;
        wr.imm_data            = htonl(static_cast<uint32_t>(seq));
        wr.wr.rdma.remote_addr = ib.remote[p].recv_addr + part_off;
        wr.wr.rdma.rkey        = ib.remote[p].rkey;
        ibv_send_wr* bad = nullptr;
        const int    rc  = ibv_post_send(h.qp, &wr, &bad);
        if (rc != 0) return ib_err(h, "ibv_post_send", rc);
        h.sq_posted  = idx;
        h.unsignaled = signaled ? 0u : h.unsignaled + 1u;
        if (!inl && !r3.add(p)) {
            return Status::Err(ErrorCode::IoError, h.name + ": R3 send tracker rejected a WR of seq " +
                                                       std::to_string(seq));
        }
        need[p] = 1;  // the peer's plan for this seq is identical (same nbytes, same HCA count)
        part_off += plan.len[p];
    }
    r3.seal();
    uint32_t polls = 0;
    for (;;) {
        bool complete = r3.ack_ready(seq, lag);
        for (uint32_t i = 0; i < n; ++i) {
            if (got[i] > need[i]) {
                return Status::Err(ErrorCode::IoError, ib.hcas[i].name + ": unexpected extra write for seq " +
                                                           std::to_string(seq));
            }
            complete = complete && got[i] == need[i];
        }
        if (complete) return Status::Ok();
        const uint32_t busy = r3.busy_hcas();
        for (uint32_t i = 0; i < n; ++i) {
            if (i >= plan.parts && ((busy >> i) & 1u) == 0u) continue;
            Status r = ib_poll(i, seq, got);
            if (!r.ok()) return r;
        }
        if ((++polls & 1023u) == 0) {
            if (stop.load(std::memory_order_acquire)) return Status::Err(ErrorCode::Cancelled, "proxy stopping");
            if (Clock::now() >= deadline) {
                return Status::Err(ErrorCode::IoError, "RDMA exchange timed out at seq " + std::to_string(seq));
            }
        }
    }
}

// Teardown (proxy joined, single-threaded): polls every HCA that still owes a send CQE until none does, the budget runs
// out or a poll fails. Recv CQEs of ack_seq + 1 (a peer one seq ahead) are banked as usual; nothing else is legal.
void RoceCollective::Impl::ib_drain_sends(std::chrono::milliseconds budget) {
    const auto     deadline = Clock::now() + budget;
    const uint64_t acked    = load_relaxed_u64(&ctrl->ack_seq);
    uint32_t       polls    = 0;
    for (uint32_t busy = r3.busy_hcas(); busy != 0u; busy = r3.busy_hcas()) {
        for (uint32_t i = 0; i < static_cast<uint32_t>(ib.hcas.size()); ++i) {
            if (((busy >> i) & 1u) != 0u && !ib_poll(i, acked, nullptr).ok()) return;
        }
        if ((++polls & 255u) == 0u && Clock::now() >= deadline) return;
    }
}
#endif // STATOR_HAS_IBVERBS

// =====================================================================================================================
// RoceCollective
// =====================================================================================================================
RoceCollective::RoceCollective(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
RoceCollective::~RoceCollective() = default;

Status RoceCollective::create(const RoceConfig& cfg_in, const roce::RoceOptions& opt,
                              std::unique_ptr<RoceCollective>* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "RoceCollective::create: null out");
    if (!roce::roce_v23_enabled()) {
        return Status::Err(ErrorCode::Unsupported, "RoceCollective disabled by STATOR_NO_V23_ROCE=1");
    }
    const RoceConfig cfg = roce::resolve_roce_config(cfg_in);
    Status st = roce::validate_config(cfg, opt);
    if (!st.ok()) return st;
#if !defined(STATOR_HAS_IBVERBS)
    if (!cfg.loopback) {
        return Status::Err(ErrorCode::Unsupported,
                           "RoceCollective: RoCE data path requires libibverbs (built without STATOR_HAS_IBVERBS); "
                           "only loopback mode is available");
    }
#endif
    auto impl  = std::make_unique<Impl>();
    impl->cfg  = cfg;
    impl->opt  = opt;
    impl->rank = cfg.rank;
    st = impl->alloc_staging();
    if (!st.ok()) return st;
#if STATOR_HAS_CUDA
    if (impl->gpu_mapped) {  // load every st_roce kernel before either rank can launch (and spin in) one
        st = roce::preload_roce_kernels();
        if (!st.ok()) return st;
    }
#endif
    st = impl->connect();
    if (!st.ok()) return st;
    impl->bf16_stage_max_ctas_override = roce::roce_bf16_stage_max_ctas_override_from_env();  // Wave G11: parsed ONCE
    impl->bf16_stage_max_ctas =
        impl->bf16_stage_max_ctas_override != 0u ? impl->bf16_stage_max_ctas_override : roce::kRoceBf16StageMaxCtas;
    if (!cfg.loopback) {
        impl->proxy_cpu = proxy_cpu_choice(cfg.rank);  // IB plane only (see proxy_main)
        impl->r3_pipe   = roce::roce_r3_pipe_enabled();  // Wave G5c, read once (STATOR_NO_ROCE_R3_PIPE=1: legacy R3)
        std::fprintf(stderr,
                     "[stator] RoceCollective rank %d: %zu HCA(s), proxy_cpu=%d, r3_pipe=%d, rdma_ctl=%d, "
                     "bf16_stage_max_ctas=%u\n",
                     cfg.rank, impl->hca_names.size(), impl->proxy_cpu, impl->r3_pipe ? 1 : 0,
                     impl->rdma_ctl ? 1 : 0, impl->bf16_stage_max_ctas);
    }
    try {
        Impl* raw   = impl.get();
        impl->proxy = std::thread([raw] { raw->proxy_main(); });
    } catch (const std::exception& ex) {
        return Status::Err(ErrorCode::IoError, std::string("RoceCollective: proxy thread: ") + ex.what());
    }
    out->reset(new RoceCollective(std::move(impl)));
    return Status::Ok();
}

int      RoceCollective::rank() const noexcept { return impl_->rank; }
bool     RoceCollective::loopback() const noexcept { return impl_->cfg.loopback; }
uint64_t RoceCollective::slot_bytes() const noexcept { return impl_->slot_bytes; }
bool     RoceCollective::gpu_ready() const noexcept { return impl_->gpu_mapped; }
bool     RoceCollective::healthy() const noexcept { return impl_->health().ok(); }
bool     RoceCollective::r3_pipe() const noexcept { return impl_->r3_pipe; }
bool     RoceCollective::fp8_local_dev() const noexcept { return impl_->local_fp8_dev != nullptr; }
uint32_t RoceCollective::bf16_stage_max_ctas() const noexcept { return impl_->bf16_stage_max_ctas; }
uint64_t RoceCollective::completed_seq() const noexcept { return load_acquire_u64(&impl_->ctrl->ack_seq); }
std::vector<std::string> RoceCollective::hca_names() const { return impl_->hca_names; }
uint32_t RoceCollective::num_hcas() const noexcept { return static_cast<uint32_t>(impl_->hca_names.size()); }

std::string RoceCollective::last_error() const {
    const Status st = impl_->health();
    return st.ok() ? std::string() : st.message;
}

Status RoceCollective::submit(uint32_t op, const BufferView& src, const BufferView& dst, size_t count,
                              CudaStream& stream, const roce::RoceHcParams* hc, const roce::RoceResNormParams* rn,
                              const roce::RoceResNormMxf4Params* mx) {
    const char* what = (op == roce::kRoceOpSumF32)        ? "all_reduce_f32"
                       : (op == roce::kRoceOpSumBF16)     ? "all_reduce_bf16"
                       : (op == roce::kRoceOpHcWriteBF16) ? "all_reduce_bf16_hc_write"
                       : roce::is_res_norm_op(op)          ? "all_reduce_bf16_res_norm"
                                                          : "all_gather_bf16";
    if ((op == roce::kRoceOpHcWriteBF16) != (hc != nullptr)) {
        return Status::Err(ErrorCode::InvalidArgument, std::string(what) + ": hc_write parameters mismatch");
    }
    if (roce::is_res_norm_op(op) != (rn != nullptr)) {
        return Status::Err(ErrorCode::InvalidArgument, std::string(what) + ": res_norm parameters mismatch");
    }
    const bool mx_on = mx != nullptr && mx->terms != 0u;
    if (mx_on && !roce::is_res_norm_op(op)) {
        return Status::Err(ErrorCode::InvalidArgument, std::string(what) + ": mxf4 parameters mismatch");
    }
    const uint64_t elem     = roce::op_elem_bytes(op);
    const uint64_t out_mult = (op == roce::kRoceOpGatherBF16) ? 2 : 1;
    if (count == 0) return Status::Ok();
    if (!src.valid() || !dst.valid()) return Status::Err(ErrorCode::InvalidArgument, std::string(what) + ": invalid buffer");
    const uint64_t n = static_cast<uint64_t>(count);
    if (n > src.size / elem) {
        return Status::Err(ErrorCode::InvalidArgument, std::string(what) + ": count exceeds send buffer size");
    }
    if (n > dst.size / elem / out_mult) {
        return Status::Err(ErrorCode::InvalidArgument, std::string(what) + ": count exceeds recv buffer size");
    }
    if (src.dev_addr % elem != 0 || dst.dev_addr % elem != 0) {
        return Status::Err(ErrorCode::InvalidArgument, std::string(what) + ": buffer not element-aligned");
    }
    const uint64_t sbytes = n * elem;
    const uint64_t dbytes = sbytes * out_mult;
    const uint64_t s0 = src.dev_addr, d0 = dst.dev_addr;
    if (s0 < d0 + dbytes && d0 < s0 + sbytes) {
        const uint64_t in_place = d0 + ((op == roce::kRoceOpGatherBF16) ? static_cast<uint64_t>(impl_->rank) * sbytes : 0);
        if (s0 != in_place) {
            return Status::Err(ErrorCode::InvalidArgument, std::string(what) + ": partially overlapping buffers");
        }
    }
    Status st = impl_->health();
    if (!st.ok()) return st;
    if (!impl_->gpu_mapped) {
        return Status::Err(ErrorCode::Unsupported, std::string(what) + ": no CUDA device (staging not GPU-mapped)");
    }
    roce::RoceKernelParams p;
    p.src        = src.dev_ptr<const void>();
    p.dst        = dst.dev_ptr<void>();
    p.count      = n;
    p.stage_send = impl_->send_dev;
    p.stage_recv = impl_->recv_dev;
    p.ctrl       = impl_->ctrl_dev;
    p.slot_bytes = impl_->slot_bytes;
    p.timeout_ns = static_cast<uint64_t>(impl_->opt.op_timeout_ms) * 1000000ULL;
    p.op         = op;
    p.rank       = impl_->rank;
    p.ticket              = impl_->ticket_dev;
    p.local_fp8           = impl_->local_fp8_dev;
    p.bf16_stage_max_ctas = impl_->bf16_stage_max_ctas_override;
    // Live rollback, re-read on every call (a getenv per collective is noise next to the doorbell round trip; under
    // CUDA-graph capture it is read once at capture time). Both paths obey R1, so ranks may even disagree.
    p.fast = (impl_->ticket_dev != nullptr && roce::roce_v24_fast_enabled()) ? 1u : 0u;
    if (hc != nullptr) p.hc = *hc;
#if STATOR_HAS_CUDA
    return roce::launch_roce_collective(p, stream.raw_stream(), rn, mx_on ? mx : nullptr);
#else
    (void)stream;
    if (mx_on || op == roce::kRoceOpResNormFP8) {  // never reached through all_reduce_bf16_res_norm (Unsupported
                                                   // earlier); no host MXF4 / FP8 emulation
        return Status::Err(ErrorCode::Unsupported, std::string(what) + ": fused MXF4 / FP8 needs a CUDA build");
    }
    return host_collective(p, rn);
#endif
}

Status RoceCollective::all_reduce_bf16(const BufferView& buf, size_t count, CudaStream& stream) {
    return submit(roce::kRoceOpSumBF16, buf, buf, count, stream);
}

namespace {

// a + b with overflow detection (extents of user-provided shapes).
bool add_u64(uint64_t a, uint64_t b, uint64_t* out) noexcept {
    if (a > UINT64_MAX - b) return false;
    *out = a + b;
    return true;
}

bool ranges_overlap(uint64_t a, uint64_t an, uint64_t b, uint64_t bn) noexcept { return a < b + bn && b < a + an; }

// a * b with overflow detection.
bool mul_u64(uint64_t a, uint64_t b, uint64_t* out) noexcept {
    if (a != 0 && b > UINT64_MAX / a) return false;
    *out = a * b;
    return true;
}

} // namespace

// Fused in-place BF16 all-reduce of y + qw4_hc_write. Order of checks: rollback (Unsupported, so callers fall back to
// the unfused pair even for empty shapes) -> structural shape checks -> empty no-op (rows == 0 / d_model == 0, like
// count == 0 in all_reduce_bf16: no doorbell on either rank) -> buffers. Every failure is one-sided-safe (returned
// before anything is rung).
Status RoceCollective::all_reduce_bf16_hc_write(const BufferView& y, const CollectiveHcWrite& hc, CudaStream& stream) {
    if (!roce::roce_v24_fast_enabled()) {
        return Status::Err(ErrorCode::Unsupported,
                           "all_reduce_bf16_hc_write: disabled by STATOR_NO_V24_ROCE_FAST=1 (use all_reduce_bf16 + "
                           "hc_write)");
    }
    const std::string what = "all_reduce_bf16_hc_write";
    if (hc.hc_count == 0) return Status::Err(ErrorCode::InvalidArgument, what + ": hc_count must be > 0");
    if (hc.y_stride != 0 && hc.y_stride != hc.d_model) {
        return Status::Err(ErrorCode::InvalidArgument,
                           what + ": y_stride must be 0 or d_model (the reduced y is contiguous [rows, d_model])");
    }
    const uint64_t dm    = hc.d_model;
    const uint64_t hcn   = hc.hc_count;
    const uint64_t x_rs  = (hc.x_row_stride != 0) ? hc.x_row_stride : hcn * dm;
    const uint64_t inj_s = (hc.inj_stride != 0) ? hc.inj_stride : hcn;
    if (x_rs < hcn * dm || x_rs > UINT32_MAX) {
        return Status::Err(ErrorCode::InvalidArgument,
                           what + ": x_row_stride must be >= hc_count * d_model (rows may not overlap) and < 2^32");
    }
    if (inj_s < hcn) return Status::Err(ErrorCode::InvalidArgument, what + ": inj_stride must be >= hc_count");
    const uint64_t n = static_cast<uint64_t>(hc.rows) * dm;
    if (n == 0) return Status::Ok();
    if (n > UINT32_MAX) {  // the kernels derive (row, col) with an inline 32-bit divmod (no 64-bit udiv call / stack)
        return Status::Err(ErrorCode::InvalidArgument, what + ": rows * d_model must be < 2^32");
    }
    if (!y.valid() || !hc.x.valid() || !hc.inj.valid()) {
        return Status::Err(ErrorCode::InvalidArgument, what + ": invalid buffer");
    }
    if (y.dev_addr % 2 != 0 || hc.x.dev_addr % 2 != 0 || hc.inj.dev_addr % 2 != 0) {
        return Status::Err(ErrorCode::InvalidArgument, what + ": buffer not BF16-aligned");
    }
    // Element extents: y = rows * d_model, X = (rows - 1) * x_row_stride + hc_count * d_model,
    // inj = (rows - 1) * inj_stride + hc_count. (rows - 1) * stride < 2^64 since both factors are < 2^32.
    const uint64_t rows_m1 = static_cast<uint64_t>(hc.rows) - 1u;
    uint64_t       x_elems = 0, inj_elems = 0;
    if (!add_u64(rows_m1 * x_rs, hcn * dm, &x_elems) || !add_u64(rows_m1 * inj_s, hcn, &inj_elems) ||
        n > UINT64_MAX / 2 || x_elems > UINT64_MAX / 2 || inj_elems > UINT64_MAX / 2) {
        return Status::Err(ErrorCode::InvalidArgument, what + ": shape overflows the address space");
    }
    const uint64_t y_bytes = n * 2, x_bytes = x_elems * 2, inj_bytes = inj_elems * 2;
    if (y.size < y_bytes) return Status::Err(ErrorCode::InvalidArgument, what + ": y smaller than rows * d_model");
    if (hc.x.size < x_bytes) return Status::Err(ErrorCode::InvalidArgument, what + ": x smaller than its HC extent");
    if (hc.inj.size < inj_bytes) {
        return Status::Err(ErrorCode::InvalidArgument, what + ": inj smaller than rows x inj_stride");
    }
    // X is read-modify-written by element-owner threads while y / inj are read by all threads (and y is written unless
    // y_discard): any aliasing would race (and the unfused reference would see different inputs).
    if (ranges_overlap(hc.x.dev_addr, x_bytes, y.dev_addr, y_bytes) ||
        ranges_overlap(hc.x.dev_addr, x_bytes, hc.inj.dev_addr, inj_bytes) ||
        (!hc.y_discard && ranges_overlap(y.dev_addr, y_bytes, hc.inj.dev_addr, inj_bytes))) {
        return Status::Err(ErrorCode::InvalidArgument, what + ": x / y / inj buffers overlap");
    }
    roce::RoceHcParams hp;
    hp.x            = hc.x.dev_ptr<uint16_t>();
    hp.inj          = hc.inj.dev_ptr<const uint16_t>();
    hp.d_model      = hc.d_model;
    hp.hc_count     = hc.hc_count;
    hp.x_row_stride = static_cast<uint32_t>(x_rs);
    hp.inj_stride   = static_cast<uint32_t>(inj_s);
    hp.y_discard    = hc.y_discard ? 1u : 0u;
    return submit(roce::kRoceOpHcWriteBF16, y, y, static_cast<size_t>(n), stream, &hp);
}

// Fused in-place BF16 all-reduce of y + RMSNorm / res_add / next RMSNorm (Wave D lane D1). Order of checks: rollback
// (Unsupported even for empty shapes, so callers always take the unfused pair) -> empty no-op (no doorbell on either
// rank) -> fit (Unsupported: d_model > 8192 or the payload exceeds ONE staging slot; slot_bytes is identical on both
// ranks, so both fall back together; with fp8_ar: d_model % 128 and the FP8 wire size instead) -> buffers / alignment /
// extents / aliasing (InvalidArgument) -> capability gates (Unsupported: MXF4 CC >= 12.0, FP8 CC >= 8.9, host-fallback
// builds). Every failure is returned before anything is rung (one-sided safe).
Status RoceCollective::all_reduce_bf16_res_norm(const BufferView& y, const CollectiveResNorm& rn, CudaStream& stream) {
    if (!roce::roce_mg_fuse_enabled() || !roce::roce_v24_fast_enabled()) {
        return Status::Err(ErrorCode::Unsupported,
                           "all_reduce_bf16_res_norm: disabled by STATOR_NO_MG_ROCE_FUSE=1 / STATOR_NO_V24_ROCE_FAST=1 "
                           "(use all_reduce_bf16 + rmsnorm_res_add)");
    }
    const std::string what = "all_reduce_bf16_res_norm";
    if (rn.rows == 0 || rn.d_model == 0) return Status::Ok();
    if (rn.d_model > roce::kRoceResNormMaxDim) {
        return Status::Err(ErrorCode::Unsupported, what + ": d_model > 8192 (use the unfused pair)");
    }
    const uint64_t dm     = rn.d_model;
    const uint64_t n      = static_cast<uint64_t>(rn.rows) * dm;  // < 2^45: no overflow below
    const uint64_t nbytes = n * 2;
    const uint64_t wbytes = dm * 2;
    if (rn.fp8_ar) {  // Wave G2b fit: group-128 FP8 rows; the wire (not the BF16 vector) must fit ONE slot
        if (dm % roce::kRoceFp8Group != 0) {
            return Status::Err(ErrorCode::Unsupported, what + ": fp8_ar needs d_model % 128 == 0 (use fp8_ar = false)");
        }
        if (static_cast<uint64_t>(rn.rows) * roce::fp8_row_wire_bytes(rn.d_model) > impl_->slot_bytes) {
            return Status::Err(ErrorCode::Unsupported,
                               what + ": FP8 wire rows exceed one staging slot (use the unfused pair)");
        }
    } else if (nbytes > impl_->slot_bytes) {
        return Status::Err(ErrorCode::Unsupported,
                           what + ": rows * d_model * 2 exceeds one staging slot (use the unfused pair)");
    }
    // Pairing (Wave G2a): x_out => next_w; next_w => x_out or mxf4; mxf4 => next_w; x_discard => mxf4. Without mxf4
    // this is exactly the legacy "next_w and x_out both set or both empty" rule. x_out is written iff it is valid and
    // not discarded (an ignored x_out is not validated further).
    const CollectiveMxf4Out& mo       = rn.mxf4;
    const bool               mx_on    = mo.terms != 0;
    const bool               has_next = rn.next_w.valid();
    const bool               has_x    = rn.x_out.valid() && !(mx_on && rn.x_discard);
    if (!y.valid() || !rn.post_w.valid() || !rn.h_inout.valid()) {
        return Status::Err(ErrorCode::InvalidArgument, what + ": invalid buffer");
    }
    if (rn.x_discard && !mx_on) {
        return Status::Err(ErrorCode::InvalidArgument, what + ": x_discard requires mxf4 (terms 1 or 2)");
    }
    if (rn.x_out.valid() && !has_next) {
        return Status::Err(ErrorCode::InvalidArgument, what + ": x_out requires next_w");
    }
    if (has_next && !has_x && !mx_on) {
        return Status::Err(ErrorCode::InvalidArgument, what + ": next_w requires x_out (or mxf4)");
    }
    if (mx_on && !has_next) {
        return Status::Err(ErrorCode::InvalidArgument, what + ": mxf4 quantizes the next-norm output (needs next_w)");
    }
    if (y.dev_addr % 2 != 0 || rn.post_w.dev_addr % 2 != 0 || rn.h_inout.dev_addr % 2 != 0 ||
        (has_next && rn.next_w.dev_addr % 2 != 0) || (has_x && rn.x_out.dev_addr % 2 != 0)) {
        return Status::Err(ErrorCode::InvalidArgument, what + ": buffer not BF16-aligned");
    }
    if (y.size < nbytes) return Status::Err(ErrorCode::InvalidArgument, what + ": y smaller than rows * d_model");
    if (rn.h_inout.size < nbytes) {
        return Status::Err(ErrorCode::InvalidArgument, what + ": h_inout smaller than rows * d_model");
    }
    if (rn.post_w.size < wbytes) return Status::Err(ErrorCode::InvalidArgument, what + ": post_w smaller than d_model");
    if (has_next && rn.next_w.size < wbytes) {
        return Status::Err(ErrorCode::InvalidArgument, what + ": next_w smaller than d_model");
    }
    if (has_x && rn.x_out.size < nbytes) {
        return Status::Err(ErrorCode::InvalidArgument, what + ": x_out smaller than rows * d_model");
    }
    // h_inout is read-modify-written and x_out written row-wise while y (and the weights) are read: any aliasing would
    // race or diverge from the unfused reference. y itself is only written when !y_discard (then the weights must not
    // alias it either). post_w / next_w may alias each other (both read-only).
    const uint64_t ya = y.dev_addr, ha = rn.h_inout.dev_addr, pa = rn.post_w.dev_addr;
    const uint64_t na = rn.next_w.dev_addr, xa = rn.x_out.dev_addr;
    const bool     y_written = !rn.y_discard;
    bool           overlap   = ranges_overlap(ya, nbytes, ha, nbytes) || ranges_overlap(ha, nbytes, pa, wbytes) ||
                       (y_written && ranges_overlap(ya, nbytes, pa, wbytes));
    if (has_next) {
        overlap = overlap || ranges_overlap(ha, nbytes, na, wbytes) ||
                  (y_written && ranges_overlap(ya, nbytes, na, wbytes));
    }
    if (has_x) {
        overlap = overlap || ranges_overlap(ya, nbytes, xa, nbytes) || ranges_overlap(ha, nbytes, xa, nbytes) ||
                  ranges_overlap(xa, nbytes, pa, wbytes) || (has_next && ranges_overlap(xa, nbytes, na, wbytes));
    }
    if (overlap) {
        return Status::Err(ErrorCode::InvalidArgument, what + ": y / h_inout / x_out / weight buffers overlap");
    }

    // Optional fused MXF4 (Wave G2a): structural checks (InvalidArgument) first, then the capability gate
    // (Unsupported: host-fallback build or CC < 12.0, so callers fall back to the unfused pair). One-sided safe.
    roce::RoceResNormMxf4Params mp;
    if (mx_on) {
        const uint64_t T       = mo.terms;
        const uint64_t rp_rows = mo.rows_padded;
        if (mo.terms != 1 && mo.terms != 2) {
            return Status::Err(ErrorCode::InvalidArgument, what + ": mxf4.terms must be 0 (off), 1 or 2");
        }
        if (dm % 64 != 0) {
            return Status::Err(ErrorCode::InvalidArgument, what + ": mxf4 needs d_model % 64 == 0");
        }
        if (mo.q_out == nullptr || mo.s_out == nullptr || mo.row_scale_out == nullptr) {
            return Status::Err(ErrorCode::InvalidArgument, what + ": mxf4 q_out / s_out / row_scale_out must be set");
        }
        const uint64_t qa = reinterpret_cast<uintptr_t>(mo.q_out);
        const uint64_t sa = reinterpret_cast<uintptr_t>(mo.s_out);
        const uint64_t ra = reinterpret_cast<uintptr_t>(mo.row_scale_out);
        if (qa % 16 != 0 || sa % 4 != 0 || ra % 4 != 0) {
            return Status::Err(ErrorCode::InvalidArgument,
                               what + ": mxf4 q_out must be 16 B aligned, s_out / row_scale_out 4 B aligned");
        }
        if (rp_rows < rn.rows || rp_rows % 128 != 0) {
            return Status::Err(ErrorCode::InvalidArgument,
                               what + ": mxf4 rows_padded must be >= rows and a multiple of 128");
        }
        if (mo.rows_zero != 0 && (mo.rows_zero < rn.rows || mo.rows_zero > mo.rows_padded)) {  // Wave G10b
            return Status::Err(ErrorCode::InvalidArgument,
                               what + ": mxf4 rows_zero must be 0 (= rows_padded) or in [rows, rows_padded]");
        }
        if (mo.q_row_bytes % 16 != 0 || mo.q_row_bytes < T * (dm / 2)) {
            return Status::Err(ErrorCode::InvalidArgument,
                               what + ": mxf4 q_row_bytes must be a multiple of 16 and >= terms * d_model / 2");
        }
        if (mo.s_term_bytes % 4 != 0 || mo.s_term_bytes < rp_rows * 4) {
            return Status::Err(ErrorCode::InvalidArgument,
                               what + ": mxf4 s_term_bytes must be a multiple of 4 and >= rows_padded * 4");
        }
        uint64_t s_kt_min = 0;
        if (mo.s_kt_bytes % 4 != 0 || !mul_u64(T, mo.s_term_bytes, &s_kt_min) || mo.s_kt_bytes < s_kt_min) {
            return Status::Err(ErrorCode::InvalidArgument,
                               what + ": mxf4 s_kt_bytes must be a multiple of 4 and >= terms * s_term_bytes");
        }
        // Written extents: q rows_padded x q_row_bytes; s up to the last word of (kt = nkt - 1, t = T - 1, slot <
        // rows_padded); row_scale rows_padded x 4. None may overlap each other or any res_norm buffer (y is read by
        // other CTAs while these are written).
        const uint64_t nkt   = dm / 64;
        uint64_t       q_ext = 0, s_a = 0, s_b = 0, s_ext = 0;
        if (!mul_u64(rp_rows, mo.q_row_bytes, &q_ext) || !mul_u64(nkt - 1, mo.s_kt_bytes, &s_a) ||
            !mul_u64(T - 1, mo.s_term_bytes, &s_b) || !add_u64(s_a, s_b, &s_ext) ||
            !add_u64(s_ext, rp_rows * 4, &s_ext) || qa > UINT64_MAX - q_ext || sa > UINT64_MAX - s_ext ||
            ra > UINT64_MAX - rp_rows * 4) {
            return Status::Err(ErrorCode::InvalidArgument, what + ": mxf4 extents overflow the address space");
        }
        const uint64_t r_ext = rp_rows * 4;
        bool           mo_ov = ranges_overlap(qa, q_ext, sa, s_ext) || ranges_overlap(qa, q_ext, ra, r_ext) ||
                     ranges_overlap(sa, s_ext, ra, r_ext);
        const uint64_t outs[3][2] = {{qa, q_ext}, {sa, s_ext}, {ra, r_ext}};
        for (const auto& o : outs) {
            mo_ov = mo_ov || ranges_overlap(o[0], o[1], ya, nbytes) || ranges_overlap(o[0], o[1], ha, nbytes) ||
                    ranges_overlap(o[0], o[1], pa, wbytes) || ranges_overlap(o[0], o[1], na, wbytes) ||
                    (has_x && ranges_overlap(o[0], o[1], xa, nbytes));
        }
        if (mo_ov) {
            return Status::Err(ErrorCode::InvalidArgument,
                               what + ": mxf4 q_out / s_out / row_scale_out overlap each other or a res_norm buffer");
        }
#if STATOR_HAS_CUDA
        if (impl_->cc_major < 12) {
            return Status::Err(ErrorCode::Unsupported,
                               what + ": fused MXF4 needs a CC >= 12.0 device (sm_120+ E2M1 cvt); use the pair");
        }
#else
        return Status::Err(ErrorCode::Unsupported, what + ": fused MXF4 needs a CUDA build (use the unfused pair)");
#endif
        mp.q           = mo.q_out;
        mp.s           = mo.s_out;
        mp.row_scale   = mo.row_scale_out;
        mp.q_row       = mo.q_row_bytes;
        mp.s_term      = mo.s_term_bytes / 4;
        mp.s_kt        = mo.s_kt_bytes / 4;
        mp.rows_padded = mo.rows_padded;
        mp.terms       = mo.terms;
        mp.rows_zero   = mo.rows_zero;  // 0 (= rows_padded) resolved by launch_roce_collective
    }
    // FP8 wire capability gate (Wave G2b): after every structural check, before anything is rung (one-sided safe).
    if (rn.fp8_ar) {
#if STATOR_HAS_CUDA
        if (impl_->cc_major < 8 || (impl_->cc_major == 8 && impl_->cc_minor < 9)) {
            return Status::Err(ErrorCode::Unsupported,
                               what + ": fp8_ar needs a CC >= 8.9 device (e4m3 cvt); use fp8_ar = false");
        }
#else
        return Status::Err(ErrorCode::Unsupported, what + ": fp8_ar needs a CUDA build (use fp8_ar = false)");
#endif
    }

    roce::RoceResNormParams rp;
    rp.post_w        = rn.post_w.dev_ptr<const uint16_t>();
    rp.h             = rn.h_inout.dev_ptr<uint16_t>();
    rp.next_w        = has_next ? rn.next_w.dev_ptr<const uint16_t>() : nullptr;
    rp.x_out         = has_x ? rn.x_out.dev_ptr<uint16_t>() : nullptr;
    rp.rows          = rn.rows;
    rp.d_model       = rn.d_model;
    rp.post_eps      = rn.post_eps;
    rp.next_eps      = rn.next_eps;
    rp.post_centered = rn.post_centered ? 1u : 0u;
    rp.next_centered = rn.next_centered ? 1u : 0u;
    rp.y_discard     = rn.y_discard ? 1u : 0u;
    return submit(rn.fp8_ar ? roce::kRoceOpResNormFP8 : roce::kRoceOpResNormBF16, y, y, static_cast<size_t>(n), stream,
                  nullptr, &rp, mx_on ? &mp : nullptr);
}

Status RoceCollective::all_reduce_f32(const BufferView& buf, size_t count, CudaStream& stream) {
    return submit(roce::kRoceOpSumF32, buf, buf, count, stream);
}

Status RoceCollective::all_gather_bf16(const BufferView& send_buf, const BufferView& recv_buf, size_t send_count,
                                       CudaStream& stream) {
    return submit(roce::kRoceOpGatherBF16, send_buf, recv_buf, send_count, stream);
}

Status RoceCollective::all_reduce(const BufferView& send_buf, const BufferView& recv_buf, size_t count, DType dtype,
                                  CudaStream& stream) {
    if (dtype == DType::F32) return submit(roce::kRoceOpSumF32, send_buf, recv_buf, count, stream);
    if (dtype == DType::BF16) return submit(roce::kRoceOpSumBF16, send_buf, recv_buf, count, stream);
    return Status::Err(ErrorCode::Unsupported, "RoceCollective::all_reduce: dtype must be F32 or BF16");
}

Status RoceCollective::broadcast_from(void* buf, size_t bytes, int root) {
    if (root != 0 && root != 1) return Status::Err(ErrorCode::InvalidArgument, "broadcast: root must be 0 or 1");
    if (bytes > 0 && buf == nullptr) return Status::Err(ErrorCode::InvalidArgument, "broadcast_bytes: null buffer");
    std::lock_guard<std::mutex> lk(impl_->ctl_mu);
    const uint64_t n = static_cast<uint64_t>(bytes);
    if (impl_->rank == root) return impl_->ctl_sendrecv(kTagBcast, n, buf, n, nullptr, 0);
    return impl_->ctl_sendrecv(kTagBcast, n, nullptr, 0, buf, n);
}

Status RoceCollective::broadcast_bytes(void* buf, size_t bytes) { return broadcast_from(buf, bytes, 0); }

Status RoceCollective::barrier() {
    std::lock_guard<std::mutex> lk(impl_->ctl_mu);
    return impl_->ctl_sendrecv(kTagBarrier, 0, nullptr, 0, nullptr, 0);
}

// aux = send + recv is the same on both ranks for a matched asymmetric pair (N out / M in vs M out / N in); the frame
// size check (peer bytes == recv_bytes) catches every other disagreement.
Status RoceCollective::exchange_host_bytes(const void* send_buf, size_t send_bytes, void* recv_buf, size_t recv_bytes) {
    if ((send_bytes > 0 && send_buf == nullptr) || (recv_bytes > 0 && recv_buf == nullptr)) {
        return Status::Err(ErrorCode::InvalidArgument, "exchange_host_bytes: null buffer");
    }
    const uint64_t sn = static_cast<uint64_t>(send_bytes);
    const uint64_t rn = static_cast<uint64_t>(recv_bytes);
    std::lock_guard<std::mutex> lk(impl_->ctl_mu);
    return impl_->ctl_sendrecv(kTagExchange, sn + rn, send_buf, sn, recv_buf, rn);
}

// =====================================================================================================================
// CollectiveBackend::create_roce (declared in include/stator/collective.hpp; defined only here)
// =====================================================================================================================
Status CollectiveBackend::create_roce(const RoceConfig& cfg, std::unique_ptr<CollectiveBackend>* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "create_roce: null out");
    std::unique_ptr<RoceCollective> rc;
    Status st = RoceCollective::create(cfg, roce::options_from_env(), &rc);
    if (!st.ok()) return st;
    *out = std::move(rc);
    return Status::Ok();
}

} // namespace stator
