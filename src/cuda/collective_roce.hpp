#pragma once

// src/cuda/collective_roce.hpp — TP=2 RoceCollective (v23-roce-comm): dual-HCA ConnectX-7 RoCEv2 + in-process
// loopback transport behind CollectiveBackend::create_roce (include/stator/collective.hpp).
//
// Private header shared by src/cuda/collective_roce.cpp (host backend, CPU proxy, TCP / loopback control plane,
// libibverbs data plane), src/cuda/collective_roce_exact.cu (IEEE-strict `st_roce_*` GPU doorbell kernels) and the
// tests (tests/common/test_collective_roce.cpp, tests/property/prop_collective_roce.cu). Pure C++20: never includes
// <cuda_runtime.h> or <infiniband/verbs.h>, so it compiles in every translation unit and on non-IB / macOS hosts.
//
// ---- Data path (graph-capture safe) ---------------------------------------------------------------------------------
//  Pinned host-mapped staging (cudaHostAlloc Mapped|Portable): [DoorbellCtrl | stage_send | stage_recv]. Each stage
//  region is `staging_bytes` (<= 32 MiB) split into kRoceSlots = 2 ping-pong slots of slot_bytes = staging_bytes / 2.
//  One collective call = ONE single-CTA kernel launch (no host sync / memcpy / allocation), chunked by slot_bytes:
//    1. all threads copy the local chunk into stage_send[slot]  (slot = seq & 1), __threadfence_system()
//    2. thread 0 writes cmd_*, fence, st.release.sys req_seq = seq where seq = ctrl->dev_seq + 1 (device-owned,
//       monotonic across launches and CUDA-graph replays — never a kernel argument)
//    3. thread 0 spins ld.acquire.sys on ack_seq >= seq (bounded by %globaltimer, abort/shutdown aware -> sticky
//       fault_flag), then dev_seq = seq
//    4. all threads combine local + stage_recv[slot] in fixed rank-0-first operand order (bit-identical on both ranks)
//  The CPU proxy thread observes req_seq, moves stage_send[slot] into the PEER's stage_recv[slot] (RDMA_WRITE_WITH_IMM
//  or loopback memcpy), waits for the peer's chunk of the same seq, then releases ack_seq = seq.
//  Ping-pong invariant: a rank can only be at seq s+1 after the peer delivered seq s, i.e. after the peer's GPU finished
//  reading slot (s-1)&1 == (s+1)&1 — so a write for seq s+1 never lands in a slot that is still being read.
//
// ---- Contract --------------------------------------------------------------------------------------------------------
//  * Both ranks issue the same sequence of collectives with identical counts / ops (like NCCL). One communicator
//    must not be used from two streams concurrently.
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

inline constexpr uint32_t kRoceSlots           = 2;                    // ping-pong staging slots (seq & 1)
inline constexpr uint64_t kRoceDefaultStaging  = 16ULL << 20;          // 16 MiB per direction (2 x 8 MiB slots)
inline constexpr uint64_t kRoceMinStaging      = 8ULL << 10;           // 2 x 4 KiB slots
inline constexpr uint64_t kRoceMaxStaging      = 32ULL << 20;          // GB10 OOM safety cap (per direction / HCA)
inline constexpr uint64_t kRoceStagingQuantum  = kRoceSlots * 4096ULL; // slots stay 4 KiB multiples
inline constexpr uint64_t kRoceCtrlBytes       = 4096;                 // DoorbellCtrl page at the head of the block
inline constexpr uint64_t kRoceInlineMaxBytes  = 4096;                 // IBV_SEND_INLINE regime (<= 4 KiB, <= HW cap)
inline constexpr uint64_t kRoceStripeMinBytes  = 16384;                // dual-HCA 50/50 striping only above 16 KiB
inline constexpr uint64_t kRoceStripeAlign     = 64;                   // stripe split granularity
inline constexpr uint32_t kRoceMaxHcas         = 2;

// Collective op codes carried in RoceKernelParams::op and DoorbellCtrl::cmd_op.
inline constexpr uint32_t kRoceOpSumBF16    = 1;
inline constexpr uint32_t kRoceOpSumF32     = 2;
inline constexpr uint32_t kRoceOpGatherBF16 = 3;

// DoorbellCtrl::fault_code values (set by the GPU together with the sticky fault_flag).
inline constexpr uint32_t kRoceFaultTimeout = 1;  // ack_seq did not arrive within the bounded timeout
inline constexpr uint32_t kRoceFaultAborted = 2;  // proxy abort_flag / host shutdown observed while waiting

// Mapped doorbell shared by the GPU kernel (PTX ld.acquire.sys / st.release.sys) and the CPU proxy (__atomic_*).
// Every group lives on its own 128 B line so GPU-written and CPU-written fields never false-share.
struct alignas(128) DoorbellCtrl {
    // Line 0 — GPU -> proxy doorbell (written by kernel thread 0, read by the proxy).
    uint64_t req_seq;          // last rung chunk sequence (monotonic, st.release.sys)
    uint64_t cmd_nbytes;       // payload bytes in stage_send[cmd_slot]
    uint32_t cmd_op;           // kRoceOp*
    uint32_t cmd_slot;         // req_seq % kRoceSlots
    uint32_t cmd_chunk_idx;    // chunk index within the current collective
    uint32_t cmd_num_chunks;   // chunks of the current collective
    uint8_t  pad0[96];
    // Line 1 — proxy -> GPU completion.
    alignas(128) uint64_t ack_seq;
    uint8_t  pad1[120];
    // Line 2 — host control flags (host writes, GPU polls).
    alignas(128) uint32_t shutdown;    // destructor: in-flight kernels bail out
    uint32_t abort_flag;               // proxy / transport failure
    uint8_t  pad2[120];
    // Line 3 — GPU-owned state (GPU writes, host reads for diagnostics).
    alignas(128) uint64_t dev_seq;     // last completed sequence (next ring uses dev_seq + 1)
    uint64_t fault_seq;                // sequence that faulted
    uint32_t fault_flag;               // sticky: 1 after a GPU-side fault
    uint32_t fault_code;               // kRoceFault*
    uint8_t  pad3[104];
};
static_assert(sizeof(DoorbellCtrl) == 512, "DoorbellCtrl is 4 x 128 B lines");
static_assert(offsetof(DoorbellCtrl, req_seq) == 0, "doorbell line");
static_assert(offsetof(DoorbellCtrl, ack_seq) == 128, "ack line");
static_assert(offsetof(DoorbellCtrl, shutdown) == 256, "host control line");
static_assert(offsetof(DoorbellCtrl, dev_seq) == 384, "GPU state line");
static_assert(kRoceCtrlBytes >= sizeof(DoorbellCtrl), "ctrl page holds the doorbell");

// Fixed kernel arguments (identical on every CUDA-graph replay; the sequence lives in DoorbellCtrl::dev_seq).
struct RoceKernelParams {
    const void*   src        = nullptr;  // local input (count elements)
    void*         dst        = nullptr;  // output (all-reduce: count elements, may == src; gather: 2 * count)
    uint64_t      count      = 0;        // elements contributed per rank
    uint8_t*      stage_send = nullptr;  // device-mapped stage_send base (kRoceSlots * slot_bytes)
    const uint8_t* stage_recv = nullptr; // device-mapped stage_recv base
    DoorbellCtrl* ctrl       = nullptr;  // device-mapped doorbell
    uint64_t      slot_bytes = 0;        // bytes per slot (multiple of 4096)
    uint64_t      timeout_ns = 0;        // bounded ack wait
    uint32_t      op         = 0;        // kRoceOp*
    int32_t       rank       = 0;        // 0 or 1
};

// Launches the single-CTA `st_roce_*_exact` kernel on `stream` (cudaStream_t). No sync / copy / allocation:
// CUDA-graph capturable. Defined in collective_roce_exact.cu (CUDA builds only).
Status launch_roce_collective(const RoceKernelParams& p, void* stream);

// Forces the (lazily loaded) st_roce_* kernels to load now (cudaFuncGetAttributes). Called by RoceCollective::create
// before the rendezvous so no first-launch module load can ever happen while a peer kernel spins in the same context.
// Defined in collective_roce_exact.cu (CUDA builds only).
Status preload_roce_kernels();

// Extra knobs not carried by RoceConfig (create_roce uses options_from_env()).
struct RoceOptions {
    uint64_t staging_bytes      = kRoceDefaultStaging;  // per-direction region, kRoceSlots slots, <= 32 MiB
    uint32_t connect_timeout_ms = 120000;               // rendezvous (TCP accept / connect retry, loopback join)
    uint32_t op_timeout_ms      = 60000;                // GPU ack wait + proxy peer wait
    bool     stripe             = true;                 // dual-HCA 50/50 striping (> 16 KiB)
    int      gid_index          = -1;                   // RoCEv2 GID index override (-1 = auto)
};

// ---- Env / pure helpers (unit-tested) -------------------------------------------------------------------------------
// Env flag is "set" when present, non-empty and not "0".
bool env_flag_set(const char* name) noexcept;
// Live rollback: STATOR_NO_V23_ROCE=1 disables the backend (create_roce -> Unsupported).
bool roce_v23_enabled() noexcept;
// STATOR_NO_V23_ROCE_STRIPE=1 forces the single-HCA data path.
bool roce_stripe_enabled() noexcept;
// Defaults overridden by STATOR_ROCE_STAGING_BYTES, STATOR_ROCE_TIMEOUT_MS, STATOR_ROCE_CONNECT_TIMEOUT_MS,
// STATOR_ROCE_GID_INDEX and STATOR_NO_V23_ROCE_STRIPE.
RoceOptions options_from_env();
// "a,b" -> {"a","b"} (whitespace trimmed). 1..2 unique non-empty names, else InvalidArgument.
Status parse_hca_list(std::string_view list, std::vector<std::string>* out);
// Port-1 fallback of a port-0 HCA name ("rocep1s0f0" -> "rocep1s0f1"); empty when there is none.
std::string fallback_hca_name(std::string_view name);
// Validates RoceConfig + RoceOptions (world_size == 2, rank, port, master_addr, staging bounds, timeouts, HCAs).
Status validate_config(const RoceConfig& cfg, const RoceOptions& opt);

struct StripePlan {
    uint32_t parts      = 0;      // 0 (nothing to send), 1 (HCA 0) or 2 (HCA 0 + HCA 1)
    uint64_t len[2]     = {0, 0}; // bytes per part; part 1 starts at offset len[0]
};
// <= 16 KiB (or 1 HCA / striping off): single HCA 0. Otherwise half0 = (nbytes / 2) & ~63, half1 = rest.
StripePlan plan_stripes(uint64_t nbytes, uint32_t num_hcas, bool stripe_enabled) noexcept;
// IBV_SEND_INLINE iff nbytes <= 4 KiB and nbytes <= the QP's actual max_inline_data.
bool use_inline(uint64_t nbytes, uint32_t max_inline_data) noexcept;
// IPv4-mapped GID (::ffff:a.b.c.d) -> host-order IPv4; false otherwise.
bool gid_ipv4(const uint8_t raw[16], uint32_t* ipv4_host_order) noexcept;
// GID preference: 3 = RoCEv2 IPv4 on the 10.100.154/155.x direct cable, 2 = RoCEv2 IPv4, 1 = RoCEv2 other,
// 0 = unusable (zero GID or not RoCEv2).
int gid_score(const uint8_t raw[16], bool is_rocev2) noexcept;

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

    // Rank 0: bind INADDR_ANY:port with SO_REUSEADDR and listen (port 0 = ephemeral; *bound_port receives it).
    Status listen_on(uint16_t port, uint16_t* bound_port = nullptr);
    // Rank 0: accept the single peer (bounded); closes the listener.
    Status accept_peer(uint32_t timeout_ms);
    // Rank 1: bounded connect retry loop (startup order independent).
    Status connect_peer(const std::string& host, uint16_t port, uint32_t timeout_ms);
    // listen+accept (rank 0) or connect (rank 1), then a HELLO handshake validating the peer rank.
    Status rendezvous(int rank, const std::string& host, uint16_t port, uint32_t timeout_ms);

    Status sendrecv(uint32_t tag, uint64_t aux, const void* send_buf, uint64_t send_bytes, void* recv_buf,
                    uint64_t recv_bytes, uint32_t timeout_ms);
    Status barrier(uint32_t timeout_ms);
    Status broadcast(int my_rank, int root, void* buf, uint64_t bytes, uint32_t timeout_ms);

    void close() noexcept;
    bool connected() const noexcept { return fd_ >= 0; }

private:
    Status duplex(const uint8_t* sbuf, uint64_t sbytes, uint8_t* rbuf, uint64_t rbytes, uint32_t timeout_ms);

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
    Status all_reduce_f32(const BufferView& buf, size_t count, CudaStream& stream) override;
    Status all_gather_bf16(const BufferView& send_buf, const BufferView& recv_buf, size_t send_count,
                           CudaStream& stream) override;
    Status broadcast_bytes(void* buf, size_t bytes) override;  // root = rank 0
    Status barrier() override;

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
    std::string              last_error() const;

    struct Impl;

private:
    explicit RoceCollective(std::unique_ptr<Impl> impl);
    Status submit(uint32_t op, const BufferView& src, const BufferView& dst, size_t count, CudaStream& stream);

    std::unique_ptr<Impl> impl_;
};

} // namespace stator
