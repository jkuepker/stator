// tests/property/prop_collective_roce.cu -- randomized property suite for the TP=2 RoceCollective (v23-roce-comm)
// over the in-process loopback transport (rank 0 and rank 1 are two threads on one GPU; the full GPU staging +
// DoorbellCtrl + CPU proxy + st_roce_*_exact kernels path runs). SplitMix64 seeding via prop_runner.hpp; replay with
// STATOR_PROP_SEED / STATOR_PROP_TRIALS.
//
// Properties:
//   1. Collective parity: all_reduce (F32, BF16) and all_gather (BF16) outputs are 0-bit identical on rank 0 and
//      rank 1 and equal to the host FP32 reference (rank0 + rank1 in that operand order, BF16 widened exactly and
//      rounded RNE; NaN compared by class) for count in {0, 1, 7, 127, 2048, 4096, 8193, 65536, 1048576} + random,
//      in-place and out-of-place (send buffer untouched), random element-aligned offsets (vector vs scalar paths),
//      edge values (+-0, subnormals, huge, FLT_MAX, inf, NaN payloads) and cancellation pairs a + (-a +- ulp).
//   1b. Same on a 64 KiB-staging fabric (32 KiB slots): counts straddling chunk boundaries and 256 KiB collectives,
//      so the in-kernel multi-chunk loop and both ping-pong slots are exercised many times per call.
//   2. CUDA graph: [D2D copy -> all_reduce (in place) -> D2D copy] captured concurrently on both rank streams, replayed
//      64x with the input mutated between replays (no re-capture): every replay is 0-bit equal to an eager all_reduce
//      of the same input, across ranks and vs the host reference. Then 1000 back-to-back replays without host sync:
//      final output correct and completed_seq advanced by exactly 1000 * chunks (device-side monotonic seq).
//   3. broadcast_bytes (root 0) / broadcast_from (root 0 or 1) + barrier over random payload sizes 0 .. 1 MiB.
//
// CLI benchmark (2 Sparks, one process per Spark; or both ranks in-process with hcas == "loopback" / --loopback):
//   prop_collective_roce --bench-tp2 <rank> <master_ip> <port> <hcas> [--loopback] [--iters-small N]
//                        [--iters-large N] [--staging BYTES]
//   Prints `BENCH_TP2 ...` lines (eager + CUDA graph BF16 all_reduce at 4 KB / 64 KB / 1 MB / 16 MB) and one
//   `BENCH_TP2_SUMMARY ...` line per rank (4 KB latency in us, 16 MB bandwidth in GB/s).
//
// Exit code: 0 = all pass, 1 = failure, 77 = no CUDA device.

#include "prop_runner.hpp"

#include "cuda/collective_roce.hpp"

#include "stator/collective.hpp"
#include "stator/cuda_ctx.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

using namespace stator;

namespace {

constexpr uint64_t kKiB = 1024;
constexpr uint64_t kMiB = 1024 * 1024;

template <class F>
void on_both(F&& f) {
    std::thread t([&] { f(1); });
    f(0);
    t.join();
}

// ---------------------------------------------------------------------------------------------------------------------
// Numerics helpers (host reference)
// ---------------------------------------------------------------------------------------------------------------------
float bits_f32(uint32_t u) {
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
uint32_t f32_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}
float    bf2f(uint16_t b) { return bits_f32(static_cast<uint32_t>(b) << 16); }
uint16_t f2bf(float f) {
    uint32_t u = f32_bits(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}
bool f32_nan(uint32_t u) { return (u & 0x7FFFFFFFu) > 0x7F800000u; }
bool bf16_nan(uint16_t b) { return (b & 0x7FFFu) > 0x7F80u; }

uint32_t op_elem(uint32_t op) { return op == roce::kRoceOpSumF32 ? 4u : 2u; }
const char* op_name(uint32_t op) {
    return op == roce::kRoceOpSumF32 ? "allreduce_f32" : op == roce::kRoceOpSumBF16 ? "allreduce_bf16" : "allgather_bf16";
}

// Value modes: 0 ordinary, 1 edge mix, 2 cancellation (b = -a +- few ulp), 3 exact cancellation (b = -a).
uint32_t gen_f32(prop::Rng& r, bool edge) {
    const uint32_t sign = r.chance(1, 2) ? 0x80000000u : 0u;
    const uint32_t pick = edge ? static_cast<uint32_t>(r.below(10)) : 9u;
    switch (pick) {
        case 0: return sign;                                                            // +-0
        case 1: return sign | static_cast<uint32_t>(r.range(1, 0x007FFFFFu));          // subnormal
        case 2: return sign | 0x00800000u | (r.next_u32() & 0xFFFFu);                  // tiny normal
        case 3: return sign | 0x7F000000u | (r.next_u32() & 0x7FFFFFu);                // huge (exp 254)
        case 4: return sign | 0x7F7FFFFFu;                                              // FLT_MAX
        case 5: return sign | 0x7F800000u;                                              // inf
        case 6: return sign | 0x7FC00000u | (r.next_u32() & 0x3FFFFFu);                // qNaN + payload
        default: {
            const uint32_t e = static_cast<uint32_t>(r.range(103, 151));                // |x| ~ 2^-24 .. 2^24
            return sign | (e << 23) | (r.next_u32() & 0x7FFFFFu);
        }
    }
}

uint16_t gen_bf16(prop::Rng& r, bool edge) {
    if (edge && r.chance(1, 4)) {
        const uint16_t sign = r.chance(1, 2) ? 0x8000u : 0u;
        switch (r.below(4)) {
            case 0: return static_cast<uint16_t>(sign | r.range(1, 0x7F));              // bf16 subnormal
            case 1: return static_cast<uint16_t>(sign | 0x7F7Fu);                       // bf16 max
            case 2: return static_cast<uint16_t>(sign | 0x7FC0u | (r.next_u32() & 0x3Fu));  // NaN payload
            default: return sign;                                                       // +-0
        }
    }
    return f2bf(bits_f32(gen_f32(r, edge)));
}

void gen_inputs(prop::Rng& r, uint32_t op, uint64_t count, uint32_t mode, std::vector<uint8_t> in[2]) {
    const uint32_t elem = op_elem(op);
    in[0].assign(count * elem, 0);
    in[1].assign(count * elem, 0);
    for (uint64_t i = 0; i < count; ++i) {
        if (elem == 4) {
            const uint32_t a = gen_f32(r, mode == 1);
            uint32_t       b = gen_f32(r, mode == 1);
            if (mode == 2 || mode == 3) {
                b = a ^ 0x80000000u;
                if (mode == 2 && (a & 0x7FFFFFFFu) > 4u && (a & 0x7F800000u) != 0x7F800000u) {
                    b = static_cast<uint32_t>(b + r.below(5) - 2u);  // -a +- up to 2 ulp (finite, nonzero)
                }
            }
            std::memcpy(&in[0][i * 4], &a, 4);
            std::memcpy(&in[1][i * 4], &b, 4);
        } else {
            const uint16_t a = gen_bf16(r, mode == 1);
            uint16_t       b = gen_bf16(r, mode == 1);
            if (mode == 2 || mode == 3) {
                b = static_cast<uint16_t>(a ^ 0x8000u);
                if (mode == 2 && (a & 0x7FFFu) > 4u && (a & 0x7F80u) != 0x7F80u) {
                    b = static_cast<uint16_t>(b + r.below(5) - 2u);
                }
            }
            std::memcpy(&in[0][i * 2], &a, 2);
            std::memcpy(&in[1][i * 2], &b, 2);
        }
    }
}

// Host reference of rank0 (+) rank1; returns an explanation on mismatch.
bool check_reference(uint32_t op, uint64_t count, const std::vector<uint8_t> in[2], const std::vector<uint8_t>& out,
                     std::string* why) {
    if (op == roce::kRoceOpGatherBF16) {
        const size_t bytes = static_cast<size_t>(count) * 2;
        if (bytes == 0) return out.empty();
        if (out.size() != 2 * bytes || std::memcmp(out.data(), in[0].data(), bytes) != 0 ||
            std::memcmp(out.data() + bytes, in[1].data(), bytes) != 0) {
            if (why) *why = "all_gather output != [rank0 input | rank1 input]";
            return false;
        }
        return true;
    }
    for (uint64_t i = 0; i < count; ++i) {
        if (op == roce::kRoceOpSumF32) {
            uint32_t a, b, o;
            std::memcpy(&a, &in[0][i * 4], 4);
            std::memcpy(&b, &in[1][i * 4], 4);
            std::memcpy(&o, &out[i * 4], 4);
            const uint32_t ref = f32_bits(bits_f32(a) + bits_f32(b));
            const bool     ok  = f32_nan(ref) ? f32_nan(o) : (o == ref);
            if (!ok) {
                if (why) {
                    char buf[160];
                    std::snprintf(buf, sizeof(buf), "f32 elem %llu: %08x + %08x -> got %08x, ref %08x",
                                  static_cast<unsigned long long>(i), a, b, o, ref);
                    *why = buf;
                }
                return false;
            }
        } else {
            uint16_t a, b, o;
            std::memcpy(&a, &in[0][i * 2], 2);
            std::memcpy(&b, &in[1][i * 2], 2);
            std::memcpy(&o, &out[i * 2], 2);
            const uint16_t ref = f2bf(bf2f(a) + bf2f(b));
            const bool     ok  = bf16_nan(ref) ? bf16_nan(o) : (o == ref);
            if (!ok) {
                if (why) {
                    char buf[160];
                    std::snprintf(buf, sizeof(buf), "bf16 elem %llu: %04x + %04x -> got %04x, ref %04x",
                                  static_cast<unsigned long long>(i), static_cast<unsigned>(a),
                                  static_cast<unsigned>(b), static_cast<unsigned>(o), static_cast<unsigned>(ref));
                    *why = buf;
                }
                return false;
            }
        }
    }
    return true;
}

// ---------------------------------------------------------------------------------------------------------------------
// Fabric: a loopback rank-0 / rank-1 pair on one device
// ---------------------------------------------------------------------------------------------------------------------
struct Endpoint {
    std::unique_ptr<RoceCollective> comm;
    std::unique_ptr<CudaStream>     stream;
    CudaBuffer                      a, b, c;  // device scratch
};

struct Fabric {
    Endpoint ep[2];
    uint64_t scratch = 0;
};

RoceConfig loop_cfg(int rank, const std::string& addr, uint16_t port) {
    RoceConfig cfg;
    cfg.rank        = rank;
    cfg.world_size  = 2;
    cfg.master_addr = addr;
    cfg.master_port = port;
    cfg.loopback    = true;
    return cfg;
}

bool make_fabric(CudaDevice& dev, uint16_t port, uint64_t staging, uint64_t scratch, Fabric* f) {
    roce::RoceOptions o;
    o.staging_bytes      = staging;
    o.connect_timeout_ms = 30000;
    o.op_timeout_ms      = 30000;
    f->scratch           = scratch;
    Status st[2];
    on_both([&](int r) {
        Endpoint& e = f->ep[r];
        st[r] = RoceCollective::create(loop_cfg(r, "prop-collective-roce", port), o, &e.comm);
        if (st[r].ok()) st[r] = CudaStream::create(dev, &e.stream);
        if (st[r].ok()) st[r] = dev.alloc_device(scratch, 256, &e.a);
        if (st[r].ok()) st[r] = dev.alloc_device(scratch, 256, &e.b);
        if (st[r].ok()) st[r] = dev.alloc_device(scratch, 256, &e.c);
    });
    for (int r = 0; r < 2; ++r) {
        if (!st[r].ok()) {
            std::fprintf(stderr, "make_fabric(port %u, rank %d): %s\n", static_cast<unsigned>(port), r,
                         st[r].message.c_str());
            return false;
        }
    }
    if (!f->ep[0].comm->gpu_ready() || !f->ep[1].comm->gpu_ready()) {
        std::fprintf(stderr, "make_fabric: staging is not GPU-mapped\n");
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------------------------------------------------
// Property 1: collective parity
// ---------------------------------------------------------------------------------------------------------------------
struct CollTrial {
    uint32_t             op       = roce::kRoceOpSumF32;
    uint64_t             count    = 0;
    bool                 in_place = false;
    uint32_t             mode     = 0;
    uint64_t             off_in   = 0;  // byte offsets (element multiples)
    uint64_t             off_out  = 0;
    std::vector<uint8_t> in[2];
};

std::string show_trial(const CollTrial& t) {
    char buf[200];
    std::snprintf(buf, sizeof(buf), "op=%s count=%llu in_place=%d mode=%u off_in=%llu off_out=%llu", op_name(t.op),
                  static_cast<unsigned long long>(t.count), t.in_place ? 1 : 0, t.mode,
                  static_cast<unsigned long long>(t.off_in), static_cast<unsigned long long>(t.off_out));
    return buf;
}

CollTrial gen_trial(prop::Rng& r, const std::vector<uint64_t>& counts, uint64_t random_max) {
    CollTrial      t;
    const uint32_t ops[3] = {roce::kRoceOpSumF32, roce::kRoceOpSumBF16, roce::kRoceOpGatherBF16};
    t.op                  = ops[r.below(3)];
    t.count               = r.chance(3, 4) ? r.pick(counts) : prop::log_uniform_u64(r, random_max);
    if (t.count >= kMiB && !r.chance(1, 4)) t.count = r.pick(counts) % kMiB;  // keep 1M-element trials rare
    t.in_place = r.chance(1, 2);
    t.mode     = static_cast<uint32_t>(r.below(4));
    const uint64_t elem = op_elem(t.op);
    t.off_in  = r.chance(1, 3) ? r.below(9) * elem : 0;
    t.off_out = r.chance(1, 3) ? r.below(9) * elem : 0;
    gen_inputs(r, t.op, t.count, t.mode, t.in);
    return t;
}

bool run_trial(Fabric& f, const CollTrial& t, std::string* why) {
    const uint64_t       elem      = op_elem(t.op);
    const uint64_t       bytes     = t.count * elem;
    const uint64_t       out_bytes = (t.op == roce::kRoceOpGatherBF16) ? 2 * bytes : bytes;
    std::vector<uint8_t> out[2], send_after[2];
    Status               st[2];
    on_both([&](int r) {
        Endpoint&        e    = f.ep[r];
        const BufferView outv = e.b.view(t.off_out, out_bytes);
        BufferView       sendv;
        if (t.in_place) {
            sendv = (t.op == roce::kRoceOpGatherBF16) ? outv.slice(static_cast<uint64_t>(r) * bytes, bytes) : outv;
        } else {
            sendv = e.a.view(t.off_in, bytes);
        }
        out[r].assign(out_bytes, 0);
        send_after[r].assign(bytes, 0);
        Status s = e.stream->memset_async(e.b.view(), 0xCD, f.scratch);  // poison the output region
        if (s.ok()) s = e.stream->copy_h2d_async(sendv, t.in[r].data(), bytes);
        if (s.ok()) {
            if (t.op == roce::kRoceOpGatherBF16) {
                s = e.comm->all_gather_bf16(sendv, outv, t.count, *e.stream);
            } else {
                s = e.comm->all_reduce(sendv, outv, t.count, t.op == roce::kRoceOpSumF32 ? DType::F32 : DType::BF16,
                                       *e.stream);
            }
        }
        if (s.ok()) s = e.stream->copy_d2h_async(out[r].data(), outv, out_bytes);
        if (s.ok() && !t.in_place) s = e.stream->copy_d2h_async(send_after[r].data(), sendv, bytes);
        if (s.ok()) s = e.stream->synchronize();
        st[r] = s;
    });
    for (int r = 0; r < 2; ++r) {
        if (!st[r].ok()) {
            if (why) *why = "rank " + std::to_string(r) + ": " + st[r].message;
            return false;
        }
    }
    if (out[0] != out[1]) {
        if (why) *why = "rank 0 and rank 1 outputs differ (bitwise)";
        return false;
    }
    if (!t.in_place && (send_after[0] != t.in[0] || send_after[1] != t.in[1])) {
        if (why) *why = "out-of-place send buffer was modified";
        return false;
    }
    return check_reference(t.op, t.count, t.in, out[0], why);
}

bool prop_parity(Fabric& f, const prop::Config& cfg, const char* name, const std::vector<uint64_t>& counts,
                 uint64_t random_max) {
    return prop::check<CollTrial>(
        name, cfg, [&](prop::Rng& r) { return gen_trial(r, counts, random_max); },
        [&](const CollTrial& t, std::string* why) { return run_trial(f, t, why); },
        [](const CollTrial& t) { return show_trial(t); });
}

// Deterministic sweep: every listed count x {f32, bf16, gather} x {in-place, out-of-place} runs at least once
// (the randomized property above samples the same space but may skip the 1M-element shapes for a given seed).
bool prop_fixed_shapes(Fabric& f, uint64_t seed, const char* name, const std::vector<uint64_t>& counts) {
    const uint32_t ops[3] = {roce::kRoceOpSumF32, roce::kRoceOpSumBF16, roce::kRoceOpGatherBF16};
    uint32_t       idx    = 0;
    for (const uint64_t n : counts) {
        for (const uint32_t op : ops) {
            for (int in_place = 0; in_place < 2; ++in_place, ++idx) {
                prop::Rng rng(prop::trial_seed(seed, idx));
                CollTrial t;
                t.op       = op;
                t.count    = n;
                t.in_place = in_place != 0;
                t.mode     = idx % 4;
                t.off_in   = (idx % 3 == 1) ? op_elem(op) : 0;  // mix vector and scalar paths
                t.off_out  = (idx % 5 == 2) ? 3 * op_elem(op) : 0;
                gen_inputs(rng, t.op, t.count, t.mode, t.in);
                std::string why;
                if (!run_trial(f, t, &why)) {
                    std::fprintf(stderr, "[PROP FAIL] %s\n  input  : %s\n  reason : %s\n", name, show_trial(t).c_str(),
                                 why.c_str());
                    return false;
                }
            }
        }
    }
    std::printf("[prop] PASS %s (%u fixed shapes)\n", name, idx);
    return true;
}

// ---------------------------------------------------------------------------------------------------------------------
// Property 2: CUDA graph capture & replay
// ---------------------------------------------------------------------------------------------------------------------
struct GraphRun {
    std::vector<std::vector<uint8_t>> graph_out, eager_out;
    std::vector<uint8_t>              burst_out;
    uint64_t                          burst_delta = 0;
    std::string                       error;
};

#define GR_CUDA(expr)                                                                                  \
    do {                                                                                               \
        const cudaError_t e__ = (expr);                                                                \
        if (e__ != cudaSuccess) {                                                                      \
            run->error = std::string(#expr) + ": " + cudaGetErrorString(e__);                          \
            return;                                                                                    \
        }                                                                                              \
    } while (0)
#define GR_OK(expr)                                                                                    \
    do {                                                                                               \
        const Status s__ = (expr);                                                                     \
        if (!s__.ok()) {                                                                               \
            run->error = std::string(#expr) + ": " + s__.message;                                      \
            return;                                                                                    \
        }                                                                                              \
    } while (0)

void graph_rank(Fabric& f, int r, uint32_t op, uint64_t count, uint32_t replays, uint32_t burst, uint64_t seed,
                GraphRun* run) {
    Endpoint&          e     = f.ep[r];
    const cudaStream_t cs    = static_cast<cudaStream_t>(e.stream->raw_stream());
    const DType        dt    = op == roce::kRoceOpSumF32 ? DType::F32 : DType::BF16;
    const uint64_t     bytes = count * op_elem(op);
    const BufferView   input = e.a.view(0, bytes);
    const BufferView   eager = e.a.view(f.scratch / 2, bytes);
    const BufferView   work  = e.b.view(0, bytes);
    const BufferView   gout  = e.c.view(0, bytes);

    // Eager warm-up (module load) before capture.
    std::vector<uint8_t> zeros(bytes, 0);
    GR_OK(e.stream->copy_h2d_async(work, zeros.data(), bytes));
    GR_OK(e.comm->all_reduce(work, work, count, dt, *e.stream));
    GR_OK(e.stream->synchronize());
    GR_OK(e.comm->barrier());  // keep 1-GPU stream capture separate from peer's warmup kernel

    cudaGraph_t     graph = nullptr;
    cudaGraphExec_t exec  = nullptr;
    GR_CUDA(cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal));
    cudaError_t ce = cudaMemcpyAsync(work.dev_ptr(), input.dev_ptr(), bytes, cudaMemcpyDeviceToDevice, cs);
    Status      cst = (ce == cudaSuccess) ? e.comm->all_reduce(work, work, count, dt, *e.stream)
                                          : Status::Err(ErrorCode::CudaError, cudaGetErrorString(ce));
    if (cst.ok()) {
        ce = cudaMemcpyAsync(gout.dev_ptr(), work.dev_ptr(), bytes, cudaMemcpyDeviceToDevice, cs);
        if (ce != cudaSuccess) cst = Status::Err(ErrorCode::CudaError, cudaGetErrorString(ce));
    }
    const cudaError_t end_e = cudaStreamEndCapture(cs, &graph);  // always end the capture
    if (!cst.ok() || end_e != cudaSuccess || graph == nullptr) {
        if (graph != nullptr) (void)cudaGraphDestroy(graph);
        run->error = "capture failed: " + (cst.ok() ? std::string(cudaGetErrorString(end_e)) : cst.message);
        return;
    }
    ce = cudaGraphInstantiate(&exec, graph, 0ULL);
    (void)cudaGraphDestroy(graph);
    if (ce != cudaSuccess) {
        run->error = std::string("cudaGraphInstantiate: ") + cudaGetErrorString(ce);
        return;
    }
    GR_OK(e.comm->barrier());  // neither rank calls cudaGraphInstantiate/Destroy while peer launches spinning kernel

    std::vector<uint8_t> in[2];
    run->graph_out.assign(replays, {});
    run->eager_out.assign(replays, {});
    for (uint32_t k = 0; k < replays; ++k) {
        prop::Rng rng(prop::trial_seed(seed, k));
        gen_inputs(rng, op, count, static_cast<uint32_t>(k % 4), in);  // identical on both ranks
        run->graph_out[k].assign(bytes, 0);
        run->eager_out[k].assign(bytes, 0);
        GR_OK(e.stream->copy_h2d_async(input, in[r].data(), bytes));
        GR_CUDA(cudaGraphLaunch(exec, cs));
        GR_CUDA(cudaMemcpyAsync(eager.dev_ptr(), input.dev_ptr(), bytes, cudaMemcpyDeviceToDevice, cs));
        GR_OK(e.comm->all_reduce(eager, eager, count, dt, *e.stream));
        GR_OK(e.stream->copy_d2h_async(run->graph_out[k].data(), gout, bytes));
        GR_OK(e.stream->copy_d2h_async(run->eager_out[k].data(), eager, bytes));
        GR_OK(e.stream->synchronize());
    }
    // Burst: the input of the last replay stays in place; replay without any host sync in between.
    const uint64_t seq0 = e.comm->completed_seq();
    for (uint32_t i = 0; i < burst; ++i) GR_CUDA(cudaGraphLaunch(exec, cs));
    GR_OK(e.stream->synchronize());
    run->burst_delta = e.comm->completed_seq() - seq0;
    run->burst_out.assign(bytes, 0);
    GR_OK(e.stream->copy_d2h_async(run->burst_out.data(), gout, bytes));
    GR_OK(e.stream->synchronize());
    GR_OK(e.comm->barrier());  // drain peer's burst graph before synchronous cudaGraphExecDestroy
    (void)cudaGraphExecDestroy(exec);
}

bool prop_graph(Fabric& f, const prop::Config& cfg) {
    bool ok = true;
    const uint64_t slot = f.ep[0].comm->slot_bytes();
    struct Case {
        uint32_t op;
        uint64_t count;
    };
    // 2.5 / 2.4 slots per call: the third chunk of each call is partial and lands in alternating slots.
    const Case cases[] = {{roce::kRoceOpSumF32, (slot / 4) * 2 + 1234}, {roce::kRoceOpSumBF16, (slot / 2) * 2 + 999},
                          {roce::kRoceOpSumF32, 3}};
    constexpr uint32_t kReplays = 64;
    constexpr uint32_t kBurst   = 1000;
    for (const Case& c : cases) {
        const uint64_t seed = prop::trial_seed(cfg.seed, 0x6A6Au + c.count);
        GraphRun       run[2];
        on_both([&](int r) { graph_rank(f, r, c.op, c.count, kReplays, kBurst, seed, &run[r]); });
        std::string why;
        for (int r = 0; r < 2 && why.empty(); ++r) {
            if (!run[r].error.empty()) why = "rank " + std::to_string(r) + ": " + run[r].error;
        }
        std::vector<uint8_t> in[2];
        for (uint32_t k = 0; k < kReplays && why.empty(); ++k) {
            prop::Rng rng(prop::trial_seed(seed, k));
            gen_inputs(rng, c.op, c.count, static_cast<uint32_t>(k % 4), in);
            if (run[0].graph_out[k] != run[0].eager_out[k] || run[1].graph_out[k] != run[1].eager_out[k]) {
                why = "replay " + std::to_string(k) + ": graph output != eager output";
            } else if (run[0].graph_out[k] != run[1].graph_out[k]) {
                why = "replay " + std::to_string(k) + ": rank 0 != rank 1";
            } else if (!check_reference(c.op, c.count, in, run[0].graph_out[k], &why)) {
                why = "replay " + std::to_string(k) + ": " + why;
            }
        }
        const uint64_t chunk_elems = slot / op_elem(c.op);
        const uint64_t chunks      = (c.count + chunk_elems - 1) / chunk_elems;
        if (why.empty()) {
            if (run[0].burst_out != run[1].burst_out || !check_reference(c.op, c.count, in, run[0].burst_out, &why)) {
                why = "burst replay output wrong" + (why.empty() ? std::string() : ": " + why);
            } else if (run[0].burst_delta != kBurst * chunks || run[1].burst_delta != kBurst * chunks) {
                why = "burst seq delta " + std::to_string(run[0].burst_delta) + " / " +
                      std::to_string(run[1].burst_delta) + ", expected " + std::to_string(kBurst * chunks);
            }
        }
        if (!why.empty()) {
            std::fprintf(stderr, "[PROP FAIL] graph replay op=%s count=%llu: %s (seed %s)\n", op_name(c.op),
                         static_cast<unsigned long long>(c.count), why.c_str(), prop::hex64(cfg.seed).c_str());
            ok = false;
        } else {
            std::printf("[prop] PASS graph replay op=%s count=%llu chunks=%llu (%u mutating replays + %u burst)\n",
                        op_name(c.op), static_cast<unsigned long long>(c.count),
                        static_cast<unsigned long long>(chunks), kReplays, kBurst);
        }
    }
    return ok;
}

// ---------------------------------------------------------------------------------------------------------------------
// Property 3: broadcast & barrier
// ---------------------------------------------------------------------------------------------------------------------
struct BcastTrial {
    uint64_t             bytes = 0;
    int                  root  = 0;
    bool                 iface = false;  // true: CollectiveBackend::broadcast_bytes (root 0)
    std::vector<uint8_t> payload;
};

bool prop_broadcast(Fabric& f, const prop::Config& cfg) {
    return prop::check<BcastTrial>(
        "broadcast_bytes / broadcast_from + barrier (0 .. 1 MiB)", cfg,
        [](prop::Rng& r) {
            BcastTrial t;
            t.bytes = r.chance(1, 4) ? r.pick(std::vector<uint64_t>{0, 1, 17, 4096, 4097, kMiB})
                                     : prop::log_uniform_u64(r, kMiB);
            t.iface = r.chance(1, 3);
            t.root  = t.iface ? 0 : static_cast<int>(r.below(2));
            t.payload = r.bytes(static_cast<size_t>(t.bytes));
            return t;
        },
        [&](const BcastTrial& t, std::string* why) {
            std::vector<uint8_t> buf[2];
            Status               st[2];
            on_both([&](int r) {
                buf[r] = (r == t.root) ? t.payload : std::vector<uint8_t>(t.payload.size(), 0x3C);
                void* p = buf[r].empty() ? nullptr : buf[r].data();
                Status s = t.iface ? static_cast<CollectiveBackend&>(*f.ep[r].comm).broadcast_bytes(p, t.bytes)
                                   : f.ep[r].comm->broadcast_from(p, t.bytes, t.root);
                if (s.ok()) s = f.ep[r].comm->barrier();
                st[r] = s;
            });
            for (int r = 0; r < 2; ++r) {
                if (!st[r].ok()) {
                    *why = "rank " + std::to_string(r) + ": " + st[r].message;
                    return false;
                }
            }
            if (buf[0] != t.payload || buf[1] != t.payload) {
                *why = "payload mismatch after broadcast";
                return false;
            }
            return true;
        },
        [](const BcastTrial& t) {
            return "bytes=" + std::to_string(t.bytes) + " root=" + std::to_string(t.root) + " iface=" +
                   std::to_string(t.iface ? 1 : 0);
        });
}

// ---------------------------------------------------------------------------------------------------------------------
// Property 4: partial overlap rejected vs disjoint/adjacent slices accepted (regression for adjacent vs overlap span)
// ---------------------------------------------------------------------------------------------------------------------
struct OverlapTrial {
    uint64_t s_off   = 0;
    uint64_t d_off   = 0;
    uint64_t count   = 0;
    bool     is_f32  = false;
    bool     overlap = false;
};

bool prop_slice_overlap(Fabric& f, const prop::Config& cfg) {
    return prop::check<OverlapTrial>(
        "partial overlap vs disjoint/adjacent slice detection", cfg,
        [](prop::Rng& r) {
            OverlapTrial t;
            t.is_f32            = r.chance(1, 2);
            const uint64_t esz  = t.is_f32 ? 4ULL : 2ULL;
            t.count             = 4ULL + r.below(250ULL) * 2ULL;  // even >= 4 so span is 4B-aligned & >= 8B
            const uint64_t span = t.count * esz;
            t.s_off             = r.below(256ULL) * 4ULL;
            if (r.chance(1, 2)) {
                const uint64_t max_step = std::max<uint64_t>(1ULL, (span - 4ULL) / 4ULL);
                const uint64_t step     = (1ULL + r.below(max_step)) * 4ULL;
                t.d_off   = t.s_off + (step < span ? step : 4ULL);
                t.overlap = true;
            } else {
                t.d_off   = t.s_off + span + (r.chance(1, 2) ? 0ULL : (r.below(64ULL) * 4ULL));
                t.overlap = false;
            }
            return t;
        },
        [&](const OverlapTrial& t, std::string* why) {
            const DType    dt   = t.is_f32 ? DType::F32 : DType::BF16;
            const uint64_t esz  = t.is_f32 ? 4ULL : 2ULL;
            const uint64_t span = t.count * esz;
            if (t.overlap) {
                BufferView fake;
                fake.size     = 64 * kKiB;
                fake.dev_addr = 0x100000;
                const Status st = f.ep[0].comm->all_reduce(fake.slice(t.s_off, span), fake.slice(t.d_off, span),
                                                           t.count, dt, *f.ep[0].stream);
                if (st.code != ErrorCode::InvalidArgument) {
                    *why = "expected InvalidArgument on partial overlap, got " + std::to_string(static_cast<int>(st.code));
                    return false;
                }
                return true;
            }
            Status st[2];
            on_both([&](int r) {
                const BufferView sv = f.ep[r].a.view().slice(t.s_off, span);
                const BufferView dv = f.ep[r].a.view().slice(t.d_off, span);
                st[r] = f.ep[r].comm->all_reduce(sv, dv, t.count, dt, *f.ep[r].stream);
                if (st[r].ok()) st[r] = f.ep[r].stream->synchronize();
            });
            for (int r = 0; r < 2; ++r) {
                if (!st[r].ok()) {
                    *why = "rank " + std::to_string(r) + " adjacent/disjoint failed: " + st[r].message;
                    return false;
                }
            }
            return true;
        },
        [](const OverlapTrial& t) {
            return "s_off=" + std::to_string(t.s_off) + " d_off=" + std::to_string(t.d_off) + " count=" +
                   std::to_string(t.count) + " ov=" + std::to_string(t.overlap ? 1 : 0);
        });
}

// ---------------------------------------------------------------------------------------------------------------------
// --bench-tp2
// ---------------------------------------------------------------------------------------------------------------------
struct LatStats {
    double median_us = 0, mean_us = 0, p99_us = 0, min_us = 0;
};

LatStats summarize(std::vector<double> v) {
    LatStats s;
    if (v.empty()) return s;
    std::sort(v.begin(), v.end());
    double sum = 0;
    for (const double x : v) sum += x;
    s.mean_us   = sum / static_cast<double>(v.size());
    s.median_us = v[v.size() / 2];
    s.p99_us    = v[std::min(v.size() - 1, (v.size() * 99) / 100)];
    s.min_us    = v.front();
    return s;
}

struct BenchArgs {
    int         rank        = 0;
    std::string master;
    uint16_t    port        = 0;
    std::string hcas;
    bool        loopback    = false;
    uint32_t    iters_small = 1000;
    uint32_t    iters_large = 100;
    uint64_t    staging     = 0;  // 0 = options_from_env()
};

double now_us() {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

void print_line(int rank, const char* mode, const char* label, uint64_t bytes, uint32_t iters, const LatStats& s) {
    const double algbw = (s.median_us > 0) ? static_cast<double>(bytes) / (s.median_us * 1e-6) / 1e9 : 0.0;
    const double busbw = algbw * 2.0 * (2 - 1) / 2;  // n = 2 ranks: busbw == algbw
    std::printf("BENCH_TP2 rank=%d mode=%s size=%s bytes=%llu iters=%u median_us=%.2f mean_us=%.2f p99_us=%.2f "
                "min_us=%.2f algbw_GBps=%.3f busbw_GBps=%.3f\n",
                rank, mode, label, static_cast<unsigned long long>(bytes), iters, s.median_us, s.mean_us, s.p99_us,
                s.min_us, algbw, busbw);
}

bool bench_rank(CudaDevice& dev, const BenchArgs& a, int rank) {
    RoceConfig cfg;
    cfg.rank        = rank;
    cfg.world_size  = 2;
    cfg.master_addr = a.master;
    cfg.master_port = a.port;
    cfg.hca_list    = a.loopback ? std::string("rocep1s0f0,roceP2p1s0f0") : a.hcas;
    cfg.loopback    = a.loopback;
    roce::RoceOptions opt = roce::options_from_env();
    if (a.staging != 0) opt.staging_bytes = a.staging;

    std::unique_ptr<RoceCollective> c;
    Status st = RoceCollective::create(cfg, opt, &c);
    if (!st.ok()) {
        std::fprintf(stderr, "BENCH_TP2 rank=%d create failed: %s\n", rank, st.message.c_str());
        return false;
    }
    std::string names;
    for (const std::string& n : c->hca_names()) names += (names.empty() ? "" : ",") + n;
    std::printf("BENCH_TP2_CONFIG rank=%d loopback=%d hcas=%s active_hcas=%u slot_bytes=%llu stripe=%d\n", rank,
                a.loopback ? 1 : 0, names.empty() ? "-" : names.c_str(), c->num_hcas(),
                static_cast<unsigned long long>(c->slot_bytes()), opt.stripe ? 1 : 0);

    std::unique_ptr<CudaStream> s;
    st = CudaStream::create(dev, &s);
    CudaBuffer buf;
    if (st.ok()) st = dev.alloc_device(16 * kMiB, 256, &buf);
    if (!st.ok()) {
        std::fprintf(stderr, "BENCH_TP2 rank=%d setup failed: %s\n", rank, st.message.c_str());
        return false;
    }
    const cudaStream_t cs = static_cast<cudaStream_t>(s->raw_stream());

    // Correctness gate over the full 16 MB: rank0 = 1.0, rank1 = 2.0 -> 3.0 everywhere.
    const uint64_t        n_max = 8 * kMiB;  // BF16 elements in 16 MiB
    std::vector<uint16_t> host(n_max, f2bf(static_cast<float>(rank + 1)));
    st = s->copy_h2d_async(buf.view(), host.data(), n_max * 2);
    if (st.ok()) st = c->all_reduce_bf16(buf.view(), n_max, *s);
    if (st.ok()) st = s->copy_d2h_async(host.data(), buf.view(), n_max * 2);
    if (st.ok()) st = s->synchronize();
    bool verify = st.ok();
    for (uint64_t i = 0; verify && i < n_max; ++i) verify = host[i] == f2bf(3.0f);
    if (st.ok()) st = s->memset_async(buf.view(), 0, 16 * kMiB);  // zeros stay zeros under repeated sums
    if (st.ok()) st = s->synchronize();
    if (!st.ok()) {
        std::fprintf(stderr, "BENCH_TP2 rank=%d verify failed: %s\n", rank, st.message.c_str());
        return false;
    }

    struct Size {
        uint64_t    elems;
        const char* label;
    };
    const Size sizes[] = {{2048, "4KB"}, {32768, "64KB"}, {524288, "1MB"}, {8388608, "16MB"}};
    LatStats   lat4k[2], lat16m[2];
    bool       ok = true;
    for (const Size& sz : sizes) {
        const uint64_t bytes = sz.elems * 2;
        const uint32_t iters = bytes <= 64 * kKiB ? a.iters_small : bytes <= kMiB ? std::max(a.iters_large, 200u)
                                                                                    : a.iters_large;
        const BufferView v = buf.view(0, bytes);
        for (int mode = 0; mode < 2 && ok; ++mode) {
            cudaGraphExec_t exec = nullptr;
            if (mode == 1) {
                cudaGraph_t g = nullptr;
                if (cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
                    ok = false;
                    break;
                }
                const Status      cst = c->all_reduce_bf16(v, sz.elems, *s);
                const cudaError_t ee  = cudaStreamEndCapture(cs, &g);
                if (!cst.ok() || ee != cudaSuccess || g == nullptr ||
                    cudaGraphInstantiate(&exec, g, 0ULL) != cudaSuccess) {
                    if (g != nullptr) (void)cudaGraphDestroy(g);
                    std::fprintf(stderr, "BENCH_TP2 rank=%d graph capture failed\n", rank);
                    ok = false;
                    break;
                }
                (void)cudaGraphDestroy(g);
            }
            auto one = [&]() -> bool {
                if (mode == 0) return c->all_reduce_bf16(v, sz.elems, *s).ok();
                return cudaGraphLaunch(exec, cs) == cudaSuccess;
            };
            for (int w = 0; w < 10 && ok; ++w) ok = one() && cudaStreamSynchronize(cs) == cudaSuccess;
            if (ok) ok = c->barrier().ok();  // align both ranks before timing
            std::vector<double> us;
            us.reserve(iters);
            for (uint32_t i = 0; i < iters && ok; ++i) {
                const double t0 = now_us();
                ok = one() && cudaStreamSynchronize(cs) == cudaSuccess;
                us.push_back(now_us() - t0);
            }
            if (exec != nullptr) (void)cudaGraphExecDestroy(exec);
            if (!ok) {
                std::fprintf(stderr, "BENCH_TP2 rank=%d %s %s failed (%s)\n", rank, mode ? "graph" : "eager",
                             sz.label, c->last_error().c_str());
                break;
            }
            const LatStats ls = summarize(us);
            print_line(rank, mode ? "graph" : "eager", sz.label, bytes, iters, ls);
            if (sz.elems == 2048) lat4k[mode] = ls;
            if (sz.elems == 8388608) lat16m[mode] = ls;
        }
        if (!ok) break;
    }
    auto gbps = [](const LatStats& l) { return l.median_us > 0 ? 16.0 * kMiB / (l.median_us * 1e-6) / 1e9 : 0.0; };
    std::printf("BENCH_TP2_SUMMARY rank=%d loopback=%d active_hcas=%u lat4k_eager_us=%.2f lat4k_graph_us=%.2f "
                "lat4k_eager_p99_us=%.2f lat16m_eager_ms=%.3f lat16m_graph_ms=%.3f bw16m_eager_GBps=%.3f "
                "bw16m_graph_GBps=%.3f verify=%s\n",
                rank, a.loopback ? 1 : 0, c->num_hcas(), lat4k[0].median_us, lat4k[1].median_us, lat4k[0].p99_us,
                lat16m[0].median_us / 1000.0, lat16m[1].median_us / 1000.0, gbps(lat16m[0]), gbps(lat16m[1]),
                verify ? "PASS" : "FAIL");
    if (ok) ok = c->barrier().ok();  // neither rank tears down while the other still benchmarks
    return ok && verify;
}

int run_bench(int argc, char** argv, int at) {
    if (at + 4 >= argc) {
        std::fprintf(stderr, "usage: %s --bench-tp2 <rank> <master_ip> <port> <hcas|loopback> [--loopback] "
                             "[--iters-small N] [--iters-large N] [--staging BYTES]\n", argv[0]);
        return 2;
    }
    BenchArgs a;
    a.rank   = std::atoi(argv[at + 1]);
    a.master = argv[at + 2];
    const long port = std::strtol(argv[at + 3], nullptr, 10);
    a.hcas   = argv[at + 4];
    a.loopback = a.hcas == "loopback";
    for (int i = at + 5; i < argc; ++i) {
        const std::string f = argv[i];
        if (f == "--loopback") {
            a.loopback = true;
        } else if (f == "--iters-small" && i + 1 < argc) {
            a.iters_small = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (f == "--iters-large" && i + 1 < argc) {
            a.iters_large = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (f == "--staging" && i + 1 < argc) {
            a.staging = std::strtoull(argv[++i], nullptr, 0);
        }
    }
    if ((a.rank != 0 && a.rank != 1) || port <= 0 || port > 65535 || a.iters_small == 0 || a.iters_large == 0) {
        std::fprintf(stderr, "--bench-tp2: invalid rank / port / iteration count\n");
        return 2;
    }
    a.port = static_cast<uint16_t>(port);

    std::unique_ptr<CudaDevice> dev;
    const Status                st = CudaDevice::create(&dev, 0);
    if (!st.ok() || dev == nullptr) {
        std::fprintf(stderr, "--bench-tp2: no CUDA device (%s)\n", st.message.c_str());
        return 77;
    }
    std::printf("BENCH_TP2_START rank=%d master=%s:%u hcas=%s loopback=%d iters_small=%u iters_large=%u\n", a.rank,
                a.master.c_str(), static_cast<unsigned>(a.port), a.hcas.c_str(), a.loopback ? 1 : 0, a.iters_small,
                a.iters_large);
    std::fflush(stdout);
    bool ok = true;
    if (a.loopback) {  // dry run: both ranks in this process
        bool r_ok[2] = {false, false};
        on_both([&](int r) { r_ok[r] = bench_rank(*dev, a, r); });
        ok = r_ok[0] && r_ok[1];
    } else {
        ok = bench_rank(*dev, a, a.rank);
    }
    std::printf("BENCH_TP2_END status=%s\n", ok ? "OK" : "FAIL");
    return ok ? 0 : 1;
}

} // namespace

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench-tp2") == 0) return run_bench(argc, argv, i);
    }
    const prop::Config cfg = prop::config_from_args(argc, argv, 60);
    prop::print_banner("prop_collective_roce", cfg);

    int               n_dev = 0;
    const cudaError_t pe    = cudaGetDeviceCount(&n_dev);
    if (pe != cudaSuccess || n_dev == 0) {
        std::printf("\nSKIP: no CUDA device (%s, %d devices)\n", pe != cudaSuccess ? cudaGetErrorString(pe) : "cudaSuccess",
                    n_dev);
        (void)cudaGetLastError();
        return 77;
    }
    std::unique_ptr<CudaDevice> dev;
    const Status                st = CudaDevice::create(&dev, 0);
    if (!st.ok() || dev == nullptr) {
        std::printf("\nSKIP: CudaDevice::create failed (%s)\n", st.message.c_str());
        (void)cudaGetLastError();
        return 77;
    }

    bool ok = true;
    {
        // Default geometry: 16 MiB staging (2 x 8 MiB slots); 1M f32 elements fit one chunk.
        Fabric big;
        if (!make_fabric(*dev, 41001, roce::kRoceDefaultStaging, 8 * kMiB + 4096, &big)) return 1;
        const std::vector<uint64_t> counts = {0, 1, 7, 127, 2048, 4096, 8193, 65536, 1048576};
        ok = prop_fixed_shapes(big, cfg.seed, "fixed shapes x ops x in/out-of-place (16 MiB staging)", counts) && ok;
        ok = prop_parity(big, cfg, "parity: rank0 == rank1 == FP32 reference (16 MiB staging)", counts, 200000) && ok;
        ok = prop_broadcast(big, cfg) && ok;
        ok = prop_slice_overlap(big, cfg) && ok;
    }
    {
        // Small geometry: 64 KiB staging (2 x 32 KiB slots) -> many chunks per call, both slots every call.
        Fabric small;
        if (!make_fabric(*dev, 41002, 64 * kKiB, 2 * kMiB, &small)) return 1;
        const uint64_t              f32_chunk = 32 * kKiB / 4, bf_chunk = 32 * kKiB / 2;
        const std::vector<uint64_t> counts = {f32_chunk - 1, f32_chunk,  f32_chunk + 1, 2 * f32_chunk + 1,
                                              bf_chunk - 1,  bf_chunk,   bf_chunk + 1,  65536,
                                              131072,        3 * bf_chunk + 7};
        prop::Config small_cfg = cfg;
        small_cfg.seed ^= 0x5A5A5A5A5A5AULL;
        ok = prop_fixed_shapes(small, small_cfg.seed, "fixed multi-chunk shapes (64 KiB staging)", counts) && ok;
        ok = prop_parity(small, small_cfg, "parity multi-chunk (64 KiB staging, 256 KiB collectives)", counts, 140000) &&
             ok;
        ok = prop_graph(small, cfg) && ok;
        for (int r = 0; r < 2; ++r) {
            if (!small.ep[r].comm->healthy()) {
                std::fprintf(stderr, "[PROP FAIL] rank %d unhealthy after suite: %s\n", r,
                             small.ep[r].comm->last_error().c_str());
                ok = false;
            }
        }
    }
    std::printf("\n%s\n", ok ? "ALL PROPERTIES PASS" : "PROPERTY FAILURES");
    return ok ? 0 : 1;
}
