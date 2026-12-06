// tests/common/test_cuda_runtime.cpp — unit tests for src/cuda/ (CudaDevice, CudaStream, graph pool, MemoryArena,
// OomGuard, CollectiveBackend::create_null).
//
// Sections 1-3 are pure host logic and always run (meminfo parsing, OOM budget arithmetic, graph-pool key
// handling, null collective argument checks). Section 4+ need a CudaDevice: in a real-CUDA build without a GPU
// they are skipped (exit code 77 after sections 1-3 passed); in the host-fallback build (macOS / CPU CI) the
// device is host memory and everything runs.

#include "cuda/cuda_internal.hpp"
#include "stator/collective.hpp"
#include "stator/cuda_ctx.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#if !defined(_WIN32)
#  include <stdlib.h>  // setenv / unsetenv
#endif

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

constexpr uint64_t kGiB = 1ULL << 30;

MemInfoSnapshot snap(uint64_t total, uint64_t avail) {
    MemInfoSnapshot s;
    s.mem_total_bytes = total;
    s.mem_available_bytes = avail;
    return s;
}

// ================================================================================================
// 1. OomGuard (pure)
// ================================================================================================
void test_meminfo_parse() {
    std::printf("[TEST 1] /proc/meminfo parsing...\n");
    const char* text =
        "MemTotal:       123456789 kB\n"
        "MemFree:          1000000 kB\n"
        "MemAvailable:    98765432 kB\n"
        "Buffers:            12345 kB\n"
        "SwapTotal:        8388604 kB\n"
        "SwapFree:         8000000 kB\n"
        "HugePages_Total:        0\n";
    MemInfoSnapshot s;
    CHECK_OK(detail::parse_meminfo_text(text, &s));
    CHECK(s.mem_total_bytes == 123456789ULL * 1024);
    CHECK(s.mem_available_bytes == 98765432ULL * 1024);
    CHECK(s.swap_total_bytes == 8388604ULL * 1024);
    CHECK(s.swap_free_bytes == 8000000ULL * 1024);

    // No trailing newline, extra whitespace, tabs.
    CHECK_OK(detail::parse_meminfo_text("MemTotal:\t 10 kB\nMemAvailable:   5 kB", &s));
    CHECK(s.mem_total_bytes == 10240 && s.mem_available_bytes == 5120);

    // Missing required keys / garbage / overflow are rejected, never mis-parsed.
    CHECK(detail::parse_meminfo_text("", &s).code == ErrorCode::FormatError);
    CHECK(detail::parse_meminfo_text("MemTotal: 10 kB\n", &s).code == ErrorCode::FormatError);
    CHECK(detail::parse_meminfo_text("MemAvailable: 10 kB\n", &s).code == ErrorCode::FormatError);
    CHECK(detail::parse_meminfo_text("MemTotal: abc kB\nMemAvailable: 1 kB\n", &s).code == ErrorCode::FormatError);
    CHECK(detail::parse_meminfo_text("MemTotal: 10 MB\nMemAvailable: 1 kB\n", &s).code == ErrorCode::FormatError);
    // 2^64 / 1024 kB overflows when scaled to bytes; digits beyond 2^64 overflow outright.
    CHECK(detail::parse_meminfo_text("MemTotal: 18014398509481985 kB\nMemAvailable: 1 kB\n", &s).code ==
          ErrorCode::FormatError);
    CHECK(detail::parse_meminfo_text("MemTotal: 99999999999999999999999 kB\nMemAvailable: 1 kB\n", &s).code ==
          ErrorCode::FormatError);
    // Largest representable kB value still parses exactly.
    CHECK_OK(detail::parse_meminfo_text("MemTotal: 18014398509481983 kB\nMemAvailable: 1 kB\n", &s));
    CHECK(s.mem_total_bytes == 18014398509481983ULL * 1024);
    CHECK(detail::parse_meminfo_text("MemTotal: 1 kB\nMemAvailable: 1 kB\n", nullptr).code == ErrorCode::InvalidArgument);
    std::printf("  -> PASS\n");
}

void test_budget_arithmetic() {
    std::printf("[TEST 2] OOM budget arithmetic, 10 GiB (earlyoom) vs 15 GiB floors...\n");
    CHECK(kOsReserveEarlyoomBytes == 10 * kGiB && kOsReserveNoEarlyoomBytes == 15 * kGiB);
    CHECK(detail::os_reserve_for(true) == 10 * kGiB && detail::os_reserve_for(false) == 15 * kGiB);

    // 12 GiB available: a 1 GiB request fits above the 10 GiB floor, but not above the 15 GiB floor.
    const MemInfoSnapshot s = snap(121 * kGiB, 12 * kGiB);
    CHECK(detail::budget_fits(s, 1 * kGiB, detail::os_reserve_for(true)));
    CHECK(!detail::budget_fits(s, 1 * kGiB, detail::os_reserve_for(false)));
    // Exact boundary: avail - reserve == request fits; one byte more does not.
    CHECK(detail::budget_fits(s, 2 * kGiB, 10 * kGiB));
    CHECK(!detail::budget_fits(s, 2 * kGiB + 1, 10 * kGiB));
    // Zero request still has to respect the reserve.
    CHECK(detail::budget_fits(s, 0, 12 * kGiB));
    CHECK(!detail::budget_fits(s, 0, 12 * kGiB + 1));

    // No wraparound at the 2^64 boundary, in any argument.
    CHECK(!detail::budget_fits(s, UINT64_MAX, 0));
    CHECK(!detail::budget_fits(s, 1, UINT64_MAX));
    CHECK(!detail::budget_fits(s, UINT64_MAX, UINT64_MAX));
    CHECK(!detail::budget_fits(s, UINT64_MAX - 5 * kGiB, 10 * kGiB));
    const MemInfoSnapshot huge = snap(UINT64_MAX, UINT64_MAX);
    CHECK(detail::budget_fits(huge, UINT64_MAX / 2, UINT64_MAX / 2));
    CHECK(detail::budget_fits(huge, UINT64_MAX / 2 + 1, UINT64_MAX / 2));      // MAX - (2^63) == 2^63 - 1 == reserve
    CHECK(!detail::budget_fits(huge, UINT64_MAX / 2 + 2, UINT64_MAX / 2));
    CHECK(!detail::budget_fits(snap(0, 0), 1, 0));

    // Error reporting: OutOfMemory naming the allocation.
    const Status bad = detail::check_budget_snapshot(s, 5 * kGiB, 10 * kGiB, "kv pool");
    CHECK(bad.code == ErrorCode::OutOfMemory && bad.message.find("kv pool") != std::string::npos);
    CHECK(detail::check_budget_snapshot(s, 1 * kGiB, 10 * kGiB, nullptr).ok());
    CHECK(detail::check_budget_snapshot(s, UINT64_MAX, 10 * kGiB, nullptr).code == ErrorCode::OutOfMemory);

    // KV budget: 0 => everything above the floor; otherwise capped by it.
    CHECK(detail::kv_budget_from_snapshot(s, 0, 10 * kGiB) == 2 * kGiB);
    CHECK(detail::kv_budget_from_snapshot(s, 1 * kGiB, 10 * kGiB) == 1 * kGiB);
    CHECK(detail::kv_budget_from_snapshot(s, 100 * kGiB, 10 * kGiB) == 2 * kGiB);
    CHECK(detail::kv_budget_from_snapshot(s, 0, 50 * kGiB) == 0);
    CHECK(detail::kv_budget_from_snapshot(s, UINT64_MAX, UINT64_MAX) == 0);

    // align_up_checked
    uint64_t v = 0;
    CHECK(detail::align_up_checked(1, 256, &v) && v == 256);
    CHECK(detail::align_up_checked(256, 256, &v) && v == 256);
    CHECK(detail::align_up_checked(0, 4096, &v) && v == 0);
    CHECK(!detail::align_up_checked(UINT64_MAX, 256, &v));
    CHECK(!detail::align_up_checked(UINT64_MAX - 254, 256, &v));
    CHECK(detail::align_up_checked(UINT64_MAX - 255, 256, &v) && v == UINT64_MAX - 255);
    CHECK(!detail::align_up_checked(1, 3, &v) && !detail::align_up_checked(1, 0, &v));
    std::printf("  -> PASS\n");
}

void test_earlyoom_and_live_meminfo() {
    std::printf("[TEST 3] earlyoom detection override + live meminfo...\n");
#if !defined(_WIN32)
    const char* prev = std::getenv("STATOR_EARLYOOM_ACTIVE");
    const std::string saved = prev ? prev : "";
    ::setenv("STATOR_EARLYOOM_ACTIVE", "1", 1);
    CHECK(OomGuard::is_earlyoom_active());
    CHECK(OomGuard::recommended_os_reserve_bytes() == 10 * kGiB);
    ::setenv("STATOR_EARLYOOM_ACTIVE", "0", 1);
    CHECK(!OomGuard::is_earlyoom_active());
    CHECK(OomGuard::recommended_os_reserve_bytes() == 15 * kGiB);
    if (prev) {
        ::setenv("STATOR_EARLYOOM_ACTIVE", saved.c_str(), 1);
    } else {
        ::unsetenv("STATOR_EARLYOOM_ACTIVE");
    }
#endif
    const uint64_t rec = OomGuard::recommended_os_reserve_bytes();
    CHECK(rec == 10 * kGiB || rec == 15 * kGiB);

    MemInfoSnapshot s;
    const Status st = OomGuard::read_meminfo(&s);
    if (st.ok()) {
        CHECK(s.mem_total_bytes > 0);
        CHECK(s.mem_available_bytes <= s.mem_total_bytes);
        // A trivially small request with a zero reserve must fit on any live host; an absurd one must not.
        CHECK_OK(OomGuard::check_budget(1, 0, "tiny"));
        CHECK(OomGuard::check_budget(UINT64_MAX, 0, "absurd").code == ErrorCode::OutOfMemory);
    } else {
        CHECK(st.code == ErrorCode::Unsupported || st.code == ErrorCode::IoError);
    }
    CHECK(OomGuard::read_meminfo(nullptr).code == ErrorCode::InvalidArgument);
    std::printf("  -> PASS\n");
}

// ================================================================================================
// 2. Graph pool + GraphKey (pure)
// ================================================================================================
void test_graph_pool_pure() {
    std::printf("[TEST 4] GraphKey / CudaGraphPoolImpl lookup, insert, replace, clear...\n");
    GraphKey a;
    GraphKey b = a;
    CHECK(a == b);
    b.rows = 8;
    CHECK(!(a == b));
    GraphKey c = a;
    c.spec_mode = 4;
    GraphKey d = a;
    d.flags = 1;
    GraphKey e = a;
    e.batch_bucket = 16;
    GraphKey f = a;
    f.step_kind = 2;
    const GraphKey keys[] = {a, b, c, d, e, f};
    GraphKeyHash h;
    for (size_t i = 0; i < 6; ++i) {
        for (size_t j = i + 1; j < 6; ++j) {
            CHECK(!(keys[i] == keys[j]));
            CHECK(h(keys[i]) != h(keys[j]));  // distinct keys must not collide on these small fields
        }
    }

    CudaGraphPoolImpl pool;
    CHECK(pool.size() == 0 && !pool.contains(a));
    int calls = 0;
    GraphEntry ea;
    ea.replay = [&calls]() { ++calls; return Status::Ok(); };
    pool.insert(a, std::move(ea));
    CHECK(pool.size() == 1 && pool.contains(a) && !pool.contains(b));

    GraphEntry got;
    CHECK(pool.lookup(a, &got) && got.replay);
    CHECK_OK(got.replay());
    CHECK(calls == 1);
    CHECK(!pool.lookup(b, &got));

    for (const GraphKey& k : keys) {
        GraphEntry e2;
        e2.replay = []() { return Status::Ok(); };
        pool.insert(k, std::move(e2));  // re-inserting `a` replaces, never duplicates
    }
    CHECK(pool.size() == 6);
    GraphEntry replaced;
    CHECK(pool.lookup(a, &replaced));
    CHECK_OK(replaced.replay());
    CHECK(calls == 1);  // the original replay was replaced

    pool.clear();
    CHECK(pool.size() == 0 && !pool.contains(a));
    pool.clear();  // idempotent
    std::printf("  -> PASS\n");
}

// ================================================================================================
// 3. Null collective
// ================================================================================================
void test_null_collective(CudaDevice* dev) {
    std::printf("[TEST 5] CollectiveBackend::create_null...\n");
    CHECK(CollectiveBackend::create_null(nullptr).code == ErrorCode::InvalidArgument);
    std::unique_ptr<CollectiveBackend> cb;
    CHECK_OK(CollectiveBackend::create_null(&cb));
    CHECK(cb != nullptr && cb->rank() == 0 && cb->world_size() == 1 && !cb->is_distributed());
    CHECK_OK(cb->barrier());
#if !defined(STATOR_HAS_NCCL)
    std::unique_ptr<CollectiveBackend> nccl;
    CHECK(CollectiveBackend::create_nccl(0, 2, &nccl).code == ErrorCode::Unsupported);
#endif
    if (dev == nullptr) {
        std::printf("  -> PASS (host checks only; no device)\n");
        return;
    }
    std::unique_ptr<CudaStream> stream;
    CHECK_OK(CudaStream::create(*dev, &stream));
    CudaBuffer buf;
    CHECK_OK(dev->alloc_device(4096, 256, &buf));
    const BufferView v = buf.view();
    CHECK_OK(cb->all_reduce_bf16(v, 2048, *stream));      // exactly fits (2 B/elem)
    CHECK_OK(cb->all_reduce_f32(v, 1024, *stream));       // exactly fits (4 B/elem)
    CHECK_OK(cb->all_reduce_bf16(v, 0, *stream));         // zero-count is a no-op
    CHECK(cb->all_reduce_bf16(v, 2049, *stream).code == ErrorCode::InvalidArgument);
    CHECK(cb->all_reduce_f32(v, 1025, *stream).code == ErrorCode::InvalidArgument);
    CHECK(cb->all_reduce_f32(v, SIZE_MAX, *stream).code == ErrorCode::InvalidArgument);  // no overflow
    CHECK(cb->all_reduce_f32(BufferView{}, 1, *stream).code == ErrorCode::InvalidArgument);

    // all_gather over one rank == copy send -> recv.
    CudaBuffer recv;
    CHECK_OK(dev->alloc_device(4096, 256, &recv));
    std::vector<uint8_t> src(1000), out(1000, 0);
    for (size_t i = 0; i < src.size(); ++i) src[i] = static_cast<uint8_t>(i * 13 + 1);
    CHECK_OK(stream->copy_h2d_async(buf.view(), src.data(), src.size()));
    CHECK_OK(cb->all_gather_bf16(buf.view(), recv.view(), 500, *stream));
    CHECK_OK(stream->copy_d2h_async(out.data(), recv.view(), out.size()));
    CHECK_OK(stream->synchronize());
    CHECK(out == src);
    CHECK(cb->all_gather_bf16(buf.view(), recv.view(), 2049, *stream).code == ErrorCode::InvalidArgument);
    std::printf("  -> PASS\n");
}

// ================================================================================================
// 4. Device, buffers, stream
// ================================================================================================
std::vector<uint8_t> read_back(CudaStream& s, const BufferView& v, uint64_t n) {
    std::vector<uint8_t> out(static_cast<size_t>(n), 0);
    CHECK_OK(s.copy_d2h_async(out.data(), v, n));
    CHECK_OK(s.synchronize());
    return out;
}

void test_device_and_allocations(CudaDevice& dev) {
    std::printf("[TEST 6] CudaDevice capabilities + allocation kinds...\n");
    const DeviceCapabilities& c = dev.caps();
    CHECK(!c.name.empty());
    CHECK(c.device_id == 0);
    CHECK(c.os_reserve_bytes == 10 * kGiB || c.os_reserve_bytes == 15 * kGiB);
    CHECK(c.os_reserve_bytes == (c.earlyoom_active ? 10 * kGiB : 15 * kGiB));
    CHECK(c.supports_tcgen05 == false || c.arch_tier == ArchTier::Sm100a);  // never true on SM121a
    if (c.arch_tier == ArchTier::Sm121a) CHECK(!c.supports_tcgen05);
    CHECK(dev.cublaslt_handle() != nullptr || !STATOR_HAS_CUBLASLT);

    const uint64_t before = dev.current_allocated_bytes();
    {
        CudaBuffer d, m, p, u;
        CHECK_OK(dev.alloc_device(1000, 0, &d));
        CHECK(d.valid() && d.size == 1000 && d.kind == MemKind::Device && d.dev_addr % 256 == 0);
        CHECK_OK(dev.alloc_device(1 << 20, 4096, &m));
        CHECK(m.dev_addr % 4096 == 0);
        CHECK_OK(dev.alloc_device(100, 65536, &p));  // alignment above the allocator's natural 256 B
        CHECK(p.dev_addr % 65536 == 0 && p.size == 100);
        CHECK_OK(dev.alloc_unwired_host(5000, &u));
        CHECK(u.kind == MemKind::UnwiredHost && u.host_ptr != nullptr && u.dev_addr != 0);
        CHECK(reinterpret_cast<uintptr_t>(u.host_ptr) % 16384 == 0);
        CHECK(dev.current_allocated_bytes() >= before + 1000 + (1 << 20) + 100 + 5000);

        CudaBuffer mg, pin;
        CHECK_OK(dev.alloc_managed(8192, 256, &mg));
        CHECK(mg.kind == MemKind::Managed && mg.host_ptr != nullptr);
        CHECK_OK(dev.alloc_pinned_mapped(8192, &pin));
        CHECK(pin.kind == MemKind::PinnedHost && pin.host_ptr != nullptr && pin.dev_addr != 0);
        std::memset(pin.host_ptr, 0x5A, 8192);  // host-visible
        CHECK(static_cast<uint8_t*>(pin.host_ptr)[8191] == 0x5A);

        // Shared ownership: a copy keeps the allocation alive; freeing happens once.
        CudaBuffer d2 = d;
        d = CudaBuffer{};
        CHECK(d2.valid() && !d.valid());
    }
    CHECK(dev.current_allocated_bytes() == before);  // every allocation released exactly once

    CudaBuffer bad;
    CHECK(dev.alloc_device(0, 256, &bad).code == ErrorCode::InvalidArgument);
    CHECK(dev.alloc_device(64, 3, &bad).code == ErrorCode::InvalidArgument);
    CHECK(dev.alloc_device(64, 256, nullptr).code == ErrorCode::InvalidArgument);
    CHECK(!dev.alloc_device(UINT64_MAX, 4096, &bad).ok());          // size + alignment overflow
    CHECK(!dev.alloc_device(UINT64_MAX / 2, 256, &bad).ok());       // absurd, must fail cleanly
    CHECK(!bad.valid());
    CHECK(dev.current_allocated_bytes() == before);

    // kv_budget_bytes never exceeds an explicit request and never exceeds MemAvailable.
    MemInfoSnapshot s;
    if (OomGuard::read_meminfo(&s).ok()) {
        CHECK(dev.kv_budget_bytes(1) <= 1);
        CHECK(dev.kv_budget_bytes(0) <= s.mem_available_bytes);
        CHECK(dev.kv_budget_bytes(UINT64_MAX) <= s.mem_available_bytes);
    }
    std::printf("  -> PASS (%s)\n", c.name.c_str());
}

void test_stream_copies_and_events(CudaDevice& dev) {
    std::printf("[TEST 7] CudaStream copies / memset / events...\n");
    std::unique_ptr<CudaStream> s;
    CHECK(CudaStream::create(dev, nullptr).code == ErrorCode::InvalidArgument);
    CHECK_OK(CudaStream::create(dev, &s));
    CudaBuffer a, b;
    CHECK_OK(dev.alloc_device(8192, 256, &a));
    CHECK_OK(dev.alloc_device(8192, 256, &b));

    std::vector<uint8_t> src(8192);
    for (size_t i = 0; i < src.size(); ++i) src[i] = static_cast<uint8_t>(i * 31 + 7);
    CHECK_OK(s->copy_h2d_async(a.view(), src.data(), src.size()));
    CHECK(read_back(*s, a.view(), src.size()) == src);

    CHECK_OK(s->copy_d2d_async(b.view(), a.view(), 8192));
    CHECK(read_back(*s, b.view(), 8192) == src);

    // Sub-view copies touch exactly the requested window.
    CHECK_OK(s->memset_async(b.view(), 0, 8192));
    CHECK_OK(s->memset_async(b.view(100, 50), 0xCD, 50));
    const std::vector<uint8_t> w = read_back(*s, b.view(), 8192);
    for (size_t i = 0; i < w.size(); ++i) CHECK(w[i] == ((i >= 100 && i < 150) ? 0xCD : 0));

    // Zero-byte ops are no-ops even with null/invalid arguments; bad ones are rejected.
    CHECK_OK(s->copy_h2d_async(BufferView{}, nullptr, 0));
    CHECK(s->copy_h2d_async(a.view(), src.data(), 8193).code == ErrorCode::InvalidArgument);
    CHECK(s->copy_h2d_async(a.view(), nullptr, 16).code == ErrorCode::InvalidArgument);
    CHECK(s->copy_d2h_async(nullptr, a.view(), 16).code == ErrorCode::InvalidArgument);
    CHECK(s->copy_d2d_async(b.view(0, 64), a.view(), 65).code == ErrorCode::InvalidArgument);
    CHECK(s->memset_async(BufferView{}, 0, 4).code == ErrorCode::InvalidArgument);
    CHECK(s->copy_h2d_async(a.view(), src.data(), UINT64_MAX).code == ErrorCode::InvalidArgument);

    // Events: strictly increasing, all complete after synchronize, never-recorded values rejected.
    uint64_t e1 = 0, e2 = 0, e3 = 0;
    CHECK(s->record_event(nullptr).code == ErrorCode::InvalidArgument);
    CHECK_OK(s->record_event(&e1));
    CHECK_OK(s->record_event(&e2));
    CHECK_OK(s->record_event(&e3));
    CHECK(e1 >= 1 && e2 > e1 && e3 > e2);
    CHECK_OK(s->wait_event(e2));
    CHECK(s->completed_event_value() >= e2);
    CHECK_OK(s->wait_event(0));
    CHECK(s->wait_event(e3 + 1000).code == ErrorCode::InvalidArgument);
    CHECK_OK(s->synchronize());
    CHECK(s->completed_event_value() == e3);
    CHECK(s->last_gpu_duration_us() >= 0.0);
    std::printf("  -> PASS\n");
}

void test_stream_graphs(CudaDevice& dev) {
    std::printf("[TEST 8] CudaStream graph capture / replay / invalidate...\n");
    std::unique_ptr<CudaStream> s;
    CHECK_OK(CudaStream::create(dev, &s));
    CudaBuffer buf;
    CHECK_OK(dev.alloc_device(4096, 256, &buf));
    const BufferView v = buf.view();

    GraphKey k1;                 // decode, R=1
    GraphKey k2 = k1;
    k2.rows = 4;
    k2.step_kind = 1;            // verify, R=4
    CHECK(!s->has_graph(k1) && !s->has_graph(k2));
    CHECK(s->launch_graph(k1).code == ErrorCode::InvalidArgument);  // never captured
    CHECK(s->capture_and_launch(k1, std::function<Status()>{}).code == ErrorCode::InvalidArgument);

    // The captured work: fill the buffer with 0xAB.
    CudaStream* raw = s.get();
    CHECK_OK(s->memset_async(v, 0, 4096));
    CHECK_OK(s->capture_and_launch(k1, [raw, v]() { return raw->memset_async(v, 0xAB, 4096); }));
    CHECK(s->has_graph(k1) && !s->has_graph(k2));
    CHECK_OK(s->synchronize());
    for (uint8_t x : read_back(*s, v, 4096)) CHECK(x == 0xAB);

    // Replay: reset, launch the SAME graph (no new capture function needed), content is restored.
    CHECK_OK(s->memset_async(v, 0x11, 4096));
    CHECK_OK(s->launch_graph(k1));
    CHECK_OK(s->synchronize());
    for (uint8_t x : read_back(*s, v, 4096)) CHECK(x == 0xAB);
    CHECK(s->last_gpu_duration_us() >= 0.0);

    // Re-capturing an existing key replays instead of capturing again.
    int extra_calls = 0;
    CHECK_OK(s->memset_async(v, 0x22, 4096));
    CHECK_OK(s->capture_and_launch(k1, [&extra_calls]() { ++extra_calls; return Status::Ok(); }));
    CHECK(extra_calls == 0);
    CHECK_OK(s->synchronize());
    for (uint8_t x : read_back(*s, v, 4096)) CHECK(x == 0xAB);

    // A failing capture function leaves no graph behind and does not poison the stream.
    const Status fail = s->capture_and_launch(k2, []() { return Status::Err(ErrorCode::InvalidArgument, "boom"); });
    CHECK(!fail.ok() && fail.message == "boom");
    CHECK(!s->has_graph(k2));
    const Status thrown = s->capture_and_launch(k2, []() -> Status { throw std::runtime_error("kaboom"); });
    CHECK(!thrown.ok() && !s->has_graph(k2));
    CHECK_OK(s->capture_and_launch(k2, [raw, v]() { return raw->memset_async(v, 0x7E, 4096); }));
    CHECK(s->has_graph(k2));
    CHECK_OK(s->synchronize());
    for (uint8_t x : read_back(*s, v, 4096)) CHECK(x == 0x7E);

    // Invalidate drops every graph; keys can be captured afresh.
    s->invalidate_graphs();
    CHECK(!s->has_graph(k1) && !s->has_graph(k2));
    CHECK(s->launch_graph(k1).code == ErrorCode::InvalidArgument);
    CHECK_OK(s->capture_and_launch(k1, [raw, v]() { return raw->memset_async(v, 0x33, 4096); }));
    CHECK(s->has_graph(k1));
    CHECK_OK(s->synchronize());
    for (uint8_t x : read_back(*s, v, 4096)) CHECK(x == 0x33);
    // Stream destruction with live graphs must not leak or crash (verified under compute-sanitizer / ASan).
    s.reset();
    std::printf("  -> PASS\n");
}

// ================================================================================================
// 5. MemoryArena
// ================================================================================================
void test_memory_arena(CudaDevice& dev) {
    std::printf("[TEST 9] MemoryArena alignment / exhaustion / reset / zero-size...\n");
    std::unique_ptr<MemoryArena> a;
    CHECK(MemoryArena::create(dev, 0, &a).code == ErrorCode::InvalidArgument);
    CHECK(MemoryArena::create(dev, 4096, nullptr).code == ErrorCode::InvalidArgument);
    CHECK_OK(MemoryArena::create(dev, 64 * 1024, &a));
    CHECK(a->capacity_bytes() == 64 * 1024 && a->used_bytes() == 0);

    // Sequential allocations: aligned, in range, non-overlapping.
    struct Slice { uint64_t lo, hi; };
    std::vector<Slice> got;
    const uint64_t aligns[] = {1, 2, 16, 128, 256, 512, 4096};
    uint64_t sizes[] = {1, 100, 7, 1000, 33, 4096, 5};
    for (size_t i = 0; i < 7; ++i) {
        BufferView v;
        CHECK_OK(a->alloc(sizes[i], aligns[i], &v));
        CHECK(v.valid() && v.size == sizes[i]);
        CHECK(v.dev_addr % aligns[i] == 0);
        got.push_back({v.dev_addr, v.dev_addr + v.size});
    }
    for (size_t i = 0; i < got.size(); ++i) {
        for (size_t j = i + 1; j < got.size(); ++j) CHECK(got[i].hi <= got[j].lo || got[j].hi <= got[i].lo);
    }
    CHECK(a->used_bytes() <= a->capacity_bytes() && a->used_bytes() > 0);
    BufferView def_aligned;
    CHECK_OK(a->alloc(8, 0, &def_aligned));  // alignment 0 => default 256
    CHECK(def_aligned.dev_addr % 256 == 0);

    // Zero-size consumes nothing and yields an empty view.
    const uint64_t used = a->used_bytes();
    BufferView z;
    CHECK_OK(a->alloc(0, 64, &z));
    CHECK(!z.valid() && a->used_bytes() == used);

    // Bad arguments.
    BufferView v;
    CHECK(a->alloc(16, 3, &v).code == ErrorCode::InvalidArgument);
    CHECK(a->alloc(16, 64, nullptr).code == ErrorCode::InvalidArgument);
    CHECK(a->used_bytes() == used);

    // Exhaustion: OutOfMemory, no state change, no wraparound with absurd inputs.
    CHECK(a->alloc(UINT64_MAX, 1, &v).code == ErrorCode::OutOfMemory);
    CHECK(a->alloc(UINT64_MAX - 100, 256, &v).code == ErrorCode::OutOfMemory);
    CHECK(a->alloc(1, 1ULL << 63, &v).code == ErrorCode::OutOfMemory);
    CHECK(a->alloc(a->capacity_bytes() + 1, 1, &v).code == ErrorCode::OutOfMemory);
    CHECK(a->used_bytes() == used);

    // reset() reclaims everything; the full capacity is allocatable again in one piece.
    a->reset();
    CHECK(a->used_bytes() == 0);
    BufferView whole;
    CHECK_OK(a->alloc(64 * 1024, 256, &whole));
    CHECK(whole.size == 64 * 1024 && a->used_bytes() == 64 * 1024);
    CHECK(a->alloc(1, 1, &v).code == ErrorCode::OutOfMemory);  // exactly full
    a->reset();
    CHECK(a->used_bytes() == 0);

    // Slices are usable memory: write through them and read back.
    std::unique_ptr<CudaStream> s;
    CHECK_OK(CudaStream::create(dev, &s));
    BufferView p, q;
    CHECK_OK(a->alloc(512, 256, &p));
    CHECK_OK(a->alloc(512, 256, &q));
    CHECK_OK(s->memset_async(p, 0x11, 512));
    CHECK_OK(s->memset_async(q, 0x22, 512));
    for (uint8_t x : read_back(*s, p, 512)) CHECK(x == 0x11);
    for (uint8_t x : read_back(*s, q, 512)) CHECK(x == 0x22);

    // The arena keeps the backing allocation alive for as long as it exists and frees it exactly once.
    const uint64_t before = dev.current_allocated_bytes();
    a.reset();
    CHECK(dev.current_allocated_bytes() < before);
    std::printf("  -> PASS\n");
}

} // namespace

int main() {
    std::printf("=== test_cuda_runtime (STATOR_HAS_CUDA=%d) ===\n", STATOR_HAS_CUDA);
    test_meminfo_parse();
    test_budget_arithmetic();
    test_earlyoom_and_live_meminfo();
    test_graph_pool_pure();

    std::unique_ptr<CudaDevice> dev;
    const Status st = CudaDevice::create(&dev, 0);
    if (!st.ok()) {
        std::printf("SKIP device-dependent tests: %s\n", st.message.c_str());
        test_null_collective(nullptr);
        std::printf("=== host-only sections PASSED; device sections SKIPPED ===\n");
        return 77;
    }
    CHECK(CudaDevice::create(nullptr, 0).code == ErrorCode::InvalidArgument);
    CHECK(!CudaDevice::create(&dev, 9999).ok());  // bad ordinal never succeeds
    CHECK(dev != nullptr);                        // ...and does not clobber the existing handle

    test_device_and_allocations(*dev);
    test_stream_copies_and_events(*dev);
    test_stream_graphs(*dev);
    test_memory_arena(*dev);
    test_null_collective(dev.get());
    std::printf("=== ALL test_cuda_runtime SUITES PASSED ===\n");
    return 0;
}
