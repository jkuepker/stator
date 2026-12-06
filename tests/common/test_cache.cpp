// tests/common/test_cache.cpp — CPU + NVMe unit tests for `src/cache/` (v2 family-agnostic cache):
//   1. BLAKE3 determinism & official RFC test vectors
//   2. WHT-128 / block-quantized KV codec + every row of the `KVPoolGeometry` table
//      (Inkling2 BF16 / Q8 / WHT-Q8 / WHT-Q4, Qwen4, Qwen4 + QSA keys, Qwen4 + paged MTP) + rejection rules
//   3. Mock `RecurrentStateCodec` (opaque sectioned snapshots, codec-parameterized resume policy)
//   4. `open_verify` / `commit_open` / `truncate` zero-rollback cursor + per-layer BufferView slicers
//   5. v2 SSD headers (`.ips` / `.idt`, format_version 2, identity mismatch == cache MISS), O_DIRECT I/O, LRU
//   6. `RadixPrefixTree` lookup with Inkling2-like and Qwen4-like resume policies + tight-budget re-insert
//   7. Two-tier manager flow (RAM share + COW, RAM->SSD restore, restart hydration) and Qwen4 grid snapshots
//   8. 16-stream continuous batching `Scheduler` lifecycle & Prometheus counters
//   9. Pre-faulted snapshot slab pool reuse

#include "cache/blake3.hpp"
#include "cache/cache_internal.hpp"
#include "cache/kv_pool_views.hpp"
#include "cache/scheduler.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <memory>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

using namespace stator;
using namespace stator::cache;

// Anonymous-namespace host buffer owner (avoids ODR collision with stator::CudaBufferImpl in stator_cuda).
struct HostBufferOwner {
    void*    ptr  = nullptr;
    uint64_t size = 0;
    bool     owns = false;

    ~HostBufferOwner() {
        if (owns && ptr != nullptr) {
            std::free(ptr);
            ptr = nullptr;
        }
    }
};

#define TEST_ASSERT(cond, msg)                                                              \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            std::fprintf(stderr, "[FAIL] %s:%d: %s (%s)\n", __FILE__, __LINE__, msg, #cond);\
            std::abort();                                                                   \
        }                                                                                   \
    } while (0)

constexpr uint64_t kKiB = 1024ULL;
constexpr uint64_t kMiB = 1024ULL * 1024;
constexpr uint64_t kGiB = 1024ULL * 1024 * 1024;

// Local anonymous-namespace CudaDevice & CudaStream test shim
// (zero symbol collision when linked alongside `stator_cuda`).
class TestCudaDevice final : public CudaDevice {
public:
    TestCudaDevice() {
        caps_.name                      = "NVIDIA GB10 (Test Unified Memory Shim)";
        caps_.sm_major                  = 12;
        caps_.sm_minor                  = 1;
        caps_.arch_tier                 = ArchTier::Sm121a;
        caps_.sm_count                  = 48;
        caps_.total_memory_bytes        = 121ULL * 1024 * 1024 * 1024;
        caps_.available_memory_bytes    = 96ULL * 1024 * 1024 * 1024;
        caps_.integrated                = true;
        caps_.managed_memory            = true;
        caps_.pageable_host_page_tables = true;
        caps_.supports_fp4_mma          = true;
        caps_.supports_fp8_mma          = true;
        caps_.supports_tcgen05          = false;
    }

    const DeviceCapabilities& caps() const noexcept override { return caps_; }
    uint64_t current_allocated_bytes() const noexcept override {
        return allocated_bytes_.load(std::memory_order_relaxed);
    }
    uint64_t kv_budget_bytes(uint64_t requested_budget) const noexcept override {
        constexpr uint64_t kMaxShimBudget = 64ULL * 1024 * 1024 * 1024;
        return requested_budget > 0 ? std::min(requested_budget, kMaxShimBudget) : kMaxShimBudget;
    }

    Status alloc_device(uint64_t bytes, uint64_t alignment, CudaBuffer* out) override {
        return alloc_host_backed(bytes, alignment, MemKind::Device, out);
    }

    Status alloc_managed(uint64_t bytes, uint64_t alignment, CudaBuffer* out) override {
        return alloc_host_backed(bytes, alignment, MemKind::Managed, out);
    }

    Status alloc_pinned_mapped(uint64_t bytes, CudaBuffer* out) override {
        return alloc_host_backed(bytes, 128ULL, MemKind::PinnedHost, out);
    }

    Status alloc_unwired_host(uint64_t bytes, CudaBuffer* out) override {
        return alloc_host_backed(bytes, kSsdFileAlign, MemKind::UnwiredHost, out);
    }

    void* cublaslt_handle() const noexcept override { return nullptr; }

private:
    Status alloc_host_backed(uint64_t bytes, uint64_t alignment, MemKind kind, CudaBuffer* out) {
        if (out == nullptr || bytes == 0) {
            return Status::Err(ErrorCode::InvalidArgument, "alloc invalid args");
        }
        uint64_t align = std::max<uint64_t>(alignment, kSsdFileAlign);
        uint64_t sz    = align_up(bytes, align);
        void* raw      = nullptr;
        if (::posix_memalign(&raw, static_cast<size_t>(align), static_cast<size_t>(sz)) != 0 || raw == nullptr) {
            return Status::Err(ErrorCode::OutOfMemory, "posix_memalign failed");
        }
        std::memset(raw, 0, static_cast<size_t>(sz));
        auto owner  = std::make_shared<HostBufferOwner>();
        owner->ptr  = raw;
        owner->size = sz;
        owner->owns = true;

        out->impl     = std::shared_ptr<CudaBufferImpl>(owner, reinterpret_cast<CudaBufferImpl*>(owner.get()));
        out->size     = bytes;
        out->host_ptr = raw;
        out->dev_addr = reinterpret_cast<uint64_t>(raw);
        out->kind     = kind;
        allocated_bytes_.fetch_add(sz, std::memory_order_relaxed);
        return Status::Ok();
    }

    DeviceCapabilities    caps_{};
    std::atomic<uint64_t> allocated_bytes_{0};
};

class TestCudaStream final : public CudaStream {
public:
    void* raw_stream() const noexcept override { return nullptr; }

    Status copy_h2d_async(const BufferView& dst, const void* src, uint64_t bytes) override {
        if (dst.host_ptr != nullptr && src != nullptr && bytes > 0) {
            std::memcpy(dst.host_ptr, src, static_cast<size_t>(bytes));
        }
        return Status::Ok();
    }

    Status copy_d2h_async(void* dst, const BufferView& src, uint64_t bytes) override {
        if (dst != nullptr && src.host_ptr != nullptr && bytes > 0) {
            std::memcpy(dst, src.host_ptr, static_cast<size_t>(bytes));
        }
        return Status::Ok();
    }

    Status copy_d2d_async(const BufferView& dst, const BufferView& src, uint64_t bytes) override {
        if (dst.host_ptr != nullptr && src.host_ptr != nullptr && bytes > 0) {
            std::memcpy(dst.host_ptr, src.host_ptr, static_cast<size_t>(bytes));
        }
        return Status::Ok();
    }

    Status memset_async(const BufferView& dst, int value, uint64_t bytes) override {
        if (dst.host_ptr != nullptr && bytes > 0) {
            std::memset(dst.host_ptr, value, static_cast<size_t>(bytes));
        }
        return Status::Ok();
    }

    Status record_event(uint64_t* out_event_value) override {
        uint64_t v = ++ev_;
        if (out_event_value) *out_event_value = v;
        return Status::Ok();
    }

    Status   wait_event(uint64_t) override { return Status::Ok(); }
    uint64_t completed_event_value() const noexcept override { return ev_; }
    Status   synchronize() override { return Status::Ok(); }

    bool   has_graph(const GraphKey&) const noexcept override { return false; }
    Status capture_and_launch(const GraphKey&, const std::function<Status()>& fn) override {
        return fn ? fn() : Status::Ok();
    }
    Status launch_graph(const GraphKey&) override { return Status::Ok(); }
    void   invalidate_graphs() noexcept override {}
    double last_gpu_duration_us() const noexcept override { return 10.0; }

private:
    uint64_t ev_ = 0;
};

// ============================================================================
// Geometry specs (backend `KVGeometrySpec`s used throughout)
// ============================================================================
KVGeometrySpec inkling2_spec() {
    KVGeometrySpec s{};
    s.num_full_layers    = 8;
    s.num_kv_heads       = 8;
    s.head_dim           = 128;
    s.sink_anchor_tokens = 4;
    s.hot_tail_tokens    = 64;
    return s;
}

KVGeometrySpec qwen4_spec(bool qsa, bool mtp) {
    KVGeometrySpec s{};
    s.num_full_layers = mtp ? 11u : 10u;
    s.num_kv_heads    = 2;
    s.head_dim        = 256;
    if (qsa) {
        s.index_key_dim        = 128;
        s.index_compress_ratio = 4;
    }
    return s;
}

KVPoolGeometry make_geom(const KVGeometrySpec& spec, KVDtype dt, uint32_t page_tokens) {
    KVPoolGeometry g{};
    Status st = KVPoolGeometry::compute(spec, dt, page_tokens, &g);
    TEST_ASSERT(st.ok(), "KVPoolGeometry::compute failed");
    return g;
}

// ============================================================================
// Mock family slot state + mock RecurrentStateCodec (opaque sectioned snapshots)
// ============================================================================
constexpr uint32_t kTagRing     = snapshot_tag('R', 'I', 'N', 'G');
constexpr uint32_t kTagMeta     = snapshot_tag('M', 'E', 'T', 'A');
constexpr int32_t  kBoundaryTok = 77777;

struct MockSlotState final : FamilySlotState {
    explicit MockSlotState(uint64_t ring_bytes = 64 * kKiB) : ring(ring_bytes, 0) {}
    std::vector<uint8_t> ring;    // stands in for Inkling SWA rings / Qwen4 GDN state
    uint32_t             restored_resume = 0;
    uint32_t             captures        = 0;
};

class MockCodec final : public RecurrentStateCodec {
public:
    MockCodec(ModelFamily fam, uint16_t layout, uint32_t granularity, uint32_t backoff, uint32_t min_rows)
        : fam_(fam), layout_(layout), gran_(granularity), backoff_(backoff), min_rows_(min_rows) {}

    static MockCodec inkling2() { return MockCodec(ModelFamily::Inkling2, 1, 1, kRingMargin, 17); }
    static MockCodec qwen4()    { return MockCodec(ModelFamily::Qwen4, 1, 64, 0, 0); }

    ModelFamily family() const noexcept override { return fam_; }
    uint16_t layout_version() const noexcept override { return layout_; }
    uint32_t resume_granularity() const noexcept override { return gran_; }
    uint32_t max_resume_backoff() const noexcept override { return backoff_; }
    uint32_t min_pass_rows() const noexcept override { return min_rows_; }
    bool is_snapshot_boundary(int32_t tok) const noexcept override { return tok == kBoundaryTok; }

    uint64_t ring_bytes_of(const SequenceKVState& slot) const noexcept {
        auto* st = static_cast<const MockSlotState*>(slot.family);
        return st != nullptr ? st->ring.size() : 0;
    }

    uint64_t snapshot_bytes(const SequenceKVState& slot, uint32_t) const noexcept override {
        return align_up(ring_bytes_of(slot), kSsdFileAlign) + kSsdFileAlign;
    }

    Status capture(const SequenceKVState& slot, CudaStream&, uint32_t prompt_len,
                   RecurrentStateSnapshot* out) override {
        auto* st = static_cast<MockSlotState*>(slot.family);
        if (st == nullptr || out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "mock capture");
        SnapshotSectionDesc d[2]{};
        d[0] = {kTagRing, 0, 0, st->ring.size()};
        d[1] = {kTagMeta, 0, 0, sizeof(uint32_t)};
        Status s = layout_snapshot_sections(d, 2, out);
        if (!s.ok()) return s;
        std::memcpy(out->payload.ptr + out->sections[0].offset, st->ring.data(), st->ring.size());
        std::memcpy(out->payload.ptr + out->sections[1].offset, &prompt_len, sizeof(prompt_len));
        st->captures += 1;
        return Status::Ok();
    }

    Status restore(SequenceKVState& slot, CudaStream&, const RecurrentStateSnapshot& snap,
                   uint32_t resume_len) override {
        auto* st = static_cast<MockSlotState*>(slot.family);
        if (st == nullptr) return Status::Err(ErrorCode::InvalidArgument, "mock restore: no family state");
        const SnapshotSectionDesc* ring = find_snapshot_section(snap, kTagRing);
        if (ring == nullptr || ring->bytes != st->ring.size()) {
            return Status::Err(ErrorCode::FormatError, "mock restore: ring section mismatch");
        }
        std::memcpy(st->ring.data(), snap.payload.ptr + ring->offset, st->ring.size());
        st->restored_resume = resume_len;
        return Status::Ok();
    }

private:
    ModelFamily fam_;
    uint16_t    layout_;
    uint32_t    gran_, backoff_, min_rows_;
};

MockSlotState* bind_state(SequenceKVState* slot, std::vector<std::unique_ptr<MockSlotState>>& owner,
                          uint64_t ring_bytes = 64 * kKiB) {
    owner.push_back(std::make_unique<MockSlotState>(ring_bytes));
    slot->family = owner.back().get();
    return owner.back().get();
}

// ============================================================================
// Test 1: Official BLAKE3 Test Vectors & Chained Key Determinism
// ============================================================================
void test_blake3_vectors() {
    std::printf("[TEST 1] Verifying BLAKE3 official RFC test vectors & determinism...\n");

    Hash256 h0 = blake3_hash("", 0);
    TEST_ASSERT(hash_to_hex(h0) == "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262",
                "BLAKE3 empty-input vector mismatch");

    std::vector<uint8_t> pattern(2048);
    for (size_t i = 0; i < pattern.size(); ++i) pattern[i] = static_cast<uint8_t>(i % 251);

    Hash256 oneshot = blake3_hash(pattern.data(), pattern.size());
    Blake3Hasher inc;
    inc.update(pattern.data(), 1000);
    inc.update(pattern.data() + 1000, pattern.size() - 1000);
    TEST_ASSERT(inc.finalize() == oneshot, "Incremental BLAKE3 must match one-shot");

    Hash256 decoded{};
    TEST_ASSERT(hex_to_hash(hash_to_hex(oneshot), &decoded) && decoded == oneshot,
                "hex roundtrip must be lossless");
    TEST_ASSERT(blake3_hash(pattern.data(), 1024) != blake3_hash(pattern.data(), 1025),
                "BLAKE3 must be length-sensitive");
    std::printf("  -> PASS\n");
}

// ============================================================================
// Test 2: WHT-128 / quant codec + every KVPoolGeometry row
// ============================================================================
void test_wht128_and_quant() {
    std::printf("[TEST 2a] Verifying WHT-128 orthogonality & block-quantized KV rows...\n");

    float q[128], k[128], q_rot[128], k_rot[128];
    float dot_orig = 0.0f;
    for (int i = 0; i < 128; ++i) {
        q[i] = std::sin(static_cast<float>(i) * 0.37f) * 1.5f;
        k[i] = (i == 13) ? 14.0f : (std::cos(static_cast<float>(i) * 0.53f) * 0.8f);
        q_rot[i] = q[i];
        k_rot[i] = k[i];
        dot_orig += q[i] * k[i];
    }
    quant::wht128_inplace(q_rot);
    quant::wht128_inplace(k_rot);
    float dot_rot = 0.0f;
    for (int i = 0; i < 128; ++i) dot_rot += q_rot[i] * k_rot[i];
    TEST_ASSERT(std::fabs(dot_orig - dot_rot) < 1e-4f, "WHT-128 must preserve inner products");
    quant::wht128_inplace(k_rot);
    for (int i = 0; i < 128; ++i) {
        TEST_ASSERT(std::fabs(k_rot[i] - k[i]) < 1e-5f, "WHT-128 must be self-inverse");
    }

    constexpr uint32_t kElems = 1024; // Inkling2: 8 heads x 128
    std::vector<float> k_row(kElems), v_row(kElems), k_rec(kElems), v_rec(kElems);
    for (uint32_t i = 0; i < kElems; ++i) {
        k_row[i] = ((i % 128) == 7) ? 9.5f : std::sin(static_cast<float>(i) * 0.11f);
        v_row[i] = std::cos(static_cast<float>(i) * 0.19f);
    }
    std::vector<uint8_t> packed_k(4096), packed_v(4096);
    for (KVDtype dt : {KVDtype::BF16, KVDtype::Q8_B32, KVDtype::WHT_KQ8B16_VQ8B32, KVDtype::WHT_KQ8B16_VQ4B32}) {
        quant::quantize_kv_row(k_row.data(), kElems, dt, true, packed_k.data());
        quant::dequantize_kv_row(packed_k.data(), kElems, dt, true, k_rec.data());
        quant::quantize_kv_row(v_row.data(), kElems, dt, false, packed_v.data());
        quant::dequantize_kv_row(packed_v.data(), kElems, dt, false, v_rec.data());

        double err_k = 0, norm_k = 0, err_v = 0, norm_v = 0;
        for (uint32_t i = 0; i < kElems; ++i) {
            const double dk = static_cast<double>(k_rec[i]) - k_row[i];
            const double dv = static_cast<double>(v_rec[i]) - v_row[i];
            err_k += dk * dk; norm_k += static_cast<double>(k_row[i]) * k_row[i];
            err_v += dv * dv; norm_v += static_cast<double>(v_row[i]) * v_row[i];
        }
        TEST_ASSERT(std::sqrt(err_k / norm_k) < 0.015, "Key relative L2 quant error exceeded threshold");
        const double v_tol = (dt == KVDtype::WHT_KQ8B16_VQ4B32) ? 0.12 : 0.015;
        TEST_ASSERT(std::sqrt(err_v / norm_v) < v_tol, "Value relative L2 quant error exceeded threshold");

        KVRowBytes rb{};
        TEST_ASSERT(kv_row_bytes(dt, kElems, &rb), "kv_row_bytes");
        TEST_ASSERT(quant::kv_row_packed_bytes(kElems, dt, true) == rb.k_data + rb.k_scale, "K packed bytes");
        TEST_ASSERT(quant::kv_row_packed_bytes(kElems, dt, false) == rb.v_data + rb.v_scale, "V packed bytes");
    }
    std::printf("  -> PASS\n");
}

struct GeomRow {
    const char* name;
    KVGeometrySpec spec;
    KVDtype  dtype;
    uint64_t layer_token_bytes;  // B / layer·tok
    uint64_t token_bytes;        // B / tok
    uint64_t page_bytes_256;     // 256-token page
    uint64_t pool_1m_bytes;      // 1,048,576 tokens
};

void test_geometry_table() {
    std::printf("[TEST 2b] Asserting every row of the KVPoolGeometry table...\n");

    const uint64_t kTokens1M = 1048576ULL;
    const GeomRow rows[] = {
        {"Inkling2 BF16",   inkling2_spec(),            KVDtype::BF16,              4096, 32768, 8 * kMiB,            32 * kGiB},
        {"Inkling2 Q8_B32", inkling2_spec(),            KVDtype::Q8_B32,            2176, 17408, 17408ULL * 256,      17 * kGiB},
        {"Inkling2 WHT-Q8", inkling2_spec(),            KVDtype::WHT_KQ8B16_VQ8B32, 2240, 17920, 17920ULL * 256,      17 * kGiB + 512 * kMiB},
        {"Inkling2 WHT-Q4", inkling2_spec(),            KVDtype::WHT_KQ8B16_VQ4B32, 1728, 13824, 3538944ULL,          13 * kGiB + 512 * kMiB},
        {"Qwen4 BF16",      qwen4_spec(false, false),   KVDtype::BF16,              2048, 20480, 5 * kMiB,            20 * kGiB},
        {"Qwen4 + QSA",     qwen4_spec(true, false),    KVDtype::BF16,              2112, 21120, 5406720ULL,          20 * kGiB + 640 * kMiB},
        {"Qwen4 + MTP",     qwen4_spec(true, true),     KVDtype::BF16,              2112, 23232, 5947392ULL,          22 * kGiB + 704 * kMiB},
    };

    for (const GeomRow& r : rows) {
        KVPoolGeometry g{};
        Status st = KVPoolGeometry::compute(r.spec, r.dtype, 256, &g);
        if (!st.ok()) std::fprintf(stderr, "row '%s' failed: %s\n", r.name, st.message.c_str());
        TEST_ASSERT(st.ok(), "KVPoolGeometry::compute must accept row");
        TEST_ASSERT(g.page_tokens == 256, r.name);
        TEST_ASSERT(g.kv_dtype == r.dtype, r.name);
        TEST_ASSERT(g.layer_token_bytes == r.layer_token_bytes, r.name);
        TEST_ASSERT(g.token_bytes == r.token_bytes, r.name);
        TEST_ASSERT(g.token_bytes == g.layer_token_bytes * r.spec.num_full_layers, r.name);
        TEST_ASSERT(g.page_bytes == r.page_bytes_256, r.name);
        TEST_ASSERT(g.page_bytes == g.token_bytes * 256, r.name);
        TEST_ASSERT(g.page_disk_bytes == align_up(r.page_bytes_256, kSsdFileAlign), r.name);
        TEST_ASSERT(g.page_disk_bytes % kSsdFileAlign == 0, r.name);
        TEST_ASSERT(g.ram_bytes_for(static_cast<uint32_t>(kTokens1M)) == r.pool_1m_bytes, r.name);
        TEST_ASSERT(g.ram_bytes_for(1) == g.page_bytes, "ram_bytes_for rounds up to whole pages");
        TEST_ASSERT(g.ram_bytes_for(257) == 2 * g.page_bytes, "ram_bytes_for rounds up to whole pages");
        std::printf("  %-16s %5llu B/layer·tok %6llu B/tok  page %8llu B  1M %.4f GiB\n", r.name,
                    static_cast<unsigned long long>(g.layer_token_bytes),
                    static_cast<unsigned long long>(g.token_bytes),
                    static_cast<unsigned long long>(g.page_bytes),
                    static_cast<double>(g.ram_bytes_for(static_cast<uint32_t>(kTokens1M))) / static_cast<double>(kGiB));
    }

    TEST_ASSERT(make_geom(inkling2_spec(), KVDtype::BF16, 256).ram_bytes_for(1048576) == 32 * kGiB, "32.00 GiB BF16");
    TEST_ASSERT(make_geom(inkling2_spec(), KVDtype::WHT_KQ8B16_VQ4B32, 256).ram_bytes_for(1048576) ==
                    13 * kGiB + 512 * kMiB, "13.50 GiB WHT-Q4");
    TEST_ASSERT(make_geom(qwen4_spec(true, false), KVDtype::BF16, 256).page_bytes == 330 * kSsdFileAlign,
                "Qwen4 QSA page = 330 x 16 KiB (SSD aligned)");
    TEST_ASSERT(make_geom(qwen4_spec(true, true), KVDtype::BF16, 256).token_bytes -
                    make_geom(qwen4_spec(true, false), KVDtype::BF16, 256).token_bytes == 2112,
                "MTP adds 2,048 B KV + 64 B QSA = 2,112 B/tok");
    TEST_ASSERT(KVPlaneLayout::from(make_geom(qwen4_spec(true, false), KVDtype::BF16, 256))
                    .plane_page_bytes[kPlaneIndex] == 16 * kKiB, "QSA index plane = 16 KiB per layer-page");
    TEST_ASSERT(make_geom(inkling2_spec(), KVDtype::BF16, 64).page_bytes == 2 * kMiB, "BF16 64-tok page = 2 MiB");

    KVPoolGeometry bad{};
    TEST_ASSERT(KVPoolGeometry::compute(qwen4_spec(false, false), KVDtype::WHT_KQ8B16_VQ4B32, 256, &bad).code ==
                    ErrorCode::Unsupported, "Qwen4 (head_dim 256) must reject WHT dtypes");
    TEST_ASSERT(KVPoolGeometry::compute(qwen4_spec(false, false), KVDtype::WHT_KQ8B16_VQ8B32, 256, &bad).code ==
                    ErrorCode::Unsupported, "Qwen4 (head_dim 256) must reject WHT-Q8");
    TEST_ASSERT(!KVPoolGeometry::compute(qwen4_spec(true, false), KVDtype::BF16, 250, &bad).ok(),
                "page_tokens % index_compress_ratio != 0 must be rejected");
    TEST_ASSERT(!KVPoolGeometry::compute(inkling2_spec(), KVDtype::BF16, 0, &bad).ok(), "page_tokens == 0");
    TEST_ASSERT(!KVPoolGeometry::compute(inkling2_spec(), KVDtype::BF16, 256, nullptr).ok(), "out == nullptr");
    KVGeometrySpec empty{};
    TEST_ASSERT(!KVPoolGeometry::compute(empty, KVDtype::BF16, 256, &bad).ok(), "empty spec");
    KVGeometrySpec ratio_only = qwen4_spec(false, false);
    ratio_only.index_compress_ratio = 4;
    TEST_ASSERT(!KVPoolGeometry::compute(ratio_only, KVDtype::BF16, 256, &bad).ok(),
                "index_compress_ratio without index_key_dim");

    std::printf("  -> PASS (7 table rows byte-exact + rejection rules)\n");
}

// ============================================================================
// Test 3: Mock RecurrentStateCodec + sectioned snapshot helpers + resume policy
// ============================================================================
void test_codec_and_snapshot_helpers() {
    std::printf("[TEST 3] Verifying RecurrentStateCodec contract, sectioned snapshots & resume math...\n");

    MockCodec ink = MockCodec::inkling2();
    MockCodec qw  = MockCodec::qwen4();
    ResumePolicy pi = ResumePolicy::from(&ink);
    ResumePolicy pq = ResumePolicy::from(&qw);
    TEST_ASSERT(pi.granularity == 1 && pi.max_backoff == 16 && pi.min_pass_rows == 17, "Inkling2 policy");
    TEST_ASSERT(pq.granularity == 64 && pq.max_backoff == 0 && pq.min_pass_rows == 0, "Qwen4 policy");
    TEST_ASSERT(pq.floor_to_grid(200) == 192 && pq.floor_to_grid(63) == 0 && pi.floor_to_grid(200) == 200, "grid");
    TEST_ASSERT(pi.is_boundary(kBoundaryTok) && !pi.is_boundary(1), "boundary oracle");

    std::vector<int32_t> toks(300, 5);
    toks[99]  = kBoundaryTok;
    toks[199] = kBoundaryTok;
    auto bi = find_snapshot_boundaries(toks.data(), 300, pi);
    auto bq = find_snapshot_boundaries(toks.data(), 300, pq);
    TEST_ASSERT(std::find(bi.begin(), bi.end(), 100u) != bi.end() && std::find(bi.begin(), bi.end(), 200u) != bi.end(),
                "Inkling2 boundaries at 100 and 200");
    TEST_ASSERT(std::find(bq.begin(), bq.end(), 64u) != bq.end() && std::find(bq.begin(), bq.end(), 192u) != bq.end(),
                "Qwen4 boundaries floored to 64 / 192");

    const uint32_t snap_len = 1024;
    for (uint32_t rem = 0; rem <= 20; ++rem) {
        const uint32_t prompt_len = snap_len + rem;
        const uint32_t resume = align_resume_len_bitwise(prompt_len, snap_len, snap_len, kRingMargin, 17);
        if (rem == 0) {
            TEST_ASSERT(resume == 0, "rem=0 needs a 17-row backoff > kRingMargin -> cold");
            continue;
        }
        TEST_ASSERT(prompt_len - resume >= 17, "uncached suffix must be >= 17 rows");
        if (rem < 17) {
            TEST_ASSERT(resume == snap_len - (17 - rem) && prompt_len - resume == 17, "backoff 17 - rem");
        } else {
            TEST_ASSERT(resume == snap_len, "no backoff for rem >= 17");
        }
    }
    TEST_ASSERT(align_resume_len_bitwise(1030, 1007, 1024, kRingMargin, 17) == 0, "outside ring margin -> cold");
    TEST_ASSERT(align_resume_len_bitwise(17, 10, 10, kRingMargin, 17) == 0, "prompt <= 17 -> cold");
    TEST_ASSERT(align_resume_len_bitwise(1030, 1024, 1024, 0, 0) == 1024, "Qwen4 resumes exactly at snapshot");
    TEST_ASSERT(align_resume_len_bitwise(1024, 1024, 1024, 0, 0) == 0,
                "Qwen4 prompt ending exactly at the snapshot cannot back off -> cold");

    RecurrentStateSnapshot snap{};
    SnapshotSectionDesc d[3] = {{kTagRing, 7, 0, 100}, {kTagMeta, 0, 0, 20000}, {snapshot_tag('P', 'K', 'V', '0'), 0, 0, 1}};
    TEST_ASSERT(layout_snapshot_sections(d, 3, &snap).ok(), "layout_snapshot_sections");
    TEST_ASSERT(snap.num_sections == 3 && snapshot_sections_valid(snap), "sections valid");
    for (uint32_t i = 0; i < 3; ++i) {
        TEST_ASSERT(snap.sections[i].offset % kSsdFileAlign == 0, "section offset 16 KiB aligned");
    }
    TEST_ASSERT(snap.sections[1].offset >= snap.sections[0].offset + 100, "sections do not overlap");
    TEST_ASSERT(snap.payload_bytes() >= snap.sections[2].offset + 1, "payload covers last section");
    const SnapshotSectionDesc* f = find_snapshot_section(snap, kTagRing);
    TEST_ASSERT(f != nullptr && f->flags == 7 && f->bytes == 100, "find_snapshot_section");
    TEST_ASSERT(find_snapshot_section(snap, snapshot_tag('N', 'O', 'P', 'E')) == nullptr, "absent tag");
    TEST_ASSERT(!layout_snapshot_sections(d, kMaxSnapshotSections + 1, &snap).ok(), "too many sections rejected");
    snap.sections[1].bytes = snap.payload_bytes() + 1;
    TEST_ASSERT(!snapshot_sections_valid(snap), "out-of-bounds section detected");

    TestCudaStream stream;
    SequenceKVState a{}, b{};
    MockSlotState sa(32 * kKiB), sb(32 * kKiB);
    a.family = &sa; b.family = &sb;
    for (size_t i = 0; i < sa.ring.size(); ++i) sa.ring[i] = static_cast<uint8_t>(i * 31 + 7);
    RecurrentStateSnapshot cap{};
    TEST_ASSERT(ink.capture(a, stream, 1234, &cap).ok(), "mock capture");
    TEST_ASSERT(cap.payload_bytes() <= ink.snapshot_bytes(a, 1234), "snapshot_bytes upper-bounds payload");
    TEST_ASSERT(ink.restore(b, stream, cap, 1230).ok() && sb.ring == sa.ring && sb.restored_resume == 1230,
                "mock restore must reproduce captured state bit-exactly");
    std::printf("  -> PASS\n");
}

// ============================================================================
// Test 4: open_verify / commit_open / truncate + per-layer views
// ============================================================================
void test_open_verify_and_views() {
    std::printf("[TEST 4] Verifying open_verify / commit_open O(1) zero-rollback & per-layer views...\n");

    TestCudaDevice dev;
    EngineConfig cfg{};
    cfg.max_num_seqs        = 4;
    cfg.kv_page_tokens      = 64;
    cfg.ram_cache_max_bytes = 64 * kMiB;
    cfg.kv_dtype            = KVDtype::WHT_KQ8B16_VQ8B32;

    KVPoolGeometry geom = make_geom(inkling2_spec(), cfg.kv_dtype, cfg.kv_page_tokens);
    MockCodec codec = MockCodec::inkling2();
    Hash256 fp = blake3_hash("test-fp-open-verify", 19);
    std::unique_ptr<KVCacheManager> mgr;
    TEST_ASSERT(KVCacheManager::create(dev, cfg, geom, &codec, fp, &mgr).ok(), "KVCacheManager::create failed");
    TEST_ASSERT(kv_pool_geometry(*mgr).page_bytes == geom.page_bytes, "kv_pool_geometry round-trips");

    SequenceKVState* slot = nullptr;
    TEST_ASSERT(mgr->acquire_slot(101, &slot).ok() && slot != nullptr, "acquire_slot failed");
    TEST_ASSERT(slot->kv_dtype == cfg.kv_dtype, "slot kv_dtype");

    TEST_ASSERT(slot->full_hot_bf16.valid() && slot->full_hot_bf16.size == 8ULL * 68 * (2 * 1024 * 2),
                "full_hot_bf16 = 8 layers x 68 rows x 4 KiB (2.125 MiB)");
    TEST_ASSERT(slot->full_page_table_gpu.valid(), "page table valid");

    const KVPlaneLayout L = KVPlaneLayout::from(geom);
    const uint64_t npages = mgr->pages_total();
    for (uint32_t l = 0; l < geom.spec.num_full_layers; ++l) {
        FullLayerKVViews v = get_full_layer_kv_views(*mgr, *slot, l);
        TEST_ASSERT(v.kv_cache_k.valid() && v.kv_cache_v.valid(), "kv_cache_k/v valid");
        TEST_ASSERT(v.kv_scales_k.valid() && v.kv_scales_v.valid(), "scales valid for WHT-Q8");
        TEST_ASSERT(!v.index_keys.valid(), "Inkling2 has no QSA index keys");
        TEST_ASSERT(v.kv_hot_bf16.valid() && v.page_table.valid(), "hot_bf16 / page_table valid");
        TEST_ASSERT(v.kv_cache_k.size == npages * L.plane_page_bytes[kPlaneK], "K plane covers whole pool");
        TEST_ASSERT(v.kv_scales_k.size == npages * L.plane_page_bytes[kPlaneKScale], "K scale plane size");
        TEST_ASSERT(v.kv_hot_bf16.size == slot->full_hot_bf16.size / 8, "per-layer hot slice");
    }
    TEST_ASSERT(!get_full_layer_kv_views(*mgr, *slot, 8).kv_cache_k.valid(), "out-of-range layer -> empty views");

    TEST_ASSERT(mgr->ensure_capacity(*slot, 60).ok(), "ensure_capacity(60) failed");
    slot->seq_len = 60;
    TEST_ASSERT(slot->full_page_ids.size() == 1, "60 tokens should use 1 64-tok page");

    TEST_ASSERT(!mgr->open_verify(*slot, 0).ok(), "open_verify(0) must fail");
    TEST_ASSERT(!mgr->open_verify(*slot, kRingMargin + 1).ok(), "open_verify(17) must fail");

    TEST_ASSERT(mgr->open_verify(*slot, 8).ok(), "open_verify(8) failed");
    TEST_ASSERT(slot->seq_len == 60, "open_verify MUST NOT advance committed seq_len");
    TEST_ASSERT(slot->full_page_ids.size() == 2, "open_verify crossing page boundary must pre-allocate page 2");

    mgr->commit_open(*slot, 0);
    TEST_ASSERT(slot->seq_len == 60, "commit_open(0) leaves seq_len at 60");

    TEST_ASSERT(mgr->open_verify(*slot, 8).ok(), "open_verify(8) #2 failed");
    mgr->commit_open(*slot, 1);
    TEST_ASSERT(slot->seq_len == 61, "commit_open(1) advances seq_len to 61");

    TEST_ASSERT(mgr->open_verify(*slot, 7).ok(), "open_verify(7) failed");
    mgr->commit_open(*slot, 6);
    TEST_ASSERT(slot->seq_len == 67, "commit_open(6) advances seq_len to 67");

    mgr->truncate(*slot, 50);
    TEST_ASSERT(slot->seq_len == 50, "truncate(50) rewinds seq_len");
    TEST_ASSERT(slot->full_page_ids.size() == 1, "truncate(50) releases trailing page");

    mgr->release_slot(101);

    EngineConfig cfg_bf = cfg;
    cfg_bf.kv_dtype = KVDtype::BF16;
    KVPoolGeometry g_bf = make_geom(inkling2_spec(), KVDtype::BF16, 64);
    std::unique_ptr<KVCacheManager> mgr_bf;
    TEST_ASSERT(KVCacheManager::create(dev, cfg_bf, g_bf, &codec, fp, &mgr_bf).ok(), "create BF16");
    SequenceKVState* sbf = nullptr;
    TEST_ASSERT(mgr_bf->acquire_slot(1, &sbf).ok(), "acquire BF16 slot");
    FullLayerKVViews vbf = get_full_layer_kv_views(*mgr_bf, *sbf, 0);
    TEST_ASSERT(vbf.kv_cache_k.valid() && !vbf.kv_scales_k.valid() && !sbf->full_hot_bf16.valid(),
                "BF16: no scales, no hot tail");

    EngineConfig cfg_q = cfg;
    cfg_q.kv_dtype = KVDtype::BF16;
    cfg_q.kv_page_tokens = 256;
    cfg_q.ram_cache_max_bytes = 64 * kMiB;
    KVPoolGeometry g_q = make_geom(qwen4_spec(true, true), KVDtype::BF16, 256);
    MockCodec codec_q = MockCodec::qwen4();
    std::unique_ptr<KVCacheManager> mgr_q;
    TEST_ASSERT(KVCacheManager::create(dev, cfg_q, g_q, &codec_q, fp, &mgr_q).ok(), "create Qwen4");
    SequenceKVState* sq = nullptr;
    TEST_ASSERT(mgr_q->acquire_slot(1, &sq).ok(), "acquire Qwen4 slot");
    TEST_ASSERT(!sq->full_hot_bf16.valid(), "Qwen4 has no sink/hot tail");
    for (uint32_t l = 0; l < 11; ++l) {
        FullLayerKVViews v = get_full_layer_kv_views(*mgr_q, *sq, l);
        TEST_ASSERT(v.kv_cache_k.valid() && v.kv_cache_v.valid() && v.index_keys.valid() && !v.kv_scales_k.valid(),
                    "Qwen4 layer views");
        TEST_ASSERT(v.index_keys.size == mgr_q->pages_total() * 16 * kKiB, "index plane = 16 KiB per page");
    }
    TEST_ASSERT(mgr_q->pages_total() == (64 * kMiB) / g_q.page_bytes, "pool pages = budget / page_bytes");
    std::printf("  -> PASS\n");
}

// ============================================================================
// Test 5: SSD store v2 headers, identity mismatch == MISS, O_DIRECT I/O, LRU, async writer
// ============================================================================
RecurrentStateSnapshot make_snapshot(MockCodec& codec, const Hash256& entry, const Hash256& fp, uint32_t prompt_len,
                                     uint8_t seed) {
    TestCudaStream stream;
    SequenceKVState slot{};
    MockSlotState st(48 * kKiB);
    slot.family = &st;
    for (size_t i = 0; i < st.ring.size(); ++i) st.ring[i] = static_cast<uint8_t>(i + seed);
    RecurrentStateSnapshot s{};
    TEST_ASSERT(codec.capture(slot, stream, prompt_len, &s).ok(), "capture");
    s.entry_hash     = entry;
    s.build_fp       = fp;
    s.prompt_len     = prompt_len;
    s.family         = codec.family();
    s.layout_version = codec.layout_version();
    return s;
}

void test_ssd_store_v2(const std::string& ssd_test_dir) {
    std::printf("[TEST 5] Verifying SsdStore v2 headers, identity-mismatch MISS, O_DIRECT I/O, LRU...\n");

    std::error_code ec;
    std::filesystem::remove_all(ssd_test_dir, ec);

    Hash256 build_fp = blake3_hash("stator-m1-ssd-test", 18);
    const KVPoolGeometry geom = make_geom(inkling2_spec(), KVDtype::BF16, 256);
    const uint64_t page_bytes = geom.page_bytes;
    const uint64_t disk_page_bytes = kSsdFileAlign + geom.page_disk_bytes;
    const uint64_t quota_bytes = 4ULL * disk_page_bytes + (2 * kMiB);

    MockCodec codec = MockCodec::inkling2();
    SsdStoreIdentity ident{};
    ident.family         = codec.family();
    ident.layout_version = codec.layout_version();
    ident.spec           = geom.spec;

    SsdStore ssd;
    TEST_ASSERT(ssd.init(ssd_test_dir, build_fp, quota_bytes, 4, ident).ok(), "SsdStore::init failed");
    TEST_ASSERT(ssd.is_enabled() && ssd.identity().family == ModelFamily::Inkling2, "identity stored");

    std::vector<Hash256> page_hashes(4);
    std::vector<AlignedBuffer> write_bufs(4), read_bufs(4);
    std::vector<void*> read_ptrs(4);
    for (int i = 0; i < 4; ++i) {
        page_hashes[i] = blake3_hash(&i, sizeof(i));
        TEST_ASSERT(AlignedBuffer::allocate(page_bytes, &write_bufs[i]).ok(), "alloc write_buf");
        TEST_ASSERT(AlignedBuffer::allocate(page_bytes, &read_bufs[i]).ok(), "alloc read_buf");
        read_ptrs[i] = read_bufs[i].ptr;
        auto* u64_ptr = reinterpret_cast<uint64_t*>(write_bufs[i].ptr);
        for (size_t k = 0; k < page_bytes / sizeof(uint64_t); ++k) {
            u64_ptr[k] = (static_cast<uint64_t>(i) << 48) ^ (k * 0x9E3779B97F4A7C15ULL);
        }
        TEST_ASSERT(ssd.write_global_page(page_hashes[i], 256, KVDtype::BF16, write_bufs[i].ptr, page_bytes).ok(),
                    "write_global_page failed");
        TEST_ASSERT(ssd.has_global_page(page_hashes[i]), "has_global_page");
    }

    {
        int fd = ::open(ssd.page_path(page_hashes[0]).c_str(), O_RDONLY);
        TEST_ASSERT(fd >= 0, "open .ips");
        AlignedBuffer hb;
        TEST_ASSERT(AlignedBuffer::allocate(kSsdFileAlign, &hb).ok(), "alloc hdr buf");
        TEST_ASSERT(::pread(fd, hb.ptr, kSsdFileAlign, 0) == static_cast<ssize_t>(kSsdFileAlign), "read .ips hdr");
        ::close(fd);
        SsdGlobalPageHeader h{};
        std::memcpy(&h, hb.ptr, sizeof(h));
        TEST_ASSERT(std::memcmp(h.magic, kSsdGlobalPageMagic, 4) == 0, ".ips magic IDKP");
        TEST_ASSERT(h.format_version == kSsdFormatVersionV2, ".ips format_version 2");
        TEST_ASSERT(h.page_tokens == 256 && h.kv_dtype == static_cast<uint8_t>(KVDtype::BF16), ".ips page/dtype");
        TEST_ASSERT(h.num_full_layers == 8 && h.kv_heads == 8 && h.head_dim == 128, ".ips geometry fields");
        TEST_ASSERT(h.model_family == static_cast<uint16_t>(ModelFamily::Inkling2), ".ips model_family");
        TEST_ASSERT(h.payload_bytes % kSsdFileAlign == 0 && h.payload_bytes >= page_bytes, ".ips payload_bytes");
    }

    uint64_t total_read_bytes = 0;
    double   batch_read_ms    = 0.0;
    TEST_ASSERT(ssd.read_global_pages_batch(page_hashes, 256, KVDtype::BF16, read_ptrs, page_bytes,
                                            &total_read_bytes, &batch_read_ms).ok(), "batch read");
    TEST_ASSERT(total_read_bytes == 4ULL * disk_page_bytes, "total_read_bytes");
    for (int i = 0; i < 4; ++i) {
        TEST_ASSERT(std::memcmp(write_bufs[i].ptr, read_bufs[i].ptr, static_cast<size_t>(page_bytes)) == 0,
                    "O_DIRECT pread payload mismatch");
    }

    Hash256 entry = blake3_hash("leaf-tail-v2", 12);
    RecurrentStateSnapshot tail_out = make_snapshot(codec, entry, build_fp, 4096, 3);
    TEST_ASSERT(ssd.write_leaf_tail(tail_out).ok(), "write_leaf_tail");
    TEST_ASSERT(ssd.has_leaf_tail(entry), "has_leaf_tail");
    {
        int fd = ::open(ssd.tail_path(entry).c_str(), O_RDONLY);
        TEST_ASSERT(fd >= 0, "open .idt");
        AlignedBuffer hb;
        TEST_ASSERT(AlignedBuffer::allocate(kSsdFileAlign, &hb).ok(), "alloc hdr buf");
        TEST_ASSERT(::pread(fd, hb.ptr, kSsdFileAlign, 0) == static_cast<ssize_t>(kSsdFileAlign), "read .idt hdr");
        ::close(fd);
        SsdLeafTailHeaderV2 h{};
        std::memcpy(&h, hb.ptr, sizeof(h));
        TEST_ASSERT(std::memcmp(h.magic, kSsdLeafTailMagic, 4) == 0, ".idt magic IDKT");
        TEST_ASSERT(h.format_version == 2 && h.prompt_len == 4096, ".idt version / prompt_len");
        TEST_ASSERT(h.model_family == static_cast<uint16_t>(ModelFamily::Inkling2) && h.layout_version == 1,
                    ".idt family / layout_version");
        TEST_ASSERT(h.num_sections == 2 && h.sections[0].tag == kTagRing && h.sections[1].tag == kTagMeta,
                    ".idt section table");
        TEST_ASSERT(h.payload_bytes == align_up(tail_out.payload_bytes(), kSsdFileAlign), ".idt payload_bytes");
    }
    RecurrentStateSnapshot tail_in{};
    uint64_t tail_bytes = 0;
    double tail_ms = 0.0;
    TEST_ASSERT(ssd.read_leaf_tail(entry, &tail_in, &tail_bytes, &tail_ms).ok(), "read_leaf_tail");
    TEST_ASSERT(tail_in.prompt_len == 4096 && tail_in.num_sections == 2 && tail_in.family == ModelFamily::Inkling2 &&
                tail_in.layout_version == 1, "tail metadata roundtrip");
    TEST_ASSERT(std::memcmp(tail_out.payload.ptr, tail_in.payload.ptr, static_cast<size_t>(tail_out.payload_bytes())) == 0,
                "leaf tail payload roundtrip");
    TEST_ASSERT(snapshot_sections_valid(tail_in), "read-back sections valid");
    TEST_ASSERT(ssd.tail_prompt_lengths().size() == 1 && ssd.tail_prompt_lengths()[0] == 4096, "tail_prompt_lengths");

    {
        SsdStore other;
        SsdStoreIdentity bad = ident;
        bad.layout_version = 2;
        if (other.init(ssd_test_dir, build_fp, quota_bytes, 1, bad).ok()) {
            RecurrentStateSnapshot miss{};
            Status st = other.read_leaf_tail(entry, &miss);
            TEST_ASSERT(!st.ok(), "layout_version mismatch must be a cache miss");
            other.shutdown();
        }
        SsdStore other_family;
        SsdStoreIdentity bad2 = ident;
        bad2.family = ModelFamily::Qwen4;
        if (other_family.init(ssd_test_dir, build_fp, quota_bytes, 1, bad2).ok()) {
            RecurrentStateSnapshot miss{};
            TEST_ASSERT(!other_family.read_leaf_tail(entry, &miss).ok(), "model_family mismatch must be a cache miss");
            AlignedBuffer tmp;
            TEST_ASSERT(AlignedBuffer::allocate(page_bytes, &tmp).ok(), "alloc");
            TEST_ASSERT(!other_family.read_global_page(page_hashes[0], 256, KVDtype::BF16, tmp.ptr, page_bytes).ok(),
                        "model_family mismatch on .ips must be a cache miss");
            other_family.shutdown();
        }
    }
    TEST_ASSERT(!ssd.read_global_page(page_hashes[1], 256, KVDtype::Q8_B32, read_bufs[1].ptr, page_bytes).ok(),
                "dtype mismatch is a miss");
    TEST_ASSERT(!ssd.read_global_page(page_hashes[1], 64, KVDtype::BF16, read_bufs[1].ptr, page_bytes).ok(),
                "page_tokens mismatch is a miss");

    // BLAKE3 payload corruption detection.
    {
        int fd = ::open(ssd.page_path(page_hashes[3]).c_str(), O_RDWR);
        TEST_ASSERT(fd >= 0, "open corrupt_path");
        uint8_t bad_byte = 0xFF;
        TEST_ASSERT(::pwrite(fd, &bad_byte, 1, static_cast<off_t>(kSsdFileAlign + 128)) == 1, "corrupt pwrite");
        ::close(fd);
    }
    Status bad_st = ssd.read_global_page(page_hashes[3], 256, KVDtype::BF16, read_bufs[3].ptr, page_bytes);
    TEST_ASSERT(!bad_st.ok() && bad_st.code == ErrorCode::FormatError, "corruption must fail with FormatError");

    // LRU quota enforcement.
    for (int i = 4; i < 8; ++i) {
        Hash256 h = blake3_hash(&i, sizeof(i));
        TEST_ASSERT(ssd.write_global_page(h, 256, KVDtype::BF16, write_bufs[0].ptr, page_bytes).ok(), "evict write");
    }
    TEST_ASSERT(ssd.current_disk_bytes() <= quota_bytes, "disk usage must never exceed quota");
    TEST_ASSERT(ssd.evictions_total() >= 1, "LRU eviction must trigger");

    // Bounded async writer.
    ssd.set_max_pending_write_bytes(16 * kMiB);
    std::atomic<uint32_t> async_ran{0};
    TEST_ASSERT(!ssd.try_enqueue_async_write(32 * kMiB, [&]() { async_ran.fetch_add(1); }), "oversized rejected");
    TEST_ASSERT(ssd.dropped_writes_total() == 1, "dropped_writes_total");
    TEST_ASSERT(ssd.try_enqueue_async_write(8 * kMiB, [&]() { async_ran.fetch_add(1); }), "in-cap accepted");
    ssd.flush_pending();
    TEST_ASSERT(async_ran.load() == 1 && ssd.pending_write_bytes() == 0, "flush_pending drains");
    ssd.set_max_pending_write_bytes(SsdStore::kDefaultMaxPendingWriteBytes);

    ssd.shutdown();
    std::filesystem::remove_all(ssd_test_dir, ec);
    std::printf("  -> PASS (batch read %.2f ms, tail read %.2f ms)\n", batch_read_ms, tail_ms);
}

// ============================================================================
// Test 6: RadixPrefixTree with Inkling2-like and Qwen4-like resume policies
// ============================================================================
void test_radix_tree_policies() {
    std::printf("[TEST 6] Verifying RadixPrefixTree lookup under Inkling2 / Qwen4 resume policies...\n");

    MockCodec ink = MockCodec::inkling2();
    MockCodec qw  = MockCodec::qwen4();
    const Hash256 fp = blake3_hash("radix-policy", 12);

    {
        RadixPrefixTree tree(fp, 64, 64 * kMiB);
        std::vector<int32_t> prompt(128);
        for (uint32_t i = 0; i < 128; ++i) prompt[i] = static_cast<int32_t>(1000 + i);
        const int32_t pids[2] = {0, 1};
        tree.insert_pages(prompt.data(), 2, pids, false);
        auto snap = std::make_shared<RecurrentStateSnapshot>(make_snapshot(ink, compute_leaf_tail_hash(prompt.data(), 128, fp),
                                                                           fp, 128, 1));
        tree.insert_leaf_snapshot(prompt.data(), 128, snap, false);

        std::vector<int32_t> turn2 = prompt;
        for (int i = 0; i < 10; ++i) turn2.push_back(2000 + i);
        RadixLookupResult r = tree.lookup(turn2.data(), 138, nullptr, true, ResumePolicy::from(&ink));
        TEST_ASSERT(r.matched_full_pages == 2 && r.raw_matched_tokens == 128, "raw match 128 tokens / 2 pages");
        TEST_ASSERT(r.has_leaf_snapshot && r.leaf_in_ram && r.snapshot_len == 128, "leaf snapshot hit");
        TEST_ASSERT(r.effective_resume == 121, "rem 10 < 17 -> backoff 7 -> resume 121");
        TEST_ASSERT(r.all_pages_in_ram && r.ram_page_ids.size() == 2 && r.ram_page_ids[0] == 0 && r.ram_page_ids[1] == 1,
                    "RAM page ids");

        std::vector<int32_t> turn3 = prompt;
        for (int i = 0; i < 40; ++i) turn3.push_back(3000 + i);
        RadixLookupResult r3 = tree.lookup(turn3.data(), 168, nullptr, true, ResumePolicy::from(&ink));
        TEST_ASSERT(r3.effective_resume == 128, "rem >= 17 -> no backoff");

        std::vector<int32_t> div = prompt;
        div[100] = -5;
        RadixLookupResult rd = tree.lookup(div.data(), 128, nullptr, true, ResumePolicy::from(&ink));
        TEST_ASSERT(rd.matched_full_pages <= 1 && !rd.has_leaf_snapshot && rd.effective_resume == 0,
                    "divergent prompt must not resume from the snapshot");
    }

    {
        RadixPrefixTree tree(fp, 64, 64 * kMiB);
        std::vector<int32_t> prompt(192);
        for (uint32_t i = 0; i < 192; ++i) prompt[i] = static_cast<int32_t>(500 + i);
        const int32_t pids[3] = {4, 5, 6};
        tree.insert_pages(prompt.data(), 3, pids, false);
        auto snap = std::make_shared<RecurrentStateSnapshot>(make_snapshot(qw, compute_leaf_tail_hash(prompt.data(), 192, fp),
                                                                           fp, 192, 2));
        tree.insert_leaf_snapshot(prompt.data(), 192, snap, false);

        std::vector<int32_t> turn2 = prompt;
        for (int i = 0; i < 5; ++i) turn2.push_back(9000 + i);
        RadixLookupResult r = tree.lookup(turn2.data(), 197, nullptr, true, ResumePolicy::from(&qw));
        TEST_ASSERT(r.has_leaf_snapshot && r.snapshot_len == 192, "Qwen4 leaf hit at grid length");
        TEST_ASSERT(r.effective_resume == 192, "Qwen4 resumes exactly at 192 (no backoff, 5 suffix rows)");
        TEST_ASSERT(r.effective_resume % 64 == 0, "resume stays on the 64-token grid");

        std::vector<int32_t> shorter(prompt.begin(), prompt.begin() + 150);
        RadixLookupResult rs = tree.lookup(shorter.data(), 150, nullptr, true, ResumePolicy::from(&qw));
        TEST_ASSERT(rs.effective_resume % 64 == 0, "any Qwen4 resume is grid aligned");
        TEST_ASSERT(!rs.has_leaf_snapshot || rs.snapshot_len <= 150, "never uses a snapshot beyond the prompt");
    }

    {
        Hash256 tight_fp = blake3_hash("tight-leaf-budget", 17);
        RadixPrefixTree tight(tight_fp, 64, 64 * kKiB);
        std::vector<int32_t> p1(64, 111), p2(64, 222);
        auto make_snap = [&](const std::vector<int32_t>& toks) {
            auto s = std::make_shared<RecurrentStateSnapshot>();
            s->entry_hash = compute_leaf_tail_hash(toks.data(), static_cast<uint32_t>(toks.size()), tight_fp);
            s->build_fp   = tight_fp;
            s->prompt_len = static_cast<uint32_t>(toks.size());
            TEST_ASSERT(AlignedBuffer::allocate(32 * kKiB, &s->payload).ok(), "tight snap alloc");
            return s;
        };
        tight.insert_leaf_snapshot(p1.data(), 64, make_snap(p1), false);
        tight.insert_leaf_snapshot(p2.data(), 64, make_snap(p2), false);
        TEST_ASSERT(tight.ram_snapshot_bytes_used() == 64 * kKiB, "tight tree holds 64 KiB");
        tight.insert_leaf_snapshot(p1.data(), 64, make_snap(p1), false);
        TEST_ASSERT(tight.ram_snapshot_bytes_used() == 64 * kKiB, "re-insert preserves exact budget");
        TEST_ASSERT(tight.get_ram_leaf_snapshot(compute_leaf_tail_hash(p1.data(), 64, tight_fp)) != nullptr,
                    "re-inserted snapshot remains valid");
    }
    std::printf("  -> PASS\n");
}

// ============================================================================
// Test 7: Two-tier manager flow (Inkling2-like) + Qwen4 grid snapshots
// ============================================================================
void test_two_tier_manager(const std::string& ssd_test_dir) {
    std::printf("[TEST 7] Verifying two-tier manager: RAM share + COW, RAM->SSD restore, restart hydration...\n");

    std::error_code ec;
    std::filesystem::remove_all(ssd_test_dir, ec);

    TestCudaDevice dev;
    TestCudaStream stream;
    EngineConfig cfg{};
    cfg.max_num_seqs          = 4;
    cfg.kv_page_tokens        = 64;
    cfg.ram_cache_max_bytes   = 4ULL * (2 * kMiB);
    cfg.ssd_cache_dir         = ssd_test_dir;
    cfg.ssd_cache_max_bytes   = 512 * kMiB;
    cfg.ssd_io_threads        = 4;
    cfg.kv_dtype              = KVDtype::BF16;
    cfg.enable_prefix_cache   = true;
    cfg.enable_ring_snapshots = true;

    KVPoolGeometry geom = make_geom(inkling2_spec(), KVDtype::BF16, 64);
    MockCodec codec = MockCodec::inkling2();
    std::vector<std::unique_ptr<MockSlotState>> states;
    Hash256 fp = blake3_hash("test-two-tier-radix", 19);
    std::unique_ptr<KVCacheManager> mgr;
    TEST_ASSERT(KVCacheManager::create(dev, cfg, geom, &codec, fp, &mgr).ok(), "create failed");
    TEST_ASSERT(mgr->pages_total() == 4, "pool should have exactly 4 physical pages");

    const KVPlaneLayout L = KVPlaneLayout::from(geom);
    const uint64_t page_k_u32 = L.plane_page_bytes[kPlaneK] / sizeof(uint32_t);

    std::vector<int32_t> promptA(128);
    for (uint32_t i = 0; i < 128; ++i) promptA[i] = static_cast<int32_t>(1000 + i);
    promptA[127] = kBoundaryTok;

    SequenceKVState* slot1 = nullptr;
    TEST_ASSERT(mgr->acquire_slot(1, &slot1).ok(), "acquire slot1");
    MockSlotState* st1 = bind_state(slot1, states);
    TEST_ASSERT(mgr->ensure_capacity(*slot1, 128).ok(), "ensure_capacity(128)");
    slot1->seq_len = 128;

    FullLayerKVViews v0 = get_full_layer_kv_views(*mgr, *slot1, 0);
    auto* full_k_u32 = static_cast<uint32_t*>(v0.kv_cache_k.host_ptr);
    const int32_t p0_id = slot1->full_page_ids[0];
    const int32_t p1_id = slot1->full_page_ids[1];
    full_k_u32[static_cast<uint64_t>(p0_id) * page_k_u32] = 0x11112222u;
    full_k_u32[static_cast<uint64_t>(p1_id) * page_k_u32] = 0x33334444u;
    for (size_t i = 0; i < st1->ring.size(); ++i) st1->ring[i] = static_cast<uint8_t>(0xA5 ^ i);

    TEST_ASSERT(mgr->capture_prompt_snapshot(*slot1, stream, promptA.data(), 128).ok(), "capture(promptA)");
    TEST_ASSERT(st1->captures == 1 && slot1->snapshot_len == 128, "codec captured once at prompt boundary");

    std::vector<int32_t> turn2 = promptA;
    for (int i = 0; i < 10; ++i) turn2.push_back(2000 + i);

    SequenceKVState* slot2 = nullptr;
    TEST_ASSERT(mgr->acquire_slot(2, &slot2).ok(), "acquire slot2");
    MockSlotState* st2 = bind_state(slot2, states);
    PrefixMatch m2{};
    TEST_ASSERT(mgr->lookup_and_restore(*slot2, stream, turn2.data(), static_cast<uint32_t>(turn2.size()), &m2).ok(),
                "lookup_and_restore(turn2)");
    TEST_ASSERT(m2.raw_matched == 128, "raw_matched 128");
    TEST_ASSERT(m2.matched_tokens == 121, "matched_tokens after codec min_pass_rows backoff = 121");
    TEST_ASSERT(m2.from_ram && m2.has_leaf_snapshot && m2.snapshot_len == 128, "L1 RAM + leaf snapshot hit");
    TEST_ASSERT(slot2->full_page_ids[0] == p0_id, "page 0 zero-copy shared");
    TEST_ASSERT(slot2->full_page_ids[1] != p1_id, "page 1 (holds resume=121) COW'd");
    TEST_ASSERT(full_k_u32[static_cast<uint64_t>(slot2->full_page_ids[1]) * page_k_u32] == 0x33334444u,
                "COW preserves KV data");
    TEST_ASSERT(st2->ring == st1->ring && st2->restored_resume == 121, "codec restore reproduces ring bit-exactly");
    mgr->release_slot(1);
    mgr->release_slot(2);

    std::vector<int32_t> promptB(256);
    for (uint32_t i = 0; i < 256; ++i) promptB[i] = static_cast<int32_t>(5000 + i);
    SequenceKVState* slot3 = nullptr;
    TEST_ASSERT(mgr->acquire_slot(3, &slot3).ok(), "acquire slot3");
    TEST_ASSERT(mgr->ensure_capacity(*slot3, 256).ok(), "ensure_capacity(256) evicts unpinned RAM pages");
    mgr->release_slot(3);
    flush_kv_cache_async_writes(*mgr);

    SequenceKVState* slot4 = nullptr;
    TEST_ASSERT(mgr->acquire_slot(4, &slot4).ok(), "acquire slot4");
    MockSlotState* st4 = bind_state(slot4, states);
    PrefixMatch mssd{};
    TEST_ASSERT(mgr->lookup_and_restore(*slot4, stream, turn2.data(), static_cast<uint32_t>(turn2.size()), &mssd).ok(),
                "lookup_and_restore from SSD");
    TEST_ASSERT(mssd.matched_tokens == 121, "SSD restore matches 121");
    TEST_ASSERT(mssd.from_ssd && mssd.ssd_read_bytes > 0, "from_ssd / ssd_read_bytes");
    TEST_ASSERT(full_k_u32[static_cast<uint64_t>(slot4->full_page_ids[0]) * page_k_u32] == 0x11112222u,
                "page 0 restored from SSD bit-for-bit");
    TEST_ASSERT(full_k_u32[static_cast<uint64_t>(slot4->full_page_ids[1]) * page_k_u32] == 0x33334444u,
                "page 1 restored from SSD bit-for-bit");
    TEST_ASSERT(st4->ring == st1->ring, "ring restored via SSD .idt snapshot");
    mgr->release_slot(4);
    mgr.reset();

    std::unique_ptr<KVCacheManager> mgr2;
    TEST_ASSERT(KVCacheManager::create(dev, cfg, geom, &codec, fp, &mgr2).ok(), "create (restart)");
    SequenceKVState* slot_r = nullptr;
    TEST_ASSERT(mgr2->acquire_slot(1, &slot_r).ok(), "acquire restart slot");
    MockSlotState* str = bind_state(slot_r, states);
    PrefixMatch mr{};
    TEST_ASSERT(mgr2->lookup_and_restore(*slot_r, stream, turn2.data(), static_cast<uint32_t>(turn2.size()), &mr).ok(),
                "lookup after restart");
    TEST_ASSERT(mr.matched_tokens == 121 && mr.from_ssd && mr.has_leaf_snapshot && mr.ssd_read_bytes > 0 &&
                mgr2->ssd_hits_total() == 3, "restart hydrates 2 pages + 1 leaf tail");
    TEST_ASSERT(str->ring == st1->ring, "restart ring restored");
    mgr2->release_slot(1);
    mgr2.reset();

    {
        MockCodec codec_v2(ModelFamily::Inkling2, 2, 1, kRingMargin, 17);
        std::unique_ptr<KVCacheManager> mgr3;
        TEST_ASSERT(KVCacheManager::create(dev, cfg, geom, &codec_v2, fp, &mgr3).ok(), "create layout v2");
        SequenceKVState* s = nullptr;
        TEST_ASSERT(mgr3->acquire_slot(1, &s).ok(), "acquire");
        bind_state(s, states);
        PrefixMatch mm{};
        TEST_ASSERT(mgr3->lookup_and_restore(*s, stream, turn2.data(), static_cast<uint32_t>(turn2.size()), &mm).ok(),
                    "lookup under new layout_version");
        TEST_ASSERT(mm.matched_tokens == 0 && !mm.has_leaf_snapshot, "layout_version mismatch == cold miss");
        mgr3->release_slot(1);
    }

    {
        EngineConfig cq = cfg;
        cq.ssd_cache_dir.clear();
        cq.kv_page_tokens      = 256;
        cq.ram_cache_max_bytes = 256 * kMiB;
        KVPoolGeometry gq = make_geom(qwen4_spec(true, false), KVDtype::BF16, 256);
        MockCodec qw = MockCodec::qwen4();
        std::unique_ptr<KVCacheManager> mq;
        TEST_ASSERT(KVCacheManager::create(dev, cq, gq, &qw, fp, &mq).ok(), "create Qwen4 manager");
        SequenceKVState* s = nullptr;
        TEST_ASSERT(mq->acquire_slot(1, &s).ok(), "acquire");
        MockSlotState* sq = bind_state(s, states);
        std::vector<int32_t> pr(512);
        for (uint32_t i = 0; i < 512; ++i) pr[i] = static_cast<int32_t>(7000 + i);
        TEST_ASSERT(mq->ensure_capacity(*s, 512).ok(), "ensure 512");
        s->seq_len = 512;
        TEST_ASSERT(mq->capture_prompt_snapshot(*s, stream, pr.data(), 500).ok(), "capture off-grid (skipped)");
        TEST_ASSERT(sq->captures == 0 && s->snapshot_len == 0, "off-grid length (500) takes no snapshot");
        TEST_ASSERT(mq->capture_prompt_snapshot(*s, stream, pr.data(), 512).ok(), "capture on grid");
        TEST_ASSERT(sq->captures == 1 && s->snapshot_len == 512, "grid length (512) snapshots");
        mq->release_slot(1);

        std::vector<int32_t> cont = pr;
        for (int i = 0; i < 5; ++i) cont.push_back(8000 + i);
        SequenceKVState* s2 = nullptr;
        TEST_ASSERT(mq->acquire_slot(2, &s2).ok(), "acquire 2");
        bind_state(s2, states);
        PrefixMatch pm{};
        TEST_ASSERT(mq->lookup_and_restore(*s2, stream, cont.data(), 517, &pm).ok(), "Qwen4 lookup");
        TEST_ASSERT(pm.matched_tokens == 512 && pm.has_leaf_snapshot && pm.snapshot_len == 512,
                    "Qwen4 resumes exactly at the grid snapshot (no backoff)");
        mq->release_slot(2);
    }

    std::filesystem::remove_all(ssd_test_dir, ec);
    std::printf("  -> PASS\n");
}

// ============================================================================
// Test 8: 16-stream Continuous Batching Scheduler
// ============================================================================
void test_scheduler_16_streams() {
    std::printf("[TEST 8] Verifying 16-stream Continuous Batching Scheduler (max_batch=16, busy_chunk=2048)...\n");

    TestCudaDevice dev;
    TestCudaStream stream;
    EngineConfig cfg{};
    cfg.max_num_seqs          = 16;
    cfg.prefill_chunk         = 2048;
    cfg.busy_chunk            = 2048;
    cfg.kv_page_tokens        = 256;
    cfg.ram_cache_max_bytes   = 1 * kGiB;
    cfg.enable_prefix_cache   = true;
    cfg.enable_ring_snapshots = false;
    cfg.spec.mode             = SpecMode::Cascade;

    KVPoolGeometry geom = make_geom(inkling2_spec(), KVDtype::BF16, 256);
    MockCodec codec = MockCodec::inkling2();
    Hash256 fp = blake3_hash("test-scheduler-16", 17);
    std::unique_ptr<KVCacheManager> mgr;
    TEST_ASSERT(KVCacheManager::create(dev, cfg, geom, &codec, fp, &mgr).ok(), "create failed");

    SchedulerFamilyHooks hooks = SchedulerFamilyHooks::from_codec(&codec, {});
    TEST_ASSERT(hooks.min_pass_rows == 17 && hooks.resume_granularity == 1, "hooks from codec");
    ContinuousBatchScheduler sched(cfg, *mgr, stream, hooks);

    constexpr uint32_t kTotalReqs = 20;
    std::vector<uint32_t> tokens_received(kTotalReqs, 0);
    std::vector<FinishReason> finish_reasons(kTotalReqs, FinishReason::None);
    std::vector<RequestMetrics> final_metrics(kTotalReqs);

    for (uint32_t r = 0; r < kTotalReqs; ++r) {
        GenerationRequest req{};
        req.request_id = r + 1;
        const uint32_t plen = (r < 4) ? 4096u : 512u;
        req.prompt_tokens.resize(plen);
        for (uint32_t i = 0; i < plen; ++i) {
            req.prompt_tokens[i] = (i < 256) ? static_cast<int32_t>(100 + i) : static_cast<int32_t>((r + 1) * 10000 + i);
        }
        req.sampling.max_tokens = 12;
        TEST_ASSERT(sched.enqueue(std::move(req), [&, r](const TokenStreamEvent& ev) {
            tokens_received[r] += static_cast<uint32_t>(ev.token_ids.size());
            if (ev.finish_reason != FinishReason::None) {
                finish_reasons[r] = ev.finish_reason;
                final_metrics[r]  = ev.metrics;
            }
        }).ok(), "enqueue failed");
    }
    TEST_ASSERT(sched.num_waiting() == 20 && sched.num_running() == 0, "initial waiting count 20");

    uint32_t step_count = 0;
    bool observed_16_running = false, observed_busy_cap = false;
    while (sched.has_work()) {
        SchedulerStepPlan plan{};
        TEST_ASSERT(sched.schedule_next_step(&plan).ok(), "schedule_next_step failed");
        TEST_ASSERT(!plan.empty(), "plan must not be empty while has_work()");
        if (sched.num_running() == 16) observed_16_running = true;

        if (!plan.decode_tasks.empty() && !plan.prefill_tasks.empty()) {
            uint32_t total_prefill = 0;
            for (const auto& pt : plan.prefill_tasks) total_prefill += pt.chunk_tokens;
            TEST_ASSERT(total_prefill <= cfg.busy_chunk, "busy_chunk cap while decoding");
            observed_busy_cap = true;
        }
        for (const auto& pt : plan.prefill_tasks) {
            if (!pt.is_final_chunk) {
                const uint32_t rem = pt.prompt_len - (pt.chunk_start + pt.chunk_tokens);
                TEST_ASSERT(rem == 0 || rem >= hooks.min_pass_rows, "no short non-final remainder (min_pass_rows)");
            }
            int32_t first_tok = pt.is_final_chunk ? 9001 : -1;
            TEST_ASSERT(sched.complete_prefill_chunk(pt.slot_id, pt.chunk_tokens, first_tok).ok(),
                        "complete_prefill_chunk failed");
        }
        for (const auto& dt : plan.decode_tasks) {
            int32_t burst[3] = {9002, 9003, 9004};
            TEST_ASSERT(sched.commit_decode_tokens(dt.slot_id, burst, 3, 4, 2, (step_count % 2 == 0)).ok(),
                        "commit_decode_tokens failed");
        }
        sched.record_gpu_step_time(0.008);
        step_count += 1;
        TEST_ASSERT(step_count < 200, "scheduler exceeded maximum expected steps");
    }
    TEST_ASSERT(observed_16_running, "must observe 16 concurrent slots");
    TEST_ASSERT(observed_busy_cap, "must observe busy_chunk cap during interleaved prefill+decode");

    for (uint32_t r = 0; r < kTotalReqs; ++r) {
        TEST_ASSERT(tokens_received[r] == 12, "each request generates max_tokens=12");
        TEST_ASSERT(finish_reasons[r] == FinishReason::Length, "each request finishes with Length");
        if (r < 16) {
            TEST_ASSERT(final_metrics[r].cached_tokens == 0, "first 16 cold requests report cached_tokens=0");
        } else {
            TEST_ASSERT(final_metrics[r].cached_tokens == 256, "requests 16..19 hit the shared 256-token page");
        }
    }
    PrometheusSnapshot prom = sched.metrics_snapshot();
    TEST_ASSERT(prom.requests_running == 0 && prom.requests_waiting == 0, "all requests complete");
    TEST_ASSERT(prom.generation_tokens_total == kTotalReqs * 12ULL, "generation_tokens_total = 240");
    TEST_ASSERT(prom.prefix_cache_hits_total == 4 && prom.prefix_cache_queries_tot == 20, "prefix cache hits 4/20");
    TEST_ASSERT(prom.spec_enabled && prom.spec_draft_tokens_total > 0 && prom.spec_accepted_total > 0,
                "spec counters populated");
    auto slots = sched.slots_status();
    TEST_ASSERT(slots.size() == 16, "slots_status returns 16 slots");
    for (const auto& s : slots) TEST_ASSERT(!s.is_processing, "all slots idle at end");

    MockCodec qw = MockCodec::qwen4();
    SchedulerFamilyHooks hq = SchedulerFamilyHooks::from_codec(&qw, {151645});
    TEST_ASSERT(hq.resume_granularity == 64 && hq.min_pass_rows == 0 && hq.eos_token_ids.size() == 1, "Qwen4 hooks");
    {
        EngineConfig cq = cfg;
        cq.max_num_seqs = 2;
        cq.kv_page_tokens = 256;
        cq.ram_cache_max_bytes = 512 * kMiB;
        cq.prefill_chunk = 2048;
        KVPoolGeometry gq = make_geom(qwen4_spec(true, false), KVDtype::BF16, 256);
        std::unique_ptr<KVCacheManager> mq;
        TEST_ASSERT(KVCacheManager::create(dev, cq, gq, &qw, fp, &mq).ok(), "create Qwen4");
        ContinuousBatchScheduler sq(cq, *mq, stream, hq);
        GenerationRequest req{};
        req.request_id = 1;
        req.prompt_tokens.resize(5000);
        for (uint32_t i = 0; i < 5000; ++i) req.prompt_tokens[i] = static_cast<int32_t>(300 + i);
        req.sampling.max_tokens = 2;
        TEST_ASSERT(sq.enqueue(std::move(req), [](const TokenStreamEvent&) {}).ok(), "enqueue Qwen4");
        uint32_t guard = 0;
        while (sq.has_work() && guard++ < 50) {
            SchedulerStepPlan plan{};
            TEST_ASSERT(sq.schedule_next_step(&plan).ok(), "schedule Qwen4");
            for (const auto& pt : plan.prefill_tasks) {
                if (!pt.is_final_chunk) {
                    TEST_ASSERT(((pt.chunk_start + pt.chunk_tokens) % 64) == 0, "non-final chunk ends on 64-grid");
                }
                TEST_ASSERT(sq.complete_prefill_chunk(pt.slot_id, pt.chunk_tokens, pt.is_final_chunk ? 1 : -1).ok(),
                            "complete chunk");
            }
            for (const auto& dt : plan.decode_tasks) {
                int32_t t = 5;
                TEST_ASSERT(sq.commit_decode_tokens(dt.slot_id, &t, 1).ok(), "decode");
            }
        }
        TEST_ASSERT(!sq.has_work(), "Qwen4 request completes");
    }
    std::printf("  -> PASS (20 requests / 16 slots in %u steps)\n", step_count);
}

// ============================================================================
// Test 9: Pre-faulted snapshot slab pool reuse & warm hits
// ============================================================================
void test_snapshot_slab_pool() {
    std::printf("[TEST 9] Verifying pre-faulted snapshot slab pool recycling & warm hits...\n");

    TestCudaDevice dev;
    TestCudaStream stream;
    EngineConfig cfg{};
    cfg.max_num_seqs          = 4;
    cfg.kv_page_tokens        = 256;
    cfg.ram_cache_max_bytes   = 1 * kGiB;
    cfg.kv_dtype              = KVDtype::BF16;
    cfg.enable_prefix_cache   = true;
    cfg.enable_ring_snapshots = true;

    KVPoolGeometry geom = make_geom(inkling2_spec(), KVDtype::BF16, 256);
    MockCodec codec = MockCodec::inkling2();
    std::vector<std::unique_ptr<MockSlotState>> states;
    Hash256 fp = blake3_hash("test-slab-pool", 14);
    std::unique_ptr<KVCacheManager> mgr;
    TEST_ASSERT(KVCacheManager::create(dev, cfg, geom, &codec, fp, &mgr).ok(), "create failed");

    std::vector<int32_t> last(1040);
    MockSlotState* last_state = nullptr;
    for (int rep = 0; rep < 5; ++rep) {
        const uint32_t len = (rep < 3) ? 128u : 1040u;
        SequenceKVState* slot = nullptr;
        TEST_ASSERT(mgr->acquire_slot(static_cast<uint32_t>(10 + rep), &slot).ok(), "acquire");
        MockSlotState* st = bind_state(slot, states, 2 * kMiB);
        for (size_t i = 0; i < st->ring.size(); ++i) st->ring[i] = static_cast<uint8_t>(i * 13 + rep);
        TEST_ASSERT(mgr->ensure_capacity(*slot, len).ok(), "ensure_capacity");
        slot->seq_len = len;
        std::vector<int32_t> toks(len);
        for (uint32_t i = 0; i < len; ++i) toks[i] = 50000 * (rep + 1) + static_cast<int32_t>(i);
        TEST_ASSERT(mgr->capture_prompt_snapshot(*slot, stream, toks.data(), len).ok(), "capture");
        if (len == 1040) { last = toks; last_state = st; }
        mgr->release_slot(static_cast<uint32_t>(10 + rep));
    }

    std::vector<int32_t> cont = last;
    for (int i = 0; i < 20; ++i) cont.push_back(999000 + i);
    SequenceKVState* slot2 = nullptr;
    TEST_ASSERT(mgr->acquire_slot(99, &slot2).ok(), "acquire 99");
    MockSlotState* st2 = bind_state(slot2, states, 2 * kMiB);
    PrefixMatch match{};
    TEST_ASSERT(mgr->lookup_and_restore(*slot2, stream, cont.data(), static_cast<uint32_t>(cont.size()), &match).ok(),
                "lookup_and_restore");
    TEST_ASSERT(match.matched_tokens == 1040 && match.from_ram && match.has_leaf_snapshot, "warm hit at 1040");
    TEST_ASSERT(st2->ring == last_state->ring, "restored ring after slab recycling matches");
    mgr->release_slot(99);
    std::printf("  -> PASS (pool_free=%zu)\n", AlignedBuffer::pooled_entry_count());
}

} // namespace

int main() {
    std::printf("=== Stator v2 `src/cache` Unit & NVMe Integration Test Suite ===\n");
    std::string ssd_dir;
    if (const char* env_dir = std::getenv("STATOR_TEST_SSD_DIR"); env_dir && env_dir[0] != '\0') {
        ssd_dir = env_dir;
    } else {
        ssd_dir = (std::filesystem::temp_directory_path() / "stator_test_ssd").string();
    }

    test_blake3_vectors();
    test_wht128_and_quant();
    test_geometry_table();
    test_codec_and_snapshot_helpers();
    test_open_verify_and_views();
    test_ssd_store_v2(ssd_dir);
    test_radix_tree_policies();
    test_two_tier_manager(ssd_dir);
    test_scheduler_16_streams();
    test_snapshot_slab_pool();

    std::printf("=== ALL 10 `test_cache` SUITES PASSED CLEANLY ===\n");
    return 0;
}
