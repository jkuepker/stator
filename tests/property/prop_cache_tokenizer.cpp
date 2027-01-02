// tests/property/prop_cache_tokenizer.cpp — Deterministic-seed property tests for stator cache & tokenizer.
//
// Properties verified (zero external weights required; deterministic SplitMix64 seed):
//   1. `open_verify` / `commit_open` / `truncate` cursor, clamping, page-table & zero-leak invariants
//   2. 64-token chunk-grid & general `align_resume_len_bitwise` + `RadixPrefixTree` resume invariants
//   3. BPE `encode` / `decode` lossless roundtrip, `allow_special=false` injection safety, and
//      stack/heap `bpe_encode_piece` == naive oracle invariants (Inkling2 & Qwen4 loaders)
//   4. `WHT-128` orthogonality / self-inversion & `SuffixAutomaton` stop-truncation / history invariants
//   8-12. Global KV page pool accounting under eviction churn and colliding / concurrent prefix inserts
//   13-16. Published-page COW & pin release, restore rollback, SSD write-claim release, finite KV codec
//   17. Pages evicted from RAM while their SSD write is in flight stay restorable

#include "cache/blake3.hpp"
#include "cache/cache_internal.hpp"
#include "cache/kv_pool_views.hpp"
#include "cache/suffix_automaton.hpp"
#include "stator/kv_cache.hpp"
#include "stator/tokenizer.hpp"
#include "tokenizer/tokenizer_internal.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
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

// Deterministic SplitMix64 PRNG (reproducible across platforms & libc implementations).
struct PropRng {
    uint64_t state;
    explicit PropRng(uint64_t seed) noexcept : state(seed) {}

    uint64_t next_u64() noexcept {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    uint32_t uniform_u32(uint32_t lo, uint32_t hi) noexcept {
        if (hi <= lo) return lo;
        return lo + static_cast<uint32_t>(next_u64() % (static_cast<uint64_t>(hi - lo) + 1ULL));
    }

    float uniform_f32(float lo, float hi) noexcept {
        const double u = static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
        return static_cast<float>(static_cast<double>(lo) + u * (static_cast<double>(hi) - static_cast<double>(lo)));
    }
};

int g_failures = 0;

#define PROP_ASSERT(cond, msg)                                                                   \
    do {                                                                                         \
        if (!(cond)) {                                                                           \
            std::fprintf(stderr, "[PROP FAIL] %s:%d: %s (%s)\n", __FILE__, __LINE__, msg, #cond);\
            ++g_failures;                                                                        \
            return;                                                                              \
        }                                                                                        \
    } while (0)

// Minimal host-backed CudaDevice / CudaStream test shim for property tests.
class PropCudaDevice final : public CudaDevice {
public:
    PropCudaDevice() {
        caps_.name                      = "PropTest GB10 Shim";
        caps_.sm_major                  = 12;
        caps_.sm_minor                  = 1;
        caps_.arch_tier                 = ArchTier::Sm121a;
        caps_.integrated                = true;
        caps_.managed_memory            = true;
        caps_.pageable_host_page_tables = true;
    }
    const DeviceCapabilities& caps() const noexcept override { return caps_; }
    uint64_t current_allocated_bytes() const noexcept override { return alloc_bytes_.load(std::memory_order_relaxed); }
    uint64_t kv_budget_bytes(uint64_t requested) const noexcept override {
        constexpr uint64_t kCap = 4ULL * 1024 * 1024 * 1024;
        return requested > 0 ? std::min(requested, kCap) : kCap;
    }
    Status alloc_device(uint64_t bytes, uint64_t align, CudaBuffer* out) override {
        return alloc_host(bytes, align, MemKind::Device, out);
    }
    Status alloc_managed(uint64_t bytes, uint64_t align, CudaBuffer* out) override {
        return alloc_host(bytes, align, MemKind::Managed, out);
    }
    Status alloc_pinned_mapped(uint64_t bytes, CudaBuffer* out) override {
        return alloc_host(bytes, 128ULL, MemKind::PinnedHost, out);
    }
    Status alloc_unwired_host(uint64_t bytes, CudaBuffer* out) override {
        return alloc_host(bytes, kSsdFileAlign, MemKind::UnwiredHost, out);
    }
    void* cublaslt_handle() const noexcept override { return nullptr; }

private:
    Status alloc_host(uint64_t bytes, uint64_t alignment, MemKind kind, CudaBuffer* out) {
        if (out == nullptr || bytes == 0) return Status::Err(ErrorCode::InvalidArgument, "invalid alloc");
        const uint64_t al = std::max<uint64_t>(alignment, kSsdFileAlign);
        const uint64_t sz = align_up(bytes, al);
        void* raw = nullptr;
        if (::posix_memalign(&raw, static_cast<size_t>(al), static_cast<size_t>(sz)) != 0 || raw == nullptr) {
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
        alloc_bytes_.fetch_add(sz, std::memory_order_relaxed);
        return Status::Ok();
    }
    DeviceCapabilities    caps_{};
    std::atomic<uint64_t> alloc_bytes_{0};
};

class PropQwen4Codec final : public RecurrentStateCodec {
public:
    ModelFamily family() const noexcept override { return ModelFamily::Qwen4; }
    uint16_t    layout_version() const noexcept override { return 1; }
    uint32_t    resume_granularity() const noexcept override { return 64; }
    uint32_t    max_resume_backoff() const noexcept override { return 0; }
    uint32_t    min_pass_rows() const noexcept override { return 0; }
    bool        is_snapshot_boundary(int32_t tok) const noexcept override { return tok == 248046; }
    uint64_t    snapshot_bytes(const SequenceKVState&, uint32_t) const noexcept override { return kSsdFileAlign; }
    Status      capture(const SequenceKVState&, CudaStream&, uint32_t, RecurrentStateSnapshot* out) override {
        SnapshotSectionDesc d{snapshot_tag('G', 'D', 'N', '0'), 0, 0, 256};
        return layout_snapshot_sections(&d, 1, out);
    }
    Status restore(SequenceKVState&, CudaStream&, const RecurrentStateSnapshot&, uint32_t) override {
        return Status::Ok();
    }
};

// ============================================================================
// Property 1: open_verify / commit_open / truncate invariants
// ============================================================================
void prop_open_verify_commit_truncate(PropRng& rng) {
    std::printf("[PROP 1] open_verify / commit_open / truncate state-machine invariants...\n");

    PropCudaDevice dev;
    const uint32_t page_sizes[] = {32u, 64u, 128u, 256u};

    for (uint32_t pt : page_sizes) {
        KVGeometrySpec spec{};
        spec.num_full_layers = 2;
        spec.num_kv_heads    = 2;
        spec.head_dim        = 128;

        KVPoolGeometry geom{};
        PROP_ASSERT(KVPoolGeometry::compute(spec, KVDtype::BF16, pt, &geom).ok(), "geom compute");

        EngineConfig cfg{};
        cfg.max_num_seqs          = 4;
        cfg.max_model_len         = pt * 12u;
        cfg.kv_page_tokens        = pt;
        cfg.ram_cache_max_bytes   = geom.page_bytes * 64ULL;
        cfg.kv_dtype              = KVDtype::BF16;
        cfg.enable_prefix_cache   = false;
        cfg.enable_ring_snapshots = false;

        Hash256 fp = blake3_hash(&pt, sizeof(pt));
        std::unique_ptr<KVCacheManager> mgr;
        PROP_ASSERT(KVCacheManager::create(dev, cfg, geom, nullptr, fp, &mgr).ok(), "create mgr");

        for (uint32_t trial = 0; trial < 40; ++trial) {
            SequenceKVState* slot = nullptr;
            const uint32_t seq_id = trial + 1u;
            PROP_ASSERT(mgr->acquire_slot(seq_id, &slot).ok() && slot != nullptr, "acquire_slot");

            uint32_t model_seq_len   = 0;
            bool     model_open      = false;
            uint32_t model_open_base = 0;
            uint32_t model_open_rows = 0;

            for (uint32_t step = 0; step < 60; ++step) {
                const uint32_t action = rng.uniform_u32(0, 9);
                if (action <= 3) {
                    // open_verify (including invalid 0, > kRingMargin, and overflow cases)
                    uint32_t cand = rng.uniform_u32(0, kRingMargin + 3);
                    Status st = mgr->open_verify(*slot, cand);
                    const bool should_ok =
                        (cand >= 1u && cand <= kRingMargin && (model_seq_len + cand) <= cfg.max_model_len);
                    PROP_ASSERT(st.ok() == should_ok, "open_verify acceptance predicate");
                    PROP_ASSERT(slot->seq_len == model_seq_len, "open_verify must NEVER mutate seq_len");
                    if (should_ok) {
                        model_open      = true;
                        model_open_base = model_seq_len;
                        model_open_rows = cand;
                        const uint32_t min_pages = (model_seq_len + cand + pt - 1u) / pt;
                        PROP_ASSERT(slot->full_page_ids.size() >= min_pages, "open_verify pre-allocates pages");
                    }
                } else if (action <= 6) {
                    // commit_open (including 0, partial, exact, and > open_candidate_rows clamp test)
                    uint32_t acc = rng.uniform_u32(0, kRingMargin + 4);
                    if (!model_open) {
                        // Guard against overflowing max_model_len when no open_verify is active.
                        acc = std::min(acc, cfg.max_model_len - model_seq_len);
                        PROP_ASSERT(mgr->ensure_capacity(*slot, model_seq_len + acc).ok(), "ensure_capacity");
                    }
                    mgr->commit_open(*slot, acc);
                    if (model_open) {
                        model_seq_len = model_open_base + std::min(acc, model_open_rows);
                        model_open    = false;
                    } else {
                        model_seq_len += acc;
                    }
                    PROP_ASSERT(slot->seq_len == model_seq_len, "commit_open seq_len invariant");
                } else if (action <= 8) {
                    // truncate (including <= seq_len and > seq_len no-op)
                    const uint32_t target = rng.uniform_u32(0, model_seq_len + 16u);
                    const bool shrinks = (target < model_seq_len);
                    mgr->truncate(*slot, target);
                    model_open = false;
                    if (shrinks) {
                        model_seq_len = target;
                        const uint32_t expected_pages = (target + pt - 1u) / pt;
                        PROP_ASSERT(slot->full_page_ids.size() == expected_pages, "truncate releases trailing pages");
                    }
                    PROP_ASSERT(slot->seq_len == model_seq_len, "truncate seq_len invariant");
                } else {
                    // ensure_capacity direct growth (only when not open_verify)
                    if (!model_open && model_seq_len < cfg.max_model_len) {
                        const uint32_t grow = rng.uniform_u32(1, std::min<uint32_t>(pt * 2u, cfg.max_model_len - model_seq_len));
                        PROP_ASSERT(mgr->ensure_capacity(*slot, model_seq_len + grow).ok(), "ensure_capacity");
                        slot->seq_len += grow;
                        model_seq_len += grow;
                    }
                }

                // GPU page table mirror invariant
                const auto* gpu_pt = static_cast<const int32_t*>(slot->full_page_table_gpu.host_ptr);
                PROP_ASSERT(gpu_pt != nullptr, "page_table host_ptr non-null");
                for (size_t i = 0; i < slot->full_page_ids.size(); ++i) {
                    PROP_ASSERT(gpu_pt[i] == slot->full_page_ids[i], "page_table mirror must match full_page_ids");
                }
            }

            mgr->release_slot(seq_id);
            PROP_ASSERT(mgr->pages_used() == 0u, "zero page leaks after release_slot");
        }
    }
    std::printf("  -> PASS (160 randomized state-machine trajectories x 60 ops, 0 leaks)\n");
}

// ============================================================================
// Property 2: 64-token chunk-grid & general align_resume_len_bitwise invariants
// ============================================================================
void prop_align_resume_and_grid(PropRng& rng) {
    std::printf("[PROP 2] 64-token chunk-grid & align_resume_len_bitwise invariants...\n");

    // 2a. General align_resume_len_bitwise across 10,000 randomized inputs
    for (uint32_t i = 0; i < 10000; ++i) {
        const uint32_t prompt_len    = rng.uniform_u32(0, 4096);
        const uint32_t snapshot_len  = rng.uniform_u32(0, 4096);
        const uint32_t candidate     = (rng.uniform_u32(0, 2) == 0) ? snapshot_len : rng.uniform_u32(0, 4096);
        const uint32_t max_backoff   = rng.uniform_u32(0, 64);
        const uint32_t min_pass_rows = rng.uniform_u32(0, 32);

        const uint32_t r = align_resume_len_bitwise(prompt_len, candidate, snapshot_len, max_backoff, min_pass_rows);

        if (candidate == 0 || prompt_len == 0 || prompt_len <= min_pass_rows) {
            PROP_ASSERT(r == 0u, "degenerate inputs must return 0");
            continue;
        }
        if (r > 0u) {
            PROP_ASSERT(r < prompt_len, "resume must be strictly less than prompt_len");
            PROP_ASSERT((prompt_len - r) >= min_pass_rows, "remaining suffix must satisfy min_pass_rows");
            PROP_ASSERT(r <= candidate, "resume must never exceed candidate_resume");
            if (snapshot_len > 0u) {
                PROP_ASSERT(r <= snapshot_len, "resume must not exceed snapshot_len");
                PROP_ASSERT((snapshot_len - r) <= max_backoff, "backoff from snapshot must stay within max_backoff");
            }
        }
    }

    // 2b. Qwen4 64-token chunk-grid exactness (granularity=64, max_backoff=0, min_pass_rows=0)
    for (uint32_t i = 0; i < 2000; ++i) {
        const uint32_t m           = rng.uniform_u32(1, 64);
        const uint32_t snap_grid   = m * 64u;
        const uint32_t prompt_len  = rng.uniform_u32(1, snap_grid + 512u);
        const uint32_t r = align_resume_len_bitwise(prompt_len, snap_grid, snap_grid, 0u, 0u);
        if (prompt_len <= snap_grid) {
            PROP_ASSERT(r == 0u, "64-grid with backoff=0 cannot resume when prompt_len <= snap_grid");
        } else {
            PROP_ASSERT(r == snap_grid, "64-grid with backoff=0 resumes exactly at snap_grid");
            PROP_ASSERT((r % 64u) == 0u, "64-grid resume is a multiple of 64");
        }
    }

    // 2c. RadixPrefixTree lookup with Qwen4 64-token grid codec across randomized prompts & snapshots
    PropQwen4Codec qw_codec;
    const ResumePolicy qw_policy = ResumePolicy::from(&qw_codec);
    const Hash256 fp = blake3_hash("prop-qwen4-grid", 15);
    RadixPrefixTree tree(fp, 256, 64ULL * 1024 * 1024);

    std::vector<int32_t> base(1024);
    for (uint32_t i = 0; i < base.size(); ++i) {
        base[i] = static_cast<int32_t>(100 + (rng.next_u64() % 50000));
    }
    const int32_t pids[4] = {10, 11, 12, 13};
    tree.insert_pages(base.data(), 4, pids, false);

    // Insert snapshots at random multiples of 64
    std::unordered_set<uint32_t> snapped_lens;
    for (uint32_t m = 1; m <= 15; ++m) {
        if ((rng.next_u64() & 1u) == 0u) continue;
        const uint32_t slen = m * 64u;
        auto snap = std::make_shared<RecurrentStateSnapshot>();
        snap->entry_hash     = compute_leaf_tail_hash(base.data(), slen, fp);
        snap->build_fp       = fp;
        snap->prompt_len     = slen;
        snap->family         = ModelFamily::Qwen4;
        snap->layout_version = 1;
        SnapshotSectionDesc d{snapshot_tag('G', 'D', 'N', '0'), 0, 0, 128};
        PROP_ASSERT(layout_snapshot_sections(&d, 1, snap.get()).ok(), "layout snap");
        tree.insert_leaf_snapshot(base.data(), slen, snap, false);
        snapped_lens.insert(slen);
    }

    for (uint32_t q = 0; q < 500; ++q) {
        const uint32_t prefix_match = rng.uniform_u32(1, 1024);
        const uint32_t extra_tail   = rng.uniform_u32(0, 128);
        std::vector<int32_t> query(base.begin(), base.begin() + prefix_match);
        for (uint32_t j = 0; j < extra_tail; ++j) {
            query.push_back(900000 + static_cast<int32_t>(rng.next_u64() % 100000));
        }

        const RadixLookupResult r = tree.lookup(query.data(), static_cast<uint32_t>(query.size()),
                                                nullptr, /*require_snapshot=*/true, qw_policy);
        PROP_ASSERT((r.effective_resume % 64u) == 0u, "Qwen4 radix resume must lie on 64-token grid");
        if (r.effective_resume > 0u) {
            PROP_ASSERT(r.has_leaf_snapshot, "require_snapshot=true implies leaf snapshot hit");
            PROP_ASSERT(r.effective_resume == r.snapshot_len, "Qwen4 backoff=0 => effective_resume == snapshot_len");
            PROP_ASSERT(r.effective_resume < query.size(), "effective_resume strictly < query len");
            PROP_ASSERT(r.effective_resume <= prefix_match, "cannot match past actual shared prefix");
            PROP_ASSERT(snapped_lens.count(r.snapshot_len) == 1u, "must pick a real inserted grid snapshot");
        }
    }

    std::printf("  -> PASS (12,500 randomized alignment & 64-grid radix trials)\n");
}

// ============================================================================
// Property 3: BPE encode/decode roundtrip & naive-oracle equivalence
// ============================================================================
std::vector<int32_t> naive_bpe_encode(const std::unordered_map<std::string, int32_t>& ranks, std::string_view piece) {
    std::vector<size_t> cuts;
    cuts.reserve(piece.size() + 1);
    for (size_t i = 0; i <= piece.size(); ++i) cuts.push_back(i);

    while (cuts.size() > 2) {
        int32_t best_rank = INT32_MAX;
        size_t  best_idx  = SIZE_MAX;
        for (size_t i = 0; i + 2 < cuts.size(); ++i) {
            std::string_view merged = piece.substr(cuts[i], cuts[i + 2] - cuts[i]);
            auto it = ranks.find(std::string(merged));
            int32_t rk = (it != ranks.end()) ? it->second : -1;
            if (rk >= 0 && rk < best_rank) {
                best_rank = rk;
                best_idx  = i;
            }
        }
        if (best_idx == SIZE_MAX) break;
        cuts.erase(cuts.begin() + static_cast<std::ptrdiff_t>(best_idx + 1));
    }

    std::vector<int32_t> out;
    out.reserve(cuts.size() - 1);
    for (size_t i = 0; i + 1 < cuts.size(); ++i) {
        auto it = ranks.find(std::string(piece.substr(cuts[i], cuts[i + 1] - cuts[i])));
        out.push_back(it != ranks.end() ? it->second : -1);
    }
    return out;
}

std::string base64_encode_bytes(std::string_view s) {
    static constexpr char kB64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((s.size() + 2) / 3) * 4);
    for (size_t i = 0; i < s.size(); i += 3) {
        const uint32_t b0 = static_cast<uint8_t>(s[i]);
        const uint32_t b1 = (i + 1 < s.size()) ? static_cast<uint8_t>(s[i + 1]) : 0u;
        const uint32_t b2 = (i + 2 < s.size()) ? static_cast<uint8_t>(s[i + 2]) : 0u;
        const uint32_t tri = (b0 << 16) | (b1 << 8) | b2;
        out.push_back(kB64[(tri >> 18) & 0x3Fu]);
        out.push_back(kB64[(tri >> 12) & 0x3Fu]);
        out.push_back((i + 1 < s.size()) ? kB64[(tri >> 6) & 0x3Fu] : '=');
        out.push_back((i + 2 < s.size()) ? kB64[tri & 0x3Fu] : '=');
    }
    return out;
}

void prop_bpe_encode_decode_roundtrip(PropRng& rng) {
    std::printf("[PROP 3] BPE encode/decode roundtrip, oracle equivalence & injection safety...\n");

    // Build a deterministic synthetic BPE vocabulary (256 base bytes + 512 random multi-byte merges)
    std::vector<std::string> pieces;
    pieces.reserve(768);
    std::unordered_set<std::string> seen;
    for (int b = 0; b < 256; ++b) {
        std::string s(1, static_cast<char>(b));
        pieces.push_back(s);
        seen.insert(s);
    }
    // Common ASCII + UTF-8 fragments plus randomized merges of existing tokens
    const char* seeds[] = {"th", "he", "in", "er", "an", "re", "on", "at", "en", "nd",
                           "the", "ing", "and", "  ", "    ", "\r\n", "\xC3\xA9", "\xE4\xB8\xAD"};
    for (const char* sd : seeds) {
        std::string s(sd);
        if (seen.insert(s).second) pieces.push_back(std::move(s));
    }
    while (pieces.size() < 768) {
        const size_t a = static_cast<size_t>(rng.next_u64() % pieces.size());
        const size_t b = static_cast<size_t>(rng.next_u64() % pieces.size());
        std::string merged = pieces[a] + pieces[b];
        if (merged.size() <= 16 && seen.insert(merged).second) {
            pieces.push_back(std::move(merged));
        }
    }

    std::unordered_map<std::string, int32_t> ranks;
    ranks.reserve(pieces.size());
    for (size_t i = 0; i < pieces.size(); ++i) {
        ranks.emplace(pieces[i], static_cast<int32_t>(i));
    }

    // 3b. Full Tokenizer::load roundtrip & special-token injection safety for BOTH Inkling2 and Qwen4 loaders
    namespace fs = std::filesystem;
    const fs::path tmp_root = fs::temp_directory_path() / "stator_prop_tok";
    std::error_code ec;
    fs::remove_all(tmp_root, ec);

    // InklingTiktokenO200k fixture
    const fs::path ink_dir = tmp_root / "ink";
    fs::create_directories(ink_dir / "tiktoken", ec);
    {
        std::ofstream mf(ink_dir / "tiktoken" / "tokenizer.model", std::ios::binary);
        for (size_t i = 0; i < pieces.size(); ++i) {
            mf << base64_encode_bytes(pieces[i]) << ' ' << i << '\n';
        }
        std::ofstream cf(ink_dir / "tokenizer_config.json", std::ios::binary);
        cf << R"({"eos_token":"<|content_model_end_sampling|>","pad_token":"<|endoftext|>","added_tokens_decoder":{)"
           << R"("768":{"content":"<|endoftext|>","special":true},)"
           << R"("769":{"content":"<|content_model_end_sampling|>","special":true},)"
           << R"("770":{"content":"<|message_user|>","special":true},)"
           << R"("771":{"content":"<|content_thinking|>","special":true}}})";
    }

    // Qwen4Tiktoken fixture (with required Qwen4 control specials in tokenizer_config.json)
    const fs::path qw_dir = tmp_root / "qw4";
    fs::create_directories(qw_dir, ec);
    {
        std::ofstream mf(qw_dir / "tiktoken.model", std::ios::binary);
        for (size_t i = 0; i < pieces.size(); ++i) {
            mf << base64_encode_bytes(pieces[i]) << ' ' << i << '\n';
        }
        std::ofstream cf(qw_dir / "tokenizer_config.json", std::ios::binary);
        cf << R"({"added_tokens_decoder":{)"
           << R"("768":{"content":"<|endoftext|>","special":true},)"
           << R"("769":{"content":"<|im_start|>","special":true},)"
           << R"("770":{"content":"<|im_end|>","special":true},)"
           << R"("771":{"content":"<think>","special":true},)"
           << R"("772":{"content":"</think>","special":true},)"
           << R"("773":{"content":"<tool_call>","special":true},)"
           << R"("774":{"content":"</tool_call>","special":true}}})";
    }

    std::unique_ptr<Tokenizer> ink_tok, qw_tok;
    PROP_ASSERT(Tokenizer::load({stator::tokenizer_kind_name(TokenizerKind::InklingTiktokenO200k), ink_dir.string()}, &ink_tok).ok(),
                "load synthetic Inkling tokenizer");
    PROP_ASSERT(load_qwen4_tokenizer(TokenizerKind::Qwen4Tiktoken, qw_dir.string(), &qw_tok,
                                     /*require_canonical_vocab=*/false).ok(),
                "load synthetic Qwen4 tokenizer");

    // 3a. BPE rank-merge vs naive oracle on 600 random inputs (short <= 128 B & single-pretoken long 129..320 B)
    for (uint32_t t = 0; t < 600; ++t) {
        const bool single_long = (t >= 450);
        const uint32_t len = single_long ? rng.uniform_u32(129, 320) : rng.uniform_u32(1, 128);
        std::string piece(len, '\0');
        for (uint32_t j = 0; j < len; ++j) {
            if (single_long) {
                piece[j] = static_cast<char>('a' + rng.uniform_u32(0, 25));
            } else {
                piece[j] = (rng.uniform_u32(0, 3) == 0)
                               ? static_cast<char>(rng.uniform_u32(0, 255))
                               : static_cast<char>(rng.uniform_u32(32, 126));
            }
        }
        if (single_long) {
            PROP_ASSERT(bpe::o200k_next_pretoken_end(piece, 0) == piece.size(),
                        "long letter run stays a single >128 B pretoken");
        }
        std::vector<int32_t> fast_ids;
        PROP_ASSERT(ink_tok->encode(piece, /*allow_special=*/false, &fast_ids).ok(), "encode piece");
        std::vector<int32_t> oracle_ids;
        for (size_t pos = 0; pos < piece.size();) {
            const size_t end = bpe::o200k_next_pretoken_end(piece, pos);
            const auto sub = naive_bpe_encode(ranks, std::string_view(piece).substr(pos, end - pos));
            oracle_ids.insert(oracle_ids.end(), sub.begin(), sub.end());
            pos = end;
        }
        PROP_ASSERT(fast_ids == oracle_ids, "Tokenizer BPE encode must match naive rank-merge oracle identically");

        std::string reconstructed;
        for (int32_t id : fast_ids) {
            PROP_ASSERT(id >= 0 && static_cast<size_t>(id) < pieces.size(), "valid rank id");
            reconstructed.append(pieces[static_cast<size_t>(id)]);
        }
        PROP_ASSERT(reconstructed == piece, "BPE piece reconstruction must be byte-exact");
    }

    const std::vector<std::string> special_lits = {
        "<|endoftext|>", "<|content_model_end_sampling|>", "<|message_user|>", "<|content_thinking|>",
        "<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>"
    };

    auto check_tokenizer = [&](const Tokenizer& tok, uint32_t bpe_limit) {
        for (uint32_t t = 0; t < 300; ++t) {
            std::string s;
            const uint32_t parts = rng.uniform_u32(1, 12);
            for (uint32_t p = 0; p < parts; ++p) {
                const uint32_t mode = rng.uniform_u32(0, 4);
                if (mode == 0) {
                    // Inject a special-token literal
                    s.append(special_lits[static_cast<size_t>(rng.next_u64() % special_lits.size())]);
                } else if (mode == 1) {
                    // Valid multi-byte UTF-8
                    static const char* kUtf8[] = {"caf\xC3\xA9", "\xE4\xB8\xAD\xE6\x96\x87",
                                                  "\xF0\x9F\x9A\x80", "\xD0\x9F\xD1\x80\xD0\xB8\xD0\xB2\xD0\xB5\xD1\x82"};
                    s.append(kUtf8[static_cast<size_t>(rng.next_u64() % 4)]);
                } else if (mode == 2) {
                    // Numbers / whitespace / contractions
                    static const char* kMix[] = {"  123456789 ", " don't", " it's\r\n", "\t\tfoo_bar123\n"};
                    s.append(kMix[static_cast<size_t>(rng.next_u64() % 4)]);
                } else {
                    // Random arbitrary bytes (including non-UTF-8 bytes)
                    const uint32_t n = rng.uniform_u32(1, 16);
                    for (uint32_t k = 0; k < n; ++k) {
                        s.push_back(static_cast<char>(rng.uniform_u32(1, 255)));
                    }
                }
            }

            // allow_special == false: lossless roundtrip AND zero special token IDs emitted
            std::vector<int32_t> ord_ids;
            PROP_ASSERT(tok.encode(s, /*allow_special=*/false, &ord_ids).ok(), "encode(allow_special=false)");
            for (int32_t id : ord_ids) {
                PROP_ASSERT(id >= 0 && static_cast<uint32_t>(id) < bpe_limit,
                            "allow_special=false must NEVER emit a special token id");
            }
            PROP_ASSERT(tok.decode(ord_ids.data(), ord_ids.size(), /*skip_special=*/false) == s,
                        "decode(encode(s, false)) must equal s byte-for-byte");
            PROP_ASSERT(tok.decode(ord_ids.data(), ord_ids.size(), /*skip_special=*/true) == s,
                        "skip_special on ordinary ids must still equal s byte-for-byte");

            // allow_special == true: lossless roundtrip with skip_special=false, all IDs in bounds
            std::vector<int32_t> sp_ids;
            PROP_ASSERT(tok.encode(s, /*allow_special=*/true, &sp_ids).ok(), "encode(allow_special=true)");
            for (int32_t id : sp_ids) {
                PROP_ASSERT(id >= 0 && static_cast<uint32_t>(id) < tok.vocab_size_real(),
                            "emitted token id must be within [0, vocab_size_real)");
            }
            PROP_ASSERT(tok.decode(sp_ids.data(), sp_ids.size(), /*skip_special=*/false) == s,
                        "decode(encode(s, true), skip_special=false) must equal s byte-for-byte");
        }
    };

    check_tokenizer(*ink_tok, static_cast<uint32_t>(pieces.size()));
    check_tokenizer(*qw_tok, static_cast<uint32_t>(pieces.size()));

    fs::remove_all(tmp_root, ec);
    std::printf("  -> PASS (600 BPE oracle trials + 600 full-loader roundtrip/injection trials)\n");
}

// ============================================================================
// Property 4: WHT-128 orthogonality & SuffixAutomaton stop-truncation invariants
// ============================================================================
void prop_wht_and_suffix_automaton(PropRng& rng) {
    std::printf("[PROP 4] WHT-128 orthogonality & SuffixAutomaton stop-truncation invariants...\n");

    for (uint32_t t = 0; t < 200; ++t) {
        float a[128], b[128], ha[128], hb[128];
        float dot0 = 0.0f;
        for (int i = 0; i < 128; ++i) {
            a[i] = rng.uniform_f32(-10.0f, 10.0f);
            b[i] = rng.uniform_f32(-10.0f, 10.0f);
            ha[i] = a[i];
            hb[i] = b[i];
            dot0 += a[i] * b[i];
        }
        quant::wht128_inplace(ha);
        quant::wht128_inplace(hb);
        float dot1 = 0.0f;
        for (int i = 0; i < 128; ++i) dot1 += ha[i] * hb[i];
        PROP_ASSERT(std::fabs(dot0 - dot1) < 1e-3f, "WHT-128 must preserve inner product");
        quant::wht128_inplace(ha);
        for (int i = 0; i < 128; ++i) {
            PROP_ASSERT(std::fabs(ha[i] - a[i]) < 1e-4f, "WHT-128 must be self-inverse");
        }
    }

    const std::vector<int32_t> stops = {248044, 248046};
    auto sam = create_suffix_automaton(/*min_ngram=*/4, /*confident_match=*/12, /*max_copy_k=*/8,
                                       /*cooldown_steps=*/4, stops);
    for (uint32_t t = 0; t < 200; ++t) {
        sam->reset();
        std::vector<int32_t> hist;
        const uint32_t seg_len = rng.uniform_u32(6, 20);
        std::vector<int32_t> seg(seg_len);
        for (uint32_t i = 0; i < seg_len; ++i) {
            seg[i] = (rng.uniform_u32(0, 7) == 0) ? stops[i % stops.size()] : static_cast<int32_t>(rng.uniform_u32(1, 50));
        }
        hist.insert(hist.end(), seg.begin(), seg.end());
        hist.push_back(999);
        // Repeat a prefix of `seg` so the automaton finds a match
        const uint32_t rep = rng.uniform_u32(4, seg_len - 1u);
        hist.insert(hist.end(), seg.begin(), seg.begin() + rep);
        sam->ingest(hist.data(), hist.size());

        int32_t draft[16]{};
        const uint32_t k = sam->propose(draft, 8);
        PROP_ASSERT(k <= 8u, "proposed count must respect max_k");
        for (uint32_t i = 0; i < k; ++i) {
            for (int32_t st : stops) {
                PROP_ASSERT(draft[i] != st, "SuffixAutomaton must never propose a stop token");
            }
        }
    }
    std::printf("  -> PASS (200 WHT-128 + 200 SuffixAutomaton trials)\n");
}

// ============================================================================
// Property 5: SsdStore unaligned payload bounce-buffer zero-padding invariant
// ============================================================================
void prop_ssd_unaligned_zero_padding(PropRng& rng) {
    std::printf("[PROP 5] SsdStore unaligned payload bounce-buffer zero-padding & checksum invariants...\n");

    namespace fs = std::filesystem;
    const fs::path ssd_dir = fs::temp_directory_path() / "stator_prop_ssd_pad";
    std::error_code ec;
    fs::remove_all(ssd_dir, ec);

    const Hash256 fp = blake3_hash("prop-ssd-pad", 12);
    SsdStoreIdentity id{};
    id.family               = ModelFamily::Qwen4;
    id.layout_version       = 1;
    id.spec.num_full_layers = 2;
    id.spec.num_kv_heads    = 2;
    id.spec.head_dim        = 128;

    SsdStore ssd;
    PROP_ASSERT(ssd.init(ssd_dir.string(), fp, 128ULL * 1024 * 1024, 2, id).ok(), "SsdStore::init");

    // Pollute the AlignedBuffer slab pool with non-zero bytes so recycled slabs are dirty!
    {
        AlignedBuffer dirty;
        const uint64_t dirty_sz = 1024ULL * 1024 + kSsdFileAlign;
        PROP_ASSERT(AlignedBuffer::allocate(dirty_sz, &dirty).ok(), "alloc dirty slab");
        std::memset(dirty.ptr, 0xCC, static_cast<size_t>(dirty.size));
    }

    for (uint32_t t = 0; t < 16; ++t) {
        // Test both small (< 1 MiB) and pooled (> 1 MiB) non-16KiB-multiple payload sizes
        const uint64_t base_sz = (t < 8) ? (1024ULL * 1024) : 0ULL;
        const uint64_t payload_bytes = base_sz + rng.uniform_u32(1, 32767);
        if ((payload_bytes % kSsdFileAlign) == 0) continue;
        const uint64_t aligned_bytes = align_up(payload_bytes, kSsdFileAlign);

        std::vector<uint8_t> src(static_cast<size_t>(payload_bytes));
        for (size_t i = 0; i < src.size(); ++i) {
            src[i] = static_cast<uint8_t>(rng.next_u64() & 0xFFu);
        }
        const Hash256 ph = blake3_hash(src.data(), src.size());
        PROP_ASSERT(ssd.write_global_page(ph, 256, KVDtype::BF16, src.data(), payload_bytes).ok(),
                    "write_global_page unaligned");

        // Verify on-disk tail padding bytes [payload_bytes, aligned_bytes) are strictly zero
        const std::string ppath = ssd.page_path(ph);
        int fd = ::open(ppath.c_str(), O_RDONLY);
        PROP_ASSERT(fd >= 0, "open written .ips");
        std::vector<uint8_t> disk_tail(static_cast<size_t>(aligned_bytes - payload_bytes), 0xFF);
        ssize_t nr = ::pread(fd, disk_tail.data(), disk_tail.size(),
                             static_cast<off_t>(kSsdFileAlign + payload_bytes));
        ::close(fd);
        PROP_ASSERT(nr == static_cast<ssize_t>(disk_tail.size()), "pread tail");
        for (uint8_t b : disk_tail) {
            PROP_ASSERT(b == 0u, "unaligned bounce padding tail must be strictly zeroed on disk");
        }

        // Verify read_global_page roundtrip & BLAKE3 checksum pass
        std::vector<uint8_t> dst(static_cast<size_t>(payload_bytes), 0xEE);
        PROP_ASSERT(ssd.read_global_page(ph, 256, KVDtype::BF16, dst.data(), payload_bytes).ok(),
                    "read_global_page unaligned");
        PROP_ASSERT(dst == src, "unaligned read_global_page roundtrip must match byte-for-byte");
    }

    ssd.shutdown();
    fs::remove_all(ssd_dir, ec);
    std::printf("  -> PASS (unaligned small & pooled dirty-slab zero-padding verified)\n");
}

void prop_simdjson_schema_type_arrays_and_canon(PropRng& rng) {
    std::printf("[PROP 6] JsonSchemaGrammar type-array & canonicalize_json lifetimes (256 trials)...\n");
    std::error_code ec;
    const std::filesystem::path tmp_dir =
        std::filesystem::temp_directory_path() / ("stator_prop6_" + std::to_string(rng.next_u64()));
    std::filesystem::create_directories(tmp_dir, ec);
    {
        std::ofstream mf(tmp_dir / "tiktoken.model", std::ios::binary);
        for (int b = 0; b < 256; ++b) {
            mf << base64_encode_bytes(std::string(1, static_cast<char>(b))) << ' ' << b << '\n';
        }
        std::ofstream cf(tmp_dir / "tokenizer_config.json", std::ios::binary);
        cf << R"({"added_tokens_decoder":{)"
           << R"("256":{"content":"<|endoftext|>","special":true},)"
           << R"("257":{"content":"<|im_start|>","special":true},)"
           << R"("258":{"content":"<|im_end|>","special":true},)"
           << R"("259":{"content":"<think>","special":true},)"
           << R"("260":{"content":"</think>","special":true},)"
           << R"("261":{"content":"<tool_call>","special":true},)"
           << R"("262":{"content":"</tool_call>","special":true}}})";
    }
    std::unique_ptr<Tokenizer> tok;
    PROP_ASSERT(load_qwen4_tokenizer(TokenizerKind::Qwen4Tiktoken, tmp_dir.string(), &tok,
                                     /*require_canonical_vocab=*/false).ok() && tok != nullptr,
                "load minimal synthetic tokenizer");
    static const char* kTypes[] = {"string", "integer", "number", "boolean", "null"};

    for (int t = 0; t < 256; ++t) {
        int cnt = static_cast<int>(rng.uniform_u32(1, 4));
        std::string arr_json = "[";
        for (int i = 0; i < cnt; ++i) {
            if (i > 0) arr_json += ",";
            arr_json += "\"";
            arr_json += kTypes[rng.uniform_u32(0, 4)];
            arr_json += "\"";
        }
        arr_json += "]";

        std::string schema = "{\"type\":\"object\",\"properties\":{\"v\":{\"type\":" + arr_json +
                             "}},\"required\":[\"v\"],\"additionalProperties\":false}";
        std::unique_ptr<JsonSchemaGrammar> g;
        Status st = JsonSchemaGrammar::compile(*tok, schema, &g);
        PROP_ASSERT(st.ok() && g != nullptr, "JsonSchemaGrammar::compile type-array failed");

        std::vector<uint32_t> mask((tok->vocab_size_real() + 31) / 32, 0);
        g->compute_allowed_mask(mask.data(), mask.size());
        uint32_t allowed_any = 0;
        for (uint32_t w : mask) allowed_any |= w;
        PROP_ASSERT(allowed_any != 0, "compiled schema mask must allow at least one token");

        std::string nested = "{\"z\":" + arr_json + ",\"a\":{\"k\":1,\"b\":[true,false,null]}}";
        std::string c1, c2;
        PROP_ASSERT(detail::canonicalize_json(nested, true, &c1).ok(), "canonicalize_json sort");
        PROP_ASSERT(detail::canonicalize_json(c1, true, &c2).ok(), "canonicalize_json idempotent");
        PROP_ASSERT(c1 == c2, "canonicalize_json must be idempotent");
    }
    std::filesystem::remove_all(tmp_dir, ec);
    std::printf("  -> PASS (256 type-array schemas & nested canonicalization verified)\n");
}

// ----------------------------------------------------------------------------
// PROP 7: v0.15 device-allocated KV slab (`STATOR_NO_V15_KV_DEVICE`) COW + prefix roundtrip
// ----------------------------------------------------------------------------
void prop_kv_device_slab_roundtrip(PropRng& rng) {
    std::printf("[PROP 7] Device KV slab (`alloc_device` vs `STATOR_NO_V15_KV_DEVICE=1`) COW & page-view parity...\n");
    std::unique_ptr<CudaDevice> dev;
    std::unique_ptr<CudaStream> stream;
    if (!CudaDevice::create(&dev, 0).ok() || !CudaStream::create(*dev, &stream).ok()) {
        std::printf("  -> SKIP (no CUDA device)\n");
        return;
    }

    struct MiniCodec final : public RecurrentStateCodec {
        ModelFamily family() const noexcept override { return ModelFamily::Qwen4; }
        uint16_t layout_version() const noexcept override { return 1u; }
        uint32_t resume_granularity() const noexcept override { return 64u; }
        uint32_t max_resume_backoff() const noexcept override { return 64u; }
        uint32_t min_pass_rows() const noexcept override { return 1u; }
        bool     is_snapshot_boundary(int32_t) const noexcept override { return true; }
        uint64_t snapshot_bytes(const SequenceKVState&, uint32_t) const noexcept override { return 0u; }
        Status   capture(const SequenceKVState&, CudaStream&, uint32_t, RecurrentStateSnapshot*) override {
            return Status::Ok();
        }
        Status   restore(SequenceKVState&, CudaStream&, const RecurrentStateSnapshot&, uint32_t) override {
            return Status::Ok();
        }
    } codec;

    KVGeometrySpec gs{};
    gs.num_full_layers      = 2;
    gs.num_kv_heads         = 2;
    gs.head_dim             = 64;
    gs.index_key_dim        = 0;
    gs.index_compress_ratio = 0;
    KVPoolGeometry geom{};
    PROP_ASSERT(KVPoolGeometry::compute(gs, KVDtype::BF16, 64, &geom).ok(), "KVPoolGeometry::compute failed");

    const char* prev_kv_dev = std::getenv("STATOR_NO_V15_KV_DEVICE");
    const bool  had_kv_dev  = prev_kv_dev != nullptr;
    const std::string sav   = had_kv_dev ? std::string(prev_kv_dev) : std::string();

    std::vector<std::vector<uint8_t>> mode_reads(2);
    for (int mode = 0; mode < 2; ++mode) {
        if (mode == 0) {
            unsetenv("STATOR_NO_V15_KV_DEVICE");
        } else {
            setenv("STATOR_NO_V15_KV_DEVICE", "1", 1);
        }
        EngineConfig cfg{};
        cfg.max_num_seqs          = 4;
        cfg.max_model_len         = 256;
        cfg.kv_page_tokens        = 64;
        cfg.kv_budget_bytes       = 16ULL * 1024 * 1024;
        cfg.kv_dtype              = KVDtype::BF16;
        cfg.enable_prefix_cache   = true;
        cfg.enable_ring_snapshots = false;

        Hash256 fp = blake3_hash("prop-kv-dev", 11);
        std::unique_ptr<KVCacheManager> mgr;
        PROP_ASSERT(KVCacheManager::create(*dev, cfg, geom, &codec, fp, &mgr).ok(), "KVCacheManager::create failed");

        SequenceKVState* s1 = nullptr;
        PROP_ASSERT(mgr->acquire_slot(1, &s1).ok(), "acquire slot 1");
        PROP_ASSERT(mgr->ensure_capacity(*s1, 96).ok(), "ensure_capacity s1");

        // Write deterministic pattern into K plane of layer 0 for page 0 & page 1 on GPU.
        const FullLayerKVViews kv0 = get_full_layer_kv_views(*mgr, *s1, 0);
        PROP_ASSERT(kv0.kv_cache_k.valid(), "kv_cache_k valid");
        const uint64_t plane_bytes = static_cast<uint64_t>(gs.num_kv_heads) * 64u * gs.head_dim * 2u;
        std::vector<uint8_t> pat0(static_cast<size_t>(plane_bytes));
        for (size_t i = 0; i < pat0.size(); ++i) {
            pat0[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xFFu);
        }
        const uint64_t off_p0 = static_cast<uint64_t>(s1->full_page_ids[0]) * plane_bytes;
        const uint64_t off_p1 = static_cast<uint64_t>(s1->full_page_ids[1]) * plane_bytes;
        PROP_ASSERT(stream->copy_h2d_async(kv0.kv_cache_k.slice(off_p0, plane_bytes), pat0.data(), plane_bytes).ok(),
                    "h2d p0");
        PROP_ASSERT(stream->copy_h2d_async(kv0.kv_cache_k.slice(off_p1, plane_bytes), pat0.data(), plane_bytes).ok(),
                    "h2d p1");
        PROP_ASSERT(stream->synchronize().ok(), "sync after h2d");

        s1->seq_len = 96;
        std::vector<int32_t> toks(96);
        for (uint32_t i = 0; i < 96; ++i) toks[i] = static_cast<int32_t>(1000 + i);
        PROP_ASSERT(mgr->capture_prompt_snapshot(*s1, *stream, toks.data(), 96).ok(), "capture s1");

        // Acquire second slot matching 64 tokens + extra token -> COW copies tail page if shared.
        SequenceKVState* s2 = nullptr;
        PROP_ASSERT(mgr->acquire_slot(2, &s2).ok(), "acquire slot 2");
        PrefixMatch m{};
        std::vector<int32_t> cont(toks.begin(), toks.begin() + 64);
        cont.push_back(9999);
        PROP_ASSERT(mgr->lookup_and_restore(*s2, *stream, cont.data(), static_cast<uint32_t>(cont.size()), &m).ok(),
                    "restore s2");
        PROP_ASSERT(m.matched_tokens == 64 && s2->full_page_ids.size() == 1, "matched 64");
        PROP_ASSERT(mgr->ensure_capacity(*s2, 128).ok(), "ensure_capacity s2");

        // Verify page 0 & page 1 from s1 are intact and readable from GPU/managed slab.
        const uint64_t off_chk = static_cast<uint64_t>(s1->full_page_ids[0]) * plane_bytes;
        mode_reads[mode].resize(static_cast<size_t>(plane_bytes));
        PROP_ASSERT(stream->copy_d2h_async(mode_reads[mode].data(), kv0.kv_cache_k.slice(off_chk, plane_bytes),
                                           plane_bytes).ok(),
                    "d2h verify");
        PROP_ASSERT(stream->synchronize().ok(), "sync after d2h");
        PROP_ASSERT(mode_reads[mode] == pat0, "kv pool device/managed contents match uploaded pattern");
        mgr->release_slot(1);
        mgr->release_slot(2);
    }
    if (had_kv_dev) setenv("STATOR_NO_V15_KV_DEVICE", sav.c_str(), 1);
    else unsetenv("STATOR_NO_V15_KV_DEVICE");

    PROP_ASSERT(mode_reads[0] == mode_reads[1], "alloc_device and alloc_managed modes produce byte-identical KV data");
    (void)rng;
    std::printf("  -> PASS (alloc_device vs alloc_managed byte-identical)\n");
}

// ============================================================================
// Properties 8-11: global KV page pool accounting (pages_used double-count & orphaned radix pages)
// ============================================================================
constexpr uint32_t kPoolPageTokens = 64;

// No-op stream: without a codec the pool never touches it.
class PropCudaStream final : public CudaStream {
public:
    void*    raw_stream() const noexcept override { return nullptr; }
    Status   copy_h2d_async(const BufferView&, const void*, uint64_t) override { return Status::Ok(); }
    Status   copy_d2h_async(void*, const BufferView&, uint64_t) override { return Status::Ok(); }
    Status   copy_d2d_async(const BufferView&, const BufferView&, uint64_t) override { return Status::Ok(); }
    Status   memset_async(const BufferView&, int, uint64_t) override { return Status::Ok(); }
    Status   record_event(uint64_t*) override { return Status::Ok(); }
    Status   wait_event(uint64_t) override { return Status::Ok(); }
    uint64_t completed_event_value() const noexcept override { return 0; }
    Status   synchronize() override { return Status::Ok(); }
    bool     has_graph(const GraphKey&) const noexcept override { return false; }
    Status   capture_and_launch(const GraphKey&, const std::function<Status()>&) override { return Status::Ok(); }
    Status   launch_graph(const GraphKey&) override { return Status::Ok(); }
    void     invalidate_graphs() noexcept override {}
    double   last_gpu_duration_us() const noexcept override { return 0.0; }
};

std::unique_ptr<KVCacheManager> make_pool_mgr(CudaDevice& dev, uint32_t pool_pages,
                                              const std::string& ssd_dir = std::string()) {
    KVGeometrySpec gs{};
    gs.num_full_layers = 1;
    gs.num_kv_heads    = 2;
    gs.head_dim        = 32;
    KVPoolGeometry geom{};
    if (!KVPoolGeometry::compute(gs, KVDtype::BF16, kPoolPageTokens, &geom).ok()) return nullptr;

    EngineConfig cfg{};
    cfg.max_num_seqs          = 4;
    cfg.max_model_len         = kPoolPageTokens * pool_pages;
    cfg.kv_page_tokens        = kPoolPageTokens;
    cfg.kv_budget_bytes       = geom.page_bytes * pool_pages;
    cfg.kv_dtype              = KVDtype::BF16;
    cfg.enable_prefix_cache   = true;
    cfg.enable_ring_snapshots = false;
    cfg.ssd_cache_dir         = ssd_dir;
    cfg.ssd_cache_max_bytes   = 64ULL * 1024 * 1024;
    cfg.ssd_io_threads        = 4;
    std::unique_ptr<KVCacheManager> mgr;
    if (!KVCacheManager::create(dev, cfg, geom, nullptr, blake3_hash("prop-kv-pool", 12), &mgr).ok()) return nullptr;
    return mgr;
}

// `pages` full pages plus one extra token, so a later lookup can resume past the last full page.
std::vector<int32_t> pool_prompt(uint32_t id, uint32_t pages) {
    std::vector<int32_t> toks(pages * kPoolPageTokens + 1u);
    for (uint32_t i = 0; i < toks.size(); ++i) toks[i] = static_cast<int32_t>(id * 100000u + i);
    return toks;
}

// Allocate and publish a prompt WITHOUT a prior lookup: exactly what two requests that looked up the same
// prefix before either inserted it will do.
Status prefill_cold(KVCacheManager& mgr, CudaStream& stream, SequenceKVState& slot,
                    const std::vector<int32_t>& toks) {
    const uint32_t len = static_cast<uint32_t>(toks.size());
    Status st = mgr.ensure_capacity(slot, len);
    if (!st.ok()) return st;
    slot.seq_len = len;
    return mgr.capture_prompt_snapshot(slot, stream, toks.data(), len);
}

bool pool_consistent(const KVCacheManager& mgr) {
    const KVPoolPageStats s = kv_pool_page_stats(mgr);
    const bool ok = s.pages_used <= s.total_pages && s.pages_used + s.free_pages == s.total_pages &&
                    s.live_pages == s.pages_used && s.radix_pages == s.radix_tree_ram_pages;
    if (!ok) {
        std::fprintf(stderr, "  pool: total=%u free=%u used=%u radix=%u referenced=%u live=%u tree=%u\n",
                     s.total_pages, s.free_pages, s.pages_used, s.radix_pages, s.referenced_pages, s.live_pages,
                     s.radix_tree_ram_pages);
    }
    return ok;
}

// No slot held and no SSD write pending: only the prefix cache may own pages.
bool pool_idle_consistent(const KVCacheManager& mgr) {
    const KVPoolPageStats s = kv_pool_page_stats(mgr);
    return pool_consistent(mgr) && s.referenced_pages == 0u && s.pages_used == s.radix_pages &&
           s.free_pages + s.radix_pages == s.total_pages;
}

// Every page must still be obtainable by a single sequence (cached pages are evictable once unreferenced).
bool pool_fully_allocatable(KVCacheManager& mgr) {
    SequenceKVState* slot = nullptr;
    if (!mgr.acquire_slot(999999u, &slot).ok()) return false;
    const Status st = mgr.ensure_capacity(*slot, mgr.pages_total() * kPoolPageTokens);
    const bool ok = st.ok() && mgr.pages_used() == mgr.pages_total() && pool_consistent(mgr);
    mgr.release_slot(999999u);
    return ok;
}

void prop_kv_pool_eviction_accounting(PropRng& rng) {
    std::printf("[PROP 8] pages_used <= total_pages under heavy eviction churn...\n");
    PropCudaDevice dev;
    PropCudaStream stream;
    auto mgr = make_pool_mgr(dev, 6);
    PROP_ASSERT(mgr != nullptr, "create mgr");

    for (uint32_t round = 0; round < 500; ++round) {
        SequenceKVState* slot = nullptr;
        PROP_ASSERT(mgr->acquire_slot(round + 1u, &slot).ok(), "acquire_slot");
        const std::vector<int32_t> toks = pool_prompt(round + 1u, rng.uniform_u32(1, 4));
        PROP_ASSERT(prefill_cold(*mgr, stream, *slot, toks).ok(), "unique prefill must always fit");
        PROP_ASSERT(mgr->pages_used() <= mgr->pages_total(), "pages_used <= total_pages while held");
        PROP_ASSERT(pool_consistent(*mgr), "pool accounting while held");
        mgr->release_slot(round + 1u);
        PROP_ASSERT(pool_idle_consistent(*mgr), "idle pool accounting after release");
    }
    PROP_ASSERT(pool_fully_allocatable(*mgr), "whole pool allocatable after churn");
    std::printf("  -> PASS (500 eviction rounds)\n");
}

void prop_kv_pool_colliding_prefix(PropRng& rng) {
    std::printf("[PROP 9] colliding prefix inserts never orphan pages or exhaust the pool...\n");
    PropCudaDevice dev;
    PropCudaStream stream;
    auto mgr = make_pool_mgr(dev, 12);
    PROP_ASSERT(mgr != nullptr, "create mgr");

    // Far more colliding rounds than there are pages.
    for (uint32_t round = 0; round < 200; ++round) {
        const std::vector<int32_t> toks = pool_prompt(1u + rng.uniform_u32(0, 1), 2);
        SequenceKVState* a = nullptr;
        SequenceKVState* b = nullptr;
        PROP_ASSERT(mgr->acquire_slot(1, &a).ok() && mgr->acquire_slot(2, &b).ok(), "acquire a, b");
        PROP_ASSERT(prefill_cold(*mgr, stream, *a, toks).ok(), "prefill a");
        PROP_ASSERT(prefill_cold(*mgr, stream, *b, toks).ok(), "prefill b");
        // A later turn of either request re-publishes the same prefix.
        const uint32_t len = static_cast<uint32_t>(toks.size());
        PROP_ASSERT(mgr->capture_prompt_snapshot(*a, stream, toks.data(), len).ok(), "recapture a");
        PROP_ASSERT(mgr->capture_prompt_snapshot(*b, stream, toks.data(), len).ok(), "recapture b");
        PROP_ASSERT(pool_consistent(*mgr), "accounting with both holders live");

        const uint32_t first = 1u + rng.uniform_u32(0, 1);
        mgr->release_slot(first);
        PROP_ASSERT(pool_consistent(*mgr), "accounting with one holder released");
        mgr->release_slot(3u - first);
        PROP_ASSERT(pool_idle_consistent(*mgr), "idle pool accounting after colliding inserts");
    }
    PROP_ASSERT(pool_fully_allocatable(*mgr), "whole pool allocatable after colliding inserts");

    // The first published page stays canonical and keeps serving later requests; the duplicate stays private.
    auto fresh = make_pool_mgr(dev, 8);
    PROP_ASSERT(fresh != nullptr, "create mgr");
    const std::vector<int32_t> toks = pool_prompt(7, 1);
    SequenceKVState* a = nullptr;
    SequenceKVState* b = nullptr;
    PROP_ASSERT(fresh->acquire_slot(1, &a).ok() && fresh->acquire_slot(2, &b).ok(), "acquire a, b");
    PROP_ASSERT(prefill_cold(*fresh, stream, *a, toks).ok() && prefill_cold(*fresh, stream, *b, toks).ok(), "prefill");
    const int32_t canonical = a->full_page_ids[0];
    PROP_ASSERT(b->full_page_ids[0] != canonical, "live duplicate is never stolen from its holder");
    fresh->release_slot(1);
    fresh->release_slot(2);
    SequenceKVState* c = nullptr;
    PROP_ASSERT(fresh->acquire_slot(3, &c).ok(), "acquire c");
    PrefixMatch m{};
    PROP_ASSERT(fresh->lookup_and_restore(*c, stream, toks.data(), static_cast<uint32_t>(toks.size()), &m).ok(),
                "restore c");
    PROP_ASSERT(m.from_ram && !c->full_page_ids.empty() && c->full_page_ids[0] == canonical, "canonical page hit");
    fresh->release_slot(3);
    PROP_ASSERT(pool_idle_consistent(*fresh), "idle pool accounting");
    std::printf("  -> PASS (200 colliding rounds on a 12-page pool)\n");
}

void prop_kv_pool_randomized_churn(PropRng& rng) {
    std::printf("[PROP 10] randomized multi-slot pool churn (shared/unique prefixes, truncate, COW)...\n");
    PropCudaDevice dev;
    PropCudaStream stream;
    for (uint32_t trial = 0; trial < 20; ++trial) {
        auto mgr = make_pool_mgr(dev, rng.uniform_u32(6, 16));
        PROP_ASSERT(mgr != nullptr, "create mgr");
        SequenceKVState* slots[4] = {};
        std::vector<int32_t> prompts[4];
        uint32_t next_unique = 1000;

        for (uint32_t step = 0; step < 400; ++step) {
            const uint32_t i = rng.uniform_u32(0, 3);
            bool drop = false;
            if (slots[i] == nullptr) {
                PROP_ASSERT(mgr->acquire_slot(i + 1u, &slots[i]).ok(), "acquire_slot");
                const uint32_t id = rng.uniform_u32(0, 2) == 0 ? next_unique++ : rng.uniform_u32(1, 3);
                prompts[i] = pool_prompt(id, rng.uniform_u32(1, 3));
                const uint32_t len = static_cast<uint32_t>(prompts[i].size());
                Status st = Status::Ok();
                if (rng.uniform_u32(0, 1) == 0) {
                    PrefixMatch m{};
                    st = mgr->lookup_and_restore(*slots[i], stream, prompts[i].data(), len, &m);
                }
                if (st.ok()) st = prefill_cold(*mgr, stream, *slots[i], prompts[i]);
                PROP_ASSERT(st.ok() || st.code == ErrorCode::OutOfMemory, "prefill status");
                drop = !st.ok();
            } else {
                const uint32_t action = rng.uniform_u32(0, 3);
                const uint32_t len = static_cast<uint32_t>(prompts[i].size());
                if (action == 0) {
                    // Only republish while the slot still covers the whole prompt.
                    if (slots[i]->seq_len >= len) {
                        PROP_ASSERT(mgr->capture_prompt_snapshot(*slots[i], stream, prompts[i].data(), len).ok(),
                                    "recapture");
                    }
                } else if (action == 1) {
                    mgr->truncate(*slots[i], rng.uniform_u32(0, slots[i]->seq_len));
                } else if (action == 2) {
                    const Status st = mgr->ensure_capacity(*slots[i], slots[i]->seq_len + 1u);
                    PROP_ASSERT(st.ok() || st.code == ErrorCode::OutOfMemory ||
                                st.code == ErrorCode::ContextOverflow, "grow status");
                } else {
                    drop = true;
                }
            }
            if (drop) {
                mgr->release_slot(i + 1u);
                slots[i] = nullptr;
            }
            PROP_ASSERT(pool_consistent(*mgr), "pool accounting after every operation");
        }
        for (uint32_t i = 0; i < 4; ++i) mgr->release_slot(i + 1u);
        PROP_ASSERT(pool_idle_consistent(*mgr), "idle pool accounting");
        PROP_ASSERT(pool_fully_allocatable(*mgr), "no pages lost");
    }
    std::printf("  -> PASS (20 trials x 400 ops)\n");
}

void prop_kv_pool_concurrent_ssd_restore() {
    std::printf("[PROP 11] concurrent SSD restores of one prefix do not orphan pages...\n");
    const std::string dir = "prop_kv_pool_ssd";
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    PropCudaDevice dev;
    PropCudaStream stream;
    const std::vector<int32_t> toks = pool_prompt(42, 4);
    const uint32_t len = static_cast<uint32_t>(toks.size());
    {
        auto writer = make_pool_mgr(dev, 12, dir);
        PROP_ASSERT(writer != nullptr, "create writer");
        SequenceKVState* s = nullptr;
        PROP_ASSERT(writer->acquire_slot(1, &s).ok(), "acquire writer slot");
        PROP_ASSERT(prefill_cold(*writer, stream, *s, toks).ok(), "seed SSD");
        writer->release_slot(1);
        flush_kv_cache_async_writes(*writer);
        PROP_ASSERT(pool_idle_consistent(*writer), "idle after SSD writeback");
    }
    uint32_t double_cold = 0;
    for (uint32_t iter = 0; iter < 64; ++iter) {
        auto mgr = make_pool_mgr(dev, 12, dir);  // cold RAM, warm SSD
        PROP_ASSERT(mgr != nullptr, "create reader");
        SequenceKVState* s[2] = {};
        PROP_ASSERT(mgr->acquire_slot(1, &s[0]).ok() && mgr->acquire_slot(2, &s[1]).ok(), "acquire readers");
        std::atomic<uint32_t> ready{0};
        Status st[2];
        PrefixMatch m[2];
        auto restore = [&](uint32_t k) {
            ready.fetch_add(1);
            while (ready.load() < 2u) std::this_thread::yield();
            PropCudaStream local;
            st[k] = mgr->lookup_and_restore(*s[k], local, toks.data(), len, &m[k]);
        };
        std::thread t(restore, 1u);
        restore(0u);
        t.join();
        PROP_ASSERT(st[0].ok() && st[1].ok(), "restore status");
        PROP_ASSERT(m[0].matched_tokens > 0 && m[1].matched_tokens > 0, "both restored");
        if (m[0].from_ssd && m[1].from_ssd) ++double_cold;
        mgr->release_slot(1);
        mgr->release_slot(2);
        PROP_ASSERT(pool_idle_consistent(*mgr), "idle pool accounting after concurrent restore");
    }
    std::filesystem::remove_all(dir, ec);
    std::printf("  -> PASS (64 races, %u with both readers cold)\n", double_cold);
}

void prop_kv_pool_concurrent_prefill_evict() {
    std::printf("[PROP 12] concurrent colliding/unique prefills under eviction + SSD writeback...\n");
    const std::string dir = "prop_kv_pool_concurrent_ssd";
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    PropCudaDevice dev;
    auto mgr = make_pool_mgr(dev, 12, dir);
    PROP_ASSERT(mgr != nullptr, "create mgr");

    constexpr uint32_t kThreads = 3;   // < 4 so async SSD writeback stays active during concurrent churn
    constexpr uint32_t kIters   = 40;  // 120 prefills x 2 pages = 20x pool capacity
    std::atomic<uint32_t> failures{0};
    std::atomic<uint32_t> ooms{0};
    std::vector<std::thread> threads;
    threads.reserve(kThreads);
    for (uint32_t t = 0; t < kThreads; ++t) {
        threads.emplace_back([&, t]() {
            PropCudaStream local;
            for (uint32_t iter = 0; iter < kIters; ++iter) {
                const uint32_t seq_id = t * 1000u + iter + 1u;
                SequenceKVState* s = nullptr;
                if (!mgr->acquire_slot(seq_id, &s).ok()) {
                    failures.fetch_add(1);
                    return;
                }
                // Alternate colliding shared prefixes (id 1..2) and unique evict-forcing prefixes.
                const uint32_t prompt_id = (iter % 2u == 0u) ? (1u + ((iter / 2u) % 2u)) : (1000u + seq_id);
                const std::vector<int32_t> toks = pool_prompt(prompt_id, 2);
                const Status st = prefill_cold(*mgr, local, *s, toks);
                if (!st.ok()) {
                    if (st.code == ErrorCode::OutOfMemory) {
                        ooms.fetch_add(1);
                    } else {
                        failures.fetch_add(1);
                    }
                }
                if (mgr->pages_used() > mgr->pages_total()) {
                    failures.fetch_add(1);
                }
                mgr->release_slot(seq_id);
            }
        });
    }
    for (auto& th : threads) th.join();
    flush_kv_cache_async_writes(*mgr);
    PROP_ASSERT(failures.load() == 0u, "zero failures / bounds violations under concurrency");
    PROP_ASSERT(pool_idle_consistent(*mgr), "idle pool accounting after concurrent prefill/evict");
    PROP_ASSERT(pool_fully_allocatable(*mgr), "whole pool allocatable after concurrent prefill/evict");
    std::filesystem::remove_all(dir, ec);
    std::printf("  -> PASS (3 threads x 40 prefills, %u transient OOMs)\n", ooms.load());
}

// ============================================================================
// Properties 13-16: Round 1 adversarial findings on KVCacheManagerImpl
// ============================================================================
uint8_t* pool_k_page(const KVCacheManager& mgr, const SequenceKVState& slot, size_t idx, uint64_t* bytes) {
    const FullLayerKVViews v = get_full_layer_kv_views(mgr, slot, 0);
    *bytes = v.kv_cache_k.size / mgr.pages_total();
    return static_cast<uint8_t*>(v.kv_cache_k.host_ptr) + static_cast<uint64_t>(slot.full_page_ids[idx]) * *bytes;
}

// Codec whose restore() fails on demand.
class FailingRestoreCodec final : public RecurrentStateCodec {
public:
    bool        fail = false;
    ModelFamily family() const noexcept override { return ModelFamily::Qwen4; }
    uint16_t    layout_version() const noexcept override { return 1; }
    uint32_t    resume_granularity() const noexcept override { return 1; }
    uint32_t    max_resume_backoff() const noexcept override { return 0; }
    uint32_t    min_pass_rows() const noexcept override { return 1; }
    bool        is_snapshot_boundary(int32_t) const noexcept override { return false; }
    uint64_t    snapshot_bytes(const SequenceKVState&, uint32_t) const noexcept override { return kSsdFileAlign; }
    Status      capture(const SequenceKVState&, CudaStream&, uint32_t, RecurrentStateSnapshot* out) override {
        SnapshotSectionDesc d{snapshot_tag('G', 'D', 'N', '0'), 0, 0, 256};
        return layout_snapshot_sections(&d, 1, out);
    }
    Status restore(SequenceKVState&, CudaStream&, const RecurrentStateSnapshot&, uint32_t) override {
        return fail ? Status::Err(ErrorCode::BackendError, "injected restore failure") : Status::Ok();
    }
};

// A page served by the prefix cache is immutable even when one slot is its only holder; the page a slot moves away from
// must become evictable again.
void prop_kv_pool_in_radix_cow(PropRng& rng) {
    std::printf("[PROP 13] published pages are copied on write; COW / truncate release their radix pin...\n");
    PropCudaDevice dev;
    PropCudaStream stream;
    for (uint32_t trial = 0; trial < 64; ++trial) {
        auto mgr = make_pool_mgr(dev, 8);
        PROP_ASSERT(mgr != nullptr, "create mgr");
        const uint32_t pages = rng.uniform_u32(1, 3);
        const std::vector<int32_t> toks = pool_prompt(500u + trial, pages);
        SequenceKVState* a = nullptr;
        PROP_ASSERT(mgr->acquire_slot(1, &a).ok() && prefill_cold(*mgr, stream, *a, toks).ok(), "publish prefix");
        uint64_t pb = 0;
        for (uint32_t i = 0; i < pages; ++i) {
            uint8_t* k = pool_k_page(*mgr, *a, i, &pb);
            std::memset(k, static_cast<int>(0x10u + i), static_cast<size_t>(pb));
        }
        const std::vector<int32_t> canonical = a->full_page_ids;

        // Rewind into a published page, then write past the cut.
        const uint32_t cut = rng.uniform_u32(0, pages * kPoolPageTokens - 1u);
        mgr->truncate(*a, cut);
        PROP_ASSERT(mgr->ensure_capacity(*a, pages * kPoolPageTokens).ok(), "regrow after truncate");
        const uint32_t first_w = cut / kPoolPageTokens;
        for (uint32_t i = 0; i < pages; ++i) {
            PROP_ASSERT((a->full_page_ids[i] == canonical[i]) == (i < first_w), "exactly the written pages are private");
        }
        const uint8_t* cow = pool_k_page(*mgr, *a, first_w, &pb);
        if (cut % kPoolPageTokens != 0u) {
            PROP_ASSERT(cow[0] == 0x10u + first_w && cow[pb - 1u] == 0x10u + first_w, "COW keeps the page contents");
        }
        for (uint32_t i = first_w; i < pages; ++i) {
            std::memset(pool_k_page(*mgr, *a, i, &pb), 0xEE, static_cast<size_t>(pb));
        }
        const auto* table = static_cast<const int32_t*>(a->full_page_table_gpu.host_ptr);
        PROP_ASSERT(std::equal(a->full_page_ids.begin(), a->full_page_ids.end(), table), "GPU page table follows COW");

        SequenceKVState* b = nullptr;
        PrefixMatch m{};
        PROP_ASSERT(mgr->acquire_slot(2, &b).ok(), "acquire b");
        PROP_ASSERT(mgr->lookup_and_restore(*b, stream, toks.data(), static_cast<uint32_t>(toks.size()), &m).ok() &&
                        m.matched_tokens == pages * kPoolPageTokens, "prefix still cached");
        for (uint32_t i = 0; i < pages; ++i) {
            const uint8_t* k = pool_k_page(*mgr, *b, i, &pb);
            PROP_ASSERT(k[0] == 0x10u + i && k[pb - 1u] == 0x10u + i, "cached prefix was not overwritten");
        }
        mgr->release_slot(2);

        // Slot 1 still lives: every page it gave up must be evictable, so the rest of the pool is allocatable.
        SequenceKVState* c = nullptr;
        PROP_ASSERT(mgr->acquire_slot(3, &c).ok(), "acquire c");
        const uint32_t held = static_cast<uint32_t>(a->full_page_ids.size());
        PROP_ASSERT(mgr->ensure_capacity(*c, (mgr->pages_total() - held) * kPoolPageTokens).ok(), "no leaked radix pins");
        PROP_ASSERT(pool_consistent(*mgr), "pool accounting");

        mgr->truncate(*a, 0u);
        mgr->release_slot(3);
        mgr->release_slot(1);
        PROP_ASSERT(pool_idle_consistent(*mgr), "idle pool accounting");
    }

    // Pool exhausted: a page shared with the cache only is taken private in place instead of failing the request.
    auto mgr = make_pool_mgr(dev, 4);
    PROP_ASSERT(mgr != nullptr, "create mgr");
    SequenceKVState* a = nullptr;
    const std::vector<int32_t> toks = pool_prompt(7, 3);  // 3 full pages + 1 token: the whole 4-page pool
    PROP_ASSERT(mgr->acquire_slot(1, &a).ok() && prefill_cold(*mgr, stream, *a, toks).ok(), "fill the pool");
    a->seq_len = 2u * kPoolPageTokens + 5u;  // rewind without returning any page
    PROP_ASSERT(mgr->ensure_capacity(*a, static_cast<uint32_t>(toks.size())).ok(), "in-place detach under exhaustion");
    PROP_ASSERT(kv_pool_page_stats(*mgr).radix_pages == 2u && pool_consistent(*mgr), "written page left the cache");
    mgr->release_slot(1);
    PROP_ASSERT(pool_idle_consistent(*mgr) && pool_fully_allocatable(*mgr), "idle after detach");
    std::printf("  -> PASS (64 rewinds + exhausted pool)\n");
}

// lookup_and_restore failing after the pages were attached returns an EMPTY slot and leaks neither pages nor pins.
void prop_kv_pool_restore_rollback(PropRng& rng) {
    std::printf("[PROP 14] lookup_and_restore tail failures roll the slot back...\n");
    PropCudaDevice dev;
    PropCudaStream stream;
    KVGeometrySpec gs{};
    gs.num_full_layers = 1;
    gs.num_kv_heads    = 1;
    gs.head_dim        = 32;
    KVPoolGeometry geom{};
    PROP_ASSERT(KVPoolGeometry::compute(gs, KVDtype::BF16, kPoolPageTokens, &geom).ok(), "geom");
    EngineConfig cfg{};
    cfg.max_num_seqs          = 3;
    cfg.max_model_len         = kPoolPageTokens * 8u;
    cfg.kv_page_tokens        = kPoolPageTokens;
    cfg.kv_budget_bytes       = geom.page_bytes * 8u;
    cfg.kv_dtype              = KVDtype::BF16;
    cfg.enable_prefix_cache   = true;
    cfg.enable_ring_snapshots = true;
    FailingRestoreCodec codec;
    std::unique_ptr<KVCacheManager> mgr;
    PROP_ASSERT(KVCacheManager::create(dev, cfg, geom, &codec, blake3_hash("prop-rollback", 13), &mgr).ok(), "create");

    for (uint32_t round = 0; round < 64; ++round) {
        std::vector<int32_t> toks = pool_prompt(900u + round, rng.uniform_u32(1, 3));
        toks.resize(toks.size() + rng.uniform_u32(0, 20), 5);
        SequenceKVState* s = nullptr;
        PROP_ASSERT(mgr->acquire_slot(1, &s).ok() && prefill_cold(*mgr, stream, *s, toks).ok(), "seed prefix");
        mgr->release_slot(1);
        toks.push_back(6);
        toks.push_back(7);

        // (a) the codec rejects the snapshot.
        PrefixMatch m{};
        codec.fail = true;
        PROP_ASSERT(mgr->acquire_slot(1, &s).ok(), "acquire");
        Status st = mgr->lookup_and_restore(*s, stream, toks.data(), static_cast<uint32_t>(toks.size()), &m);
        PROP_ASSERT(!st.ok() && st.code == ErrorCode::BackendError, "injected failure surfaces");
        PROP_ASSERT(s->seq_len == 0u && s->snapshot_len == 0u && s->full_page_ids.empty() && m.matched_tokens == 0u,
                    "slot is empty after a codec failure");
        PROP_ASSERT(pool_idle_consistent(*mgr), "no page or pin survives the rollback");

        // (b) the partial resume page cannot be allocated: slot 2 owns everything but the cached prefix pages.
        codec.fail = false;
        mgr->release_slot(1);
        SequenceKVState* hog = nullptr;
        PROP_ASSERT(mgr->acquire_slot(2, &hog).ok() && mgr->acquire_slot(1, &s).ok(), "acquire hog");
        const uint32_t cached = kv_pool_page_stats(*mgr).radix_pages;
        PROP_ASSERT(mgr->ensure_capacity(*hog, (mgr->pages_total() - cached) * kPoolPageTokens).ok(), "hog the pool");
        st = mgr->lookup_and_restore(*s, stream, toks.data(), static_cast<uint32_t>(toks.size()), &m);
        if (!st.ok()) {
            PROP_ASSERT(st.code == ErrorCode::OutOfMemory, "only OOM is possible");
            PROP_ASSERT(s->seq_len == 0u && s->full_page_ids.empty(), "slot is empty after OOM");
        }
        mgr->release_slot(2);
        mgr->release_slot(1);
        PROP_ASSERT(pool_idle_consistent(*mgr) && pool_fully_allocatable(*mgr), "pool intact");
    }
    std::printf("  -> PASS (64 rounds x {codec failure, OOM})\n");
}

// An SSD write claim covers one write in flight: after the file disappears (quota eviction) the page must be writable again.
void prop_kv_pool_ssd_claim_released() {
    std::printf("[PROP 15] async SSD write claims are released after a successful write...\n");
    const std::string dir = "prop_kv_pool_claims";
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    PropCudaDevice dev;
    PropCudaStream stream;
    {
        auto mgr = make_pool_mgr(dev, 8, dir);
        PROP_ASSERT(mgr != nullptr, "create mgr");
        const std::vector<int32_t> toks = pool_prompt(77, 3);
        SequenceKVState* s = nullptr;
        PROP_ASSERT(mgr->acquire_slot(1, &s).ok() && prefill_cold(*mgr, stream, *s, toks).ok(), "persist prefix");
        flush_kv_cache_async_writes(*mgr);
        std::vector<Hash256> hashes;
        RadixPrefixTree probe(blake3_hash("prop-kv-pool", 12), kPoolPageTokens, 0);
        probe.insert_pages(toks.data(), 3u, nullptr, false, &hashes);
        SsdStore& ssd = kv_cache_ssd_store(*mgr);
        for (const Hash256& h : hashes) {
            PROP_ASSERT(ssd.has_global_page(h), "page persisted");
            PROP_ASSERT(ssd.try_claim_async_write(h), "claim is free again after the write");
            ssd.release_async_write_claim(h);
        }
        mgr->release_slot(1);
    }
    std::filesystem::remove_all(dir, ec);
    std::printf("  -> PASS\n");
}

// Every stored scale and every dequantized value stays finite for huge / non-finite inputs.
void prop_kv_codec_finite(PropRng& rng) {
    std::printf("[PROP 16] quantized KV codec never emits Inf / NaN...\n");
    const KVDtype dts[] = {KVDtype::Q8_B32, KVDtype::WHT_KQ8B16_VQ8B32, KVDtype::WHT_KQ8B16_VQ4B32};
    const float specials[] = {std::numeric_limits<float>::max(), -std::numeric_limits<float>::max(), 1e36f, -3e38f,
                              std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
                              std::numeric_limits<float>::quiet_NaN(), 65504.0f * 127.0f, 65520.0f * 7.0f, 0.0f};
    for (uint32_t trial = 0; trial < 2000; ++trial) {
        float x[128];
        const float mag = std::pow(10.0f, rng.uniform_f32(-3.0f, 38.0f));
        for (float& v : x) v = rng.uniform_f32(-1.0f, 1.0f) * mag;
        const uint32_t n_sp = rng.uniform_u32(0, 8);
        for (uint32_t i = 0; i < n_sp; ++i) x[rng.uniform_u32(0, 127)] = specials[rng.uniform_u32(0, 9)];
        if (trial == 0) std::fill(std::begin(x), std::end(x), std::numeric_limits<float>::max());
        for (KVDtype dt : dts) {
            for (const bool is_key : {true, false}) {
                std::vector<uint8_t> packed(static_cast<size_t>(quant::kv_row_packed_bytes(128, dt, is_key)));
                float y[128];
                quant::quantize_kv_row(x, 128, dt, is_key, packed.data());
                quant::dequantize_kv_row(packed.data(), 128, dt, is_key, y);
                for (float v : y) PROP_ASSERT(std::isfinite(v), "dequantized value is finite");
            }
        }
    }
    std::printf("  -> PASS (2000 rows x 3 dtypes x K/V)\n");
}

// A published page evicted from RAM right after publication must come back from SSD: the radix pin is held until the write
// has been recorded, so no interleaving of eviction and writeback may lose the prefix.
void prop_kv_pool_evict_during_writeback(PropRng& rng) {
    std::printf("[PROP 17] RAM eviction racing the async SSD writeback never loses a published prefix...\n");
    const std::string dir = "prop_kv_pool_evict_wb";
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    PropCudaDevice dev;
    PropCudaStream stream;
    {
        constexpr uint32_t kPages = 6;
        auto mgr = make_pool_mgr(dev, kPages, dir);
        PROP_ASSERT(mgr != nullptr, "create mgr");
        uint32_t seq = 0;
        for (uint32_t round = 0; round < 60; ++round) {
            const uint32_t             pages = rng.uniform_u32(1, 3);
            const std::vector<int32_t> toks  = pool_prompt(1000u + round, pages);
            SequenceKVState*           s     = nullptr;
            PROP_ASSERT(mgr->acquire_slot(++seq, &s).ok() && prefill_cold(*mgr, stream, *s, toks).ok(), "publish prefix");
            uint64_t bytes = 0;
            uint8_t* k0    = pool_k_page(*mgr, *s, 0, &bytes);
            PROP_ASSERT(k0 != nullptr, "host slab page");
            mgr->release_slot(seq);
            PROP_ASSERT(pool_fully_allocatable(*mgr), "every page is obtainable while writes are in flight");
            flush_kv_cache_async_writes(*mgr);
            PROP_ASSERT(pool_idle_consistent(*mgr), "no pin left after the writeback");
            PROP_ASSERT(kv_pool_obtainable_pages(*mgr, kPages) == kPages, "idle pool is fully obtainable");

            PrefixMatch m{};
            PROP_ASSERT(mgr->acquire_slot(++seq, &s).ok(), "acquire");
            PROP_ASSERT(mgr->lookup_and_restore(*s, stream, toks.data(), static_cast<uint32_t>(toks.size()), &m).ok(),
                        "lookup");
            PROP_ASSERT(m.matched_tokens == pages * kPoolPageTokens, "evicted prefix is restored");
            PROP_ASSERT(kv_pool_obtainable_pages(*mgr, kPages) == kPages - pages, "held pages are not obtainable");
            mgr->release_slot(seq);
        }
    }
    std::filesystem::remove_all(dir, ec);
    std::printf("  -> PASS (60 rounds)\n");
}

} // namespace

int main() {
    constexpr uint64_t kSeed = 0x57A70B20261205ULL;
    PropRng rng(kSeed);
    std::printf("=== Stator Cache & Tokenizer Property Test Suite (seed=0x%llx) ===\n",
                static_cast<unsigned long long>(kSeed));

    prop_open_verify_commit_truncate(rng);
    prop_align_resume_and_grid(rng);
    prop_bpe_encode_decode_roundtrip(rng);
    prop_wht_and_suffix_automaton(rng);
    prop_ssd_unaligned_zero_padding(rng);
    prop_simdjson_schema_type_arrays_and_canon(rng);
    prop_kv_device_slab_roundtrip(rng);
    prop_kv_pool_eviction_accounting(rng);
    prop_kv_pool_colliding_prefix(rng);
    prop_kv_pool_randomized_churn(rng);
    prop_kv_pool_concurrent_ssd_restore();
    prop_kv_pool_concurrent_prefill_evict();
    prop_kv_pool_in_radix_cow(rng);
    prop_kv_pool_restore_rollback(rng);
    prop_kv_pool_ssd_claim_released();
    prop_kv_codec_finite(rng);
    prop_kv_pool_evict_during_writeback(rng);

    if (g_failures == 0) {
        std::printf("=== ALL CACHE & TOKENIZER PROPERTY TESTS PASSED ===\n");
        return 0;
    }
    std::fprintf(stderr, "=== %d PROPERTY FAILURE(S) ===\n", g_failures);
    return 1;
}
