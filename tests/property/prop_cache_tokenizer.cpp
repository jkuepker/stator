// tests/property/prop_cache_tokenizer.cpp — Deterministic-seed property tests for stator cache & tokenizer.
//
// Properties verified (zero external weights required; deterministic SplitMix64 seed):
//   1. `open_verify` / `commit_open` / `truncate` cursor, clamping, page-table & zero-leak invariants
//   2. 64-token chunk-grid & general `align_resume_len_bitwise` + `RadixPrefixTree` resume invariants
//   3. BPE `encode` / `decode` lossless roundtrip, `allow_special=false` injection safety, and
//      stack/heap `bpe_encode_piece` == naive oracle invariants (Inkling2 & Qwen4 loaders)
//   4. `WHT-128` orthogonality / self-inversion & `SuffixAutomaton` stop-truncation / history invariants

#include "cache/blake3.hpp"
#include "cache/cache_internal.hpp"
#include "cache/kv_pool_views.hpp"
#include "cache/suffix_automaton.hpp"
#include "stator/kv_cache.hpp"
#include "stator/tokenizer.hpp"
#include "tokenizer/bpe_core.hpp"
#include "tokenizer/qwen4_specials.hpp"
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
#include <memory>
#include <string>
#include <string_view>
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
std::vector<int32_t> naive_bpe_encode(const bpe::BpeCore& core, std::string_view piece) {
    std::vector<size_t> cuts;
    cuts.reserve(piece.size() + 1);
    for (size_t i = 0; i <= piece.size(); ++i) cuts.push_back(i);

    while (cuts.size() > 2) {
        int32_t best_rank = INT32_MAX;
        size_t  best_idx  = SIZE_MAX;
        for (size_t i = 0; i + 2 < cuts.size(); ++i) {
            std::string_view merged = piece.substr(cuts[i], cuts[i + 2] - cuts[i]);
            int32_t rk = core.rank_of(merged);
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
        out.push_back(core.rank_of(piece.substr(cuts[i], cuts[i + 1] - cuts[i])));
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

    // 3a. Direct BpeCore::encode_piece vs naive oracle on 600 random pieces (short <= 128 B & long 129..320 B)
    auto core = std::make_unique<bpe::BpeCore>();
    core->resize_vocab(static_cast<uint32_t>(pieces.size()));
    for (size_t i = 0; i < pieces.size(); ++i) {
        core->set_token(static_cast<int32_t>(i), core->append_to_arena(pieces[i]));
    }
    core->build({});

    for (uint32_t t = 0; t < 600; ++t) {
        const uint32_t len = (t < 450) ? rng.uniform_u32(1, 128) : rng.uniform_u32(129, 320);
        std::string piece(len, '\0');
        for (uint32_t j = 0; j < len; ++j) {
            // Bias towards frequent printable ASCII + occasional full-byte range
            piece[j] = (rng.uniform_u32(0, 3) == 0)
                           ? static_cast<char>(rng.uniform_u32(0, 255))
                           : static_cast<char>(rng.uniform_u32(32, 126));
        }
        std::vector<int32_t> fast_ids;
        core->encode_piece(piece, &fast_ids);
        std::vector<int32_t> oracle_ids = naive_bpe_encode(*core, piece);
        PROP_ASSERT(fast_ids == oracle_ids, "BpeCore::encode_piece must match naive rank-merge oracle identically");

        std::string reconstructed;
        for (int32_t id : fast_ids) {
            PROP_ASSERT(id >= 0 && static_cast<size_t>(id) < pieces.size(), "valid rank id");
            reconstructed.append(pieces[static_cast<size_t>(id)]);
        }
        PROP_ASSERT(reconstructed == piece, "BPE piece reconstruction must be byte-exact");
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

    if (g_failures == 0) {
        std::printf("=== ALL CACHE & TOKENIZER PROPERTY TESTS PASSED ===\n");
        return 0;
    }
    std::fprintf(stderr, "=== %d PROPERTY FAILURE(S) ===\n", g_failures);
    return 1;
}
