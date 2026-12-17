#pragma once

// src/models/deepseek_v41/dsv41_engram_store.hpp — DeepSeek-V4.1 Engram N-gram table access (contract §5).
//
//   * `engram-token-map.bin` (`DSENGR01`): raw vocab -> compressed vocab map + per-layer multipliers / primes / offsets
//     (header 96 B, per-layer 232 B @ max_ngram 4 / 8 heads, then u32 token_map[raw_vocab]; 517,680 B for 1214).
//   * Per-rank local-NVMe shards `engram-l{layer}-r{rank}of{tp_size}.bin` (`DSV1EN41`): 4096 B header (6 x u64: magic,
//     layer_id, lo, hi, total, row_bytes = 264) then rows [lo, hi) of 264 B records. Mapped mmap(PROT_READ,
//     MAP_PRIVATE) + madvise(MADV_RANDOM) (AGENTS.md §2.3): never wired, never registered with CUDA.
//   * Rolling-XOR N-gram hash (n = 2..4, 8 heads / order = 24 columns), wrapping int64 multiply, FLOORED modulo
//     (`rem = v % p; if (rem < 0) rem += p;`), DEAD = -1 lookback of the last 3 compressed ids.
//   * TP: rank r owns columns [r * 24 / tp, (r + 1) * 24 / tp); TP = 1 reads either `r0of1` or both `r{0,1}of2` shards.
//   * Synthetic mode (unit tests / no NVMe): records are a pure function of (seed, layer, global row) — non-zero Engram
//     hashing + gather + dequant + gated fusion without the 190 GB of shards.
//   * Gathers run on persistent worker threads (spawned once at open, zero per-step spawn) into caller-owned pinned
//     staging: `prefetch()` returns a ticket, `wait()` blocks until those rows are in the staging buffer.
//
// Pure C++ (no CUDA types).

#include "dsv41_config.hpp"

#include "stator/types.hpp"

#include <array>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace stator::deepseek_v41 {

inline constexpr int64_t  kEngramDead         = -1;
inline constexpr uint32_t kEngramLookback     = kEngramMaxNgram - 1u;  // 3
inline constexpr uint64_t kEngramMapHeaderBytes = 96;
inline constexpr uint32_t kEngramMapVersionCols = kEngramTotalCols;   // 24 columns per layer in the token map
inline constexpr uint64_t kEngramMapLayerBytes  = 8u + 8u * kEngramMaxNgram + 8u * kEngramTotalCols;  // 232
inline constexpr uint64_t kEngramShardHeaderUsed = 48;                // 6 x u64 (rest of the 4096 B header is zero)

// Hash parameters of ONE Engram layer.
struct EngramHashParams {
    uint32_t layer_id   = 0;
    uint64_t total_rows = 0;                                // sum(primes)
    std::array<int64_t, kEngramMaxNgram>  multipliers{};    // odd int64, index s = 0..3
    std::array<int64_t, kEngramTotalCols> primes{};
    std::array<int64_t, kEngramTotalCols> offsets{};        // exclusive prefix sums of primes
};

// Parsed `engram-token-map.bin`.
struct EngramTokenMap {
    uint32_t raw_vocab        = 0;
    uint32_t compressed_vocab = 0;
    uint32_t pad              = 0;   // raw pad token id (pad_c = token_map[pad])
    uint32_t max_ngram        = 0;
    uint32_t n_heads          = 0;
    std::array<uint8_t, 32> tokenizer_sha256{};
    std::array<uint8_t, 32> config_sha256{};
    std::vector<EngramHashParams> layers;
    std::vector<uint32_t>         token_map;  // [raw_vocab]
};

// Last <= 3 committed compressed ids (oldest first). `count < 3` only within the first 3 positions of a sequence.
struct EngramLookback {
    std::array<int64_t, kEngramLookback> ids{kEngramDead, kEngramDead, kEngramDead};
    uint32_t count = 0;

    void clear() noexcept {
        ids   = {kEngramDead, kEngramDead, kEngramDead};
        count = 0;
    }
    // Append one compressed id (shifts the oldest out once 3 are held).
    void push(int64_t c) noexcept;
    bool operator==(const EngramLookback& o) const noexcept { return count == o.count && ids == o.ids; }
};

// ---- pure host helpers (exact contract §5.2) -------------------------------------------------------------------------
int64_t engram_floor_mod(int64_t v, int64_t prime) noexcept;   // C++ `%` then `if (rem < 0) rem += prime`
bool    engram_is_prime(uint64_t v) noexcept;

// Smallest-unused-prime search per (layer, order, head) starting at `engram_vocab_size` for each (layer, order) and
// skipping primes already used by any earlier (layer, order, head). Fills primes / offsets / total_rows of `out[i]`
// for `layer_ids[i]` (multipliers untouched).
void engram_compute_primes(const std::vector<uint32_t>& layer_ids, uint64_t engram_vocab_size,
                           std::vector<EngramHashParams>* out);

// The 1214 NumPy multipliers (`default_rng(10007 * layer_id)`) for layers 1 and 14; false for any other layer.
bool engram_1214_multipliers(uint32_t layer_id, std::array<int64_t, kEngramMaxNgram>* out) noexcept;

// Deterministic odd multipliers for synthetic layers (splitmix64; never used for real 1214 layers).
std::array<int64_t, kEngramMaxNgram> engram_synthetic_multipliers(uint32_t layer_id, uint32_t compressed_vocab) noexcept;

// Hash `n` compressed ids `cur[0..n)` preceded by the lookback (DEAD = -1 entries block). Writes rows_out[t * 24 + c]
// = floor_mod(rolling, primes[c]) + offsets[c] (global row ids in [0, total_rows)).
void engram_hash_rows(const EngramHashParams& p, int64_t pad_c, const EngramLookback& lb, const int64_t* cur,
                      uint32_t n, int64_t* rows_out) noexcept;

// keep = 0 for DEAD (image / virtual / out-of-vocab) tokens, else 1 (engram_gated_fuse keep mask).
inline uint8_t engram_keep(int64_t compressed) noexcept { return compressed == kEngramDead ? 0u : 1u; }

// Token-map (DSENGR01) codec. `parse` checks magic, geometry (max_ngram 4, 8 heads), and the exact byte size.
uint64_t engram_token_map_bytes(uint32_t raw_vocab, uint32_t n_layers) noexcept;
Status   parse_engram_token_map(const uint8_t* data, uint64_t bytes, EngramTokenMap* out);
std::vector<uint8_t> serialize_engram_token_map(const EngramTokenMap& m);

// Shard (DSV1EN41) header codec.
struct EngramShardHeader {
    uint64_t magic     = kEngramShardMagic;
    uint64_t layer_id  = 0;
    uint64_t lo        = 0;
    uint64_t hi        = 0;
    uint64_t total     = 0;
    uint64_t row_bytes = kEngramRowBytes;
};
Status parse_engram_shard_header(const uint8_t* hdr48, EngramShardHeader* out);
void   serialize_engram_shard_header(const EngramShardHeader& h, uint8_t out_4096[kEngramHeaderBytes]);

// Synthetic 264 B record of global row `row` (finite FP8 E4M3 values, UE8M0 scales near 2^-4 .. 2^0).
void engram_synthetic_record(uint64_t seed, uint32_t layer_id, uint64_t row, uint8_t out[kEngramRowBytes]) noexcept;

// Shard / token-map file names.
std::string engram_shard_file_name(uint32_t layer_id, uint32_t rank, uint32_t tp_size);
inline constexpr const char* kEngramTokenMapFile = "engram-token-map.bin";

// =====================================================================================================================
// Dsv41EngramStore
// =====================================================================================================================
// One independent token run of a (possibly multi-stream) gather: row j of the run hashes with `lb` + ids[0 .. j).
struct EngramSegment {
    EngramLookback lb;
    const int32_t* ids = nullptr;
    uint32_t       n   = 0;
};

inline constexpr uint32_t kEngramMaxSegments = 8;     // streams per batched pass (>= kMaxTokensPerStep rows of 1)
inline constexpr uint32_t kEngramPreadMinRows = 32;   // file-backed jobs of >= 32 rows: dedup + pread (no mmap faults)
inline constexpr uint32_t kEngramFileThreads  = 24;   // default worker floor for NVMe-backed stores (QD 24..32)
inline constexpr uint32_t kEngramMaxThreads   = 32;

struct EngramGatherStats {
    uint64_t mmap_records  = 0;   // records copied from the mapping (decode / verify jobs, < 32 rows)
    uint64_t pread_records = 0;   // unique records read with pread (prefill jobs)
    uint64_t dedup_saved   = 0;   // duplicate (row) lookups served from a record already read in the same stripe
};

class Dsv41EngramStore {
public:
    struct Options {
        std::string engram_path;            // directory (or a file inside it) holding the shards; "" => disabled
        uint32_t    tp_rank = 0;
        uint32_t    tp_size = 1;
        // Persistent gather workers. File-backed stores use clamp(max(24, io_threads), 1, 32) (NVMe queue depth;
        // mmap page-fault serialisation is avoided by pread); synthetic stores use clamp(io_threads, 1, 4).
        uint32_t    io_threads = 4;
        uint32_t    max_rows = 4096;        // max rows per gather job (staging capacity contract)
        bool        synthetic = false;      // procedural records (tests); engram_path may be "" in this mode
        uint64_t    synthetic_seed = 0;
    };

    // Opens the token map + this rank's shards (or synthetic tables). `cfg.engram_layer_ids` empty or
    // `opts.engram_path` empty without `synthetic` => a disabled store (enabled() == false; callers skip Engram).
    static Status open(const Dsv41Config& cfg, const Options& opts, std::unique_ptr<Dsv41EngramStore>* out);

    ~Dsv41EngramStore();
    Dsv41EngramStore(const Dsv41EngramStore&) = delete;
    Dsv41EngramStore& operator=(const Dsv41EngramStore&) = delete;

    bool     enabled() const noexcept { return enabled_; }
    bool     synthetic() const noexcept { return synthetic_; }
    uint32_t num_layers() const noexcept { return static_cast<uint32_t>(params_.size()); }
    uint32_t local_cols() const noexcept { return col_hi_ - col_lo_; }   // 24 / tp_size
    uint32_t col_lo() const noexcept { return col_lo_; }
    uint64_t local_row_bytes() const noexcept { return uint64_t(local_cols()) * kEngramRowBytes; }  // 3168 @ TP=2
    uint32_t max_rows() const noexcept { return max_rows_; }
    const EngramHashParams& params(uint32_t slot) const noexcept { return params_[slot]; }
    const EngramTokenMap&   token_map() const noexcept { return map_; }
    int64_t  pad_compressed() const noexcept { return pad_c_; }

    // Raw token id -> compressed id (DEAD for ids outside [0, raw_vocab)).
    int64_t compress(int32_t token_id) const noexcept;

    // Synchronous helpers (tests / host reference): global rows [n, 24] and this rank's raw records [n, local_cols, 264].
    void   hash(uint32_t slot, const EngramLookback& lb, const int32_t* ids, uint32_t n, int64_t* rows_out) const;
    Status gather_local(uint32_t slot, const int64_t* rows, uint32_t n, uint8_t* dst) const;

    // Asynchronous hash + gather of `n` tokens for Engram slot `slot` into `dst` ([n, local_cols, 264], caller-owned,
    // must stay valid until wait()). `ids` are copied (no reference kept). Returns a ticket (> 0). n <= max_rows().
    Status prefetch(uint32_t slot, const EngramLookback& lb, const int32_t* ids, uint32_t n, uint8_t* dst,
                    uint64_t* ticket);
    // Multi-stream variant: the segments' rows are concatenated in order into dst; each segment hashes with ITS OWN
    // lookback (zero cross-stream N-gram contamination). Total rows <= max_rows(), nseg <= kEngramMaxSegments.
    Status prefetch_segments(uint32_t slot, const EngramSegment* segs, uint32_t nseg, uint8_t* dst, uint64_t* ticket);
    Status wait(uint64_t ticket);

    // Cumulative wall time spent inside gathers (seconds; /metrics).
    double gather_seconds() const noexcept;
    EngramGatherStats gather_stats() const noexcept;
    uint32_t io_threads() const noexcept { return static_cast<uint32_t>(workers_.size()); }

private:
    Dsv41EngramStore() = default;

    struct Shard {
        int         fd        = -1;
        const uint8_t* base   = nullptr;  // mmap base (file offset 0)
        uint64_t    map_bytes = 0;
        uint64_t    lo        = 0;        // first global row held
        uint64_t    hi        = 0;        // one past the last global row held
    };
    struct LayerShards {
        std::vector<Shard> shards;        // 1 (TP = 2 local or TP = 1 r0of1) or 2 (TP = 1 from r0of2 + r1of2)
    };
    // >= the engine's Engram slots per pass (8): a pass prefetches every Engram layer before waiting on any of them.
    static constexpr uint32_t kMaxJobs = 8;
    static_assert(kMaxJobs >= kDsv41MaxEngramLayers, "one in-flight gather job per Engram layer of a pass");
    struct Job {
        uint64_t             ticket   = 0;
        uint32_t             slot     = 0;
        uint32_t             n        = 0;
        uint32_t             nseg     = 0;
        std::array<EngramLookback, kEngramMaxSegments> seg_lb{};
        std::array<uint32_t, kEngramMaxSegments + 1u>  seg_off{};  // segment s = rows [seg_off[s], seg_off[s + 1])
        std::vector<int32_t> ids;          // capacity max_rows (reserved once)
        uint8_t*             dst      = nullptr;
        uint32_t             stripes  = 0;
        uint32_t             claimed  = 0;
        uint32_t             finished = 0;
        bool                 active   = false;
        bool                 failed   = false;
    };
    // Per-worker reusable scratch (no per-stripe allocation once warmed up).
    struct GatherScratch {
        std::vector<int64_t>                       cur;
        std::vector<int64_t>                       rows;
        std::vector<std::pair<uint64_t, uint32_t>> keys;   // (global row, destination record index)
        uint64_t mmap_records = 0, pread_records = 0, dedup_saved = 0;
    };

    Status open_files(const Dsv41Config& cfg, const Options& opts);
    // Gathers this rank's columns of `n` hashed rows into dst. Jobs of >= kEngramPreadMinRows rows on file-backed
    // shards deduplicate identical global rows and read each unique 264 B record once with pread.
    Status gather_rows(uint32_t slot, const int64_t* rows, uint32_t n, uint8_t* dst, bool bulk,
                       GatherScratch* scratch) const;
    Status pread_record(uint32_t slot, uint64_t global_row, uint8_t* dst) const;
    void   process_stripe(Job& job, uint32_t stripe, GatherScratch* scratch);
    void   worker_main();
    void   shutdown_workers() noexcept;
    const uint8_t* record_ptr(uint32_t slot, uint64_t global_row) const noexcept;

    bool     enabled_   = false;
    bool     synthetic_ = false;
    uint64_t seed_      = 0;
    uint32_t col_lo_    = 0;
    uint32_t col_hi_    = 0;
    uint32_t max_rows_  = 0;
    int64_t  pad_c_     = 0;
    EngramTokenMap                map_;
    std::vector<EngramHashParams> params_;   // [num_layers] matched to cfg.engram_layer_ids
    std::vector<LayerShards>      layers_;   // [num_layers] (empty when synthetic)

    // ---- worker pool -----------------------------------------------------------------------------------------------
    mutable std::mutex      mu_;
    std::condition_variable work_cv_;
    std::condition_variable done_cv_;
    std::vector<std::thread> workers_;
    std::array<Job, kMaxJobs> jobs_{};
    uint64_t next_ticket_ = 1;               // a ticket t is complete once no active job carries it (t < next_ticket_)
    bool     stop_ = false;
    uint64_t gather_ns_ = 0;
    EngramGatherStats stats_;
};

} // namespace stator::deepseek_v41
