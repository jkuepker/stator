// src/models/deepseek_v41/dsv41_engram_store.cpp — DeepSeek-V4.1 Engram token map / NVMe shard access, exact rolling-XOR
// N-gram hashing (floored modulo, DEAD lookback) and the persistent-worker asynchronous gather (contract §5).

#include "dsv41_engram_store.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <set>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace stator::deepseek_v41 {

namespace {

#define DS41_TRY(expr)                    \
    do {                                  \
        Status _st = (expr);              \
        if (!_st.ok()) return _st;        \
    } while (0)

Status fmt_err(const std::string& msg) { return Status::Err(ErrorCode::FormatError, "dsv41 engram: " + msg); }
Status io_err(const std::string& msg) { return Status::Err(ErrorCode::IoError, "dsv41 engram: " + msg); }
Status arg_err(const std::string& msg) { return Status::Err(ErrorCode::InvalidArgument, "dsv41 engram: " + msg); }

uint64_t splitmix64(uint64_t v) noexcept {
    v += 0x9E3779B97F4A7C15ULL;
    v = (v ^ (v >> 30)) * 0xBF58476D1CE4E5B9ULL;
    v = (v ^ (v >> 27)) * 0x94D049BB133111EBULL;
    return v ^ (v >> 31);
}

uint32_t rd_u32(const uint8_t* p) noexcept {
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

uint64_t rd_u64(const uint8_t* p) noexcept {
    uint64_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

void wr_u32(uint8_t* p, uint32_t v) noexcept { std::memcpy(p, &v, sizeof(v)); }
void wr_u64(uint8_t* p, uint64_t v) noexcept { std::memcpy(p, &v, sizeof(v)); }

constexpr char kMapMagic[8] = {'D', 'S', 'E', 'N', 'G', 'R', '0', '1'};

} // namespace

// =====================================================================================================================
// Pure host helpers
// =====================================================================================================================
void EngramLookback::push(int64_t c) noexcept {
    if (count < kEngramLookback) {
        ids[count++] = c;
        return;
    }
    for (uint32_t i = 0; i + 1u < kEngramLookback; ++i) ids[i] = ids[i + 1u];
    ids[kEngramLookback - 1u] = c;
}

int64_t engram_floor_mod(int64_t v, int64_t prime) noexcept {
    int64_t rem = v % prime;
    if (rem < 0) rem += prime;
    return rem;
}

bool engram_is_prime(uint64_t v) noexcept {
    if (v < 2) return false;
    if ((v % 2u) == 0) return v == 2;
    for (uint64_t d = 3; d * d <= v; d += 2) {
        if ((v % d) == 0) return false;
    }
    return true;
}

void engram_compute_primes(const std::vector<uint32_t>& layer_ids, uint64_t engram_vocab_size,
                           std::vector<EngramHashParams>* out) {
    if (out == nullptr) return;
    out->resize(layer_ids.size());
    std::set<uint64_t> seen;
    for (size_t li = 0; li < layer_ids.size(); ++li) {
        EngramHashParams& p = (*out)[li];
        p.layer_id = layer_ids[li];
        uint32_t c = 0;
        for (uint32_t order = 0; order + 1u < kEngramMaxNgram; ++order) {
            uint64_t cur = engram_vocab_size - 1u;
            for (uint32_t h = 0; h < kEngramHeadsPerOrd; ++h) {
                cur += 1u;
                while (!engram_is_prime(cur) || seen.count(cur) != 0) cur += 1u;
                seen.insert(cur);
                p.primes[c++] = static_cast<int64_t>(cur);
            }
        }
        int64_t acc = 0;
        for (uint32_t i = 0; i < kEngramTotalCols; ++i) {
            p.offsets[i] = acc;
            acc += p.primes[i];
        }
        p.total_rows = static_cast<uint64_t>(acc);
    }
}

bool engram_1214_multipliers(uint32_t layer_id, std::array<int64_t, kEngramMaxNgram>* out) noexcept {
    if (out == nullptr) return false;
    if (layer_id == 1u) {
        *out = {76632096046245LL, 4839876093313LL, 35959672319349LL, 73987337458391LL};
        return true;
    }
    if (layer_id == 14u) {
        *out = {67716810739261LL, 51510806800915LL, 30921347202721LL, 82619226485591LL};
        return true;
    }
    return false;
}

std::array<int64_t, kEngramMaxNgram> engram_synthetic_multipliers(uint32_t layer_id, uint32_t compressed_vocab) noexcept {
    const uint64_t cv = std::max<uint64_t>(1u, compressed_vocab);
    uint64_t bound = (static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) / cv) / 2u;
    if (bound == 0) bound = 1;
    std::array<int64_t, kEngramMaxNgram> m{};
    for (uint32_t s = 0; s < kEngramMaxNgram; ++s) {
        const uint64_t v = splitmix64(uint64_t(layer_id) * 0x9E3779B97F4A7C15ULL + s + 1u) % bound;
        m[s] = static_cast<int64_t>(2u * v + 1u);
    }
    return m;
}

void engram_hash_rows(const EngramHashParams& p, int64_t pad_c, const EngramLookback& lb, const int64_t* cur,
                      uint32_t n, int64_t* rows_out) noexcept {
    const int64_t lbc = static_cast<int64_t>(std::min<uint32_t>(lb.count, kEngramLookback));
    auto src_at = [&](int64_t j) -> int64_t { return j < lbc ? lb.ids[static_cast<size_t>(j)] : cur[j - lbc]; };
    for (uint32_t t = 0; t < n; ++t) {
        const int64_t idx = lbc + static_cast<int64_t>(t);
        bool    blocked = false;
        int64_t rolling = 0;
        for (uint32_t s = 0; s < kEngramMaxNgram; ++s) {
            const int64_t j      = idx - static_cast<int64_t>(s);
            const bool    before = j < 0;
            const int64_t v      = before ? pad_c : src_at(j);
            blocked = blocked || before || v == kEngramDead;
            const int64_t val = blocked ? pad_c : v;
            const uint64_t prod = static_cast<uint64_t>(val) * static_cast<uint64_t>(p.multipliers[s]);  // wrapping
            rolling = static_cast<int64_t>(static_cast<uint64_t>(rolling) ^ prod);
            if (s > 0) {
                for (uint32_t h = 0; h < kEngramHeadsPerOrd; ++h) {
                    const uint32_t c = (s - 1u) * kEngramHeadsPerOrd + h;
                    rows_out[size_t(t) * kEngramTotalCols + c] = engram_floor_mod(rolling, p.primes[c]) + p.offsets[c];
                }
            }
        }
    }
}

uint64_t engram_token_map_bytes(uint32_t raw_vocab, uint32_t n_layers) noexcept {
    return kEngramMapHeaderBytes + uint64_t(n_layers) * kEngramMapLayerBytes + 4ull * raw_vocab;
}

Status parse_engram_token_map(const uint8_t* data, uint64_t bytes, EngramTokenMap* out) {
    if (out == nullptr || data == nullptr) return arg_err("parse_engram_token_map: null argument");
    if (bytes < kEngramMapHeaderBytes) return fmt_err("token map shorter than its 96 B header");
    if (std::memcmp(data, kMapMagic, sizeof(kMapMagic)) != 0) return fmt_err("bad token map magic (expected DSENGR01)");
    EngramTokenMap m;
    m.raw_vocab        = rd_u32(data + 8);
    m.compressed_vocab = rd_u32(data + 12);
    m.pad              = rd_u32(data + 16);
    m.max_ngram        = rd_u32(data + 20);
    m.n_heads          = rd_u32(data + 24);
    const uint32_t n_layers = rd_u32(data + 28);
    if (m.max_ngram != kEngramMaxNgram || m.n_heads != kEngramHeadsPerOrd) {
        return fmt_err("token map geometry must be max_ngram 4 / 8 heads");
    }
    if (n_layers < 1u || n_layers > 64u || m.raw_vocab == 0 || m.compressed_vocab == 0) {
        return fmt_err("token map has invalid n_layers / vocab sizes");
    }
    if (bytes != engram_token_map_bytes(m.raw_vocab, n_layers)) {
        return fmt_err("token map size " + std::to_string(bytes) + " != expected " +
                       std::to_string(engram_token_map_bytes(m.raw_vocab, n_layers)));
    }
    std::memcpy(m.tokenizer_sha256.data(), data + 32, 32);
    std::memcpy(m.config_sha256.data(), data + 64, 32);
    m.layers.resize(n_layers);
    for (uint32_t i = 0; i < n_layers; ++i) {
        const uint8_t* p = data + kEngramMapHeaderBytes + uint64_t(i) * kEngramMapLayerBytes;
        EngramHashParams& L = m.layers[i];
        L.layer_id   = rd_u32(p);
        L.total_rows = rd_u32(p + 4);
        for (uint32_t s = 0; s < kEngramMaxNgram; ++s) {
            const uint64_t u = rd_u64(p + 8 + 8u * s);
            int64_t v = 0;
            std::memcpy(&v, &u, sizeof(v));
            L.multipliers[s] = v;
        }
        const uint8_t* pp = p + 8 + 8u * kEngramMaxNgram;
        const uint8_t* po = pp + 4u * kEngramTotalCols;
        int64_t acc = 0;
        for (uint32_t c = 0; c < kEngramTotalCols; ++c) {
            L.primes[c]  = static_cast<int64_t>(rd_u32(pp + 4u * c));
            L.offsets[c] = static_cast<int64_t>(rd_u32(po + 4u * c));
            if (L.offsets[c] != acc) return fmt_err("token map offsets are not prefix sums of primes");
            acc += L.primes[c];
        }
        if (static_cast<uint64_t>(acc) != L.total_rows) return fmt_err("token map total_rows != sum(primes)");
    }
    const uint8_t* tm = data + kEngramMapHeaderBytes + uint64_t(n_layers) * kEngramMapLayerBytes;
    m.token_map.resize(m.raw_vocab);
    std::memcpy(m.token_map.data(), tm, size_t(m.raw_vocab) * 4u);
    for (uint32_t v : m.token_map) {
        if (v >= m.compressed_vocab) return fmt_err("token map entry >= compressed_vocab");
    }
    *out = std::move(m);
    return Status::Ok();
}

std::vector<uint8_t> serialize_engram_token_map(const EngramTokenMap& m) {
    const uint32_t n_layers = static_cast<uint32_t>(m.layers.size());
    const uint32_t raw      = static_cast<uint32_t>(m.token_map.size());
    std::vector<uint8_t> out(static_cast<size_t>(engram_token_map_bytes(raw, n_layers)), 0u);
    uint8_t* d = out.data();
    std::memcpy(d, kMapMagic, sizeof(kMapMagic));
    wr_u32(d + 8, raw);
    wr_u32(d + 12, m.compressed_vocab);
    wr_u32(d + 16, m.pad);
    wr_u32(d + 20, m.max_ngram);
    wr_u32(d + 24, m.n_heads);
    wr_u32(d + 28, n_layers);
    std::memcpy(d + 32, m.tokenizer_sha256.data(), 32);
    std::memcpy(d + 64, m.config_sha256.data(), 32);
    for (uint32_t i = 0; i < n_layers; ++i) {
        uint8_t* p = d + kEngramMapHeaderBytes + uint64_t(i) * kEngramMapLayerBytes;
        const EngramHashParams& L = m.layers[i];
        wr_u32(p, L.layer_id);
        wr_u32(p + 4, static_cast<uint32_t>(L.total_rows));
        for (uint32_t s = 0; s < kEngramMaxNgram; ++s) {
            uint64_t u = 0;
            std::memcpy(&u, &L.multipliers[s], sizeof(u));
            wr_u64(p + 8 + 8u * s, u);
        }
        uint8_t* pp = p + 8 + 8u * kEngramMaxNgram;
        uint8_t* po = pp + 4u * kEngramTotalCols;
        for (uint32_t c = 0; c < kEngramTotalCols; ++c) {
            wr_u32(pp + 4u * c, static_cast<uint32_t>(L.primes[c]));
            wr_u32(po + 4u * c, static_cast<uint32_t>(L.offsets[c]));
        }
    }
    if (raw > 0) {
        std::memcpy(d + kEngramMapHeaderBytes + uint64_t(n_layers) * kEngramMapLayerBytes, m.token_map.data(),
                    size_t(raw) * 4u);
    }
    return out;
}

Status parse_engram_shard_header(const uint8_t* hdr48, EngramShardHeader* out) {
    if (hdr48 == nullptr || out == nullptr) return arg_err("parse_engram_shard_header: null argument");
    EngramShardHeader h;
    h.magic     = rd_u64(hdr48);
    h.layer_id  = rd_u64(hdr48 + 8);
    h.lo        = rd_u64(hdr48 + 16);
    h.hi        = rd_u64(hdr48 + 24);
    h.total     = rd_u64(hdr48 + 32);
    h.row_bytes = rd_u64(hdr48 + 40);
    if (h.magic != kEngramShardMagic) return fmt_err("bad shard magic (expected DSV1EN41)");
    if (h.row_bytes != kEngramRowBytes) return fmt_err("shard row_bytes must be 264");
    if (h.lo > h.hi || h.hi > h.total) return fmt_err("shard row range must satisfy lo <= hi <= total");
    *out = h;
    return Status::Ok();
}

void serialize_engram_shard_header(const EngramShardHeader& h, uint8_t out_4096[kEngramHeaderBytes]) {
    std::memset(out_4096, 0, kEngramHeaderBytes);
    wr_u64(out_4096, h.magic);
    wr_u64(out_4096 + 8, h.layer_id);
    wr_u64(out_4096 + 16, h.lo);
    wr_u64(out_4096 + 24, h.hi);
    wr_u64(out_4096 + 32, h.total);
    wr_u64(out_4096 + 40, h.row_bytes);
}

void engram_synthetic_record(uint64_t seed, uint32_t layer_id, uint64_t row, uint8_t out[kEngramRowBytes]) noexcept {
    const uint64_t key = splitmix64(seed ^ (uint64_t(layer_id) * 0xD1B54A32D192ED03ULL) ^ (row * 0x9E3779B97F4A7C15ULL));
    uint32_t off = 0;
    for (uint64_t w = 0; off < kEngramRowBytes; ++w) {
        const uint64_t r = splitmix64(key + w);
        for (uint32_t b = 0; b < 8u && off < kEngramRowBytes; ++b, ++off) {
            const uint8_t x = static_cast<uint8_t>(r >> (8u * b));
            if (off < 256u) {
                out[off] = static_cast<uint8_t>((x & 0x77u) | (x & 0x80u));  // E4M3FN, exponent < 15 => never NaN
            } else {
                out[off] = static_cast<uint8_t>(120u + (x % 8u));             // UE8M0 2^-7 .. 2^0
            }
        }
    }
}

std::string engram_shard_file_name(uint32_t layer_id, uint32_t rank, uint32_t tp_size) {
    return "engram-l" + std::to_string(layer_id) + "-r" + std::to_string(rank) + "of" + std::to_string(tp_size) + ".bin";
}

// =====================================================================================================================
// Dsv41EngramStore
// =====================================================================================================================
Dsv41EngramStore::~Dsv41EngramStore() {
    shutdown_workers();
    for (LayerShards& L : layers_) {
        for (Shard& s : L.shards) {
            if (s.base != nullptr) ::munmap(const_cast<uint8_t*>(s.base), static_cast<size_t>(s.map_bytes));
            if (s.fd >= 0) ::close(s.fd);
            s.base = nullptr;
            s.fd   = -1;
        }
    }
}

void Dsv41EngramStore::shutdown_workers() noexcept {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    work_cv_.notify_all();
    done_cv_.notify_all();
    for (std::thread& t : workers_) {
        if (t.joinable()) t.join();
    }
    workers_.clear();
}

Status Dsv41EngramStore::open(const Dsv41Config& cfg, const Options& opts, std::unique_ptr<Dsv41EngramStore>* out) {
    if (out == nullptr) return arg_err("open: null out");
    out->reset();
    std::unique_ptr<Dsv41EngramStore> s(new Dsv41EngramStore());
    if (cfg.engram_layer_ids.empty() || (!opts.synthetic && opts.engram_path.empty())) {
        *out = std::move(s);  // disabled store
        return Status::Ok();
    }
    if (opts.tp_size != 1u && opts.tp_size != 2u) return arg_err("tp_size must be 1 or 2");
    if (opts.tp_rank >= opts.tp_size) return arg_err("tp_rank must be < tp_size");
    if (cfg.engram_cols() != kEngramTotalCols || cfg.engram_max_ngram != kEngramMaxNgram ||
        cfg.engram_n_heads != kEngramHeadsPerOrd) {
        return fmt_err("Engram geometry must be 24 columns (max_ngram 4, 8 heads)");
    }
    s->col_lo_   = opts.tp_rank * kEngramTotalCols / opts.tp_size;
    s->col_hi_   = (opts.tp_rank + 1u) * kEngramTotalCols / opts.tp_size;
    s->max_rows_ = std::max<uint32_t>(1u, opts.max_rows);
    engram_compute_primes(cfg.engram_layer_ids, cfg.engram_vocab_size, &s->params_);

    if (opts.synthetic) {
        s->synthetic_ = true;
        s->seed_      = opts.synthetic_seed;
        for (EngramHashParams& p : s->params_) {
            if (!engram_1214_multipliers(p.layer_id, &p.multipliers)) {
                p.multipliers = engram_synthetic_multipliers(p.layer_id, cfg.engram_compressed_vocab);
            }
        }
        EngramTokenMap& m = s->map_;
        m.raw_vocab        = cfg.vocab_size;
        m.compressed_vocab = std::max<uint32_t>(1u, cfg.engram_compressed_vocab);
        m.pad              = cfg.engram_pad_token_id;
        m.max_ngram        = kEngramMaxNgram;
        m.n_heads          = kEngramHeadsPerOrd;
        m.layers           = s->params_;
        m.token_map.resize(m.raw_vocab);
        for (uint32_t i = 0; i < m.raw_vocab; ++i) {
            m.token_map[i] = static_cast<uint32_t>(splitmix64(uint64_t(i) ^ s->seed_) % m.compressed_vocab);
        }
    } else {
        DS41_TRY(s->open_files(cfg, opts));
    }
    if (s->map_.pad >= s->map_.raw_vocab) return fmt_err("engram pad token id outside the token map");
    s->pad_c_ = static_cast<int64_t>(s->map_.token_map[s->map_.pad]);

    for (Job& j : s->jobs_) j.ids.reserve(s->max_rows_);
    s->enabled_ = true;
    // NVMe-backed: a deep pool (QD 24..32) of pread workers; synthetic (tests): a handful of threads.
    const uint32_t nthreads = s->synthetic_
                                  ? std::clamp<uint32_t>(opts.io_threads, 1u, 4u)
                                  : std::clamp<uint32_t>(std::max<uint32_t>(kEngramFileThreads, opts.io_threads), 1u,
                                                         kEngramMaxThreads);
    Dsv41EngramStore* raw = s.get();
    try {
        for (uint32_t i = 0; i < nthreads; ++i) s->workers_.emplace_back([raw] { raw->worker_main(); });
    } catch (...) {
        return Status::Err(ErrorCode::OutOfMemory, "dsv41 engram: failed to spawn gather workers");
    }
    *out = std::move(s);
    return Status::Ok();
}

Status Dsv41EngramStore::open_files(const Dsv41Config& cfg, const Options& opts) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path given(opts.engram_path);
    fs::path dir;
    fs::path map_path;
    if (fs::is_regular_file(given, ec) && given.filename().string() == kEngramTokenMapFile) {
        map_path = given;
        dir      = given.parent_path();
    } else {
        dir = fs::is_directory(given, ec) ? given : given.parent_path();
    }
    if (map_path.empty()) {
        std::vector<fs::path> cands;
        cands.push_back(dir / kEngramTokenMapFile);
        const fs::path parent = dir.parent_path();
        if (!parent.empty()) {
            cands.push_back(parent / kEngramTokenMapFile);
            std::vector<fs::path> subs;
            for (fs::directory_iterator it(parent, ec), end; !ec && it != end; it.increment(ec)) {
                if (it->is_directory(ec)) subs.push_back(it->path());
            }
            std::sort(subs.begin(), subs.end());
            for (const fs::path& sd : subs) cands.push_back(sd / kEngramTokenMapFile);
        }
        for (const fs::path& c : cands) {
            if (fs::is_regular_file(c, ec)) {
                map_path = c;
                break;
            }
        }
        if (map_path.empty()) return io_err(std::string(kEngramTokenMapFile) + " not found near " + dir.string());
    }

    {
        std::ifstream f(map_path, std::ios::binary);
        if (!f) return io_err("cannot open " + map_path.string());
        std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        DS41_TRY(parse_engram_token_map(bytes.data(), bytes.size(), &map_));
    }
    if (map_.raw_vocab != cfg.vocab_size) return fmt_err("token map raw_vocab != config vocab_size");
    if (map_.compressed_vocab != cfg.engram_compressed_vocab) {
        return fmt_err("token map compressed_vocab != config engram compressed vocab");
    }
    for (EngramHashParams& p : params_) {
        const EngramHashParams* ml = nullptr;
        for (const EngramHashParams& L : map_.layers) {
            if (L.layer_id == p.layer_id) {
                ml = &L;
                break;
            }
        }
        if (ml == nullptr) return fmt_err("token map has no layer " + std::to_string(p.layer_id));
        if (ml->primes != p.primes || ml->offsets != p.offsets || ml->total_rows != p.total_rows) {
            return fmt_err("primes mismatch for layer " + std::to_string(p.layer_id));
        }
        p.multipliers = ml->multipliers;
    }

    const uint32_t tp = opts.tp_size;
    layers_.resize(params_.size());
    for (size_t li = 0; li < params_.size(); ++li) {
        const EngramHashParams& p = params_[li];
        std::vector<fs::path> files;
        if (tp == 2u) {
            files.push_back(dir / engram_shard_file_name(p.layer_id, opts.tp_rank, 2u));
        } else {
            const fs::path one = dir / engram_shard_file_name(p.layer_id, 0u, 1u);
            if (fs::is_regular_file(one, ec)) {
                files.push_back(one);
            } else {
                files.push_back(dir / engram_shard_file_name(p.layer_id, 0u, 2u));
                files.push_back(dir / engram_shard_file_name(p.layer_id, 1u, 2u));
            }
        }
        for (const fs::path& fp : files) {
            const int fd = ::open(fp.c_str(), O_RDONLY | O_CLOEXEC);
            if (fd < 0) return io_err("cannot open shard " + fp.string());
            struct stat st{};
            if (::fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(kEngramHeaderBytes)) {
                ::close(fd);
                return io_err("shard too small / fstat failed: " + fp.string());
            }
            const uint64_t size = static_cast<uint64_t>(st.st_size);
            uint8_t hdr[kEngramShardHeaderUsed] = {};
            if (::pread(fd, hdr, sizeof(hdr), 0) != static_cast<ssize_t>(sizeof(hdr))) {
                ::close(fd);
                return io_err("cannot read shard header: " + fp.string());
            }
            EngramShardHeader h;
            const Status hs = parse_engram_shard_header(hdr, &h);
            if (!hs.ok()) {
                ::close(fd);
                return fmt_err(fp.string() + ": " + hs.message);
            }
            if (h.layer_id != p.layer_id || h.total != p.total_rows ||
                size < kEngramHeaderBytes + (h.hi - h.lo) * kEngramRowBytes) {
                ::close(fd);
                return fmt_err("shard header / size mismatch: " + fp.string());
            }
            void* base = ::mmap(nullptr, static_cast<size_t>(size), PROT_READ, MAP_PRIVATE, fd, 0);
            if (base == MAP_FAILED) {
                ::close(fd);
                return io_err("mmap failed: " + fp.string());
            }
            (void)::madvise(base, static_cast<size_t>(size), MADV_RANDOM);
#if defined(POSIX_FADV_RANDOM)
            // Prefill gathers pread through this fd: no kernel readahead for 264 B random records.
            (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
#endif
            Shard sh;
            sh.fd        = fd;
            sh.base      = static_cast<const uint8_t*>(base);
            sh.map_bytes = size;
            sh.lo        = h.lo;
            sh.hi        = h.hi;
            layers_[li].shards.push_back(sh);
        }
        // Coverage of this rank's column range.
        const uint64_t need_lo = static_cast<uint64_t>(p.offsets[col_lo_]);
        const uint64_t need_hi = col_hi_ >= kEngramTotalCols ? p.total_rows : static_cast<uint64_t>(p.offsets[col_hi_]);
        std::vector<std::pair<uint64_t, uint64_t>> rng;
        for (const Shard& sh : layers_[li].shards) rng.emplace_back(sh.lo, sh.hi);
        std::sort(rng.begin(), rng.end());
        uint64_t cursor = need_lo;
        for (const auto& r : rng) {
            if (r.first <= cursor) cursor = std::max(cursor, r.second);
        }
        if (cursor < need_hi) {
            return fmt_err("shards of layer " + std::to_string(p.layer_id) + " do not cover this rank's columns");
        }
    }
    return Status::Ok();
}

int64_t Dsv41EngramStore::compress(int32_t token_id) const noexcept {
    if (token_id < 0 || static_cast<uint32_t>(token_id) >= map_.raw_vocab) return kEngramDead;
    return static_cast<int64_t>(map_.token_map[static_cast<size_t>(token_id)]);
}

void Dsv41EngramStore::hash(uint32_t slot, const EngramLookback& lb, const int32_t* ids, uint32_t n,
                            int64_t* rows_out) const {
    if (slot >= params_.size() || n == 0) return;
    std::vector<int64_t> cur(n);
    for (uint32_t i = 0; i < n; ++i) cur[i] = compress(ids[i]);
    engram_hash_rows(params_[slot], pad_c_, lb, cur.data(), n, rows_out);
}

const uint8_t* Dsv41EngramStore::record_ptr(uint32_t slot, uint64_t global_row) const noexcept {
    if (slot >= layers_.size()) return nullptr;
    for (const Shard& s : layers_[slot].shards) {
        if (global_row >= s.lo && global_row < s.hi) {
            return s.base + kEngramHeaderBytes + (global_row - s.lo) * kEngramRowBytes;
        }
    }
    return nullptr;
}

Status Dsv41EngramStore::pread_record(uint32_t slot, uint64_t global_row, uint8_t* dst) const {
    for (const Shard& s : layers_[slot].shards) {
        if (global_row < s.lo || global_row >= s.hi) continue;
        const uint64_t off = kEngramHeaderBytes + (global_row - s.lo) * kEngramRowBytes;
        uint64_t got = 0;
        while (got < kEngramRowBytes) {
            const ssize_t r = ::pread(s.fd, dst + got, static_cast<size_t>(kEngramRowBytes - got),
                                      static_cast<off_t>(off + got));
            if (r < 0) {
                if (errno == EINTR) continue;
                return io_err("pread failed on an Engram shard");
            }
            if (r == 0) return io_err("short read on an Engram shard (truncated file)");
            got += static_cast<uint64_t>(r);
        }
        return Status::Ok();
    }
    return io_err("row outside local shards");
}

Status Dsv41EngramStore::gather_rows(uint32_t slot, const int64_t* rows, uint32_t n, uint8_t* dst, bool bulk,
                                     GatherScratch* scratch) const {
    if (slot >= params_.size()) return arg_err("gather: bad Engram slot");
    const uint32_t lc    = local_cols();
    const uint64_t total = params_[slot].total_rows;
    const bool use_pread = bulk && !synthetic_ && scratch != nullptr;
    if (use_pread) {
        // Dedup: sort (global row, destination) pairs, read each unique record once, scatter the duplicates.
        std::vector<std::pair<uint64_t, uint32_t>>& keys = scratch->keys;
        keys.clear();
        for (uint32_t t = 0; t < n; ++t) {
            for (uint32_t c = col_lo_; c < col_hi_; ++c) {
                const int64_t g = rows[size_t(t) * kEngramTotalCols + c];
                if (g < 0 || static_cast<uint64_t>(g) >= total) return fmt_err("hashed row outside [0, total)");
                keys.emplace_back(static_cast<uint64_t>(g), t * lc + (c - col_lo_));
            }
        }
        std::sort(keys.begin(), keys.end());
        size_t i = 0;
        while (i < keys.size()) {
            uint8_t* first = dst + uint64_t(keys[i].second) * kEngramRowBytes;
            DS41_TRY(pread_record(slot, keys[i].first, first));
            ++scratch->pread_records;
            size_t j = i + 1u;
            for (; j < keys.size() && keys[j].first == keys[i].first; ++j) {
                std::memcpy(dst + uint64_t(keys[j].second) * kEngramRowBytes, first, kEngramRowBytes);
                ++scratch->dedup_saved;
            }
            i = j;
        }
        return Status::Ok();
    }
    for (uint32_t t = 0; t < n; ++t) {
        for (uint32_t c = col_lo_; c < col_hi_; ++c) {
            const int64_t g = rows[size_t(t) * kEngramTotalCols + c];
            if (g < 0 || static_cast<uint64_t>(g) >= total) return fmt_err("hashed row outside [0, total)");
            uint8_t* d = dst + (uint64_t(t) * lc + (c - col_lo_)) * kEngramRowBytes;
            if (synthetic_) {
                engram_synthetic_record(seed_, params_[slot].layer_id, static_cast<uint64_t>(g), d);
            } else {
                const uint8_t* src = record_ptr(slot, static_cast<uint64_t>(g));
                if (src == nullptr) return io_err("row outside local shards");
                std::memcpy(d, src, kEngramRowBytes);
                if (scratch != nullptr) ++scratch->mmap_records;
            }
        }
    }
    return Status::Ok();
}

Status Dsv41EngramStore::gather_local(uint32_t slot, const int64_t* rows, uint32_t n, uint8_t* dst) const {
    if (!enabled_) return arg_err("gather_local on a disabled store");
    if (rows == nullptr || dst == nullptr) return arg_err("gather_local: null argument");
    GatherScratch scratch;
    return gather_rows(slot, rows, n, dst, n >= kEngramPreadMinRows, &scratch);
}

EngramGatherStats Dsv41EngramStore::gather_stats() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return stats_;
}

Status Dsv41EngramStore::prefetch(uint32_t slot, const EngramLookback& lb, const int32_t* ids, uint32_t n, uint8_t* dst,
                                  uint64_t* ticket) {
    EngramSegment seg{};
    seg.lb = lb;
    seg.ids = ids;
    seg.n = n;
    return prefetch_segments(slot, &seg, 1u, dst, ticket);
}

Status Dsv41EngramStore::prefetch_segments(uint32_t slot, const EngramSegment* segs, uint32_t nseg, uint8_t* dst,
                                           uint64_t* ticket) {
    if (!enabled_) return arg_err("prefetch on a disabled store");
    if (segs == nullptr || nseg == 0u || nseg > kEngramMaxSegments) return arg_err("prefetch: bad segment list");
    if (slot >= params_.size()) return arg_err("prefetch: bad Engram slot");
    if (dst == nullptr || ticket == nullptr) return arg_err("prefetch: null argument");
    uint64_t n64 = 0;  // 64-bit: nseg * UINT32_MAX cannot wrap
    for (uint32_t s = 0; s < nseg; ++s) {
        if (segs[s].n == 0u || segs[s].ids == nullptr) return arg_err("prefetch: empty segment");
        n64 += segs[s].n;
    }
    if (n64 > max_rows_) return arg_err("prefetch: total rows must be in [1, max_rows]");
    const uint32_t n = static_cast<uint32_t>(n64);
    {
        std::unique_lock<std::mutex> lk(mu_);
        Job* free_job = nullptr;
        done_cv_.wait(lk, [&] {
            if (stop_) return true;
            for (Job& j : jobs_) {
                if (!j.active) {
                    free_job = &j;
                    return true;
                }
            }
            return false;
        });
        if (stop_ || free_job == nullptr) return io_err("prefetch: store is shutting down");
        Job& j = *free_job;
        j.ticket = next_ticket_++;
        j.slot   = slot;
        j.n      = n;
        j.nseg   = nseg;
        j.ids.clear();
        j.seg_off[0] = 0;
        for (uint32_t s = 0; s < nseg; ++s) {
            j.seg_lb[s] = segs[s].lb;
            j.ids.insert(j.ids.end(), segs[s].ids, segs[s].ids + segs[s].n);  // capacity reserved: no realloc
            j.seg_off[s + 1u] = j.seg_off[s] + segs[s].n;
        }
        j.dst    = dst;
        const uint32_t nw = static_cast<uint32_t>(std::max<size_t>(1u, workers_.size()));
        // Bulk (prefill) jobs: 16-row stripes so every worker issues preads (QD ~ worker count).
        const uint32_t stripe_rows = n >= kEngramPreadMinRows ? 16u : 64u;
        j.stripes  = std::clamp<uint32_t>((n + stripe_rows - 1u) / stripe_rows, 1u, nw);
        j.claimed  = 0;
        j.finished = 0;
        j.active   = true;
        j.failed   = false;
        *ticket = j.ticket;
    }
    work_cv_.notify_all();
    return Status::Ok();
}

Status Dsv41EngramStore::wait(uint64_t ticket) {
    bool failed = false;
    {
        std::unique_lock<std::mutex> lk(mu_);
        Job* job = nullptr;
        for (Job& j : jobs_) {
            if (j.active && j.ticket == ticket) {
                job = &j;
                break;
            }
        }
        if (job == nullptr) return Status::Ok();
        done_cv_.wait(lk, [&] { return stop_ || job->finished == job->stripes; });
        if (job->finished != job->stripes) return io_err("wait: store shut down mid-gather");
        failed      = job->failed;
        job->active = false;
    }
    done_cv_.notify_all();
    return failed ? io_err("gather failed (row outside local shard)") : Status::Ok();
}

double Dsv41EngramStore::gather_seconds() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return static_cast<double>(gather_ns_) * 1e-9;
}

void Dsv41EngramStore::process_stripe(Job& job, uint32_t stripe, GatherScratch* scratch) {
    const auto t_start = std::chrono::steady_clock::now();
    const uint32_t t0  = static_cast<uint32_t>((uint64_t(job.n) * stripe) / job.stripes);
    const uint32_t t1  = static_cast<uint32_t>((uint64_t(job.n) * (stripe + 1u)) / job.stripes);
    bool ok = true;
    const uint64_t m0 = scratch->mmap_records, p0 = scratch->pread_records, d0 = scratch->dedup_saved;
    if (t1 > t0) {
        const uint32_t len = t1 - t0;
        scratch->cur.resize(len);
        scratch->rows.resize(size_t(len) * kEngramTotalCols);
        for (uint32_t i = 0; i < len; ++i) scratch->cur[i] = compress(job.ids[t0 + i]);
        // Hash every segment piece overlapping [t0, t1) with that segment's own lookback (state after consuming the
        // segment's ids before the piece: only the last <= 3 ids matter).
        for (uint32_t s = 0; s < job.nseg; ++s) {
            const uint32_t a = std::max(t0, job.seg_off[s]), b = std::min(t1, job.seg_off[s + 1u]);
            if (a >= b) continue;
            EngramLookback lb = job.seg_lb[s];
            const uint32_t k0 = std::max(job.seg_off[s], a > kEngramLookback ? a - kEngramLookback : 0u);
            for (uint32_t k = k0; k < a; ++k) lb.push(compress(job.ids[k]));
            engram_hash_rows(params_[job.slot], pad_c_, lb, scratch->cur.data() + (a - t0), b - a,
                             scratch->rows.data() + size_t(a - t0) * kEngramTotalCols);
        }
        ok = gather_rows(job.slot, scratch->rows.data(), len, job.dst + uint64_t(t0) * local_row_bytes(),
                         job.n >= kEngramPreadMinRows, scratch)
                 .ok();
    }
    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t_start);
    std::lock_guard<std::mutex> lk(mu_);
    if (!ok) job.failed = true;
    gather_ns_ += static_cast<uint64_t>(ns.count());
    stats_.mmap_records += scratch->mmap_records - m0;
    stats_.pread_records += scratch->pread_records - p0;
    stats_.dedup_saved += scratch->dedup_saved - d0;
}

void Dsv41EngramStore::worker_main() {
    GatherScratch scratch;
    try {
        scratch.cur.reserve(max_rows_);
        scratch.rows.reserve(size_t(max_rows_) * kEngramTotalCols);
        scratch.keys.reserve(size_t(max_rows_) * local_cols());
    } catch (...) {
        // Falls back to growing on demand in process_stripe.
    }
    for (;;) {
        Job*     job    = nullptr;
        uint32_t stripe = 0;
        {
            std::unique_lock<std::mutex> lk(mu_);
            work_cv_.wait(lk, [&] {
                if (stop_) return true;
                job = nullptr;
                for (Job& j : jobs_) {
                    if (j.active && j.claimed < j.stripes && (job == nullptr || j.ticket < job->ticket)) job = &j;
                }
                return job != nullptr;
            });
            if (stop_) return;
            stripe = job->claimed++;
        }
        try {
            process_stripe(*job, stripe, &scratch);
        } catch (...) {
            std::lock_guard<std::mutex> lk(mu_);
            job->failed = true;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            job->finished += 1u;
        }
        done_cv_.notify_all();
    }
}

} // namespace stator::deepseek_v41
