// src/models/muse_glimmer/mg_weights.cpp — Muse-Glimmer O_DIRECT bundle reader, NVFP4 TP slicer, synthetic host weights
// and the consolidated per-rank device weight slab (see mg_weights.hpp for the residency model and the name contract).

#include "mg_weights.hpp"

#include "format/bundle_mmap.hpp"  // stator::validate_bundle_layout (src/format, format lane)

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

namespace stator::muse_glimmer {

namespace {

#define MGW_TRY(expr)                     \
    do {                                  \
        Status _st = (expr);              \
        if (!_st.ok()) return _st;        \
    } while (0)

constexpr uint64_t kDirectAlign      = 4096;
constexpr uint64_t kBounceBytes      = 8ull << 20;   // O_DIRECT bounce buffer
constexpr uint64_t kMaxBufferedRead  = 64ull << 20;  // per pread on the buffered fallback
constexpr uint64_t kMaxJsonBytes     = 64ull << 20;
constexpr uint64_t kViewAlign        = 256;          // every device region inside the slab
constexpr uint64_t kSlabAlign        = 4096;

constexpr uint64_t align_up(uint64_t v, uint64_t a) noexcept { return (v + a - 1u) / a * a; }

Status werr(const std::string& msg) { return Status::Err(ErrorCode::FormatError, "muse_glimmer weights: " + msg); }
Status ioerr(const std::string& path, const std::string& msg) {
    return Status::Err(ErrorCode::IoError, "muse_glimmer weights: " + msg + " (" + path + ", errno " +
                                               std::to_string(errno) + ")");
}

constexpr const char* kNamePrefixes[] = {"", "model.language_model.", "model.", "language_model.model.",
                                         "language_model."};

DType dtype_of(const StatorTensorDesc& d) noexcept { return static_cast<DType>(d.dtype); }

uint16_t f32_to_bf16(float f) noexcept {
    uint32_t b = 0;
    std::memcpy(&b, &f, sizeof(b));
    if ((b & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((b >> 16) | 0x0040u);  // quiet NaN
    const uint32_t rounding = 0x7FFFu + ((b >> 16) & 1u);
    return static_cast<uint16_t>((b + rounding) >> 16);
}

// Bytes of one NVFP4 view inside the slab: data | scales | pad16 | F32 scale2, 256 B aligned regions.
uint64_t nvfp4_slot_bytes(uint64_t n, uint64_t k) noexcept {
    return align_up(align_up(nvfp4_data_bytes(n, k), kViewAlign) + align_up(nvfp4_scale_bytes(n, k), 16u) + 16u,
                    kViewAlign);
}

bool read_full_pread(int fd, void* dst, uint64_t len, uint64_t off) noexcept {
    auto* p = static_cast<uint8_t*>(dst);
    uint64_t done = 0;
    while (done < len) {
        const ssize_t n = ::pread(fd, p + done, static_cast<size_t>(len - done), static_cast<off_t>(off + done));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        done += static_cast<uint64_t>(n);
    }
    return true;
}

// Deterministic generator for synthetic weights.
struct SplitMix {
    uint64_t s;
    uint64_t next() noexcept {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    float unit() noexcept { return static_cast<float>(next() >> 40) * (1.0f / 16777216.0f); }  // [0, 1)
};

} // namespace

// =====================================================================================================================
// Sharding math
// =====================================================================================================================
MgShardRange mg_shard_range(MgShard s, uint64_t n, uint64_t k, uint32_t tp, uint32_t rank) noexcept {
    MgShardRange r{0, n, 0, k};
    if (tp <= 1u || s == MgShard::Replicated) return r;
    if (rank >= tp) return MgShardRange{};
    if (s == MgShard::Cols) {
        r.cols = k / tp;
        r.col0 = uint64_t(rank) * r.cols;
    } else {  // Rows / Vocab
        r.rows = n / tp;
        r.row0 = uint64_t(rank) * r.rows;
    }
    return r;
}

Status mg_check_shardable(MgShard s, uint64_t n, uint64_t k, uint32_t tp) {
    if (n == 0u || k == 0u || (k % kNvfp4Group) != 0u) {
        return werr("NVFP4 tensor needs n > 0 and k % 16 == 0 (n=" + std::to_string(n) + ", k=" + std::to_string(k) + ")");
    }
    if (tp <= 1u || s == MgShard::Replicated) return Status::Ok();
    if (s == MgShard::Cols) {
        if ((k % tp) != 0u || ((k / tp) % kNvfp4Group) != 0u) {
            return werr("row-parallel K split needs (k / tp) % 16 == 0 (k=" + std::to_string(k) + ")");
        }
        return Status::Ok();
    }
    if ((n % tp) != 0u) return werr("column-parallel / vocab split needs n % tp == 0 (n=" + std::to_string(n) + ")");
    return Status::Ok();
}

void mg_gather_byte_cols(const uint8_t* src, uint64_t rows, uint64_t src_row_bytes, uint64_t byte0, uint64_t nbytes,
                         uint8_t* dst) noexcept {
    if (nbytes == 0u) return;
    if (byte0 == 0u && nbytes == src_row_bytes) {
        std::memcpy(dst, src, static_cast<size_t>(rows * nbytes));
        return;
    }
    for (uint64_t r = 0; r < rows; ++r) {
        std::memcpy(dst + r * nbytes, src + r * src_row_bytes + byte0, static_cast<size_t>(nbytes));
    }
}

Status mg_slice_nvfp4_host(const MgHostNvfp4& full, const MgShardRange& r, MgHostNvfp4* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "mg_slice_nvfp4_host: null out");
    if (!full.consistent()) return werr("mg_slice_nvfp4_host: inconsistent source tensor");
    if (r.rows == 0u || r.cols == 0u || r.row0 + r.rows > full.n || r.col0 + r.cols > full.k ||
        (r.col0 % kNvfp4Group) != 0u || (r.cols % kNvfp4Group) != 0u) {
        return werr("mg_slice_nvfp4_host: shard range outside the tensor or not 16-column aligned");
    }
    if (full.scales_swizzled && (r.rows != full.n || r.cols != full.k)) {
        return Status::Err(ErrorCode::Unsupported, "muse_glimmer weights: swizzled NVFP4 scales cannot be sliced");
    }
    MgHostNvfp4 o;
    o.n = static_cast<uint32_t>(r.rows);
    o.k = static_cast<uint32_t>(r.cols);
    o.scale2 = full.scale2;
    o.input_scale = full.input_scale;
    o.scales_swizzled = full.scales_swizzled;
    o.data.resize(static_cast<size_t>(nvfp4_data_bytes(r.rows, r.cols)));
    o.scales.resize(static_cast<size_t>(nvfp4_scale_bytes(r.rows, r.cols)));
    const uint64_t rs = nvfp4_row_bytes(full.k), ss = nvfp4_scale_row_bytes(full.k);
    mg_gather_byte_cols(full.data.data() + r.row0 * rs, r.rows, rs, nvfp4_row_bytes(r.col0), nvfp4_row_bytes(r.cols),
                        o.data.data());
    mg_gather_byte_cols(full.scales.data() + r.row0 * ss, r.rows, ss, nvfp4_scale_row_bytes(r.col0),
                        nvfp4_scale_row_bytes(r.cols), o.scales.data());
    *out = std::move(o);
    return Status::Ok();
}

// =====================================================================================================================
// NVFP4 decoding (host reference)
// =====================================================================================================================
float mg_e2m1_value(uint8_t nibble) noexcept {
    static constexpr float kLut[16] = {0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
                                       -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
    return kLut[nibble & 0x0Fu];
}

float mg_e4m3_to_f32(uint8_t b) noexcept {
    const bool neg = (b & 0x80u) != 0u;
    const uint32_t e = (b >> 3) & 0x0Fu;
    const uint32_t m = b & 0x07u;
    float v = 0.0f;
    if (e == 0x0Fu && m == 0x07u) {
        v = std::nanf("");
    } else if (e == 0u) {
        v = std::ldexp(static_cast<float>(m), -9);  // m / 8 * 2^-6
    } else {
        v = std::ldexp(1.0f + static_cast<float>(m) / 8.0f, static_cast<int>(e) - 7);
    }
    return neg ? -v : v;
}

void mg_dequant_nvfp4_host(const MgHostNvfp4& t, std::vector<float>* out) {
    out->assign(size_t(t.n) * t.k, 0.0f);
    if (!t.consistent()) return;
    const uint64_t rs = nvfp4_row_bytes(t.k), ss = nvfp4_scale_row_bytes(t.k);
    for (uint64_t r = 0; r < t.n; ++r) {
        for (uint64_t c = 0; c < t.k; ++c) {
            const uint8_t byte = t.data[r * rs + c / 2u];
            const uint8_t nib = (c & 1u) != 0u ? static_cast<uint8_t>(byte >> 4) : static_cast<uint8_t>(byte & 0x0Fu);
            const float s = mg_e4m3_to_f32(t.scales[r * ss + c / kNvfp4Group]);
            (*out)[r * t.k + c] = mg_e2m1_value(nib) * s * t.scale2;
        }
    }
}

// =====================================================================================================================
// Synthetic host weights
// =====================================================================================================================
Status make_mg_synthetic_host_weights(const MgConfig& c, uint64_t seed, MgHostWeights* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "make_mg_synthetic_host_weights: null out");
    SplitMix rng{seed ^ 0x4D47574549474854ULL};  // "MGWEIGHT"
    // E4M3 block scales 2^-6, 1.5 * 2^-6, 2^-5 with scale2 0.5 => decoded std ~0.02 .. 0.04.
    static constexpr uint8_t kScales[3] = {0x08u, 0x0Cu, 0x10u};
    auto gen = [&](uint64_t n, uint64_t k, MgHostNvfp4* t) {
        t->n = static_cast<uint32_t>(n);
        t->k = static_cast<uint32_t>(k);
        t->data.resize(static_cast<size_t>(nvfp4_data_bytes(n, k)));
        t->scales.resize(static_cast<size_t>(nvfp4_scale_bytes(n, k)));
        for (uint8_t& b : t->data) b = static_cast<uint8_t>(rng.next() >> 56);
        for (uint8_t& b : t->scales) b = kScales[rng.next() % 3u];
        t->scale2 = 0.5f;
        t->input_scale = 0.0f;
        t->scales_swizzled = false;
    };
    auto norm = [&](uint64_t n, float center, float amp, std::vector<uint16_t>* v) {
        v->resize(static_cast<size_t>(n));
        for (uint16_t& h : *v) h = f32_to_bf16(center + amp * (2.0f * rng.unit() - 1.0f));
    };
    const uint64_t D = c.hidden_size, V = c.vocab_size, QD = c.q_dim(), KD = c.kv_dim(), I = c.intermediate_size;
    MgHostWeights w;
    gen(V, D, &w.embed);
    gen(V, D, &w.lm_head);
    norm(D, 1.0f, 0.1f, &w.final_norm);
    w.layers.resize(c.num_layers);
    for (uint32_t l = 0; l < c.num_layers; ++l) {
        MgHostLayer& L = w.layers[l];
        norm(D, 0.0f, 0.1f, &L.input_norm);
        norm(D, 0.0f, 0.1f, &L.post_attn_norm);
        norm(D, 0.0f, 0.1f, &L.pre_ff_norm);
        norm(D, 0.0f, 0.1f, &L.post_ff_norm);
        gen(QD, D, &L.q);
        gen(KD, D, &L.k);
        gen(KD, D, &L.v);
        gen(QD, D, &L.gate);
        gen(D, QD, &L.o);
        gen(I, D, &L.mlp_gate);
        gen(I, D, &L.mlp_up);
        gen(D, I, &L.mlp_down);
    }
    *out = std::move(w);
    return Status::Ok();
}

// =====================================================================================================================
// MgBundleReader
// =====================================================================================================================
MgBundleReader::~MgBundleReader() {
    if (fd_direct_ >= 0) ::close(fd_direct_);
    if (fd_buf_ >= 0) ::close(fd_buf_);
    std::free(bounce_);
}

Status MgBundleReader::open(const std::string& path, bool allow_direct_io, std::unique_ptr<MgBundleReader>* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "MgBundleReader::open: null out");
    out->reset();
    std::unique_ptr<MgBundleReader> r(new MgBundleReader());
    r->path_ = path;
    r->fd_buf_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (r->fd_buf_ < 0) return ioerr(path, "failed to open bundle");
    struct stat sb{};
    if (::fstat(r->fd_buf_, &sb) != 0) return ioerr(path, "fstat failed");
    const uint64_t file_size = static_cast<uint64_t>(sb.st_size);

    // Header + layout.
    if (file_size < kHeaderBytes || !read_full_pread(r->fd_buf_, &r->header_, kHeaderBytes, 0)) {
        return werr("truncated bundle header (" + path + ")");
    }
    MGW_TRY(decode_bundle_header(r->header_, &r->info_));
    MGW_TRY(validate_bundle_layout(r->header_, file_size));
    if (r->info_.format_version != kFormatVersionV2) {
        return Status::Err(ErrorCode::Unsupported, "muse_glimmer weights: bundle is not STATOR01 / DYNAMO01 v2");
    }
    r->info_.path = path;
    const uint64_t json_bytes = r->header_.json_meta_bytes;
    if (json_bytes > kMaxJsonBytes) return werr("JSON metadata larger than 64 MiB");
    if (json_bytes > 0u) {
        r->info_.json_meta.resize(static_cast<size_t>(json_bytes));
        if (!read_full_pread(r->fd_buf_, r->info_.json_meta.data(), json_bytes, r->header_.json_meta_offset)) {
            return ioerr(path, "failed to read JSON metadata");
        }
    }

    // Descriptor table + per-tensor bounds.
    r->descs_.resize(r->header_.num_tensors);
    if (r->header_.table_bytes > 0u &&
        !read_full_pread(r->fd_buf_, r->descs_.data(), r->header_.table_bytes, r->header_.table_offset)) {
        return ioerr(path, "failed to read the tensor descriptor table");
    }
    r->index_.reserve(r->descs_.size() * 2u + 1u);
    for (size_t i = 0; i < r->descs_.size(); ++i) {
        const StatorTensorDesc& d = r->descs_[i];
        if (::strnlen(d.name, kNameMax) == kNameMax || d.name[0] == '\0') return werr("malformed tensor name in table");
        const std::string name(d.name);
        const bool unwired = (d.tensor_flags & kTensorUnwired) != 0u;
        const uint64_t slab = unwired ? r->info_.unwired_data_bytes : r->info_.wired_data_bytes;
        if (unwired && slab == 0u) return werr("unwired tensor in a bundle without an unwired slab: " + name);
        if (d.byte_length > 0u && !format::range_within(d.data_offset, d.byte_length, slab)) {
            return werr("tensor payload exceeds its slab: " + name);
        }
        if (d.aux_bytes > 0u && !format::range_within(d.aux_offset, d.aux_bytes, slab)) {
            return werr("tensor aux exceeds its slab: " + name);
        }
        if (!r->index_.emplace(name, i).second) return werr("duplicate tensor name: " + name);
    }

    // O_DIRECT descriptor (Linux) / uncached buffered descriptor (macOS).
#if defined(__linux__) && defined(O_DIRECT)
    if (allow_direct_io) {
        r->fd_direct_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
        if (r->fd_direct_ < 0) r->stats_.direct_io_rejected = true;
    }
#else
    (void)allow_direct_io;
#  if defined(F_NOCACHE)
    (void)::fcntl(r->fd_buf_, F_NOCACHE, 1);
#  endif
#endif
    void* bounce = nullptr;
    if (::posix_memalign(&bounce, kDirectAlign, kBounceBytes) != 0 || bounce == nullptr) {
        return Status::Err(ErrorCode::OutOfMemory, "muse_glimmer weights: cannot allocate the O_DIRECT bounce buffer");
    }
    r->bounce_ = static_cast<uint8_t*>(bounce);
    r->bounce_bytes_ = kBounceBytes;
    *out = std::move(r);
    return Status::Ok();
}

const StatorTensorDesc* MgBundleReader::find(std::string_view name) const noexcept {
    const auto it = index_.find(std::string(name));
    return it == index_.end() ? nullptr : &descs_[it->second];
}

uint64_t MgBundleReader::data_file_offset(const StatorTensorDesc& d) const noexcept {
    const bool unwired = (d.tensor_flags & kTensorUnwired) != 0u;
    return (unwired ? info_.unwired_data_offset : info_.wired_data_offset) + d.data_offset;
}

uint64_t MgBundleReader::aux_file_offset(const StatorTensorDesc& d) const noexcept {
    const bool unwired = (d.tensor_flags & kTensorUnwired) != 0u;
    return (unwired ? info_.unwired_data_offset : info_.wired_data_offset) + d.aux_offset;
}

void MgBundleReader::drop_cache(uint64_t off, uint64_t len) noexcept {
#if defined(POSIX_FADV_DONTNEED)
    (void)::posix_fadvise(fd_buf_, static_cast<off_t>(off), static_cast<off_t>(len), POSIX_FADV_DONTNEED);
#else
    (void)off;
    (void)len;
#endif
}

Status MgBundleReader::read(uint64_t file_off, uint64_t len, void* dst) {
    if (len == 0u) return Status::Ok();
    if (dst == nullptr || len > UINT64_MAX - file_off) {
        return Status::Err(ErrorCode::InvalidArgument, "MgBundleReader::read: bad arguments");
    }
    auto* out = static_cast<uint8_t*>(dst);
    uint64_t cur = file_off;
    const uint64_t end = file_off + len;
    while (cur < end) {
        if (fd_direct_ >= 0) {
            const uint64_t a0 = cur & ~(kDirectAlign - 1u);
            const uint64_t span = std::min<uint64_t>(bounce_bytes_, align_up(end, kDirectAlign) - a0);
            const ssize_t n = ::pread(fd_direct_, bounce_, static_cast<size_t>(span), static_cast<off_t>(a0));
            if (n < 0) {
                if (errno == EINTR) continue;
                if (errno == EINVAL || errno == EOPNOTSUPP) {  // filesystem rejects O_DIRECT: permanent fallback
                    ::close(fd_direct_);
                    fd_direct_ = -1;
                    stats_.direct_io_rejected = true;
                    continue;
                }
                return ioerr(path_, "O_DIRECT pread failed");
            }
            ++stats_.read_calls;
            const uint64_t got_end = a0 + static_cast<uint64_t>(n);
            if (n == 0 || got_end <= cur) return ioerr(path_, "unexpected EOF");
            const uint64_t take = std::min(end, got_end) - cur;
            std::memcpy(out, bounce_ + (cur - a0), static_cast<size_t>(take));
            out += take;
            cur += take;
            stats_.used_direct_io = true;
        } else {
            const uint64_t want = std::min<uint64_t>(end - cur, kMaxBufferedRead);
            const ssize_t n = ::pread(fd_buf_, out, static_cast<size_t>(want), static_cast<off_t>(cur));
            if (n < 0) {
                if (errno == EINTR) continue;
                return ioerr(path_, "pread failed");
            }
            if (n == 0) return ioerr(path_, "unexpected EOF");
            ++stats_.read_calls;
            out += n;
            cur += static_cast<uint64_t>(n);
        }
    }
    stats_.bytes_read += len;
    drop_cache(file_off, len);  // no-op for pages O_DIRECT never cached; drops buffered-fallback pages
    return Status::Ok();
}

// =====================================================================================================================
// NVFP4 / norm resolution + rank-local reads
// =====================================================================================================================
Status mg_resolve_nvfp4(MgBundleReader& r, std::string_view stem, MgNvfp4Source* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "mg_resolve_nvfp4: null out");
    const std::string s(stem);
    const StatorTensorDesc* main = nullptr;
    std::string prefix;
    for (const char* p : kNamePrefixes) {
        for (const char* suffix : {".weight", ""}) {
            const std::string name = std::string(p) + s + suffix;
            if ((main = r.find(name)) != nullptr) {
                prefix = p;
                out->name = name;
                break;
            }
        }
        if (main != nullptr) break;
    }
    if (main == nullptr) return werr("missing tensor " + s + ".weight");
    const std::string& name = out->name;

    // Logical shape.
    const DType dt = dtype_of(*main);
    uint64_t n = 0, k = 0;
    const bool nd2 = main->ndim == 2u;
    const bool nd3 = main->ndim == 3u && main->shape[0] == 1u;
    if (!nd2 && !nd3) return werr(name + ": NVFP4 tensor must be [N, K] or [1, N, K]");
    const uint64_t d0 = nd2 ? main->shape[0] : main->shape[1];
    const uint64_t d1 = nd2 ? main->shape[1] : main->shape[2];
    if (dt != DType::FP4_E2M1_PACKED && dt != DType::U8) {
        return werr(name + ": NVFP4 tensor must be FP4_E2M1_PACKED or U8");
    }
    // The packer writes the LOGICAL shape (N, K) (byte_length N*K/2); raw HF ModelOpt U8 tensors carry the packed
    // shape (N, K/2) (byte_length N*(K/2)). byte_length disambiguates both spellings for either dtype.
    n = d0;
    if (d1 % 2u == 0u && main->byte_length == d0 * (d1 / 2u)) {
        k = d1;
    } else if (main->byte_length == d0 * d1) {
        k = d1 * 2u;
    } else {
        return werr(name + ": byte_length " + std::to_string(main->byte_length) + " matches neither the logical [" +
                    std::to_string(d0) + ", " + std::to_string(d1) + "] nor the packed shape");
    }
    const uint16_t qk = main->quant_kind;
    if (qk != static_cast<uint16_t>(QuantKind::NVFP4_G16) && qk != static_cast<uint16_t>(QuantKind::None)) {
        return werr(name + ": quant_kind must be NVFP4_G16");
    }
    if (main->group_size != 0u && main->group_size != kNvfp4Group) return werr(name + ": group_size must be 16");
    if (n == 0u || k == 0u || (k % kNvfp4Group) != 0u || n > 0xFFFFFFFFull || k > 0xFFFFFFFFull) {
        return werr(name + ": bad NVFP4 shape");
    }
    if (main->byte_length != nvfp4_data_bytes(n, k)) {
        return werr(name + ": byte_length " + std::to_string(main->byte_length) + " != N*K/2 = " +
                    std::to_string(nvfp4_data_bytes(n, k)));
    }
    MgNvfp4Source src;
    src.main = main;
    src.name = name;
    src.n = static_cast<uint32_t>(n);
    src.k = static_cast<uint32_t>(k);
    src.data_off = r.data_file_offset(*main);
    src.swizzled = (main->layout_flags & kLayoutCutlassNvfp4ScaleSwizzle) != 0u;

    // Block scales (+ optional qwen4-style F32 trailer).
    const uint64_t sb = nvfp4_scale_bytes(n, k);
    bool have_trailer = false;
    float trailer = 0.0f;
    if (main->aux_bytes == sb) {
        src.scales_off = r.aux_file_offset(*main);
    } else if (main->aux_bytes == align_up(sb, 16u) + 4u) {
        src.scales_off = r.aux_file_offset(*main);
        MGW_TRY(r.read(src.scales_off + align_up(sb, 16u), 4u, &trailer));
        have_trailer = true;
    } else if (main->aux_bytes == 0u) {
        const StatorTensorDesc* sc = r.find(prefix + s + ".weight_scale");
        if (sc == nullptr) return werr(name + ": missing E4M3 block scales (aux or " + s + ".weight_scale)");
        if ((dtype_of(*sc) != DType::FP8_E4M3 && dtype_of(*sc) != DType::U8) || sc->byte_length != sb) {
            return werr(name + ": weight_scale must be E4M3 [N, K/16] (" + std::to_string(sb) + " bytes)");
        }
        src.scales = sc;
        src.scales_off = r.data_file_offset(*sc);
        src.swizzled = src.swizzled || (sc->layout_flags & kLayoutCutlassNvfp4ScaleSwizzle) != 0u;
    } else {
        return werr(name + ": aux_bytes " + std::to_string(main->aux_bytes) + " is neither N*K/16 nor the "
                    "scales|pad16|F32 layout");
    }

    // Tensor scale (weight_scale_2).
    auto read_f32_companion = [&](const std::string& cname, float* v, bool* found) -> Status {
        *found = false;
        const StatorTensorDesc* d = r.find(cname);
        if (d == nullptr) return Status::Ok();
        if (dtype_of(*d) != DType::F32 || d->byte_length != 4u) return werr(cname + ": expected an F32 scalar");
        MGW_TRY(r.read(r.data_file_offset(*d), 4u, v));
        *found = true;
        return Status::Ok();
    };
    if (have_trailer) {
        src.scale2 = trailer;
    } else if (std::isfinite(main->scalar_scale) && main->scalar_scale != 0.0f) {
        src.scale2 = main->scalar_scale;
    } else {
        bool found = false;
        MGW_TRY(read_f32_companion(prefix + s + ".weight_scale_2", &src.scale2, &found));
        if (!found) return werr(name + ": missing weight_scale_2 (aux trailer, scalar_scale or companion tensor)");
    }
    if (!std::isfinite(src.scale2) || src.scale2 == 0.0f) return werr(name + ": weight_scale_2 must be finite, != 0");
    {
        bool found = false;
        MGW_TRY(read_f32_companion(prefix + s + ".input_scale", &src.input_scale, &found));
        if (found && (!std::isfinite(src.input_scale) || src.input_scale < 0.0f)) {
            return werr(name + ": input_scale must be finite and >= 0");
        }
    }
    *out = std::move(src);
    return Status::Ok();
}

Status mg_read_nvfp4_local(MgBundleReader& r, const MgNvfp4Source& src, const MgShardRange& range, MgHostNvfp4* out,
                           uint64_t chunk_bytes) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "mg_read_nvfp4_local: null out");
    if (range.rows == 0u || range.cols == 0u || range.row0 + range.rows > src.n || range.col0 + range.cols > src.k ||
        (range.col0 % kNvfp4Group) != 0u || (range.cols % kNvfp4Group) != 0u) {
        return werr(src.name + ": shard range outside the tensor or not 16-column aligned");
    }
    if (src.swizzled && (range.rows != src.n || range.cols != src.k)) {
        return Status::Err(ErrorCode::Unsupported,
                           "muse_glimmer weights: " + src.name + " has swizzled NVFP4 scales and cannot be sliced");
    }
    MgHostNvfp4 o;
    o.n = static_cast<uint32_t>(range.rows);
    o.k = static_cast<uint32_t>(range.cols);
    o.scale2 = src.scale2;
    o.input_scale = src.input_scale;
    o.scales_swizzled = src.swizzled;
    o.data.resize(static_cast<size_t>(nvfp4_data_bytes(range.rows, range.cols)));
    o.scales.resize(static_cast<size_t>(nvfp4_scale_bytes(range.rows, range.cols)));
    const uint64_t rs = nvfp4_row_bytes(src.k), ss = nvfp4_scale_row_bytes(src.k);
    if (range.cols == src.k) {
        // Row shard / replicated: one contiguous span each.
        MGW_TRY(r.read(src.data_off + range.row0 * rs, range.rows * rs, o.data.data()));
        MGW_TRY(r.read(src.scales_off + range.row0 * ss, range.rows * ss, o.scales.data()));
    } else {
        // Column (K) shard: whole-row chunks gathered on the host.
        const uint64_t chunk_rows = std::max<uint64_t>(1u, chunk_bytes / rs);
        std::vector<uint8_t> tmp(static_cast<size_t>(std::min<uint64_t>(chunk_rows, range.rows) * rs));
        const uint64_t db0 = nvfp4_row_bytes(range.col0), dbn = nvfp4_row_bytes(range.cols);
        const uint64_t sb0 = nvfp4_scale_row_bytes(range.col0), sbn = nvfp4_scale_row_bytes(range.cols);
        for (uint64_t r0 = 0; r0 < range.rows; r0 += chunk_rows) {
            const uint64_t cnt = std::min(chunk_rows, range.rows - r0);
            const uint64_t row = range.row0 + r0;
            MGW_TRY(r.read(src.data_off + row * rs, cnt * rs, tmp.data()));
            mg_gather_byte_cols(tmp.data(), cnt, rs, db0, dbn, o.data.data() + r0 * dbn);
            MGW_TRY(r.read(src.scales_off + row * ss, cnt * ss, tmp.data()));
            mg_gather_byte_cols(tmp.data(), cnt, ss, sb0, sbn, o.scales.data() + r0 * sbn);
        }
    }
    r.stats().peak_host_bytes = std::max<uint64_t>(r.stats().peak_host_bytes, o.data.size() + o.scales.size());
    *out = std::move(o);
    return Status::Ok();
}

Status mg_read_norm(MgBundleReader& r, std::string_view stem, uint64_t n, std::vector<uint16_t>* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "mg_read_norm: null out");
    const std::string s(stem);
    const StatorTensorDesc* d = nullptr;
    std::string name;
    for (const char* p : kNamePrefixes) {
        for (const char* suffix : {".weight", ""}) {
            name = std::string(p) + s + suffix;
            if ((d = r.find(name)) != nullptr) break;
        }
        if (d != nullptr) break;
    }
    if (d == nullptr) return werr("missing tensor " + s + ".weight");
    uint64_t numel = 1;
    for (uint32_t i = 0; i < d->ndim && i < 4u; ++i) numel *= d->shape[i];
    if (numel != n) return werr(name + ": expected " + std::to_string(n) + " elements");
    const DType dt = dtype_of(*d);
    out->assign(static_cast<size_t>(n), 0u);
    if (dt == DType::BF16 && d->byte_length == n * 2u) {
        return r.read(r.data_file_offset(*d), n * 2u, out->data());
    }
    if (dt == DType::F32 && d->byte_length == n * 4u) {
        std::vector<float> tmp(static_cast<size_t>(n));
        MGW_TRY(r.read(r.data_file_offset(*d), n * 4u, tmp.data()));
        for (uint64_t i = 0; i < n; ++i) (*out)[i] = f32_to_bf16(tmp[i]);
        return Status::Ok();
    }
    return werr(name + ": expected a BF16 (or F32) [" + std::to_string(n) + "] tensor");
}

// =====================================================================================================================
// Weight enumeration (identical order for sizing, bundle load and host upload)
// =====================================================================================================================
namespace {

enum class Wid : uint8_t {
    Embed, LmHead, FinalNorm, InNorm, PostAttnNorm, PreFfNorm, PostFfNorm, Q, K, V, Gate, O, MlpGate, MlpUp, MlpDown
};

template <class Vis>
Status visit_weights(const MgConfig& c, MgWeights* w, Vis& vis) {
    const uint64_t D = c.hidden_size, Vv = c.vocab_size, QD = c.q_dim(), KD = c.kv_dim(), I = c.intermediate_size;
    if (w != nullptr) w->layers.assign(c.num_layers, MgLayerWeights{});
    MGW_TRY(vis.nvfp4(Wid::Embed, -1, std::string("embed_tokens"), MgShard::Replicated, Vv, D,
                      w != nullptr ? &w->embed : nullptr));
    for (uint32_t l = 0; l < c.num_layers; ++l) {
        MgLayerWeights* L = w != nullptr ? &w->layers[l] : nullptr;
        const int32_t li = static_cast<int32_t>(l);
        MGW_TRY(vis.norm(Wid::InNorm, li, mg_layer_name(l, "input_layernorm"), D, L ? &L->input_norm : nullptr));
        MGW_TRY(vis.norm(Wid::PostAttnNorm, li, mg_layer_name(l, "post_attention_layernorm"), D,
                         L ? &L->post_attn_norm : nullptr));
        MGW_TRY(vis.norm(Wid::PreFfNorm, li, mg_layer_name(l, "pre_feedforward_layernorm"), D,
                         L ? &L->pre_ff_norm : nullptr));
        MGW_TRY(vis.norm(Wid::PostFfNorm, li, mg_layer_name(l, "post_feedforward_layernorm"), D,
                         L ? &L->post_ff_norm : nullptr));
        MGW_TRY(vis.nvfp4(Wid::Q, li, mg_layer_name(l, "self_attn.q_proj"), MgShard::Rows, QD, D, L ? &L->q : nullptr));
        MGW_TRY(vis.nvfp4(Wid::K, li, mg_layer_name(l, "self_attn.k_proj"), MgShard::Rows, KD, D, L ? &L->k : nullptr));
        MGW_TRY(vis.nvfp4(Wid::V, li, mg_layer_name(l, "self_attn.v_proj"), MgShard::Rows, KD, D, L ? &L->v : nullptr));
        MGW_TRY(vis.nvfp4(Wid::Gate, li, mg_layer_name(l, "self_attn.gate_proj"), MgShard::Rows, QD, D,
                          L ? &L->gate : nullptr));
        MGW_TRY(vis.nvfp4(Wid::O, li, mg_layer_name(l, "self_attn.o_proj"), MgShard::Cols, D, QD, L ? &L->o : nullptr));
        MGW_TRY(vis.nvfp4(Wid::MlpGate, li, mg_layer_name(l, "mlp.gate_proj"), MgShard::Rows, I, D,
                          L ? &L->mlp_gate : nullptr));
        MGW_TRY(vis.nvfp4(Wid::MlpUp, li, mg_layer_name(l, "mlp.up_proj"), MgShard::Rows, I, D,
                          L ? &L->mlp_up : nullptr));
        MGW_TRY(vis.nvfp4(Wid::MlpDown, li, mg_layer_name(l, "mlp.down_proj"), MgShard::Cols, D, I,
                          L ? &L->mlp_down : nullptr));
    }
    MGW_TRY(vis.norm(Wid::FinalNorm, -1, std::string("norm"), D, w != nullptr ? &w->final_norm : nullptr));
    MGW_TRY(vis.nvfp4(Wid::LmHead, -1, std::string("lm_head"), MgShard::Vocab, Vv, D,
                      w != nullptr ? &w->lm_head : nullptr));
    return Status::Ok();
}

struct SizeVis {
    const MgConfig& c;
    uint64_t        total;
    Status nvfp4(Wid, int32_t, const std::string&, MgShard s, uint64_t n, uint64_t k, MgNvfp4View*) {
        const MgShardRange r = mg_shard_range(s, n, k, c.tp_size, c.tp_rank);
        total += nvfp4_slot_bytes(r.rows, r.cols);
        return Status::Ok();
    }
    Status norm(Wid, int32_t, const std::string&, uint64_t n, BufferView*) {
        total += align_up(n * 2u, kViewAlign);
        return Status::Ok();
    }
};

const MgHostNvfp4* host_nvfp4(const MgHostWeights& h, Wid id, int32_t layer) noexcept {
    if (id == Wid::Embed) return &h.embed;
    if (id == Wid::LmHead) return &h.lm_head;
    if (layer < 0 || static_cast<size_t>(layer) >= h.layers.size()) return nullptr;
    const MgHostLayer& L = h.layers[static_cast<size_t>(layer)];
    switch (id) {
        case Wid::Q: return &L.q;
        case Wid::K: return &L.k;
        case Wid::V: return &L.v;
        case Wid::Gate: return &L.gate;
        case Wid::O: return &L.o;
        case Wid::MlpGate: return &L.mlp_gate;
        case Wid::MlpUp: return &L.mlp_up;
        case Wid::MlpDown: return &L.mlp_down;
        default: return nullptr;
    }
}

const std::vector<uint16_t>* host_norm(const MgHostWeights& h, Wid id, int32_t layer) noexcept {
    if (id == Wid::FinalNorm) return &h.final_norm;
    if (layer < 0 || static_cast<size_t>(layer) >= h.layers.size()) return nullptr;
    const MgHostLayer& L = h.layers[static_cast<size_t>(layer)];
    switch (id) {
        case Wid::InNorm: return &L.input_norm;
        case Wid::PostAttnNorm: return &L.post_attn_norm;
        case Wid::PreFfNorm: return &L.pre_ff_norm;
        case Wid::PostFfNorm: return &L.post_ff_norm;
        default: return nullptr;
    }
}

bool is_mlp(Wid id) noexcept { return id == Wid::MlpGate || id == Wid::MlpUp || id == Wid::MlpDown; }

float cfg_input_scale(const MgConfig& c, Wid id, int32_t layer) noexcept {
    if (layer < 0 || !is_mlp(id)) return 0.0f;
    const MgLayerInputScales s = c.input_scale(static_cast<uint32_t>(layer));
    return id == Wid::MlpGate ? s.gate : (id == Wid::MlpUp ? s.up : s.down);
}

} // namespace

uint64_t mg_weights_device_bytes(const MgConfig& cfg) noexcept {
    SizeVis vis{cfg, 0u};
    const Status st = visit_weights(cfg, nullptr, vis);
    return st.ok() ? vis.total : 0u;
}

// =====================================================================================================================
// MgWeights::Builder — places rank-local host tensors into the consolidated device slab
// =====================================================================================================================
struct MgWeights::Builder {
    CudaStream& stream;
    MgWeights&  w;
    uint64_t    off;

    Status put_nvfp4(const MgHostNvfp4& h, uint64_t exp_n, uint64_t exp_k, MgNvfp4View* dst) {
        if (!h.consistent() || h.n != exp_n || h.k != exp_k) {
            return werr("rank-local NVFP4 tensor shape [" + std::to_string(h.n) + ", " + std::to_string(h.k) +
                        "] != expected [" + std::to_string(exp_n) + ", " + std::to_string(exp_k) + "]");
        }
        const uint64_t db = h.data.size(), sb = h.scales.size();
        const uint64_t data_off = off;
        const uint64_t sc_off = data_off + align_up(db, kViewAlign);
        const uint64_t s2_off = sc_off + align_up(sb, 16u);
        const uint64_t slot = nvfp4_slot_bytes(h.n, h.k);
        if (off + slot > w.slab_.size) return werr("internal: weight slab overflow");
        const float s2 = h.scale2;
        MGW_TRY(stream.copy_h2d_async(w.slab_.view(data_off, db), h.data.data(), db));
        MGW_TRY(stream.copy_h2d_async(w.slab_.view(sc_off, sb), h.scales.data(), sb));
        MGW_TRY(stream.copy_h2d_async(w.slab_.view(s2_off, 4u), &s2, 4u));
        MGW_TRY(stream.synchronize());  // the host temporaries (and `s2`) are released by the caller right after
        w.stats_.peak_host_bytes = std::max<uint64_t>(w.stats_.peak_host_bytes, db + sb);
        if (dst != nullptr) {
            dst->data            = w.slab_.view(data_off, db);
            dst->scales          = w.slab_.view(sc_off, sb);
            dst->scale2_dev      = w.slab_.view(s2_off, 4u);
            dst->scale2          = h.scale2;
            dst->input_scale     = h.input_scale;
            dst->n               = h.n;
            dst->k               = h.k;
            dst->scales_swizzled = h.scales_swizzled;
        }
        off += slot;
        return Status::Ok();
    }

    Status put_norm(const std::vector<uint16_t>& h, uint64_t n, BufferView* dst) {
        if (h.size() != n) return werr("norm length " + std::to_string(h.size()) + " != " + std::to_string(n));
        const uint64_t bytes = n * 2u;
        if (off + align_up(bytes, kViewAlign) > w.slab_.size) return werr("internal: weight slab overflow");
        MGW_TRY(stream.copy_h2d_async(w.slab_.view(off, bytes), h.data(), bytes));
        MGW_TRY(stream.synchronize());
        if (dst != nullptr) *dst = w.slab_.view(off, bytes);
        off += align_up(bytes, kViewAlign);
        return Status::Ok();
    }

    Status alloc(CudaDevice& dev, uint64_t total) {
        if (total == 0u) return werr("internal: empty weight slab");
        MGW_TRY(OomGuard::check_budget(total, OomGuard::recommended_os_reserve_bytes(), "muse_glimmer weights"));
        MGW_TRY(dev.alloc_device(align_up(total, kSlabAlign), kSlabAlign, &w.slab_));
        return stream.memset_async(w.slab_.view(0, w.slab_.size), 0, w.slab_.size);  // deterministic padding
    }
};

namespace {

struct BundleVis {
    MgBundleReader&      r;
    const MgConfig&      c;
    MgWeights::Builder&  b;

    Status nvfp4(Wid id, int32_t layer, const std::string& stem, MgShard s, uint64_t n, uint64_t k, MgNvfp4View* dst) {
        MgNvfp4Source src;
        MGW_TRY(mg_resolve_nvfp4(r, stem, &src));
        MGW_TRY(mg_check_shardable(s, n, k, c.tp_size));
        const MgShardRange local = mg_shard_range(s, n, k, c.tp_size, c.tp_rank);
        const bool presharded = c.bundle_tp_size > 1u;
        const uint64_t sn = presharded ? local.rows : n, sk = presharded ? local.cols : k;
        if (src.n != sn || src.k != sk) {
            return werr(src.name + ": bundle shape [" + std::to_string(src.n) + ", " + std::to_string(src.k) +
                        "] != expected [" + std::to_string(sn) + ", " + std::to_string(sk) + "]");
        }
        const MgShardRange rr = presharded ? MgShardRange{0u, sn, 0u, sk} : local;
        MgHostNvfp4 h;
        MGW_TRY(mg_read_nvfp4_local(r, src, rr, &h));
        const float ov = cfg_input_scale(c, id, layer);
        if (ov != 0.0f) h.input_scale = ov;
        return b.put_nvfp4(h, local.rows, local.cols, dst);  // `h` is freed on return
    }

    Status norm(Wid, int32_t, const std::string& stem, uint64_t n, BufferView* dst) {
        std::vector<uint16_t> h;
        MGW_TRY(mg_read_norm(r, stem, n, &h));
        return b.put_norm(h, n, dst);
    }
};

struct HostVis {
    const MgHostWeights& hw;
    const MgConfig&      c;
    MgWeights::Builder&  b;

    Status nvfp4(Wid id, int32_t layer, const std::string& stem, MgShard s, uint64_t n, uint64_t k, MgNvfp4View* dst) {
        const MgHostNvfp4* t = host_nvfp4(hw, id, layer);
        if (t == nullptr || !t->consistent() || t->n != n || t->k != k) {
            return werr("synthetic host tensor " + stem + " missing or not [" + std::to_string(n) + ", " +
                        std::to_string(k) + "]");
        }
        MGW_TRY(mg_check_shardable(s, n, k, c.tp_size));
        const MgShardRange local = mg_shard_range(s, n, k, c.tp_size, c.tp_rank);
        MgHostNvfp4 h;
        MGW_TRY(mg_slice_nvfp4_host(*t, local, &h));
        const float ov = cfg_input_scale(c, id, layer);
        if (ov != 0.0f) h.input_scale = ov;
        return b.put_nvfp4(h, local.rows, local.cols, dst);
    }

    Status norm(Wid id, int32_t layer, const std::string& stem, uint64_t n, BufferView* dst) {
        const std::vector<uint16_t>* t = host_norm(hw, id, layer);
        if (t == nullptr) return werr("synthetic host norm " + stem + " missing");
        return b.put_norm(*t, n, dst);
    }
};

Status check_finalized(const MgConfig& c) {
    if (c.swa_index.size() != c.num_layers || c.full_index.size() != c.num_layers) {
        return Status::Err(ErrorCode::InvalidArgument, "muse_glimmer weights: config is not finalized");
    }
    return Status::Ok();
}

} // namespace

// =====================================================================================================================
// MgWeights
// =====================================================================================================================
MgWeights::~MgWeights() = default;

Status MgWeights::load(CudaDevice& dev, CudaStream& stream, const std::string& bundle_path, const MgConfig& cfg,
                       const MgWeightOptions& opts, std::unique_ptr<MgWeights>* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "muse_glimmer weights: null out");
    out->reset();
    MGW_TRY(check_finalized(cfg));
    std::unique_ptr<MgBundleReader> reader;
    MGW_TRY(MgBundleReader::open(bundle_path, opts.allow_direct_io, &reader));
    if (reader->info().family != ModelFamily::MuseGlimmer) return werr("bundle family is not muse_glimmer");

    std::unique_ptr<MgWeights> w(new MgWeights());
    w->model_fp_ = reader->info().model_fp;
    const uint64_t total = mg_weights_device_bytes(cfg);
    Builder b{stream, *w, 0u};
    MGW_TRY(b.alloc(dev, total));
    BundleVis vis{*reader, cfg, b};
    MGW_TRY(visit_weights(cfg, w.get(), vis));
    if (b.off != total) return werr("internal: weight slab size mismatch");
    const MgReadStats& rs = reader->stats();
    w->stats_.used_direct_io     = rs.used_direct_io;
    w->stats_.direct_io_rejected = rs.direct_io_rejected;
    w->stats_.bytes_read         = rs.bytes_read;
    w->stats_.read_calls         = rs.read_calls;
    w->stats_.peak_host_bytes    = std::max(w->stats_.peak_host_bytes, rs.peak_host_bytes);
    *out = std::move(w);
    return Status::Ok();
}

Status MgWeights::from_host(CudaDevice& dev, CudaStream& stream, const MgConfig& cfg, const MgHostWeights& full,
                            std::unique_ptr<MgWeights>* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "muse_glimmer weights: null out");
    out->reset();
    MGW_TRY(check_finalized(cfg));
    if (full.layers.size() != cfg.num_layers) return werr("synthetic host weights: layer count != config");
    std::unique_ptr<MgWeights> w(new MgWeights());
    const uint64_t total = mg_weights_device_bytes(cfg);
    Builder b{stream, *w, 0u};
    MGW_TRY(b.alloc(dev, total));
    HostVis vis{full, cfg, b};
    MGW_TRY(visit_weights(cfg, w.get(), vis));
    if (b.off != total) return werr("internal: weight slab size mismatch");
    *out = std::move(w);
    return Status::Ok();
}

} // namespace stator::muse_glimmer
