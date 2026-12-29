// src/models/nemochonk/nc_weights.cpp — O_DIRECT `.stator` v2 bundle reader & per-rank device weight slab for
// NemoChonk (TP = 1 | 2; handles both pre-sharded and unsharded bundles with zero page-cache double-buffering).

#include "nc_weights.hpp"

#include "kernels/nc_linear.hpp"

#include "format/bundle_mmap.hpp"

#include <algorithm>
#include <bit>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

namespace stator::nemochonk {

namespace {

#define NCW_TRY(expr)              \
    do {                           \
        Status _st = (expr);       \
        if (!_st.ok()) return _st; \
    } while (0)

constexpr uint64_t kDirectAlign        = 4096;
[[maybe_unused]] constexpr uint64_t kBounceBytes = 8ull << 20;
constexpr uint64_t kMaxBufferedRead    = 64ull << 20;
constexpr uint64_t kMaxQuantStageBytes = 64ull << 20;  // 64 MiB peak device staging for strip quantization
constexpr uint64_t kMaxJsonBytes       = 64ull << 20;
constexpr uint64_t kViewAlign          = 256;
constexpr uint64_t kSlabAlign          = 4096;

constexpr uint64_t align_up(uint64_t v, uint64_t a) noexcept { return (v + a - 1u) / a * a; }

Status werr(const std::string& msg) { return Status::Err(ErrorCode::FormatError, "nemochonk weights: " + msg); }
Status ioerr(const std::string& path, const std::string& msg) {
    return Status::Err(ErrorCode::IoError,
                       "nemochonk weights: " + msg + " (" + path + ", errno " + std::to_string(errno) + ")");
}

DType dtype_of(const StatorTensorDesc& d) noexcept { return static_cast<DType>(d.dtype); }

float bf16_to_f32(uint16_t bits) noexcept { return std::bit_cast<float>(uint32_t(bits) << 16); }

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

void gather_byte_cols(const uint8_t* src, uint64_t rows, uint64_t src_row_bytes, uint64_t byte0, uint64_t nbytes,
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

enum class ShardOp : uint8_t { Replicate = 0, RowSplit = 1, ColSplit = 2 };
enum class QuantTarget : uint8_t { None = 0, Fp8 = 1, Int4G32 = 2 };

// Exact tonyd2wild E32 / FP8 layer-by-layer quantization map.
QuantTarget lin_quant_target(NcTrunkQuantMode mode, NcLin lin) noexcept {
    if (mode == NcTrunkQuantMode::Bf16) return QuantTarget::None;
    if (mode == NcTrunkQuantMode::Fp8) return QuantTarget::Fp8;
    switch (lin) {
        case kNcLinGdpWq:
        case kNcLinGdpWk:
        case kNcLinGdpWv:
        case kNcLinGdpWoGate:
        case kNcLinGdpWo:
        case kNcLinFfnW1:
        case kNcLinFfnW2:
        case kNcLinSharedW1:
        case kNcLinSharedW2:
            return QuantTarget::Int4G32;
        case kNcLinDsaWq:
        case kNcLinDsaWk:
        case kNcLinDsaWv:
        case kNcLinDsaWo:
        case kNcLinIdxWqB:
        case kNcLinIdxWk:
        case kNcLinMoeDown:
        case kNcLinMoeUp:
            return QuantTarget::Fp8;
        case kNcLinCount:
            break;
    }
    return QuantTarget::None;
}

QuantTarget int4_in_e32_target(NcTrunkQuantMode mode) noexcept {
    if (mode == NcTrunkQuantMode::E32) return QuantTarget::Int4G32;
    if (mode == NcTrunkQuantMode::Fp8) return QuantTarget::Fp8;
    return QuantTarget::None;
}

struct LoadItem {
    std::string             name;
    const StatorTensorDesc* desc             = nullptr;
    BufferView*             dst_view         = nullptr;
    BufferView*             aux_view         = nullptr;  // for MXFP4 experts (scales)
    NcQuantView*            fp8_dst          = nullptr;  // for load-time FP8 per-row quantization
    NcInt4View*             int4_dst         = nullptr;  // for load-time INT4-g32 quantization
    NcInt2View*             int2_dst         = nullptr;  // for optional 2-bit MTP draft lm_head shadow
    ShardOp                 shard            = ShardOp::Replicate;
    QuantTarget             quant            = QuantTarget::None;
    bool                    also_int2        = false;
    bool                    to_f32           = false;
    bool                    is_mxfp4         = false;
    bool                    is_lm_head       = false;
    uint32_t                col_half         = UINT32_MAX;  // 0 or 1 for TP=1 mtp_linear column split
    uint32_t                rows_local       = 0;
    uint32_t                cols_local       = 0;
    uint64_t                data_bytes_local = 0;
    uint64_t                aux_bytes_local  = 0;
    uint64_t                q2_bytes_local   = 0;
    uint64_t                q2s_bytes_local  = 0;
    uint64_t                slab_off         = 0;
    uint64_t                aux_slab_off     = 0;
    uint64_t                q2_slab_off      = 0;
    uint64_t                q2s_slab_off     = 0;
};

} // namespace

// =====================================================================================================================
// NcBundleReader
// =====================================================================================================================
NcBundleReader::~NcBundleReader() {
    if (fd_direct_ >= 0) ::close(fd_direct_);
    if (fd_buf_ >= 0) ::close(fd_buf_);
    if (bounce_ != nullptr) std::free(bounce_);
}

void NcBundleReader::drop_cache(uint64_t off, uint64_t len) noexcept {
#if defined(POSIX_FADV_DONTNEED)
    if (fd_buf_ >= 0 && len > 0u) {
        const uint64_t aoff = off & ~(kDirectAlign - 1u);
        const uint64_t alen = align_up((off - aoff) + len, kDirectAlign);
        (void)::posix_fadvise(fd_buf_, static_cast<off_t>(aoff), static_cast<off_t>(alen), POSIX_FADV_DONTNEED);
    }
#else
    (void)off;
    (void)len;
#endif
}

Status NcBundleReader::open(const std::string& path, bool allow_direct_io, std::unique_ptr<NcBundleReader>* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "NcBundleReader::open: null out");
    out->reset();
    std::unique_ptr<NcBundleReader> r(new NcBundleReader());
    r->path_ = path;

    r->fd_buf_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (r->fd_buf_ < 0) return ioerr(path, "open failed");
#if defined(F_NOCACHE)
    if (allow_direct_io) {
        if (::fcntl(r->fd_buf_, F_NOCACHE, 1) == 0) r->stats_.used_direct_io = true;
    }
#endif
#if defined(O_DIRECT)
    if (allow_direct_io) {
        r->fd_direct_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
        if (r->fd_direct_ >= 0) {
            void* p = nullptr;
            if (::posix_memalign(&p, kDirectAlign, kBounceBytes) == 0 && p != nullptr) {
                r->bounce_ = static_cast<uint8_t*>(p);
                r->bounce_bytes_ = kBounceBytes;
                r->stats_.used_direct_io = true;
            } else {
                ::close(r->fd_direct_);
                r->fd_direct_ = -1;
            }
        } else {
            r->stats_.direct_io_rejected = true;
        }
    }
#endif

    struct stat sb{};
    if (::fstat(r->fd_buf_, &sb) != 0) return ioerr(path, "fstat failed");
    const uint64_t file_size = static_cast<uint64_t>(sb.st_size);
    if (file_size < sizeof(StatorHeader)) return werr("file smaller than 4096 B header: " + path);
    if (!read_full_pread(r->fd_buf_, &r->header_, sizeof(StatorHeader), 0u)) {
        return ioerr(path, "short read of header");
    }
    NCW_TRY(armature::format::validate_bundle_layout(r->header_));
    if (r->header_.total_file_bytes > file_size) return werr("header total_file_bytes exceeds file size");
    armature::format::BundleInfo ainfo{};
    NCW_TRY(armature::format::decode_bundle_header(r->header_, &ainfo));
    NCW_TRY(decode_bundle_header(r->header_, &r->info_));
    r->info_.path = path;

    if (r->header_.num_tensors > 0u) {
        r->descs_.resize(r->header_.num_tensors);
        if (!read_full_pread(r->fd_buf_, r->descs_.data(), r->header_.table_bytes, r->header_.table_offset)) {
            return ioerr(path, "short read of tensor descriptor table");
        }
        r->index_.reserve(r->descs_.size());
        for (size_t i = 0; i < r->descs_.size(); ++i) {
            NCW_TRY(armature::format::validate_tensor_desc(r->descs_[i], ainfo));
            const char* n = r->descs_[i].name;
            size_t nl = 0;
            while (nl < kNameMax && n[nl] != '\0') ++nl;
            r->index_.emplace(std::string(n, nl), i);
        }
    }

    if (r->header_.json_meta_bytes > 0u) {
        if (r->header_.json_meta_bytes > kMaxJsonBytes) return werr("json_meta exceeds 64 MiB");
        r->info_.json_meta.resize(static_cast<size_t>(r->header_.json_meta_bytes));
        if (!read_full_pread(r->fd_buf_, r->info_.json_meta.data(), r->header_.json_meta_bytes,
                             r->header_.json_meta_offset)) {
            return ioerr(path, "short read of json_meta");
        }
    }

    *out = std::move(r);
    return Status::Ok();
}

const StatorTensorDesc* NcBundleReader::find(std::string_view name) const noexcept {
    auto it = index_.find(std::string(name));
    return it == index_.end() ? nullptr : &descs_[it->second];
}

uint64_t NcBundleReader::data_file_offset(const StatorTensorDesc& d) const noexcept {
    const bool unwired = (d.tensor_flags & kTensorUnwired) != 0u;
    return (unwired ? info_.unwired_data_offset : info_.wired_data_offset) + d.data_offset;
}

uint64_t NcBundleReader::aux_file_offset(const StatorTensorDesc& d) const noexcept {
    const bool unwired = (d.tensor_flags & kTensorUnwired) != 0u;
    return (unwired ? info_.unwired_data_offset : info_.wired_data_offset) + d.aux_offset;
}

Status NcBundleReader::read(uint64_t file_off, uint64_t len, void* dst) {
    if (len == 0u) return Status::Ok();
    if (dst == nullptr) return Status::Err(ErrorCode::InvalidArgument, "NcBundleReader::read: null dst");
    auto* out = static_cast<uint8_t*>(dst);
    uint64_t done = 0;

    if (fd_direct_ >= 0 && bounce_ != nullptr) {
        while (done < len) {
            const uint64_t cur_off  = file_off + done;
            const uint64_t aoff     = cur_off & ~(kDirectAlign - 1u);
            const uint64_t lead     = cur_off - aoff;
            const uint64_t max_copy = bounce_bytes_ - lead;
            const uint64_t take     = std::min<uint64_t>(len - done, max_copy);
            const uint64_t to_read  = align_up(lead + take, kDirectAlign);
            const ssize_t  got      = ::pread(fd_direct_, bounce_, static_cast<size_t>(to_read),
                                              static_cast<off_t>(aoff));
            if (got < 0 && errno == EINTR) continue;
            if (got < 0 || static_cast<uint64_t>(got) < lead + take) {
                // Fallback to buffered read (e.g. near EOF if file size isn't 4 KiB aligned).
                break;
            }
            std::memcpy(out + done, bounce_ + lead, static_cast<size_t>(take));
            done += take;
            stats_.bytes_read += take;
            stats_.read_calls += 1;
        }
    }

    while (done < len) {
        const uint64_t chunk = std::min<uint64_t>(len - done, kMaxBufferedRead);
        if (!read_full_pread(fd_buf_, out + done, chunk, file_off + done)) {
            return ioerr(path_, "buffered pread failed");
        }
        drop_cache(file_off + done, chunk);
        done += chunk;
        stats_.bytes_read += chunk;
        stats_.read_calls += 1;
    }
    return Status::Ok();
}

// =====================================================================================================================
// NcWeights::load
// =====================================================================================================================
NcWeights::~NcWeights() = default;

Status NcWeights::load(CudaDevice& dev, CudaStream& stream, const std::string& bundle_path, const NcConfig& cfg,
                       const NcWeightOptions& opts, std::unique_ptr<NcWeights>* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "NcWeights::load: null out");
    out->reset();
    NCW_TRY(validate_nc_config(cfg));

    std::unique_ptr<NcBundleReader> reader;
    NCW_TRY(NcBundleReader::open(bundle_path, opts.allow_direct_io, &reader));
    if (reader->info().family != ModelFamily::NemoChonk || reader->info().format_version != kFormatVersionV2) {
        return werr("expected STATOR01 v2 NemoChonk bundle");
    }

    const bool pre_sharded = (cfg.bundle_tp_size > 1u);
    const uint32_t slice_tp   = pre_sharded ? 1u : cfg.tp_size;
    const uint32_t slice_rank = pre_sharded ? 0u : cfg.tp_rank;

    std::unique_ptr<NcWeights> w(new NcWeights());
    w->model_fp_    = reader->info().model_fp;
    w->vocab_begin_ = cfg.vocab_begin();
    w->vocab_end_   = cfg.vocab_end();
    w->trunk_quant_ = opts.trunk_quant;
    w->blocks.resize(cfg.blocks.size());

    std::vector<LoadItem> items;
    items.reserve(cfg.blocks.size() * 24u + 32u);

    auto require_tensor = [&](const std::string& name, BufferView* dst, ShardOp sh, bool to_f32 = false,
                              uint32_t col_half = UINT32_MAX) -> Status {
        const StatorTensorDesc* d = reader->find(name);
        if (d == nullptr) return werr("missing required tensor: " + name);
        LoadItem it{};
        it.name     = name;
        it.desc     = d;
        it.dst_view = dst;
        it.shard    = sh;
        it.to_f32   = to_f32;
        it.col_half = col_half;
        const DType dt = dtype_of(*d);
        if (to_f32 && dt != DType::F32 && dt != DType::BF16) {
            return werr("tensor " + name + " expected F32 or BF16");
        }
        const uint64_t src_bytes = d->byte_length;
        const uint64_t elem_scale = (to_f32 && dt == DType::BF16) ? 2u : 1u;
        if (col_half != UINT32_MAX) {
            if ((src_bytes % 2u) != 0u) return werr("col_half tensor byte_length odd: " + name);
            it.data_bytes_local = (src_bytes / 2u) * elem_scale;
        } else if (sh == ShardOp::Replicate || slice_tp == 1u) {
            it.data_bytes_local = src_bytes * elem_scale;
        } else {
            if ((src_bytes % slice_tp) != 0u) return werr("sharded tensor not divisible by tp: " + name);
            it.data_bytes_local = (src_bytes / slice_tp) * elem_scale;
        }
        items.push_back(std::move(it));
        return Status::Ok();
    };

    auto require_quant_tensor = [&](const std::string& name, BufferView* bf16_dst, NcQuantView* fp8_dst,
                                    NcInt4View* int4_dst, QuantTarget want_q, ShardOp sh,
                                    uint32_t col_half = UINT32_MAX, bool is_lm_head = false) -> Status {
        const StatorTensorDesc* d = reader->find(name);
        if (d == nullptr) return werr("missing required tensor: " + name);
        const DType dt = dtype_of(*d);

        LoadItem it{};
        it.name       = name;
        it.desc       = d;
        it.dst_view   = bf16_dst;
        it.fp8_dst    = fp8_dst;
        it.int4_dst   = int4_dst;
        it.shard      = sh;
        it.col_half   = col_half;
        it.is_lm_head = is_lm_head;

        uint64_t r_loc = 0;
        uint64_t c_loc = 0;
        if (d->ndim == 2u) {
            r_loc = d->shape[0];
            c_loc = d->shape[1];
            if (col_half != UINT32_MAX) {
                if ((c_loc % 2u) != 0u) return werr("col_half tensor cols odd: " + name);
                c_loc /= 2u;
            } else if (sh == ShardOp::RowSplit && slice_tp > 1u) {
                if ((r_loc % slice_tp) != 0u) return werr("RowSplit tensor rows not divisible by tp: " + name);
                r_loc /= slice_tp;
            } else if (sh == ShardOp::ColSplit && slice_tp > 1u) {
                if ((c_loc % slice_tp) != 0u) return werr("ColSplit tensor cols not divisible by tp: " + name);
                c_loc /= slice_tp;
            }
        }

        // Guard dims cleanly: fall back to BF16 if a synthetic test tensor does not satisfy group alignment.
        QuantTarget eff_q = QuantTarget::None;
        if (d->ndim == 2u && dt == DType::BF16 && r_loc > 0u && c_loc > 0u &&
            r_loc <= UINT32_MAX && c_loc <= UINT32_MAX) {
            if (want_q == QuantTarget::Int4G32 && int4_dst != nullptr && (c_loc % kNcInt4GroupSize) == 0u) {
                eff_q = QuantTarget::Int4G32;
            } else if (want_q == QuantTarget::Fp8 && fp8_dst != nullptr && (c_loc % 16u) == 0u) {
                eff_q = QuantTarget::Fp8;
            }
        }

        it.quant      = eff_q;
        it.rows_local = static_cast<uint32_t>(r_loc);
        it.cols_local = static_cast<uint32_t>(c_loc);
        if (eff_q == QuantTarget::Int4G32) {
            it.data_bytes_local = r_loc * (c_loc / 2u);
            it.aux_bytes_local  = r_loc * (c_loc / kNcInt4GroupSize) * 4u;
            if (is_lm_head && opts.want_mtp_head_screen && (c_loc % 64u) == 0u) {
                it.also_int2       = true;
                it.int2_dst        = &w->output_q2;
                it.q2_bytes_local  = r_loc * (c_loc / 4u);
                it.q2s_bytes_local = r_loc * 4u;
            }
            if (!is_lm_head) {
                w->max_dequant_bf16_bytes_ = std::max(w->max_dequant_bf16_bytes_, r_loc * c_loc * 2u);
            }
        } else if (eff_q == QuantTarget::Fp8) {
            it.data_bytes_local = r_loc * c_loc;
            it.aux_bytes_local  = r_loc * 4u;
            if (!is_lm_head) {
                w->max_dequant_bf16_bytes_ = std::max(w->max_dequant_bf16_bytes_, r_loc * c_loc * 2u);
            }
        } else {
            const uint64_t src_bytes = d->byte_length;
            if (col_half != UINT32_MAX) {
                if ((src_bytes % 2u) != 0u) return werr("col_half tensor byte_length odd: " + name);
                it.data_bytes_local = src_bytes / 2u;
            } else if (sh == ShardOp::Replicate || slice_tp == 1u) {
                it.data_bytes_local = src_bytes;
            } else {
                if ((src_bytes % slice_tp) != 0u) return werr("sharded tensor not divisible by tp: " + name);
                it.data_bytes_local = src_bytes / slice_tp;
            }
        }
        items.push_back(std::move(it));
        return Status::Ok();
    };

    auto require_linear = [&](const std::string& name, BufferView* bf16_dst, NcBlockWeights& B, NcLin lin,
                              ShardOp sh) -> Status {
        return require_quant_tensor(name, bf16_dst, &B.q[lin], &B.q4[lin], lin_quant_target(opts.trunk_quant, lin), sh);
    };

    auto require_mxfp4 = [&](const std::string& name, BufferView* blocks_dst, BufferView* scales_dst,
                             ShardOp sh) -> Status {
        const StatorTensorDesc* d = reader->find(name);
        if (d == nullptr) return werr("missing required MXFP4 tensor: " + name);
        if (d->aux_bytes == 0u) return werr("MXFP4 tensor missing UE8M0 aux scales: " + name);
        if (d->ndim != 3u) return werr("MXFP4 expert tensor expected ndim=3: " + name);
        LoadItem it{};
        it.name             = name;
        it.desc             = d;
        it.dst_view         = blocks_dst;
        it.aux_view         = scales_dst;
        it.shard            = sh;
        it.is_mxfp4         = true;
        it.data_bytes_local = (slice_tp == 1u || sh == ShardOp::Replicate) ? d->byte_length : (d->byte_length / slice_tp);
        it.aux_bytes_local  = (slice_tp == 1u || sh == ShardOp::Replicate) ? d->aux_bytes : (d->aux_bytes / slice_tp);
        items.push_back(std::move(it));
        return Status::Ok();
    };

    // Global tensors
    NCW_TRY(require_tensor("tok_embeddings.weight", &w->embed, ShardOp::RowSplit));
    NCW_TRY(require_quant_tensor("output.weight", &w->output, &w->output_q, &w->output_q4,
                                 int4_in_e32_target(opts.trunk_quant), ShardOp::RowSplit, UINT32_MAX,
                                 /*is_lm_head=*/true));
    NCW_TRY(require_tensor("norm.weight", &w->final_norm, ShardOp::Replicate));
    NCW_TRY(require_tensor("wide_residual_readout.read_logit", &w->readout_logits, ShardOp::Replicate, true));

    auto bind_wr = [&](const std::string& base, NcWideResidualViews* wr) -> Status {
        NCW_TRY(require_tensor(base + "reader.read_logit", &wr->read_logits, ShardOp::Replicate, true));
        NCW_TRY(require_tensor(base + "writer.write_logit", &wr->write_logits, ShardOp::Replicate, true));
        NCW_TRY(require_tensor(base + "writer.discount.retention_logit", &wr->retention_logits, ShardOp::Replicate, true));
        return Status::Ok();
    };

    auto bind_dsa = [&](const std::string& p, NcBlockWeights& B, bool has_wide_res) -> Status {
        NCW_TRY(require_tensor(p + "attention_norm.weight", &B.attention_norm, ShardOp::Replicate));
        if (has_wide_res) NCW_TRY(bind_wr(p + "attention_connection.", &B.attn_wr));
        NCW_TRY(require_linear(p + "attention.wq.weight", &B.dsa_wq, B, kNcLinDsaWq, ShardOp::RowSplit));
        NCW_TRY(require_linear(p + "attention.wk.weight", &B.dsa_wk, B, kNcLinDsaWk, ShardOp::Replicate));
        NCW_TRY(require_linear(p + "attention.wv.weight", &B.dsa_wv, B, kNcLinDsaWv, ShardOp::Replicate));
        NCW_TRY(require_linear(p + "attention.wo.weight", &B.dsa_wo, B, kNcLinDsaWo, ShardOp::ColSplit));
        NCW_TRY(require_linear(p + "attention.indexer.wq_b.weight", &B.idx_wq_b, B, kNcLinIdxWqB, ShardOp::Replicate));
        NCW_TRY(require_linear(p + "attention.indexer.wk.weight", &B.idx_wk, B, kNcLinIdxWk, ShardOp::Replicate));
        NCW_TRY(require_tensor(p + "attention.indexer.weights_proj.weight", &B.idx_weights_proj, ShardOp::Replicate));
        NCW_TRY(require_tensor(p + "attention.indexer.q_input_norm.weight", &B.idx_q_norm_w, ShardOp::Replicate));
        NCW_TRY(require_tensor(p + "attention.indexer.q_input_norm.bias", &B.idx_q_norm_b, ShardOp::Replicate));
        NCW_TRY(require_tensor(p + "attention.indexer.k_norm.weight", &B.idx_k_norm_w, ShardOp::Replicate));
        NCW_TRY(require_tensor(p + "attention.indexer.k_norm.bias", &B.idx_k_norm_b, ShardOp::Replicate));
        return Status::Ok();
    };

    auto bind_moe = [&](const std::string& p, NcBlockWeights& B, bool has_wide_res) -> Status {
        NCW_TRY(require_tensor(p + "ffn_norm.weight", &B.ffn_norm, ShardOp::Replicate));
        if (has_wide_res) {
            NCW_TRY(bind_wr(p + "ffn_connection.", &B.ffn_wr));
            NCW_TRY(require_tensor(p + "shortcut_moe_reader.read_logit", &B.moe_reader_logits, ShardOp::Replicate, true));
        }
        NCW_TRY(require_tensor(p + "shortcut_moe_pre_norm.weight", &B.moe_pre_norm, ShardOp::Replicate));
        NCW_TRY(require_tensor(p + "gate.weight", &B.moe_gate, ShardOp::Replicate));
        NCW_TRY(require_tensor(p + "router_biases", &B.moe_router_bias, ShardOp::Replicate, true));
        NCW_TRY(require_linear(p + "routed_expert_down_proj.weight", &B.moe_down_proj, B, kNcLinMoeDown,
                               ShardOp::Replicate));
        NCW_TRY(require_tensor(p + "routed_expert_norm.weight", &B.moe_expert_norm, ShardOp::Replicate));
        NCW_TRY(require_linear(p + "routed_expert_up_proj.weight", &B.moe_up_proj, B, kNcLinMoeUp, ShardOp::Replicate));
        NCW_TRY(require_mxfp4(p + "experts.w1", &B.moe_w1_blocks, &B.moe_w1_scales, ShardOp::RowSplit));
        NCW_TRY(require_mxfp4(p + "experts.w2", &B.moe_w2_blocks, &B.moe_w2_scales, ShardOp::ColSplit));
        NCW_TRY(require_linear(p + "shared_experts.w1.weight", &B.shared_w1, B, kNcLinSharedW1, ShardOp::RowSplit));
        NCW_TRY(require_linear(p + "shared_experts.w2.weight", &B.shared_w2, B, kNcLinSharedW2, ShardOp::ColSplit));
        return Status::Ok();
    };

    auto bind_dense = [&](const std::string& fp, NcBlockWeights& B) -> Status {
        NCW_TRY(require_tensor(fp + "ffn_norm.weight", &B.ffn_norm, ShardOp::Replicate));
        NCW_TRY(bind_wr(fp + "ffn_connection.", &B.ffn_wr));
        NCW_TRY(require_linear(fp + "ffn.ffn.w1.weight", &B.ffn_w1, B, kNcLinFfnW1, ShardOp::RowSplit));
        NCW_TRY(require_linear(fp + "ffn.ffn.w2.weight", &B.ffn_w2, B, kNcLinFfnW2, ShardOp::ColSplit));
        return Status::Ok();
    };

    // Blocks
    for (size_t bi = 0; bi < cfg.blocks.size(); ++bi) {
        const NcBlockSpec& spec = cfg.blocks[bi];
        NcBlockWeights& B = w->blocks[bi];
        B.spec = spec;
        const std::string mp = "layers." + std::to_string(spec.mixer_sublayer) + ".";

        if (spec.is_gdp()) {
            NCW_TRY(require_tensor(mp + "attention_norm.weight", &B.attention_norm, ShardOp::Replicate));
            NCW_TRY(bind_wr(mp + "attention_connection.", &B.attn_wr));
            NCW_TRY(require_linear(mp + "attention.wq.weight", &B.gdp_wq, B, kNcLinGdpWq, ShardOp::RowSplit));
            NCW_TRY(require_linear(mp + "attention.wk.weight", &B.gdp_wk, B, kNcLinGdpWk, ShardOp::RowSplit));
            NCW_TRY(require_linear(mp + "attention.wv.weight", &B.gdp_wv, B, kNcLinGdpWv, ShardOp::RowSplit));
            NCW_TRY(require_linear(mp + "attention.wo_gate.weight", &B.gdp_wo_gate, B, kNcLinGdpWoGate,
                                   ShardOp::RowSplit));
            NCW_TRY(require_tensor(mp + "attention.w_decay.weight", &B.gdp_w_decay, ShardOp::RowSplit));
            NCW_TRY(require_tensor(mp + "attention.w_beta.weight", &B.gdp_w_beta, ShardOp::RowSplit));
            NCW_TRY(require_tensor(mp + "attention.q_conv1d.weight", &B.gdp_q_conv, ShardOp::RowSplit));
            NCW_TRY(require_tensor(mp + "attention.k_conv1d.weight", &B.gdp_k_conv, ShardOp::RowSplit));
            NCW_TRY(require_tensor(mp + "attention.v_conv1d.weight", &B.gdp_v_conv, ShardOp::RowSplit));
            NCW_TRY(require_tensor(mp + "attention.decay.A_log", &B.gdp_A_log, ShardOp::RowSplit, true));
            NCW_TRY(require_tensor(mp + "attention.decay.dt_bias", &B.gdp_dt_bias, ShardOp::RowSplit, true));
            // o_norm may be [nh*dv] (RowSplit) or [dv] (shared across heads -> Replicate).
            const StatorTensorDesc* on_desc = reader->find(mp + "attention.o_norm.weight");
            if (on_desc == nullptr) return werr("missing " + mp + "attention.o_norm.weight");
            const ShardOp on_sh = (on_desc->shape[0] == cfg.gdp_v_head_dim) ? ShardOp::Replicate : ShardOp::RowSplit;
            NCW_TRY(require_tensor(mp + "attention.o_norm.weight", &B.gdp_o_norm, on_sh));
            NCW_TRY(require_linear(mp + "attention.wo.weight", &B.gdp_wo, B, kNcLinGdpWo, ShardOp::ColSplit));
        } else {
            NCW_TRY(bind_dsa(mp, B, /*has_wide_res=*/true));
        }

        if (spec.is_dense()) {
            const std::string fp = "layers." + std::to_string(spec.ffn_sublayer) + ".";
            NCW_TRY(bind_dense(fp, B));
        } else if (spec.is_moe()) {
            NCW_TRY(bind_moe(mp, B, /*has_wide_res=*/true));
        }
    }

    // Optional built-in MTP module (`mtp_layers.0.*`, `mtp_linear.weight`, `mtp_norm*.weight`)
    if (opts.load_mtp && reader->find("mtp_linear.weight") != nullptr) {
        w->mtp.valid = true;
        w->mtp.blk.spec.mixer = NcMixerKind::Dsa;
        w->mtp.blk.spec.ffn   = NcFfnKind::Moe;
        NCW_TRY(require_tensor("mtp_norm_e.weight", &w->mtp.norm_e, ShardOp::Replicate));
        NCW_TRY(require_tensor("mtp_norm_h.weight", &w->mtp.norm_h, ShardOp::Replicate));
        NCW_TRY(require_tensor("mtp_norm.weight", &w->mtp.norm, ShardOp::Replicate));
        const QuantTarget mtp_lin_q = int4_in_e32_target(opts.trunk_quant);
        if (cfg.tp_size == 1u) {
            // Split [dim, 2*dim] into two [dim, dim] column halves so MTP body uses uniform [dim, dim] GEMMs.
            NCW_TRY(require_quant_tensor("mtp_linear.weight", &w->mtp.lin[0], &w->mtp.lin_q[0], &w->mtp.lin_q4[0],
                                         mtp_lin_q, ShardOp::ColSplit, 0u));
            NCW_TRY(require_quant_tensor("mtp_linear.weight", &w->mtp.lin[1], &w->mtp.lin_q[1], &w->mtp.lin_q4[1],
                                         mtp_lin_q, ShardOp::ColSplit, 1u));
        } else {
            NCW_TRY(require_quant_tensor("mtp_linear.weight", &w->mtp.lin[0], &w->mtp.lin_q[0], &w->mtp.lin_q4[0],
                                         mtp_lin_q, ShardOp::ColSplit));
        }
        NCW_TRY(bind_dsa("mtp_layers.0.", w->mtp.blk, /*has_wide_res=*/false));
        NCW_TRY(bind_moe("mtp_layers.0.", w->mtp.blk, /*has_wide_res=*/false));
    }

    // Plan consolidated device slab offsets (quantized tensors allocate ONLY q + scale/meta, zero BF16 bytes!)
    uint64_t slab_bytes        = 0;
    uint64_t quant_stage_bytes = 0;
    for (LoadItem& it : items) {
        it.slab_off = slab_bytes;
        slab_bytes  = align_up(slab_bytes + it.data_bytes_local, kViewAlign);
        if (it.aux_bytes_local > 0u) {
            it.aux_slab_off = slab_bytes;
            slab_bytes      = align_up(slab_bytes + it.aux_bytes_local, kViewAlign);
        }
        if (it.also_int2 && it.q2_bytes_local > 0u) {
            it.q2_slab_off  = slab_bytes;
            slab_bytes      = align_up(slab_bytes + it.q2_bytes_local, kViewAlign);
            it.q2s_slab_off = slab_bytes;
            slab_bytes      = align_up(slab_bytes + it.q2s_bytes_local, kViewAlign);
        }
        if (it.quant != QuantTarget::None) {
            const uint64_t rowb  = uint64_t(it.cols_local) * 2u;
            const uint64_t fullb = uint64_t(it.rows_local) * rowb;
            const uint64_t need  = std::max(rowb, std::min(fullb, kMaxQuantStageBytes));
            quant_stage_bytes    = std::max(quant_stage_bytes, need);
        }
    }
    slab_bytes = align_up(slab_bytes, kSlabAlign);
    NCW_TRY(dev.alloc_device(slab_bytes, kSlabAlign, &w->slab_));

    // Single temporary device staging buffer for load-time strip quantization (<= 64 MiB; freed on scope exit)
    CudaBuffer quant_stage;
    if (quant_stage_bytes > 0u) {
        NCW_TRY(dev.alloc_device(align_up(quant_stage_bytes, kSlabAlign), kSlabAlign, &quant_stage));
    }

    // Stream each tensor from disk -> host temporary -> H2D (+ optional strip quantize) -> sync -> free temporary
    std::vector<uint8_t> tmp_src;
    std::vector<uint8_t> tmp_dst;
    uint64_t peak_host = 0;

    auto note_peak = [&](uint64_t bytes) {
        if (bytes > peak_host) peak_host = bytes;
    };

    for (LoadItem& it : items) {
        const StatorTensorDesc& d = *it.desc;

        if (it.quant != QuantTarget::None) {
            // Quantized linear: leave BF16 view invalid (zero dead BF16 bytes!), bind quantized views in w->slab_.
            *it.dst_view = BufferView{};
            if (it.quant == QuantTarget::Fp8) {
                it.fp8_dst->q     = w->slab_.view(it.slab_off, it.data_bytes_local);
                it.fp8_dst->scale = w->slab_.view(it.aux_slab_off, it.aux_bytes_local);
            } else {
                it.int4_dst->q    = w->slab_.view(it.slab_off, it.data_bytes_local);
                it.int4_dst->meta = w->slab_.view(it.aux_slab_off, it.aux_bytes_local);
                if (it.also_int2 && it.int2_dst != nullptr) {
                    it.int2_dst->q     = w->slab_.view(it.q2_slab_off, it.q2_bytes_local);
                    it.int2_dst->scale = w->slab_.view(it.q2s_slab_off, it.q2s_bytes_local);
                }
            }

            const uint64_t foff      = reader->data_file_offset(d);
            const uint64_t loc_rowb  = uint64_t(it.cols_local) * 2u;
            const bool     col_slice = (it.col_half != UINT32_MAX) || (it.shard == ShardOp::ColSplit && slice_tp > 1u);

            auto quantize_strip = [&](uint32_t row0, uint32_t take_rows) -> Status {
                const uint64_t   strip_bytes = uint64_t(take_rows) * loc_rowb;
                const BufferView stage_view  = quant_stage.view(0u, strip_bytes);
                NCW_TRY(stream.copy_h2d_async(stage_view, tmp_dst.data(), strip_bytes));
                if (it.quant == QuantTarget::Fp8) {
                    const BufferView q_sl = w->slab_.view(it.slab_off + uint64_t(row0) * it.cols_local,
                                                          uint64_t(take_rows) * it.cols_local);
                    const BufferView s_sl = w->slab_.view(it.aux_slab_off + uint64_t(row0) * 4u,
                                                          uint64_t(take_rows) * 4u);
                    NCW_TRY(launch_nc_fp8_quantize_rows(stream, stage_view, q_sl, s_sl, take_rows, it.cols_local));
                } else {
                    const uint64_t   q_rowb = uint64_t(it.cols_local) / 2u;
                    const uint64_t   m_rowb = (uint64_t(it.cols_local) / kNcInt4GroupSize) * 4u;
                    const BufferView q_sl   = w->slab_.view(it.slab_off + uint64_t(row0) * q_rowb,
                                                            uint64_t(take_rows) * q_rowb);
                    const BufferView m_sl   = w->slab_.view(it.aux_slab_off + uint64_t(row0) * m_rowb,
                                                            uint64_t(take_rows) * m_rowb);
                    NCW_TRY(launch_nc_int4_quantize_g32(stream, stage_view, q_sl, m_sl, take_rows, it.cols_local));
                    if (it.also_int2) {
                        const uint64_t   q2_rowb = uint64_t(it.cols_local) / 4u;
                        const BufferView q2_sl   = w->slab_.view(it.q2_slab_off + uint64_t(row0) * q2_rowb,
                                                                 uint64_t(take_rows) * q2_rowb);
                        const BufferView s2_sl   = w->slab_.view(it.q2s_slab_off + uint64_t(row0) * 4u,
                                                                 uint64_t(take_rows) * 4u);
                        NCW_TRY(launch_nc_int2_quantize_rows(stream, stage_view, q2_sl, s2_sl, take_rows,
                                                             it.cols_local));
                    }
                }
                return stream.synchronize();
            };

            if (col_slice) {
                const uint32_t part_i         = (it.col_half != UINT32_MAX) ? it.col_half : slice_rank;
                const uint64_t full_rowb      = d.shape[1] * 2u;
                const uint32_t max_rows_stage = static_cast<uint32_t>(std::max<uint64_t>(1u, quant_stage.size / loc_rowb));
                const uint32_t max_rows_src   = static_cast<uint32_t>(std::max<uint64_t>(1u, kMaxQuantStageBytes / full_rowb));
                const uint32_t strip_rows     = std::max<uint32_t>(1u, std::min(max_rows_stage, max_rows_src));
                const uint32_t first_take     = std::min(strip_rows, it.rows_local);
                tmp_src.resize(static_cast<size_t>(uint64_t(first_take) * full_rowb));
                tmp_dst.resize(static_cast<size_t>(uint64_t(first_take) * loc_rowb));
                note_peak(tmp_src.size() + tmp_dst.size());
                uint32_t row0 = 0;
                while (row0 < it.rows_local) {
                    const uint32_t take = std::min(strip_rows, it.rows_local - row0);
                    NCW_TRY(reader->read(foff + uint64_t(row0) * full_rowb, uint64_t(take) * full_rowb, tmp_src.data()));
                    gather_byte_cols(tmp_src.data(), take, full_rowb, uint64_t(part_i) * loc_rowb, loc_rowb,
                                     tmp_dst.data());
                    NCW_TRY(quantize_strip(row0, take));
                    row0 += take;
                }
            } else {
                const uint64_t raw_len    = (it.shard == ShardOp::RowSplit && slice_tp > 1u)
                                                ? (d.byte_length / slice_tp)
                                                : d.byte_length;
                const uint64_t raw_off    = (it.shard == ShardOp::RowSplit && slice_tp > 1u)
                                                ? (slice_rank * raw_len)
                                                : 0u;
                const uint32_t strip_rows = static_cast<uint32_t>(std::max<uint64_t>(1u, quant_stage.size / loc_rowb));
                const uint32_t first_take = std::min(strip_rows, it.rows_local);
                tmp_dst.resize(static_cast<size_t>(uint64_t(first_take) * loc_rowb));
                note_peak(tmp_dst.size());
                uint32_t row0 = 0;
                while (row0 < it.rows_local) {
                    const uint32_t take = std::min(strip_rows, it.rows_local - row0);
                    NCW_TRY(reader->read(foff + raw_off + uint64_t(row0) * loc_rowb, uint64_t(take) * loc_rowb,
                                         tmp_dst.data()));
                    NCW_TRY(quantize_strip(row0, take));
                    row0 += take;
                }
            }
            continue;
        }

        *it.dst_view = w->slab_.view(it.slab_off, it.data_bytes_local);
        if (it.aux_view != nullptr) {
            *it.aux_view = w->slab_.view(it.aux_slab_off, it.aux_bytes_local);
        }

        if (it.is_mxfp4) {
            // Packed [E, N, K] MXFP4: data [E, N, K/2] U8, aux [E, N, K/32] U8.
            const uint64_t E = d.shape[0], N = d.shape[1], K = d.shape[2];
            const uint64_t data_off = reader->data_file_offset(d);
            const uint64_t aux_off  = reader->aux_file_offset(d);
            if (slice_tp == 1u || it.shard == ShardOp::Replicate) {
                // Stream in <= 64 MiB chunks straight to GPU (zero giant host temp!).
                constexpr uint64_t kChunk = 64ull << 20;
                tmp_dst.resize(static_cast<size_t>(std::min<uint64_t>(kChunk, std::max(it.data_bytes_local, it.aux_bytes_local))));
                note_peak(tmp_dst.size());
                auto stream_region = [&](uint64_t foff, uint64_t total, uint64_t dev_off) -> Status {
                    uint64_t pos = 0;
                    while (pos < total) {
                        const uint64_t take = std::min<uint64_t>(kChunk, total - pos);
                        NCW_TRY(reader->read(foff + pos, take, tmp_dst.data()));
                        NCW_TRY(stream.copy_h2d_async(w->slab_.view(dev_off + pos, take), tmp_dst.data(), take));
                        NCW_TRY(stream.synchronize());
                        pos += take;
                    }
                    return Status::Ok();
                };
                NCW_TRY(stream_region(data_off, it.data_bytes_local, it.slab_off));
                NCW_TRY(stream_region(aux_off, it.aux_bytes_local, it.aux_slab_off));
            } else if (it.shard == ShardOp::RowSplit) {
                // w1: slice rows [rank * N/tp, +N/tp) of each expert e.
                const uint64_t e_data_full = N * (K / 2u);
                const uint64_t e_data_loc  = (N / slice_tp) * (K / 2u);
                const uint64_t e_aux_full  = N * (K / kMxfp4BlockSize);
                const uint64_t e_aux_loc   = (N / slice_tp) * (K / kMxfp4BlockSize);
                tmp_dst.resize(static_cast<size_t>(std::max(e_data_loc, e_aux_loc)));
                note_peak(tmp_dst.size());
                for (uint64_t e = 0; e < E; ++e) {
                    NCW_TRY(reader->read(data_off + e * e_data_full + slice_rank * e_data_loc, e_data_loc, tmp_dst.data()));
                    NCW_TRY(stream.copy_h2d_async(w->slab_.view(it.slab_off + e * e_data_loc, e_data_loc), tmp_dst.data(), e_data_loc));
                    NCW_TRY(stream.synchronize());
                    NCW_TRY(reader->read(aux_off + e * e_aux_full + slice_rank * e_aux_loc, e_aux_loc, tmp_dst.data()));
                    NCW_TRY(stream.copy_h2d_async(w->slab_.view(it.aux_slab_off + e * e_aux_loc, e_aux_loc), tmp_dst.data(), e_aux_loc));
                    NCW_TRY(stream.synchronize());
                }
            } else {
                // w2 ColSplit: slice cols of each expert e.
                const uint64_t row_data_full = K / 2u;
                const uint64_t row_data_loc  = row_data_full / slice_tp;
                const uint64_t row_aux_full  = K / kMxfp4BlockSize;
                const uint64_t row_aux_loc   = row_aux_full / slice_tp;
                const uint64_t e_data_full   = N * row_data_full;
                const uint64_t e_data_loc    = N * row_data_loc;
                const uint64_t e_aux_full    = N * row_aux_full;
                const uint64_t e_aux_loc     = N * row_aux_loc;
                tmp_src.resize(static_cast<size_t>(std::max(e_data_full, e_aux_full)));
                tmp_dst.resize(static_cast<size_t>(std::max(e_data_loc, e_aux_loc)));
                note_peak(tmp_src.size() + tmp_dst.size());
                for (uint64_t e = 0; e < E; ++e) {
                    NCW_TRY(reader->read(data_off + e * e_data_full, e_data_full, tmp_src.data()));
                    gather_byte_cols(tmp_src.data(), N, row_data_full, slice_rank * row_data_loc, row_data_loc, tmp_dst.data());
                    NCW_TRY(stream.copy_h2d_async(w->slab_.view(it.slab_off + e * e_data_loc, e_data_loc), tmp_dst.data(), e_data_loc));
                    NCW_TRY(stream.synchronize());
                    NCW_TRY(reader->read(aux_off + e * e_aux_full, e_aux_full, tmp_src.data()));
                    gather_byte_cols(tmp_src.data(), N, row_aux_full, slice_rank * row_aux_loc, row_aux_loc, tmp_dst.data());
                    NCW_TRY(stream.copy_h2d_async(w->slab_.view(it.aux_slab_off + e * e_aux_loc, e_aux_loc), tmp_dst.data(), e_aux_loc));
                    NCW_TRY(stream.synchronize());
                }
            }
            continue;
        }

        // Standard dense / vector tensor
        const uint64_t foff = reader->data_file_offset(d);
        const DType    dt   = dtype_of(d);
        const uint64_t elem_b = (dt == DType::F32) ? 4u : 2u;

        if (it.col_half != UINT32_MAX || (it.shard == ShardOp::ColSplit && slice_tp > 1u)) {
            const uint32_t parts  = (it.col_half != UINT32_MAX) ? 2u : slice_tp;
            const uint32_t part_i = (it.col_half != UINT32_MAX) ? it.col_half : slice_rank;
            if (d.ndim != 2u) return werr("ColSplit tensor must be 2D: " + it.name);
            const uint64_t rows      = d.shape[0];
            const uint64_t full_rowb = d.shape[1] * elem_b;
            const uint64_t loc_rowb  = full_rowb / parts;
            tmp_src.resize(static_cast<size_t>(d.byte_length));
            tmp_dst.resize(static_cast<size_t>(rows * loc_rowb));
            note_peak(tmp_src.size() + tmp_dst.size());
            NCW_TRY(reader->read(foff, d.byte_length, tmp_src.data()));
            gather_byte_cols(tmp_src.data(), rows, full_rowb, part_i * loc_rowb, loc_rowb, tmp_dst.data());
            NCW_TRY(stream.copy_h2d_async(*it.dst_view, tmp_dst.data(), tmp_dst.size()));
            NCW_TRY(stream.synchronize());
        } else {
            const uint64_t raw_len = (it.shard == ShardOp::RowSplit && slice_tp > 1u) ? (d.byte_length / slice_tp)
                                                                                      : d.byte_length;
            const uint64_t raw_off = (it.shard == ShardOp::RowSplit && slice_tp > 1u) ? (slice_rank * raw_len) : 0u;
            if (it.to_f32 && dt == DType::BF16) {
                tmp_src.resize(static_cast<size_t>(raw_len));
                tmp_dst.resize(static_cast<size_t>(raw_len * 2u));
                note_peak(tmp_src.size() + tmp_dst.size());
                NCW_TRY(reader->read(foff + raw_off, raw_len, tmp_src.data()));
                const auto* src16 = reinterpret_cast<const uint16_t*>(tmp_src.data());
                auto*       dst32 = reinterpret_cast<float*>(tmp_dst.data());
                const size_t n    = static_cast<size_t>(raw_len / 2u);
                for (size_t i = 0; i < n; ++i) dst32[i] = bf16_to_f32(src16[i]);
                NCW_TRY(stream.copy_h2d_async(*it.dst_view, tmp_dst.data(), tmp_dst.size()));
                NCW_TRY(stream.synchronize());
            } else {
                constexpr uint64_t kChunk = 64ull << 20;
                tmp_dst.resize(static_cast<size_t>(std::min<uint64_t>(kChunk, raw_len)));
                note_peak(tmp_dst.size());
                uint64_t pos = 0;
                while (pos < raw_len) {
                    const uint64_t take = std::min<uint64_t>(kChunk, raw_len - pos);
                    NCW_TRY(reader->read(foff + raw_off + pos, take, tmp_dst.data()));
                    NCW_TRY(stream.copy_h2d_async(w->slab_.view(it.slab_off + pos, take), tmp_dst.data(), take));
                    NCW_TRY(stream.synchronize());
                    pos += take;
                }
            }
        }
    }

    w->stats_ = reader->stats();
    w->stats_.peak_host_bytes = peak_host;
    *out = std::move(w);
    return Status::Ok();
}

} // namespace stator::nemochonk
