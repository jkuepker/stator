// src/format/bundle_mmap.cpp — `.stator` / `.dynamo` v1/v2 bundle loader.
//
//   WIRED   slab: O_DIRECT (+ POSIX_FADV_DONTNEED) -> one aligned bounce buffer -> device allocation.
//                 Graceful buffered-pread fallback on EINVAL / non-Linux. Zero page-cache double-buffering.
//   UNWIRED slab: demand-paged mmap(PROT_READ, MAP_PRIVATE) + madvise(MADV_RANDOM).

#include "format/bundle_mmap.hpp"

#include "format/hash.hpp"
#include "format/json_meta.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <stdlib.h>  // posix_memalign
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace stator {

namespace {

using format::range_within;

using armature::format::kMaxJsonMetaBytes;  // sanity cap on the metadata read (64 MiB)
[[maybe_unused]] constexpr uint64_t kHostGuardThreshold = 256ULL << 20;  // host-resident wired slab OOM guard

volatile uint8_t g_prefault_sink = 0;

Status fmt_err(const std::string& path, const std::string& msg) {
    return Status::Err(ErrorCode::FormatError, msg + " (" + path + ")");
}

Status io_err(const std::string& path, const std::string& msg) {
    const int e = errno;
    return Status::Err(ErrorCode::IoError, msg + " (" + path + ": " + std::strerror(e) + ")");
}

class Fd {
public:
    explicit Fd(int fd) noexcept : fd_(fd) {}
    ~Fd() {
        if (fd_ >= 0) ::close(fd_);
    }
    Fd(const Fd&) = delete;
    Fd& operator=(const Fd&) = delete;
    int get() const noexcept { return fd_; }

private:
    int fd_;
};

struct FreeDeleter {
    void operator()(void* p) const noexcept { std::free(p); }
};
using HostBlock = std::unique_ptr<void, FreeDeleter>;

void* alloc_aligned(uint64_t align, uint64_t bytes) noexcept {
    if (bytes == 0 || bytes > static_cast<uint64_t>(SIZE_MAX)) return nullptr;
    void* p = nullptr;
    if (::posix_memalign(&p, static_cast<size_t>(align), static_cast<size_t>(bytes)) != 0) return nullptr;
    return p;
}

bool read_exact_pread(int fd, void* dst, size_t len, uint64_t offset) noexcept {
    auto* p = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < len) {
        const ssize_t n = ::pread(fd, p + done, len - done, static_cast<off_t>(offset + done));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        done += static_cast<size_t>(n);
    }
    return true;
}

bool is_all_zero(const uint8_t* b, size_t n) noexcept {
    uint8_t acc = 0;
    for (size_t i = 0; i < n; ++i) acc |= b[i];
    return acc == 0;
}

uint64_t os_page_size() noexcept {
    const long ps = ::sysconf(_SC_PAGESIZE);
    return ps > 0 ? static_cast<uint64_t>(ps) : 4096;
}

// -------------------------------------------------------------------------------------------------
// ChunkReader: O_DIRECT reads with a transparent buffered fallback.
// -------------------------------------------------------------------------------------------------
class ChunkReader {
public:
    ChunkReader(const std::string& path, bool want_direct, BundleLoadStats* stats) : stats_(stats) {
        fd_buf_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
#if defined(__linux__) && defined(O_DIRECT)
        if (want_direct && fd_buf_ >= 0) {
            fd_direct_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
            if (fd_direct_ < 0) stats_->direct_io_rejected = true;  // e.g. EINVAL on tmpfs
        }
#else
        (void)want_direct;
#  if defined(F_NOCACHE)
        if (fd_buf_ >= 0) (void)::fcntl(fd_buf_, F_NOCACHE, 1);  // macOS: bypass the unified buffer cache
#  endif
#endif
    }
    ~ChunkReader() {
        if (fd_direct_ >= 0) ::close(fd_direct_);
        if (fd_buf_ >= 0) ::close(fd_buf_);
    }
    ChunkReader(const ChunkReader&) = delete;
    ChunkReader& operator=(const ChunkReader&) = delete;

    bool ok() const noexcept { return fd_buf_ >= 0; }

    // Read exactly `len` bytes at file offset `off`. O_DIRECT is used only while offset, length and
    // destination are all 4 KiB aligned; any unaligned prefix/tail (or an EINVAL) goes through the buffered fd.
    Status read_exact(void* dst, uint64_t off, uint64_t len, const std::string& path) {
        auto* p = static_cast<uint8_t*>(dst);
        uint64_t done = 0;
        while (done < len) {
            const uint64_t remaining = len - done;
            const uint64_t cur_off = off + done;
            ssize_t n = 0;
            const bool aligned = (cur_off % kDirectIoAlign) == 0 && (remaining % kDirectIoAlign) == 0 &&
                                 (reinterpret_cast<uintptr_t>(p + done) % kDirectIoAlign) == 0;
            if (fd_direct_ >= 0 && aligned) {
                n = ::pread(fd_direct_, p + done, static_cast<size_t>(remaining), static_cast<off_t>(cur_off));
                if (n < 0 && errno == EINTR) continue;
                if (n < 0 && (errno == EINVAL || errno == EOPNOTSUPP)) {
                    ::close(fd_direct_);  // filesystem rejects O_DIRECT reads: permanent buffered fallback
                    fd_direct_ = -1;
                    stats_->direct_io_rejected = true;
                    continue;
                }
                if (n > 0) stats_->used_direct_io = true;
            } else {
                n = ::pread(fd_buf_, p + done, static_cast<size_t>(remaining), static_cast<off_t>(cur_off));
                if (n < 0 && errno == EINTR) continue;
            }
            if (n < 0) return io_err(path, "read failed on the wired slab");
            if (n == 0) return Status::Err(ErrorCode::IoError, "unexpected EOF in the wired slab (" + path + ")");
            ++stats_->read_calls;
            stats_->bytes_read += static_cast<uint64_t>(n);
            done += static_cast<uint64_t>(n);
        }
        return Status::Ok();
    }

    // Drop any page-cache pages the buffered fallback may have populated for [off, off+len).
    void drop_cache(uint64_t off, uint64_t len) noexcept {
#if defined(POSIX_FADV_DONTNEED)
        (void)::posix_fadvise(fd_buf_, static_cast<off_t>(off), static_cast<off_t>(len), POSIX_FADV_DONTNEED);
#else
        (void)off;
        (void)len;
#endif
    }

private:
    int              fd_buf_    = -1;
    int              fd_direct_ = -1;
    BundleLoadStats* stats_;
};

// Stream [file_off, +bytes) into a device allocation (via a pinned/aligned bounce buffer) or, with no device,
// into one 16 KiB-aligned host block.
Status stream_wired(const std::string& path, uint64_t file_off, uint64_t bytes, CudaDevice* device,
                    const BundleLoadOptions& opts, BundleLoadStats* stats, CudaBuffer* dev_out,
                    HostBlock* host_out) {
    uint64_t chunk = opts.bounce_bytes & ~(kDirectIoAlign - 1);
    if (chunk < kDirectIoAlign) chunk = kDirectIoAlign;
    if (chunk > bytes) chunk = bytes;  // `bytes` is a 16 KiB multiple, hence 4 KiB aligned
    stats->bounce_bytes = chunk;

    ChunkReader reader(path, opts.allow_direct_io, stats);
    if (!reader.ok()) return io_err(path, "failed to open bundle for streaming");

    if (device != nullptr) {
        Status st = device->alloc_device(bytes, kPageAlign, dev_out);  // OOM-guarded for large slabs
        if (!st.ok()) return st;

        // Pinned bounce buffer (fast H2D); fall back to plain aligned host memory.
        CudaBuffer pinned;
        HostBlock  plain;
        void*      bounce = nullptr;
        st = device->alloc_pinned_mapped(chunk, &pinned);
        if (st.ok() && pinned.host_ptr != nullptr &&
            (reinterpret_cast<uintptr_t>(pinned.host_ptr) % kDirectIoAlign) == 0) {
            bounce = pinned.host_ptr;
        } else {
            pinned = CudaBuffer{};
            plain.reset(alloc_aligned(kDirectIoAlign, chunk));
            bounce = plain.get();
            if (bounce == nullptr) return Status::Err(ErrorCode::OutOfMemory, "cannot allocate wired bounce buffer");
        }
        std::unique_ptr<CudaStream> stream;
        st = CudaStream::create(*device, &stream);
        if (!st.ok()) return st;

        for (uint64_t off = 0; off < bytes;) {
            const uint64_t n = std::min(chunk, bytes - off);
            st = reader.read_exact(bounce, file_off + off, n, path);
            if (!st.ok()) return st;
            reader.drop_cache(file_off + off, n);
            st = stream->copy_h2d_async(dev_out->view(off, n), bounce, n);
            if (!st.ok()) return st;
            st = stream->synchronize();  // the single bounce buffer is reused next iteration
            if (!st.ok()) return st;
            off += n;
        }
    } else {
#if defined(__linux__)
        if (bytes >= kHostGuardThreshold) {
            const Status g = OomGuard::check_budget(bytes, OomGuard::recommended_os_reserve_bytes(), "wired slab");
            if (!g.ok()) return g;
        }
#endif
        host_out->reset(alloc_aligned(kPageAlign, bytes));
        if (!*host_out) return Status::Err(ErrorCode::OutOfMemory, "cannot allocate host block for the wired slab");
        auto* base = static_cast<uint8_t*>(host_out->get());
        for (uint64_t off = 0; off < bytes;) {
            const uint64_t n = std::min(chunk, bytes - off);
            const Status st = reader.read_exact(base + off, file_off + off, n, path);
            if (!st.ok()) return st;
            reader.drop_cache(file_off + off, n);
            off += n;
        }
    }
    reader.drop_cache(file_off, bytes);
    return Status::Ok();
}

// XXH64 of a tensor view; device-resident views are hashed through chunked D2H copies.
Status hash_view(const BufferView& v, CudaDevice* device, std::unique_ptr<CudaStream>* stream,
                 std::vector<uint8_t>* scratch, uint64_t* out) {
    if (v.host_ptr != nullptr) {
        *out = format::xxh64_hash(v.host_ptr, static_cast<size_t>(v.size));
        return Status::Ok();
    }
    if (device == nullptr) return Status::Err(ErrorCode::InvalidArgument, "hash_view: no host pointer and no device");
    if (!*stream) {
        const Status st = CudaStream::create(*device, stream);
        if (!st.ok()) return st;
    }
    if (scratch->empty()) scratch->resize(static_cast<size_t>(kWiredBounceBytes));
    format::Xxh64Hasher h;
    for (uint64_t off = 0; off < v.size;) {
        const uint64_t n = std::min<uint64_t>(scratch->size(), v.size - off);
        Status st = (*stream)->copy_d2h_async(scratch->data(), v.slice(off, n), n);
        if (!st.ok()) return st;
        if (!(st = (*stream)->synchronize()).ok()) return st;
        h.update(scratch->data(), static_cast<size_t>(n));
        off += n;
    }
    *out = h.digest();
    return Status::Ok();
}

// Header + JSON metadata stage shared by BundleMmap::load and peek_bundle_info.
Status read_header_and_json(int fd, const std::string& path, StatorHeader* hdr, BundleInfo* info) {
    struct stat sb{};
    if (::fstat(fd, &sb) != 0) {
        return io_err(path, "fstat failed on bundle");
    }
    const uint64_t file_size = static_cast<uint64_t>(sb.st_size);
    if (file_size < kHeaderBytes) {
        return fmt_err(path, "file smaller than the 4096 B StatorHeader");
    }
    if (!read_exact_pread(fd, hdr, sizeof(StatorHeader), 0)) {
        return io_err(path, "failed to read StatorHeader");
    }

    BundleInfo bi{};
    bi.path = path;
    Status st = decode_bundle_header(*hdr, &bi);
    if (!st.ok()) {
        st.message += " (" + path + ")";
        return st;
    }
    if (!(st = validate_bundle_layout(*hdr, file_size)).ok()) {
        st.message += " (" + path + ")";
        return st;
    }

    const uint64_t json_bytes = hdr->json_meta_bytes;
    if (json_bytes > 0) {
        if (json_bytes > kMaxJsonMetaBytes) return fmt_err(path, "JSON metadata larger than 64 MiB");
        bi.json_meta.resize(static_cast<size_t>(json_bytes));
        if (!read_exact_pread(fd, bi.json_meta.data(), bi.json_meta.size(), hdr->json_meta_offset)) {
            return io_err(path, "failed to read JSON metadata");
        }
    }
    st = format::validate_bundle_json_meta(bi.json_meta, bi);
    if (!st.ok()) {
        st.message += " (" + path + ")";
        return st;
    }

    *info = std::move(bi);
    return Status::Ok();
}

} // namespace

// ---------------------------------------------------------------------------------------------
// Layout validation (overflow-safe)
// ---------------------------------------------------------------------------------------------
Status validate_bundle_layout(const StatorHeader& h, uint64_t file_size) {
    const uint64_t total       = h.total_file_bytes;
    const uint64_t data_offset = h.data_offset;
    const uint64_t data_bytes  = h.data_bytes;
    const uint64_t json_off    = h.json_meta_offset;
    const uint64_t json_bytes  = h.json_meta_bytes;
    const uint64_t table_off   = h.table_offset;
    const uint64_t table_bytes = h.table_bytes;
    const uint64_t num_tensors = h.num_tensors;

    if (total > file_size) {
        return Status::Err(ErrorCode::FormatError, "truncated bundle (total_file_bytes > file size)");
    }
    if (!range_within(data_offset, data_bytes, total)) {
        return Status::Err(ErrorCode::FormatError, "wired slab bounds (data_offset + data_bytes > total_file_bytes)");
    }
    if ((data_bytes % kPageAlign) != 0) {
        return Status::Err(ErrorCode::FormatError, "wired slab size must be 16 KiB-aligned (data_bytes)");
    }
    if (json_bytes > 0 && (json_off < kHeaderBytes || !range_within(json_off, json_bytes, data_offset))) {
        return Status::Err(ErrorCode::FormatError, "JSON metadata out of bounds (must lie in [4096, data_offset))");
    }
    if (table_bytes != num_tensors * kTensorDescBytes) {  // u32 * 256 cannot overflow u64
        return Status::Err(ErrorCode::FormatError, "table_bytes != num_tensors * 256");
    }
    if (table_off < kHeaderBytes || !range_within(table_off, table_bytes, data_offset)) {
        return Status::Err(ErrorCode::FormatError, "tensor table overlaps the header or the data slab");
    }
    return Status::Ok();
}

// ---------------------------------------------------------------------------------------------
// Lifetime & lookup
// ---------------------------------------------------------------------------------------------
BundleMmap::~BundleMmap() {
    release();
}

void BundleMmap::release() noexcept {
    // Drop every view BEFORE unmapping / freeing the memory they point into.
    tensors_.clear();
    index_.clear();
    wired_dev_ = CudaBuffer{};

    free_slab(&wired_);
    free_slab(&unwired_);
    free_slab(&ext_unwired_);
    has_external_ = false;
    external_is_unwired_ = false;
}

void BundleMmap::free_slab(Slab* s) noexcept {
    switch (s->mode) {
        case SlabMode::Mmap:
            if (s->map_base != nullptr && s->map_len > 0) ::munmap(s->map_base, static_cast<size_t>(s->map_len));
            break;
        case SlabMode::HostBuffer:
            std::free(s->ptr);
            break;
        case SlabMode::DeviceBuffer:  // freed through wired_dev_
        case SlabMode::None:
            break;
    }
    *s = Slab{};
}

void BundleMmap::release_wired() noexcept {
    // Drop every wired view BEFORE freeing the memory it points into (unwired entries keep theirs).
    for (TensorEntry& t : tensors_) {
        if (t.unwired) continue;
        t.data = BufferView{};
        t.aux  = BufferView{};
    }
    wired_dev_ = CudaBuffer{};  // last reference to the device slab (no other CudaBuffer copy is ever handed out)
    free_slab(&wired_);         // munmap / free for the mmap / host-block modes; Slab{} => release() skips it
    wired_released_ = true;
}

const TensorEntry* BundleMmap::find_tensor(std::string_view name) const noexcept {
    const auto it = index_.find(name);
    if (it == index_.end()) return nullptr;
    return &tensors_[it->second];
}

const void* BundleMmap::wired_data_ptr() const noexcept {
    return wired_.mode == SlabMode::DeviceBuffer ? wired_dev_.host_ptr : wired_.ptr;
}

BufferView BundleMmap::slice(const Slab& slab, bool unwired, uint64_t rel_offset, uint64_t byte_len) const noexcept {
    if (byte_len == 0 || !range_within(rel_offset, byte_len, slab.len)) return BufferView{};
    if (!unwired && slab.mode == SlabMode::DeviceBuffer) return wired_dev_.view(rel_offset, byte_len);
    if (slab.ptr == nullptr) return BufferView{};
    BufferView v{};
    v.buffer   = nullptr;
    v.offset   = rel_offset;
    v.size     = byte_len;
    v.host_ptr = slab.ptr + rel_offset;
    v.dev_addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(v.host_ptr));  // GB10: pageable memory is GPU-visible
    return v;
}

BufferView BundleMmap::wired_slice(uint64_t rel_offset, uint64_t byte_len) const noexcept {
    return slice(wired_, /*unwired=*/false, rel_offset, byte_len);
}

BufferView BundleMmap::unwired_slice(uint64_t rel_offset, uint64_t byte_len) const noexcept {
    return slice(unwired_, /*unwired=*/true, rel_offset, byte_len);
}

BufferView BundleMmap::external_unwired_slice(uint64_t rel_offset, uint64_t byte_len) const noexcept {
    if (!has_external_) return BufferView{};
    return slice(external_slab(), /*unwired=*/true, rel_offset, byte_len);
}

// ---------------------------------------------------------------------------------------------
// Guarded pre-fault
// ---------------------------------------------------------------------------------------------
PrefaultReport BundleMmap::prefault_slab(const Slab& slab, bool explicit_request, bool opt_out) {
    const auto t0       = std::chrono::steady_clock::now();
    auto*      base     = static_cast<uint8_t*>(slab.map_base);
    const bool mapped   = slab.mode == SlabMode::Mmap && base != nullptr;
    const uint64_t page = os_page_size();
    bool advised = false;
    auto read_available = [](uint64_t* bytes) {
        MemInfoSnapshot snap{};
        if (!OomGuard::read_meminfo(&snap).ok()) return false;
        *bytes = snap.mem_available_bytes;
        return true;
    };
    // Offsets are relative to the page-aligned mapping base and the chunk is a page multiple, so every madvise range
    // starts on a page boundary.
    auto touch = [&](uint64_t off, uint64_t len) {
        if (!advised) {
            (void)::madvise(base, static_cast<size_t>(slab.map_len), MADV_NORMAL);  // re-enable readahead
            advised = true;
        }
        (void)::madvise(base + off, static_cast<size_t>(len), MADV_WILLNEED);
        const volatile uint8_t* bytes = base + off;
        uint8_t acc = 0;
        for (uint64_t i = 0; i < len; i += page) acc = static_cast<uint8_t>(acc ^ bytes[i]);
        g_prefault_sink = acc;
    };
    PrefaultReport r =
        run_guarded_prefault(mapped ? slab.map_len : 0, explicit_request, opt_out, read_available, touch);
    if (mapped) (void)::madvise(base, static_cast<size_t>(slab.map_len), MADV_RANDOM);
    r.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return r;
}

PrefaultReport BundleMmap::prefault_unwired(bool explicit_request, bool opt_out) const {
    return prefault_slab(unwired_, explicit_request, opt_out);
}

std::string describe_prefault(const PrefaultReport& r, std::string_view what) {
    constexpr double kGiB = static_cast<double>(1ULL << 30);
    const double slab  = static_cast<double>(r.slab_bytes) / kGiB;
    const double done  = static_cast<double>(r.touched_bytes) / kGiB;
    const double avail = static_cast<double>(r.mem_available_bytes) / kGiB;
    const double floor = static_cast<double>(kPrefaultAbortHeadroomBytes) / kGiB;
    const double need  = slab + static_cast<double>(kPrefaultMinHeadroomBytes) / kGiB;
    const char*  mode  = r.explicit_request ? "explicit" : "auto";
    char buf[256] = {};
    switch (r.outcome) {
        case PrefaultOutcome::NoSlab:
            std::snprintf(buf, sizeof(buf), "prefault skipped: no unwired slab");
            break;
        case PrefaultOutcome::Completed:
            std::snprintf(buf, sizeof(buf), "prefaulted %.2f GiB in %.0f ms (%s, MemAvailable %.1f GiB)", slab,
                          r.elapsed_ms, mode, avail);
            break;
        case PrefaultOutcome::SkippedOptOut:
            std::snprintf(buf, sizeof(buf), "prefault skipped: opted out (%.2f GiB stays demand-paged)", slab);
            break;
        case PrefaultOutcome::SkippedNoMemInfo:
            std::snprintf(buf, sizeof(buf), "prefault skipped: MemAvailable unknown (%.2f GiB stays demand-paged)", slab);
            break;
        case PrefaultOutcome::SkippedLowMemory:
            std::snprintf(buf, sizeof(buf),
                          "prefault skipped: MemAvailable %.1f GiB, need > %.1f GiB (%.2f GiB stays demand-paged)", avail,
                          need, slab);
            break;
        case PrefaultOutcome::AbortedLowMemory:
            std::snprintf(buf, sizeof(buf),
                          "prefault stopped at %.2f / %.2f GiB after %.0f ms (%s): headroom below %.0f GiB or unknown "
                          "(MemAvailable %.1f GiB)",
                          done, slab, r.elapsed_ms, mode, floor, avail);
            break;
    }
    return std::string(what) + " " + buf;
}

// ---------------------------------------------------------------------------------------------
// Load
// ---------------------------------------------------------------------------------------------
Status BundleMmap::load(const std::string& path, CudaDevice* device, const BundleLoadOptions& opts,
                        std::unique_ptr<BundleMmap>* out) {
    if (out == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "BundleMmap::load: null out");
    }
    std::unique_ptr<BundleMmap> b(new BundleMmap());

    Fd fd(::open(path.c_str(), O_RDONLY | O_CLOEXEC));
    if (fd.get() < 0) {
        return io_err(path, "failed to open bundle");
    }
    Status st = read_header_and_json(fd.get(), path, &b->header_, &b->info_);
    if (!st.ok()) return st;
    const StatorHeader& h = b->header_;
    const bool is_v2 = (b->info_.format_version == kFormatVersionV2);

    if (opts.require_nonzero_blake3 && is_all_zero(h.model_fp_blake3, sizeof(h.model_fp_blake3))) {
        return fmt_err(path, "StatorHeader::model_fp_blake3 is all zeros");
    }

    // 1. Tensor table (size/range already validated by validate_bundle_layout).
    const uint64_t table_bytes = h.table_bytes;
    std::vector<StatorTensorDesc> descs(h.num_tensors);
    if (table_bytes > 0 &&
        !read_exact_pread(fd.get(), descs.data(), static_cast<size_t>(table_bytes), h.table_offset)) {
        return io_err(path, "failed to read StatorTensorDesc table");
    }

    // 2. Per-tensor validation (before any mapping / streaming).
    const uint64_t wired_bytes   = b->info_.wired_data_bytes;
    const uint64_t unwired_bytes = b->info_.unwired_data_bytes;
    constexpr uint32_t kKnownTensorFlags = kTensorUnwired | kTensorMtpModule;
    b->tensors_.reserve(descs.size());
    b->index_.reserve(descs.size() * 2 + 1);
    for (const StatorTensorDesc& td_in : descs) {
        StatorTensorDesc td = td_in;
        if (::strnlen(td.name, kNameMax) == kNameMax || td.name[0] == '\0') {
            return fmt_err(path, "malformed or empty tensor name in table");
        }
        const std::string name(td.name);
        uint32_t tflags = td.tensor_flags;
        if (!is_v2) {
            tflags = kTensorNone;  // v1: bytes 204..207 are reserved and IGNORED
            td.tensor_flags = tflags;
        } else if ((tflags & ~kKnownTensorFlags) != 0) {
            return fmt_err(path, "reserved tensor_flags bits set on tensor: " + name);
        }
        const bool unwired = (tflags & kTensorUnwired) != 0;
        if (unwired && unwired_bytes == 0) {
            return fmt_err(path, "kTensorUnwired tensor in a bundle without an unwired slab: " + name);
        }
        const uint64_t slab_bytes = unwired ? unwired_bytes : wired_bytes;
        const uint64_t data_off = td.data_offset;
        const uint64_t data_len = td.byte_length;
        const uint64_t aux_off  = td.aux_offset;
        const uint64_t aux_len  = td.aux_bytes;
        if (data_len > 0) {
            if ((data_off % kTensorAlign) != 0) {
                return fmt_err(path, "tensor data_offset not 128 B aligned: " + name);
            }
            if (!range_within(data_off, data_len, slab_bytes)) {
                return fmt_err(path, "tensor payload exceeds its slab: " + name);
            }
        }
        if (aux_len > 0) {
            if (is_v2 && (aux_off % kTensorAlign) != 0) {
                return fmt_err(path, "tensor aux_offset not 128 B aligned: " + name);
            }
            if (!range_within(aux_off, aux_len, slab_bytes)) {
                return fmt_err(path, "tensor aux exceeds its slab: " + name);
            }
        }
        const auto inserted = b->index_.emplace(name, b->tensors_.size());
        if (!inserted.second) {
            return fmt_err(path, "duplicate tensor name: " + name);
        }
        TensorEntry e{};
        e.desc    = td;
        e.unwired = unwired;
        b->tensors_.push_back(e);
    }

    // Demand-paged read-only mapping of [file_off, +len) of `map_fd` (offset rounded down to the OS page size).
    auto map_slab = [&](int map_fd, const std::string& map_path, uint64_t file_off, uint64_t len, Slab* slab,
                        const char* what) -> Status {
        const uint64_t page    = os_page_size();
        const uint64_t aligned = file_off & ~(page - 1);
        const uint64_t delta   = file_off - aligned;
        if (len > UINT64_MAX - delta || len + delta > static_cast<uint64_t>(SIZE_MAX)) {
            return fmt_err(map_path, std::string(what) + " too large to map");
        }
        const uint64_t map_len = len + delta;
        void* p = ::mmap(nullptr, static_cast<size_t>(map_len), PROT_READ, MAP_PRIVATE, map_fd,
                         static_cast<off_t>(aligned));
        if (p == MAP_FAILED) {
            return io_err(map_path, std::string("mmap failed for the ") + what);
        }
        slab->mode     = SlabMode::Mmap;
        slab->map_base = p;
        slab->map_len  = map_len;
        slab->ptr      = static_cast<uint8_t*>(p) + delta;
        slab->len      = len;
        return Status::Ok();
    };

    // Hint random access (the kernel can reclaim cold pages under memory pressure), pre-faulting first on request.
    auto advise_unwired = [&](const Slab& slab) {
        if (opts.prefault_unwired) {
            (void)prefault_slab(slab, /*explicit_request=*/true, /*opt_out=*/false);  // leaves MADV_RANDOM behind
        } else {
            (void)::madvise(slab.map_base, static_cast<size_t>(slab.map_len), MADV_RANDOM);
        }
    };

    // 3. Wired slab: stream (O_DIRECT -> bounce -> device) or demand-map.
    if (wired_bytes > 0) {
        if (opts.wire_weights_on_start) {
            CudaBuffer dev;
            HostBlock  host;
            st = stream_wired(path, b->info_.wired_data_offset, wired_bytes, device, opts, &b->stats_, &dev, &host);
            if (!st.ok()) return st;
            b->wired_.len = wired_bytes;
            if (device != nullptr) {
                b->wired_dev_ = std::move(dev);
                b->wired_.mode = SlabMode::DeviceBuffer;
            } else {
                b->wired_.ptr  = static_cast<uint8_t*>(host.release());
                b->wired_.mode = SlabMode::HostBuffer;
            }
        } else {
            st = map_slab(fd.get(), path, b->info_.wired_data_offset, wired_bytes, &b->wired_, "wired slab");
            if (!st.ok()) return st;
        }
    }

    // 4. Unwired slab: demand-paged, reclaimable, never wired.
    if (unwired_bytes > 0) {
        st = map_slab(fd.get(), path, b->info_.unwired_data_offset, unwired_bytes, &b->unwired_, "unwired slab");
        if (!st.ok()) return st;
        advise_unwired(b->unwired_);
    }

    // 4b. External unwired slab (separate file): the whole file, demand-paged read-only. It becomes the unwired slab
    //     itself when the bundle has none (single owner => no double munmap), else it is held in ext_unwired_.
    if (!opts.external_unwired_path.empty()) {
        const std::string& epath = opts.external_unwired_path;
        Fd efd(::open(epath.c_str(), O_RDONLY | O_CLOEXEC));
        if (efd.get() < 0) return io_err(epath, "failed to open external unwired file");
        struct stat esb{};
        if (::fstat(efd.get(), &esb) != 0) return io_err(epath, "fstat failed on external unwired file");
        if (!S_ISREG(esb.st_mode)) {
            return Status::Err(ErrorCode::InvalidArgument,
                               "external unwired path is not a regular file (" + epath + ")");
        }
        if (esb.st_size <= 0) {
            return Status::Err(ErrorCode::InvalidArgument, "external unwired file is empty (" + epath + ")");
        }
        const bool as_unwired = (unwired_bytes == 0);
        Slab* target = as_unwired ? &b->unwired_ : &b->ext_unwired_;
        st = map_slab(efd.get(), epath, 0, static_cast<uint64_t>(esb.st_size), target, "external unwired slab");
        if (!st.ok()) return st;
        advise_unwired(*target);
        b->has_external_        = true;
        b->external_is_unwired_ = as_unwired;
        b->external_path_       = epath;
        // efd closes here: the mapping stays valid after the descriptor is closed.
    }

    // 5. Bind every tensor's data / aux view into its slab.
    for (auto& t : b->tensors_) {
        const Slab& slab = t.unwired ? b->unwired_ : b->wired_;
        const uint64_t data_off = t.desc.data_offset;
        const uint64_t data_len = t.desc.byte_length;
        const uint64_t aux_off  = t.desc.aux_offset;
        const uint64_t aux_len  = t.desc.aux_bytes;
        if (data_len > 0) {
            t.data = b->slice(slab, t.unwired, data_off, data_len);
            if (t.data.size != data_len || !t.data.valid()) {
                return fmt_err(path, std::string("failed to map tensor payload: ") + t.desc.name);
            }
        }
        if (aux_len > 0) {
            t.aux = b->slice(slab, t.unwired, aux_off, aux_len);
            if (t.aux.size != aux_len || !t.aux.valid()) {
                return fmt_err(path, std::string("failed to map tensor aux: ") + t.desc.name);
            }
        }
    }

    // 6. Optional per-tensor XXH64 payload integrity verification.
    if (opts.verify_xxh64_checksums) {
        std::unique_ptr<CudaStream> vstream;
        std::vector<uint8_t>        scratch;
        for (const auto& t : b->tensors_) {
            const uint64_t want = t.desc.checksum_xxh64;
            if (want == 0 || t.data.size == 0) continue;
            uint64_t got = 0;
            st = hash_view(t.data, device, &vstream, &scratch, &got);
            if (!st.ok()) return st;
            if (got != want) {
                return fmt_err(path, std::string("XXH64 checksum mismatch on tensor: ") + t.desc.name);
            }
        }
    }

    *out = std::move(b);
    return Status::Ok();
}

// ---------------------------------------------------------------------------------------------
// Peek (header + JSON only)
// ---------------------------------------------------------------------------------------------
Status peek_bundle_info(const std::string& path, BundleInfo* out) {
    if (out == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "peek_bundle_info: null out");
    }
    Fd fd(::open(path.c_str(), O_RDONLY | O_CLOEXEC));
    if (fd.get() < 0) {
        return io_err(path, "failed to open bundle");
    }
    StatorHeader hdr{};
    BundleInfo   info{};
    const Status st = read_header_and_json(fd.get(), path, &hdr, &info);
    if (!st.ok()) return st;
    *out = std::move(info);
    return Status::Ok();
}

} // namespace stator
