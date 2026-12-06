// src/cache/ssd_store.cpp — Persistent NVMe SSD Store v2 with Strict 16 KiB (kSsdFileAlign)
// Linux O_DIRECT I/O (graceful pread/pwrite + POSIX_FADV_DONTNEED fallback on NFS/tmpfs),
// Multi-Threaded Parallel pread/pwrite, BLAKE3 Checksums, Atomic Temp+Rename Writes,
// LRU Quota Eviction, and Prometheus Telemetry.
//
// `.ips` = SsdGlobalPageHeader (format_version 2, generic geometry + model_family) + contiguous page payload.
// `.idt` = SsdLeafTailHeaderV2 (model_family, codec layout_version, section table) + opaque snapshot payload.
// Both headers keep a BLAKE3 payload checksum in padding[0..32). Readers reject any format_version != 2 and
// any model_family / layout_version / geometry mismatch as a cache MISS.

#include "cache_internal.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#ifdef __APPLE__
#include <pthread/qos.h>
#endif
#include <sys/stat.h>
#include <unistd.h>

namespace stator::cache {

namespace {

inline constexpr uint32_t kTailChecksumTag = 0xB3010002u; // SsdLeafTailHeaderV2::reserved_u32
thread_local bool g_in_ssd_worker = false;

struct ThreadLocalHeaderBuf {
    AlignedBuffer buf;
    uint8_t* get() noexcept {
        if (!buf.valid()) {
            (void)AlignedBuffer::allocate(kSsdFileAlign, &buf);
        }
        return buf.ptr;
    }
};

bool leaf_tail_header_ok(const SsdLeafTailHeaderV2& h, const Hash256& build_fp, const SsdStoreIdentity& id) noexcept {
    if (std::memcmp(h.magic, kSsdLeafTailMagic, 4) != 0) return false;
    if (h.format_version != kSsdFormatVersionV2) return false;
    if (h.prompt_len == 0) return false;
    if (h.model_family != static_cast<uint16_t>(id.family)) return false;
    if (h.layout_version != id.layout_version) return false;
    if (h.num_sections > kMaxSnapshotSections) return false;
    if ((h.payload_bytes % kSsdFileAlign) != 0) return false;
    if (std::memcmp(h.build_fp, build_fp.data(), 32) != 0) return false;
    for (uint32_t i = 0; i < h.num_sections; ++i) {
        const SnapshotSectionDesc& d = h.sections[i];
        if ((d.offset % kSsdFileAlign) != 0) return false;
        if (d.offset > h.payload_bytes || d.bytes > h.payload_bytes - d.offset) return false;
    }
    return true;
}

void close_direct_or_evict(int fd, bool used_direct) noexcept {
    if (fd < 0) return;
#if defined(__linux__) && defined(POSIX_FADV_DONTNEED)
    if (!used_direct) {
        (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    }
#else
    (void)used_direct;
#endif
    ::close(fd);
}

Status pread_all_aligned(int fd, void* dst, uint64_t bytes, uint64_t file_offset) noexcept {
    auto* ptr = static_cast<uint8_t*>(dst);
    uint64_t remaining = bytes;
    uint64_t off       = file_offset;
    while (remaining > 0) {
        ssize_t n = ::pread(fd, ptr, static_cast<size_t>(remaining), static_cast<off_t>(off));
        if (n < 0) {
            if (errno == EINTR) continue;
            return Status::Err(ErrorCode::IoError, "pread(O_DIRECT) failed");
        }
        if (n == 0) {
            return Status::Err(ErrorCode::IoError, "pread(O_DIRECT) hit unexpected EOF");
        }
        ptr       += n;
        off       += static_cast<uint64_t>(n);
        remaining -= static_cast<uint64_t>(n);
    }
    return Status::Ok();
}

Status pwrite_all_aligned(int fd, const void* src, uint64_t bytes, uint64_t file_offset) noexcept {
    const auto* ptr = static_cast<const uint8_t*>(src);
    uint64_t remaining = bytes;
    uint64_t off       = file_offset;
    while (remaining > 0) {
        ssize_t n = ::pwrite(fd, ptr, static_cast<size_t>(remaining), static_cast<off_t>(off));
        if (n < 0) {
            if (errno == EINTR) continue;
            return Status::Err(ErrorCode::IoError, "pwrite(O_DIRECT) failed");
        }
        ptr       += n;
        off       += static_cast<uint64_t>(n);
        remaining -= static_cast<uint64_t>(n);
    }
    return Status::Ok();
}

bool is_16k_aligned_ptr(const void* p) noexcept {
    return (reinterpret_cast<uintptr_t>(p) % kSsdFileAlign) == 0;
}

} // namespace

SsdStore::~SsdStore() {
    shutdown();
}

int SsdStore::open_direct_or_fallback(const char* path, int flags, unsigned int mode,
                                      bool* out_used_direct) noexcept {
    bool used_direct = false;
    int fd = -1;
#if defined(O_DIRECT)
    if (direct_io_supported_.load(std::memory_order_relaxed)) {
        fd = ::open(path, flags | O_DIRECT, static_cast<mode_t>(mode));
        if (fd >= 0) {
            used_direct = true;
        } else if (errno == EINVAL || errno == EOPNOTSUPP || errno == ENOTSUP || errno == EPERM) {
            direct_io_supported_.store(false, std::memory_order_relaxed);
            fd = ::open(path, flags, static_cast<mode_t>(mode));
        }
    } else {
        fd = ::open(path, flags, static_cast<mode_t>(mode));
    }
#else
    fd = ::open(path, flags, static_cast<mode_t>(mode));
#endif
    if (fd >= 0 && !used_direct) {
#if defined(__linux__) && defined(POSIX_FADV_RANDOM)
        if ((flags & O_ACCMODE) == O_RDONLY) {
            (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
        }
#elif defined(F_NOCACHE) || defined(F_RDAHEAD)
#ifdef F_NOCACHE
        (void)::fcntl(fd, F_NOCACHE, 1);
#endif
#ifdef F_RDAHEAD
        (void)::fcntl(fd, F_RDAHEAD, 0);
#endif
#endif
    }
    if (out_used_direct != nullptr) *out_used_direct = used_direct;
    return fd;
}

Status SsdStore::init(const std::string& cache_dir,
                      const Hash256& build_fp,
                      uint64_t max_bytes,
                      uint32_t io_threads,
                      const SsdStoreIdentity& identity) {
    shutdown();
    if (cache_dir.empty() || max_bytes == 0) {
        enabled_ = false;
        return Status::Ok();
    }

    direct_io_supported_.store(true, std::memory_order_relaxed);
    base_dir_  = cache_dir;
    build_fp_  = build_fp;
    max_bytes_ = max_bytes;
    identity_  = identity;
    fp_dir_    = base_dir_ + "/" + hash_to_hex(build_fp_).substr(0, 16);
    pages_dir_ = fp_dir_ + "/pages";
    tails_dir_ = fp_dir_ + "/tails";

    std::error_code ec;
    std::filesystem::create_directories(pages_dir_, ec);
    if (ec) {
        return Status::Err(ErrorCode::IoError, "Failed to create SSD pages directory: " + ec.message());
    }
    std::filesystem::create_directories(tails_dir_, ec);
    if (ec) {
        return Status::Err(ErrorCode::IoError, "Failed to create SSD tails directory: " + ec.message());
    }

    // Scan existing .ips and .idt files on disk to populate warm cache index
    {
        std::lock_guard<std::mutex> lock(mu_);
        pending_writes_.clear();
        auto scan_dir = [&](const std::string& dir, const std::string& ext, bool is_tail) {
            for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
                if (!entry.is_regular_file()) continue;
                const auto& p = entry.path();
                if (p.extension() != ext) continue;
                std::string stem = p.stem().string();
                Hash256 h{};
                if (!hex_to_hash(stem, &h)) continue;
                uint64_t fsize = static_cast<uint64_t>(entry.file_size(ec));
                if (ec || fsize < kSsdFileAlign || (fsize % kSsdFileAlign) != 0) continue;
                uint32_t plen = 0;
                if (is_tail) {
                    int fd = ::open(p.c_str(), O_RDONLY | O_CLOEXEC);
                    if (fd < 0) continue;
                    // Only advertise tails this store can actually restore (v2, same family & layout).
                    SsdLeafTailHeaderV2 thdr{};
                    ssize_t nr = ::pread(fd, &thdr, sizeof(thdr), 0);
                    close_direct_or_evict(fd, false);
                    if (nr != static_cast<ssize_t>(sizeof(thdr)) ||
                        !leaf_tail_header_ok(thdr, build_fp_, identity_) ||
                        fsize != kSsdFileAlign + thdr.payload_bytes) {
                        continue;
                    }
                    plen = thdr.prompt_len;
                }
                record_file_locked(h, is_tail, fsize, p.string(), plen);
            }
        };
        scan_dir(pages_dir_, ".ips", false);
        scan_dir(tails_dir_, ".idt", true);
    }

    // Start high-priority multi-threaded read worker pool
    uint32_t n_threads = std::clamp<uint32_t>(io_threads > 0 ? std::max<uint32_t>(io_threads, 8u) : 8u, 1u, 16u);
    stop_workers_ = false;
    active_tasks_ = 0;
    workers_.reserve(n_threads);
    for (uint32_t i = 0; i < n_threads; ++i) {
        workers_.emplace_back([this]() {
            g_in_ssd_worker = true;
            while (true) {
                std::function<void()> task;
                {
                    std::unique_lock<std::mutex> lk(queue_mu_);
                    queue_cv_.wait(lk, [this]() { return stop_workers_ || !task_queue_.empty(); });
                    if (stop_workers_ && task_queue_.empty()) {
                        return;
                    }
                    task = std::move(task_queue_.front());
                    task_queue_.pop_front();
                    active_tasks_ += 1;
                }
                task();
                {
                    std::unique_lock<std::mutex> lk(queue_mu_);
                    active_tasks_ -= 1;
                    if (task_queue_.empty() && active_tasks_ == 0) {
                        idle_cv_.notify_all();
                    }
                }
            }
        });
    }

    // Start bounded background async writer thread pool (3 threads, 2 GiB memory cap)
    constexpr uint32_t kWriteThreads = 3u;
    stop_write_workers_  = false;
    active_writes_       = 0;
    pending_write_bytes_ = 0;
    write_workers_.reserve(kWriteThreads);
    for (uint32_t i = 0; i < kWriteThreads; ++i) {
        write_workers_.emplace_back([this]() {
#ifdef __APPLE__
            (void)::pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0);
#endif
            g_in_ssd_worker = true;
            while (true) {
                WriteJob job;
                {
                    std::unique_lock<std::mutex> lk(write_mu_);
                    write_cv_.wait(lk, [this]() { return stop_write_workers_ || !write_queue_.empty(); });
                    if (stop_write_workers_ && write_queue_.empty()) {
                        return;
                    }
                    job = std::move(write_queue_.front());
                    write_queue_.pop_front();
                    active_writes_ += 1;
                }
                if (job.fn) {
                    job.fn();
                    job.fn = nullptr;
                }
                {
                    std::unique_lock<std::mutex> lk(write_mu_);
                    pending_write_bytes_ = (pending_write_bytes_ >= job.bytes)
                                               ? (pending_write_bytes_ - job.bytes)
                                               : 0ULL;
                    active_writes_ -= 1;
                    if (write_queue_.empty() && active_writes_ == 0) {
                        write_idle_cv_.notify_all();
                    }
                }
            }
        });
    }

    enabled_ = true;
    return Status::Ok();
}

void SsdStore::shutdown() {
    if (enabled_) {
        flush_pending();
    }
    {
        std::unique_lock<std::mutex> lk(write_mu_);
        stop_write_workers_ = true;
    }
    write_cv_.notify_all();
    for (auto& w : write_workers_) {
        if (w.joinable()) w.join();
    }
    write_workers_.clear();

    {
        std::unique_lock<std::mutex> lk(queue_mu_);
        stop_workers_ = true;
    }
    queue_cv_.notify_all();
    for (auto& w : workers_) {
        if (w.joinable()) w.join();
    }
    workers_.clear();
    enabled_ = false;
}

void SsdStore::set_max_pending_write_bytes(uint64_t max_bytes) noexcept {
    std::lock_guard<std::mutex> lk(write_mu_);
    max_pending_write_bytes_ = max_bytes;
}

uint64_t SsdStore::pending_write_bytes() const noexcept {
    std::lock_guard<std::mutex> lk(write_mu_);
    return pending_write_bytes_;
}

bool SsdStore::try_enqueue_async_write(uint64_t payload_bytes, std::function<void()> job) {
    if (!enabled_ || !job) return false;
    {
        std::unique_lock<std::mutex> lk(write_mu_);
        if (stop_write_workers_) return false;
        if (max_pending_write_bytes_ > 0 &&
            (payload_bytes > max_pending_write_bytes_ ||
             (pending_write_bytes_ + payload_bytes) > max_pending_write_bytes_)) {
            dropped_writes_total_.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        pending_write_bytes_ += payload_bytes;
        write_queue_.push_back(WriteJob{payload_bytes, std::move(job)});
    }
    write_cv_.notify_one();
    return true;
}

void SsdStore::enqueue_async_write(std::function<void()> job) {
    (void)try_enqueue_async_write(0ULL, std::move(job));
}

void SsdStore::enqueue_priority_read(std::function<void()> job) {
    if (!enabled_) return;
    {
        std::unique_lock<std::mutex> lk(queue_mu_);
        task_queue_.push_front(std::move(job));
    }
    queue_cv_.notify_one();
}

void SsdStore::flush_pending() {
    auto drain_writes = [this]() {
        const bool prev_worker = g_in_ssd_worker;
        g_in_ssd_worker = true;
        while (true) {
            WriteJob job;
            {
                std::unique_lock<std::mutex> lk(write_mu_);
                if (write_queue_.empty()) break;
                job = std::move(write_queue_.front());
                write_queue_.pop_front();
                active_writes_ += 1;
            }
            if (job.fn) {
                job.fn();
                job.fn = nullptr;
            }
            {
                std::unique_lock<std::mutex> lk(write_mu_);
                pending_write_bytes_ = (pending_write_bytes_ >= job.bytes)
                                           ? (pending_write_bytes_ - job.bytes)
                                           : 0ULL;
                active_writes_ -= 1;
                if (write_queue_.empty() && active_writes_ == 0) {
                    write_idle_cv_.notify_all();
                }
            }
        }
        g_in_ssd_worker = prev_worker;
    };

    size_t queued = 0;
    {
        std::lock_guard<std::mutex> lk(write_mu_);
        queued = write_queue_.size();
    }
    if (queued > 0 && !g_in_ssd_worker) {
        const size_t helpers = std::min(workers_.size(), queued > 1 ? (queued - 1) : 0);
        for (size_t h = 0; h < helpers; ++h) {
            enqueue_priority_read(drain_writes);
        }
        drain_writes();
    }
    {
        std::unique_lock<std::mutex> lk(write_mu_);
        write_idle_cv_.wait(lk, [this]() { return write_queue_.empty() && active_writes_ == 0; });
    }
    if (!g_in_ssd_worker) {
        std::unique_lock<std::mutex> lk(queue_mu_);
        idle_cv_.wait(lk, [this]() { return task_queue_.empty() && active_tasks_ == 0; });
    }
}

std::string SsdStore::page_path(const Hash256& page_hash) const {
    return pages_dir_ + "/" + hash_to_hex(page_hash) + ".ips";
}

std::string SsdStore::tail_path(const Hash256& entry_hash) const {
    return tails_dir_ + "/" + hash_to_hex(entry_hash) + ".idt";
}

bool SsdStore::has_global_page(const Hash256& page_hash) const {
    if (!enabled_) return false;
    std::lock_guard<std::mutex> lock(mu_);
    auto it = entries_.find(page_hash);
    return it != entries_.end() && !it->second.first.is_tail;
}

bool SsdStore::has_leaf_tail(const Hash256& entry_hash) const {
    if (!enabled_) return false;
    std::lock_guard<std::mutex> lock(mu_);
    auto it = entries_.find(entry_hash);
    return it != entries_.end() && it->second.first.is_tail;
}

std::vector<uint32_t> SsdStore::tail_prompt_lengths() const {
    std::vector<uint32_t> out;
    if (!enabled_) return out;
    std::lock_guard<std::mutex> lock(mu_);
    out.reserve(entries_.size());
    for (const auto& kv : entries_) {
        if (kv.second.first.is_tail && kv.second.first.prompt_len > 0) {
            out.push_back(kv.second.first.prompt_len);
        }
    }
    return out;
}

bool SsdStore::try_claim_async_write(const Hash256& key) {
    if (!enabled_) return false;
    std::lock_guard<std::mutex> lock(mu_);
    if (entries_.find(key) != entries_.end()) return false;
    auto [it, inserted] = pending_writes_.insert(key);
    return inserted;
}

void SsdStore::release_async_write_claim(const Hash256& key) {
    std::lock_guard<std::mutex> lock(mu_);
    pending_writes_.erase(key);
}

Status SsdStore::write_global_page(const Hash256& page_hash,
                                   uint32_t page_tokens,
                                   KVDtype kv_dtype,
                                   const void* payload_16k_aligned,
                                   uint64_t payload_bytes) {
    if (!enabled_) {
        return Status::Err(ErrorCode::Unsupported, "SSD store is not enabled");
    }
    if (payload_16k_aligned == nullptr || payload_bytes == 0) {
        return Status::Err(ErrorCode::InvalidArgument, "write_global_page: empty payload");
    }

    const uint64_t aligned_payload_bytes = align_up(payload_bytes, kSsdFileAlign);
    const uint64_t total_file_bytes      = kSsdFileAlign + aligned_payload_bytes;

    {
        std::lock_guard<std::mutex> lock(mu_);
        evict_to_quota_locked(total_file_bytes);
    }

    // Prepare 16 KiB-aligned header
    AlignedBuffer hdr_buf;
    Status st = AlignedBuffer::allocate(kSsdFileAlign, &hdr_buf);
    if (!st.ok()) return st;

    auto* hdr = reinterpret_cast<SsdGlobalPageHeader*>(hdr_buf.ptr);
    std::memset(hdr, 0, sizeof(SsdGlobalPageHeader));
    std::memcpy(hdr->magic, kSsdGlobalPageMagic, 4);
    hdr->format_version  = kSsdFormatVersionV2;
    hdr->page_tokens     = page_tokens;
    hdr->kv_dtype        = static_cast<uint8_t>(kv_dtype);
    hdr->num_full_layers = static_cast<uint8_t>(identity_.spec.num_full_layers);
    hdr->model_family    = static_cast<uint16_t>(identity_.family);
    hdr->kv_heads        = identity_.spec.num_kv_heads;
    hdr->head_dim        = identity_.spec.head_dim;
    hdr->payload_bytes   = aligned_payload_bytes;
    std::memcpy(hdr->build_fp, build_fp_.data(), 32);
    std::memcpy(hdr->prefix_hash, page_hash.data(), 32);

    // Compute BLAKE3 checksum of payload and store in hdr->padding[0..31]
    const void* write_payload_ptr = payload_16k_aligned;
    AlignedBuffer bounce_buf;
    if (!is_16k_aligned_ptr(payload_16k_aligned) || aligned_payload_bytes != payload_bytes) {
        st = AlignedBuffer::allocate(aligned_payload_bytes, &bounce_buf);
        if (!st.ok()) return st;
        std::memcpy(bounce_buf.ptr, payload_16k_aligned, static_cast<size_t>(payload_bytes));
        if (aligned_payload_bytes > payload_bytes) {
            std::memset(bounce_buf.ptr + payload_bytes, 0,
                        static_cast<size_t>(aligned_payload_bytes - payload_bytes));
        }
        write_payload_ptr = bounce_buf.ptr;
    }

    Hash256 payload_csum = blake3_ssd_payload_checksum(write_payload_ptr, aligned_payload_bytes);
    std::memcpy(hdr->padding, payload_csum.data(), 32);

    // Atomic write via temporary file + rename
    std::string final_path = page_path(page_hash);
    uint64_t seq = tmp_seq_.fetch_add(1, std::memory_order_relaxed);
    std::string tmp_path = final_path + ".tmp." + std::to_string(::getpid()) + "." + std::to_string(seq);

    bool used_direct = false;
    int fd = open_direct_or_fallback(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644, &used_direct);
    if (fd < 0) {
        return Status::Err(ErrorCode::IoError, "Failed to open temporary .ips file for write");
    }

    st = pwrite_all_aligned(fd, hdr_buf.ptr, kSsdFileAlign, 0);
    if (st.ok()) {
        st = pwrite_all_aligned(fd, write_payload_ptr, aligned_payload_bytes, kSsdFileAlign);
    }
    close_direct_or_evict(fd, used_direct);

    if (!st.ok()) {
        ::unlink(tmp_path.c_str());
        return st;
    }

    if (::rename(tmp_path.c_str(), final_path.c_str()) != 0) {
        ::unlink(tmp_path.c_str());
        return Status::Err(ErrorCode::IoError, "Failed to atomically rename .ips file");
    }

    {
        std::lock_guard<std::mutex> lock(mu_);
        record_file_locked(page_hash, false, total_file_bytes, final_path);
    }
    writes_total_.fetch_add(1, std::memory_order_relaxed);
    return Status::Ok();
}

Status SsdStore::read_global_page(const Hash256& page_hash,
                                  uint32_t expected_page_tokens,
                                  KVDtype expected_dtype,
                                  void* dst_16k_aligned,
                                  uint64_t expected_payload_bytes,
                                  uint64_t* out_bytes_read,
                                  double* out_elapsed_ms) {
    if (!enabled_) {
        return Status::Err(ErrorCode::Unsupported, "SSD store is not enabled");
    }
    if (dst_16k_aligned == nullptr || expected_payload_bytes == 0) {
        return Status::Err(ErrorCode::InvalidArgument, "read_global_page: invalid destination");
    }

    auto t0 = std::chrono::steady_clock::now();
    std::string path = page_path(page_hash);

    bool used_direct = false;
    int fd = open_direct_or_fallback(path.c_str(), O_RDONLY | O_CLOEXEC, 0, &used_direct);
    if (fd < 0) {
        return Status::Err(ErrorCode::IoError, "Global page .ips file not found");
    }

    thread_local ThreadLocalHeaderBuf tl_ips_hdr;
    uint8_t* hdr_ptr = tl_ips_hdr.get();
    if (hdr_ptr == nullptr) {
        close_direct_or_evict(fd, used_direct);
        return Status::Err(ErrorCode::OutOfMemory, "Failed to allocate 16 KiB header buffer");
    }
    Status st = pread_all_aligned(fd, hdr_ptr, kSsdFileAlign, 0);
    if (!st.ok()) {
        close_direct_or_evict(fd, used_direct);
        return st;
    }

    const auto* hdr = reinterpret_cast<const SsdGlobalPageHeader*>(hdr_ptr);
    const uint64_t aligned_expected = align_up(expected_payload_bytes, kSsdFileAlign);

    if (std::memcmp(hdr->magic, kSsdGlobalPageMagic, 4) != 0 ||
        hdr->format_version != kSsdFormatVersionV2 ||
        hdr->page_tokens != expected_page_tokens ||
        hdr->kv_dtype != static_cast<uint8_t>(expected_dtype) ||
        hdr->num_full_layers != identity_.spec.num_full_layers ||
        hdr->model_family != static_cast<uint16_t>(identity_.family) ||
        hdr->kv_heads != identity_.spec.num_kv_heads ||
        hdr->head_dim != identity_.spec.head_dim ||
        hdr->payload_bytes != aligned_expected ||
        std::memcmp(hdr->build_fp, build_fp_.data(), 32) != 0 ||
        std::memcmp(hdr->prefix_hash, page_hash.data(), 32) != 0) {
        close_direct_or_evict(fd, used_direct);
        return Status::Err(ErrorCode::FormatError, "SsdGlobalPageHeader validation failed");
    }

    void* read_target = dst_16k_aligned;
    AlignedBuffer bounce;
    if (!is_16k_aligned_ptr(dst_16k_aligned) || aligned_expected != expected_payload_bytes) {
        st = AlignedBuffer::allocate(aligned_expected, &bounce);
        if (!st.ok()) {
            close_direct_or_evict(fd, used_direct);
            return st;
        }
        read_target = bounce.ptr;
    }

    st = pread_all_aligned(fd, read_target, aligned_expected, kSsdFileAlign);
    close_direct_or_evict(fd, used_direct);
    if (!st.ok()) return st;

    // v2 pages always carry the BLAKE3 payload checksum in padding[0..32).
    {
        const Hash256 actual_csum = blake3_ssd_payload_checksum(read_target, aligned_expected);
        if (std::memcmp(actual_csum.data(), hdr->padding, 32) != 0) {
            return Status::Err(ErrorCode::FormatError, "SsdGlobalPage payload BLAKE3 checksum mismatch");
        }
    }

    if (read_target != dst_16k_aligned) {
        std::memcpy(dst_16k_aligned, read_target, static_cast<size_t>(expected_payload_bytes));
    }

    auto t1 = std::chrono::steady_clock::now();
    uint64_t ns = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
    uint64_t total_read = kSsdFileAlign + aligned_expected;

    hits_total_.fetch_add(1, std::memory_order_relaxed);
    read_bytes_total_.fetch_add(total_read, std::memory_order_relaxed);
    read_ns_total_.fetch_add(ns, std::memory_order_relaxed);

    {
        std::lock_guard<std::mutex> lock(mu_);
        touch_lru_locked(page_hash);
    }

    if (out_bytes_read != nullptr) *out_bytes_read = total_read;
    if (out_elapsed_ms != nullptr) *out_elapsed_ms = static_cast<double>(ns) * 1e-6;
    return Status::Ok();
}

Status SsdStore::read_global_pages_batch(const std::vector<Hash256>& page_hashes,
                                         uint32_t expected_page_tokens,
                                         KVDtype expected_dtype,
                                         const std::vector<void*>& dst_ptrs_16k_aligned,
                                         uint64_t expected_page_bytes,
                                         uint64_t* out_total_bytes_read,
                                         double* out_elapsed_ms) {
    if (page_hashes.size() != dst_ptrs_16k_aligned.size()) {
        return Status::Err(ErrorCode::InvalidArgument, "read_global_pages_batch: size mismatch");
    }
    if (page_hashes.empty()) {
        if (out_total_bytes_read) *out_total_bytes_read = 0;
        if (out_elapsed_ms) *out_elapsed_ms = 0.0;
        return Status::Ok();
    }

    if (page_hashes.size() == 1 || workers_.empty()) {
        uint64_t total_b = 0;
        double   total_ms = 0.0;
        for (size_t i = 0; i < page_hashes.size(); ++i) {
            uint64_t b = 0;
            double ms = 0.0;
            Status st = read_global_page(page_hashes[i], expected_page_tokens, expected_dtype,
                                         dst_ptrs_16k_aligned[i], expected_page_bytes, &b, &ms);
            if (!st.ok()) return st;
            total_b  += b;
            total_ms += ms;
        }
        if (out_total_bytes_read) *out_total_bytes_read = total_b;
        if (out_elapsed_ms) *out_elapsed_ms = total_ms;
        return Status::Ok();
    }

    auto t0 = std::chrono::steady_clock::now();
    const size_t n = page_hashes.size();
    std::vector<Status> statuses(n);
    std::atomic<size_t> next_page{0};
    std::atomic<uint64_t> bytes_acc{0};
    std::mutex done_mu;
    std::condition_variable done_cv;

    auto run_pages = [&]() {
        while (true) {
            size_t i = next_page.fetch_add(1, std::memory_order_relaxed);
            if (i >= n) break;
            uint64_t b = 0;
            statuses[i] = read_global_page(page_hashes[i], expected_page_tokens, expected_dtype,
                                           dst_ptrs_16k_aligned[i], expected_page_bytes, &b, nullptr);
            bytes_acc.fetch_add(b, std::memory_order_relaxed);
        }
    };

    const size_t helpers = g_in_ssd_worker ? 0 : std::min(workers_.size(), n - 1);
    size_t active_runners = helpers + 1;
    for (size_t h = 0; h < helpers; ++h) {
        enqueue_priority_read([&]() {
            run_pages();
            std::lock_guard<std::mutex> lk(done_mu);
            if (--active_runners == 0) {
                done_cv.notify_all();
            }
        });
    }
    run_pages();
    {
        std::unique_lock<std::mutex> lk(done_mu);
        --active_runners;
        done_cv.wait(lk, [&]() { return active_runners == 0; });
    }

    auto t1 = std::chrono::steady_clock::now();
    double wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    for (size_t i = 0; i < n; ++i) {
        if (!statuses[i].ok()) return statuses[i];
    }

    if (out_total_bytes_read) *out_total_bytes_read = bytes_acc.load(std::memory_order_relaxed);
    if (out_elapsed_ms) *out_elapsed_ms = wall_ms;
    return Status::Ok();
}

Status SsdStore::write_leaf_tail(const RecurrentStateSnapshot& snap) {
    if (!enabled_) {
        return Status::Err(ErrorCode::Unsupported, "SSD store is not enabled");
    }
    if (!snap.payload.valid() || snap.prompt_len == 0 || !snapshot_sections_valid(snap)) {
        return Status::Err(ErrorCode::InvalidArgument, "write_leaf_tail: invalid snapshot");
    }

    const uint64_t raw_payload_bytes     = std::max<uint64_t>(snap.payload_bytes(), 1ULL);
    const uint64_t aligned_payload_bytes = align_up(raw_payload_bytes, kSsdFileAlign);
    const uint64_t total_file_bytes      = kSsdFileAlign + aligned_payload_bytes;

    if (snap.payload.size < aligned_payload_bytes) {
        return Status::Err(ErrorCode::InvalidArgument, "write_leaf_tail: payload buffer smaller than aligned size");
    }

    {
        std::lock_guard<std::mutex> lock(mu_);
        evict_to_quota_locked(total_file_bytes);
    }

    AlignedBuffer hdr_buf;
    Status st = AlignedBuffer::allocate(kSsdFileAlign, &hdr_buf);
    if (!st.ok()) return st;

    auto* hdr = reinterpret_cast<SsdLeafTailHeaderV2*>(hdr_buf.ptr);
    std::memset(hdr, 0, sizeof(SsdLeafTailHeaderV2));
    std::memcpy(hdr->magic, kSsdLeafTailMagic, 4);
    hdr->format_version = kSsdFormatVersionV2;
    hdr->prompt_len     = snap.prompt_len;
    hdr->model_family   = static_cast<uint16_t>(snap.family);
    hdr->layout_version = snap.layout_version;
    hdr->num_sections   = snap.num_sections;
    hdr->reserved_u32   = kTailChecksumTag;
    hdr->payload_bytes  = aligned_payload_bytes;
    for (uint32_t i = 0; i < snap.num_sections; ++i) {
        hdr->sections[i] = snap.sections[i];
    }
    std::memcpy(hdr->build_fp, build_fp_.data(), 32);
    std::memcpy(hdr->entry_hash, snap.entry_hash.data(), 32);

    Hash256 payload_csum = blake3_ssd_payload_checksum(snap.payload.ptr, aligned_payload_bytes);
    std::memcpy(hdr->padding, payload_csum.data(), 32);

    std::string final_path = tail_path(snap.entry_hash);
    uint64_t seq = tmp_seq_.fetch_add(1, std::memory_order_relaxed);
    std::string tmp_path = final_path + ".tmp." + std::to_string(::getpid()) + "." + std::to_string(seq);

    bool used_direct = false;
    int fd = open_direct_or_fallback(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644, &used_direct);
    if (fd < 0) {
        return Status::Err(ErrorCode::IoError, "Failed to open temporary .idt file for write");
    }

    st = pwrite_all_aligned(fd, hdr_buf.ptr, kSsdFileAlign, 0);
    if (st.ok()) {
        st = pwrite_striped_aligned(fd, snap.payload.ptr, aligned_payload_bytes, kSsdFileAlign);
    }
    close_direct_or_evict(fd, used_direct);

    if (!st.ok()) {
        ::unlink(tmp_path.c_str());
        return st;
    }

    if (::rename(tmp_path.c_str(), final_path.c_str()) != 0) {
        ::unlink(tmp_path.c_str());
        return Status::Err(ErrorCode::IoError, "Failed to atomically rename .idt file");
    }

    {
        std::lock_guard<std::mutex> lock(mu_);
        record_file_locked(snap.entry_hash, true, total_file_bytes, final_path, snap.prompt_len);
    }
    writes_total_.fetch_add(1, std::memory_order_relaxed);
    return Status::Ok();
}

Status SsdStore::read_leaf_tail(const Hash256& entry_hash,
                                RecurrentStateSnapshot* out_snap,
                                uint64_t* out_bytes_read,
                                double* out_elapsed_ms) {
    if (!enabled_) {
        return Status::Err(ErrorCode::Unsupported, "SSD store is not enabled");
    }
    if (out_snap == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "read_leaf_tail: out_snap is null");
    }

    auto t0 = std::chrono::steady_clock::now();
    std::string path = tail_path(entry_hash);

    bool used_direct = false;
    int fd = open_direct_or_fallback(path.c_str(), O_RDONLY | O_CLOEXEC, 0, &used_direct);
    if (fd < 0) {
        return Status::Err(ErrorCode::IoError, "Leaf tail .idt file not found");
    }

    thread_local ThreadLocalHeaderBuf tl_idt_hdr;
    uint8_t* hdr_ptr = tl_idt_hdr.get();
    if (hdr_ptr == nullptr) {
        close_direct_or_evict(fd, used_direct);
        return Status::Err(ErrorCode::OutOfMemory, "Failed to allocate 16 KiB header buffer");
    }
    Status st = pread_all_aligned(fd, hdr_ptr, kSsdFileAlign, 0);
    if (!st.ok()) {
        close_direct_or_evict(fd, used_direct);
        return st;
    }

    const auto* hdr = reinterpret_cast<const SsdLeafTailHeaderV2*>(hdr_ptr);
    if (!leaf_tail_header_ok(*hdr, build_fp_, identity_) ||
        hdr->payload_bytes == 0 ||
        std::memcmp(hdr->entry_hash, entry_hash.data(), 32) != 0) {
        close_direct_or_evict(fd, used_direct);
        return Status::Err(ErrorCode::FormatError, "SsdLeafTailHeaderV2 validation failed (cache miss)");
    }

    const uint64_t aligned_payload = hdr->payload_bytes;
    out_snap->payload.reset();
    out_snap->entry_hash     = entry_hash;
    out_snap->build_fp       = build_fp_;
    out_snap->prompt_len     = hdr->prompt_len;
    out_snap->family         = static_cast<ModelFamily>(hdr->model_family);
    out_snap->layout_version = hdr->layout_version;
    out_snap->num_sections   = hdr->num_sections;
    out_snap->sections       = {};
    for (uint32_t i = 0; i < hdr->num_sections; ++i) {
        out_snap->sections[i] = hdr->sections[i];
    }
    const uint32_t checksum_tag = hdr->reserved_u32;
    Hash256 stored_csum{};
    std::memcpy(stored_csum.data(), hdr->padding, 32);

    st = AlignedBuffer::allocate(aligned_payload, &out_snap->payload);
    if (!st.ok()) {
        close_direct_or_evict(fd, used_direct);
        return st;
    }

    st = pread_striped_aligned(fd, out_snap->payload.ptr, aligned_payload, kSsdFileAlign);
    close_direct_or_evict(fd, used_direct);
    if (!st.ok()) {
        out_snap->payload.reset();
        return st;
    }

    if (checksum_tag == kTailChecksumTag) {
        const Hash256 actual_csum = blake3_ssd_payload_checksum(out_snap->payload.ptr, aligned_payload);
        if (actual_csum != stored_csum) {
            out_snap->payload.reset();
            return Status::Err(ErrorCode::FormatError, "SsdLeafTail payload BLAKE3 checksum mismatch");
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    uint64_t ns = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
    uint64_t total_read = kSsdFileAlign + aligned_payload;

    hits_total_.fetch_add(1, std::memory_order_relaxed);
    read_bytes_total_.fetch_add(total_read, std::memory_order_relaxed);
    read_ns_total_.fetch_add(ns, std::memory_order_relaxed);

    {
        std::lock_guard<std::mutex> lock(mu_);
        touch_lru_locked(entry_hash);
    }

    if (out_bytes_read != nullptr) *out_bytes_read = total_read;
    if (out_elapsed_ms != nullptr) *out_elapsed_ms = static_cast<double>(ns) * 1e-6;
    return Status::Ok();
}

void SsdStore::touch_lru_locked(const Hash256& key) {
    auto it = entries_.find(key);
    if (it == entries_.end()) return;
    lru_list_.erase(it->second.second);
    lru_list_.push_front(key);
    it->second.second = lru_list_.begin();
}

Status SsdStore::pread_striped_aligned(int fd, void* dst, uint64_t aligned_bytes, uint64_t file_offset) {
    constexpr uint64_t kMinStripeBytes = 2ULL * 1024 * 1024; // 2 MiB per stripe
    if (workers_.empty() || g_in_ssd_worker || aligned_bytes <= kMinStripeBytes) {
        return pread_all_aligned(fd, dst, aligned_bytes, file_offset);
    }

    uint64_t raw_stripe = align_up(aligned_bytes / std::min<uint64_t>(16ULL, workers_.size() + 1ULL), kSsdFileAlign);
    uint64_t stripe_bytes = std::max<uint64_t>(kMinStripeBytes, raw_stripe);
    size_t num_stripes = static_cast<size_t>((aligned_bytes + stripe_bytes - 1ULL) / stripe_bytes);
    if (num_stripes <= 1) {
        return pread_all_aligned(fd, dst, aligned_bytes, file_offset);
    }

    auto* base = static_cast<uint8_t*>(dst);
    std::vector<Status> statuses(num_stripes);
    std::atomic<size_t> next_stripe{0};
    std::mutex done_mu;
    std::condition_variable done_cv;

    auto run_stripes = [&]() {
        while (true) {
            size_t idx = next_stripe.fetch_add(1, std::memory_order_relaxed);
            if (idx >= num_stripes) break;
            uint64_t off = static_cast<uint64_t>(idx) * stripe_bytes;
            uint64_t len = std::min<uint64_t>(stripe_bytes, aligned_bytes - off);
            statuses[idx] = pread_all_aligned(fd, base + off, len, file_offset + off);
        }
    };

    size_t helpers = std::min(workers_.size(), num_stripes - 1);
    size_t active_runners = helpers + 1;
    for (size_t i = 0; i < helpers; ++i) {
        enqueue_priority_read([&]() {
            run_stripes();
            std::lock_guard<std::mutex> lk(done_mu);
            if (--active_runners == 0) {
                done_cv.notify_all();
            }
        });
    }
    run_stripes();

    {
        std::unique_lock<std::mutex> lk(done_mu);
        --active_runners;
        done_cv.wait(lk, [&]() { return active_runners == 0; });
    }

    for (size_t i = 0; i < num_stripes; ++i) {
        if (!statuses[i].ok()) return statuses[i];
    }
    return Status::Ok();
}

Status SsdStore::pwrite_striped_aligned(int fd, const void* src, uint64_t aligned_bytes, uint64_t file_offset) {
    constexpr uint64_t kMinStripeBytes = 2ULL * 1024 * 1024;
    if (workers_.empty() || g_in_ssd_worker || aligned_bytes <= kMinStripeBytes) {
        return pwrite_all_aligned(fd, src, aligned_bytes, file_offset);
    }

    uint64_t raw_stripe = align_up(aligned_bytes / std::min<uint64_t>(16ULL, workers_.size() + 1ULL), kSsdFileAlign);
    uint64_t stripe_bytes = std::max<uint64_t>(kMinStripeBytes, raw_stripe);
    size_t num_stripes = static_cast<size_t>((aligned_bytes + stripe_bytes - 1ULL) / stripe_bytes);
    if (num_stripes <= 1) {
        return pwrite_all_aligned(fd, src, aligned_bytes, file_offset);
    }

    const auto* base = static_cast<const uint8_t*>(src);
    std::vector<Status> statuses(num_stripes);
    std::atomic<size_t> next_stripe{0};
    std::mutex done_mu;
    std::condition_variable done_cv;

    auto run_stripes = [&]() {
        while (true) {
            size_t idx = next_stripe.fetch_add(1, std::memory_order_relaxed);
            if (idx >= num_stripes) break;
            uint64_t off = static_cast<uint64_t>(idx) * stripe_bytes;
            uint64_t len = std::min<uint64_t>(stripe_bytes, aligned_bytes - off);
            statuses[idx] = pwrite_all_aligned(fd, base + off, len, file_offset + off);
        }
    };

    size_t helpers = std::min(workers_.size(), num_stripes - 1);
    size_t active_runners = helpers + 1;
    for (size_t i = 0; i < helpers; ++i) {
        enqueue_priority_read([&]() {
            run_stripes();
            std::lock_guard<std::mutex> lk(done_mu);
            if (--active_runners == 0) {
                done_cv.notify_all();
            }
        });
    }
    run_stripes();

    {
        std::unique_lock<std::mutex> lk(done_mu);
        --active_runners;
        done_cv.wait(lk, [&]() { return active_runners == 0; });
    }

    for (size_t i = 0; i < num_stripes; ++i) {
        if (!statuses[i].ok()) return statuses[i];
    }
    return Status::Ok();
}

void SsdStore::record_file_locked(const Hash256& key, bool is_tail, uint64_t file_bytes,
                                  const std::string& path, uint32_t prompt_len) {
    pending_writes_.erase(key);
    auto it = entries_.find(key);
    if (it != entries_.end()) {
        uint64_t old_bytes = it->second.first.file_bytes;
        if (current_bytes_.load(std::memory_order_relaxed) >= old_bytes) {
            current_bytes_.fetch_sub(old_bytes, std::memory_order_relaxed);
        }
        lru_list_.erase(it->second.second);
        entries_.erase(it);
    }
    lru_list_.push_front(key);
    DiskEntry de{key, is_tail, prompt_len, file_bytes, path};
    entries_.emplace(key, std::make_pair(std::move(de), lru_list_.begin()));
    current_bytes_.fetch_add(file_bytes, std::memory_order_relaxed);
}

void SsdStore::evict_to_quota_locked(uint64_t incoming_bytes) {
    if (max_bytes_ == 0) return;
    while (!lru_list_.empty() &&
           (current_bytes_.load(std::memory_order_relaxed) + incoming_bytes) > max_bytes_) {
        Hash256 victim = lru_list_.back();
        lru_list_.pop_back();
        auto it = entries_.find(victim);
        if (it != entries_.end()) {
            ::unlink(it->second.first.path.c_str());
            uint64_t fbytes = it->second.first.file_bytes;
            uint64_t cur = current_bytes_.load(std::memory_order_relaxed);
            current_bytes_.store((cur >= fbytes) ? (cur - fbytes) : 0ULL, std::memory_order_relaxed);
            entries_.erase(it);
            evictions_total_.fetch_add(1, std::memory_order_relaxed);
        }
    }
}

} // namespace stator::cache
