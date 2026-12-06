// tests/property/prop_format_oom.cpp — deterministic randomized property tests (prop_runner.hpp) for
//   1. bundle header / tensor-table fuzzing against an INDEPENDENT 128-bit-arithmetic oracle:
//      decode_bundle_header, peek_bundle_info and BundleMmap::load accept iff every invariant holds, never
//      crash on uint64 wraparound / UINT64_MAX boundary values / corrupted magic+version / truncated files,
//      and every accepted tensor view is byte-exact with the file contents;
//   2. wired + unwired load integrity across random slab sizes (crossing the 16 MiB bounce boundary, non-4 KiB
//      aligned tails of the bounce chunk, empty unwired slabs, mixed wired+unwired tensors, O_DIRECT vs
//      buffered, host vs device residency, demand-mapped wired slabs, XXH64 verification);
//   3. OOM budget arithmetic (/proc/meminfo parsing, 10/15 GiB floors, UINT64_MAX inputs), MemoryArena
//      allocation/alignment/overlap invariants, and CudaDevice allocation accounting.
//
// Reproduce a failure with the printed `STATOR_PROP_SEED=<seed> STATOR_PROP_TRIALS=<n>`.

#include "prop_runner.hpp"

#include "cuda/cuda_internal.hpp"
#include "format/bundle_mmap.hpp"
#include "format/hash.hpp"
#include "format/json_meta.hpp"
#include "stator/cuda_ctx.hpp"
#include "stator/format.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

using namespace stator;
using prop::Rng;

namespace {

using u128 = unsigned __int128;

constexpr uint64_t kGiB = 1ULL << 30;

std::string                 g_scratch;
std::unique_ptr<CudaDevice> g_dev;
std::unique_ptr<CudaStream> g_stream;
uint64_t                    g_skipped_unmodeled = 0;

// -------------------------------------------------------------------------------------------------
// Bundle builder / file helpers
// -------------------------------------------------------------------------------------------------
constexpr uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1) & ~(a - 1); }
bool in_range(uint64_t off, uint64_t len, uint64_t limit) { return static_cast<u128>(off) + len <= limit; }

struct Bundle {
    StatorHeader                  hdr{};
    std::vector<StatorTensorDesc> descs;
    std::string                   json;
    std::vector<uint8_t>          wired;
    std::vector<uint8_t>          unwired;
};

StatorTensorDesc make_desc(const std::string& name, uint64_t off, uint64_t len, uint32_t flags = 0,
                           uint64_t aux_off = 0, uint64_t aux_len = 0) {
    StatorTensorDesc d{};
    std::snprintf(d.name, sizeof(d.name), "%s", name.c_str());
    d.dtype        = static_cast<uint16_t>(DType::BF16);
    d.ndim         = 1;
    d.shape[0]     = len / 2;
    d.data_offset  = off;
    d.byte_length  = len;
    d.aux_offset   = aux_off;
    d.aux_bytes    = aux_len;
    d.scalar_scale = 1.0f;
    d.tensor_flags = flags;
    return d;
}

void layout_bundle(Bundle& b, const char (&magic)[8]) {
    StatorHeader& h = b.hdr;
    std::memcpy(h.magic, magic, sizeof(h.magic));
    h.header_size      = 4096;
    h.tensor_desc_size = 256;
    h.num_tensors      = static_cast<uint32_t>(b.descs.size());
    h.table_offset     = 4096;
    h.table_bytes      = b.descs.size() * sizeof(StatorTensorDesc);
    h.json_meta_offset = b.json.empty() ? 0 : h.table_offset + h.table_bytes;
    h.json_meta_bytes  = b.json.size();
    h.data_offset      = align_up(h.table_offset + h.table_bytes + b.json.size(), kPageAlign);
    const size_t wmin  = b.wired.size() > 1 ? b.wired.size() : 1;
    b.wired.resize(align_up(wmin, kPageAlign), 0);
    h.data_bytes = b.wired.size();
    if (!b.unwired.empty()) {
        b.unwired.resize(align_up(b.unwired.size(), kPageAlign), 0);
        h.unwired_data_offset = h.data_offset + h.data_bytes;
        h.unwired_data_bytes  = b.unwired.size();
        h.total_file_bytes    = h.unwired_data_offset + h.unwired_data_bytes;
    } else {
        h.total_file_bytes = h.data_offset + h.data_bytes;
    }
}

std::vector<uint8_t> render_file(const Bundle& b) {
    std::vector<uint8_t> file(static_cast<size_t>(b.hdr.total_file_bytes), 0);
    std::memcpy(file.data(), &b.hdr, sizeof(StatorHeader));
    if (!b.descs.empty()) {
        std::memcpy(file.data() + b.hdr.table_offset, b.descs.data(), b.descs.size() * sizeof(StatorTensorDesc));
    }
    if (!b.json.empty()) std::memcpy(file.data() + b.hdr.json_meta_offset, b.json.data(), b.json.size());
    std::memcpy(file.data() + b.hdr.data_offset, b.wired.data(), b.wired.size());
    if (!b.unwired.empty()) std::memcpy(file.data() + b.hdr.unwired_data_offset, b.unwired.data(), b.unwired.size());
    return file;
}

bool write_file(const std::string& path, const std::vector<uint8_t>& bytes) {
    std::ofstream os(path, std::ios::binary | std::ios::trunc);
    if (!os) return false;
    os.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    return static_cast<bool>(os);
}

std::vector<uint8_t> fetch(const BufferView& v) {
    std::vector<uint8_t> out(static_cast<size_t>(v.size));
    if (v.host_ptr != nullptr) {
        std::memcpy(out.data(), v.host_ptr, out.size());
    } else if (g_stream && g_stream->copy_d2h_async(out.data(), v, v.size).ok() && g_stream->synchronize().ok()) {
        // device-resident view read back through the shared stream
    } else {
        out.clear();  // signals failure to the caller via a size mismatch
    }
    return out;
}

const char* kJsonV2 =
    R"({"schema":"stator.bundle/v2","family":"qwen4","family_config_version":1,)"
    R"("tokenizer":{"kind":"qwen4_tiktoken","vocab_size":248320}})";

// =================================================================================================
// Property 1: header / tensor-table fuzzing vs. an independent oracle
// =================================================================================================
struct BaseInfo {
    Bundle   bundle;
    uint64_t json_off   = 0;
    uint64_t json_bytes = 0;
    uint64_t file_size  = 0;
};

// Base v2: wired 32 KiB {"w" [0,4096) aux [4096,+128), "m" tensor MTP flag}, unwired 32 KiB {"u"}.
// Base v1: wired 32 KiB {"w", "u" at 8192}, no unwired slab. Both have exactly 2 tensors.
const BaseInfo& base_info(bool v2) {
    static BaseInfo infos[2];
    static bool     built[2] = {false, false};
    const int       k = v2 ? 1 : 0;
    if (!built[k]) {
        BaseInfo& bi = infos[k];
        Bundle&   b  = bi.bundle;
        Rng       r(0xBA5EBA5EULL + static_cast<uint64_t>(k));
        b.wired   = r.bytes(32768);
        b.descs.push_back(make_desc("w", 0, 4096, 0, 4096, 128));
        if (v2) {
            b.hdr.format_version = kFormatVersionV2;
            b.hdr.model_family   = static_cast<uint16_t>(ModelFamily::Qwen4);
            b.hdr.tokenizer_kind = static_cast<uint8_t>(TokenizerKind::Qwen4Tiktoken);
            b.unwired = r.bytes(32768);
            b.descs.push_back(make_desc("u", 0, 8192, kTensorUnwired));
            b.json = kJsonV2;
        } else {
            b.hdr.format_version = kFormatVersionV1;
            b.descs.push_back(make_desc("u", 8192, 8192));
            b.json = R"({"legacy":"v1 meta"})";
        }
        for (size_t i = 0; i < 32; ++i) b.hdr.model_fp_blake3[i] = static_cast<uint8_t>(0x30 + i);
        layout_bundle(b, kStatorMagic);
        bi.json_off   = b.hdr.json_meta_offset;
        bi.json_bytes = b.hdr.json_meta_bytes;
        bi.file_size  = b.hdr.total_file_bytes;
        built[k]      = true;
    }
    return infos[k];
}

struct HdrCase {
    bool     base_v2      = true;
    uint32_t version      = 2;
    uint32_t magic_kind   = 0;  // 0 STATOR01, 1 DYNAMO01, 2/3 corrupted
    uint32_t header_size  = 4096;
    uint32_t desc_size    = 256;
    uint16_t family       = 0;
    uint8_t  tok          = 0;
    uint8_t  rsv          = 0;
    uint32_t num_tensors  = 2;
    uint64_t table_off = 0, table_bytes = 0, json_off = 0, json_bytes = 0;
    uint64_t data_off = 0, data_bytes = 0, total = 0, un_off = 0, un_bytes = 0;
    uint64_t file_size    = 0;
    struct T { uint64_t off = 0, len = 0, aux_off = 0, aux_len = 0; uint32_t flags = 0; } t[2];
};

HdrCase base_case(bool v2) {
    const BaseInfo& bi = base_info(v2);
    const StatorHeader& h = bi.bundle.hdr;
    HdrCase c;
    c.base_v2     = v2;
    c.version     = h.format_version;
    c.family      = h.model_family;
    c.tok         = h.tokenizer_kind;
    c.num_tensors = h.num_tensors;
    c.table_off   = h.table_offset;
    c.table_bytes = h.table_bytes;
    c.json_off    = h.json_meta_offset;
    c.json_bytes  = h.json_meta_bytes;
    c.data_off    = h.data_offset;
    c.data_bytes  = h.data_bytes;
    c.total       = h.total_file_bytes;
    c.un_off      = h.unwired_data_offset;
    c.un_bytes    = h.unwired_data_bytes;
    c.file_size   = bi.file_size;
    for (size_t i = 0; i < 2; ++i) {
        const StatorTensorDesc& d = bi.bundle.descs[i];
        c.t[i].off     = d.data_offset;
        c.t[i].len     = d.byte_length;
        c.t[i].aux_off = d.aux_offset;
        c.t[i].aux_len = d.aux_bytes;
        c.t[i].flags   = d.tensor_flags;
    }
    return c;
}

StatorHeader make_header(const HdrCase& c) {
    StatorHeader h = base_info(c.base_v2).bundle.hdr;
    switch (c.magic_kind) {
        case 0:  std::memcpy(h.magic, kStatorMagic, 8); break;
        case 1:  std::memcpy(h.magic, kDynamoMagic, 8); break;
        case 2:  std::memcpy(h.magic, kStatorMagic, 8); h.magic[0] = static_cast<char>(h.magic[0] ^ 0x20); break;
        default: std::memcpy(h.magic, kDynamoMagic, 8); h.magic[7] = '2'; break;
    }
    h.format_version      = c.version;
    h.header_size         = c.header_size;
    h.tensor_desc_size    = c.desc_size;
    h.model_family        = c.family;
    h.tokenizer_kind      = c.tok;
    h.v2_reserved[3]      = c.rsv;
    h.num_tensors         = c.num_tensors;
    h.table_offset        = c.table_off;
    h.table_bytes         = c.table_bytes;
    h.json_meta_offset    = c.json_off;
    h.json_meta_bytes     = c.json_bytes;
    h.data_offset         = c.data_off;
    h.data_bytes          = c.data_bytes;
    h.total_file_bytes    = c.total;
    h.unwired_data_offset = c.un_off;
    h.unwired_data_bytes  = c.un_bytes;
    return h;
}

std::vector<uint8_t> render_case(const HdrCase& c) {
    const BaseInfo& bi = base_info(c.base_v2);
    std::vector<uint8_t> file = render_file(bi.bundle);
    const StatorHeader h = make_header(c);
    std::memcpy(file.data(), &h, sizeof(h));
    for (size_t i = 0; i < 2; ++i) {  // the table is ALWAYS written at the base location (4096)
        StatorTensorDesc d = bi.bundle.descs[i];
        d.data_offset = c.t[i].off;
        d.byte_length = c.t[i].len;
        d.aux_offset  = c.t[i].aux_off;
        d.aux_bytes   = c.t[i].aux_len;
        d.tensor_flags = c.t[i].flags;
        std::memcpy(file.data() + 4096 + i * sizeof(StatorTensorDesc), &d, sizeof(d));
    }
    if (c.file_size < file.size()) file.resize(static_cast<size_t>(c.file_size));
    return file;
}

// ---- the oracle: 128-bit arithmetic, rules restated from the format spec (NOT from the implementation) ----
bool json_valid_v2(const HdrCase& c) {
    const BaseInfo& bi = base_info(c.base_v2);
    return c.base_v2 && c.json_off == bi.json_off && c.json_bytes == bi.json_bytes && c.family == 2;
}

bool oracle_decode(const HdrCase& c) {
    if (c.magic_kind > 1) return false;
    if (c.header_size != 4096 || c.desc_size != 256) return false;
    if (c.data_off % 16384 != 0) return false;
    if (!in_range(c.data_off, c.data_bytes, c.total)) return false;
    if (c.version == 1) return true;
    if (c.version != 2) return false;
    if (c.family == 0 || c.tok == 0) return false;
    if (c.data_bytes % 16384 != 0) return false;
    if (c.rsv != 0) return false;
    if (c.un_bytes != 0) {
        if (c.un_off % 16384 != 0 || c.un_bytes % 16384 != 0) return false;
        if (static_cast<u128>(c.un_off) < static_cast<u128>(c.data_off) + c.data_bytes) return false;
        if (!in_range(c.un_off, c.un_bytes, c.total)) return false;
    } else if (c.un_off != 0) {
        return false;
    }
    return true;
}

bool oracle_peek(const HdrCase& c, bool backend) {
    if (c.file_size < 4096) return false;
    if (!oracle_decode(c)) return false;
    if (c.total > c.file_size) return false;
    if (c.data_bytes % 16384 != 0) return false;
    if (c.json_bytes > 0 && (c.json_off < 4096 || !in_range(c.json_off, c.json_bytes, c.data_off))) return false;
    if (static_cast<u128>(c.num_tensors) * 256 != c.table_bytes) return false;
    if (c.table_off < 4096 || !in_range(c.table_off, c.table_bytes, c.data_off)) return false;
    if (c.version == 2 && (!backend || !json_valid_v2(c))) return false;
    return true;
}

bool oracle_tensors(const HdrCase& c) {
    const bool     v2       = (c.version == 2);
    const uint64_t un_bytes = v2 ? c.un_bytes : 0;
    for (uint32_t i = 0; i < c.num_tensors && i < 2; ++i) {
        const HdrCase::T& t = c.t[i];
        const uint32_t fl = v2 ? t.flags : 0;
        if (v2 && (fl & ~3u) != 0) return false;
        const bool unw = (fl & 1u) != 0;
        if (unw && un_bytes == 0) return false;
        const uint64_t slab = unw ? un_bytes : c.data_bytes;
        if (t.len > 0 && (t.off % 128 != 0 || !in_range(t.off, t.len, slab))) return false;
        if (t.aux_len > 0 && ((v2 && t.aux_off % 128 != 0) || !in_range(t.aux_off, t.aux_len, slab))) return false;
    }
    return true;
}

// Cases whose outcome depends on bytes the generator cannot predict (a JSON range or table relocated to other
// in-bounds bytes) are not modeled: the property skips them (a shrink step landing there "passes").
bool modeled(const HdrCase& c) {
    const BaseInfo& bi = base_info(c.base_v2);
    if (c.version == 2 && c.json_bytes > 0 && c.json_off >= 4096 && in_range(c.json_off, c.json_bytes, c.data_off) &&
        (c.json_off != bi.json_off || c.json_bytes != bi.json_bytes)) {
        return false;
    }
    if (c.num_tensors > 0 && static_cast<u128>(c.num_tensors) * 256 == c.table_bytes && c.table_off >= 4096 &&
        in_range(c.table_off, c.table_bytes, c.data_off) && (c.table_off != 4096 || c.num_tensors > 2)) {
        return false;
    }
    return true;
}

uint64_t mutate_u64(Rng& r, uint64_t cur) {
    switch (r.below(6)) {
        case 0: return prop::edge_u64(r);
        case 1: return cur + 16384 * r.below(4);
        case 2: return cur - 16384 * r.below(4);
        case 3: return cur ^ (1ULL << r.below(64));
        case 4: return cur + r.below(256) - 128;
        default: {
            const uint64_t m = cur + 100000;  // may wrap to 0 for cur near UINT64_MAX
            return m != 0 ? r.next_u64() % m : 0;
        }
    }
}

HdrCase gen_hdr_case(Rng& r) {
    HdrCase c = base_case(r.chance(1, 2));
    const uint64_t nmut = r.below(100) < 12 ? 0 : 1 + r.below(3);
    for (uint64_t i = 0; i < nmut; ++i) {
        const size_t ti = static_cast<size_t>(r.below(2));
        switch (r.below(24)) {
            case 0:  c.version = static_cast<uint32_t>(r.pick(std::vector<uint64_t>{0, 1, 2, 3, 0xFFFFFFFFULL, 256})); break;
            case 1:  c.magic_kind = static_cast<uint32_t>(r.below(4)); break;
            case 2:  c.header_size = static_cast<uint32_t>(mutate_u64(r, c.header_size)); break;
            case 3:  c.desc_size = static_cast<uint32_t>(mutate_u64(r, c.desc_size)); break;
            case 4:  c.data_off = mutate_u64(r, c.data_off); break;
            case 5:  c.data_bytes = mutate_u64(r, c.data_bytes); break;
            case 6:  c.total = mutate_u64(r, c.total); break;
            case 7:  c.un_off = mutate_u64(r, c.un_off); break;
            case 8:  c.un_bytes = mutate_u64(r, c.un_bytes); break;
            case 9:  c.json_off = mutate_u64(r, c.json_off); break;
            case 10: c.json_bytes = mutate_u64(r, c.json_bytes); break;
            case 11: c.table_off = mutate_u64(r, c.table_off); break;
            case 12: c.table_bytes = mutate_u64(r, c.table_bytes); break;
            case 13: c.num_tensors = static_cast<uint32_t>(r.chance(2, 3) ? r.below(5) : prop::edge_u64(r)); break;
            case 14: c.t[ti].off = mutate_u64(r, c.t[ti].off); break;
            case 15: c.t[ti].len = mutate_u64(r, c.t[ti].len); break;
            case 16: c.t[ti].aux_off = mutate_u64(r, c.t[ti].aux_off); break;
            case 17: c.t[ti].aux_len = mutate_u64(r, c.t[ti].aux_len); break;
            case 18: c.t[ti].flags = static_cast<uint32_t>(r.chance(1, 2) ? r.below(8) : r.next_u64()); break;
            case 19: c.family = static_cast<uint16_t>(r.pick(std::vector<uint64_t>{0, 1, 2, 3, 0xBEEF})); break;
            case 20: c.tok = static_cast<uint8_t>(r.pick(std::vector<uint64_t>{0, 1, 2, 3, 0x7F})); break;
            case 21: c.rsv = static_cast<uint8_t>(r.below(3)); break;
            case 22: c.file_size = r.chance(1, 2) ? r.below(c.file_size + 1) : c.file_size - r.below(5) * 4096; break;
            default: c.table_bytes = static_cast<uint64_t>(c.num_tensors) * 256; break;  // restore consistency
        }
        if (c.file_size > base_info(c.base_v2).file_size) c.file_size = base_info(c.base_v2).file_size;  // wrap guard
    }
    return c;
}

std::string show_hdr_case(const HdrCase& c) {
    char buf[1400];
    std::snprintf(buf, sizeof(buf),
                  "base_v2=%d version=%u magic_kind=%u hdr_size=%u desc_size=%u family=%u tok=%u rsv=%u n=%u\n"
                  "    table(off=%s bytes=%s) json(off=%s bytes=%s) data(off=%s bytes=%s) total=%s\n"
                  "    unwired(off=%s bytes=%s) file_size=%s\n"
                  "    t0(off=%s len=%s aux=%s+%s flags=%x) t1(off=%s len=%s aux=%s+%s flags=%x)",
                  c.base_v2 ? 1 : 0, c.version, c.magic_kind, c.header_size, c.desc_size, c.family, c.tok, c.rsv,
                  c.num_tensors, prop::hex64(c.table_off).c_str(), prop::hex64(c.table_bytes).c_str(),
                  prop::hex64(c.json_off).c_str(), prop::hex64(c.json_bytes).c_str(), prop::hex64(c.data_off).c_str(),
                  prop::hex64(c.data_bytes).c_str(), prop::hex64(c.total).c_str(), prop::hex64(c.un_off).c_str(),
                  prop::hex64(c.un_bytes).c_str(), prop::hex64(c.file_size).c_str(), prop::hex64(c.t[0].off).c_str(),
                  prop::hex64(c.t[0].len).c_str(), prop::hex64(c.t[0].aux_off).c_str(),
                  prop::hex64(c.t[0].aux_len).c_str(), c.t[0].flags, prop::hex64(c.t[1].off).c_str(),
                  prop::hex64(c.t[1].len).c_str(), prop::hex64(c.t[1].aux_off).c_str(),
                  prop::hex64(c.t[1].aux_len).c_str(), c.t[1].flags);
    return buf;
}

// Simplification candidates: reset one field group back to the base value.
std::vector<HdrCase> shrink_hdr_case(const HdrCase& c) {
    const HdrCase b = base_case(c.base_v2);
    std::vector<HdrCase> out;
    auto add = [&](auto&& edit) {
        HdrCase n = c;
        edit(n);
        out.push_back(n);
    };
    add([&](HdrCase& n) { n.version = b.version; });
    add([&](HdrCase& n) { n.magic_kind = 0; });
    add([&](HdrCase& n) { n.header_size = b.header_size; n.desc_size = b.desc_size; });
    add([&](HdrCase& n) { n.data_off = b.data_off; });
    add([&](HdrCase& n) { n.data_bytes = b.data_bytes; });
    add([&](HdrCase& n) { n.total = b.total; });
    add([&](HdrCase& n) { n.un_off = b.un_off; n.un_bytes = b.un_bytes; });
    add([&](HdrCase& n) { n.json_off = b.json_off; n.json_bytes = b.json_bytes; });
    add([&](HdrCase& n) { n.table_off = b.table_off; n.table_bytes = b.table_bytes; n.num_tensors = b.num_tensors; });
    add([&](HdrCase& n) { n.t[0] = b.t[0]; });
    add([&](HdrCase& n) { n.t[1] = b.t[1]; });
    add([&](HdrCase& n) { n.family = b.family; n.tok = b.tok; n.rsv = 0; });
    add([&](HdrCase& n) { n.file_size = b.file_size; });
    return out;
}

uint64_t g_hdr_accept = 0, g_hdr_reject = 0;

bool prop_header_case(const HdrCase& c, std::string* why) {
    if (!modeled(c)) {
        ++g_skipped_unmodeled;
        return true;
    }
    const bool backend = format::json_meta_backend_available();
    auto fail = [&](const char* what, bool expected, bool got) {
        *why = std::string(what) + ": expected " + (expected ? "ACCEPT" : "REJECT") + ", implementation " +
               (got ? "ACCEPTED" : "REJECTED");
        return false;
    };

    // (a) pure header decode
    BundleInfo bi{};
    const Status dec = decode_bundle_header(make_header(c), &bi);
    if (dec.ok() != oracle_decode(c)) return fail("decode_bundle_header", oracle_decode(c), dec.ok());

    // (b) file-level peek + load
    const std::vector<uint8_t> file = render_case(c);
    const std::string path = g_scratch + "/hdr_case.bundle";
    if (!write_file(path, file)) {
        *why = "cannot write scratch file";
        return false;
    }
    BundleInfo pi{};
    const Status peek = peek_bundle_info(path, &pi);
    const bool exp_peek = oracle_peek(c, backend);
    if (peek.ok() != exp_peek) return fail(("peek_bundle_info [" + peek.message + "]").c_str(), exp_peek, peek.ok());

    std::unique_ptr<BundleMmap> m;
    BundleLoadOptions opts{};
    opts.allow_direct_io = (c.total & 1) != 0;  // exercise both read paths pseudo-randomly
    const Status ld = BundleMmap::load(path, nullptr, opts, &m);
    const bool exp_load = exp_peek && oracle_tensors(c);
    if (ld.ok() != exp_load) return fail(("BundleMmap::load [" + ld.message + "]").c_str(), exp_load, ld.ok());
    (exp_load ? g_hdr_accept : g_hdr_reject)++;
    if (!ld.ok()) {
        if (m != nullptr) {
            *why = "failed load left a bundle behind";
            return false;
        }
        return true;
    }

    // (c) accepted: slab geometry and every tensor view are byte-exact with the file.
    if (m->wired_mapped_bytes() != c.data_bytes || m->unwired_mapped_bytes() != (c.version == 2 ? c.un_bytes : 0)) {
        *why = "slab sizes differ from the header";
        return false;
    }
    const bool v2 = (c.version == 2);
    for (uint32_t i = 0; i < c.num_tensors; ++i) {
        const TensorEntry* te = m->find_tensor(i == 0 ? "w" : "u");
        if (te == nullptr) {
            *why = "tensor missing after accept";
            return false;
        }
        const uint32_t fl = v2 ? c.t[i].flags : 0;
        const uint64_t slab_off = (fl & 1u) ? c.un_off : c.data_off;
        if (te->unwired != ((fl & 1u) != 0)) {
            *why = "unwired flag mismatch";
            return false;
        }
        if (c.t[i].len > 0) {
            const std::vector<uint8_t> got = fetch(te->data);
            if (got.size() != c.t[i].len ||
                std::memcmp(got.data(), file.data() + slab_off + c.t[i].off, got.size()) != 0) {
                *why = "tensor payload differs from the file";
                return false;
            }
        }
        if (c.t[i].aux_len > 0) {
            const std::vector<uint8_t> got = fetch(te->aux);
            if (got.size() != c.t[i].aux_len ||
                std::memcmp(got.data(), file.data() + slab_off + c.t[i].aux_off, got.size()) != 0) {
                *why = "tensor aux differs from the file";
                return false;
            }
        }
    }
    return true;
}

bool run_header_fuzz(const prop::Config& cfg) {
    const bool ok = prop::check<HdrCase>(
        "format.header_fuzz (decode / peek / load vs 128-bit oracle)", cfg, gen_hdr_case, prop_header_case,
        shrink_hdr_case, show_hdr_case);
    std::printf("  header fuzz: %llu accepted, %llu rejected, %llu unmodeled-skipped\n",
                static_cast<unsigned long long>(g_hdr_accept), static_cast<unsigned long long>(g_hdr_reject),
                static_cast<unsigned long long>(g_skipped_unmodeled));
    std::filesystem::remove(g_scratch + "/hdr_case.bundle");
    return ok;
}

// =================================================================================================
// Property 2: wired / unwired load integrity
// =================================================================================================
struct IntCase {
    uint64_t seed        = 1;
    bool     v2          = true;
    bool     dynamo      = false;  // DYNAMO01 vs STATOR01 magic
    uint64_t wired_len   = 16384;
    uint64_t unwired_len = 0;
    uint32_t n_wired     = 1;
    uint32_t n_unwired   = 0;
    uint64_t bounce      = kWiredBounceBytes;
    bool     direct      = true;
    bool     use_dev     = false;
    bool     wire_on_start = true;
    bool     prefault    = false;
    bool     verify_sums = false;
    bool     corrupt_sum = false;
};

uint64_t pick_slab_len(Rng& r, uint64_t max_units) {
    switch (r.below(4)) {
        case 0:  return 16384 * (1 + r.below(3));                       // tiny
        case 1:  return 16384 * (1 + prop::log_uniform_u64(r, max_units));
        case 2:  return 16384 * std::max<uint64_t>(1, prop::edge_u64(r) % (max_units + 1));
        default: return 16384 * (1 + r.below(max_units));
    }
}

IntCase gen_int_case(Rng& r) {
    IntCase c;
    c.seed        = r.next_u64();
    c.v2          = r.chance(2, 3);
    c.dynamo      = r.chance(1, 2);
    c.wired_len   = pick_slab_len(r, 192);  // up to ~3 MiB
    c.unwired_len = (c.v2 && r.chance(2, 3)) ? pick_slab_len(r, 96) : 0;
    c.n_wired     = static_cast<uint32_t>(r.below(7));
    c.n_unwired   = c.unwired_len ? static_cast<uint32_t>(r.below(4)) : 0;
    const std::vector<uint64_t> bounces = {4096, 8192, 12288, 16384, 4096 * 5, 65536, 1 << 20, kWiredBounceBytes,
                                           kWiredBounceBytes + 7, 1, 4095, UINT64_MAX};
    c.bounce      = r.chance(1, 4) ? prop::edge_u64(r) : r.pick(bounces);
    c.direct      = r.chance(2, 3);
    c.use_dev     = g_dev != nullptr && r.chance(1, 2);
    c.wire_on_start = r.chance(5, 6);
    c.prefault    = r.chance(1, 4);
    c.verify_sums = r.chance(1, 2);
    c.corrupt_sum = c.verify_sums && r.chance(1, 4);
    return c;
}

std::string show_int_case(const IntCase& c) {
    char buf[512];
    std::snprintf(buf, sizeof(buf),
                  "seed=%llu v2=%d dynamo=%d wired=%llu unwired=%llu tensors=%u+%u bounce=%llu direct=%d dev=%d "
                  "wire_on_start=%d prefault=%d verify=%d corrupt=%d",
                  static_cast<unsigned long long>(c.seed), c.v2, c.dynamo, static_cast<unsigned long long>(c.wired_len),
                  static_cast<unsigned long long>(c.unwired_len), c.n_wired, c.n_unwired,
                  static_cast<unsigned long long>(c.bounce), c.direct, c.use_dev, c.wire_on_start, c.prefault,
                  c.verify_sums, c.corrupt_sum);
    return buf;
}

std::vector<IntCase> shrink_int_case(const IntCase& c) {
    std::vector<IntCase> out;
    auto add = [&](auto&& edit) {
        IntCase n = c;
        edit(n);
        out.push_back(n);
    };
    if (c.wired_len > 16384) add([](IntCase& n) { n.wired_len = std::max<uint64_t>(16384, prop::align_up_u64(n.wired_len / 2, 16384)); });
    if (c.unwired_len > 0) add([](IntCase& n) { n.unwired_len = 0; n.n_unwired = 0; });
    if (c.n_wired > 0) add([](IntCase& n) { n.n_wired = 0; });
    if (c.n_wired > 1) add([](IntCase& n) { n.n_wired /= 2; });
    if (c.n_unwired > 0) add([](IntCase& n) { n.n_unwired = 0; });
    if (c.use_dev) add([](IntCase& n) { n.use_dev = false; });
    if (c.direct) add([](IntCase& n) { n.direct = false; });
    if (c.bounce != 4096) add([](IntCase& n) { n.bounce = 4096; });
    if (c.corrupt_sum) add([](IntCase& n) { n.corrupt_sum = false; });
    if (c.verify_sums) add([](IntCase& n) { n.verify_sums = false; n.corrupt_sum = false; });
    if (c.prefault) add([](IntCase& n) { n.prefault = false; });
    if (!c.wire_on_start) add([](IntCase& n) { n.wire_on_start = true; });
    return out;
}

// Random, 128 B-aligned, non-overlapping (data, optional aux) placements inside a slab of `slab_len` bytes.
struct Seg { uint64_t off, len, aux_off, aux_len; };
std::vector<Seg> place_segments(Rng& r, uint64_t slab_len, uint32_t count) {
    std::vector<Seg> out;
    uint64_t cursor = 0;
    for (uint32_t i = 0; i < count; ++i) {
        Seg s{0, 0, 0, 0};
        const uint64_t left = slab_len > cursor ? slab_len - cursor : 0;
        if (left < 256) break;
        const uint64_t gap = 128 * r.below(std::min<uint64_t>(8, left / 128));
        s.off = cursor + gap;
        const uint64_t room = slab_len - s.off;
        s.len = r.chance(1, 8) ? 0 : 1 + prop::log_uniform_u64(r, std::max<uint64_t>(1, room / (count - i + 1)) - 1);
        cursor = align_up(s.off + s.len, 128);
        if (cursor < slab_len && r.chance(1, 2)) {
            const uint64_t room2 = slab_len - cursor;
            s.aux_off = cursor;
            s.aux_len = 1 + prop::log_uniform_u64(r, std::max<uint64_t>(1, std::min<uint64_t>(room2, 4096)) - 1);
            cursor = align_up(s.aux_off + s.aux_len, 128);
        }
        out.push_back(s);
    }
    return out;
}

bool prop_integrity_case(const IntCase& c, std::string* why) {
    const bool backend = format::json_meta_backend_available();
    if (c.v2 && !backend) {
        ++g_skipped_unmodeled;  // v2 loads need simdjson; exercised only where it is linked
        return true;
    }
    Rng r(c.seed);
    Bundle b;
    b.wired.resize(static_cast<size_t>(c.wired_len));
    r.fill(b.wired.data(), b.wired.size());
    if (c.v2) {
        b.hdr.format_version = kFormatVersionV2;
        b.hdr.model_family   = static_cast<uint16_t>(ModelFamily::Qwen4);
        b.hdr.tokenizer_kind = static_cast<uint8_t>(TokenizerKind::Qwen4Tiktoken);
        b.json               = kJsonV2;
        b.unwired.resize(static_cast<size_t>(c.unwired_len));
        r.fill(b.unwired.data(), b.unwired.size());
    } else {
        b.hdr.format_version = kFormatVersionV1;
        b.json               = "{}";
    }
    for (size_t i = 0; i < 32; ++i) b.hdr.model_fp_blake3[i] = static_cast<uint8_t>(i + 1);

    std::vector<std::pair<std::string, Seg>> segs;  // names for lookup
    for (const Seg& s : place_segments(r, c.wired_len, c.n_wired)) {
        const std::string name = "w" + std::to_string(segs.size());
        b.descs.push_back(make_desc(name, s.off, s.len, 0, s.aux_off, s.aux_len));
        segs.emplace_back(name, s);
    }
    const size_t n_wired_placed = segs.size();
    if (c.v2 && c.unwired_len > 0) {
        for (const Seg& s : place_segments(r, c.unwired_len, c.n_unwired)) {
            const std::string name = "u" + std::to_string(segs.size());
            b.descs.push_back(make_desc(name, s.off, s.len, kTensorUnwired, s.aux_off, s.aux_len));
            segs.emplace_back(name, s);
        }
    }
    // XXH64 of every payload (checked only when verify_sums).
    bool corrupted_any = false;
    for (size_t i = 0; i < b.descs.size(); ++i) {
        const bool unw = (b.descs[i].tensor_flags & kTensorUnwired) != 0;
        const std::vector<uint8_t>& slab = unw ? b.unwired : b.wired;
        const Seg& s = segs[i].second;
        b.descs[i].checksum_xxh64 = s.len ? format::xxh64_hash(slab.data() + s.off, static_cast<size_t>(s.len)) : 0;
        if (c.corrupt_sum && !corrupted_any && s.len > 0) {
            uint64_t bad = b.descs[i].checksum_xxh64 ^ 0x5555AAAA5555AAAAULL;
            b.descs[i].checksum_xxh64 = bad != 0 ? bad : 1;
            corrupted_any = true;
        }
    }
    layout_bundle(b, c.dynamo ? kDynamoMagic : kStatorMagic);
    const std::vector<uint8_t> file = render_file(b);
    const std::string path = g_scratch + "/int_case.bundle";
    if (!write_file(path, file)) {
        *why = "cannot write scratch file";
        return false;
    }

    BundleLoadOptions opts{};
    opts.bounce_bytes           = c.bounce;
    opts.allow_direct_io        = c.direct;
    opts.wire_weights_on_start  = c.wire_on_start;
    opts.prefault_unwired       = c.prefault;
    opts.verify_xxh64_checksums = c.verify_sums;
    std::unique_ptr<BundleMmap> m;
    const Status st = BundleMmap::load(path, c.use_dev ? g_dev.get() : nullptr, opts, &m);

    const bool expect_ok = !(c.verify_sums && corrupted_any);
    if (st.ok() != expect_ok) {
        *why = std::string("load expected ") + (expect_ok ? "ok" : "an XXH64 failure") + ", got: " +
               (st.ok() ? "ok" : st.message);
        return false;
    }
    if (!expect_ok) {
        if (st.message.find("XXH64") == std::string::npos) {
            *why = "checksum failure does not mention XXH64: " + st.message;
            return false;
        }
        return true;
    }

    // Slab-level integrity.
    if (m->wired_mapped_bytes() != b.wired.size() || m->unwired_mapped_bytes() != b.unwired.size()) {
        *why = "mapped slab sizes differ";
        return false;
    }
    if (c.wire_on_start) {
        const BundleLoadStats& ls = m->load_stats();
        if (ls.bytes_read != b.wired.size()) {
            *why = "bytes_read != wired size (" + std::to_string(ls.bytes_read) + ")";
            return false;
        }
        if (ls.bounce_bytes == 0 || ls.bounce_bytes % 4096 != 0 || ls.bounce_bytes > b.wired.size()) {
            *why = "bounce size not a clamped 4 KiB multiple";
            return false;
        }
        if (c.bounce >= 4096 && c.bounce < b.wired.size() && ls.bounce_bytes > c.bounce) {
            *why = "bounce larger than requested";
            return false;
        }
        const uint64_t expect_reads = (b.wired.size() + ls.bounce_bytes - 1) / ls.bounce_bytes;
        if (ls.read_calls < expect_reads) {
            *why = "fewer read calls than chunks";
            return false;
        }
        if (!c.direct && ls.used_direct_io) {
            *why = "O_DIRECT used although disabled";
            return false;
        }
        if (m->wired_on_device() != (c.use_dev && g_dev != nullptr)) {
            *why = "unexpected wired residency";
            return false;
        }
    } else if (m->wired_on_device() || m->load_stats().bytes_read != 0) {
        *why = "demand-mapped load must not stream";
        return false;
    }
    {
        const BufferView whole = m->wired_slice(0, b.wired.size());
        if (!whole.valid() || fetch(whole) != b.wired) {
            *why = "wired slab differs from the file";
            return false;
        }
    }
    if (!b.unwired.empty()) {
        if (m->unwired_host_ptr() == nullptr ||
            std::memcmp(m->unwired_host_ptr(), b.unwired.data(), b.unwired.size()) != 0) {
            *why = "unwired slab differs from the file";
            return false;
        }
    } else if (m->unwired_host_ptr() != nullptr || m->unwired_mapped_bytes() != 0) {
        *why = "phantom unwired slab";
        return false;
    }
    for (size_t i = 0; i < segs.size(); ++i) {
        const Seg& s = segs[i].second;
        const TensorEntry* te = m->find_tensor(segs[i].first);
        const bool unw = i >= n_wired_placed;
        const std::vector<uint8_t>& slab = unw ? b.unwired : b.wired;
        if (te == nullptr || te->unwired != unw) {
            *why = "tensor missing / wrong slab: " + segs[i].first;
            return false;
        }
        if (s.len == 0) {
            if (te->data.valid()) {
                *why = "zero-length tensor has a view";
                return false;
            }
        } else if (!te->data.valid() || te->data.size != s.len ||
                   fetch(te->data) != std::vector<uint8_t>(slab.begin() + static_cast<std::ptrdiff_t>(s.off),
                                                           slab.begin() + static_cast<std::ptrdiff_t>(s.off + s.len))) {
            *why = "tensor payload differs: " + segs[i].first;
            return false;
        }
        if (s.aux_len > 0 &&
            (!te->aux.valid() ||
             fetch(te->aux) != std::vector<uint8_t>(slab.begin() + static_cast<std::ptrdiff_t>(s.aux_off),
                                                    slab.begin() + static_cast<std::ptrdiff_t>(s.aux_off + s.aux_len)))) {
            *why = "tensor aux differs: " + segs[i].first;
            return false;
        }
    }
    return true;
}

bool run_integrity(const prop::Config& cfg) {
    const bool ok = prop::check<IntCase>("format.load_integrity (wired stream + unwired mmap)", cfg, gen_int_case,
                                         prop_integrity_case, shrink_int_case, show_int_case);
    std::filesystem::remove(g_scratch + "/int_case.bundle");
    return ok;
}

// Fixed true-size cases around the 16 MiB default bounce buffer (exact multiple, +1 granule, +1 chunk).
bool run_boundary_cases() {
    std::printf("[prop] format.16MiB_boundary (default bounce size, direct on/off)...\n");
    const uint64_t sizes[] = {kWiredBounceBytes, kWiredBounceBytes + 16384, 2 * kWiredBounceBytes};
    for (const uint64_t sz : sizes) {
        Bundle b;
        b.hdr.format_version = kFormatVersionV1;
        Rng r(sz);
        b.wired = r.bytes(static_cast<size_t>(sz));
        b.descs.push_back(make_desc("lo", 0, sz / 2));
        b.descs.push_back(make_desc("hi", sz - 16384, 16384));
        b.json = "{}";
        layout_bundle(b, kStatorMagic);
        const std::string path = g_scratch + "/boundary.bundle";
        if (!write_file(path, render_file(b))) {
            std::fprintf(stderr, "[PROP FAIL] cannot write boundary bundle\n");
            return false;
        }
        for (const bool direct : {true, false}) {
            for (const bool dev : {false, true}) {
                if (dev && g_dev == nullptr) continue;
                BundleLoadOptions opts{};
                opts.allow_direct_io = direct;
                std::unique_ptr<BundleMmap> m;
                const Status st = BundleMmap::load(path, dev ? g_dev.get() : nullptr, opts, &m);
                if (!st.ok() || m->load_stats().bounce_bytes != std::min<uint64_t>(kWiredBounceBytes, sz) ||
                    m->load_stats().bytes_read != sz || fetch(m->wired_slice(0, sz)) != b.wired) {
                    std::fprintf(stderr, "[PROP FAIL] boundary size=%llu direct=%d dev=%d: %s\n",
                                 static_cast<unsigned long long>(sz), direct, dev, st.message.c_str());
                    return false;
                }
            }
        }
        std::filesystem::remove(path);
    }
    std::printf("[prop] PASS format.16MiB_boundary\n");
    return true;
}

// =================================================================================================
// Property 3: OOM budget, meminfo parsing, arena + allocation accounting
// =================================================================================================
struct BudgetCase { uint64_t avail, total, requested, reserve; };

BudgetCase gen_budget_case(Rng& r) {
    BudgetCase c{};
    c.total     = prop::edge_u64(r);
    c.avail     = r.chance(1, 4) ? c.total : prop::edge_u64(r);
    c.requested = r.chance(1, 3) ? 0 : prop::edge_u64(r);
    c.reserve   = r.chance(1, 4) ? (r.chance(1, 2) ? 10 * kGiB : 15 * kGiB) : prop::edge_u64(r);
    if (r.chance(1, 4)) {  // straddle the exact boundary
        c.avail = c.requested + c.reserve + (r.below(3) - 1);
    }
    return c;
}

std::vector<BudgetCase> shrink_budget_case(const BudgetCase& c) {
    std::vector<BudgetCase> out;
    for (uint64_t v : prop::shrink_u64(c.requested)) out.push_back({c.avail, c.total, v, c.reserve});
    for (uint64_t v : prop::shrink_u64(c.reserve)) out.push_back({c.avail, c.total, c.requested, v});
    for (uint64_t v : prop::shrink_u64(c.avail)) out.push_back({v, c.total, c.requested, c.reserve});
    return out;
}

std::string show_budget_case(const BudgetCase& c) {
    return "avail=" + prop::hex64(c.avail) + " total=" + prop::hex64(c.total) + " requested=" +
           prop::hex64(c.requested) + " reserve=" + prop::hex64(c.reserve);
}

bool prop_budget_case(const BudgetCase& c, std::string* why) {
    MemInfoSnapshot s;
    s.mem_total_bytes = c.total;
    s.mem_available_bytes = c.avail;
    const bool fits = static_cast<u128>(c.requested) + c.reserve <= c.avail;  // 128-bit oracle
    if (detail::budget_fits(s, c.requested, c.reserve) != fits) {
        *why = std::string("budget_fits expected ") + (fits ? "true" : "false");
        return false;
    }
    const Status st = detail::check_budget_snapshot(s, c.requested, c.reserve, "prop");
    if (st.ok() != fits || (!fits && st.code != ErrorCode::OutOfMemory)) {
        *why = "check_budget_snapshot disagrees with the oracle";
        return false;
    }
    const uint64_t headroom = c.avail > c.reserve ? c.avail - c.reserve : 0;
    const uint64_t kv = detail::kv_budget_from_snapshot(s, c.requested, c.reserve);
    const uint64_t want_kv = c.requested == 0 ? headroom : std::min(c.requested, headroom);
    if (kv != want_kv || kv > c.avail) {
        *why = "kv_budget_from_snapshot expected " + std::to_string(want_kv) + " got " + std::to_string(kv);
        return false;
    }
    if (fits && c.requested != 0 && kv != c.requested) {  // a request that fits is granted in full
        *why = "fitting request was not granted";
        return false;
    }
    // Both OS floors from the spec, applied to the same snapshot, are monotone: the 15 GiB floor never admits
    // anything the 10 GiB floor rejects.
    if (detail::budget_fits(s, c.requested, detail::os_reserve_for(false)) &&
        !detail::budget_fits(s, c.requested, detail::os_reserve_for(true))) {
        *why = "15 GiB floor admitted what the 10 GiB floor rejected";
        return false;
    }
    return true;
}

struct MemTextCase {
    uint64_t kb[4]      = {0, 0, 0, 0};  // MemTotal, MemAvailable, SwapTotal, SwapFree (kB)
    uint64_t order_seed = 0;
    bool     tabs = false, trailing_nl = true, noise = true, omit_total = false, omit_avail = false, omit_swap = false;
};

MemTextCase gen_memtext_case(Rng& r) {
    MemTextCase c;
    constexpr uint64_t kMaxKb = UINT64_MAX / 1024;
    for (auto& v : c.kb) {
        switch (r.below(5)) {
            case 0:  v = r.below(1ULL << 40); break;
            case 1:  v = kMaxKb; break;
            case 2:  v = kMaxKb + 1; break;          // first overflowing value
            case 3:  v = prop::edge_u64(r); break;
            default: v = r.below(200ULL * 1024 * 1024); break;  // up to ~200 GiB expressed in kB
        }
    }
    c.order_seed = r.next_u64();
    c.tabs = r.chance(1, 4);
    c.trailing_nl = r.chance(2, 3);
    c.noise = r.chance(2, 3);
    c.omit_total = r.chance(1, 10);
    c.omit_avail = r.chance(1, 10);
    c.omit_swap = r.chance(1, 4);
    return c;
}

std::string show_memtext_case(const MemTextCase& c) {
    return "kb={" + std::to_string(c.kb[0]) + "," + std::to_string(c.kb[1]) + "," + std::to_string(c.kb[2]) + "," +
           std::to_string(c.kb[3]) + "} order_seed=" + std::to_string(c.order_seed) + " tabs=" +
           std::to_string(c.tabs) + " omit(total=" + std::to_string(c.omit_total) + ",avail=" +
           std::to_string(c.omit_avail) + ",swap=" + std::to_string(c.omit_swap) + ")";
}

bool prop_memtext_case(const MemTextCase& c, std::string* why) {
    constexpr uint64_t kMaxKb = UINT64_MAX / 1024;
    std::vector<std::string> lines;
    const char* sep = c.tabs ? ":\t" : ":       ";
    auto line = [&](const char* key, uint64_t kb) { return std::string(key) + sep + std::to_string(kb) + " kB"; };
    if (!c.omit_total) lines.push_back(line("MemTotal", c.kb[0]));
    if (!c.omit_avail) lines.push_back(line("MemAvailable", c.kb[1]));
    if (!c.omit_swap) {
        lines.push_back(line("SwapTotal", c.kb[2]));
        lines.push_back(line("SwapFree", c.kb[3]));
    }
    if (c.noise) {
        lines.push_back("MemFree:          1000000 kB");
        lines.push_back("Buffers:               12 kB");
        lines.push_back("HugePages_Total:        0");
        lines.push_back("garbage line without a colon");
        lines.push_back("SwapCached:             0 kB");
    }
    Rng r(c.order_seed);
    for (size_t i = lines.size(); i > 1; --i) std::swap(lines[i - 1], lines[static_cast<size_t>(r.below(i))]);
    std::string text;
    for (size_t i = 0; i < lines.size(); ++i) {
        text += lines[i];
        if (i + 1 < lines.size() || c.trailing_nl) text += '\n';
    }

    MemInfoSnapshot got;
    const Status st = detail::parse_meminfo_text(text, &got);
    const bool overflow = (!c.omit_total && c.kb[0] > kMaxKb) || (!c.omit_avail && c.kb[1] > kMaxKb) ||
                          (!c.omit_swap && (c.kb[2] > kMaxKb || c.kb[3] > kMaxKb));
    const bool expect_ok = !c.omit_total && !c.omit_avail && !overflow;
    if (st.ok() != expect_ok) {
        *why = std::string("parse expected ") + (expect_ok ? "ok" : "FormatError") + " got " +
               (st.ok() ? "ok" : st.message) + "\n" + text;
        return false;
    }
    if (!expect_ok) {
        if (st.code != ErrorCode::FormatError) {
            *why = "wrong error code";
            return false;
        }
        return true;
    }
    if (got.mem_total_bytes != c.kb[0] * 1024 || got.mem_available_bytes != c.kb[1] * 1024 ||
        got.swap_total_bytes != (c.omit_swap ? 0 : c.kb[2] * 1024) ||
        got.swap_free_bytes != (c.omit_swap ? 0 : c.kb[3] * 1024)) {
        *why = "parsed values differ from the rendered text\n" + text;
        return false;
    }
    return true;
}

struct ArenaOp { uint8_t kind; uint64_t size; uint64_t align; };  // kind 0 = alloc, 1 = reset
struct ArenaCase { uint64_t cap = 1; std::vector<ArenaOp> ops; };

ArenaCase gen_arena_case(Rng& r) {
    ArenaCase c;
    c.cap = 1 + prop::log_uniform_u64(r, 1 << 20);
    const uint64_t n = 1 + r.below(48);
    for (uint64_t i = 0; i < n; ++i) {
        ArenaOp op{0, 0, 0};
        if (r.chance(1, 12)) {
            op.kind = 1;
        } else {
            switch (r.below(4)) {
                case 0:  op.size = r.below(300); break;
                case 1:  op.size = prop::log_uniform_u64(r, c.cap + c.cap / 2); break;
                case 2:  op.size = prop::edge_u64(r); break;
                default: op.size = 1 + r.below(std::max<uint64_t>(1, c.cap / 4)); break;
            }
            switch (r.below(5)) {
                case 0:  op.align = 0; break;
                case 1:  op.align = 1ULL << r.below(14); break;
                case 2:  op.align = 1ULL << r.below(64); break;                 // up to 2^63
                case 3:  op.align = r.pick(std::vector<uint64_t>{3, 5, 6, 12, 100, 255, 1000, UINT64_MAX}); break;
                default: op.align = 1ULL << r.below(10); break;
            }
        }
        c.ops.push_back(op);
    }
    return c;
}

std::vector<ArenaCase> shrink_arena_case(const ArenaCase& c) {
    std::vector<ArenaCase> out;
    for (auto& ops : prop::shrink_vec(c.ops)) out.push_back({c.cap, std::move(ops)});
    for (uint64_t v : prop::shrink_u64(c.cap)) {
        if (v >= 1) out.push_back({v, c.ops});
    }
    return out;
}

std::string show_arena_case(const ArenaCase& c) {
    std::string s = "cap=" + std::to_string(c.cap) + " ops=[";
    for (const ArenaOp& op : c.ops) {
        s += op.kind ? "reset;" : ("alloc(" + std::to_string(op.size) + "," + std::to_string(op.align) + ");");
    }
    return s + "]";
}

bool prop_arena_case(const ArenaCase& c, std::string* why) {
    if (g_dev == nullptr) return true;
    std::unique_ptr<MemoryArena> arena;
    if (!MemoryArena::create(*g_dev, c.cap, &arena).ok() || arena->capacity_bytes() != c.cap) {
        *why = "arena creation failed";
        return false;
    }
    BufferView probe;
    if (!arena->alloc(1, 1, &probe).ok()) {
        *why = "probe allocation failed";
        return false;
    }
    const uint64_t base = probe.dev_addr;  // offset 0 of the backing allocation
    arena->reset();

    struct Live { uint64_t lo, hi; };
    std::vector<Live> live;
    uint64_t used = 0;
    for (const ArenaOp& op : c.ops) {
        if (op.kind == 1) {
            arena->reset();
            used = 0;
            live.clear();
        } else {
            BufferView v;
            const uint64_t a = op.align == 0 ? 256 : op.align;
            const Status st = arena->alloc(op.size, op.align, &v);
            if ((a & (a - 1)) != 0) {
                if (st.code != ErrorCode::InvalidArgument) {
                    *why = "non power-of-two alignment must be InvalidArgument";
                    return false;
                }
            } else if (op.size == 0) {
                if (!st.ok() || v.valid()) {
                    *why = "zero-size alloc must succeed with an empty view";
                    return false;
                }
            } else {
                const uint64_t pad = (a - ((base + used) & (a - 1))) & (a - 1);
                const bool fits = static_cast<u128>(pad) + op.size <= c.cap - used;
                if (st.ok() != fits || (!fits && st.code != ErrorCode::OutOfMemory)) {
                    *why = std::string("alloc expected ") + (fits ? "success" : "OutOfMemory");
                    return false;
                }
                if (fits) {
                    if (v.dev_addr != base + used + pad || v.size != op.size || v.dev_addr % a != 0) {
                        *why = "returned slice misplaced or misaligned";
                        return false;
                    }
                    for (const Live& l : live) {
                        if (!(v.dev_addr + v.size <= l.lo || l.hi <= v.dev_addr)) {
                            *why = "overlapping slices";
                            return false;
                        }
                    }
                    live.push_back({v.dev_addr, v.dev_addr + v.size});
                    used += pad + op.size;
                }
            }
        }
        if (arena->used_bytes() != used || used > c.cap) {
            *why = "used_bytes diverged from the model (" + std::to_string(arena->used_bytes()) + " vs " +
                   std::to_string(used) + ")";
            return false;
        }
    }
    return true;
}

struct AllocCase { std::vector<std::pair<uint64_t, uint64_t>> allocs; uint64_t order_seed = 0; };

AllocCase gen_alloc_case(Rng& r) {
    AllocCase c;
    const uint64_t n = 1 + r.below(24);
    for (uint64_t i = 0; i < n; ++i) c.allocs.emplace_back(1 + prop::log_uniform_u64(r, 65535), 1ULL << r.below(17));
    c.order_seed = r.next_u64();
    return c;
}

std::vector<AllocCase> shrink_alloc_case(const AllocCase& c) {
    std::vector<AllocCase> out;
    for (auto& a : prop::shrink_vec(c.allocs)) out.push_back({std::move(a), c.order_seed});
    return out;
}

std::string show_alloc_case(const AllocCase& c) {
    std::string s = "allocs=[";
    for (const auto& a : c.allocs) s += "(" + std::to_string(a.first) + "," + std::to_string(a.second) + ")";
    return s + "] order_seed=" + std::to_string(c.order_seed);
}

bool prop_alloc_case(const AllocCase& c, std::string* why) {
    if (g_dev == nullptr) return true;
    const uint64_t before = g_dev->current_allocated_bytes();
    std::vector<CudaBuffer> bufs;
    uint64_t sum = 0;
    for (size_t i = 0; i < c.allocs.size(); ++i) {
        CudaBuffer b;
        Status st;
        switch (i % 4) {
            case 0:  st = g_dev->alloc_device(c.allocs[i].first, c.allocs[i].second, &b); break;
            case 1:  st = g_dev->alloc_managed(c.allocs[i].first, c.allocs[i].second, &b); break;
            case 2:  st = g_dev->alloc_pinned_mapped(c.allocs[i].first, &b); break;
            default: st = g_dev->alloc_unwired_host(c.allocs[i].first, &b); break;
        }
        if (!st.ok() || !b.valid() || b.size != c.allocs[i].first) {
            *why = "allocation failed: " + st.message;
            return false;
        }
        const uint64_t align = (i % 4 < 2) ? c.allocs[i].second : (i % 4 == 3 ? 16384 : 1);
        if (b.dev_addr % align != 0) {
            *why = "misaligned allocation";
            return false;
        }
        sum += b.size;
        bufs.push_back(std::move(b));
        if (g_dev->current_allocated_bytes() < before + sum) {
            *why = "accounting below the live bytes";
            return false;
        }
    }
    Rng r(c.order_seed);
    while (!bufs.empty()) {  // release in a random order
        const size_t k = static_cast<size_t>(r.below(bufs.size()));
        bufs.erase(bufs.begin() + static_cast<std::ptrdiff_t>(k));
    }
    if (g_dev->current_allocated_bytes() != before) {
        *why = "accounting leaked after release";
        return false;
    }
    return true;
}

std::string scratch_dir(const char* argv0) {
    if (const char* e = std::getenv("STATOR_TEST_SCRATCH_DIR"); e && e[0]) return e;
    std::filesystem::path p(argv0 ? argv0 : "");
    std::filesystem::path base = p.has_parent_path() ? p.parent_path() : std::filesystem::current_path();
    return (base / "prop_format_oom_scratch").string();
}

} // namespace

int main(int argc, char** argv) {
    const prop::Config cfg = prop::config_from_args(argc, argv, 120);
    prop::print_banner("prop_format_oom", cfg);

    g_scratch = scratch_dir(argv[0]);
    std::error_code ec;
    std::filesystem::remove_all(g_scratch, ec);
    std::filesystem::create_directories(g_scratch, ec);
    if (ec) {
        std::fprintf(stderr, "cannot create scratch dir %s\n", g_scratch.c_str());
        return 1;
    }
    if (!CudaDevice::create(&g_dev, 0).ok()) {
        g_dev.reset();
        std::printf("[prop] note: no CudaDevice; device-residency and arena properties are skipped\n");
    } else if (!CudaStream::create(*g_dev, &g_stream).ok()) {
        g_stream.reset();
        g_dev.reset();
    }
    std::printf("[prop] json backend (simdjson) %s; STATOR_HAS_CUDA=%d\n",
                format::json_meta_backend_available() ? "available" : "UNAVAILABLE (v2 loads skipped)",
                STATOR_HAS_CUDA);

    prop::Config c_hdr = cfg;
    c_hdr.trials = cfg.trials * 3;
    prop::Config c_int = cfg;
    c_int.trials = std::max<uint32_t>(10, cfg.trials / 3);
    prop::Config c_pure = cfg;
    c_pure.trials = cfg.trials * 5;

    bool ok = true;
    ok = run_header_fuzz(c_hdr) && ok;
    ok = run_integrity(c_int) && ok;
    ok = run_boundary_cases() && ok;
    ok = prop::check<BudgetCase>("oom.budget_arithmetic (128-bit oracle, UINT64_MAX inputs)", c_pure, gen_budget_case,
                                 prop_budget_case, shrink_budget_case, show_budget_case) && ok;
    ok = prop::check<MemTextCase>("oom.meminfo_parse_roundtrip", c_pure, gen_memtext_case, prop_memtext_case,
                                  prop::NoShrink{}, show_memtext_case) && ok;
    ok = prop::check<ArenaCase>("oom.arena_invariants (alignment / overlap / capacity)", c_pure, gen_arena_case,
                                prop_arena_case, shrink_arena_case, show_arena_case) && ok;
    ok = prop::check<AllocCase>("oom.device_alloc_accounting", cfg, gen_alloc_case, prop_alloc_case,
                                shrink_alloc_case, show_alloc_case) && ok;

    g_stream.reset();
    g_dev.reset();
    std::filesystem::remove_all(g_scratch, ec);
    std::printf(ok ? "=== ALL prop_format_oom PROPERTIES PASSED ===\n" : "=== prop_format_oom FAILED ===\n");
    return ok ? 0 : 1;
}
