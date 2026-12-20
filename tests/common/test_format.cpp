// tests/common/test_format.cpp — `.stator` / `.dynamo` v1/v2 format module (stator_format) unit tests:
//   1. Frozen byte layout (static_assert sizeof/offsetof of StatorHeader / StatorTensorDesc)
//   2. BLAKE3-256 official vectors + incremental equivalence, XXH64 one-shot vs streaming, hex encoding
//   3. decode_bundle_header for BOTH magics (STATOR01 / DYNAMO01) x v1/v2: ignored bytes, identity,
//      alignment / overlap / bounds / uint64-overflow rejection, unsupported versions
//   4. JSON metadata (both v2 schema strings) and validate_bundle_layout
//   5. Synthetic v1/v2 bundle loads: wired streaming (O_DIRECT + buffered fallback, tiny and 16 MiB bounce
//      buffers, device-resident and host-resident) and the demand-paged unwired mmap
//   6. Loader rejections
//   7. Optional real bundle (STATOR_TEST_BUNDLE) header + XXH64 spot checks (SKIP if not present)

#include "format/bundle_mmap.hpp"
#include "format/hash.hpp"
#include "format/json_meta.hpp"
#include "stator/cuda_ctx.hpp"
#include "stator/format.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <unistd.h>
#include <vector>

using namespace stator;

#define TEST_ASSERT(cond, msg)                                                               \
    do {                                                                                     \
        if (!(cond)) {                                                                       \
            std::fprintf(stderr, "[FAIL] %s:%d: %s (%s)\n", __FILE__, __LINE__, msg, #cond); \
            std::abort();                                                                    \
        }                                                                                    \
    } while (0)

// ============================================================================
// 1. Frozen layout
// ============================================================================
static_assert(sizeof(StatorHeader) == 4096, "header frozen");
static_assert(sizeof(StatorModelDims) == 192, "dims frozen");
static_assert(offsetof(StatorHeader, magic) == 0, "layout");
static_assert(offsetof(StatorHeader, format_version) == 8, "layout");
static_assert(offsetof(StatorHeader, header_size) == 12, "layout");
static_assert(offsetof(StatorHeader, weight_tier) == 16, "layout");
static_assert(offsetof(StatorHeader, draft_tier) == 17, "layout");
static_assert(offsetof(StatorHeader, model_family) == 18, "v1 reserved_u16 slot");
static_assert(offsetof(StatorHeader, flags) == 20, "layout");
static_assert(offsetof(StatorHeader, num_tensors) == 24, "layout");
static_assert(offsetof(StatorHeader, tensor_desc_size) == 28, "layout");
static_assert(offsetof(StatorHeader, table_offset) == 32, "layout");
static_assert(offsetof(StatorHeader, table_bytes) == 40, "layout");
static_assert(offsetof(StatorHeader, json_meta_offset) == 48, "layout");
static_assert(offsetof(StatorHeader, json_meta_bytes) == 56, "layout");
static_assert(offsetof(StatorHeader, data_offset) == 64, "layout");
static_assert(offsetof(StatorHeader, data_bytes) == 72, "layout");
static_assert(offsetof(StatorHeader, total_file_bytes) == 80, "layout");
static_assert(offsetof(StatorHeader, model_fp_blake3) == 88, "layout");
static_assert(offsetof(StatorHeader, source_sha256) == 120, "layout");
static_assert(offsetof(StatorHeader, dims) == 152, "layout");
static_assert(offsetof(StatorHeader, unwired_data_offset) == 344, "v2 field in v1 padding");
static_assert(offsetof(StatorHeader, unwired_data_bytes) == 352, "v2 field in v1 padding");
static_assert(offsetof(StatorHeader, tokenizer_kind) == 360, "v2 field in v1 padding");
static_assert(offsetof(StatorHeader, v2_reserved) == 361, "v2 field in v1 padding");
static_assert(offsetof(StatorHeader, padding) == 368, "v2 padding start");
static_assert(sizeof(StatorHeader::padding) == 4096 - 368, "v2 padding size");

static_assert(sizeof(StatorTensorDesc) == 256, "descriptor frozen");
static_assert(offsetof(StatorTensorDesc, name) == 0, "layout");
static_assert(offsetof(StatorTensorDesc, dtype) == 128, "layout");
static_assert(offsetof(StatorTensorDesc, quant_kind) == 130, "layout");
static_assert(offsetof(StatorTensorDesc, ndim) == 132, "layout");
static_assert(offsetof(StatorTensorDesc, layout_flags) == 133, "layout");
static_assert(offsetof(StatorTensorDesc, group_size) == 134, "layout");
static_assert(offsetof(StatorTensorDesc, shape) == 136, "layout");
static_assert(offsetof(StatorTensorDesc, data_offset) == 168, "layout");
static_assert(offsetof(StatorTensorDesc, byte_length) == 176, "layout");
static_assert(offsetof(StatorTensorDesc, aux_offset) == 184, "layout");
static_assert(offsetof(StatorTensorDesc, aux_bytes) == 192, "layout");
static_assert(offsetof(StatorTensorDesc, scalar_scale) == 200, "layout");
static_assert(offsetof(StatorTensorDesc, tensor_flags) == 204, "v1 reserved_u32 slot");
static_assert(offsetof(StatorTensorDesc, checksum_xxh64) == 208, "layout");
static_assert(offsetof(StatorTensorDesc, reserved) == 216, "layout");

static_assert(sizeof(ModelFamily) == 2 && sizeof(TokenizerKind) == 1, "on-disk enum widths");
static_assert(static_cast<uint16_t>(ModelFamily::Inkling2) == 1 && static_cast<uint16_t>(ModelFamily::Qwen4) == 2,
              "ModelFamily on-disk values frozen");
static_assert(static_cast<uint16_t>(QuantKind::FP8_Block128) == 11 && static_cast<uint16_t>(QuantKind::FP8_Embedding) == 12,
              "v2 QuantKind values");
static_assert(kTensorUnwired == 1u && kTensorMtpModule == 2u, "TensorFlags bits");
static_assert(kPageAlign == 16384 && kTensorAlign == 128 && kHeaderBytes == 4096 && kTensorDescBytes == 256, "constants");
static_assert(format::range_within(0, 0, 0) && format::range_within(5, 5, 10) && !format::range_within(5, 6, 10) &&
              !format::range_within(11, 0, 10) && !format::range_within(UINT64_MAX, 1, UINT64_MAX) &&
              format::range_within(UINT64_MAX, 0, UINT64_MAX) && !format::range_within(1, UINT64_MAX, UINT64_MAX),
              "range_within is overflow-safe");

namespace {

// ============================================================================
// Synthetic bundle writer
// ============================================================================
constexpr uint64_t align_up(uint64_t v, uint64_t a) {
    return (v + a - 1) & ~(a - 1);
}

StatorTensorDesc make_desc(const char* name, uint64_t off, uint64_t len, uint32_t flags = 0,
                           uint64_t aux_off = 0, uint64_t aux_len = 0) {
    StatorTensorDesc d{};
    std::snprintf(d.name, sizeof(d.name), "%s", name);
    d.dtype        = static_cast<uint16_t>(DType::BF16);
    d.quant_kind   = static_cast<uint16_t>(QuantKind::None);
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

struct SynthBundle {
    StatorHeader                  hdr{};
    std::vector<StatorTensorDesc> descs;
    std::string                   json;
    std::vector<uint8_t>          wired;    // payload; padded to 16 KiB
    std::vector<uint8_t>          unwired;  // payload; padded to 16 KiB (v2 only)
};

// Fills table / json / slab geometry fields from content, leaving identity fields to the caller.
void layout(SynthBundle& b, const char (&magic)[8] = kStatorMagic) {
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
    const size_t wired_min = b.wired.size() > 1 ? b.wired.size() : 1;
    b.wired.resize(align_up(wired_min, kPageAlign), 0);
    h.data_bytes       = b.wired.size();
    if (!b.unwired.empty()) {
        b.unwired.resize(align_up(b.unwired.size(), kPageAlign), 0);
        h.unwired_data_offset = h.data_offset + h.data_bytes;
        h.unwired_data_bytes  = b.unwired.size();
        h.total_file_bytes    = h.unwired_data_offset + h.unwired_data_bytes;
    } else {
        h.total_file_bytes = h.data_offset + h.data_bytes;
    }
}

void write_bundle(const std::string& path, const SynthBundle& b) {
    std::vector<uint8_t> file(static_cast<size_t>(b.hdr.total_file_bytes), 0);
    std::memcpy(file.data(), &b.hdr, sizeof(StatorHeader));
    if (!b.descs.empty()) {
        std::memcpy(file.data() + b.hdr.table_offset, b.descs.data(), b.descs.size() * sizeof(StatorTensorDesc));
    }
    if (!b.json.empty()) {
        std::memcpy(file.data() + b.hdr.json_meta_offset, b.json.data(), b.json.size());
    }
    std::memcpy(file.data() + b.hdr.data_offset, b.wired.data(), b.wired.size());
    if (!b.unwired.empty()) {
        std::memcpy(file.data() + b.hdr.unwired_data_offset, b.unwired.data(), b.unwired.size());
    }
    std::ofstream os(path, std::ios::binary | std::ios::trunc);
    TEST_ASSERT(os.good(), "open synthetic bundle for write");
    os.write(reinterpret_cast<const char*>(file.data()), static_cast<std::streamsize>(file.size()));
    TEST_ASSERT(os.good(), "write synthetic bundle");
}

void fill_pattern(std::vector<uint8_t>& v, size_t off, size_t len, uint8_t seed) {
    if (v.size() < off + len) v.resize(off + len, 0);
    for (size_t i = 0; i < len; ++i) v[off + i] = static_cast<uint8_t>(seed + i * 7u);
}

const char* kQwen4Json =
    R"({"schema":"stator.bundle/v2","family":"qwen4","family_config_version":1,)"
    R"("source":{"hf_repo":"Qwen/Qwen4-35B-A3B-FP8","revision":"abc"},"served_model_name":"qwen4-35b-a3b",)"
    R"("tokenizer":{"kind":"qwen4_tiktoken","vocab_size":248320},"dims":{"hidden_size":2048},)"
    R"("unknown_future_key":[1,2,3]})";

const char* kQwen4JsonDynamoSchema =
    R"({"schema":"dynamo.bundle/v2","family":"qwen4","family_config_version":1,)"
    R"("tokenizer":{"kind":"qwen4_tiktoken"}})";

// v2 bundle: wired {"w.a" 4 KiB, "w.mtp" 256 B MTP + aux}, unwired {"ple.table" 32 KiB}.
SynthBundle make_v2_bundle(const char* json = kQwen4Json, const char (&magic)[8] = kStatorMagic) {
    SynthBundle b;
    b.hdr.format_version = kFormatVersionV2;
    b.hdr.model_family   = static_cast<uint16_t>(ModelFamily::Qwen4);
    b.hdr.tokenizer_kind = static_cast<uint8_t>(TokenizerKind::Qwen4Tiktoken);
    b.hdr.weight_tier    = 3;
    b.hdr.flags          = 0x11;
    for (size_t i = 0; i < 32; ++i) b.hdr.model_fp_blake3[i] = static_cast<uint8_t>(0xA0 + i);
    fill_pattern(b.wired, 0, 4096, 0x11);
    fill_pattern(b.wired, 4096, 256, 0x22);
    fill_pattern(b.wired, 4096 + 256, 128, 0x33);
    fill_pattern(b.unwired, 0, 32768, 0x44);
    b.descs.push_back(make_desc("w.a", 0, 4096));
    b.descs.push_back(make_desc("w.mtp", 4096, 256, kTensorMtpModule, 4096 + 256, 128));
    b.descs.push_back(make_desc("ple.table", 0, 32768, kTensorUnwired));
    b.json = json;
    layout(b, magic);
    for (auto& d : b.descs) {
        const auto& slab = (d.tensor_flags & kTensorUnwired) ? b.unwired : b.wired;
        d.checksum_xxh64 = format::xxh64_hash(slab.data() + d.data_offset, static_cast<size_t>(d.byte_length));
    }
    return b;
}

// v1 bundle with garbage in bytes 18..19, 344..4095 and tensor_flags — all must be ignored.
SynthBundle make_v1_bundle(const char (&magic)[8] = kDynamoMagic) {
    SynthBundle b;
    b.hdr.format_version      = kFormatVersionV1;
    b.hdr.model_family        = 0xBEEF;            // v1 reserved_u16: IGNORED
    b.hdr.unwired_data_offset = 0x123456789ULL;    // v1 padding: IGNORED
    b.hdr.unwired_data_bytes  = 0xDEADBEEFULL;     // v1 padding: IGNORED
    b.hdr.tokenizer_kind      = 0x7F;              // v1 padding: IGNORED
    b.hdr.v2_reserved[3]      = 0x55;
    b.hdr.padding[100]        = 0x66;
    b.hdr.dims.hidden_size    = 1234;              // opaque to stator_format
    fill_pattern(b.wired, 0, 8192, 0x5A);
    fill_pattern(b.wired, 8192, 640, 0x6B);
    b.descs.push_back(make_desc("t0", 0, 8192, /*flags garbage*/ 0xFFFFFFFFu));
    b.descs.push_back(make_desc("t1", 8192, 600, 0, 8192 + 600, 40));  // v1: aux offset not 128-aligned is OK
    b.json = R"({"legacy":"inkling v1 free-form meta"})";
    layout(b, magic);
    return b;
}

// Contents of a view, from host memory or (device-resident) via a stream D2H copy.
std::vector<uint8_t> fetch(const BufferView& v, CudaStream* stream) {
    std::vector<uint8_t> out(static_cast<size_t>(v.size));
    if (v.host_ptr != nullptr) {
        std::memcpy(out.data(), v.host_ptr, out.size());
        return out;
    }
    TEST_ASSERT(stream != nullptr, "device-resident view needs a stream");
    TEST_ASSERT(stream->copy_d2h_async(out.data(), v, v.size).ok(), "D2H copy");
    TEST_ASSERT(stream->synchronize().ok(), "sync");
    return out;
}

// ============================================================================
// Tests
// ============================================================================
void test_hashes() {
    std::printf("[TEST 1] BLAKE3-256 / XXH64 / hex...\n");
    using format::blake3_hash;
    using format::hex_encode;

    TEST_ASSERT(hex_encode(blake3_hash(nullptr, 0)) ==
                    "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262", "BLAKE3 empty");
    std::vector<uint8_t> pattern(1 << 16);
    for (size_t i = 0; i < pattern.size(); ++i) pattern[i] = static_cast<uint8_t>(i % 251);
    struct Vec { size_t len; const char* hex; };
    const Vec vecs[] = {
        {1,    "2d3adedff11b61f14c886e35afa036736dcd87a74d27b5c1510225d0f592e213"},
        {64,   "4eed7141ea4a5cd4b788606bd23f46e212af9cacebacdc7d1f4c6dc7f2511b98"},
        {65,   "de1e5fa0be70df6d2be8fffd0e99ceaa8eb6e8c93a63f2d8d1c30ecb6b263dee"},
        {1024, "42214739f095a406f3fc83deb889744ac00df831c10daa55189b5d121c855af7"},
        {1025, "d00278ae47eb27b34faecf67b4fe263f82d5412916c1ffd97c8cb7fb814b8444"},
        {2048, "e776b6028c7cd22a4d0ba182a8bf62205d2ef576467e838ed6f2529b85fba24a"},
    };
    for (const auto& v : vecs) {
        TEST_ASSERT(hex_encode(blake3_hash(pattern.data(), v.len)) == v.hex, "BLAKE3 official vector");
    }
    // Incremental == one-shot across odd split points and many chunks (Merkle stack depth > 1).
    for (size_t total : {size_t(0), size_t(63), size_t(1024), size_t(3073), size_t(8192), size_t(40000), pattern.size()}) {
        const Hash256 one = blake3_hash(pattern.data(), total);
        format::Blake3Hasher inc;
        size_t pos = 0, step = 17;
        while (pos < total) {
            const size_t take = std::min(step, total - pos);
            inc.update(pattern.data() + pos, take);
            pos += take;
            step = (step * 3 + 7) % 1500 + 1;
        }
        TEST_ASSERT(inc.finalize() == one, "incremental BLAKE3 == one-shot");
    }

    TEST_ASSERT(format::xxh64_hash(nullptr, 0) == 0xEF46DB3751D8E999ULL, "XXH64 empty seed 0");
    TEST_ASSERT(format::xxh64_hash("", 0, 0) == 0xEF46DB3751D8E999ULL, "XXH64 empty seed 0 (non-null)");
    // Self-consistency: length/seed/content sensitivity on every tail path (>=32, 8, 4, 1 byte steps).
    const uint64_t a = format::xxh64_hash(pattern.data(), 45);
    TEST_ASSERT(a == format::xxh64_hash(pattern.data(), 45), "XXH64 deterministic");
    TEST_ASSERT(a != format::xxh64_hash(pattern.data(), 44), "XXH64 length-sensitive");
    TEST_ASSERT(a != format::xxh64_hash(pattern.data(), 45, 1), "XXH64 seed-sensitive");

    // Streaming == one-shot for every length 0..200 (all tail paths) with several split strategies + seeds.
    for (uint64_t seed : {uint64_t(0), uint64_t(1), uint64_t(0xDEADBEEFCAFEF00DULL)}) {
        for (size_t len = 0; len <= 200; ++len) {
            const uint64_t want = format::xxh64_hash(pattern.data(), len, seed);
            for (size_t step : {size_t(1), size_t(7), size_t(31), size_t(32), size_t(33), size_t(1000)}) {
                format::Xxh64Hasher h(seed);
                for (size_t pos = 0; pos < len; pos += step) h.update(pattern.data() + pos, std::min(step, len - pos));
                TEST_ASSERT(h.digest() == want, "streaming XXH64 == one-shot");
            }
        }
    }
    {   // large + reset reuse + digest is non-destructive
        const uint64_t want = format::xxh64_hash(pattern.data(), pattern.size());
        format::Xxh64Hasher h;
        h.update(pattern.data(), 12345);
        (void)h.digest();
        h.update(pattern.data() + 12345, pattern.size() - 12345);
        TEST_ASSERT(h.digest() == want && h.digest() == want, "XXH64 digest non-destructive");
        h.reset();
        h.update(nullptr, 0);
        TEST_ASSERT(h.digest() == format::xxh64_hash(nullptr, 0), "XXH64 reset");
    }

    const uint8_t bytes[3] = {0x00, 0xAB, 0xFF};
    TEST_ASSERT(hex_encode(bytes, 3) == "00abff", "hex_encode");
    std::printf("  -> PASS\n");
}

void test_decode_header() {
    std::printf("[TEST 2] decode_bundle_header (both magics) v1/v2 validation...\n");

    for (const char (*magic)[8] : {&kStatorMagic, &kDynamoMagic}) {
        const bool is_stator = (magic == &kStatorMagic);

        // ---- v1: ignored bytes, Inkling2 identity, unwired = {0,0} ----
        SynthBundle v1 = make_v1_bundle(*magic);
        BundleInfo bi{};
        bi.path = "keep-me";
        Status st = decode_bundle_header(v1.hdr, &bi);
        TEST_ASSERT(st.ok(), "v1 header must decode");
        TEST_ASSERT(bi.is_stator_magic == is_stator, "is_stator_magic");
        TEST_ASSERT(bi.family == ModelFamily::Inkling2, "v1 => Inkling2");
        TEST_ASSERT(bi.tokenizer_kind == TokenizerKind::InklingTiktokenO200k, "v1 => o200k tokenizer");
        TEST_ASSERT(bi.format_version == 1, "format_version");
        TEST_ASSERT(bi.unwired_data_offset == 0 && bi.unwired_data_bytes == 0, "v1 never has an unwired slab");
        TEST_ASSERT(bi.wired_data_offset == v1.hdr.data_offset && bi.wired_data_bytes == v1.hdr.data_bytes, "v1 wired");
        TEST_ASSERT(bi.path == "keep-me", "decode preserves caller path");

        {   // v1 is never stricter: data_bytes need not be 16 KiB-multiple at the header stage.
            StatorHeader h = v1.hdr;
            h.data_bytes -= 128;
            TEST_ASSERT(decode_bundle_header(h, &bi).ok(), "v1 header accepts unaligned data_bytes");
        }

        // ---- v2 ----
        SynthBundle v2 = make_v2_bundle(kQwen4Json, *magic);
        st = decode_bundle_header(v2.hdr, &bi);
        TEST_ASSERT(st.ok(), "v2 header must decode");
        TEST_ASSERT(bi.is_stator_magic == is_stator, "is_stator_magic v2");
        TEST_ASSERT(bi.family == ModelFamily::Qwen4 && bi.tokenizer_kind == TokenizerKind::Qwen4Tiktoken, "v2 identity");
        TEST_ASSERT(bi.weight_tier == 3 && bi.flags == 0x11, "family-scoped raw fields");
        TEST_ASSERT(bi.unwired_data_offset == v2.hdr.unwired_data_offset &&
                    bi.unwired_data_bytes == v2.hdr.unwired_data_bytes, "v2 unwired slab");
        TEST_ASSERT(bi.model_fp[0] == 0xA0 && bi.model_fp[31] == 0xA0 + 31, "model_fp copied");
        TEST_ASSERT(bi.total_file_bytes == v2.hdr.total_file_bytes, "total_file_bytes");

        auto expect_fail = [&](StatorHeader h, ErrorCode code, const char* what) {
            BundleInfo tmp{};
            const Status s = decode_bundle_header(h, &tmp);
            if (s.ok() || s.code != code) {
                std::fprintf(stderr, "  expected failure '%s' got code=%d msg=%s\n", what,
                             static_cast<int>(s.code), s.message.c_str());
            }
            TEST_ASSERT(!s.ok() && s.code == code, what);
        };

        { StatorHeader h = v2.hdr; h.magic[7] = '2';             expect_fail(h, ErrorCode::FormatError, "bad magic"); }
        { StatorHeader h = v1.hdr; std::memcpy(h.magic, "XXXXXXXX", 8); expect_fail(h, ErrorCode::FormatError, "unknown magic"); }
        { StatorHeader h = v1.hdr; h.header_size = 4095;         expect_fail(h, ErrorCode::FormatError, "bad header_size"); }
        { StatorHeader h = v1.hdr; h.tensor_desc_size = 255;     expect_fail(h, ErrorCode::FormatError, "bad desc size"); }
        { StatorHeader h = v1.hdr; h.data_offset += 128;         expect_fail(h, ErrorCode::FormatError, "v1 data_offset align"); }
        { StatorHeader h = v1.hdr; h.total_file_bytes -= 1;      expect_fail(h, ErrorCode::FormatError, "v1 wired bounds"); }
        { StatorHeader h = v1.hdr; h.format_version = 3;         expect_fail(h, ErrorCode::Unsupported, "unsupported v3"); }
        { StatorHeader h = v1.hdr; h.format_version = 0;         expect_fail(h, ErrorCode::Unsupported, "unsupported v0"); }
        {   // uint64 overflow: data_offset + data_bytes wraps below total_file_bytes
            StatorHeader h = v1.hdr;
            h.data_bytes = UINT64_MAX - h.data_offset + 1;  // offset + bytes == 0 (mod 2^64): naive check passes
            TEST_ASSERT(h.data_bytes != 0 && h.data_offset + h.data_bytes <= h.total_file_bytes, "overflow setup");
            expect_fail(h, ErrorCode::FormatError, "wired bounds overflow");
        }
        { StatorHeader h = v2.hdr; h.model_family = 0;           expect_fail(h, ErrorCode::FormatError, "v2 family 0"); }
        { StatorHeader h = v2.hdr; h.tokenizer_kind = 0;         expect_fail(h, ErrorCode::FormatError, "v2 tokenizer 0"); }
        { StatorHeader h = v2.hdr; h.data_bytes -= 128;          expect_fail(h, ErrorCode::FormatError, "v2 wired size align"); }
        { StatorHeader h = v2.hdr; h.v2_reserved[0] = 1;         expect_fail(h, ErrorCode::FormatError, "v2 reserved nonzero"); }
        { StatorHeader h = v2.hdr; h.unwired_data_offset += 128; expect_fail(h, ErrorCode::FormatError, "unwired offset align"); }
        { StatorHeader h = v2.hdr; h.unwired_data_bytes += 128;  expect_fail(h, ErrorCode::FormatError, "unwired size align"); }
        {   // unwired slab overlapping the wired slab
            StatorHeader h = v2.hdr;
            h.unwired_data_offset = h.data_offset + h.data_bytes - kPageAlign;
            expect_fail(h, ErrorCode::FormatError, "slabs overlap");
        }
        {   // unwired slab before the wired slab
            StatorHeader h = v2.hdr;
            h.unwired_data_offset = 0;
            expect_fail(h, ErrorCode::FormatError, "unwired before wired");
        }
        { StatorHeader h = v2.hdr; h.total_file_bytes -= kPageAlign; expect_fail(h, ErrorCode::FormatError, "unwired bounds"); }
        {   // unwired overflow
            StatorHeader h = v2.hdr;
            h.unwired_data_bytes = UINT64_MAX - kPageAlign + 1;
            expect_fail(h, ErrorCode::FormatError, "unwired bounds overflow");
        }
        {   // unwired_data_offset + unwired_data_bytes wraps to a small number, offset itself in range
            StatorHeader h = v2.hdr;
            h.unwired_data_bytes = (UINT64_MAX - h.unwired_data_offset + 1 + kPageAlign) & ~(kPageAlign - 1);
            expect_fail(h, ErrorCode::FormatError, "unwired wrap");
        }
        { StatorHeader h = v2.hdr; h.unwired_data_bytes = 0;     expect_fail(h, ErrorCode::FormatError, "stray unwired offset"); }
        {   // v2 without an unwired slab is valid
            StatorHeader h = v2.hdr;
            h.unwired_data_offset = 0;
            h.unwired_data_bytes  = 0;
            h.total_file_bytes    = h.data_offset + h.data_bytes;
            TEST_ASSERT(decode_bundle_header(h, &bi).ok() && bi.unwired_data_bytes == 0, "v2 w/o unwired slab");
        }
        TEST_ASSERT(!stator::decode_bundle_header(v2.hdr, static_cast<BundleInfo*>(nullptr)).ok(), "null out");
    }
    std::printf("  -> PASS\n");
}

void test_layout_validation() {
    std::printf("[TEST 3] validate_bundle_layout (overflow-safe json / table / slab checks)...\n");
    SynthBundle v2 = make_v2_bundle();
    const uint64_t fsize = v2.hdr.total_file_bytes;
    TEST_ASSERT(validate_bundle_layout(v2.hdr, fsize).ok(), "valid layout");
    TEST_ASSERT(validate_bundle_layout(v2.hdr, fsize + 12345).ok(), "file larger than total_file_bytes is fine");
    TEST_ASSERT(!validate_bundle_layout(v2.hdr, fsize - 1).ok(), "truncated");

    auto expect_bad = [&](StatorHeader h, const char* needle, const char* what) {
        const Status s = validate_bundle_layout(h, fsize);
        if (s.ok() || s.message.find(needle) == std::string::npos) {
            std::fprintf(stderr, "  '%s': ok=%d msg=%s\n", what, s.ok() ? 1 : 0, s.message.c_str());
        }
        TEST_ASSERT(!s.ok() && s.code == ErrorCode::FormatError && s.message.find(needle) != std::string::npos, what);
    };
    { StatorHeader h = v2.hdr; h.json_meta_offset = 100;                 expect_bad(h, "JSON", "json below header"); }
    { StatorHeader h = v2.hdr; h.json_meta_offset = UINT64_MAX - 2;      expect_bad(h, "JSON", "json offset huge"); }
    { StatorHeader h = v2.hdr; h.json_meta_bytes = UINT64_MAX;           expect_bad(h, "JSON", "json bytes huge"); }
    { StatorHeader h = v2.hdr;                                           // offset + bytes wraps to <= data_offset
      h.json_meta_offset = 4096 + 256 * 3;
      h.json_meta_bytes = UINT64_MAX - h.json_meta_offset + 8;           expect_bad(h, "JSON", "json wrap"); }
    { StatorHeader h = v2.hdr; h.json_meta_bytes = h.data_offset;        expect_bad(h, "JSON", "json past data slab"); }
    { StatorHeader h = v2.hdr; h.table_offset = 0;                       expect_bad(h, "table", "table over header"); }
    { StatorHeader h = v2.hdr; h.table_offset = UINT64_MAX - 100;        expect_bad(h, "table", "table offset huge"); }
    { StatorHeader h = v2.hdr; h.table_bytes += 256;                     expect_bad(h, "table_bytes", "table bytes mismatch"); }
    { StatorHeader h = v2.hdr; h.num_tensors = 0xFFFFFFFFu;              expect_bad(h, "table_bytes", "num_tensors huge"); }
    { StatorHeader h = v2.hdr; h.table_offset = h.data_offset - 256;     expect_bad(h, "table", "table into data"); }
    { StatorHeader h = v2.hdr; h.data_bytes -= 128;                      expect_bad(h, "16 KiB", "wired size unaligned"); }
    std::printf("  -> PASS\n");
}

void test_json_meta() {
    std::printf("[TEST 4] JSON metadata (simdjson=%s)...\n", format::json_meta_backend_available() ? "yes" : "no");
    BundleInfo v1{};
    v1.format_version = 1;
    v1.family         = ModelFamily::Inkling2;
    TEST_ASSERT(format::validate_bundle_json_meta("", v1).ok(), "v1: empty meta OK");
    TEST_ASSERT(format::validate_bundle_json_meta("{not json", v1).ok(), "v1: never parsed");

    BundleInfo v2{};
    v2.format_version = 2;
    v2.family         = ModelFamily::Qwen4;
    BundleInfo v7{};
    v7.format_version = 7;
    TEST_ASSERT(format::validate_bundle_json_meta("", v7).code == ErrorCode::Unsupported, "unknown version rejected");
    if (!format::json_meta_backend_available()) {
        TEST_ASSERT(format::validate_bundle_json_meta(kQwen4Json, v2).code == ErrorCode::Unsupported,
                    "no simdjson => Unsupported");
        std::printf("  -> PASS (simdjson unavailable; v2 JSON validation reports Unsupported)\n");
        return;
    }
    TEST_ASSERT(format::validate_bundle_json_meta(kQwen4Json, v2).ok(), "valid v2 meta (stator schema)");
    TEST_ASSERT(format::validate_bundle_json_meta(kQwen4JsonDynamoSchema, v2).ok(), "valid v2 meta (dynamo schema)");

    auto expect_key = [&](const std::string& json, const char* key) {
        const Status s = format::validate_bundle_json_meta(json, v2);
        TEST_ASSERT(!s.ok() && s.code == ErrorCode::FormatError, "v2 meta must fail");
        if (s.message.find(key) == std::string::npos) {
            std::fprintf(stderr, "  message '%s' lacks key '%s'\n", s.message.c_str(), key);
        }
        TEST_ASSERT(s.message.find(key) != std::string::npos, "error message names the key");
    };
    expect_key("", "schema");
    expect_key(R"({"family":"qwen4","family_config_version":1,"tokenizer":{"kind":"x"}})", "schema");
    expect_key(R"({"schema":"stator.bundle/v3","family":"qwen4","family_config_version":1,"tokenizer":{"kind":"x"}})", "schema");
    expect_key(R"({"schema":"stator.bundle/v2","family_config_version":1,"tokenizer":{"kind":"x"}})", "family");
    expect_key(R"({"schema":"stator.bundle/v2","family":"inkling2","family_config_version":1,"tokenizer":{"kind":"x"}})", "family");
    expect_key(R"({"schema":"stator.bundle/v2","family":"qwen4","tokenizer":{"kind":"x"}})", "family_config_version");
    expect_key(R"({"schema":"stator.bundle/v2","family":"qwen4","family_config_version":1})", "tokenizer");
    expect_key(R"({"schema":"stator.bundle/v2","family":"qwen4","family_config_version":1,"tokenizer":{}})", "tokenizer/kind");
    TEST_ASSERT(!format::validate_bundle_json_meta("{bad json", v2).ok(), "parse error");
    TEST_ASSERT(!format::validate_bundle_json_meta("[1,2,3]", v2).ok(), "root must be an object");

    format::JsonMeta m;
    TEST_ASSERT(format::JsonMeta::parse(kQwen4Json, &m).ok() && m.valid(), "JsonMeta::parse");
    uint64_t vocab = 0;
    int64_t  neg = 0;
    std::string kind, dims;
    double fcv = 0.0;
    TEST_ASSERT(m.get_u64("/tokenizer/vocab_size", &vocab).ok() && vocab == 248320, "get_u64");
    TEST_ASSERT(m.get_i64("/tokenizer/vocab_size", &neg).ok() && neg == 248320, "get_i64");
    TEST_ASSERT(m.get_string("/tokenizer/kind", &kind).ok() && kind == "qwen4_tiktoken", "get_string");
    TEST_ASSERT(m.get_double("/family_config_version", &fcv).ok() && fcv == 1.0, "get_double widens ints");
    TEST_ASSERT(m.get_object_json("/dims", &dims).ok() && dims == R"({"hidden_size":2048})", "get_object_json");
    const Status miss = m.get_u64("/dims/num_layers", &vocab);
    TEST_ASSERT(!miss.ok() && miss.message.find("/dims/num_layers") != std::string::npos, "missing key named");
    TEST_ASSERT(!m.get_u64("/tokenizer/kind", &vocab).ok(), "type mismatch");
    TEST_ASSERT(m.has("/dims") && !m.has("/nope") && m.is_object("") && !m.is_object("/family"), "has / is_object");
    TEST_ASSERT(format::model_family_from_name("qwen4") == ModelFamily::Qwen4 &&
                format::model_family_name(ModelFamily::Inkling2) == "inkling2" &&
                format::model_family_name(ModelFamily::Unknown).empty() &&
                format::model_family_from_name("bogus") == ModelFamily::Unknown, "family names");
    format::JsonMeta moved = std::move(m);
    TEST_ASSERT(moved.valid() && !format::JsonMeta{}.valid(), "JsonMeta move / default invalid");
    std::printf("  -> PASS\n");
}

// Verifies every tensor of `b` through the loader's views (host or device-resident).
void expect_synth_v2_contents(const BundleMmap& m, const SynthBundle& b, CudaStream* stream) {
    const TensorEntry* wa  = m.find_tensor("w.a");
    const TensorEntry* mtp = m.find_tensor("w.mtp");
    const TensorEntry* ple = m.find_tensor("ple.table");
    TEST_ASSERT(wa && mtp && ple && !m.find_tensor("nope"), "find_tensor");
    TEST_ASSERT(!wa->unwired && !mtp->unwired && ple->unwired, "unwired flag");
    TEST_ASSERT(mtp->desc.tensor_flags == kTensorMtpModule, "v2 tensor_flags preserved");
    TEST_ASSERT(wa->data.valid() && mtp->data.valid() && mtp->aux.valid() && ple->data.valid(), "views valid");
    const std::vector<uint8_t> a = fetch(wa->data, stream);
    TEST_ASSERT(std::memcmp(a.data(), b.wired.data(), 4096) == 0, "wired payload");
    const std::vector<uint8_t> x = fetch(mtp->aux, stream);
    TEST_ASSERT(std::memcmp(x.data(), b.wired.data() + 4096 + 256, 128) == 0, "wired aux");
    TEST_ASSERT(ple->data.host_ptr != nullptr && std::memcmp(ple->data.host_ptr, b.unwired.data(), 32768) == 0,
                "unwired payload is addressed relative to unwired_data_offset");
    TEST_ASSERT(m.unwired_host_ptr() == ple->data.host_ptr, "unwired_host_ptr == first unwired tensor");
    const BufferView s = m.unwired_slice(1024, 512);
    TEST_ASSERT(s.valid() && s.host_ptr == static_cast<const uint8_t*>(m.unwired_host_ptr()) + 1024, "unwired_slice");
    TEST_ASSERT(!m.unwired_slice(m.unwired_mapped_bytes() - 4, 8).valid(), "unwired_slice OOB");
    TEST_ASSERT(!m.unwired_slice(UINT64_MAX, 2).valid() && !m.unwired_slice(2, UINT64_MAX).valid(), "slice overflow");
    TEST_ASSERT(!m.unwired_slice(0, 0).valid(), "empty slice invalid");
}

void test_v1_load(const std::string& dir, CudaDevice* dev) {
    std::printf("[TEST 5] synthetic v1 bundle load (ignored bytes, tensor_flags forced 0), device=%s...\n",
                dev ? "yes" : "no");
    for (const char (*magic)[8] : {&kStatorMagic, &kDynamoMagic}) {
        SynthBundle b = make_v1_bundle(*magic);
        const std::string path = dir + "/v1.bundle";
        write_bundle(path, b);

        BundleInfo peek{};
        TEST_ASSERT(peek_bundle_info(path, &peek).ok(), "peek v1");
        TEST_ASSERT(peek.family == ModelFamily::Inkling2 && peek.path == path && !peek.json_meta.empty(), "peek fields");
        TEST_ASSERT(peek.is_stator_magic == (magic == &kStatorMagic), "peek magic");

        std::unique_ptr<CudaStream> stream;
        if (dev) TEST_ASSERT(CudaStream::create(*dev, &stream).ok(), "stream");
        std::unique_ptr<BundleMmap> m;
        BundleLoadOptions opts{};
        opts.verify_xxh64_checksums = true;  // v1 descs carry checksum 0 => nothing to verify, must not fail
        const Status st = BundleMmap::load(path, dev, opts, &m);
        if (!st.ok()) std::fprintf(stderr, "  load: %s\n", st.message.c_str());
        TEST_ASSERT(st.ok() && m != nullptr, "v1 load");
        TEST_ASSERT(m->info().family == ModelFamily::Inkling2 && m->info().unwired_data_bytes == 0, "v1 info");
        TEST_ASSERT(m->unwired_mapped_bytes() == 0 && m->unwired_host_ptr() == nullptr, "v1 has no unwired mapping");
        TEST_ASSERT(m->wired_mapped_bytes() == b.hdr.data_bytes, "wired mapped bytes");
        TEST_ASSERT(m->wired_on_device() == (dev != nullptr), "wired residency");
        TEST_ASSERT(m->json_metadata() == b.json, "v1 JSON passthrough");
        TEST_ASSERT(m->load_stats().bytes_read == b.hdr.data_bytes, "every wired byte read exactly once");
        const TensorEntry* t0 = m->find_tensor("t0");
        const TensorEntry* t1 = m->find_tensor("t1");
        TEST_ASSERT(t0 && t1 && !m->find_tensor("t2"), "find_tensor");
        TEST_ASSERT(t0->desc.tensor_flags == 0 && !t0->unwired, "v1 tensor_flags forced to 0");
        TEST_ASSERT(t0->data.valid(), "t0 view valid");
        const std::vector<uint8_t> p0 = fetch(t0->data, stream.get());
        TEST_ASSERT(std::memcmp(p0.data(), b.wired.data(), 8192) == 0, "t0 payload");
        TEST_ASSERT(t1->aux.valid() && t1->aux.size == 40, "t1 aux view");
        const std::vector<uint8_t> a1 = fetch(t1->aux, stream.get());
        TEST_ASSERT(std::memcmp(a1.data(), b.wired.data() + 8792, 40) == 0, "t1 aux payload");
        TEST_ASSERT(m->wired_slice(0, 8192).valid() && !m->wired_slice(m->wired_mapped_bytes(), 1).valid(), "wired_slice");

        // Host-resident (device == nullptr) views carry host_ptr and dev_addr == host address.
        if (!dev) {
            TEST_ASSERT(t0->data.host_ptr != nullptr && t0->data.buffer == nullptr, "host_ptr-only view");
            TEST_ASSERT(t0->data.dev_addr == reinterpret_cast<uintptr_t>(t0->data.host_ptr), "dev_addr == host");
            TEST_ASSERT(m->wired_data_ptr() == t0->data.host_ptr, "wired_data_ptr");
        }
    }
    std::printf("  -> PASS\n");
}

void test_v2_load(const std::string& dir, CudaDevice* dev) {
    std::printf("[TEST 6] synthetic v2 bundle with wired + unwired slabs, device=%s...\n", dev ? "yes" : "no");
    if (!format::json_meta_backend_available()) {
        std::printf("  -> SKIP (simdjson unavailable; v2 loads require JSON validation)\n");
        return;
    }
    std::unique_ptr<CudaStream> stream;
    if (dev) TEST_ASSERT(CudaStream::create(*dev, &stream).ok(), "stream");

    for (const char (*magic)[8] : {&kStatorMagic, &kDynamoMagic}) {
        SynthBundle b = make_v2_bundle(kQwen4Json, *magic);
        const std::string path = dir + "/v2.bundle";
        write_bundle(path, b);

        BundleLoadOptions opts{};
        opts.verify_xxh64_checksums = true;
        opts.require_nonzero_blake3 = true;
        std::unique_ptr<BundleMmap> m;
        Status st = BundleMmap::load(path, dev, opts, &m);
        if (!st.ok()) std::fprintf(stderr, "  load: %s\n", st.message.c_str());
        TEST_ASSERT(st.ok(), "v2 load");
        TEST_ASSERT(m->info().family == ModelFamily::Qwen4, "v2 family");
        TEST_ASSERT(m->info().is_stator_magic == (magic == &kStatorMagic), "v2 magic");
        TEST_ASSERT(m->wired_mapped_bytes() == b.hdr.data_bytes, "wired bytes");
        TEST_ASSERT(m->unwired_mapped_bytes() == b.hdr.unwired_data_bytes, "unwired bytes");
        expect_synth_v2_contents(*m, b, stream.get());
        m.reset();

        // Unwired slab: demand-paged, with and without prefault; wired demand-mapped (no streaming).
        opts.prefault_unwired = true;
        TEST_ASSERT(BundleMmap::load(path, nullptr, opts, &m).ok(), "v2 host-only prefault load");
        expect_synth_v2_contents(*m, b, nullptr);
        m.reset();

        opts.prefault_unwired      = false;
        opts.wire_weights_on_start = false;
        TEST_ASSERT(BundleMmap::load(path, dev, opts, &m).ok(), "v2 demand-mapped wired load");
        TEST_ASSERT(!m->wired_on_device() && m->load_stats().bytes_read == 0, "no streaming in mmap mode");
        expect_synth_v2_contents(*m, b, nullptr);
        m.reset();
    }

    // The DYNAMO01 magic with the dynamo JSON schema string loads too.
    SynthBundle d = make_v2_bundle(kQwen4JsonDynamoSchema, kDynamoMagic);
    write_bundle(dir + "/v2d.bundle", d);
    std::unique_ptr<BundleMmap> m;
    TEST_ASSERT(BundleMmap::load(dir + "/v2d.bundle", dev, BundleLoadOptions{}, &m).ok(), "dynamo schema + magic");
    std::printf("  -> PASS\n");
}

void test_wired_streaming(const std::string& dir, CudaDevice* dev) {
    std::printf("[TEST 7] wired streaming: bounce sizes x O_DIRECT/buffered x device/host, 16 MiB boundary...\n");
    std::unique_ptr<CudaStream> stream;
    if (dev) TEST_ASSERT(CudaStream::create(*dev, &stream).ok(), "stream");

    // Wired slab of 16 MiB + 32 KiB (default bounce => 2 chunks, second one a 32 KiB tail) with a recognizable,
    // non-repeating pattern; tensors straddle the 16 MiB boundary.
    const uint64_t kBig = (16ULL << 20) + 32768;
    SynthBundle b;
    b.hdr.format_version = kFormatVersionV1;
    b.wired.resize(kBig);
    uint64_t x = 0x9E3779B97F4A7C15ULL;
    for (auto& byte : b.wired) {
        x = x * 6364136223846793005ULL + 1442695040888963407ULL;
        byte = static_cast<uint8_t>(x >> 56);
    }
    b.descs.push_back(make_desc("lo", 0, (16ULL << 20) - 4096));
    b.descs.push_back(make_desc("straddle", (16ULL << 20) - 4096, 8192));
    b.descs.push_back(make_desc("hi", (16ULL << 20) + 4096, 16384));
    b.json = "{}";
    layout(b);
    const std::string path = dir + "/big.bundle";
    write_bundle(path, b);

    struct Mode { uint64_t bounce; bool direct; bool use_dev; };
    const Mode modes[] = {
        {kWiredBounceBytes, true, true},   {kWiredBounceBytes, false, true},
        {kWiredBounceBytes, true, false},  {4096, true, true},
        {4096 + 100, true, false},         {12288, false, false},
        {64 * 1024, true, true},           {1 << 20, true, false},
        {1, true, false} /* rounds up to one 4 KiB granule */, {UINT64_MAX, true, false} /* clamps to the slab */,
    };
    for (const Mode& md : modes) {
        if (md.use_dev && dev == nullptr) continue;
        BundleLoadOptions opts{};
        opts.bounce_bytes    = md.bounce;
        opts.allow_direct_io = md.direct;
        std::unique_ptr<BundleMmap> m;
        const Status st = BundleMmap::load(path, md.use_dev ? dev : nullptr, opts, &m);
        if (!st.ok()) std::fprintf(stderr, "  load: %s\n", st.message.c_str());
        TEST_ASSERT(st.ok(), "streaming load");
        const BundleLoadStats& ls = m->load_stats();
        TEST_ASSERT(ls.bytes_read == b.hdr.data_bytes, "bytes_read == wired size");
        TEST_ASSERT(ls.bounce_bytes % 4096 == 0 && ls.bounce_bytes >= 4096 && ls.bounce_bytes <= b.hdr.data_bytes,
                    "bounce clamped to a 4 KiB multiple within the slab");
        if (md.bounce == kWiredBounceBytes) {
            TEST_ASSERT(ls.bounce_bytes == kWiredBounceBytes && ls.read_calls >= 2, "16 MiB boundary => >= 2 reads");
        }
        if (!md.direct) TEST_ASSERT(!ls.used_direct_io, "direct IO disabled");
        TEST_ASSERT(m->wired_on_device() == md.use_dev, "residency");

        const std::vector<uint8_t> whole = fetch(m->wired_slice(0, b.hdr.data_bytes), stream.get());
        TEST_ASSERT(whole == b.wired, "byte-exact wired slab");
        for (const auto& t : m->tensors()) {
            TEST_ASSERT(t.data.valid() && t.data.size == t.desc.byte_length, "tensor view");
            const std::vector<uint8_t> got = fetch(t.data, stream.get());
            TEST_ASSERT(std::memcmp(got.data(), b.wired.data() + t.desc.data_offset, got.size()) == 0, "tensor bytes");
        }
        std::printf("  mode bounce=%llu direct=%d dev=%d -> used_direct_io=%d rejected=%d reads=%llu\n",
                    static_cast<unsigned long long>(md.bounce), md.direct ? 1 : 0, md.use_dev ? 1 : 0,
                    ls.used_direct_io ? 1 : 0, ls.direct_io_rejected ? 1 : 0,
                    static_cast<unsigned long long>(ls.read_calls));
    }
    std::filesystem::remove(path);
    std::printf("  -> PASS\n");
}

void test_load_rejections(const std::string& dir) {
    std::printf("[TEST 8] loader rejections...\n");
    const std::string path = dir + "/bad.bundle";
    auto expect_load_fail = [&](const SynthBundle& b, const char* needle, const char* what) {
        write_bundle(path, b);
        std::unique_ptr<BundleMmap> m;
        BundleLoadOptions opts{};
        opts.verify_xxh64_checksums = true;
        const Status st = BundleMmap::load(path, nullptr, opts, &m);
        if (st.ok() || st.message.find(needle) == std::string::npos) {
            std::fprintf(stderr, "  '%s': ok=%d msg=%s\n", what, st.ok() ? 1 : 0, st.message.c_str());
        }
        TEST_ASSERT(!st.ok() && st.message.find(needle) != std::string::npos, what);
        TEST_ASSERT(m == nullptr, "failed load leaves out untouched");
    };

    { SynthBundle b = make_v1_bundle(); b.descs[0].data_offset = 64; expect_load_fail(b, "128 B aligned", "v1 data align"); }
    { SynthBundle b = make_v1_bundle(); b.descs[1].byte_length = b.hdr.data_bytes; expect_load_fail(b, "exceeds", "v1 bounds"); }
    { SynthBundle b = make_v1_bundle(); b.descs[1].data_offset = UINT64_MAX - 127; b.descs[1].byte_length = 256;
      expect_load_fail(b, "exceeds", "payload offset+len overflow"); }
    { SynthBundle b = make_v1_bundle(); b.descs[1].aux_bytes = UINT64_MAX; expect_load_fail(b, "aux exceeds", "aux overflow"); }
    { SynthBundle b = make_v1_bundle(); b.descs[1] = b.descs[0]; expect_load_fail(b, "duplicate", "duplicate name"); }
    { SynthBundle b = make_v1_bundle(); b.descs[0].name[0] = '\0'; expect_load_fail(b, "tensor name", "empty name"); }
    { SynthBundle b = make_v1_bundle(); std::memset(b.descs[0].name, 'x', sizeof(b.descs[0].name));
      expect_load_fail(b, "tensor name", "unterminated name"); }
    { SynthBundle b = make_v1_bundle(); b.hdr.table_bytes -= 256; expect_load_fail(b, "table_bytes", "table bytes"); }
    { SynthBundle b = make_v1_bundle(); b.hdr.magic[0] = 'X'; expect_load_fail(b, "magic", "bad magic"); }
    {   // v1 never sees an unwired slab even when padding claims one: an "unwired" tensor flag is ignored
        SynthBundle b = make_v1_bundle();
        b.descs[0].tensor_flags = kTensorUnwired;
        write_bundle(path, b);
        std::unique_ptr<BundleMmap> m;
        TEST_ASSERT(BundleMmap::load(path, nullptr, BundleLoadOptions{}, &m).ok() &&
                    !m->find_tensor("t0")->unwired, "v1 kTensorUnwired ignored");
    }
    {   // XXH64 mismatch detected when verification is on
        SynthBundle b = make_v1_bundle();
        b.descs[0].checksum_xxh64 = 0x1234;
        expect_load_fail(b, "XXH64", "xxh64 mismatch");
        b.descs[0].checksum_xxh64 = format::xxh64_hash(b.wired.data(), 8192);
        write_bundle(path, b);
        std::unique_ptr<BundleMmap> m;
        BundleLoadOptions opts{};
        opts.verify_xxh64_checksums = true;
        TEST_ASSERT(BundleMmap::load(path, nullptr, opts, &m).ok(), "xxh64 match passes");
        opts.wire_weights_on_start = false;
        TEST_ASSERT(BundleMmap::load(path, nullptr, opts, &m).ok(), "xxh64 match passes (demand-mapped)");
    }
    {   // require_nonzero_blake3
        SynthBundle b = make_v1_bundle();
        write_bundle(path, b);
        std::unique_ptr<BundleMmap> m;
        BundleLoadOptions opts{};
        opts.require_nonzero_blake3 = true;
        TEST_ASSERT(!BundleMmap::load(path, nullptr, opts, &m).ok(), "all-zero model_fp rejected");
    }
    {   // truncated file
        SynthBundle b = make_v1_bundle();
        write_bundle(path, b);
        TEST_ASSERT(::truncate(path.c_str(), static_cast<off_t>(b.hdr.total_file_bytes - kPageAlign)) == 0,
                    "truncate");
        std::unique_ptr<BundleMmap> m;
        const Status st = BundleMmap::load(path, nullptr, BundleLoadOptions{}, &m);
        TEST_ASSERT(!st.ok() && st.message.find("truncated") != std::string::npos, "truncated file");
        BundleInfo bi{};
        TEST_ASSERT(!peek_bundle_info(path, &bi).ok(), "peek rejects truncated file");
    }
    {   // tiny / empty / garbage files
        for (size_t n : {size_t(0), size_t(100), size_t(4095)}) {
            std::ofstream os(path, std::ios::binary | std::ios::trunc);
            const std::string junk(n, 'Z');
            os.write(junk.data(), static_cast<std::streamsize>(junk.size()));
            os.close();
            std::unique_ptr<BundleMmap> m;
            const Status st = BundleMmap::load(path, nullptr, BundleLoadOptions{}, &m);
            TEST_ASSERT(!st.ok() && st.code == ErrorCode::FormatError, "file smaller than header");
        }
        std::ofstream os(path, std::ios::binary | std::ios::trunc);
        const std::string junk(8192, 'Z');
        os.write(junk.data(), static_cast<std::streamsize>(junk.size()));
        os.close();
        std::unique_ptr<BundleMmap> m;
        TEST_ASSERT(!BundleMmap::load(path, nullptr, BundleLoadOptions{}, &m).ok(), "garbage header");
    }
    {   // missing file / null out
        std::unique_ptr<BundleMmap> m;
        const Status st = BundleMmap::load(dir + "/does-not-exist.bundle", nullptr, BundleLoadOptions{}, &m);
        TEST_ASSERT(!st.ok() && st.code == ErrorCode::IoError, "missing file => IoError");
        TEST_ASSERT(BundleMmap::load(path, nullptr, BundleLoadOptions{}, nullptr).code == ErrorCode::InvalidArgument,
                    "null out");
        BundleInfo bi{};
        TEST_ASSERT(peek_bundle_info(dir + "/does-not-exist.bundle", &bi).code == ErrorCode::IoError, "peek missing");
        TEST_ASSERT(peek_bundle_info(path, nullptr).code == ErrorCode::InvalidArgument, "peek null out");
    }

    if (format::json_meta_backend_available()) {
        { SynthBundle b = make_v2_bundle(); b.descs[0].aux_offset = 64; b.descs[0].aux_bytes = 64;
          expect_load_fail(b, "aux_offset not 128", "v2 aux align"); }
        { SynthBundle b = make_v2_bundle(); b.descs[2].byte_length = b.hdr.unwired_data_bytes + 128;
          expect_load_fail(b, "exceeds", "unwired tensor bounds"); }
        { SynthBundle b = make_v2_bundle(); b.descs[2].data_offset = UINT64_MAX - 127; b.descs[2].byte_length = 256;
          expect_load_fail(b, "exceeds", "unwired offset+len overflow"); }
        { SynthBundle b = make_v2_bundle(); b.descs[0].tensor_flags = 1u << 5;
          expect_load_fail(b, "reserved tensor_flags", "reserved flags"); }
        {   // wired tensor addressed past the wired slab (would land in the unwired slab) is rejected
            SynthBundle b = make_v2_bundle();
            b.descs[0].data_offset = b.hdr.data_bytes;
            expect_load_fail(b, "exceeds", "wired tensor into unwired slab");
        }
        {   // unwired tensor in a bundle without an unwired slab
            SynthBundle b = make_v2_bundle();
            b.unwired.clear();
            b.hdr.unwired_data_offset = 0;
            b.hdr.unwired_data_bytes  = 0;
            layout(b);
            expect_load_fail(b, "without an unwired slab", "unwired w/o slab");
        }
        {   // JSON family mismatch with the header
            SynthBundle b = make_v2_bundle(
                R"({"schema":"stator.bundle/v2","family":"inkling2","family_config_version":1,"tokenizer":{"kind":"t"}})");
            expect_load_fail(b, "family", "json family mismatch");
        }
        {   // missing required JSON key is named
            SynthBundle b = make_v2_bundle(R"({"schema":"stator.bundle/v2","family":"qwen4","tokenizer":{"kind":"t"}})");
            expect_load_fail(b, "family_config_version", "json missing key");
            BundleInfo bi{};
            const Status st = peek_bundle_info(path, &bi);
            TEST_ASSERT(!st.ok() && st.message.find("family_config_version") != std::string::npos,
                        "peek_bundle_info validates v2 JSON");
        }
        {   // xxh64 mismatch on an unwired tensor
            SynthBundle b = make_v2_bundle();
            b.descs[2].checksum_xxh64 ^= 1;
            expect_load_fail(b, "XXH64", "unwired xxh64");
        }
    }
    std::printf("  -> PASS\n");
}

void test_real_bundle() {
    const char* env = std::getenv("STATOR_TEST_BUNDLE");
    if (env == nullptr || env[0] == '\0') {
        std::printf("[TEST 9] real bundle... -> SKIP (set STATOR_TEST_BUNDLE=<path.stator|.dynamo>)\n");
        return;
    }
    const std::string path = env;
    std::printf("[TEST 9] real bundle %s...\n", path.c_str());
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        std::printf("  -> SKIP (not readable)\n");
        return;
    }
    ::close(fd);

    BundleInfo bi{};
    Status st = peek_bundle_info(path, &bi);
    if (!st.ok()) std::fprintf(stderr, "  peek: %s\n", st.message.c_str());
    TEST_ASSERT(st.ok(), "real peek");

    BundleLoadOptions opts{};
    opts.wire_weights_on_start = false;  // demand-map: do not pull a multi-GB slab into RAM for a unit test
    std::unique_ptr<BundleMmap> m;
    st = BundleMmap::load(path, nullptr, opts, &m);
    if (!st.ok()) std::fprintf(stderr, "  load: %s\n", st.message.c_str());
    TEST_ASSERT(st.ok(), "real bundle load");
    TEST_ASSERT(m->wired_mapped_bytes() == m->header().data_bytes, "real wired slab");

    std::vector<const TensorEntry*> with_sum;
    for (const auto& t : m->tensors()) {
        if (t.desc.checksum_xxh64 != 0 && t.desc.byte_length > 0) with_sum.push_back(&t);
    }
    std::sort(with_sum.begin(), with_sum.end(),
              [](const TensorEntry* a, const TensorEntry* b) { return a->desc.byte_length < b->desc.byte_length; });
    uint32_t checked = 0;
    uint64_t budget  = 512ULL << 20;
    for (const TensorEntry* tp : with_sum) {
        const TensorEntry& t = *tp;
        const uint64_t len = t.desc.byte_length;
        if (checked >= 16 || len > budget) break;
        budget -= len;
        const uint64_t got = format::xxh64_hash(t.data.host_ptr, static_cast<size_t>(len));
        TEST_ASSERT(got == t.desc.checksum_xxh64, "XXH64 matches packer checksum");
        ++checked;
    }
    std::printf("  -> PASS (%zu tensors, %.2f GiB wired, %u XXH64 verified)\n", m->tensors().size(),
                static_cast<double>(m->wired_mapped_bytes()) / double(1ULL << 30), checked);
}

std::string scratch_dir(const char* argv0) {
    if (const char* e = std::getenv("STATOR_TEST_SCRATCH_DIR"); e && e[0]) return e;
    std::filesystem::path p(argv0 ? argv0 : "");
    std::filesystem::path base = p.has_parent_path() ? p.parent_path() : std::filesystem::current_path();
    return (base / "test_format_scratch").string();
}

} // namespace

int main(int argc, char** argv) {
    (void)argc;
    std::printf("=== stator_format (`.stator` / `.dynamo` v1/v2) test suite ===\n");
    const std::string dir = scratch_dir(argv[0]);
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);
    TEST_ASSERT(!ec, "create scratch dir");

    // A CudaDevice is optional: without one only the host-resident variants run.
    std::unique_ptr<CudaDevice> dev;
    if (!CudaDevice::create(&dev, 0).ok()) {
        dev.reset();
        std::printf("note: no CudaDevice available; device-resident variants skipped\n");
    }

    test_hashes();
    test_decode_header();
    test_layout_validation();
    test_json_meta();
    test_v1_load(dir, nullptr);
    test_v2_load(dir, nullptr);
    test_wired_streaming(dir, nullptr);
    if (dev) {
        test_v1_load(dir, dev.get());
        test_v2_load(dir, dev.get());
        test_wired_streaming(dir, dev.get());
    }
    test_load_rejections(dir);
    test_real_bundle();

    std::filesystem::remove_all(dir, ec);
    std::printf("=== ALL test_format SUITES PASSED ===\n");
    return 0;
}
