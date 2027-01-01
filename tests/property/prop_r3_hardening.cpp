// tests/property/prop_r3_hardening.cpp — targeted regressions + seeded property tests (host only) for:
//   1. the golden `.safetensors` prompt reader (server/safetensors_ids.hpp): per-tensor scoping, extents inside the file;
//   2. the 64-bit tile / visibility geometry of mg_prefill_gqa_attn_kvreuse_kernel, against a brute-force oracle;
//   3. mg_c2r1_tap_span over the whole uint32 range, and MgTapClipScope.
// Build with -fsanitize=undefined to check that none of it overflows.

#include "models/muse_glimmer/mg_c2r1_helpers.hpp"
#include "prop_runner.hpp"
#include "server/safetensors_ids.hpp"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace stator;
using namespace stator::muse_glimmer;
using prop::Rng;
using Prompts = std::vector<std::vector<int32_t>>;

int g_checks = 0;
int g_fail   = 0;

#define CHECK(cond)                                                                \
    do {                                                                           \
        ++g_checks;                                                                \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_fail;                                                              \
        }                                                                          \
    } while (0)

// =====================================================================================================================
// 1. Safetensors prompt reader
// =====================================================================================================================
std::string make_file(const std::string& header, const std::string& payload) {
    const uint64_t n = header.size();
    std::string    f(sizeof(n), '\0');
    std::memcpy(f.data(), &n, sizeof(n));
    return f + header + payload;
}

bool read_bytes(const std::string& file, Prompts* out, std::string* err) {
    std::istringstream in(file, std::ios::binary);
    return cli::read_safetensors_prompt_ids(in, out, err);
}

bool rejects(const std::string& file) {
    Prompts     out = {{-7}};
    std::string err;
    return !read_bytes(file, &out, &err) && !err.empty() && out == Prompts{{-7}};
}

const std::string& payload16() {
    static const std::string p(16, '\1');
    return p;
}

// A file whose only tensor is ids_0 with the given data_offsets text and a 16-byte payload.
std::string one_tensor(const std::string& offsets) {
    return make_file(R"({"ids_0":{"dtype":"I32","shape":[4],"data_offsets":)" + offsets + "}}", payload16());
}

void test_safetensors_targeted() {
    Prompts     out;
    std::string err;
    CHECK(read_bytes(one_tensor("[0,16]"), &out, &err) && out == Prompts{std::vector<int32_t>(4, 0x01010101)});
    CHECK(read_bytes(one_tensor(" [ 4 ,\n 16 ] "), &out, &err) && out.size() == 1u && out[0].size() == 3u);
    CHECK(read_bytes(one_tensor("[16,16]"), &out, &err) && out.size() == 1u && out[0].empty());

    // ids_0 has no data_offsets of its own: a sibling's, or one in nested / quoted text, must not be picked up.
    const std::string sib = R"("z":{"dtype":"I32","shape":[4],"data_offsets":[0,16]})";
    for (const char* body : {R"({"dtype":"I32","shape":[4]})", "{}", R"({"x":{"data_offsets":[0,16]}})",
                             R"({"note":"\"data_offsets\":[0,16]"})", R"(["data_offsets",[0,16]])", "null"})
        CHECK(rejects(make_file(std::string(R"({"ids_0":)") + body + "," + sib + "}", payload16())));
    // A tensor name that only occurs inside the metadata is not a tensor.
    CHECK(rejects(make_file(R"({"__metadata__":{"k":"\"ids_0\""},)" + sib + "}", payload16())));
    CHECK(rejects(make_file(R"({"__metadata__":{"ids_0":"v"},)" + sib + "}", payload16())));

    for (const char* off : {"[16,0]", "[-4,16]", "[0,-1]", "[0,17]", "[0,15]", "[0,20]", "[16,20]", "[20,20]",
                            "[18446744073709551612,18446744073709551612]", "[0,18446744073709551612]",
                            "[18446744073709551612,4]", "[0,18446744073709551616]", "[0,1073741824]", "[a,b]", "[0x0,16]",
                            "[0,16.0]", "[0,1e1]", "[0]", "[]", "[0,8,16]", "[0 16]", "[,]", "[\"0\",\"16\"]", "{}", "16",
                            "\"[0,16]\"", "[0,16", "[0,16}", "[[0,16]]"})
        CHECK(rejects(one_tensor(off)));

    CHECK(rejects(make_file(R"({"ids_0":{"data_offsets":[0,4],"data_offsets":[4,8]}})", payload16())));
    CHECK(rejects(make_file(R"({"ids_0":{"data_offsets":[0,4]},"ids_0":{"data_offsets":[4,8]}})", payload16())));
    // Overlapping tensors would let a small file claim its payload any number of times.
    CHECK(rejects(make_file(R"({"ids_0":{"data_offsets":[0,16]},"ids_1":{"data_offsets":[0,16]}})", payload16())));
    CHECK(rejects(make_file(R"({"ids_00":{"data_offsets":[0,16]}})", payload16())));
    CHECK(rejects(make_file("{}", "")) && rejects("") && rejects(std::string(7, '\0')) && rejects(std::string(8, '\0')));
    CHECK(rejects(std::string(8, '\xff') + "{}"));
    CHECK(rejects(std::string("\x00\x00\x00\x04\x00\x00\x00\x00{}", 10)));  // 64 MiB header claimed by a 10-byte file
    CHECK(rejects(make_file(R"({"ids_0":{"data_offsets":[0,16]},"d":)" + std::string(100000, '[') + "}", payload16())));

    // Extent rule at the byte cap and at the top of the 64-bit range.
    using cli::tensor_extent_ok;
    const uint64_t cap = cli::kMaxPromptTensorBytes;
    CHECK(tensor_extent_ok({0, cap}, 64, UINT64_MAX) && !tensor_extent_ok({0, cap + 4}, 64, UINT64_MAX));
    CHECK(!tensor_extent_ok({0, 0}, 65, 64) && tensor_extent_ok({0, 0}, 64, 64));
    CHECK(tensor_extent_ok({UINT64_MAX - 11, UINT64_MAX - 7}, 7, UINT64_MAX));
    CHECK(!tensor_extent_ok({UINT64_MAX - 11, UINT64_MAX - 7}, 8, UINT64_MAX));
}

void prop_safetensors(Rng& rng) {
    static const std::vector<std::string> kWs    = {"", " ", "\n", "\t ", "  "};
    static const std::vector<std::string> kNotes = {
        R"("note":"plain")", R"("note":"} { ] [ , : \" \\")", R"("n":[1,[2,{}]])", R"("note":"\"data_offsets\":[0,4]")",
        R"("n":{"data_offsets":[0,4]})"};
    // ---- well-formed files: shuffled members, whitespace and decoys, tensors in any order
    const uint32_t           n = static_cast<uint32_t>(rng.range(1, 6));
    Prompts                  want(n);
    std::string              payload;
    std::vector<std::string> entries = {R"("__metadata__":{"ids_0":"ids_1","k":"\"data_offsets\":[9,9]"})"};
    for (uint32_t i = 0; i < n; ++i) {
        want[i].resize(static_cast<size_t>(rng.below(9)));
        const size_t      a = payload.size(), bytes = want[i].size() * sizeof(int32_t);
        const std::string raw = [&] {
            const std::vector<uint8_t> v = rng.bytes(bytes);
            return std::string(v.begin(), v.end());
        }();
        if (bytes > 0) std::memcpy(want[i].data(), raw.data(), bytes);
        payload += raw;
        std::vector<std::string> m = {R"("dtype":"I32")", rng.pick(kNotes),
                                      "\"data_offsets\"" + rng.pick(kWs) + ":" + rng.pick(kWs) + "[" + rng.pick(kWs) +
                                          std::to_string(a) + rng.pick(kWs) + "," + std::to_string(payload.size()) +
                                          rng.pick(kWs) + "]"};
        std::swap(m[0], m[static_cast<size_t>(rng.below(3))]);
        std::swap(m[1], m[1 + static_cast<size_t>(rng.below(2))]);
        entries.push_back("\"ids_" + std::to_string(i) + "\":{" + m[0] + "," + rng.pick(kWs) + m[1] + "," + m[2] + "}");
    }
    for (size_t i = entries.size(); i > 1; --i) std::swap(entries[i - 1], entries[static_cast<size_t>(rng.below(i))]);
    std::string header = "{";
    for (size_t i = 0; i < entries.size(); ++i) header += (i > 0 ? "," : "") + rng.pick(kWs) + entries[i];
    header += "}" + std::string(static_cast<size_t>(rng.below(8)), ' ');
    const std::string file = make_file(header, payload);
    Prompts           got;
    std::string       err;
    CHECK(read_bytes(file, &got, &err) && got == want);

    // ---- truncation anywhere in the header or the payload is rejected
    CHECK(rejects(file.substr(0, static_cast<size_t>(rng.below(8 + header.size())))));
    if (!payload.empty()) CHECK(rejects(file.substr(0, file.size() - 1 - static_cast<size_t>(rng.below(payload.size())))));

    // ---- header corruption never crashes and never yields more data than the file holds
    std::string bad = file;
    for (uint64_t k = rng.range(1, 4); k > 0; --k) {
        static const std::string kJunk = "\"{}[],:\\0129-e \x80";
        bad[8 + static_cast<size_t>(rng.below(header.size()))] = kJunk[static_cast<size_t>(rng.below(kJunk.size()))];
    }
    if (read_bytes(bad, &got, &err)) {
        uint64_t total = 0;
        for (const auto& p : got) total += p.size() * sizeof(int32_t);
        CHECK(total <= payload.size());
    }

    // ---- arbitrary offsets: accepted iff a <= b, whole int32s, and inside the 16-byte payload
    const uint64_t a  = rng.chance(1, 2) ? rng.below(24) : prop::edge_u64(rng);
    const uint64_t b  = rng.chance(1, 2) ? rng.below(24) : prop::edge_u64(rng);
    const bool     ok = a <= b && b <= 16u && (b - a) % 4u == 0u;
    CHECK(rejects(one_tensor("[" + std::to_string(a) + "," + std::to_string(b) + "]")) == !ok);

    // ---- the extent rule against 128-bit arithmetic
    using U128 = unsigned __int128;
    const cli::TensorExtent e{prop::edge_u64(rng), prop::edge_u64(rng)};
    const uint64_t          base = prop::edge_u64(rng), size = prop::edge_u64(rng);
    const bool inside = U128(base) + e.end <= size && e.begin <= e.end && (e.end - e.begin) % 4u == 0u &&
                        e.end - e.begin <= cli::kMaxPromptTensorBytes;
    CHECK(cli::tensor_extent_ok(e, base, size) == inside);
}

// =====================================================================================================================
// 2. KV-reuse kernel geometry
// =====================================================================================================================
constexpr uint32_t kBK = 64u, kBM = 192u;

static_assert(mg_reuse_num_tiles(0, int64_t(INT32_MAX) + 1, kBK) == (1u << 25));
static_assert(mg_reuse_tile_base(-1, kBK) == -64 && mg_reuse_tile_base(127, kBK) == 64);

// Checks tile t0 of a CTA against the definition "row f sees key p iff lo(f) <= p <= base + f / g".
void check_tile(int64_t t0, uint32_t f0, uint32_t f_end, uint32_t g, int32_t base, bool paged, uint32_t cap,
                uint32_t window) {
    const auto key_lo = [&](int64_t qp) { return paged ? int64_t(0) : mg_c2r1_swa_key_lo64(qp, base, cap, window); };
    bool       all    = true;
    for (uint32_t f = f0; f < f0 + kBM; ++f) {  // includes the padding rows >= f_end
        const bool      valid = f < f_end;
        const int64_t   qp    = mg_reuse_row_pos(base, f, g);
        const MgKeySpan s     = mg_reuse_key_span(valid, qp, key_lo(qp), t0, kBK);
        // Oracle bounds, written out independently of the helpers.
        const int64_t hi   = int64_t(base) + f / g;
        const int64_t w_lo = window == 0u ? 0 : hi + 1 - int64_t(window);
        const int64_t lo   = paged ? 0 : std::max<int64_t>({0, w_lo, int64_t(base) - int64_t(cap)});
        bool          same = true;
        for (int32_t j = 0; j < int32_t(kBK); ++j) {
            const int64_t p   = t0 + j;
            const bool    vis = valid && p >= lo && p <= hi;
            same              = same && vis == (j >= s.lo && j <= s.hi);
            if (valid) all = all && vis;
        }
        CHECK(same);
        CHECK(s.lo >= 0 && s.lo <= int32_t(kBK) && s.hi >= -1 && s.hi < int32_t(kBK));
    }
    // The unmasked fast path is taken exactly when no row needs masking.
    CHECK(all == mg_reuse_full_tile(t0, kBK, mg_reuse_row_pos(base, f0, g),
                                    key_lo(mg_reuse_row_pos(base, f_end - 1u, g))));
}

void prop_reuse(Rng& rng) {
    const uint32_t g      = 1u << rng.below(6);
    const uint32_t T      = static_cast<uint32_t>(rng.range(1, 4160));
    const bool     paged  = rng.chance(1, 2);
    const uint32_t window = rng.chance(1, 8) ? 0u : static_cast<uint32_t>(rng.range(1, 4096));
    const uint32_t cap = rng.chance(1, 16) ? UINT32_MAX : std::max(1u, window) + static_cast<uint32_t>(rng.below(4200));
    int32_t        base = 0;
    switch (rng.below(4)) {
        case 0: base = static_cast<int32_t>(rng.below(8192)); break;
        case 1: base = INT32_MAX - static_cast<int32_t>(T) - static_cast<int32_t>(rng.below(130)); break;  // launcher max
        case 2: base = INT32_MAX - static_cast<int32_t>(rng.below(130)); break;  // beyond it: still no overflow
        default: base = static_cast<int32_t>(rng.below(uint64_t(INT32_MAX) + 1u)); break;
    }

    const uint32_t n_flat = T * g, n_cta = (n_flat + kBM - 1u) / kBM;
    const uint32_t f0     = (rng.chance(1, 2) ? n_cta - 1u : static_cast<uint32_t>(rng.below(n_cta))) * kBM;
    const uint32_t f_end  = std::min(f0 + kBM, n_flat);
    const int64_t  lo     = paged ? 0 : mg_c2r1_swa_key_lo64(mg_reuse_row_pos(base, f0, g), base, cap, window);
    const int64_t  blk_hi = mg_reuse_row_pos(base, f_end - 1u, g) + 1;
    const int64_t  bk     = int64_t(kBK);
    const int64_t  t_base = mg_reuse_tile_base(lo, kBK);
    const int64_t  n      = mg_reuse_num_tiles(t_base, blk_hi, kBK);
    CHECK(blk_hi == int64_t(base) + (f_end - 1u) / g + 1);
    CHECK(t_base <= lo && lo - t_base < bk && t_base % bk == 0);
    CHECK(n >= 1 && t_base + (n - 1) * bk < blk_hi && t_base + n * bk >= blk_hi);  // tight cover of every visible key
    // First / last / random tiles (a paged layer near INT32_MAX has 2^25 of them).
    for (int64_t it : {int64_t(0), int64_t(1), n - 2, n - 1, int64_t(rng.below(uint64_t(n)))})
        if (it >= 0 && it < n) check_tile(t_base + it * bk, f0, f_end, g, base, paged, cap, window);
    // A tile off the CTA's grid, negative origins included.
    const int64_t t0 = static_cast<int64_t>(rng.below(8192)) - 4096 + (rng.chance(1, 2) ? int64_t(base) : 0);
    check_tile(t0, f0, f_end, g, base, paged, cap, window);
}

void test_reuse_targeted() {
    // pos0 + T == INT32_MAX passes the launcher's check, but `blk_hi + 63` overflowed in 32 bits.
    CHECK(mg_reuse_num_tiles(0, int64_t(INT32_MAX), kBK) == (1u << 25));
    // Padding rows see nothing, whatever the tile origin (the old code computed -1 - t0).
    for (int64_t t0 : {int64_t(INT32_MIN), int64_t(-64), int64_t(0), int64_t(INT32_MAX), INT64_MAX}) {
        const MgKeySpan s = mg_reuse_key_span(false, INT64_MIN, INT64_MAX, t0, kBK);
        CHECK(s.lo == 0 && s.hi == -1);
    }
    // Negative origin: position 5 sees keys 0..5, all past a tile at -64 and j = 32..37 of a tile at -32.
    const MgKeySpan none = mg_reuse_key_span(true, 5, 0, -64, kBK), some = mg_reuse_key_span(true, 5, 0, -32, kBK);
    CHECK(none.lo == 64 && some.lo == 32 && some.hi == 37);
}

// =====================================================================================================================
// 3. Tap span + scope guard
// =====================================================================================================================
void prop_tap_span(Rng& rng) {
    const auto      edge  = [&] { return static_cast<uint32_t>(prop::edge_u64(rng)); };
    const uint32_t  r0    = edge(), rows = edge();
    const uint32_t  first = rng.chance(1, 3) ? r0 + static_cast<uint32_t>(rng.below(5)) - 2u : edge();
    const MgTapSpan s     = mg_c2r1_tap_span(r0, rows, first);
    const uint64_t  end   = uint64_t(r0) + rows, lo = std::max(r0, first);
    if (lo >= end) {
        CHECK(s.r0 == 0u && s.rows == 0u);
    } else {
        CHECK(s.r0 == lo && uint64_t(s.r0) + s.rows == end);
    }
}

// The clip must be 0 again after a normal exit, an early (error) return and an exception.
int clipped_pass(uint32_t& clip, uint32_t first, int mode) {
    const MgTapClipScope scope(clip, first);
    CHECK(clip == first);
    if (mode == 1) return 1;
    if (mode == 2) throw std::runtime_error("pass failed");
    return 0;
}

void prop_tap_scope(Rng& rng) {
    uint32_t  clip = 0u;
    const int mode = static_cast<int>(rng.below(3));
    try {
        CHECK(clipped_pass(clip, rng.next_u32(), mode) == mode);
    } catch (const std::runtime_error&) {
        CHECK(mode == 2);
    }
    CHECK(clip == 0u);
}

void test_tap_targeted() {
    CHECK(mg_c2r1_tap_span(UINT32_MAX - 3u, 8u, 0u).rows == 8u);  // used to wrap to an empty span
    CHECK(mg_c2r1_tap_span(UINT32_MAX, UINT32_MAX, UINT32_MAX).rows == UINT32_MAX);
    CHECK(mg_c2r1_tap_span(10u, 5u, 15u).rows == 0u && mg_c2r1_tap_span(10u, 5u, 14u).rows == 1u);
    CHECK(mg_c2r1_tap_span(10u, 0u, 0u).rows == 0u);
}

}  // namespace

int main() {
    test_safetensors_targeted();
    test_reuse_targeted();
    test_tap_targeted();
    Rng rng(0x57A2C2B3ULL);
    for (int i = 0; i < 4000; ++i) prop_safetensors(rng);
    for (int i = 0; i < 3000; ++i) prop_reuse(rng);
    for (int i = 0; i < 200000; ++i) prop_tap_span(rng);
    for (int i = 0; i < 1000; ++i) prop_tap_scope(rng);
    std::printf("prop_r3_hardening: %d checks, %d failures\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
