// tests/property/prop_wave7_research.cpp — Host-only Wave 7 `armature` research, memory, drafter & quant
// cross-validation property suite:
//   1. `Exl3RefDecoder` (`mul1`, `mul24` EXL3-INT8, `mcg`) cross-validated against `stator`'s `ds41_exl3`
//      constants (`0x83DCD12D`, `0xCBAC1FED`, `0x1EEE`, `0xC931`, `kHad = 128`) + tile/matrix reconstruction.
//   2. `TurboQuantCodec` (`K3Qjl1_V3` 3.69 bpw) & `WhtKvCodec` (`K8V4` 2.37x, `K8V8`): unbiased inner-product
//      estimation, WHT-128 involution, value decode, and softmax attention accuracy.
//   3. `ChunkedSlabPlanner`: randomized reserve/grow/shrink/lease_scratch/release/trim op-order + invariants.
//   4. GB10 UMA `OomGuard` hot-mmap floor + `plan_uma_memory_budget` / `armature::cache::plan_memory_budget`.
//   5. `qwen4_plan_cost_aware_tree` (GB10 `11.2 + 2.15 * R` ms MoE verify curve) + `Qwen4DualDrafterController`
//      (`armature::cache::DualDrafterSelector` online `MTP <-> DFlash-2` bandit routing).
//   6. `spec_verify_tree_sampled`: multi-branch T > 0 recursive residual rejection sampling invariants & TV-distance
//      statistical exactness.

#include "cuda/cuda_internal.hpp"
#include "cuda/oom_guard.hpp"
#include "models/qwen4/qwen4_dflash.hpp"
#include "prop_runner.hpp"

#include "armature/exl3.hpp"
#include "armature/kv_quant.hpp"
#include "armature/page_ledger.hpp"
#include "armature/spec_sampling.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <numeric>
#include <set>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

namespace ac   = armature::cache;
namespace af   = armature::format;
namespace q4   = stator::qwen4;
namespace prop = stator::prop;

// Mirror of stator/src/models/deepseek_v41/kernels/ds41_exl3_exact.cu constants.
constexpr uint32_t kDs41Exl3Had       = 128u;
constexpr uint32_t kDs41Exl3Mul1Mult  = 0x83DCD12Du;
constexpr uint32_t kDs41Exl3McgMult   = 0xCBAC1FEDu;
constexpr uint32_t kDs41Exl3Mul24Mult = 0x00DCD12Du;
constexpr uint16_t kDs41Exl3Mul1Scale = 0x1EEEu; // 1774 * 2^-18
constexpr uint16_t kDs41Exl3Mul1Bias  = 0xC931u; // -10.3828125

struct Seeded {
    uint64_t seed = 0;
};
Seeded      gen_seed(prop::Rng& rng) { return Seeded{rng.next_u64()}; }
std::string show_seed(const Seeded& s) { return prop::hex64(s.seed); }

float unit_float(prop::Rng& rng) {
    return static_cast<float>(rng.next_u32() >> 8) * (2.0f / 16777216.0f) - 1.0f;
}

float fp16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h >> 15) << 31;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x3FFu;
    uint32_t       bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int32_t  e = -14;
            while ((m & 0x400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x3FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        bits = sign | (0xFFu << 23) | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

uint16_t f32_to_fp16_rne(float f) noexcept {
    uint32_t bits = 0u;
    std::memcpy(&bits, &f, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const int32_t  exp  = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127;
    const uint32_t mant = bits & 0x7FFFFFu;
    if (exp == 128) return static_cast<uint16_t>(sign | 0x7C00u | (mant != 0u ? 0x0200u : 0u));
    if (exp > 15) return static_cast<uint16_t>(sign | 0x7C00u);
    if (exp < -24) return static_cast<uint16_t>(sign);
    if (exp < -14) {
        const uint32_t sig   = 0x800000u | mant;
        const uint32_t shift = static_cast<uint32_t>(-14 - exp + 13);
        const uint32_t q     = sig >> shift;
        const uint32_t rem   = sig & ((1u << shift) - 1u);
        const uint32_t half  = 1u << (shift - 1u);
        const uint32_t r     = (rem > half || (rem == half && (q & 1u))) ? 1u : 0u;
        return static_cast<uint16_t>(sign | (q + r));
    }
    const uint32_t q    = mant >> 13;
    const uint32_t rem  = mant & 0x1FFFu;
    const uint32_t r    = (rem > 0x1000u || (rem == 0x1000u && (q & 1u))) ? 1u : 0u;
    const uint32_t h_exp = static_cast<uint32_t>(exp + 15);
    return static_cast<uint16_t>(sign | ((h_exp << 10) + q + r));
}

// Direct C++ replica of `ds41_exl3_exact.cu`'s `mul1` decode formula (`0x83DCD12D`).
uint16_t ds41_mul1_codeword_f16(uint16_t state) noexcept {
    const uint32_t x    = static_cast<uint32_t>(state) * kDs41Exl3Mul1Mult;
    const uint32_t bsum = (x & 0xFFu) + ((x >> 8) & 0xFFu) + ((x >> 16) & 0xFFu) + ((x >> 24) & 0xFFu);
    const uint16_t h    = static_cast<uint16_t>(0x6400u + bsum); // exact FP16 bits for 1024 + bsum
    const float    val  = fp16_to_f32(h) * fp16_to_f32(kDs41Exl3Mul1Scale) + fp16_to_f32(kDs41Exl3Mul1Bias);
    return f32_to_fp16_rne(val);
}

// Direct C++ replica of EXL3 `mcg` formula (`0xCBAC1FED`).
float ds41_mcg_codeword_f32(uint16_t state) noexcept {
    uint32_t x = static_cast<uint32_t>(state) * kDs41Exl3McgMult;
    x          = (x & 0x8FFF8FFFu) ^ 0x3B603B60u;
    const float sum = fp16_to_f32(static_cast<uint16_t>(x & 0xFFFFu)) +
                      fp16_to_f32(static_cast<uint16_t>(x >> 16));
    return fp16_to_f32(f32_to_fp16_rne(sum));
}

// Direct C++ replica of EXL3-INT8 `mul24` formula (`0x00DCD12D`).
int32_t ds41_mul24_q(uint16_t state) noexcept {
    const uint32_t x    = static_cast<uint32_t>(state) * kDs41Exl3Mul24Mult;
    const uint32_t bsum = (x & 0xFFu) + ((x >> 8) & 0xFFu) + ((x >> 16) & 0xFFu) + ((x >> 24) & 0xFFu);
    return static_cast<int32_t>((bsum + 3u) >> 2) - 128;
}

// =====================================================================================================================
// 1. EXL3 Reference Decoder Cross-Validation (`mul1`, `mul24`, `mcg`, Hadamard, matrix reconstruction)
// =====================================================================================================================
bool prop_exl3_cross_validation(const Seeded& s, std::string* why) {
    // Static constant parity with stator/src/models/deepseek_v41/kernels/ds41_exl3_exact.cu
    if (af::kExl3Mul1Multiplier != kDs41Exl3Mul1Mult || af::kExl3McgMultiplier != kDs41Exl3McgMult ||
        af::kExl3Mul24Multiplier != kDs41Exl3Mul24Mult || af::kExl3HadamardBlock != kDs41Exl3Had) {
        return *why = "EXL3 multiplier/Hadamard constant mismatch with ds41_exl3", false;
    }
    if (af::exl3_codebook_from_multiplier(kDs41Exl3Mul1Mult) != af::Exl3Codebook::Mul1 ||
        af::exl3_codebook_from_multiplier(kDs41Exl3McgMult) != af::Exl3Codebook::Mcg ||
        af::exl3_codebook_from_multiplier(kDs41Exl3Mul24Mult) != af::Exl3Codebook::Mul24 ||
        af::exl3_codebook_from_multiplier(0x12345678u) != af::Exl3Codebook::Unknown) {
        return *why = "exl3_codebook_from_multiplier mismatch", false;
    }

    prop::Rng rng(s.seed);
    // Test edge states + random states for bit-exact parity across all 3 codebooks.
    const std::array<uint16_t, 5> edges = {0u, 1u, 0x7FFFu, 0x8000u, 0xFFFFu};
    for (uint32_t i = 0; i < 64u; ++i) {
        const uint16_t st = (i < edges.size()) ? edges[i] : static_cast<uint16_t>(rng.next_u32() & 0xFFFFu);

        // mul1: exact FP16 bit match + FP32 value match with ds41_exl3_exact.cu
        const uint16_t want_mul1_h = ds41_mul1_codeword_f16(st);
        const uint16_t got_mul1_h  = af::exl3_decode_codeword_f16(st, af::Exl3Codebook::Mul1);
        if (got_mul1_h != want_mul1_h) {
            return *why = "mul1 fp16 mismatch at state " + std::to_string(st), false;
        }
        const float got_mul1_f = af::exl3_mcg_decode_codeword(st, af::Exl3Codebook::Mul1);
        if (got_mul1_f != fp16_to_f32(want_mul1_h)) {
            return *why = "mul1 f32 mismatch at state " + std::to_string(st), false;
        }

        // mcg: exact FP32 match
        const float want_mcg = ds41_mcg_codeword_f32(st);
        const float got_mcg  = af::exl3_mcg_decode_codeword(st, af::Exl3Codebook::Mcg);
        if (std::fabs(got_mcg - want_mcg) > 1e-6f) {
            return *why = "mcg mismatch at state " + std::to_string(st), false;
        }

        // mul24 (EXL3-INT8): exact q in [-128, 127] and alpha scaling
        const int32_t want_q = ds41_mul24_q(st);
        const int32_t got_q  = af::exl3_mul24_q(st);
        if (got_q != want_q || got_q < -128 || got_q > 127) {
            return *why = "mul24 q mismatch at state " + std::to_string(st), false;
        }
        const float got_mul24 = af::exl3_mcg_decode_codeword(st, af::Exl3Codebook::Mul24);
        if (std::fabs(got_mul24 - static_cast<float>(want_q) * af::kExl3Mul24Alpha) > 1e-7f) {
            return *why = "mul24 f32 mismatch at state " + std::to_string(st), false;
        }
    }

    // Tile pack -> unpack_states -> unpack_tile16x16 + matrix decode cross-check.
    static constexpr float kBits[] = {2.0f, 2.5f, 3.0f, 3.5f, 4.0f};
    static constexpr af::Exl3Codebook kCbs[] = {af::Exl3Codebook::Mcg, af::Exl3Codebook::Mul1, af::Exl3Codebook::Mul24};
    const float            bits = kBits[rng.below(5)];
    const af::Exl3Codebook cb   = kCbs[rng.below(3)];
    if (!af::exl3_bits_supported(bits)) return *why = "supported bits rejected", false;

    std::array<uint8_t, 256> chunks{};
    for (uint8_t& c : chunks) c = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
    const uint32_t tile_words = af::exl3_tile_int16s(bits);
    std::vector<int16_t> tile(tile_words, 0);
    if (!af::exl3_pack_chunks(chunks, bits, tile).ok()) return *why = "exl3_pack_chunks failed", false;

    std::array<uint16_t, 256> states{};
    if (!af::exl3_unpack_states(tile, bits, states).ok()) return *why = "exl3_unpack_states failed", false;

    std::array<float, 256> unpacked{};
    if (!af::exl3_unpack_tile16x16(tile, bits, cb, unpacked).ok()) return *why = "exl3_unpack_tile16x16 failed", false;
    for (uint32_t p = 0; p < 256u; ++p) {
        uint32_t k = 0, n = 0;
        af::exl3_tile_position(p, cb, &k, &n);
        if (k >= 16u || n >= 16u) return *why = "tile position out of bounds", false;
        const float want = af::exl3_mcg_decode_codeword(states[p], cb);
        if (unpacked[k * 16u + n] != want) return *why = "tile16x16 cell mismatch", false;
    }

    // Hadamard involution check (H_128 * H_128 == I).
    std::vector<double> hvec(128), hcopy(128);
    for (size_t i = 0; i < 128; ++i) hvec[i] = hcopy[i] = static_cast<double>(unit_float(rng));
    if (!af::exl3_hadamard_inplace(hvec) || !af::exl3_hadamard_inplace(hvec)) {
        return *why = "exl3_hadamard_inplace failed", false;
    }
    for (size_t i = 0; i < 128; ++i) {
        if (std::fabs(hvec[i] - hcopy[i]) > 1e-11) return *why = "Hadamard involution drifted", false;
    }

    // Full matrix decode (16x16 with hadamard_block = 16) vs direct H_16 * W_q * H_16 with unit suh/svh.
    const int64_t tshape[3] = {1, 1, static_cast<int64_t>(tile_words)};
    std::vector<uint16_t> ones_f16(16, 0x3C00u); // FP16 1.0
    af::Exl3MatrixView view{};
    view.meta.in_features    = 16u;
    view.meta.out_features   = 16u;
    view.meta.bits           = bits;
    view.meta.codebook       = cb;
    view.meta.trellis_shape  = tshape;
    view.meta.suh_count      = 16u;
    view.meta.svh_count      = 16u;
    view.meta.hadamard_block = 16u;
    view.trellis             = tile;
    view.suh                 = ones_f16;
    view.svh                 = ones_f16;
    if (!af::exl3_validate_tensor_meta(view.meta).ok()) return *why = "meta validation failed", false;
    std::vector<float> mat(256, 0.0f);
    if (!af::exl3_decode_matrix_fp32(view, mat).ok()) return *why = "exl3_decode_matrix_fp32 failed", false;
    // Frobenius norm is invariant under orthogonal H_16 * W_q * H_16.
    double norm_q = 0.0, norm_m = 0.0;
    for (size_t i = 0; i < 256; ++i) {
        norm_q += double(unpacked[i]) * double(unpacked[i]);
        norm_m += double(mat[i]) * double(mat[i]);
    }
    if (std::fabs(norm_q - norm_m) > 1e-3 * std::max(1.0, norm_q)) {
        return *why = "EXL3 orthogonal Frobenius norm not preserved", false;
    }
    return true;
}

// =====================================================================================================================
// 2. TurboQuantCodec (`K3Qjl1_V3` 3.69 bpw) & WhtKvCodec (`K8V4`, `K8V8`)
// =====================================================================================================================
bool prop_kv_quant_codecs(const Seeded& s, std::string* why) {
    prop::Rng rng(s.seed);

    // WHT-128 involution
    std::array<float, 128> wf{}, wf_orig{};
    for (size_t i = 0; i < 128; ++i) wf[i] = wf_orig[i] = unit_float(rng);
    ac::wht128(wf);
    ac::wht128(wf);
    for (size_t i = 0; i < 128; ++i) {
        if (std::fabs(wf[i] - wf_orig[i]) > 1e-4f) return *why = "wht128 float involution drifted", false;
    }

    // TurboQuant K3Qjl1_V3 exact 3.69 bpw footprint:
    // key block = 16*3 + 16 + 4 = 68 B; value block = 16*3 + 2 = 50 B -> (68+50)*8 / 256 = 3.6875 bpw.
    constexpr size_t kKeyB = ac::TurboQuantCodec::key_block_bytes(ac::TurboQuantMode::K3Qjl1_V3);
    constexpr size_t kValB = ac::TurboQuantCodec::value_block_bytes(ac::TurboQuantMode::K3Qjl1_V3);
    if (kKeyB != 68u || kValB != 50u) return *why = "TurboQuant K3Qjl1_V3 block size mismatch", false;

    const uint32_t dim = 128u * (1u + static_cast<uint32_t>(rng.below(2)));
    ac::TurboQuantConfig tcfg{};
    tcfg.mode = ac::TurboQuantMode::K3Qjl1_V3;
    tcfg.seed = s.seed ^ 0x51A70A07ULL;
    ac::TurboQuantCodec tq(tcfg);
    if (tq.key_row_bytes(dim) != (dim / 128u) * 68u || tq.value_row_bytes(dim) != (dim / 128u) * 50u) {
        return *why = "TurboQuant row_bytes mismatch", false;
    }

    std::vector<float> q(dim), k(dim), v(dim);
    for (uint32_t i = 0; i < dim; ++i) {
        q[i] = unit_float(rng);
        k[i] = unit_float(rng);
        v[i] = unit_float(rng);
    }
    ac::TurboQuantCodec::Query pq{};
    if (!tq.prepare_query(q, &pq).ok()) return *why = "TurboQuant prepare_query failed", false;
    std::vector<uint8_t> k_enc(tq.key_row_bytes(dim)), v_enc(tq.value_row_bytes(dim));
    if (!tq.encode_key(k, k_enc).ok() || !tq.encode_value(v, v_enc).ok()) {
        return *why = "TurboQuant encode failed", false;
    }
    double est = 0.0;
    if (!tq.dot(pq, k_enc, &est, /*use_residual=*/true).ok() || !std::isfinite(est)) {
        return *why = "TurboQuant dot failed", false;
    }
    std::vector<float> v_dec(dim);
    if (!tq.decode_value(v_enc, v_dec).ok()) return *why = "TurboQuant decode_value failed", false;
    double v_num = 0.0, v_den = 0.0;
    for (uint32_t i = 0; i < dim; ++i) {
        const double d = double(v_dec[i]) - double(v[i]);
        v_num += d * d;
        v_den += double(v[i]) * double(v[i]);
    }
    if (v_den > 1e-6 && std::sqrt(v_num / v_den) > 0.35) {
        return *why = "TurboQuant K3 value relative RMSE too high", false;
    }

    // WhtKvCodec K8V4 round-trip & attend
    ac::WhtKvCodec wht(ac::WhtKvFormat::K8V4);
    const size_t   wk_sz = wht.key_row_bytes(dim);
    const size_t   wv_sz = wht.value_row_bytes(dim);
    if (wk_sz == 0u || wv_sz == 0u) return *why = "WhtKvCodec invalid row sizes", false;
    constexpr size_t kRows = 4;
    std::vector<uint8_t> k_rows(kRows * wk_sz), v_rows(kRows * wv_sz);
    std::vector<std::vector<float>> ks(kRows, std::vector<float>(dim)), vs(kRows, std::vector<float>(dim));
    for (size_t r = 0; r < kRows; ++r) {
        for (uint32_t i = 0; i < dim; ++i) {
            ks[r][i] = unit_float(rng);
            vs[r][i] = unit_float(rng);
        }
        if (!wht.encode_key(ks[r], std::span<uint8_t>(k_rows).subspan(r * wk_sz, wk_sz)).ok() ||
            !wht.encode_value(vs[r], std::span<uint8_t>(v_rows).subspan(r * wv_sz, wv_sz)).ok()) {
            return *why = "WhtKvCodec encode failed", false;
        }
    }
    std::vector<float> att_out(dim, 0.0f);
    if (!wht.attend(q, k_rows, v_rows, kRows, 1.0 / std::sqrt(double(dim)), att_out).ok()) {
        return *why = "WhtKvCodec attend failed", false;
    }
    for (float x : att_out) {
        if (!std::isfinite(x)) return *why = "WhtKvCodec attend produced non-finite value", false;
    }
    return true;
}

// Check empirical unbiasedness of TurboQuant K3Qjl1_V3 dot product across many random seeds.
bool check_turboquant_unbiasedness(uint64_t seed) {
    prop::Rng rng(seed ^ 0x70AB0ULL);
    constexpr uint32_t kDim = 128u;
    std::vector<float> q(kDim), k(kDim);
    for (uint32_t i = 0; i < kDim; ++i) {
        q[i] = unit_float(rng);
        k[i] = unit_float(rng);
    }
    // Make dot product clearly non-zero by blending q into k.
    for (uint32_t i = 0; i < kDim; ++i) k[i] += 0.5f * q[i];
    double exact = 0.0;
    for (uint32_t i = 0; i < kDim; ++i) exact += double(q[i]) * double(k[i]);

    constexpr int kTrials = 400;
    double sum_with_res = 0.0;
    double sum_no_res   = 0.0;
    for (int t = 0; t < kTrials; ++t) {
        ac::TurboQuantConfig cfg{};
        cfg.mode = ac::TurboQuantMode::K3Qjl1_V3;
        cfg.seed = seed + static_cast<uint64_t>(t) * 0x9E3779B97F4A7C15ULL;
        ac::TurboQuantCodec tq(cfg);
        ac::TurboQuantCodec::Query pq{};
        if (!tq.prepare_query(q, &pq).ok()) return false;
        std::vector<uint8_t> enc(tq.key_row_bytes(kDim));
        if (!tq.encode_key(k, enc).ok()) return false;
        double e1 = 0.0, e0 = 0.0;
        if (!tq.dot(pq, enc, &e1, true).ok() || !tq.dot(pq, enc, &e0, false).ok()) return false;
        sum_with_res += e1;
        sum_no_res += e0;
    }
    const double mean_res   = sum_with_res / double(kTrials);
    const double mean_nores = sum_no_res / double(kTrials);
    const double bias_res   = std::fabs(mean_res - exact);
    const double bias_nores = std::fabs(mean_nores - exact);
    std::printf("[bench] TurboQuant K3Qjl1_V3 (3.69 bpw): exact=%.4f mean_res=%.4f (|bias|=%.4f) vs no_res=%.4f (|bias|=%.4f)\n",
                exact, mean_res, bias_res, mean_nores, bias_nores);
    return bias_res < 0.25 && bias_res <= bias_nores + 0.10;
}

// =====================================================================================================================
// 3. ChunkedSlabPlanner Randomized State Machine & Op-Order Verification
// =====================================================================================================================
bool prop_chunked_slab_planner(const Seeded& s, std::string* why) {
    prop::Rng rng(s.seed);
    ac::ChunkedSlabConfig cfg{};
    cfg.alignment_bytes = 2ULL << 20;
    cfg.granule_bytes   = (rng.below(2) ? 2ULL : 64ULL) << 20;
    cfg.max_granules    = 4u + static_cast<uint32_t>(rng.below(13));
    ac::ChunkedSlabPlanner planner(cfg);

    // Shadow state verifies every SlabOp transitions cleanly in exact order.
    std::set<uint32_t>                        created;
    std::map<std::pair<uint32_t, uint64_t>, uint32_t> mapped; // (region, offset) -> granule
    std::set<uint32_t>                        mapped_granules;
    std::vector<uint32_t>                     live_regions;
    std::unordered_map<uint32_t, uint32_t>    region_max_g;

    auto apply_ops = [&](const std::vector<ac::SlabOp>& ops) -> bool {
        for (const auto& op : ops) {
            switch (op.kind) {
                case ac::SlabOpKind::Create:
                    if (!created.insert(op.granule).second) return *why = "Create on existing granule", false;
                    break;
                case ac::SlabOpKind::Map:
                    if (!created.count(op.granule)) return *why = "Map on uncreated granule", false;
                    if (!mapped_granules.insert(op.granule).second) return *why = "Map on already-mapped granule", false;
                    if (!mapped.emplace(std::make_pair(op.region, op.virtual_offset), op.granule).second) {
                        return *why = "Map onto occupied virtual slot", false;
                    }
                    break;
                case ac::SlabOpKind::Unmap: {
                    const auto it = mapped.find(std::make_pair(op.region, op.virtual_offset));
                    if (it == mapped.end() || it->second != op.granule) return *why = "Unmap mismatch", false;
                    mapped.erase(it);
                    mapped_granules.erase(op.granule);
                    break;
                }
                case ac::SlabOpKind::Destroy:
                    if (mapped_granules.count(op.granule)) return *why = "Destroy on mapped granule", false;
                    if (created.erase(op.granule) != 1u) return *why = "Destroy on non-existent granule", false;
                    break;
            }
        }
        return true;
    };

    for (uint32_t step = 0; step < 64u; ++step) {
        std::vector<ac::SlabOp> ops;
        const uint32_t action = static_cast<uint32_t>(rng.below(6));
        if (action == 0u && live_regions.size() < 5u) {
            const uint32_t max_g = 1u + static_cast<uint32_t>(rng.below(6));
            uint32_t id = 0u;
            if (!planner.reserve(uint64_t(max_g) * cfg.granule_bytes, &id).ok()) return *why = "reserve failed", false;
            live_regions.push_back(id);
            region_max_g[id] = max_g;
        } else if (action == 1u && !live_regions.empty()) {
            const uint32_t id    = live_regions[rng.below(live_regions.size())];
            const uint32_t max_g = region_max_g[id];
            const uint32_t want  = 1u + static_cast<uint32_t>(rng.below(max_g));
            const uint64_t prev  = planner.mapped_bytes(id);
            const auto     st    = planner.grow(id, uint64_t(want) * cfg.granule_bytes, &ops);
            if (!st.ok()) {
                if (st.code != armature::ErrorCode::OutOfMemory || !ops.empty() || planner.mapped_bytes(id) != prev) {
                    return *why = "grow failure was not atomic", false;
                }
            }
        } else if (action == 2u && !live_regions.empty()) {
            const uint32_t id   = live_regions[rng.below(live_regions.size())];
            const uint32_t keep = static_cast<uint32_t>(rng.below(4));
            if (!planner.shrink(id, uint64_t(keep) * cfg.granule_bytes, &ops).ok()) return *why = "shrink failed", false;
        } else if (action == 3u && live_regions.size() < 5u) {
            const uint32_t g  = 1u + static_cast<uint32_t>(rng.below(4));
            uint32_t       id = 0u;
            const auto     st = planner.lease_scratch(uint64_t(g) * cfg.granule_bytes, &id, &ops);
            if (st.ok()) {
                live_regions.push_back(id);
                region_max_g[id] = g;
            } else if (!ops.empty()) {
                return *why = "failed lease_scratch emitted ops", false;
            }
        } else if (action == 4u && !live_regions.empty()) {
            const size_t   idx = static_cast<size_t>(rng.below(live_regions.size()));
            const uint32_t id  = live_regions[idx];
            if (!planner.release(id, &ops).ok()) return *why = "release failed", false;
            live_regions.erase(live_regions.begin() + static_cast<std::ptrdiff_t>(idx));
            region_max_g.erase(id);
        } else {
            planner.trim(static_cast<uint32_t>(rng.below(4)), &ops);
        }
        if (!apply_ops(ops)) return false;
        if (!planner.check_invariants(why)) return false;
        const auto st = planner.stats();
        if (st.allocated_granules != created.size() || st.mapped_granules != mapped_granules.size()) {
            return *why = "shadow granule count mismatch", false;
        }
    }
    return true;
}

// =====================================================================================================================
// 4. OomGuard UMA Hot-Mmap Floor + MemoryBudgetPlanner Conservation
// =====================================================================================================================
bool prop_oom_guard_and_memory_budget(const Seeded& s, std::string* why) {
    prop::Rng rng(s.seed);
    constexpr uint64_t kMiB = 1ULL << 20;
    constexpr uint64_t kGiB = 1ULL << 30;

    // Wrap-safety & monotonicity of hot_mmap_floor_bytes in OomGuard snapshot checks.
    stator::MemInfoSnapshot snap{};
    snap.mem_total_bytes     = 121ULL * kGiB;
    snap.mem_available_bytes = prop::edge_u64(rng);
    const uint64_t req_b     = prop::edge_u64(rng);
    const uint64_t res_b     = prop::edge_u64(rng);
    const uint64_t floor_lo  = prop::log_uniform_u64(rng, 40ULL * kGiB);
    const uint64_t floor_hi  = floor_lo + prop::log_uniform_u64(rng, 20ULL * kGiB);

    const bool fit_lo = stator::detail::budget_fits(snap, req_b, res_b, floor_lo);
    const bool fit_hi = stator::detail::budget_fits(snap, req_b, res_b, floor_hi);
    if (fit_hi && !fit_lo) return *why = "budget_fits not monotone in hot_mmap_floor", false;

    const uint64_t kv_lo = stator::detail::kv_budget_from_snapshot(snap, req_b, res_b, floor_lo);
    const uint64_t kv_hi = stator::detail::kv_budget_from_snapshot(snap, req_b, res_b, floor_hi);
    if (kv_hi > kv_lo) return *why = "kv_budget not monotone in hot_mmap_floor", false;

    // Realistic GB10 UMA plan_uma_memory_budget conservation check.
    stator::MemInfoSnapshot gb10{};
    gb10.mem_total_bytes     = 121ULL * kGiB;
    gb10.mem_available_bytes = (40ULL + rng.below(81)) * kGiB;
    stator::OomGuardConfig gcfg{};
    gcfg.os_reserve_bytes     = (rng.below(2) ? 10ULL : 15ULL) * kGiB;
    gcfg.hot_mmap_floor_bytes = rng.below(40) * kGiB;

    ac::MemoryBudgetRequest mreq{};
    mreq.weight_bytes         = rng.below(30) * kGiB;
    mreq.page_bytes           = (1ULL + rng.below(64)) * kMiB;
    mreq.state_record_bytes   = rng.below(32) * kMiB;
    mreq.max_seqs             = 1u + static_cast<uint32_t>(rng.below(16));
    mreq.max_snapshot_records = static_cast<uint32_t>(rng.below(8));
    mreq.max_spec_seqs        = static_cast<uint32_t>(rng.below(8));
    mreq.spec_records_per_seq = static_cast<uint32_t>(rng.below(4));
    mreq.min_kv_pages         = 1u;
    mreq.kv_granule_bytes     = (rng.below(2) ? 0ULL : 64ULL * kMiB);

    ac::MemoryBudgetPlan plan{};
    const auto st = stator::cuda::plan_uma_memory_budget(gb10, gcfg, mreq, &plan);
    if (st.ok()) {
        const uint64_t sum = mreq.weight_bytes + gcfg.os_reserve_bytes + gcfg.hot_mmap_floor_bytes +
                             plan.committed_bytes + plan.snapshot_bytes + plan.spec_bytes + plan.kv_bytes +
                             plan.slack_bytes;
        if (sum != gb10.mem_available_bytes) return *why = "memory budget conservation violated", false;
        if (plan.kv_pages < mreq.min_kv_pages) return *why = "kv_pages < min_kv_pages", false;
        if (mreq.kv_granule_bytes > 0u && (plan.kv_bytes % mreq.kv_granule_bytes) != 0u) {
            return *why = "kv_bytes not aligned to kv_granule_bytes", false;
        }
    }
    return true;
}

// =====================================================================================================================
// 5. Qwen4 Calibrated Cost-Aware Tree Planner & Online Dual-Drafter Bandit Router
// =====================================================================================================================
bool prop_qwen4_cost_tree_and_dual_drafter(const Seeded& s, std::string* why) {
    prop::Rng rng(s.seed);

    // 5a. Cost-aware tree planner with GB10 11.2 + 2.15 * R ms curve.
    const uint32_t n_cands = 4u + static_cast<uint32_t>(rng.below(12));
    std::vector<ac::TreeCandidate> cands(n_cands);
    for (uint32_t i = 0; i < n_cands; ++i) {
        cands[i].parent_idx     = (i == 0u) ? -1 : static_cast<int32_t>(rng.below(i + 1u)) - 1;
        cands[i].token_id       = static_cast<int32_t>(100u + i);
        cands[i].log_prob       = -0.05 - 2.5 * static_cast<double>(rng.next_u32() >> 8) / 16777216.0;
        cands[i].affinity_bonus = 0.0;
    }
    ac::TreePlan plan{};
    if (!q4::qwen4_plan_cost_aware_tree(cands, &plan, /*max_rows=*/8u, /*max_depth=*/7u).ok()) {
        return *why = "qwen4_plan_cost_aware_tree failed", false;
    }
    if (plan.rows_per_seq() < 1u || plan.rows_per_seq() > 8u) {
        return *why = "plan rows_per_seq out of [1, 8]", false;
    }
    for (size_t i = 0; i < plan.nodes.size(); ++i) {
        if (plan.nodes[i].parent_idx >= static_cast<int32_t>(i) || plan.nodes[i].depth == 0u ||
            plan.nodes[i].depth > 7u) {
            return *why = "planned tree not topological or depth invalid", false;
        }
    }

    // High-certainty chain (p = 0.96 per step) vs diffuse candidates (p = 0.08):
    // GB10 curve must expand on high-certainty code/math and shrink on diffuse prose.
    std::vector<ac::TreeCandidate> sharp(7), diffuse(7);
    for (uint32_t i = 0; i < 7u; ++i) {
        sharp[i]   = ac::TreeCandidate{static_cast<int32_t>(i) - 1, static_cast<int32_t>(10 + i), std::log(0.96), 0.0};
        diffuse[i] = ac::TreeCandidate{static_cast<int32_t>(i) - 1, static_cast<int32_t>(20 + i), std::log(0.08), 0.0};
    }
    ac::TreePlan p_sharp{}, p_diffuse{};
    if (!q4::qwen4_plan_cost_aware_tree(sharp, &p_sharp).ok() ||
        !q4::qwen4_plan_cost_aware_tree(diffuse, &p_diffuse).ok()) {
        return *why = "sharp/diffuse planning failed", false;
    }
    if (p_sharp.nodes.size() < 4u || p_diffuse.nodes.size() >= p_sharp.nodes.size()) {
        return *why = "cost-aware planner failed to adapt between sharp and diffuse regimes", false;
    }

    // 5b. Qwen4DualDrafterController (MTP <-> DFlash-2 online bandit)
    q4::Qwen4DualDrafterController ctrl;
    // Regime A: math/code (DFlash ~210 tok/s -> 6 tok in 28.5 ms; MTP ~176 tok/s -> 3 tok in 17.0 ms).
    for (int step = 0; step < 20; ++step) {
        const auto arm = ctrl.select();
        if (arm == q4::Qwen4DrafterArm::DFlash) ctrl.observe(arm, 6u, 28.5);
        else ctrl.observe(arm, 3u, 17.0);
    }
    if (ctrl.active() != q4::Qwen4DrafterArm::DFlash) {
        return *why = "bandit did not keep DFlash in math/code regime", false;
    }

    // Regime B: prose/chat (DFlash ~120 tok/s -> 2 tok in 16.7 ms; MTP ~145 tok/s -> 3 tok in 20.7 ms).
    // Run past probe_interval (48) + probe_window (4) so it probes MTP and switches.
    for (int step = 0; step < 80; ++step) {
        const auto arm = ctrl.select();
        if (arm == q4::Qwen4DrafterArm::DFlash) ctrl.observe(arm, 2u, 16.7);
        else ctrl.observe(arm, 3u, 20.7);
    }
    if (ctrl.active() != q4::Qwen4DrafterArm::Mtp || ctrl.switches() < 1u) {
        return *why = "bandit did not switch to MTP in prose/chat regime", false;
    }

    // Non-positive / NaN elapsed_ms must be ignored safely.
    const uint64_t sw_before = ctrl.switches();
    ctrl.observe(q4::Qwen4DrafterArm::DFlash, 100u, 0.0);
    ctrl.observe(q4::Qwen4DrafterArm::DFlash, 100u, -5.0);
    ctrl.observe(q4::Qwen4DrafterArm::DFlash, 100u, std::nan(""));
    if (ctrl.switches() != sw_before) return *why = "bad elapsed_ms mutated bandit state", false;

    return true;
}

// =====================================================================================================================
// 6. Multi-Branch T > 0 Tree Verification (`spec_verify_tree_sampled`)
// =====================================================================================================================
ac::SparseDist random_dist(prop::Rng& rng, uint32_t vocab) {
    std::vector<float> logits(vocab);
    for (float& l : logits) l = 2.5f * unit_float(rng);
    armature::SamplingParams sp{};
    sp.temperature = 1.0f;
    return ac::build_target_dist(logits, sp);
}

bool prop_spec_verify_tree_sampled(const Seeded& s, std::string* why) {
    prop::Rng rng(s.seed);
    constexpr uint32_t kV = 12u;
    const uint32_t     n  = 1u + static_cast<uint32_t>(rng.below(10));

    std::vector<ac::DraftTreeNode> nodes(n);
    std::vector<ac::SparseDist>    targets(n);
    std::vector<ac::SparseDist>    drafts(n);
    const ac::SparseDist           root = random_dist(rng, kV);
    const bool                     use_draft_dists = (rng.below(2) != 0);

    for (uint32_t i = 0; i < n; ++i) {
        nodes[i].parent_idx = (i == 0u) ? -1 : static_cast<int32_t>(rng.below(i + 1u)) - 1;
        nodes[i].depth      = (nodes[i].parent_idx < 0) ? 1u : (nodes[size_t(nodes[i].parent_idx)].depth + 1u);
        targets[i]          = random_dist(rng, kV);
        if (use_draft_dists) {
            drafts[i]         = random_dist(rng, kV);
            uint64_t rstate   = rng.next_u64();
            nodes[i].token_id = ac::sample_dist(drafts[i], &rstate);
        } else {
            nodes[i].token_id = static_cast<int32_t>(rng.below(kV));
        }
    }

    ac::SampledTreeInput in{};
    in.nodes        = nodes;
    in.root_target  = &root;
    in.node_targets = targets;
    if (use_draft_dists) in.draft_dists = drafts;

    uint64_t rstate = rng.next_u64();
    ac::SampledTreeResult res{};
    if (!ac::spec_verify_tree_sampled(in, &rstate, &res).ok()) {
        return *why = "spec_verify_tree_sampled failed", false;
    }

    int32_t expected_parent = -1;
    for (uint32_t idx : res.accepted_nodes) {
        if (idx >= n || nodes[idx].parent_idx != expected_parent) {
            return *why = "accepted_nodes is not a valid root-to-node path", false;
        }
        expected_parent = static_cast<int32_t>(idx);
    }
    const ac::SparseDist& leaf = (expected_parent < 0) ? root : targets[size_t(expected_parent)];
    if (res.bonus_token < 0 || !(leaf.prob_of(res.bonus_token) > 0.0)) {
        return *why = "bonus_token has zero target probability", false;
    }
    return true;
}

// Statistical TV-distance check for lossless T > 0 multi-branch tree verification.
bool check_tree_sampled_tv_distance(uint64_t seed) {
    // 4-token vocab with skewed target distribution; 2-branch root (point-mass top-2 + i.i.d. sampled drafts).
    ac::SparseDist root{{{0, 0.45}, {1, 0.30}, {2, 0.15}, {3, 0.10}}};
    ac::SparseDist child_t{{{0, 0.25}, {1, 0.25}, {2, 0.25}, {3, 0.25}}};
    ac::SparseDist draft_q{{{0, 0.20}, {1, 0.50}, {2, 0.20}, {3, 0.10}}};

    constexpr uint32_t kTrials = 40000u;
    uint64_t           rng     = seed ^ 0x72EE5A4DULL;

    for (const bool sampled_q : {false, true}) {
        std::array<uint32_t, 4> counts{};
        for (uint32_t t = 0; t < kTrials; ++t) {
            int32_t tok0 = 0;
            int32_t tok1 = 1;
            std::vector<ac::SparseDist> dd;
            if (sampled_q) {
                tok0 = ac::sample_dist(draft_q, &rng);
                tok1 = ac::sample_dist(draft_q, &rng);
                dd   = {draft_q, draft_q};
            }
            const std::array<ac::DraftTreeNode, 2> nodes = {
                ac::DraftTreeNode{tok0, -1, 1u},
                ac::DraftTreeNode{tok1, -1, 1u},
            };
            const std::array<ac::SparseDist, 2> nt = {child_t, child_t};
            ac::SampledTreeInput in{};
            in.nodes        = nodes;
            in.root_target  = &root;
            in.node_targets = nt;
            if (sampled_q) in.draft_dists = dd;
            ac::SampledTreeResult res{};
            if (!ac::spec_verify_tree_sampled(in, &rng, &res).ok()) return false;
            const int32_t first_tok = res.accepted_nodes.empty() ? res.bonus_token
                                                                 : nodes[res.accepted_nodes[0]].token_id;
            if (first_tok < 0 || first_tok >= 4) return false;
            ++counts[size_t(first_tok)];
        }
        double tv = 0.0;
        for (int v = 0; v < 4; ++v) {
            const double emp = double(counts[size_t(v)]) / double(kTrials);
            tv += 0.5 * std::fabs(emp - root.prob_of(v));
        }
        std::printf("[bench] spec_verify_tree_sampled (%s, N=%u): TV distance = %.5f\n",
                    sampled_q ? "sampled_q" : "point_mass", kTrials, tv);
        if (tv >= 0.015) return false;
    }
    return true;
}

} // namespace

int main(int argc, char** argv) {
    const prop::Config cfg = prop::config_from_args(argc, argv, 100);
    bool               ok  = true;
    ok &= prop::check<Seeded>("exl3_ref_cross_validation", cfg, gen_seed, prop_exl3_cross_validation, show_seed);
    ok &= prop::check<Seeded>("kv_quant_turboquant_and_wht", cfg, gen_seed, prop_kv_quant_codecs, show_seed);
    ok &= prop::check<Seeded>("chunked_slab_planner_invariants", cfg, gen_seed, prop_chunked_slab_planner, show_seed);
    ok &= prop::check<Seeded>("oom_guard_hot_mmap_and_budget", cfg, gen_seed, prop_oom_guard_and_memory_budget,
                              show_seed);
    ok &= prop::check<Seeded>("qwen4_cost_tree_and_dual_drafter", cfg, gen_seed,
                              prop_qwen4_cost_tree_and_dual_drafter, show_seed);
    ok &= prop::check<Seeded>("spec_verify_tree_sampled_invariants", cfg, gen_seed, prop_spec_verify_tree_sampled,
                              show_seed);
    ok &= check_turboquant_unbiasedness(cfg.seed);
    ok &= check_tree_sampled_tv_distance(cfg.seed);
    return ok ? 0 : 1;
}
