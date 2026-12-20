// tests/property/prop_mg_verify_mxf4.cpp — deterministic-seed randomized HOST properties of the Muse-Glimmer-1.5 native
// sm_121a small-M W4A4 verify GEMMs (src/models/muse_glimmer/kernels/mg_verify_mxf4.hpp). Pure C++20 (no CUDA
// headers, no device): the GPU bit contract is covered by tests/muse_glimmer/test_mg_verify_mxf4.cu.
//
//   P1 eligibility: mg_verify_mxf4_eligible(rows, terms, w) == its documented definition for random rows / terms /
//      n / k / pointer alignments
//   P2 tile selection: BM(R) is the smallest of {16, 32, 64} >= R (0 outside 1..64), monotone in R; one M tile
//   P3 SMEM / occupancy: for every (op, BM, T) (routing: BM 16 warp ring, BM 64 CTA ring, BM 32 CTA ring for linear
//      + gate_up (BNW 32) T 1 / 2, warp ring for qkvg / lm_head T 1 / 2): pinned schedule, stage bytes == the section
//      sum, 128 B aligned; stages in {2, 3, 4}; static SMEM <= 48 KiB; min CTAs (>= 2) x (SMEM + 1 KiB) <= 100 KiB and
//      maximal; pinned audit table; the argmax ring reuse fits; TP=2 projection grid counts
//   P4 grid / segment mapping: for random segment widths n_s, the qkvg CTA ranges tile [0, total) exactly, every
//      output column of every segment is written by exactly one (CTA, column) and no CTA writes past its segment;
//      gate_up (16 columns / CTA) / lm_head grids cover [0, n) with `col < n` guarding the partial last CTA; the
//      gate_up staged-row map (CTA ring == warp ring) is a bijection onto 16 columns x {gate, up}
//   P5 MgMxf4Rows bounds at R = 1..64, T 1 / 2, random k: every A byte / scale word / s_row the kernel stages for
//      rows [0, BM) and the 64-word slot block lies inside its scratch section; slot block covers all rows < BM
//   P6 env parsing: rollback-flag and terms value rules over random strings (incl. embedded NUL / digits)
//   P7 argmax key order: for random FP32 bit patterns (NaN, +-0, +-Inf, subnormals, ties) the integer key order ==
//      mg_argmax_better (float compare) on non-NaN values; a reduction over a random permutation / random tree of
//      (value, id) candidates == the sequential mg_argmax_exact reference (NaN skipped, lowest id on ties, "none" ->
//      id offset + qNaN)
//
// Seed: --seed N / --seed=N / STATOR_PROP_SEED; trials: --trials N / STATOR_PROP_TRIALS (prop_runner.hpp).
// Exit code: 0 = pass, 1 = failure.

#include "models/muse_glimmer/kernels/mg_kernels.hpp"
#include "models/muse_glimmer/kernels/mg_prefill_mxf4.hpp"
#include "models/muse_glimmer/kernels/mg_verify_mxf4.hpp"

#include "prop_runner.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace stator;
using namespace stator::muse_glimmer::kernels;
namespace prop = stator::prop;

int g_failures = 0;
void tally(bool ok) {
    if (!ok) ++g_failures;
}
std::string fmt_u(const char* name, uint64_t v) { return std::string(name) + "=" + std::to_string(v) + " "; }

float bits_f(uint32_t b) {
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}

// ---------------------------------------------------------------------------------------------------------------------
// P1 eligibility
// ---------------------------------------------------------------------------------------------------------------------
struct EligIn {
    uint32_t  rows = 0, terms = 0, n = 0, k = 0;
    uintptr_t wa = 0, sa = 0;
};
bool prop_eligible(const prop::Config& cfg) {
    return prop::check<EligIn>(
        "P1 eligibility == definition", cfg,
        [](prop::Rng& r) {
            EligIn in;
            in.rows  = uint32_t(r.chance(1, 4) ? r.below(130) : r.range(1, 64));
            in.terms = uint32_t(r.chance(1, 5) ? r.below(4) : r.range(1, 2));
            in.n     = uint32_t(r.chance(1, 10) ? 0 : r.range(1, 120000));
            in.k     = uint32_t(r.chance(1, 3) ? r.below(60000) : 64u * r.range(1, 800));
            in.wa    = uintptr_t(0x10000u + (r.chance(1, 4) ? r.below(16) : 16u * r.below(1000)));
            in.sa    = uintptr_t(0x20000u + (r.chance(1, 4) ? r.below(4) : 4u * r.below(1000)));
            if (r.chance(1, 20)) in.wa = 0;
            return in;
        },
        [](const EligIn& in, std::string* why) {
            MgNvfp4Weight w{};
            w.w       = reinterpret_cast<const uint8_t*>(in.wa);
            w.s_block = reinterpret_cast<const uint8_t*>(in.sa);
            w.n       = in.n;
            w.k       = in.k;
            const bool want = in.rows >= 1u && in.rows <= 64u && (in.terms == 1u || in.terms == 2u) && in.wa != 0u &&
                              in.sa != 0u && in.n != 0u && in.k >= 64u && in.k % 64u == 0u && in.k <= kMgMxf4MaxK &&
                              (in.wa & 15u) == 0u && (in.sa & 3u) == 0u;
            const bool got = mg_verify_mxf4_eligible(in.rows, in.terms, w);
            if (got != want) *why = std::string("got ") + (got ? "eligible" : "ineligible");
            return got == want;
        },
        [](const EligIn& in) {
            return fmt_u("rows", in.rows) + fmt_u("terms", in.terms) + fmt_u("n", in.n) + fmt_u("k", in.k) +
                   fmt_u("wa", in.wa) + fmt_u("sa", in.sa);
        });
}

// ---------------------------------------------------------------------------------------------------------------------
// P2 tile selection
// ---------------------------------------------------------------------------------------------------------------------
bool prop_bm() {
    bool     ok   = true;
    uint32_t prev = 0;
    for (uint32_t R = 0; R <= 200; ++R) {
        const uint32_t bm = mg_verify_mxf4_bm(R);
        if (R == 0u || R > 64u) {
            ok = ok && bm == 0u;
            continue;
        }
        const uint32_t want = R <= 16u ? 16u : (R <= 32u ? 32u : 64u);
        ok = ok && bm == want && bm >= R && bm >= prev && (bm == 16u || bm / 2u < R) && bm <= kMgMxf4RowAlign;
        prev = bm;
    }
    std::printf("[prop] %s P2 BM selection (R = 0..200)\n", ok ? "PASS" : "FAIL");
    return ok;
}

// ---------------------------------------------------------------------------------------------------------------------
// P3 SMEM / occupancy (exhaustive over the 24 (op, BM, T) launch targets)
// ---------------------------------------------------------------------------------------------------------------------
bool prop_smem() {
    bool ok = true;
    for (uint32_t bnw = 32; bnw <= 64; bnw *= 2) {
        const uint32_t rows = mg_verify_mxf4_warp_rows(bnw);
        const uint32_t s    = mg_verify_mxf4_warp_stage_bytes(bnw);
        const uint32_t st   = mg_verify_mxf4_stages(bnw);
        const uint32_t sm   = mg_verify_mxf4_smem_bytes(bnw);
        const uint32_t mc   = mg_verify_mxf4_min_ctas(bnw);
        const bool tile_ok = rows * 4u == bnw && rows % 8u == 0u && s == rows * (128u + 16u) && s % 128u == 0u &&
                             st >= 2u && st <= 4u && sm == 4u * st * s && sm <= 48u * 1024u && mc >= 1u &&
                             mc <= kMgVerifyMxf4MaxMinCtas && mc * (sm + 1024u) <= 100u * 1024u &&
                             (mc == kMgVerifyMxf4MaxMinCtas || (mc + 1u) * (sm + 1024u) > 100u * 1024u) &&
                             sm >= 32u * kMgVerifyMxf4MaxRows;
        if (!tile_ok)
            std::fprintf(stderr, "[PROP FAIL] P3 BNW %u: stage %u stages %u smem %u min %u\n", bnw, s, st, sm, mc);
        ok = ok && tile_ok;
    }
    // Pinned audit numbers (== the .cu static_asserts).
    ok = ok && mg_verify_mxf4_smem_bytes(32) == 18432u && mg_verify_mxf4_min_ctas(32) == 5u &&
         mg_verify_mxf4_smem_bytes(64) == 27648u && mg_verify_mxf4_min_ctas(64) == 3u;
    // Per-kernel table over the 24 (op, BM, T) launch targets (Wave G8b routing, mg_verify_mxf4_cta_ring): BM 16 =>
    // warp ring; BM 64 => CTA ring; BM 32 => CTA ring for linear (Store) and gate_up (BNW 32) T 1 / 2, warp ring for
    // qkvg and lm_head T 1 / 2. Warp ring == the table above; CTA ring: stage = GKt x (A E2M1 BM T 32 B + A slot blocks
    // T 256 B + weights BNW 36 B), 128 B aligned sections, 2..4 stages, <= 48 KiB static, >= 2 CTAs / SM, min CTAs
    // maximal, argmax ring reuse fits.
    using Op = MgVerifyMxf4Op;
    struct Pin {
        Op       op;
        uint32_t bm, t;
        bool     cta;
        uint32_t smem, mc;
    };
    const Pin pins[24] = {
        {Op::Store, 16, 1, false, 18432, 5},        {Op::Store, 16, 2, false, 18432, 5},
        {Op::Store, 32, 1, true, 29184, 3},         {Op::Store, 32, 2, true, 44544, 2},
        {Op::Store, 64, 1, true, 41472, 2},         {Op::Store, 64, 2, true, 46080, 2},
        {Op::Qkvg, 16, 1, false, 18432, 5},         {Op::Qkvg, 16, 2, false, 18432, 5},
        {Op::Qkvg, 32, 1, true, 29184, 3},          {Op::Qkvg, 32, 2, true, 44544, 2},
        {Op::Qkvg, 64, 1, true, 41472, 2},          {Op::Qkvg, 64, 2, true, 46080, 2},
        {Op::GateUpSwiglu, 16, 1, false, 18432, 5}, {Op::GateUpSwiglu, 16, 2, false, 18432, 5},
        {Op::GateUpSwiglu, 32, 1, true, 29184, 3},  {Op::GateUpSwiglu, 32, 2, true, 44544, 2},
        {Op::GateUpSwiglu, 64, 1, true, 41472, 2},  {Op::GateUpSwiglu, 64, 2, true, 46080, 2},
        {Op::LmHeadArgmax, 16, 1, false, 27648, 3}, {Op::LmHeadArgmax, 16, 2, false, 27648, 3},
        {Op::LmHeadArgmax, 32, 1, true, 43008, 2},  {Op::LmHeadArgmax, 32, 2, true, 38912, 2},
        {Op::LmHeadArgmax, 64, 1, true, 36864, 2},  {Op::LmHeadArgmax, 64, 2, true, 41472, 2}};
    ok = ok && kMgVerifyMxf4Bm32CtaMask == 0xFFu;
    // Tile widths: BNW 32 for linear / qkvg / gate_up (16 gate + 16 up rows), 64 for lm_head; output columns 32 / 16 /
    // 64.
    ok = ok && mg_verify_mxf4_bnw(Op::Store) == 32u && mg_verify_mxf4_bnw(Op::Qkvg) == 32u &&
         mg_verify_mxf4_bnw(Op::GateUpSwiglu) == 32u && mg_verify_mxf4_bnw(Op::LmHeadArgmax) == 64u &&
         mg_verify_mxf4_out_cols(Op::Store) == 32u && mg_verify_mxf4_out_cols(Op::Qkvg) == 32u &&
         mg_verify_mxf4_out_cols(Op::GateUpSwiglu) == 16u && mg_verify_mxf4_out_cols(Op::LmHeadArgmax) == 64u &&
         kMgVerifyMxf4GateUpBN * 2u == mg_verify_mxf4_bnw(Op::GateUpSwiglu);
    // The SwiGLU epilogue hands bf16(y_up) pairs through the drained ring: [2 pairs][BM][4] words = 32 BM <= 32 x 64 B
    // <= every tile's SMEM (the `sm >= 32 x kMgVerifyMxf4MaxRows` term below).
    for (const Pin& pn : pins) {
        const uint32_t bnw = mg_verify_mxf4_bnw(pn.op);
        const uint32_t sm  = mg_verify_mxf4_smem_bytes(pn.op, pn.bm, pn.t);
        const uint32_t mc  = mg_verify_mxf4_min_ctas(pn.op, pn.bm, pn.t);
        bool           t_ok = mg_verify_mxf4_cta_ring(pn.op, pn.bm, pn.t) == pn.cta && sm == pn.smem && mc == pn.mc &&
                    sm <= 48u * 1024u && mc >= 2u && mc <= kMgVerifyMxf4MaxMinCtas && mc * (sm + 1024u) <= 100u * 1024u &&
                    (mc == kMgVerifyMxf4MaxMinCtas || (mc + 1u) * (sm + 1024u) > 100u * 1024u) &&
                    sm >= 32u * kMgVerifyMxf4MaxRows;
        if (!pn.cta) {
            t_ok = t_ok && pn.bm <= 32u && sm == mg_verify_mxf4_smem_bytes(bnw) && mc == mg_verify_mxf4_min_ctas(bnw);
        } else {
            const uint32_t gkt   = mg_verify_mxf4_cta_gkt(bnw, pn.bm, pn.t);
            const uint32_t stage = mg_verify_mxf4_cta_stage_bytes(bnw, pn.bm, pn.t);
            const uint32_t st    = mg_verify_mxf4_cta_stages(bnw, pn.bm, pn.t);
            const uint32_t aq = pn.bm * gkt * pn.t * 32u, as = gkt * pn.t * 256u, wq = bnw * gkt * 32u, ws = bnw * gkt * 4u;
            t_ok = t_ok && pn.bm >= 32u && (gkt == 2u || gkt == 4u) && stage == aq + as + wq + ws && aq % 128u == 0u &&
                   as % 128u == 0u && wq % 128u == 0u && ws % 128u == 0u && st >= 2u && st <= 4u &&
                   sm == st * stage && sm == mg_verify_mxf4_cta_smem_bytes(bnw, pn.bm, pn.t) &&
                   mc == mg_verify_mxf4_cta_min_ctas(bnw, pn.bm, pn.t) && gkt * pn.t * 16u <= kMgVerifyMxf4Threads;
        }
        if (!t_ok)
            std::fprintf(stderr, "[PROP FAIL] P3 op %u BM %u BNW %u T %u: cta %d smem %u (want %u) min %u (want %u)\n",
                         uint32_t(pn.op), pn.bm, bnw, pn.t, int(pn.cta), sm, pn.smem, mc, pn.mc);
        ok = ok && t_ok;
    }
    // CTA-ring groups: ceil(nk / GKt), the last group holds 1..GKt k-tiles.
    const uint32_t gk = kMgVerifyMxf4CtaGroupKt;
    for (uint32_t k = 64; k <= 64u * 800u; k += 64u) {
        const uint32_t nk = k / 64u, g = mg_verify_mxf4_cta_groups(k);
        ok = ok && g >= 1u && gk * g >= nk && gk * (g - 1u) < nk;
    }
    // Weight groups: ceil(nk / 4), the last group holds 1..4 k-tiles.
    for (uint32_t k = 64; k <= 64u * 800u; k += 64u) {
        const uint32_t nk = k / 64u, g = mg_verify_mxf4_groups(k);
        ok = ok && g >= 1u && 4u * g >= nk && 4u * (g - 1u) < nk;
    }
    // TP=2 grid counts.
    const uint32_t qkvg = mg_verify_mxf4_qkvg_ctas(2048u, 128u, 128u, 2048u);
    const uint32_t op   = mg_verify_mxf4_ctas(kMgHiddenSize, MgVerifyMxf4Op::Store);
    const uint32_t gu   = mg_verify_mxf4_ctas(kMgInterSize / 2u, MgVerifyMxf4Op::GateUpSwiglu);
    const uint32_t lm   = mg_verify_mxf4_ctas(kMgVocabSize / 2u, MgVerifyMxf4Op::LmHeadArgmax);
    ok = ok && qkvg == 136u && op == 208u && gu == 624u && gu % 48u == 0u && lm == 1579u;  // gate_up: 13 x 48 SMs
    ok = ok && mg_verify_mxf4_lm_head_workspace_bytes(kMgVocabSize / 2u, 64) == 8ull * 64u * 1579u &&
         mg_verify_mxf4_lm_head_workspace_bytes(64, 1) == 8u;
    std::printf("[prop] %s P3 SMEM / occupancy table + TP=2 grids\n", ok ? "PASS" : "FAIL");
    return ok;
}

// ---------------------------------------------------------------------------------------------------------------------
// P4 grid / segment mapping (host model of the kernel's CTA -> (segment, column window) map)
// ---------------------------------------------------------------------------------------------------------------------
struct SegIn {
    uint32_t n[4] = {};
};
bool prop_segments(const prop::Config& cfg) {
    return prop::check<SegIn>(
        "P4 qkvg / gate_up / lm_head grids cover every column exactly once", cfg,
        [](prop::Rng& r) {
            SegIn in;
            for (uint32_t& v : in.n) v = uint32_t(r.chance(1, 3) ? 32u * r.range(1, 80) : r.range(1, 2600));
            return in;
        },
        [](const SegIn& in, std::string* why) {
            // qkvg: cta0(s) = sum_{t < s} ceil(n_t / 32); the kernel picks the LAST segment with cta0 <= bid.
            uint32_t cta0[4] = {}, c = 0;
            for (uint32_t s = 0; s < 4; ++s) {
                cta0[s] = c;
                c += mg_verify_mxf4_ctas(in.n[s], MgVerifyMxf4Op::Store);
            }
            if (c != mg_verify_mxf4_qkvg_ctas(in.n[0], in.n[1], in.n[2], in.n[3])) {
                *why = "qkvg_ctas != sum of segment CTAs";
                return false;
            }
            std::vector<std::vector<uint8_t>> hit(4);
            for (uint32_t s = 0; s < 4; ++s) hit[s].assign(in.n[s], 0u);
            for (uint32_t bid = 0; bid < c; ++bid) {
                uint32_t s = 0;
                for (uint32_t t = 1; t < 4; ++t)
                    if (bid >= cta0[t]) s = t;
                const uint32_t c0 = (bid - cta0[s]) * 32u;
                if (c0 >= in.n[s]) {
                    *why = "CTA " + std::to_string(bid) + " starts past its segment";
                    return false;
                }
                for (uint32_t lc = 0; lc < 32u; ++lc) {
                    const uint32_t col = c0 + lc;
                    if (col < in.n[s]) ++hit[s][col];
                }
            }
            for (uint32_t s = 0; s < 4; ++s) {
                for (uint32_t col = 0; col < in.n[s]; ++col) {
                    if (hit[s][col] != 1u) {
                        *why = "segment " + std::to_string(s) + " column " + std::to_string(col) + " written " +
                               std::to_string(hit[s][col]) + "x";
                        return false;
                    }
                }
            }
            // gate_up (16 output columns / CTA over 32 staged rows) and lm_head (64 / CTA): cover [0, n), the last
            // CTA is partial iff n % bn != 0, no CTA starts past n.
            for (uint32_t s = 0; s < 4; ++s) {
                const uint32_t n = in.n[s];
                for (MgVerifyMxf4Op op : {MgVerifyMxf4Op::GateUpSwiglu, MgVerifyMxf4Op::LmHeadArgmax}) {
                    const uint32_t bn = mg_verify_mxf4_out_cols(op), g = mg_verify_mxf4_ctas(n, op);
                    if (uint64_t(g) * bn < n || uint64_t(g - 1u) * bn >= n) {
                        *why = "grid of op " + std::to_string(uint32_t(op)) + " does not tile n";
                        return false;
                    }
                }
                // Swiglu staged-row map (BNW 32): CTA-ring row br = wn * 8 + i -> output column c0 + (br >> 4) * 8 +
                // (br & 7) of gate ((br & 8) == 0) / up ((br & 8) != 0); warp-ring warp wn row lr -> column c0 +
                // (wn >> 1) * 8 + lr of gate (wn even) / up (wn odd). Both: a bijection between the 32 staged rows and
                // (16 columns x {gate, up}), identical maps, and gate / up of one column sit at the same (warp pair,
                // lane row) so lane (gid, tig) of warps 2 p / 2 p + 1 hold the same output elements.
                const uint32_t bnw = mg_verify_mxf4_bnw(MgVerifyMxf4Op::GateUpSwiglu);
                const uint32_t bnc = mg_verify_mxf4_out_cols(MgVerifyMxf4Op::GateUpSwiglu);
                std::vector<uint8_t> seen(2u * bnc, 0u);
                for (uint32_t br = 0; br < bnw; ++br) {
                    const uint32_t col = (br >> 4) * 8u + (br & 7u), kind = (br >> 3) & 1u;
                    const uint32_t wn = br / 8u, lr = br % 8u;
                    const uint32_t wcol = (wn >> 1) * 8u + lr, wkind = wn & 1u;
                    if (col >= bnc || col != wcol || kind != wkind) {
                        *why = "swiglu CTA-ring / warp-ring staged-row maps disagree at br " + std::to_string(br);
                        return false;
                    }
                    ++seen[col * 2u + kind];
                }
                if (bnw != 2u * bnc || std::count(seen.begin(), seen.end(), uint8_t(1)) != int(2u * bnc)) {
                    *why = "swiglu staged-row map is not a bijection";
                    return false;
                }
            }
            return true;
        },
        [](const SegIn& in) { return fmt_u("nq", in.n[0]) + fmt_u("nk", in.n[1]) + fmt_u("nv", in.n[2]) + fmt_u("ng", in.n[3]); });
}

// ---------------------------------------------------------------------------------------------------------------------
// P5 MgMxf4Rows bounds at R = 1..64
// ---------------------------------------------------------------------------------------------------------------------
struct RowsIn {
    uint32_t rows = 1, k = 64, terms = 2;
};
bool prop_rows_layout(const prop::Config& cfg) {
    return prop::check<RowsIn>(
        "P5 MgMxf4Rows staging bounds at R = 1..64", cfg,
        [](prop::Rng& r) {
            RowsIn in;
            in.rows  = uint32_t(r.range(1, 64));
            in.k     = 64u * uint32_t(r.chance(1, 4) ? r.range(1, 768) : r.range(1, 160));
            in.terms = uint32_t(r.range(1, 2));
            return in;
        },
        [](const RowsIn& in, std::string* why) {
            const MgMxf4Layout l  = mg_nvfp4_prefill_mxf4_layout(in.rows, in.k, in.terms);
            const uint32_t     bm = mg_verify_mxf4_bm(in.rows);
            if (l.rows_padded < 64u || l.rows_padded % 128u != 0u || bm > l.rows_padded || bm < in.rows) {
                *why = "rows_padded " + std::to_string(l.rows_padded) + " vs BM " + std::to_string(bm);
                return false;
            }
            if (l.total > mg_nvfp4_prefill_mxf4_scratch_bytes(in.rows, in.k) ||
                (in.terms == 1u && l.total > mg_nvfp4_prefill_mxf4_layout(in.rows, in.k, 2u).total)) {
                *why = "layout larger than the T = 2 scratch size";
                return false;
            }
            // Kernel A staging: (row < BM, kt, t) 32 B spans in [q_off, s_off).
            const uint32_t kts[3] = {0u, l.nkt / 2u, l.nkt - 1u};
            for (uint32_t kt : kts) {
                for (uint32_t t = 0; t < l.terms; ++t) {
                    const uint64_t lo = mg_mxf4_q_offset(l, 0u, kt, t);
                    const uint64_t hi = mg_mxf4_q_offset(l, bm - 1u, kt, t) + 32u;
                    // kernel address: aq + row * q_row + (kt * T + t) * 32
                    if (lo != uint64_t(kt) * l.terms * 32u + t * 32u ||
                        hi != uint64_t(bm - 1u) * l.q_row_bytes + (uint64_t(kt) * l.terms + t) * 32u + 32u ||
                        hi > l.s_off) {
                        *why = "A span out of the q section";
                        return false;
                    }
                    // Scale block: words [0, 64) of plane (kt, t) inside [s_off, r_off); every row < BM maps into it.
                    const uint64_t plane = l.s_off + uint64_t(kt) * l.s_kt_bytes + uint64_t(t) * l.s_term_bytes;
                    if (plane + 256u > l.r_off || plane + 256u > l.s_off + uint64_t(l.nkt) * l.s_kt_bytes) {
                        *why = "scale slot block out of the s section";
                        return false;
                    }
                    for (uint32_t row = 0; row < bm; ++row) {
                        const uint64_t so = mg_mxf4_s_offset(l, row, kt, t);
                        if (so < plane || so + 4u > plane + 256u) {
                            *why = "row " + std::to_string(row) + " scale word outside the staged slot block";
                            return false;
                        }
                    }
                }
            }
            if (mg_mxf4_r_offset(l, bm - 1u) + 4u > l.total) {
                *why = "s_row out of bounds";
                return false;
            }
            // Lane -> slot word map used by the kernel: rows gid + 8 h + 16 mt at word (2 gid + h) * 4 + mt.
            for (uint32_t mt = 0; mt < bm / 16u; ++mt)
                for (uint32_t h = 0; h < 2u; ++h)
                    for (uint32_t gid = 0; gid < 8u; ++gid)
                        if (mg_mxf4_scale_slot(mt * 16u + 8u * h + gid) != (2u * gid + h) * 4u + mt) {
                            *why = "slot map != lane word map";
                            return false;
                        }
            return true;
        },
        [](const RowsIn& in) { return fmt_u("rows", in.rows) + fmt_u("k", in.k) + fmt_u("terms", in.terms); });
}

// ---------------------------------------------------------------------------------------------------------------------
// P6 env parsing
// ---------------------------------------------------------------------------------------------------------------------
struct EnvIn {
    std::string s;
    bool        null = false;
};
bool prop_env(const prop::Config& cfg) {
    return prop::check<EnvIn>(
        "P6 env value rules (rollback flag, terms)", cfg,
        [](prop::Rng& r) {
            EnvIn          in;
            static const char* kPick[] = {"", "0", "1", "2", "3", "00", "01", "10", "12", "21", "yes", "true", " 1", "2 "};
            in.null = r.chance(1, 10);
            if (r.chance(1, 2)) {
                in.s = kPick[r.below(sizeof(kPick) / sizeof(kPick[0]))];
            } else {
                const uint32_t len = uint32_t(r.below(4));
                for (uint32_t i = 0; i < len; ++i) in.s.push_back(char('0' + r.below(4)));
            }
            return in;
        },
        [](const EnvIn& in, std::string* why) {
            const char* v       = in.null ? nullptr : in.s.c_str();
            const bool  want_f  = !in.null && !in.s.empty() && in.s != "0";
            const uint32_t want_t = (!in.null && in.s == "1") ? 1u : 2u;
            const bool  got_f   = mg_verify_mxf4_flag_set(v);
            const uint32_t got_t = mg_verify_mxf4_parse_terms(v);
            if (got_f != want_f || got_t != want_t) {
                *why = "flag " + std::to_string(got_f) + " terms " + std::to_string(got_t);
                return false;
            }
            return true;
        },
        [](const EnvIn& in) { return in.null ? std::string("(null)") : "\"" + in.s + "\""; });
}

// ---------------------------------------------------------------------------------------------------------------------
// P7 argmax key order + reduction-order independence
// ---------------------------------------------------------------------------------------------------------------------
uint32_t edge_f32_bits(prop::Rng& r) {
    static const uint32_t kEdges[] = {0x00000000u, 0x80000000u, 0x7F800000u, 0xFF800000u, 0x7FC00000u, 0xFFC00000u,
                                      0x7F800001u, 0x00000001u, 0x80000001u, 0x007FFFFFu, 0x807FFFFFu, 0x00800000u,
                                      0x3F800000u, 0xBF800000u, 0x7F7FFFFFu, 0xFF7FFFFFu};
    switch (r.below(4)) {
        case 0: return kEdges[r.below(sizeof(kEdges) / sizeof(kEdges[0]))];
        case 1: return r.next_u32();
        case 2: return uint32_t(r.below(8)) << 29;  // few distinct values => many exact ties
        default: {
            const float f = float(int32_t(r.below(9)) - 4) * 0.25f;
            uint32_t    b;
            std::memcpy(&b, &f, 4);
            return b;
        }
    }
}
struct AmIn {
    std::vector<uint32_t> v;
    std::vector<uint32_t> perm;
    uint32_t              split = 1;
};
bool prop_argmax(const prop::Config& cfg) {
    const bool order_ok = prop::check<std::pair<uint32_t, uint32_t>>(
        "P7a integer key order == float order (non-NaN, -0 == +0)", cfg,
        [](prop::Rng& r) { return std::make_pair(edge_f32_bits(r), edge_f32_bits(r)); },
        [](const std::pair<uint32_t, uint32_t>& in, std::string* why) {
            const uint32_t a = in.first, b = in.second;
            if (mg_verify_mxf4_is_nan_bits(a) || mg_verify_mxf4_is_nan_bits(b)) {
                const bool na = std::isnan(bits_f(a)) == mg_verify_mxf4_is_nan_bits(a) &&
                                std::isnan(bits_f(b)) == mg_verify_mxf4_is_nan_bits(b);
                if (!na) *why = "NaN classification";
                return na;
            }
            const float   fa = bits_f(a), fb = bits_f(b);
            const int32_t ka = mg_verify_mxf4_argmax_key(a), kb = mg_verify_mxf4_argmax_key(b);
            const bool    ok = ((ka > kb) == (fa > fb)) && ((ka == kb) == (fa == fb)) &&
                            mg_verify_mxf4_argmax_better(a, 3, b, 5) == mg_argmax_better(fa, 3, fb, 5) &&
                            mg_verify_mxf4_argmax_better(a, 5, b, 3) == mg_argmax_better(fa, 5, fb, 3);
            if (!ok) *why = "key order disagrees with float order";
            return ok;
        },
        [](const std::pair<uint32_t, uint32_t>& in) { return fmt_u("a", in.first) + fmt_u("b", in.second); });

    const bool reduce_ok = prop::check<AmIn>(
        "P7b chunked / permuted argmax == sequential mg_argmax_exact model", cfg,
        [](prop::Rng& r) {
            AmIn           in;
            const uint32_t n = uint32_t(r.range(1, 300));
            const bool     all_nan = r.chance(1, 12);
            for (uint32_t i = 0; i < n; ++i) in.v.push_back(all_nan ? 0x7FC00000u : edge_f32_bits(r));
            in.perm.resize(n);
            for (uint32_t i = 0; i < n; ++i) in.perm[i] = i;
            for (uint32_t i = n; i > 1; --i) std::swap(in.perm[i - 1], in.perm[r.below(i)]);
            in.split = uint32_t(r.range(1, 70));  // "CTA" width
            return in;
        },
        [](const AmIn& in, std::string* why) {
            constexpr int32_t  kOff   = 1000;
            constexpr int32_t  kNoId  = 0x7FFFFFFF;
            constexpr uint32_t kNone  = 0xFF800000u;
            // Reference: mg_argmax_exact (float compare, NaN skipped, (-inf, kNoId) start).
            float   rv = -std::numeric_limits<float>::infinity();
            int32_t ri = kNoId;
            for (uint32_t i = 0; i < in.v.size(); ++i) {
                const float x = bits_f(in.v[i]);
                if (std::isnan(x)) continue;
                if (mg_argmax_better(x, int32_t(i), rv, ri)) {
                    rv = x;
                    ri = int32_t(i);
                }
            }
            // Kernel model: per-CTA partials over [c0, c0 + split) visited in a permuted order, then the final reduce
            // over the partials in reverse CTA order (any order: total order).
            std::vector<std::pair<uint32_t, int32_t>> parts;
            for (uint32_t c0 = 0; c0 < in.v.size(); c0 += in.split) {
                uint32_t bv = kNone;
                int32_t  bi = kNoId;
                for (uint32_t p : in.perm) {
                    if (p < c0 || p >= c0 + in.split) continue;
                    if (mg_verify_mxf4_is_nan_bits(in.v[p])) continue;
                    if (mg_verify_mxf4_argmax_better(in.v[p], int32_t(p), bv, bi)) {
                        bv = in.v[p];
                        bi = int32_t(p);
                    }
                }
                parts.emplace_back(bv, bi);
            }
            uint32_t bv = kNone;
            int32_t  bi = kNoId;
            for (size_t j = parts.size(); j-- > 0;) {
                if (mg_verify_mxf4_argmax_better(parts[j].first, parts[j].second, bv, bi)) {
                    bv = parts[j].first;
                    bi = parts[j].second;
                }
            }
            const int32_t  got_id  = bi == kNoId ? kOff : kOff + bi;
            const uint32_t got_val = bi == kNoId ? 0x7FC00000u : bv;
            const int32_t  want_id = ri == kNoId ? kOff : kOff + ri;
            uint32_t       want_val;
            if (ri == kNoId) {
                want_val = 0x7FC00000u;
            } else {
                std::memcpy(&want_val, &rv, 4);
            }
            // Value bits: the reference keeps the FIRST (lowest-id) of equal values, so -0 vs +0 bits must agree too.
            if (got_id != want_id || got_val != want_val) {
                *why = "id " + std::to_string(got_id) + " vs " + std::to_string(want_id) + ", bits " +
                       std::to_string(got_val) + " vs " + std::to_string(want_val);
                return false;
            }
            return true;
        },
        [](const AmIn& in) { return fmt_u("n", in.v.size()) + fmt_u("split", in.split); });
    return order_ok && reduce_ok;
}

}  // namespace

int main(int argc, char** argv) {
    const prop::Config cfg = prop::config_from_args(argc, argv, 300);
    prop::print_banner("prop_mg_verify_mxf4", cfg);
    tally(prop_eligible(cfg));
    tally(prop_bm());
    tally(prop_smem());
    tally(prop_segments(cfg));
    tally(prop_rows_layout(cfg));
    tally(prop_env(cfg));
    tally(prop_argmax(cfg));
    if (g_failures == 0) {
        std::printf("=== ALL MUSE-GLIMMER MXF4 VERIFY PROPERTIES PASSED ===\n");
        return 0;
    }
    std::fprintf(stderr, "=== %d PROPERTY GROUP FAILURE(S) ===\n", g_failures);
    return 1;
}
