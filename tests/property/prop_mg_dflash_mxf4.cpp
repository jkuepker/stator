// tests/property/prop_mg_dflash_mxf4.cpp — deterministic-seed randomized HOST properties of the Muse-Glimmer DFlash-2
// native sm_121a W4A4 drafter kernels' Wave G2c tiling (src/models/muse_glimmer/kernels/mg_dflash_mxf4.hpp: per-warp
// cp.async rings, mg_verify_mxf4 BM 16 pattern). Pure C++20 (no CUDA headers, no device): the GPU bit contract is
// covered by tests/muse_glimmer/test_mg_dflash_mxf4.cu.
//
//   P1 SMEM / occupancy: warp-ring stage bytes == the section sum (E2M1 [rows][128 B] + scale chunks [rows][16 B]),
//      128 B aligned; GEMM (n8 / n8 pair) and head CTA SMEM <= 48 KiB static; min CTAs maximal and fitting 100 KiB / SM;
//      pinned audit (18432 B / 5, 27648 B / 3, 45568 B / 2); every head CTA co-resident on 48 SMs; odd list stride;
//      the head's CTA lists fit the shared scratch formula and the <= 64-list merge levels
//   P2 K-split coverage: for random k (multiple of 256) and every cfg (kWK 1 / 2 / 4) the groups wk + i kWK, i < nl(wk),
//      partition [0, k / 256) exactly, ascending per warp, warp loads differ by <= 1 group
//   P3 head assignment: for random n, G = mg_df_mxf4_head_ctas(n) == min(96, ceil(n / 64)) >= 1; every n8 subtile is
//      owned by exactly one (warp, m) with strictly ascending columns per warp; pairs = ceil(cnt / 2); per-warp subtile
//      counts differ by <= 1
//   P4 activation addressing: every A fragment / scale word the warp-ring kernels read for (row < 16, k-tile, term,
//      tig) == the mg_df_mxf4_q_offset / mg_df_mxf4_s_offset arithmetic and lies inside its section
//   P5 top-16 fast reject: a host model of the head (per-warp exact lists fed in ascending-id subtile pairs, key-only
//      threshold (0 while a slot is empty), 4 insertion rounds, rank merge of the 4 warp lists, multi-CTA list merge)
//      == the full sort by (sanitized key desc, id asc) on random FP32 bit patterns (NaN, +-0, +-Inf, many exact ties),
//      ids AND value bits; and the fast-reject lists == the lists without the filter (the filter never drops a winner)
//
// Seed: --seed N / --seed=N / STATOR_PROP_SEED; trials: --trials N / STATOR_PROP_TRIALS (prop_runner.hpp).
// Exit code: 0 = pass, 1 = failure.

#include "models/muse_glimmer/kernels/mg_dflash_kernels.hpp"
#include "models/muse_glimmer/kernels/mg_dflash_mxf4.hpp"
#include "models/muse_glimmer/kernels/mg_kernels.hpp"

#include "prop_runner.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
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

// ---------------------------------------------------------------------------------------------------------------------
// P1 SMEM / occupancy
// ---------------------------------------------------------------------------------------------------------------------
bool maximal_min_ctas(uint32_t smem, uint32_t mc) {
    const uint32_t per = smem + kMgDfMxf4SmemResCta;
    return mc >= 1u && mc <= kMgDfMxf4MaxMinCtas && mc * per <= kMgDfMxf4SmemPerSm &&
           (mc == kMgDfMxf4MaxMinCtas || (mc + 1u) * per > kMgDfMxf4SmemPerSm);
}
bool prop_smem() {
    bool ok = true;
    for (uint32_t rows = 8; rows <= 16; rows += 8) {
        const uint32_t s = mg_df_mxf4_warp_stage_bytes(rows);
        ok = ok && s == rows * kMgDfMxf4GroupKt * 32u + rows * 16u && s % 128u == 0u && (rows * 128u) % 128u == 0u;
    }
    for (int paired = 0; paired < 2; ++paired) {
        const uint32_t sm = mg_df_mxf4_gemm_smem_bytes(paired != 0);
        const uint32_t st = paired != 0 ? kMgDfMxf4PairStages : kMgDfMxf4BodyStages;
        const uint32_t mc = mg_df_mxf4_min_ctas_for_smem(sm);
        const bool     t_ok = sm == kMgDfMxf4Warps * st * mg_df_mxf4_warp_stage_bytes(paired != 0 ? 16u : 8u) &&
                          st >= 2u && sm <= kMgDfMxf4StaticSmemMax && maximal_min_ctas(sm, mc) &&
                          3u * 4u * 32u * 4u * (paired != 0 ? 2u : 1u) <= sm;  // K-split partials reuse the rings
        if (!t_ok) std::fprintf(stderr, "[PROP FAIL] P1 gemm paired %d: smem %u stages %u min %u\n", paired, sm, st, mc);
        ok = ok && t_ok;
    }
    const uint32_t hl = mg_df_mxf4_head_list_bytes(), hw = mg_df_mxf4_head_warp_bytes(), hs = mg_df_mxf4_head_smem_bytes();
    const uint32_t hm = mg_df_mxf4_min_ctas_for_smem(hs);
    const bool     h_ok = hl == kMgDfMxf4Rows * kMgDfMxf4ListStride * 4u && hl % 16u == 0u &&
                      hw == kMgDfMxf4HeadStages * mg_df_mxf4_warp_stage_bytes(16u) + 2u * hl && hw % 128u == 0u &&
                      hs == kMgDfMxf4Warps * hw && hs <= kMgDfMxf4StaticSmemMax && maximal_min_ctas(hs, hm) &&
                      hm * 48u >= kMgDfMxf4HeadCtas && kMgDfMxf4ListStride % 2u == 1u &&
                      kMgDfMxf4ListStride >= kMgDfTopK && kMgDfMxf4HeadStages >= 2u;
    if (!h_ok) std::fprintf(stderr, "[PROP FAIL] P1 head: list %u warp %u smem %u min %u\n", hl, hw, hs, hm);
    ok = ok && h_ok;
    // Pinned audit (== the .cu static_asserts and test_mg_dflash_mxf4's tile audit).
    ok = ok && mg_df_mxf4_gemm_smem_bytes(false) == 18432u && mg_df_mxf4_min_ctas_for_smem(18432u) == 5u &&
         mg_df_mxf4_gemm_smem_bytes(true) == 27648u && mg_df_mxf4_min_ctas_for_smem(27648u) == 3u && hs == 45568u &&
         hm == 2u;
    // Lists: G <= 96 CTA lists + 2 merge temporaries fit the shared scratch formula; <= 2 merge groups of <= 64.
    for (uint32_t rows = 1; rows <= kMgDfMxf4Rows; ++rows)
        ok = ok && mg_df_lm_head_top16_scratch_bytes(rows) >= 8ull * (kMgDfMxf4HeadCtas + 2u) * rows * kMgDfTopK;
    ok = ok && kMgDfMxf4HeadCtas <= 2u * kMgDfMaxMergeLists && kMgDfMxf4HeadBN == 16u * kMgDfMxf4Warps &&
         kMgDfMxf4KAlign == 64u * kMgDfMxf4GroupKt && kMgDfMxf4NumKernels == 23u;
    std::printf("[prop] %s P1 SMEM / occupancy / launch-bounds table\n", ok ? "PASS" : "FAIL");
    return ok;
}

// ---------------------------------------------------------------------------------------------------------------------
// P2 K-split coverage (host model of mg_df_mxf4_gemm_kernel's warp -> 256-k group map)
// ---------------------------------------------------------------------------------------------------------------------
bool prop_ksplit(const prop::Config& cfg) {
    return prop::check<uint32_t>(
        "P2 K-split groups partition [0, k / 256) per cfg", cfg,
        [](prop::Rng& r) { return uint32_t(r.range(1, kMgDfMxf4MaxK / kMgDfMxf4KAlign)); },
        [](const uint32_t& ng, std::string* why) {
            for (uint32_t kwk = 1; kwk <= 4u; kwk *= 2u) {
                std::vector<uint32_t> hit(ng, 0u);
                uint32_t              lo = ~0u, hi = 0u;
                for (uint32_t wk = 0; wk < kwk; ++wk) {
                    const uint32_t nl = ng > wk ? (ng - 1u - wk) / kwk + 1u : 0u;
                    lo                = std::min(lo, nl);
                    hi                = std::max(hi, nl);
                    uint32_t prev     = 0u;
                    for (uint32_t i = 0; i < nl; ++i) {
                        const uint32_t g = wk + i * kwk;
                        if (g >= ng || (i > 0u && g <= prev)) {
                            *why = "group out of range / not ascending (kWK " + std::to_string(kwk) + ")";
                            return false;
                        }
                        ++hit[g];
                        prev = g;
                    }
                }
                for (uint32_t g = 0; g < ng; ++g) {
                    if (hit[g] != 1u) {
                        *why = "group " + std::to_string(g) + " covered " + std::to_string(hit[g]) + "x (kWK " +
                               std::to_string(kwk) + ")";
                        return false;
                    }
                }
                if (hi - lo > 1u) {
                    *why = "unbalanced warp loads";
                    return false;
                }
            }
            return true;
        },
        [](const uint32_t& ng) { return fmt_u("k", uint64_t(ng) * kMgDfMxf4KAlign); });
}

// ---------------------------------------------------------------------------------------------------------------------
// P3 head subtile assignment (host model of mg_df_mxf4_head_kernel's warp -> n8 subtile map)
// ---------------------------------------------------------------------------------------------------------------------
uint32_t warp_subtiles(uint32_t gw, uint32_t W, uint32_t s8) { return gw < s8 ? (s8 - 1u - gw) / W + 1u : 0u; }
bool prop_head_map(const prop::Config& cfg) {
    return prop::check<uint32_t>(
        "P3 head: every n8 subtile owned once, ascending per warp, balanced", cfg,
        [](prop::Rng& r) {
            switch (r.below(4)) {
                case 0: return uint32_t(r.range(1, 200));
                case 1: return uint32_t(r.range(1, 7000));
                case 2: return uint32_t(r.range(90000, 210000));
                default: return uint32_t(64u * r.range(1, 120) + r.below(3));
            }
        },
        [](const uint32_t& n, std::string* why) {
            const uint32_t G  = mg_df_mxf4_head_ctas(n);
            const uint32_t gt = std::min<uint32_t>(kMgDfMxf4HeadCtas, (n + 63u) / 64u);
            if (G != gt || G < 1u || G > kMgDfMxf4HeadCtas) {
                *why = "G " + std::to_string(G) + " != min(96, ceil(n / 64)) " + std::to_string(gt);
                return false;
            }
            const uint32_t        W = G * kMgDfMxf4Warps, s8 = (n + 7u) / 8u;
            std::vector<uint8_t>  hit(s8, 0u);
            uint32_t              lo = ~0u, hi = 0u, total = 0u;
            for (uint32_t gw = 0; gw < W; ++gw) {
                const uint32_t cnt = warp_subtiles(gw, W, s8);
                const uint32_t npr = (cnt + 1u) / 2u;
                if (2u * npr < cnt || 2u * npr > cnt + 1u) {
                    *why = "pair count";
                    return false;
                }
                lo = std::min(lo, cnt);
                hi = std::max(hi, cnt);
                total += cnt;
                uint32_t prev_col = 0u;
                for (uint32_t m = 0; m < cnt; ++m) {
                    const uint32_t s = gw + m * W;
                    if (s >= s8 || hit[s] != 0u || (m > 0u && s * 8u <= prev_col)) {
                        *why = "subtile " + std::to_string(s) + " out of range / duplicated / not ascending";
                        return false;
                    }
                    hit[s]   = 1u;
                    prev_col = s * 8u;
                }
            }
            if (total != s8 || hi - lo > 1u) {
                *why = "coverage " + std::to_string(total) + " / " + std::to_string(s8) + " or imbalance";
                return false;
            }
            return true;
        },
        [](const uint32_t& n) { return fmt_u("n", n); });
}

// ---------------------------------------------------------------------------------------------------------------------
// P4 activation addressing (the kernels' A fragment / scale word offsets vs the layout helpers)
// ---------------------------------------------------------------------------------------------------------------------
struct AddrIn {
    uint32_t k = 0, terms = 1;
};
bool prop_addr(const prop::Config& cfg) {
    return prop::check<AddrIn>(
        "P4 A fragment / scale word offsets == layout helpers, inside their sections", cfg,
        [](prop::Rng& r) {
            AddrIn in;
            in.k     = kMgDfMxf4KAlign * uint32_t(r.range(1, kMgDfMxf4MaxK / kMgDfMxf4KAlign));
            in.terms = uint32_t(r.range(1, 2));
            return in;
        },
        [](const AddrIn& in, std::string* why) {
            const MgDfMxf4Layout l   = mg_df_mxf4_layout(in.k, in.terms);
            const uint32_t       nkt = in.k / 64u;
            for (uint32_t kt : {0u, 1u, nkt / 2u, nkt - 1u}) {
                for (uint32_t t = 0; t < in.terms; ++t) {
                    for (uint32_t lane = 0; lane < 32u; ++lane) {
                        const uint32_t gid = lane >> 2, tig = lane & 3u;
                        // q: a_base = gid q_row + 4 tig; + kt T 32 + t 32 (+ 8 q_row) (+ 16)
                        for (uint32_t h = 0; h < 2u; ++h) {
                            for (uint32_t hf = 0; hf < 2u; ++hf) {
                                const uint64_t got = uint64_t(gid) * l.q_row + 4u * tig + uint64_t(kt) * (in.terms * 32u) +
                                                     t * 32u + 8ull * l.q_row * h + 16u * hf;
                                const uint64_t want = mg_df_mxf4_q_offset(l, gid + 8u * h, kt, t) - l.q_off + 4u * tig +
                                                      16u * hf;
                                if (got != want || l.q_off + got + 4u > l.s_off) {
                                    *why = "q offset kt " + std::to_string(kt) + " lane " + std::to_string(lane);
                                    return false;
                                }
                            }
                        }
                        // s: as_base = (gid + 8 (tig & 1)) 4; + kt T 64 + t 64
                        const uint32_t row  = gid + 8u * (tig & 1u);
                        const uint64_t sgot = uint64_t(row) * 4u + uint64_t(kt) * (in.terms * 64u) + t * 64u;
                        if (sgot != mg_df_mxf4_s_offset(l, row, kt, t) - l.s_off || l.s_off + sgot + 4u > l.r_off) {
                            *why = "s offset kt " + std::to_string(kt) + " lane " + std::to_string(lane);
                            return false;
                        }
                    }
                }
            }
            return true;
        },
        [](const AddrIn& in) { return fmt_u("k", in.k) + fmt_u("terms", in.terms); });
}

// ---------------------------------------------------------------------------------------------------------------------
// P5 top-16 fast reject (host model of the head's per-warp lists, CTA rank merge and the multi-CTA list merge)
// ---------------------------------------------------------------------------------------------------------------------
constexpr uint32_t kNegInf = 0xFF800000u;
uint32_t sanitize(uint32_t b) { return (b & 0x7FFFFFFFu) > 0x7F800000u ? kNegInf : b; }
uint32_t sort_key(uint32_t b) {
    if ((b & 0x7FFFFFFFu) == 0u) b = 0u;
    return (b & 0x80000000u) != 0u ? ~b : (b | 0x80000000u);
}
struct Ent {
    uint32_t v  = kNegInf;
    int32_t  id = -1;
};
bool better(const Ent& a, const Ent& b) {
    if (a.id < 0) return false;
    if (b.id < 0) return true;
    const uint32_t ka = sort_key(a.v), kb = sort_key(b.v);
    return ka > kb || (ka == kb && a.id < b.id);
}
void list_insert(std::vector<Ent>& l, const Ent& c) {  // == dfx_list_insert
    if (!better(c, l[15])) return;
    uint32_t j = 15u;
    while (j > 0u && better(c, l[j - 1u])) {
        l[j] = l[j - 1u];
        --j;
    }
    l[j] = c;
}
uint32_t list_thr(const std::vector<Ent>& l) { return l[15].id >= 0 ? sort_key(l[15].v) : 0u; }
uint32_t list_rank(const std::vector<Ent>& l, const Ent& c) {  // == dfx_list_rank (5-step lower bound)
    uint32_t pos = 0u;
    for (uint32_t s = 16u; s > 0u; s >>= 1)
        if (pos + s <= 16u && better(l[pos + s - 1u], c)) pos += s;
    return pos;
}
uint32_t edge_f32_bits(prop::Rng& r) {
    static const uint32_t kEdges[] = {0x00000000u, 0x80000000u, 0x7F800000u, 0xFF800000u, 0x7FC00000u, 0xFFC00000u,
                                      0x7F800001u, 0x00000001u, 0x80000001u, 0x3F800000u, 0xBF800000u, 0x7F7FFFFFu};
    switch (r.below(4)) {
        case 0: return kEdges[r.below(sizeof(kEdges) / sizeof(kEdges[0]))];
        case 1: return r.next_u32();
        default: return uint32_t(r.below(6)) << 29;  // few distinct values => many exact ties
    }
}
struct TopIn {
    std::vector<uint32_t> v;  // raw logit bits of one row, column c = v[c]
    int32_t               off = 0;
};
bool prop_top16(const prop::Config& cfg) {
    return prop::check<TopIn>(
        "P5 per-warp fast-reject lists + rank merge == full (key desc, id asc) sort", cfg,
        [](prop::Rng& r) {
            TopIn          in;
            const uint32_t n = uint32_t(r.chance(1, 3) ? r.range(1, 140) : r.range(1, 9000));
            in.off           = int32_t(r.below(5000));
            for (uint32_t i = 0; i < n; ++i) in.v.push_back(edge_f32_bits(r));
            if (r.chance(1, 6)) std::fill(in.v.begin(), in.v.end(), in.v[0]);  // every column ties
            return in;
        },
        [](const TopIn& in, std::string* why) {
            const uint32_t n = uint32_t(in.v.size());
            // Reference: full sort of the sanitized row.
            std::vector<Ent> all(n);
            for (uint32_t c = 0; c < n; ++c) all[c] = Ent{sanitize(in.v[c]), int32_t(c) + in.off};
            std::stable_sort(all.begin(), all.end(), [](const Ent& a, const Ent& b) { return better(a, b); });
            all.resize(16u);  // missing slots: (-1, -inf) defaults when n < 16
            for (uint32_t i = n; i < 16u; ++i) all[i] = Ent{};
            // Kernel model.
            const uint32_t G = mg_df_mxf4_head_ctas(n), W = G * kMgDfMxf4Warps, s8 = (n + 7u) / 8u;
            std::vector<Ent> pool;  // every CTA list (model of mg_df_top16_merge_exact: exact union top-16)
            for (uint32_t b = 0; b < G; ++b) {
                std::vector<std::vector<Ent>> wl(kMgDfMxf4Warps, std::vector<Ent>(16u));
                for (uint32_t w = 0; w < kMgDfMxf4Warps; ++w) {
                    const uint32_t   gw  = b * kMgDfMxf4Warps + w;
                    const uint32_t   cnt = warp_subtiles(gw, W, s8);
                    std::vector<Ent> nof(16u);  // same warp, no fast reject (every candidate inserted)
                    uint32_t         thr = 0u;
                    for (uint32_t pr = 0; pr < (cnt + 1u) / 2u; ++pr) {
                        // lane tig holds columns 2 tig + {0, 1} of both subtiles; survivors inserted in rounds tig.
                        std::vector<Ent> pass[4];
                        for (uint32_t nt = 0; nt < 2u; ++nt) {
                            const uint32_t m = 2u * pr + nt;
                            if (m >= cnt) continue;
                            for (uint32_t j = 0; j < 8u; ++j) {
                                const uint32_t col = (gw + m * W) * 8u + j;
                                if (col >= n) continue;
                                const Ent e{sanitize(in.v[col]), int32_t(col) + in.off};
                                list_insert(nof, e);
                                if (sort_key(e.v) > thr) pass[j / 2u].push_back(e);
                            }
                        }
                        for (uint32_t t = 0; t < 4u; ++t)
                            for (const Ent& e : pass[t]) list_insert(wl[w], e);
                        thr = list_thr(wl[w]);
                    }
                    for (uint32_t i = 0; i < 16u; ++i) {
                        if (nof[i].id != wl[w][i].id || nof[i].v != wl[w][i].v) {
                            *why = "fast reject dropped a winner (CTA " + std::to_string(b) + " warp " +
                                   std::to_string(w) + " slot " + std::to_string(i) + ")";
                            return false;
                        }
                    }
                }
                // CTA rank merge.
                std::vector<Ent> cl(16u);
                uint32_t         nreal = 0u;
                for (uint32_t w = 0; w < kMgDfMxf4Warps; ++w) {
                    for (uint32_t i = 0; i < 16u; ++i) {
                        const Ent& e = wl[w][i];
                        if (e.id < 0) continue;
                        ++nreal;
                        uint32_t rk = 0u;
                        for (uint32_t w2 = 0; w2 < kMgDfMxf4Warps; ++w2) rk += list_rank(wl[w2], e);
                        if (rk < 16u) {
                            if (cl[rk].id >= 0) {
                                *why = "rank collision";
                                return false;
                            }
                            cl[rk] = e;
                        }
                    }
                }
                for (uint32_t i = 0; i < 16u; ++i) {
                    if ((i < nreal) != (cl[i].id >= 0)) {
                        *why = "CTA list slot " + std::to_string(i) + " fill mismatch";
                        return false;
                    }
                    if (cl[i].id >= 0) pool.push_back(cl[i]);
                }
            }
            std::stable_sort(pool.begin(), pool.end(), [](const Ent& a, const Ent& b) { return better(a, b); });
            pool.resize(std::max<size_t>(pool.size(), 16u));
            for (uint32_t i = 0; i < 16u; ++i) {
                const Ent got = pool[i];
                if (got.id != all[i].id || (got.id >= 0 && got.v != all[i].v)) {
                    *why = "slot " + std::to_string(i) + ": id " + std::to_string(got.id) + " vs " +
                           std::to_string(all[i].id) + ", bits " + std::to_string(got.v) + " vs " +
                           std::to_string(all[i].v);
                    return false;
                }
            }
            return true;
        },
        [](const TopIn& in) { return fmt_u("n", in.v.size()) + fmt_u("off", uint64_t(in.off)); });
}

}  // namespace

int main(int argc, char** argv) {
    const prop::Config cfg = prop::config_from_args(argc, argv, 200);
    prop::print_banner("prop_mg_dflash_mxf4", cfg);
    tally(prop_smem());
    tally(prop_ksplit(cfg));
    tally(prop_head_map(cfg));
    tally(prop_addr(cfg));
    tally(prop_top16(cfg));
    if (g_failures == 0) {
        std::printf("=== ALL MUSE-GLIMMER DFLASH MXF4 PROPERTIES PASSED ===\n");
        return 0;
    }
    std::fprintf(stderr, "=== %d PROPERTY GROUP FAILURE(S) ===\n", g_failures);
    return 1;
}
