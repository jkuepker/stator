// tests/muse_glimmer/test_mg_forward.cpp — Muse-Glimmer-1.5 engine suite: tiny synthetic model, independent CPU
// reference (contract §3 math with the mg-kernels BF16 rounding points) vs the GPU engine.
//
// Exit codes: 0 = pass, 1 = fail. Host sections ALWAYS run; GPU sections are skipped (exit 0 when every host check
// passed) when no CUDA device is present or the build has no JSON metadata backend.
//
// Host sections:
//   1. math:    CenteredRMSNorm (x * (1 + w)) vs final standard RMSNorm (x * w), NoPE on l % 4 == 3 vs RoPE elsewhere
//               (mg_sincosf_bits_exact vs libm), softcap 20 * tanh(x * 0.19611613513818404 / 20) (bounded, odd, monotone,
//               ~x * mult near 0), contract constants of the tiny fixture.
//   2. ref:     reference causality (a row's logits do not depend on later tokens) and the SWA window (tokens older than
//               the window change nothing on SWA-only paths but do on full NoPE layers).
//   3. bundle:  STATOR01 v2 fixture in the mg-packer layout (canonical names, NVFP4 U8 logical [N, K] + E4M3 aux +
//               scalar_scale, BF16 norms, local_layer_mask_u64) read back bit-exactly by MgBundleReader.
// GPU sections (./mg_test_fixture/tiny_mg.stator):
//   4. G0:      a verify pass of R = 1..16 rows is BITWISE equal to R token-by-token R = 1 passes (softcapped logits).
//   5. ref:     GPU logits vs the CPU reference (tolerance: FP32 accumulation order / libdevice expf / tanhf).
//   6. graphs:  CUDA graphs on == off (bitwise); |logits| <= 20 (softcap); prompt_logprobs == log_softmax(logits).
//   7. prefill: chunked mg_mma prefill first-token logits vs the reference (looser tolerance); serving API smoke
//               (submit / stream / Length finish) == debug greedy tokens.

#include "models/muse_glimmer/kernels/mg_kernels.hpp"
#include "models/muse_glimmer/mg_c2r2_helpers.hpp"
#include "models/muse_glimmer/mg_config.hpp"
#include "models/muse_glimmer/mg_constants.hpp"
#include "models/muse_glimmer/mg_dflash.hpp"
#include "models/muse_glimmer/mg_graph.hpp"
#include "models/muse_glimmer/mg_kv_state.hpp"
#include "models/muse_glimmer/mg_r1_helpers.hpp"
#include "models/muse_glimmer/mg_w12_helpers.hpp"
#include "models/muse_glimmer/mg_weights.hpp"

#include "format/bundle_mmap.hpp"  // peek_bundle_info
#include "format/json_meta.hpp"    // json_meta_backend_available

#include "stator/cuda_ctx.hpp"
#include "stator/engine.hpp"
#include "stator/format.hpp"
#include "stator/types.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <system_error>
#include <vector>

namespace fs = std::filesystem;
using namespace stator;
using namespace stator::muse_glimmer;
namespace kn = stator::muse_glimmer::kernels;

namespace {

int g_checks = 0;
int g_fail   = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        ++g_checks;                                                              \
        if (!(cond)) {                                                           \
            ++g_fail;                                                            \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        }                                                                        \
    } while (0)

#define CHECK_OK(expr)                                                                                       \
    do {                                                                                                     \
        ++g_checks;                                                                                          \
        const Status _s = (expr);                                                                            \
        if (!_s.ok()) {                                                                                      \
            ++g_fail;                                                                                        \
            std::fprintf(stderr, "FAIL %s:%d: %s -> %s\n", __FILE__, __LINE__, #expr, _s.message.c_str()); \
        }                                                                                                    \
    } while (0)

// ---------------------------------------------------------------------------------------------------------------------
// Numerics helpers
// ---------------------------------------------------------------------------------------------------------------------
uint32_t fbits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return u;
}

uint16_t f32_to_bf16(float f) {
    uint32_t u = fbits(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x40u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

float bf16_to_f32(uint16_t h) {
    const uint32_t u = uint32_t(h) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

float bf(float x) { return bf16_to_f32(f32_to_bf16(x)); }

float softcap(float x, float mult, float cap) { return cap * std::tanh((x * mult) / cap); }

// Tiny fixture geometry: 8 layers (full NoPE layers 3 and 7), window 8, head_dim 128 (kernel contract).
MgSyntheticSpec tiny_spec() {
    MgSyntheticSpec s;
    s.num_layers = 8;
    s.hidden_size = 256;
    s.num_q_heads = 4;
    s.num_kv_heads = 2;
    s.head_dim = 128;
    s.sliding_window = 8;
    s.intermediate_size = 512;
    s.vocab_size = 1024;
    return s;
}

// ---------------------------------------------------------------------------------------------------------------------
// CPU reference (contract §3, rounding points of kernels/mg_kernels.hpp)
// ---------------------------------------------------------------------------------------------------------------------
struct RefMat {
    std::vector<float> wq;  // e2m1 * e4m3 (WITHOUT scale2), [n, k]
    float              s2 = 1.0f;
    uint32_t           n = 0, k = 0;
};

RefMat ref_mat(const MgHostNvfp4& t) {
    RefMat m;
    MgHostNvfp4 u = t;
    u.scale2 = 1.0f;
    mg_dequant_nvfp4_host(u, &m.wq);
    m.s2 = t.scale2;
    m.n = t.n;
    m.k = t.k;
    return m;
}

// y[n] = (sum_k x[k] * wq[n, k]) * s2 (FP32 epilogue), optionally BF16-rounded.
std::vector<float> gemv(const RefMat& m, const std::vector<float>& x, bool to_bf16) {
    std::vector<float> y(m.n);
    for (uint32_t r = 0; r < m.n; ++r) {
        const float* w = m.wq.data() + size_t(r) * m.k;
        float acc = 0.0f;
        for (uint32_t c = 0; c < m.k; ++c) acc = std::fma(x[c], w[c], acc);
        const float v = acc * m.s2;
        y[r] = to_bf16 ? bf(v) : v;
    }
    return y;
}

float inv_rms(const float* x, uint32_t n, float eps) {
    float ss = 0.0f;
    for (uint32_t i = 0; i < n; ++i) ss = std::fma(x[i], x[i], ss);
    return 1.0f / std::sqrt(ss / float(n) + eps);
}

// Centered (1 + w) or standard (w) RMSNorm, BF16 output.
std::vector<float> rmsnorm(const std::vector<float>& x, const std::vector<uint16_t>& w, float eps, bool centered) {
    const uint32_t n = static_cast<uint32_t>(x.size());
    const float r = inv_rms(x.data(), n, eps);
    std::vector<float> y(n);
    for (uint32_t i = 0; i < n; ++i) {
        const float wf = bf16_to_f32(w[i]);
        y[i] = bf((x[i] * r) * (centered ? 1.0f + wf : wf));
    }
    return y;
}

// Weightless per-head QK norm * scale + optional NeoX RoPE (mg_qk_norm_rope_exact), BF16 output.
void qk_head(float* x, uint32_t dh, float scale, float eps, bool rope, int32_t pos, const float* inv) {
    const float r = inv_rms(x, dh, eps);
    std::vector<float> xs(dh);
    for (uint32_t i = 0; i < dh; ++i) xs[i] = (x[i] * r) * scale;
    if (rope) {
        const uint32_t half = dh / 2u;
        for (uint32_t i = 0; i < half; ++i) {
            const float ang = float(pos) * inv[i];
            float s = 0.0f, c = 0.0f;
            kn::mg_sincosf_bits_exact(ang, fbits(ang), &s, &c);
            const float a = xs[i], b = xs[i + half];
            x[i] = bf(a * c - b * s);
            x[i + half] = bf(b * c + a * s);
        }
    } else {
        for (uint32_t i = 0; i < dh; ++i) x[i] = bf(xs[i]);
    }
}

struct RefModel {
    MgConfig c;
    std::vector<float> embed_wq;  // [V, D] e2m1 * e4m3
    float embed_s2 = 1.0f;
    RefMat lm;
    std::vector<uint16_t> final_norm;
    struct Layer {
        RefMat q, k, v, g, o, mg, mu, md;
        std::vector<uint16_t> in_n, pa_n, pf_n, ff_n;
    };
    std::vector<Layer> layers;
    float inv[64] = {};

    RefModel(const MgConfig& cfg, const MgHostWeights& w) : c(cfg) {
        MgHostNvfp4 e = w.embed;
        e.scale2 = 1.0f;
        mg_dequant_nvfp4_host(e, &embed_wq);
        embed_s2 = w.embed.scale2;
        lm = ref_mat(w.lm_head);
        final_norm = w.final_norm;
        for (const MgHostLayer& L : w.layers) {
            Layer r;
            r.q = ref_mat(L.q);
            r.k = ref_mat(L.k);
            r.v = ref_mat(L.v);
            r.g = ref_mat(L.gate);
            r.o = ref_mat(L.o);
            r.mg = ref_mat(L.mlp_gate);
            r.mu = ref_mat(L.mlp_up);
            r.md = ref_mat(L.mlp_down);
            r.in_n = L.input_norm;
            r.pa_n = L.post_attn_norm;
            r.pf_n = L.pre_ff_norm;
            r.ff_n = L.post_ff_norm;
            layers.push_back(std::move(r));
        }
        kn::mg_rope_inv_freq_host(c.rope_theta, c.head_dim, inv);
    }

    // Softcapped logits [P, V] of every prompt row (causal, one position at a time).
    std::vector<float> logits(const std::vector<int32_t>& toks) const {
        const uint32_t D = c.hidden_size, V = c.vocab_size, Dh = c.head_dim, Hq = c.num_q_heads, Hkv = c.num_kv_heads;
        const uint32_t P = static_cast<uint32_t>(toks.size());
        const float sm = static_cast<float>(1.0 / std::sqrt(double(Dh)));
        std::vector<std::vector<float>> kc(c.num_layers), vc(c.num_layers);  // [pos * Hkv * Dh]
        std::vector<float> out(size_t(P) * V);
        for (uint32_t p = 0; p < P; ++p) {
            std::vector<float> h(D);
            const float* er = embed_wq.data() + size_t(toks[p]) * D;
            for (uint32_t i = 0; i < D; ++i) h[i] = bf(er[i] * embed_s2);
            {
                const float r = inv_rms(h.data(), D, c.rms_norm_eps);
                for (uint32_t i = 0; i < D; ++i) h[i] = bf(h[i] * r);
            }
            for (uint32_t l = 0; l < c.num_layers; ++l) {
                const Layer& L = layers[l];
                const std::vector<float> x = rmsnorm(h, L.in_n, c.rms_norm_eps, true);
                std::vector<float> q = gemv(L.q, x, true), k = gemv(L.k, x, true), v = gemv(L.v, x, true);
                const std::vector<float> g = gemv(L.g, x, true);
                const bool rope = c.uses_rope(l);
                for (uint32_t hh = 0; hh < Hq; ++hh) qk_head(q.data() + hh * Dh, Dh, c.qk_scale_factor, c.rms_norm_eps, rope, int32_t(p), inv);
                for (uint32_t hh = 0; hh < Hkv; ++hh) qk_head(k.data() + hh * Dh, Dh, 1.0f, c.rms_norm_eps, rope, int32_t(p), inv);
                kc[l].insert(kc[l].end(), k.begin(), k.end());
                vc[l].insert(vc[l].end(), v.begin(), v.end());
                const uint32_t lo = c.is_full(l) ? 0u : mg_window_lo(p, c.sliding_window);
                std::vector<float> at(size_t(Hq) * Dh);
                for (uint32_t hh = 0; hh < Hq; ++hh) {
                    const uint32_t kvh = hh / (Hq / Hkv);
                    const float* qh = q.data() + hh * Dh;
                    std::vector<float> s(p + 1u - lo);
                    float mx = -INFINITY;
                    for (uint32_t j = lo; j <= p; ++j) {
                        const float* kh = kc[l].data() + (size_t(j) * Hkv + kvh) * Dh;
                        float d = 0.0f;
                        for (uint32_t t = 0; t < Dh; ++t) d = std::fma(qh[t], kh[t], d);
                        s[j - lo] = d * sm;
                        mx = std::max(mx, s[j - lo]);
                    }
                    float den = 0.0f;
                    std::vector<float> o(Dh, 0.0f);
                    for (uint32_t j = lo; j <= p; ++j) {
                        const float e = std::exp(s[j - lo] - mx);
                        den += e;
                        const float* vh = vc[l].data() + (size_t(j) * Hkv + kvh) * Dh;
                        for (uint32_t t = 0; t < Dh; ++t) o[t] = std::fma(e, vh[t], o[t]);
                    }
                    for (uint32_t t = 0; t < Dh; ++t) at[hh * Dh + t] = bf(o[t] / den);
                }
                for (size_t i = 0; i < at.size(); ++i) at[i] = bf(at[i] * (1.0f / (1.0f + std::exp(-g[i]))));
                const std::vector<float> ao = gemv(L.o, at, true);
                const std::vector<float> na = rmsnorm(ao, L.pa_n, c.post_norm_eps, true);
                for (uint32_t i = 0; i < D; ++i) h[i] = bf(h[i] + na[i]);
                const std::vector<float> x2 = rmsnorm(h, L.pf_n, c.rms_norm_eps, true);
                std::vector<float> gg = gemv(L.mg, x2, true);
                const std::vector<float> uu = gemv(L.mu, x2, true);
                for (size_t i = 0; i < gg.size(); ++i) gg[i] = bf((gg[i] * (1.0f / (1.0f + std::exp(-gg[i])))) * uu[i]);
                const std::vector<float> dd = gemv(L.md, gg, true);
                const std::vector<float> nf = rmsnorm(dd, L.ff_n, c.post_norm_eps, true);
                for (uint32_t i = 0; i < D; ++i) h[i] = bf(h[i] + nf[i]);
            }
            const std::vector<float> xf = rmsnorm(h, final_norm, c.rms_norm_eps, false);
            const std::vector<float> lg = gemv(lm, xf, false);
            for (uint32_t i = 0; i < V; ++i) out[size_t(p) * V + i] = softcap(lg[i], c.output_multiplier, c.final_logit_softcap);
        }
        return out;
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// Fixture bundle (mg-packer layout)
// ---------------------------------------------------------------------------------------------------------------------
struct BT {
    std::string          name;
    DType                dtype = DType::U8;
    uint16_t             quant = 0;
    uint8_t              ndim = 2;
    uint64_t             shape[4] = {0, 0, 0, 0};
    std::vector<uint8_t> data, aux;
    float                scalar = 0.0f;
};

uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1u) / a * a; }

void add_nvfp4(const std::string& name, const MgHostNvfp4& t, std::vector<BT>* out) {
    BT b;
    b.name = name;
    b.dtype = DType::U8;
    b.quant = static_cast<uint16_t>(QuantKind::NVFP4_G16);
    b.shape[0] = t.n;
    b.shape[1] = t.k;  // logical (N, K)
    b.data = t.data;
    b.aux = t.scales;  // F8_E4M3 [N, K / 16]
    b.scalar = t.scale2;
    out->push_back(std::move(b));
}

void add_bf16(const std::string& name, const std::vector<uint16_t>& v, std::vector<BT>* out) {
    BT b;
    b.name = name;
    b.dtype = DType::BF16;
    b.ndim = 1;
    b.shape[0] = v.size();
    b.data.resize(v.size() * 2u);
    std::memcpy(b.data.data(), v.data(), b.data.size());
    out->push_back(std::move(b));
}

std::string fixture_json(const MgConfig& c) {
    uint64_t mask = 0;
    for (uint32_t l = 0; l < c.num_layers; ++l) {
        if (!c.is_full(l)) mask |= 1ull << l;
    }
    char b[2048];
    std::snprintf(b, sizeof(b),
                  R"({"schema":"stator.bundle/v2","family":"muse_glimmer","family_config_version":1,)"
                  R"("tokenizer":{"kind":"muse_glimmer_hf_json"},"local_layer_mask_u64":%llu,)"
                  R"("text_config":{"vocab_size":%u,"hidden_size":%u,"num_hidden_layers":%u,"num_attention_heads":%u,)"
                  R"("num_key_value_heads":%u,"head_dim":%u,"sliding_window":%u,"intermediate_size":%u,)"
                  R"("max_position_embeddings":4096,"bos_token_id":%d,"eos_token_id":[%d,%d],"eom_token_id":%d,)"
                  R"("eot_token_id":%d,"pad_token_id":%d,"start_token_id":%d,"message_token_id":%d,)"
                  R"("dflash_mask_token_id":%d,"tie_word_embeddings":false}})",
                  static_cast<unsigned long long>(mask), c.vocab_size, c.hidden_size, c.num_layers, c.num_q_heads,
                  c.num_kv_heads, c.head_dim, c.sliding_window, c.intermediate_size, c.bos_token_id, c.eos_token_id,
                  c.eot_token_id, c.eom_token_id, c.eot_token_id, c.pad_token_id, c.start_token_id, c.message_token_id,
                  c.dflash_mask_token_id);
    return b;
}

bool write_fixture(const std::string& path, const MgConfig& c, const MgHostWeights& w) {
    std::vector<BT> ts;
    add_nvfp4("embed_tokens.weight", w.embed, &ts);
    add_nvfp4("lm_head.weight", w.lm_head, &ts);
    add_bf16("norm.weight", w.final_norm, &ts);
    for (uint32_t l = 0; l < c.num_layers; ++l) {
        const MgHostLayer& L = w.layers[l];
        const std::string p = mg_layer_name(l, "");
        add_bf16(p + "input_layernorm.weight", L.input_norm, &ts);
        add_bf16(p + "post_attention_layernorm.weight", L.post_attn_norm, &ts);
        add_bf16(p + "pre_feedforward_layernorm.weight", L.pre_ff_norm, &ts);
        add_bf16(p + "post_feedforward_layernorm.weight", L.post_ff_norm, &ts);
        add_nvfp4(p + "self_attn.q_proj.weight", L.q, &ts);
        add_nvfp4(p + "self_attn.k_proj.weight", L.k, &ts);
        add_nvfp4(p + "self_attn.v_proj.weight", L.v, &ts);
        add_nvfp4(p + "self_attn.o_proj.weight", L.o, &ts);
        add_nvfp4(p + "self_attn.gate_proj.weight", L.gate, &ts);
        add_nvfp4(p + "mlp.gate_proj.weight", L.mlp_gate, &ts);
        add_nvfp4(p + "mlp.up_proj.weight", L.mlp_up, &ts);
        add_nvfp4(p + "mlp.down_proj.weight", L.mlp_down, &ts);
    }
    std::vector<StatorTensorDesc> descs(ts.size());
    std::vector<uint8_t> slab;
    auto place = [&](const std::vector<uint8_t>& bytes) {
        const uint64_t off = align_up(slab.size(), kTensorAlign);
        slab.resize(off + bytes.size(), 0u);
        std::memcpy(slab.data() + off, bytes.data(), bytes.size());
        return off;
    };
    for (size_t i = 0; i < ts.size(); ++i) {
        StatorTensorDesc& d = descs[i];
        std::memset(&d, 0, sizeof(d));
        std::memcpy(d.name, ts[i].name.data(), std::min<size_t>(ts[i].name.size(), sizeof(d.name) - 1u));
        d.dtype = static_cast<uint16_t>(ts[i].dtype);
        d.quant_kind = ts[i].quant;
        d.ndim = ts[i].ndim;
        d.group_size = ts[i].quant != 0u ? 16u : 0u;
        for (int j = 0; j < 4; ++j) d.shape[j] = ts[i].shape[j];
        d.data_offset = place(ts[i].data);
        d.byte_length = ts[i].data.size();
        if (!ts[i].aux.empty()) {
            d.aux_offset = place(ts[i].aux);
            d.aux_bytes = ts[i].aux.size();
        }
        d.scalar_scale = ts[i].scalar;
    }
    const std::string json = fixture_json(c);
    StatorHeader h;
    std::memset(&h, 0, sizeof(h));
    std::memcpy(h.magic, kStatorMagic, sizeof(h.magic));
    h.format_version = kFormatVersionV2;
    h.header_size = static_cast<uint32_t>(kHeaderBytes);
    h.model_family = static_cast<uint16_t>(ModelFamily::MuseGlimmer);
    h.num_tensors = static_cast<uint32_t>(ts.size());
    h.tensor_desc_size = static_cast<uint32_t>(kTensorDescBytes);
    h.table_offset = kHeaderBytes;
    h.table_bytes = descs.size() * kTensorDescBytes;
    h.json_meta_offset = h.table_offset + h.table_bytes;
    h.json_meta_bytes = json.size();
    h.data_offset = align_up(h.json_meta_offset + h.json_meta_bytes, kPageAlign);
    h.data_bytes = align_up(std::max<uint64_t>(slab.size(), 1u), kPageAlign);
    h.total_file_bytes = h.data_offset + h.data_bytes;
    h.tokenizer_kind = static_cast<uint8_t>(TokenizerKind::MuseGlimmerHfJson);
    h.model_fp_blake3[0] = 0x4D;  // non-zero fingerprint
    slab.resize(h.data_bytes, 0u);
    std::vector<uint8_t> file(h.total_file_bytes, 0u);
    std::memcpy(file.data(), &h, sizeof(h));
    std::memcpy(file.data() + h.table_offset, descs.data(), h.table_bytes);
    std::memcpy(file.data() + h.json_meta_offset, json.data(), json.size());
    std::memcpy(file.data() + h.data_offset, slab.data(), slab.size());
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    f.write(reinterpret_cast<const char*>(file.data()), static_cast<std::streamsize>(file.size()));
    return static_cast<bool>(f);
}

std::vector<int32_t> make_prompt(uint32_t n, uint32_t seed, uint32_t vocab) {
    std::vector<int32_t> t(n);
    uint64_t s = 0x9E3779B97F4A7C15ull * (seed + 1u);
    for (uint32_t i = 0; i < n; ++i) {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        t[i] = static_cast<int32_t>((s >> 33) % (vocab - 16u));  // avoid the special ids at the top
    }
    return t;
}

// ---------------------------------------------------------------------------------------------------------------------
// 1. math
// ---------------------------------------------------------------------------------------------------------------------
void test_math(const MgConfig& c) {
    CHECK(c.num_full_layers == 2u && c.is_full(3) && c.is_full(7) && !c.is_full(0) && !c.is_full(6));
    CHECK(!c.uses_rope(3) && !c.uses_rope(7) && c.uses_rope(0) && c.uses_rope(6));
    CHECK(c.ring_cap() == c.sliding_window && c.post_norm_eps == 1e-8f && c.rms_norm_eps == 1e-5f);
    CHECK(c.qk_scale_factor == 3.87f && c.output_multiplier == 0.19611613513818404f && c.final_logit_softcap == 20.0f);

    // Centered (1 + w) vs standard (w): w = 0 => centered == weightless, standard == 0.
    std::vector<float> x(64);
    for (uint32_t i = 0; i < 64; ++i) x[i] = bf(std::sin(float(i) * 0.37f) * 3.0f);
    const std::vector<uint16_t> w0(64, f32_to_bf16(0.0f));
    std::vector<uint16_t> w1(64);
    for (uint32_t i = 0; i < 64; ++i) w1[i] = f32_to_bf16(0.05f * float(int(i % 7) - 3));
    const std::vector<float> c0 = rmsnorm(x, w0, 1e-5f, true), s0 = rmsnorm(x, w0, 1e-5f, false);
    const float r = inv_rms(x.data(), 64, 1e-5f);
    bool ok_c = true, ok_s = true, differ = false;
    for (uint32_t i = 0; i < 64; ++i) {
        ok_c = ok_c && c0[i] == bf(x[i] * r);
        ok_s = ok_s && s0[i] == 0.0f;
    }
    const std::vector<float> c1 = rmsnorm(x, w1, 1e-5f, true), s1 = rmsnorm(x, w1, 1e-5f, false);
    for (uint32_t i = 0; i < 64; ++i) differ = differ || c1[i] != s1[i];
    CHECK(ok_c && ok_s && differ);
    {
        // post norms use eps 1e-8: a tiny-magnitude input is normalised (eps 1e-5 would visibly shrink it).
        // x = 1e-3: mean(x^2) = 1e-6 => eps 1e-8 gives ~0.995, eps 1e-5 gives ~0.30.
        std::vector<float> t(64, bf(1e-3f));
        const float a = rmsnorm(t, w0, 1e-8f, true)[0], b = rmsnorm(t, w0, 1e-5f, true)[0];
        CHECK(std::fabs(a - 1.0f) < 1e-2f && b < 0.5f);
    }

    // NoPE vs RoPE (positions only matter with RoPE).
    float inv[64];
    kn::mg_rope_inv_freq_host(c.rope_theta, 128, inv);
    std::vector<float> h0(128), a0, a1, b0, b1;
    for (uint32_t i = 0; i < 128; ++i) h0[i] = bf(std::cos(float(i) * 0.11f));
    a0 = h0;
    a1 = h0;
    b0 = h0;
    b1 = h0;
    qk_head(a0.data(), 128, 3.87f, 1e-5f, false, 0, inv);
    qk_head(a1.data(), 128, 3.87f, 1e-5f, false, 37, inv);
    qk_head(b0.data(), 128, 3.87f, 1e-5f, true, 0, inv);
    qk_head(b1.data(), 128, 3.87f, 1e-5f, true, 37, inv);
    CHECK(a0 == a1 && a0 == b0 && b0 != b1);  // RoPE at pos 0 is the identity
    // mg_sincosf_bits_exact vs libm.
    double worst = 0.0;
    for (int i = 0; i < 2000; ++i) {
        const float ang = float(i) * 37.123f + 0.5f;
        float s = 0.0f, co = 0.0f;
        kn::mg_sincosf_bits_exact(ang, fbits(ang), &s, &co);
        worst = std::max({worst, std::fabs(double(s) - std::sin(double(ang))), std::fabs(double(co) - std::cos(double(ang)))});
    }
    CHECK(worst < 2e-7);

    // Softcap: bounded, odd, monotone, ~x * mult near 0.
    const float m = c.output_multiplier, cap = c.final_logit_softcap;
    CHECK(softcap(1e6f, m, cap) <= 20.0f && softcap(-1e6f, m, cap) >= -20.0f);
    CHECK(softcap(-3.0f, m, cap) == -softcap(3.0f, m, cap));
    CHECK(std::fabs(softcap(0.01f, m, cap) - 0.01f * m) < 1e-7f);
    bool mono = true;
    for (int i = -400; i < 400; ++i) mono = mono && softcap(float(i) * 0.5f, m, cap) <= softcap(float(i + 1) * 0.5f, m, cap);
    CHECK(mono);
}

// ---------------------------------------------------------------------------------------------------------------------
// 2. reference invariants
// ---------------------------------------------------------------------------------------------------------------------
void test_reference(const RefModel& ref, const MgConfig& c) {
    const std::vector<int32_t> a = make_prompt(20, 1, c.vocab_size);
    std::vector<int32_t> b = a;
    b[15] = (b[15] + 1) % int32_t(c.vocab_size - 16u);
    const std::vector<float> la = ref.logits(a), lb = ref.logits(b);
    const size_t V = c.vocab_size;
    CHECK(std::equal(la.begin(), la.begin() + 15 * V, lb.begin()));          // causality
    CHECK(!std::equal(la.begin() + 15 * V, la.end(), lb.begin() + 15 * V));  // the change is visible from row 15 on
    float mx = 0.0f;
    for (float v : la) mx = std::max(mx, std::fabs(v));
    CHECK(mx <= 20.0f && mx > 0.0f);
}

// ---------------------------------------------------------------------------------------------------------------------
// 3. bundle
// ---------------------------------------------------------------------------------------------------------------------
void test_bundle(const std::string& path, const MgConfig& c, const MgHostWeights& w) {
    std::unique_ptr<MgBundleReader> r;
    CHECK_OK(MgBundleReader::open(path, true, &r));
    if (!r) return;
    CHECK(r->info().family == ModelFamily::MuseGlimmer && r->info().format_version == kFormatVersionV2);
    const std::pair<const char*, const MgHostNvfp4*> ts[] = {
        {"embed_tokens", &w.embed}, {"lm_head", &w.lm_head}, {"layers.3.self_attn.o_proj", &w.layers[3].o},
        {"layers.6.mlp.down_proj", &w.layers[6].mlp_down}, {"layers.7.self_attn.gate_proj", &w.layers[7].gate}};
    for (const auto& [stem, t] : ts) {
        MgNvfp4Source src;
        CHECK_OK(mg_resolve_nvfp4(*r, stem, &src));
        CHECK(src.n == t->n && src.k == t->k && src.scale2 == t->scale2 && !src.swizzled);
        MgHostNvfp4 got;
        CHECK_OK(mg_read_nvfp4_local(*r, src, mg_shard_range(MgShard::Replicated, t->n, t->k, 1, 0), &got));
        CHECK(got.data == t->data && got.scales == t->scales);
    }
    std::vector<uint16_t> n;
    CHECK_OK(mg_read_norm(*r, "layers.5.post_feedforward_layernorm", c.hidden_size, &n));
    CHECK(n == w.layers[5].post_ff_norm);
    CHECK(mg_weights_device_bytes(c) > 0u);
}

// ---------------------------------------------------------------------------------------------------------------------
// 3b. Wave 12 host unit & deterministic randomized property tests (timing, batch tree planner, prefill last-row)
// ---------------------------------------------------------------------------------------------------------------------
struct W12ScopedEnv {
    const char* name;
    bool        had;
    std::string prev;
    W12ScopedEnv(const char* n, const char* value) : name(n), had(std::getenv(n) != nullptr) {
        if (had) prev = std::getenv(n);
        if (value != nullptr) setenv(n, value, 1);
        else unsetenv(n);
    }
    ~W12ScopedEnv() {
        if (had) setenv(name, prev.c_str(), 1);
        else unsetenv(name);
    }
    W12ScopedEnv(const W12ScopedEnv&)            = delete;
    W12ScopedEnv& operator=(const W12ScopedEnv&) = delete;
};

void test_w12_timing_property() {
    // Regression 1: single-chunk async enqueue (~2 ms) must NOT stamp prompt_ms; real first token at +1500 ms does.
    {
        MgReqTiming t;
        const int64_t t0 = 1'000'000'000LL;
        t.on_admit(t0);
        t.on_prefill_enqueue_done();
        CHECK(t.prompt_ms == 0.0 && !t.has_first);
        const int64_t t_tok0 = t0 + 1'500'000'000LL;
        t.on_emit(0u, t_tok0);
        CHECK(std::fabs(t.prompt_ms - 1500.0) < 1e-6 && t.has_first);
        t.on_finish(1u, t_tok0 + 1'000'000LL);
        CHECK(t.decode_ms == 0.0);
    }
    // Regression 2: cancelled before first token -> prompt_ms == 0, decode_ms == 0.
    {
        MgReqTiming t;
        t.on_admit(500'000'000LL);
        t.on_prefill_enqueue_done();
        t.on_finish(0u, 900'000'000LL);
        CHECK(t.prompt_ms == 0.0 && t.decode_ms == 0.0);
    }
    // Property test: 1,000 randomized single-chunk & multi-chunk schedules.
    uint64_t rng = 0x517CC1B727220A95ull;
    auto next_u64 = [&]() {
        rng = rng * 6364136223846793005ull + 1442695040888963407ull;
        return rng;
    };
    bool prop_ok = true;
    for (uint32_t trial = 0; trial < 1000u; ++trial) {
        MgReqTiming t;
        const int64_t t0 = static_cast<int64_t>(1'000'000'000ull + (next_u64() % 1'000'000'000ull));
        t.on_admit(t0);
        int64_t now = t0;
        const uint32_t chunks = 1u + static_cast<uint32_t>(next_u64() % 12u);
        for (uint32_t c = 0; c < chunks; ++c) {
            now += static_cast<int64_t>(100'000ull + (next_u64() % 4'000'000ull));  // async enqueue 0.1..4.1 ms
            t.on_prefill_enqueue_done();
        }
        // GPU prefill + first-token completion latency: 5..5000 ms
        now += static_cast<int64_t>(5'000'000ull + (next_u64() % 4'995'000'000ull));
        const uint32_t n_tok = static_cast<uint32_t>(next_u64() % 40u);
        int64_t        t_first = 0;
        for (uint32_t g = 0; g < n_tok; ++g) {
            if (g == 0u) t_first = now;
            t.on_emit(g, now);
            if (g + 1u < n_tok) now += static_cast<int64_t>(500'000ull + (next_u64() % 150'000'000ull));
        }
        const int64_t t_fin = now + static_cast<int64_t>(next_u64() % 500'000ull);
        t.on_finish(n_tok, t_fin);
        const double total_wall_ms = double(t_fin - t0) * 1e-6;
        if (n_tok == 0u) {
            prop_ok = prop_ok && t.prompt_ms == 0.0 && t.decode_ms == 0.0;
        } else if (n_tok == 1u) {
            const double exp_p = double(t_first - t0) * 1e-6;
            prop_ok = prop_ok && std::fabs(t.prompt_ms - exp_p) < 1e-9 && t.decode_ms == 0.0;
        } else {
            const double exp_p = double(t_first - t0) * 1e-6;
            const double exp_d = double(t_fin - t_first) * 1e-6;
            prop_ok = prop_ok && std::fabs(t.prompt_ms - exp_p) < 1e-9 && std::fabs(t.decode_ms - exp_d) < 1e-9;
        }
        prop_ok = prop_ok && t.prompt_ms >= 0.0 && t.decode_ms >= 0.0 &&
                  (t.prompt_ms + t.decode_ms <= total_wall_ms + 1e-9);
    }
    CHECK(prop_ok);
}

void test_w12_batch_tree_planner_property() {
    // Boundary checks: c == 1 untouched, base_tree_nodes < 2 rejected.
    {
        std::vector<MgBatchTreeGroup> gs;
        mg_plan_batch_tree_groups(0u, 32u, &gs);
        CHECK(gs.empty());
        mg_plan_batch_tree_groups(1u, 32u, &gs);
        CHECK(gs.empty());
        mg_plan_batch_tree_groups(4u, 1u, &gs);
        CHECK(gs.empty());
        CHECK(mg_batch_tree_slot_budget(2u, 32u) == 32u);
        CHECK(mg_batch_tree_slot_budget(3u, 32u) == 20u);
        CHECK(mg_batch_tree_slot_budget(4u, 32u) == 16u);
    }
    // Duplicate slot rejection (zero cross-slot aliasing).
    {
        const uint32_t dup_slots[2] = {3u, 3u};
        const uint32_t aidx[2]      = {0u, 1u};
        const uint32_t nodes[2]     = {16u, 16u};
        MgBatchTreeLayout lay{};
        CHECK(!mg_pack_batch_tree_layout(dup_slots, aidx, nodes, 2u, 32u, &lay));
    }
    // Property test: 1,000 randomized trials of partitioning, packing, disjointness, R_total <= 64, no aliasing.
    uint64_t rng = 0xD1B54A32D192ED03ull;
    auto next_u64 = [&]() {
        rng = rng * 6364136223846793005ull + 1442695040888963407ull;
        return rng;
    };
    bool prop_ok = true;
    for (uint32_t trial = 0; trial < 1000u; ++trial) {
        const uint32_t n_elig = static_cast<uint32_t>(next_u64() % 17u);      // 0..16
        const uint32_t base_n = 1u + static_cast<uint32_t>(next_u64() % 64u); // 1..64
        std::vector<MgBatchTreeGroup> groups;
        mg_plan_batch_tree_groups(n_elig, base_n, &groups);
        if (n_elig < 2u || base_n < 2u) {
            prop_ok = prop_ok && groups.empty();
            continue;
        }
        std::vector<uint8_t> seen(n_elig, 0u);
        // Generate distinct slot IDs in [0, 24) to test both graph_eligible (<16) and eager (>=16) paths.
        std::vector<uint32_t> pool(24u);
        for (uint32_t i = 0; i < 24u; ++i) pool[i] = i;
        for (uint32_t i = 23u; i > 0u; --i) std::swap(pool[i], pool[next_u64() % (i + 1u)]);

        for (const MgBatchTreeGroup& g : groups) {
            prop_ok = prop_ok && g.count >= 2u && g.count <= kMgBatchTreeMaxSlots && g.slot_budget >= 2u &&
                      g.count * g.slot_budget <= kMgBatchTreeMaxRows;
            uint32_t sl[kMgBatchTreeMaxSlots] = {};
            uint32_t ai[kMgBatchTreeMaxSlots] = {};
            uint32_t nn[kMgBatchTreeMaxSlots] = {};
            bool     all_lt16                 = true;
            for (uint32_t i = 0; i < g.count; ++i) {
                const uint32_t idx = g.indices[i];
                if (idx >= n_elig || seen[idx] != 0u) {
                    prop_ok = false;
                    break;
                }
                seen[idx] = 1u;
                sl[i]     = pool[idx];
                ai[i]     = idx;
                nn[i]     = 1u + static_cast<uint32_t>(next_u64() % g.slot_budget);
                if (sl[i] >= 16u) all_lt16 = false;
            }
            MgBatchTreeLayout lay{};
            if (!mg_pack_batch_tree_layout(sl, ai, nn, g.count, g.slot_budget, &lay)) {
                prop_ok = false;
                continue;
            }
            prop_ok = prop_ok && lay.n_slots == g.count && lay.total_rows <= kMgBatchTreeMaxRows &&
                      lay.total_rows == g.count * g.slot_budget && lay.graph_eligible == all_lt16;
            uint8_t row_used[kMgBatchTreeMaxRows] = {};
            uint16_t exp_mask = 0u;
            for (uint32_t i = 0; i < lay.n_slots; ++i) {
                const MgBatchTreeSlice& s = lay.slices[i];
                if (i > 0u && !(lay.slices[i - 1u].slot < s.slot)) prop_ok = false;  // strictly sorted
                if (s.n_nodes == 0u || s.n_nodes > s.row_stride || s.row_off + s.row_stride > lay.total_rows) {
                    prop_ok = false;
                }
                for (uint32_t r = s.row_off; r < s.row_off + s.row_stride && r < kMgBatchTreeMaxRows; ++r) {
                    if (row_used[r] != 0u) prop_ok = false;  // disjointness violation
                    row_used[r] = 1u;
                }
                if (s.slot < 16u) exp_mask = static_cast<uint16_t>(exp_mask | (uint16_t{1u} << s.slot));
            }
            prop_ok = prop_ok && lay.slot_mask == (all_lt16 ? exp_mask : uint16_t{0u});
        }
        for (uint32_t i = 0; i < n_elig; ++i) prop_ok = prop_ok && (seen[i] == 1u);
    }
    CHECK(prop_ok);

    // Prefill last-row index helper across exact/chunked boundaries + batch-tree capture cap check.
    bool row_ok = true;
    for (uint32_t n = 1u; n <= 512u; ++n) {
        row_ok = row_ok && (mg_prefill_last_x_row(n, true, 16u) == (n - 1u) % 16u);
        row_ok = row_ok && (mg_prefill_last_x_row(n, false, 16u) == (n <= 16u ? (n - 1u) % 16u : n - 1u));
    }
    CHECK(row_ok);
    CHECK(mg_batch_tree_may_capture(true, true, 0u) &&
          mg_batch_tree_may_capture(true, true, kMgBatchTreeMaxGraphCaptures - 1u) &&
          !mg_batch_tree_may_capture(true, true, kMgBatchTreeMaxGraphCaptures) &&
          !mg_batch_tree_may_capture(false, true, 0u) && !mg_batch_tree_may_capture(true, false, 0u));
}

// Writes a tiny synthetic DFlash-2 safetensors directory matching `tiny_spec()` for GPU batch-tree / prefill-first-tok tests.
bool write_tiny_dflash_fixture(const std::string& dir, const MgConfig& mc) {
    namespace dd = stator::muse_glimmer::mg_df_detail;
    std::error_code ec;
    fs::create_directories(dir, ec);
    for (const auto& e : fs::directory_iterator(dir, ec)) fs::remove(e.path(), ec);
    MgDFlashConfig dc{};
    dc.hidden_size       = mc.hidden_size;
    dc.num_layers        = 2;
    dc.num_q_heads       = mc.num_q_heads;
    dc.num_kv_heads      = mc.num_kv_heads;
    dc.head_dim          = mc.head_dim;
    dc.intermediate_size = mc.intermediate_size;
    dc.vocab_size        = mc.vocab_size;
    dc.sliding_window    = mc.sliding_window;
    dc.block_size        = 16;
    dc.mask_token_id     = mc.dflash_mask_token_id;
    dc.selector_rank     = 16;
    dc.selector_top_k    = 16;
    dc.target_layer_ids  = {1u, 4u, 7u};
    {
        std::ofstream cf(dir + "/config.json");
        cf << "{\"architectures\":[\"DFlash2DraftModel\"],\"model_type\":\"qwen3\",\"hidden_size\":" << dc.hidden_size
           << ",\"num_hidden_layers\":" << dc.num_layers << ",\"num_attention_heads\":" << dc.num_q_heads
           << ",\"num_key_value_heads\":" << dc.num_kv_heads << ",\"head_dim\":128,\"intermediate_size\":"
           << dc.intermediate_size << ",\"rms_norm_eps\":1e-05,\"rope_theta\":500000.0,\"sliding_window\":"
           << dc.sliding_window << ",\"is_causal\":false,\"vocab_size\":" << dc.vocab_size
           << ",\"dflash_config\":{\"block_size\":16,\"mask_token_id\":" << dc.mask_token_id
           << ",\"target_layer_ids\":[1,4,7],\"conv_kernel_size\":2,\"conv_group_size\":16,\"selector_rank\":"
           << dc.selector_rank << ",\"selector_top_k\":16}}";
        if (!cf) return false;
    }
    const std::vector<dd::StSpec> specs = dd::expected_tensors(dc, dc.vocab_size);
    uint64_t rng = 0x123456789ABCDEF0ull;
    auto next_u64 = [&]() {
        rng = rng * 6364136223846793005ull + 1442695040888963407ull;
        return rng;
    };
    std::string          hdr = "{\"__metadata__\":{\"format\":\"pt\"}";
    std::vector<uint8_t> data;
    for (const dd::StSpec& s : specs) {
        uint64_t numel = 1;
        for (uint32_t d = 0; d < s.rank; ++d) numel *= s.dims[d];
        const uint64_t b = data.size();
        data.resize(b + numel * dd::st_dtype_bytes(s.dtype));
        uint8_t* p = data.data() + b;
        for (uint64_t e = 0; e < numel; ++e) {
            switch (s.dtype) {
                case dd::StDtype::U8: p[e] = static_cast<uint8_t>(next_u64() & 0xFFu); break;
                case dd::StDtype::F8E4M3: p[e] = static_cast<uint8_t>(0x30u + (next_u64() % 9u)); break;
                case dd::StDtype::F32: {
                    const float v = 0.02f;
                    std::memcpy(p + 4u * e, &v, 4u);
                    break;
                }
                case dd::StDtype::BF16: {
                    const bool     norm = s.name.find("norm") != std::string::npos;
                    const float    u    = float(int64_t(next_u64() % 2001u) - 1000) / 1000.0f;
                    const uint16_t h    = f32_to_bf16(norm ? 1.0f + 0.1f * u : 0.2f * u);
                    std::memcpy(p + 2u * e, &h, 2u);
                    break;
                }
            }
        }
        std::string sh = "[";
        for (uint32_t d = 0; d < s.rank; ++d) sh += (d ? "," : "") + std::to_string(s.dims[d]);
        sh += "]";
        hdr += ",\"" + s.name + "\":{\"dtype\":\"" + dd::st_dtype_name(s.dtype) + "\",\"shape\":" + sh +
               ",\"data_offsets\":[" + std::to_string(b) + "," + std::to_string(data.size()) + "]}";
    }
    hdr += "}";
    while (hdr.size() % 8u != 0u) hdr += ' ';
    std::ofstream of(dir + "/model.safetensors", std::ios::binary);
    uint8_t       len8[8];
    const uint64_t len = hdr.size();
    for (int i = 0; i < 8; ++i) len8[i] = static_cast<uint8_t>(len >> (8 * i));
    of.write(reinterpret_cast<const char*>(len8), 8);
    of.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    of.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
    return static_cast<bool>(of);
}

// ---------------------------------------------------------------------------------------------------------------------
// GPU sections
// ---------------------------------------------------------------------------------------------------------------------
EngineConfig engine_cfg(const std::string& path, bool strict, bool graphs) {
    EngineConfig e;
    e.model_path = path;
    e.family = ModelFamily::MuseGlimmer;
    e.max_model_len = 128;
    e.max_num_seqs = 2;
    e.prefill_chunk = 32;
    e.kv_page_tokens = 16;
    e.kv_budget_bytes = 1ull << 30;
    e.kv_dtype = KVDtype::BF16;
    e.strict_rows_exact = strict;
    e.enable_cuda_graphs = graphs;
    return e;
}

Status open_engine(const EngineConfig& c, std::unique_ptr<MuseGlimmerEngine>* e) {
    BundleInfo info;
    const Status s = peek_bundle_info(c.model_path, &info);
    if (!s.ok()) return s;
    return MuseGlimmerEngine::create(c, info, e);
}

bool bitwise_eq(const float* a, const float* b, size_t n) { return std::memcmp(a, b, n * sizeof(float)) == 0; }

struct Diff {
    double max_abs = 0.0, mean_abs = 0.0;
};
Diff diff(const float* a, const float* b, size_t n) {
    Diff d;
    for (size_t i = 0; i < n; ++i) {
        const double e = std::fabs(double(a[i]) - double(b[i]));
        d.max_abs = std::max(d.max_abs, e);
        d.mean_abs += e;
    }
    d.mean_abs /= double(std::max<size_t>(n, 1u));
    return d;
}

void test_gpu(const std::string& path, const MgConfig& c, const RefModel& ref) {
    const uint32_t V = c.vocab_size;
    const uint32_t P = 40;  // > 4 windows of 8: SWA eviction + 3 pages of 16
    const std::vector<int32_t> prompt = make_prompt(P, 7, V);

    std::unique_ptr<MuseGlimmerEngine> e;
    CHECK_OK(open_engine(engine_cfg(path, true, true), &e));
    if (!e) return;
    CHECK(e->config().num_full_layers == 2u && e->report().slots >= 1u);

    // ---- 4. G0: verify of R rows == R token-by-token passes (bitwise) ----------------------------------------------
    MgDebugOptions tbt{};
    tbt.token_by_token = 1;
    tbt.record_prompt_logits = 1;
    MgDebugResult base;
    CHECK_OK(e->debug_generate(prompt, tbt, &base));
    CHECK(base.prompt_logits.size() == size_t(P) * V);
    if (base.prompt_logits.size() != size_t(P) * V) return;
    for (uint32_t R = 1; R <= kMaxVerifyRows; ++R) {
        MgDebugOptions vo{};
        vo.verify_rows = R;
        MgDebugResult vr;
        CHECK_OK(e->debug_generate(prompt, vo, &vr));
        const bool same = vr.verify_logits.size() == size_t(R) * V &&
                          bitwise_eq(vr.verify_logits.data(), base.prompt_logits.data() + size_t(P - R) * V, size_t(R) * V);
        if (!same) std::fprintf(stderr, "G0 mismatch at R = %u\n", R);
        CHECK(same);
    }

    // ---- 5. GPU vs CPU reference ------------------------------------------------------------------------------------
    const std::vector<float> rl = ref.logits(prompt);
    const Diff d = diff(base.prompt_logits.data(), rl.data(), rl.size());
    std::printf("gpu vs ref: max |d| = %.5f, mean |d| = %.6f\n", d.max_abs, d.mean_abs);
    CHECK(d.max_abs < 0.25 && d.mean_abs < 0.02);
    uint32_t top_ok = 0, top_n = 0;
    for (uint32_t p = 0; p < P; ++p) {
        const float* g = base.prompt_logits.data() + size_t(p) * V;
        const float* r = rl.data() + size_t(p) * V;
        uint32_t gi = 0, ri = 0, r2 = 1;
        for (uint32_t i = 1; i < V; ++i) {
            if (g[i] > g[gi]) gi = i;
            if (r[i] > r[ri]) ri = i;
        }
        for (uint32_t i = 0; i < V; ++i) {
            if (i != ri && (r2 == ri || r[i] > r[r2])) r2 = i;
        }
        if (r[ri] - r[r2] > 0.1f) {
            ++top_n;
            top_ok += gi == ri ? 1u : 0u;
        }
    }
    CHECK(top_ok == top_n);
    float mx = 0.0f;
    for (float v : base.prompt_logits) mx = std::max(mx, std::fabs(v));
    CHECK(mx <= 20.0f);

    // ---- 6. graphs off == on; prompt_logprobs ------------------------------------------------------------------------
    {
        std::unique_ptr<MuseGlimmerEngine> e2;
        CHECK_OK(open_engine(engine_cfg(path, true, false), &e2));
        if (e2) {
            MgDebugResult b2;
            CHECK_OK(e2->debug_generate(prompt, tbt, &b2));
            CHECK(b2.prompt_logits.size() == base.prompt_logits.size() &&
                  bitwise_eq(b2.prompt_logits.data(), base.prompt_logits.data(), base.prompt_logits.size()));
        }
        CHECK(e->report().graph_captures > 0u && e->report().graph_launches > 0u);
    }
    {
        PromptLogprobsResult lp;
        CHECK_OK(e->eval_prompt_logprobs(prompt, 5, &lp));
        CHECK(lp.rows.size() == P && lp.rows[0].empty());
        double worst = 0.0;
        for (uint32_t j = 1; j < P && lp.rows.size() == P; ++j) {
            const float* l = base.prompt_logits.data() + size_t(j - 1u) * V;
            double mxl = -1e30, se = 0.0;
            for (uint32_t i = 0; i < V; ++i) mxl = std::max(mxl, double(l[i]));
            for (uint32_t i = 0; i < V; ++i) se += std::exp(double(l[i]) - mxl);
            const double lse = mxl + std::log(se);
            for (const LogprobEntry& en : lp.rows[j]) {
                CHECK(en.logprob <= 0.0f);
                worst = std::max(worst, std::fabs(double(en.logprob) - (double(l[en.token_id]) - lse)));
            }
        }
        CHECK(worst < 1e-4);
    }

    // ---- 7. chunked prefill + serving smoke --------------------------------------------------------------------------
    {
        std::unique_ptr<MuseGlimmerEngine> e3;
        CHECK_OK(open_engine(engine_cfg(path, false, true), &e3));
        if (!e3) return;
        MgDebugOptions po{};
        po.keep_logits = 1;
        po.new_tokens = 4;
        MgDebugResult pr;
        CHECK_OK(e3->debug_generate(prompt, po, &pr));
        CHECK(pr.first_logits.size() == V);
        if (pr.first_logits.size() == V) {
            const Diff dp = diff(pr.first_logits.data(), rl.data() + size_t(P - 1u) * V, V);
            std::printf("prefill(mma) vs ref: max |d| = %.5f\n", dp.max_abs);
            CHECK(dp.max_abs < 0.5);
        }
        // Serving API on the strict engine: greedy tokens == debug greedy tokens.
        MgDebugOptions go{};
        go.new_tokens = 5;
        MgDebugResult gr;
        CHECK_OK(e->debug_generate(prompt, go, &gr));
        CHECK_OK(e->start());
        std::mutex mu;
        std::condition_variable cv;
        std::vector<int32_t> got;
        FinishReason fin = FinishReason::None;
        bool done = false;
        GenerationRequest req;
        req.request_id = 1;
        req.prompt_tokens = prompt;
        req.sampling.temperature = 0.0f;
        req.sampling.max_tokens = 5;
        req.sampling.ignore_eos = true;
        CHECK_OK(e->submit(req, [&](const TokenStreamEvent& ev) {
            std::lock_guard<std::mutex> lk(mu);
            got.insert(got.end(), ev.token_ids.begin(), ev.token_ids.end());
            if (ev.finish_reason != FinishReason::None) {
                fin = ev.finish_reason;
                done = true;
                cv.notify_all();
            }
        }));
        {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait_for(lk, std::chrono::seconds(120), [&] { return done; });
        }
        CHECK(done && fin == FinishReason::Length);
        CHECK(got == gr.tokens);
        e->stop();
    }

    // ---- 8. Wave 12 GPU tests: timing fix, prefill first-token parity, cross-slot batched tree verify (B=2..4) ------
    {
        auto run_serve_batch = [](MuseGlimmerEngine& eng, const std::vector<std::vector<int32_t>>& prompts,
                                  uint32_t max_toks, std::vector<std::vector<int32_t>>* outs,
                                  std::vector<RequestMetrics>* mets, std::vector<double>* first_ms,
                                  std::vector<double>* walls) {
            const size_t B = prompts.size();
            outs->assign(B, {});
            mets->assign(B, {});
            first_ms->assign(B, -1.0);
            walls->assign(B, 0.0);
            std::vector<bool>       got_first(B, false);
            std::mutex              mu;
            std::condition_variable cv;
            size_t                  finished = 0;
            bool                    all_ok   = true;
            std::vector<std::chrono::steady_clock::time_point> t_sub(B);
            for (size_t i = 0; i < B; ++i) {
                GenerationRequest req;
                req.request_id           = static_cast<uint64_t>(100 + i);
                req.prompt_tokens        = prompts[i];
                req.sampling.temperature = 0.0f;
                req.sampling.max_tokens  = max_toks;
                req.sampling.ignore_eos  = true;
                t_sub[i]                 = std::chrono::steady_clock::now();
                const Status st          = eng.submit(req, [&, i](const TokenStreamEvent& ev) {
                    const auto now = std::chrono::steady_clock::now();
                    std::lock_guard<std::mutex> lk(mu);
                    if (!got_first[i] && !ev.token_ids.empty()) {
                        got_first[i]   = true;
                        (*first_ms)[i] = std::chrono::duration<double, std::milli>(now - t_sub[i]).count();
                    }
                    (*outs)[i].insert((*outs)[i].end(), ev.token_ids.begin(), ev.token_ids.end());
                    if (ev.finish_reason != FinishReason::None) {
                        (*mets)[i]  = ev.metrics;
                        (*walls)[i] = std::chrono::duration<double, std::milli>(now - t_sub[i]).count();
                        if (ev.finish_reason != FinishReason::Length) all_ok = false;
                        ++finished;
                        cv.notify_all();
                    }
                });
                if (!st.ok()) all_ok = false;
            }
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait_for(lk, std::chrono::seconds(180), [&] { return finished == B; });
            }
            return all_ok && finished == B;
        };

        // 8a. Timing fix: NON-STRICT engine with chunk > 16 rows (exercises the async run_prefill path where the old
        //     enqueue-stamp bug lived). Verifies single-chunk & multi-chunk prompt_ms closely tracks real client
        //     submit-to-first-token time, decode_ms == 0 for max_tokens == 1, and prompt_ms + decode_ms <= wall.
        {
            EngineConfig tc = engine_cfg(path, /*strict=*/false, /*graphs=*/true);
            tc.max_model_len = 256;
            tc.prefill_chunk = 32;  // > 16 => real async run_prefill path
            std::unique_ptr<MuseGlimmerEngine> te;
            CHECK_OK(open_engine(tc, &te));
            if (te) {
                CHECK_OK(te->start());
                const std::vector<int32_t> p_single = make_prompt(28u, 31u, V);  // 1 chunk of 27 > 16 rows
                const std::vector<int32_t> p_multi  = make_prompt(76u, 32u, V);  // 3 chunks: 32 + 32 + 11 rows
                std::vector<std::vector<int32_t>> outs;
                std::vector<RequestMetrics>       mets;
                std::vector<double>               first_ms, walls;
                auto check_timing = [&](const std::vector<int32_t>& pr, uint32_t mt) {
                    CHECK(run_serve_batch(*te, {pr}, mt, &outs, &mets, &first_ms, &walls));
                    const double pm = mets[0].prompt_ms;
                    const double dm = mets[0].decode_ms;
                    const double fm = first_ms[0];
                    const double wm = walls[0];
                    // prompt_ms is stamped inside emit() right before the callback records first_ms, so it must track
                    // real submit-to-first-token time (not ~2 ms async enqueue!).
                    CHECK(pm > 0.0 && fm > 0.0 && pm <= fm + 1.0);
                    CHECK(std::fabs(fm - pm) <= std::max(5.0, 0.35 * fm));
                    if (mt == 1u) {
                        CHECK(dm == 0.0);
                    } else {
                        const double exp_dm = std::max(0.0, wm - fm);
                        CHECK(dm > 0.0 && std::fabs(dm - exp_dm) <= std::max(5.0, 0.35 * std::max(exp_dm, 1.0)));
                    }
                    CHECK(pm + dm <= wm + 1.0);
                };
                check_timing(p_single, 1u);
                check_timing(p_single, 6u);
                check_timing(p_multi, 1u);
                check_timing(p_multi, 6u);
                te->stop();
            }
        }

        // Write synthetic DFlash-2 fixture next to tiny_mg.stator for 8b (prefill first-tok) and 8c (batch tree B=2..4).
        const fs::path df_dir = fs::path(path).parent_path() / "tiny_dflash";
        if (write_tiny_dflash_fixture(df_dir.string(), c)) {
            // 8b. Opt-in STATOR_MG_W12_PREFILL_FIRST_TOK=1: spec=off == spec=on bit-identical across P=1, single, multi.
            {
                W12ScopedEnv e_pf("STATOR_MG_W12_PREFILL_FIRST_TOK", "1");
                W12ScopedEnv e_no_mma("STATOR_NO_MG_TREE_ATTN_MMA", "1");
                EngineConfig c_off = engine_cfg(path, false, true);
                c_off.prefill_chunk = 24;  // > 16 => async run_prefill path
                EngineConfig c_on  = c_off;
                c_on.spec.mode              = SpecMode::DFlash;
                c_on.spec.dflash_model_path = df_dir.string();
                c_on.spec.max_draft_k       = 7;
                std::unique_ptr<MuseGlimmerEngine> e_off, e_on;
                CHECK_OK(open_engine(c_off, &e_off));
                CHECK_OK(open_engine(c_on, &e_on));
                if (e_off && e_on) {
                    CHECK_OK(e_off->start());
                    CHECK_OK(e_on->start());
                    for (uint32_t plen : {1u, 20u, 52u}) {
                        const std::vector<int32_t> pr = make_prompt(plen, 50u + plen, V);
                        std::vector<std::vector<int32_t>> o_off, o_on;
                        std::vector<RequestMetrics>       m_off, m_on;
                        std::vector<double>               f_off, f_on, w_off, w_on;
                        CHECK(run_serve_batch(*e_off, {pr}, 8u, &o_off, &m_off, &f_off, &w_off));
                        CHECK(run_serve_batch(*e_on, {pr}, 8u, &o_on, &m_on, &f_on, &w_on));
                        CHECK(o_off[0].size() == 8u && o_off[0] == o_on[0]);
                        CHECK(m_on[0].prompt_ms > 0.0 && m_on[0].prompt_ms + m_on[0].decode_ms <= w_on[0] + 1.0);
                    }
                    // max_tokens == 1 finishes inside prefill with decode_ms == 0.
                    {
                        std::vector<std::vector<int32_t>> o1;
                        std::vector<RequestMetrics>       m1;
                        std::vector<double>               f1, w1;
                        CHECK(run_serve_batch(*e_on, {make_prompt(20u, 99u, V)}, 1u, &o1, &m1, &f1, &w1));
                        CHECK(o1[0].size() == 1u && m1[0].prompt_ms > 0.0 && m1[0].decode_ms == 0.0);
                    }
                    e_off->stop();
                    e_on->stop();
                }
            }

            // 8c. Opt-in STATOR_MG_W12_BATCH_TREE=1: B=2, 3, 4 concurrent streams bit-identical vs solo reference,
            //     and asserts batch_tree_steps strictly increased for each B (proving batched execution actually ran).
            {
                W12ScopedEnv e_bt("STATOR_MG_W12_BATCH_TREE", "1");
                W12ScopedEnv e_no_mma("STATOR_NO_MG_TREE_ATTN_MMA", "1");
                W12ScopedEnv e_no_suf("STATOR_NO_MG_DFLASH_SUFFIX", "1");
                const std::vector<std::vector<int32_t>> prompts4 = {
                    make_prompt(18u, 201u, V), make_prompt(25u, 202u, V),
                    make_prompt(31u, 203u, V), make_prompt(22u, 204u, V)};
                std::vector<std::vector<int32_t>> solo_ref(4);
                {
                    EngineConfig rc = engine_cfg(path, false, true);
                    std::unique_ptr<MuseGlimmerEngine> re;
                    CHECK_OK(open_engine(rc, &re));
                    if (re) {
                        CHECK_OK(re->start());
                        for (size_t i = 0; i < 4; ++i) {
                            std::vector<std::vector<int32_t>> o;
                            std::vector<RequestMetrics>       m;
                            std::vector<double>               f, w;
                            CHECK(run_serve_batch(*re, {prompts4[i]}, 20u, &o, &m, &f, &w));
                            solo_ref[i] = std::move(o[0]);
                        }
                        re->stop();
                    }
                }
                EngineConfig bc = engine_cfg(path, false, true);
                bc.max_num_seqs           = 4;
                bc.spec.mode              = SpecMode::DFlash;
                bc.spec.dflash_model_path = df_dir.string();
                bc.spec.max_draft_k       = 7;
                std::unique_ptr<MuseGlimmerEngine> be;
                CHECK_OK(open_engine(bc, &be));
                if (be) {
                    CHECK_OK(be->start());
                    for (uint32_t B : {2u, 3u, 4u}) {
                        const uint64_t                    steps_before = be->report().batch_tree_steps;
                        std::vector<std::vector<int32_t>> sub(prompts4.begin(), prompts4.begin() + B);
                        std::vector<std::vector<int32_t>> outs;
                        std::vector<RequestMetrics>       mets;
                        std::vector<double>               fms, walls;
                        CHECK(run_serve_batch(*be, sub, 20u, &outs, &mets, &fms, &walls));
                        const uint64_t steps_after = be->report().batch_tree_steps;
                        CHECK(steps_after > steps_before);
                        CHECK(be->report().batch_tree_graph_captures <= kMgBatchTreeMaxGraphCaptures);
                        bool all_exact = true;
                        for (uint32_t i = 0; i < B; ++i) {
                            if (outs[i] != solo_ref[i]) {
                                all_exact = false;
                                std::fprintf(stderr, "W12 batch_tree parity mismatch: B=%u stream=%u\n", B, i);
                            }
                        }
                        CHECK(all_exact);
                    }
                    be->stop();
                }
            }

            // 8c-2. Campaign 2 Round 2: every kill switch (batched tree launches, aux-stream commit, burst drain) yields
            //       the same tokens; the counters prove which path ran. Token equality is asserted on the exact tree
            //       attention only: MMA tiling depends on hist_len, so moving step boundaries (timing, burst drain) is a
            //       few-ulp change there. The MMA pass covers the engine wiring; its batched launches are compared
            //       bitwise with the solo ones in test_mg_tree_attn_mma.cu.
            for (const bool mma : {false, true}) {
                W12ScopedEnv e_mma("STATOR_NO_MG_TREE_ATTN_MMA", mma ? nullptr : "1");
                const std::vector<std::vector<int32_t>> prompts4 = {
                    make_prompt(18u, 301u, V), make_prompt(25u, 302u, V),
                    make_prompt(31u, 303u, V), make_prompt(22u, 304u, V)};
                std::vector<std::vector<int32_t>> ref;
                for (const char* kill : {static_cast<const char*>(nullptr), kMgNoC2R2BatchZEnv, kMgNoC2R2AsyncCommitEnv,
                                         kMgNoC2R2BurstDrainEnv}) {
                    W12ScopedEnv e_kill(kill != nullptr ? kill : "STATOR_MG_TEST_UNUSED", kill != nullptr ? "1" : nullptr);
                    EngineConfig bc           = engine_cfg(path, false, true);
                    bc.max_num_seqs           = 4;
                    bc.spec.mode              = SpecMode::DFlash;
                    bc.spec.dflash_model_path = df_dir.string();
                    bc.spec.max_draft_k       = 15;
                    std::unique_ptr<MuseGlimmerEngine> be;
                    CHECK_OK(open_engine(bc, &be));
                    if (!be) continue;
                    CHECK_OK(be->start());
                    for (uint32_t rep = 0; rep < 4u; ++rep) {
                        std::vector<std::vector<int32_t>> outs;
                        std::vector<RequestMetrics>       mets;
                        std::vector<double>               fms, walls;
                        CHECK(run_serve_batch(*be, prompts4, 24u, &outs, &mets, &fms, &walls));
                        CHECK(outs.size() == prompts4.size());
                        if (mma) continue;
                        if (ref.empty()) ref = outs;
                        if (outs != ref) std::fprintf(stderr, "C2R2 parity mismatch: %s\n", kill ? kill : "default");
                        CHECK(outs == ref);
                    }
                    const MgEngineReport rep = be->report();
                    CHECK(rep.batch_tree_steps > 0u);
                    CHECK((rep.c2r2_async_commits > 0u) == (kill != kMgNoC2R2AsyncCommitEnv));
                    CHECK((rep.c2r2_burst_drain_prefills > 0u) == (kill != kMgNoC2R2BurstDrainEnv));
                    be->stop();
                }
            }

            // 8d. Round 1: MorphSpec + lazy ingest / tail absorption. spec off == spec on with every kill-switch setting,
            //     solo (two rounds: the second one drafts from the session corpus) and concurrently.
            {
                std::vector<std::vector<int32_t>> rp;
                for (uint32_t i = 0; i < 3u; ++i) {  // repetitive prompts: the chains fire and the rows get deferred
                    const std::vector<int32_t> unit = make_prompt(7u + 2u * i, 91u + i, V);
                    std::vector<int32_t>       p;
                    while (p.size() < 76u) p.insert(p.end(), unit.begin(), unit.end());
                    p.resize(76u);  // 75 prefill rows: 32 + 32 + 11, or 32 + 43 absorbed
                    rp.push_back(std::move(p));
                }
                const auto run_cfg = [&](bool spec, std::vector<std::vector<int32_t>>* solo1,
                                         std::vector<std::vector<int32_t>>* solo2, std::vector<std::vector<int32_t>>* conc) {
                    EngineConfig rc  = engine_cfg(path, false, true);
                    rc.max_model_len = 256;
                    rc.max_num_seqs  = 3;
                    if (spec) {
                        rc.spec.mode              = SpecMode::DFlash;
                        rc.spec.dflash_model_path = df_dir.string();
                        rc.spec.max_draft_k       = 15;
                    }
                    std::unique_ptr<MuseGlimmerEngine> re;
                    CHECK_OK(open_engine(rc, &re));
                    if (!re) return;
                    CHECK_OK(re->start());
                    std::vector<std::vector<int32_t>> o;
                    std::vector<RequestMetrics>       m;
                    std::vector<double>               f, wl;
                    for (auto* dst : {solo1, solo2}) {
                        dst->clear();
                        for (const auto& p : rp) {
                            CHECK(run_serve_batch(*re, {p}, 120u, &o, &m, &f, &wl));
                            dst->push_back(o[0]);
                        }
                    }
                    CHECK(run_serve_batch(*re, rp, 120u, conc, &m, &f, &wl));
                    re->stop();
                };
                for (const char* absorb_off : {static_cast<const char*>(nullptr), "1"}) {
                    W12ScopedEnv                      ea(kMgNoR1TailAbsorbEnv, absorb_off);
                    std::vector<std::vector<int32_t>> r1, r2, rc;
                    run_cfg(false, &r1, &r2, &rc);
                    CHECK(r1.size() == 3u && r1 == r2 && r1 == rc);
                    for (const char* morph_off : {static_cast<const char*>(nullptr), "1"}) {
                        W12ScopedEnv                      em(kMgNoR1MorphSpecEnv, morph_off);
                        std::vector<std::vector<int32_t>> s1, s2, sc;
                        run_cfg(true, &s1, &s2, &sc);
                        const bool same = s1 == r1 && s2 == r1 && sc == r1;
                        if (!same)
                            std::fprintf(stderr, "R1 parity mismatch: tail_absorb=%d morph=%d\n", int(absorb_off == nullptr),
                                         int(morph_off == nullptr));
                        CHECK(same);
                    }
                }
            }

            // 8e. Round 2 GPU verification:
            //   8e-1: Mixed MorphSpec + DFlash BatchTree (propose_batch + body_batch sweep + ingest_batch + in-batch
            //         MorphSpec + multi-graft comb packing), asserting both 0-bit parity vs solo spec=off AND positive
            //         execution counters on default R2 (and == 0 under each matching rollback).
            //   8e-2: TAIL128 (> 64-row tail absorption in one prefill pass) with prefill_chunk=256 and a 100-row tail.
            //   8e-3: Throttled batched busy_chunk (> 16 rows) during active decode with prefill_chunk=256, busy_chunk=64.
            {
                W12ScopedEnv e_no_mma("STATOR_NO_MG_TREE_ATTN_MMA", "1");

                // ---- 8e-1: Mixed MorphSpec + DFlash BatchTree + multi-grafts ---------------------------------------
                std::vector<std::vector<int32_t>> mixed4(4);
                // Prompts 0 & 2: highly repetitive -> trigger in-batch MorphSpec bypass inside BatchTree.
                for (uint32_t i : {0u, 2u}) {
                    const std::vector<int32_t> unit = make_prompt(7u + i, 311u + i, V);
                    while (mixed4[i].size() < 76u) mixed4[i].insert(mixed4[i].end(), unit.begin(), unit.end());
                    mixed4[i].resize(76u);
                }
                // Prompts 1 & 3: non-repetitive prefix + 2x3 disjoint 4-token continuations after the final 4-token
                // context -> p ~ 0.33 (does NOT bypass DFlash, so n_df == 2 hits propose_batch + ingest_batch) AND
                // propose_multi_grafts emits >= 2 disjoint comb graft branches into adaptive32!
                auto make_multigraft_prompt = [&](uint32_t seed, int32_t base_tok) {
                    std::vector<int32_t> p = make_prompt(16u, seed, V);
                    const int32_t c0 = base_tok, c1 = base_tok + 1, c2 = base_tok + 2, c3 = base_tok + 3;
                    for (int32_t rep = 0; rep < 2; ++rep) {
                        for (int32_t b = 0; b < 3; ++b) {
                            const int32_t t0 = base_tok + 100 * (b + 1);
                            p.insert(p.end(), {c0, c1, c2, c3, t0, t0 + 1, t0 + 2, t0 + 3, 700 + rep * 10 + b});
                        }
                    }
                    p.insert(p.end(), {c0, c1, c2, c3});
                    return p;
                };
                mixed4[1] = make_multigraft_prompt(401u, 41);
                mixed4[3] = make_multigraft_prompt(403u, 51);

                std::vector<std::vector<int32_t>> solo_ref(4);
                {
                    EngineConfig rc  = engine_cfg(path, false, true);
                    rc.max_model_len = 256;
                    rc.prefill_chunk = 32;
                    std::unique_ptr<MuseGlimmerEngine> re;
                    CHECK_OK(open_engine(rc, &re));
                    if (re) {
                        CHECK_OK(re->start());
                        for (size_t i = 0; i < 4; ++i) {
                            std::vector<std::vector<int32_t>> o;
                            std::vector<RequestMetrics>       m;
                            std::vector<double>               f, wl;
                            CHECK(run_serve_batch(*re, {mixed4[i]}, 32u, &o, &m, &f, &wl));
                            solo_ref[i] = std::move(o[0]);
                        }
                        re->stop();
                    }
                }

                const char* const r2_bt_envs[][2] = {
                    {nullptr, nullptr},
                    {kMgNoR2BatchDraftEnv, "1"},
                    {kMgNoR2MultiGraftEnv, "1"},
                };
                for (const auto& kv : r2_bt_envs) {
                    W12ScopedEnv e_rb(kv[0] != nullptr ? kv[0] : "STATOR_MG_R2_TEST_NOOP", kv[1]);
                    EngineConfig bc           = engine_cfg(path, false, true);
                    bc.max_model_len          = 256;
                    bc.prefill_chunk          = 32;
                    bc.max_num_seqs           = 4;
                    bc.spec.mode              = SpecMode::DFlash;
                    bc.spec.dflash_model_path = df_dir.string();
                    bc.spec.max_draft_k       = 15;
                    std::unique_ptr<MuseGlimmerEngine> be;
                    CHECK_OK(open_engine(bc, &be));
                    if (!be) continue;
                    CHECK_OK(be->start());
                    std::vector<std::vector<int32_t>> outs;
                    std::vector<RequestMetrics>       mets;
                    std::vector<double>               fms, walls;
                    CHECK(run_serve_batch(*be, mixed4, 32u, &outs, &mets, &fms, &walls));
                    const MgEngineReport rep = be->report();
                    CHECK(rep.batch_tree_steps > 0u);
                    if (kv[0] == nullptr) {
                        CHECK(rep.r2_batch_propose_calls > 0u);
                        if (rep.r2_batch_sweep_enabled) CHECK(rep.r2_batch_propose_sweeps > 0u);
                        CHECK(rep.r2_batch_ingest_calls > 0u);
                        CHECK(rep.r2_in_batch_morph_slots > 0u);
                        CHECK(rep.r2_multi_graft_branches > 0u);
                        CHECK(rep.r2_multi_graft_nodes > 0u);
                    } else if (std::strcmp(kv[0], kMgNoR2BatchDraftEnv) == 0) {
                        CHECK(rep.r2_batch_propose_calls == 0u);
                        CHECK(rep.r2_batch_propose_sweeps == 0u);
                        CHECK(rep.r2_batch_ingest_calls == 0u);
                        CHECK(rep.r2_in_batch_morph_slots == 0u);
                    } else if (std::strcmp(kv[0], kMgNoR2MultiGraftEnv) == 0) {
                        CHECK(rep.r2_multi_graft_branches == 0u);
                        CHECK(rep.r2_multi_graft_nodes == 0u);
                    }
                    bool exact = true;
                    for (size_t i = 0; i < 4; ++i) {
                        if (outs[i] != solo_ref[i]) {
                            exact = false;
                            std::fprintf(stderr, "R2 mixed BatchTree parity mismatch: env=%s stream=%zu\n",
                                         kv[0] ? kv[0] : "default", i);
                        }
                    }
                    CHECK(exact);
                    be->stop();
                }

                // ---- 8e-2: TAIL128 (> 64-row tail absorption: chunk=256, 356 prefill rows = 256 + 100) -------------
                {
                    const std::vector<int32_t> p_tail128 = make_prompt(357u, 501u, V);
                    for (const char* tail_off : {static_cast<const char*>(nullptr), "1"}) {
                        W12ScopedEnv et(kMgNoR2Tail128Env, tail_off);
                        EngineConfig c_off  = engine_cfg(path, false, true);
                        c_off.max_model_len = 512;
                        c_off.prefill_chunk = 256;
                        c_off.max_num_seqs  = 2;
                        EngineConfig c_on   = c_off;
                        c_on.spec.mode              = SpecMode::DFlash;
                        c_on.spec.dflash_model_path = df_dir.string();
                        c_on.spec.max_draft_k       = 15;
                        std::unique_ptr<MuseGlimmerEngine> e_off, e_on;
                        CHECK_OK(open_engine(c_off, &e_off));
                        CHECK_OK(open_engine(c_on, &e_on));
                        if (e_off && e_on) {
                            CHECK_OK(e_off->start());
                            CHECK_OK(e_on->start());
                            std::vector<std::vector<int32_t>> o_off, o_on;
                            std::vector<RequestMetrics>       m_off, m_on;
                            std::vector<double>               f_off, f_on, w_off, w_on;
                            CHECK(run_serve_batch(*e_off, {p_tail128}, 24u, &o_off, &m_off, &f_off, &w_off));
                            CHECK(run_serve_batch(*e_on, {p_tail128}, 24u, &o_on, &m_on, &f_on, &w_on));
                            CHECK(o_on[0] == o_off[0]);
                            if (tail_off == nullptr) {
                                CHECK(e_off->report().r2_tail128_absorbs > 0u);
                                CHECK(e_on->report().r2_tail128_absorbs > 0u);
                            } else {
                                CHECK(e_off->report().r2_tail128_absorbs == 0u);
                                CHECK(e_on->report().r2_tail128_absorbs == 0u);
                            }
                            e_off->stop();
                            e_on->stop();
                        }
                    }
                }

                // ---- 8e-3: Throttled batched busy_chunk (> 16 rows) during active decode ---------------------------
                // Request 0 enters decode first (max_tokens=120, ignore_eos=true); then Request 1 (220 tokens -> 219
                // prefill rows = 64 + 64 + 91) arrives while decoding_count == 1, exercising the > 16-row batched
                // prefill path under busy_chunk=64 (vs unthrottled 256 under STATOR_NO_MG_R2_BUSY_CHUNK=1).
                {
                    const std::vector<int32_t> p_dec = make_prompt(20u, 601u, V);
                    const std::vector<int32_t> p_arr = make_prompt(220u, 602u, V);
                    auto run_solo_ref = [&](uint32_t chunk, std::vector<int32_t>* d_out, std::vector<int32_t>* a_out) {
                        EngineConfig rc  = engine_cfg(path, false, true);
                        rc.max_model_len = 512;
                        rc.prefill_chunk = chunk;
                        rc.max_num_seqs  = 2;
                        std::unique_ptr<MuseGlimmerEngine> re;
                        CHECK_OK(open_engine(rc, &re));
                        if (!re) return;
                        CHECK_OK(re->start());
                        std::vector<std::vector<int32_t>> o;
                        std::vector<RequestMetrics>       m;
                        std::vector<double>               f, wl;
                        CHECK(run_serve_batch(*re, {p_dec}, 120u, &o, &m, &f, &wl));
                        *d_out = std::move(o[0]);
                        CHECK(run_serve_batch(*re, {p_arr}, 24u, &o, &m, &f, &wl));
                        *a_out = std::move(o[0]);
                        re->stop();
                    };
                    std::vector<int32_t> solo64_dec, solo64_arr, solo256_dec, solo256_arr;
                    run_solo_ref(64u, &solo64_dec, &solo64_arr);
                    run_solo_ref(256u, &solo256_dec, &solo256_arr);

                    auto run_staggered = [&](MuseGlimmerEngine& eng, std::vector<int32_t>* d_out,
                                             std::vector<int32_t>* a_out) -> bool {
                        d_out->clear();
                        a_out->clear();
                        std::mutex              mu;
                        std::condition_variable cv;
                        bool                    dec_started = false;
                        uint32_t                finished    = 0u;
                        bool                    all_ok      = true;
                        GenerationRequest       r_dec;
                        r_dec.request_id           = 701;
                        r_dec.prompt_tokens        = p_dec;
                        r_dec.sampling.temperature = 0.0f;
                        r_dec.sampling.max_tokens  = 120u;
                        r_dec.sampling.ignore_eos  = true;
                        const Status s0 = eng.submit(r_dec, [&](const TokenStreamEvent& ev) {
                            std::lock_guard<std::mutex> lk(mu);
                            d_out->insert(d_out->end(), ev.token_ids.begin(), ev.token_ids.end());
                            // >= 2 tokens: request 1 is then a late arrival, not a burst peer (C2R2 burst drain).
                            if (!dec_started && (d_out->size() >= 2u || ev.finish_reason != FinishReason::None)) {
                                dec_started = true;
                                cv.notify_all();
                            }
                            if (ev.finish_reason != FinishReason::None) {
                                if (ev.finish_reason != FinishReason::Length) all_ok = false;
                                ++finished;
                                cv.notify_all();
                            }
                        });
                        if (!s0.ok()) return false;
                        {
                            std::unique_lock<std::mutex> lk(mu);
                            cv.wait_for(lk, std::chrono::seconds(60), [&] { return dec_started; });
                        }
                        if (!dec_started) return false;
                        GenerationRequest r_arr;
                        r_arr.request_id           = 702;
                        r_arr.prompt_tokens        = p_arr;
                        r_arr.sampling.temperature = 0.0f;
                        r_arr.sampling.max_tokens  = 24u;
                        r_arr.sampling.ignore_eos  = true;
                        const Status s1 = eng.submit(r_arr, [&](const TokenStreamEvent& ev) {
                            std::lock_guard<std::mutex> lk(mu);
                            a_out->insert(a_out->end(), ev.token_ids.begin(), ev.token_ids.end());
                            if (ev.finish_reason != FinishReason::None) {
                                if (ev.finish_reason != FinishReason::Length) all_ok = false;
                                ++finished;
                                cv.notify_all();
                            }
                        });
                        if (!s1.ok()) return false;
                        {
                            std::unique_lock<std::mutex> lk(mu);
                            cv.wait_for(lk, std::chrono::seconds(180), [&] { return finished == 2u; });
                        }
                        return all_ok && finished == 2u;
                    };

                    // Default busy_chunk=64 (> 16 => throttled batched prefill path) with spec=off and spec=dflash.
                    for (bool use_spec : {false, true}) {
                        W12ScopedEnv e_busy(kMgR2BusyChunkEnv, "64");
                        EngineConfig bc  = engine_cfg(path, false, true);
                        bc.max_model_len = 512;
                        bc.prefill_chunk = 256;
                        bc.max_num_seqs  = 2;
                        if (use_spec) {
                            bc.spec.mode              = SpecMode::DFlash;
                            bc.spec.dflash_model_path = df_dir.string();
                            bc.spec.max_draft_k       = 15;
                        }
                        std::unique_ptr<MuseGlimmerEngine> be;
                        CHECK_OK(open_engine(bc, &be));
                        if (!be) continue;
                        CHECK(be->server_info().busy_chunk == 64u);
                        CHECK_OK(be->start());
                        std::vector<int32_t> d_out, a_out;
                        CHECK(run_staggered(*be, &d_out, &a_out));
                        const MgEngineReport rep = be->report();
                        CHECK(rep.r2_busy_chunk_prefills > 0u);
                        CHECK(rep.r2_busy_chunk_batched_prefills > 0u);
                        CHECK(d_out == solo64_dec && a_out == solo64_arr);
                        be->stop();
                    }

                    // Rollback STATOR_NO_MG_R2_BUSY_CHUNK=1: full 256-row unthrottled prefill matches solo256.
                    {
                        W12ScopedEnv e_busy(kMgR2BusyChunkEnv, "64");
                        W12ScopedEnv e_rb(kMgNoR2BusyChunkEnv, "1");
                        EngineConfig bc           = engine_cfg(path, false, true);
                        bc.max_model_len          = 512;
                        bc.prefill_chunk          = 256;
                        bc.max_num_seqs           = 2;
                        bc.spec.mode              = SpecMode::DFlash;
                        bc.spec.dflash_model_path = df_dir.string();
                        bc.spec.max_draft_k       = 15;
                        std::unique_ptr<MuseGlimmerEngine> be;
                        CHECK_OK(open_engine(bc, &be));
                        if (be) {
                            CHECK(be->server_info().busy_chunk == 256u);
                            CHECK_OK(be->start());
                            std::vector<int32_t> d_out, a_out;
                            CHECK(run_staggered(*be, &d_out, &a_out));
                            const MgEngineReport rep = be->report();
                            CHECK(rep.r2_busy_chunk_prefills == 0u);
                            CHECK(rep.r2_busy_chunk_batched_prefills == 0u);
                            CHECK(d_out == solo256_dec && a_out == solo256_arr);
                            be->stop();
                        }
                    }

                    // ---- 8e-4: default busy_chunk + L2_STRIP 0-bit exactness (> 512 prefill rows) ------
                    {
                        EngineConfig bc  = engine_cfg(path, false, true);
                        bc.max_model_len = 2048;
                        bc.prefill_chunk = 1536;
                        bc.max_num_seqs  = 1;
                        const std::vector<int32_t>        p600 = make_prompt(600u, 709u, V);
                        std::vector<std::vector<int32_t>> o_strip, o_nostrip;
                        std::vector<RequestMetrics>       m_s, m_ns;
                        std::vector<double>               f_s, w_s, f_ns, w_ns;
                        {
                            // Keep reg_norm_quant rolled back and opt into L2_STRIP to isolate 0-bit exactness vs unstripped.
                            W12ScopedEnv e_no_reg(kMgNoR3RegNormQuantEnv, "1");
                            W12ScopedEnv e_strip(kMgR3L2StripEnv, "1");
                            std::unique_ptr<MuseGlimmerEngine> e_on;
                            CHECK_OK(open_engine(bc, &e_on));
                            if (e_on) {
                                CHECK(e_on->server_info().busy_chunk == 1536u);  // min(cfg 2048, prefill_chunk)
                                CHECK_OK(e_on->start());
                                CHECK(run_serve_batch(*e_on, {p600}, 8u, &o_strip, &m_s, &f_s, &w_s));
                                e_on->stop();
                            }
                        }
                        {
                            W12ScopedEnv e_no_reg(kMgNoR3RegNormQuantEnv, "1");
                            W12ScopedEnv e_no_strip(kMgNoR3L2StripEnv, "1");
                            W12ScopedEnv e_no_drain(kMgNoC2R2BurstDrainEnv, "1");
                            std::unique_ptr<MuseGlimmerEngine> e_off;
                            CHECK_OK(open_engine(bc, &e_off));
                            if (e_off) {
                                CHECK(e_off->server_info().busy_chunk == 1024u);  // Round 3 default
                                CHECK_OK(e_off->start());
                                CHECK(run_serve_batch(*e_off, {p600}, 8u, &o_nostrip, &m_ns, &f_ns, &w_ns));
                                e_off->stop();
                            }
                        }
                        CHECK(o_strip.size() == 1u && o_nostrip.size() == 1u && o_strip[0].size() == 8u &&
                              o_strip[0] == o_nostrip[0]);
                    }

                    // ---- 8f: Round 4 prefix cache (RAM + SSD, cached_tokens > 0, 0-bit parity, rollback) ------------
                    {
                        const fs::path ssd_dir = fs::path(path).parent_path() / "mg_prefix_ssd";
                        std::error_code ec_ssd;
                        fs::remove_all(ssd_dir, ec_ssd);
                        fs::create_directories(ssd_dir, ec_ssd);

                        // Prompt length 300 crosses kv_page_tokens=256 (1 whole page + 43 partial rows -> M=299).
                        const std::vector<int32_t> p300 = make_prompt(300u, 811u, V);
                        std::vector<int32_t>       p316 = p300;
                        const std::vector<int32_t> tail = make_prompt(16u, 919u, V);
                        p316.insert(p316.end(), tail.begin(), tail.end());

                        // 0. Default min_unpinned_tokens == 512 skips unpinned 299-token snapshots cleanly.
                        {
                            EngineConfig dc        = engine_cfg(path, false, true);
                            dc.max_model_len       = 1024;
                            dc.prefill_chunk       = 512;
                            dc.max_num_seqs        = 1;
                            dc.enable_prefix_cache = true;
                            dc.ram_cache_max_bytes = 256ULL << 20;
                            std::unique_ptr<MuseGlimmerEngine> e_def;
                            CHECK_OK(open_engine(dc, &e_def));
                            if (e_def) {
                                CHECK(e_def->report().prefix_cache_on);
                                CHECK_OK(e_def->start());
                                std::vector<std::vector<int32_t>> o1, o2;
                                std::vector<RequestMetrics>       m1, m2;
                                std::vector<double>               f0, w0;
                                CHECK(run_serve_batch(*e_def, {p300}, 8u, &o1, &m1, &f0, &w0));
                                CHECK(run_serve_batch(*e_def, {p300}, 8u, &o2, &m2, &f0, &w0));
                                CHECK(m1.size() == 1u && m1[0].cached_tokens == 0u);
                                CHECK(m2.size() == 1u && m2[0].cached_tokens == 0u);
                                e_def->stop();
                            }
                        }

                        // Lower min_unpinned_tokens to 64 so the 299-token fixture tests full RAM+SSD+async offload.
                        W12ScopedEnv e_min_tok("STATOR_MG_PREFIX_MIN_TOKENS", "64");

                        for (bool use_spec : {false, true}) {
                            // 1. Cold reference with prefix cache disabled (--no-prefix-cache).
                            EngineConfig nc  = engine_cfg(path, false, true);
                            nc.max_model_len = 1024;
                            nc.prefill_chunk = 512;
                            nc.max_num_seqs  = 2;
                            nc.enable_prefix_cache = false;
                            if (use_spec) {
                                nc.spec.mode              = SpecMode::DFlash;
                                nc.spec.dflash_model_path = df_dir.string();
                                nc.spec.max_draft_k       = 15;
                            }
                            std::vector<std::vector<int32_t>> ref_o300, ref_o316;
                            std::vector<RequestMetrics>       ref_m300, ref_m316;
                            std::vector<double>               f0, w0;
                            {
                                std::unique_ptr<MuseGlimmerEngine> e_nc;
                                CHECK_OK(open_engine(nc, &e_nc));
                                if (e_nc) {
                                    CHECK(!e_nc->report().prefix_cache_on);
                                    CHECK(!e_nc->server_info().ssd_cache_on);
                                    CHECK_OK(e_nc->start());
                                    CHECK(run_serve_batch(*e_nc, {p300}, 12u, &ref_o300, &ref_m300, &f0, &w0));
                                    CHECK(run_serve_batch(*e_nc, {p316}, 12u, &ref_o316, &ref_m316, &f0, &w0));
                                    CHECK(ref_m300.size() == 1u && ref_m300[0].cached_tokens == 0u);
                                    CHECK(ref_m316.size() == 1u && ref_m316[0].cached_tokens == 0u);
                                    CHECK(e_nc->metrics_snapshot().spec_enabled == use_spec);
                                    e_nc->stop();
                                }
                            }

                            // 2. Prefix cache enabled (RAM + SSD tier): miss -> RAM hit (exact & extended) -> 0-bit match.
                            const fs::path tier_dir = ssd_dir / (use_spec ? "spec" : "nospec");
                            fs::create_directories(tier_dir, ec_ssd);
                            EngineConfig pc         = nc;
                            pc.enable_prefix_cache  = true;
                            pc.ram_cache_max_bytes  = 256ULL << 20;
                            pc.ssd_cache_dir        = tier_dir.string();
                            pc.ssd_cache_max_bytes  = 512ULL << 20;
                            {
                                std::unique_ptr<MuseGlimmerEngine> e_pc;
                                CHECK_OK(open_engine(pc, &e_pc));
                                if (e_pc) {
                                    CHECK(e_pc->report().prefix_cache_on);
                                    CHECK(e_pc->server_info().ssd_cache_on);
                                    CHECK_OK(e_pc->start());

                                    std::vector<std::vector<int32_t>> o1, o2, o3;
                                    std::vector<RequestMetrics>       m1, m2, m3;
                                    CHECK(run_serve_batch(*e_pc, {p300}, 12u, &o1, &m1, &f0, &w0));
                                    CHECK(m1.size() == 1u && m1[0].cached_tokens == 0u);
                                    CHECK(o1 == ref_o300);

                                    // Exact repeat prompt: hits M = 299 tokens (leaving 1 anchor token for fresh logits).
                                    CHECK(run_serve_batch(*e_pc, {p300}, 12u, &o2, &m2, &f0, &w0));
                                    CHECK(m2.size() == 1u && m2[0].cached_tokens == 299u);
                                    CHECK(o2 == ref_o300);

                                    // Extended prompt: hits M = 299 tokens, prefills remaining 16 rows.
                                    CHECK(run_serve_batch(*e_pc, {p316}, 12u, &o3, &m3, &f0, &w0));
                                    CHECK(m3.size() == 1u && m3[0].cached_tokens == 299u);
                                    CHECK(o3.size() == 1u && o3[0].size() == 12u);

                                    const PrometheusSnapshot pm = e_pc->metrics_snapshot();
                                    CHECK(pm.prefix_cache_queries_tot == 300u + 300u + 316u);
                                    CHECK(pm.prefix_cache_hits_total == 299u + 299u);
                                    CHECK(pm.spec_enabled == use_spec);
                                    e_pc->stop();
                                }
                            }

                            // 3. Cold restart reading back from SSD tier -> ssd_cache_hits_total >= 1 & 0-bit match.
                            {
                                std::unique_ptr<MuseGlimmerEngine> e_ssd;
                                CHECK_OK(open_engine(pc, &e_ssd));
                                if (e_ssd) {
                                    CHECK_OK(e_ssd->start());
                                    std::vector<std::vector<int32_t>> o_ssd;
                                    std::vector<RequestMetrics>       m_ssd;
                                    CHECK(run_serve_batch(*e_ssd, {p300}, 12u, &o_ssd, &m_ssd, &f0, &w0));
                                    CHECK(m_ssd.size() == 1u && m_ssd[0].cached_tokens == 299u);
                                    CHECK(o_ssd == ref_o300);
                                    const PrometheusSnapshot pm = e_ssd->metrics_snapshot();
                                    CHECK(pm.ssd_cache_hits_total >= 1u);
                                    CHECK(pm.prefix_cache_hits_total == 299u);
                                    e_ssd->stop();
                                }
                            }
                        }

                        // 3b. strict_rows_exact=true extended prompt (p300 -> p316) MUST be 0-bit identical to cold!
                        {
                            EngineConfig sc        = engine_cfg(path, true, true);
                            sc.max_model_len       = 1024;
                            sc.prefill_chunk       = 512;
                            sc.max_num_seqs        = 1;
                            sc.enable_prefix_cache = false;
                            std::vector<std::vector<int32_t>> ref_strict_o316, warm_strict_o300, warm_strict_o316;
                            std::vector<RequestMetrics>       ms0, ms1, ms2;
                            std::vector<double>               f0, w0;
                            {
                                std::unique_ptr<MuseGlimmerEngine> es_nc;
                                CHECK_OK(open_engine(sc, &es_nc));
                                if (es_nc) {
                                    CHECK_OK(es_nc->start());
                                    CHECK(run_serve_batch(*es_nc, {p316}, 12u, &ref_strict_o316, &ms0, &f0, &w0));
                                    es_nc->stop();
                                }
                            }
                            sc.enable_prefix_cache = true;
                            sc.ram_cache_max_bytes = 256ULL << 20;
                            {
                                std::unique_ptr<MuseGlimmerEngine> es_pc;
                                CHECK_OK(open_engine(sc, &es_pc));
                                if (es_pc) {
                                    CHECK_OK(es_pc->start());
                                    CHECK(run_serve_batch(*es_pc, {p300}, 12u, &warm_strict_o300, &ms1, &f0, &w0));
                                    CHECK(run_serve_batch(*es_pc, {p316}, 12u, &warm_strict_o316, &ms2, &f0, &w0));
                                    CHECK(ms2.size() == 1u && ms2[0].cached_tokens == 299u);
                                    CHECK(warm_strict_o316 == ref_strict_o316);
                                    es_pc->stop();
                                }
                            }
                        }

                        // 3c. W12_PREFILL_FIRST_TOK=1 + prefix cache: repeated prompt MUST hit cached_tokens == 299
                        //     (not 0%) and stay 0-bit identical to cold.
                        {
                            W12ScopedEnv e_pf1("STATOR_MG_W12_PREFILL_FIRST_TOK", "1");
                            EngineConfig wc        = engine_cfg(path, false, true);
                            wc.max_model_len       = 1024;
                            wc.prefill_chunk       = 512;
                            wc.max_num_seqs        = 1;
                            wc.enable_prefix_cache = true;
                            wc.ram_cache_max_bytes = 256ULL << 20;
                            std::unique_ptr<MuseGlimmerEngine> e_w12;
                            CHECK_OK(open_engine(wc, &e_w12));
                            if (e_w12) {
                                CHECK(e_w12->report().prefix_cache_on);
                                CHECK_OK(e_w12->start());
                                std::vector<std::vector<int32_t>> o1, o2;
                                std::vector<RequestMetrics>       m1, m2;
                                std::vector<double>               f0, w0;
                                CHECK(run_serve_batch(*e_w12, {p300}, 12u, &o1, &m1, &f0, &w0));
                                CHECK(m1.size() == 1u && m1[0].cached_tokens == 0u);
                                CHECK(run_serve_batch(*e_w12, {p300}, 12u, &o2, &m2, &f0, &w0));
                                CHECK(m2.size() == 1u && m2[0].cached_tokens == 299u);
                                CHECK(o1 == o2);
                                e_w12->stop();
                            }
                        }

                        // 4. Rollback STATOR_NO_MG_PREFIX_CACHE=1 disables prefix cache cleanly.
                        {
                            W12ScopedEnv e_no_pc(kMgNoPrefixCacheEnv, "1");
                            EngineConfig pc        = engine_cfg(path, false, true);
                            pc.max_model_len       = 1024;
                            pc.prefill_chunk       = 512;
                            pc.enable_prefix_cache = true;
                            pc.ram_cache_max_bytes = 256ULL << 20;
                            pc.ssd_cache_dir       = ssd_dir.string();
                            std::unique_ptr<MuseGlimmerEngine> e_rb;
                            CHECK_OK(open_engine(pc, &e_rb));
                            if (e_rb) {
                                CHECK(!e_rb->report().prefix_cache_on);
                                CHECK(!e_rb->server_info().ssd_cache_on);
                                CHECK_OK(e_rb->start());
                                std::vector<std::vector<int32_t>> o1, o2;
                                std::vector<RequestMetrics>       m1, m2;
                                std::vector<double>               f0, w0;
                                CHECK(run_serve_batch(*e_rb, {p300}, 8u, &o1, &m1, &f0, &w0));
                                CHECK(run_serve_batch(*e_rb, {p300}, 8u, &o2, &m2, &f0, &w0));
                                CHECK(m2.size() == 1u && m2[0].cached_tokens == 0u);
                                e_rb->stop();
                            }
                        }
                        fs::remove_all(ssd_dir, ec_ssd);
                    }
                }
            }
        } else {
            CHECK(false);
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    (void)argc;
    (void)argv;
    MgConfig c;
    CHECK_OK(make_mg_synthetic_config(tiny_spec(), &c));
    MgHostWeights w;
    CHECK_OK(make_mg_synthetic_host_weights(c, 2026, &w));
    if (g_fail != 0) {
        std::printf("test_mg_forward: %d checks, %d failed\n", g_checks, g_fail);
        return 1;
    }
    const RefModel ref(c, w);
    test_math(c);
    test_reference(ref, c);
    test_w12_timing_property();
    test_w12_batch_tree_planner_property();

    const fs::path dir = fs::current_path() / "mg_test_fixture";
    std::error_code ec;
    fs::create_directories(dir, ec);
    const std::string path = (dir / "tiny_mg.stator").string();
    CHECK(write_fixture(path, c, w));
    test_bundle(path, c, w);

    std::unique_ptr<CudaDevice> dev;
    if (!format::json_meta_backend_available()) {
        std::printf("SKIP: no JSON metadata backend (GPU sections)\n");
    } else if (!CudaDevice::create(&dev).ok() || !dev || dev->caps().sm_major == 0) {
        std::printf("SKIP: no CUDA device (GPU sections)\n");
    } else {
        dev.reset();
        test_gpu(path, c, ref);
    }
    fs::remove_all(dir, ec);
    std::printf("test_mg_forward: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail != 0 ? 1 : 0;
}
