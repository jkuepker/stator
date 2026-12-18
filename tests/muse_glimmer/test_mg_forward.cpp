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
#include "models/muse_glimmer/mg_config.hpp"
#include "models/muse_glimmer/mg_constants.hpp"
#include "models/muse_glimmer/mg_graph.hpp"
#include "models/muse_glimmer/mg_kv_state.hpp"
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
