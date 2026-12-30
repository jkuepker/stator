// tests/nemochonk/test_nc_forward.cpp — End-to-end NemoChonk forward / golden parity / CUDA Graph / MTP spec /
// serving contract test suite (CUDA, GPU required).
//
// Exit codes: 0 = pass, 1 = fail, 77 = SKIP (no CUDA device, `--gpu` without STATOR_NEMOCHONK_BUNDLE, no python+numpy/uv).
//
// Generates the synthetic `nemochonk-tiny` fixture (`--with-mtp`) at runtime under `fs::current_path() /
// "nc_forward_fixture"` via `tools/eval/nemochonk_tiny.py` and packs `tiny_tp1.stator`, `tiny_tp2_r0.stator`, and
// `tiny_tp2_r1.stator` via `tools/packers/nemochonk/pack_nemochonk.py`.
//
// Sub-checks:
//   1. G1 Golden Logit Parity (prefill + decode) vs `golden_tiny.safetensors` (`max_abs_diff < 2e-2`, `nonfinite == 0`,
//      top-1 match, greedy decode tokens match `decode_ids`), plus TP=2 bundle metadata sanity check.
//   2. Prefill == Token-by-Token Decode: chunked prefill (`prefill_chunk=4`) vs `token_by_token=1`.
//   3. CUDA Graph == Eager (0-bit identical): `enable_cuda_graphs=true` vs `false` -> `server_info().cuda_graphs_on`,
//      identical greedy tokens, 0-bit identical `first_logits`.
//   4. G1 `T = 0` Speculative MTP Parity (0-bit identical): `SpecMode::Off` vs `SpecMode::Mtp` (`max_draft_k = 3`,
//      `use_spec = 1`): identical tokens AND `spec_drafts > 0`, `spec_draft_tokens > 0`.
//   5. Engine Serving Contract: `start()`, `submit()` greedy & `T > 0` seeded reproducibility,
//      `eval_prompt_logprobs()`, `slots_status()`, `metrics_snapshot()`, `server_info()`, `stop()`.

#include "models/nemochonk/nc_config.hpp"
#include "models/nemochonk/nc_constants.hpp"
#include "models/nemochonk/nc_graph.hpp"
#include "models/nemochonk/nc_policy.hpp"
#include "models/nemochonk/nc_weights.hpp"

#include "format/bundle_mmap.hpp"

#include "stator/cuda_ctx.hpp"
#include "stator/engine.hpp"
#include "stator/format.hpp"
#include "stator/types.hpp"

#include <algorithm>
#include <array>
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
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;
using namespace stator;
using namespace stator::nemochonk;

namespace {

int g_checks = 0;
int g_fail   = 0;

#define CHECK(cond)                                                               \
    do {                                                                          \
        ++g_checks;                                                               \
        if (!(cond)) {                                                            \
            ++g_fail;                                                             \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);  \
        }                                                                         \
    } while (0)

#define CHECK_OK(expr)                                                                     \
    do {                                                                                   \
        ++g_checks;                                                                        \
        const Status _s = (expr);                                                          \
        if (!_s.ok()) {                                                                    \
            ++g_fail;                                                                      \
            std::fprintf(stderr, "FAIL %s:%d: %s -> %s\n", __FILE__, __LINE__, #expr,      \
                         _s.message.c_str());                                              \
        }                                                                                  \
    } while (0)

// =====================================================================================================================
// Minimal self-contained safetensors reader (for golden_tiny.safetensors)
// =====================================================================================================================
struct SafetensorsFile {
    std::string header_json;
    uint64_t    data_base = 0;
    std::string raw_bytes;

    bool load(const fs::path& path) {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) return false;
        const auto sz = static_cast<size_t>(f.tellg());
        if (sz < 8u) return false;
        raw_bytes.resize(sz);
        f.seekg(0);
        f.read(raw_bytes.data(), static_cast<std::streamsize>(sz));
        uint64_t hlen = 0;
        std::memcpy(&hlen, raw_bytes.data(), 8u);
        if (8u + hlen > sz) return false;
        header_json.assign(raw_bytes.data() + 8u, static_cast<size_t>(hlen));
        data_base = 8u + hlen;
        return true;
    }

    template <class T>
    bool read_tensor(const std::string& name, std::vector<T>* out) const {
        const std::string needle = "\"" + name + "\":{";
        const size_t      pos    = header_json.find(needle);
        if (pos == std::string::npos) return false;
        const size_t off_k = header_json.find("\"data_offsets\":[", pos);
        if (off_k == std::string::npos) return false;
        const char* p   = header_json.c_str() + off_k + 16;
        char*       end = nullptr;
        const uint64_t b = std::strtoull(p, &end, 10);
        if (end == p || *end != ',') return false;
        p                = end + 1;
        const uint64_t e = std::strtoull(p, &end, 10);
        if (end == p || e < b || data_base + e > raw_bytes.size()) return false;
        const uint64_t nbytes = e - b;
        if (nbytes % sizeof(T) != 0u) return false;
        out->resize(static_cast<size_t>(nbytes / sizeof(T)));
        if (nbytes > 0u) std::memcpy(out->data(), raw_bytes.data() + data_base + b, static_cast<size_t>(nbytes));
        return true;
    }
};

std::string read_text(const fs::path& p) {
    std::ifstream     f(p, std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

// 0 = ok, 77 = no python+numpy / uv (SKIP), 1 = failed (FAIL).
int generate_fixture(const fs::path& repo, const fs::path& out) {
    const std::string stamp = "nemochonk_tiny_v1_mtp3_p24_d8";
    if (fs::exists(out / "DONE") && read_text(out / "DONE") == stamp && fs::exists(out / "tiny_tp1.stator") &&
        fs::exists(out / "tiny_tp2_r0.stator") && fs::exists(out / "tiny_tp2_r1.stator") &&
        fs::exists(out / "golden_tiny.safetensors")) {
        std::printf("  [fixture] reusing %s\n", out.string().c_str());
        return 0;
    }

    const bool has_py_numpy = (std::system("python3 -c 'import numpy' >/dev/null 2>&1") == 0);
    const bool has_uv =
        (std::system("command -v uv >/dev/null 2>&1 || test -x \"$HOME/.local/bin/uv\"") == 0);
    if (!has_py_numpy && !has_uv) {
        std::printf("SKIP: neither python3+numpy nor uv found; cannot generate nemochonk-tiny fixture\n");
        return 77;
    }

    std::error_code ec;
    fs::remove_all(out, ec);
    fs::create_directories(out, ec);

    const std::string py_np =
        has_py_numpy
            ? "python3"
            : "$(command -v uv || echo \"$HOME/.local/bin/uv\") run --no-project --with numpy python";
    const std::string py_pack = has_py_numpy ? "python3" : py_np;

    const std::string gen_cmd =
        "PYTHONPATH='" + repo.string() + "' PYTHONDONTWRITEBYTECODE=1 " + py_np + " '" +
        (repo / "tools/eval/nemochonk_tiny.py").string() + "' --out '" + out.string() +
        "' --seed 0 --prompt-len 24 --decode-steps 8 --with-mtp --mtp-depth 3 > '" +
        (out / "gen_fixture.log").string() + "' 2>&1";

    const auto t0 = std::chrono::steady_clock::now();
    int        rc = std::system(gen_cmd.c_str());
    if (rc != 0) {
        std::fprintf(stderr, "FAIL: nemochonk_tiny.py exited %d:\n%s\n", rc,
                     read_text(out / "gen_fixture.log").c_str());
        return 1;
    }

    const fs::path ckpt = out / "checkpoint";
    const fs::path pk   = repo / "tools/packers/nemochonk/pack_nemochonk.py";
    struct PackJob {
        const char* name;
        int         tp;
        int         rank;
        bool        copy_tok;
    };
    const PackJob jobs[3] = {
        {"tiny_tp1.stator", 1, 0, true},
        {"tiny_tp2_r0.stator", 2, 0, false},
        {"tiny_tp2_r1.stator", 2, 1, false},
    };
    for (const PackJob& j : jobs) {
        const std::string pcmd =
            "PYTHONPATH='" + repo.string() + "' PYTHONDONTWRITEBYTECODE=1 " + py_pack + " '" + pk.string() + "' '" +
            ckpt.string() + "' -o '" + (out / j.name).string() + "' --tp " + std::to_string(j.tp) + " --rank " +
            std::to_string(j.rank) + (j.copy_tok ? " --copy-tokenizer" : "") + " >> '" +
            (out / "gen_fixture.log").string() + "' 2>&1";
        rc = std::system(pcmd.c_str());
        if (rc != 0) {
            std::fprintf(stderr, "FAIL: pack_nemochonk.py (%s) exited %d:\n%s\n", j.name, rc,
                         read_text(out / "gen_fixture.log").c_str());
            return 1;
        }
    }

    std::ofstream(out / "DONE") << stamp;
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("  [fixture] generated + packed (tp1, tp2 r0/r1) in %.1f s under %s\n", secs, out.string().c_str());
    return 0;
}

// =====================================================================================================================
// Helpers
// =====================================================================================================================
size_t bit_diff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return std::max(a.size(), b.size());
    size_t d = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        uint32_t x = 0, y = 0;
        std::memcpy(&x, &a[i], 4);
        std::memcpy(&y, &b[i], 4);
        if (x != y) ++d;
    }
    return d;
}

int32_t argmax_row(const float* row, uint32_t V) {
    int32_t best = 0;
    for (uint32_t i = 1u; i < V; ++i) {
        if (row[i] > row[best]) best = static_cast<int32_t>(i);
    }
    return best;
}

struct ScopedEnv {
    std::string key;
    std::string old_val;
    bool        had_old = false;

    ScopedEnv(const char* k, const char* v) : key(k) {
        if (const char* cur = std::getenv(k); cur != nullptr) {
            had_old = true;
            old_val = cur;
        }
        if (v != nullptr) {
            ::setenv(k, v, 1);
        } else {
            ::unsetenv(k);
        }
    }
    ~ScopedEnv() {
        if (had_old) {
            ::setenv(key.c_str(), old_val.c_str(), 1);
        } else {
            ::unsetenv(key.c_str());
        }
    }
    ScopedEnv(const ScopedEnv&) = delete;
    ScopedEnv& operator=(const ScopedEnv&) = delete;
};

struct DiffStats {
    float    max_abs   = 0.0f;
    float    rmse      = 0.0f;
    double   cosine    = 0.0;
    uint32_t nonfinite = 0u;
};

DiffStats compare_logits(const std::vector<float>& got, const std::vector<float>& ref) {
    DiffStats s{};
    const size_t n = std::min(got.size(), ref.size());
    double sum_sq = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const float a = got[i], b = ref[i];
        if (!std::isfinite(a) || !std::isfinite(b)) {
            ++s.nonfinite;
            continue;
        }
        const float d = std::abs(a - b);
        if (d > s.max_abs) s.max_abs = d;
        sum_sq += double(d) * double(d);
        dot += double(a) * double(b);
        na += double(a) * double(a);
        nb += double(b) * double(b);
    }
    s.rmse   = (n > 0u) ? static_cast<float>(std::sqrt(sum_sq / double(n))) : 0.0f;
    s.cosine = (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 0.0;
    return s;
}

EngineConfig make_cfg(const fs::path& bundle, bool cuda_graphs = true, SpecMode spec = SpecMode::Off,
                      uint32_t max_draft_k = 3u) {
    EngineConfig c;
    c.model_path         = bundle.string();
    c.family             = ModelFamily::NemoChonk;
    c.max_model_len      = 1024u;
    c.max_num_seqs       = 4u;
    c.prefill_chunk      = 64u;
    c.busy_chunk         = 64u;
    c.kv_page_tokens     = 256u;
    c.enable_cuda_graphs = cuda_graphs;
    c.spec.mode          = spec;
    c.spec.max_draft_k   = max_draft_k;
    return c;
}

Status open_engine(const EngineConfig& cfg, std::unique_ptr<NemoChonkEngine>* out) {
    BundleInfo info;
    Status     st = peek_bundle_info(cfg.model_path, &info);
    if (!st.ok()) return st;
    return NemoChonkEngine::create(cfg, info, out);
}

struct Collector {
    std::mutex              mu;
    std::condition_variable cv;
    std::vector<int32_t>    toks;
    FinishReason            fr = FinishReason::None;
    RequestMetrics          metrics;
    std::string             err;
    bool                    done = false;

    TokenCallback cb() {
        return [this](const TokenStreamEvent& ev) {
            std::lock_guard<std::mutex> lk(mu);
            toks.insert(toks.end(), ev.token_ids.begin(), ev.token_ids.end());
            if (ev.finish_reason != FinishReason::None) {
                fr      = ev.finish_reason;
                metrics = ev.metrics;
                err     = ev.error_message;
                done    = true;
                cv.notify_all();
            }
        };
    }

    bool wait() {
        std::unique_lock<std::mutex> lk(mu);
        return cv.wait_for(lk, std::chrono::seconds(180), [&] { return done; });
    }
};

bool run_request(Engine& eng, const std::vector<int32_t>& prompt, const SamplingParams& sp, uint64_t id,
                 Collector* col) {
    GenerationRequest req;
    req.request_id    = id;
    req.prompt_tokens = prompt;
    req.sampling      = sp;
    const Status st   = eng.submit(req, col->cb());
    CHECK_OK(st);
    if (!st.ok()) return false;
    const bool ok = col->wait();
    CHECK(ok);
    return ok;
}

// =====================================================================================================================
// 1. G1 Golden Logit Parity (Bf16, Fp8, E32) & TP=2 bundle metadata sanity
// =====================================================================================================================
void test_golden_parity(const fs::path& fx, const std::vector<int32_t>& prompt_ids,
                        const std::vector<float>& golden_prefill, const std::vector<int32_t>& golden_decode) {
    std::printf("\n[1] G1 Golden Logit Parity (Bf16, Fp8, E32) & TP=2 packed bundle validation\n");

    // Verify packed TP=2 shards parse cleanly with expected bundle_tp_size / bundle_tp_rank
    for (uint32_t r = 0; r < 2u; ++r) {
        const fs::path p = fx / (r == 0u ? "tiny_tp2_r0.stator" : "tiny_tp2_r1.stator");
        BundleInfo     bi;
        CHECK_OK(peek_bundle_info(p.string(), &bi));
        CHECK(bi.family == ModelFamily::NemoChonk && bi.format_version == kFormatVersionV2);
        NcConfig c;
        CHECK_OK(parse_nc_config(bi, &c));
        CHECK(c.bundle_tp_size == 2u && c.bundle_tp_rank == r && c.has_mtp && c.mtp_depth == 3u);
    }

    uint64_t bytes_bf16 = 0, bytes_fp8 = 0, bytes_e32 = 0;
    const uint32_t P = static_cast<uint32_t>(prompt_ids.size());

    std::string fp_bf16;  // fingerprints must be salted by weight tier (AGENTS.md 3.6)
    std::string fp_fp8;

    // 1a. BF16 mode (strict FP64 golden gate + rollback flag checks)
    {
        ScopedEnv e_no_q("STATOR_NO_NC_TRUNK_QUANT", nullptr);
        ScopedEnv e_no_f("STATOR_NO_NC_TRUNK_FP8", nullptr);
        ScopedEnv e_mode("STATOR_NC_TRUNK_QUANT", "bf16");

        std::unique_ptr<NemoChonkEngine> eng;
        CHECK_OK(open_engine(make_cfg(fx / "tiny_tp1.stator", /*cuda_graphs=*/false), &eng));
        if (!eng) return;
        CHECK(eng->server_info().weight_tier == "bf16+mxfp4_g32");
        CHECK(!eng->report().trunk_fp8 && eng->report().trunk_quant_mode == 0u);
        bytes_bf16 = eng->report().weight_bytes;
        fp_bf16    = eng->server_info().system_fingerprint;

        const uint32_t V = eng->config().vocab_size;
        NcDebugOptions opts{};
        opts.new_tokens           = static_cast<uint32_t>(golden_decode.size());
        opts.keep_logits          = 1u;
        opts.record_prompt_logits = 1u;
        NcDebugResult res;
        CHECK_OK(eng->debug_generate(prompt_ids, opts, &res));

        CHECK(res.prompt_logits.size() == size_t(P) * V);
        CHECK(golden_prefill.size() == size_t(P) * V);

        const DiffStats ds = compare_logits(res.prompt_logits, golden_prefill);
        uint32_t top1_ok = 0u;
        for (uint32_t t = 0; t < P && (t + 1u) * V <= res.prompt_logits.size(); ++t) {
            if (argmax_row(&res.prompt_logits[size_t(t) * V], V) ==
                argmax_row(&golden_prefill[size_t(t) * V], V)) {
                ++top1_ok;
            }
        }
        std::printf("  [golden bf16] P=%u V=%u max_abs=%.4e rmse=%.4e cos=%.6f nonfinite=%u top1=%u/%u\n", P, V,
                    ds.max_abs, ds.rmse, ds.cosine, ds.nonfinite, top1_ok, P);
        CHECK(ds.nonfinite == 0u);
        CHECK(ds.max_abs < 2e-2f);
        CHECK(top1_ok == P);
        CHECK(res.tokens == golden_decode);
    }

    // 1b. Rollback flags STATOR_NO_NC_TRUNK_QUANT=1 and STATOR_NO_NC_TRUNK_FP8=1 both force Bf16
    for (const char* rb : {"STATOR_NO_NC_TRUNK_QUANT", "STATOR_NO_NC_TRUNK_FP8"}) {
        ScopedEnv e_m("STATOR_NC_TRUNK_QUANT", "e32");
        ScopedEnv e_rb(rb, "1");
        std::unique_ptr<NemoChonkEngine> eng;
        CHECK_OK(open_engine(make_cfg(fx / "tiny_tp1.stator", /*cuda_graphs=*/false), &eng));
        if (eng) {
            CHECK(eng->server_info().weight_tier == "bf16+mxfp4_g32");
            CHECK(!eng->report().trunk_fp8 && eng->report().trunk_quant_mode == 0u);
        }
    }

    // 1c. FP8 mode
    {
        ScopedEnv e_no_q("STATOR_NO_NC_TRUNK_QUANT", nullptr);
        ScopedEnv e_no_f("STATOR_NO_NC_TRUNK_FP8", nullptr);
        ScopedEnv e_mode("STATOR_NC_TRUNK_QUANT", "fp8");

        std::unique_ptr<NemoChonkEngine> eng;
        CHECK_OK(open_engine(make_cfg(fx / "tiny_tp1.stator", /*cuda_graphs=*/false), &eng));
        if (!eng) return;
        CHECK(eng->server_info().weight_tier == "fp8+mxfp4_g32");
        CHECK(eng->report().trunk_fp8 && eng->report().trunk_quant_mode == 1u);
        bytes_fp8 = eng->report().weight_bytes;
        fp_fp8    = eng->server_info().system_fingerprint;
        CHECK(bytes_fp8 < bytes_bf16);

        const uint32_t V = eng->config().vocab_size;
        NcDebugOptions opts{};
        opts.new_tokens           = static_cast<uint32_t>(golden_decode.size());
        opts.record_prompt_logits = 1u;
        NcDebugResult res;
        CHECK_OK(eng->debug_generate(prompt_ids, opts, &res));
        const DiffStats ds = compare_logits(res.prompt_logits, golden_prefill);
        uint32_t top1_ok = 0u;
        for (uint32_t t = 0; t < P && (t + 1u) * V <= res.prompt_logits.size(); ++t) {
            if (argmax_row(&res.prompt_logits[size_t(t) * V], V) ==
                argmax_row(&golden_prefill[size_t(t) * V], V)) {
                ++top1_ok;
            }
        }
        std::printf("  [golden fp8]  P=%u V=%u max_abs=%.4e rmse=%.4e cos=%.6f nonfinite=%u top1=%u/%u\n", P, V,
                    ds.max_abs, ds.rmse, ds.cosine, ds.nonfinite, top1_ok, P);
        CHECK(ds.nonfinite == 0u);
        CHECK(ds.rmse < 0.25f && ds.max_abs < 1.0f && ds.cosine > 0.95);
    }

    // 1d. Default E32 mode (STATOR_NC_TRUNK_QUANT unset -> E32!)
    {
        ScopedEnv e_no_q("STATOR_NO_NC_TRUNK_QUANT", nullptr);
        ScopedEnv e_no_f("STATOR_NO_NC_TRUNK_FP8", nullptr);
        ScopedEnv e_mode("STATOR_NC_TRUNK_QUANT", nullptr);

        std::unique_ptr<NemoChonkEngine> eng;
        CHECK_OK(open_engine(make_cfg(fx / "tiny_tp1.stator", /*cuda_graphs=*/false), &eng));
        if (!eng) return;
        CHECK(eng->server_info().weight_tier == "e32+mxfp4_g32");
        CHECK(eng->report().trunk_fp8 && eng->report().trunk_quant_mode == 2u);
        bytes_e32 = eng->report().weight_bytes;
        CHECK(eng->server_info().system_fingerprint != fp_bf16);
        CHECK(eng->server_info().system_fingerprint != fp_fp8);
        CHECK(fp_bf16 != fp_fp8);
        CHECK(bytes_e32 < bytes_fp8);

        const uint32_t V = eng->config().vocab_size;
        NcDebugOptions opts{};
        opts.new_tokens           = static_cast<uint32_t>(golden_decode.size());
        opts.record_prompt_logits = 1u;
        NcDebugResult res;
        CHECK_OK(eng->debug_generate(prompt_ids, opts, &res));
        const DiffStats ds = compare_logits(res.prompt_logits, golden_prefill);
        uint32_t top1_ok = 0u;
        for (uint32_t t = 0; t < P && (t + 1u) * V <= res.prompt_logits.size(); ++t) {
            if (argmax_row(&res.prompt_logits[size_t(t) * V], V) ==
                argmax_row(&golden_prefill[size_t(t) * V], V)) {
                ++top1_ok;
            }
        }
        std::printf("  [golden e32]  P=%u V=%u max_abs=%.4e rmse=%.4e cos=%.6f nonfinite=%u top1=%u/%u "
                    "bytes=(bf16:%llu fp8:%llu e32:%llu)\n",
                    P, V, ds.max_abs, ds.rmse, ds.cosine, ds.nonfinite, top1_ok, P,
                    static_cast<unsigned long long>(bytes_bf16), static_cast<unsigned long long>(bytes_fp8),
                    static_cast<unsigned long long>(bytes_e32));
        CHECK(ds.nonfinite == 0u);
        CHECK(ds.rmse < 0.50f && ds.max_abs < 2.0f && ds.cosine > 0.93);
    }
}

// =====================================================================================================================
// 2. Prefill (chunk=4 & chunk=24 > kNcGemvMaxRows) == Token-by-Token Decode across Bf16 / Fp8 / E32
// =====================================================================================================================
void test_prefill_vs_token_by_token(const fs::path& fx, const std::vector<int32_t>& prompt_ids) {
    std::printf("\n[2] Prefill (chunk=4 & chunk=24 dequant-GEMM) == Token-by-Token Decode (Bf16, Fp8, E32)\n");
    for (const char* mode : {"bf16", "fp8", "e32"}) {
        ScopedEnv e_no_q("STATOR_NO_NC_TRUNK_QUANT", nullptr);
        ScopedEnv e_no_f("STATOR_NO_NC_TRUNK_FP8", nullptr);
        ScopedEnv e_mode("STATOR_NC_TRUNK_QUANT", mode);

        std::unique_ptr<NemoChonkEngine> eng;
        CHECK_OK(open_engine(make_cfg(fx / "tiny_tp1.stator", /*cuda_graphs=*/false), &eng));
        if (!eng) return;

        NcDebugOptions o_tok{};
        o_tok.token_by_token       = 1u;
        o_tok.new_tokens           = 8u;
        o_tok.record_prompt_logits = 1u;
        NcDebugResult r_tok;
        CHECK_OK(eng->debug_generate(prompt_ids, o_tok, &r_tok));

        for (uint32_t chunk : {4u, 24u}) {
            NcDebugOptions o_chunk{};
            o_chunk.prefill_chunk        = chunk;
            o_chunk.new_tokens           = 8u;
            o_chunk.record_prompt_logits = 1u;
            NcDebugResult r_chunk;
            CHECK_OK(eng->debug_generate(prompt_ids, o_chunk, &r_chunk));

            CHECK(r_chunk.prompt_logits.size() == r_tok.prompt_logits.size());
            const DiffStats ds = compare_logits(r_chunk.prompt_logits, r_tok.prompt_logits);
            const uint32_t  V  = eng->config().vocab_size;
            const uint32_t  P  = static_cast<uint32_t>(prompt_ids.size());
            uint32_t        hi_rows = 0u;
            for (uint32_t t = 0; t < P; ++t) {
                float rmax = 0.0f;
                for (uint32_t v = 0; v < V; ++v) {
                    const float d = std::abs(r_chunk.prompt_logits[size_t(t) * V + v] -
                                             r_tok.prompt_logits[size_t(t) * V + v]);
                    if (d > rmax) rmax = d;
                }
                if (rmax > 3e-2f) ++hi_rows;
            }
            std::printf("  [%s chunk=%2u vs 1-by-1] max_abs=%.4e rmse=%.4e cos=%.6f hi_rows=%u/%u nonfinite=%u tokens_match=%s\n",
                        mode, chunk, ds.max_abs, ds.rmse, ds.cosine, hi_rows, P, ds.nonfinite,
                        r_chunk.tokens == r_tok.tokens ? "YES" : "NO");
            CHECK(ds.nonfinite == 0u);
            if (chunk == 4u) {
                CHECK(ds.max_abs == 0.0f);
                CHECK(r_chunk.tokens == r_tok.tokens);
            } else if (std::strcmp(mode, "bf16") == 0) {
                CHECK(ds.max_abs < 3e-2f);
            } else {
                // M > 16 prefill uses BF16-dequantized weights + cuBLASLt vs FP32 dequant in decode GEMV, so
                // a single token near a MoE router tie can shift while overall cosine remains > 0.995.
                CHECK(ds.cosine > 0.995 && ds.rmse < 0.10f);
                CHECK(r_chunk.tokens == r_tok.tokens);
            }
        }
    }
}

// =====================================================================================================================
// 3. CUDA Graph == Eager (0-bit identical) in Bf16 and E32
// =====================================================================================================================
void test_cuda_graph_vs_eager(const fs::path& fx, const std::vector<int32_t>& prompt_ids) {
    std::printf("\n[3] CUDA Graph == Eager (0-bit identical, Bf16 & E32)\n");
    for (const char* mode : {"bf16", "e32"}) {
        ScopedEnv e_no_q("STATOR_NO_NC_TRUNK_QUANT", nullptr);
        ScopedEnv e_no_f("STATOR_NO_NC_TRUNK_FP8", nullptr);
        ScopedEnv e_mode("STATOR_NC_TRUNK_QUANT", mode);

        std::unique_ptr<NemoChonkEngine> eng_g, eng_e;
        CHECK_OK(open_engine(make_cfg(fx / "tiny_tp1.stator", /*cuda_graphs=*/true), &eng_g));
        CHECK_OK(open_engine(make_cfg(fx / "tiny_tp1.stator", /*cuda_graphs=*/false), &eng_e));
        if (!eng_g || !eng_e) return;

        const bool env_no_graphs =
            (std::getenv("STATOR_NO_NC_CUDA_GRAPHS") != nullptr &&
             std::strcmp(std::getenv("STATOR_NO_NC_CUDA_GRAPHS"), "1") == 0);
        CHECK(eng_g->server_info().cuda_graphs_on == !env_no_graphs);
        CHECK(!eng_e->server_info().cuda_graphs_on);

        NcDebugOptions opts{};
        opts.new_tokens  = 8u;
        opts.keep_logits = 1u;
        NcDebugResult rg, re;
        CHECK_OK(eng_g->debug_generate(prompt_ids, opts, &rg));
        CHECK_OK(eng_e->debug_generate(prompt_ids, opts, &re));

        const size_t bd = bit_diff(rg.first_logits, re.first_logits);
        std::printf("  [%s graph vs eager] cuda_graphs_on=(%d,%d) tokens_match=%s first_logits_bit_diff=%zu\n", mode,
                    int(eng_g->server_info().cuda_graphs_on), int(eng_e->server_info().cuda_graphs_on),
                    rg.tokens == re.tokens ? "YES" : "NO", bd);
        CHECK(rg.tokens == re.tokens);
        CHECK(!rg.first_logits.empty() && bd == 0u);
    }
}

// =====================================================================================================================
// 4. G1 T=0 Speculative MTP Parity, Fused MTP CUDA Graph == Eager, and STATOR_NO_NC_MTP_CHAIN == Chained
// =====================================================================================================================
void test_mtp_spec_parity(const fs::path& fx, const std::vector<int32_t>& prompt_ids) {
    std::printf("\n[4] G1 T=0 MTP Parity (Bf16, Fp8, E32) + Fused MTP Graph & MTP Chain Rollback\n");
    for (const char* mode : {"bf16", "fp8", "e32"}) {
        ScopedEnv e_no_q("STATOR_NO_NC_TRUNK_QUANT", nullptr);
        ScopedEnv e_no_f("STATOR_NO_NC_TRUNK_FP8", nullptr);
        ScopedEnv e_no_mg("STATOR_NO_NC_MTP_GRAPH", nullptr);
        ScopedEnv e_no_mc("STATOR_NO_NC_MTP_CHAIN", nullptr);
        ScopedEnv e_mode("STATOR_NC_TRUNK_QUANT", mode);

        std::unique_ptr<NemoChonkEngine> off, on_graph;
        CHECK_OK(open_engine(make_cfg(fx / "tiny_tp1.stator", /*cuda_graphs=*/true, SpecMode::Off, 0u), &off));
        CHECK_OK(open_engine(make_cfg(fx / "tiny_tp1.stator", /*cuda_graphs=*/true, SpecMode::Mtp, 3u), &on_graph));
        if (!off || !on_graph) return;

        NcDebugOptions o_off{};
        o_off.new_tokens = 12u;
        o_off.use_spec   = 0u;
        NcDebugResult r_off;
        CHECK_OK(off->debug_generate(prompt_ids, o_off, &r_off));

        NcDebugOptions o_on{};
        o_on.new_tokens = 12u;
        o_on.use_spec   = 1u;
        NcDebugResult r_graph;
        CHECK_OK(on_graph->debug_generate(prompt_ids, o_on, &r_graph));
        const NcEngineReport rep_graph = on_graph->report();

        std::printf("  [T=0 MTP %s] tokens_match=%s drafts=%llu draft_tokens=%llu accepted=%llu graphs=%llu/%llu\n",
                    mode, r_off.tokens == r_graph.tokens ? "YES" : "NO",
                    static_cast<unsigned long long>(r_graph.spec_drafts),
                    static_cast<unsigned long long>(r_graph.spec_draft_tokens),
                    static_cast<unsigned long long>(r_graph.spec_accepted),
                    static_cast<unsigned long long>(rep_graph.graph_captures),
                    static_cast<unsigned long long>(rep_graph.graph_launches));
        CHECK(r_off.tokens.size() == 12u && r_off.tokens == r_graph.tokens);
        CHECK(r_graph.spec_drafts > 0u && r_graph.spec_draft_tokens > 0u);

        // Fused MTP CUDA Graph == Eager (STATOR_NO_NC_MTP_GRAPH=1) 0-bit identical
        {
            ScopedEnv e_eager("STATOR_NO_NC_MTP_GRAPH", "1");
            std::unique_ptr<NemoChonkEngine> on_eager;
            CHECK_OK(open_engine(make_cfg(fx / "tiny_tp1.stator", /*cuda_graphs=*/true, SpecMode::Mtp, 3u), &on_eager));
            if (on_eager) {
                NcDebugResult r_eager;
                CHECK_OK(on_eager->debug_generate(prompt_ids, o_on, &r_eager));
                const NcEngineReport rep_eager = on_eager->report();
                std::printf("  [MTP graph vs eager %s] tokens_match=%s drafts=(%llu,%llu) accepted=(%llu,%llu) "
                            "captures=(%llu,%llu)\n",
                            mode, r_graph.tokens == r_eager.tokens ? "YES" : "NO",
                            static_cast<unsigned long long>(r_graph.spec_drafts),
                            static_cast<unsigned long long>(r_eager.spec_drafts),
                            static_cast<unsigned long long>(r_graph.spec_accepted),
                            static_cast<unsigned long long>(r_eager.spec_accepted),
                            static_cast<unsigned long long>(rep_graph.graph_captures),
                            static_cast<unsigned long long>(rep_eager.graph_captures));
                CHECK(r_graph.tokens == r_eager.tokens);
                CHECK(r_graph.spec_drafts == r_eager.spec_drafts);
                CHECK(r_graph.spec_draft_tokens == r_eager.spec_draft_tokens);
                CHECK(r_graph.spec_accepted == r_eager.spec_accepted);
                if (rep_graph.cuda_graphs_on) {
                    CHECK(rep_graph.graph_captures > rep_eager.graph_captures);
                }
            }
        }

        // STATOR_NO_NC_MTP_CHAIN=1 == chained 0-bit identical
        {
            ScopedEnv e_nochain("STATOR_NO_NC_MTP_CHAIN", "1");
            std::unique_ptr<NemoChonkEngine> on_nochain;
            CHECK_OK(
                open_engine(make_cfg(fx / "tiny_tp1.stator", /*cuda_graphs=*/true, SpecMode::Mtp, 3u), &on_nochain));
            if (on_nochain) {
                NcDebugResult r_nc;
                CHECK_OK(on_nochain->debug_generate(prompt_ids, o_on, &r_nc));
                std::printf("  [MTP no-chain %s] tokens_match=%s drafts=(%llu,%llu) accepted=(%llu,%llu)\n", mode,
                            r_graph.tokens == r_nc.tokens ? "YES" : "NO",
                            static_cast<unsigned long long>(r_graph.spec_drafts),
                            static_cast<unsigned long long>(r_nc.spec_drafts),
                            static_cast<unsigned long long>(r_graph.spec_accepted),
                            static_cast<unsigned long long>(r_nc.spec_accepted));
                CHECK(r_graph.tokens == r_nc.tokens);
                CHECK(r_graph.spec_drafts == r_nc.spec_drafts);
                CHECK(r_graph.spec_draft_tokens == r_nc.spec_draft_tokens);
                CHECK(r_graph.spec_accepted == r_nc.spec_accepted);
            }
        }
    }
}

// =====================================================================================================================
// 5. TP=1 & TP=2 Loopback Parity in E32 and Fp8 (incl. TP=2 MTP Graph & Chain Rollback)
// =====================================================================================================================
Status run_tp2_loopback_debug(const fs::path& fx, uint16_t port, bool cuda_graphs, SpecMode spec, uint32_t draft_k,
                              const std::vector<int32_t>& prompt_ids, const NcDebugOptions& opts, NcDebugResult* out,
                              std::string* out_tier = nullptr) {
    EngineConfig c0 = make_cfg(fx / "tiny_tp2_r0.stator", cuda_graphs, spec, draft_k);
    EngineConfig c1 = make_cfg(fx / "tiny_tp2_r1.stator", cuda_graphs, spec, draft_k);
    c0.tp_size = 2u; c0.tp_rank = 0u; c0.tp_loopback = true; c0.tp_master_addr = "127.0.0.1"; c0.tp_master_port = port;
    c1.tp_size = 2u; c1.tp_rank = 1u; c1.tp_loopback = true; c1.tp_master_addr = "127.0.0.1"; c1.tp_master_port = port;

    std::unique_ptr<NemoChonkEngine> e0, e1;
    Status s0 = Status::Ok(), s1 = Status::Ok();
    std::thread t1([&] { s1 = open_engine(c1, &e1); });
    s0 = open_engine(c0, &e0);
    t1.join();
    if (!s0.ok()) return s0;
    if (!s1.ok()) return s1;

    Status st = e0->start();
    if (st.ok()) st = e1->start();
    if (st.ok()) {
        if (out_tier) *out_tier = e0->server_info().weight_tier;
        st = e0->debug_generate(prompt_ids, opts, out);
    }
    e0->stop();
    e1->stop();
    return st;
}

void test_tp2_loopback_quant_parity(const fs::path& fx, const std::vector<int32_t>& prompt_ids) {
    std::printf("\n[5] TP=1 & TP=2 Loopback Parity (E32 & Fp8 + TP=2 MTP Graph/Chain)\n");
    uint16_t next_port = 29710u;

    for (const char* mode : {"e32", "fp8"}) {
        ScopedEnv e_no_q("STATOR_NO_NC_TRUNK_QUANT", nullptr);
        ScopedEnv e_no_f("STATOR_NO_NC_TRUNK_FP8", nullptr);
        ScopedEnv e_no_mg("STATOR_NO_NC_MTP_GRAPH", nullptr);
        ScopedEnv e_no_mc("STATOR_NO_NC_MTP_CHAIN", nullptr);
        ScopedEnv e_mode("STATOR_NC_TRUNK_QUANT", mode);

        std::unique_ptr<NemoChonkEngine> eng1;
        CHECK_OK(open_engine(make_cfg(fx / "tiny_tp1.stator", /*cuda_graphs=*/true), &eng1));
        if (!eng1) return;

        NcDebugOptions o_cmp{};
        o_cmp.new_tokens           = 8u;
        o_cmp.keep_logits          = 1u;
        o_cmp.record_prompt_logits = 1u;
        NcDebugResult r1, r2;
        CHECK_OK(eng1->debug_generate(prompt_ids, o_cmp, &r1));

        std::string tier2;
        CHECK_OK(run_tp2_loopback_debug(fx, next_port++, /*cuda_graphs=*/true, SpecMode::Off, 0u, prompt_ids, o_cmp,
                                        &r2, &tier2));
        CHECK(tier2 == eng1->server_info().weight_tier);

        const DiffStats ds = compare_logits(r2.prompt_logits, r1.prompt_logits);
        std::printf("  [TP1 vs TP2 %s] tier=%s max_abs=%.4e rmse=%.4e cos=%.6f nonfinite=%u\n", mode, tier2.c_str(),
                    ds.max_abs, ds.rmse, ds.cosine, ds.nonfinite);
        CHECK(ds.nonfinite == 0u);
        if (std::strcmp(mode, "e32") == 0) {
            // INT4-g32 groups of 32 align identically across ColSplit TP shards.
            CHECK(ds.max_abs < 0.25f && ds.cosine > 0.999);
        } else {
            // Per-row FP8 computes separate amax per ColSplit half-row, so rounding differs slightly across TP=1/2.
            CHECK(ds.rmse < 0.15f && ds.cosine > 0.99);
        }
    }

    // TP=2 loopback E32: spec=off == spec=mtp == MTP-eager == MTP-nochain (0-bit identical tokens!)
    {
        ScopedEnv e_no_q("STATOR_NO_NC_TRUNK_QUANT", nullptr);
        ScopedEnv e_no_f("STATOR_NO_NC_TRUNK_FP8", nullptr);
        ScopedEnv e_no_mg("STATOR_NO_NC_MTP_GRAPH", nullptr);
        ScopedEnv e_no_mc("STATOR_NO_NC_MTP_CHAIN", nullptr);
        ScopedEnv e_mode("STATOR_NC_TRUNK_QUANT", "e32");

        NcDebugOptions o_off{};
        o_off.new_tokens = 10u;
        o_off.use_spec   = 0u;
        NcDebugOptions o_on{};
        o_on.new_tokens = 10u;
        o_on.use_spec   = 1u;

        NcDebugResult r_off, r_mtp_g, r_mtp_e, r_mtp_nc;
        CHECK_OK(run_tp2_loopback_debug(fx, next_port++, true, SpecMode::Off, 0u, prompt_ids, o_off, &r_off));
        CHECK_OK(run_tp2_loopback_debug(fx, next_port++, true, SpecMode::Mtp, 3u, prompt_ids, o_on, &r_mtp_g));
        {
            ScopedEnv e_eager("STATOR_NO_NC_MTP_GRAPH", "1");
            CHECK_OK(run_tp2_loopback_debug(fx, next_port++, true, SpecMode::Mtp, 3u, prompt_ids, o_on, &r_mtp_e));
        }
        {
            ScopedEnv e_nc("STATOR_NO_NC_MTP_CHAIN", "1");
            CHECK_OK(run_tp2_loopback_debug(fx, next_port++, true, SpecMode::Mtp, 3u, prompt_ids, o_on, &r_mtp_nc));
        }
        std::printf("  [TP2 E32 MTP] off==graph:%s graph==eager:%s graph==nochain:%s drafts=%llu\n",
                    r_off.tokens == r_mtp_g.tokens ? "YES" : "NO",
                    r_mtp_g.tokens == r_mtp_e.tokens ? "YES" : "NO",
                    r_mtp_g.tokens == r_mtp_nc.tokens ? "YES" : "NO",
                    static_cast<unsigned long long>(r_mtp_g.spec_drafts));
        CHECK(r_off.tokens.size() == 10u && r_off.tokens == r_mtp_g.tokens);
        CHECK(r_mtp_g.tokens == r_mtp_e.tokens);
        CHECK(r_mtp_g.tokens == r_mtp_nc.tokens);
        CHECK(r_mtp_g.spec_drafts > 0u && r_mtp_g.spec_drafts == r_mtp_e.spec_drafts &&
              r_mtp_g.spec_drafts == r_mtp_nc.spec_drafts);
    }
}

// =====================================================================================================================
// 6. Engine Serving Contract (default E32 mode)
// =====================================================================================================================
void test_serving_contract(const fs::path& fx, const std::vector<int32_t>& prompt_ids) {
    std::printf("\n[6] Engine Serving Contract (default E32: start, submit greedy/T>0, logprobs, slots, metrics, stop)\n");
    ScopedEnv e_no_q("STATOR_NO_NC_TRUNK_QUANT", nullptr);
    ScopedEnv e_no_f("STATOR_NO_NC_TRUNK_FP8", nullptr);
    ScopedEnv e_mode("STATOR_NC_TRUNK_QUANT", nullptr);

    const EngineConfig               cfg = make_cfg(fx / "tiny_tp1.stator", /*cuda_graphs=*/true, SpecMode::Off, 0u);
    std::unique_ptr<NemoChonkEngine> eng;
    CHECK_OK(open_engine(cfg, &eng));
    if (!eng) return;

    const uint32_t V = eng->config().vocab_size;

    // Debug reference for greedy submit + prompt_logprobs comparison
    NcDebugOptions dg{};
    dg.new_tokens           = 8u;
    dg.record_prompt_logits = 1u;
    NcDebugResult ref_g;
    CHECK_OK(eng->debug_generate(prompt_ids, dg, &ref_g));

    CHECK_OK(eng->start());
    CHECK(eng->is_ready());

    // 6a. submit() greedy
    SamplingParams greedy;
    greedy.temperature = 0.0f;
    greedy.max_tokens  = 8u;
    greedy.ignore_eos  = true;
    Collector c_greedy;
    run_request(*eng, prompt_ids, greedy, 1u, &c_greedy);
    std::printf("  [submit greedy] len=%zu finish=%d match_debug=%s\n", c_greedy.toks.size(), int(c_greedy.fr),
                c_greedy.toks == ref_g.tokens ? "YES" : "NO");
    CHECK(c_greedy.fr == FinishReason::Length);
    CHECK(c_greedy.toks.size() == 8u && c_greedy.toks == ref_g.tokens);
    CHECK(c_greedy.metrics.prompt_tokens == prompt_ids.size());
    CHECK(c_greedy.metrics.completion_tokens == 8u);

    // 6b. submit() T > 0 seeded reproducibility
    SamplingParams sp;
    sp.temperature = 0.8f;
    sp.top_p       = 0.9f;
    sp.seed        = 12345u;
    sp.has_seed    = true;
    sp.max_tokens  = 10u;
    sp.ignore_eos  = true;
    Collector s1, s2;
    run_request(*eng, prompt_ids, sp, 2u, &s1);
    run_request(*eng, prompt_ids, sp, 3u, &s2);
    bool range_ok = true;
    for (int32_t tok : s1.toks) range_ok = range_ok && (tok >= 0 && tok < int32_t(V));
    std::printf("  [submit T>0]    len=%zu seeded_identical=%s range_ok=%d\n", s1.toks.size(),
                s1.toks == s2.toks ? "YES" : "NO", int(range_ok));
    CHECK(s1.fr == FinishReason::Length && s1.toks.size() == 10u);
    CHECK(s1.toks == s2.toks && range_ok);

    // 6c. eval_prompt_logprobs() (exercises quantized lm_head strip GEMV for P=24 > 16!)
    PromptLogprobsResult lp;
    CHECK_OK(eng->eval_prompt_logprobs(prompt_ids, 5u, &lp));
    CHECK(lp.rows.size() == prompt_ids.size() && lp.rows[0].empty());
    uint32_t lp_well_formed = 0u, lp_top1 = 0u;
    for (size_t j = 1u; j < lp.rows.size(); ++j) {
        const auto& row = lp.rows[j];
        if (row.size() >= 5u && row[0].rank == 1) ++lp_well_formed;
        if (!row.empty() && ref_g.prompt_logits.size() == prompt_ids.size() * V) {
            const float*  g_row = &ref_g.prompt_logits[(j - 1u) * V];
            const int32_t want  = argmax_row(g_row, V);
            if (row[0].token_id == want || (g_row[want] - g_row[row[0].token_id] < 2e-2f)) ++lp_top1;
        }
    }
    std::printf("  [logprobs]      rows=%zu well_formed=%u top1=%u/%zu eval_ms=%.1f\n", lp.rows.size(), lp_well_formed,
                lp_top1, lp.rows.size() - 1u, lp.eval_ms);
    CHECK(lp_well_formed == prompt_ids.size() - 1u);
    CHECK(lp_top1 == prompt_ids.size() - 1u);

    // 6d. slots_status(), metrics_snapshot(), server_info()
    const auto slots = eng->slots_status();
    CHECK(slots.size() == cfg.max_num_seqs);
    bool all_idle = true;
    for (const auto& s : slots) all_idle = all_idle && !s.is_processing;
    CHECK(all_idle);

    const PrometheusSnapshot m = eng->metrics_snapshot();
    CHECK(m.requests_running == 0u);
    CHECK(!m.spec_enabled && m.spec_draft_tokens_total == 0u);
    CHECK(m.generation_tokens_total >= 8u + 10u + 10u);
    CHECK(m.prompt_tokens_total >= prompt_ids.size() * 3u);

    const ServerInfo si = eng->server_info();
    CHECK(si.model_family == "nemochonk");
    CHECK(si.weight_tier == "e32+mxfp4_g32");
    CHECK(si.bundle_format_version == kFormatVersionV2);
    CHECK(si.spec_mode == "off");
    CHECK(si.tp_size == 1u);

    eng->stop();
    CHECK(!eng->is_ready());
}

// =====================================================================================================================
// 7. Continuous Batching (C=4 concurrent submit, dynamic 4->3->2->1 shrink + MTP parity vs STATOR_NO_NC_CONT_BATCH=1)
// =====================================================================================================================
void test_continuous_batching(const fs::path& fx, const std::vector<int32_t>& prompt_ids) {
    std::printf("\n[7] Continuous Batching (C=4 TP=1 + TP=2 loopback: 0-bit parity vs serial STATOR_NO_NC_CONT_BATCH=1)\n");
    ScopedEnv e_no_q("STATOR_NO_NC_TRUNK_QUANT", nullptr);
    ScopedEnv e_no_f("STATOR_NO_NC_TRUNK_FP8", nullptr);
    ScopedEnv e_mode("STATOR_NC_TRUNK_QUANT", "e32");

    std::vector<std::vector<int32_t>> prompts(4);
    prompts[0].assign(prompt_ids.begin(), prompt_ids.begin() + std::min<size_t>(12u, prompt_ids.size()));
    prompts[1].assign(prompt_ids.begin(), prompt_ids.begin() + std::min<size_t>(18u, prompt_ids.size()));
    prompts[2] = prompt_ids;
    prompts[3].assign(prompt_ids.begin() + 2, prompt_ids.begin() + std::min<size_t>(11u, prompt_ids.size()));
    const uint32_t max_toks[4] = {6u, 10u, 8u, 12u};

    auto run_concurrent4 = [&](NemoChonkEngine& eng, std::vector<std::vector<int32_t>>* out_toks) {
        out_toks->assign(4, {});
        std::array<Collector, 4> cols;
        for (size_t i = 0; i < 4; ++i) {
            GenerationRequest req;
            req.request_id           = 100u + i;
            req.prompt_tokens        = prompts[i];
            req.sampling.temperature = 0.0f;
            req.sampling.max_tokens  = max_toks[i];
            req.sampling.ignore_eos  = true;
            CHECK_OK(eng.submit(req, cols[i].cb()));
        }
        for (size_t i = 0; i < 4; ++i) {
            CHECK(cols[i].wait());
            CHECK(cols[i].fr == FinishReason::Length);
            CHECK(cols[i].toks.size() == max_toks[i]);
            (*out_toks)[i] = cols[i].toks;
        }
    };

    // 7a. TP=1: strict_rows_exact=true guarantees 0-bit parity between cb_prefill_batch + CB decode and serial
    // across prompts that would otherwise straddle the M<=16 GEMV vs M>16 cuBLASLt prefill threshold.
    std::vector<std::vector<int32_t>> ref_tp1, cb_tp1;
    {
        ScopedEnv                        e_ser("STATOR_NO_NC_CONT_BATCH", "1");
        EngineConfig                     cfg = make_cfg(fx / "tiny_tp1.stator", /*cuda_graphs=*/true, SpecMode::Mtp, 3u);
        cfg.strict_rows_exact                = true;
        std::unique_ptr<NemoChonkEngine> eng;
        CHECK_OK(open_engine(cfg, &eng));
        if (eng) {
            CHECK_OK(eng->start());
            run_concurrent4(*eng, &ref_tp1);
            eng->stop();
        }
    }
    {
        ScopedEnv                        e_cb("STATOR_NO_NC_CONT_BATCH", nullptr);
        EngineConfig                     cfg = make_cfg(fx / "tiny_tp1.stator", /*cuda_graphs=*/true, SpecMode::Mtp, 3u);
        cfg.strict_rows_exact                = true;
        std::unique_ptr<NemoChonkEngine> eng;
        CHECK_OK(open_engine(cfg, &eng));
        if (eng) {
            CHECK_OK(eng->start());
            // Single-sequence MTP request must immediately drop requests_running to 0 on completion.
            {
                SamplingParams sp;
                sp.temperature = 0.0f;
                sp.max_tokens  = 8u;
                sp.ignore_eos  = true;
                Collector c1;
                run_request(*eng, prompts[0], sp, 99u, &c1);
                CHECK(c1.toks.size() == 8u);
                CHECK(c1.metrics.spec_steps > 0u);
                CHECK(c1.metrics.spec_proposed > 0u);
                CHECK(c1.metrics.spec_accepted <= c1.metrics.spec_proposed);
                const auto m1 = eng->metrics_snapshot();
                CHECK(m1.requests_running == 0u);
                CHECK(m1.spec_drafts_total == c1.metrics.spec_steps);
                CHECK(m1.spec_draft_tokens_total == c1.metrics.spec_proposed);
                CHECK(m1.spec_accepted_total == c1.metrics.spec_accepted);
            }
            run_concurrent4(*eng, &cb_tp1);
            CHECK(eng->metrics_snapshot().requests_running == 0u);
            const auto slots = eng->slots_status();
            bool       idle  = true;
            for (const auto& s : slots) idle = idle && !s.is_processing;
            CHECK(idle);
            eng->stop();
        }
    }
    bool tp1_match = (ref_tp1.size() == 4u && cb_tp1.size() == 4u);
    for (size_t i = 0; i < 4 && tp1_match; ++i) tp1_match = tp1_match && (ref_tp1[i] == cb_tp1[i]);
    std::printf("  [TP1 C=4 CB vs serial] 4/4 exact_match=%s\n", tp1_match ? "YES" : "NO");
    CHECK(tp1_match);

    // 7b. TP=2 loopback continuous batching C=4 vs serial TP=2 loopback (exercises TpCmdKind::CbAdmitBatch!)
    auto run_tp2_c4 = [&](uint16_t port, std::vector<std::vector<int32_t>>* out_toks) {
        EngineConfig c0       = make_cfg(fx / "tiny_tp2_r0.stator", /*cuda_graphs=*/true, SpecMode::Mtp, 3u);
        EngineConfig c1       = make_cfg(fx / "tiny_tp2_r1.stator", /*cuda_graphs=*/true, SpecMode::Mtp, 3u);
        c0.strict_rows_exact  = true;
        c1.strict_rows_exact  = true;
        c0.tp_size        = 2u;
        c0.tp_rank        = 0u;
        c0.tp_loopback    = true;
        c0.tp_master_addr = "127.0.0.1";
        c0.tp_master_port = port;
        c1.tp_size        = 2u;
        c1.tp_rank        = 1u;
        c1.tp_loopback    = true;
        c1.tp_master_addr = "127.0.0.1";
        c1.tp_master_port = port;

        std::unique_ptr<NemoChonkEngine> e0, e1;
        Status                           s0 = Status::Ok(), s1 = Status::Ok();
        std::thread                      t1([&] { s1 = open_engine(c1, &e1); });
        s0 = open_engine(c0, &e0);
        t1.join();
        CHECK_OK(s0);
        CHECK_OK(s1);
        if (!e0 || !e1) return;

        Status st0 = e0->start();
        Status st1 = st0.ok() ? e1->start() : Status::Ok();
        CHECK_OK(st0);
        CHECK_OK(st1);
        if (st0.ok() && st1.ok()) run_concurrent4(*e0, out_toks);
        e0->stop();
        e1->stop();
    };

    std::vector<std::vector<int32_t>> ref_tp2, cb_tp2;
    {
        ScopedEnv e_ser("STATOR_NO_NC_CONT_BATCH", "1");
        run_tp2_c4(29681u, &ref_tp2);
    }
    {
        ScopedEnv e_cb("STATOR_NO_NC_CONT_BATCH", nullptr);
        run_tp2_c4(29682u, &cb_tp2);
    }
    bool tp2_match = (ref_tp2.size() == 4u && cb_tp2.size() == 4u);
    for (size_t i = 0; i < 4 && tp2_match; ++i) tp2_match = tp2_match && (ref_tp2[i] == cb_tp2[i]);
    std::printf("  [TP2 C=4 CB vs serial] 4/4 exact_match=%s\n", tp2_match ? "YES" : "NO");
    CHECK(tp2_match);
}

// =====================================================================================================================
// 8. RecurrentPrefixCache (L1 RAM + L2 SSD + >=1024 system-prompt pin + MTP) & T > 0 SampledWindow MTP
// =====================================================================================================================
void test_prefix_cache_and_sampled_mtp(const fs::path& fx, const std::vector<int32_t>& prompt_ids) {
    std::printf("\n[8] RecurrentPrefixCache (L1 RAM + L2 SSD + >=1024 system-prompt pin) & T > 0 SampledWindow MTP\n");
    ScopedEnv e_no_q("STATOR_NO_NC_TRUNK_QUANT", nullptr);
    ScopedEnv e_no_f("STATOR_NO_NC_TRUNK_FP8", nullptr);
    ScopedEnv e_mode("STATOR_NC_TRUNK_QUANT", nullptr);

    // 8a. Prefix cache 0-bit parity (cold miss -> L1 RAM hit -> engine restart L2 SSD hit) with MTP3 enabled
    const fs::path ssd_dir = fx / "nc_ssd_cache_test";
    const fs::path tok_dir = fx / "nc_sys_tok_test";
    std::error_code ec;
    fs::remove_all(ssd_dir, ec);
    fs::remove_all(tok_dir, ec);
    fs::create_directories(tok_dir, ec);
    {
        std::ofstream tf(tok_dir / "tekken.json", std::ios::binary);
        tf << "{\"config\":{\"pattern\":\".\",\"default_num_special_tokens\":20,\"default_vocab_size\":256,"
              "\"version\":\"v15\"},\"vocab\":[{\"rank\":0,\"token_bytes\":\"YQ==\"}],"
              "\"special_tokens\":[{\"rank\":0,\"token_str\":\"<unk>\",\"is_control\":true},"
              "{\"rank\":1,\"token_str\":\"<s>\",\"is_control\":true},"
              "{\"rank\":2,\"token_str\":\"</s>\",\"is_control\":true},"
              "{\"rank\":3,\"token_str\":\"[INST]\",\"is_control\":true},"
              "{\"rank\":4,\"token_str\":\"[/INST]\",\"is_control\":true},"
              "{\"rank\":5,\"token_str\":\"[AVAILABLE_TOOLS]\",\"is_control\":true},"
              "{\"rank\":6,\"token_str\":\"[/AVAILABLE_TOOLS]\",\"is_control\":true},"
              "{\"rank\":17,\"token_str\":\"[SYSTEM_PROMPT]\",\"is_control\":true},"
              "{\"rank\":18,\"token_str\":\"[/SYSTEM_PROMPT]\",\"is_control\":true}]}";
    }
    struct TempCleanup {
        fs::path a, b, p1, p20, p21;
        ~TempCleanup() {
            std::error_code e;
            fs::remove_all(a, e);
            fs::remove_all(b, e);
            fs::remove(p1, e);
            fs::remove(p20, e);
            fs::remove(p21, e);
        }
    } cleanup{ssd_dir, tok_dir, fx / "peaked_tp1.stator", fx / "peaked_tp2_r0.stator", fx / "peaked_tp2_r1.stator"};

    // Build three chat prompts sharing a >= 1024-token system preamble (all token ids in [0, 255] for nemochonk-tiny).
    // <s>=1, [SYSTEM_PROMPT]=17, 1026 body tokens, [/SYSTEM_PROMPT]=18 => leading_system_tokens == 1029 >= 1024!
    std::vector<int32_t> chat_a, chat_b, chat_c;
    chat_a.push_back(1);
    chat_a.push_back(17);
    for (int i = 0; i < 1026; ++i) chat_a.push_back(20 + ((i * 37 + 11) % 220));
    chat_a.push_back(18);
    chat_b = chat_a;  // exact 1029-token shared system preamble (page-aligned snapshot at 1024 tokens with pt=16)
    chat_c = chat_a;

    chat_a.push_back(3);  // [INST]
    for (int i = 0; i < 14; ++i) chat_a.push_back(30 + ((i * 13) % 200));
    chat_a.push_back(4);  // [/INST]

    chat_b.push_back(3);  // [INST]
    for (int i = 0; i < 19; ++i) chat_b.push_back(90 + ((i * 19) % 150));
    chat_b.push_back(4);  // [/INST]

    chat_c.push_back(3);  // [INST]
    for (int i = 0; i < 16; ++i) chat_c.push_back(55 + ((i * 23) % 170));
    chat_c.push_back(4);  // [/INST]

    SamplingParams g_sp;
    g_sp.temperature = 0.0f;
    g_sp.max_tokens  = 8u;
    g_sp.ignore_eos  = true;

    // Reference tokens with prefix cache disabled (`strict_rows_exact = true`)
    Collector ref_a, ref_b, ref_c;
    {
        EngineConfig c          = make_cfg(fx / "tiny_tp1.stator", /*cuda_graphs=*/true, SpecMode::Mtp, 3u);
        c.max_model_len         = 2048u;
        c.prefill_chunk         = 256u;
        c.kv_page_tokens        = 16u;
        c.tokenizer_dir         = tok_dir.string();
        c.enable_prefix_cache   = false;
        c.strict_rows_exact     = true;
        std::unique_ptr<NemoChonkEngine> eng;
        CHECK_OK(open_engine(c, &eng));
        if (eng) {
            CHECK(!eng->server_info().ssd_cache_on);
            CHECK_OK(eng->start());
            run_request(*eng, chat_a, g_sp, 801u, &ref_a);
            run_request(*eng, chat_b, g_sp, 802u, &ref_b);
            run_request(*eng, chat_c, g_sp, 806u, &ref_c);
            eng->stop();
        }
    }

    // Engine #1: cold miss on chat_a (captures & pins 1024-token system snapshot to L1 RAM + L2 SSD), L1 RAM hit on chat_b
    {
        EngineConfig c          = make_cfg(fx / "tiny_tp1.stator", /*cuda_graphs=*/true, SpecMode::Mtp, 3u);
        c.max_model_len         = 2048u;
        c.prefill_chunk         = 256u;
        c.kv_page_tokens        = 16u;
        c.tokenizer_dir         = tok_dir.string();
        c.enable_prefix_cache   = true;
        c.ssd_cache_dir         = ssd_dir.string();
        c.ram_cache_max_bytes   = 64ULL << 20;
        c.ssd_cache_max_bytes   = 128ULL << 20;
        c.strict_rows_exact     = true;
        std::unique_ptr<NemoChonkEngine> eng;
        CHECK_OK(open_engine(c, &eng));
        if (eng) {
            CHECK(eng->server_info().ssd_cache_on);
            CHECK_OK(eng->start());
            Collector got_a, got_b;
            run_request(*eng, chat_a, g_sp, 803u, &got_a);
            const auto m1 = eng->metrics_snapshot();
            CHECK(m1.prefix_cache_hits_total == 0u && m1.prefix_cache_queries_tot == chat_a.size());
            CHECK(got_a.toks == ref_a.toks);

            run_request(*eng, chat_b, g_sp, 804u, &got_b);
            const auto m2 = eng->metrics_snapshot();
            std::printf("  [prefix L1 RAM] matched_toks=%llu queries=%llu a_exact=%s b_exact=%s\n",
                        static_cast<unsigned long long>(m2.prefix_cache_hits_total),
                        static_cast<unsigned long long>(m2.prefix_cache_queries_tot),
                        got_a.toks == ref_a.toks ? "YES" : "NO",
                        got_b.toks == ref_b.toks ? "YES" : "NO");
            CHECK(m2.prefix_cache_hits_total == 1024u);
            CHECK(m2.prefix_cache_queries_tot == chat_a.size() + chat_b.size());
            CHECK(got_b.toks == ref_b.toks);
            eng->stop();
        }
    }

    // Engine #2: fresh instance (cold L1 RAM, warm L2 SSD):
    //   - brand-new chat_c hits the pinned 1024-token system-prompt snapshot from L2 SSD;
    //   - chat_b hits its full 1040-token page-aligned snapshot from L2 SSD; both 0-bit exact!
    {
        EngineConfig c          = make_cfg(fx / "tiny_tp1.stator", /*cuda_graphs=*/true, SpecMode::Mtp, 3u);
        c.max_model_len         = 2048u;
        c.prefill_chunk         = 256u;
        c.kv_page_tokens        = 16u;
        c.tokenizer_dir         = tok_dir.string();
        c.enable_prefix_cache   = true;
        c.ssd_cache_dir         = ssd_dir.string();
        c.ram_cache_max_bytes   = 64ULL << 20;
        c.ssd_cache_max_bytes   = 128ULL << 20;
        c.strict_rows_exact     = true;
        std::unique_ptr<NemoChonkEngine> eng;
        CHECK_OK(open_engine(c, &eng));
        if (eng) {
            CHECK(eng->server_info().ssd_cache_on);
            CHECK_OK(eng->start());
            Collector got_c_ssd, got_b_ssd;
            run_request(*eng, chat_c, g_sp, 805u, &got_c_ssd);
            const auto ms1 = eng->metrics_snapshot();
            CHECK(ms1.prefix_cache_hits_total == 1024u);
            CHECK(ms1.ssd_cache_hits_total == 1u && ms1.ssd_cache_read_bytes_tot > 0u);
            CHECK(got_c_ssd.toks == ref_c.toks);

            run_request(*eng, chat_b, g_sp, 807u, &got_b_ssd);
            const auto ms2 = eng->metrics_snapshot();
            std::printf("  [prefix L2 SSD] sys_toks=%llu full_toks=%llu ssd_hits=%llu ssd_bytes=%llu exact=%s\n",
                        static_cast<unsigned long long>(ms1.prefix_cache_hits_total),
                        static_cast<unsigned long long>(ms2.prefix_cache_hits_total - ms1.prefix_cache_hits_total),
                        static_cast<unsigned long long>(ms2.ssd_cache_hits_total),
                        static_cast<unsigned long long>(ms2.ssd_cache_read_bytes_tot),
                        (got_c_ssd.toks == ref_c.toks && got_b_ssd.toks == ref_b.toks) ? "YES" : "NO");
            CHECK(ms2.prefix_cache_hits_total == 1024u + 1040u);
            CHECK(ms2.ssd_cache_hits_total == 2u);
            CHECK(got_b_ssd.toks == ref_b.toks);
            eng->stop();
        }
    }

    // 8b. Single-request T > 0 MTP speculative rejection sampling (TP=1 CB & serial + TP=2 loopback CB).
    // Clone the tiny bundles with a peaked `mtp_norm.weight` (32.0 BF16 = 0x4200) so MTP draft distributions have
    // realistic trained-model confidence (`untempered_max_prob > 0.85`) instead of uniform 1/256 random noise,
    // exercising `SampledWindow::draw` K >= 1 + GPU verify graph + `spec_reject_step` end-to-end!
    auto make_peaked_mtp_bundle = [](const fs::path& src, const fs::path& dst) -> bool {
        std::unique_ptr<NcBundleReader> rdr;
        if (!NcBundleReader::open(src.string(), false, &rdr).ok() || !rdr) return false;
        const StatorTensorDesc* d = rdr->find("mtp_norm.weight");
        if (d == nullptr || d->byte_length == 0u || (d->byte_length % 2u) != 0u) return false;
        const uint64_t off = rdr->data_file_offset(*d);

        std::ifstream in(src, std::ios::binary | std::ios::ate);
        if (!in) return false;
        const auto sz = static_cast<size_t>(in.tellg());
        if (off + d->byte_length > sz) return false;
        std::vector<uint8_t> bytes(sz);
        in.seekg(0);
        in.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(sz));
        const uint16_t hi_bf16 = 0x4200u;  // 32.0f in BF16
        for (uint64_t i = 0; i < d->byte_length; i += 2u) {
            std::memcpy(bytes.data() + off + i, &hi_bf16, 2u);
        }
        std::ofstream out(dst, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        return static_cast<bool>(out);
    };

    CHECK(make_peaked_mtp_bundle(fx / "tiny_tp1.stator", fx / "peaked_tp1.stator"));
    CHECK(make_peaked_mtp_bundle(fx / "tiny_tp2_r0.stator", fx / "peaked_tp2_r0.stator"));
    CHECK(make_peaked_mtp_bundle(fx / "tiny_tp2_r1.stator", fx / "peaked_tp2_r1.stator"));

    SamplingParams tsp;
    tsp.temperature = 0.7f;
    tsp.top_p       = 0.9f;
    tsp.top_k       = 16;
    tsp.seed        = 20261228u;
    tsp.has_seed    = true;
    tsp.max_tokens  = 12u;
    tsp.ignore_eos  = true;
    // Forbid token 7 via huge negative logit_bias: strict u*q < p && p > 0 with top_k=16 must NEVER admit token 7!
    tsp.logit_bias.emplace_back(7, -1e9f);

    for (int serial_mode = 0; serial_mode < 2; ++serial_mode) {
        ScopedEnv    e_ser("STATOR_NO_NC_CONT_BATCH", serial_mode ? "1" : nullptr);
        EngineConfig c = make_cfg(fx / "peaked_tp1.stator", /*cuda_graphs=*/true, SpecMode::Mtp, 3u);
        std::unique_ptr<NemoChonkEngine> eng;
        CHECK_OK(open_engine(c, &eng));
        if (!eng) continue;
        const uint32_t V = eng->config().vocab_size;
        CHECK_OK(eng->start());
        Collector r1, r2;
        run_request(*eng, prompt_ids, tsp, 810u, &r1);
        run_request(*eng, prompt_ids, tsp, 811u, &r2);
        const auto m = eng->metrics_snapshot();
        bool valid_toks = (r1.toks.size() == 12u);
        for (int32_t tok : r1.toks) valid_toks = valid_toks && (tok >= 0 && tok < int32_t(V) && tok != 7);
        std::printf("  [TP1 T>0 MTP %s] len=%zu seeded_eq=%s drafts=%llu proposed=%llu accepted=%llu\n",
                    serial_mode ? "serial" : "cb", r1.toks.size(), r1.toks == r2.toks ? "YES" : "NO",
                    static_cast<unsigned long long>(m.spec_drafts_total),
                    static_cast<unsigned long long>(m.spec_draft_tokens_total),
                    static_cast<unsigned long long>(m.spec_accepted_total));
        CHECK(r1.fr == FinishReason::Length && valid_toks && r1.toks == r2.toks);
        CHECK(r1.metrics.spec_steps > 0u && r1.metrics.spec_proposed > 0u &&
              r1.metrics.spec_accepted <= r1.metrics.spec_proposed);
        CHECK(r2.metrics.spec_steps > 0u && r2.metrics.spec_proposed > 0u &&
              r2.metrics.spec_accepted <= r2.metrics.spec_proposed);
        CHECK(m.spec_drafts_total == uint64_t(r1.metrics.spec_steps) + r2.metrics.spec_steps);
        CHECK(m.spec_draft_tokens_total == uint64_t(r1.metrics.spec_proposed) + r2.metrics.spec_proposed);
        CHECK(m.spec_accepted_total == uint64_t(r1.metrics.spec_accepted) + r2.metrics.spec_accepted);
        CHECK(m.requests_running == 0u);
        eng->stop();
    }

    // TP=2 loopback T > 0 single-request MTP
    {
        EngineConfig c0   = make_cfg(fx / "peaked_tp2_r0.stator", /*cuda_graphs=*/true, SpecMode::Mtp, 3u);
        EngineConfig c1   = make_cfg(fx / "peaked_tp2_r1.stator", /*cuda_graphs=*/true, SpecMode::Mtp, 3u);
        c0.tp_size        = 2u;
        c0.tp_rank        = 0u;
        c0.tp_loopback    = true;
        c0.tp_master_addr = "127.0.0.1";
        c0.tp_master_port = 29689u;
        c1.tp_size        = 2u;
        c1.tp_rank        = 1u;
        c1.tp_loopback    = true;
        c1.tp_master_addr = "127.0.0.1";
        c1.tp_master_port = 29689u;

        std::unique_ptr<NemoChonkEngine> e0, e1;
        Status                           s0 = Status::Ok(), s1 = Status::Ok();
        std::thread                      t1([&] { s1 = open_engine(c1, &e1); });
        s0 = open_engine(c0, &e0);
        t1.join();
        CHECK_OK(s0);
        CHECK_OK(s1);
        if (e0 && e1) {
            CHECK_OK(e0->start());
            CHECK_OK(e1->start());
            Collector tp2_r1, tp2_r2;
            run_request(*e0, prompt_ids, tsp, 820u, &tp2_r1);
            run_request(*e0, prompt_ids, tsp, 821u, &tp2_r2);
            const auto m_tp2 = e0->metrics_snapshot();
            std::printf("  [TP2 T>0 MTP cb] len=%zu seeded_eq=%s drafts=%llu proposed=%llu accepted=%llu\n",
                        tp2_r1.toks.size(), tp2_r1.toks == tp2_r2.toks ? "YES" : "NO",
                        static_cast<unsigned long long>(m_tp2.spec_drafts_total),
                        static_cast<unsigned long long>(m_tp2.spec_draft_tokens_total),
                        static_cast<unsigned long long>(m_tp2.spec_accepted_total));
            CHECK(tp2_r1.fr == FinishReason::Length && tp2_r1.toks.size() == 12u && tp2_r1.toks == tp2_r2.toks);
            CHECK(tp2_r1.metrics.spec_steps > 0u && tp2_r1.metrics.spec_proposed > 0u &&
                  tp2_r1.metrics.spec_accepted <= tp2_r1.metrics.spec_proposed);
            CHECK(tp2_r2.metrics.spec_steps > 0u && tp2_r2.metrics.spec_proposed > 0u &&
                  tp2_r2.metrics.spec_accepted <= tp2_r2.metrics.spec_proposed);
            CHECK(m_tp2.spec_drafts_total == uint64_t(tp2_r1.metrics.spec_steps) + tp2_r2.metrics.spec_steps);
            CHECK(m_tp2.spec_draft_tokens_total == uint64_t(tp2_r1.metrics.spec_proposed) + tp2_r2.metrics.spec_proposed);
            CHECK(m_tp2.spec_accepted_total == uint64_t(tp2_r1.metrics.spec_accepted) + tp2_r2.metrics.spec_accepted);
            e0->stop();
            e1->stop();
        }
    }
}

// =====================================================================================================================
// 9. Wave 6 Research & Inspiration Upgrades (Early-Reject lm_head + ContextCopyDrafter + Dense2K DSA + Sparse-W2 +
//    mxf8f6f4 MoE): 0-bit T=0 Parity vs SpecMode::Off and Rollback Env Flags on TP=1 & TP=2 Loopback
// =====================================================================================================================
void test_wave6_research_and_rollbacks(const fs::path& fx, const std::vector<int32_t>& base_prompt) {
    std::printf("\n[9] Wave 6 Research & Inspiration Upgrades (Early-Reject + ContextCopy + Dense2K + Sparse-W2 + Rollbacks)\n");
    ScopedEnv e_no_q("STATOR_NO_NC_TRUNK_QUANT", nullptr);
    ScopedEnv e_no_f("STATOR_NO_NC_TRUNK_FP8", nullptr);
    ScopedEnv e_mode("STATOR_NC_TRUNK_QUANT", "e32");

    // First, run a short SpecMode::Off decode on a 24-token seed span so we know its true greedy continuation,
    // then build a repeated-context prompt `[span_24, true_cont_8, span_24]` (56 tokens total): right after prefill,
    // the 24-token suffix matches `span_24` (>= 16 required match!) so `ContextCopyDrafter` fires immediately,
    // bypasses neural MTP via `mtp_defer_h_buf`, gets 100% accepted on the copied tokens, and then falls back
    // cleanly to neural MTP + `Early-Reject lm_head` once the 8-token repeat ends!
    std::vector<int32_t> span24(base_prompt.begin(), base_prompt.begin() + std::min<size_t>(24u, base_prompt.size()));
    while (span24.size() < 24u) span24.push_back(static_cast<int32_t>((span24.size() * 7u + 3u) % 128u));

    std::vector<int32_t> seed_cont;
    {
        EngineConfig c = make_cfg(fx / "tiny_tp1.stator", /*cuda_graphs=*/true, SpecMode::Off, 0u);
        c.strict_rows_exact = true;
        std::unique_ptr<NemoChonkEngine> eng;
        CHECK_OK(open_engine(c, &eng));
        if (!eng) return;
        NcDebugOptions o{};
        o.new_tokens = 8u;
        o.use_spec   = 0u;
        NcDebugResult r;
        CHECK_OK(eng->debug_generate(span24, o, &r));
        seed_cont = r.tokens;
    }

    std::vector<int32_t> rep_prompt;
    rep_prompt.insert(rep_prompt.end(), span24.begin(), span24.end());
    rep_prompt.insert(rep_prompt.end(), seed_cont.begin(), seed_cont.end());
    rep_prompt.insert(rep_prompt.end(), span24.begin(), span24.end());

    // 9a. TP=1: SpecMode::Off == SpecMode::Mtp (all Wave 6 ON: debug + CB submit + serial submit) == all Wave 6 OFF
    std::vector<int32_t> ref_off, got_dbg_on, got_cb_on, got_ser_on, got_dbg_rb;
    std::vector<float>   logits_dense2k_on, logits_dense2k_off;
    {
        EngineConfig c = make_cfg(fx / "tiny_tp1.stator", /*cuda_graphs=*/true, SpecMode::Off, 0u);
        c.strict_rows_exact = true;
        std::unique_ptr<NemoChonkEngine> eng;
        CHECK_OK(open_engine(c, &eng));
        if (!eng) return;
        NcDebugOptions o{};
        o.new_tokens  = 16u;
        o.use_spec    = 0u;
        o.keep_logits = 1u;
        NcDebugResult r;
        CHECK_OK(eng->debug_generate(rep_prompt, o, &r));
        ref_off           = r.tokens;
        logits_dense2k_on = r.first_logits;
    }
    {
        ScopedEnv e_d2k("STATOR_NO_NC_DSA_DENSE2K", "1");
        ScopedEnv e_sw2("STATOR_NO_NC_SPARSE_W2", "1");
        EngineConfig c = make_cfg(fx / "tiny_tp1.stator", /*cuda_graphs=*/true, SpecMode::Off, 0u);
        c.strict_rows_exact = true;
        std::unique_ptr<NemoChonkEngine> eng;
        CHECK_OK(open_engine(c, &eng));
        if (eng) {
            NcDebugOptions o{};
            o.new_tokens  = 16u;
            o.use_spec    = 0u;
            o.keep_logits = 1u;
            NcDebugResult r;
            CHECK_OK(eng->debug_generate(rep_prompt, o, &r));
            logits_dense2k_off = r.first_logits;
            CHECK(r.tokens == ref_off);
        }
    }
    const size_t d2k_bd = bit_diff(logits_dense2k_on, logits_dense2k_off);
    CHECK(!logits_dense2k_on.empty() && d2k_bd == 0u);

    {
        EngineConfig c = make_cfg(fx / "tiny_tp1.stator", /*cuda_graphs=*/true, SpecMode::Mtp, 3u);
        c.strict_rows_exact = true;
        std::unique_ptr<NemoChonkEngine> eng;
        CHECK_OK(open_engine(c, &eng));
        if (eng) {
            NcDebugOptions o{};
            o.new_tokens = 16u;
            o.use_spec   = 1u;
            NcDebugResult r;
            CHECK_OK(eng->debug_generate(rep_prompt, o, &r));
            got_dbg_on = r.tokens;
            CHECK(r.spec_drafts > 0u && r.spec_draft_tokens > 0u);

            CHECK_OK(eng->start());
            SamplingParams sp;
            sp.temperature = 0.0f;
            sp.max_tokens  = 16u;
            sp.ignore_eos  = true;
            Collector col;
            run_request(*eng, rep_prompt, sp, 901u, &col);
            got_cb_on = col.toks;
            const auto m_cb = eng->metrics_snapshot();
            CHECK(col.metrics.spec_steps > 0u && col.metrics.spec_proposed > 0u &&
                  col.metrics.spec_accepted <= col.metrics.spec_proposed);
            CHECK(m_cb.spec_drafts_total == col.metrics.spec_steps &&
                  m_cb.spec_draft_tokens_total == col.metrics.spec_proposed &&
                  m_cb.spec_accepted_total == col.metrics.spec_accepted);
            eng->stop();
        }
    }
    {
        ScopedEnv e_ser("STATOR_NO_NC_CONT_BATCH", "1");
        EngineConfig c = make_cfg(fx / "tiny_tp1.stator", /*cuda_graphs=*/true, SpecMode::Mtp, 3u);
        c.strict_rows_exact = true;
        std::unique_ptr<NemoChonkEngine> eng;
        CHECK_OK(open_engine(c, &eng));
        if (eng) {
            CHECK_OK(eng->start());
            SamplingParams sp;
            sp.temperature = 0.0f;
            sp.max_tokens  = 16u;
            sp.ignore_eos  = true;
            Collector col;
            run_request(*eng, rep_prompt, sp, 902u, &col);
            got_ser_on = col.toks;
            const auto m_ser = eng->metrics_snapshot();
            CHECK(col.metrics.spec_steps > 0u && col.metrics.spec_proposed > 0u &&
                  col.metrics.spec_accepted <= col.metrics.spec_proposed);
            CHECK(m_ser.spec_drafts_total == col.metrics.spec_steps &&
                  m_ser.spec_draft_tokens_total == col.metrics.spec_proposed &&
                  m_ser.spec_accepted_total == col.metrics.spec_accepted);
            eng->stop();
        }
    }
    {
        ScopedEnv e1("STATOR_NO_NC_MOE_MXF8F4", "1");
        ScopedEnv e2("STATOR_NO_NC_DSA_DENSE2K", "1");
        ScopedEnv e3("STATOR_NO_NC_SPARSE_W2", "1");
        ScopedEnv e4("STATOR_NO_NC_EARLY_REJECT_LM", "1");
        ScopedEnv e5("STATOR_NO_NC_CONTEXT_COPY", "1");
        EngineConfig c = make_cfg(fx / "tiny_tp1.stator", /*cuda_graphs=*/true, SpecMode::Mtp, 3u);
        c.strict_rows_exact = true;
        std::unique_ptr<NemoChonkEngine> eng;
        CHECK_OK(open_engine(c, &eng));
        if (eng) {
            NcDebugOptions o{};
            o.new_tokens = 16u;
            o.use_spec   = 1u;
            NcDebugResult r;
            CHECK_OK(eng->debug_generate(rep_prompt, o, &r));
            got_dbg_rb = r.tokens;
        }
    }
    std::printf("  [TP1 Wave6] dense2k_sw2_bit_diff=%zu off==dbg:%s off==cb:%s off==serial:%s off==rollback:%s\n",
                d2k_bd, ref_off == got_dbg_on ? "YES" : "NO", ref_off == got_cb_on ? "YES" : "NO",
                ref_off == got_ser_on ? "YES" : "NO", ref_off == got_dbg_rb ? "YES" : "NO");
    CHECK(ref_off.size() == 16u);
    CHECK(ref_off == got_dbg_on && ref_off == got_cb_on && ref_off == got_ser_on && ref_off == got_dbg_rb);

    // 9b. TP=2 Loopback: ContextCopyDrafter + defer/flush wire parity (SpecMode::Off == Mtp+CC == Mtp+NoCC, CB & debug)
    auto run_tp2_submit_one = [&](uint16_t port, SpecMode spec, std::vector<int32_t>* out_toks) {
        EngineConfig c0      = make_cfg(fx / "tiny_tp2_r0.stator", /*cuda_graphs=*/true, spec, spec == SpecMode::Mtp ? 3u : 0u);
        EngineConfig c1      = make_cfg(fx / "tiny_tp2_r1.stator", /*cuda_graphs=*/true, spec, spec == SpecMode::Mtp ? 3u : 0u);
        c0.strict_rows_exact = true;
        c1.strict_rows_exact = true;
        c0.tp_size = 2u; c0.tp_rank = 0u; c0.tp_loopback = true; c0.tp_master_addr = "127.0.0.1"; c0.tp_master_port = port;
        c1.tp_size = 2u; c1.tp_rank = 1u; c1.tp_loopback = true; c1.tp_master_addr = "127.0.0.1"; c1.tp_master_port = port;

        std::unique_ptr<NemoChonkEngine> e0, e1;
        Status s0 = Status::Ok(), s1 = Status::Ok();
        std::thread t1([&] { s1 = open_engine(c1, &e1); });
        s0 = open_engine(c0, &e0);
        t1.join();
        CHECK_OK(s0);
        CHECK_OK(s1);
        if (!e0 || !e1) return;
        CHECK_OK(e0->start());
        CHECK_OK(e1->start());
        SamplingParams sp;
        sp.temperature = 0.0f;
        sp.max_tokens  = 16u;
        sp.ignore_eos  = true;
        Collector col;
        run_request(*e0, rep_prompt, sp, 950u + port, &col);
        *out_toks = col.toks;
        if (spec == SpecMode::Mtp) {
            const auto m_tp2 = e0->metrics_snapshot();
            CHECK(col.metrics.spec_steps > 0u && col.metrics.spec_proposed > 0u &&
                  col.metrics.spec_accepted <= col.metrics.spec_proposed);
            CHECK(m_tp2.spec_drafts_total == col.metrics.spec_steps &&
                  m_tp2.spec_draft_tokens_total == col.metrics.spec_proposed &&
                  m_tp2.spec_accepted_total == col.metrics.spec_accepted);
        } else {
            CHECK(col.metrics.spec_steps == 0u && col.metrics.spec_proposed == 0u && col.metrics.spec_accepted == 0u);
        }
        e0->stop();
        e1->stop();
    };

    std::vector<int32_t> tp2_off, tp2_cc_on, tp2_cc_off;
    run_tp2_submit_one(29741u, SpecMode::Off, &tp2_off);
    run_tp2_submit_one(29742u, SpecMode::Mtp, &tp2_cc_on);
    {
        ScopedEnv e_nocc("STATOR_NO_NC_CONTEXT_COPY", "1");
        run_tp2_submit_one(29743u, SpecMode::Mtp, &tp2_cc_off);
    }
    std::printf("  [TP2 Wave6 CB] off==mtp_cc:%s off==mtp_nocc:%s\n",
                tp2_off == tp2_cc_on ? "YES" : "NO", tp2_off == tp2_cc_off ? "YES" : "NO");
    CHECK(tp2_off.size() == 16u && tp2_off == tp2_cc_on && tp2_off == tp2_cc_off);
}

// =====================================================================================================================
// 10. Wave 9 MorphSpecDrafter + L2 MorphSessionCorpus + SpecMode::SuffixOnly + Wave 9 Knobs (TP=1 & TP=2 0-bit Parity)
// =====================================================================================================================
void test_wave9_morph_spec_and_rollbacks(const fs::path& fx, const std::vector<int32_t>& base_prompt) {
    std::printf("\n[10] Wave 9 MorphSpecDrafter + L2 Corpus + SuffixOnly + Knobs (0-bit T=0 Parity TP=1 & TP=2)\n");
    ScopedEnv e_no_q("STATOR_NO_NC_TRUNK_QUANT", nullptr);
    ScopedEnv e_no_f("STATOR_NO_NC_TRUNK_FP8", nullptr);
    ScopedEnv e_mode("STATOR_NC_TRUNK_QUANT", "e32");

    std::vector<int32_t> span24(base_prompt.begin(), base_prompt.begin() + std::min<size_t>(24u, base_prompt.size()));
    while (span24.size() < 24u) span24.push_back(static_cast<int32_t>((span24.size() * 7u + 3u) % 128u));

    // Reference 16-token greedy continuation from `span24` (SpecMode::Off)
    std::vector<int32_t> ref_span_out;
    {
        EngineConfig c = make_cfg(fx / "tiny_tp1.stator", /*cuda_graphs=*/true, SpecMode::Off, 0u);
        c.strict_rows_exact = true;
        std::unique_ptr<NemoChonkEngine> eng;
        CHECK_OK(open_engine(c, &eng));
        if (!eng) return;
        NcDebugOptions o{};
        o.new_tokens = 16u;
        o.use_spec   = 0u;
        NcDebugResult r;
        CHECK_OK(eng->debug_generate(span24, o, &r));
        ref_span_out = r.tokens;
    }
    CHECK(ref_span_out.size() == 16u);

    // 10a. SpecMode::SuffixOnly (`--spec suffix`): zero neural MTP calls; request 1 warms shared L2 MorphSessionCorpus
    //      (>= 16 tokens), request 2 on the same `span24` hits L2 MorphSessionCorpus directly via MorphSpecDrafter
    //      (`spec_steps > 0`, `spec_accepted > 0`, 0-bit exact vs SpecMode::Off!) on BOTH CB and serial!
    for (int serial_mode = 0; serial_mode < 2; ++serial_mode) {
        ScopedEnv    e_ser("STATOR_NO_NC_CONT_BATCH", serial_mode ? "1" : nullptr);
        EngineConfig c      = make_cfg(fx / "tiny_tp1.stator", /*cuda_graphs=*/true, SpecMode::SuffixOnly, 3u);
        c.strict_rows_exact = true;
        std::unique_ptr<NemoChonkEngine> eng;
        CHECK_OK(open_engine(c, &eng));
        if (!eng) continue;
        CHECK(eng->server_info().spec_mode == "suffix");
        CHECK(eng->server_info().draft_tier == "morph_spec");
        CHECK(eng->metrics_snapshot().spec_enabled);

        CHECK_OK(eng->start());
        SamplingParams sp;
        sp.temperature = 0.0f;
        sp.max_tokens  = 16u;
        sp.ignore_eos  = true;
        Collector c_warm, c_hit;
        run_request(*eng, span24, sp, 1001u + uint64_t(serial_mode) * 10u, &c_warm);
        run_request(*eng, span24, sp, 1002u + uint64_t(serial_mode) * 10u, &c_hit);
        const auto m = eng->metrics_snapshot();
        std::printf("  [TP1 SuffixOnly %s] warm_eq=%s hit_eq=%s hit_steps=%u hit_prop=%u hit_acc=%u\n",
                    serial_mode ? "serial" : "cb", c_warm.toks == ref_span_out ? "YES" : "NO",
                    c_hit.toks == ref_span_out ? "YES" : "NO", c_hit.metrics.spec_steps, c_hit.metrics.spec_proposed,
                    c_hit.metrics.spec_accepted);
        CHECK(c_warm.toks == ref_span_out && c_hit.toks == ref_span_out);
        CHECK(c_hit.metrics.spec_steps > 0u && c_hit.metrics.spec_proposed >= 2u && c_hit.metrics.spec_accepted >= 2u);
        CHECK(m.spec_drafts_total == uint64_t(c_warm.metrics.spec_steps) + c_hit.metrics.spec_steps);
        eng->stop();
    }

    // 10b. TP=2 Loopback: SpecMode::SuffixOnly + MorphSpecDrafter (request 1 warms L2 corpus -> request 2 hits & 0-bit matches!)
    {
        EngineConfig c0      = make_cfg(fx / "tiny_tp2_r0.stator", /*cuda_graphs=*/true, SpecMode::SuffixOnly, 3u);
        EngineConfig c1      = make_cfg(fx / "tiny_tp2_r1.stator", /*cuda_graphs=*/true, SpecMode::SuffixOnly, 3u);
        c0.strict_rows_exact = true;
        c1.strict_rows_exact = true;
        c0.tp_size = 2u; c0.tp_rank = 0u; c0.tp_loopback = true; c0.tp_master_addr = "127.0.0.1"; c0.tp_master_port = 29755u;
        c1.tp_size = 2u; c1.tp_rank = 1u; c1.tp_loopback = true; c1.tp_master_addr = "127.0.0.1"; c1.tp_master_port = 29755u;

        std::unique_ptr<NemoChonkEngine> e0, e1;
        Status s0 = Status::Ok(), s1 = Status::Ok();
        std::thread t1([&] { s1 = open_engine(c1, &e1); });
        s0 = open_engine(c0, &e0);
        t1.join();
        CHECK_OK(s0);
        CHECK_OK(s1);
        if (e0 && e1) {
            CHECK_OK(e0->start());
            CHECK_OK(e1->start());
            SamplingParams sp;
            sp.temperature = 0.0f;
            sp.max_tokens  = 16u;
            sp.ignore_eos  = true;
            Collector r_warm, r_hit;
            run_request(*e0, span24, sp, 1020u, &r_warm);
            run_request(*e0, span24, sp, 1021u, &r_hit);
            NcDebugOptions dbg_o{};
            dbg_o.new_tokens = 16u;
            dbg_o.use_spec   = 1u;
            NcDebugResult r_dbg;
            CHECK_OK(e0->debug_generate(span24, dbg_o, &r_dbg));
            std::printf("  [TP2 SuffixOnly] warm_eq=%s hit_eq=%s dbg_eq=%s hit_acc=%u dbg_acc=%llu\n",
                        r_warm.toks == ref_span_out ? "YES" : "NO", r_hit.toks == ref_span_out ? "YES" : "NO",
                        r_dbg.tokens == ref_span_out ? "YES" : "NO", r_hit.metrics.spec_accepted,
                        static_cast<unsigned long long>(r_dbg.spec_accepted));
            CHECK(r_warm.toks == ref_span_out && r_hit.toks == ref_span_out && r_dbg.tokens == ref_span_out);
            CHECK(r_hit.metrics.spec_accepted >= 2u && r_dbg.spec_accepted >= 2u);
            e0->stop();
            e1->stop();
        }
    }

    // 10c. Wave 9 Rollback & Opt-In Knobs (`STATOR_NO_NC_W9_MORPH_SPEC=1`, `STATOR_NO_NC_W9_GROUP_GEMV=1`,
    //      `STATOR_NC_W9_SPARSE_FFN=1`): all 0-bit identical to `ref_span_out`!
    {
        ScopedEnv e_nm("STATOR_NO_NC_W9_MORPH_SPEC", "1");
        ScopedEnv e_ng("STATOR_NO_NC_W9_GROUP_GEMV", "1");
        ScopedEnv e_sf("STATOR_NC_W9_SPARSE_FFN", "1");
        EngineConfig c      = make_cfg(fx / "tiny_tp1.stator", /*cuda_graphs=*/true, SpecMode::Mtp, 3u);
        c.strict_rows_exact = true;
        std::unique_ptr<NemoChonkEngine> eng;
        CHECK_OK(open_engine(c, &eng));
        if (eng) {
            CHECK(eng->server_info().draft_tier == "mtp_layers.0");
            NcDebugOptions o{};
            o.new_tokens = 16u;
            o.use_spec   = 1u;
            NcDebugResult r;
            CHECK_OK(eng->debug_generate(span24, o, &r));
            std::printf("  [TP1 W9 knobs: NO_MORPH=1 NO_GROUP=1 SPARSE_FFN=1] exact_match=%s\n",
                        r.tokens == ref_span_out ? "YES" : "NO");
            CHECK(r.tokens == ref_span_out);
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    bool gpu_mode = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--gpu") == 0) gpu_mode = true;
    }

    std::unique_ptr<CudaDevice> dev;
    if (!CudaDevice::create(&dev).ok() || !dev || dev->caps().sm_major == 0) {
        std::printf("SKIP: no CUDA device\n");
        return 77;
    }

    if (gpu_mode) {
        const char* b = std::getenv("STATOR_NEMOCHONK_BUNDLE");
        if (b == nullptr || !fs::exists(b)) {
            std::printf("SKIP: STATOR_NEMOCHONK_BUNDLE not set / missing\n");
            return 77;
        }
        std::unique_ptr<NemoChonkEngine> e;
        EngineConfig                     c = make_cfg(fs::path(b), /*cuda_graphs=*/true);
        c.max_model_len                    = 4096u;
        c.max_num_seqs                     = 1u;
        CHECK_OK(open_engine(c, &e));
        if (e) {
            PromptLogprobsResult lp;
            CHECK_OK(e->eval_prompt_logprobs({1, 100, 200, 300, 400}, 5u, &lp));
            CHECK(lp.rows.size() == 5u);
        }
        std::printf("%s: test_nc_forward(--gpu) %d checks, %d failures\n", g_fail ? "FAIL" : "PASS", g_checks, g_fail);
        return g_fail ? 1 : 0;
    }

    const fs::path repo    = fs::path(__FILE__).parent_path().parent_path().parent_path();
    fs::path       scratch = fs::current_path() / "nc_forward_fixture";
    if (const char* s = std::getenv("STATOR_NC_FIXTURE_DIR"); s != nullptr && s[0] != '\0') scratch = s;
    std::printf("[test_nc_forward] repo=%s scratch=%s\n", repo.string().c_str(), scratch.string().c_str());
    if (scratch.string().find(repo.string() + "/src") == 0 || scratch.string().find(repo.string() + "/tests") == 0) {
        std::fprintf(stderr, "FAIL: fixture dir must not live in the source tree\n");
        return 1;
    }

    const int fx_rc = generate_fixture(repo, scratch);
    if (fx_rc != 0) return fx_rc;

    SafetensorsFile golden;
    if (!golden.load(scratch / "golden_tiny.safetensors")) {
        std::fprintf(stderr, "FAIL: could not load golden_tiny.safetensors\n");
        return 1;
    }
    std::vector<int32_t> prompt_ids, golden_decode;
    std::vector<float>   golden_prefill;
    if (!golden.read_tensor("prompt_ids", &prompt_ids) || !golden.read_tensor("prefill_logits", &golden_prefill) ||
        !golden.read_tensor("decode_ids", &golden_decode)) {
        std::fprintf(stderr, "FAIL: missing tensors in golden_tiny.safetensors\n");
        return 1;
    }

    const auto t0 = std::chrono::steady_clock::now();
    test_golden_parity(scratch, prompt_ids, golden_prefill, golden_decode);
    test_prefill_vs_token_by_token(scratch, prompt_ids);
    test_cuda_graph_vs_eager(scratch, prompt_ids);
    test_mtp_spec_parity(scratch, prompt_ids);
    test_tp2_loopback_quant_parity(scratch, prompt_ids);
    test_serving_contract(scratch, prompt_ids);
    test_continuous_batching(scratch, prompt_ids);
    test_prefix_cache_and_sampled_mtp(scratch, prompt_ids);
    test_wave6_research_and_rollbacks(scratch, prompt_ids);
    test_wave9_morph_spec_and_rollbacks(scratch, prompt_ids);
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    std::printf("\n%s: test_nc_forward %d checks, %d failures (%.1f s)\n", g_fail ? "FAIL" : "PASS", g_checks, g_fail,
                secs);
    return g_fail ? 1 : 0;
}
