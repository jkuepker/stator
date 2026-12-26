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

#include "format/bundle_mmap.hpp"

#include "stator/cuda_ctx.hpp"
#include "stator/engine.hpp"
#include "stator/format.hpp"
#include "stator/types.hpp"

#include <algorithm>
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
// 1. G1 Golden Logit Parity (prefill + decode) & TP=2 bundle metadata sanity
// =====================================================================================================================
void test_golden_parity(const fs::path& fx, const std::vector<int32_t>& prompt_ids,
                        const std::vector<float>& golden_prefill, const std::vector<int32_t>& golden_decode) {
    std::printf("\n[1] G1 Golden Logit Parity (prefill + decode) & TP=2 packed bundle validation\n");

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

    std::unique_ptr<NemoChonkEngine> eng;
    CHECK_OK(open_engine(make_cfg(fx / "tiny_tp1.stator", /*cuda_graphs=*/false), &eng));
    if (!eng) return;

    const uint32_t V = eng->config().vocab_size;
    const uint32_t P = static_cast<uint32_t>(prompt_ids.size());

    NcDebugOptions opts{};
    opts.new_tokens           = static_cast<uint32_t>(golden_decode.size());
    opts.keep_logits          = 1u;
    opts.record_prompt_logits = 1u;
    NcDebugResult res;
    CHECK_OK(eng->debug_generate(prompt_ids, opts, &res));

    CHECK(res.prompt_logits.size() == size_t(P) * V);
    CHECK(golden_prefill.size() == size_t(P) * V);

    float    max_abs   = 0.0f;
    uint32_t nonfinite = 0u;
    uint32_t top1_ok   = 0u;
    for (size_t i = 0; i < res.prompt_logits.size() && i < golden_prefill.size(); ++i) {
        if (!std::isfinite(res.prompt_logits[i])) ++nonfinite;
        max_abs = std::max(max_abs, std::abs(res.prompt_logits[i] - golden_prefill[i]));
    }
    for (uint32_t t = 0; t < P && (t + 1u) * V <= res.prompt_logits.size(); ++t) {
        const int32_t got  = argmax_row(&res.prompt_logits[size_t(t) * V], V);
        const int32_t want = argmax_row(&golden_prefill[size_t(t) * V], V);
        if (got == want) ++top1_ok;
    }
    std::printf("  [golden prefill] P=%u V=%u max_abs=%.4e nonfinite=%u top1=%u/%u\n", P, V, max_abs, nonfinite,
                top1_ok, P);
    CHECK(nonfinite == 0u);
    CHECK(max_abs < 2e-2f);
    CHECK(top1_ok == P);

    std::printf("  [golden decode]  got=%zu want=%zu match=%s\n", res.tokens.size(), golden_decode.size(),
                res.tokens == golden_decode ? "YES" : "NO");
    CHECK(res.tokens == golden_decode);
}

// =====================================================================================================================
// 2. Prefill == Token-by-Token Decode
// =====================================================================================================================
void test_prefill_vs_token_by_token(const fs::path& fx, const std::vector<int32_t>& prompt_ids) {
    std::printf("\n[2] Prefill (chunk=4) == Token-by-Token Decode\n");
    std::unique_ptr<NemoChonkEngine> eng;
    CHECK_OK(open_engine(make_cfg(fx / "tiny_tp1.stator", /*cuda_graphs=*/false), &eng));
    if (!eng) return;

    NcDebugOptions o_chunk{};
    o_chunk.prefill_chunk        = 4u;
    o_chunk.new_tokens           = 8u;
    o_chunk.record_prompt_logits = 1u;
    NcDebugResult r_chunk;
    CHECK_OK(eng->debug_generate(prompt_ids, o_chunk, &r_chunk));

    NcDebugOptions o_tok{};
    o_tok.token_by_token       = 1u;
    o_tok.new_tokens           = 8u;
    o_tok.record_prompt_logits = 1u;
    NcDebugResult r_tok;
    CHECK_OK(eng->debug_generate(prompt_ids, o_tok, &r_tok));

    CHECK(r_chunk.prompt_logits.size() == r_tok.prompt_logits.size());
    float    max_abs   = 0.0f;
    uint32_t nonfinite = 0u;
    for (size_t i = 0; i < r_chunk.prompt_logits.size() && i < r_tok.prompt_logits.size(); ++i) {
        if (!std::isfinite(r_chunk.prompt_logits[i]) || !std::isfinite(r_tok.prompt_logits[i])) ++nonfinite;
        max_abs = std::max(max_abs, std::abs(r_chunk.prompt_logits[i] - r_tok.prompt_logits[i]));
    }
    std::printf("  [chunk=4 vs 1-by-1] max_abs=%.4e nonfinite=%u tokens_match=%s\n", max_abs, nonfinite,
                r_chunk.tokens == r_tok.tokens ? "YES" : "NO");
    CHECK(nonfinite == 0u);
    CHECK(max_abs < 2e-2f);
    CHECK(r_chunk.tokens == r_tok.tokens);
}

// =====================================================================================================================
// 3. CUDA Graph == Eager (0-bit identical)
// =====================================================================================================================
void test_cuda_graph_vs_eager(const fs::path& fx, const std::vector<int32_t>& prompt_ids) {
    std::printf("\n[3] CUDA Graph == Eager (0-bit identical)\n");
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
    std::printf("  [graph vs eager] cuda_graphs_on=(%d,%d) tokens_match=%s first_logits_bit_diff=%zu\n",
                int(eng_g->server_info().cuda_graphs_on), int(eng_e->server_info().cuda_graphs_on),
                rg.tokens == re.tokens ? "YES" : "NO", bd);
    CHECK(rg.tokens == re.tokens);
    CHECK(!rg.first_logits.empty() && bd == 0u);
}

// =====================================================================================================================
// 4. G1 T=0 Speculative MTP Parity (0-bit identical)
// =====================================================================================================================
void test_mtp_spec_parity(const fs::path& fx, const std::vector<int32_t>& prompt_ids) {
    std::printf("\n[4] G1 T=0 Speculative MTP Parity (SpecMode::Off == SpecMode::Mtp)\n");
    std::unique_ptr<NemoChonkEngine> off, on;
    CHECK_OK(open_engine(make_cfg(fx / "tiny_tp1.stator", /*cuda_graphs=*/true, SpecMode::Off, 0u), &off));
    CHECK_OK(open_engine(make_cfg(fx / "tiny_tp1.stator", /*cuda_graphs=*/true, SpecMode::Mtp, 3u), &on));
    if (!off || !on) return;

    NcDebugOptions o_off{};
    o_off.new_tokens = 12u;
    o_off.use_spec   = 0u;
    NcDebugResult r_off;
    CHECK_OK(off->debug_generate(prompt_ids, o_off, &r_off));

    NcDebugOptions o_on{};
    o_on.new_tokens = 12u;
    o_on.use_spec   = 1u;
    NcDebugResult r_on;
    CHECK_OK(on->debug_generate(prompt_ids, o_on, &r_on));

    std::printf("  [T=0 MTP] tokens_match=%s drafts=%llu draft_tokens=%llu accepted=%llu\n",
                r_off.tokens == r_on.tokens ? "YES" : "NO",
                static_cast<unsigned long long>(r_on.spec_drafts),
                static_cast<unsigned long long>(r_on.spec_draft_tokens),
                static_cast<unsigned long long>(r_on.spec_accepted));
    CHECK(r_off.tokens.size() == 12u && r_off.tokens == r_on.tokens);
    CHECK(r_on.spec_drafts > 0u);
    CHECK(r_on.spec_draft_tokens > 0u);
}

// =====================================================================================================================
// 5. Engine Serving Contract
// =====================================================================================================================
void test_serving_contract(const fs::path& fx, const std::vector<int32_t>& prompt_ids,
                           const std::vector<float>& golden_prefill) {
    std::printf("\n[5] Engine Serving Contract (start, submit greedy/T>0, logprobs, slots, metrics, server_info, stop)\n");
    const EngineConfig               cfg = make_cfg(fx / "tiny_tp1.stator", /*cuda_graphs=*/true, SpecMode::Off, 0u);
    std::unique_ptr<NemoChonkEngine> eng;
    CHECK_OK(open_engine(cfg, &eng));
    if (!eng) return;

    const uint32_t V = eng->config().vocab_size;

    // Debug reference for greedy submit comparison
    NcDebugOptions dg{};
    dg.new_tokens = 8u;
    NcDebugResult ref_g;
    CHECK_OK(eng->debug_generate(prompt_ids, dg, &ref_g));

    CHECK_OK(eng->start());
    CHECK(eng->is_ready());

    // 5a. submit() greedy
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

    // 5b. submit() T > 0 seeded reproducibility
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

    // 5c. eval_prompt_logprobs()
    PromptLogprobsResult lp;
    CHECK_OK(eng->eval_prompt_logprobs(prompt_ids, 5u, &lp));
    CHECK(lp.rows.size() == prompt_ids.size() && lp.rows[0].empty());
    uint32_t lp_well_formed = 0u, lp_top1 = 0u;
    for (size_t j = 1u; j < lp.rows.size(); ++j) {
        const auto& row = lp.rows[j];
        if (row.size() >= 5u && row[0].rank == 1) ++lp_well_formed;
        if (!row.empty() && golden_prefill.size() == prompt_ids.size() * V) {
            const float*  g_row = &golden_prefill[(j - 1u) * V];
            const int32_t want  = argmax_row(g_row, V);
            if (row[0].token_id == want || (g_row[want] - g_row[row[0].token_id] < 2e-2f)) ++lp_top1;
        }
    }
    std::printf("  [logprobs]      rows=%zu well_formed=%u top1=%u/%zu eval_ms=%.1f\n", lp.rows.size(), lp_well_formed,
                lp_top1, lp.rows.size() - 1u, lp.eval_ms);
    CHECK(lp_well_formed == prompt_ids.size() - 1u);
    CHECK(lp_top1 == prompt_ids.size() - 1u);

    // 5d. slots_status(), metrics_snapshot(), server_info()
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
    CHECK(si.bundle_format_version == kFormatVersionV2);
    CHECK(si.spec_mode == "off");
    CHECK(si.tp_size == 1u);

    eng->stop();
    CHECK(!eng->is_ready());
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
    test_serving_contract(scratch, prompt_ids, golden_prefill);
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    std::printf("\n%s: test_nc_forward %d checks, %d failures (%.1f s)\n", g_fail ? "FAIL" : "PASS", g_checks, g_fail,
                secs);
    return g_fail ? 1 : 0;
}
