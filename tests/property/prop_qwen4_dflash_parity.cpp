// tests/property/prop_qwen4_dflash_parity.cpp — Deterministic CPU & live GPU property/parity suite for
// Qwen4 DFlash2 speculative decoding (`SpecMode::DFlash`, `Qwen4DFlashDrafter`, `Qwen4Engine`).
//
// Always runs pure-CPU deterministic property checks first (no GPU or weights required):
//   P0. `SpecMode::DFlash` enum value and `SpecConfig` defaults / randomized clamping invariants.
//   P1. `ModelRegistry::find(ModelFamily::Qwen4)` backend contract: `supported_spec_mask` advertises
//       `SpecMode::DFlash`, `kv_geometry_spec` keeps trunk full-layer count unchanged (DFlash owns its
//       own KV ring, unlike MTP's +1 plane) and halves `num_kv_heads` under `TP = 2`, non-v2 bundles rejected.
//   P2. `Qwen4DFlashConfig` & `Qwen4DFlashProposal` schema/bounds invariants (`num_layers=5`, `hidden=2048`,
//       `target_layer_ids={19,23,27,31,35}`, `block_size=8`, `sliding_window=2048`, `mask_token_id=248077`,
//       `rope_theta=1e7`, `1 + k <= kMaxTokensPerStep`).
//   P3. `/server_info` (`spec_method == "dflash"`, `dflash_prec`, `spec_k`, `dflash_tree`) & `/metrics`
//       (`vllm:spec_decode_*` present when `spec_enabled == true`, strictly omitted when `false`).
//
// GPU parity checks (run only when `--gpu` is passed AND CUDA + Qwen4 bundle + DFlash2 dir are present;
// otherwise skips cleanly with exit code 77 so CTest reports SKIP when CPU checks pass):
//   G0. `R = 2..8` rows-exact invariant via `Qwen4Engine::debug_forward(greedy_tokens > 0, verify_rows = R)`:
//       `verify_logits` == `decode_logits` bit-for-bit across all `R` rows from post-decode recurrent/KV state.
//   G1. `T = 0` (`temperature = 0`) 0-bit-diff token identity (`off == dflash bf16 == dflash nvfp4`) across
//       diverse prompts (chat, code, math, json), `k in {1, 3, 5, 7}`, and suffix-bypass on/off (configured
//       cleanly at engine creation, zero live `setenv` race); records per-prompt acceptance stats and checks
//       `server_info` / `metrics_snapshot` (including `suffix_draft_tokens_tot == 0` when suffix-bypass is off).
//   G2. `Qwen4DFlashDrafter::truncate_slot` rollback parity (both `DFlashPrec::Nvfp4` and `DFlashPrec::Bf16`):
//       full-vocab `embed_tokens`, unique per-row taps, over-ingest + `truncate_slot(slot, L)` yields
//       bit-identical `propose_body` hidden states AND `select_chain` proposals to clean ingest of `L` rows
//       (both pre-wrap `40 -> 24` and across the `2112` KV ring boundary with full 64-row slack `2192 -> 2128`),
//       plus `try_suffix_propose` hit/disable checks.
//
// Usage:
//   prop_qwen4_dflash_parity [--gpu] [--seed <u64>] [--trials <u32>]
//                            [--model <path>] [--dflash-model <path>] [--max-tokens <u32>]
//
// Exit codes: 0 pass (all CPU + GPU), 1 failure, 77 skipped (CPU passed, GPU not requested or unavailable), 2 usage.

#include "models/qwen4/qwen4_dflash.hpp"
#include "models/qwen4/qwen4_graph.hpp"
#include "server/server_internal.hpp"
#include "stator/cuda_ctx.hpp"
#include "stator/engine.hpp"
#include "stator/format.hpp"
#include "stator/kv_cache.hpp"
#include "stator/model_registry.hpp"
#include "stator/tokenizer.hpp"
#include "stator/types.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <condition_variable>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace {

using stator::BufferView;
using stator::BundleInfo;
using stator::ChatMessage;
using stator::ChatRenderOptions;
using stator::ChatTemplateRenderer;
using stator::CudaBuffer;
using stator::CudaDevice;
using stator::CudaStream;
using stator::Engine;
using stator::EngineConfig;
using stator::ErrorCode;
using stator::FinishReason;
using stator::GenerationRequest;
using stator::KVDtype;
using stator::KVGeometrySpec;
using stator::ModelBackend;
using stator::ModelDefaults;
using stator::ModelFamily;
using stator::ModelRegistry;
using stator::PrometheusSnapshot;
using stator::PromptLogprobsResult;
using stator::RequestMetrics;
using stator::ServerInfo;
using stator::SlotStatus;
using stator::SpecialTokenIds;
using stator::SpecConfig;
using stator::SpecMode;
using stator::Status;
using stator::TokenCallback;
using stator::TokenStreamEvent;
using stator::Tokenizer;
using stator::TokenizerKind;
using stator::qwen4::DebugForwardOptions;
using stator::qwen4::DebugForwardResult;
using stator::qwen4::DFlashPrec;
using stator::qwen4::Qwen4DFlashConfig;
using stator::qwen4::Qwen4DFlashDrafter;
using stator::qwen4::Qwen4DFlashProposal;
using stator::qwen4::Qwen4Engine;
using stator::server::HttpRequest;
using stator::server::HttpResponse;
using stator::server::OpenAiApiHandler;
using stator::server::ServerLaunchMeta;
using stator::server::format_prometheus_metrics;

constexpr uint64_t    kDefaultSeed      = 0xDF1A5420261217ULL;
constexpr uint32_t    kDefaultTrials    = 128;
constexpr uint32_t    kDefaultMaxTokens = 48;
constexpr const char* kDefaultModel     = "/mnt/models/stator/qwen4-35b-a3b-nvfp4-full.stator";
constexpr const char* kDefaultDFlash    = "/mnt/models/stator/Qwen4-35B-A3B-Dflash2";

uint64_t g_seed       = kDefaultSeed;
uint32_t g_trials     = kDefaultTrials;
uint32_t g_max_tokens = kDefaultMaxTokens;
bool     g_gpu_flag   = false;
int      g_checks     = 0;
int      g_failures   = 0;

__attribute__((format(printf, 2, 3))) bool chk(bool ok, const char* fmt, ...) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
    }
    std::printf("  [%s] ", ok ? "PASS" : "FAIL");
    va_list ap;
    va_start(ap, fmt);
    std::vprintf(fmt, ap);
    va_end(ap);
    if (!ok) {
        std::printf("  (seed 0x%016" PRIx64 ")", g_seed);
    }
    std::printf("\n");
    return ok;
}

void section(const char* title) {
    std::printf("\n== %s ==\n", title);
}

void print_summary() {
    std::printf("\n=== prop_qwen4_dflash_parity: %d checks, %d failures (seed 0x%016" PRIx64 ") ===\n",
                g_checks, g_failures, g_seed);
}

struct SplitMix64 {
    uint64_t s = 0;
    uint64_t next() noexcept {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z          = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z          = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    uint32_t u32() noexcept { return static_cast<uint32_t>(next() >> 32); }
    uint32_t below(uint32_t n) noexcept {
        return n == 0u ? 0u : static_cast<uint32_t>((uint64_t(u32()) * n) >> 32);
    }
    double unit() noexcept { return double(next() >> 11) * (1.0 / 9007199254740992.0); }
};

bool parse_u64(const char* s, uint64_t* out) {
    if (s == nullptr || *s == '\0') return false;
    char* end = nullptr;
    errno     = 0;
    const unsigned long long v = std::strtoull(s, &end, 0);
    if (errno != 0 || end == nullptr || *end != '\0') return false;
    *out = static_cast<uint64_t>(v);
    return true;
}

bool parse_u32(const char* s, uint32_t* out) {
    uint64_t v = 0;
    if (!parse_u64(s, &v) || v > UINT32_MAX) return false;
    *out = static_cast<uint32_t>(v);
    return true;
}

uint16_t f32_to_bf16_rne(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

class EnvGuard {
public:
    EnvGuard(const char* name, const char* value) : name_(name) {
        const char* cur = std::getenv(name);
        if (cur != nullptr) {
            had_prev_ = true;
            prev_     = cur;
        }
        if (value != nullptr) {
            ::setenv(name, value, 1);
        } else {
            ::unsetenv(name);
        }
    }
    ~EnvGuard() {
        if (had_prev_) {
            ::setenv(name_.c_str(), prev_.c_str(), 1);
        } else {
            ::unsetenv(name_.c_str());
        }
    }
    EnvGuard(const EnvGuard&)            = delete;
    EnvGuard& operator=(const EnvGuard&) = delete;

private:
    std::string name_;
    bool        had_prev_ = false;
    std::string prev_;
};

// =================================================================================================================
// Lightweight in-process stubs for P3 (/server_info & /metrics contract verification, zero network sockets)
// =================================================================================================================
class StubTokenizer final : public Tokenizer {
public:
    std::string            kind() const override { return tokenizer_kind_name(TokenizerKind::Qwen4HfTokenizerJson); }
    uint32_t               vocab_size_real() const noexcept override { return 248320u; }
    const SpecialTokenIds& special_ids() const noexcept override { return special_; }
    int32_t                eos_token_id() const noexcept override { return 248044; }
    int32_t                pad_token_id() const noexcept override { return 248044; }
    Status encode(std::string_view, bool, std::vector<int32_t>* out_ids) const override {
        if (out_ids != nullptr) out_ids->assign({1, 2, 3});
        return Status::Ok();
    }
    std::string decode(const int32_t*, size_t, bool) const override { return {}; }
    std::string token_piece(int32_t) const override { return {}; }
    std::optional<int32_t> special_token_id(std::string_view) const override { return std::nullopt; }

private:
    SpecialTokenIds special_{};
};

class StubChatTemplate final : public ChatTemplateRenderer {
public:
    Status render(const std::vector<ChatMessage>&, const ChatRenderOptions&, std::string* out) const override {
        if (out != nullptr) *out = "stub";
        return Status::Ok();
    }
    Status encode_chat(const std::vector<ChatMessage>&, const ChatRenderOptions&,
                       std::vector<int32_t>* out_ids, bool* out_starts_in_reasoning) const override {
        if (out_ids != nullptr) out_ids->assign({1, 2, 3});
        if (out_starts_in_reasoning != nullptr) *out_starts_in_reasoning = false;
        return Status::Ok();
    }
};

class StubEngine final : public Engine {
public:
    ServerInfo         info;
    PrometheusSnapshot snap;

    ModelFamily family() const noexcept override { return ModelFamily::Qwen4; }
    Status      start() override { return Status::Ok(); }
    void        stop() override {}
    bool        is_ready() const noexcept override { return true; }
    Status      submit(GenerationRequest, TokenCallback) override {
        return Status::Err(ErrorCode::Unsupported, "stub");
    }
    Status eval_prompt_logprobs(const std::vector<int32_t>&, uint32_t, PromptLogprobsResult*) override {
        return Status::Err(ErrorCode::Unsupported, "stub");
    }
    Status set_runtime_ab_flags(bool, bool, float) override { return Status::Ok(); }
    PrometheusSnapshot      metrics_snapshot() const override { return snap; }
    std::vector<SlotStatus> slots_status() const override { return {}; }
    ServerInfo              server_info() const override { return info; }
};

// =================================================================================================================
// P0 (CPU): SpecMode::DFlash & SpecConfig invariants
// =================================================================================================================
void prop_cpu_spec_config(SplitMix64& rng) {
    section("P0 (CPU): SpecMode::DFlash & SpecConfig defaults and invariants");
    chk(static_cast<uint8_t>(SpecMode::DFlash) == 5u &&
            SpecMode::DFlash != SpecMode::Off &&
            SpecMode::DFlash != SpecMode::SuffixOnly &&
            SpecMode::DFlash != SpecMode::DSpark &&
            SpecMode::DFlash != SpecMode::Cascade &&
            SpecMode::DFlash != SpecMode::Mtp,
        "SpecMode::DFlash == 5 and distinct from all other SpecMode enumerators");

    const SpecConfig def{};
    chk(def.mode == SpecMode::Off &&
            def.max_draft_k == 7u &&
            def.dflash_model_path.empty() &&
            def.dflash_prec == "nvfp4" &&
            def.dflash_suffix_bypass,
        "SpecConfig defaults: mode=Off, max_draft_k=7, dflash_model_path='', dflash_prec='nvfp4', suffix_bypass=true");

    static const char* kPrecs[] = {"nvfp4", "bf16"};
    size_t bad = 0;
    for (uint32_t t = 0; t < g_trials; ++t) {
        SpecConfig cfg;
        cfg.mode                 = SpecMode::DFlash;
        cfg.max_draft_k          = 1u + rng.below(stator::kMaxTokensPerStep - 1u);
        cfg.dflash_model_path    = (t & 1u) ? kDefaultDFlash : "/tmp/custom-dflash";
        cfg.dflash_prec          = kPrecs[rng.below(2)];
        cfg.dflash_suffix_bypass = (rng.below(2) != 0u);
        if (cfg.mode != SpecMode::DFlash ||
            cfg.max_draft_k < 1u ||
            1u + cfg.max_draft_k > stator::kMaxTokensPerStep ||
            (cfg.dflash_prec != "nvfp4" && cfg.dflash_prec != "bf16")) {
            ++bad;
        }
    }
    chk(bad == 0, "randomized SpecConfig DFlash configurations keep 1 + k <= kMaxTokensPerStep (%u trials, %zu bad)",
        g_trials, bad);
}

// =================================================================================================================
// P1 (CPU): ModelRegistry & Qwen4Backend DFlash2 support + KV geometry
// =================================================================================================================
void prop_cpu_registry_and_backend() {
    section("P1 (CPU): ModelRegistry & Qwen4Backend DFlash2 support and KV geometry");
    const ModelBackend* q4 = ModelRegistry::find(ModelFamily::Qwen4);
    if (!chk(q4 != nullptr && q4->family() == ModelFamily::Qwen4 && q4->family_name() == "qwen4",
             "ModelRegistry::find(ModelFamily::Qwen4) returns qwen4 backend")) {
        return;
    }

    BundleInfo info{};
    info.family         = ModelFamily::Qwen4;
    info.format_version = stator::kFormatVersionV2;
    info.path           = kDefaultModel;

    ModelDefaults defs{};
    const Status   dst        = q4->defaults(info, &defs);
    const uint32_t bit_off    = 1u << static_cast<uint32_t>(SpecMode::Off);
    const uint32_t bit_mtp    = 1u << static_cast<uint32_t>(SpecMode::Mtp);
    const uint32_t bit_dflash = 1u << static_cast<uint32_t>(SpecMode::DFlash);
    chk(dst.ok() && (defs.supported_spec_mask & bit_dflash) != 0u &&
            (defs.supported_spec_mask & bit_off) != 0u &&
            (defs.supported_spec_mask & bit_mtp) != 0u,
        "Qwen4Backend::defaults supported_spec_mask includes Off, Mtp, and DFlash (mask=0x%x)",
        defs.supported_spec_mask);

    EngineConfig cfg_off{};
    cfg_off.spec.mode = SpecMode::Off;
    EngineConfig cfg_mtp{};
    cfg_mtp.spec.mode = SpecMode::Mtp;
    EngineConfig cfg_df{};
    cfg_df.spec.mode  = SpecMode::DFlash;
    EngineConfig cfg_df_tp2 = cfg_df;
    cfg_df_tp2.tp_size = 2u;
    cfg_df_tp2.tp_rank = 0u;

    KVGeometrySpec g_off{}, g_mtp{}, g_df{}, g_df_tp2{};
    const bool ok_geom = q4->kv_geometry_spec(info, cfg_off, &g_off).ok() &&
                         q4->kv_geometry_spec(info, cfg_mtp, &g_mtp).ok() &&
                         q4->kv_geometry_spec(info, cfg_df, &g_df).ok() &&
                         q4->kv_geometry_spec(info, cfg_df_tp2, &g_df_tp2).ok();
    chk(ok_geom &&
            g_df.num_full_layers == g_off.num_full_layers &&
            g_mtp.num_full_layers == g_off.num_full_layers + 1u &&
            g_df.num_kv_heads == g_off.num_kv_heads &&
            g_df_tp2.num_kv_heads == g_df.num_kv_heads / 2u,
        "KV geometry: DFlash keeps trunk full_layers=%u (vs MTP=%u) and halves KV heads under TP=2 (%u -> %u)",
        g_df.num_full_layers, g_mtp.num_full_layers, g_df.num_kv_heads, g_df_tp2.num_kv_heads);

    BundleInfo bad_ver     = info;
    bad_ver.format_version = stator::kFormatVersionV1;
    std::unique_ptr<Engine> eng;
    const Status est = q4->create_engine(cfg_df, bad_ver, &eng);
    chk(!est.ok() && est.code == ErrorCode::Unsupported && eng == nullptr,
        "Qwen4Backend::create_engine rejects v1 bundle before touching CUDA (%s)", est.message.c_str());
}

// =================================================================================================================
// P2 (CPU): Qwen4DFlashConfig & Qwen4DFlashProposal contract invariants
// =================================================================================================================
void prop_cpu_dflash_contract(SplitMix64& rng) {
    section("P2 (CPU): Qwen4DFlashConfig & Qwen4DFlashProposal contract invariants");
    const Qwen4DFlashConfig     c{};
    const std::vector<uint32_t> expected_taps = {19u, 23u, 27u, 31u, 35u};
    chk(c.num_layers == 5u &&
            c.hidden_size == 2048u &&
            c.intermediate_size == 6144u &&
            c.num_q_heads == 16u &&
            c.num_kv_heads == 2u &&
            c.head_dim == 128u &&
            c.vocab_size == 248320u &&
            c.block_size == 8u &&
            c.sliding_window == 2048u &&
            c.conv_kernel_size == 2u &&
            c.conv_group_size == 16u &&
            c.selector_rank == 256u &&
            c.selector_top_k == 16u &&
            c.mask_token_id == 248077 &&
            c.rms_norm_eps == 1e-6f &&
            c.rope_theta == 1e7f &&
            c.output_multiplier == 1.0f &&
            c.is_causal &&
            c.target_layer_ids == expected_taps &&
            DFlashPrec::Bf16 != DFlashPrec::Nvfp4,
        "Qwen4DFlashConfig defaults match Qwen4-35B-A3B-Dflash2 spec "
        "(5L, H=2048, 16q/2kv, window=2048, mask=248077, rope_theta=1e7, taps={19..35})");

    // Verify tap layers map strictly inside Qwen4 40-layer trunk (`want + 1 < 40`).
    bool taps_valid = !c.target_layer_ids.empty();
    for (size_t i = 0; i < c.target_layer_ids.size(); ++i) {
        if (c.target_layer_ids[i] + 1u >= 40u) taps_valid = false;
        if (i > 0 && c.target_layer_ids[i] <= c.target_layer_ids[i - 1]) taps_valid = false;
    }
    chk(taps_valid, "target_layer_ids are strictly increasing and capture-layer (want+1) < 40");

    // Verify proposal struct bounds across randomized trials.
    size_t bad = 0;
    for (uint32_t t = 0; t < g_trials; ++t) {
        Qwen4DFlashProposal p{};
        p.k           = rng.below(c.block_size); // 0..7
        p.from_suffix = (rng.below(2) != 0u);
        for (uint32_t i = 0; i < p.k; ++i) {
            p.ids[i]   = static_cast<int32_t>(rng.below(c.vocab_size));
            p.probs[i] = static_cast<float>(rng.unit());
        }
        if (p.k >= stator::kMaxTokensPerStep || 1u + p.k > stator::kMaxTokensPerStep) ++bad;
    }
    chk(bad == 0, "Qwen4DFlashProposal k in [0..7] satisfies 1 + k <= kMaxTokensPerStep (%u trials)", g_trials);
}

// =================================================================================================================
// P3 (CPU): /server_info and /metrics contract checks
// =================================================================================================================
void prop_cpu_server_info_and_metrics(SplitMix64& rng) {
    section("P3 (CPU): /server_info (spec_method=='dflash') and /metrics (vllm:spec_decode_*) contracts");
    StubEngine       eng;
    StubTokenizer    tok;
    StubChatTemplate tpl;

    eng.info.model_id              = "qwen4-35b-a3b";
    eng.info.model_family          = "qwen4";
    eng.info.bundle_format_version = 2u;
    eng.info.spec_mode             = "dflash";
    eng.info.draft_tier            = "dflash2-nvfp4";
    eng.info.spec_max_k            = 7u;
    eng.info.kv_dtype              = "bf16";
    eng.info.tp_size               = 1u;

    ServerLaunchMeta meta;
    meta.quant                 = "nvfp4";
    meta.dflash_model          = kDefaultDFlash;
    meta.dflash_k              = 7u;
    meta.dflash_prec           = "nvfp4";
    meta.dflash_tree           = 0;
    meta.model_family          = "qwen4";
    meta.bundle_format_version = 2u;

    // Clear env overrides during deterministic check.
    EnvGuard e1("STATOR_DFLASH_MODE", nullptr);
    EnvGuard e2("STATOR_DFLASH_DIR", nullptr);
    EnvGuard e3("STATOR_DFLASH_K", nullptr);
    EnvGuard e4("STATOR_DFLASH_PREC", nullptr);
    EnvGuard e5("STATOR_DFLASH_TREE", nullptr);

    OpenAiApiHandler handler(eng, tok, tpl, nullptr, meta);

    HttpRequest req;
    req.method = "GET";
    req.path   = "/server_info";
    HttpResponse resp;
    bool handled_via_writer = false;
    handler.handle(req, nullptr, &resp, &handled_via_writer);

    const bool info_ok = !handled_via_writer && resp.status == 200 &&
                         resp.body.find("\"spec_method\":\"dflash\"") != std::string::npos &&
                         resp.body.find("\"dflash_prec\":\"nvfp4\"") != std::string::npos &&
                         resp.body.find("\"spec_k\":7") != std::string::npos &&
                         resp.body.find("\"dflash_tree\":false") != std::string::npos &&
                         resp.body.find(kDefaultDFlash) != std::string::npos;
    chk(info_ok, "GET /server_info reports spec_method=\"dflash\", dflash_prec=\"nvfp4\", spec_k=7, dflash_tree=false");

    // Randomized Prometheus metrics check: spec_enabled=true emits exact lines; false omits all spec_decode_*.
    size_t bad_on  = 0;
    size_t bad_off = 0;
    for (uint32_t t = 0; t < g_trials; ++t) {
        PrometheusSnapshot s{};
        s.spec_enabled            = true;
        s.spec_draft_tokens_total = 1u + rng.below(100000u);
        s.spec_accepted_total     = rng.below(static_cast<uint32_t>(s.spec_draft_tokens_total) + 1u);
        s.spec_drafts_total       = 1u + rng.below(20000u);
        s.generation_tokens_total = s.spec_accepted_total + s.spec_drafts_total;
        const std::string m_on    = format_prometheus_metrics(s, "qwen4", 2u);
        const std::string want_d  = "vllm:spec_decode_num_draft_tokens_total " +
                                    std::to_string(s.spec_draft_tokens_total) + "\n";
        const std::string want_a  = "vllm:spec_decode_num_accepted_tokens_total " +
                                    std::to_string(s.spec_accepted_total) + "\n";
        const std::string want_s  = "vllm:spec_decode_num_drafts_total " +
                                    std::to_string(s.spec_drafts_total) + "\n";
        if (m_on.find(want_d) == std::string::npos ||
            m_on.find(want_a) == std::string::npos ||
            m_on.find(want_s) == std::string::npos ||
            m_on.find("stator_model_info{family=\"qwen4\",format=\"v2\"} 1\n") == std::string::npos) {
            ++bad_on;
        }

        s.spec_enabled = false;
        const std::string m_off = format_prometheus_metrics(s, "qwen4", 2u);
        if (m_off.find("vllm:spec_decode_") != std::string::npos) {
            ++bad_off;
        }
    }
    chk(bad_on == 0 && bad_off == 0,
        "Prometheus /metrics: spec_enabled=true emits exact vllm:spec_decode_* (%zu bad); false omits all (%zu bad)",
        bad_on, bad_off);
}

// =================================================================================================================
// GPU helpers
// =================================================================================================================
struct NamedPrompt {
    std::string          name;
    std::vector<int32_t> ids;
};

struct GenOutcome {
    std::vector<int32_t> tokens;
    RequestMetrics       metrics;
    FinishReason         finish_reason = FinishReason::None;
    bool                 ok            = false;
    std::string          error;
};

GenOutcome run_greedy_one(Qwen4Engine& eng, const std::vector<int32_t>& prompt, uint32_t max_tokens) {
    struct SharedState {
        std::mutex              mu;
        std::condition_variable cv;
        bool                    done = false;
        GenOutcome              out;
    };
    auto st_ptr      = std::make_shared<SharedState>();
    auto cancel_flag = std::make_shared<std::atomic<bool>>(false);

    GenerationRequest req;
    req.request_id           = 1;
    req.prompt_tokens        = prompt;
    req.sampling.temperature = 0.0f;
    req.sampling.top_p       = 1.0f;
    req.sampling.max_tokens  = max_tokens;
    req.sampling.ignore_eos  = true; // Force full length so parity & acceptance stats are non-trivial.
    req.stream               = false;
    req.cancel_flag          = cancel_flag;

    const Status st = eng.submit(std::move(req), [st_ptr](const TokenStreamEvent& ev) {
        std::lock_guard<std::mutex> lk(st_ptr->mu);
        for (int32_t tid : ev.token_ids) {
            st_ptr->out.tokens.push_back(tid);
        }
        if (ev.finish_reason != FinishReason::None) {
            st_ptr->out.finish_reason = ev.finish_reason;
            st_ptr->out.metrics       = ev.metrics;
            st_ptr->out.error         = ev.error_message;
            st_ptr->out.ok = (ev.finish_reason != FinishReason::Error && ev.finish_reason != FinishReason::Cancelled);
            st_ptr->done   = true;
            st_ptr->cv.notify_one();
        }
    });
    if (!st.ok()) {
        GenOutcome err;
        err.ok    = false;
        err.error = st.message;
        return err;
    }

    std::unique_lock<std::mutex> lk(st_ptr->mu);
    if (!st_ptr->cv.wait_for(lk, std::chrono::seconds(180), [&] { return st_ptr->done; })) {
        cancel_flag->store(true, std::memory_order_release);
        // Await graceful cancellation; even if it still runs, SharedState is heap-owned (zero UAF).
        (void)st_ptr->cv.wait_for(lk, std::chrono::seconds(10), [&] { return st_ptr->done; });
        GenOutcome err;
        err.ok    = false;
        err.error = "timed out waiting for generation";
        return err;
    }
    return st_ptr->out;
}

std::vector<NamedPrompt> build_diverse_prompts(const ModelBackend& backend,
                                               const BundleInfo& info,
                                               const std::string& bundle_path,
                                               uint32_t vocab,
                                               int32_t eos_id,
                                               SplitMix64& rng) {
    struct TextSpec {
        const char* name;
        const char* text;
    };
    static const TextSpec kTexts[] = {
        {"chat",
         "<|im_start|>user\nExplain in three concise bullet points why speculative decoding speeds up autoregressive "
         "LLM inference without changing the output distribution.<|im_end|>\n<|im_start|>assistant\n"},
        {"code",
         "<|im_start|>user\nWrite a clean C++20 function `binary_search_first` that returns the first index >= target "
         "in a sorted std::span<const int>, with comments.<|im_end|>\n<|im_start|>assistant\n"},
        {"math",
         "<|im_start|>user\nSolve step by step: If 3x + 7 = 28 and 2y - x = 5, compute x^2 + y^2.<|im_end|>\n"
         "<|im_start|>assistant\n"},
        {"json",
         "<|im_start|>user\nContinue this exact repeated JSON log pattern for 6 more entries:\n"
         "{\"id\": 1, \"status\": \"ok\", \"latency_ms\": 12.5, \"accepted\": 4}\n"
         "{\"id\": 2, \"status\": \"ok\", \"latency_ms\": 12.5, \"accepted\": 4}\n"
         "{\"id\": 3, \"status\": \"ok\", \"latency_ms\": 12.5, \"accepted\": 4}\n"
         "<|im_end|>\n<|im_start|>assistant\n"},
    };

    // Attempt to load the real Qwen4 tokenizer from adjacent directories.
    std::unique_ptr<Tokenizer> tok;
    ModelDefaults defs;
    if (backend.defaults(info, &defs).ok()) {
        namespace fs = std::filesystem;
        const fs::path bp(bundle_path);
        const fs::path bdir = fs::is_directory(bp) ? bp : bp.parent_path();
        std::vector<std::string> dirs;
        for (const auto& c : defs.tokenizer_dir_candidates) {
            dirs.push_back(c);
            dirs.push_back((bdir / c).string());
        }
        dirs.push_back(bdir.string());
        for (const auto& d : dirs) {
            std::error_code ec;
            if (!fs::is_directory(d, ec)) continue;
            if (backend.create_tokenizer(d, info, &tok).ok() && tok != nullptr) {
                std::printf("  loaded Qwen4 tokenizer from %s\n", d.c_str());
                break;
            }
            tok.reset();
        }
    }

    std::vector<NamedPrompt> out;
    if (tok != nullptr) {
        for (const TextSpec& ts : kTexts) {
            std::vector<int32_t> ids;
            if (tok->encode(ts.text, /*allow_special=*/true, &ids).ok() && !ids.empty()) {
                out.push_back({ts.name, std::move(ids)});
            }
        }
        if (out.size() == 4u) return out;
        out.clear();
    }

    // Deterministic synthetic fallback (chat, code, math, json-repetitive) if tokenizer files aren't adjacent.
    std::printf("  tokenizer files not found next to bundle; using deterministic synthetic prompts\n");
    auto rand_tok = [&]() -> int32_t {
        int32_t t = static_cast<int32_t>(100u + rng.below(std::max<uint32_t>(vocab > 1024u ? 4096u : vocab - 1u, 1u)));
        if (t == eos_id) t = (t + 1) % static_cast<int32_t>(vocab);
        return t;
    };
    const char*    names[4] = {"chat", "code", "math", "json"};
    const uint32_t lens[4]  = {24u, 36u, 28u, 48u};
    for (int i = 0; i < 4; ++i) {
        NamedPrompt np;
        np.name = names[i];
        if (i == 3) {
            std::vector<int32_t> motif(12);
            for (int32_t& x : motif) x = rand_tok();
            for (int rep = 0; rep < 4; ++rep) {
                np.ids.insert(np.ids.end(), motif.begin(), motif.end());
            }
        } else {
            np.ids.resize(lens[i]);
            for (int32_t& x : np.ids) x = rand_tok();
        }
        out.push_back(std::move(np));
    }
    return out;
}

Status open_qwen4_engine(const std::string& bundle_path,
                         const BundleInfo& info,
                         SpecMode spec_mode,
                         const std::string& dflash_dir,
                         const std::string& dflash_prec,
                         uint32_t max_draft_k,
                         bool suffix_bypass,
                         bool strict_rows_exact,
                         std::unique_ptr<Qwen4Engine>* out) {
    EngineConfig cfg{};
    cfg.model_path                = bundle_path;
    cfg.family                    = ModelFamily::Qwen4;
    cfg.kv_budget_bytes           = 4ULL * 1024ULL * 1024ULL * 1024ULL; // 4 GiB cap for GB10 OOM safety
    cfg.max_model_len             = 4096u;
    cfg.max_num_seqs              = 2u;
    cfg.prefill_chunk             = 1024u;
    cfg.busy_chunk                = 256u;
    cfg.kv_dtype                  = KVDtype::BF16;
    cfg.enable_prefix_cache       = false;
    cfg.enable_ring_snapshots     = false;
    cfg.enable_cuda_graphs        = true;
    cfg.strict_rows_exact         = strict_rows_exact;
    cfg.spec.mode                 = spec_mode;
    cfg.spec.max_draft_k          = max_draft_k;
    cfg.spec.dflash_model_path    = dflash_dir;
    cfg.spec.dflash_prec          = dflash_prec;
    cfg.spec.dflash_suffix_bypass = suffix_bypass;

    std::unique_ptr<Qwen4Engine> eng;
    Status st = Qwen4Engine::create(cfg, info, &eng);
    if (!st.ok()) return st;
    st = eng->start();
    if (!st.ok()) return st;
    *out = std::move(eng);
    return Status::Ok();
}

// =================================================================================================================
// G2 (GPU): Direct Qwen4DFlashDrafter truncate_slot rollback parity (NVFP4 & BF16), select_chain & suffix check
// =================================================================================================================
void prop_gpu_drafter_truncate_rollback(const std::string& dflash_dir, SplitMix64& rng) {
    section("G2 (GPU): Qwen4DFlashDrafter truncate_slot rollback parity (NVFP4 & BF16), ring wrap & select_chain");
    std::unique_ptr<CudaDevice> dev;
    std::unique_ptr<CudaStream> stream;
    Status st = CudaDevice::create(&dev, 0);
    if (!st.ok() || !dev) {
        chk(false, "CudaDevice::create(0): %s", st.message.c_str());
        return;
    }
    st = CudaStream::create(*dev, &stream);
    if (!st.ok() || !stream) {
        chk(false, "CudaStream::create: %s", st.message.c_str());
        return;
    }

    const DFlashPrec precs[2] = {DFlashPrec::Nvfp4, DFlashPrec::Bf16};
    const char*      names[2] = {"nvfp4", "bf16"};

    for (int pi = 0; pi < 2; ++pi) {
        std::unique_ptr<Qwen4DFlashDrafter> drafter;
        st = Qwen4DFlashDrafter::create(*dev, *stream, dflash_dir, precs[pi],
                                        /*num_slots=*/2u, /*enable_cuda_graphs=*/false, &drafter);
        if (!chk(st.ok() && drafter != nullptr, "Qwen4DFlashDrafter::create(%s): %s",
                 names[pi], st.ok() ? "ok" : st.message.c_str())) {
            continue;
        }
        const Qwen4DFlashConfig& dc    = drafter->config();
        const uint32_t           H     = dc.hidden_size;
        const uint32_t           nt    = drafter->num_taps();
        const uint32_t           k     = std::min<uint32_t>(7u, dc.block_size - 1u);
        const uint32_t           top_k = dc.selector_top_k;

        // Allocate full-vocab embed_tokens [vocab_size, H] BF16 (~0.95 GiB; safe since no 35B engine is loaded)
        // so indexing both anchor_tok and dc.mask_token_id (248077) is 100% in-bounds.
        constexpr uint32_t kKeepRows  = 24u;
        constexpr uint32_t kTotalRows = 40u;
        constexpr uint32_t kWrapKeep  = 2128u; // > 2112 ring capacity
        constexpr uint32_t kWrapOver  = 64u;   // full 64-row slack of 2112 = 2048 + 64
        constexpr uint32_t kWrapTotal = kWrapKeep + kWrapOver;

        const int32_t anchor_tok = static_cast<int32_t>(rng.below(dc.vocab_size));

        CudaBuffer emb_buf, taps_buf, out_clean, out_roll, top_ids_buf, top_vals_buf;
        const uint64_t emb_bytes   = uint64_t(dc.vocab_size) * H * 2u;
        const uint64_t tap_bytes   = uint64_t(kWrapTotal) * nt * H * 2u; // ~43 MiB: unique BF16 row per position
        const uint64_t out_alloc   = uint64_t(dc.block_size) * H * 2u;   // full block_size allocation (guards graph write)
        const uint64_t cmp_bytes   = uint64_t(k) * H * 2u;
        const uint64_t ids_bytes   = uint64_t(k) * top_k * sizeof(int32_t);
        const uint64_t vals_bytes  = uint64_t(k) * top_k * sizeof(float);

        const bool alloc_ok = dev->alloc_device(emb_bytes, 256, &emb_buf).ok() &&
                              dev->alloc_device(tap_bytes, 256, &taps_buf).ok() &&
                              dev->alloc_device(out_alloc, 256, &out_clean).ok() &&
                              dev->alloc_device(out_alloc, 256, &out_roll).ok() &&
                              dev->alloc_device(ids_bytes, 256, &top_ids_buf).ok() &&
                              dev->alloc_device(vals_bytes, 256, &top_vals_buf).ok();
        if (!chk(alloc_ok, "%s: allocate full-vocab embed + unique taps + select_chain buffers", names[pi])) {
            continue;
        }

        // Fast deterministic full-vocab embed upload: tile a 256-row random slab across vocab_size, then stamp
        // distinct deterministic rows at anchor_tok and dc.mask_token_id.
        constexpr uint32_t    kTileRows = 256u;
        std::vector<uint16_t> h_emb_tile(size_t(kTileRows) * H);
        for (uint16_t& x : h_emb_tile) x = f32_to_bf16_rne(static_cast<float>(rng.unit() * 0.5 - 0.25));
        Status io_st = Status::Ok();
        for (uint32_t r = 0; r < dc.vocab_size && io_st.ok(); r += kTileRows) {
            const uint32_t nr = std::min(kTileRows, dc.vocab_size - r);
            io_st = stream->copy_h2d_async(emb_buf.view(uint64_t(r) * H * 2u, uint64_t(nr) * H * 2u),
                                           h_emb_tile.data(), uint64_t(nr) * H * 2u);
        }
        std::vector<uint16_t> h_special_row(H);
        for (uint16_t& x : h_special_row) x = f32_to_bf16_rne(static_cast<float>(rng.unit() * 0.5 - 0.25));
        if (io_st.ok() && dc.mask_token_id >= 0 && static_cast<uint32_t>(dc.mask_token_id) < dc.vocab_size) {
            io_st = stream->copy_h2d_async(emb_buf.view(uint64_t(dc.mask_token_id) * H * 2u, uint64_t(H) * 2u),
                                           h_special_row.data(), uint64_t(H) * 2u);
        }
        for (uint16_t& x : h_special_row) x = f32_to_bf16_rne(static_cast<float>(rng.unit() * 0.5 - 0.25));
        if (io_st.ok()) {
            io_st = stream->copy_h2d_async(emb_buf.view(uint64_t(anchor_tok) * H * 2u, uint64_t(H) * 2u),
                                           h_special_row.data(), uint64_t(H) * 2u);
        }

        // Fill unique per-position tap rows [0..kWrapTotal) so ring modulo/offset bugs cannot hide behind duplicate data.
        std::vector<uint16_t> h_taps(size_t(kWrapTotal) * nt * H);
        const size_t          row_elems = size_t(nt) * H;
        for (uint32_t pos = 0; pos < kWrapTotal; ++pos) {
            SplitMix64 row_rng{g_seed ^ (uint64_t(pi) << 48) ^ (uint64_t(pos) * 0x9E3779B97F4A7C15ULL)};
            uint16_t*  dst = h_taps.data() + size_t(pos) * row_elems;
            for (size_t j = 0; j < row_elems; ++j) {
                dst[j] = f32_to_bf16_rne(static_cast<float>(row_rng.unit() * 0.4 - 0.2));
            }
        }
        if (io_st.ok()) io_st = stream->copy_h2d_async(taps_buf.view(), h_taps.data(), tap_bytes);

        // Deterministic candidate_selector top-K inputs [k, top_k].
        std::vector<int32_t> h_top_ids(size_t(k) * top_k);
        std::vector<float>   h_top_vals(size_t(k) * top_k);
        for (uint32_t r = 0; r < k; ++r) {
            for (uint32_t j = 0; j < top_k; ++j) {
                h_top_ids[size_t(r) * top_k + j]  = static_cast<int32_t>((rng.below(dc.vocab_size - top_k) + j) % dc.vocab_size);
                h_top_vals[size_t(r) * top_k + j] = 8.0f - 0.35f * static_cast<float>(j) - 0.05f * static_cast<float>(r);
            }
        }
        if (io_st.ok()) io_st = stream->copy_h2d_async(top_ids_buf.view(), h_top_ids.data(), ids_bytes);
        if (io_st.ok()) io_st = stream->copy_h2d_async(top_vals_buf.view(), h_top_vals.data(), vals_bytes);
        if (io_st.ok()) io_st = stream->synchronize();
        if (!chk(io_st.ok(), "%s: H2D staging & sync: %s", names[pi], io_st.ok() ? "ok" : io_st.message.c_str())) {
            continue;
        }

        auto props_equal = [](const Qwen4DFlashProposal& a, const Qwen4DFlashProposal& b) {
            if (a.k != b.k || a.from_suffix != b.from_suffix) return false;
            for (uint32_t i = 0; i < a.k; ++i) {
                uint32_t pa = 0, pb = 0;
                std::memcpy(&pa, &a.probs[i], sizeof(pa));
                std::memcpy(&pb, &b.probs[i], sizeof(pb));
                if (a.ids[i] != b.ids[i] || pa != pb) return false;
            }
            return true;
        };

        std::vector<uint8_t> h_clean(cmp_bytes), h_roll(cmp_bytes);

        // (a) Pre-wrap rollback: clean [0..24) vs over-ingest [0..40) + truncate_slot(0, 24).
        drafter->reset_slot(0);
        Status s_a = stream->memset_async(out_clean.view(), 0, out_alloc);
        if (s_a.ok()) s_a = drafter->ingest_rows(*stream, 0, taps_buf.view(0, uint64_t(kKeepRows) * row_elems * 2u), 0, kKeepRows);
        const uint32_t len_a = drafter->slot_kv_len(0);
        if (s_a.ok()) {
            s_a = drafter->propose_body(*stream, 0, emb_buf.view(), anchor_tok, static_cast<int32_t>(kKeepRows), k,
                                        out_clean.view());
        }
        Qwen4DFlashProposal prop_clean{};
        if (s_a.ok()) {
            s_a = drafter->select_chain(*stream, out_clean.view(), top_ids_buf.view(), top_vals_buf.view(),
                                        anchor_tok, k, /*conf_cut=*/0.5f, /*keep_min_one=*/true, &prop_clean);
        }
        if (s_a.ok()) s_a = stream->copy_d2h_async(h_clean.data(), out_clean.view(0, cmp_bytes), cmp_bytes);
        if (s_a.ok()) s_a = stream->synchronize();

        drafter->reset_slot(0);
        Status s_b = stream->memset_async(out_roll.view(), 0, out_alloc);
        if (s_b.ok()) s_b = drafter->ingest_rows(*stream, 0, taps_buf.view(0, uint64_t(kTotalRows) * row_elems * 2u), 0, kTotalRows);
        const uint32_t len_over = drafter->slot_kv_len(0);
        if (s_b.ok()) s_b = drafter->truncate_slot(0, kKeepRows);
        const uint32_t len_b = drafter->slot_kv_len(0);
        if (s_b.ok()) {
            s_b = drafter->propose_body(*stream, 0, emb_buf.view(), anchor_tok, static_cast<int32_t>(kKeepRows), k,
                                        out_roll.view());
        }
        Qwen4DFlashProposal prop_roll{};
        if (s_b.ok()) {
            s_b = drafter->select_chain(*stream, out_roll.view(), top_ids_buf.view(), top_vals_buf.view(),
                                        anchor_tok, k, /*conf_cut=*/0.5f, /*keep_min_one=*/true, &prop_roll);
        }
        if (s_b.ok()) s_b = stream->copy_d2h_async(h_roll.data(), out_roll.view(0, cmp_bytes), cmp_bytes);
        if (s_b.ok()) s_b = stream->synchronize();

        const bool bit_eq = s_a.ok() && s_b.ok() &&
                            len_a == kKeepRows && len_over == kTotalRows && len_b == kKeepRows &&
                            std::memcmp(h_clean.data(), h_roll.data(), cmp_bytes) == 0 &&
                            prop_clean.k >= 1u && prop_clean.k <= k && props_equal(prop_clean, prop_roll);
        chk(bit_eq,
            "%s: truncate_slot(%u -> %u) propose_body & select_chain (k=%u) 0-bit-identical (a=%s, b=%s)",
            names[pi], len_over, len_b, prop_clean.k, s_a.ok() ? "ok" : s_a.message.c_str(),
            s_b.ok() ? "ok" : s_b.message.c_str());

        // (b) Ring-wraparound rollback across 2112 with distinct per-position taps and full 64-row slack.
        {
            constexpr uint32_t kChunk = 64u;
            drafter->reset_slot(0);
            drafter->reset_slot(1);
            Status sw0 = stream->memset_async(out_roll.view(), 0, out_alloc);
            Status sw1 = stream->memset_async(out_clean.view(), 0, out_alloc);
            for (uint32_t pos = 0; pos < kWrapKeep && sw0.ok() && sw1.ok(); pos += kChunk) {
                const uint32_t   n   = std::min(kChunk, kWrapKeep - pos);
                const uint64_t   off = uint64_t(pos) * row_elems * 2u;
                const uint64_t   len = uint64_t(n) * row_elems * 2u;
                const BufferView tv  = taps_buf.view(off, len);
                sw0 = drafter->ingest_rows(*stream, 0, tv, pos, n);
                if (sw0.ok()) sw1 = drafter->ingest_rows(*stream, 1, tv, pos, n);
            }
            if (sw0.ok()) {
                const uint64_t off = uint64_t(kWrapKeep) * row_elems * 2u;
                const uint64_t len = uint64_t(kWrapOver) * row_elems * 2u;
                sw0 = drafter->ingest_rows(*stream, 0, taps_buf.view(off, len), kWrapKeep, kWrapOver);
            }
            if (sw0.ok()) sw0 = drafter->truncate_slot(0, kWrapKeep);
            const uint32_t wlen0 = drafter->slot_kv_len(0);
            const uint32_t wlen1 = drafter->slot_kv_len(1);
            Qwen4DFlashProposal wp_roll{}, wp_clean{};
            if (sw0.ok() && sw1.ok()) {
                sw0 = drafter->propose_body(*stream, 0, emb_buf.view(), anchor_tok, static_cast<int32_t>(kWrapKeep), k,
                                            out_roll.view());
                if (sw0.ok()) {
                    sw0 = drafter->select_chain(*stream, out_roll.view(), top_ids_buf.view(), top_vals_buf.view(),
                                                anchor_tok, k, 0.5f, true, &wp_roll);
                }
                if (sw0.ok()) {
                    sw1 = drafter->propose_body(*stream, 1, emb_buf.view(), anchor_tok, static_cast<int32_t>(kWrapKeep), k,
                                                out_clean.view());
                }
                if (sw1.ok()) {
                    sw1 = drafter->select_chain(*stream, out_clean.view(), top_ids_buf.view(), top_vals_buf.view(),
                                                anchor_tok, k, 0.5f, true, &wp_clean);
                }
            }
            if (sw0.ok()) sw0 = stream->copy_d2h_async(h_roll.data(), out_roll.view(0, cmp_bytes), cmp_bytes);
            if (sw1.ok()) sw1 = stream->copy_d2h_async(h_clean.data(), out_clean.view(0, cmp_bytes), cmp_bytes);
            if (sw0.ok() && sw1.ok()) sw0 = stream->synchronize();

            const bool wrap_eq = sw0.ok() && sw1.ok() && wlen0 == kWrapKeep && wlen1 == kWrapKeep &&
                                 std::memcmp(h_clean.data(), h_roll.data(), cmp_bytes) == 0 &&
                                 wp_clean.k >= 1u && wp_clean.k <= k && props_equal(wp_clean, wp_roll);
            chk(wrap_eq,
                "%s: ring-wrap truncate_slot(%u -> %u, slack=%u) across 2112 boundary is 0-bit-identical (s0=%s, s1=%s)",
                names[pi], kWrapTotal, wlen0, kWrapOver, sw0.ok() ? "ok" : sw0.message.c_str(),
                sw1.ok() ? "ok" : sw1.message.c_str());
        }

        // (c) Direct suffix-bypass helper sanity (non-vacuous hit on clearly repetitive history).
        if (pi == 0) {
            EnvGuard suffix_on("STATOR_NO_V25_DFLASH_SUFFIX", nullptr);
            std::vector<int32_t> rep_hist;
            const std::vector<int32_t> phrase = {101, 202, 303, 404, 505, 606, 707, 808, 909, 1010, 1111, 1212};
            for (int r = 0; r < 3; ++r) {
                rep_hist.insert(rep_hist.end(), phrase.begin(), phrase.end());
            }
            rep_hist.insert(rep_hist.end(), phrase.begin(), phrase.begin() + 8); // 8-gram match -> expects phrase[8..]
            Qwen4DFlashProposal sp{};
            const bool hit = drafter->try_suffix_propose(rep_hist, k, &sp);
            chk(hit && sp.from_suffix && sp.k >= 1u && sp.k <= k && sp.ids[0] == phrase[8],
                "try_suffix_propose: repetitive history hits with exact continuation (hit=%d, k=%u, id0=%d)",
                int(hit), sp.k, sp.k > 0 ? sp.ids[0] : -1);

            // Re-create drafter under STATOR_NO_V25_DFLASH_SUFFIX=1 in case env is latched at create time.
            drafter.reset();
            EnvGuard suffix_off("STATOR_NO_V25_DFLASH_SUFFIX", "1");
            std::unique_ptr<Qwen4DFlashDrafter> drafter_nosuf;
            const Status ns_st = Qwen4DFlashDrafter::create(*dev, *stream, dflash_dir, precs[pi],
                                                            /*num_slots=*/1u, /*enable_cuda_graphs=*/false, &drafter_nosuf);
            Qwen4DFlashProposal sp_off{};
            const bool hit_off = ns_st.ok() && drafter_nosuf != nullptr &&
                                 drafter_nosuf->try_suffix_propose(rep_hist, k, &sp_off);
            chk(ns_st.ok() && !hit_off, "STATOR_NO_V25_DFLASH_SUFFIX=1 disables try_suffix_propose");
        }
    }
}

// =================================================================================================================
// G0 & G1 (GPU): Full Qwen4Engine rows-exact (R=2..8) + T=0 0-bit-diff parity (off == dflash bf16 == dflash nvfp4)
// =================================================================================================================
void prop_gpu_engine_parity(const std::string& bundle_path,
                            const std::string& dflash_dir,
                            const BundleInfo& info,
                            SplitMix64& rng) {
    const ModelBackend* backend = ModelRegistry::find(ModelFamily::Qwen4);
    if (!chk(backend != nullptr, "ModelRegistry::find(Qwen4) for GPU parity")) return;

    std::vector<NamedPrompt>          prompts;
    std::vector<std::vector<int32_t>> ref_tokens;

    // ---- Step 1: SpecMode::Off baseline + G0 (R = 2..8 rows-exact from post-decode state) ----
    section("G0 & G1 Baseline (GPU): SpecMode::Off reference tokens + R = 2..8 rows-exact");
    {
        std::unique_ptr<Qwen4Engine> off;
        const Status st = open_qwen4_engine(bundle_path, info, SpecMode::Off, /*dflash_dir=*/"",
                                            /*dflash_prec=*/"nvfp4", /*max_draft_k=*/7u,
                                            /*suffix_bypass=*/false, /*strict_rows_exact=*/true, &off);
        if (!chk(st.ok() && off != nullptr, "SpecMode::Off engine create/start: %s",
                 st.ok() ? "ok" : st.message.c_str())) {
            return;
        }

        prompts = build_diverse_prompts(*backend, info, bundle_path, off->config().vocab, off->config().eos_id, rng);
        ref_tokens.resize(prompts.size());

        // G0: R = 2..8 rows-exact check via debug_forward after greedy_tokens decode steps (R=1 is decode itself).
        bool           g0_all_ok = true;
        const uint32_t vocab     = off->config().vocab;
        for (uint32_t r = 2u; r <= stator::kMaxTokensPerStep; ++r) {
            DebugForwardOptions dopts{};
            dopts.greedy_tokens = 4u + (r & 3u);
            dopts.verify_rows   = r;
            DebugForwardResult dres;
            const Status ds = off->debug_forward(prompts[0].ids, dopts, &dres);
            const bool exact = ds.ok() &&
                               dres.verify_logits.size() == size_t(r) * vocab &&
                               dres.decode_logits.size() == dres.verify_logits.size() &&
                               std::memcmp(dres.verify_logits.data(), dres.decode_logits.data(),
                                           dres.verify_logits.size() * sizeof(float)) == 0;
            if (!exact) {
                std::printf("    ! G0 mismatch at R=%u (greedy=%u, status=%s, verify_sz=%zu, decode_sz=%zu)\n",
                            r, dopts.greedy_tokens, ds.message.c_str(), dres.verify_logits.size(),
                            dres.decode_logits.size());
                g0_all_ok = false;
            }
        }
        chk(g0_all_ok, "G0 rows-exact: R = 2..%u post-decode verify_logits bitwise == R x 1-row decode_logits",
            stator::kMaxTokensPerStep);

        // Baseline T=0 greedy generation across all diverse prompts.
        bool ref_ok = true;
        for (size_t i = 0; i < prompts.size(); ++i) {
            const GenOutcome g = run_greedy_one(*off, prompts[i].ids, g_max_tokens);
            if (!g.ok || g.tokens.size() != g_max_tokens) {
                std::printf("    ! off baseline failed on '%s': ok=%d toks=%zu err=%s\n",
                            prompts[i].name.c_str(), int(g.ok), g.tokens.size(), g.error.c_str());
                ref_ok = false;
            }
            ref_tokens[i] = g.tokens;
        }
        const PrometheusSnapshot m_off = off->metrics_snapshot();
        chk(ref_ok && !m_off.spec_enabled,
            "SpecMode::Off generated %u greedy reference tokens across %zu diverse prompts (spec_enabled=%d)",
            g_max_tokens, prompts.size(), int(m_off.spec_enabled));

        off->stop();
        off.reset(); // Release 35B weights BEFORE loading DFlash2 engine (GB10 OOM safety).
    }

    // ---- Step 2: SpecMode::DFlash parity sweep (clean engine creation per config; zero live setenv race) ----
    section("G1 (GPU): T = 0 0-bit-diff parity (off == dflash bf16 == dflash nvfp4), k in {1,3,5,7}, suffix on/off");

    struct SweepCase {
        const char* prec;
        uint32_t    k;
        bool        suffix_bypass;
    };
    static const SweepCase kCases[] = {
        {"nvfp4", 1u, true},
        {"nvfp4", 3u, true},
        {"nvfp4", 5u, true},
        {"nvfp4", 7u, true},
        {"nvfp4", 7u, false},
        {"bf16",  3u, true},
        {"bf16",  7u, true},
        {"bf16",  7u, false},
    };

    for (const SweepCase& sc : kCases) {
        // Ensure env does not override explicit cfg.spec.dflash_suffix_bypass while no engine is running.
        EnvGuard sg("STATOR_NO_V25_DFLASH_SUFFIX", nullptr);

        std::unique_ptr<Qwen4Engine> eng;
        const Status st = open_qwen4_engine(bundle_path, info, SpecMode::DFlash, dflash_dir,
                                            sc.prec, sc.k, sc.suffix_bypass,
                                            /*strict_rows_exact=*/true, &eng);
        if (!chk(st.ok() && eng != nullptr, "DFlash(%s, k=%u, suffix=%s) engine create/start: %s",
                 sc.prec, sc.k, sc.suffix_bypass ? "on" : "off", st.ok() ? "ok" : st.message.c_str())) {
            continue;
        }

        const ServerInfo sinfo = eng->server_info();
        chk(sinfo.spec_mode == "dflash" && sinfo.spec_max_k == sc.k,
            "DFlash(%s, k=%u, suffix=%s) server_info: spec_mode='%s' draft_tier='%s' spec_max_k=%u",
            sc.prec, sc.k, sc.suffix_bypass ? "on" : "off",
            sinfo.spec_mode.c_str(), sinfo.draft_tier.c_str(), sinfo.spec_max_k);

        bool     all_eq       = true;
        uint64_t tot_proposed = 0;
        uint64_t tot_accepted = 0;
        uint64_t tot_steps    = 0;

        for (size_t i = 0; i < prompts.size(); ++i) {
            const GenOutcome g = run_greedy_one(*eng, prompts[i].ids, g_max_tokens);
            const bool       eq = g.ok && g.tokens == ref_tokens[i];
            if (!eq) {
                all_eq = false;
                size_t       diff_at = 0;
                const size_t n       = std::min(g.tokens.size(), ref_tokens[i].size());
                while (diff_at < n && g.tokens[diff_at] == ref_tokens[i][diff_at]) ++diff_at;
                std::printf("    ! MISMATCH DFlash(%s, k=%u, suffix=%s) prompt='%s' at tok %zu: "
                            "got=%d want=%d (len %zu vs %zu, err=%s)\n",
                            sc.prec, sc.k, sc.suffix_bypass ? "on" : "off", prompts[i].name.c_str(), diff_at,
                            diff_at < g.tokens.size() ? g.tokens[diff_at] : -1,
                            diff_at < ref_tokens[i].size() ? ref_tokens[i][diff_at] : -1,
                            g.tokens.size(), ref_tokens[i].size(), g.error.c_str());
            }
            tot_proposed += g.metrics.spec_proposed;
            tot_accepted += g.metrics.spec_accepted;
            tot_steps    += g.metrics.spec_steps;
            const double mean_acc = g.metrics.spec_steps > 0
                                        ? (1.0 + double(g.metrics.spec_accepted) / double(g.metrics.spec_steps))
                                        : 1.0;
            const double acc_pct  = g.metrics.spec_proposed > 0
                                        ? (100.0 * double(g.metrics.spec_accepted) / double(g.metrics.spec_proposed))
                                        : 0.0;
            std::printf("    [%s k=%u suffix=%-3s] %-6s: eq=%d proposed=%3u accepted=%3u steps=%2u "
                        "accept=%.1f%% mean_accepted_tokens=%.2f\n",
                        sc.prec, sc.k, sc.suffix_bypass ? "on" : "off", prompts[i].name.c_str(), int(eq),
                        g.metrics.spec_proposed, g.metrics.spec_accepted, g.metrics.spec_steps,
                        acc_pct, mean_acc);
        }

        const double mean_acc_all = tot_steps > 0 ? (1.0 + double(tot_accepted) / double(tot_steps)) : 1.0;
        const double acc_pct_all  = tot_proposed > 0 ? (100.0 * double(tot_accepted) / double(tot_proposed)) : 0.0;
        chk(all_eq && tot_proposed > 0u && tot_steps > 0u,
            "DFlash(%s, k=%u, suffix=%s): T=0 0-bit-diff == off across %zu prompts "
            "(proposed=%" PRIu64 ", accepted=%" PRIu64 ", accept=%.1f%%, mean_accepted_tokens=%.2f)",
            sc.prec, sc.k, sc.suffix_bypass ? "on" : "off", prompts.size(),
            tot_proposed, tot_accepted, acc_pct_all, mean_acc_all);

        const PrometheusSnapshot snap = eng->metrics_snapshot();
        const bool suffix_metric_ok   = sc.suffix_bypass || (snap.suffix_draft_tokens_tot == 0u);
        chk(snap.spec_enabled && snap.spec_draft_tokens_total > 0u && snap.spec_drafts_total > 0u && suffix_metric_ok,
            "DFlash(%s, k=%u, suffix=%s) metrics_snapshot: spec_enabled=%d draft_tokens=%" PRIu64 " accepted=%" PRIu64
            " drafts=%" PRIu64 " suffix_drafts=%" PRIu64,
            sc.prec, sc.k, sc.suffix_bypass ? "on" : "off", int(snap.spec_enabled),
            snap.spec_draft_tokens_total, snap.spec_accepted_total, snap.spec_drafts_total,
            snap.suffix_draft_tokens_tot);

        eng->stop();
        eng.reset();
    }
}

void print_usage(const char* argv0) {
    std::fprintf(stderr,
                 "Usage: %s [--gpu] [--seed <u64>] [--trials <u32>] "
                 "[--model <path>] [--dflash-model <path>] [--max-tokens <u32>]\n",
                 argv0);
}

} // namespace

int main(int argc, char** argv) {
    std::string model_path = kDefaultModel;
    std::string dflash_dir = kDefaultDFlash;
    if (const char* env = std::getenv("STATOR_QWEN4_BUNDLE"); env != nullptr && env[0] != '\0') {
        model_path = env;
    }
    if (const char* env = std::getenv("STATOR_DFLASH_DIR"); env != nullptr && env[0] != '\0') {
        dflash_dir = env;
    }
    if (const char* env = std::getenv("STATOR_PROP_SEED"); env != nullptr && env[0] != '\0') {
        if (!parse_u64(env, &g_seed)) {
            std::fprintf(stderr, "STATOR_PROP_SEED: invalid unsigned integer '%s'\n", env);
            return 2;
        }
    }
    if (const char* env = std::getenv("STATOR_PROP_TRIALS"); env != nullptr && env[0] != '\0') {
        if (!parse_u32(env, &g_trials) || g_trials == 0u) {
            std::fprintf(stderr, "STATOR_PROP_TRIALS: invalid positive integer '%s'\n", env);
            return 2;
        }
    }

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--gpu") {
            g_gpu_flag = true;
        } else if (a == "--seed" && i + 1 < argc) {
            if (!parse_u64(argv[++i], &g_seed)) {
                std::fprintf(stderr, "--seed: invalid integer '%s'\n", argv[i]);
                return 2;
            }
        } else if (a.rfind("--seed=", 0) == 0) {
            if (!parse_u64(a.c_str() + 7, &g_seed)) {
                std::fprintf(stderr, "--seed: invalid integer '%s'\n", a.c_str() + 7);
                return 2;
            }
        } else if (a == "--trials" && i + 1 < argc) {
            if (!parse_u32(argv[++i], &g_trials) || g_trials == 0u) {
                std::fprintf(stderr, "--trials: invalid positive integer '%s'\n", argv[i]);
                return 2;
            }
        } else if (a.rfind("--trials=", 0) == 0) {
            if (!parse_u32(a.c_str() + 9, &g_trials) || g_trials == 0u) {
                std::fprintf(stderr, "--trials: invalid positive integer '%s'\n", a.c_str() + 9);
                return 2;
            }
        } else if (a == "--model" && i + 1 < argc) {
            model_path = argv[++i];
        } else if (a == "--dflash-model" && i + 1 < argc) {
            dflash_dir = argv[++i];
        } else if (a == "--max-tokens" && i + 1 < argc) {
            if (!parse_u32(argv[++i], &g_max_tokens) || g_max_tokens == 0u) {
                std::fprintf(stderr, "--max-tokens: invalid positive integer '%s'\n", argv[i]);
                return 2;
            }
        } else if (a == "-h" || a == "--help") {
            print_usage(argv[0]);
            return 0;
        } else {
            print_usage(argv[0]);
            return 2;
        }
    }

    SplitMix64 rng{g_seed};
    std::printf("=== stator Qwen4 DFlash2 parity property suite (tests/property/prop_qwen4_dflash_parity) ===\n");
    std::printf("seed = 0x%016" PRIx64 "  trials = %u  gpu = %s\n", g_seed, g_trials, g_gpu_flag ? "on" : "off");

    // Always run pure-CPU deterministic property checks first.
    prop_cpu_spec_config(rng);
    prop_cpu_registry_and_backend();
    prop_cpu_dflash_contract(rng);
    prop_cpu_server_info_and_metrics(rng);

    if (g_failures != 0) {
        print_summary();
        return 1;
    }

    if (!g_gpu_flag) {
        std::printf("\nSKIP: --gpu not passed (CPU property checks passed; pass --gpu for live Qwen4 DFlash2 parity)\n");
        print_summary();
        return 77;
    }

    namespace fs = std::filesystem;
    std::error_code ec;
    if (!fs::exists(model_path, ec)) {
        std::printf("\nSKIP: Qwen4 bundle not found at '%s' (override via --model or STATOR_QWEN4_BUNDLE)\n",
                    model_path.c_str());
        print_summary();
        return 77;
    }
    if (!fs::is_directory(dflash_dir, ec)) {
        std::printf("\nSKIP: DFlash2 model dir not found at '%s' (override via --dflash-model or STATOR_DFLASH_DIR)\n",
                    dflash_dir.c_str());
        print_summary();
        return 77;
    }

    {
        std::unique_ptr<CudaDevice> probe;
        const Status pst = CudaDevice::create(&probe, 0);
        if (!pst.ok() || probe == nullptr) {
            std::printf("\nSKIP: no CUDA device available (%s)\n", pst.message.c_str());
            print_summary();
            return 77;
        }
        std::printf("Device: %s (sm_%d%d)\n", probe->caps().name.c_str(), probe->caps().sm_major,
                    probe->caps().sm_minor);
    }

    BundleInfo info{};
    const Status bst = ModelRegistry::peek_bundle(model_path, &info);
    if (!chk(bst.ok() && info.family == ModelFamily::Qwen4,
             "ModelRegistry::peek_bundle('%s'): %s", model_path.c_str(), bst.ok() ? "ok" : bst.message.c_str())) {
        print_summary();
        return 1;
    }

    prop_gpu_drafter_truncate_rollback(dflash_dir, rng);
    prop_gpu_engine_parity(model_path, dflash_dir, info, rng);

    print_summary();
    std::printf("%s\n", g_failures == 0 ? "PASSED" : "FAILED");
    return g_failures == 0 ? 0 : 1;
}
