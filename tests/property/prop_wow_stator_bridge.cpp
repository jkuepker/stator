// tests/property/prop_wow_stator_bridge.cpp — The Stator server bridge over `armature::server`: `/xray`,
// `/server_info` auto_tune, `x-armature-trace`, `/v1/corpus/*`, `/v1/cache/*` and `/v1/debug/verify-parity` against a
// mock `stator::Engine`, plus the NemoChonk A/B drafter policy. Pure C++20: no CUDA headers, no checkpoint.
//
// Replay with STATOR_PROP_SEED=<seed> STATOR_PROP_TRIALS=<n>.

#include "armature/cache_handles.hpp"
#include "armature/morph_spec.hpp"
#include "models/nemochonk/nc_policy.hpp"
#include "prop_runner.hpp"
#include "server/server_internal.hpp"

#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                 \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);  \
            ++g_failures;                                                           \
        }                                                                           \
    } while (0)

using Headers = std::unordered_map<std::string, std::string>;

constexpr int32_t kEos = 256;

// Ids 0..255 are bytes, 256 is EOS.
class ByteTokenizer final : public stator::Tokenizer {
public:
    ByteTokenizer() {
        ids_.eos      = kEos;
        ids_.pad      = kEos;
        ids_.stop_ids = {kEos};
    }
    std::string kind() const override { return "byte-mock"; }
    uint32_t    vocab_size_real() const noexcept override { return kEos + 1; }
    const stator::SpecialTokenIds& special_ids() const noexcept override { return ids_; }
    int32_t eos_token_id() const noexcept override { return kEos; }
    int32_t pad_token_id() const noexcept override { return kEos; }

    stator::Status encode(std::string_view text, bool, std::vector<int32_t>* out) const override {
        out->clear();
        for (char c : text) out->push_back(static_cast<uint8_t>(c));
        return stator::Status::Ok();
    }
    std::string decode(const int32_t* ids, size_t n, bool) const override {
        std::string out;
        for (size_t i = 0; i < n; ++i) out += token_piece(ids[i]);
        return out;
    }
    std::string token_piece(int32_t id) const override {
        return (id >= 0 && id < 256) ? std::string(1, static_cast<char>(id)) : std::string();
    }
    std::optional<int32_t> special_token_id(std::string_view) const override { return std::nullopt; }

private:
    stator::SpecialTokenIds ids_;
};

class PlainChatTemplate final : public stator::ChatTemplateRenderer {
public:
    explicit PlainChatTemplate(const stator::Tokenizer& tok) : tok_(tok) {}
    stator::Status render(const std::vector<stator::ChatMessage>& msgs, const stator::ChatRenderOptions&,
                          std::string* out) const override {
        out->clear();
        for (const auto& m : msgs) *out += m.role + ":" + m.content + "\n";
        return stator::Status::Ok();
    }
    stator::Status encode_chat(const std::vector<stator::ChatMessage>& msgs, const stator::ChatRenderOptions& opts,
                               std::vector<int32_t>* out_ids, bool* out_starts) const override {
        std::string text;
        (void)render(msgs, opts, &text);
        if (out_starts) *out_starts = false;
        return tok_.encode(text, false, out_ids);
    }

private:
    const stator::Tokenizer& tok_;
};

// Implements only what every stator engine must: all Wow hooks keep their `stator::Engine` defaults.
class PlainEngine : public stator::Engine {
public:
    stator::ModelFamily family() const noexcept override { return stator::ModelFamily::Qwen4; }
    stator::Status      start() override { return stator::Status::Ok(); }
    void                stop() override {}
    bool                is_ready() const noexcept override { return true; }

    stator::Status submit(stator::GenerationRequest req, stator::TokenCallback on_event) override {
        const std::string reply = "stator reply";
        for (size_t i = 0; i < reply.size(); ++i) {
            stator::TokenStreamEvent ev;
            ev.token_ids.push_back(static_cast<uint8_t>(reply[i]));
            if (i + 1 == reply.size()) {
                ev.finish_reason             = stator::FinishReason::Stop;
                ev.metrics.prompt_tokens     = static_cast<uint32_t>(req.prompt_tokens.size());
                ev.metrics.completion_tokens = static_cast<uint32_t>(reply.size());
                ev.metrics.prompt_ms         = 2.0;
                ev.metrics.decode_ms         = 4.0;
                if (flags.spec_enabled) {
                    ev.metrics.spec_proposed = 8;
                    ev.metrics.spec_accepted = 6;
                    ev.metrics.spec_steps    = 2;
                }
            }
            on_event(ev);
        }
        return stator::Status::Ok();
    }
    stator::Status eval_prompt_logprobs(const std::vector<int32_t>&, uint32_t,
                                        stator::PromptLogprobsResult*) override {
        return stator::Status::Err(stator::ErrorCode::Unsupported, "not needed");
    }
    stator::Status set_runtime_ab_flags(bool spec, bool head_screen, float cut) override {
        flags = {spec, head_screen, cut};
        ++set_calls;
        return stator::Status::Ok();
    }
    stator::PrometheusSnapshot metrics_snapshot() const override {
        stator::PrometheusSnapshot s;
        s.spec_enabled = flags.spec_enabled;
        return s;
    }
    std::vector<stator::SlotStatus> slots_status() const override { return {}; }
    stator::ServerInfo              server_info() const override {
        stator::ServerInfo s;
        s.model_id       = "mock";
        s.auto_tune_json = auto_tune;
        return s;
    }

    armature::RuntimeAbFlags flags{};
    uint32_t                 set_calls = 0;
    std::string              auto_tune;
};

// An engine that owns a corpus and reports all of its A/B knobs, like the concrete families.
class WowEngine final : public PlainEngine {
public:
    armature::RuntimeAbFlags             runtime_ab_flags() const override { return flags; }
    armature::cache::MorphSessionCorpus* morph_corpus() noexcept override { return &corpus; }
    armature::cache::CacheHandleRegistry* cache_handles() noexcept override {
        return own_handles ? &handles : nullptr;
    }

    armature::cache::MorphSessionCorpus  corpus;
    armature::cache::CacheHandleRegistry handles;
    bool                                 own_handles = false;
};

struct Harness {
    ByteTokenizer                    tok;
    PlainChatTemplate                tpl{tok};
    stator::server::OpenAiApiHandler handler;

    explicit Harness(stator::Engine& eng, stator::server::ServerLaunchMeta meta = {})
        : handler(eng, tok, tpl, {}, std::move(meta)) {}

    stator::server::HttpResponse call(const std::string& method, const std::string& path, const std::string& body = {},
                                      const Headers& headers = {}) {
        stator::server::HttpRequest  req{method, path, "", headers, body, false};
        stator::server::HttpResponse resp;
        bool                         via_writer = false;
        handler.handle(req, nullptr, &resp, &via_writer);
        CHECK(!via_writer);
        return resp;
    }

    // Raw wire bytes of a streaming response.
    std::string stream(const std::string& path, const std::string& body, const Headers& headers) {
        int fds[2] = {-1, -1};
        CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0);
        std::string wire;
        std::thread reader([fd = fds[1], &wire] {
            char buf[4096];
            for (ssize_t n; (n = ::recv(fd, buf, sizeof(buf), 0)) > 0;) wire.append(buf, static_cast<size_t>(n));
            ::close(fd);
        });
        {
            stator::server::SseWriter    writer(fds[0], std::make_shared<std::atomic<bool>>(false), false, 5000);
            stator::server::HttpRequest  req{"POST", path, "", headers, body, false};
            stator::server::HttpResponse resp;
            bool                         via_writer = false;
            handler.handle(req, &writer, &resp, &via_writer);
            CHECK(via_writer);
            ::shutdown(fds[0], SHUT_WR);
            ::close(fds[0]);
        }
        reader.join();
        return wire;
    }
};

bool has(const std::string& s, std::string_view needle) { return s.find(needle) != std::string::npos; }

void test_xray_and_server_info() {
    WowEngine eng;
    Harness   h(eng);

    const auto xr = h.call("GET", "/xray");
    CHECK(xr.status == 200);
    CHECK(xr.content_type == "text/html; charset=utf-8");
    CHECK(xr.body.starts_with("<!DOCTYPE html>"));
    bool no_store = false;
    for (const auto& [k, v] : xr.extra_headers) no_store = no_store || (k == "Cache-Control" && v == "no-store");
    CHECK(no_store);

    CHECK(!has(h.call("GET", "/server_info").body, "\"auto_tune\""));
    eng.auto_tune     = R"({"max_num_seqs":4,"zero_swap_safe":true})";
    const auto info   = h.call("GET", "/server_info");
    CHECK(info.status == 200);
    CHECK(has(info.body, "\"auto_tune\":" + eng.auto_tune));
    CHECK(has(info.body, "\"cuda_toolchain\":\"cuda13.0/sm_121a\""));
    CHECK(has(info.body, "\"cuda_graphs_on\":true"));
}

void test_trace() {
    const std::string chat  = R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":16)";
    const Headers     trace = {{"x-armature-trace", "live"}};
    for (const bool spec : {false, true}) {
        WowEngine eng;
        eng.flags.spec_enabled = spec;
        Harness h(eng);

        CHECK(!has(h.call("POST", "/v1/chat/completions", chat + "}").body, "armature_trace"));
        const std::string bodies[] = {h.call("POST", "/v1/chat/completions", chat + "}", trace).body,
                                      h.stream("/v1/chat/completions", chat + R"(,"stream":true})", trace)};
        for (const std::string& body : bodies) {
            CHECK(has(body, "\"armature_trace\":{"));
            CHECK(has(body, spec ? "\"spec_enabled\":true" : "\"spec_enabled\":false"));
            for (const char* key : {"\"spec_proposed\"", "\"spec_accepted\"", "\"spec_steps\"", "\"spec_accept_rate\""}) {
                CHECK(has(body, key) == spec);
            }
        }
    }
}

void test_corpus(stator::prop::Rng& rng, uint32_t trials) {
    {
        PlainEngine eng;  // default hooks: no corpus
        Harness     h(eng);
        CHECK(has(h.call("GET", "/v1/corpus/stats").body, "\"enabled\":false"));
        CHECK(h.call("POST", "/v1/corpus/ingest", R"({"texts":["abc"]})").status == 501);
        CHECK(h.call("POST", "/v1/corpus/capsule/import", "x").status == 501);
    }

    WowEngine source, target;
    Harness   hs(source), ht(target);
    uint64_t  expected_tokens = 0;
    for (uint32_t t = 0; t < trials; ++t) {
        std::string ids = "[";
        const auto  n   = rng.range(1, 64);
        for (uint64_t i = 0; i < n; ++i) ids += (i ? "," : "") + std::to_string(rng.below(kEos));
        const std::string body = "{\"token_ids\":[" + ids + "]]}";

        const auto capsule = hs.call("POST", "/v1/corpus/capsule/export", body);
        CHECK(capsule.status == 200);
        CHECK(capsule.content_type == "application/octet-stream");

        std::string corrupt = capsule.body;
        corrupt[rng.below(corrupt.size())] ^= static_cast<char>(1u << rng.below(8));
        CHECK(ht.call("POST", "/v1/corpus/capsule/import", corrupt).status == 400);
        CHECK(ht.call("POST", "/v1/corpus/capsule/import", capsule.body).status == 200);
        expected_tokens += n;
    }
    CHECK(target.corpus.published_sequences() == trials);
    CHECK(target.corpus.published_tokens() == expected_tokens);
    CHECK(source.corpus.published_sequences() == 0);  // export never ingests

    CHECK(hs.call("POST", "/v1/corpus/ingest", R"({"texts":["hello corpus"]})").status == 200);
    CHECK(has(hs.call("GET", "/v1/corpus/stats").body, "\"published_sequences\":1"));
}

void test_cache_handles() {
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / ("stator_wow_handles_" + std::to_string(::getpid()));
    fs::remove_all(dir);

    stator::server::ServerLaunchMeta meta;
    meta.ssd_cache_dir = dir.string();
    const std::string pin = R"({"name":"agents/repo@v1","prompt":"shared preamble","note":"n"})";
    WowEngine eng;
    {
        Harness h(eng, meta);
        CHECK(h.call("POST", "/v1/cache/pin", pin).status == 200);
        CHECK(h.call("POST", "/v1/cache/pin", R"({"name":"../x","prompt":"p"})").status == 400);
        CHECK(has(h.call("GET", "/v1/cache/handles").body, "agents/repo@v1"));
    }
    {
        Harness h(eng, meta);  // a restart reloads the manifest
        CHECK(has(h.call("GET", "/v1/cache/handles").body, "agents/repo@v1"));
        CHECK(h.call("DELETE", "/v1/cache/agents/repo@v1").status == 200);
        CHECK(h.call("DELETE", "/v1/cache/agents/repo@v1").status == 404);
    }
    {
        Harness h(eng, meta);
        CHECK(!has(h.call("GET", "/v1/cache/handles").body, "agents/repo@v1"));
    }
    {
        // An engine-owned registry wins over the bridge's.
        eng.own_handles = true;
        Harness h(eng, meta);
        CHECK(h.call("POST", "/v1/cache/pin", pin).status == 200);
        CHECK(eng.handles.get("agents/repo@v1").has_value());
        eng.own_handles = false;
    }
    {
        std::ofstream(dir / "handles.manifest", std::ios::binary) << "not a manifest";
        Harness h(eng, meta);  // warns and starts empty
        CHECK(h.call("GET", "/v1/cache/handles").status == 200);
        CHECK(h.call("POST", "/v1/cache/pin", pin).status == 200);
    }
    {
        // An unusable directory leaves a working in-memory registry.
        std::ofstream(dir / "a_file") << "x";
        stator::server::ServerLaunchMeta bad;
        bad.ssd_cache_dir = (dir / "a_file").string();
        Harness h(eng, bad);
        CHECK(h.call("POST", "/v1/cache/pin", pin).status == 200);
        CHECK(has(h.call("GET", "/v1/cache/handles").body, "agents/repo@v1"));
    }
    fs::remove_all(dir);
}

void test_verify_parity(stator::prop::Rng& rng, uint32_t trials) {
    const std::string body = R"({"messages":[{"role":"user","content":"check"}],"max_tokens":16})";
    for (uint32_t t = 0; t < trials; ++t) {
        WowEngine eng;
        const armature::RuntimeAbFlags before{rng.chance(1, 2), rng.chance(1, 2),
                                              static_cast<float>(rng.below(101)) / 100.0f};
        eng.flags = before;
        Harness    h(eng);
        const auto r = h.call("POST", "/v1/debug/verify-parity", body);
        CHECK(r.status == 200);
        CHECK(has(r.body, "\"parity\":true"));
        CHECK(eng.set_calls == 3);  // off, on, restore
        CHECK(eng.flags.spec_enabled == before.spec_enabled);
        CHECK(eng.flags.head_screen_enabled == before.head_screen_enabled);
        CHECK(eng.flags.cut_override == before.cut_override);
    }
    // The default hook restores `spec_enabled` from the metrics snapshot.
    for (const bool spec : {false, true}) {
        PlainEngine eng;
        eng.flags.spec_enabled = spec;
        Harness h(eng);
        CHECK(h.call("POST", "/v1/debug/verify-parity", body).status == 200);
        CHECK(eng.flags.spec_enabled == spec);
    }
}

// A toggle may only re-enable the drafter the engine started with, and restoring must return to the startup state.
void test_nc_ab_policy() {
    using stator::SpecMode;
    using stator::nemochonk::nc_ab_spec_flags;
    for (int m = 0; m < 16; ++m) {
        const auto mode = static_cast<SpecMode>(m);
        for (const bool has_mtp : {false, true}) {
            const bool start_mtp    = mode == SpecMode::Mtp && has_mtp;
            const bool start_suffix = mode == SpecMode::SuffixOnly;
            for (const bool enabled : {false, true}) {
                const auto f = nc_ab_spec_flags(enabled, mode, has_mtp);
                CHECK(f.mtp == (enabled && start_mtp));
                CHECK(f.suffix == (enabled && start_suffix));
            }
            const auto restored = nc_ab_spec_flags(start_mtp || start_suffix, mode, has_mtp);
            CHECK(restored.mtp == start_mtp && restored.suffix == start_suffix);
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    const auto cfg = stator::prop::config_from_args(argc, argv, 64);
    stator::prop::print_banner("prop_wow_stator_bridge", cfg);
    stator::prop::Rng rng(cfg.seed);

    test_xray_and_server_info();
    test_trace();
    test_corpus(rng, cfg.trials);
    test_cache_handles();
    test_verify_parity(rng, cfg.trials);
    test_nc_ab_policy();

    if (g_failures != 0) {
        std::fprintf(stderr, "prop_wow_stator_bridge: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("prop_wow_stator_bridge: OK\n");
    return 0;
}
