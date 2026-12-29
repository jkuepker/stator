// tests/common/test_server_contract.cpp — Module 6 (`stator_server`) OpenAI / localeval / Prometheus contract suite.
//
// Fully hermetic (no checkpoint): a byte-level MockTokenizer (ids 0..255 = bytes, Inkling control literals as
// specials), a recording MockChatTemplate, a recording ParserFactory (wrapping the real Inkling2 parser) and a
// MockEngine drive a live HttpServer on an ephemeral port. Verifies:
//   1. Prometheus serializer: v0.18.0 `vllm:*` lines byte-identical, `vllm:spec_decode_*` omitted when spec is
//      off, `stator_model_info{family,format}` appended last (v2).
//   2. Every v0.18.0 endpoint: /health, /v1/models (max_model_len), /metrics, /slots, /server_info (+ DFlash2
//      env surfacing), /props, /version, /v1/chat/completions (SSE + non-streaming, tool calls, cached_tokens,
//      usage/timings, response_format grammar validation, logit_bias), /v1/completions (list[int] prompt_logprobs),
//      keep-alive reuse and 16-way concurrency.
//   3. v2 additions: `model_family` / `bundle_format_version` on /server_info and /props (engine value, else
//      launch-meta fallback), `build_info` default, template-driven `encode_chat` + `ChatRenderOptions`
//      forwarding (`enable_thinking`), ParserFactory receives `starts_in_reasoning`, fallback when the factory is
//      empty.
//   4. Optional live `localeval` client check when STATOR_LOCALEVAL_PYTHON is set.

#include "stator/engine.hpp"
#include "stator/tokenizer.hpp"
#include "server/server_internal.hpp"
#include "tokenizer/tokenizer_internal.hpp"

#include <fmt/format.h>
#include <simdjson.h>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            fmt::print(stderr, "FAIL [{}:{}]: {}\n", __FILE__, __LINE__, #cond);         \
            ++g_failures;                                                                \
        }                                                                                \
    } while (0)

#define CHECK_EQ(a, b)                                                                   \
    do {                                                                                 \
        auto _va = (a);                                                                  \
        auto _vb = (b);                                                                  \
        if (!(_va == _vb)) {                                                             \
            fmt::print(stderr, "FAIL [{}:{}]: {} != {} (got '{}' vs '{}')\n",            \
                       __FILE__, __LINE__, #a, #b, _va, _vb);                            \
            ++g_failures;                                                                \
        }                                                                                \
    } while (0)

// ============================================================================
// Byte-level MockTokenizer (no VocabFastView: exercises every generic fallback path)
// ============================================================================
constexpr int32_t kFirstSpecial = 1000;
const std::vector<std::string> kSpecials = {
    "<|endoftext|>", "<|message_user|>", "<|message_model|>", "<|message_system|>", "<|message_tool|>",
    "<|content_text|>", "<|content_model_end_sampling|>", "<|content_thinking|>", "<|end_message|>",
    "<|content_tool_error|>", "<|content_xml|>", "<|content_invoke_tool_json|>", "<|content_invoke_tool_text|>",
};

class MockTokenizer final : public stator::Tokenizer {
public:
    MockTokenizer() {
        ids_.eos = id_of("<|content_model_end_sampling|>");
        ids_.pad = id_of("<|endoftext|>");
        ids_.stop_ids = {ids_.eos};
    }
    std::string kind() const override { return stator::tokenizer_kind_name(stator::TokenizerKind::InklingTiktokenO200k); }
    uint32_t vocab_size_real() const noexcept override {
        return static_cast<uint32_t>(kFirstSpecial + static_cast<int32_t>(kSpecials.size()));
    }
    const stator::SpecialTokenIds& special_ids() const noexcept override { return ids_; }
    int32_t eos_token_id() const noexcept override { return ids_.eos; }
    int32_t pad_token_id() const noexcept override { return ids_.pad; }

    stator::Status encode(std::string_view text, bool allow_special, std::vector<int32_t>* out) const override {
        out->clear();
        size_t i = 0;
        while (i < text.size()) {
            if (allow_special) {
                bool matched = false;
                for (size_t k = 0; k < kSpecials.size(); ++k) {
                    if (text.substr(i, kSpecials[k].size()) == kSpecials[k]) {
                        out->push_back(kFirstSpecial + static_cast<int32_t>(k));
                        i += kSpecials[k].size();
                        matched = true;
                        break;
                    }
                }
                if (matched) continue;
            }
            out->push_back(static_cast<uint8_t>(text[i++]));
        }
        return stator::Status::Ok();
    }
    std::string decode(const int32_t* ids, size_t n, bool skip_special) const override {
        std::string out;
        for (size_t i = 0; i < n; ++i) {
            if (skip_special && ids[i] >= kFirstSpecial) continue;
            out += token_piece(ids[i]);
        }
        return out;
    }
    std::string token_piece(int32_t id) const override {
        if (id >= 0 && id < 256) return std::string(1, static_cast<char>(id));
        if (id >= 256 && id < kFirstSpecial) return fmt::format("<t{}>", id);  // filler, never produced by encode
        if (id >= kFirstSpecial && static_cast<uint32_t>(id) < vocab_size_real()) {
            return kSpecials[static_cast<size_t>(id - kFirstSpecial)];
        }
        return {};
    }
    std::optional<int32_t> special_token_id(std::string_view lit) const override {
        for (size_t k = 0; k < kSpecials.size(); ++k) {
            if (kSpecials[k] == lit) return kFirstSpecial + static_cast<int32_t>(k);
        }
        return std::nullopt;
    }
    static int32_t id_of(std::string_view lit) {
        for (size_t k = 0; k < kSpecials.size(); ++k) {
            if (kSpecials[k] == lit) return kFirstSpecial + static_cast<int32_t>(k);
        }
        return -1;
    }

private:
    stator::SpecialTokenIds ids_;
};

const int32_t kMsgModel     = MockTokenizer::id_of("<|message_model|>");
const int32_t kContentText  = MockTokenizer::id_of("<|content_text|>");
const int32_t kContentThink = MockTokenizer::id_of("<|content_thinking|>");
const int32_t kEndMessage   = MockTokenizer::id_of("<|end_message|>");
const int32_t kInvokeJson   = MockTokenizer::id_of("<|content_invoke_tool_json|>");
const int32_t kEos          = MockTokenizer::id_of("<|content_model_end_sampling|>");

// ============================================================================
// Recording MockChatTemplate: "<role>:<content>\n" per message as bytes.
// ============================================================================
class MockChatTemplate final : public stator::ChatTemplateRenderer {
public:
    explicit MockChatTemplate(const stator::Tokenizer& tok) : tok_(tok) {}

    stator::Status render(const std::vector<stator::ChatMessage>& msgs, const stator::ChatRenderOptions&,
                          std::string* out) const override {
        out->clear();
        for (const auto& m : msgs) *out += m.role + ":" + m.content + "\n";
        return stator::Status::Ok();
    }
    stator::Status encode_chat(const std::vector<stator::ChatMessage>& msgs, const stator::ChatRenderOptions& opts,
                               std::vector<int32_t>* out_ids, bool* out_starts) const override {
        {
            std::lock_guard<std::mutex> lock(mu_);
            last_opts_ = opts;
            last_msgs_ = msgs;
            ++calls_;
        }
        if (opts.reasoning_effort_str && *opts.reasoning_effort_str == "bogus") {
            return stator::Status::Err(stator::ErrorCode::InvalidArgument, "Unknown reasoning_effort: bogus");
        }
        std::string text;
        (void)render(msgs, opts, &text);
        if (out_starts) *out_starts = starts_in_reasoning_.load();
        return tok_.encode(text, false, out_ids);
    }
    void set_starts_in_reasoning(bool v) { starts_in_reasoning_.store(v); }
    stator::ChatRenderOptions last_opts() const { std::lock_guard<std::mutex> l(mu_); return last_opts_; }
    std::vector<stator::ChatMessage> last_msgs() const { std::lock_guard<std::mutex> l(mu_); return last_msgs_; }
    int calls() const { std::lock_guard<std::mutex> l(mu_); return calls_; }

private:
    const stator::Tokenizer&                 tok_;
    std::atomic<bool>                        starts_in_reasoning_{false};
    mutable std::mutex                       mu_;
    mutable stator::ChatRenderOptions        last_opts_;
    mutable std::vector<stator::ChatMessage> last_msgs_;
    mutable int                              calls_ = 0;
};

// Recording ParserFactory state (factory wraps the real Inkling2 parser over the mock tokenizer).
struct FactoryLog {
    std::mutex        mu;
    int               calls = 0;
    std::vector<bool> starts;
};

// ============================================================================
// Minimal blocking HTTP/1.1 test client (keep-alive + chunked decoding)
// ============================================================================
struct RawHttpResponse {
    int         status = 0;
    std::string headers_raw;
    std::string body; // de-chunked if Transfer-Encoding: chunked
    std::vector<std::string> sse_events;
};

int connect_local(uint16_t port) {
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    struct sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    if (::connect(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
        ::close(fd);
        return -1;
    }
    return fd;
}

bool send_all(int fd, std::string_view data) {
    size_t off = 0;
    while (off < data.size()) {
        ssize_t n = ::send(fd, data.data() + off, data.size() - off, 0);
        if (n <= 0) return false;
        off += static_cast<size_t>(n);
    }
    return true;
}

bool read_http_response(int fd, RawHttpResponse* out, std::string* leftover) {
    std::string buf = std::move(*leftover);
    leftover->clear();
    char tmp[4096];

    size_t hdr_end = std::string::npos;
    while ((hdr_end = buf.find("\r\n\r\n")) == std::string::npos) {
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) return false;
        buf.append(tmp, static_cast<size_t>(n));
    }

    out->headers_raw = buf.substr(0, hdr_end);
    buf.erase(0, hdr_end + 4);

    size_t sp1 = out->headers_raw.find(' ');
    if (sp1 == std::string::npos) return false;
    out->status = std::atoi(out->headers_raw.c_str() + sp1 + 1);

    std::string hdr_lower = out->headers_raw;
    std::transform(hdr_lower.begin(), hdr_lower.end(), hdr_lower.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });

    const bool is_chunked = (hdr_lower.find("transfer-encoding: chunked") != std::string::npos);
    if (is_chunked) {
        out->body.clear();
        while (true) {
            size_t crlf = std::string::npos;
            while ((crlf = buf.find("\r\n")) == std::string::npos) {
                ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
                if (n <= 0) return false;
                buf.append(tmp, static_cast<size_t>(n));
            }
            size_t chunk_sz = std::stoull(buf.substr(0, crlf), nullptr, 16);
            buf.erase(0, crlf + 2);
            if (chunk_sz == 0) {
                while (buf.size() < 2) {
                    ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
                    if (n <= 0) break;
                    buf.append(tmp, static_cast<size_t>(n));
                }
                if (buf.size() >= 2) buf.erase(0, 2);
                break;
            }
            while (buf.size() < chunk_sz + 2) {
                ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
                if (n <= 0) return false;
                buf.append(tmp, static_cast<size_t>(n));
            }
            out->body.append(buf.data(), chunk_sz);
            buf.erase(0, chunk_sz + 2);
        }
        *leftover = std::move(buf);
    } else {
        size_t content_len = 0;
        size_t cl_pos = hdr_lower.find("content-length:");
        if (cl_pos != std::string::npos) {
            content_len = std::stoull(hdr_lower.substr(cl_pos + 15));
        }
        while (buf.size() < content_len) {
            ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
            if (n <= 0) return false;
            buf.append(tmp, static_cast<size_t>(n));
        }
        out->body = buf.substr(0, content_len);
        buf.erase(0, content_len);
        *leftover = std::move(buf);
    }

    if (hdr_lower.find("text/event-stream") != std::string::npos) {
        std::istringstream iss(out->body);
        std::string line;
        while (std::getline(iss, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.rfind("data:", 0) == 0) {
                std::string payload = line.substr(5);
                if (!payload.empty() && payload[0] == ' ') payload.erase(0, 1);
                out->sse_events.push_back(std::move(payload));
            }
        }
    }
    return true;
}

RawHttpResponse http_request(uint16_t port, std::string_view method, std::string_view path,
                             std::string_view body = "") {
    RawHttpResponse resp;
    int fd = connect_local(port);
    if (fd < 0) return resp;
    std::string req = fmt::format(
        "{} {} HTTP/1.1\r\n"
        "Host: 127.0.0.1:{}\r\n"
        "Content-Type: application/json\r\n"
        "Content-Length: {}\r\n"
        "Connection: close\r\n\r\n{}",
        method, path, port, body.size(), body);
    if (send_all(fd, req)) {
        std::string leftover;
        read_http_response(fd, &resp, &leftover);
    }
    ::close(fd);
    return resp;
}

// ============================================================================
// MockEngine
// ============================================================================
class MockEngine final : public stator::Engine {
public:
    stator::ModelFamily family() const noexcept override { return stator::ModelFamily::Inkling2; }
    stator::Status start() override { return stator::Status::Ok(); }
    void stop() override {}
    bool is_ready() const noexcept override { return ready_.load(); }

    void set_ready(bool r) { ready_.store(r); }
    void set_spec_enabled(bool e) {
        std::lock_guard<std::mutex> lock(mu_);
        metrics_.spec_enabled = e;
        info_.spec_mode = e ? "cascade" : "off";
    }
    void set_cached_tokens(uint32_t c) {
        std::lock_guard<std::mutex> lock(mu_);
        cached_tokens_next_ = c;
    }
    void set_next_output_tokens(std::vector<int32_t> toks, stator::FinishReason fr) {
        std::lock_guard<std::mutex> lock(mu_);
        next_output_tokens_ = std::move(toks);
        next_finish_reason_ = fr;
    }
    void set_family_info(std::string fam, uint32_t ver) {
        std::lock_guard<std::mutex> lock(mu_);
        info_.model_family = std::move(fam);
        info_.bundle_format_version = ver;
    }
    void set_owned_by(std::string owner) {
        std::lock_guard<std::mutex> lock(mu_);
        info_.owned_by = std::move(owner);
    }
    // Emit nothing until the server cancels the request (client-disconnect test).
    void set_hang_until_cancel(std::shared_ptr<std::atomic<bool>> saw_cancel) {
        std::lock_guard<std::mutex> lock(mu_);
        hang_saw_cancel_ = std::move(saw_cancel);
    }
    stator::GenerationRequest last_request() const {
        std::lock_guard<std::mutex> lock(mu_);
        return last_req_;
    }

    stator::Status submit(stator::GenerationRequest req, stator::TokenCallback on_event) override {
        std::vector<int32_t> out_toks;
        stator::FinishReason fr = stator::FinishReason::Stop;
        uint32_t cached = 0;
        std::shared_ptr<std::atomic<bool>> hang;
        {
            std::lock_guard<std::mutex> lock(mu_);
            last_req_ = req;
            hang = hang_saw_cancel_;
            out_toks = next_output_tokens_;
            fr = next_finish_reason_;
            cached = cached_tokens_next_;
            metrics_.prompt_tokens_total += req.prompt_tokens.size();
            metrics_.generation_tokens_total += out_toks.size();
            metrics_.prefix_cache_queries_tot += req.prompt_tokens.size();
            metrics_.prefix_cache_hits_total += cached;
            if (metrics_.spec_enabled) {
                metrics_.spec_draft_tokens_total += 12;
                metrics_.spec_accepted_total += 9;
                metrics_.spec_drafts_total += 3;
            }
        }
        if (hang) {
            std::thread([hang, on_event = std::move(on_event), cancel = req.cancel_flag]() {
                for (int i = 0; i < 1000 && !(cancel && cancel->load()); ++i) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(5));
                }
                hang->store(cancel && cancel->load());
                stator::TokenStreamEvent ev;
                ev.finish_reason = stator::FinishReason::Stop;
                on_event(ev);
            }).detach();
            return stator::Status::Ok();
        }
        // Dispatch asynchronously on a short-lived thread to exercise real async SSE streaming.
        std::thread([req_prompt_n = static_cast<uint32_t>(req.prompt_tokens.size()),
                     out_toks = std::move(out_toks), fr, cached,
                     on_event = std::move(on_event), cancel = req.cancel_flag]() {
            for (size_t i = 0; i < out_toks.size(); ++i) {
                if (cancel && cancel->load()) break;
                stator::TokenStreamEvent ev;
                ev.token_ids.push_back(out_toks[i]);
                if (i + 1 == out_toks.size()) {
                    ev.finish_reason = fr;
                    ev.metrics.prompt_tokens = req_prompt_n;
                    ev.metrics.cached_tokens = cached;
                    ev.metrics.completion_tokens = static_cast<uint32_t>(out_toks.size());
                    ev.metrics.prompt_ms = 12.5;
                    ev.metrics.decode_ms = 40.0;
                }
                on_event(ev);
            }
            if (out_toks.empty()) {
                stator::TokenStreamEvent ev;
                ev.finish_reason = fr;
                ev.metrics.prompt_tokens = req_prompt_n;
                ev.metrics.cached_tokens = cached;
                on_event(ev);
            }
        }).detach();
        return stator::Status::Ok();
    }

    stator::Status eval_prompt_logprobs(const std::vector<int32_t>& prompt_tokens, uint32_t top_k,
                                        stator::PromptLogprobsResult* out) override {
        out->prompt_token_ids = prompt_tokens;
        out->rows.clear();
        out->rows.resize(prompt_tokens.size());
        out->eval_ms = 5.25;
        for (size_t j = 1; j < prompt_tokens.size(); ++j) {
            auto& row = out->rows[j];
            bool saw_actual = false;
            for (uint32_t r = 0; r < top_k; ++r) {
                int32_t tid = static_cast<int32_t>(r);
                row.push_back({tid, -0.1f * static_cast<float>(r + 1), static_cast<int32_t>(r + 1)});
                if (tid == prompt_tokens[j]) saw_actual = true;
            }
            if (!saw_actual) row.push_back({prompt_tokens[j], -8.5f, static_cast<int32_t>(top_k + 5)});
        }
        return stator::Status::Ok();
    }

    stator::Status set_runtime_ab_flags(bool spec_enabled, bool, float) override {
        set_spec_enabled(spec_enabled);
        return stator::Status::Ok();
    }
    stator::PrometheusSnapshot metrics_snapshot() const override {
        std::lock_guard<std::mutex> lock(mu_);
        return metrics_;
    }
    std::vector<stator::SlotStatus> slots_status() const override {
        return {{0, false, 65536, 0, 0, 0}, {1, false, 65536, 0, 0, 0}};
    }
    stator::ServerInfo server_info() const override {
        std::lock_guard<std::mutex> lock(mu_);
        return info_;
    }

private:
    std::atomic<bool> ready_{true};
    mutable std::mutex mu_;
    stator::GenerationRequest last_req_;
    std::shared_ptr<std::atomic<bool>> hang_saw_cancel_;
    std::vector<int32_t> next_output_tokens_;
    stator::FinishReason next_finish_reason_ = stator::FinishReason::Stop;
    uint32_t cached_tokens_next_ = 0;
    stator::PrometheusSnapshot metrics_ = [] {
        stator::PrometheusSnapshot s;
        s.spec_enabled = false;
        s.kv_pages_total = 1024;
        return s;
    }();
    stator::ServerInfo info_ = [] {
        stator::ServerInfo i;
        i.model_id = "inkling-2-mini";
        i.model_root = "/models/inkling-2-mini-p12.dynamo";
        i.system_fingerprint = "stator-test-p12-plain";
        i.git_sha = "f9b5f89";
        i.weight_tier = "p12";
        i.draft_tier = "bf16";
        i.kv_dtype = "bf16";
        i.spec_mode = "off";
        i.model_family = "inkling2";
        i.bundle_format_version = 1;
        i.max_model_len = 65536;
        i.max_num_seqs = 16;
        i.prefill_chunk = 2048;
        i.busy_chunk = 2048;
        i.spec_max_k = 7;
        i.ssd_cache_on = false;
        return i;
    }();
};

// ============================================================================
// Test 1: Prometheus serializer (pure function)
// ============================================================================
void test_prometheus_serializer() {
    fmt::print("[TEST] Prometheus serializer: vllm:* order, spec_decode omission, stator_model_info...\n");
    stator::PrometheusSnapshot s;
    s.requests_running = 2;
    s.prompt_tokens_total = 123;
    s.ssd_cache_read_secs_tot = 1.5;
    s.spec_enabled = false;
    const std::string base = stator::server::format_prometheus_metrics(s);
    CHECK(base.find("spec_decode") == std::string::npos);
    CHECK(base.find("stator_model_info") == std::string::npos);  // v0.18.0 output unchanged
    CHECK(base.rfind("# HELP vllm:num_requests_running ", 0) == 0);
    CHECK(base.find("vllm:num_requests_running 2\n") != std::string::npos);
    CHECK(base.find("vllm:prompt_tokens_total 123\n") != std::string::npos);
    CHECK(base.find("stator_ssd_cache_read_seconds_total 1.500000\n") != std::string::npos);
    const char* order[] = {"vllm:num_requests_running ", "vllm:num_requests_waiting ", "vllm:prompt_tokens_total ",
                           "vllm:generation_tokens_total ", "vllm:prefix_cache_hits_total ",
                           "vllm:prefix_cache_queries_total ", "stator_suffix_draft_tokens_total ",
                           "stator_kv_blocks_total ", "stator_gpu_step_count_total "};
    size_t last = 0;
    for (const char* name : order) {
        const size_t pos = base.find(std::string("\n") + name);
        CHECK(pos != std::string::npos && pos >= last);
        last = pos;
    }
    CHECK(base.find("stator_ple_gather_seconds") == std::string::npos); // omitted when ple_gather_seconds < 0.0

    const std::string v1 = stator::server::format_prometheus_metrics(s, "inkling2", 1);
    CHECK(v1.rfind(base, 0) == 0);  // v2 output == v0.18.0 output + appended info gauge
    CHECK_EQ(v1.substr(base.size()),
             std::string("# HELP stator_model_info Served model family and bundle format version.\n"
                         "# TYPE stator_model_info gauge\n"
                         "stator_model_info{family=\"inkling2\",format=\"v1\"} 1\n"));
    CHECK(stator::server::format_prometheus_metrics(s, "", 2).find(
              "stator_model_info{family=\"unknown\",format=\"v2\"} 1\n") != std::string::npos);
    stator::PrometheusSnapshot s_qw = s;
    s_qw.ple_gather_seconds = 0.25;
    const std::string qw_off = stator::server::format_prometheus_metrics(s_qw, "qwen4", 2);
    CHECK(qw_off.find("spec_decode") == std::string::npos);
    CHECK(qw_off.find("# HELP stator_ple_gather_seconds Total seconds spent gathering unwired embedding rows on CPU\n") != std::string::npos);
    CHECK(qw_off.find("stator_ple_gather_seconds 0.250000\n") != std::string::npos);
    CHECK(qw_off.find("stator_model_info{family=\"qwen4\",format=\"v2\"} 1\n") != std::string::npos);

    s.spec_enabled = true;
    s.spec_draft_tokens_total = 7;
    const std::string spec = stator::server::format_prometheus_metrics(s, "qwen4", 2);
    CHECK(spec.find("vllm:spec_decode_num_draft_tokens_total 7\n") != std::string::npos);
    CHECK(spec.find("vllm:spec_decode_num_accepted_tokens_total ") != std::string::npos);
    CHECK(spec.find("vllm:spec_decode_num_drafts_total ") != std::string::npos);
    CHECK(spec.find("stator_model_info{family=\"qwen4\",format=\"v2\"} 1\n") != std::string::npos);
    CHECK(spec.find("vllm:spec_decode_num_drafts_total ") < spec.find("stator_suffix_draft_tokens_total "));
}

// ============================================================================
// Test 2: Full end-to-end HTTP/SSE server contract
// ============================================================================
void test_http_server_contract() {
    fmt::print("[TEST] Full HTTP/1.1 & SSE OpenAI / localeval server contract (mock engine/tokenizer/template)...\n");
    MockTokenizer tok;
    MockChatTemplate tmpl(tok);
    FactoryLog flog;
    MockEngine engine;

    stator::server::ServerLaunchMeta meta;
    meta.quant = "p12";
    meta.spec_cut = "adaptive";
    meta.ssd_cache_dir = "/tmp/stator-ssd-test";
    CHECK_EQ(meta.build_info, std::string("stator v0.1 C++20/CUDA"));
    meta.model_family = "qwen4";        // launch-meta fallback: only used when the engine leaves it empty
    meta.bundle_format_version = 2;

    stator::server::ParserFactory factory = [&tok, &flog](bool starts) {
        std::lock_guard<std::mutex> lock(flog.mu);
        ++flog.calls;
        flog.starts.push_back(starts);
        return stator::create_inkling2_reasoning_parser(tok, starts);
    };
    stator::server::OpenAiApiHandler api(engine, tok, tmpl, factory, meta);
    stator::server::HttpServerConfig hcfg;
    hcfg.host = "127.0.0.1";
    hcfg.port = 0;
    stator::server::HttpServer server(
        hcfg,
        [&api](const stator::server::HttpRequest& req, stator::server::SseWriter* writer,
               stator::server::HttpResponse* resp, bool* handled) { api.handle(req, writer, resp, handled); });
    api.set_active_connections_source([&server]() { return server.active_connections(); });
    CHECK(server.start().ok());
    const uint16_t port = server.bound_port();
    CHECK(port > 0);
    fmt::print("  [server] Bound test server on 127.0.0.1:{}\n", port);

    simdjson::dom::parser jp;

    // 2a. GET /health (503 while loading -> 200 ok when ready)
    engine.set_ready(false);
    CHECK_EQ(http_request(port, "GET", "/health").status, 503);
    engine.set_ready(true);
    {
        auto r = http_request(port, "GET", "/health");
        CHECK_EQ(r.status, 200);
        simdjson::dom::element el;
        CHECK(jp.parse(r.body).get(el) == simdjson::SUCCESS);
        CHECK_EQ(std::string(el["status"].get_string().value()), "ok");
    }

    // 2b. GET /v1/models (mandatory max_model_len + parameterized owned_by)
    {
        auto r = http_request(port, "GET", "/v1/models");
        CHECK_EQ(r.status, 200);
        simdjson::dom::element el;
        CHECK(jp.parse(r.body).get(el) == simdjson::SUCCESS);
        auto m0 = el["data"].get_array().value().at(0);
        CHECK_EQ(std::string(m0["id"].get_string().value()), "inkling-2-mini");
        CHECK_EQ(std::string(m0["owned_by"].get_string().value()), "stator");
        CHECK_EQ(m0["max_model_len"].get_uint64().value(), 65536u);

        engine.set_owned_by("acme-fleet");
        auto r2 = http_request(port, "GET", "/v1/models");
        CHECK_EQ(r2.status, 200);
        CHECK(jp.parse(r2.body).get(el) == simdjson::SUCCESS);
        CHECK_EQ(std::string(el["data"].get_array().value().at(0)["owned_by"].get_string().value()), "acme-fleet");

        engine.set_owned_by("");
        auto r3 = http_request(port, "GET", "/v1/models");
        CHECK_EQ(r3.status, 200);
        CHECK(jp.parse(r3.body).get(el) == simdjson::SUCCESS);
        CHECK_EQ(std::string(el["data"].get_array().value().at(0)["owned_by"].get_string().value()), "stator");
        engine.set_owned_by("stator");
    }

    // 2c/2d. GET /metrics: spec_decode absent when off, present when on; stator_model_info last.
    engine.set_spec_enabled(false);
    {
        auto r = http_request(port, "GET", "/metrics");
        CHECK_EQ(r.status, 200);
        CHECK(r.headers_raw.find("text/plain; version=0.0.4") != std::string::npos);
        for (const char* name : {"vllm:num_requests_running ", "vllm:num_requests_waiting ",
                                 "vllm:prompt_tokens_total ", "vllm:generation_tokens_total ",
                                 "vllm:prefix_cache_hits_total ", "vllm:prefix_cache_queries_total ",
                                 "stator_kv_blocks_total "}) {
            CHECK(r.body.find(name) != std::string::npos);
        }
        CHECK(r.body.find("spec_decode") == std::string::npos);
        const std::string info_line = "stator_model_info{family=\"inkling2\",format=\"v1\"} 1\n";
        CHECK(r.body.size() >= info_line.size() &&
              r.body.compare(r.body.size() - info_line.size(), info_line.size(), info_line) == 0);
    }
    engine.set_spec_enabled(true);
    {
        auto r = http_request(port, "GET", "/metrics");
        CHECK_EQ(r.status, 200);
        CHECK(r.body.find("vllm:spec_decode_num_draft_tokens_total ") != std::string::npos);
        CHECK(r.body.find("vllm:spec_decode_num_accepted_tokens_total ") != std::string::npos);
        CHECK(r.body.find("vllm:spec_decode_num_drafts_total ") != std::string::npos);
    }
    engine.set_spec_enabled(false);

    // 2e. GET /slots, /server_info, /props, /version
    {
        auto r = http_request(port, "GET", "/slots");
        CHECK_EQ(r.status, 200);
        simdjson::dom::element el;
        CHECK(jp.parse(r.body).get(el) == simdjson::SUCCESS);
        CHECK_EQ(el.get_array().value().size(), 2u);
    }
    {
        auto r = http_request(port, "GET", "/server_info");
        CHECK_EQ(r.status, 200);
        simdjson::dom::element el;
        CHECK(jp.parse(r.body).get(el) == simdjson::SUCCESS);
        CHECK_EQ(std::string(el["quant"].get_string().value()), "p12");
        CHECK_EQ(el["max_model_len"].get_uint64().value(), 65536u);
        CHECK_EQ(std::string(el["spec_method"].get_string().value()), "off");
        CHECK_EQ(std::string(el["ssd_cache_dir"].get_string().value()), "/tmp/stator-ssd-test");
        CHECK_EQ(std::string(el["model_family"].get_string().value()), "inkling2");
        CHECK_EQ(el["bundle_format_version"].get_uint64().value(), 1u);
    }
    {
        ::setenv("STATOR_DFLASH_MODE", "dflash", 1);
        ::setenv("STATOR_DFLASH_DIR", "/tmp/models--incoai--Inkling-2-Mini-DFlash2", 1);
        ::setenv("STATOR_DFLASH_K", "12", 1);
        auto r = http_request(port, "GET", "/server_info");
        CHECK_EQ(r.status, 200);
        simdjson::dom::element el;
        CHECK(jp.parse(r.body).get(el) == simdjson::SUCCESS);
        CHECK_EQ(std::string(el["spec_method"].get_string().value()), "dflash");
        CHECK_EQ(std::string(el["draft_tier"].get_string().value()), "dflash2");
        CHECK_EQ(el["spec_k"].get_uint64().value(), 12u);
        CHECK_EQ(std::string(el["dflash_model"].get_string().value()), "/tmp/models--incoai--Inkling-2-Mini-DFlash2");
        CHECK_EQ(el["dflash_tree"].get_bool().value(), true);

        ::setenv("STATOR_DFLASH_TREE", "0", 1);
        auto r_chain = http_request(port, "GET", "/server_info");
        simdjson::dom::element el_chain;
        CHECK(jp.parse(r_chain.body).get(el_chain) == simdjson::SUCCESS);
        CHECK_EQ(el_chain["dflash_tree"].get_bool().value(), false);

        ::setenv("STATOR_DFLASH_TREE", "1", 1);
        auto r_tree = http_request(port, "GET", "/server_info");
        simdjson::dom::element el_tree;
        CHECK(jp.parse(r_tree.body).get(el_tree) == simdjson::SUCCESS);
        CHECK_EQ(el_tree["dflash_tree"].get_bool().value(), true);

        ::unsetenv("STATOR_DFLASH_TREE");
        ::unsetenv("STATOR_DFLASH_MODE");
        ::unsetenv("STATOR_DFLASH_DIR");
        ::unsetenv("STATOR_DFLASH_K");
    }
    {
        auto r = http_request(port, "GET", "/props");
        CHECK_EQ(r.status, 200);
        simdjson::dom::element el;
        CHECK(jp.parse(r.body).get(el) == simdjson::SUCCESS);
        CHECK_EQ(el["n_ctx"].get_uint64().value(), 65536u);
        CHECK_EQ(el["total_slots"].get_uint64().value(), 16u);
        CHECK_EQ(std::string(el["build_info"].get_string().value()), "stator v0.1 C++20/CUDA");
        CHECK_EQ(std::string(el["model_family"].get_string().value()), "inkling2");
        CHECK_EQ(el["bundle_format_version"].get_uint64().value(), 1u);
    }
    // Launch-meta fallback when the engine does not report family / version.
    engine.set_family_info("", 0);
    {
        simdjson::dom::element el;
        auto r = http_request(port, "GET", "/server_info");
        CHECK(jp.parse(r.body).get(el) == simdjson::SUCCESS);
        CHECK_EQ(std::string(el["model_family"].get_string().value()), "qwen4");
        CHECK_EQ(el["bundle_format_version"].get_uint64().value(), 2u);
        auto p = http_request(port, "GET", "/props");
        CHECK(jp.parse(p.body).get(el) == simdjson::SUCCESS);
        CHECK_EQ(std::string(el["model_family"].get_string().value()), "qwen4");
        auto m = http_request(port, "GET", "/metrics");
        CHECK(m.body.find("stator_model_info{family=\"qwen4\",format=\"v2\"} 1\n") != std::string::npos);
    }
    engine.set_family_info("inkling2", 1);
    {
        auto r = http_request(port, "GET", "/version");
        CHECK_EQ(r.status, 200);
        CHECK(r.body.find("\"git_sha\":\"f9b5f89\"") != std::string::npos);
    }

    // 2f. POST /v1/chat/completions (streaming SSE with every localeval optional param)
    {
        std::vector<int32_t> mock_toks;
        auto push_t = [&](std::string_view s) {
            std::vector<int32_t> v;
            CHECK(tok.encode(s, false, &v).ok());
            mock_toks.insert(mock_toks.end(), v.begin(), v.end());
        };
        mock_toks.push_back(kMsgModel);
        mock_toks.push_back(kContentThink);
        push_t("Step 1.");
        mock_toks.push_back(kEndMessage);
        mock_toks.push_back(kMsgModel);
        mock_toks.push_back(kContentText);
        push_t(R"({"answer":"A"})");
        mock_toks.push_back(kEndMessage);
        engine.set_next_output_tokens(mock_toks, stator::FinishReason::Length);
        engine.set_cached_tokens(0);

        const std::string req_body = fmt::format(R"({{
            "model": "inkling-2-mini",
            "messages": [{{"role": "user", "content": "Pick A"}}],
            "max_tokens": 64, "min_tokens": 10, "temperature": 0.0, "top_p": 1.0, "top_k": 40,
            "min_p": 0.05, "seed": 42, "ignore_eos": true,
            "logit_bias": {{"{}": -100.0, "99999999": 5.0}},
            "stream": true, "stream_options": {{"include_usage": true}},
            "reasoning_effort": "none",
            "response_format": {{"type": "json_schema", "json_schema": {{"name": "Choice",
                "schema": {{"type": "object", "properties": {{"answer": {{"type": "string", "enum": ["A", "B"]}}}},
                           "required": ["answer"]}}}}}}
        }})", kEos);

        const int calls_before = flog.calls;
        auto r = http_request(port, "POST", "/v1/chat/completions", req_body);
        CHECK_EQ(r.status, 200);
        CHECK(!r.sse_events.empty());
        CHECK(!r.sse_events.empty() && r.sse_events.back() == "[DONE]");

        auto captured = engine.last_request();
        CHECK_EQ(captured.sampling.max_tokens, 64u);
        CHECK_EQ(captured.sampling.min_tokens, 10u);
        CHECK(captured.sampling.ignore_eos);
        CHECK(captured.sampling.has_seed);
        CHECK_EQ(captured.sampling.seed, 42u);
        CHECK_EQ(captured.sampling.top_k, 40);
        CHECK_EQ(captured.sampling.logit_bias.size(), 1u);  // out-of-vocab key dropped (vocab_size_real)
        CHECK(!captured.sampling.logit_bias.empty() && captured.sampling.logit_bias[0].first == kEos);
        CHECK(!captured.json_schema.empty());

        // Prompt came from ChatTemplateRenderer::encode_chat with the parsed options.
        std::vector<int32_t> want_prompt;
        CHECK(tok.encode("user:Pick A\n", false, &want_prompt).ok());
        CHECK(captured.prompt_tokens == want_prompt);
        CHECK(tmpl.last_opts().reasoning_effort_str.value_or("") == "none");
        CHECK(!tmpl.last_opts().enable_thinking.has_value());
        CHECK_EQ(flog.calls, calls_before + 1);
        CHECK(!flog.starts.empty() && flog.starts.back() == false);

        std::string acc_reason, acc_content, fin_reason, fp;
        bool saw_usage = false, saw_empty_delta_before_tok1 = false, saw_any_content = false;
        uint64_t cached_toks = 999, reason_toks = 0;
        for (const auto& ev_str : r.sse_events) {
            if (ev_str == "[DONE]") break;
            simdjson::dom::element ev;
            CHECK(jp.parse(ev_str).get(ev) == simdjson::SUCCESS);
            if (ev["system_fingerprint"].is_string()) fp = std::string(ev["system_fingerprint"].get_string().value());
            auto choices = ev["choices"].get_array().value();
            if (choices.size() > 0) {
                auto ch = choices.at(0);
                auto d = ch["delta"].get_object().value();
                std::string_view sv;
                bool has_c = (d["content"].get_string().get(sv) == simdjson::SUCCESS && !sv.empty());
                if (has_c) acc_content.append(sv);
                bool has_rz = (d["reasoning_content"].get_string().get(sv) == simdjson::SUCCESS && !sv.empty());
                if (has_rz) acc_reason.append(sv);
                bool has_fin = (ch["finish_reason"].get_string().get(sv) == simdjson::SUCCESS);
                if (has_fin) fin_reason = std::string(sv);
                if (!has_c && !has_rz && !has_fin && !saw_any_content) saw_empty_delta_before_tok1 = true;
                if (has_c || has_rz) saw_any_content = true;
            }
            simdjson::dom::object u;
            if (ev["usage"].get_object().get(u) == simdjson::SUCCESS) {
                saw_usage = true;
                cached_toks = u["prompt_tokens_details"]["cached_tokens"].get_uint64().value();
                reason_toks = u["completion_tokens_details"]["reasoning_tokens"].get_uint64().value();
                CHECK(ev["timings"]["predicted_per_second"].get_double().value() > 0.0);
            }
        }
        CHECK(!saw_empty_delta_before_tok1);
        CHECK_EQ(acc_reason, "Step 1.");
        CHECK_EQ(acc_content, R"({"answer":"A"})");
        CHECK_EQ(fin_reason, "length");
        CHECK(saw_usage);
        CHECK_EQ(cached_toks, 0u);
        CHECK(reason_toks > 0u);
        CHECK_EQ(fp, "stator-test-p12-plain");
    }

    // 2g. POST /v1/chat/completions (non-streaming + tool calls + cached_tokens > 0 + enable_thinking forwarding)
    {
        std::vector<int32_t> mock_toks;
        auto push_t = [&](std::string_view s) {
            std::vector<int32_t> v;
            CHECK(tok.encode(s, false, &v).ok());
            mock_toks.insert(mock_toks.end(), v.begin(), v.end());
        };
        mock_toks.push_back(kMsgModel);
        push_t("calc");
        mock_toks.push_back(kInvokeJson);
        push_t(R"({"name":"calc","args":{"x":7}})");
        mock_toks.push_back(kEndMessage);
        mock_toks.push_back(kEos);
        engine.set_next_output_tokens(mock_toks, stator::FinishReason::Stop);
        engine.set_cached_tokens(12);

        auto r = http_request(port, "POST", "/v1/chat/completions",
                              R"({"model":"inkling-2-mini","messages":[{"role":"user","content":"Compute 7"}],
                                  "stream":false,"chat_template_kwargs":{"enable_thinking":false},
                                  "tools":[{"type":"function","function":{"name":"calc","description":"d",
                                            "parameters":{"type":"object"}}}]})");
        CHECK_EQ(r.status, 200);
        simdjson::dom::element el;
        CHECK(jp.parse(r.body).get(el) == simdjson::SUCCESS);
        auto ch0 = el["choices"].get_array().value().at(0);
        CHECK_EQ(std::string(ch0["finish_reason"].get_string().value()), "tool_calls");
        auto tc0 = ch0["message"]["tool_calls"].get_array().value().at(0);
        CHECK_EQ(std::string(tc0["function"]["name"].get_string().value()), "calc");
        CHECK_EQ(std::string(tc0["function"]["arguments"].get_string().value()), R"({"x":7})");
        CHECK_EQ(el["usage"]["prompt_tokens_details"]["cached_tokens"].get_uint64().value(), 12u);

        const auto opts = tmpl.last_opts();
        CHECK(opts.enable_thinking.has_value() && !*opts.enable_thinking);  // forwarded, not rewritten
        CHECK(!opts.reasoning_effort_str.has_value());
        CHECK_EQ(opts.tools.size(), 1u);
        CHECK(!opts.tools.empty() && opts.tools[0].name == "calc");
    }

    // 2h. Template errors surface as HTTP 400.
    {
        auto r = http_request(port, "POST", "/v1/chat/completions",
                              R"({"model":"m","messages":[{"role":"user","content":"x"}],"reasoning_effort":"bogus"})");
        CHECK_EQ(r.status, 400);
        auto bad_schema = http_request(port, "POST", "/v1/chat/completions",
                                       R"({"model":"m","messages":[{"role":"user","content":"x"}],
                                           "response_format":{"type":"bogus"}})");
        CHECK_EQ(bad_schema.status, 400);
    }

    // 2i. starts_in_reasoning from encode_chat reaches the ParserFactory: un-opened tokens stream as reasoning.
    {
        tmpl.set_starts_in_reasoning(true);
        std::vector<int32_t> mock_toks;
        CHECK(tok.encode("thinking", false, &mock_toks).ok());
        mock_toks.push_back(kEndMessage);
        mock_toks.push_back(kMsgModel);
        mock_toks.push_back(kContentText);
        for (char c : std::string("done")) mock_toks.push_back(static_cast<uint8_t>(c));
        mock_toks.push_back(kEos);
        engine.set_next_output_tokens(mock_toks, stator::FinishReason::Stop);
        engine.set_cached_tokens(0);
        auto r = http_request(port, "POST", "/v1/chat/completions",
                              R"({"model":"m","messages":[{"role":"user","content":"q"}],"stream":false})");
        CHECK_EQ(r.status, 200);
        simdjson::dom::element el;
        CHECK(jp.parse(r.body).get(el) == simdjson::SUCCESS);
        auto msg = el["choices"].get_array().value().at(0)["message"];
        CHECK_EQ(std::string(msg["reasoning_content"].get_string().value()), "thinking");
        CHECK_EQ(std::string(msg["content"].get_string().value()), "done");
        CHECK(!flog.starts.empty() && flog.starts.back() == true);
        tmpl.set_starts_in_reasoning(false);
    }

    // 2j. POST /v1/completions with raw token-id list[int] + prompt_logprobs (localeval accuracy).
    {
        auto r = http_request(port, "POST", "/v1/completions",
                              R"({"model":"inkling-2-mini","prompt":[40,125,310,999],"max_tokens":1,
                                  "temperature":0,"prompt_logprobs":20})");
        CHECK_EQ(r.status, 200);
        simdjson::dom::element el;
        CHECK(jp.parse(r.body).get(el) == simdjson::SUCCESS);
        auto ch0 = el["choices"].get_array().value().at(0);
        auto ptids = ch0["prompt_token_ids"].get_array().value();
        CHECK_EQ(ptids.size(), 4u);
        CHECK_EQ(ptids.at(0).get_int64().value(), 40);
        CHECK_EQ(ptids.at(3).get_int64().value(), 999);
        auto plp = ch0["prompt_logprobs"].get_array().value();
        CHECK_EQ(plp.size(), 4u);
        CHECK(plp.at(0).is_null());
        auto row3 = plp.at(3).get_object().value();
        CHECK(row3["0"]["logprob"].is_double());
        CHECK_EQ(row3["0"]["rank"].get_int64().value(), 1);
        CHECK(row3["0"]["decoded_token"].is_string());
        CHECK(row3["999"]["logprob"].is_double());
        CHECK_EQ(row3["999"]["rank"].get_int64().value(), 25);

        // Token ids >= vocab_size_real() are rejected.
        auto oov = http_request(port, "POST", "/v1/completions",
                                R"({"model":"m","prompt":[1,5000000],"max_tokens":1,"prompt_logprobs":1})");
        CHECK_EQ(oov.status, 400);
    }

    // 2k. Keep-alive reuse (2 requests over 1 TCP connection) + 16-stream concurrency.
    {
        int fd = connect_local(port);
        CHECK(fd >= 0);
        std::string leftover;
        for (int i = 0; i < 2; ++i) {
            CHECK(send_all(fd, fmt::format("GET /health HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nConnection: keep-alive\r\n\r\n",
                                           port)));
            RawHttpResponse r;
            CHECK(read_http_response(fd, &r, &leftover));
            CHECK_EQ(r.status, 200);
        }
        ::close(fd);
    }
    {
        engine.set_next_output_tokens({kMsgModel, kContentText, 40, kEndMessage, kEos}, stator::FinishReason::Stop);
        engine.set_cached_tokens(0);
        std::atomic<int> ok_count{0};
        std::vector<std::thread> threads;
        for (int t = 0; t < 16; ++t) {
            threads.emplace_back([&, t]() {
                std::string body = fmt::format(
                    R"({{"model":"inkling-2-mini","messages":[{{"role":"user","content":"Stream {}"}}],"stream":true,"stream_options":{{"include_usage":true}}}})",
                    t);
                auto r = http_request(port, "POST", "/v1/chat/completions", body);
                if (r.status == 200 && !r.sse_events.empty() && r.sse_events.back() == "[DONE]") ok_count.fetch_add(1);
            });
        }
        for (auto& th : threads) th.join();
        CHECK_EQ(ok_count.load(), 16);
    }

    // Streaming pipeline overhead at c=1/4/16 (64 output tokens per stream).
    {
        std::vector<int32_t> stream_toks = {kMsgModel, kContentThink};
        for (int i = 0; i < 30; ++i) stream_toks.push_back(65 + (i % 26));
        stream_toks.push_back(kEndMessage);
        stream_toks.push_back(kMsgModel);
        stream_toks.push_back(kContentText);
        for (int i = 0; i < 28; ++i) stream_toks.push_back(97 + (i % 26));
        stream_toks.push_back(kEndMessage);
        stream_toks.push_back(kEos);
        engine.set_next_output_tokens(stream_toks, stator::FinishReason::Stop);
        for (int conc : {1, 4, 16}) {
            auto t0 = std::chrono::steady_clock::now();
            std::atomic<int> ok_c{0};
            std::vector<std::thread> ths;
            for (int t = 0; t < conc; ++t) {
                ths.emplace_back([&, t]() {
                    std::string body = fmt::format(
                        R"({{"model":"inkling-2-mini","messages":[{{"role":"user","content":"Bench stream {}"}}],"stream":true,"stream_options":{{"include_usage":true}}}})",
                        t);
                    auto r = http_request(port, "POST", "/v1/chat/completions", body);
                    if (r.status == 200 && !r.sse_events.empty() && r.sse_events.back() == "[DONE]") ok_c.fetch_add(1);
                });
            }
            for (auto& th : ths) th.join();
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            CHECK_EQ(ok_c.load(), conc);
            fmt::print("  [perf] HTTP/SSE c={:>2} (64 toks/stream): {:.2f} ms total ({:.3f} ms/tok)\n", conc, ms,
                       ms / (conc * 64.0));
        }
    }

    // 2l. Optional live `localeval` client/protocol/accuracy contract (STATOR_LOCALEVAL_PYTHON).
    const char* localeval_py = std::getenv("STATOR_LOCALEVAL_PYTHON");
    if (localeval_py && localeval_py[0] != '\0' && std::filesystem::exists(localeval_py)) {
        std::vector<int32_t> live = {kMsgModel, kContentThink};
        for (char c : std::string("Quick thought.")) live.push_back(static_cast<uint8_t>(c));
        live.push_back(kEndMessage);
        live.push_back(kMsgModel);
        live.push_back(kContentText);
        for (char c : std::string("Final answer is 42.")) live.push_back(static_cast<uint8_t>(c));
        live.push_back(kEndMessage);
        live.push_back(kEos);
        engine.set_next_output_tokens(live, stator::FinishReason::Stop);
        engine.set_cached_tokens(0);
        engine.set_spec_enabled(false);
        const std::string cmd = fmt::format(
            "{} -c '"
            "from localeval.config import Target; "
            "from localeval import client, protocol, accuracy, recipe; "
            "t = Target(name=\"stator-test\", url=\"http://127.0.0.1:{}/v1\", model=\"inkling-2-mini\", thinking_style=\"reasoning_effort\"); "
            "mi = client.model_info(t); "
            "assert mi[\"reachable\"] and mi[\"max_model_len\"] == 65536, mi; "
            "act = client.server_activity(t); "
            "assert act[\"state\"] == \"idle\" and act[\"source\"] == \"/metrics\", act; "
            "li = recipe.server_launch_info(t); "
            "assert \"server_info\" in li and \"llamacpp_props\" in li, li; "
            "c = client.Client(t, pin_sampling=True, eos_ids=[{}]); "
            "res = c.chat([{{\"role\":\"user\",\"content\":\"What is 6*7?\"}}], max_tokens=32, temperature=0.0, force_tokens=True, thinking=\"off\"); "
            "assert res.ok and not c.dropped, (res.error, c.dropped); "
            "assert res.text == \"Final answer is 42.\" and res.reasoning == \"Quick thought.\", (res.text, res.reasoning); "
            "code, body = client._get(t.root_url + \"/metrics\", {{}}); "
            "eng_p, cnt_p = protocol.read_counters(protocol.parse_prometheus(body)); "
            "assert eng_p == \"vllm\" and cnt_p[\"draft\"] == 0.0, (eng_p, cnt_p); "
            "sc = accuracy.fetch(t, [40, 125, 310], k=20); "
            "assert len(sc.rows) == 3 and sc.rows[0] is None and sc.token_ids == [40, 125, 310]; "
            "print(\"LOCALEVAL_LIVE_CONTRACT_OK\")'",
            localeval_py, port, kEos);
        CHECK_EQ(std::system(cmd.c_str()), 0);
    } else {
        fmt::print("  [skip] live localeval check (set STATOR_LOCALEVAL_PYTHON)\n");
    }

    server.stop();
}

// ============================================================================
// Test 3: empty ParserFactory falls back to ReasoningStreamParser::create(tokenizer, starts)
// ============================================================================
void test_empty_parser_factory() {
    fmt::print("[TEST] Empty ParserFactory falls back to ReasoningStreamParser::create...\n");
    MockTokenizer tok;
    MockChatTemplate tmpl(tok);
    MockEngine engine;
    stator::server::OpenAiApiHandler api(engine, tok, tmpl, stator::server::ParserFactory{}, {});
    std::vector<int32_t> toks = {kMsgModel, kContentThink, 'r', kEndMessage, kMsgModel, kContentText, 'c', kEos};
    engine.set_next_output_tokens(toks, stator::FinishReason::Stop);

    stator::server::HttpServerConfig hcfg;
    hcfg.port = 0;
    stator::server::HttpServer server(
        hcfg,
        [&api](const stator::server::HttpRequest& req, stator::server::SseWriter* writer,
               stator::server::HttpResponse* resp, bool* handled) { api.handle(req, writer, resp, handled); });
    CHECK(server.start().ok());
    auto r = http_request(server.bound_port(), "POST", "/v1/chat/completions",
                          R"({"model":"m","messages":[{"role":"user","content":"q"}],"stream":false})");
    CHECK_EQ(r.status, 200);
    simdjson::dom::parser jp;
    simdjson::dom::element el;
    CHECK(jp.parse(r.body).get(el) == simdjson::SUCCESS);
    auto msg = el["choices"].get_array().value().at(0)["message"];
    CHECK_EQ(std::string(msg["reasoning_content"].get_string().value()), "r");
    CHECK_EQ(std::string(msg["content"].get_string().value()), "c");
    server.stop();
}

// ============================================================================
// Test 4: Wave 6 bridge propagation (JSON metrics, thinking_budget, reasoning_tokens, disconnect cancel)
// ============================================================================
void test_wave6_bridge() {
    fmt::print("[TEST] Wave 6 bridge: JSON metrics, thinking_budget, reasoning_tokens, client disconnect...\n");
    MockTokenizer tok;
    MockChatTemplate tmpl(tok);
    MockEngine engine;
    stator::server::OpenAiApiHandler api(engine, tok, tmpl, stator::server::ParserFactory{}, {});
    stator::server::HttpServerConfig hcfg;
    hcfg.port = 0;
    stator::server::HttpServer server(
        hcfg,
        [&api](const stator::server::HttpRequest& req, stator::server::SseWriter* writer,
               stator::server::HttpResponse* resp, bool* handled) { api.handle(req, writer, resp, handled); });
    CHECK(server.start().ok());
    const uint16_t port = server.bound_port();
    simdjson::dom::parser jp;
    simdjson::dom::element el;

    for (const bool spec : {false, true}) {
        engine.set_spec_enabled(spec);
        auto r = http_request(port, "GET", "/metrics?format=json");
        CHECK_EQ(r.status, 200);
        CHECK(r.headers_raw.find("application/json") != std::string::npos);
        CHECK(jp.parse(r.body).get(el) == simdjson::SUCCESS);
        CHECK(r.body.find("stator_kv_blocks_total") != std::string::npos);
        CHECK_EQ(r.body.find("spec_decode_") != std::string::npos, spec);
    }

    engine.set_next_output_tokens({kMsgModel, kContentThink, 'a', 'b', kEndMessage, kMsgModel, kContentText, 'c', kEos},
                                  stator::FinishReason::Stop);
    {
        auto r = http_request(port, "POST", "/v1/chat/completions",
                              R"({"model":"m","messages":[{"role":"user","content":"q"}],"thinking_budget":17})");
        CHECK_EQ(r.status, 200);
        CHECK(engine.last_request().sampling.has_thinking_budget);
        CHECK_EQ(engine.last_request().sampling.thinking_budget, 17u);
        CHECK(jp.parse(r.body).get(el) == simdjson::SUCCESS);
        uint64_t reasoning = 0;
        CHECK(el["usage"]["completion_tokens_details"]["reasoning_tokens"].get(reasoning) == simdjson::SUCCESS);
        CHECK(reasoning > 0u);
    }
    {
        auto r = http_request(port, "POST", "/v1/chat/completions",
                              R"({"model":"m","messages":[{"role":"user","content":"q"}],)"
                              R"("thinking":{"type":"enabled","budget_tokens":9}})");
        CHECK_EQ(r.status, 200);
        CHECK_EQ(engine.last_request().sampling.thinking_budget, 9u);
        auto r2 = http_request(port, "POST", "/v1/chat/completions",
                               R"({"model":"m","messages":[{"role":"user","content":"q"}]})");
        CHECK_EQ(r2.status, 200);
        CHECK(!engine.last_request().sampling.has_thinking_budget);
    }

    for (const bool stream : {false, true}) {
        auto saw_cancel = std::make_shared<std::atomic<bool>>(false);
        engine.set_hang_until_cancel(saw_cancel);
        const std::string body = fmt::format(
            R"({{"model":"m","messages":[{{"role":"user","content":"q"}}],"stream":{}}})", stream);
        const std::string req = fmt::format(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
            "Content-Length: {}\r\n\r\n{}",
            body.size(), body);
        const int fd = connect_local(port);
        CHECK(fd >= 0);
        CHECK(send_all(fd, req));
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        CHECK(!saw_cancel->load());
        ::close(fd);
        for (int i = 0; i < 400 && !saw_cancel->load(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(5));
        CHECK(saw_cancel->load());
    }
    engine.set_hang_until_cancel(nullptr);
    server.stop();
}

} // namespace

int main() {
    test_prometheus_serializer();
    test_http_server_contract();
    test_empty_parser_factory();
    test_wave6_bridge();
    if (g_failures == 0) {
        fmt::print("ALL SERVER CONTRACT TESTS PASSED!\n");
        return 0;
    }
    fmt::print(stderr, "{} TEST ASSERTION(S) FAILED!\n", g_failures);
    return 1;
}
