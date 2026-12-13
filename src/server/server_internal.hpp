#pragma once

// src/server/server_internal.hpp — Internal interfaces for Stator native HTTP/SSE server,
// OpenAI API router, and Prometheus metrics serializer.

#include "stator/engine.hpp"
#include "stator/tokenizer.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace stator::server {

// Redacted launch metadata surfaced on `GET /server_info` and `GET /props`.
struct ServerLaunchMeta {
    std::string quant          = "fp8";
    std::string spec_cut       = "adaptive";
    std::string ssd_cache_dir;
    std::string dflash_model;
    uint32_t    dflash_k       = 0;
    std::string dflash_prec;
    int         dflash_tree    = -1; // -1 = auto/env, 0 = chain, 1 = tree
    std::string cuda_toolchain = "cuda13.0/sm_121a";
    std::string build_info     = "stator v0.1 C++20/CUDA"; // stator-serve appends " (<family>)"
    // Fallbacks when Engine::server_info() leaves them empty / 0.
    std::string model_family;              // "inkling2" | "qwen4" (ModelBackend::family_name())
    uint32_t    bundle_format_version = 0; // `.stator` / `.dynamo` header format_version (1 | 2)
};

// Creates the per-request streaming parser at admission (`starts_in_reasoning` from
// ChatTemplateRenderer::encode_chat). Typically wraps ModelBackend::create_reasoning_parser.
using ParserFactory = std::function<std::unique_ptr<ReasoningStreamParser>(bool starts_in_reasoning)>;

struct HttpRequest {
    std::string method;
    std::string path;   // Path without query string
    std::string query;  // Optional query string without leading '?'
    std::unordered_map<std::string, std::string> headers; // lowercase header names
    std::string body;
    bool        keep_alive = true;
};

struct HttpResponse {
    int         status       = 200;
    std::string content_type = "application/json; charset=utf-8";
    std::string body;
    std::vector<std::pair<std::string, std::string>> extra_headers;
};

// Zero-buffering chunked SSE writer bound to an active client TCP socket (`TCP_NODELAY`).
class SseWriter {
public:
    SseWriter(int fd, std::shared_ptr<std::atomic<bool>> cancel_flag, bool keep_alive);

    // Send HTTP 200 SSE response headers once. Thread-safe.
    bool begin_sse();

    // Immediately flush `data: <json_payload>\n\n` as one HTTP/1.1 chunk in a single send().
    bool write_sse_data(std::string_view json_payload);

    // Flush a pre-coalesced buffer of one or more HTTP/1.1 SSE chunks in a single send() syscall,
    // optionally marking the stream finished if `marks_finished == true`.
    bool write_raw_chunks(std::string_view raw_chunked_wire, bool marks_finished = false);

    // Append one HTTP/1.1 chunked SSE frame (`<hex>\r\ndata: <json_payload>\n\n\r\n`) to `*out_wire`.
    static void append_sse_chunk(std::string_view json_payload, std::string* out_wire);

    // v0.20: same wire bytes as append_sse_chunk(head + mid + tail) without materialising the concatenated payload
    // (the streaming hot path appends a prebuilt per-request JSON prefix, the escaped delta and a constant suffix).
    static void append_sse_chunk3(std::string_view head, std::string_view mid, std::string_view tail,
                                  std::string* out_wire);

    // Append `data: [DONE]\n\n` chunk + terminal zero-length chunk (`e\r\ndata: [DONE]\n\n\r\n0\r\n\r\n`).
    static void append_done_chunk(std::string* out_wire);

    // Flush `data: [DONE]\n\n` and terminating HTTP/1.1 zero-length chunk.
    bool finish_sse();

    // Send a non-streaming HTTP error/JSON response if SSE headers have not been sent yet.
    bool send_plain_response(const HttpResponse& resp);

    bool headers_sent() const noexcept { return headers_sent_.load(std::memory_order_acquire); }
    bool disconnected() const noexcept { return disconnected_.load(std::memory_order_acquire); }
    std::shared_ptr<std::atomic<bool>> cancel_flag() const noexcept { return cancel_flag_; }

private:
    bool send_all_locked(const char* data, size_t len);

    int                                fd_ = -1;
    std::shared_ptr<std::atomic<bool>> cancel_flag_;
    bool                               keep_alive_ = true;
    std::atomic<bool>                  headers_sent_{false};
    std::atomic<bool>                  finished_{false};
    std::atomic<bool>                  disconnected_{false};
    mutable std::mutex                 write_mu_;
};

// v0.20 HTTP streaming fast path (default ON; rollback STATOR_NO_V20_HTTP_FAST set, non-empty and not "0"). Read once
// per connection / request (never per token). Wire bytes are identical in both modes; the fast path only changes
// socket options (SO_KEEPALIVE, Linux TCP_QUICKACK), wake-ups (the engine callback notifies only a SLEEPING stream
// consumer), per-token formatting (prebuilt per-request JSON prefixes, no intermediate payload copy) and coalescing
// (chunks of tokens that are already queued are drained into the same single send()).
bool http_v20_fast_enabled() noexcept;

// v0.20 burst-admission signals published by HttpServer (process-wide; maintained only on the fast path):
//   * http_reading_requests(): connections that have received bytes of a NEW request that is not fully parsed yet
//     (idle keep-alive sockets blocked waiting for their next request are NOT counted);
//   * http_last_activity_ns(): steady_clock nanoseconds (time_since_epoch) of the latest accept() or first-bytes-of-
//     request event, so the admission quiet window also covers requests still in flight on the wire.
uint32_t http_reading_requests() noexcept;
int64_t  http_last_activity_ns() noexcept;

// Handler invoked for each parsed HTTP request on its connection thread.
// If the handler streams via `writer`, it sets `*handled_via_writer = true`;
// otherwise it populates `*out_resp` and the server sends it.
using RequestHandler = std::function<void(const HttpRequest& req,
                                          SseWriter* writer,
                                          HttpResponse* out_resp,
                                          bool* handled_via_writer)>;

struct HttpServerConfig {
    std::string host            = "127.0.0.1";
    uint16_t    port            = 8080;   // 0 = ephemeral OS-assigned port (great for tests)
    uint32_t    max_connections = 256;
    uint32_t    keepalive_sec   = 60;
    size_t      max_body_bytes  = 64u * 1024u * 1024u;
};

class HttpServer {
public:
    HttpServer(HttpServerConfig cfg, RequestHandler handler);
    ~HttpServer();

    HttpServer(const HttpServer&) = delete;
    HttpServer& operator=(const HttpServer&) = delete;

    // Bind, listen, and spawn poll accept loop.
    Status start();

    // Gracefully wake accept loop & idle connections, close listener & active sockets, and join all threads.
    void stop();

    // Actual bound TCP port (useful when cfg.port == 0).
    uint16_t bound_port() const noexcept;
    bool     is_running() const noexcept;
    uint32_t active_connections() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Format Prometheus text exposition (`text/plain; version=0.0.4; charset=utf-8`).
// Omits `vllm:spec_decode_*` completely when `snap.spec_enabled == false` (localeval `absent_is_off`).
std::string format_prometheus_metrics(const PrometheusSnapshot& snap);

// Same as above, plus the info gauge `stator_model_info{family="<family>",format="v<N>"} 1` appended last
// (`family` empty => "unknown").
std::string format_prometheus_metrics(const PrometheusSnapshot& snap,
                                      std::string_view model_family,
                                      uint32_t bundle_format_version);

// OpenAI & localeval-compliant HTTP/SSE API router.
class OpenAiApiHandler {
public:
    // `tokenizer` and `chat_template` must outlive the handler. An empty `parser_factory` (or one returning
    // nullptr) falls back to `ReasoningStreamParser::create(tokenizer, starts_in_reasoning)`.
    OpenAiApiHandler(Engine& engine,
                     const Tokenizer& tokenizer,
                     const ChatTemplateRenderer& chat_template,
                     ParserFactory parser_factory,
                     ServerLaunchMeta launch_meta = {});

    void set_active_connections_source(std::function<uint32_t()> fn) {
        active_conns_fn_ = std::move(fn);
    }

    void handle(const HttpRequest& req,
                SseWriter* writer,
                HttpResponse* out_resp,
                bool* handled_via_writer);

private:
    struct BurstScopeGuard;
    struct CoalescedSubmitItem;
    void handle_health(HttpResponse* resp);
    void handle_models(HttpResponse* resp);
    void handle_metrics(HttpResponse* resp);
    void handle_slots(HttpResponse* resp);
    void handle_server_info(HttpResponse* resp);
    void handle_props(HttpResponse* resp);
    void handle_version(HttpResponse* resp);
    void handle_chat_completions(const HttpRequest& req,
                                 SseWriter* writer,
                                 HttpResponse* resp,
                                 bool* handled_via_writer);
    void handle_completions(const HttpRequest& req,
                            SseWriter* writer,
                            HttpResponse* resp,
                            bool* handled_via_writer);

    std::unique_ptr<ReasoningStreamParser> make_parser(bool starts_in_reasoning) const;
    std::string   resolved_model_family(const ServerInfo& info) const;
    uint32_t      resolved_bundle_format_version(const ServerInfo& info) const;

    Engine&                     engine_;
    const Tokenizer&            tokenizer_;
    const ChatTemplateRenderer& chat_template_;
    ParserFactory               parser_factory_;
    ServerLaunchMeta            launch_meta_;
    std::atomic<uint64_t> next_req_id_{1};
    int64_t               created_epoch_ = 0;

    // Concurrent burst admission coalescing (zero latency at c=1; coalesces simultaneous c=4/c=16 waves
    // so Step 0 admit_requests() sees the full batch instead of waking solo on the first keep-alive socket).
    std::function<uint32_t()>           active_conns_fn_;
    std::atomic<uint32_t>               active_generations_{0};
    std::atomic<uint32_t>               tokenizing_requests_{0};
    std::atomic<int64_t>                last_arrival_ns_{0};
    std::mutex                          admit_mu_;
    std::condition_variable             admit_cv_;
    std::vector<CoalescedSubmitItem*>   coalesced_queue_;
};

} // namespace stator::server
