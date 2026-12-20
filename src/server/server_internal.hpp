#pragma once

// src/server/server_internal.hpp — Thin Stator server bridge over `armature::server`.

#include "stator/engine.hpp"
#include "stator/tokenizer.hpp"
#include "../../third_party/armature/src/server/server_internal.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>

namespace stator::server {

using ParserFactory    = armature::server::ParserFactory;
using HttpRequest      = armature::server::HttpRequest;
using HttpResponse     = armature::server::HttpResponse;
using SseWriter        = armature::server::SseWriter;
using RequestHandler   = armature::server::RequestHandler;
using HttpServerConfig = armature::HttpServerConfig;
using HttpServer       = armature::server::HttpServer;

inline bool     http_v20_fast_enabled() noexcept { return armature::server::http_fast_path_enabled(); }
inline uint32_t http_reading_requests() noexcept { return armature::server::http_reading_requests(); }
inline int64_t  http_last_activity_ns() noexcept { return armature::server::http_last_activity_ns(); }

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
    std::string build_info     = "stator v0.1 C++20/CUDA";
    std::string model_family;
    uint32_t    bundle_format_version = 0;
};

// Format Prometheus text exposition (`vllm:*` + `stator_*`), delegating to `armature::format_prometheus_metrics`.
std::string format_prometheus_metrics(const PrometheusSnapshot& snap);
std::string format_prometheus_metrics(const PrometheusSnapshot& snap,
                                      std::string_view model_family,
                                      uint32_t bundle_format_version);

// OpenAI & localeval-compliant HTTP/SSE API router delegating to `armature::server::OpenAiApiHandler`.
class OpenAiApiHandler {
public:
    OpenAiApiHandler(Engine& engine,
                     const Tokenizer& tokenizer,
                     const ChatTemplateRenderer& chat_template,
                     ParserFactory parser_factory,
                     ServerLaunchMeta launch_meta = {});
    ~OpenAiApiHandler();

    OpenAiApiHandler(const OpenAiApiHandler&) = delete;
    OpenAiApiHandler& operator=(const OpenAiApiHandler&) = delete;

    void set_active_connections_source(std::function<uint32_t()> fn);

    void handle(const HttpRequest& req,
                SseWriter* writer,
                HttpResponse* out_resp,
                bool* handled_via_writer);

private:
    std::unique_ptr<armature::Engine>                   adapter_;
    std::unique_ptr<armature::server::OpenAiApiHandler> impl_;
};

} // namespace stator::server
