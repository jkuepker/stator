// src/server/http_server.cpp — Portable POSIX poll + llhttp HTTP/1.1 Keep-Alive & SSE Server
//
// Design priorities for `localeval` TTFT & ITL fidelity:
//   - `TCP_NODELAY` enabled on every accepted socket (zero Nagle latency).
//   - `MSG_NOSIGNAL` (Linux) / `SO_NOSIGPIPE` (BSD/macOS) + `SIGPIPE` ignore (no termination on abort).
//   - Zero-buffering chunked SSE writes: each `data: {...}\n\n` flushes in a single `send()`.
//   - Instant client-disconnect detection propagates `cancel_flag->store(true)` to the engine.
//   - `poll` accept loop + self-pipe wake for deterministic <1 ms shutdown on Linux and macOS.
//   - v0.20 fast path (rollback `STATOR_NO_V20_HTTP_FAST=1`): SO_KEEPALIVE + Linux `TCP_QUICKACK` re-armed after
//     every request read (no 40 ms delayed-ACK on keep-alive request bytes); constant SSE header blocks (no per-request
//     formatting; identical bytes in both modes).

#include "server_internal.hpp"

#include <fmt/format.h>
#include <llhttp.h>

#include <arpa/inet.h>
#include <cerrno>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/types.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <list>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace stator::server {
namespace {

const char* http_reason_phrase(int status) noexcept {
    switch (status) {
        case 200: return "OK";
        case 204: return "No Content";
        case 400: return "Bad Request";
        case 401: return "Unauthorized";
        case 403: return "Forbidden";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 413: return "Payload Too Large";
        case 422: return "Unprocessable Entity";
        case 429: return "Too Many Requests";
        case 500: return "Internal Server Error";
        case 501: return "Not Implemented";
        case 503: return "Service Unavailable";
        default:  return "Error";
    }
}

// Linux only: ACK the client's request bytes immediately instead of arming the 40 ms delayed-ACK timer (the kernel
// clears TCP_QUICKACK again after a while, so it is re-armed after every request read). No-op elsewhere (macOS).
void quick_ack(int fd) noexcept {
#ifdef TCP_QUICKACK
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_QUICKACK, &one, sizeof(one));
#else
    (void)fd;
#endif
}

void set_socket_low_latency(int fd, bool v20_fast) noexcept {
    // Clear O_NONBLOCK if inherited from listen_fd so large blocking HTTP responses
    // (e.g. >320 KB prompt_logprobs) never truncate on EAGAIN.
    int flags = ::fcntl(fd, F_GETFL, 0);
    if (flags >= 0 && (flags & O_NONBLOCK)) {
        ::fcntl(fd, F_SETFL, flags & ~O_NONBLOCK);
    }
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#ifdef SO_NOSIGPIPE
    setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
    if (v20_fast) {
        // Long-lived keep-alive benchmark sockets: detect dead peers (their cancel_flag then frees the slot).
        setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &one, sizeof(one));
        quick_ack(fd);
    }
}

// Byte-identical to the fmt::format of the v0.1 header template for each Connection value (no per-request format).
constexpr char kSseHeaderKeepAlive[] =
    "HTTP/1.1 200 OK\r\n"
    "Content-Type: text/event-stream; charset=utf-8\r\n"
    "Cache-Control: no-cache\r\n"
    "X-Accel-Buffering: no\r\n"
    "Transfer-Encoding: chunked\r\n"
    "Connection: keep-alive\r\n"
    "Access-Control-Allow-Origin: *\r\n"
    "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
    "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
    "\r\n";
constexpr char kSseHeaderClose[] =
    "HTTP/1.1 200 OK\r\n"
    "Content-Type: text/event-stream; charset=utf-8\r\n"
    "Cache-Control: no-cache\r\n"
    "X-Accel-Buffering: no\r\n"
    "Transfer-Encoding: chunked\r\n"
    "Connection: close\r\n"
    "Access-Control-Allow-Origin: *\r\n"
    "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
    "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
    "\r\n";

std::string_view sse_header(bool keep_alive) noexcept {
    return keep_alive ? std::string_view(kSseHeaderKeepAlive, sizeof(kSseHeaderKeepAlive) - 1u)
                      : std::string_view(kSseHeaderClose, sizeof(kSseHeaderClose) - 1u);
}

std::string to_lower_ascii(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (char c : sv) {
        out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    }
    return out;
}

bool send_all_raw(int fd, const char* data, size_t len) noexcept {
#ifdef MSG_NOSIGNAL
    constexpr int kSendFlags = MSG_NOSIGNAL;
#else
    constexpr int kSendFlags = 0;
#endif
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = ::send(fd, data + sent, len - sent, kSendFlags);
        if (n > 0) {
            sent += static_cast<size_t>(n);
        } else if (n < 0 && errno == EINTR) {
            continue;
        } else if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            struct pollfd pfd{};
            pfd.fd = fd;
            pfd.events = POLLOUT;
            int pr = ::poll(&pfd, 1, 30000);
            if (pr > 0) continue;
            return false;
        } else {
            return false;
        }
    }
    return true;
}

std::string serialize_http_response(const HttpResponse& resp, bool keep_alive) {
    std::string out;
    out.reserve(resp.body.size() + 256);
    fmt::format_to(std::back_inserter(out),
                   "HTTP/1.1 {} {}\r\n"
                   "Content-Type: {}\r\n"
                   "Content-Length: {}\r\n"
                   "Connection: {}\r\n"
                   "Access-Control-Allow-Origin: *\r\n"
                   "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
                   "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n",
                   resp.status,
                   http_reason_phrase(resp.status),
                   resp.content_type,
                   resp.body.size(),
                   keep_alive ? "keep-alive" : "close");
    for (const auto& [k, v] : resp.extra_headers) {
        fmt::format_to(std::back_inserter(out), "{}: {}\r\n", k, v);
    }
    out.append("\r\n");
    out.append(resp.body);
    return out;
}

// ============================================================================
// llhttp Incremental Request Parser State
// ============================================================================
struct ParserContext {
    HttpRequest req;
    std::string cur_header_field;
    std::string cur_header_value;
    std::string raw_url;
    bool        in_header_value = false;
    bool        message_done    = false;
    bool        body_too_large  = false;
    size_t      max_body_bytes  = 64u * 1024u * 1024u;
    int         fd              = -1;    // client socket (interim `100 Continue` responses)
    bool        v20_fast        = false; // STATOR_NO_V20_HTTP_FAST clear

    void flush_header() {
        if (!cur_header_field.empty()) {
            std::string k = to_lower_ascii(cur_header_field);
            auto it = req.headers.find(k);
            if (it == req.headers.end()) {
                req.headers.emplace(std::move(k), std::move(cur_header_value));
            } else {
                it->second.append(", ");
                it->second.append(cur_header_value);
            }
            cur_header_field.clear();
            cur_header_value.clear();
        }
        in_header_value = false;
    }

    void reset(size_t max_bytes) {
        req = HttpRequest{};
        cur_header_field.clear();
        cur_header_value.clear();
        raw_url.clear();
        in_header_value = false;
        message_done = false;
        body_too_large = false;
        max_body_bytes = max_bytes;
    }
};

int cb_on_url(llhttp_t* p, const char* at, size_t len) {
    auto* ctx = static_cast<ParserContext*>(p->data);
    ctx->raw_url.append(at, len);
    return 0;
}

int cb_on_header_field(llhttp_t* p, const char* at, size_t len) {
    auto* ctx = static_cast<ParserContext*>(p->data);
    if (ctx->in_header_value) {
        ctx->flush_header();
    }
    ctx->cur_header_field.append(at, len);
    return 0;
}

int cb_on_header_value(llhttp_t* p, const char* at, size_t len) {
    auto* ctx = static_cast<ParserContext*>(p->data);
    ctx->in_header_value = true;
    ctx->cur_header_value.append(at, len);
    return 0;
}

int cb_on_headers_complete(llhttp_t* p) {
    auto* ctx = static_cast<ParserContext*>(p->data);
    ctx->flush_header();
    ctx->req.method = llhttp_method_name(static_cast<llhttp_method_t>(p->method));
    size_t qpos = ctx->raw_url.find('?');
    if (qpos == std::string::npos) {
        ctx->req.path = ctx->raw_url;
    } else {
        ctx->req.path = ctx->raw_url.substr(0, qpos);
        ctx->req.query = ctx->raw_url.substr(qpos + 1);
    }
    ctx->req.keep_alive = (llhttp_should_keep_alive(p) != 0);
    // v0.20: answer `Expect: 100-continue` (curl and some HTTP clients send it for larger POST bodies and then hold
    // the body back for up to 1 s waiting for this interim response). Never sent for oversize bodies (413 follows).
    if (ctx->v20_fast && ctx->fd >= 0 && p->content_length > 0 && p->content_length <= ctx->max_body_bytes) {
        const auto it = ctx->req.headers.find("expect");
        if (it != ctx->req.headers.end() && to_lower_ascii(it->second) == "100-continue") {
            static constexpr char k100[] = "HTTP/1.1 100 Continue\r\n\r\n";
            (void)send_all_raw(ctx->fd, k100, sizeof(k100) - 1u);
        }
    }
    if (p->content_length > 0 && p->content_length <= ctx->max_body_bytes) {
        // Reserve exact body + 64B slack so llhttp body append has 0 reallocs and simdjson can parse zero-copy.
        ctx->req.body.reserve(static_cast<size_t>(p->content_length) + 64u);
    }
    return 0;
}

int cb_on_body(llhttp_t* p, const char* at, size_t len) {
    auto* ctx = static_cast<ParserContext*>(p->data);
    if (ctx->req.body.size() + len > ctx->max_body_bytes) {
        ctx->body_too_large = true;
        return HPE_USER;
    }
    ctx->req.body.append(at, len);
    return 0;
}

int cb_on_message_complete(llhttp_t* p) {
    auto* ctx = static_cast<ParserContext*>(p->data);
    ctx->message_done = true;
    return HPE_PAUSED; // Pause cleanly so pipelined bytes stay intact in buffer!
}

} // namespace

bool http_v20_fast_enabled() noexcept {
    const char* v = std::getenv("STATOR_NO_V20_HTTP_FAST");
    return !(v != nullptr && v[0] != '\0' && !(v[0] == '0' && v[1] == '\0'));
}

namespace {
std::atomic<uint32_t> g_http_reading_reqs{0};
std::atomic<int64_t>  g_http_last_activity_ns{0};

void note_http_activity() noexcept {
    const int64_t now = std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now().time_since_epoch())
                            .count();
    g_http_last_activity_ns.store(now, std::memory_order_release);
}
} // namespace

uint32_t http_reading_requests() noexcept { return g_http_reading_reqs.load(std::memory_order_acquire); }
int64_t  http_last_activity_ns() noexcept { return g_http_last_activity_ns.load(std::memory_order_acquire); }

// ============================================================================
// SseWriter Implementation
// ============================================================================
SseWriter::SseWriter(int fd, std::shared_ptr<std::atomic<bool>> cancel_flag, bool keep_alive)
    : fd_(fd), cancel_flag_(std::move(cancel_flag)), keep_alive_(keep_alive) {}

bool SseWriter::send_all_locked(const char* data, size_t len) {
    if (disconnected_.load(std::memory_order_relaxed)) return false;
    if (!send_all_raw(fd_, data, len)) {
        disconnected_.store(true, std::memory_order_release);
        if (cancel_flag_) {
            cancel_flag_->store(true, std::memory_order_release);
        }
        return false;
    }
    return true;
}

bool SseWriter::begin_sse() {
    std::lock_guard<std::mutex> lock(write_mu_);
    if (headers_sent_.load(std::memory_order_relaxed)) {
        return !disconnected_.load(std::memory_order_relaxed);
    }
    const std::string_view hdr = sse_header(keep_alive_);
    headers_sent_.store(true, std::memory_order_release);
    return send_all_locked(hdr.data(), hdr.size());
}

void SseWriter::append_sse_chunk(std::string_view json_payload, std::string* out_wire) {
    const size_t body_len = 6u + json_payload.size() + 2u; // "data: " + payload + "\n\n"
    fmt::format_to(std::back_inserter(*out_wire), "{:x}\r\ndata: ", body_len);
    out_wire->append(json_payload);
    out_wire->append("\n\n\r\n");
}

void SseWriter::append_sse_chunk3(std::string_view head, std::string_view mid, std::string_view tail,
                                  std::string* out_wire) {
    const size_t payload  = head.size() + mid.size() + tail.size();
    const size_t body_len = 6u + payload + 2u; // "data: " + payload + "\n\n"
    out_wire->reserve(out_wire->size() + payload + 24u);
    fmt::format_to(std::back_inserter(*out_wire), "{:x}\r\ndata: ", body_len);
    out_wire->append(head);
    out_wire->append(mid);
    out_wire->append(tail);
    out_wire->append("\n\n\r\n");
}

void SseWriter::append_done_chunk(std::string* out_wire) {
    static constexpr char kDoneChunk[] = "e\r\ndata: [DONE]\n\n\r\n0\r\n\r\n";
    out_wire->append(kDoneChunk, sizeof(kDoneChunk) - 1u);
}

bool SseWriter::write_sse_data(std::string_view json_payload) {
    std::string chunk;
    chunk.reserve(json_payload.size() + 32u);
    append_sse_chunk(json_payload, &chunk);
    return write_raw_chunks(chunk, /*marks_finished=*/false);
}

bool SseWriter::write_raw_chunks(std::string_view raw_chunked_wire, bool marks_finished) {
    if (raw_chunked_wire.empty() && !marks_finished) return true;
    std::lock_guard<std::mutex> lock(write_mu_);
    if (finished_.load(std::memory_order_relaxed) || disconnected_.load(std::memory_order_relaxed)) {
        return false;
    }
    if (!headers_sent_.load(std::memory_order_relaxed)) {
        const std::string_view hdr = sse_header(keep_alive_);
        headers_sent_.store(true, std::memory_order_release);
        if (!send_all_locked(hdr.data(), hdr.size())) return false;
    }
    if (marks_finished) {
        finished_.store(true, std::memory_order_release);
    }
    if (raw_chunked_wire.empty()) return true;
    return send_all_locked(raw_chunked_wire.data(), raw_chunked_wire.size());
}

bool SseWriter::finish_sse() {
    std::lock_guard<std::mutex> lock(write_mu_);
    if (finished_.exchange(true, std::memory_order_acq_rel)) {
        return !disconnected_.load(std::memory_order_relaxed);
    }
    if (!headers_sent_.load(std::memory_order_relaxed)) {
        return true;
    }
    static constexpr char kDoneChunk[] = "e\r\ndata: [DONE]\n\n\r\n0\r\n\r\n";
    return send_all_locked(kDoneChunk, sizeof(kDoneChunk) - 1u);
}

bool SseWriter::send_plain_response(const HttpResponse& resp) {
    std::lock_guard<std::mutex> lock(write_mu_);
    if (headers_sent_.exchange(true, std::memory_order_acq_rel)) {
        return false;
    }
    finished_.store(true, std::memory_order_release);
    std::string wire = serialize_http_response(resp, keep_alive_);
    return send_all_locked(wire.data(), wire.size());
}

// ============================================================================
// HttpServer Implementation
// ============================================================================
struct HttpServer::Impl {
    struct ConnEntry {
        int fd = -1;
        std::shared_ptr<std::atomic<bool>> cancel_flag;
        std::thread thread;
        std::atomic<bool> finished{false};
    };

    HttpServerConfig cfg;
    RequestHandler   handler;
    int              listen_fd    = -1;
    int              stop_pipe[2] = {-1, -1};
    uint16_t         bound_port   = 0;
    std::atomic<bool> running{false};
    std::atomic<bool> stopping{false};
    std::atomic<uint32_t> active_conns{0};

    std::thread accept_thread;
    std::mutex  conns_mu;
    std::list<std::unique_ptr<ConnEntry>> conns;

    Impl(HttpServerConfig c, RequestHandler h)
        : cfg(std::move(c)), handler(std::move(h)) {}

    ~Impl() {
        stop();
    }

    Status start() {
        if (running.load(std::memory_order_acquire)) {
            return Status::Err(ErrorCode::InvalidArgument, "HttpServer already running");
        }
        std::signal(SIGPIPE, SIG_IGN);

        if (::pipe(stop_pipe) != 0) {
            return Status::Err(ErrorCode::IoError, "pipe() failed");
        }
        ::fcntl(stop_pipe[0], F_SETFL, O_NONBLOCK);
        ::fcntl(stop_pipe[1], F_SETFL, O_NONBLOCK);

        // Resolve bind address (IPv4 or IPv6, supporting "0.0.0.0", "127.0.0.1", "::1", "localhost").
        struct addrinfo hints{};
        hints.ai_family   = AF_UNSPEC;
        hints.ai_socktype = SOCK_STREAM;
        hints.ai_flags    = AI_PASSIVE;
        std::string port_str = std::to_string(cfg.port);
        struct addrinfo* res = nullptr;
        const char* host_ptr = cfg.host.empty() ? "127.0.0.1" : cfg.host.c_str();
        int gai = ::getaddrinfo(host_ptr, port_str.c_str(), &hints, &res);
        if (gai != 0 || !res) {
            cleanup_fds();
            return Status::Err(ErrorCode::IoError,
                               std::string("getaddrinfo failed: ") + gai_strerror(gai));
        }

        int lfd = -1;
        for (struct addrinfo* rp = res; rp != nullptr; rp = rp->ai_next) {
            lfd = ::socket(rp->ai_family, rp->ai_socktype, rp->ai_protocol);
            if (lfd < 0) continue;
            int one = 1;
            setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
            if (::bind(lfd, rp->ai_addr, rp->ai_addrlen) == 0 && ::listen(lfd, 256) == 0) {
                break;
            }
            ::close(lfd);
            lfd = -1;
        }
        ::freeaddrinfo(res);

        if (lfd < 0) {
            cleanup_fds();
            return Status::Err(ErrorCode::IoError,
                               fmt::format("Failed to bind/listen on {}:{} ({})",
                                           cfg.host, cfg.port, std::strerror(errno)));
        }

        // Query actual bound port (critical when cfg.port == 0).
        struct sockaddr_storage ss{};
        socklen_t slen = sizeof(ss);
        if (::getsockname(lfd, reinterpret_cast<struct sockaddr*>(&ss), &slen) == 0) {
            if (ss.ss_family == AF_INET) {
                bound_port = ntohs(reinterpret_cast<struct sockaddr_in*>(&ss)->sin_port);
            } else if (ss.ss_family == AF_INET6) {
                bound_port = ntohs(reinterpret_cast<struct sockaddr_in6*>(&ss)->sin6_port);
            }
        }
        ::fcntl(lfd, F_SETFL, O_NONBLOCK);
        listen_fd = lfd;

        stopping.store(false, std::memory_order_release);
        running.store(true, std::memory_order_release);
        accept_thread = std::thread([this]() { accept_loop(); });
        return Status::Ok();
    }

    void stop() {
        if (!running.exchange(false, std::memory_order_acq_rel)) {
            cleanup_fds();
            return;
        }
        stopping.store(true, std::memory_order_release);

        // Wake accept loop and all idle connection pollers via stop_pipe.
        if (stop_pipe[1] >= 0) {
            char b = 1;
            ssize_t ignored = ::write(stop_pipe[1], &b, 1);
            (void)ignored;
        }

        if (accept_thread.joinable()) {
            accept_thread.join();
        }

        // Cancel & shutdown all active client connections cleanly before joining.
        std::list<std::unique_ptr<ConnEntry>> to_join;
        {
            std::lock_guard<std::mutex> lock(conns_mu);
            for (auto& c : conns) {
                if (c->cancel_flag) c->cancel_flag->store(true, std::memory_order_release);
                if (c->fd >= 0) ::shutdown(c->fd, SHUT_RDWR);
            }
            to_join.swap(conns);
        }
        for (auto& c : to_join) {
            if (c->thread.joinable()) c->thread.join();
        }

        cleanup_fds();
    }

    void cleanup_fds() noexcept {
        if (listen_fd >= 0)    { ::close(listen_fd);    listen_fd = -1; }
        if (stop_pipe[0] >= 0) { ::close(stop_pipe[0]); stop_pipe[0] = -1; }
        if (stop_pipe[1] >= 0) { ::close(stop_pipe[1]); stop_pipe[1] = -1; }
    }

    void reap_finished_conns() {
        std::list<std::unique_ptr<ConnEntry>> finished_list;
        {
            std::lock_guard<std::mutex> lock(conns_mu);
            for (auto it = conns.begin(); it != conns.end();) {
                if ((*it)->finished.load(std::memory_order_acquire)) {
                    finished_list.splice(finished_list.end(), conns, it++);
                } else {
                    ++it;
                }
            }
        }
        for (auto& c : finished_list) {
            if (c->thread.joinable()) c->thread.join();
        }
    }

    void accept_loop() {
        struct pollfd pfds[2];
        pfds[0].fd = listen_fd;
        pfds[0].events = POLLIN;
        pfds[1].fd = stop_pipe[0];
        pfds[1].events = POLLIN;

        while (!stopping.load(std::memory_order_acquire)) {
            pfds[0].revents = 0;
            pfds[1].revents = 0;
            int pr = ::poll(pfds, 2, -1);
            if (pr < 0) {
                if (errno == EINTR) continue;
                break;
            }
            if (pfds[1].revents & (POLLIN | POLLHUP | POLLERR)) {
                return;
            }
            if (pfds[0].revents & POLLIN) {
                const bool v20_fast = http_v20_fast_enabled(); // once per accept burst, never per token
                std::vector<int> pending_cfds;
                pending_cfds.reserve(16);
                while (!stopping.load(std::memory_order_acquire)) {
                    struct sockaddr_storage addr{};
                    socklen_t alen = sizeof(addr);
                    int cfd = ::accept(listen_fd, reinterpret_cast<struct sockaddr*>(&addr), &alen);
                    if (cfd < 0) {
                        if (errno == EAGAIN || errno == EWOULDBLOCK) break;
                        if (errno == EINTR) continue;
                        break;
                    }
                    set_socket_low_latency(cfd, v20_fast);
                    if (v20_fast) note_http_activity(); // a request is on its way: refresh the admission quiet window

                    if (active_conns.load(std::memory_order_relaxed) >= cfg.max_connections) {
                        reap_finished_conns();
                        if (active_conns.load(std::memory_order_relaxed) >= cfg.max_connections) {
                            HttpResponse busy;
                            busy.status = 503;
                            busy.body = R"({"error":{"message":"Server connection limit reached","type":"server_error"}})";
                            std::string wire = serialize_http_response(busy, false);
                            send_all_raw(cfd, wire.data(), wire.size());
                            ::close(cfd);
                            continue;
                        }
                    }

                    active_conns.fetch_add(1, std::memory_order_relaxed);
                    pending_cfds.push_back(cfd);
                }
                if (!pending_cfds.empty()) {
                    std::lock_guard<std::mutex> lock(conns_mu);
                    for (int cfd : pending_cfds) {
                        auto entry = std::make_unique<ConnEntry>();
                        entry->fd = cfd;
                        entry->cancel_flag = std::make_shared<std::atomic<bool>>(false);
                        ConnEntry* raw = entry.get();
                        entry->thread = std::thread([this, raw]() {
                            handle_connection(raw);
                            active_conns.fetch_sub(1, std::memory_order_relaxed);
                            raw->finished.store(true, std::memory_order_release);
                        });
                        conns.push_back(std::move(entry));
                    }
                }
                reap_finished_conns();
            }
        }
    }

    // Wait for readable data on client `fd` or server shutdown on `stop_pipe[0]`.
    // Returns >0 if `fd` readable, 0 on timeout/stop, <0 on error.
    int wait_readable(int fd, int timeout_sec) const noexcept {
        struct pollfd pfds[2];
        pfds[0].fd = fd;
        pfds[0].events = POLLIN;
        pfds[0].revents = 0;
        pfds[1].fd = stop_pipe[0];
        pfds[1].events = POLLIN;
        pfds[1].revents = 0;
        int timeout_ms = (timeout_sec > 0) ? (timeout_sec * 1000) : -1;
        while (true) {
            int pr = ::poll(pfds, 2, timeout_ms);
            if (pr < 0 && errno == EINTR) continue;
            if (pr <= 0) return pr;
            if (pfds[1].revents & (POLLIN | POLLHUP | POLLERR)) return 0;
            if (pfds[0].revents & (POLLIN | POLLHUP | POLLERR)) return 1;
            return 0;
        }
    }

    void handle_connection(ConnEntry* entry) {
        const int fd = entry->fd;

        llhttp_settings_t settings;
        llhttp_settings_init(&settings);
        settings.on_url              = cb_on_url;
        settings.on_header_field     = cb_on_header_field;
        settings.on_header_value     = cb_on_header_value;
        settings.on_headers_complete = cb_on_headers_complete;
        settings.on_body             = cb_on_body;
        settings.on_message_complete = cb_on_message_complete;

        std::string recv_buf;
        recv_buf.reserve(65536);
        std::vector<char> tmp(65536);

        llhttp_t parser;
        ParserContext pctx;

        const bool v20_fast = http_v20_fast_enabled(); // once per connection
        bool keep_alive = true;
        while (keep_alive && !stopping.load(std::memory_order_acquire)) {
            pctx.reset(cfg.max_body_bytes);
            pctx.fd       = fd;
            pctx.v20_fast = v20_fast;
            llhttp_init(&parser, HTTP_REQUEST, &settings);
            parser.data = &pctx;

            bool parse_error = false;
            bool eof = false;
            // v0.20: this connection is counted in g_http_reading_reqs from the first byte of a new request until the
            // request is fully parsed (or the read fails). An idle keep-alive socket blocked in wait_readable() for
            // its NEXT request is never counted, so it can never hold back burst admission.
            bool reading = false;

            while (!pctx.message_done && !stopping.load(std::memory_order_acquire)) {
                const char* parse_ptr = nullptr;
                size_t      parse_len = 0;
                bool        from_recv_buf = !recv_buf.empty();
                if (from_recv_buf) {
                    parse_ptr = recv_buf.data();
                    parse_len = recv_buf.size();
                } else {
                    // Opportunistic non-blocking recv avoids poll syscall when request bytes are already queued.
                    ssize_t n = ::recv(fd, tmp.data(), tmp.size(), MSG_DONTWAIT);
                    if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
                        int ready = wait_readable(fd, static_cast<int>(cfg.keepalive_sec));
                        if (ready <= 0) {
                            eof = true;
                            break;
                        }
                        n = ::recv(fd, tmp.data(), tmp.size(), 0);
                    }
                    if (n < 0) {
                        if (errno == EINTR) continue;
                        eof = true;
                        break;
                    }
                    if (n == 0) {
                        eof = true;
                        break;
                    }
                    if (v20_fast) quick_ack(fd); // re-arm (Linux clears it); no-op on macOS
                    parse_ptr = tmp.data();
                    parse_len = static_cast<size_t>(n);
                }
                if (v20_fast && !reading) {
                    reading = true;
                    g_http_reading_reqs.fetch_add(1u, std::memory_order_acq_rel);
                    note_http_activity();
                }

                llhttp_errno_t err = llhttp_execute(&parser, parse_ptr, parse_len);
                if (err == HPE_OK) {
                    if (from_recv_buf) recv_buf.clear();
                } else if (err == HPE_PAUSED) {
                    const char* pos = llhttp_get_error_pos(&parser);
                    size_t consumed = (pos && pos >= parse_ptr &&
                                       pos <= parse_ptr + parse_len)
                                          ? static_cast<size_t>(pos - parse_ptr)
                                          : parse_len;
                    if (from_recv_buf) {
                        recv_buf.erase(0, consumed);
                    } else if (consumed < parse_len) {
                        recv_buf.assign(parse_ptr + consumed, parse_len - consumed);
                    }
                    llhttp_resume(&parser);
                    break;
                } else {
                    parse_error = true;
                    break;
                }
            }
            if (reading) { // parsed (handler not entered yet), EOF, error or stop: no longer arriving
                g_http_reading_reqs.fetch_sub(1u, std::memory_order_acq_rel);
                reading = false;
            }

            if (eof || stopping.load(std::memory_order_acquire)) break;

            if (parse_error) {
                HttpResponse err_resp;
                err_resp.status = pctx.body_too_large ? 413 : 400;
                err_resp.body = pctx.body_too_large
                                    ? R"({"error":{"message":"Request body too large","type":"invalid_request_error"}})"
                                    : R"({"error":{"message":"Malformed HTTP request","type":"invalid_request_error"}})";
                std::string wire = serialize_http_response(err_resp, false);
                send_all_raw(fd, wire.data(), wire.size());
                break;
            }

            keep_alive = pctx.req.keep_alive;

            // Handle CORS preflight OPTIONS immediately.
            if (pctx.req.method == "OPTIONS") {
                HttpResponse opt;
                opt.status = 204;
                opt.content_type = "text/plain";
                std::string wire = serialize_http_response(opt, keep_alive);
                if (!send_all_raw(fd, wire.data(), wire.size())) break;
                continue;
            }

            entry->cancel_flag->store(false, std::memory_order_release);
            SseWriter writer(fd, entry->cancel_flag, keep_alive);
            HttpResponse resp;
            bool handled_via_writer = false;

            handler(pctx.req, &writer, &resp, &handled_via_writer);

            if (handled_via_writer) {
                if (writer.disconnected()) break;
            } else {
                if (!writer.send_plain_response(resp)) break;
            }
        }

        {
            std::lock_guard<std::mutex> lock(conns_mu);
            if (entry->fd >= 0) {
                ::close(entry->fd);
                entry->fd = -1;
            }
        }
    }
};

HttpServer::HttpServer(HttpServerConfig cfg, RequestHandler handler)
    : impl_(std::make_unique<Impl>(std::move(cfg), std::move(handler))) {}

HttpServer::~HttpServer() {
    stop();
}

Status HttpServer::start() {
    return impl_->start();
}

void HttpServer::stop() {
    if (impl_) impl_->stop();
}

uint16_t HttpServer::bound_port() const noexcept {
    return impl_ ? impl_->bound_port : 0;
}

bool HttpServer::is_running() const noexcept {
    return impl_ && impl_->running.load(std::memory_order_acquire);
}

uint32_t HttpServer::active_connections() const noexcept {
    return impl_ ? impl_->active_conns.load(std::memory_order_acquire) : 0u;
}

} // namespace stator::server
