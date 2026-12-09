// Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
#pragma once
// limbo/http.hpp — a small HTTP/1.1 server: sockets and poll, no threads of its own.
//
// Scope is what an OpenAI-compatible endpoint needs and no more: request line, headers, a body by
// Content-Length or chunked, `Expect: 100-continue`, responses that close the connection, and
// chunked streaming for server-sent events. Every read has a deadline, every write has a deadline,
// and a client that hangs up never takes the server down (SIGPIPE is never raised: sends use
// MSG_NOSIGNAL and a failed send marks the connection broken).
//
// Two ways to drive it, both on the caller's thread, no mutex anywhere. next() hands out one complete request with its
// connection, which the caller keeps for as long as it likes (Service::serve: many answers in flight). run() calls a
// handler for one request at a time; a long handler may call Conn::yield(), which accepts waiting connections and answers
// the cheap GETs (health, models) on the spot and parks the rest in arrival order.
//
// The listener binds the address it is given (the caller decides; limbo serve defaults to 127.0.0.1).

#include <atomic>
#include <deque>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace limbo::http {

struct Request {
    std::string method, target, path, query, version;
    std::vector<std::pair<std::string, std::string>> headers;  // names lower-cased
    std::string body;

    const std::string* header(std::string_view lower_name) const;
};

struct ServerOptions {
    int header_timeout_ms = 10000;  // from the start of a request to the end of its headers
    int body_timeout_ms = 60000;    // from the end of the headers to the end of the body
    int write_timeout_ms = 30000;   // one blocked write
    size_t max_header_bytes = 64 * 1024;
    size_t max_body_bytes = 256u << 20;
    size_t max_pending_connections = 256;  // incomplete requests held by next(); excess sockets are closed
};

class Server;

class Conn {
public:
    ~Conn();
    Conn(const Conn&) = delete;
    Conn& operator=(const Conn&) = delete;

    // A complete response with Content-Length; the connection closes afterwards.
    bool respond(int status, std::string_view content_type, std::string_view body,
                 const std::vector<std::pair<std::string, std::string>>& extra = {});

    // Chunked streaming (server-sent events). begin_stream sends the headers; each write_chunk is one
    // HTTP chunk; end_stream sends the terminating chunk.
    bool begin_stream(int status = 200, std::string_view content_type = "text/event-stream");
    bool write_chunk(std::string_view data);
    bool end_stream();

    bool headers_sent() const { return headers_sent_; }
    bool broken() const { return broken_; }  // a write failed: the peer is gone
    // True when the peer has closed or reset (without waiting). A request already read cannot say
    // anything more, so end-of-stream on the socket means the client gave up.
    bool peer_gone();
    // Let the server answer other connections while this handler works (see the header comment).
    int yield();  // returns how many waiting connections it answered
    // True when another connection has a request waiting behind this one (cheap GETs are answered first, a silent
    // connection does not count). A long handler asks it between steps to step aside.
    bool waiting();

private:
    friend class Server;
    Conn(int fd, Server* srv, int write_timeout_ms);
    bool write_all(std::string_view data);

    int fd_;
    Server* srv_;
    int write_timeout_ms_;
    bool headers_sent_ = false;
    bool broken_ = false;
    bool streaming_ = false;
};

class Server {
public:
    using Handler = std::function<void(const Request&, Conn&)>;
    // Binds host:port (port 0 picks a free one); nullptr and *err on failure.
    static std::unique_ptr<Server> listen(const std::string& host, int port, std::string* err,
                                          const ServerOptions& opt = {});
    ~Server();
    Server(const Server&) = delete;
    Server& operator=(const Server&) = delete;

    int port() const { return port_; }

    // Serves connections until `stop` turns true (checked every 50 ms while idle).
    void run(const Handler& h, const std::atomic<bool>& stop);
    // Serves at most one waiting connection, waiting up to timeout_ms for it. True when one was served.
    bool serve_one(const Handler& h, int timeout_ms);

    // For a caller that runs requests side by side: the next complete request, waiting up to timeout_ms for one.
    // The caller owns the connection; its yield() and waiting() do nothing. A silent connection never blocks others.
    struct Incoming {
        Request request;
        std::unique_ptr<Conn> conn;
    };
    bool next(Incoming* out, int timeout_ms);

private:
    friend class Conn;
    Server() = default;
    void handle_fd(int fd, const Handler& h);
    int service_light();
    bool has_waiting();

    int listen_fd_ = -1;
    int port_ = 0;
    ServerOptions opt_;
    const Handler* handler_ = nullptr;  // set while a handler runs, for yield()
    std::deque<int> parked_;
    std::vector<std::pair<int, long long>> silent_;  // next(): accepted, nothing sent yet (fd, deadline in ms)
    bool in_light_ = false;
    int depth_ = 0;
};

}  // namespace limbo::http
