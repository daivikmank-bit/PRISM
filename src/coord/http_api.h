// OpenAI-style HTTP API on top of the scheduler (plan week 6).
//
//   POST /v1/chat/completions, POST /v1/completions   with or without "stream"
//   GET  /v1/models, GET /health
//
// No passwords and no encryption: use it only on a network you trust.
#pragma once

#include "coord/scheduler.h"
#include "coord/tokenizer.h"

#include <atomic>
#include <memory>
#include <string>
#include <thread>

namespace httplib { class Server; }

namespace prism {

class HttpApi {
public:
    // `n_connections` requests are served at once; it must exceed what the
    // scheduler accepts, or clients wait in line instead of getting a 429.
    HttpApi(Scheduler & scheduler, const Tokenizer & tok, const std::string & model_name, size_t n_connections);
    ~HttpApi();

    // Starts serving and returns the port. Port 0 picks a free one.
    uint16_t start(const std::string & host, uint16_t port);
    // Gives answers in progress a moment to end, for example with an error.
    void     stop();

private:
    struct Answer;

    void add_routes();

    Scheduler &                      scheduler_;
    const Tokenizer &                tok_;
    const std::string                model_;
    std::atomic<int>                 open_{0};      // requests being answered
    std::atomic<uint64_t>            next_id_{1};
    std::unique_ptr<httplib::Server> server_;
    std::thread                      thread_;
};

}  // namespace prism
