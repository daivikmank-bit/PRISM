#include "coord/http_api.h"

#include "common/log.h"
#include "coord/dashboard.h"

#include <chrono>
#include <cpp-httplib/httplib.h>
#include <ctime>
#include <nlohmann/json.hpp>
#include <random>

namespace prism {

using nlohmann::json;
using Millis = std::chrono::milliseconds;

static const Millis kPoll(100);  // how quickly a client that hangs up is noticed

namespace {

// Text is cut between tokens, which can be in the middle of a character.
// Returns how many bytes can be sent without splitting one.
size_t whole_characters(const std::string & s) {
    for (size_t back = 1; back <= 3 && back <= s.size(); ++back) {
        const auto c = static_cast<unsigned char>(s[s.size() - back]);
        if ((c & 0xC0) == 0x80) continue;  // a later byte of some character
        const size_t need = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : c >= 0xC0 ? 2 : 1;
        return need > back ? s.size() - back : s.size();
    }
    return s.size();
}

std::string dump(const json & j) { return j.dump(-1, ' ', false, json::error_handler_t::replace); }

json error_body(const std::string & message, const char * type) { return {{"error", {{"message", message}, {"type", type}}}}; }

void send_error(httplib::Response & res, int status, const std::string & message, const char * type) {
    res.status = status;
    res.set_content(dump(error_body(message, type)), "application/json");
}

// A missing or null field takes the default; a wrong type or value is an error.
double number(const json & body, const char * key, double fallback, double lowest, double highest, bool whole = false) {
    const auto it = body.find(key);
    if (it == body.end() || it->is_null()) return fallback;
    const double v = it->is_number() ? it->get<double>() : lowest - 1;
    if (!(v >= lowest && v <= highest) || (whole && !it->is_number_integer())) {
        throw std::invalid_argument(std::string(key) + " must be a " + (whole ? "whole " : "") + "number from "
                                    + json(lowest).dump() + " to " + json(highest).dump());
    }
    return v;
}

bool boolean(const json & body, const char * key) {
    const auto it = body.find(key);
    if (it == body.end() || it->is_null()) return false;
    if (!it->is_boolean()) throw std::invalid_argument(std::string(key) + " must be true or false");
    return it->get<bool>();
}

// Ignoring one of these silently would give the client a wrong answer.
void refuse_unsupported(const json & body) {
    for (const char * key : {"stop", "tools", "functions", "response_format", "logit_bias", "logprobs", "top_logprobs",
                             "frequency_penalty", "presence_penalty", "echo", "suffix"}) {
        const auto it = body.find(key);
        if (it == body.end() || it->is_null() || *it == json(false) || *it == json(0) || ((it->is_array() || it->is_object()) && it->empty())) continue;
        if (std::string(key) == "response_format" && it->is_object() && it->value("type", json()) == json("text")) continue;
        throw std::invalid_argument(std::string(key) + " is not supported");
    }
    number(body, "n", 1, 1, 1, true);
    number(body, "best_of", 1, 1, 1, true);
}

std::string content_text(const json & content) {
    if (content.is_string()) return content.get<std::string>();
    if (!content.is_array()) throw std::invalid_argument("message content must be text");
    std::string out;
    for (const auto & part : content) {
        if (!part.is_object() || part.value("type", json()) != json("text") || !part.contains("text") || !part["text"].is_string()) {
            throw std::invalid_argument("only text content is supported");
        }
        out += part["text"].get<std::string>();
    }
    return out;
}

std::vector<int32_t> read_prompt(const json & body, bool chat, const Tokenizer & tok) {
    if (chat) {
        const auto it = body.find("messages");
        if (it == body.end() || !it->is_array() || it->empty()) throw std::invalid_argument("messages must be a list with at least one message");
        std::vector<std::pair<std::string, std::string>> messages;
        for (const auto & m : *it) {
            const json role = m.is_object() ? m.value("role", json()) : json();
            if (role != json("system") && role != json("user") && role != json("assistant")) {
                throw std::invalid_argument("a message role must be system, user or assistant");
            }
            messages.emplace_back(role.get<std::string>(), content_text(m.value("content", json())));
        }
        return tok.encode(tok.chat_prompt(messages));
    }
    const auto it = body.find("prompt");
    if (it == body.end()) throw std::invalid_argument("prompt is required");
    if (it->is_string()) return tok.encode(it->get<std::string>());
    if (!it->is_array()) throw std::invalid_argument("prompt must be text or a list of token IDs");
    std::vector<int32_t> out;
    for (const auto & t : *it) {
        if (!t.is_number_integer() || t < 0 || t >= tok.size()) throw std::invalid_argument("prompt must hold valid token IDs; several prompts at once are not supported");
        out.push_back(t.get<int32_t>());
    }
    return out;
}

Request read_request(const json & body, bool chat, const Tokenizer & tok) {
    if (!body.is_object()) throw std::invalid_argument("the request must be a JSON object");
    refuse_unsupported(body);
    Request r;
    r.prompt     = read_prompt(body, chat, tok);
    r.max_tokens = uint32_t(number(body, body.contains("max_completion_tokens") ? "max_completion_tokens" : "max_tokens", chat ? 0 : 16, 1, 1 << 30, true));
    r.sampling.temperature = float(number(body, "temperature", 1, 0, 2));
    r.sampling.top_p       = float(number(body, "top_p", 1, 0, 1));
    r.sampling.top_k       = uint32_t(number(body, "top_k", 64, 1, 64, true));
    r.sampling.seed        = uint64_t(number(body, "seed", -1, -9007199254740992.0, 9007199254740992.0, true));
    if (!body.contains("seed") || body["seed"].is_null()) r.sampling.seed = (uint64_t(std::random_device{}()) << 32) | std::random_device{}();
    return r;
}

}  // namespace

// One request being answered. Cancels the request when it goes away.
struct HttpApi::Answer {
    HttpApi &               api;
    std::shared_ptr<Stream> stream;
    const bool              chat, streaming, want_tokens, want_usage;
    const std::string       id;
    const std::time_t       created = std::time(nullptr);
    const size_t            n_prompt;
    size_t                  n_out = 0;
    std::string             pending;  // text that is not a whole character yet

    Answer(HttpApi & a, const json & body, bool is_chat, Request request)
        : api(a), chat(is_chat), streaming(boolean(body, "stream")), want_tokens(boolean(body, "return_tokens")),
          want_usage(body.contains("stream_options") && body["stream_options"].is_object() && boolean(body["stream_options"], "include_usage")),
          id((is_chat ? "chatcmpl-" : "cmpl-") + std::to_string(a.next_id_++)), n_prompt(request.prompt.size()) {
        stream = api.scheduler_.submit(std::move(request));
        ++api.open_;
    }
    ~Answer() {
        stream->cancel();
        --api.open_;
    }
    Answer(const Answer &) = delete;

    std::string add(int32_t token) {
        ++n_out;
        pending += api.tok_.decode({token});
        std::string out = pending.substr(0, whole_characters(pending));
        pending.erase(0, out.size());
        return out;
    }
    json usage() const { return {{"prompt_tokens", n_prompt}, {"completion_tokens", n_out}, {"total_tokens", n_prompt + n_out}}; }
    json body(json choices) const {
        const char * object = !chat ? "text_completion" : streaming ? "chat.completion.chunk" : "chat.completion";
        return {{"id", id}, {"object", object}, {"created", created}, {"model", api.model_}, {"choices", std::move(choices)}};
    }
    json choice(const std::string & text, const json & finish) const {
        json c = {{"index", 0}, {"finish_reason", finish}};
        if (!chat)          c["text"]    = text;
        else if (streaming) c["delta"]   = finish.is_null() ? json{{"content", text}} : json::object();
        else                c["message"] = {{"role", "assistant"}, {"content", text}};
        return c;
    }

    // Waits for the whole answer.
    void respond(const httplib::Request & req, httplib::Response & res) {
        std::string   text;
        json          tokens = json::array(), logits = json::array();
        Stream::Event e;
        auto          check = std::chrono::steady_clock::now() + kPoll;
        for (;;) {
            const bool got = stream->next(e, kPoll);
            if (std::chrono::steady_clock::now() >= check) {  // also while tokens keep coming
                if (req.is_connection_closed()) return;
                check += kPoll;
            }
            if (!got) continue;
            if (e.kind == Stream::Event::Kind::TOKEN) {
                text += add(e.token.token);
                tokens.push_back(e.token.token);
                logits.push_back(e.token.logit);
            } else {
                break;
            }
        }
        if (e.kind == Stream::Event::Kind::FAILED) return send_error(res, 503, e.text, "server_error");
        json c = choice(text + pending, e.text);
        if (want_tokens) { c["tokens"] = tokens; c["logits"] = logits; }
        json out     = body(json::array({c}));
        out["usage"] = usage();
        res.set_content(dump(out), "application/json");
    }

    // Sends the next piece of a streamed answer. False ends the connection.
    bool respond_piece(httplib::DataSink & sink) {
        const auto send = [&](const json & j) {
            const std::string line = "data: " + dump(j) + "\n\n";
            return sink.write(line.data(), line.size());
        };
        Stream::Event e;
        if (!stream->next(e, kPoll)) return sink.is_writable();
        switch (e.kind) {
            case Stream::Event::Kind::TOKEN: {
                const bool        first = n_out == 0;
                const std::string text  = add(e.token.token);
                if (text.empty() && !first && !want_tokens) return true;
                json c = choice(text, nullptr);
                if (chat && first) c["delta"]["role"] = "assistant";
                if (want_tokens) { c["tokens"] = {e.token.token}; c["logits"] = {e.token.logit}; }
                return send(body(json::array({c})));
            }
            case Stream::Event::Kind::DONE: {
                if (!pending.empty() && !send(body(json::array({choice(pending, nullptr)})))) return false;
                if (!send(body(json::array({choice("", e.text)})))) return false;
                if (want_usage) {
                    json u     = body(json::array());
                    u["usage"] = usage();
                    if (!send(u)) return false;
                }
                static const std::string end = "data: [DONE]\n\n";
                if (!sink.write(end.data(), end.size())) return false;
                break;
            }
            case Stream::Event::Kind::FAILED:
                if (!send(error_body(e.text, "server_error"))) return false;
                break;
        }
        sink.done();
        return true;
    }
};

HttpApi::HttpApi(Scheduler & scheduler, const Tokenizer & tok, const std::string & model_name, size_t n_connections)
    : scheduler_(scheduler), tok_(tok), model_(model_name), server_(std::make_unique<httplib::Server>()) {
    server_->new_task_queue = [n_connections] { return new httplib::ThreadPool(n_connections); };
    server_->set_payload_max_length(4 << 20);
    server_->set_keep_alive_timeout(2);  // an idle connection holds a thread
    server_->set_tcp_nodelay(true);
    // The default also sets SO_REUSEPORT, which lets a second coordinator share the port unnoticed.
    server_->set_socket_options([](socket_t sock) {
        const int one = 1;
        ::setsockopt(sock, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    });
    add_routes();
}

HttpApi::~HttpApi() { stop(); }

void HttpApi::add_routes() {
    const auto complete = [this](bool chat) {
        return [this, chat](const httplib::Request & req, httplib::Response & res) {
            std::shared_ptr<Answer> answer;
            try {
                const json body    = json::parse(req.body);
                Request    request = read_request(body, chat, tok_);
                answer = std::make_shared<Answer>(*this, body, chat, std::move(request));
            } catch (const json::exception & e) {
                return send_error(res, 400, e.what(), "invalid_request_error");
            } catch (const std::invalid_argument & e) {
                return send_error(res, 400, e.what(), "invalid_request_error");
            } catch (const Busy & e) {
                res.set_header("Retry-After", "1");
                return send_error(res, 429, e.what(), "rate_limit_error");
            } catch (const Stopped & e) {
                return send_error(res, 503, e.what(), "server_error");
            }
            if (!answer->streaming) return answer->respond(req, res);
            res.set_header("Cache-Control", "no-cache");
            res.set_chunked_content_provider("text/event-stream", [answer](size_t, httplib::DataSink & sink) { return answer->respond_piece(sink); });
        };
    };
    server_->Post("/v1/chat/completions", complete(true));
    server_->Post("/v1/completions", complete(false));
    server_->Get("/v1/models", [this](const httplib::Request &, httplib::Response & res) {
        res.set_content(dump({{"object", "list"}, {"data", json::array({{{"id", model_}, {"object", "model"}, {"owned_by", "prism"}}})}}), "application/json");
    });
    server_->Get("/health", [this](const httplib::Request &, httplib::Response & res) {
        const auto c = scheduler_.counts();
        res.set_content(dump({{"status", "ok"}, {"active", c.active}, {"queued", c.queued}}), "application/json");
    });
    server_->set_exception_handler([](const httplib::Request &, httplib::Response & res, std::exception_ptr error) {
        std::string what = "unknown error";
        try { std::rethrow_exception(error); } catch (const std::exception & e) { what = e.what(); } catch (...) {}
        log_line("HTTP handler failed: " + what);
        send_error(res, 500, "internal error", "server_error");
    });
}

void HttpApi::allow_moves(std::function<RecoveryReport(const std::map<uint16_t, std::string> &)> move) {
    server_->Post("/debug/move", [move](const httplib::Request & req, httplib::Response & res) {
        try {
            const json                      body = json::parse(req.body);
            std::map<uint16_t, std::string> to;
            for (const auto & [chunk, node] : body.at("chunks").items()) {
                if (chunk.empty() || chunk.size() > 4 || chunk.find_first_not_of("0123456789") != std::string::npos) throw std::invalid_argument("bad chunk number");
                to[uint16_t(std::stoi(chunk))] = node.get<std::string>();
            }
            const RecoveryReport r = move(to);
            res.set_content(dump({{"epoch", r.epoch}, {"rebuilt", r.rebuilt}, {"rolled_back", r.rolled_back}, {"replayed", r.replayed},
                                  {"load_ms", r.load_ms}, {"rollback_ms", r.rollback_ms}, {"replay_ms", r.replay_ms}, {"verify_ms", r.verify_ms}}),
                            "application/json");
        } catch (const json::exception & e) {
            send_error(res, 400, e.what(), "invalid_request_error");
        } catch (const std::invalid_argument & e) {
            send_error(res, 400, e.what(), "invalid_request_error");
        } catch (const std::runtime_error & e) {
            send_error(res, 503, e.what(), "server_error");
        }
    });
}

void HttpApi::serve_dashboard(std::function<std::string()> metrics) {
    server_->Get("/", [](const httplib::Request &, httplib::Response & res) { res.set_content(kDashboard, "text/html; charset=utf-8"); });
    server_->Get("/metrics", [metrics](const httplib::Request &, httplib::Response & res) {
        res.set_header("Cache-Control", "no-store");
        res.set_content(metrics(), "application/json");
    });
}

uint16_t HttpApi::start(const std::string & host, uint16_t port) {
    const int bound = port == 0 ? server_->bind_to_any_port(host) : server_->bind_to_port(host, port) ? port : -1;
    if (bound <= 0) throw std::runtime_error("cannot listen for HTTP on " + host + ":" + std::to_string(port));
    thread_ = std::thread([this] { server_->listen_after_bind(); });
    server_->wait_until_ready();
    return uint16_t(bound);
}

void HttpApi::stop() {
    if (!thread_.joinable()) return;
    for (int i = 0; i < 20 && open_ > 0; ++i) std::this_thread::sleep_for(kPoll);
    server_->stop();
    thread_.join();
}

}  // namespace prism
