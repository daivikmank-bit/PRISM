#include "coord/generate.h"

#include "common/log.h"
#include "coord/tokenizer.h"

#include <algorithm>
#include <chrono>
#include <istream>
#include <nlohmann/json.hpp>
#include <ostream>
#include <stdexcept>

namespace prism {

using nlohmann::json;

Generated generate(const std::vector<int32_t> & prompt, int32_t seq, const GenerateConfig & cfg, const StepFn & step,
                   const std::function<bool(int32_t)> & is_end) {
    if (prompt.empty() || prompt.size() > cfg.n_ctx) throw std::invalid_argument("the prompt is empty or longer than the context");
    Generated            out;
    std::vector<int32_t> feed = prompt;
    size_t               pos  = 0;  // tokens already in the model
    for (;;) {
        TopRows top;
        for (size_t at = 0; at < feed.size();) {
            const size_t          n = std::min<size_t>(cfg.n_piece, feed.size() - at);
            std::vector<TokenRef> refs;
            for (size_t i = 0; i < n; ++i) refs.push_back({seq, static_cast<int32_t>(pos + i)});
            const auto begin = feed.begin() + static_cast<std::ptrdiff_t>(at);
            top = step(refs, std::vector<int32_t>(begin, begin + static_cast<std::ptrdiff_t>(n)));
            if (top.refs != std::vector<TokenRef>{refs.back()} || top.k == 0) throw std::runtime_error("the logits are for the wrong position");
            at += n;
            pos += n;
        }
        const TokenLogit best = top.entries.front();
        if (is_end(best.token)) {
            out.stop = "end";
            return out;
        }
        out.tokens.push_back(best);
        if (out.tokens.size() >= cfg.max_tokens || pos >= cfg.n_ctx) {
            out.stop = "length";
            return out;
        }
        feed = {best.token};
    }
}

static std::vector<int32_t> read_prompt(const std::string & line, size_t number, const Tokenizer & tok, const GenerateConfig & cfg) {
    try {
        const json           j      = json::parse(line);
        std::vector<int32_t> tokens = j.contains("tokens") ? j.at("tokens").get<std::vector<int32_t>>()
                                                           : tok.encode(j.at("text").get<std::string>());
        if (tokens.empty()) throw std::runtime_error("it is empty");
        if (tokens.size() > cfg.n_ctx) throw std::runtime_error("it has " + std::to_string(tokens.size()) + " tokens; the limit is " + std::to_string(cfg.n_ctx));
        for (const int32_t t : tokens) {
            if (t < 0 || t >= tok.size()) throw std::runtime_error("token " + std::to_string(t) + " is not in the vocabulary");
        }
        return tokens;
    } catch (const std::exception & e) {
        throw std::runtime_error("prompt " + std::to_string(number) + ": " + e.what());
    }
}

void run_prompts(std::istream & in, std::ostream & out, const Tokenizer & tok, const GenerateConfig & cfg,
                 const StepFn & step, const EndFn & end) {
    std::string line;
    for (size_t number = 0; std::getline(in, line); ++number) {
        const int32_t   seq    = static_cast<int32_t>(number % cfg.n_seq);
        const auto      prompt = read_prompt(line, number, tok, cfg);
        const auto      t0     = std::chrono::steady_clock::now();
        const Generated g      = generate(prompt, seq, cfg, step, [&](int32_t t) { return tok.is_end(t); });
        const double    s      = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        end(seq);

        json                 logits = json::array();
        std::vector<int32_t> tokens;
        for (const auto & t : g.tokens) {
            tokens.push_back(t.token);
            logits.push_back(t.logit);
        }
        // A cut-off answer can end inside a UTF-8 character, hence `replace`.
        out << json{{"tokens", tokens}, {"logits", logits}, {"text", tok.decode(tokens)}, {"stop", g.stop}}
                   .dump(-1, ' ', false, json::error_handler_t::replace)
            << std::endl;
        log_line("prompt " + std::to_string(number) + ": " + std::to_string(prompt.size()) + " tokens in, "
                 + std::to_string(tokens.size()) + " out, " + std::to_string(s) + " s");
    }
}

}  // namespace prism
