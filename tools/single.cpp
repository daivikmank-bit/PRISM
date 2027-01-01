// prism_single: answers the same prompt file as prism_coord with the unsplit
// model in one process. It is the reference for token parity, and the
// one-laptop baseline for the benchmarks.
#include "common/args.h"
#include "common/control.h"
#include "common/log.h"
#include "coord/generate.h"
#include "coord/tokenizer.h"
#include "worker/stage.h"

#include "llama.h"

#include <cstdio>
#include <fstream>
#include <iostream>

using namespace prism;

int main(int argc, char ** argv) {
    set_log_name("single");
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level == GGML_LOG_LEVEL_ERROR) std::fputs(text, stderr);
    }, nullptr);
    try {
        const Args        args(argc, argv, {"model", "prompts", "max-tokens", "ctx", "seqs", "piece", "threads"});
        const std::string model = args.text("model");
        std::ifstream     prompts(args.text("prompts"));
        if (!prompts) throw std::runtime_error("cannot read " + args.text("prompts"));
        GenerateConfig gen;
        gen.n_ctx      = args.number("ctx", gen.n_ctx);
        gen.n_seq      = args.number("seqs", gen.n_seq);
        gen.n_piece    = args.number("piece", gen.n_piece);
        gen.max_tokens = args.number("max-tokens", gen.max_tokens);

        StageConfig cfg;
        cfg.n_seq         = gen.n_seq;
        cfg.n_ctx_per_seq = gen.n_ctx;
        cfg.n_batch       = gen.n_piece;
        cfg.n_threads     = int(args.number("threads", 4));
        const Tokenizer tok(model);
        Stage           stage(model, StageRole::FULL, cfg);
        run_prompts(prompts, std::cout, tok, gen,
                    [&](const auto & refs, const auto & tokens) {
                        const Output out = stage.decode(Batch{refs, tokens, {}});
                        return top_rows(out.refs, out.width, out.rows, Plan{}.top_k);
                    },
                    [&](int32_t seq) { stage.clear(seq); });
        return 0;
    } catch (const std::invalid_argument & e) {
        std::fprintf(stderr, "%s\nusage: prism_single --model FILE --prompts FILE [--max-tokens 64] [--ctx 2048] [--seqs 8] [--piece 128] [--threads 4]\n", e.what());
        return 2;
    } catch (const std::exception & e) {
        log_line(std::string("stopped: ") + e.what());
        return 1;
    }
}
