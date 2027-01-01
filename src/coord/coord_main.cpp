// prism_coord: waits for the workers, splits the model over them, and answers
// the prompts in a file one after another (plan week 4; HTTP comes in week 6).
#include "common/args.h"
#include "common/log.h"
#include "coord/cluster.h"
#include "coord/generate.h"
#include "coord/planner.h"
#include "coord/tokenizer.h"

#include "llama.h"

#include <cstdio>
#include <fstream>
#include <iostream>

using namespace prism;

static const char * kUsage =
    "usage: prism_coord --listen HOST:PORT --shards DIR --nodes N --prompts FILE\n"
    "                   [--max-tokens 64] [--ctx 2048] [--seqs 8] [--piece 128]\n";

static void serve(const Args & args) {
    const std::string dir      = args.text("shards");
    const Manifest    manifest = load_manifest(dir);
    std::ifstream     prompts(args.text("prompts"));
    if (!prompts) throw std::runtime_error("cannot read " + args.text("prompts"));
    const size_t   n_nodes = args.number("nodes", 1);
    GenerateConfig gen;
    gen.n_ctx      = args.number("ctx", gen.n_ctx);
    gen.n_seq      = args.number("seqs", gen.n_seq);
    gen.n_piece    = args.number("piece", gen.n_piece);
    gen.max_tokens = args.number("max-tokens", gen.max_tokens);

    const auto [host, port] = args.address("listen");
    const Tokenizer tok(manifest.chunks.front().path);
    Listener        listener(port, host);
    log_line("listening on " + host + ":" + std::to_string(listener.port()));

    Cluster cluster(listener, manifest.hashes());
    Plan    plan;
    plan.n_seq         = gen.n_seq;
    plan.n_ctx_per_seq = gen.n_ctx;
    plan.n_batch       = gen.n_piece;
    plan.chunks        = spread_evenly(manifest.chunks.size(), cluster.wait_for_nodes(n_nodes, Millis(600000)));
    cluster.start(plan);

    run_prompts(prompts, std::cout, tok, gen,
                [&](const auto & refs, const auto & tokens) { return cluster.step(refs, tokens); },
                [&](int32_t seq) { cluster.end_seq(seq); });
}

int main(int argc, char ** argv) {
    set_log_name("coord");
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level == GGML_LOG_LEVEL_ERROR) std::fputs(text, stderr);
    }, nullptr);
    try {
        serve(Args(argc, argv, {"listen", "shards", "nodes", "prompts", "max-tokens", "ctx", "seqs", "piece"}));
        return 0;
    } catch (const std::invalid_argument & e) {
        std::fprintf(stderr, "%s\n%s", e.what(), kUsage);
        return 2;
    } catch (const std::exception & e) {
        log_line(std::string("stopped: ") + e.what());
        return 1;
    }
}
