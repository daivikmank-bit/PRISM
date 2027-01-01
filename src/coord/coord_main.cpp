// prism_coord: waits for the workers, splits the model over them, then either
// serves many users over HTTP or answers the prompts in a file one by one.
#include "common/args.h"
#include "common/log.h"
#include "coord/cluster.h"
#include "coord/generate.h"
#include "coord/http_api.h"
#include "coord/metrics.h"
#include "coord/planner.h"
#include "coord/recovery.h"
#include "coord/scheduler.h"
#include "coord/tokenizer.h"

#include "llama.h"

#include <cstdio>
#include <fstream>
#include <iostream>

using namespace prism;

static const char * kUsage =
    "usage: prism_coord --listen HOST:PORT --shards DIR --nodes N --http HOST:PORT [--queue 16] [--debug on] [--rebalance off]\n"
    "       prism_coord --listen HOST:PORT --shards DIR --nodes N --prompts FILE [--max-tokens 64]\n"
    "both:  [--ctx 2048]   tokens per request, prompt included\n"
    "       [--seqs 8]     requests running at once\n"
    "       [--piece 128]  most tokens in one step\n";

// Runs until something fails that recovery cannot repair.
static void serve_http(const Args & args, const GenerateConfig & gen, const Manifest & manifest, const Tokenizer & tok, const Cluster & cluster, Recovery & recovery) {
    SchedulerConfig cfg;
    cfg.n_seq     = gen.n_seq;
    cfg.n_ctx     = gen.n_ctx;
    cfg.n_batch   = gen.n_piece;
    cfg.max_queue = args.number("queue", cfg.max_queue, 0);
    Scheduler scheduler(cfg,
                        {[&](const auto & refs, const auto & tokens) { return recovery.step(refs, tokens); },
                         [&](int32_t seq) { recovery.end_seq(seq); }, [&] { recovery.idle(); }},
                        [&](int32_t t) { return tok.is_end(t); });
    // Spare connections, so that /health and "429 too busy" always get through.
    HttpApi           api(scheduler, tok, manifest.source, size_t(cfg.n_seq) + cfg.max_queue + 16);
    if (args.text("debug", "off") == "on") api.allow_moves([&](const auto & to) { return recovery.move(to); });
    api.serve_dashboard([&] { return metrics_json(manifest.source, scheduler, cluster, recovery); });
    const auto        address = args.address("http");
    const uint16_t    port    = api.start(address.first, address.second);
    log_line("serving HTTP on " + address.first + ":" + std::to_string(port));
    scheduler.run();  // the API is stopped when this throws, after clients have got the error
}

static void serve(const Args & args) {
    const std::string dir      = args.text("shards");
    const Manifest    manifest = load_manifest(dir);
    const std::string file     = args.text("prompts", "");
    const bool        http     = !args.text("http", "").empty();
    if (http == !file.empty()) throw std::invalid_argument("give either --http or --prompts");
    std::ifstream prompts(file);
    if (!http && !prompts) throw std::runtime_error("cannot read " + file);
    if (http) args.address("http");  // report a bad address before waiting for workers
    const size_t   n_nodes = args.number("nodes", 1);
    GenerateConfig gen;
    gen.n_ctx      = args.number("ctx", gen.n_ctx);
    gen.n_seq      = args.number("seqs", gen.n_seq);
    gen.n_piece    = args.number("piece", gen.n_piece);
    gen.max_tokens = args.number("max-tokens", gen.max_tokens);

    if (gen.n_piece < gen.n_seq) throw std::invalid_argument("--piece must not be smaller than --seqs");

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
    Recovery recovery(cluster, manifest, http && args.text("rebalance", "on") != "off");
    recovery.start(plan);

    if (http) return serve_http(args, gen, manifest, tok, cluster, recovery);
    run_prompts(prompts, std::cout, tok, gen,
                [&](const auto & refs, const auto & tokens) { return recovery.step(refs, tokens); },
                [&](int32_t seq) { recovery.end_seq(seq); });
}

int main(int argc, char ** argv) {
    set_log_name("coord");
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level == GGML_LOG_LEVEL_ERROR) std::fputs(text, stderr);
    }, nullptr);
    try {
        serve(Args(argc, argv, {"listen", "shards", "nodes", "prompts", "http", "queue", "debug", "rebalance", "max-tokens", "ctx", "seqs", "piece"}));
        return 0;
    } catch (const std::invalid_argument & e) {
        std::fprintf(stderr, "%s\n%s", e.what(), kUsage);
        return 2;
    } catch (const std::exception & e) {
        log_line(std::string("stopped: ") + e.what());
        return 1;
    }
}
