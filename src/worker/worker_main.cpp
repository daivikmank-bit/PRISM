// prism_worker: one node of the cluster. Runs until it is stopped.
#include "common/args.h"
#include "common/log.h"
#include "worker/worker.h"

#include "llama.h"

#include <cstdio>
#include <tuple>

using namespace prism;

static const char * kUsage =
    "usage: prism_worker --id NAME --coord HOST:PORT --listen HOST:PORT --shards DIR [--threads 4] [--memory MB]\n"
    "  --memory: most that model chunks may use; 70% of the RAM if not given\n";

int main(int argc, char ** argv) {
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level == GGML_LOG_LEVEL_ERROR) std::fputs(text, stderr);
    }, nullptr);
    disable_tiled_kernels();  // before any thread exists: it changes the environment
    try {
        const Args   args(argc, argv, {"id", "coord", "listen", "shards", "threads", "memory"});
        WorkerConfig cfg;
        cfg.node = args.text("id");
        std::tie(cfg.coord_host, cfg.coord_port)   = args.address("coord");
        std::tie(cfg.listen_host, cfg.listen_port) = args.address("listen");
        cfg.shard_dir = args.text("shards");
        cfg.n_threads = int(args.number("threads", 4));
        cfg.memory_bytes = uint64_t(args.number("memory", 0)) << 20;
        cfg.build     = std::string(PRISM_BUILD_ID) + " | " + llama_print_system_info();
        set_log_name(cfg.node);
        Worker(cfg).run();
    } catch (const std::invalid_argument & e) {
        std::fprintf(stderr, "%s\n%s", e.what(), kUsage);
        return 2;
    } catch (const std::exception & e) {
        log_line(std::string("stopped: ") + e.what());
    }
    return 1;
}
