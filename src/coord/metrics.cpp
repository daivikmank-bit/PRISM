#include "coord/metrics.h"

#include <chrono>
#include <nlohmann/json.hpp>

namespace prism {

using nlohmann::json;

std::string metrics_json(const std::string & model, const Scheduler & scheduler, const Cluster & cluster, const Recovery & recovery) {
    const auto               counts = scheduler.counts();
    const Recovery::Status   s      = recovery.status();
    std::vector<std::string> owners;
    json                     chunks = json::array(), nodes = json::array(), latest = json::array();
    for (const auto & c : s.chunks) {
        owners.push_back(c.node);
        chunks.push_back({{"node", c.node.empty() ? json(nullptr) : json(c.node)}, {"ready", c.valid}});
    }
    for (const auto & n : cluster.status()) {
        // A node that died a moment ago can still be down as an owner.
        const uint64_t used = n.alive ? memory_used(n.info.node, owners, s.needs) : 0;
        nodes.push_back({{"id", n.info.node}, {"address", n.info.address}, {"alive", n.alive}, {"memory_used", used},
                         {"memory_limit", n.info.memory_bytes}, {"rss", n.last.rss_bytes}, {"queue", n.last.queue}});
    }
    for (const auto & r : s.latest) {
        latest.push_back({{"ended", r.ended}, {"epoch", r.epoch}, {"cause", r.cause}, {"lost", r.lost}, {"rebuilt", r.rebuilt},
                          {"rolled_back", r.rolled_back}, {"replayed", r.replayed}, {"load_ms", r.load_ms}, {"rollback_ms", r.rollback_ms},
                          {"replay_ms", r.replay_ms}, {"verify_ms", r.verify_ms}, {"total_ms", r.total_ms}});
    }
    const double now = std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
    const json   out = {{"model", model}, {"time", now}, {"state", s.state}, {"epoch", s.epoch}, {"nodes", nodes}, {"chunks", chunks},
                        {"requests", {{"active", counts.active}, {"limit", scheduler.config().n_seq}, {"queued", counts.queued},
                                      {"done", counts.done}, {"cancelled", counts.cancelled}, {"refused", counts.refused}}},
                        {"tokens", {{"in", counts.tokens_in}, {"out", counts.tokens_out}}},
                        {"recoveries", s.recoveries}, {"latest", latest}};
    return out.dump(-1, ' ', false, json::error_handler_t::replace);
}

}  // namespace prism
