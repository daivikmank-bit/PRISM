#include "coord/planner.h"

#include <stdexcept>

namespace prism {

std::vector<Assignment> spread_evenly(size_t n_chunks, const std::vector<Assignment> & nodes) {
    if (nodes.empty() || nodes.size() > n_chunks) {
        throw std::invalid_argument("cannot spread " + std::to_string(n_chunks) + " chunks over " + std::to_string(nodes.size()) + " nodes");
    }
    std::vector<Assignment> out;
    for (size_t i = 0; i < nodes.size(); ++i) {
        const size_t count = n_chunks / nodes.size() + (i < n_chunks % nodes.size() ? 1 : 0);
        out.insert(out.end(), count, nodes[i]);
    }
    return out;
}

std::vector<bool> chunks_to_rebuild(const std::vector<ChunkState> & now, const std::vector<std::string> & owners) {
    if (now.size() != owners.size()) throw std::invalid_argument("one owner is needed for every chunk");
    std::vector<bool> out(now.size());
    for (size_t c = now.size(); c-- > 0;) {
        const bool feeds_rebuild = c + 1 < now.size() && out[c + 1];
        out[c] = !now[c].valid || now[c].node != owners[c] || (feeds_rebuild && !now[c].logged);
    }
    return out;
}

}  // namespace prism
