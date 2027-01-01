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

}  // namespace prism
