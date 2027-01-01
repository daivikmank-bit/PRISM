#include "coord/planner.h"

#include <algorithm>
#include <stdexcept>
#include <tuple>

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

std::vector<ChunkNeed> chunk_needs(const Manifest & manifest, const Plan & plan) {
    const uint64_t         tokens = uint64_t(plan.n_seq) * plan.n_ctx_per_seq;
    std::vector<ChunkNeed> out;
    for (const auto & c : manifest.chunks) out.push_back({c.memory_bytes + c.kv_bytes_per_token * tokens, sizeof(float) * manifest.n_embd * tokens});
    return out;
}

uint64_t memory_used(const std::string & node, const std::vector<std::string> & owners, const std::vector<ChunkNeed> & needs) {
    uint64_t used = 0;
    for (size_t c = 0; c < owners.size(); ++c) {
        if (owners[c] != node) continue;
        used += needs[c].state;
        // A neighbour without an owner yet may still end up here.
        if (c + 1 < owners.size() && !owners[c + 1].empty() && owners[c + 1] != node) used += needs[c].log;
    }
    return used;
}

namespace {

// Tries the nodes for chunk `c` and onwards in order of preference, and goes back
// if a later chunk no longer fits. `tries` keeps a hopeless search short.
bool place_from(size_t c, std::vector<std::string> & owners, const std::vector<bool> & open, const std::vector<NodeInfo> & nodes,
                const std::vector<ChunkNeed> & needs, int & tries) {
    while (c < owners.size() && !open[c]) ++c;
    const auto fits = [&](const NodeInfo & n) { return memory_used(n.node, owners, needs) <= n.memory_bytes; };
    if (c == owners.size()) {
        // Logs are complete only now. Nodes that got nothing new have to cope.
        for (const auto & n : nodes) {
            bool got_one = false;
            for (size_t i = 0; i < owners.size(); ++i) got_one |= open[i] && owners[i] == n.node;
            if (got_one && !fits(n)) return false;
        }
        return true;
    }
    struct Candidate {
        bool                empty, neighbour;
        uint64_t            left;
        const NodeInfo *    node;
    };
    std::vector<Candidate> order;
    for (const auto & n : nodes) {
        const bool     empty = std::find(owners.begin(), owners.end(), n.node) == owners.end();
        const bool     near  = (c > 0 && owners[c - 1] == n.node) || (c + 1 < owners.size() && owners[c + 1] == n.node);
        const uint64_t used  = memory_used(n.node, owners, needs);
        order.push_back({empty, near, n.memory_bytes > used ? n.memory_bytes - used : 0, &n});
    }
    std::stable_sort(order.begin(), order.end(), [](const Candidate & a, const Candidate & b) {
        return std::make_tuple(a.empty, a.neighbour, a.left) > std::make_tuple(b.empty, b.neighbour, b.left);
    });
    for (const auto & o : order) {
        if (--tries < 0) return false;
        owners[c] = o.node->node;
        if (fits(*o.node) && place_from(c + 1, owners, open, nodes, needs, tries)) return true;
        owners[c].clear();
    }
    return false;
}

}  // namespace

std::vector<std::string> place_chunks(std::vector<std::string> owners, const std::vector<NodeInfo> & nodes,
                                      const std::vector<ChunkNeed> & needs) {
    if (owners.size() != needs.size()) throw std::invalid_argument("place_chunks: one need per chunk");
    std::vector<bool> open;
    for (const auto & o : owners) open.push_back(o.empty());
    int tries = 100000;
    if (!place_from(0, owners, open, nodes, needs, tries)) return {};
    return owners;
}

std::vector<std::string> balance_chunks(const std::vector<std::string> & owners, const std::vector<NodeInfo> & nodes,
                                        const std::vector<ChunkNeed> & needs) {
    std::vector<Assignment> use;
    for (const auto & n : nodes) {
        if (use.size() < owners.size()) use.push_back({n.node, n.address, true});
    }
    if (use.empty()) return {};
    // The most chunks on one node, and how often an answer changes nodes on its way.
    const auto cost = [](const std::vector<std::string> & layout) {
        size_t most = 0, hops = 0;
        for (size_t c = 0; c < layout.size(); ++c) {
            most = std::max(most, size_t(std::count(layout.begin(), layout.end(), layout[c])));
            hops += c > 0 && layout[c] != layout[c - 1];
        }
        return std::make_pair(most, hops);
    };
    std::vector<std::string> even;
    for (const auto & a : spread_evenly(owners.size(), use)) even.push_back(a.node);
    if (cost(even) >= cost(owners)) return {};
    for (const auto & n : nodes) {
        if (memory_used(n.node, even, needs) > n.memory_bytes) return {};
    }
    return even;
}

}  // namespace prism
