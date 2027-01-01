// Decides which node runs which chunk, and what has to be rebuilt when that
// changes.
#pragma once

#include "common/control.h"

#include <string>
#include <vector>

namespace prism {

// Neighbouring chunks stay together, and no node gets more than one chunk more
// than another. Throws if a node would be left without work.
std::vector<Assignment> spread_evenly(size_t n_chunks, const std::vector<Assignment> & nodes);

// What the coordinator knows about the state behind one chunk.
struct ChunkState {
    std::string node;            // who runs it
    bool        valid  = false;  // its KV cache holds every committed token
    bool        logged = false;  // so does the log of what it sent to the next chunk
};

// A chunk is rebuilt if its state is lost or it moves. Its input then has to come
// from a log or from a rebuild of the chunk before it. There is no log between
// chunks on one node, so taking just the second of those rebuilds the first too.
std::vector<bool> chunks_to_rebuild(const std::vector<ChunkState> & now, const std::vector<std::string> & owners);

struct NodeInfo {
    std::string node;
    std::string address;
    uint64_t    memory_bytes = 0;  // most its chunks may use
};

// Memory for one chunk at the highest load the plan allows.
struct ChunkNeed {
    uint64_t state = 0;  // weights and KV cache
    uint64_t log   = 0;  // only if the next chunk is on another node
};
std::vector<ChunkNeed> chunk_needs(const Manifest & manifest, const Plan & plan);

// Finds a node for every chunk whose owner is "". The others stay where they are:
// moving them would cost a rebuild each. Preferred is a node without any chunk,
// then one that runs a neighbouring chunk (saves a network hop and a log), then
// the one with the most memory left. Returns nothing if they do not all fit.
std::vector<std::string> place_chunks(std::vector<std::string> owners, const std::vector<NodeInfo> & nodes,
                                      const std::vector<ChunkNeed> & needs);
// An even layout with neighbouring chunks together, for when no answer is running
// and a move costs only the loading. Returns nothing if `owners` is already as
// good, or if an even layout does not fit.
std::vector<std::string> balance_chunks(const std::vector<std::string> & owners, const std::vector<NodeInfo> & nodes,
                                        const std::vector<ChunkNeed> & needs);
// What `node` uses under this placement.
uint64_t memory_used(const std::string & node, const std::vector<std::string> & owners, const std::vector<ChunkNeed> & needs);

}  // namespace prism
