// Decides which node runs which chunk, and what has to be rebuilt when that
// changes. Choosing new owners after a failure is plan week 9.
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

}  // namespace prism
