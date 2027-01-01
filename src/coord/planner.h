// Decides which node runs which chunk. Static for now: recovery (plan week 9)
// will also have to weigh free memory and neighbouring chunks.
#pragma once

#include "common/control.h"

#include <vector>

namespace prism {

// Neighbouring chunks stay together, and no node gets more than one chunk more
// than another. Throws if a node would be left without work.
std::vector<Assignment> spread_evenly(size_t n_chunks, const std::vector<Assignment> & nodes);

}  // namespace prism
