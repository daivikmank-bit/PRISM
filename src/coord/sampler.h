// Picks the next token from the top-k logits the last stage sends.
#pragma once

#include "common/protocol.h"

#include <cstdint>
#include <random>

namespace prism {

struct Sampling {
    float    temperature = 0.0f;  // 0 = greedy
    uint32_t top_k       = 64;    // at most Plan::top_k, which is all the coordinator receives
    float    top_p       = 1.0f;  // measured within those top_k tokens
    uint64_t seed        = 0;
};

class Sampler {
public:
    explicit Sampler(const Sampling & cfg) : cfg_(cfg), rng_(cfg.seed) {}
    // `best` holds k > 0 entries, best first.
    TokenLogit pick(const TokenLogit * best, uint32_t k);

private:
    Sampling        cfg_;
    std::mt19937_64 rng_;
};

}  // namespace prism
