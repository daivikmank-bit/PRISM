#include "coord/sampler.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace prism {

TokenLogit Sampler::pick(const TokenLogit * best, uint32_t k) {
    if (cfg_.temperature <= 0.0f) return best[0];

    k = std::max(1u, std::min(k, cfg_.top_k));
    std::vector<double> weight(k);
    double              total = 0;
    for (uint32_t i = 0; i < k; ++i) {
        weight[i] = std::exp((double(best[i].logit) - best[0].logit) / cfg_.temperature);
        total += weight[i];
    }
    // Keep the shortest prefix that reaches top_p, and always at least one token.
    double   kept = 0;
    uint32_t n    = 0;
    while (n < k && (n == 0 || kept < cfg_.top_p * total)) kept += weight[n++];

    // Not std::uniform_real_distribution: its results differ between C++ libraries.
    double at = double(rng_() >> 11) * 0x1.0p-53 * kept;
    for (uint32_t i = 0; i < n; ++i) {
        if (at < weight[i]) return best[i];
        at -= weight[i];
    }
    return best[n - 1];  // only reached through rounding
}

}  // namespace prism
