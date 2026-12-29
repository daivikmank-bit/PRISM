// Every activation a stage has sent over one hop, kept so that a replacement
// for the next stage can rebuild its KV cache (plan section 5).
#pragma once

#include "common/protocol.h"

#include <cstdint>
#include <map>
#include <vector>

namespace prism {

class ActivationLog {
public:
    explicit ActivationLog(uint32_t n_embd) : n_embd_(n_embd) {}

    // Positions must arrive in order without gaps; a gap would make every later
    // replay silently wrong, so it throws and leaves the log unchanged.
    void append(const std::vector<TokenRef> & refs, const std::vector<float> & rows);
    void trim(int32_t seq, int32_t last_pos);  // drop everything after last_pos
    void clear(int32_t seq) { rows_.erase(seq); }

    int32_t            last_pos(int32_t seq) const;  // -1 if empty
    std::vector<float> read(int32_t seq, int32_t first_pos, int32_t count) const;
    size_t             bytes() const;

private:
    uint32_t                              n_embd_;
    std::map<int32_t, std::vector<float>> rows_;  // seq -> rows for positions 0, 1, 2, ...
};

}  // namespace prism
