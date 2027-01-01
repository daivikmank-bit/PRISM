// Greedy generation for one request, and the JSON Lines format the command line
// programs use. Knows nothing about where the model runs: the coordinator and
// the single-machine reference (tools/single.cpp) share it.
#pragma once

#include "common/protocol.h"

#include <functional>
#include <iosfwd>
#include <string>
#include <vector>

namespace prism {

class Tokenizer;

// Runs one batch and returns logits for the last row of the sequence.
using StepFn = std::function<TopRows(const std::vector<TokenRef> &, const std::vector<int32_t> &)>;
using EndFn  = std::function<void(int32_t seq)>;

struct GenerateConfig {
    uint32_t n_ctx      = 2048;  // per request
    uint32_t n_piece    = 128;   // longest piece of a prompt in one batch
    uint32_t max_tokens = 64;
    uint32_t n_seq      = 8;
};

struct Generated {
    std::vector<TokenLogit> tokens;
    std::string             stop;  // "end" or "length"
};

Generated generate(const std::vector<int32_t> & prompt, int32_t seq, const GenerateConfig & cfg, const StepFn & step,
                   const std::function<bool(int32_t)> & is_end);

// Input lines are {"text": "..."} or {"tokens": [...]}; each gives one output line
// {"tokens", "logits", "text", "stop"}. Sequence IDs are used in turn, so a
// sequence that was not cleared properly shows up as an error.
void run_prompts(std::istream & in, std::ostream & out, const Tokenizer & tok, const GenerateConfig & cfg,
                 const StepFn & step, const EndFn & end);

}  // namespace prism
