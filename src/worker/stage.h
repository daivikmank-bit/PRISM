// One loaded chunk plus its KV cache (plan section 8).
#pragma once

#include "common/protocol.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct llama_model;
struct llama_context;
struct llama_batch_ext;

namespace prism {

// FULL is an unsplit model: the reference in the parity tests.
enum class StageRole { FIRST, MIDDLE, LAST, FULL };

// Part of StageConfig::exact. It sets an environment variable, which is unsafe
// while other threads run, so threaded programs call it first thing in main().
// Calling it again does nothing.
void disable_tiled_kernels();

struct StageConfig {
    uint32_t n_seq         = 8;     // concurrent requests
    uint32_t n_ctx_per_seq = 2048;
    uint32_t n_batch       = 512;   // most rows in one decode() call
    int      n_threads     = 4;
    // llama.cpp has faster kernels that it picks by the number of rows in a
    // batch, and they round differently. Recovery changes batch shapes, so it is
    // only token-exact without them. Part of this is process-wide: use the same
    // value for every Stage in a process.
    bool     exact         = true;
};

struct Batch {
    std::vector<TokenRef> refs;
    std::vector<int32_t>  tokens;  // FIRST and FULL
    std::vector<float>    embd;    // MIDDLE and LAST: refs.size() rows of n_embd
};

struct Output {
    std::vector<TokenRef> refs;    // the input row each output row belongs to
    std::vector<float>    rows;
    uint32_t              width = 0;
};

class Stage {
public:
    Stage(const std::string & shard, StageRole role, const StageConfig & cfg);
    ~Stage();
    Stage(const Stage &) = delete;
    Stage & operator=(const Stage &) = delete;

    // FIRST and MIDDLE return activations for every row; LAST and FULL return
    // logits for the last row of each sequence.
    Output  decode(const Batch & in);
    void    trim(int32_t seq, int32_t last_pos);  // drop everything after last_pos
    void    clear(int32_t seq) { trim(seq, -1); }
    int32_t last_pos(int32_t seq) const;          // -1 if empty
    uint32_t n_embd() const { return n_embd_; }

private:
    struct Deleter {
        void operator()(llama_model * p) const;
        void operator()(llama_context * p) const;
        void operator()(llama_batch_ext * p) const;
    };

    StageRole                                 role_;
    StageConfig                               cfg_;
    uint32_t                                  n_embd_  = 0;
    uint32_t                                  n_vocab_ = 0;
    std::unique_ptr<llama_model, Deleter>     model_;
    std::unique_ptr<llama_context, Deleter>   ctx_;    // destroyed before model_
    std::unique_ptr<llama_batch_ext, Deleter> batch_;
};

}  // namespace prism
