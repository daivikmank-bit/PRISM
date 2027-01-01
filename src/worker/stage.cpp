#include "worker/stage.h"

#include "llama.h"

#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <stdexcept>

namespace prism {

namespace {
bool takes_tokens(StageRole r) { return r == StageRole::FIRST || r == StageRole::FULL; }
bool gives_logits(StageRole r) { return r == StageRole::LAST || r == StageRole::FULL; }
}  // namespace

void Stage::Deleter::operator()(llama_model * p) const { llama_model_free(p); }
void Stage::Deleter::operator()(llama_context * p) const { llama_free(p); }
void Stage::Deleter::operator()(llama_batch_ext * p) const { llama_batch_ext_free(p); }

// Tiled K-quant kernels (x86, 8 rows or more). The environment is the only
// switch, and llama.cpp reads it once, at the first matrix multiplication.
void disable_tiled_kernels() {
    const char * now = std::getenv("GGML_CPU_TILED_MM");
    if (now == nullptr || std::strcmp(now, "0") != 0) setenv("GGML_CPU_TILED_MM", "0", 1);
}

Stage::Stage(const std::string & shard, StageRole role, const StageConfig & cfg) : role_(role), cfg_(cfg) {
    if (cfg.exact) disable_tiled_kernels();

    static std::once_flag once;
    std::call_once(once, llama_backend_init);

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers    = 0;
    mp.use_extra_bufts = !cfg.exact;  // weight repacking
    model_.reset(llama_model_load_from_file(shard.c_str(), mp));
    if (!model_) throw std::runtime_error("cannot load shard " + shard);
    n_embd_  = static_cast<uint32_t>(llama_model_n_embd(model_.get()));
    n_vocab_ = static_cast<uint32_t>(llama_vocab_n_tokens(llama_model_get_vocab(model_.get())));

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = cfg.n_seq * cfg.n_ctx_per_seq;
    cp.n_seq_max       = cfg.n_seq;
    cp.kv_unified      = false;        // each request gets its own fixed share of the cache
    cp.n_batch         = cfg.n_batch;
    cp.n_ubatch        = cfg.n_batch;  // never split a batch behind the scheduler's back
    cp.n_threads       = cfg.n_threads;
    cp.n_threads_batch = cfg.n_threads;
    cp.embeddings      = !gives_logits(role);
    cp.pooling_type    = LLAMA_POOLING_TYPE_NONE;
    // Flash attention switches to a tiled version at 64 rows.
    if (cfg.exact) cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    ctx_.reset(llama_init_from_model(model_.get(), cp));
    if (!ctx_) throw std::runtime_error("cannot create a context for " + shard);
    batch_.reset(llama_batch_ext_init(ctx_.get()));
    if (!batch_) throw std::runtime_error("cannot create a batch for " + shard);
}

Stage::~Stage() = default;

Output Stage::decode(const Batch & in) {
    const size_t n = in.refs.size();
    if (n == 0 || n > cfg_.n_batch) throw std::invalid_argument("stage: batch is empty or larger than n_batch");
    if (takes_tokens(role_) ? (in.tokens.size() != n || !in.embd.empty())
                            : (in.embd.size() != n * n_embd_ || !in.tokens.empty())) {
        throw std::invalid_argument("stage: input does not match the stage role");
    }

    // llama.cpp would accept a gap; for PRISM it always means a lost message.
    std::map<int32_t, int32_t> next;
    std::map<int32_t, size_t>  last_row;
    for (size_t i = 0; i < n; ++i) {
        const TokenRef ref = in.refs[i];
        if (ref.seq < 0 || static_cast<uint32_t>(ref.seq) >= cfg_.n_seq) throw std::invalid_argument("stage: bad sequence id");
        const auto it = next.emplace(ref.seq, last_pos(ref.seq) + 1).first;
        if (ref.pos != it->second++) throw std::logic_error("stage: position gap or repeat");
        if (static_cast<uint32_t>(ref.pos) >= cfg_.n_ctx_per_seq) throw std::length_error("stage: sequence is longer than its context");
        last_row[ref.seq] = i;
    }

    llama_batch_ext_clear(batch_.get());
    for (size_t i = 0; i < n; ++i) {
        const TokenRef ref = in.refs[i];
        const int32_t  idx = takes_tokens(role_)
            ? llama_batch_ext_add_token(batch_.get(), ref.seq, in.tokens[i])
            : llama_batch_ext_add_embd(batch_.get(), ref.seq, llama_embd{in.embd.data() + i * n_embd_, 1, n_embd_});
        const bool wanted = !gives_logits(role_) || last_row[ref.seq] == i;
        if (idx != static_cast<int32_t>(i)
            || !llama_batch_ext_set_pos(batch_.get(), idx, &ref.pos)
            || !llama_batch_ext_set_output_logits(batch_.get(), idx, wanted)) {
            throw std::runtime_error("stage: llama.cpp rejected a batch entry");
        }
    }
    const int32_t rc = llama_process(ctx_.get(), LLAMA_PROCESS_TYPE_DECODE, batch_.get());
    if (rc != 0) throw std::runtime_error("stage: llama_process failed with code " + std::to_string(rc));

    Output out;
    out.width = gives_logits(role_) ? n_vocab_ : n_embd_;
    for (size_t i = 0; i < n; ++i) {
        if (gives_logits(role_) && last_row[in.refs[i].seq] != i) continue;
        const int32_t idx = static_cast<int32_t>(i);
        const float * row = gives_logits(role_) ? llama_get_logits_ith(ctx_.get(), idx)
                                                : llama_get_embeddings_ith(ctx_.get(), idx);
        if (row == nullptr) throw std::runtime_error("stage: missing output row");
        out.refs.push_back(in.refs[i]);
        out.rows.insert(out.rows.end(), row, row + out.width);
    }
    return out;
}

void Stage::trim(int32_t seq, int32_t last_pos) {
    // llama.cpp reads a negative id as "every sequence", so never pass one on.
    if (seq < 0 || static_cast<uint32_t>(seq) >= cfg_.n_seq) throw std::invalid_argument("stage: bad sequence id");
    if (!llama_memory_seq_rm(llama_get_memory(ctx_.get()), seq, last_pos < 0 ? 0 : last_pos + 1, -1)) {
        throw std::runtime_error("stage: cannot trim the KV cache");
    }
}

int32_t Stage::last_pos(int32_t seq) const {
    return llama_memory_seq_pos_max(llama_get_memory(ctx_.get()), seq);
}

}  // namespace prism
