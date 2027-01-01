#include "coord/tokenizer.h"

#include "llama.h"

#include <stdexcept>

namespace prism {

void Tokenizer::Deleter::operator()(llama_model * p) const { llama_model_free(p); }

Tokenizer::Tokenizer(const std::string & gguf) {
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    model_.reset(llama_model_load_from_file(gguf.c_str(), mp));
    if (!model_) throw std::runtime_error("cannot load the vocabulary from " + gguf);
    vocab_ = llama_model_get_vocab(model_.get());
}

std::vector<int32_t> Tokenizer::encode(const std::string & text) const {
    if (llama_vocab_type(vocab_) == LLAMA_VOCAB_TYPE_NONE) throw std::invalid_argument("this model has no tokenizer; give token IDs");
    const int32_t        len = static_cast<int32_t>(text.size());
    std::vector<int32_t> out(text.size() + 8);
    int32_t n = llama_tokenize(vocab_, text.data(), len, out.data(), static_cast<int32_t>(out.size()), true, true);
    if (n < 0) {
        out.resize(static_cast<size_t>(-n));
        n = llama_tokenize(vocab_, text.data(), len, out.data(), static_cast<int32_t>(out.size()), true, true);
    }
    if (n < 0) throw std::runtime_error("cannot tokenize the prompt");
    out.resize(static_cast<size_t>(n));
    return out;
}

std::string Tokenizer::decode(const std::vector<int32_t> & tokens) const {
    if (llama_vocab_type(vocab_) == LLAMA_VOCAB_TYPE_NONE) return "";
    std::string out;
    char        piece[256];
    for (const int32_t t : tokens) {
        const int32_t n = llama_token_to_piece(vocab_, t, piece, sizeof(piece), 0, true);
        if (n < 0) throw std::runtime_error("token text is too long");
        out.append(piece, static_cast<size_t>(n));
    }
    return out;
}

std::string Tokenizer::chat_prompt(const std::vector<std::pair<std::string, std::string>> & messages) const {
    const char * format = llama_model_chat_template(model_.get(), nullptr);
    if (format == nullptr) throw std::invalid_argument("this model has no chat format; use /v1/completions");
    std::vector<llama_chat_message> list;
    for (const auto & [role, content] : messages) list.push_back({role.c_str(), content.c_str()});
    std::string out;
    int32_t     n = llama_chat_apply_template(format, list.data(), list.size(), true, nullptr, 0);
    if (n >= 0) {
        out.resize(static_cast<size_t>(n) + 1);  // room for a terminating zero
        n = llama_chat_apply_template(format, list.data(), list.size(), true, out.data(), static_cast<int32_t>(out.size()));
    }
    if (n < 0) throw std::invalid_argument("this model's chat format is not supported; use /v1/completions");
    out.resize(static_cast<size_t>(n));
    return out;
}

bool    Tokenizer::is_end(int32_t token) const { return llama_vocab_is_eog(vocab_, token); }
int32_t Tokenizer::size() const { return llama_vocab_n_tokens(vocab_); }

}  // namespace prism
