// Text to token IDs and back. Any chunk file will do: each has the vocabulary.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct llama_model;
struct llama_vocab;

namespace prism {

class Tokenizer {
public:
    explicit Tokenizer(const std::string & gguf);  // loads the vocabulary, not the weights

    std::vector<int32_t> encode(const std::string & text) const;  // throws if the model has no tokenizer
    std::string          decode(const std::vector<int32_t> & tokens) const;  // "" if it has none
    bool                 is_end(int32_t token) const;
    int32_t              size() const;

private:
    struct Deleter { void operator()(llama_model * p) const; };
    std::unique_ptr<llama_model, Deleter> model_;
    const llama_vocab *                   vocab_ = nullptr;
};

}  // namespace prism
