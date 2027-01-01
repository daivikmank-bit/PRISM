#include "worker/activation_log.h"

#include <stdexcept>

namespace prism {

static const int kGrowRows = 128;

int32_t ActivationLog::last_pos(int32_t seq) const {
    const auto it = rows_.find(seq);
    return it == rows_.end() ? -1 : static_cast<int32_t>(it->second.size() / n_embd_) - 1;
}

void ActivationLog::append(const std::vector<TokenRef> & refs, const std::vector<float> & rows) {
    if (rows.size() != refs.size() * n_embd_) throw std::invalid_argument("activation log: wrong number of values");
    std::map<int32_t, int32_t> next;
    for (const auto & ref : refs) {
        const auto it = next.emplace(ref.seq, last_pos(ref.seq) + 1).first;
        if (ref.pos != it->second++) throw std::logic_error("activation log: position gap or repeat");
    }
    for (size_t i = 0; i < refs.size(); ++i) {
        const auto row = rows.begin() + static_cast<std::ptrdiff_t>(i * n_embd_);
        auto &     dst = rows_[refs[i].seq];
        // Doubling, the default, could hold twice the memory the plan allows for.
        if (dst.capacity() < dst.size() + n_embd_) dst.reserve(dst.size() + size_t(kGrowRows) * n_embd_);
        dst.insert(dst.end(), row, row + n_embd_);
    }
}

void ActivationLog::trim(int32_t seq, int32_t last_pos) {
    const auto it = rows_.find(seq);
    if (it == rows_.end()) return;
    const size_t keep = last_pos < 0 ? 0 : (static_cast<size_t>(last_pos) + 1) * n_embd_;
    if (keep < it->second.size()) it->second.resize(keep);
}

std::vector<float> ActivationLog::read(int32_t seq, int32_t first_pos, int32_t count) const {
    if (first_pos < 0 || count < 0 || int64_t(first_pos) + count > int64_t(last_pos(seq)) + 1) {
        throw std::out_of_range("activation log: range not held");
    }
    if (count == 0) return {};
    const auto begin = rows_.at(seq).begin() + static_cast<std::ptrdiff_t>(size_t(first_pos) * n_embd_);
    return std::vector<float>(begin, begin + static_cast<std::ptrdiff_t>(size_t(count) * n_embd_));
}

size_t ActivationLog::bytes() const {
    size_t n = 0;
    for (const auto & entry : rows_) n += entry.second.capacity() * sizeof(float);
    return n;
}

}  // namespace prism
