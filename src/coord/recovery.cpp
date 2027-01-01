#include "coord/recovery.h"

#include "common/log.h"

#include <algorithm>
#include <chrono>

namespace prism {

template <typename F>
auto Recovery::guarded(F && f) {
    try {
        return f();
    } catch (...) {
        std::lock_guard<std::mutex> lock(mu_);
        closed_ = true;
        for (auto & m : moves_) m.done.set_exception(std::current_exception());
        moves_.clear();
        throw;
    }
}

void Recovery::start(const Plan & plan) {
    plan_ = plan;
    chunks_.assign(plan.chunks.size(), ChunkState{});
    tokens_.assign(plan.n_seq, {});
    std::vector<std::string> owners;
    for (const auto & c : plan.chunks) {
        addresses_[c.node] = c.address;
        owners.push_back(c.node);
    }
    recover(owners);  // nothing is valid and nothing is committed: this loads every chunk
}

TopRows Recovery::step(const std::vector<TokenRef> & refs, const std::vector<int32_t> & tokens) {
    return guarded([&] {
        for (;;) {
            try {
                TopRows top = cluster_.step(refs, tokens, &pending_);
                // The logits are here, so these tokens are committed.
                for (size_t i = 0; i < refs.size(); ++i) tokens_.at(size_t(refs[i].seq)).push_back(tokens[i]);
                return top;
            } catch (const Interrupted &) {
                run_moves();  // rolls this batch back; then it runs again
            }
        }
    });
}

void Recovery::end_seq(int32_t seq) {
    guarded([&] { cluster_.end_seq(seq); });
    tokens_.at(size_t(seq)).clear();
}

void Recovery::idle() {
    guarded([&] {
        if (pending_) run_moves();
        cluster_.idle();
    });
}

RecoveryReport Recovery::move(const std::map<uint16_t, std::string> & to) {
    if (to.empty()) throw std::invalid_argument("no chunk was given");
    for (const auto & [chunk, node] : to) {
        if (chunk >= chunks_.size()) throw std::invalid_argument("there is no chunk " + std::to_string(chunk));
        if (!addresses_.count(node)) throw std::invalid_argument("there is no node called " + node);
    }
    std::future<RecoveryReport> done;
    {
        std::lock_guard<std::mutex> lock(mu_);
        if (closed_) throw std::runtime_error("the cluster is not serving");
        moves_.push_back({to, {}});
        done     = moves_.back().done.get_future();
        pending_ = true;
    }
    cluster_.wake();
    return done.get();
}

void Recovery::run_moves() {
    for (;;) {
        std::map<uint16_t, std::string> to;
        {
            std::lock_guard<std::mutex> lock(mu_);
            if (moves_.empty()) {
                pending_ = false;
                return;
            }
            to = moves_.front().to;
        }
        std::vector<std::string> owners;
        for (const auto & c : chunks_) owners.push_back(c.node);
        for (const auto & [chunk, node] : to) {
            owners[chunk]        = node;
            chunks_[chunk].valid = false;
        }
        const RecoveryReport report = recover(owners);
        std::lock_guard<std::mutex> lock(mu_);
        moves_.front().done.set_value(report);
        moves_.pop_front();
    }
}

// Every chunk must be exactly at the committed position. Before the replay, a
// rebuilt one must be empty instead.
void Recovery::verify(const std::map<std::string, Ack> & acks, bool rebuilt_too) const {
    std::vector<int32_t> committed;
    for (const auto & t : tokens_) committed.push_back(int32_t(t.size()) - 1);
    const std::vector<int32_t> nothing(tokens_.size(), -1);

    for (size_t c = 0; c < plan_.chunks.size(); ++c) {
        const Assignment & a      = plan_.chunks[c];
        const auto &       have   = acks.at(a.node).chunks;
        const auto         it     = std::find_if(have.begin(), have.end(), [&](const Ack::Chunk & x) { return x.chunk == c; });
        const auto &       want   = a.rebuild && !rebuilt_too ? nothing : committed;
        const bool         remote = c + 1 < plan_.chunks.size() && plan_.chunks[c + 1].node != a.node;
        if (it == have.end() || it->last_pos != want) throw std::runtime_error("chunk " + std::to_string(c) + " on node " + a.node + " is at the wrong position");
        // A hop that just became local can still have its old log.
        if (it->log_pos.empty() ? remote : it->log_pos != want) {
            throw std::runtime_error("the activation log of chunk " + std::to_string(c) + " on node " + a.node + " is at the wrong position");
        }
    }
}

// Sends everything committed to one rebuilt chunk, a batch at a time, so that
// neither side ever has to hold a whole log in its network buffers.
size_t Recovery::replay(uint16_t chunk) {
    std::vector<ReplayRequest::Rows> rows;
    uint32_t                         n = 0;
    size_t                           total = 0;
    const auto flush = [&] {
        if (n > 0) cluster_.replay(chunk, rows, tokens_);
        total += n;
        rows.clear();
        n = 0;
    };
    for (size_t seq = 0; seq < tokens_.size(); ++seq) {
        for (size_t pos = 0; pos < tokens_[seq].size();) {
            const uint32_t count = uint32_t(std::min<size_t>(plan_.n_batch - n, tokens_[seq].size() - pos));
            rows.push_back({int32_t(seq), int32_t(pos), int32_t(count)});
            pos += count;
            n += count;
            if (n == plan_.n_batch) flush();
        }
    }
    flush();
    return total;
}

RecoveryReport Recovery::recover(const std::vector<std::string> & owners) {
    using Clock    = std::chrono::steady_clock;
    auto       t   = Clock::now();
    const auto lap = [&t] {
        const auto   now = Clock::now();
        const double ms  = std::chrono::duration<double, std::milli>(now - t).count();
        t = now;
        return ms;
    };
    RecoveryReport          report;
    const std::vector<bool> rebuild = chunks_to_rebuild(chunks_, owners);
    for (size_t c = 0; c < owners.size(); ++c) {
        plan_.chunks[c] = {owners[c], addresses_.at(owners[c]), rebuild[c]};
        if (!rebuild[c]) continue;
        // Stays this way if the recovery is cut short, so the next one starts over.
        chunks_[c] = {owners[c], false, false};
        report.rebuilt.push_back(int(c));
        log_line("chunk " + std::to_string(c) + " -> node " + owners[c]);
    }

    // FENCE and load. Afterwards no node works on the old epoch any more.
    for (const auto & entry : cluster_.change_plan(plan_)) {
        for (const auto & c : entry.second.chunks) {
            for (size_t seq = 0; seq < c.last_pos.size() && seq < tokens_.size(); ++seq) {
                report.rolled_back += size_t(std::max(0, c.last_pos[seq] + 1 - int32_t(tokens_[seq].size())));
            }
        }
    }
    report.epoch   = cluster_.epoch();
    report.load_ms = lap();

    // ROLL BACK
    std::vector<int32_t> committed;
    for (const auto & s : tokens_) committed.push_back(int32_t(s.size()) - 1);
    verify(cluster_.ask_all(MsgType::TRIM, trim_json(committed)), false);
    report.rollback_ms = lap();

    // REPLAY, front to back, since a rebuilt chunk makes the input of the next. A
    // run of rebuilt chunks on one node is fed once, at its front.
    for (size_t c = 0; c < owners.size(); ++c) {
        if (!rebuild[c]) continue;
        size_t run = 1;
        while (c + run < owners.size() && rebuild[c + run] && owners[c + run] == owners[c]) ++run;
        report.replayed += replay(uint16_t(c)) * run;
        c += run - 1;
    }
    report.replay_ms = lap();

    // VERIFY (this TRIM has nothing to remove, it only reports) and RESUME.
    verify(cluster_.ask_all(MsgType::TRIM, trim_json(committed)), true);
    cluster_.ask_all(MsgType::RESUME, "");
    for (size_t c = 0; c < owners.size(); ++c) {
        chunks_[c] = {owners[c], true, c + 1 < owners.size() && owners[c + 1] != owners[c]};
    }
    report.verify_ms = lap();
    log_line("epoch " + std::to_string(report.epoch) + ": rebuilt " + std::to_string(report.rebuilt.size()) + " chunks, rolled back "
             + std::to_string(report.rolled_back) + " rows, replayed " + std::to_string(report.replayed) + "; load "
             + std::to_string(int(report.load_ms)) + " ms, roll back " + std::to_string(int(report.rollback_ms)) + " ms, replay "
             + std::to_string(int(report.replay_ms)) + " ms, verify " + std::to_string(int(report.verify_ms)) + " ms");
    return report;
}

}  // namespace prism
